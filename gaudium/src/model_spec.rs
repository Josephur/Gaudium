//! Unified model checkpoint spec parser & validator.
//!
//! Parses Hugging Face `config.json` for Qwen3 (dense and MoE), Qwen3.5/3.6/3.8 (dense, MoE,
//! Gated DeltaNet, MTP, ViT), Qwen4 MoE (hyper-connections, n-gram PLE, QSA) and Gemma 4 (E2B/E4B/12B/31B, sliding/global dual RoPE, K=V, PLE, KV-sharing,
//! vision, audio), and validates all kernel-baked dimensions through `core::shapes`,
//! `core::gemma4` and `core::qwen4`.

use std::fmt;
use std::fs;
use std::path::Path;

use crate::core::gemma4::{
    validate_gemma4_audio_ctx, validate_gemma4_heads, validate_gemma4_kv_share,
    validate_gemma4_ple, validate_gemma4_vision_heads, Gemma4Rope,
};
use crate::core::qwen4::{validate_moe_shared, validate_q4_hc, validate_q4_ple, validate_q4_qsa};
use crate::core::shapes::{validate_gdn, validate_gqa, validate_hidden, validate_moe};
use crate::json::{parse_json, JsonError, JsonValue};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    Qwen3,
    /// Qwen3 MoE (`qwen3_moe`, e.g. Qwen3-30B-A3B): plain Qwen3 attention (no output gate, plain
    /// `w` RMSNorm), routed experts, no shared expert unless the config declares one.
    Qwen3Moe,
    Qwen35Dense,
    Qwen35Moe,
    /// Qwen4 MoE (`qwen4_moe`, `qwen4_exp`): the Qwen3.5 hybrid trunk plus hyper-connections,
    /// n-gram per-layer embeddings and the QSA token indexer ([`Qwen4Spec`]).
    Qwen4Moe,
    Gemma4,
    Gemma4Assistant,
    /// Looped MoE decoder without rotary positions (`inkling2`, `inkling2_loop`).
    Inkling2,
    /// Meta Muse Glimmer dense hybrid-SWA/NoPE multimodal transformer (`muse_glimmer`,
    /// `MuseGlimmerForConditionalGeneration`).
    MuseGlimmer,
}

/// Pooling strategy for embedding models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PoolingType {
    /// Final token of the sequence (causal decoder embedding checkpoints).
    #[default]
    Last,
    /// Uniform mean over all sequence tokens.
    Mean,
    /// First token of the sequence.
    Cls,
}

impl PoolingType {
    /// Parses `"last"`, `"mean"`, or `"cls"` (plus sentence-transformers aliases).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "last" | "last_token" | "lasttoken" => Some(Self::Last),
            "mean" | "mean_tokens" => Some(Self::Mean),
            "cls" | "cls_token" => Some(Self::Cls),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Last => "last",
            Self::Mean => "mean",
            Self::Cls => "cls",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4Spec {
    pub unified: bool,
    pub sliding_window: u64,
    pub global_head_dim: u64,
    pub global_kv_heads: u64,
    pub k_eq_v: bool,
    pub softcap: f64,
    pub ple_dim: u64,
    pub ple_vocab: u64,
    pub kv_shared: u64,
    pub double_wide_mlp: bool,
    pub s_theta: f64,
    pub g_theta: f64,
    pub s_rope_type: String,
    pub g_rope_type: String,
    pub s_partial: f64,
    pub g_partial: f64,
    pub has_audio: bool,
    pub a_left: u64,
    pub a_right: u64,
    pub v_heads: u64,
    pub v_head_dim: u64,
    pub v_hidden: u64,
    /// The rows of one image attend each other both ways in the sliding layers
    /// (`use_bidirectional_attention: "vision"`).
    pub bidirectional_vision: bool,
    /// `pad_token_id`: what an image row's per-layer input gathers.
    pub pad_id: i32,
    /// `audio_token_id`: the placeholder of an audio clip's soft tokens (-1: none).
    pub audio_token_id: i32,
}

/// What the names of an Inkling 2 checkpoint's text tensors start with.
pub const INKLING2_PREFIX: &str = "model.llm.";

/// Geometry of an Inkling 2 decoder beyond the common fields (`text_config` of its `config.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct Inkling2Spec {
    /// First layer of the span that runs `passes` times with shared weights (`loop_end` = one past
    /// its last layer). A model without a loop has `passes == 1` and an empty span.
    pub loop_start: u64,
    pub loop_end: u64,
    pub passes: u64,
    /// Rank of the message gates between two passes.
    pub gate_rank: u64,
    /// Layers summed into one block of the attention residuals.
    pub block: u64,
    /// Values per head of the relative states; backward distance the bias covers.
    pub d_rel: u64,
    pub rel_extent: u64,
    /// Positions a sliding layer sees.
    pub window: u64,
    /// Taps of the short causal convolutions.
    pub conv_taps: u64,
    pub log_floor: u64,
    pub log_alpha: f64,
    pub qk_clip: f64,
    pub rel_clip: f64,
    pub gate_softcap: f64,
    pub up_softcap: f64,
    pub logit_softcap: f64,
    pub route_scale: f64,
    /// Rows of the unembedding the model can emit (the checkpoint pads it to `vocab`).
    pub unpadded_vocab: u64,
    /// Placeholder token an image's features replace (0: none declared).
    pub image_token_id: u64,
}

impl Inkling2Spec {
    /// Layer applications of one token.
    pub fn apps(&self, n_layers: u64) -> u64 {
        crate::verified::ik_apps(n_layers, self.loop_start, self.loop_end, self.passes)
    }
}

/// Geometry of a Qwen4 MoE decoder beyond the common fields (`text_config` of its `config.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Spec {
    /// Residual streams of the hyper-connections and the rank of their input mixer.
    pub hc_count: u64,
    pub hc_lowrank: u64,
    /// Decoder layers with a per-layer n-gram embedding, one-indexed as in the config (`[2]` is
    /// the second layer, index 1).
    pub ple_layer_ids: Vec<u64>,
    /// Width of one PLE module's concatenated n-gram heads (the config's default: `hidden`).
    pub ple_embed_dim: u64,
    /// Taps of the PLE module's dilated depthwise convolution.
    pub ple_conv_kernel_size: u64,
    /// Largest n-gram order and hashed heads per order.
    pub ngram_size: u64,
    pub heads_per_ngram: u64,
    pub ngram_vocab_size_base: u64,
    pub make_ngram_vocab_size_divisible_by: u64,
    /// Checkpoint shards of each PLE n-gram embedding table.
    pub split_ngram_parts: u64,
    /// Seed of the per-layer n-gram hash multipliers.
    pub seed: u64,
    /// QSA token indexer of the full-attention layers.
    pub indexer_n_heads: u64,
    pub indexer_kv_heads: u64,
    pub indexer_head_dim: u64,
    pub indexer_budget: u64,
    pub indexer_compress_ratio: u64,
    /// The linear-attention output gate is a sigmoid (`output_gate_type: "sigmoid"`; otherwise
    /// the config's `hidden_act`).
    pub output_gate_sigmoid: bool,
    /// Multi-token-prediction layers and their rotary base.
    pub mtp_num_hidden_layers: u64,
    pub mtp_rope_theta: f64,
    /// Placeholder and delimiter tokens of images and videos (-1: none declared).
    pub image_token_id: i32,
    pub video_token_id: i32,
    pub vision_start_token_id: i32,
    pub vision_end_token_id: i32,
}

/// Geometry of a Muse Glimmer ViT-G/14 perception encoder (`vision_config` of `config.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerVisionSpec {
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_attention_heads: u64,
    pub num_hidden_layers: u64,
    pub patch_size: u64,
    pub patch_temporal: u64,
    pub merge_size: u64,
    pub pos_emb_height: u64,
    pub pos_emb_width: u64,
    pub use_ij_pos_encoding: bool,
    pub video_compression_ratio: u64,
    pub layer_norm_eps: f64,
    pub rope_theta: f64,
    pub layer_types: Vec<String>,
}

/// Geometry of a Muse Glimmer decoder and multimodal projector (`config.json`).
///
/// Exact `modeling_muse_glimmer.py` numerics:
/// - Token embeddings are RMS-normalised after lookup.
/// - All four per-layer norms multiply by `(1 + weight)`; the final norm uses `weight` alone.
/// - Q and K are RMS-normalised without weights, then Q is multiplied by `qk_scale_factor` (`3.87`).
/// - Attention output is multiplied by `sigmoid(gate_proj(x))` before `o_proj`.
/// - Sliding layers (`2048` tokens) use RoPE; full layers use NoPE (`layer_rope_theta == 0`).
/// - Logits are `cap * tanh(logits * output_multiplier / cap)` (`cap = 20.0`).
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerSpec {
    pub sliding_window: u64,
    pub max_position_embeddings: u64,
    /// Per-layer RoPE base (`> 0.0` on sliding layers, `0.0` on NoPE global layers).
    pub layer_rope_theta: Vec<f64>,
    pub qk_scale_factor: f64,
    pub post_norm_eps: f64,
    pub output_multiplier: f64,
    pub final_logit_softcapping: f64,
    pub bos_token_id: i32,
    pub pad_token_id: i32,
    pub image_token_id: i32,
    pub video_token_id: i32,
    pub out_hidden_size: u64,
    pub projector_hidden_size: u64,
    pub projector_hidden_act: String,
    pub vision: Option<MuseGlimmerVisionSpec>,
}

impl MuseGlimmerSpec {
    pub fn layer_uses_rope(&self, layer: usize) -> bool {
        self.layer_rope_theta.get(layer).copied().unwrap_or(0.0) > 0.0
    }

    /// Per-layer RMSNorms (`input`, `post_attention`, `pre_feedforward`, `post_feedforward`) use
    /// centered `(1 + weight)` scaling.
    pub const fn layer_norm_plus1(&self) -> bool {
        true
    }

    /// Final decoder RMSNorm (`model.language_model.norm.weight`) uses plain `weight` scaling.
    pub const fn final_norm_plus1(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    pub family: ModelFamily,
    pub architecture: String,
    pub model_type: String,
    pub hidden: u64,
    pub intermediate: u64,
    pub vocab: u64,
    pub n_layers: u64,
    pub n_heads: u64,
    pub n_kv_heads: u64,
    pub head_dim: u64,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub rotary_dim: u64,
    /// The configuration itself asks for YaRN positions (`rope_type: yarn`).
    pub rope_yarn: Option<crate::engine::rope::Yarn>,
    /// The context the configuration states (`max_position_embeddings`, else `model_max_length`).
    pub stated_ctx: Option<u64>,
    pub tie_word_embeddings: bool,
    pub text_prefix: String,
    pub attn_gate: bool,
    pub norm_plus1: bool,
    pub eos_token_ids: Vec<i32>,
    pub layer_types: Vec<String>,
    // Qwen3.5 / 3.6 / 3.8 Gated DeltaNet fields (0 when absent)
    pub gdn_k_heads: u64,
    pub gdn_v_heads: u64,
    pub gdn_k_dim: u64,
    pub gdn_v_dim: u64,
    pub gdn_conv_k: u64,
    // MoE fields (0 when dense)
    pub n_experts: u64,
    pub experts_per_tok: u64,
    pub moe_intermediate: u64,
    /// Width of the shared expert (`shared_expert_intermediate_size`; `0`: none). A Qwen3.5 MoE
    /// config without the field has one as wide as a routed expert; a Qwen3 MoE config without
    /// it has none.
    pub shared_expert_intermediate: u64,
    /// The router's top-K weights are renormalised over the K (`norm_topk_prob`).
    pub norm_topk_prob: bool,
    // Multimodal / FP8 flags
    pub has_vision: bool,
    pub fp8_quantized: bool,
    /// [fp8] Run precision chosen at load (not a checkpoint property): the projection and MLP
    /// matrices are per-output-channel `fp8_143` on the device (`engine/fp8_graph.rs`).
    pub fp8_weights: bool,
    /// [lbf16] Run precision chosen at load (not a checkpoint property): dense projection and
    /// MLP matrices are stored losslessly compressed (`LBF16-4E` v7) in HBM and decompressed
    /// bit-exact on the TPCs (`engine/lbf16/`).
    pub lbf16_weights: bool,
    /// [fp8] The sites (`L3_h2`) of an FP8 load whose matrices stay in BF16, as the activation
    /// table says. `h2` stands for the whole feed-forward block, `me` for the routed experts.
    pub bf16_sites: std::collections::BTreeSet<String>,
    /// [fp8] Routed MoE experts run as per-output-channel `fp8_143` (Wave MME or `moe_hf8`).
    /// Set under `--precision fp8` (alongside `fp8_weights = true`) and under
    /// `--precision hybrid-moe-fp8` (`fp8_weights = false`, dense projections stay BF16).
    pub fp8_moe_experts: bool,
    /// Run precision of the readout matrix chosen at load (not a checkpoint property): BF16, or
    /// the opt-in `fp8_143` codes (`engine/lm_head.rs`).
    pub lm_head: crate::engine::lm_head::LmHeadPrecision,
    /// [moe] Run form chosen at load: the routed experts run through the vendor expert-select
    /// node on stacked BF16 expert tensors instead of the dense-masked wide MLP (`engine/moe.rs`).
    pub moe_routed: bool,
    /// [moe] The graph is one a Direct engine lowers: its routed experts are one node of
    /// `engine/direct_experts.rs`, not the vendor's.
    pub direct_experts: bool,
    /// The graph is one a Direct engine lowers, and its recurrent layers keep their state per chunk of
    /// 64 positions in this many slots (`engine/direct_gdn.rs`), 0: per step, as the vendor's do.
    pub chunk_slots: u64,
    /// [moe] Routed-expert slot cache chosen at load (`--moe-cache-mb`, `engine/moe_slots.rs`):
    /// the default (`MoeSlots::default()`) keeps every expert on the card.
    pub moe_slots: MoeSlots,
    /// [moe] Mixed-precision AutoRound/GPTQ checkpoint configuration (`quantization_config`), if
    /// present in `config.json` (`engine/moe_autoround.rs`).
    pub autoround: Option<crate::engine::moe_autoround::AutoRoundConfig>,
    /// [moe] Verified mixed-precision AutoRound HBM and hot-slot plan chosen at load
    /// (`engine/moe_autoround.rs`). `None` for non-AutoRound checkpoints.
    pub autoround_plan: Option<crate::engine::moe_autoround::ArPlan>,
    /// [kv8] Element type of the trunk's K/V caches, chosen at load (`--kv-cache`; not a
    /// checkpoint property): FP8 caches go with the `-DKV8` attention kernels and a scale table
    /// (`core/kv_cache.rs`, `engine/kv8.rs`).
    pub kv_dtype: crate::verified::KvDtype,
    /// The load keeps BF16 values (`--kv-cache bf16`) where Direct Qwen3 and Muse Glimmer may keep
    /// FP8 ones with FP8 weights.
    pub bf16_values: bool,
    /// The load keeps FP8 values beside BF16 keys (`--kv-cache bf16-fp8`) on Direct Qwen4, which keeps
    /// BF16 ones where nobody asks.
    pub fp8_values: bool,
    pub gemma4: Option<Gemma4Spec>,
    pub inkling2: Option<Inkling2Spec>,
    pub qwen4: Option<Qwen4Spec>,
    pub muse_glimmer: Option<MuseGlimmerSpec>,
    /// Model produces fixed-size sequence embeddings instead of next-token logits.
    pub is_embedding: bool,
    /// Sequence pooling mode for embedding checkpoints (`Last` by default).
    pub pooling: PoolingType,
}

/// [moe] Where the routed experts of a MoE trunk live (`engine/moe_slots.rs`): the verified plan
/// (`verified/moe_slots.bend`; `MsAll` keeps every expert on the card). A spilled trunk layer
/// holds only its slots in its stacked expert tensors and the rest in host memory: its decode
/// passes run a slot gate (`gaudium_moe_slot_gate`) that writes up to `gate_ids` expert ids for
/// the host, and its prefill reads the experts in no slot from a staging tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeSlots {
    pub plan: crate::verified::MsPlan,
    pub gate_ids: u64,
    /// Rows of the widest pass the plan holds slots for: a wider gated pass is refused when its
    /// graph is built (its experts might not fit the slots at once).
    pub rows: u64,
    /// The packed layers of a load that keeps some layers' experts as FP8 codes on the card
    /// (`engine/moe_pack.rs`). With spilled layers every layer is packed: their slots hold codes.
    pub pack: crate::verified::MpPlan,
    /// BF16 slots of each packed layer that keep experts expanded between passes (`0`: none), and
    /// the rows of the widest pass they hold.
    pub hot: u64,
    pub hot_rows: u64,
}

impl Default for MoeSlots {
    fn default() -> Self {
        Self {
            plan: crate::verified::MsPlan::MsAll,
            gate_ids: 0,
            rows: 0,
            pack: crate::verified::MpPlan::MpPlain,
            hot: 0,
            hot_rows: 0,
        }
    }
}

impl MoeSlots {
    /// Slots of trunk layer `l` of a model of `n_layers` layers and `n_experts` experts
    /// (`ms_layer_slots`).
    pub fn layer_slots(&self, l: u64, n_layers: u64, n_experts: u64) -> u64 {
        crate::verified::ms_layer_slots(self.plan, l, n_layers, n_experts)
    }

    /// The slots of a spilled layer and the staged experts of its prefill (`None`: nothing
    /// spills).
    pub fn spill(&self, n_experts: u64) -> Option<(u64, u64)> {
        let x = crate::verified::ms_stage_count(self.plan, n_experts);
        (x > 0).then(|| (crate::verified::ms_spill_slots(self.plan, n_experts), x))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecError {
    Io(String),
    Json(JsonError),
    Unsupported(String),
    InvalidDims(String),
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(m) => write!(f, "model_spec io: {m}"),
            Self::Json(e) => write!(f, "model_spec {e}"),
            Self::Unsupported(m) => write!(f, "model_spec unsupported: {m}"),
            Self::InvalidDims(m) => write!(f, "model_spec invalid dims: {m}"),
        }
    }
}

impl std::error::Error for SpecError {}

impl From<JsonError> for SpecError {
    fn from(e: JsonError) -> Self {
        Self::Json(e)
    }
}

fn u64_field(v: &JsonValue, key: &str) -> u64 {
    v.get(key).and_then(JsonValue::as_u64).unwrap_or(0)
}

fn f64_field(v: &JsonValue, key: &str, default: f64) -> f64 {
    v.get(key).and_then(JsonValue::as_f64).unwrap_or(default)
}

fn bool_field(v: &JsonValue, key: &str, default: bool) -> bool {
    v.get(key).and_then(JsonValue::as_bool).unwrap_or(default)
}

fn i32_field(v: &JsonValue, key: &str) -> i32 {
    v.get(key).and_then(JsonValue::as_i64).map_or(-1, |x| x as i32)
}

fn str_field<'a>(v: &'a JsonValue, key: &str) -> &'a str {
    v.get(key).and_then(JsonValue::as_str).unwrap_or("")
}

/// The YaRN settings of a text configuration (`rope_parameters`, in older files `rope_scaling`).
/// A form of scaling this build has no positions for is refused: run without it, the model would
/// answer with the wrong positions.
fn own_yarn(tc: &JsonValue, stated_ctx: Option<u64>) -> Result<Option<crate::engine::rope::Yarn>, SpecError> {
    for key in ["rope_parameters", "rope_scaling"] {
        let Some(r) = tc.get(key).filter(|r| r.as_object().is_some()) else { continue };
        let kind = match str_field(r, "rope_type") {
            "" => str_field(r, "type"),
            t => t,
        };
        match kind {
            "" | "default" | "mrope" => {}
            "yarn" => {
                let factor = r
                    .get("factor")
                    .and_then(JsonValue::as_f64)
                    .filter(|f| f.is_finite() && *f >= 1.0)
                    .ok_or_else(|| SpecError::Unsupported(format!("{key}: yarn without a factor of at least 1")))?;
                let original = match u64_field(r, "original_max_position_embeddings") {
                    // the files that name none state the extended context
                    0 => stated_ctx.map(|n| (n as f64 / factor).round() as u64).ok_or_else(|| {
                        SpecError::Unsupported(format!("{key}: yarn without original_max_position_embeddings"))
                    })?,
                    n => n,
                };
                let mut y = crate::engine::rope::Yarn::new(factor, original);
                y.beta_fast = f64_field(r, "beta_fast", y.beta_fast);
                y.beta_slow = f64_field(r, "beta_slow", y.beta_slow);
                y.magnitude = r.get("attention_factor").and_then(JsonValue::as_f64);
                return Ok(Some(y));
            }
            other => {
                return Err(SpecError::Unsupported(format!(
                    "{key}: rope_type '{other}' (default and yarn positions are supported)"
                )))
            }
        }
    }
    Ok(None)
}

impl ModelSpec {
    pub fn from_config_file(path: impl AsRef<Path>) -> Result<Self, SpecError> {
        let path = path.as_ref();
        let txt = fs::read_to_string(path)
            .map_err(|e| SpecError::Io(format!("{}: {e}", path.display())))?;
        Self::from_config_json(&txt)?.pooled_as(path.parent().unwrap_or(Path::new("")))
    }

    /// This model as the pooling file of its checkpoint `dir` says: with one it is an embedding
    /// model. The file names the mode (`pooling_mode`), or in older ones sets a flag for each.
    // TODO(rusty-bends-overhaul): a mode this engine does not pool is refused, never replaced.
    pub fn pooled_as(mut self, dir: &Path) -> Result<Self, SpecError> {
        let read = || parse_json(&fs::read_to_string(dir.join("1_Pooling/config.json")).ok()?).ok();
        let Some(file) = (!self.is_embedding).then(read).flatten() else { return Ok(self) };
        self.is_embedding = true;
        self.pooling = match file.get("pooling_mode").and_then(JsonValue::as_str) {
            Some(mode) => PoolingType::parse(mode)
                .ok_or_else(|| SpecError::Unsupported(format!("1_Pooling/config.json: pooling_mode '{mode}' (lasttoken, mean and cls are supported)")))?,
            None if bool_field(&file, "pooling_mode_mean_tokens", false) => PoolingType::Mean,
            None if bool_field(&file, "pooling_mode_cls_token", false) => PoolingType::Cls,
            None => PoolingType::Last,
        };
        Ok(self)
    }

    pub fn from_config_json(text: &str) -> Result<Self, SpecError> {
        let root = parse_json(text)?;
        let tc = root.get("text_config").unwrap_or(&root);

        let architecture = root
            .get("architectures")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let model_type = str_field(&root, "model_type").to_owned();
        let text_model_type = str_field(tc, "model_type");

        let family = if architecture.contains("Inkling2")
            || model_type.starts_with("inkling2")
            || text_model_type.starts_with("inkling2")
        {
            ModelFamily::Inkling2
        } else if architecture.contains("MuseGlimmer")
            || model_type == "muse_glimmer"
            || text_model_type == "muse_glimmer_text"
        {
            ModelFamily::MuseGlimmer
        } else if architecture.contains("Gemma4Assistant") || model_type == "gemma4_assistant" {
            ModelFamily::Gemma4Assistant
        } else if architecture.contains("Gemma4")
            || model_type.starts_with("gemma4")
            || text_model_type.starts_with("gemma4")
        {
            ModelFamily::Gemma4
        } else if architecture.contains("Qwen4Moe")
            || architecture.contains("Qwen4Exp")
            || model_type == "qwen4_moe"
            || text_model_type == "qwen4_moe_text"
            || model_type == "qwen4_exp"
            || text_model_type == "qwen4_exp_text"
        {
            ModelFamily::Qwen4Moe
        } else if architecture.contains("Qwen3_5Moe")
            || text_model_type == "qwen3_5_moe_text"
            || model_type == "qwen3_5_moe"
        {
            ModelFamily::Qwen35Moe
        } else if architecture.contains("Qwen3Moe")
            || model_type == "qwen3_moe"
            || text_model_type == "qwen3_moe"
        {
            ModelFamily::Qwen3Moe
        } else if u64_field(tc, "num_experts") > 0 {
            // an unnamed MoE checkpoint: the hybrid trunk declares linear-attention heads
            if u64_field(tc, "linear_num_key_heads") > 0 {
                ModelFamily::Qwen35Moe
            } else {
                ModelFamily::Qwen3Moe
            }
        } else if architecture.contains("Qwen3_5")
            || text_model_type == "qwen3_5_text"
            || u64_field(tc, "linear_num_key_heads") > 0
        {
            ModelFamily::Qwen35Dense
        } else if architecture.contains("Qwen3")
            || model_type == "qwen3"
            || model_type == "qwen3vl"
            || model_type == "qwen3_vl"
        {
            ModelFamily::Qwen3
        } else {
            return Err(SpecError::Unsupported(format!(
                "unrecognized architecture='{architecture}', model_type='{model_type}'"
            )));
        };

        let hidden = u64_field(tc, "hidden_size");
        let intermediate = u64_field(tc, "intermediate_size");
        let vocab = u64_field(tc, "vocab_size");
        let n_layers = u64_field(tc, "num_hidden_layers");
        let n_heads = u64_field(tc, "num_attention_heads");
        let n_kv_heads = u64_field(tc, "num_key_value_heads");
        let head_dim = {
            let d = u64_field(tc, "head_dim");
            if d > 0 {
                d
            } else {
                hidden.checked_div(n_heads).unwrap_or(0)
            }
        };
        let rms_eps = f64_field(tc, "rms_norm_eps", 1e-6);
        let rope_theta = tc
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(JsonValue::as_f64)
            .unwrap_or_else(|| f64_field(tc, "rope_theta", 1_000_000.0));
        let partial_rotary_factor = tc
            .get("rope_parameters")
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .and_then(JsonValue::as_f64)
            .unwrap_or_else(|| f64_field(tc, "partial_rotary_factor", 1.0));
        let rotary_dim = ((head_dim as f64) * partial_rotary_factor).round() as u64;
        let stated_ctx = ["max_position_embeddings", "model_max_length"]
            .iter()
            .find_map(|k| tc.get(k).and_then(JsonValue::as_u64).filter(|&n| n > 0));
        let rope_yarn = match family {
            ModelFamily::Qwen3
            | ModelFamily::Qwen3Moe
            | ModelFamily::Qwen35Dense
            | ModelFamily::Qwen35Moe
            | ModelFamily::Qwen4Moe => own_yarn(tc, stated_ctx)?,
            // their engines read their own rotary fields
            _ => None,
        };
        let tie_word_embeddings = bool_field(
            &root,
            "tie_word_embeddings",
            bool_field(tc, "tie_word_embeddings", false),
        );
        let text_prefix = if family == ModelFamily::Inkling2 {
            INKLING2_PREFIX.to_owned()
        } else if root.get("text_config").is_some() {
            "model.language_model.".to_owned()
        } else {
            "model.".to_owned()
        };
        let attn_gate = matches!(
            family,
            ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe | ModelFamily::Qwen4Moe
        );
        let norm_plus1 = matches!(
            family,
            ModelFamily::Qwen35Dense
                | ModelFamily::Qwen35Moe
                | ModelFamily::Qwen4Moe
                | ModelFamily::MuseGlimmer
        );
        let mut eos_token_ids = Vec::new();
        for src in [tc.get("eos_token_id"), root.get("eos_token_id")]
            .into_iter()
            .flatten()
        {
            if let Some(id) = src.as_i64() {
                if !eos_token_ids.contains(&(id as i32)) {
                    eos_token_ids.push(id as i32);
                }
            } else if let Some(arr) = src.as_array() {
                for item in arr {
                    if let Some(id) = item.as_i64() {
                        if !eos_token_ids.contains(&(id as i32)) {
                            eos_token_ids.push(id as i32);
                        }
                    }
                }
            }
        }
        if eos_token_ids.is_empty() && matches!(family, ModelFamily::Qwen3 | ModelFamily::Qwen3Moe) {
            eos_token_ids.extend_from_slice(&[151_645, 151_643]);
        }

        let layer_types: Vec<String> =
            if let Some(local) = tc.get("local_layer_ids").and_then(JsonValue::as_array) {
                // the layers with a sliding window are listed; every other layer is global
                let local: Vec<u64> = local.iter().filter_map(JsonValue::as_u64).collect();
                (0..n_layers)
                    .map(|l| {
                        if local.contains(&l) {
                            "sliding_attention".to_owned()
                        } else {
                            "full_attention".to_owned()
                        }
                    })
                    .collect()
            } else if let Some(arr) = tc.get("layer_types").and_then(JsonValue::as_array) {
                arr.iter()
                    .map(|x| match x.as_str().unwrap_or("") {
                        // a Qwen4 indexed-attention layer is a full-attention layer (with its KV
                        // cache) whose keys a QSA indexer selects from
                        "indexed_attention" => "full_attention".to_owned(),
                        t => t.to_owned(),
                    })
                    .collect()
            } else {
                let interval = u64_field(tc, "full_attention_interval");
                if interval > 0 {
                    (0..n_layers)
                        .map(|l| {
                            if (l + 1) % interval == 0 {
                                "full_attention".to_owned()
                            } else {
                                "linear_attention".to_owned()
                            }
                        })
                        .collect()
                } else {
                    vec!["full_attention".to_owned(); n_layers as usize]
                }
            };

        let gdn_k_heads = u64_field(tc, "linear_num_key_heads");
        let gdn_v_heads = u64_field(tc, "linear_num_value_heads");
        let gdn_k_dim = {
            let v = u64_field(tc, "linear_key_head_dim");
            if v > 0 {
                v
            } else if gdn_k_heads > 0 {
                128
            } else {
                0
            }
        };
        let gdn_v_dim = {
            let v = u64_field(tc, "linear_value_head_dim");
            if v > 0 {
                v
            } else if gdn_v_heads > 0 {
                128
            } else {
                0
            }
        };
        let gdn_conv_k = u64_field(tc, "linear_conv_kernel_dim");

        let mut n_experts = u64_field(tc, "num_experts");
        let experts_per_tok = u64_field(tc, "num_experts_per_tok");
        let mut moe_intermediate = u64_field(tc, "moe_intermediate_size");
        let shared_expert_intermediate = match tc
            .get("shared_expert_intermediate_size")
            .and_then(JsonValue::as_u64)
        {
            Some(v) => v,
            None if family == ModelFamily::Qwen35Moe => moe_intermediate,
            None => 0,
        };
        let norm_topk_prob = bool_field(tc, "norm_topk_prob", true);

        let inkling2 = if family == ModelFamily::Inkling2 {
            n_experts = u64_field(tc, "n_routed_experts");
            moe_intermediate = intermediate;
            let lc = tc.get("loop_config");
            let lf = |key: &str| lc.map_or(0, |v| u64_field(v, key));
            let passes = lf("num_passes").max(1);
            Some(Inkling2Spec {
                loop_start: lf("core_start"),
                loop_end: lf("core_end"),
                passes,
                gate_rank: lf("gate_rank"),
                block: u64_field(tc, "n_layers_per_attn_res_block"),
                d_rel: u64_field(tc, "d_rel"),
                rel_extent: u64_field(tc, "rel_extent"),
                window: u64_field(tc, "sliding_window_size"),
                conv_taps: u64_field(tc, "sconv_kernel_size"),
                log_floor: u64_field(tc, "log_scaling_n_floor"),
                log_alpha: f64_field(tc, "log_scaling_alpha", 0.0),
                qk_clip: f64_field(tc, "qk_l2_clip_threshold", 0.0),
                rel_clip: f64_field(tc, "rel_l2_clip_threshold", 0.0),
                gate_softcap: f64_field(tc, "mlp_gate_softcap", 0.0),
                up_softcap: f64_field(tc, "mlp_up_softcap", 0.0),
                logit_softcap: f64_field(tc, "final_logit_softcapping", 0.0),
                route_scale: f64_field(tc, "route_scale", 1.0),
                unpadded_vocab: {
                    let v = u64_field(tc, "unpadded_vocab_size");
                    if v > 0 {
                        v
                    } else {
                        vocab
                    }
                },
                image_token_id: u64_field(&root, "image_token_id"),
            })
        } else {
            None
        };

        let qwen4 = if family == ModelFamily::Qwen4Moe {
            let mtp = tc.get("mtp");
            let mtp_layers = {
                let v = u64_field(tc, "num_mtp_layers");
                let v = if v > 0 { v } else { u64_field(tc, "mtp_num_hidden_layers") };
                if v > 0 {
                    v
                } else {
                    mtp.map_or(0, |x| u64_field(x, "num_hidden_layers"))
                }
            };
            let or = |key: &str, default: u64| {
                tc.get(key).and_then(JsonValue::as_u64).unwrap_or(default)
            };
            let gate_act = tc
                .get("output_gate_type")
                .and_then(JsonValue::as_str)
                .unwrap_or_else(|| str_field(tc, "hidden_act"));
            let mut ple_layer_ids: Vec<u64> = tc
                .get("ple_layer_ids")
                .and_then(JsonValue::as_array)
                .map(|a| a.iter().filter_map(JsonValue::as_u64).collect())
                .unwrap_or_default();
            ple_layer_ids.sort_unstable();
            ple_layer_ids.dedup();
            Some(Qwen4Spec {
                hc_count: or("hc_count", 4),
                hc_lowrank: or("hc_lowrank", 320),
                ple_layer_ids,
                ple_embed_dim: or("ple_embed_dim", hidden),
                ple_conv_kernel_size: or("ple_conv_kernel_size", 4),
                ngram_size: or("ngram_size", 3),
                heads_per_ngram: or("heads_per_ngram", 8),
                ngram_vocab_size_base: or("ngram_vocab_size_base", 20_000_000),
                make_ngram_vocab_size_divisible_by: or("make_ngram_vocab_size_divisible_by", 128),
                split_ngram_parts: or("split_ngram_parts", 512),
                seed: or("seed", 1234),
                indexer_n_heads: or("indexer_n_heads", 4),
                indexer_kv_heads: or("indexer_kv_heads", 1),
                indexer_head_dim: or("indexer_head_dim", 256),
                indexer_budget: or("indexer_budget", 2048),
                indexer_compress_ratio: or("indexer_compress_ratio", 4),
                output_gate_sigmoid: gate_act == "sigmoid",
                mtp_num_hidden_layers: mtp_layers,
                mtp_rope_theta: mtp
                    .and_then(|x| x.get("rope_theta"))
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(rope_theta),
                image_token_id: i32_field(&root, "image_token_id"),
                video_token_id: i32_field(&root, "video_token_id"),
                vision_start_token_id: i32_field(&root, "vision_start_token_id"),
                vision_end_token_id: i32_field(&root, "vision_end_token_id"),
            })
        } else {
            None
        };

        let muse_glimmer = if family == ModelFamily::MuseGlimmer {
            let layer_rope_theta: Vec<f64> = tc
                .get("layer_rope_theta")
                .and_then(JsonValue::as_array)
                .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect())
                .unwrap_or_else(|| {
                    layer_types
                        .iter()
                        .map(|t| if t == "sliding_attention" { rope_theta } else { 0.0 })
                        .collect()
                });
            let vision = root
                .get("vision_config")
                .filter(|v| v.as_object().is_some())
                .map(|vc| MuseGlimmerVisionSpec {
                    hidden_size: u64_field(vc, "hidden_size"),
                    intermediate_size: u64_field(vc, "intermediate_size"),
                    num_attention_heads: u64_field(vc, "num_attention_heads"),
                    num_hidden_layers: u64_field(vc, "num_hidden_layers"),
                    patch_size: u64_field(vc, "patch_size"),
                    patch_temporal: u64_field(vc, "patch_temporal").max(1),
                    merge_size: u64_field(vc, "merge_size").max(1),
                    pos_emb_height: u64_field(vc, "pos_emb_height"),
                    pos_emb_width: u64_field(vc, "pos_emb_width"),
                    use_ij_pos_encoding: bool_field(vc, "use_ij_pos_encoding", false),
                    video_compression_ratio: u64_field(vc, "video_compression_ratio").max(1),
                    layer_norm_eps: f64_field(vc, "layer_norm_eps", 1e-5),
                    rope_theta: vc
                        .get("rope_parameters")
                        .and_then(|rp| rp.get("rope_theta"))
                        .and_then(JsonValue::as_f64)
                        .unwrap_or_else(|| f64_field(vc, "rope_theta", 10_000.0)),
                    layer_types: vc
                        .get("layer_types")
                        .and_then(JsonValue::as_array)
                        .map(|a| {
                            a.iter()
                                .map(|x| x.as_str().unwrap_or("").to_owned())
                                .collect()
                        })
                        .unwrap_or_default(),
                });
            Some(MuseGlimmerSpec {
                sliding_window: u64_field(tc, "sliding_window"),
                max_position_embeddings: u64_field(tc, "max_position_embeddings"),
                layer_rope_theta,
                qk_scale_factor: f64_field(tc, "qk_scale_factor", 1.0),
                post_norm_eps: f64_field(tc, "post_norm_eps", 1e-8),
                output_multiplier: f64_field(tc, "output_multiplier", 1.0),
                final_logit_softcapping: f64_field(tc, "final_logit_softcapping", 0.0),
                bos_token_id: i32_field(tc, "bos_token_id"),
                pad_token_id: i32_field(tc, "pad_token_id"),
                image_token_id: i32_field(&root, "image_token_id"),
                video_token_id: i32_field(&root, "video_token_id"),
                out_hidden_size: u64_field(&root, "out_hidden_size"),
                projector_hidden_size: u64_field(&root, "projector_hidden_size"),
                projector_hidden_act: str_field(&root, "projector_hidden_act").to_owned(),
                vision,
            })
        } else {
            None
        };

        let has_vision = root
            .get("vision_config")
            .and_then(JsonValue::as_object)
            .is_some();
        let autoround = crate::engine::moe_autoround::AutoRoundConfig::from_config_root(&root)
            .map_err(SpecError::Unsupported)?;
        // (an Inkling 2 or AutoRound/GPTQ checkpoint declares its sub-byte / integer expert
        // matrices here; those are not block-FP8 checkpoints in this sense)
        let fp8_quantized = family != ModelFamily::Inkling2
            && autoround.is_none()
            && root
                .get("quantization_config")
                .and_then(JsonValue::as_object)
                .is_some();

        let gemma4 = if matches!(family, ModelFamily::Gemma4 | ModelFamily::Gemma4Assistant) {
            let rp = tc.get("rope_parameters");
            let srp = rp.and_then(|x| x.get("sliding_attention"));
            let grp = rp.and_then(|x| x.get("full_attention"));
            let g_dh = {
                let v = u64_field(tc, "global_head_dim");
                if v > 0 {
                    v
                } else {
                    head_dim
                }
            };
            let g_nkv = {
                let v = u64_field(tc, "num_global_key_value_heads");
                if v > 0 {
                    v
                } else {
                    n_kv_heads
                }
            };
            let vc = root.get("vision_config");
            let ac = root.get("audio_config").filter(|v| v.as_object().is_some());
            Some(Gemma4Spec {
                unified: architecture.contains("Unified"),
                sliding_window: u64_field(tc, "sliding_window"),
                global_head_dim: g_dh,
                global_kv_heads: g_nkv,
                k_eq_v: bool_field(tc, "attention_k_eq_v", false),
                softcap: f64_field(tc, "final_logit_softcapping", 0.0),
                ple_dim: u64_field(tc, "hidden_size_per_layer_input"),
                ple_vocab: u64_field(tc, "vocab_size_per_layer_input"),
                kv_shared: u64_field(tc, "num_kv_shared_layers"),
                double_wide_mlp: bool_field(tc, "use_double_wide_mlp", false),
                s_theta: srp
                    .map(|x| f64_field(x, "rope_theta", 10_000.0))
                    .unwrap_or(10_000.0),
                g_theta: grp
                    .map(|x| f64_field(x, "rope_theta", 1_000_000.0))
                    .unwrap_or(1_000_000.0),
                s_rope_type: srp
                    .map(|x| str_field(x, "rope_type"))
                    .unwrap_or("default")
                    .to_owned(),
                g_rope_type: grp
                    .map(|x| str_field(x, "rope_type"))
                    .unwrap_or("default")
                    .to_owned(),
                s_partial: srp
                    .map(|x| f64_field(x, "partial_rotary_factor", 1.0))
                    .unwrap_or(1.0),
                g_partial: grp
                    .map(|x| f64_field(x, "partial_rotary_factor", 1.0))
                    .unwrap_or(1.0),
                has_audio: ac.is_some(),
                a_left: ac
                    .map(|x| u64_field(x, "attention_context_left"))
                    .unwrap_or(0),
                a_right: ac
                    .map(|x| u64_field(x, "attention_context_right"))
                    .unwrap_or(0),
                v_heads: vc.map(|x| u64_field(x, "num_attention_heads")).unwrap_or(0),
                v_head_dim: vc.map(|x| u64_field(x, "head_dim")).unwrap_or(0),
                v_hidden: vc.map(|x| u64_field(x, "hidden_size")).unwrap_or(0),
                bidirectional_vision: tc.get("use_bidirectional_attention").and_then(JsonValue::as_str)
                    == Some("vision"),
                pad_id: tc
                    .get("pad_token_id")
                    .or_else(|| root.get("pad_token_id"))
                    .and_then(JsonValue::as_i64)
                    .map_or(0, |v| v as i32),
                audio_token_id: root
                    .get("audio_token_id")
                    .and_then(JsonValue::as_i64)
                    .map_or(-1, |v| v as i32),
            })
        } else {
            None
        };

        let is_embedding = bool_field(
            &root,
            "gaudium_embedding",
            architecture.contains("Embedding"),
        );
        let pooling = root
            .get("gaudium_pooling")
            .and_then(JsonValue::as_str)
            .and_then(PoolingType::parse)
            .unwrap_or(PoolingType::Last);

        let spec = Self {
            family,
            architecture,
            model_type,
            hidden,
            intermediate,
            vocab,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            rms_eps,
            rope_theta,
            rotary_dim,
            rope_yarn,
            stated_ctx,
            tie_word_embeddings,
            text_prefix,
            attn_gate,
            norm_plus1,
            eos_token_ids,
            layer_types,
            gdn_k_heads,
            gdn_v_heads,
            gdn_k_dim,
            gdn_v_dim,
            gdn_conv_k,
            n_experts,
            experts_per_tok,
            moe_intermediate,
            shared_expert_intermediate,
            norm_topk_prob,
            has_vision,
            fp8_quantized,
            fp8_weights: false,
            lbf16_weights: false,
            bf16_sites: Default::default(),
            fp8_moe_experts: false,
            lm_head: crate::engine::lm_head::LmHeadPrecision::Bf16,
            moe_routed: false,
            direct_experts: false,
            chunk_slots: 0,
            moe_slots: MoeSlots::default(),
            autoround,
            autoround_plan: None,
            kv_dtype: crate::verified::KvDtype::KvBf16,
            bf16_values: false,
            fp8_values: false,
            gemma4,
            inkling2,
            qwen4,
            muse_glimmer,
            is_embedding,
            pooling,
        };
        Ok(spec)
    }

    /// Validates all kernel-baked dimensions against the verified Bend 2 guards (`core::shapes`,
    /// `core::gemma4` & `core::qwen4`).
    pub fn validate(&self) -> Result<(), SpecError> {
        match self.family {
            ModelFamily::Qwen3 => {
                validate_hidden(self.hidden, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gqa(self.n_heads, self.n_kv_heads, self.head_dim)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
            }
            ModelFamily::Qwen35Dense => {
                validate_hidden(self.hidden, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gqa(self.n_heads, self.n_kv_heads, self.head_dim)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                if self.gdn_k_heads > 0 {
                    validate_gdn(self.gdn_k_heads, self.gdn_v_heads, self.gdn_conv_k)
                        .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                }
            }
            ModelFamily::Qwen35Moe => {
                validate_hidden(self.hidden, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gqa(self.n_heads, self.n_kv_heads, self.head_dim)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                if self.gdn_k_heads > 0 {
                    validate_gdn(self.gdn_k_heads, self.gdn_v_heads, self.gdn_conv_k)
                        .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                }
                validate_moe(self.n_experts, self.experts_per_tok, self.moe_intermediate)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_moe_shared(self.shared_expert_intermediate).map_err(SpecError::InvalidDims)?;
            }
            ModelFamily::Qwen3Moe => {
                validate_hidden(self.hidden, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gqa(self.n_heads, self.n_kv_heads, self.head_dim)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_moe(self.n_experts, self.experts_per_tok, self.moe_intermediate)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_moe_shared(self.shared_expert_intermediate).map_err(SpecError::InvalidDims)?;
            }
            ModelFamily::Qwen4Moe => {
                let q4 = self
                    .qwen4
                    .as_ref()
                    .ok_or_else(|| SpecError::InvalidDims("Qwen4 spec without its geometry".into()))?;
                validate_hidden(self.hidden, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gqa(self.n_heads, self.n_kv_heads, self.head_dim)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                if self.gdn_k_heads > 0 {
                    validate_gdn(self.gdn_k_heads, self.gdn_v_heads, self.gdn_conv_k)
                        .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                }
                // (a `qwen4_exp` checkpoint may have a dense MLP)
                if self.is_moe() {
                    validate_moe(self.n_experts, self.experts_per_tok, self.moe_intermediate)
                        .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                    validate_moe_shared(self.shared_expert_intermediate).map_err(SpecError::InvalidDims)?;
                }
                validate_q4_hc(q4.hc_count, q4.hc_lowrank, self.hidden).map_err(SpecError::InvalidDims)?;
                if !q4.ple_layer_ids.is_empty() {
                    validate_q4_ple(
                        q4.ple_embed_dim,
                        q4.ngram_size,
                        q4.heads_per_ngram,
                        q4.ple_conv_kernel_size,
                    )
                    .map_err(SpecError::InvalidDims)?;
                    for &ple_id in &q4.ple_layer_ids {
                        crate::core::qwen4::validate_q4_ple_layer_id(ple_id, self.n_layers)
                            .map_err(SpecError::InvalidDims)?;
                    }
                }
                validate_q4_qsa(
                    q4.indexer_n_heads,
                    q4.indexer_kv_heads,
                    q4.indexer_head_dim,
                    self.rotary_dim,
                    q4.indexer_budget,
                    q4.indexer_compress_ratio,
                )
                .map_err(SpecError::InvalidDims)?;
            }
            ModelFamily::Gemma4 => {
                let g4 = self
                    .gemma4
                    .as_ref()
                    .ok_or_else(|| SpecError::InvalidDims("missing gemma4 spec".into()))?;
                validate_hidden(self.hidden, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                let s_pairs =
                    Gemma4Rope::rotated_pairs(&g4.s_rope_type, g4.s_partial, self.head_dim);
                let g_pairs =
                    Gemma4Rope::rotated_pairs(&g4.g_rope_type, g4.g_partial, g4.global_head_dim);
                validate_gemma4_heads(
                    "sliding",
                    self.n_heads,
                    self.n_kv_heads,
                    self.head_dim,
                    s_pairs,
                )
                .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gemma4_heads(
                    "global",
                    self.n_heads,
                    g4.global_kv_heads,
                    g4.global_head_dim,
                    g_pairs,
                )
                .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gemma4_ple(g4.ple_dim, g4.ple_vocab, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gemma4_kv_share(self.n_layers, g4.kv_shared)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                if g4.has_audio && !g4.unified {
                    validate_gemma4_audio_ctx(g4.a_left, g4.a_right)
                        .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                }
                if self.has_vision && !g4.unified {
                    validate_gemma4_vision_heads(g4.v_heads, g4.v_head_dim, g4.v_hidden)
                        .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                }
            }
            ModelFamily::Gemma4Assistant => {
                validate_hidden(self.hidden, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
            }
            ModelFamily::Inkling2 => {
                // the family has a shape guard of its own (`verified/inkling2.bend`)
                let ik = self.inkling2.as_ref().ok_or_else(|| {
                    SpecError::InvalidDims("Inkling 2 spec without its geometry".into())
                })?;
                crate::core::inkling2::validate_inkling2(self, ik)
                    .map_err(SpecError::InvalidDims)?;
            }
            ModelFamily::MuseGlimmer => {
                // TODO(rusty-bends-overhaul): prove Muse Glimmer shape, SWA/NoPE layer schedule,
                // and projector/vision geometry invariants when re-enabling Bend.
                let mg = self.muse_glimmer.as_ref().ok_or_else(|| {
                    SpecError::InvalidDims("Muse Glimmer spec without its geometry".into())
                })?;
                // TODO(rusty-bends-overhaul): extend verified hidden_dims_valid beyond the legacy
                // 6144 hidden cap and 128-aligned vocab cap (Muse Glimmer 1.5 uses hidden=6656,
                // vocab=202048 which is 64-aligned).
                if self.hidden == 0 || !self.hidden.is_multiple_of(256) {
                    return Err(SpecError::InvalidDims(format!(
                        "Muse Glimmer hidden_size={} must be a positive multiple of 256",
                        self.hidden
                    )));
                }
                if self.vocab == 0 || !self.vocab.is_multiple_of(64) {
                    return Err(SpecError::InvalidDims(format!(
                        "Muse Glimmer vocab_size={} must be a positive multiple of 64",
                        self.vocab
                    )));
                }
                validate_gqa(self.n_heads, self.n_kv_heads, self.head_dim)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                if self.intermediate == 0 || !self.intermediate.is_multiple_of(128) {
                    return Err(SpecError::InvalidDims(format!(
                        "Muse Glimmer intermediate_size={} must be a positive multiple of 128",
                        self.intermediate
                    )));
                }
                if self.layer_types.len() != self.n_layers as usize
                    || mg.layer_rope_theta.len() != self.n_layers as usize
                {
                    return Err(SpecError::InvalidDims(
                        "Muse Glimmer layer_types / layer_rope_theta length mismatch".into(),
                    ));
                }
                if mg.sliding_window == 0 {
                    return Err(SpecError::InvalidDims("Muse Glimmer sliding_window must be > 0".into()));
                }
                for (l, (lt, &theta)) in self
                    .layer_types
                    .iter()
                    .zip(mg.layer_rope_theta.iter())
                    .enumerate()
                {
                    match lt.as_str() {
                        "sliding_attention" if theta > 0.0 => {}
                        "full_attention" if theta == 0.0 => {}
                        other => {
                            return Err(SpecError::InvalidDims(format!(
                                "Muse Glimmer layer {l}: unsupported layer_type={other:?} with layer_rope_theta={theta}"
                            )));
                        }
                    }
                }
                if !(mg.qk_scale_factor > 0.0
                    && mg.output_multiplier > 0.0
                    && mg.final_logit_softcapping >= 0.0
                    && mg.post_norm_eps > 0.0
                    && self.rms_eps > 0.0)
                {
                    return Err(SpecError::InvalidDims(
                        "Muse Glimmer scaling / softcap parameters out of range".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn n_full_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|t| t.as_str() == "full_attention")
            .count()
    }

    pub fn n_linear_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|t| t.as_str() == "linear_attention")
            .count()
    }

    /// What this checkpoint and its model's card say about positions (`engine/rope.rs`).
    pub fn rope_facts(&self) -> crate::engine::rope::RopeFacts {
        crate::engine::rope::RopeFacts {
            theta: self.rope_theta,
            dim: self.rotary_dim as usize,
            own_yarn: self.rope_yarn,
            card: crate::engine::rope::card_extension(self.family, self.stated_ctx),
            stated: self.stated_ctx,
        }
    }

    /// The frequencies every position of the checkpoint takes unless a load extends it.
    pub fn own_rope(&self) -> crate::engine::rope::Rope {
        use crate::engine::rope::Rope;
        match &self.rope_yarn {
            Some(y) => Rope::yarn(self.rope_theta, self.rotary_dim as usize, y),
            None => Rope::native(self.rope_theta, self.rotary_dim as usize),
        }
    }

    pub fn is_moe(&self) -> bool {
        self.n_experts > 0
    }

    /// Whether routed MoE experts run as per-output-channel FP8 (`--precision fp8` or
    /// `--precision hybrid-moe-fp8`).
    pub fn has_fp8_moe(&self) -> bool {
        self.fp8_weights || self.fp8_moe_experts
    }

    /// Whether an FP8 load runs the feed-forward block of the layer named by `prefix` (`L6_`) in
    /// BF16.
    pub fn mlp_in_bf16(&self, prefix: &str) -> bool {
        matches!(crate::engine::fp8_graph::split_layer_name(prefix), Some((Some(l), _)) if self.bf16_sites.contains(&format!("L{l}_h2")))
    }

    /// Whether the routed experts of layer `l` run as FP8.
    // TODO(rusty-bends-overhaul): the graph, the memory plan and the packed bytes of a layer all
    // follow this one answer.
    pub fn fp8_experts_at(&self, l: usize) -> bool {
        self.has_fp8_moe() && !self.bf16_sites.contains(&format!("L{l}_me"))
    }

    /// This model as the routed experts of the layer named by `prefix` (`L6_`) see it: in BF16
    /// where the load keeps them there.
    pub fn at_experts_of(&self, prefix: &str) -> std::borrow::Cow<'_, Self> {
        match crate::engine::fp8_graph::split_layer_name(prefix) {
            Some((Some(l), _)) if self.has_fp8_moe() && !self.fp8_experts_at(l) => {
                std::borrow::Cow::Owned(Self {
                    fp8_weights: false,
                    lbf16_weights: false,
                    fp8_moe_experts: false,
                    ..self.clone()
                })
            }
            _ => std::borrow::Cow::Borrowed(self),
        }
    }

    /// Whether the load runs hybrid MoE precision: BF16 dense projections/MLP with FP8 routed
    /// experts (`--precision hybrid-moe-fp8`).
    pub fn is_hybrid_moe_fp8(&self) -> bool {
        !self.fp8_weights && self.fp8_moe_experts
    }

    /// Output dimension of `q_proj`: `NH * DH` (plain Qwen3) or `2 * NH * DH` (gated Qwen3.5).
    pub fn qg_dim(&self) -> u64 {
        if self.attn_gate {
            2 * self.n_heads * self.head_dim
        } else {
            self.n_heads * self.head_dim
        }
    }

    /// Output dimension of `k_proj` / `v_proj`: `NKV * DH`.
    pub fn kv_dim(&self) -> u64 {
        self.n_kv_heads * self.head_dim
    }

    pub fn is_full_attention_layer(&self, layer: usize) -> bool {
        self.layer_types
            .get(layer)
            .map(|t| t.as_str() == "full_attention")
            .unwrap_or(true)
    }

    /// Gated DeltaNet `QKV = 2 * HK * DK + HV * DV` (e.g. `10240` for Qwen3.8-27B).
    pub fn gdn_qkv_dim(&self) -> u64 {
        2 * self.gdn_k_heads * self.gdn_k_dim + self.gdn_v_heads * self.gdn_v_dim
    }

    /// Gated DeltaNet `QKVZ = QKV + HV * DV` (e.g. `16384` for Qwen3.8-27B).
    pub fn gdn_qkvz_dim(&self) -> u64 {
        self.gdn_qkv_dim() + self.gdn_v_heads * self.gdn_v_dim
    }

    /// Padded gate-kernel lane count `HVP = ceil(HV / 64) * 64` (e.g. `64` for `HV = 48`).
    pub fn gdn_hvp(&self) -> u64 {
        self.gdn_v_heads.div_ceil(64) * 64
    }

    /// Gated DeltaNet `W_ba` output width `BA = 2 * HVP` (interleaved `[b, a]`, zero-padded).
    pub fn gdn_ba_dim(&self) -> u64 {
        2 * self.gdn_hvp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_validates_qwen38_dense_and_qwen36_moe_and_gemma4() {
        let q38 = r#"{
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 5120, "intermediate_size": 17408, "vocab_size": 248320,
                "num_hidden_layers": 64, "num_attention_heads": 24, "num_key_value_heads": 4,
                "head_dim": 256, "full_attention_interval": 4,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_conv_kernel_dim": 4
            },
            "vision_config": {"depth": 27}
        }"#;
        let s = ModelSpec::from_config_json(q38).unwrap();
        assert_eq!(s.family, ModelFamily::Qwen35Dense);
        assert_eq!(s.n_full_attention_layers(), 16);
        assert!(s.has_vision);
        s.validate().unwrap();

        let q36 = r#"{
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "quantization_config": {"quant_method": "fp8"},
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "hidden_size": 2048, "intermediate_size": 512, "vocab_size": 248320,
                "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2,
                "head_dim": 256, "full_attention_interval": 4,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_conv_kernel_dim": 4,
                "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512
            }
        }"#;
        let m = ModelSpec::from_config_json(q36).unwrap();
        assert_eq!(m.family, ModelFamily::Qwen35Moe);
        assert!(m.fp8_quantized);
        m.validate().unwrap();

        let g4 = r#"{
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 5376, "intermediate_size": 21504, "vocab_size": 262144,
                "num_hidden_layers": 60, "num_attention_heads": 32, "num_key_value_heads": 16,
                "head_dim": 256, "global_head_dim": 512, "num_global_key_value_heads": 4,
                "sliding_window": 1024, "attention_k_eq_v": true,
                "rope_parameters": {
                    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                    "full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}
                }
            }
        }"#;
        let g = ModelSpec::from_config_json(g4).unwrap();
        assert_eq!(g.family, ModelFamily::Gemma4);
        assert!(g.gemma4.as_ref().unwrap().k_eq_v);
        g.validate().unwrap();

        let g4_bad_audio = r#"{
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 1536, "intermediate_size": 6144, "vocab_size": 262144,
                "num_hidden_layers": 35, "num_attention_heads": 8, "num_key_value_heads": 1,
                "head_dim": 256, "global_head_dim": 512, "num_global_key_value_heads": 1,
                "sliding_window": 512, "attention_k_eq_v": false
            },
            "audio_config": {"attention_context_left": 0, "attention_context_right": 1}
        }"#;
        assert!(ModelSpec::from_config_json(g4_bad_audio)
            .unwrap()
            .validate()
            .is_err());

        let g4_bad_vision = r#"{
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 1536, "intermediate_size": 6144, "vocab_size": 262144,
                "num_hidden_layers": 35, "num_attention_heads": 8, "num_key_value_heads": 1,
                "head_dim": 256, "global_head_dim": 512, "num_global_key_value_heads": 1,
                "sliding_window": 512, "attention_k_eq_v": false
            },
            "vision_config": {"num_attention_heads": 0, "head_dim": 72, "hidden_size": 1152}
        }"#;
        assert!(ModelSpec::from_config_json(g4_bad_vision)
            .unwrap()
            .validate()
            .is_err());
    }

    /// `config.json` of Qwen/Qwen4-35B-A3B, as published.
    const QWEN4_35B_A3B: &str = r#"
        {
         "architectures": [
          "Qwen4MoeForConditionalGeneration"
         ],
         "image_token_id": 248056,
         "language_model_only": false,
         "model_type": "qwen4_moe",
         "text_config": {
          "attention_bias": false,
          "attention_dropout": 0.0,
          "bos_token_id": 248044,
          "dtype": "bfloat16",
          "eos_token_id": 248044,
          "full_attention_interval": 4,
          "hc_count": 4,
          "hc_lowrank": 256,
          "head_dim": 256,
          "heads_per_ngram": 8,
          "hidden_act": "silu",
          "hidden_size": 2048,
          "indexer_budget": 2048,
          "indexer_compress_ratio": 4,
          "indexer_head_dim": 128,
          "indexer_kv_heads": 1,
          "indexer_n_heads": 4,
          "initializer_range": 0.02,
          "layer_types": [
           "linear_attention",
           "linear_attention",
           "linear_attention",
           "full_attention",
           "linear_attention",
           "linear_attention",
           "linear_attention",
           "full_attention",
           "linear_attention",
           "linear_attention",
           "linear_attention",
           "full_attention",
           "linear_attention",
           "linear_attention",
           "linear_attention",
           "full_attention",
           "linear_attention",
           "linear_attention",
           "linear_attention",
           "full_attention",
           "linear_attention",
           "linear_attention",
           "linear_attention",
           "full_attention",
           "linear_attention",
           "linear_attention",
           "linear_attention",
           "full_attention",
           "linear_attention",
           "linear_attention",
           "linear_attention",
           "full_attention",
           "linear_attention",
           "linear_attention",
           "linear_attention",
           "full_attention",
           "linear_attention",
           "linear_attention",
           "linear_attention",
           "full_attention"
          ],
          "linear_conv_kernel_dim": 4,
          "linear_key_head_dim": 128,
          "linear_num_key_heads": 16,
          "linear_num_value_heads": 32,
          "linear_value_head_dim": 128,
          "make_ngram_vocab_size_divisible_by": 512,
          "mamba_ssm_dtype": "float32",
          "max_position_embeddings": 1048576,
          "model_type": "qwen4_moe_text",
          "moe_intermediate_size": 512,
          "mtp": {
           "hybrid": true,
           "layer_types": [
            "full_attention"
           ],
           "mtp_use_hidden_state_from_layer": null,
           "num_hidden_layers": 1,
           "rope_theta": 10000000
          },
          "mtp_num_hidden_layers": 1,
          "mtp_use_dedicated_embeddings": false,
          "ngram_size": 3,
          "ngram_vocab_size_base": 10000000,
          "num_attention_heads": 16,
          "num_experts": 256,
          "num_experts_per_tok": 8,
          "num_hidden_layers": 40,
          "num_key_value_heads": 2,
          "output_gate_type": "sigmoid",
          "output_router_logits": false,
          "pad_token_id": null,
          "partial_rotary_factor": 0.25,
          "ple_conv_kernel_size": 4,
          "ple_embed_dim": 2048,
          "ple_layer_ids": [
           2
          ],
          "rms_norm_eps": 1e-06,
          "rope_parameters": {
           "mrope_interleaved": true,
           "mrope_section": [
            11,
            11,
            10
           ],
           "partial_rotary_factor": 0.25,
           "rope_theta": 10000000,
           "rope_type": "default"
          },
          "router_aux_loss_coef": 0.001,
          "shared_expert_intermediate_size": 512,
          "split_ngram_parts": 128,
          "tie_word_embeddings": false,
          "use_cache": true,
          "vocab_size": 248320
         },
         "tie_word_embeddings": false,
         "transformers_version": "5.26.0.dev0",
         "video_token_id": 248057,
         "vision_config": {
          "deepstack_visual_indexes": [],
          "depth": 27,
          "hidden_act": "gelu_pytorch_tanh",
          "hidden_size": 1152,
          "in_channels": 3,
          "initializer_range": 0.02,
          "intermediate_size": 4304,
          "model_type": "qwen4_moe_vision",
          "num_heads": 16,
          "num_position_embeddings": 2304,
          "out_hidden_size": 2048,
          "patch_size": 16,
          "spatial_merge_size": 2,
          "temporal_patch_size": 2
         },
         "vision_end_token_id": 248054,
         "vision_start_token_id": 248053
        }
    "#;

    /// `config.json` of Qwen/Qwen3-30B-A3B-Instruct-2507, as published.
    const QWEN3_30B_A3B: &str = r#"
        {
         "architectures": [
          "Qwen3MoeForCausalLM"
         ],
         "attention_bias": false,
         "attention_dropout": 0.0,
         "bos_token_id": 151643,
         "decoder_sparse_step": 1,
         "eos_token_id": 151645,
         "head_dim": 128,
         "hidden_act": "silu",
         "hidden_size": 2048,
         "initializer_range": 0.02,
         "intermediate_size": 6144,
         "max_position_embeddings": 262144,
         "max_window_layers": 48,
         "mlp_only_layers": [],
         "model_type": "qwen3_moe",
         "moe_intermediate_size": 768,
         "norm_topk_prob": true,
         "num_attention_heads": 32,
         "num_experts": 128,
         "num_experts_per_tok": 8,
         "num_hidden_layers": 48,
         "num_key_value_heads": 4,
         "output_router_logits": false,
         "rms_norm_eps": 1e-06,
         "rope_scaling": null,
         "rope_theta": 10000000,
         "router_aux_loss_coef": 0.001,
         "sliding_window": null,
         "tie_word_embeddings": false,
         "torch_dtype": "bfloat16",
         "transformers_version": "4.51.0",
         "use_cache": true,
         "use_sliding_window": false,
         "vocab_size": 151936
        }
    "#;

    #[test]
    fn parses_and_validates_qwen4_35b_a3b() {
        let s = ModelSpec::from_config_json(QWEN4_35B_A3B).unwrap();
        assert_eq!(s.family, ModelFamily::Qwen4Moe);
        assert_eq!(s.text_prefix, "model.language_model.");
        assert!(s.attn_gate && s.norm_plus1);
        assert_eq!((s.hidden, s.n_layers, s.vocab), (2048, 40, 248_320));
        assert_eq!((s.n_heads, s.n_kv_heads, s.head_dim, s.rotary_dim), (16, 2, 256, 64));
        assert_eq!((s.n_experts, s.experts_per_tok, s.moe_intermediate), (256, 8, 512));
        assert_eq!(s.shared_expert_intermediate, 512);
        assert!(s.norm_topk_prob);
        assert_eq!((s.gdn_k_heads, s.gdn_v_heads, s.gdn_conv_k), (16, 32, 4));
        assert_eq!(s.n_full_attention_layers(), 10);
        assert_eq!(s.n_linear_layers(), 30);
        assert_eq!(s.eos_token_ids, vec![248_044]);
        assert!(s.has_vision);
        assert!(!s.fp8_quantized);
        let q = s.qwen4.as_ref().unwrap();
        assert_eq!((q.hc_count, q.hc_lowrank), (4, 256));
        assert_eq!(q.ple_layer_ids, vec![2]);
        assert_eq!((q.ple_embed_dim, q.ple_conv_kernel_size), (2048, 4));
        assert_eq!((q.ngram_size, q.heads_per_ngram), (3, 8));
        assert_eq!(q.ngram_vocab_size_base, 10_000_000);
        assert_eq!(q.make_ngram_vocab_size_divisible_by, 512);
        assert_eq!(q.split_ngram_parts, 128);
        assert_eq!(q.seed, 1234);
        assert_eq!(
            (q.indexer_n_heads, q.indexer_kv_heads, q.indexer_head_dim),
            (4, 1, 128)
        );
        assert_eq!((q.indexer_budget, q.indexer_compress_ratio), (2048, 4));
        assert!(q.output_gate_sigmoid);
        assert_eq!(q.mtp_num_hidden_layers, 1);
        assert_eq!(q.mtp_rope_theta, 10_000_000.0);
        assert_eq!(
            (q.image_token_id, q.video_token_id, q.vision_start_token_id, q.vision_end_token_id),
            (248_056, 248_057, 248_053, 248_054)
        );
        s.validate().unwrap();
        // the dense-masked MoE kernels cover this shape; the shared expert is one block wide
        assert!(crate::engine::moe::supported_shape(&s));
        assert_eq!(crate::engine::moe::wide_inter(&s), 257 * 512);

        // the verified Qwen4 guards are the ones `validate` asks
        let with = |f: &dyn Fn(&mut Qwen4Spec)| {
            let mut b = s.clone();
            f(b.qwen4.as_mut().unwrap());
            b.validate()
        };
        assert!(with(&|q| q.hc_count = 1).is_err());
        // 1/3 cannot be folded into BF16 weights exactly (q4_hc_fold_exact); 2 can
        assert!(with(&|q| q.hc_count = 3).is_err());
        assert!(with(&|q| q.hc_count = 2).is_ok());
        assert!(with(&|q| q.hc_lowrank = 100).is_err());
        assert!(with(&|q| q.ple_embed_dim = 2050).is_err());
        assert!(with(&|q| q.indexer_kv_heads = 2).is_err());
        assert!(with(&|q| q.indexer_budget = 2047).is_err());
        assert!(with(&|q| q.indexer_head_dim = 32).is_err()); // rotary 64 > 32
        // (no PLE layer: its geometry is not asked)
        assert!(with(&|q| {
            q.ple_layer_ids.clear();
            q.ple_embed_dim = 2050;
        })
        .is_ok());
        let mut bad_shared = s.clone();
        bad_shared.shared_expert_intermediate = 500;
        assert!(bad_shared.validate().is_err());
        let mut no_geometry = s.clone();
        no_geometry.qwen4 = None;
        assert!(no_geometry.validate().is_err());
    }

    #[test]
    fn qwen4_defaults_and_aliases() {
        // `qwen4_exp`, `indexed_attention` layers, the class defaults of absent fields
        let cfg = r#"{
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "model_type": "qwen4_exp",
            "text_config": {
                "model_type": "qwen4_exp_text",
                "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 4,
                "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
                "hidden_act": "silu",
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
                "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_conv_kernel_dim": 4,
                "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 512,
                "norm_topk_prob": false, "num_mtp_layers": 2,
                "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25}
            }
        }"#;
        let s = ModelSpec::from_config_json(cfg).unwrap();
        assert_eq!(s.family, ModelFamily::Qwen4Moe);
        assert_eq!(s.n_full_attention_layers(), 1);
        assert!(s.is_full_attention_layer(3));
        assert!(!s.norm_topk_prob);
        // no shared width in the config: none
        assert_eq!(s.shared_expert_intermediate, 0);
        let q = s.qwen4.as_ref().unwrap();
        assert_eq!((q.hc_count, q.hc_lowrank), (4, 320));
        assert!(q.ple_layer_ids.is_empty());
        assert_eq!(q.ple_embed_dim, 2048);
        assert_eq!((q.ngram_vocab_size_base, q.make_ngram_vocab_size_divisible_by), (20_000_000, 128));
        assert_eq!((q.split_ngram_parts, q.seed), (512, 1234));
        assert_eq!((q.indexer_n_heads, q.indexer_head_dim, q.indexer_budget), (4, 256, 2048));
        assert!(!q.output_gate_sigmoid); // `hidden_act` silu
        assert_eq!(q.mtp_num_hidden_layers, 2);
        assert_eq!(q.mtp_rope_theta, 10_000_000.0);
        assert_eq!(q.image_token_id, -1);
        s.validate().unwrap();
    }

    #[test]
    fn parses_and_validates_qwen3_30b_a3b_as_qwen3_moe() {
        let s = ModelSpec::from_config_json(QWEN3_30B_A3B).unwrap();
        // not a Qwen3.5 MoE: plain attention, plain RMSNorm, no linear-attention layers
        assert_eq!(s.family, ModelFamily::Qwen3Moe);
        assert!(!s.attn_gate && !s.norm_plus1);
        assert_eq!(s.text_prefix, "model.");
        assert_eq!((s.hidden, s.n_layers, s.vocab), (2048, 48, 151_936));
        assert_eq!((s.n_heads, s.n_kv_heads, s.head_dim, s.rotary_dim), (32, 4, 128, 128));
        assert_eq!(s.qg_dim(), 32 * 128);
        assert_eq!((s.n_experts, s.experts_per_tok, s.moe_intermediate), (128, 8, 768));
        assert_eq!(s.shared_expert_intermediate, 0);
        assert!(s.norm_topk_prob);
        assert_eq!(s.rope_theta, 10_000_000.0);
        assert_eq!(s.n_full_attention_layers(), 48);
        assert_eq!(s.n_linear_layers(), 0);
        assert_eq!(s.eos_token_ids, vec![151_645]);
        assert!(s.qwen4.is_none() && s.gemma4.is_none() && s.inkling2.is_none());
        s.validate().unwrap();
        // the hybrid MoE kernels do not cover it; its wide MLP has no shared block
        assert!(!crate::engine::moe::supported_shape(&s));
        assert_eq!(crate::engine::moe::wide_inter(&s), 128 * 768);

        // an unnamed MoE config: hybrid trunk -> Qwen3.5 MoE (with a shared expert as wide as
        // a routed one), plain trunk -> Qwen3 MoE
        let hybrid = r#"{"text_config": {"hidden_size": 2048, "vocab_size": 248320,
            "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_conv_kernel_dim": 4, "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512}}"#;
        let h = ModelSpec::from_config_json(hybrid).unwrap();
        assert_eq!(h.family, ModelFamily::Qwen35Moe);
        assert_eq!(h.shared_expert_intermediate, 512);
        let plain = r#"{"hidden_size": 2048, "vocab_size": 151936, "num_hidden_layers": 4,
            "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
            "num_experts": 128, "num_experts_per_tok": 8, "moe_intermediate_size": 768}"#;
        assert_eq!(
            ModelSpec::from_config_json(plain).unwrap().family,
            ModelFamily::Qwen3Moe
        );
    }

    #[test]
    fn parses_embedding_architecture_and_sentence_transformers_pooling() {
        let cfg = r#"{
            "architectures": ["Qwen3VLForEmbedding"],
            "model_type": "qwen3vl",
            "hidden_size": 4096, "intermediate_size": 12288, "vocab_size": 151936,
            "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "rope_theta": 5000000.0
        }"#;
        let s = ModelSpec::from_config_json(cfg).unwrap();
        assert_eq!(s.family, ModelFamily::Qwen3);
        assert!(s.is_embedding);
        assert_eq!(s.pooling, PoolingType::Last);
        s.validate().unwrap();

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("gaudium_pool_spec_{nanos}"));
        std::fs::create_dir_all(dir.join("1_Pooling")).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"architectures":["Qwen3Model"],"model_type":"qwen3","hidden_size":1024,"intermediate_size":3072,"vocab_size":151936,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128}"#,
        ).unwrap();
        std::fs::write(
            dir.join("1_Pooling/config.json"),
            r#"{"pooling_mode_mean_tokens":true,"pooling_mode_lasttoken":false,"pooling_mode_cls_token":false}"#,
        ).unwrap();
        let s2 = ModelSpec::from_config_file(dir.join("config.json")).unwrap();
        assert!(s2.is_embedding);
        assert_eq!(s2.pooling, PoolingType::Mean);
        // the newer files name the mode, and a load reads the spec through the model's text
        for (mode, want) in [("lasttoken", Some(PoolingType::Last)), ("mean", Some(PoolingType::Mean)), ("max", None)] {
            std::fs::write(dir.join("1_Pooling/config.json"), format!(r#"{{"embedding_dimension":1024,"pooling_mode":"{mode}"}}"#)).unwrap();
            let got = crate::engine::model_spec(&dir);
            assert_eq!(got.as_ref().ok().map(|s| (s.is_embedding, s.pooling)), want.map(|p| (true, p)), "{got:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
