//! Model specification data types (`ModelFamily`, `ModelSpec`, per-family sub-specs,
//! `SamplerDefaults`, `PoolingType`, `MoeSlots`, and `SpecError`).

use std::fmt;

use crate::json::JsonError;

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
    /// NemoChonk (Mistral 5) hybrid GDP-recurrence + sparse-attention + MXFP4-MoE multimodal
    /// decoder (`params.json` with `hybrid_layer_pattern`).
    NemoChonk,
}

/// Default sampler settings a request falls back to when it omits a field.
///
/// Precedence (highest first): request field -> checkpoint `generation_config.json` ->
/// [`ModelFamily::sampler_defaults`] -> [`SamplerDefaults::FALLBACK`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerDefaults {
    pub temperature: f32,
    pub top_k: u64,
    pub top_p: f32,
    pub min_p: f32,
}

impl SamplerDefaults {
    /// Server-wide fallback when neither the model family nor `generation_config.json` names a key.
    pub const FALLBACK: Self = Self {
        temperature: 0.7,
        top_k: 20,
        top_p: 0.8,
        min_p: 0.0,
    };

    /// Effective base defaults for `family` before applying any checkpoint `generation_config.json`.
    pub const fn for_family(family: ModelFamily) -> Self {
        match family.sampler_defaults() {
            Some(d) => d,
            None => Self::FALLBACK,
        }
    }
}

impl ModelFamily {
    /// Family-recommended sampler defaults used when a checkpoint ships no `generation_config.json`
    /// or omits a key. `None` uses [`SamplerDefaults::FALLBACK`].
    pub const fn sampler_defaults(self) -> Option<SamplerDefaults> {
        match self {
            // Mistral 5 / NemoChonk ships no generation_config.json; publisher recommends
            // temperature=1.0, top_p=1.0, min_p=0.005, top_k off (0).
            Self::NemoChonk => Some(SamplerDefaults {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.005,
            }),
            Self::Qwen3
            | Self::Qwen3Moe
            | Self::Qwen35Dense
            | Self::Qwen35Moe
            | Self::Qwen4Moe
            | Self::Gemma4
            | Self::Gemma4Assistant
            | Self::Inkling2
            | Self::MuseGlimmer => None,
        }
    }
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
        crate::decisions::ik_apps(n_layers, self.loop_start, self.loop_end, self.passes)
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

/// What a MiniCPM-o checkpoint (`model_type: minicpmo`) puts around its text decoder. The decoder
/// itself is the family of the configuration's `text_model_type`: its fields stand at the root of
/// `config.json`, and its tensors under `llm.` ([`MINICPM_O_ROOT`]).
///
/// The towers have their own readers, which take their sizes from the same file: the picture
/// encoder (`vpm.`, `resampler.`), the audio encoder (`apm.`, `audio_projection_layer.`) and the
/// speech decoder (`tts.`). Here is only what the text decoder's load asks.
#[derive(Debug, Clone, PartialEq)]
pub struct MiniCpmOSpec {
    /// `version` as the file writes it (`5.5`).
    pub version: String,
    /// Pictures take their positions on a canvas (`mrope_mode: canvas`): every slice of a picture
    /// lies where it was cut from, so the positions of a prompt come from the pictures' sizes.
    pub canvas_positions: bool,
    /// The checkpoint was saved with its audio encoder and with its speech decoder (`init_audio`,
    /// `init_tts`, and the part's own description). Its picture encoder is `ModelSpec::has_vision`.
    pub has_audio: bool,
    pub has_speech: bool,
    /// Frames of the audio encoder (50 for each second of sound) that become one token
    /// (`audio_pool_step`), and the seconds of sound the encoder attends in one chunk
    /// (`audio_chunk_length`).
    pub audio_pool_step: u64,
    pub audio_chunk_seconds: f64,
    /// The duplex turns use slots (`duplex_slot_protocol`).
    pub duplex_slots: bool,
}

/// What the names of a MiniCPM-o checkpoint's text tensors start with: `llm.model.` for the
/// decoder, `llm.lm_head.weight` for its output matrix.
pub const MINICPM_O_ROOT: &str = "llm.";

#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    pub family: ModelFamily,
    pub architecture: String,
    pub model_type: String,
    pub hidden: u64,
    pub intermediate: u64,
    /// Rows of the vocabulary matrices as the card holds them. The engines of some families take
    /// them in blocks of 128 ([`ModelSpec::tokens`] says how many are the model's).
    pub vocab: u64,
    /// Tokens the model has: the rows of its vocabulary matrices in the checkpoint. The rows of
    /// `vocab` behind them are zeros. No request may name one, and none is a token of a reply: the
    /// readout gives each a score below the tokens', the host picks from the tokens' scores alone,
    /// and every id the card returns is checked against this count (`engine/lm_head.rs`).
    pub tokens: u64,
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
    /// The name of the output matrix in the checkpoint (`lm_head.weight`; a model inside a
    /// wrapper has its wrapper's name in front, as `text_prefix` has).
    pub head_tensor: String,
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
    /// The weight format the checkpoint declares and no engine reads (`awq`), `None` for every other
    /// checkpoint. AutoRound and GPTQ are in `autoround`.
    pub unread_weights: Option<String>,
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
    pub kv_dtype: crate::decisions::KvDtype,
    /// The load keeps BF16 values (`--kv-cache bf16`) where Direct Qwen3 and Muse Glimmer may keep
    /// FP8 ones with FP8 weights.
    pub bf16_values: bool,
    /// Element type of sparse-attention indexer keys (`--indexer-cache`; `None`: model has no selectable indexer cache).
    pub indexer_kv_dtype: Option<crate::decisions::KvDtype>,
    /// The load keeps FP8 values beside BF16 keys (`--kv-cache bf16-fp8`) on Direct Qwen4, which keeps
    /// BF16 ones where nobody asks.
    pub fp8_values: bool,
    pub gemma4: Option<Gemma4Spec>,
    pub inkling2: Option<Inkling2Spec>,
    pub qwen4: Option<Qwen4Spec>,
    pub muse_glimmer: Option<MuseGlimmerSpec>,
    /// The checkpoint is a MiniCPM-o model around this text decoder.
    pub minicpm_o: Option<MiniCpmOSpec>,
    pub nemochonk: Option<Box<super::nemochonk::NemoChonkSpec>>,
    /// Model produces fixed-size sequence embeddings instead of next-token logits.
    pub is_embedding: bool,
    /// Sequence pooling mode for embedding checkpoints (`Last` by default).
    pub pooling: PoolingType,
    /// Weight encoding stored on disk when the checkpoint is a GGUF file (e.g. `"GGUF Q8_0"`),
    /// derived from its actual tensor metadata; `None` for safetensors checkpoints.
    pub disk_format: Option<String>,
}

/// [moe] Where the routed experts of a MoE trunk live (`engine/moe_slots.rs`): the verified plan
/// (`gaudium/decisions/src/moe_slots.rs`; `MsAll` keeps every expert on the card). A spilled trunk layer
/// holds only its slots in its stacked expert tensors and the rest in host memory: its decode
/// passes run a slot gate (`gaudium_moe_slot_gate`) that writes up to `gate_ids` expert ids for
/// the host, and its prefill reads the experts in no slot from a staging tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeSlots {
    pub plan: crate::decisions::MsPlan,
    pub gate_ids: u64,
    /// Rows of the widest pass the plan holds slots for: a wider gated pass is refused when its
    /// graph is built (its experts might not fit the slots at once).
    pub rows: u64,
    /// The packed layers of a load that keeps some layers' experts as FP8 codes on the card
    /// (`engine/moe_pack.rs`). With spilled layers every layer is packed: their slots hold codes.
    pub pack: crate::decisions::MpPlan,
    /// BF16 slots of each packed layer that keep experts expanded between passes (`0`: none), and
    /// the rows of the widest pass they hold.
    pub hot: u64,
    pub hot_rows: u64,
}

impl Default for MoeSlots {
    fn default() -> Self {
        Self {
            plan: crate::decisions::MsPlan::MsAll,
            gate_ids: 0,
            rows: 0,
            pack: crate::decisions::MpPlan::MpPlain,
            hot: 0,
            hot_rows: 0,
        }
    }
}

impl MoeSlots {
    /// Slots of trunk layer `l` of a model of `n_layers` layers and `n_experts` experts
    /// (`ms_layer_slots`).
    pub fn layer_slots(&self, l: u64, n_layers: u64, n_experts: u64) -> u64 {
        crate::decisions::ms_layer_slots(self.plan, l, n_layers, n_experts)
    }

    /// The slots of a spilled layer and the staged experts of its prefill (`None`: nothing
    /// spills).
    pub fn spill(&self, n_experts: u64) -> Option<(u64, u64)> {
        let x = crate::decisions::ms_stage_count(self.plan, n_experts);
        (x > 0).then(|| (crate::decisions::ms_spill_slots(self.plan, n_experts), x))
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
