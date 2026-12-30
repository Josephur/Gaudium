//! The drafters of a Gemma 4 load: the size's own drafter checkpoint, or a published block drafter
//! (`dflash`). Gemma 4 Direct runs them (`gemma4/direct/draft.rs`).
//!
//! **The drafter** (a size's `-assistant` checkpoint) is a four-layer decoder of the family's
//! layer body with no key or value projections of its own: every layer attends, with its own
//! queries, the *target's* K / V state as it is on the card: a sliding layer the ring of the
//! target's last sliding layer that has keys, a global layer the chunked cache of its last global
//! layer, positions below the cursor only. One pass drafts one token:
//!
//! ```text
//! x  = W_pre [ target_embed(token) ; h ]        h: the target's final-norm row at the last
//! 4 layers, final norm -> y                        validated position, then the previous pass's
//! draft = argmax(y . table^T);  h' = W_post y      h'; every pass at the same position
//! ```

use super::*;
use crate::engine::shared::spec::{SpecConfig, SpecMethod, SPEC_MAX_ROWS};
use crate::safetensors::SafetensorsStore;
use std::path::{Path, PathBuf};

#[path = "gemma4_dflash.rs"]
pub mod dflash;

// ============================================================================
// The drafter checkpoint
// ============================================================================

/// Configuration of a Gemma 4 drafter checkpoint (`config.json` of the `-assistant` directory).
#[derive(Debug, Clone, PartialEq)]
pub struct G4Assist {
    pub dir: PathBuf,
    pub hid: u64,
    pub inter: u64,
    /// The target's hidden size the pre / post projections map from / to.
    pub backbone: u64,
    pub vocab: u64,
    pub nh: u64,
    /// Per layer: a global layer (reads the target's last global cache).
    pub glob: Vec<bool>,
    window: u64,
    s_nkv: u64,
    s_dh: u64,
    g_nkv: Option<u64>,
    g_dh: u64,
    /// Ordered-embedding readout: `(clusters, clusters a draft looks into, tokens per cluster)`.
    pub ordered: Option<(u64, u64, u64)>,
}

impl G4Assist {
    /// Parses a drafter `config.json` text. Anything this engine does not build is refused by name.
    pub fn from_config_json(dir: &Path, text: &str) -> Result<Self, String> {
        let bad = |what: &str| format!("Gemma 4 drafter {}: {what}", dir.display());
        let root = parse_json(text).map_err(|e| bad(&format!("config.json: {e:?}")))?;
        let mt = root
            .get("model_type")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        if mt != "gemma4_assistant" && mt != "gemma4_unified_assistant" {
            return Err(bad(&format!(
                "model_type \"{mt}\" is not gemma4_assistant / gemma4_unified_assistant"
            )));
        }
        let tc = root
            .get("text_config")
            .ok_or_else(|| bad("no text_config"))?;
        let num = |o: &JsonValue, k: &str| o.get(k).and_then(JsonValue::as_u64).unwrap_or(0);
        let nl = num(tc, "num_hidden_layers");
        let a = Self {
            dir: dir.to_path_buf(),
            hid: num(tc, "hidden_size"),
            inter: num(tc, "intermediate_size"),
            backbone: num(&root, "backbone_hidden_size"),
            vocab: num(tc, "vocab_size"),
            nh: num(tc, "num_attention_heads"),
            glob: {
                let lt = tc
                    .get("layer_types")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| bad("no layer_types"))?;
                let mut g = Vec::with_capacity(lt.len());
                for x in lt {
                    match x.as_str() {
                        Some("full_attention") => g.push(true),
                        Some("sliding_attention") => g.push(false),
                        other => return Err(bad(&format!("layer type {other:?}"))),
                    }
                }
                g
            },
            window: num(tc, "sliding_window"),
            s_nkv: num(tc, "num_key_value_heads"),
            s_dh: num(tc, "head_dim"),
            g_nkv: tc
                .get("num_global_key_value_heads")
                .and_then(JsonValue::as_u64),
            g_dh: num(tc, "global_head_dim"),
            ordered: if root
                .get("use_ordered_embeddings")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false)
            {
                let nc = num(&root, "num_centroids");
                let tk = num(&root, "centroid_intermediate_top_k");
                let vocab = num(tc, "vocab_size");
                if nc == 0 || tk == 0 || tk > nc || !vocab.is_multiple_of(nc) {
                    return Err(bad(&format!(
                        "use_ordered_embeddings with num_centroids {nc}, centroid_intermediate_top_k {tk}"
                    )));
                }
                Some((nc, tk, vocab / nc))
            } else {
                None
            },
        };
        if a.hid == 0 || !a.hid.is_multiple_of(128) || a.inter == 0 || a.nh == 0 || nl == 0 {
            return Err(bad(
                "hidden_size / intermediate_size / num_attention_heads / num_hidden_layers",
            ));
        }
        if a.glob.len() as u64 != nl {
            return Err(bad("layer_types does not have num_hidden_layers entries"));
        }
        if num(tc, "num_kv_shared_layers") != nl {
            return Err(bad(
                "num_kv_shared_layers is not num_hidden_layers: a drafter layer with keys of its own",
            ));
        }
        if num(tc, "hidden_size_per_layer_input") != 0 {
            return Err(bad("per-layer input embeddings on a drafter"));
        }
        if tc
            .get("final_logit_softcapping")
            .is_some_and(|v| v.as_f64().is_some())
        {
            return Err(bad("final_logit_softcapping on a drafter"));
        }
        let act = tc
            .get("hidden_activation")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        if act != "gelu_pytorch_tanh" {
            return Err(bad(&format!("hidden_activation \"{act}\"")));
        }
        if let Some((nc, tk, vpc)) = a.ordered {
            // the candidate arg-max kernel takes whole 256-lane blocks; the centroid GEMM any width
            if !(tk * vpc).is_multiple_of(256) || nc < tk {
                return Err(bad(&format!(
                    "ordered readout over {tk} clusters of {vpc} tokens"
                )));
            }
        }
        Ok(a)
    }

    pub fn open(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("read drafter config {}: {e}", path.display()))?;
        Self::from_config_json(dir, &text)
    }

    /// The drafter's queries meet the target's keys: every head shape must be the target's.
    pub fn check_target(&self, d: &G4Dims, max_rows: u64) -> Result<(), String> {
        let bad = |what: String| format!("Gemma 4 drafter {}: {what}", self.dir.display());
        if self.backbone != d.hid {
            return Err(bad(format!(
                "backbone_hidden_size {} is not the target's hidden size {}",
                self.backbone, d.hid
            )));
        }
        if self.vocab != d.vocab {
            return Err(bad(format!(
                "vocab_size {} is not the target's {}",
                self.vocab, d.vocab
            )));
        }
        if self.window != d.window {
            return Err(bad(format!(
                "sliding_window {} differs from the target's {}",
                self.window, d.window
            )));
        }
        if self.s_nkv != d.s_nkv || self.s_dh != d.s_dh || !self.nh.is_multiple_of(d.s_nkv) {
            return Err(bad(format!(
                "sliding head shape {}q / {}kv x {} differs from the target's kv {} x {}",
                self.nh, self.s_nkv, self.s_dh, d.s_nkv, d.s_dh
            )));
        }
        if self.g_dh != d.g_dh
            || !self.nh.is_multiple_of(d.g_nkv)
            || self.g_nkv.is_some_and(|n| n != d.g_nkv)
        {
            return Err(bad(format!(
                "global head shape {}q / {:?}kv x {} differs from the target's kv {} x {}",
                self.nh, self.g_nkv, self.g_dh, d.g_nkv, d.g_dh
            )));
        }
        if self.glob.iter().any(|&g| !g) && d.src_s.is_none() {
            return Err(bad(
                "a sliding drafter layer, but the target has no sliding layer".into(),
            ));
        }
        // a drafter pass sees the `window + 1` most recent validated keys of the ring, which also
        // holds up to `max_rows - 1` rows beyond the cursor
        if !crate::verified::g4l_ring_ok(d.ring, d.window, max_rows, true, G4_MAX_RING) {
            return Err(format!(
                "Gemma 4 drafter {}: a ring of {} slots is too small for the window {} beside {max_rows} verify rows",
                self.dir.display(),
                d.ring,
                d.window
            ));
        }
        Ok(())
    }

    /// The drafter's layers as a decoder beside the target: none has keys of its own, and the
    /// head shapes, window, ring and rotary tables are the target's.
    // TODO(rusty-bends-overhaul): every layer of these dims is shared, so no pass writes a cache.
    pub(crate) fn decoder_dims(&self, target: &G4Dims) -> G4Dims {
        G4Dims {
            hid: self.hid,
            inter: self.inter,
            inter_shared: self.inter,
            vocab: self.vocab,
            n_layers: self.glob.len(),
            nh: self.nh,
            ple: 0,
            first_shared: 0,
            fp8: false,
            bf16_sites: Default::default(),
            global: self.glob.clone(),
            ..target.clone()
        }
    }

    fn dh(&self, l: usize) -> u64 {
        if self.glob[l] {
            self.g_dh
        } else {
            self.s_dh
        }
    }
}

/// The drafter of a speculative Gemma 4 load.
#[derive(Debug, Clone)]
pub enum G4Drafter {
    /// The size's own drafter checkpoint (`-assistant`): one pass per drafted token.
    Assist(G4Assist),
    /// A published block drafter (`DFlashDraftModel`): one block pass per step.
    DFlash(dflash::G4DFlash),
}

/// Family-owned Direct drafting facts shared between loaded workers and pre-load server planning.
pub(crate) const DIRECT_DRAFTING: crate::engine::shared::spec::DirectDrafting =
    crate::engine::shared::spec::DirectDrafting {
        samples: true,
        multi_lane_width: None,
        fixed_widths: &[],
        beside_widths: Some(G4SpecCfg::beside_widths),
        lookup: None,
    };

/// A validated speculative configuration of a Gemma 4 load.
#[derive(Debug, Clone)]
pub struct G4SpecCfg {
    pub drafter: G4Drafter,
    /// Draft counts per launch, widest first (one value: fixed width).
    pub ks: Vec<u64>,
}

impl G4SpecCfg {
    /// Reads the drafter named by a `--spec` configuration. The drafter kind is read off the
    /// checkpoint's own `config.json`, whichever method name carried its directory.
    pub fn open(sc: &SpecConfig) -> Result<Self, String> {
        let Some(dir) = sc.draft_model() else {
            return Err(format!(
                "--spec {}: a Gemma 4 model drafts with a drafter checkpoint (--spec assistant, or --spec dflash2 --draft-model <dir> for a block drafter)",
                sc.method_name()
            ));
        };
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("read drafter config {}: {e}", path.display()))?;
        let is_block = Self::is_block_config(&text);
        let drafter = if is_block {
            G4Drafter::DFlash(dflash::G4DFlash::from_config_json(dir, &text)?)
        } else {
            G4Drafter::Assist(G4Assist::from_config_json(dir, &text)?)
        };
        Self::new(drafter, &sc.draft_k)
    }

    fn is_block_config(text: &str) -> bool {
        parse_json(text).ok().is_some_and(|j| {
            j.get("architectures")
                .and_then(JsonValue::as_array)
                .is_some_and(|a| {
                    a.iter().any(|x| {
                        matches!(x.as_str(), Some("DFlashDraftModel" | "DFlash2DraftModel"))
                    })
                })
                || j.get("dflash_config").is_some()
                || j.get("speculators_config").is_some()
        })
    }

    /// Draft widths of a second drafter (`--draft-beside`), matching [`G4SpecCfg::beside`].
    pub fn beside_widths(dir: &Path) -> Vec<u64> {
        let is_block = match std::fs::read_to_string(dir.join("config.json")) {
            Ok(text) => Self::is_block_config(&text),
            Err(_) => {
                let name = dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(str::to_ascii_lowercase)
                    .unwrap_or_default();
                name.contains("dflash") || crate::gguf::dflash2::is_dflash_gguf(dir)
            }
        };
        if is_block {
            dflash::G4DFlash::widths(dir)
        } else {
            vec![4]
        }
    }

    /// The drafter in `dir` with the draft widths of its kind (`--draft-beside`).
    pub fn beside(dir: &Path) -> Result<Self, String> {
        let method = SpecMethod::Assistant { draft_model: dir.to_path_buf() };
        let own = Self::open(&SpecConfig { method, draft_k: vec![4] })?;
        match own.drafter {
            G4Drafter::DFlash(_) => Self::new(own.drafter, &dflash::G4DFlash::widths(dir)),
            G4Drafter::Assist(_) => Ok(own),
        }
    }

    /// [`G4SpecCfg::info`] of a load with these drafters: the first one's name and every width.
    pub fn info_of<'a>(all: impl IntoIterator<Item = &'a Self>) -> Option<crate::engine::shared::spec::SpecInfo> {
        all.into_iter().map(Self::info).reduce(|mut a, b| {
            crate::engine::shared::spec::DirectDrafting::join_widths(&mut a.draft_k, &b.draft_k);
            a
        })
    }

    pub fn new(drafter: G4Drafter, draft_k: &[u64]) -> Result<Self, String> {
        if draft_k.is_empty() {
            return Err("--draft-k needs at least one width".into());
        }
        let mut ks: Vec<u64> = Vec::new();
        for &k in draft_k {
            if k == 0 || k + 1 > SPEC_MAX_ROWS {
                return Err(format!(
                    "--draft-k {k}: a speculative step verifies 1..={} drafts",
                    SPEC_MAX_ROWS - 1
                ));
            }
            if !ks.contains(&k) {
                ks.push(k);
            }
        }
        ks.sort_unstable_by(|a, b| b.cmp(a));
        Ok(Self { drafter, ks })
    }

    pub fn kmax(&self) -> u64 {
        self.ks[0]
    }

    /// Rows of the widest verify pass.
    pub fn max_rows(&self) -> u64 {
        self.kmax() + 1
    }

    /// What a load reports of its drafter. The size's own drafter drafts one token per pass, as an
    /// MTP head does (`mtp`); a block drafter is reported under the block drafters' name.
    pub fn info(&self) -> crate::engine::shared::spec::SpecInfo {
        let mut draft_k = self.ks.clone();
        draft_k.sort_unstable_by(|a, b| b.cmp(a));
        crate::engine::shared::spec::SpecInfo {
            method: match self.drafter {
                G4Drafter::Assist(_) => "mtp",
                G4Drafter::DFlash(_) => "dflash2",
            },
            draft_k,
            samples: DIRECT_DRAFTING.samples,
            tree: None,
            drafter_matrix: None,
        }
    }

    pub fn method_name(&self) -> &'static str {
        match self.drafter {
            G4Drafter::Assist(_) => "assistant",
            G4Drafter::DFlash(_) => "dflash",
        }
    }

    pub fn draft_dir(&self) -> &Path {
        match &self.drafter {
            G4Drafter::Assist(a) => &a.dir,
            G4Drafter::DFlash(c) => &c.dir,
        }
    }

    /// The drafter's head shapes, taps and width against the target's.
    pub(super) fn check_target(&self, d: &G4Dims) -> Result<(), String> {
        match &self.drafter {
            G4Drafter::Assist(a) => a.check_target(d, self.max_rows()),
            G4Drafter::DFlash(c) => c.check_target(d, self.max_rows()),
        }
    }
}

// ============================================================================
// Drafter weights
// ============================================================================

/// Device byte image of drafter / table tensor `name` (the forms of the target's packer: `W_qg`
/// rows in lane order inside each 128-row block, `qn_w` as an f32 table in the kernels' view).
pub(crate) fn pack_assist_weight(
    store: &SafetensorsStore,
    a: &G4Assist,
    name: &str,
) -> Result<Vec<u8>, String> {
    use crate::core::gemma4::deinterleave_channel_table;
    use crate::engine::gemma4_packer::lane_order_row;
    use crate::fp8::bf16_to_f32;

    let bytes = |full: &str, dtype: &str, elems: u64, width: u64| -> Result<&[u8], String> {
        let t = store
            .get(full)
            .map_err(|e| format!("drafter tensor '{full}': {e}"))?;
        if t.dtype != dtype || t.nbytes as u64 != elems * width {
            return Err(format!(
                "drafter tensor '{full}' is {} with {} bytes, expected {dtype} with {elems} elements",
                t.dtype, t.nbytes
            ));
        }
        store
            .tensor_bytes(full)
            .map_err(|e| format!("read '{full}': {e}"))?
            .ok_or_else(|| format!("drafter tensor '{full}' is not mapped"))
    };
    let bf = |full: &str, elems: u64| bytes(full, "BF16", elems, 2).map(<[u8]>::to_vec);
    let (h, bh) = (a.hid, a.backbone);
    match name {
        "gd_table" => return bf("model.embed_tokens.weight", a.vocab * h),
        "gd_pre" => return bf("pre_projection.weight", h * 2 * bh),
        "gd_post" => return bf("post_projection.weight", bh * h),
        "gd_w_final" => return bf("model.norm.weight", h),
        "gd_centroids" => {
            let (nc, _, _) = a.ordered.ok_or("gd_centroids on a full-table drafter")?;
            return bf("masked_embedding.centroids.weight", nc * h);
        }
        "gd_order" => {
            // int32 {vpc, clusters}: column c holds the token ids of cluster c, in the
            // checkpoint's order
            let src = bytes("masked_embedding.token_ordering", "I64", a.vocab, 8)?;
            let mut out = Vec::with_capacity(a.vocab as usize * 4);
            for &c in src.as_chunks::<8>().0 {
                let id = i64::from_le_bytes(c);
                if id < 0 || id as u64 >= a.vocab {
                    return Err(format!(
                        "drafter token_ordering holds id {id} outside the vocabulary"
                    ));
                }
                out.extend_from_slice(&(id as i32).to_le_bytes());
            }
            return Ok(out);
        }
        _ => {}
    }
    let rest = name
        .strip_prefix("gd")
        .ok_or_else(|| format!("unknown drafter tensor '{name}'"))?;
    let sep = rest
        .find('_')
        .ok_or_else(|| format!("malformed drafter tensor '{name}'"))?;
    let l: usize = rest[..sep]
        .parse()
        .map_err(|_| format!("invalid layer index in '{name}'"))?;
    if l >= a.glob.len() {
        return Err(format!("layer index out of range in '{name}'"));
    }
    let lp = format!("model.layers.{l}.");
    let qd = a.nh * a.dh(l);
    match &rest[sep + 1..] {
        "w_in" => bf(&format!("{lp}input_layernorm.weight"), h),
        "w_pa" => bf(&format!("{lp}post_attention_layernorm.weight"), h),
        "w_post" => bf(&format!("{lp}pre_feedforward_layernorm.weight"), h),
        "w_pf" => bf(&format!("{lp}post_feedforward_layernorm.weight"), h),
        "ls" => bf(&format!("{lp}layer_scalar"), 1),
        "W_gate" => bf(&format!("{lp}mlp.gate_proj.weight"), a.inter * h),
        "W_up" => bf(&format!("{lp}mlp.up_proj.weight"), a.inter * h),
        "W_down" => bf(&format!("{lp}mlp.down_proj.weight"), h * a.inter),
        "W_o" => bf(&format!("{lp}self_attn.o_proj.weight"), h * qd),
        "W_qg" => {
            let src = bytes(&format!("{lp}self_attn.q_proj.weight"), "BF16", qd * h, 2)?;
            let rb = h as usize * 2;
            let mut dst = vec![0u8; src.len()];
            for r in 0..qd {
                let (s, t) = (r as usize * rb, lane_order_row(r) as usize * rb);
                dst[t..t + rb].copy_from_slice(&src[s..s + rb]);
            }
            Ok(dst)
        }
        "qn_w" => {
            let src = bytes(&format!("{lp}self_attn.q_norm.weight"), "BF16", a.dh(l), 2)?;
            let w: Vec<f32> = src
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                .collect();
            Ok(deinterleave_channel_table(&w)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect())
        }
        other => Err(format!("unsupported drafter tensor 'gd{l}_{other}'")),
    }
}

// ============================================================================
// Width policy
// ============================================================================

/// The draft counts of an assistant that drafts alone on one lane. Code, lists and arithmetic are worth more
/// than four, prose fewer.
pub const ASSISTANT_ALONE: [u64; 2] = [6, 3];

#[cfg(test)]
mod tests {
    use super::*;

    fn assist_json(
        hid: u64,
        nh: u64,
        s_nkv: u64,
        g_nkv: &str,
        bh: u64,
        window: u64,
        ordered: bool,
    ) -> String {
        format!(
            r#"{{
              "architectures": ["Gemma4AssistantForCausalLM"],
              "backbone_hidden_size": {bh},
              "centroid_intermediate_top_k": 32,
              "model_type": "gemma4_assistant",
              "num_centroids": 2048,
              "text_config": {{
                "final_logit_softcapping": null,
                "global_head_dim": 512, "head_dim": 256,
                "hidden_activation": "gelu_pytorch_tanh",
                "hidden_size": {hid}, "hidden_size_per_layer_input": 0,
                "intermediate_size": {},
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "num_attention_heads": {nh},
                "num_global_key_value_heads": {g_nkv},
                "num_hidden_layers": 4,
                "num_key_value_heads": {s_nkv},
                "num_kv_shared_layers": 4,
                "sliding_window": {window},
                "vocab_size": 262144
              }},
              "use_ordered_embeddings": {ordered}
            }}"#,
            hid * 8
        )
    }

    fn target(tc: &str, layers: usize, every: usize) -> ModelSpec {
        let types: Vec<&str> = (0..layers)
            .map(|l| {
                if (l + 1) % every == 0 {
                    "\"full_attention\""
                } else {
                    "\"sliding_attention\""
                }
            })
            .collect();
        ModelSpec::from_config_json(&format!(
            r#"{{
              "architectures": ["Gemma4ForConditionalGeneration"],
              "model_type": "gemma4", "tie_word_embeddings": true, "eos_token_id": [1, 106],
              "text_config": {{
                "model_type": "gemma4_text", "vocab_size": 262144, "num_hidden_layers": {layers},
                "head_dim": 256, "global_head_dim": 512, "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-06, "layer_types": [{}],
                "rope_parameters": {{
                    "sliding_attention": {{"rope_theta": 10000.0, "rope_type": "default"}},
                    "full_attention": {{"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}}
                }},
                {tc}
              }}
            }}"#,
            types.join(", ")
        ))
        .unwrap()
    }

    fn b12() -> ModelSpec {
        target(
            r#""hidden_size": 3840, "intermediate_size": 15360, "num_attention_heads": 16,
            "num_key_value_heads": 8, "num_global_key_value_heads": 1, "sliding_window": 1024,
            "attention_k_eq_v": true, "hidden_size_per_layer_input": 0,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 0,
            "use_double_wide_mlp": false"#,
            48,
            6,
        )
    }

    fn e2b() -> ModelSpec {
        target(
            r#""hidden_size": 1536, "intermediate_size": 6144, "num_attention_heads": 8,
            "num_key_value_heads": 1, "num_global_key_value_heads": null, "sliding_window": 512,
            "attention_k_eq_v": false, "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 20,
            "use_double_wide_mlp": true"#,
            35,
            5,
        )
    }

    #[test]
    fn drafter_config_is_checked_against_the_target() {
        let dir = Path::new("drafter");
        let a = G4Assist::from_config_json(dir, &assist_json(1024, 16, 8, "1", 3840, 1024, false))
            .unwrap();
        assert_eq!((a.hid, a.inter, a.backbone, a.nh), (1024, 8192, 3840, 16));
        assert_eq!(a.glob, vec![false, false, false, true]);
        assert!(a.ordered.is_none());
        let d = G4Dims::from_spec(&b12(), 256).unwrap();
        a.check_target(&d, 9).unwrap();
        // another backbone, another window, another kv head count: refused by name
        for (bh, w, nkv) in [(5376u64, 1024u64, 8u64), (3840, 512, 8), (3840, 1024, 4)] {
            let o = G4Assist::from_config_json(dir, &assist_json(1024, 16, nkv, "1", bh, w, false))
                .unwrap();
            assert!(o.check_target(&d, 9).is_err());
        }
        // a checkpoint that is not a drafter of this family
        assert!(G4Assist::from_config_json(dir, r#"{"model_type": "gemma4"}"#).is_err());
        // the small sizes' ordered readout: 2048 clusters of 128 tokens, 32 looked into
        let o = G4Assist::from_config_json(dir, &assist_json(256, 4, 1, "null", 1536, 512, true))
            .unwrap();
        assert_eq!(o.ordered, Some((2048, 32, 128)));
        let de = G4Dims::from_spec(&e2b(), 256).unwrap();
        o.check_target(&de, 5).unwrap();
    }

    #[test]
    fn widths_are_validated_and_sorted() {
        let a = G4Assist::from_config_json(
            Path::new("d"),
            &assist_json(1024, 16, 8, "1", 3840, 1024, false),
        )
        .unwrap();
        let c = G4SpecCfg::new(G4Drafter::Assist(a.clone()), &[2, 6, 4, 6]).unwrap();
        assert_eq!(c.ks, vec![6, 4, 2]);
        assert_eq!((c.kmax(), c.max_rows()), (6, 7));
        assert!(G4SpecCfg::new(G4Drafter::Assist(a.clone()), &[]).is_err());
        assert!(G4SpecCfg::new(G4Drafter::Assist(a.clone()), &[0]).is_err());
        assert!(G4SpecCfg::new(G4Drafter::Assist(a), &[SPEC_MAX_ROWS]).is_err());
    }

    #[test]
    fn a_block_drafter_is_checked_against_the_target_and_its_own_block() {
        let d = G4Dims::from_spec(&b12(), 256).unwrap();
        let cfg = r#"{
            "architectures": ["DFlashDraftModel"], "block_size": 16,
            "dflash_config": {"mask_token_id": 4, "target_layer_ids": [1, 10, 19, 27, 36, 45]},
            "head_dim": 128, "hidden_act": "silu", "hidden_size": 3840, "intermediate_size": 7680,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                            "sliding_attention", "full_attention"],
            "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
            "rope_parameters": {"rope_theta": 1000000}, "sliding_window": 2048,
            "vocab_size": 262144
        }"#;
        let c = dflash::G4DFlash::from_config_json(Path::new("d"), cfg).unwrap();
        c.check_target(&d, 8).unwrap();
        assert!(c.check_target(&d, 17).is_err());
    }
}
