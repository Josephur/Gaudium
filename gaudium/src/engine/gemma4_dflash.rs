//! A published block drafter behind a Gemma 4 target: its configuration. Gemma 4 Direct runs both
//! published forms (`gemma4/direct/block.rs`).
//!
//! This is a child module of `engine::gemma4::spec` (declared there with `#[path]`).
//!
//! The drafter never runs the context tokens. What it computes:
//! - **context** (incremental): for every verified target row, `hidden_norm(fc(concat of the
//!   target's tapped layer outputs))`, then each drafter layer's own K / V projections of that
//!   row (key norm with a weight, RoPE at the row's position). A layer with a sliding window
//!   keeps its context K / V in a **ring** (`slot = position mod ring`): bounded HBM and a bounded
//!   pass whatever the context; a full-attention layer keeps a cache of the context's length.
//! - **block**: rows `[anchor, mask, mask, ..]` at the positions from the anchor on, embedded as
//!   plain rows of the target's table, through the layers (pre-norm attention and SwiGLU MLP). A
//!   windowed layer's row sees the context inside its window and the block rows up to its own; a
//!   full layer's row sees the whole context and the whole block.
//! - **readout**: final norm, the target's tied table, arg-max per row: row `t >= 1` drafts the
//!   token of its own position (the soft cap is monotone and left out).
//!
//! The drafter only proposes: the verify decides every token.

use super::*;

/// Block rows the block-attention front end stages keys for.
const MAX_BLOCK: u64 = 16;

/// The heads of a block drafter's attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Heads {
    pub queries: u64,
    pub kv: u64,
    pub width: u64,
}

/// The checkpoint contract read from `<draft dir>/config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct G4DFlash {
    pub dir: PathBuf,
    pub hid: u64,
    pub inter: u64,
    pub vocab: u64,
    pub heads: Heads,
    /// Block rows the checkpoint was trained with (the anchor and `block - 1` drafts).
    pub block: u64,
    pub mask_id: i32,
    /// Sliding window of the windowed layers, in positions.
    pub window: u64,
    pub theta: f64,
    /// Target layers whose output feeds the drafter's context.
    pub taps: Vec<usize>,
    /// Per layer: full attention (a context cache) instead of a sliding window (a ring).
    pub full: Vec<bool>,
    /// Whether a windowed layer's row sees the block rows up to its own only (a full layer's sees all).
    pub causal: bool,
    /// The DFlash2 form: convolutions around the attention and the MLP, and a selector that picks the
    /// drafts among the best candidates of each row.
    pub second: bool,
}

/// What the DFlash2 kernels are written for: channels of a convolution group, its taps, the candidates of
/// a row and the rank of the selector's tables.
const SECOND: [(&str, u64); 4] = [("conv_group_size", 16), ("conv_kernel_size", 2), ("selector_top_k", 16), ("selector_rank", 256)];

impl G4DFlash {
    /// Reads either published form: the drafter's own fields with a `dflash_config`, or a speculators
    /// file, whose decoder is in `transformer_layer_config`.
    // TODO(rusty-bends-overhaul): an accepted drafter has whole heads over its kv heads, layers of the two
    // known kinds and only the convolutions and tables its kernels are written for.
    pub fn from_config_json(dir: &Path, text: &str) -> Result<Self, String> {
        let bad = |what: &str| format!("block drafter {}: {what}", dir.display());
        let j = parse_json(text).map_err(|e| bad(&format!("config.json: {e:?}")))?;
        let named = |name: &str| {
            let all = j.get("architectures").and_then(JsonValue::as_array).unwrap_or_default();
            all.iter().any(|x| x.as_str() == Some(name))
        };
        let own = j.get("dflash_config");
        let second = named("DFlash2DraftModel");
        if !second && !named("DFlashDraftModel") {
            return Err(bad("architectures names neither DFlashDraftModel nor DFlash2DraftModel"));
        }
        let layers = j.get("transformer_layer_config").unwrap_or(&j);
        // (a drafter's own fields stand in either place)
        let of = |k: &str| own.and_then(|o| o.get(k)).or_else(|| j.get(k));
        let num = |o: &JsonValue, k: &str| o.get(k).and_then(JsonValue::as_u64).unwrap_or(0);
        let own_num = |k: &str| of(k).and_then(JsonValue::as_u64);
        for (k, want) in SECOND {
            match own_num(k) {
                None if !second => {}
                Some(got) if second && got == want => {}
                got => return Err(bad(&format!("{k} {got:?} on a {} drafter", if second { "DFlash2" } else { "DFlash" }))),
            }
        }
        let flag = |k: &str| of(k).and_then(JsonValue::as_bool);
        if flag("sample_from_anchor") == Some(true) {
            return Err(bad("drafts from the anchor row"));
        }
        let act = layers.get("hidden_act").and_then(JsonValue::as_str).unwrap_or("");
        if act != "silu" {
            return Err(bad(&format!("hidden_act \"{act}\"")));
        }
        if layers.get("attention_bias").and_then(JsonValue::as_bool) == Some(true) {
            return Err(bad("projections with a bias"));
        }
        let mut full = Vec::new();
        for x in layers.get("layer_types").and_then(JsonValue::as_array).ok_or_else(|| bad("no layer_types"))? {
            match x.as_str() {
                Some("full_attention") => full.push(true),
                Some("sliding_attention") => full.push(false),
                other => return Err(bad(&format!("layer type {other:?}"))),
            }
        }
        // A speculators file counts the embedding as state 0, so its state i is layer i - 1's output.
        let (ids, first) = match (own.and_then(|o| o.get("target_layer_ids")), j.get("aux_hidden_state_layer_ids")) {
            (Some(v), _) => (v, 0),
            (None, Some(v)) => (v, 1),
            (None, None) => return Err(bad("names no target layers")),
        };
        let ids = ids.as_array().ok_or_else(|| bad("target layers"))?;
        let taps = ids.iter().map(|v| v.as_u64()?.checked_sub(first).map(|x| x as usize)).collect::<Option<Vec<_>>>();
        let causal = match layers.get("is_causal").and_then(JsonValue::as_bool) {
            Some(causal) => causal,
            None => flag("sliding_window_non_causal") != Some(true),
        };
        let vocab = num(layers, "vocab_size");
        let c = Self {
            dir: dir.to_path_buf(),
            hid: num(layers, "hidden_size"),
            inter: num(layers, "intermediate_size"),
            vocab,
            heads: Heads { queries: num(layers, "num_attention_heads"), kv: num(layers, "num_key_value_heads"), width: num(layers, "head_dim") },
            block: own_num("block_size").unwrap_or(0),
            mask_id: of("mask_token_id").and_then(JsonValue::as_i64).ok_or_else(|| bad("no mask_token_id"))? as i32,
            window: num(layers, "sliding_window"),
            theta: layers
                .get("rope_parameters")
                .and_then(|r| r.get("rope_theta"))
                .or_else(|| layers.get("rope_theta"))
                .and_then(JsonValue::as_f64)
                .ok_or_else(|| bad("no rope_theta"))?,
            taps: taps.ok_or_else(|| bad("target layers"))?,
            full,
            causal,
            second,
        };
        if own_num("draft_vocab_size").is_some_and(|v| v != vocab) {
            return Err(bad("a vocabulary of its own"));
        }
        if c.full.len() as u64 != num(layers, "num_hidden_layers") || c.full.is_empty() {
            return Err(bad("layer_types does not have num_hidden_layers entries"));
        }
        if c.hid == 0 || c.inter == 0 || c.taps.is_empty() {
            return Err(bad("hidden_size / intermediate_size / target layers"));
        }
        let Heads { queries, kv, width } = c.heads;
        if kv == 0 || width == 0 || queries == 0 || !queries.is_multiple_of(kv) {
            return Err(bad(&format!("{queries} query heads over {kv} of {width} channels")));
        }
        if !(2..=MAX_BLOCK).contains(&c.block) {
            return Err(bad(&format!("block_size {} (2..={MAX_BLOCK})", c.block)));
        }
        if c.full.iter().any(|&f| !f) && (c.window < 2 || c.window > G4_MAX_RING / 2) {
            return Err(bad(&format!("sliding_window {}", c.window)));
        }
        Ok(c)
    }

    /// The draft widths of a load that names none: the whole block and about half of it, or 7 where the
    /// checkpoint cannot be read (its load says why).
    pub fn widths(dir: &Path) -> Vec<u64> {
        let config = std::fs::read_to_string(dir.join("config.json")).map_err(|e| e.to_string());
        match config.and_then(|text| Self::from_config_json(dir, &text)) {
            Ok(c) if c.block > 2 => vec![c.block - 1, (c.block - 1) / 2],
            _ => vec![7],
        }
    }

    pub fn check_target(&self, d: &G4Dims, max_rows: u64) -> Result<(), String> {
        let bad = |what: String| format!("block drafter {}: {what}", self.dir.display());
        if self.hid != d.hid || self.vocab != d.vocab {
            return Err(bad(format!(
                "hidden {} / vocab {} are not the target's {} / {}",
                self.hid, self.vocab, d.hid, d.vocab
            )));
        }
        if let Some(&l) = self.taps.iter().find(|&&l| l >= d.n_layers) {
            return Err(bad(format!(
                "taps layer {l} of a {}-layer target",
                d.n_layers
            )));
        }
        if max_rows > self.block {
            return Err(bad(format!(
                "--draft-k {}: the checkpoint drafts {} tokens per block",
                max_rows - 1,
                self.block - 1
            )));
        }
        Ok(())
    }

    /// Slots of a windowed layer's context ring: a power of two holding the window beside the
    /// widest context pass (`pass_rows`: a prefill tile or the verify rows).
    pub fn ring(&self, pass_rows: u64) -> u64 {
        let mut r = 256u64;
        while r < self.window + pass_rows.max(64) {
            r *= 2;
        }
        r
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(in crate::engine::gemma4) const CFG_12B: &str = r#"{
        "architectures": ["DFlashDraftModel"],
        "block_size": 16,
        "dflash_config": {"mask_token_id": 4, "target_layer_ids": [1, 10, 19, 27, 36, 45]},
        "head_dim": 128, "hidden_act": "silu", "hidden_size": 3840, "intermediate_size": 7680,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                        "sliding_attention", "full_attention"],
        "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
        "sliding_window": 2048, "vocab_size": 262144
    }"#;

    pub(crate) const CFG_31B: &str = r#"{
        "architectures": ["DFlash2DraftModel"],
        "aux_hidden_state_layer_ids": [1, 17, 29, 47, 59],
        "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "draft_vocab_size": 262144,
        "mask_token_id": 4, "sample_from_anchor": false, "selector_rank": 256, "selector_top_k": 16,
        "sliding_window_non_causal": true, "speculators_config": {"algorithm": "dflash2"},
        "transformer_layer_config": {
            "attention_bias": false, "head_dim": 256, "hidden_act": "silu", "hidden_size": 5376,
            "intermediate_size": 21504, "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 16,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}, "sliding_window": 2048, "vocab_size": 262144
        }
    }"#;

    #[test]
    fn config_contract_is_read_and_checked() {
        let c = G4DFlash::from_config_json(Path::new("d"), CFG_12B).unwrap();
        assert_eq!((c.hid, c.inter, c.block, c.mask_id), (3840, 7680, 16, 4));
        assert_eq!(c.taps, vec![1, 10, 19, 27, 36, 45]);
        assert_eq!(c.full, vec![false, false, false, false, true]);
        assert_eq!((c.window, c.theta), (2048, 1.0e6));
        // the ring holds the window beside a context pass
        assert_eq!(c.ring(8), 4096);
        assert_eq!(c.ring(256), 4096);
        assert!(c.causal && !c.second);
        // the selector form is another drafter
        let sel = CFG_12B.replace("\"mask_token_id\": 4,", "\"mask_token_id\": 4, \"selector_rank\": 256,");
        assert!(G4DFlash::from_config_json(Path::new("d"), &sel).is_err());
        let of = |from: &str, to: &str| G4DFlash::from_config_json(Path::new("d"), &CFG_12B.replace(from, to));
        assert!(of("\"num_attention_heads\": 32", "\"num_attention_heads\": 12").is_err());
        assert!(of("\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"").is_err());
    }

    #[test]
    fn a_load_drafts_the_whole_block_or_half_of_it() {
        let dir = std::env::temp_dir().join(format!("gaudium-g4-block-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (text, widths) in [(CFG_12B, vec![15, 7]), (CFG_31B, vec![7, 3]), ("{}", vec![7])] {
            std::fs::write(dir.join("config.json"), text).unwrap();
            assert_eq!(G4DFlash::widths(&dir), widths);
        }
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(G4DFlash::widths(&dir), [7]);
    }

    #[test]
    fn a_speculators_file_names_states_and_its_decoder_in_place() {
        let c = G4DFlash::from_config_json(Path::new("d"), CFG_31B).unwrap();
        assert_eq!((c.hid, c.inter, c.block, c.mask_id, c.vocab), (5376, 21_504, 8, 4, 262_144));
        assert_eq!(c.heads, Heads { queries: 32, kv: 16, width: 256 });
        // state 1 is what the first layer leaves
        assert_eq!(c.taps, [0, 16, 28, 46, 58]);
        assert!(c.second && !c.causal && c.full == [false; 5]);
        let of = |from: &str, to: &str| G4DFlash::from_config_json(Path::new("d"), &CFG_31B.replace(from, to));
        assert!(of("\"selector_rank\": 256", "\"selector_rank\": 128").is_err());
        assert!(of("\"conv_group_size\": 16,", "").is_err());
        assert!(of("\"sample_from_anchor\": false", "\"sample_from_anchor\": true").is_err());
        assert!(of("[1, 17,", "[0, 17,").is_err(), "the embedding is no layer's output");
        assert!(of("\"draft_vocab_size\": 262144", "\"draft_vocab_size\": 32000").is_err());
    }
}
