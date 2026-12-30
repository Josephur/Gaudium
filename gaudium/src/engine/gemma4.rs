//! The Gemma 4 text decoders (E2B, E4B, 12B, 31B): what their configuration means for a load
//! ([`G4Dims`]), their packers' names, drafters (`spec`), image input (`vision`) and audio input
//! (`audio`). The engine that runs them on the card is `gemma4/direct`.
//!
//! What the family needs from the chip:
//!
//! - **Two layer kinds, two kinds of state.** A *global* (`full_attention`) layer is causal over
//!   the whole context: its K / V live in chunk-major caches of the context's length. A *sliding*
//!   layer sees the last `W` positions only, so its K / V live in a **ring** of `RING` slots
//!   (`slot = position mod RING`, `RING` the power of two at or above `W + rows_of_a_pass - 1`):
//!   bounded HBM and a bounded number of key rows read per step, whatever the context length.
//! - **Layers without keys of their own** (the small sizes' `num_kv_shared_layers`): such a layer
//!   projects queries only and attends the ring / cache of the last layer of its kind that has
//!   keys, which already ran the same rows earlier in the pass. No K / V state at all for them.
//! - **Per-layer input embeddings** (the small sizes): one gather of a `{layers x 256}`-wide table
//!   row per token plus one GEMM of the input embedding gives every layer's 256-value input.
//! - **Readout**: tied embedding table as the lm_head (one copy in HBM), the logit soft cap on the
//!   card, and the family's own arg-max (lowest id among equal maxima, any sign) because the cap
//!   merges neighbouring BF16 logits into exact ties.

use crate::core::gemma4::Gemma4Rope;
use crate::engine::mem_report::MemReport;
use crate::engine::EngineConfig;
use crate::json::{parse_json, JsonValue};
use crate::model_spec::{ModelFamily, ModelSpec};

#[path = "gemma4_spec.rs"]
pub mod spec;
// The family on Direct-SCAL: layout, programs and runtime without Synapse graphs.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod direct;
#[cfg(feature = "rapid-family")]
pub(crate) use direct::runtime::rapid;
// Image input: the image path (a tower or the unified embedder), its preprocessing, and the
// hand-over of the soft tokens to the prefill.
#[path = "gemma4_vision.rs"]
pub mod vision;
// Audio input: the E sizes' encoder geometry, the host inputs of a clip, the request's
// admission and where a clip's soft tokens land.
#[path = "gemma4_audio.rs"]
pub mod audio;
#[path = "gemma4_insight.rs"]
mod ins_rt;

/// The step-tap description of a model this engine serves (`engine::insight::TapModel`): what
/// the features on the NIC cores and the capture read of its decode steps.
pub fn tap_model(spec: &ModelSpec) -> Result<crate::engine::insight::TapModel, String> {
    Ok(ins_rt::tap_model(&G4Dims::from_spec(spec, 1)?))
}

/// The itemised device memory of a load of `max_ctx` positions with one lane and no drafter, and its total.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn hbm_plan_report(spec: &ModelSpec, max_ctx: u64) -> Result<(MemReport, u64), String> {
    let ctx = u32::try_from(max_ctx).map_err(|_| format!("Gemma 4: a context of {max_ctx} positions"))?;
    let plan = direct::runtime::plan_for(&direct::plan::dims(spec)?, ctx, &Default::default(), None)?;
    Ok((plan.1, plan.2))
}

/// Rows of one chunk of a global layer's K / V cache (the chunked softmax kernel's `C`).
pub const G4_CHUNK: u64 = 4096;
/// Largest ring the ring softmax kernel stages.
const G4_MAX_RING: u64 = 4096;

/// Everything the programs and the packer derive from `config.json`, validated once.
#[derive(Debug, Clone)]
pub struct G4Dims {
    pub hid: u64,
    pub inter: u64,
    /// MLP width of a layer without keys of its own (`use_double_wide_mlp`: twice `inter`).
    pub inter_shared: u64,
    pub vocab: u64,
    pub n_layers: usize,
    pub nh: u64,
    pub s_nkv: u64,
    pub s_dh: u64,
    pub g_nkv: u64,
    pub g_dh: u64,
    pub window: u64,
    pub ring: u64,
    /// Global layers have no `v_proj`: V is the unweighted norm of the `k_proj` rows.
    pub keqv: bool,
    pub softcap: f32,
    /// Per-layer input width (0: the model has none).
    pub ple: u64,
    /// The token a row without one of its own (of an image or a clip) stands for in the per-layer
    /// inputs' table.
    pub pad: u32,
    /// Whether the rows of an image attend each other both ways in the sliding layers. Otherwise they
    /// attend backwards only, like text.
    pub image_blocks: bool,
    /// First layer without keys of its own (`n_layers` when every layer has keys).
    pub first_shared: usize,
    pub src_s: Option<usize>,
    pub src_g: Option<usize>,
    pub s_pairs: u64,
    pub g_pairs: u64,
    pub s_theta: f64,
    pub g_theta: f64,
    /// Projection and MLP matrices run as per-output-channel FP8 GEMMs (`engine/fp8_graph.rs`).
    pub fp8: bool,
    /// The sites whose matrices stay in BF16 beside them (`ModelSpec::bf16_sites`; Direct loads only).
    pub bf16_sites: std::collections::BTreeSet<String>,
    /// The global layers' K/V caches hold FP8 (Direct loads only).
    pub kv8: bool,
    global: Vec<bool>,
}

impl G4Dims {
    /// Whether matrix `what` (`W_o`) of layer `l` is stored in FP8.
    pub(crate) fn fp8_matrix(&self, l: usize, what: &str) -> bool {
        self.fp8 && !crate::engine::fp8_graph::kept_in_bf16(&self.bf16_sites, &format!("L{l}_{what}"))
    }

    /// Derives and checks the family's dims. `max_pass_rows` is the widest pass (prefill tile)
    /// a sliding layer's ring must hold beside its window.
    pub fn from_spec(spec: &ModelSpec, max_pass_rows: u64) -> Result<Self, String> {
        if spec.family != ModelFamily::Gemma4 {
            return Err(format!("not a Gemma 4 model: family {:?}", spec.family));
        }
        let g4 = spec
            .gemma4
            .as_ref()
            .ok_or("Gemma 4 model without its gemma4 spec block")?;
        let n_layers = spec.n_layers as usize;
        if n_layers == 0 || spec.layer_types.len() != n_layers {
            return Err(format!(
                "layer_types has {} entries for num_hidden_layers={n_layers}",
                spec.layer_types.len()
            ));
        }
        let mut global = Vec::with_capacity(n_layers);
        for (l, t) in spec.layer_types.iter().enumerate() {
            match t.as_str() {
                "full_attention" => global.push(true),
                "sliding_attention" => global.push(false),
                other => {
                    return Err(format!(
                        "layer_types[{l}] = \"{other}\": a Gemma 4 layer is sliding_attention or full_attention"
                    ))
                }
            }
        }
        if !spec.tie_word_embeddings {
            return Err("tie_word_embeddings=false: the readout reads the embedding table".into());
        }
        if !spec.hidden.is_multiple_of(128) || !spec.vocab.is_multiple_of(256) {
            return Err(format!(
                "hidden_size {} must be a multiple of 128 and vocab_size {} of 256",
                spec.hidden, spec.vocab
            ));
        }
        if (spec.rms_eps - 1e-6).abs() > 1e-12 {
            return Err(format!(
                "rms_norm_eps {}: the attention front-end kernel has eps 1e-6 as a literal",
                spec.rms_eps
            ));
        }
        if !(g4.s_rope_type.is_empty() || g4.s_rope_type == "default")
            || (g4.s_partial - 1.0).abs() > 1e-12
        {
            return Err(format!(
                "sliding rope_type \"{}\" / partial factor {}: the sliding tables rotate every pair",
                g4.s_rope_type, g4.s_partial
            ));
        }
        if !(2..=G4_MAX_RING).contains(&g4.sliding_window) {
            return Err(format!(
                "sliding_window {}: 2..{G4_MAX_RING}",
                g4.sliding_window
            ));
        }
        if g4.softcap < 0.0 || (g4.softcap > 0.0 && g4.softcap < 1.0) {
            return Err(format!("final_logit_softcapping {}", g4.softcap));
        }
        if g4.ple_dim % 128 != 0 || g4.ple_dim > 1024 {
            return Err(format!(
                "hidden_size_per_layer_input {}: a multiple of 128, at most 1024",
                g4.ple_dim
            ));
        }
        if g4.ple_dim > 0 && g4.ple_vocab != spec.vocab {
            return Err(format!(
                "vocab_size_per_layer_input {} differs from vocab_size {}",
                g4.ple_vocab, spec.vocab
            ));
        }
        if g4.kv_shared as usize >= n_layers {
            return Err(format!(
                "num_kv_shared_layers {} of {n_layers} layers: at least one layer needs keys",
                g4.kv_shared
            ));
        }
        let first_shared = n_layers - g4.kv_shared as usize;
        let (mut src_s, mut src_g) = (None, None);
        for (l, &is_g) in global.iter().enumerate().take(first_shared) {
            if is_g {
                src_g = Some(l);
            } else {
                src_s = Some(l);
            }
        }
        if !global.iter().take(first_shared).any(|&g| g) {
            return Err("no full_attention layer with keys of its own".into());
        }
        for l in 0..n_layers {
            let donor = if l < first_shared {
                0
            } else {
                let d_opt = if global[l] { src_g } else { src_s };
                d_opt.ok_or_else(|| {
                    format!(
                        "layer {l} has no keys of its own and no layer of its kind below layer {first_shared} to read them from"
                    )
                })?
            };
            let src = crate::decisions::g4l_kv_source(l as u64, first_shared as u64, donor as u64)
                as usize;
            let same_kind = src < n_layers && global[l] == global[src];
            if !crate::decisions::g4l_kv_source_valid(
                l as u64,
                first_shared as u64,
                src as u64,
                same_kind,
            ) {
                return Err(format!(
                    "layer {l} has invalid KV source {src} (first_shared={first_shared})"
                ));
            }
        }

        let need = g4.sliding_window + max_pass_rows.max(1) - 1;
        let mut ring = 256u64;
        while ring < need {
            ring *= 2;
        }
        if !crate::decisions::g4l_ring_ok(
            ring,
            g4.sliding_window,
            max_pass_rows.max(1),
            false,
            G4_MAX_RING,
        ) {
            return Err(format!(
                "sliding window {} + a pass of {max_pass_rows} rows needs a ring of {ring} slots (at most {G4_MAX_RING})",
                g4.sliding_window
            ));
        }

        let s_pairs = Gemma4Rope::rotated_pairs(&g4.s_rope_type, g4.s_partial, spec.head_dim);
        let g_pairs = Gemma4Rope::rotated_pairs(&g4.g_rope_type, g4.g_partial, g4.global_head_dim);
        // One table vector pair per 128 rotated pairs; the kernels take at most half a head.
        for (kind, pairs, dh) in [
            ("sliding", s_pairs, spec.head_dim),
            ("global", g_pairs, g4.global_head_dim),
        ] {
            if pairs == 0 || pairs.div_ceil(128) > dh / 256 {
                return Err(format!(
                    "{kind} RoPE: {pairs} rotated pairs for a head of {dh} channels"
                ));
            }
        }

        Ok(Self {
            hid: spec.hidden,
            inter: spec.intermediate,
            inter_shared: spec.intermediate * if g4.double_wide_mlp { 2 } else { 1 },
            vocab: spec.vocab,
            n_layers,
            nh: spec.n_heads,
            s_nkv: spec.n_kv_heads,
            s_dh: spec.head_dim,
            g_nkv: g4.global_kv_heads,
            g_dh: g4.global_head_dim,
            window: g4.sliding_window,
            ring,
            keqv: g4.k_eq_v,
            softcap: g4.softcap as f32,
            ple: g4.ple_dim,
            pad: u32::try_from(g4.pad_id).unwrap_or(0),
            image_blocks: g4.bidirectional_vision,
            first_shared,
            src_s,
            src_g,
            s_pairs,
            g_pairs,
            s_theta: g4.s_theta,
            g_theta: g4.g_theta,
            fp8: spec.fp8_weights,
            bf16_sites: spec.bf16_sites.clone(),
            kv8: crate::decisions::kv_is_fp8(spec.kv_dtype),
            global,
        })
    }

    pub fn is_global(&self, l: usize) -> bool {
        self.global[l]
    }

    pub fn is_shared(&self, l: usize) -> bool {
        l >= self.first_shared
    }

    /// MLP width of layer `l`.
    pub fn layer_inter(&self, l: usize) -> u64 {
        if self.is_shared(l) {
            self.inter_shared
        } else {
            self.inter
        }
    }

    /// `(kv heads, head width)` of a layer kind.
    pub fn heads(&self, glob: bool) -> (u64, u64) {
        if glob {
            (self.g_nkv, self.g_dh)
        } else {
            (self.s_nkv, self.s_dh)
        }
    }

    /// The layer whose K / V layer `l` attends (itself unless it has no keys of its own).
    pub fn kv_source(&self, l: usize) -> usize {
        let donor = if self.is_global(l) {
            self.src_g.unwrap_or(0)
        } else {
            self.src_s.unwrap_or(0)
        };
        crate::decisions::g4l_kv_source(l as u64, self.first_shared as u64, donor as u64) as usize
    }
}

/// Reads `max_position_embeddings` and the generation config's extra end-of-sequence ids.
pub(crate) fn read_model_limits(cfg: &EngineConfig) -> (u64, Vec<i32>) {
    let mut max_pos = 0u64;
    if let Ok(txt) = std::fs::read_to_string(cfg.model_dir.join("config.json")) {
        if let Ok(root) = parse_json(&txt) {
            let tc = root.get("text_config").unwrap_or(&root);
            max_pos = tc
                .get("max_position_embeddings")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0);
        }
    }
    let mut eos = Vec::new();
    if let Ok(txt) = std::fs::read_to_string(cfg.model_dir.join("generation_config.json")) {
        if let Ok(root) = parse_json(&txt) {
            if let Some(v) = root.get("eos_token_id") {
                if let Some(id) = v.as_i64() {
                    eos.push(id as i32);
                } else if let Some(arr) = v.as_array() {
                    eos.extend(arr.iter().filter_map(JsonValue::as_i64).map(|x| x as i32));
                }
            }
        }
    }
    (max_pos, eos)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn spec_json(extra_tc: &str, layers: usize, global_every: usize) -> String {
        let types: Vec<&str> = (0..layers)
            .map(|l| {
                if (l + 1) % global_every == 0 {
                    "\"full_attention\""
                } else {
                    "\"sliding_attention\""
                }
            })
            .collect();
        format!(
            r#"{{
              "architectures": ["Gemma4ForConditionalGeneration"],
              "model_type": "gemma4",
              "tie_word_embeddings": true,
              "eos_token_id": [1, 106],
              "text_config": {{
                "model_type": "gemma4_text",
                "vocab_size": 262144, "num_hidden_layers": {layers},
                "head_dim": 256, "global_head_dim": 512, "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-06,
                "layer_types": [{}],
                "rope_parameters": {{
                    "sliding_attention": {{"rope_theta": 10000.0, "rope_type": "default"}},
                    "full_attention": {{"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}}
                }},
                {extra_tc}
              }}
            }}"#,
            types.join(", ")
        )
    }

    pub(crate) fn e2b() -> ModelSpec {
        let tc = r#""hidden_size": 1536, "intermediate_size": 6144, "num_attention_heads": 8,
            "num_key_value_heads": 1, "num_global_key_value_heads": null, "sliding_window": 512,
            "attention_k_eq_v": false, "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 20,
            "use_double_wide_mlp": true"#;
        ModelSpec::from_config_json(&spec_json(tc, 35, 5)).unwrap()
    }

    pub(crate) fn e4b() -> ModelSpec {
        let tc = r#""hidden_size": 2560, "intermediate_size": 10240, "num_attention_heads": 8,
            "num_key_value_heads": 2, "num_global_key_value_heads": null, "sliding_window": 512,
            "attention_k_eq_v": false, "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 18,
            "use_double_wide_mlp": false"#;
        ModelSpec::from_config_json(&spec_json(tc, 42, 6)).unwrap()
    }

    pub(crate) fn b12() -> ModelSpec {
        let tc = r#""hidden_size": 3840, "intermediate_size": 15360, "num_attention_heads": 16,
            "num_key_value_heads": 8, "num_global_key_value_heads": 1, "sliding_window": 1024,
            "attention_k_eq_v": true, "hidden_size_per_layer_input": 0,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 0,
            "use_double_wide_mlp": false"#;
        ModelSpec::from_config_json(&spec_json(tc, 48, 6)).unwrap()
    }

    pub(crate) fn b31() -> ModelSpec {
        ModelSpec::from_config_json(&b31_config()).unwrap()
    }

    /// The config.json of [`b31`].
    pub(crate) fn b31_config() -> String {
        let tc = r#""hidden_size": 5376, "intermediate_size": 21504, "num_attention_heads": 32,
            "num_key_value_heads": 16, "num_global_key_value_heads": 4, "sliding_window": 1024,
            "attention_k_eq_v": true, "hidden_size_per_layer_input": 0,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 0,
            "use_double_wide_mlp": false"#;
        spec_json(tc, 60, 6)
    }

    #[test]
    fn dims_of_the_small_and_the_large_size() {
        let s = e2b();
        s.validate().unwrap();
        let d = G4Dims::from_spec(&s, 256).unwrap();
        assert_eq!(d.ring, 1024); // window 512 + a 256-row tile
        assert_eq!(d.first_shared, 15);
        assert_eq!((d.src_s, d.src_g), (Some(13), Some(14)));
        assert_eq!(d.kv_source(3), 3);
        assert_eq!(d.kv_source(20), 13);
        assert_eq!(d.kv_source(34), 14);
        assert_eq!(d.layer_inter(14), 6144);
        assert_eq!(d.layer_inter(15), 12288);
        assert_eq!((d.s_pairs, d.g_pairs), (128, 64));
        assert_eq!(d.heads(true), (1, 512));

        let b = b31();
        b.validate().unwrap();
        let d = G4Dims::from_spec(&b, 256).unwrap();
        assert_eq!(d.ring, 2048);
        assert_eq!(d.first_shared, 60);
        assert!(d.keqv);
        // a pass too wide for the ring kernel is refused with the numbers
        assert!(G4Dims::from_spec(&b, 4096).is_err());
        // image rows attend both ways only where the checkpoint says so, and stand for its pad token
        assert!(!d.image_blocks);
        let mut b = b;
        let g4 = b.gemma4.as_mut().unwrap();
        (g4.bidirectional_vision, g4.pad_id) = (true, 3);
        let d = G4Dims::from_spec(&b, 256).unwrap();
        assert_eq!((d.image_blocks, d.pad), (true, 3));
    }

    #[test]
    fn a_layer_without_keys_reads_an_earlier_layer_of_its_kind() {
        use crate::decisions::g4l_kv_source_valid;
        for (label, s) in [("e2b", e2b()), ("12b", b12()), ("31b", b31())] {
            let d = G4Dims::from_spec(&s, 256).unwrap();
            let first = d.first_shared as u64;
            for l in 0..d.n_layers {
                let src = d.kv_source(l);
                let same_kind = d.is_global(l) == d.is_global(src);
                assert!(g4l_kv_source_valid(l as u64, first, src as u64, same_kind), "{label} layer {l}");
                if d.is_shared(l) {
                    assert!(src < d.first_shared, "{label} shared layer {l} -> {src}");
                } else {
                    assert_eq!(src, l);
                }
            }
            // a source of the other attention kind is refused
            assert!(!g4l_kv_source_valid(first, first, 0, false));
        }
    }

    #[test]
    fn a_ring_holds_the_window_and_the_pass_to_the_row() {
        use crate::decisions::g4l_ring_ok;
        // `window + max(rows, 1) - 1` rows, and two more with the assistant (`window + rows + 1`)
        for (ring, window, rows, assistant, ok) in [
            (512, 512, 1, false, true),
            (511, 512, 1, false, false),
            (513, 512, 1, false, false),
            (768, 512, 256, false, true),
            (514, 512, 1, true, true),
            (513, 512, 1, true, false),
            (512, 512, 1, true, false),
            (257, 252, 4, true, true),
            (256, 252, 4, true, false),
            (513, 512, 0, true, true),
            (512, 512, 0, true, false),
            (1024, 512, 5, true, true),
            (2048, 1024, 5, true, true),
        ] {
            // `513` rows are enough for a pass of one: only the kernel's own bound refuses them
            let most = if (ring, assistant) == (513, false) { 512 } else { G4_MAX_RING };
            assert_eq!(g4l_ring_ok(ring, window, rows, assistant, most), ok, "{ring} {window} {rows} {assistant}");
        }
        assert!(g4l_ring_ok(514, 512, 1, true, 514));
        assert!(!g4l_ring_ok(514, 512, 1, true, 513));
    }

    #[test]
    fn lanes_take_every_drafter_and_media_runs_alone() {
        use crate::decisions::{g4l_job_exclusive, g4l_lanes_allowed, G4LaneDrafter};
        for drafter in [G4LaneDrafter::G4LdNone, G4LaneDrafter::G4LdAssist, G4LaneDrafter::G4LdDFlash] {
            assert!(g4l_lanes_allowed(false, drafter));
        }
        assert!(!g4l_lanes_allowed(true, G4LaneDrafter::G4LdNone));
        for (images, audio) in [(false, false), (false, true), (true, false), (true, true)] {
            assert_eq!(g4l_job_exclusive(images, audio), images || audio);
        }
    }
}
