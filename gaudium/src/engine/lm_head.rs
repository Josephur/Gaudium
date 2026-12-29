//! The readout matrix (`lm_head`) of the Qwen3-family engines: BF16 by default, or, as an opt-in
//! (`--lm-head fp8`), `fp8_143` codes read by the matrix engine's FP8 GEMM.
//!
//! ```text
//! BF16 (default)  logits {V, T} = gemm(h {H, T}, W_lm {H, V} bf16)          (or the tied embed_table)
//! FP8  (opt-in)   hq {H, T} fp8 = convert_to_fp8_bf16(h, lm_head_cs {1})    lm_head_cs = 2^k
//!                 logits {V, T} = fp8_gemm_bf16(hq, W_lm8 {H, V} fp8,
//!                                               lm_head_sa {1}, W_lm8_scale {V})
//! ```
//!
//! - **One matrix per load.** Which one is the verified `lm_head_plan` (the request, tied
//!   embeddings, the engine family, the trunk's precision); every recipe of the load reads it
//!   through [`add_lm_head`], and the load is refused by the verified `lm_head_set_ok` when its
//!   recipes disagree. The K=0 readout, the verify steps and a drafter that shares the full
//!   readout then read the same bytes, so the FP8 head's K=0 stream is the reference of its
//!   speculation (a precision of its own: not the BF16 head's stream).
//! - **Weights.** One scale per vocabulary row: a power of two (`fp8`, an exact dequantising
//!   multiply) or the row's `amax / 240` (`fp8-amax`, the row's largest weight on the top code).
//! - **Activations.** The readout's input is the final norm's output, whose elements are bounded
//!   by the norm itself: `|h_i| <= sqrt(H) * |g_i|` (`g` = the norm's gain). The cast scale is the
//!   largest power of two that keeps that bound on the grid ([`cast_scale`]), so it is a function
//!   of the checkpoint alone: no calibration pass, and no input can saturate the cast. A drafter
//!   that shares the full readout casts its own final rows with the same scale; a draft is a
//!   guess, so a saturated draft row can only cost an acceptance.
//! - **Drafter tables and draft vocabularies** are built on the host from the checkpoint's BF16
//!   `lm_head` (`WeightPacker::pack_weight("W_lm")`), whatever the device holds.

use crate::fp8::{ActScale, FP8_MAX};
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::graph::{DataType as SynDataType, GraphBuilder, TensorId};
use crate::verified::{lm_head_is_fp8, lm_head_plan, lm_head_refused, lm_head_set_ok, LmHeadPlan};

/// The BF16 readout matrix `{H, V}` of an untied model.
pub const BF16_NAME: &str = "W_lm";
/// The FP8 codes `{H, V}` of the readout matrix.
pub const FP8_NAME: &str = "W_lm8";
/// Their scales, one per vocabulary row (`f32 {V}`).
pub const FP8_SCALE: &str = "W_lm8_scale";
/// The readout's activation cast scale `2^k` (`f32 {1}`).
pub const CAST_CS: &str = "lm_head_cs";
/// Its inverse `2^-k` (`f32 {1}`).
pub const CAST_SA: &str = "lm_head_sa";
/// Suffix of the cast of a readout input (`<input>_lmq`): not `_xq`, the trunk's site casts,
/// whose scales are the calibration table's.
const CAST_SUFFIX: &str = "_lmq";

/// Device precision of the readout matrix, as asked for (`--lm-head`) and as a load runs it
/// (`ModelSpec::lm_head`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LmHeadPrecision {
    /// The checkpoint's BF16 matrix (or the tied embedding table).
    #[default]
    Bf16,
    /// `fp8_143` codes, one power-of-two scale per vocabulary row.
    Fp8,
    /// `fp8_143` codes, each row scaled by its own `amax / 240`.
    Fp8Amax,
}

impl LmHeadPrecision {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "bf16" => Some(Self::Bf16),
            "fp8" => Some(Self::Fp8),
            "fp8-amax" => Some(Self::Fp8Amax),
            _ => None,
        }
    }

    pub fn is_fp8(self) -> bool {
        self != Self::Bf16
    }

    /// The name the flag takes for this precision.
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Fp8Amax => "fp8-amax",
        }
    }
}

/// Does this engine family build the FP8 readout? The Qwen3-family engine's dense and
/// mixture-of-experts models (plain final RMSNorm) and Qwen4-MoE (per-stream final
/// hyper-connection RMSNorm averaged across streams), both with analytical cast-scale bounds.
pub fn family_builds_fp8(family: ModelFamily) -> bool {
    matches!(
        family,
        ModelFamily::Qwen3
            | ModelFamily::Qwen3Moe
            | ModelFamily::Qwen35Dense
            | ModelFamily::Qwen35Moe
            | ModelFamily::Qwen4Moe
    )
}

/// Settles the readout precision of a load into `spec.lm_head` (before any graph is built), or
/// refuses the load with the reason. Runs after the trunk's precision is settled
/// (`spec.fp8_weights` / `spec.fp8_moe_experts`).
pub fn resolve(
    req: LmHeadPrecision,
    spec: &mut ModelSpec,
    verbose: bool,
) -> Result<(), String> {
    spec.lm_head = LmHeadPrecision::Bf16;
    // TODO(rusty-bends-overhaul): distinguish dense FP8 vs hybrid routed-MoE FP8 in lm_head_plan if needed
    let plan = lm_head_plan(
        req.is_fp8(),
        spec.tie_word_embeddings,
        family_builds_fp8(spec.family),
        spec.has_fp8_moe(),
    );
    if lm_head_refused(plan) {
        let why = match plan {
            LmHeadPlan::LmHeadRefuseTied => {
                "this model's embedding table is its readout matrix (tied embeddings), and the \
                 token lookup needs it in BF16"
                    .to_owned()
            }
            LmHeadPlan::LmHeadRefuseTrunk => {
                "the trunk runs BF16 weights; the FP8 readout goes with FP8 weights \
                 (--precision fp8, --precision hybrid-moe-fp8 on Qwen4-MoE, or a block-FP8 checkpoint under auto)"
                    .to_owned()
            }
            _ => format!(
                "the {:?} engine has no FP8 readout (it is built for the Qwen3-family and \
                 Qwen4-MoE models)",
                spec.family
            ),
        };
        return Err(format!("--lm-head {}: {why}", req.name()));
    }
    if lm_head_is_fp8(plan) {
        spec.lm_head = req;
    }
    if verbose && lm_head_is_fp8(plan) {
        eprintln!(
            "[gaudium] lm-head: FP8 codes, {} (opt-in --lm-head {}; a precision of its own: its \
             K=0 stream is not the BF16 head's)",
            match req {
                LmHeadPrecision::Fp8Amax => "each row scaled by its amax / 240",
                _ => "one power-of-two scale per vocabulary row",
            },
            req.name()
        );
    }
    Ok(())
}

/// The device matrix the readout GEMM reads: the tied embedding table, the BF16 `lm_head`, or
/// its FP8 codes.
pub fn weight_name(spec: &ModelSpec) -> &'static str {
    if spec.tie_word_embeddings {
        "embed_table"
    } else if spec.lm_head.is_fp8() {
        FP8_NAME
    } else {
        BF16_NAME
    }
}

/// Every device tensor the readout GEMM binds besides its input and output.
pub fn device_tensors(spec: &ModelSpec) -> &'static [&'static str] {
    if spec.tie_word_embeddings {
        &["embed_table"]
    } else if spec.lm_head.is_fp8() {
        &[FP8_NAME, FP8_SCALE, CAST_CS, CAST_SA]
    } else {
        &[BF16_NAME]
    }
}

/// Is `name` one of the FP8 readout's device tensors (codes, row scales, cast scales)?
pub fn is_fp8_tensor(name: &str) -> bool {
    matches!(name, FP8_NAME | FP8_SCALE | CAST_CS | CAST_SA)
}

/// Appends the readout `y {V, T} = lm_head . x {H, T}` over every vocabulary row, in the load's
/// readout precision (module docs). `x` is a BF16 tensor of final-norm rows: the target's
/// `h_final`, or the final rows of a drafter that shares the full readout.
pub(crate) fn add_lm_head(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    t: u64,
    y_name: &str,
    y_persistent: bool,
) -> TensorId {
    let (hid, vocab) = (spec.hidden, spec.vocab);
    let w_name = weight_name(spec);
    if w_name != FP8_NAME {
        return if y_persistent {
            crate::engine::qwen3::add_linear_bf16(gb, x, w_name, hid, vocab, t, y_name)
        } else {
            crate::engine::qwen3::add_linear_bf16_interm(gb, x, w_name, hid, vocab, t, y_name)
        };
    }
    assert_eq!(
        gb.tensor_dtype(x),
        SynDataType::Bf16,
        "the FP8 readout casts BF16 rows: '{}' is not BF16",
        gb.tensor_name(x)
    );
    let site = gb.tensor_name(x).to_owned();
    let cs = gb.get_or_add_persistent_tensor(CAST_CS, SynDataType::Float, &[1]);
    let sa = gb.get_or_add_persistent_tensor(CAST_SA, SynDataType::Float, &[1]);
    let xq = crate::engine::fp8_graph::cast_to_fp8(
        gb,
        x,
        cs,
        &format!("{site}{CAST_SUFFIX}"),
        &format!("{site}_lmcast"),
        hid,
        t,
    );
    crate::engine::fp8_graph::fp8_gemm(
        gb, xq, sa, FP8_NAME, FP8_SCALE, hid, vocab, t, y_name, y_persistent,
    )
}

/// Which readout matrices the recipes of a load bind as device tensors: gathered while the
/// recipes are built, checked once before the memory plan is made ([`Self::check`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BoundHead {
    /// A recipe binds the BF16 readout matrix [`BF16_NAME`].
    pub bf16: bool,
    /// A recipe binds the FP8 codes [`FP8_NAME`].
    pub codes: bool,
}

impl BoundHead {
    /// Notes one persistent tensor name of a recipe.
    pub fn note(&mut self, name: &str) {
        self.bf16 |= name == BF16_NAME;
        self.codes |= name == FP8_NAME;
    }

    /// Notes every persistent tensor of a graph.
    pub fn note_graph(&mut self, gb: &GraphBuilder) {
        for (name, ..) in gb.persistent_tensor_specs() {
            self.note(&name);
        }
    }

    pub fn merge(&mut self, other: BoundHead) {
        self.bf16 |= other.bf16;
        self.codes |= other.codes;
    }

    /// Refuses a load whose recipes do not agree on the readout matrix (the verified
    /// `lm_head_set_ok`): the K=0 readout, the verify steps and the drafters that share the
    /// readout must read the one matrix the load runs.
    pub fn check(&self, spec: &ModelSpec) -> Result<(), String> {
        if lm_head_set_ok(spec.lm_head.is_fp8(), self.bf16, self.codes) {
            return Ok(());
        }
        let bound = match (self.bf16, self.codes) {
            (true, true) => "both W_lm and W_lm8",
            (true, false) => "W_lm",
            (false, true) => "W_lm8",
            (false, false) => "no readout matrix",
        };
        Err(format!(
            "readout matrix: the load runs the {} head, but its recipes bind {bound}: every \
             recipe must read the one matrix",
            spec.lm_head.name()
        ))
    }
}

/// The gain the final norm multiplies its normalised rows by: `w`, or `1 + w` for the
/// zero-centred norm.
fn gain(w: f32, norm_plus1: bool) -> f32 {
    if norm_plus1 {
        1.0 + w
    } else {
        w
    }
}

/// The readout's activation cast scale, from the final norm's weight `w {H}`.
///
/// A normalised row `x / sqrt(mean(x^2) + eps)` has no element above `sqrt(H)` in magnitude
/// (one element holding all of the row's energy), so the norm's output is bounded by
/// `sqrt(H) * max_i |g_i|`. The scale is the largest `2^k` that keeps this bound on the FP8
/// grid; the entry's `amax` is the bound.
pub fn cast_scale(w_final: &[f32], norm_plus1: bool) -> Result<ActScale, String> {
    cast_scale_for_hidden(w_final, w_final.len(), norm_plus1)
}

/// The readout's activation cast scale for a per-stream RMSNorm of width `hidden` whose
/// concatenated gain vector is `w_final` (length `H` for Qwen3, or `S * H` for Qwen4-MoE's final
/// hyper-connection mixer, which normalises each `H`-wide stream independently, gates by
/// `sigmoid` in `(0, 1)`, and averages across `S` streams so `|h_final[c]| <= sqrt(H) * max_i |g_i|`).
pub fn cast_scale_for_hidden(
    w_final: &[f32],
    hidden: usize,
    norm_plus1: bool,
) -> Result<ActScale, String> {
    let gmax = w_final
        .iter()
        .map(|&w| gain(w, norm_plus1).abs())
        .fold(0.0f32, f32::max);
    let finite = w_final.iter().all(|w| w.is_finite());
    if w_final.is_empty() || hidden == 0 || !finite || gmax <= 0.0 {
        return Err(format!(
            "FP8 readout: the final norm's weight gives no usable bound (largest gain {gmax}, hidden {hidden})"
        ));
    }
    // TODO(rusty-bends-overhaul): prove hidden > 0 and bound = sqrt(hidden) * gmax keeps every stream-averaged norm output <= FP8_MAX
    let bound = (hidden as f32).sqrt() * gmax;
    let k = ActScale::compute_k(bound, 1.0);
    debug_assert!(bound * 2.0f32.powi(k) <= FP8_MAX);
    Ok(ActScale {
        k,
        amax: bound,
        rms: 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dense 27B hybrid's shape (the readout is `{5120, 248320}`), as another family.
    fn spec_of(family: ModelFamily, tied: bool, fp8: bool) -> ModelSpec {
        let cfg = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
          }
        }"#;
        let mut s = ModelSpec::from_config_json(cfg).unwrap();
        assert_eq!(s.family, ModelFamily::Qwen35Dense);
        s.family = family;
        s.tie_word_embeddings = tied;
        s.fp8_weights = fp8;
        s
    }

    #[test]
    fn precision_names_round_trip() {
        for p in [LmHeadPrecision::Bf16, LmHeadPrecision::Fp8, LmHeadPrecision::Fp8Amax] {
            assert_eq!(LmHeadPrecision::parse(p.name()), Some(p));
        }
        assert_eq!(LmHeadPrecision::parse("auto"), None);
        assert_eq!(LmHeadPrecision::default(), LmHeadPrecision::Bf16);
        assert!(!LmHeadPrecision::Bf16.is_fp8());
        assert!(LmHeadPrecision::Fp8.is_fp8() && LmHeadPrecision::Fp8Amax.is_fp8());
    }

    /// Today's rules of the decision's body, which no law seals: the FP8 readout goes with an
    /// FP8 trunk, and the families that build it.
    #[test]
    fn resolve_applies_refuses_and_keeps_the_default() {
        // the default stays BF16 on every model
        for fp8 in [false, true] {
            let mut s = spec_of(ModelFamily::Qwen35Dense, false, fp8);
            s.lm_head = LmHeadPrecision::Fp8; // a stale value is overwritten
            resolve(LmHeadPrecision::Bf16, &mut s, false).unwrap();
            assert_eq!(s.lm_head, LmHeadPrecision::Bf16);
            assert_eq!(weight_name(&s), BF16_NAME);
        }
        // asked for on the Qwen3-family and Qwen4-MoE models with an FP8 trunk: it runs, as asked
        for family in [
            ModelFamily::Qwen3,
            ModelFamily::Qwen3Moe,
            ModelFamily::Qwen35Dense,
            ModelFamily::Qwen35Moe,
            ModelFamily::Qwen4Moe,
        ] {
            for req in [LmHeadPrecision::Fp8, LmHeadPrecision::Fp8Amax] {
                let mut s = spec_of(family, false, true);
                resolve(req, &mut s, false).unwrap();
                assert_eq!(s.lm_head, req);
                assert_eq!(weight_name(&s), FP8_NAME);
                assert_eq!(device_tensors(&s), [FP8_NAME, FP8_SCALE, CAST_CS, CAST_SA]);
            }
        }
        // Qwen4-MoE hybrid precision (`fp8_weights = false, fp8_moe_experts = true`) also allows FP8 readout
        for req in [LmHeadPrecision::Fp8, LmHeadPrecision::Fp8Amax] {
            let mut s = spec_of(ModelFamily::Qwen4Moe, false, false);
            s.fp8_moe_experts = true;
            resolve(req, &mut s, false).unwrap();
            assert_eq!(s.lm_head, req);
            assert_eq!(weight_name(&s), FP8_NAME);
        }
        // refusals name the flag and the reason, and leave the BF16 head
        let cases = [
            (spec_of(ModelFamily::Qwen35Dense, true, true), "tied embeddings"),
            (spec_of(ModelFamily::Qwen35Dense, false, false), "trunk runs BF16"),
            (spec_of(ModelFamily::Qwen4Moe, false, false), "trunk runs BF16"),
            (spec_of(ModelFamily::Gemma4, false, true), "Gemma4 engine has no FP8 readout"),
            (spec_of(ModelFamily::Inkling2, false, true), "Inkling2 engine has no FP8 readout"),
        ];
        for (mut s, why) in cases {
            let e = resolve(LmHeadPrecision::Fp8, &mut s, false).unwrap_err();
            assert!(e.starts_with("--lm-head fp8: ") && e.contains(why), "{e}");
            assert_eq!(s.lm_head, LmHeadPrecision::Bf16);
        }
        // a tied model keeps its table as the head whatever is asked of an eligible one
        let tied = spec_of(ModelFamily::Qwen35Dense, true, true);
        assert_eq!(weight_name(&tied), "embed_table");
        assert_eq!(device_tensors(&tied), ["embed_table"]);
    }

    #[test]
    fn fp8_readout_graph_casts_once_and_binds_only_its_own_tensors() {
        let mut s = spec_of(ModelFamily::Qwen35Dense, false, true);
        resolve(LmHeadPrecision::Fp8, &mut s, false).unwrap();
        let (hid, vocab) = (s.hidden, s.vocab);
        let mut gb = GraphBuilder::new("t");
        let h = gb.add_persistent_tensor("h_final", SynDataType::Bf16, &[hid, 3]);
        let y = add_lm_head(&mut gb, &s, h, 3, "logits", true);
        // a second reader of the same rows shares the cast
        let y2 = add_lm_head(&mut gb, &s, h, 3, "logits_b", false);
        assert_ne!(y, y2);
        let p = gb.persistent_tensor_specs();
        let all = gb.all_tensor_specs();
        let find = |v: &[(String, SynDataType, Vec<u64>, u64)], n: &str| {
            v.iter().find(|s| s.0 == n).map(|s| (s.1, s.2.clone(), s.3))
        };
        assert_eq!(find(&p, FP8_NAME), Some((SynDataType::Fp8_143, vec![hid, vocab], hid * vocab)));
        assert_eq!(find(&p, FP8_SCALE), Some((SynDataType::Float, vec![vocab], vocab * 4)));
        assert_eq!(find(&p, CAST_CS), Some((SynDataType::Float, vec![1], 4)));
        assert_eq!(find(&p, CAST_SA), Some((SynDataType::Float, vec![1], 4)));
        assert_eq!(find(&p, BF16_NAME), None);
        assert_eq!(find(&p, "logits"), Some((SynDataType::Bf16, vec![vocab, 3], vocab * 3 * 2)));
        assert_eq!(find(&p, "logits_b"), None);
        assert_eq!(all.iter().filter(|s| s.0 == "h_final_lmq").count(), 1);
        assert_eq!(find(&all, "h_final_lmq"), Some((SynDataType::Fp8_143, vec![hid, 3], hid * 3)));
        let views = gb.node_io_views();
        let guid = |g: &str| views.iter().filter(|n| n.guid == g).count();
        assert_eq!(guid("convert_to_fp8_bf16"), 1);
        assert_eq!(guid("fp8_gemm_bf16"), 2);
        let mut b = BoundHead::default();
        b.note_graph(&gb);
        assert_eq!(b, BoundHead { bf16: false, codes: true });
        b.check(&s).unwrap();

        // the BF16 twin: one plain GEMM over W_lm, none of the FP8 tensors
        s.lm_head = LmHeadPrecision::Bf16;
        let mut gb = GraphBuilder::new("t");
        let h = gb.add_persistent_tensor("h_final", SynDataType::Bf16, &[hid, 3]);
        add_lm_head(&mut gb, &s, h, 3, "logits", true);
        let p = gb.persistent_tensor_specs();
        assert_eq!(find(&p, BF16_NAME), Some((SynDataType::Bf16, vec![hid, vocab], hid * vocab * 2)));
        assert!(p.iter().all(|s| !is_fp8_tensor(&s.0)));
        let mut b = BoundHead::default();
        b.note_graph(&gb);
        assert_eq!(b, BoundHead { bf16: true, codes: false });
        b.check(&s).unwrap();
    }

    /// Every recipe family of the Qwen3-family engine reads the load's one matrix: under the FP8
    /// head none binds `W_lm` and each readout binds the codes, row scales and cast scales; under
    /// the default head none binds an FP8 readout tensor. A DSpine drafter's serial tail reads
    /// BF16 rows on the device, so it binds its own copy (`ds_W_lm`) beside the codes.
    #[test]
    fn every_recipe_family_reads_the_loads_one_matrix() {
        use crate::engine::qwen3::lanes_rt::build_batched_step_graph;
        use crate::engine::qwen3::spec::lanes::{build_batched_spec_step_graph, LaneDraft};
        use crate::engine::qwen3::spec::{build_spec_step_graph, dflash2, dflash2_step, dspine, mtp, tree_step};
        use crate::engine::qwen3::{
            build_decode_step_graph, build_head_t1_graph, build_sampled_decode_step_graph,
            build_sampled_head_t1_graph,
        };

        let dsc = dspine::DSpineCfg::from_json(dspine::tests::CFG_27B).unwrap();
        let mut dfc = dflash2::DFlash2Cfg::from_json(dflash2::tests::CFG_27B).unwrap();
        dfc.plan_context(16384, 512, true);
        let mut dfc_dv = dfc.clone();
        dfc_dv.nvd = 4096;
        let shape = crate::tree::parse_tree_spec("4:1-2@2").unwrap();

        // (label, graph, reads the full readout through the target's matrix)
        let graphs = |s: &ModelSpec| -> Vec<(&'static str, crate::synapse::graph::GraphBuilder)> {
            vec![
                ("head", build_head_t1_graph(s)),
                ("sampled head", build_sampled_head_t1_graph(s, &[])),
                ("step", build_decode_step_graph(s, 16384, 1, &[])),
                ("sampled step", build_sampled_decode_step_graph(s, 16384, 1, &[])),
                ("verify", build_spec_step_graph(s, 16384, 1, 8, 16, None, &[])),
                ("dspine", build_spec_step_graph(s, 16384, 1, 8, 16, Some(&dsc), &[])),
                ("dflash2", dflash2_step::build_step_graph(s, &dfc, 16384, 1, 8, 8, &[])),
                ("dflash2 dv", dflash2_step::build_step_graph(s, &dfc_dv, 16384, 1, 8, 8, &[])),
                ("mtp", mtp::build_chain_step_graph(s, 16384, 1, 4, 7, 0, &[])),
                ("mtp dv", mtp::build_chain_step_graph(s, 16384, 1, 4, 7, 4096, &[])),
                ("mtp first", mtp::build_first_graph(s, 16384, 1, 3, 0, None, &[])),
                ("tree", tree_step::build_step_graph(s, 16384, 1, &shape, 7, None, &[])),
                ("tree mtp", tree_step::build_step_graph(s, 16384, 1, &shape, 7, Some(0), &[])),
                ("lanes", build_batched_step_graph(s, 16384, 1, 3, &[], false)),
                (
                    "lanes dspine",
                    build_batched_spec_step_graph(
                        s, 16384, 1, &[8, 8], 16, &LaneDraft::DSpine(dsc.clone()), &[], false,
                    ),
                ),
                (
                    "lanes dflash2",
                    build_batched_spec_step_graph(
                        s, 16384, 1, &[8, 8], 8, &LaneDraft::DFlash2(dfc.clone()), &[], false,
                    ),
                ),
                (
                    "lanes mtp",
                    build_batched_spec_step_graph(
                        s, 16384, 1, &[4, 4], 7, &LaneDraft::Mtp { kd: 3, nvd: 0 }, &[], false,
                    ),
                ),
            ]
        };
        let names = |gb: &GraphBuilder| -> Vec<String> {
            gb.persistent_tensor_specs().into_iter().map(|t| t.0).collect()
        };
        let has = |n: &[String], w: &str| n.iter().any(|x| x == w);

        let mut fp8 = spec_of(ModelFamily::Qwen35Dense, false, true);
        resolve(LmHeadPrecision::Fp8, &mut fp8, false).unwrap();
        let mut all = BoundHead::default();
        for (label, gb) in graphs(&fp8) {
            let n = names(&gb);
            assert!(!has(&n, BF16_NAME), "{label}: binds the BF16 matrix");
            for t in device_tensors(&fp8) {
                assert!(has(&n, t), "{label}: {t} not bound");
            }
            assert_eq!(has(&n, dspine::DS_LM), label.contains("dspine"), "{label}");
            let views = gb.node_io_views();
            let casts = views.iter().filter(|v| v.name.ends_with("_lmcast")).count();
            assert!(casts >= 1, "{label}: no readout cast");
            let mut b = BoundHead::default();
            b.note_graph(&gb);
            b.check(&fp8).unwrap_or_else(|e| panic!("{label}: {e}"));
            all.merge(b);
        }
        all.check(&fp8).unwrap();

        // the default head: the same builders bind W_lm and none of the FP8 readout's tensors
        let mut bf16 = spec_of(ModelFamily::Qwen35Dense, false, true);
        resolve(LmHeadPrecision::Bf16, &mut bf16, false).unwrap();
        let mut all = BoundHead::default();
        for (label, gb) in graphs(&bf16) {
            let n = names(&gb);
            assert!(has(&n, BF16_NAME), "{label}: W_lm not bound");
            assert!(n.iter().all(|x| !is_fp8_tensor(x) && x != dspine::DS_LM), "{label}");
            assert!(
                gb.node_io_views().iter().all(|v| !v.name.ends_with("_lmcast")),
                "{label}"
            );
            all.note_graph(&gb);
        }
        all.check(&bf16).unwrap();
        // one recipe of a BF16 load built for the FP8 head: the load is refused
        all.note_graph(&build_head_t1_graph(&fp8));
        assert!(all.check(&bf16).is_err() && all.check(&fp8).is_err());
    }

    /// The mixture-of-experts model takes the same readout (`Qwen35Moe`, a block-FP8 checkpoint).
    #[test]
    fn the_moe_step_reads_out_through_the_codes() {
        let mut s = crate::engine::moe::tests::qwen36_moe_spec();
        s.fp8_weights = true;
        resolve(LmHeadPrecision::Fp8Amax, &mut s, false).unwrap();
        assert_eq!(s.lm_head, LmHeadPrecision::Fp8Amax);
        let (hid, vocab) = (s.hidden, s.vocab);
        for gb in [
            crate::engine::qwen3::build_decode_step_graph(&s, 16384, 1, &[]),
            crate::engine::qwen3::spec::build_spec_step_graph(&s, 16384, 1, 8, 16, None, &[]),
        ] {
            let p = gb.persistent_tensor_specs();
            let dims = |n: &str| p.iter().find(|t| t.0 == n).map(|t| (t.1, t.2.clone()));
            assert_eq!(dims(FP8_NAME), Some((SynDataType::Fp8_143, vec![hid, vocab])));
            assert_eq!(dims(FP8_SCALE), Some((SynDataType::Float, vec![vocab])));
            assert_eq!(dims(BF16_NAME), None);
            let mut b = BoundHead::default();
            b.note_graph(&gb);
            b.check(&s).unwrap();
        }
        // the traffic model reads the head's dtype from the matrix the step binds
        let d = crate::engine::qwen3_traffic::step_dtypes(&s).unwrap();
        assert_eq!(d.head, Some(SynDataType::Fp8_143));
        s.lm_head = LmHeadPrecision::Bf16;
        let d = crate::engine::qwen3_traffic::step_dtypes(&s).unwrap();
        assert_eq!(d.head, Some(SynDataType::Bf16));
    }

    fn bound_of(names: &[&str]) -> BoundHead {
        let mut b = BoundHead::default();
        for n in names {
            b.note(n);
        }
        b
    }

    #[test]
    fn a_load_whose_recipes_disagree_on_the_matrix_is_refused() {
        let mut s = spec_of(ModelFamily::Qwen35Dense, false, true);
        s.lm_head = LmHeadPrecision::Fp8;
        let e = bound_of(&[FP8_NAME, BF16_NAME, "w_final"]).check(&s).unwrap_err();
        assert!(e.contains("the fp8 head") && e.contains("both W_lm and W_lm8"), "{e}");
        let e = bound_of(&["w_final"]).check(&s).unwrap_err();
        assert!(e.contains("no readout matrix"), "{e}");
        let e = bound_of(&[BF16_NAME]).check(&s).unwrap_err();
        assert!(e.contains("bind W_lm:"), "{e}");
        bound_of(&[FP8_NAME, FP8_SCALE]).check(&s).unwrap();
        s.lm_head = LmHeadPrecision::Bf16;
        let e = bound_of(&[BF16_NAME, FP8_NAME]).check(&s).unwrap_err();
        assert!(e.contains("the bf16 head"), "{e}");
        assert!(bound_of(&[FP8_NAME]).check(&s).is_err());
        bound_of(&[BF16_NAME]).check(&s).unwrap();
        bound_of(&["embed_table"]).check(&s).unwrap();
        // what one recipe binds adds to what the others bind
        let mut all = bound_of(&[FP8_NAME]);
        all.merge(bound_of(&[BF16_NAME]));
        assert_eq!(all, BoundHead { bf16: true, codes: true });
    }

    #[test]
    fn cast_scale_keeps_the_norm_bound_on_the_grid() {
        // H = 16, plain gain up to 3: bound 4 * 3 = 12, 240 / 12 = 20 -> k = 4
        let mut w = vec![1.0f32; 16];
        w[5] = -3.0;
        let a = cast_scale(&w, false).unwrap();
        assert_eq!((a.k, a.amax), (4, 12.0));
        assert_eq!((a.cs(), a.sa()), (16.0, 1.0 / 16.0));
        // the zero-centred norm multiplies by 1 + w: gains 2 and |1 - 3| = 2 -> bound 8, k = 4
        let a = cast_scale(&w, true).unwrap();
        assert_eq!((a.k, a.amax), (4, 8.0));
        // a bound above the grid takes a scale below one
        let a = cast_scale(&[100.0; 16], false).unwrap();
        assert_eq!((a.k, a.amax), (-1, 400.0));
        // the bound never leaves the grid, and the next power of two would
        for (h, g) in [(4096usize, 10.375f32), (5120, 2.7109), (2048, 3.4844), (64, 0.001)] {
            let a = cast_scale(&vec![g; h], false).unwrap();
            assert!(a.amax * a.cs() <= FP8_MAX, "{h} {g}");
            assert!(a.amax * a.cs() * 2.0 > FP8_MAX, "{h} {g}");
        }
        // no usable bound
        assert!(cast_scale(&[], false).is_err());
        assert!(cast_scale(&[0.0; 8], false).is_err());
        assert!(cast_scale(&[-1.0; 8], true).is_err());
        assert!(cast_scale(&[f32::NAN, 1.0], false).is_err());
        assert!(cast_scale(&[f32::INFINITY, 1.0], false).is_err());
    }
}
