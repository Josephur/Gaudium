//! FP8 (`fp8_143`) weight GEMMs on the Gaudi 2 MME: graph builder, tensor naming, and the
//! activation-scale calibrator.
//!
//! Defined numerics (per output channel, static per-site activation casts):
//!
//! ```text
//! xq {K, T} fp8  = convert_to_fp8_bf16(x {K, T} bf16, cs {1} f32)      cs = 2^k, round half to even
//! y  {N, T} bf16 = fp8_gemm_bf16(xq, W8 {K, N} fp8, sa {1} f32, sB {N} f32)
//!                = (xq . W8^T) * sa * sB[n]                            sa = 2^-k, sB[n] = 2^e_n
//! ```
//!
//! - `W8` holds one power-of-two scale per output channel (`<weight>_scale`), so the dequantising
//!   multiply is exact.
//! - A GEMM input tensor is a *site*: it is cast once (`<site>_xq`) and every GEMM reading it shares
//!   that cast (`W_gate` and `W_up` share the post-attention norm). The site's cast scale pair is
//!   the device tensors `<site>_cs` / `<site>_sa`, bound like weights and filled from a
//!   calibration table (`<site> <k> <amax> <rms>` per line, [`crate::fp8::load_act_scales`]).
//! - The device cast multiplies in bf16 before rounding, so `cs` must be a power of two.
//!
//! Which matrices are FP8 is a property of the graph under construction
//! ([`GraphBuilder::fp8_weights`], set from `ModelSpec::fp8_weights`) and of the weight's name
//! ([`is_fp8_matrix`]): the projection and MLP matrices of every decoder layer. Embeddings, the
//! language-model head, norms, convolution taps, the DeltaNet gate projection and MoE routers stay
//! BF16 / f32.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::AtomicBool;

use g2cf_proto::mme_indirect::{fp8_143_bias, G2cfMmeSlotV2};

use crate::engine::{GenEngine, GenParams, GenReport};
use crate::fp8::{bf16_to_f32, ActScale};
use crate::model_spec::ModelSpec;
use crate::synapse::device::HpuDevice;
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, TensorId};
use crate::synapse::ops::{as_param_bytes, ConvertToFp8Params, Fp8GemmV2Params};

/// `CAST_ROUND_HALF_NE` of `ns_ConvertToFp8::Params::round_mode`.
const CAST_ROUND_HALF_NE: u32 = 0;
pub use crate::fp8::ACT_MARGIN;

/// Device precision of the projection and MLP weight matrices, chosen at load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightPrecision {
    /// FP8 for a block-FP8 checkpoint, BF16 for a BF16 checkpoint.
    #[default]
    Auto,
    /// BF16 GEMMs everywhere; a block-FP8 checkpoint is dequantised at load.
    Bf16,
    /// The FP8 form of the family ([`form`](Self::form)): of Qwen4 the routed experts
    /// ([`HybridMoeFp8`](Self::HybridMoeFp8)), of every other family [`Fp8All`](Self::Fp8All).
    Fp8,
    /// Hybrid precision (Qwen4-MoE): dense projections, HC, PLE and shared MLP stay BF16 while
    /// routed MoE experts run as per-output-channel FP8 (Wave MME or `moe_hf8` prefill fallback).
    HybridMoeFp8,
    /// Per-output-channel FP8 GEMMs for every matrix of the layers, with static activation casts
    /// (needs the model's activation-scale table).
    Fp8All,
    /// Lossless BF16 (`LBF16-4E` v7): dense projections are stored bit-exact compressed in HBM
    /// (~25% smaller) and decompressed on the TPCs into ping-pong SRAM/HBM banks (Direct Muse Glimmer).
    Lbf16,
}

/// Validate every precision input before a fixed-format loader builds its
/// plan. A BF16 checkpoint may still have an explicit FP8 conversion request.
/// TODO(rusty-bends-overhaul): no requested precision is lost at a worker boundary.
pub(crate) fn require_bf16(cfg: &super::EngineConfig, route: &str) -> Result<(), String> {
    require_formats(cfg, route, false)
}

/// [`require_bf16`] for a loader that also converts weights to FP8. The KV and the
/// prediction head stay BF16, and calibration stays with the graphs.
pub(crate) fn require_bf16_or_converted(cfg: &super::EngineConfig, route: &str) -> Result<(), String> {
    require_formats(cfg, route, cfg.precision.converts())
}

fn require_formats(cfg: &super::EngineConfig, route: &str, converted: bool) -> Result<(), String> {
    crate::core::kv_cache::check_values(cfg.kv_fp8_values, route)?;
    use crate::verified::KvDtype;
    use super::lm_head::LmHeadPrecision;
    let setting = if !converted && !matches!(cfg.precision, WeightPrecision::Bf16 | WeightPrecision::Auto) {
        "--precision"
    } else if cfg.fp8_calibrate || (!converted && (cfg.fp8_act.is_some() || cfg.fp8_cache.is_some())) {
        "FP8 activation scales, cache or calibration"
    } else if cfg.kv_dtype != KvDtype::KvBf16 || cfg.kv_calibrate || cfg.kv_scales.is_some() {
        "compressed KV or KV calibration"
    } else if cfg.lm_head != LmHeadPrecision::Bf16 {
        "--lm-head"
    } else {
        return Ok(());
    };
    let formats = if converted { "FP8 weights beside a BF16 KV and head" } else { "BF16" };
    Err(format!("{route} only implements {formats} and cannot honor {setting}"))
}

#[test]
fn fixed_precision_loaders_refuse_each_unconsumed_setting() {
    let cfg = || super::EngineConfig::new("model".into(), "kernels".into());
    for precision in [WeightPrecision::Auto, WeightPrecision::Bf16] {
        let mut c = cfg();
        c.precision = precision;
        require_bf16(&c, "fixed").unwrap();
    }
    for change in [
        (|c: &mut super::EngineConfig| c.precision = WeightPrecision::Fp8) as fn(&mut super::EngineConfig),
        |c| c.precision = WeightPrecision::HybridMoeFp8,
        |c| c.precision = WeightPrecision::Fp8All,
        |c| c.precision = WeightPrecision::Lbf16,
        |c| c.fp8_act = Some("table".into()),
        |c| c.fp8_cache = Some("cache".into()),
        |c| c.fp8_calibrate = true,
        |c| c.kv_dtype = crate::verified::KvDtype::KvFp8,
        |c| c.kv_dtype = crate::verified::KvDtype::KvK8v4,
        |c| c.kv_scales = Some("scales".into()),
        |c| c.kv_calibrate = true,
        |c| c.lm_head = super::lm_head::LmHeadPrecision::Fp8,
        |c| c.lm_head = super::lm_head::LmHeadPrecision::Fp8Amax,
    ] {
        let mut c = cfg();
        change(&mut c);
        assert!(require_bf16(&c, "fixed").unwrap_err().contains("fixed"));
    }
}

#[test]
fn converting_loaders_take_fp8_weights_and_refuse_every_other_format() {
    for precision in [WeightPrecision::Fp8, WeightPrecision::HybridMoeFp8, WeightPrecision::Fp8All] {
        let cfg = || {
            let mut c = super::EngineConfig::new("model".into(), "kernels".into());
            c.precision = precision;
            c.fp8_act = Some("table".into());
            c.fp8_cache = Some("cache".into());
            c
        };
        require_bf16_or_converted(&cfg(), "direct").unwrap();
        for change in [
            (|c: &mut super::EngineConfig| c.fp8_calibrate = true) as fn(&mut super::EngineConfig),
            |c| c.kv_dtype = crate::verified::KvDtype::KvFp8,
            |c| c.kv_fp8_values = Some(true),
            |c| c.kv_scales = Some("scales".into()),
            |c| c.lm_head = super::lm_head::LmHeadPrecision::Fp8,
            // a table without FP8 weights to use it
            |c| c.precision = WeightPrecision::Bf16,
            |c| c.precision = WeightPrecision::Lbf16,
        ] {
            let mut c = cfg();
            change(&mut c);
            assert!(require_bf16_or_converted(&c, "direct").is_err());
        }
    }
}
impl WeightPrecision {
    /// The format a Direct load of `spec` runs: the one asked for, else the one its checkpoint is
    /// in. The FP8 release of Qwen4 keeps every matrix outside the routed experts in BF16.
    // TODO(rusty-bends-overhaul): never `Auto`, and a format that was asked for is not replaced
    // but by the family's name of the same one.
    pub fn of_checkpoint(self, spec: &super::ModelSpec) -> Self {
        match self {
            Self::Auto if !spec.fp8_quantized => Self::Bf16,
            Self::Auto if spec.family == crate::model_spec::ModelFamily::Qwen4Moe => Self::HybridMoeFp8,
            Self::Auto => Self::Fp8,
            asked => asked.form(spec.family),
        }
    }

    /// This format under the one name it has for `family`.
    // TODO(rusty-bends-overhaul): the forms of a family run the same matrices as the word asked for.
    pub fn form(self, family: crate::model_spec::ModelFamily) -> Self {
        match (self, family == crate::model_spec::ModelFamily::Qwen4Moe) {
            (Self::Fp8, true) => Self::HybridMoeFp8,
            (Self::Fp8All, false) => Self::Fp8,
            (format, _) => format,
        }
    }

    /// Whether a model of `family` runs its dense matrices and its routed experts in FP8.
    pub fn runs(self, family: crate::model_spec::ModelFamily) -> (bool, bool) {
        let experts = family == crate::model_spec::ModelFamily::Qwen4Moe;
        match self.form(family) {
            Self::Fp8 | Self::Fp8All => (true, experts),
            Self::HybridMoeFp8 => (false, experts),
            Self::Bf16 | Self::Lbf16 | Self::Auto => (false, false),
        }
    }

    /// Whether a load of this format reads FP8 scales and codes made from a BF16 checkpoint.
    pub fn converts(self) -> bool {
        matches!(self, Self::Fp8 | Self::HybridMoeFp8 | Self::Fp8All)
    }

    /// The weight format `spec` was resolved to.
    // TODO(rusty-bends-overhaul): a worker given this format and the same table resolves the same matrices.
    pub fn resolved(spec: &super::ModelSpec) -> Self {
        match (spec.fp8_weights, spec.fp8_moe_experts, spec.lbf16_weights) {
            (true, _, _) => Self::Fp8All.form(spec.family),
            (false, true, _) => Self::HybridMoeFp8,
            (false, false, true) => Self::Lbf16,
            (false, false, false) => Self::Bf16,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Self::Auto),
            "bf16" => Some(Self::Bf16),
            "fp8" => Some(Self::Fp8),
            "hybrid-moe-fp8" | "moe-fp8" => Some(Self::HybridMoeFp8),
            "fp8-all" => Some(Self::Fp8All),
            "lbf16" => Some(Self::Lbf16),
            _ => None,
        }
    }

    /// Canonical CLI name of this precision mode.
    pub fn flag_name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::HybridMoeFp8 => "hybrid-moe-fp8",
            Self::Fp8All => "fp8-all",
            Self::Lbf16 => "lbf16",
        }
    }

    /// Whether a trunk that runs all its matrices at one precision takes FP8 weights
    /// (`quantized`: what `Auto` selects). `None` for modes not handled by a BF16/FP8-only trunk.
    pub fn dense_fp8(self, quantized: bool) -> Option<bool> {
        match self {
            Self::Auto => Some(quantized),
            Self::Bf16 => Some(false),
            Self::Fp8 | Self::Fp8All => Some(true),
            Self::HybridMoeFp8 | Self::Lbf16 => None,
        }
    }
}

/// Weight-name suffixes of the matrices stored as FP8 when a graph runs FP8 weights.
pub const FP8_MATRIX_SUFFIXES: [&str; 8] = [
    "W_qkvz", "W_o", "W_gate", "W_up", "W_down", "W_qg", "W_k", "W_v",
];

/// The matrices of a layer's feed-forward block, and the sites they read.
pub const MLP_MATRICES: [&str; 3] = ["W_gate", "W_up", "W_down"];
pub const MLP_SITES: [&str; 3] = ["h2", "m", "ms"];

/// Splits a layer tensor name into its layer index and suffix: `"L12_W_o"` -> `(Some(12), "W_o")`,
/// the generic per-layer prefill form `"L_W_o"` -> `(None, "W_o")`. `None` for any other name.
pub fn split_layer_name(name: &str) -> Option<(Option<usize>, &str)> {
    // the second-half body of a two-body prefill recipe names its (generic) layer `G_`
    if let Some(suffix) = name.strip_prefix("G_") {
        return Some((None, suffix));
    }
    let rest = name.strip_prefix('L')?;
    let sep = rest.find('_')?;
    let (digits, suffix) = (&rest[..sep], &rest[sep + 1..]);
    if digits.is_empty() {
        return Some((None, suffix));
    }
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((digits.parse().ok(), suffix))
}

/// Is `name` (`L<l>_<what>` or `L_<what>`) one of the matrices an FP8 graph stores as `fp8_143`?
pub fn is_fp8_matrix(name: &str) -> bool {
    split_layer_name(name).is_some_and(|(_, what)| FP8_MATRIX_SUFFIXES.contains(&what))
}

/// The site whose scale the matrices of `suffix` depend on, as a table that keeps matrices in BF16
/// is read: the feed-forward block is one unit, named by its input `h2`.
pub fn kept_site(suffix: &str) -> Option<&'static str> {
    match suffix {
        "W_qkvz" | "W_qg" | "W_k" | "W_v" => Some("h"),
        "W_o" => Some("core"),
        "W_gate" | "W_up" | "W_down" => Some("h2"),
        _ => None,
    }
}

/// Is matrix `name` (`L3_W_o`) one of those whose site is in `sites`?
// TODO(rusty-bends-overhaul): every FP8 matrix has exactly one such site.
pub fn kept_in_bf16(sites: &BTreeSet<String>, name: &str) -> bool {
    !sites.is_empty()
        && matches!(split_layer_name(name), Some((Some(l), s)) if kept_site(s).is_some_and(|k| sites.contains(&format!("L{l}_{k}"))))
}

/// Activation site suffix (`"h2"` or `"core"`) whose static dequant scale `sa` is pre-folded
/// into a matrix's effective per-channel scale `<W>_eff` (`sa * sb[n]` in 128-lane `lane256`
/// order), or `None` for matrices without a fused downstream consumer.
pub fn fp8_eff_site(matrix_suffix: &str) -> Option<&'static str> {
    match matrix_suffix {
        "W_gate" | "W_up" => Some("h2"),
        "W_o" => Some("core"),
        _ => None,
    }
}

/// Select the V2 dense slot for a complete FP8-143 descriptor with BF16 output.
/// Relative to bias 7 on each input, the product scales by 2^(14 - a - b).
/// The caller must also audit the recipe and the next static register reload.
// TODO(rusty-bends-overhaul): One bias represents every channel exactly or the scale op stays.
pub fn dense_bias_slot(sa: f32, sb: &[f32]) -> Option<G2cfMmeSlotV2> {
    fn exponent(x: f32) -> Option<i32> {
        (x.is_normal() && x > 0.0 && x.to_bits() & 0x7f_ffff == 0)
            .then_some((x.to_bits() >> 23) as i32 - 127)
    }
    let (&first, rest) = sb.split_first()?;
    let power = exponent(sa)? + exponent(first)?;
    if rest.iter().any(|&scale| scale != first) {
        return None;
    }
    // Prefer the default activation bias whenever the weight bias alone suffices.
    [7, 11, 15, 3].into_iter().find_map(|a| {
        let b = u32::try_from(14 - power - a).ok()?;
        fp8_143_bias(a as u32, b, 0).ok().map(G2cfMmeSlotV2::dense_bias)
    })
}

/// Pre-folds exact power-of-two activation scale `sa` with per-channel weight scales `sb` into
/// 128-lane deinterleaved `lane256` order (`verified::lane256`), matching the lane order of
/// Gaudi 2's `v_convert_bf16_to_f32_all_b` in fused downstream TPC consumers (`moe_act_fp8`,
/// `hc_comb_norm_fp8`, `hc_combine_fp8`).
pub fn pre_fold_eff_lane256(sa: f32, sb: &[f32]) -> Result<Vec<f32>, String> {
    if !sb.len().is_multiple_of(128) {
        return Err(format!(
            "pre_fold_eff_lane256: channel count {} is not a multiple of 128",
            sb.len()
        ));
    }
    let mut out = vec![0.0f32; sb.len()];
    for (c, &b) in sb.iter().enumerate() {
        let dst = crate::verified::lane256(c as u64) as usize;
        out[dst] = sa * b;
    }
    Ok(out)
}

/// Eligibility predicate for `gaudium_moe_act_fp8` (fusing pre-folded `W_gate_eff` / `W_up_eff`
/// scales and static `ms_cs` FP8 cast directly into MoE activation).
///
/// Eligible when policy (`!keep_cal && use_interm`), dense FP8 weights (`gb.fp8_weights()`), and
/// FP8 consumers (`W_gate`, `W_up`, `W_down` on matching prefix) are active, `align`, `ef`, and
/// `inter` are positive, `ef` is a multiple of `align` (`256`), and `inter` is a multiple of `ef`.
// TODO(rusty-bends-overhaul): prove `fp8_moe_act_safe` (requires policy, FP8 mode, FP8 consumer,
// positive align/ef/inter, `ef % align == 0`, `inter % ef == 0`) and `fp8_moe_act_accepts_aligned`.
pub fn fp8_moe_act_eligible(
    fp8_weights: bool,
    consumer_fp8: bool,
    policy_ok: bool,
    ef: u64,
    inter: u64,
    align: u64,
) -> bool {
    policy_ok
        && fp8_weights
        && consumer_fp8
        && align > 0
        && ef > 0
        && inter > 0
        && ef.is_multiple_of(align)
        && inter.is_multiple_of(ef)
}

/// Eligibility predicate for `gaudium_hc_combine_fp8` / `gaudium_hc_comb_norm_fp8` (fusing
/// pre-folded `W_o_eff` scale directly into attention Hyper-Connection write-back).
///
/// Eligible when policy (`!keep_cal`), dense FP8 weights (`gb.fp8_weights()`), and an FP8 `W_o`
/// on matching prefix are active, `align` and `hidden` are positive with `hidden % align == 0`
/// (`256`), and `hc_count` is positive within `max_streams` (`4`).
// TODO(rusty-bends-overhaul): prove `fp8_hc_combine_safe` (requires policy, FP8 mode, FP8 W_o
// consumer, positive aligned hidden, `1 <= hc_count <= max_streams`) and `fp8_hc_combine_accepts_aligned`.
pub fn fp8_hc_combine_eligible(
    fp8_weights: bool,
    consumer_fp8: bool,
    policy_ok: bool,
    hidden: u64,
    align: u64,
    hc_count: u64,
    max_streams: u64,
) -> bool {
    policy_ok
        && fp8_weights
        && consumer_fp8
        && align > 0
        && hidden > 0
        && hidden.is_multiple_of(align)
        && hc_count > 0
        && hc_count <= max_streams
}

/// Is `suffix` (the part after `L<l>_`) an FP8 auxiliary device tensor: a per-output-channel
/// weight scale (`<W>_scale`), a pre-folded effective scale (`<W>_eff`), or a site's activation
/// cast scale (`<site>_cs`, `<site>_sa`)?
pub fn is_fp8_aux_suffix(suffix: &str) -> bool {
    if let Some(w) = suffix.strip_suffix("_scale") {
        return FP8_MATRIX_SUFFIXES.contains(&w);
    }
    if let Some(w) = suffix.strip_suffix("_eff") {
        return fp8_eff_site(w).is_some();
    }
    suffix.ends_with("_cs") || suffix.ends_with("_sa")
}

/// Activation site of a cast-scale tensor name: `"L3_h2_cs"` -> `("L3_h2", true)`,
/// `"L3_h2_sa"` -> `("L3_h2", false)`.
pub fn site_of_cast_scale(name: &str) -> Option<(&str, bool)> {
    if let Some(site) = name.strip_suffix("_cs") {
        return Some((site, true));
    }
    name.strip_suffix("_sa").map(|site| (site, false))
}

/// Appends `y {N, T} = W {K, N}^T . x {K, T}` with an FP8 weight matrix: the site cast (created
/// once per input tensor) and the `fp8_gemm_bf16` node. Tensor names follow the BF16 builder, so
/// an FP8 graph differs from its BF16 twin only by the `_xq`, `_cs`, `_sa` and `_scale` tensors.
pub fn add_linear_fp8(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
) -> TensorId {
    add_linear_fp8_as(gb, x, w_name, k, n, t, y_name, true)
}

pub fn add_linear_fp8_interm(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
) -> TensorId {
    add_linear_fp8_as(gb, x, w_name, k, n, t, y_name, false)
}

/// Resolves `(site, xq, sa)` for an FP8 GEMM input `x`.
///
/// `x` may be either the BF16 activation tensor `<site>` (in which case `<site>_xq` is reused if a
/// fused producer already emitted it, or cast once via `convert_to_fp8_bf16`) or an already-cast
/// FP8 tensor named `<site>_xq`.
pub(crate) fn resolve_fp8_input(gb: &mut GraphBuilder, x: TensorId, k: u64, t: u64) -> (TensorId, TensorId) {
    let raw_name = gb.tensor_name(x).to_owned();
    fn cast_site(name: &str) -> &str {
        // Activations and their casts belong to a slot. Calibration belongs to the model.
        crate::core::lanes::slot_bound(name).map_or(name, |(_, site)| site)
    }
    if gb.tensor_dtype(x) == SynDataType::Fp8_143 {
        if let Some(name) = raw_name.strip_suffix("_xq") {
            let site = cast_site(name);
            let sa = gb.get_or_add_persistent_tensor(format!("{site}_sa"), SynDataType::Float, &[1]);
            return (x, sa);
        }
    }
    let site = cast_site(&raw_name);
    let cs = gb.get_or_add_persistent_tensor(format!("{site}_cs"), SynDataType::Float, &[1]);
    let sa = gb.get_or_add_persistent_tensor(format!("{site}_sa"), SynDataType::Float, &[1]);
    let xq = cast_to_fp8(gb, x, cs, &format!("{raw_name}_xq"), &format!("{raw_name}_cast"), k, t);
    (xq, sa)
}

/// Resolves only the FP8 input tensor `xq` for a pure 2-input unit-scale `gemm` whose downstream
/// consumer applies the pre-folded effective scale `s_eff[n] = sa * sb[n]` directly (avoiding an
/// unused `{site}_sa` persistent tensor binding).
pub(crate) fn resolve_fp8_xq(gb: &mut GraphBuilder, x: TensorId, k: u64, t: u64) -> TensorId {
    if gb.tensor_dtype(x) == SynDataType::Fp8_143 {
        return x;
    }
    let site = gb.tensor_name(x).to_owned();
    let cs = gb.get_or_add_persistent_tensor(format!("{site}_cs"), SynDataType::Float, &[1]);
    cast_to_fp8(gb, x, cs, &format!("{site}_xq"), &format!("{site}_cast"), k, t)
}

/// Appends a pure 2-input unit-scale MME FP8 GEMM `y_raw {N, T} bf16 = gemm(xq, W8^T)` without
/// `fp8_gemm_bf16`'s post-GEMM TPC scale node. The downstream consumer must multiply by the
/// pre-folded power-of-two scale `{w_name}_eff` (`sa * sb[n]` in `lane256` order).
#[allow(clippy::too_many_arguments)]
pub fn add_linear_fp8_raw_interm(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
) -> TensorId {
    let xq = resolve_fp8_xq(gb, x, k, t);
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Fp8_143, &[k, n]);
    let y = gb.add_intermediate(y_name, SynDataType::Bf16, &[n, t]);
    gb.op_gemm(format!("{y_name}_gemm"), xq, w, y, false, true);
    y
}

/// The `fp8_143` cast `xq_name {K, T}` of the BF16 tensor `x {K, T}` with the cast scale `cs {1}`
/// (round half to even), created once per `xq_name`: a second reader of the same cast shares it.
pub(crate) fn cast_to_fp8(
    gb: &mut GraphBuilder,
    x: TensorId,
    cs: TensorId,
    xq_name: &str,
    node_name: &str,
    k: u64,
    t: u64,
) -> TensorId {
    if let Some(id) = gb.find_tensor(xq_name) {
        return id;
    }
    let xq = gb.add_intermediate(xq_name, SynDataType::Fp8_143, &[k, t]);
    let cp = ConvertToFp8Params {
        round_mode: CAST_ROUND_HALF_NE,
    };
    gb.add_node("convert_to_fp8_bf16", node_name, &[x, cs], &[xq], as_param_bytes(&cp));
    xq
}

#[allow(clippy::too_many_arguments)]
fn add_linear_fp8_as(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
    y_persistent: bool,
) -> TensorId {
    let (xq, sa) = resolve_fp8_input(gb, x, k, t);
    fp8_gemm(gb, xq, sa, w_name, &format!("{w_name}_scale"), k, n, t, y_name, y_persistent)
}

/// Appends `y {N, T} = (xq {K, T} . W8 {K, N}^T) * sa * sb[n]`: the `fp8_gemm_bf16` node over the
/// cast input `xq`, the FP8 codes `w_name` and their per-output-channel scales `sb_name {N}`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fp8_gemm(
    gb: &mut GraphBuilder,
    xq: TensorId,
    sa: TensorId,
    w_name: &str,
    sb_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
    y_persistent: bool,
) -> TensorId {
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Fp8_143, &[k, n]);
    let sb = gb.get_or_add_persistent_tensor(sb_name, SynDataType::Float, &[n]);
    let y = if y_persistent {
        gb.add_persistent_tensor(y_name, SynDataType::Bf16, &[n, t])
    } else {
        gb.add_intermediate(y_name, SynDataType::Bf16, &[n, t])
    };
    let gp = Fp8GemmV2Params {
        transpose_a: 0,
        transpose_b: 1,
        is_hw_aligned: 0,
        _pad: 0,
        scale_method_hash_id: 0,
    };
    gb.add_node(
        "fp8_gemm_bf16",
        format!("{y_name}_gemm"),
        &[xq, w, sa, sb],
        &[y],
        as_param_bytes(&gp),
    );
    y
}

/// How many values of a site need which scale at most: slot `i` counts those with
/// `240 * 2^(i-135) < |x| <= 240 * 2^(i-134)`.
#[derive(Clone, Debug)]
struct Sizes([u64; 257]);

impl Sizes {
    // TODO(rusty-bends-overhaul): a value clips at scale 2^k exactly when |x| * 2^k > 240.
    fn slot(x: u16) -> usize {
        // 240 = 1.875 * 2^7: its BF16 fraction is 0x70
        usize::from(x >> 7 & 0xff) + usize::from(x & 0x7f > 0x70)
    }
    fn clipped(&self, k: i32) -> u64 {
        self.0.iter().enumerate().filter(|&(i, _)| i as i32 - 134 > -k).map(|(_, n)| n).sum()
    }
    /// Values that are not zero, and those of them that are at scale `2^k`: at most 240 / 2^18
    /// there, under half the smallest FP8 step of 2^-9.
    // TODO(rusty-bends-overhaul): a value counted as lost is zero in FP8 at scale 2^k.
    fn lost(&self, k: i32) -> (u64, u64) {
        let values = self.0.iter().enumerate().skip(1);
        (values.clone().map(|(_, n)| n).sum(), values.filter(|&(i, _)| i as i32 - 134 <= -18 - k).map(|(_, n)| n).sum())
    }
}

/// What a table's scale does to the values a calibration saw at one site.
#[derive(Clone, Debug, PartialEq)]
pub struct Clips {
    pub site: String,
    pub scale: ActScale,
    /// The largest magnitude seen.
    pub amax: f32,
    /// Values past the FP8 range at that scale, of all seen (none counted where only the largest
    /// is known: an expert's site).
    pub clipped: u64,
    pub values: u64,
}

impl Clips {
    /// The site loses values with this table.
    pub fn any(&self) -> bool {
        self.clipped > 0 || self.amax * self.scale.cs() > crate::fp8::FP8_MAX
    }
}

/// A load that measures activation scales: an engine of a calibration load, or a Direct session
/// that measures and does nothing else.
pub trait MeasuresScales {
    /// Reads `prompt` and folds what the quantised products would multiply into the statistics.
    fn measure(&mut self, prompt: &[i32], cancel: &AtomicBool) -> Result<GenReport, String>;
    /// What was measured so far (`None`: this load measures nothing).
    fn measured(&self) -> Option<ActCalibrator>;
}

impl MeasuresScales for Box<dyn GenEngine> {
    fn measure(&mut self, prompt: &[i32], cancel: &AtomicBool) -> Result<GenReport, String> {
        let params = GenParams { max_new: 1, stop_on_eos: false, ..GenParams::default() };
        self.generate_cancellable(prompt, &params, Some(cancel), &mut |_| {})
    }

    fn measured(&self) -> Option<ActCalibrator> {
        self.fp8_calibration()
    }
}

/// Running maxima of the GEMM input sites of a calibration pass (BF16 graphs, prefill only).
///
/// After each prefill layer launch the engine hands the layer's site buffers to
/// [`ActCalibrator::observe`]; a site's scale is `k = floor(log2(240 / (amax * ACT_MARGIN)))`.
#[derive(Clone, Debug, Default)]
pub struct ActCalibrator {
    sites: BTreeMap<String, ActScale>,
    sizes: BTreeMap<String, Sizes>,
    rows_seen: u64,
    host: Vec<u8>,
    non_finite: Option<String>,
    keeps_mlp: bool,
}

impl ActCalibrator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Folds bf16 values (little-endian bytes) into `site`.
    pub fn observe_bytes(&mut self, site: &str, bf16_le: &[u8]) {
        let mut amax = 0.0f32;
        let mut ss = 0.0f64;
        let mut n = 0u64;
        let sizes = self.sizes.entry(site.to_owned()).or_insert(Sizes([0; 257]));
        for &ch in bf16_le.as_chunks::<2>().0 {
            let x = u16::from_le_bytes(ch);
            sizes.0[Sizes::slot(x)] += 1;
            let v = bf16_to_f32(x);
            amax = amax.max(v.abs());
            ss += f64::from(v) * f64::from(v);
            n += 1;
        }
        // a NaN or infinite activation makes the sum of squares non-finite
        if !ss.is_finite() && self.non_finite.is_none() {
            self.non_finite = Some(site.to_owned());
        }
        let rms = if n > 0 {
            (ss / n as f64).sqrt() as f32
        } else {
            0.0
        };
        let e = self.sites.entry(site.to_owned()).or_default();
        e.amax = e.amax.max(amax);
        e.rms = e.rms.max(rms);
        e.k = ActScale::compute_k(e.amax, ACT_MARGIN);
    }

    /// Reads the bf16 buffer `{features, rows}` at `hbm_addr` back from the card and folds it into
    /// `site`. The caller has synchronised the compute stream.
    pub fn observe(
        &mut self,
        dev: &HpuDevice,
        site: &str,
        hbm_addr: u64,
        features: u64,
        rows: u64,
    ) -> Result<(), String> {
        let bytes = (features * rows * 2) as usize;
        let mut host = std::mem::take(&mut self.host);
        host.resize(bytes, 0);
        let res = dev
            .copy_d2h_sync(hbm_addr, &mut host[..bytes])
            .map_err(|e| format!("calibration read of site {site}: {e}"));
        if res.is_ok() {
            self.observe_bytes(site, &host[..bytes]);
        }
        self.host = host;
        res
    }

    /// Folds the last `tail` features of every row of the buffer [`Self::observe`] read last
    /// (`{features, rows}`) into `site`: a sub-block of a wide activation as a site of its own.
    pub fn observe_tail_of_last(&mut self, site: &str, features: u64, tail: u64) {
        let host = std::mem::take(&mut self.host);
        let (f, tl) = (features as usize * 2, tail as usize * 2);
        if f > 0 && tl <= f {
            let mut sub = Vec::with_capacity(host.len() / f * tl);
            for row in host.chunks_exact(f) {
                sub.extend_from_slice(&row[f - tl..]);
            }
            self.observe_bytes(site, &sub);
        }
        self.host = host;
    }

    /// Folds a single pre-computed absolute maximum `amax` (e.g. from `moe_bf16` with
    /// `MOE_FLAGS_CALC_AMAX`) into `site`.
    pub fn observe_amax(&mut self, site: &str, amax: f32) {
        let a = if amax.is_finite() && amax > 0.0 {
            amax
        } else {
            0.0
        };
        let e = self.sites.entry(site.to_owned()).or_default();
        e.amax = e.amax.max(a);
        e.k = ActScale::compute_k(e.amax, ACT_MARGIN);
    }

    /// Reads the per-expert intermediate activation maxima `{ne}` (`f32`) written by `moe_bf16`
    /// with `MOE_FLAGS_CALC_AMAX` and folds them into `L<layer>_me` (layer-wide maximum fallback)
    /// and `L<layer>_me<e>` (for each expert routed in this tile with `amax > 0`).
    pub fn observe_expert_amax(
        &mut self,
        dev: &HpuDevice,
        layer: usize,
        ne: usize,
        amax_hbm: u64,
    ) -> Result<(), String> {
        let bytes = ne * 4;
        let mut host = std::mem::take(&mut self.host);
        host.resize(bytes, 0);
        let res = dev
            .copy_d2h_sync(amax_hbm, &mut host[..bytes])
            .map_err(|e| format!("calibration read of L{layer}_eamax: {e}"));
        if res.is_ok() {
            let mut layer_max = 0.0f32;
            for (e, ch) in host[..bytes].as_chunks::<4>().0.iter().enumerate() {
                let v = f32::from_le_bytes(*ch);
                if v.is_finite() && v > 0.0 {
                    layer_max = layer_max.max(v);
                    self.observe_amax(&format!("L{layer}_me{e}"), v);
                }
            }
            self.observe_amax(&format!("L{layer}_me"), layer_max);
        }
        self.host = host;
        res
    }

    /// Counts the prompt rows a pass contributed (reported with the table).
    pub fn add_rows(&mut self, rows: u64) {
        self.rows_seen += rows;
    }

    pub fn rows_seen(&self) -> u64 {
        self.rows_seen
    }

    /// The first site that held a NaN or infinite activation: its scale means nothing.
    pub fn non_finite_site(&self) -> Option<&str> {
        self.non_finite.as_deref()
    }

    /// What `table` does to the values seen: one entry a measured site it has a scale for, and the
    /// measured sites it has none for.
    pub fn against(&self, table: &BTreeMap<String, ActScale>) -> (Vec<Clips>, Vec<String>) {
        let (mut clips, mut missing) = (vec![], vec![]);
        for (site, seen) in &self.sites {
            let Some(&scale) = table.get(site) else {
                missing.push(site.clone());
                continue;
            };
            let sizes = self.sizes.get(site);
            clips.push(Clips {
                site: site.clone(),
                scale,
                amax: seen.amax,
                clipped: sizes.map_or(0, |s| s.clipped(scale.k)),
                values: sizes.map_or(0, |s| s.0.iter().sum()),
            });
        }
        (clips, missing)
    }

    /// The engine this measures for can keep a layer's feed-forward block in BF16.
    pub(crate) fn keeping_mlp(self) -> Self {
        Self { keeps_mlp: true, ..self }
    }

    /// Of the values of `site` that are not zero, the share its scale turns into zero.
    pub fn lost(&self, site: &str) -> f64 {
        let (values, lost) = match (self.sizes.get(site), self.sites.get(site)) {
            (Some(s), Some(a)) => s.lost(a.k),
            _ => (0, 0),
        };
        lost as f64 / values.max(1) as f64
    }

    /// The feed-forward sites to keep in BF16: a scale that holds the largest value turns more
    /// than half of the others into zero. Empty for an engine that cannot keep them.
    // TODO(rusty-bends-overhaul): only the inputs of a feed-forward block are kept.
    pub fn kept(&self) -> BTreeSet<String> {
        let mlp = |site: &str| split_layer_name(site).is_some_and(|(_, s)| MLP_SITES.contains(&s));
        self.sites.keys().filter(|s| self.keeps_mlp && mlp(s) && self.lost(s) > 0.5).cloned().collect()
    }

    /// The calibration table gathered so far.
    pub fn table(&self) -> BTreeMap<String, ActScale> {
        self.sites.clone()
    }
}

/// The four GEMM input sites of layer `l` ([`super::fp8_pack::LAYER_SITES`] order) with their
/// feature counts, from the model's description.
pub(crate) fn site_widths(spec: &ModelSpec, l: usize) -> [(&'static str, u64); 4] {
    // every layer of a model without Gated DeltaNet layers runs softmax attention
    let core = if spec.is_full_attention_layer(l) || spec.gdn_v_heads == 0 {
        spec.n_heads * spec.head_dim
    } else {
        spec.gdn_v_heads * spec.gdn_v_dim
    };
    let (down, m) = if spec.is_moe() && spec.moe_routed {
        // (the routed experts scale their own inputs row by row, the shared one is a dense block)
        (crate::engine::moe::down_site(spec), spec.shared_expert_intermediate)
    } else if spec.is_moe() {
        ("m", crate::engine::moe::wide_inter(spec))
    } else {
        ("m", spec.intermediate)
    };
    [("h", spec.hidden), ("core", core), ("h2", spec.hidden), (down, m)]
}

/// Reads the four GEMM input sites of prefill layer `l` (`h`, `core`, `h2`, `m`: the first
/// `rows` rows of the layer recipe's scratch buffers) into the calibrator. The caller has
/// synchronised the compute stream after the layer's launch.
pub(crate) fn calibrate_layer(
    cal: &mut ActCalibrator,
    dev: &HpuDevice,
    spec: &ModelSpec,
    scratch: &BTreeMap<String, u64>,
    l: usize,
    rows: u64,
) -> Result<(), String> {
    for (site, features) in site_widths(spec, l) {
        let key = format!("L_{site}");
        let &addr = scratch
            .get(&key)
            .ok_or_else(|| format!("calibration: prefill scratch has no buffer '{key}'"))?;
        cal.observe(dev, &format!("L{l}_{site}"), addr, features, rows)?;
        if site == "m" && spec.is_moe() {
            // the shared expert's block of the wide product: the routed form's down-GEMM site
            cal.observe_tail_of_last(&format!("L{l}_ms"), features, spec.shared_expert_intermediate);
        }
    }
    if l == 0 {
        cal.add_rows(rows);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8::f32_to_bf16_rne;

    #[test]
    fn dense_bias_requires_one_exact_product() {
        use g2cf_proto::mme_indirect::{validate_slot_v2, SLOT_DENSE_BIAS};

        for power in -32..=32 {
            let slot = dense_bias_slot(0.25, &[2.0f32.powi(power + 2); 512]);
            assert_eq!(slot.is_some(), (-16..=8).contains(&power) && power % 4 == 0);
            if let Some(slot) = slot {
                validate_slot_v2(&slot, &[], 16).unwrap();
                assert_eq!(slot.flags, SLOT_DENSE_BIAS);
                let a = (slot.fp8_bias & 15) as i32;
                let b = (slot.fp8_bias >> 4) as i32;
                assert_eq!(14 - a - b, power);
            }
        }
        assert_eq!(dense_bias_slot(1.0, &[1.0]).unwrap().fp8_bias, 0x77);
        assert!(dense_bias_slot(1.0, &[]).is_none());
        assert!(dense_bias_slot(1.0, &[1.0, 16.0]).is_none());
        // The rounded product of these two non-power-of-two inputs is 1.0.
        assert!(dense_bias_slot(1.5, &[2.0 / 3.0]).is_none());
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::from_bits(1)] {
            assert!(dense_bias_slot(bad, &[1.0]).is_none());
            assert!(dense_bias_slot(1.0, &[bad]).is_none());
            assert!(dense_bias_slot(1.0, &[1.0, bad]).is_none());
        }
    }

    #[test]
    fn layer_names_split_and_classify() {
        assert_eq!(split_layer_name("L12_W_o"), Some((Some(12), "W_o")));
        assert_eq!(split_layer_name("L_W_down"), Some((None, "W_down")));
        assert_eq!(split_layer_name("G_W_down"), Some((None, "W_down")));
        assert!(is_fp8_matrix("G_W_gate"));
        assert_eq!(split_layer_name("Lx_W_o"), None);
        assert_eq!(split_layer_name("embed_table"), None);
        assert!(is_fp8_matrix("L3_W_qkvz"));
        assert!(is_fp8_matrix("L_W_v"));
        assert!(!is_fp8_matrix("L3_W_ba"));
        assert!(!is_fp8_matrix("L3_W_router"));
        assert!(!is_fp8_matrix("W_lm"));
        assert!(is_fp8_aux_suffix("W_gate_scale"));
        assert!(is_fp8_aux_suffix("W_gate_eff"));
        assert!(is_fp8_aux_suffix("W_up_eff"));
        assert!(is_fp8_aux_suffix("W_o_eff"));
        assert!(!is_fp8_aux_suffix("W_down_eff"));
        assert!(!is_fp8_aux_suffix("W_ba_eff"));
        assert!(is_fp8_aux_suffix("h2_cs"));
        assert!(is_fp8_aux_suffix("core_sa"));
        assert!(!is_fp8_aux_suffix("h2_xq"));
        assert!(!is_fp8_aux_suffix("cs_in"));
        assert!(!is_fp8_aux_suffix("W_ba_scale"));
        assert_eq!(site_of_cast_scale("L3_h2_cs"), Some(("L3_h2", true)));
        assert_eq!(site_of_cast_scale("L3_m_sa"), Some(("L3_m", false)));
        assert_eq!(site_of_cast_scale("L3_m"), None);
    }

    #[test]
    fn pre_fold_eff_lane256_is_bit_identical_to_two_step_pow2_scale() {
        // Test both 512 (W_gate / W_up) and 2048 (W_o) widths with exact power-of-two sa and sb[n].
        for &n in &[512usize, 2048usize] {
            let sa = 2.0f32.powi(-4);
            let sb: Vec<f32> = (0..n)
                .map(|c| 2.0f32.powi(((c % 17) as i32) - 8))
                .collect();
            let eff = pre_fold_eff_lane256(sa, &sb).expect("aligned width");
            assert_eq!(eff.len(), n);

            // Simulate Gaudi 2 `v_convert_bf16_to_f32_all_b`: within each 128-channel block,
            // v1[j] holds even channel 2*j (lane256 = j) and v2[j] holds odd channel 2*j + 1
            // (lane256 = 64 + j).
            for blk in 0..(n / 128) {
                let base = blk * 128;
                for j in 0..64 {
                    for parity in 0..2 {
                        let c = base + 2 * j + parity;
                        let lane_idx = base + parity * 64 + j;
                        assert_eq!(
                            crate::verified::lane256(c as u64) as usize,
                            lane_idx,
                            "lane256 bijection check n={n} c={c}"
                        );
                        // Sample representative finite normal BF16 raw MME outputs.
                        for &raw_f in &[0.0f32, -0.0, 1.0, -3.5, 0.125, 42.25, -137.0] {
                            let y_raw = bf16_to_f32(f32_to_bf16_rne(raw_f));
                            let fused = y_raw * eff[lane_idx];
                            let unfused = (y_raw * sa) * sb[c];
                            let unfused_bf16_rt = bf16_to_f32(f32_to_bf16_rne(unfused));
                            assert_eq!(
                                fused.to_bits(),
                                unfused.to_bits(),
                                "F32 bit mismatch at n={n} c={c} raw={raw_f}"
                            );
                            assert_eq!(
                                fused.to_bits(),
                                unfused_bf16_rt.to_bits(),
                                "BF16 roundtrip bit mismatch at n={n} c={c} raw={raw_f}"
                            );
                        }
                    }
                }
            }
        }
        // Unaligned channel count is refused.
        assert!(pre_fold_eff_lane256(0.25, &[1.0; 64]).is_err());
    }

    #[test]
    fn fp8_dense_fusion_eligibility_predicates_enforce_all_invariants() {
        // fp8_moe_act_eligible
        assert!(fp8_moe_act_eligible(true, true, true, 512, 512, 256));
        assert!(fp8_moe_act_eligible(true, true, true, 512, 2048, 256));
        assert!(!fp8_moe_act_eligible(false, true, true, 512, 512, 256));
        assert!(!fp8_moe_act_eligible(true, false, true, 512, 512, 256));
        assert!(!fp8_moe_act_eligible(true, true, false, 512, 512, 256));
        assert!(!fp8_moe_act_eligible(true, true, true, 0, 512, 256));
        assert!(!fp8_moe_act_eligible(true, true, true, 512, 0, 256));
        assert!(!fp8_moe_act_eligible(true, true, true, 512, 512, 0));
        assert!(!fp8_moe_act_eligible(true, true, true, 384, 384, 256));
        assert!(!fp8_moe_act_eligible(true, true, true, 512, 768, 256));

        // fp8_hc_combine_eligible
        assert!(fp8_hc_combine_eligible(true, true, true, 2048, 256, 4, 4));
        assert!(fp8_hc_combine_eligible(true, true, true, 256, 256, 1, 4));
        assert!(!fp8_hc_combine_eligible(false, true, true, 2048, 256, 4, 4));
        assert!(!fp8_hc_combine_eligible(true, false, true, 2048, 256, 4, 4));
        assert!(!fp8_hc_combine_eligible(true, true, false, 2048, 256, 4, 4));
        assert!(!fp8_hc_combine_eligible(true, true, true, 0, 256, 4, 4));
        assert!(!fp8_hc_combine_eligible(true, true, true, 2048, 0, 4, 4));
        assert!(!fp8_hc_combine_eligible(true, true, true, 2176, 256, 4, 4));
        assert!(!fp8_hc_combine_eligible(true, true, true, 2048, 256, 0, 4));
        assert!(!fp8_hc_combine_eligible(true, true, true, 2048, 256, 5, 4));
    }

    #[test]
    fn fp8_linear_shares_one_cast_per_site() {
        let mut gb = GraphBuilder::new("t");
        let h2 = gb.add_persistent_tensor("L0_h2", SynDataType::Bf16, &[64, 4]);
        let g = add_linear_fp8(&mut gb, h2, "L0_W_gate", 64, 128, 4, "L0_gate");
        let u = add_linear_fp8(&mut gb, h2, "L0_W_up", 64, 128, 4, "L0_up");
        assert_ne!(g, u);
        let specs = gb.persistent_tensor_specs();
        let all = gb.all_tensor_specs();
        let count_p = |n: &str| specs.iter().filter(|s| s.0 == n).count();
        let count_all = |n: &str| all.iter().filter(|s| s.0 == n).count();
        assert_eq!(count_p("L0_h2_xq"), 0);
        assert_eq!(count_all("L0_h2_xq"), 1);
        assert_eq!(count_p("L0_h2_cs"), 1);
        assert_eq!(count_p("L0_h2_sa"), 1);
        assert_eq!(count_p("L0_W_gate_scale"), 1);
        assert_eq!(count_p("L0_W_up_scale"), 1);
        let xq = all.iter().find(|s| s.0 == "L0_h2_xq").unwrap();
        assert_eq!(xq.1, SynDataType::Fp8_143);
        assert_eq!(xq.3, 64 * 4);
        let w = specs.iter().find(|s| s.0 == "L0_W_gate").unwrap();
        assert_eq!((w.1, w.3), (SynDataType::Fp8_143, 64 * 128));
    }

    /// Every value the count takes as lost is zero in FP8, and no value of a normal FP8 number is.
    #[test]
    fn lost_values_are_the_ones_fp8_turns_into_zero() {
        for k in [-7, 0, 5] {
            for x in 0..0x7f80u16 {
                let v = bf16_to_f32(x);
                let mut s = Sizes([0; 257]);
                s.0[Sizes::slot(x)] += 1;
                let at = f64::from(v) * 2f64.powi(k);
                let (values, lost) = s.lost(k);
                assert!(lost <= values);
                if lost == 1 {
                    assert_eq!(crate::engine::fp8_pack::e4m3_rne(at as f32), 0, "{v} at 2^{k}");
                }
                assert!(lost == 1 || values == 0 || at > 0.9 / 1024.0, "{v} at 2^{k}");
            }
        }
    }

    /// One huge value keeps the block in BF16 where the engine can, and only a feed-forward block.
    #[test]
    fn an_outlier_that_empties_a_site_keeps_its_block_in_bf16() {
        let bytes = |v: &[f32]| v.iter().flat_map(|&x| f32_to_bf16_rne(x).to_le_bytes()).collect::<Vec<u8>>();
        let mut c = ActCalibrator::new();
        for site in ["L6_m", "L6_core"] {
            c.observe_bytes(site, &bytes(&[10816.0, 0.1, -0.05, 0.02, 0.0]));
        }
        c.observe_bytes("L7_m", &bytes(&[40.0, 0.1, -0.05, 0.02, 0.0]));
        assert_eq!((c.lost("L6_m"), c.lost("L7_m"), c.lost("L8_m")), (0.75, 0.0, 0.0));
        assert!(c.kept().is_empty());
        assert_eq!(c.keeping_mlp().kept(), ["L6_m".to_string()].into());
    }

    #[test]
    fn calibrator_takes_the_running_maximum_with_one_binade_of_headroom() {
        let mut c = ActCalibrator::new();
        let to_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|&x| f32_to_bf16_rne(x).to_le_bytes())
                .collect()
        };
        c.observe_bytes("L0_h", &to_bytes(&[1.0, -30.0, 2.0]));
        c.observe_bytes("L0_h", &to_bytes(&[0.5, 3.0]));
        let t = c.table();
        let a = t["L0_h"];
        assert_eq!(a.amax, 30.0);
        // 240 / (30 * 2) = 4 -> k = 2
        assert_eq!(a.k, 2);
        assert_eq!(a.cs(), 4.0);
        assert_eq!(a.sa(), 0.25);
    }

    /// Every finite BF16 value counts as clipped at a scale exactly when it leaves the FP8 range.
    #[test]
    fn clips_are_the_values_past_the_fp8_range() {
        for k in [-20, -3, 0, 2, 9] {
            for x in 0..=u16::MAX {
                let v = bf16_to_f32(x);
                if v.is_finite() {
                    let mut s = Sizes([0; 257]);
                    s.0[Sizes::slot(x)] += 1;
                    let past = f64::from(v.abs()) * 2f64.powi(k) > 240.0;
                    assert_eq!(s.clipped(k) == 1, past, "{v} at 2^{k}");
                }
            }
        }
        let mut c = ActCalibrator::new();
        let bytes: Vec<u8> = [1.0f32, -30.0, 130.0, 0.0].iter().flat_map(|&x| f32_to_bf16_rne(x).to_le_bytes()).collect();
        c.observe_bytes("L0_h", &bytes);
        c.observe_bytes("L1_h", &bytes);
        let scale = |k| ActScale { k, amax: 0.0, rms: 0.0 };
        let (clips, missing) = c.against(&[("L0_h".to_string(), scale(3)), ("L9_h".to_string(), scale(9))].into());
        assert_eq!(missing, ["L1_h"]);
        assert_eq!((clips.len(), clips[0].clipped, clips[0].values, clips[0].amax), (1, 1, 4, 130.0));
        assert!(clips[0].any());
        // the table a calibration writes never clips what it saw
        assert!(c.against(&c.table()).0.iter().all(|c| !c.any()));
    }

    #[test]
    fn weight_precision_parses_hybrid_moe_fp8_and_alias() {
        assert_eq!(WeightPrecision::parse("auto"), Some(WeightPrecision::Auto));
        assert_eq!(WeightPrecision::parse("bf16"), Some(WeightPrecision::Bf16));
        assert_eq!(WeightPrecision::parse("fp8"), Some(WeightPrecision::Fp8));
        assert_eq!(
            WeightPrecision::parse("hybrid-moe-fp8"),
            Some(WeightPrecision::HybridMoeFp8)
        );
        assert_eq!(
            WeightPrecision::parse("moe-fp8"),
            Some(WeightPrecision::HybridMoeFp8)
        );
        assert_eq!(WeightPrecision::parse("lbf16"), Some(WeightPrecision::Lbf16));
        for p in [WeightPrecision::Bf16, WeightPrecision::Fp8, WeightPrecision::HybridMoeFp8, WeightPrecision::Fp8All, WeightPrecision::Lbf16] {
            assert_eq!(WeightPrecision::parse(p.flag_name()), Some(p));
        }
        assert_eq!(WeightPrecision::Fp8All.dense_fp8(false), Some(true));
        assert_eq!(WeightPrecision::Lbf16.dense_fp8(false), None);
        // `fp8` is the experts of Qwen4 and every matrix elsewhere; each format has one name a family
        use crate::model_spec::ModelFamily::{MuseGlimmer, Qwen35Moe, Qwen4Moe};
        use WeightPrecision::*;
        assert_eq!([Auto, Bf16, Fp8, HybridMoeFp8, Fp8All, Lbf16].map(|p| p.form(Qwen4Moe)), [Auto, Bf16, HybridMoeFp8, HybridMoeFp8, Fp8All, Lbf16]);
        for family in [MuseGlimmer, Qwen35Moe] {
            assert_eq!([Auto, Bf16, Fp8, HybridMoeFp8, Fp8All, Lbf16].map(|p| p.form(family)), [Auto, Bf16, Fp8, HybridMoeFp8, Fp8, Lbf16]);
        }
        assert_eq!([Fp8, Fp8All].map(|p| p.runs(Qwen4Moe)), [(false, true), (true, true)]);
        assert_eq!([Fp8, Fp8All].map(|p| p.runs(MuseGlimmer)), [(true, false); 2]);
        assert_eq!(WeightPrecision::Lbf16.dense_fp8(true), None);
        assert_eq!(WeightPrecision::parse("int4"), None);
        assert_eq!(WeightPrecision::parse(""), None);
    }
}
