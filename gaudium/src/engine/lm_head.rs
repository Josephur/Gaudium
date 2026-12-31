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
//!   through [`add_lm_head`]. The K=0 readout, the verify steps and a drafter that shares the full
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
use crate::graph::{DataType, GraphBuilder, TensorId};
use crate::decisions::{lm_head_is_fp8, lm_head_plan, lm_head_refused, LmHeadPlan};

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
/// Suffix of the product of a readout whose rows behind the vocabulary are masked (`<readout>_raw`).
const RAW_SUFFIX: &str = "_raw";
/// What the names of the tail rows start with: `vocab_tail_<tokens>_<T>` holds `T` of them for a
/// model of `tokens` tokens. The name says both, so that the bytes are the same wherever a program
/// names them, and a program states how many of its rows are tokens.
const TAIL_PREFIX: &str = "vocab_tail_";
/// What the tail gives a row behind the vocabulary: BF16 `-1.0003e30`, the device sampler's own
/// score of a token outside the support (`NEGF` of `kernels/tpc/samp_gaudi2.c`, `sampler::NEG`).
/// The product of such a row is zero, since its weights are, so the readout holds exactly this
/// value there while the final rows are finite.
///
/// It is a low score, and no exclusion by itself: a step that scales scores by `1 / temperature`
/// brings it near the others at a very high temperature, and a model can in principle score every
/// token lower. What keeps a row behind the vocabulary out of a reply is stated at
/// [`device_bars_tail`]; the value only has to be below the scores of the tokens for that.
pub const BF16_NEVER: u16 = 0xF14A;
/// BF16 `-0.0`. In IEEE arithmetic the sum of a score and it is that score, bit for bit.
// TODO(#1559): confirm on the card that the TPC's BF16 addition keeps every score so, subnormal
// ones included, before a result is called bit-identical to the unmasked product: the card test
// of `qwen3::direct::tail_card` prints it by kind of score.
const BF16_NEG_ZERO: u16 = 0x8000;
/// The highest temperature at which a request of a model with rows behind its vocabulary is drawn
/// on the card ([`device_bars_tail`]).
pub const TAIL_TEMPERATURE: f32 = 1.0e20;

/// Whether the card may pick the tokens of a request at `temperature` (0: the best score) for a
/// model with rows behind its vocabulary. Otherwise the host picks them, from the scores of the
/// tokens alone.
///
/// The card's sampler draws among the scores within `sampler::DELTA * temperature` of the best
/// one, and its greedy pick takes the best. A row behind the vocabulary scores [`BF16_NEVER`]. Up
/// to [`TAIL_TEMPERATURE`] that span is less than half a step of f32 at that score, so the lowest
/// score of the support is above it whenever one token scores more than it does. Should every
/// token score less, the card can name such a row: every id it returns is checked against the
/// tokens on the host, and the request ends there.
// TODO(proof #1217): for `0 <= t <= TAIL_TEMPERATURE` and a best score `m > NEVER` in BF16,
// `m - DELTA * t > NEVER` in f32, so no row behind the vocabulary is in the support.
pub fn device_bars_tail(temperature: f32) -> bool {
    (0.0..=TAIL_TEMPERATURE).contains(&temperature)
}

/// The name of the `rows` tail rows of a model with `tokens` tokens, which fill no whole blocks of
/// 128.
pub fn tail_name(tokens: u64, rows: u64) -> String {
    format!("{TAIL_PREFIX}{tokens}_{rows}")
}

/// The `[tokens, rows]` a tail tensor `name` holds, if it is one.
pub fn tail_of(name: &str) -> Option<[u64; 2]> {
    let (tokens, rows) = name.strip_prefix(TAIL_PREFIX)?.split_once('_')?;
    let (tokens, rows): (u64, u64) = (tokens.parse().ok()?, rows.parse().ok()?);
    (tokens > 0 && rows > 0 && tail_name(tokens, rows) == name).then_some([tokens, rows])
}

/// The tail rows `{V, rows}` of a model with `tokens` tokens in `vocab` rows on the card: `-0.0`
/// for a token, so that the readout keeps its score, and [`BF16_NEVER`] for a row behind the
/// vocabulary, whose product is zero.
// TODO(proof #1217): each row has `vocab` entries, the first `tokens` of them `-0.0` and every
// other one `BF16_NEVER`, and `tokens <= vocab`.
pub fn tail_bytes(tokens: u64, vocab: u64, rows: u64) -> Result<Vec<u8>, String> {
    let size = |n: u64| usize::try_from(n).ok();
    let (Some(tokens), Some(vocab), Some(rows)) = (size(tokens), size(vocab), size(rows)) else {
        return Err("tail rows: a count does not fit an address".into());
    };
    let total = vocab.checked_mul(rows).and_then(|n| n.checked_mul(2));
    let (Some(total), true) = (total, tokens <= vocab && rows > 0) else {
        return Err(format!("tail rows: {rows} rows of {vocab} for {tokens} tokens"));
    };
    let mut row = Vec::with_capacity(vocab * 2);
    for v in 0..vocab {
        row.extend_from_slice(&if v < tokens { BF16_NEG_ZERO } else { BF16_NEVER }.to_le_bytes());
    }
    let mut out = Vec::with_capacity(total);
    for _ in 0..rows {
        out.extend_from_slice(&row);
    }
    Ok(out)
}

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
    // TODO(proof #1217): distinguish dense FP8 vs hybrid routed-MoE FP8 in lm_head_plan if needed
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
#[cfg(test)]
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
    // The rows a request's tokens are picked from, of a model whose tokens fill no whole blocks:
    // the product writes rows of its own, and their sum with the tail rows is the readout. The
    // product keeps the readout's node name, which the lowering knows the step's last part by.
    // (A drafter's rows are guesses, and its readout is the product alone.)
    if y_persistent && spec.tokens < spec.vocab {
        let raw = product(gb, spec, x, t, &format!("{y_name}{RAW_SUFFIX}"), y_name, false);
        let tail = gb.get_or_add_persistent_tensor(tail_name(spec.tokens, t), DataType::Bf16, &[spec.vocab, t]);
        let y = gb.add_persistent_tensor(y_name, DataType::Bf16, &[spec.vocab, t]);
        gb.op_add_bf16(format!("{y_name}_tail"), raw, tail, y);
        return y;
    }
    product(gb, spec, x, t, y_name, y_name, y_persistent)
}

/// The product `y {V, T} = lm_head . x {H, T}` of [`add_lm_head`], every row of the card's matrix,
/// by a node called `<node>_gemm`.
fn product(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    t: u64,
    y_name: &str,
    node: &str,
    y_persistent: bool,
) -> TensorId {
    let (hid, vocab) = (spec.hidden, spec.vocab);
    let w_name = weight_name(spec);
    if w_name != FP8_NAME {
        if node != y_name {
            // (neither matrix of a readout is one of the trunk's FP8 matrices)
            let w = gb.get_or_add_persistent_tensor(w_name, DataType::Bf16, &[hid, vocab]);
            let y = gb.add_intermediate(y_name, DataType::Bf16, &[vocab, t]);
            gb.op_gemm(format!("{node}_gemm"), x, w, y, false, true);
            return y;
        }
        return if y_persistent {
            crate::engine::qwen3::add_linear_bf16(gb, x, w_name, hid, vocab, t, y_name)
        } else {
            crate::engine::qwen3::add_linear_bf16_interm(gb, x, w_name, hid, vocab, t, y_name)
        };
    }
    assert_eq!(
        gb.tensor_dtype(x),
        DataType::Bf16,
        "the FP8 readout casts BF16 rows: '{}' is not BF16",
        gb.tensor_name(x)
    );
    let site = gb.tensor_name(x).to_owned();
    let cs = gb.get_or_add_persistent_tensor(CAST_CS, DataType::Float, &[1]);
    let sa = gb.get_or_add_persistent_tensor(CAST_SA, DataType::Float, &[1]);
    let xq = crate::engine::fp8_graph::cast_to_fp8(
        gb,
        x,
        cs,
        &format!("{site}{CAST_SUFFIX}"),
        &format!("{site}_lmcast"),
        hid,
        t,
    );
    // (the lowering knows this part of a step by the cast before it, whatever the product is called)
    crate::engine::fp8_graph::fp8_gemm(
        gb, xq, sa, FP8_NAME, FP8_SCALE, hid, vocab, t, y_name, y_persistent,
    )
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
#[cfg(test)]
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
    // TODO(proof #1217): prove hidden > 0 and bound = sqrt(hidden) * gmax keeps every stream-averaged norm output <= FP8_MAX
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

    /// The tail rows hold `-0.0` for every token, whose score an IEEE sum keeps bit for bit, and the
    /// sampler's own lowest score for each row behind the vocabulary, in every row a step reads.
    #[test]
    fn the_tail_rows_keep_the_tokens_and_lower_the_rows_behind_them() {
        let bytes = tail_bytes(5, 8, 2).unwrap();
        let words: Vec<u16> = bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        let row = [0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0xF14A, 0xF14A, 0xF14A];
        assert_eq!(words, [row, row].concat());
        // the sampler's constant is -1e30f, and this is the BF16 it rounds to
        assert_eq!(crate::fp8::f32_to_bf16_rne(crate::sampler::NEG), BF16_NEVER);
        let never = crate::fp8::bf16_to_f32(BF16_NEVER);
        // the product of a row of zeros is a zero of either sign, and the sum is the value itself
        for zero in [0.0f32, -0.0] {
            assert_eq!(crate::fp8::f32_to_bf16_rne(never + zero), BF16_NEVER);
        }
        // a token's score plus -0.0 is that score in IEEE arithmetic, the sign of zero and the
        // smallest scores included (what the card's own addition does with them is #1559's to measure)
        let minus_zero = crate::fp8::bf16_to_f32(BF16_NEG_ZERO);
        for bits in [0x0000u16, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x3FC0, 0xC0E8, 0x7F7F, 0xFF7F] {
            let score = crate::fp8::bf16_to_f32(bits);
            assert_eq!(crate::fp8::f32_to_bf16_rne(score + minus_zero), bits, "{bits:#06x}");
        }
        // names: one tensor per number of tokens and rows, and nothing else is one
        assert_eq!(tail_name(248_168, 1), "vocab_tail_248168_1");
        for at in [[1, 1], [248_168, 16], [5, 4096]] {
            assert_eq!(tail_of(&tail_name(at[0], at[1])), Some(at));
        }
        for other in [
            "vocab_tail_", "vocab_tail_5", "vocab_tail_5_", "vocab_tail_5_0", "vocab_tail_0_1", "vocab_tail_5_01",
            "vocab_tail_+5_1", "vocab_tail_5_1x", "W_lm", "logits",
        ] {
            assert_eq!(tail_of(other), None, "{other}");
        }
        // refused: more tokens than rows, and no rows
        assert!(tail_bytes(9, 8, 1).is_err());
        assert!(tail_bytes(5, 8, 0).is_err());
        assert_eq!(tail_bytes(8, 8, 1).unwrap(), [0x00, 0x80].repeat(8));
    }

    /// The low score of the rows behind the vocabulary is no exclusion by itself. On the sampler's
    /// host twin, with the rows the card holds: up to [`TAIL_TEMPERATURE`] no draw of any setting
    /// names such a row, and it is the draw the host makes from the tokens' scores alone. Above it
    /// the card's sampler does draw them, which is why those requests are the host's.
    #[test]
    fn no_draw_names_a_row_behind_the_vocabulary() {
        use crate::sampler::{sample_row, SampleParams};
        let (tokens, rows) = (1000usize, 1024usize);
        let mut state = 7u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut row: Vec<u16> = (0..tokens).map(|_| crate::fp8::f32_to_bf16_rne(next() * 30.0 - 20.0)).collect();
        row.resize(rows, BF16_NEVER);
        let settings = [(0, 1.0, 0.0), (40, 0.9, 0.0), (0, 1.0, 0.05), (20, 0.95, 0.01)];
        let dev = |temperature: f32, (top_k, top_p, min_p): (u64, f32, f32)| {
            SampleParams { temperature, top_k, top_p, min_p, seed: 11, coupled: false, draft_trunc: false }.to_dev(tokens as u64)
        };
        for setting in settings {
            for temperature in [3.0e-39f32, 1.0e-10, 1.0e-3, 0.6, 1.0, 50.0, 1.0e10, TAIL_TEMPERATURE] {
                assert!(device_bars_tail(temperature), "{temperature}");
                let dev = dev(temperature, setting);
                for pos in 0..200 {
                    let card = sample_row(&row, &dev, 0, pos, true).token;
                    let host = sample_row(&row[..tokens], &dev, 0, pos, true).token;
                    assert!(card < tokens, "{setting:?} at {temperature}, position {pos}: {card}");
                    assert_eq!(card, host, "{setting:?} at {temperature}, position {pos}");
                }
            }
        }
        // the best score alone, which the card takes without a draw
        assert!(device_bars_tail(0.0));
        let best = (0..rows).max_by(|&a, &b| crate::fp8::bf16_to_f32(row[a]).total_cmp(&crate::fp8::bf16_to_f32(row[b]))).unwrap();
        assert!(best < tokens);
        // above the bound the span of the support reaches the rows behind the vocabulary
        for temperature in [1.0e32f32, 1.0e35] {
            assert!(!device_bars_tail(temperature), "{temperature}");
            let dev = dev(temperature, settings[0]);
            let behind = (0..4000).filter(|&pos| sample_row(&row, &dev, 0, pos, true).token >= tokens).count();
            assert!(behind > 0, "at {temperature} the card's rows are drawn like tokens");
            assert!((0..4000).all(|pos| sample_row(&row[..tokens], &dev, 0, pos, true).token < tokens));
        }
        for no in [f32::NAN, -1.0, f32::INFINITY, TAIL_TEMPERATURE * 1.0001] {
            assert!(!device_bars_tail(no), "{no}");
        }
    }

    /// A model whose tokens fill no whole blocks of 128: the readout a request's tokens are picked
    /// from is the product plus the tail rows, a drafter's readout is the product alone, and a
    /// model of whole blocks keeps its one product.
    #[test]
    fn a_vocabulary_of_no_whole_blocks_gets_a_masked_target_readout() {
        for fp8 in [false, true] {
            let mut s = spec_of(ModelFamily::Qwen35Dense, false, fp8);
            if fp8 {
                resolve(LmHeadPrecision::Fp8, &mut s, false).unwrap();
            }
            s.tokens = s.vocab - 24;
            let (hid, vocab) = (s.hidden, s.vocab);
            let (product, weight) = if fp8 { ("fp8_gemm_bf16", FP8_NAME) } else { ("gemm", BF16_NAME) };
            let mut gb = GraphBuilder::new("t");
            let h = gb.add_persistent_tensor("h_final", DataType::Bf16, &[hid, 3]);
            let y = add_lm_head(&mut gb, &s, h, 3, "logits", true);
            assert_eq!(gb.tensor_name(y), "logits");
            add_lm_head(&mut gb, &s, h, 3, "blk_logits", false);
            let p = gb.persistent_tensor_specs();
            let size = |n: &str| p.iter().find(|s| s.0 == n).map(|s| (s.1, s.2.clone(), s.3));
            let rows = Some((DataType::Bf16, vec![vocab, 3], vocab * 3 * 2));
            assert_eq!(size("logits"), rows);
            let tail = tail_name(s.tokens, 3);
            assert_eq!(size(&tail), rows);
            assert_eq!(size("logits_raw"), None, "the product is a step's own scratch");
            assert!(size(weight).is_some());
            let views = gb.node_io_views();
            let names = |v: &[crate::graph::TensorView<'_>]| v.iter().map(|t| t.name.to_owned()).collect::<Vec<_>>();
            let adds: Vec<_> = views.iter().filter(|n| n.guid == "add_fwd_bf16").collect();
            assert_eq!(adds.len(), 1);
            assert_eq!(names(&adds[0].inputs), ["logits_raw", tail.as_str()]);
            assert_eq!(names(&adds[0].outputs), ["logits"]);
            let products: Vec<_> = views.iter().filter(|n| n.guid == product).collect();
            let outs: Vec<_> = products.iter().map(|n| names(&n.outputs)).collect();
            assert_eq!(outs, [["logits_raw"], ["blk_logits"]]);
            // the BF16 product keeps the name the lowering knows a step's readout by
            let called: Vec<_> = products.iter().map(|n| n.name).collect();
            assert_eq!(called, [if fp8 { "logits_raw_gemm" } else { "logits_gemm" }, "blk_logits_gemm"]);
            for n in &products {
                assert!(names(&n.inputs).iter().any(|i| i == weight), "{:?}", names(&n.inputs));
            }

            // whole blocks: the product writes the readout itself
            s.tokens = s.vocab;
            let mut gb = GraphBuilder::new("t");
            let h = gb.add_persistent_tensor("h_final", DataType::Bf16, &[hid, 3]);
            add_lm_head(&mut gb, &s, h, 3, "logits", true);
            assert!(gb.persistent_tensor_specs().iter().all(|s| tail_of(&s.0).is_none()));
            assert!(gb.node_io_views().iter().all(|n| n.guid != "add_fwd_bf16"));
        }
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
        let h = gb.add_persistent_tensor("h_final", DataType::Bf16, &[hid, 3]);
        let y = add_lm_head(&mut gb, &s, h, 3, "logits", true);
        // a second reader of the same rows shares the cast
        let y2 = add_lm_head(&mut gb, &s, h, 3, "logits_b", false);
        assert_ne!(y, y2);
        let p = gb.persistent_tensor_specs();
        let all = gb.all_tensor_specs();
        let find = |v: &[(String, DataType, Vec<u64>, u64)], n: &str| {
            v.iter().find(|s| s.0 == n).map(|s| (s.1, s.2.clone(), s.3))
        };
        assert_eq!(find(&p, FP8_NAME), Some((DataType::Fp8_143, vec![hid, vocab], hid * vocab)));
        assert_eq!(find(&p, FP8_SCALE), Some((DataType::Float, vec![vocab], vocab * 4)));
        assert_eq!(find(&p, CAST_CS), Some((DataType::Float, vec![1], 4)));
        assert_eq!(find(&p, CAST_SA), Some((DataType::Float, vec![1], 4)));
        assert_eq!(find(&p, BF16_NAME), None);
        assert_eq!(find(&p, "logits"), Some((DataType::Bf16, vec![vocab, 3], vocab * 3 * 2)));
        assert_eq!(find(&p, "logits_b"), None);
        assert_eq!(all.iter().filter(|s| s.0 == "h_final_lmq").count(), 1);
        assert_eq!(find(&all, "h_final_lmq"), Some((DataType::Fp8_143, vec![hid, 3], hid * 3)));
        let views = gb.node_io_views();
        let guid = |g: &str| views.iter().filter(|n| n.guid == g).count();
        assert_eq!(guid("convert_to_fp8_bf16"), 1);
        assert_eq!(guid("fp8_gemm_bf16"), 2);

        // the BF16 twin: one plain GEMM over W_lm, none of the FP8 tensors
        s.lm_head = LmHeadPrecision::Bf16;
        let mut gb = GraphBuilder::new("t");
        let h = gb.add_persistent_tensor("h_final", DataType::Bf16, &[hid, 3]);
        add_lm_head(&mut gb, &s, h, 3, "logits", true);
        let p = gb.persistent_tensor_specs();
        assert_eq!(find(&p, BF16_NAME), Some((DataType::Bf16, vec![hid, vocab], hid * vocab * 2)));
        assert!(p.iter().all(|s| !is_fp8_tensor(&s.0)));
    }

    /// Every step graph of the Qwen3 family reads the load's one matrix: under the FP8
    /// head none binds `W_lm` and each readout binds the codes, row scales and cast scales; under
    /// the default head none binds an FP8 readout tensor. A BF16 DSpine drafter reads BF16 rows on
    /// the device, so it binds its own copy (`ds_W_lm`) beside the codes. An FP8 one reads the codes
    /// themselves, for its proposals and for their base scores, and binds no copy at all.
    #[test]
    fn every_step_graph_reads_the_loads_one_matrix() {
        use crate::engine::qwen3::spec::{build_spec_step_graph, dflash2, dflash2_step, dspine};
        use crate::engine::qwen3::build_decode_step_graph;

        let dsc = dspine::DSpineCfg::from_json(dspine::tests::CFG_27B).unwrap();
        let ds8 = dspine::DSpineCfg { fp8: true, fp8_head: true, nvd: spec_of(ModelFamily::Qwen35Dense, false, true).vocab, ..dsc.clone() };
        let mut dfc = dflash2::DFlash2Cfg::from_json(dflash2::tests::CFG_27B).unwrap();
        dfc.plan_context(16384, 512, true);
        let mut dfc_dv = dfc.clone();
        dfc_dv.nvd = 4096;

        // (label, graph, reads the full readout through the target's matrix)
        let graphs = |s: &ModelSpec| -> Vec<(&'static str, crate::graph::GraphBuilder)> {
            vec![
                ("step", build_decode_step_graph(s, 16384, 1, &[])),
                ("verify", build_spec_step_graph(s, 16384, 1, 8, 16, None, &[])),
                ("dspine", build_spec_step_graph(s, 16384, 1, 8, 16, Some(&dsc), &[])),
                ("dspine fp8", build_spec_step_graph(s, 16384, 1, 8, 16, Some(&ds8), &[])),
                ("dflash2", dflash2_step::build_step_graph(s, &dfc, 16384, 1, 8, 8, &[])),
                ("dflash2 dv", dflash2_step::build_step_graph(s, &dfc_dv, 16384, 1, 8, 8, &[])),
            ]
        };
        let names = |gb: &GraphBuilder| -> Vec<String> {
            gb.persistent_tensor_specs().into_iter().map(|t| t.0).collect()
        };
        let has = |n: &[String], w: &str| n.iter().any(|x| x == w);

        let mut fp8 = spec_of(ModelFamily::Qwen35Dense, false, true);
        resolve(LmHeadPrecision::Fp8, &mut fp8, false).unwrap();
        for (label, gb) in graphs(&fp8) {
            let n = names(&gb);
            assert!(!has(&n, BF16_NAME), "{label}: binds the BF16 matrix");
            for t in device_tensors(&fp8) {
                assert!(has(&n, t), "{label}: {t} not bound");
            }
            assert_eq!(has(&n, dspine::DS_LM), label == "dspine", "{label}");
            assert!(!n.iter().any(|x| x.starts_with("ds_W_lmd")), "{label}: a second FP8 copy");
            let views = gb.node_io_views();
            let readers = |guid: &str| -> Vec<Vec<String>> {
                views.iter().filter(|v| v.guid == guid && v.name.contains("blk_")).map(|v| v.inputs.iter().map(|i| i.name.to_owned()).collect()).collect()
            };
            if label == "dspine fp8" {
                let [ref product] = readers("fp8_gemm_bf16")[..] else { panic!("{label}: one product proposes") };
                // (the cast of the drafter's own rows)
                assert_eq!(product[1..], [FP8_NAME, "ds_D5_xin_sa", FP8_SCALE].map(str::to_owned));
                let [ref base] = readers("gaudium_ds_base_fp8")[..] else { panic!("{label}: one node of base scores") };
                assert_eq!(base[3..], [FP8_NAME, FP8_SCALE].map(str::to_owned));
            }
            assert_eq!(readers("gaudium_ds_base").len(), usize::from(label == "dspine"), "{label}");
            let casts = views.iter().filter(|v| v.name.ends_with("_lmcast")).count();
            assert!(casts >= 1, "{label}: no readout cast");
        }

        // the default head: the same builders bind W_lm and none of the FP8 readout's tensors
        let mut bf16 = spec_of(ModelFamily::Qwen35Dense, false, true);
        resolve(LmHeadPrecision::Bf16, &mut bf16, false).unwrap();
        for (label, gb) in graphs(&bf16) {
            let n = names(&gb);
            assert!(has(&n, BF16_NAME), "{label}: W_lm not bound");
            assert_eq!(has(&n, "ds_W_lmd_f8"), label == "dspine fp8", "{label}");
            assert!(n.iter().all(|x| !is_fp8_tensor(x) && x != dspine::DS_LM), "{label}");
            assert!(
                gb.node_io_views().iter().all(|v| !v.name.ends_with("_lmcast")),
                "{label}"
            );
        }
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
            assert_eq!(dims(FP8_NAME), Some((DataType::Fp8_143, vec![hid, vocab])));
            assert_eq!(dims(FP8_SCALE), Some((DataType::Float, vec![vocab])));
            assert_eq!(dims(BF16_NAME), None);
        }
        // the traffic model reads the head's dtype from the matrix the step binds
        let d = crate::engine::qwen3_traffic::step_dtypes(&s).unwrap();
        assert_eq!(d.head, Some(DataType::Fp8_143));
        s.lm_head = LmHeadPrecision::Bf16;
        let d = crate::engine::qwen3_traffic::step_dtypes(&s).unwrap();
        assert_eq!(d.head, Some(DataType::Bf16));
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
