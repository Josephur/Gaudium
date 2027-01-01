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

/// The node `name` that picks the best score of each row of `logits {V, T}` as `out {1, T}`,
/// among the model's tokens.
///
/// A model whose tokens fill no whole blocks of 128 has rows on the card behind its vocabulary
/// (`ModelSpec::vocab` against `ModelSpec::tokens`). Their weights are zeros, so the product
/// scores each of them 0, which can be more than every token scores. No score is changed to keep
/// them out: the card's arithmetic does not keep every BF16 value (measured on a card, #1559: a
/// BF16 addition of `-0.0` returns zero for every subnormal score). Every reader of the scores
/// stops at the tokens instead:
///
/// - **The best score** is this node's. Its kernel goes by the size of its operand, which is the
///   first `tokens` scores of each row and no other ([`crate::engine::direct_abi::FIRST`],
///   `kernels/tpc/ga_argmax_gaudi2.c`), so its pick is a token.
/// - **A draw** is the host's, from the scores of the tokens alone, for every setting of a
///   request: the card's sampler has no count of tokens (`qwen3::direct::sampler::supported`).
/// - **Every row the host reads** is cut to the tokens before anything looks at a score.
/// - **No other program** of such a load reads the scores on the card ([`reads_tokens_alone`]).
/// - **Every row index the card returns** is checked by [`no_token`].
pub(crate) fn add_best(gb: &mut GraphBuilder, spec: &ModelSpec, logits: TensorId, out: TensorId, name: &str) {
    if spec.tokens < spec.vocab {
        // (a count that fits no word is no size of a row, and no kernel takes it)
        let first = u32::try_from(spec.tokens).unwrap_or(u32::MAX);
        gb.add_node("argmax_fwd_bf16", name, &[logits], &[out], &crate::graph::ops::u32_params(&[0, first]));
    } else {
        gb.op_argmax_bf16(name, logits, out, 0);
    }
}

/// How many scores of a row a pick with these node parameters reads, where it says so
/// ([`add_best`]): the model's tokens. `None`: every score of the row.
pub fn first_scores(params: Option<&[u8]>) -> Option<u64> {
    let &[a, b, c, d, e, f, g, h] = params? else {
        return None;
    };
    (u32::from_le_bytes([a, b, c, d]) == 0).then(|| u64::from(u32::from_le_bytes([e, f, g, h])))
}

/// Refuses a program that reads the scores `scores` on the card other than by the pick among
/// the first `tokens` of each row ([`add_best`]): a sampler, a list of the best scores or a pick
/// over whole rows would count the rows behind the vocabulary as tokens.
// TODO(proof #1217): no program of a load with rows behind its vocabulary reads the scores of
// those rows on the card.
pub fn reads_tokens_alone(g: &GraphBuilder, scores: &str, tokens: u64) -> Result<(), String> {
    for n in g.node_io_views() {
        let bounded = n.guid == "argmax_fwd_bf16" && first_scores(g.node_params(n.name)) == Some(tokens);
        if !bounded && n.inputs.iter().any(|i| i.name == scores) {
            return Err(format!(
                "{} ({}) reads the scores of rows behind the {tokens} tokens of the vocabulary",
                n.name, n.guid
            ));
        }
    }
    Ok(())
}

/// Why a request ends at the row `id` that a step named, for a model of `tokens` tokens in `rows`
/// rows on the card. `None`: the row is a token.
// TODO(proof #1217): a row that passes is below `tokens`, and no other one reaches a reply, a
// prompt of the next step or a client.
pub fn no_token(id: u32, tokens: u32, rows: u32) -> Option<String> {
    if id < tokens {
        return None;
    }
    Some(if id < rows {
        format!("row {id} is behind the {tokens} tokens of the vocabulary")
    } else {
        format!("row {id} is no row of a readout of {rows}")
    })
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

    /// The rows behind a vocabulary score 0 on the card, as the product of zero weights does. On
    /// the sampler's host twin over the rows the card holds, a draw names such a row like a token,
    /// with the cuts off and with them on. The host's draw is from the tokens' scores alone: it
    /// names a token at every setting, whatever the rows behind them hold, and at a setting that
    /// leaves every token in, it reaches each of them.
    #[test]
    fn a_draw_over_the_cards_rows_names_rows_behind_the_vocabulary_and_the_hosts_never() {
        use crate::sampler::{sample_row, SampleParams};
        let (tokens, rows) = (1000usize, 1024usize);
        let mut state = 7u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        // (scores like those behind an end of turn: every token below zero)
        let mut row: Vec<u16> = (0..tokens).map(|_| crate::fp8::f32_to_bf16_rne(next() * 30.0 - 32.0)).collect();
        row.resize(rows, 0);
        // (top-k, top-p, min-p): no cut, each cut, all of them
        let settings = [(0, 1.0, 0.0), (40, 1.0, 0.0), (0, 0.9, 0.0), (0, 1.0, 0.05), (20, 0.95, 0.01)];
        let dev = |temperature: f32, (top_k, top_p, min_p): (u64, f32, f32), tokens: usize| {
            SampleParams { temperature, top_k, top_p, min_p, seed: 11, coupled: false, draft_trunc: false }.to_dev(tokens as u64)
        };
        // every temperature a request may have: finite, above zero, with a finite inverse
        let temperatures = [3.0e-39f32, 1.0e-10, 1.0e-3, 0.6, 1.0, 50.0, 1.0e10, 1.0e20, 1.0e32, 1.0e35, 3.0e38];
        // what the rows behind the vocabulary hold changes no draw of the host: it never reads them
        let behind = [0x0000, 0x7f7f, 0x7f80, 0x7fc0, 0xff7f];
        for setting in settings {
            for temperature in temperatures {
                let host = dev(temperature, setting, tokens);
                let mut named = 0;
                for pos in 0..200 {
                    let token = sample_row(&row[..tokens], &host, 0, pos, true).token;
                    assert!(token < tokens, "{setting:?} at {temperature}, position {pos}: {token}");
                    for held in behind {
                        let mut card = row.clone();
                        card[tokens..].fill(held);
                        assert_eq!(sample_row(&card[..tokens], &host, 0, pos, true).token, token, "{setting:?} at {temperature}, position {pos}");
                    }
                    // the card's sampler over its own rows
                    named += usize::from(sample_row(&row, &dev(temperature, setting, rows), 0, pos, true).token >= tokens);
                }
                assert!(named > 0, "{setting:?} at {temperature}: the card's rows are drawn like tokens");
            }
        }
        // a draw that leaves every token in reaches every token, and nothing else
        let (tokens, rows) = (40usize, 128usize);
        let mut flat: Vec<u16> = (0..tokens).map(|_| crate::fp8::f32_to_bf16_rne(next() * 4.0 - 2.0)).collect();
        flat.resize(rows, 0);
        for temperature in [1.0f32, 1.0e10, 1.0e35] {
            let dev = dev(temperature, settings[0], tokens);
            let mut drawn = vec![0u32; tokens];
            for pos in 0..20_000 {
                drawn[sample_row(&flat[..tokens], &dev, 0, pos, true).token] += 1;
            }
            assert!(drawn.iter().all(|&n| n > 0), "at {temperature}: {drawn:?}");
        }
    }

    /// A row index of the card is a token or ends the request with the reason: a row behind the
    /// vocabulary, or one no readout has.
    #[test]
    fn a_row_the_card_names_is_a_token_or_the_reason() {
        assert_eq!([0, 999].map(|id| no_token(id, 1000, 1024)), [None, None]);
        for id in [1000, 1023] {
            assert!(no_token(id, 1000, 1024).unwrap().contains("behind the 1000 tokens"), "{id}");
        }
        for id in [1024, u32::MAX] {
            assert!(no_token(id, 1000, 1024).unwrap().contains("no row of a readout of 1024"), "{id}");
        }
        // a model whose rows are all tokens has none behind them
        assert_eq!(no_token(1023, 1024, 1024), None);
        assert!(no_token(1024, 1024, 1024).unwrap().contains("no row of a readout of 1024"));
    }

    /// A model whose tokens fill no whole blocks of 128 keeps its one product, as every model
    /// does: no node changes a score. Its pick of the best score says how many scores of a row are
    /// tokens, and a program that reads the scores any other way is refused. A model of whole
    /// blocks has the pick every model had.
    #[test]
    fn a_vocabulary_of_no_whole_blocks_is_picked_from_its_tokens_alone() {
        for fp8 in [false, true] {
            let mut s = spec_of(ModelFamily::Qwen35Dense, false, fp8);
            if fp8 {
                resolve(LmHeadPrecision::Fp8, &mut s, false).unwrap();
            }
            let (hid, vocab) = (s.hidden, s.vocab);
            let product = if fp8 { "fp8_gemm_bf16" } else { "gemm" };
            let build = |s: &ModelSpec, rows: u64| {
                let mut gb = GraphBuilder::new("t");
                let h = gb.add_persistent_tensor("h_final", DataType::Bf16, &[hid, rows]);
                let y = add_lm_head(&mut gb, s, h, rows, "logits", true);
                let out = gb.add_persistent_tensor("tokens", DataType::Int32, &[1, rows]);
                add_best(&mut gb, s, y, out, "argmax");
                gb
            };
            let whole = build(&s, 3);
            s.tokens = s.vocab - 24;
            for rows in [1, 3] {
                let gb = build(&s, rows);
                // the same nodes over the same tensors as a model of whole blocks has
                let shape = |g: &GraphBuilder| {
                    let names = |v: &[crate::graph::TensorView<'_>]| v.iter().map(|t| (t.name.to_owned(), t.dims.to_vec())).collect::<Vec<_>>();
                    g.node_io_views().iter().map(|n| (n.guid.to_owned(), n.name.to_owned(), names(&n.inputs), names(&n.outputs))).collect::<Vec<_>>()
                };
                if rows == 3 {
                    assert_eq!(shape(&gb), shape(&whole));
                }
                let views = gb.node_io_views();
                assert_eq!(views.iter().filter(|n| n.guid == product).count(), 1);
                assert!(views.iter().all(|n| n.guid != "add_fwd_bf16"));
                let size = gb.persistent_tensor_specs().iter().find(|t| t.0 == "logits").map(|t| t.2.clone());
                assert_eq!(size, Some(vec![vocab, rows]));
                assert_eq!(first_scores(gb.node_params("argmax")), Some(s.tokens));
                assert_eq!(reads_tokens_alone(&gb, "logits", s.tokens), Ok(()));
                // a count of another model is no bound of this one's
                assert!(reads_tokens_alone(&gb, "logits", s.tokens - 1).unwrap_err().contains("argmax (argmax_fwd_bf16) reads the scores of rows behind"));
            }
            // a pick over whole rows, a sampler or a list of the best scores is no reader of such a model
            assert_eq!(first_scores(whole.node_params("argmax")), None);
            let why = reads_tokens_alone(&whole, "logits", s.tokens).unwrap_err();
            assert!(why.contains("argmax (argmax_fwd_bf16)") && why.contains(&format!("behind the {} tokens", s.tokens)), "{why}");
            let mut gb = build(&s, 1);
            let logits = gb.get_or_add_persistent_tensor("logits", DataType::Bf16, &[vocab, 1]);
            let lists = gb.add_persistent_tensor("row_lists", DataType::Bf16, &[64, 32, 1]);
            gb.add_node("gaudium_row_list", "lists", &[logits], &[lists], &[]);
            assert!(reads_tokens_alone(&gb, "logits", s.tokens).unwrap_err().contains("lists (gaudium_row_list)"));
        }
        // the parameters of a pick: its axis alone, or the axis and the scores it reads
        let words = |w: &[u32]| crate::graph::ops::u32_params(w);
        assert_eq!(first_scores(Some(&words(&[0, 248_168]))), Some(248_168));
        for other in [words(&[0]), words(&[1, 248_168]), words(&[0, 248_168, 0]), vec![], vec![0; 7]] {
            assert_eq!(first_scores(Some(&other)), None, "{other:?}");
        }
        assert_eq!(first_scores(None), None);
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
