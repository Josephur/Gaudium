//! The Direct launches of a block drafter's own kernels (`gaudium_df_*`, and the ring forms
//! `gaudium_ds_ctxr` and `gaudium_ds_softr`) at the sizes of its graph's nodes.
//!
//! The graph compiler's glue (`kernels/glue/{gdn,st,sp}_glue.cpp`) derives the object, the scalar
//! words and the index space of such a node from its operands. [`launch`] reads the same facts, so
//! every Direct engine that runs a DFlash2 drafter gets its programs from the shapes of its own
//! checkpoint: Qwen4 checks them against the launches it pins for each step, Qwen3 makes a contract
//! of them. Objects are named here once, with the SHA-384 of their whole `.text`.
use super::direct_abi::pin;
use g2cf_exec::tpc::{
    Element::{Bf16, F32, I32},
    Operand::{self, Input, Output},
};

/// An object of `kernels/tpc` and the digest of its text.
pub(crate) type Object = (&'static str, [u8; 48]);

pub(crate) const CONV: Object = (
    "df_conv_gaudi2.o",
    pin("ad1efb12bcdccd91aec26c3e52803586ed1d44d8fbe96b5db8f541830657914aa31b15c769aab36183c84d44b2893187"),
);
/// `-DBLOCKS`: the second tap of the convolution is absent at every block's first row, so the
/// blocks of several lanes stacked in one launch never leak into each other.
pub(crate) const CONVB: Object = (
    "df_convb_gaudi2.o",
    pin("63b5d20d5ec83eeee22fb03c43d3e07bd70da7bbea2d0688170197b7daf7cd59db2963ba3d36d3bc748261ca993405f0"),
);
/// 32 query heads over 8 of keys and values.
pub(crate) const ATTN_PREP: Object = (
    "df_attn_prep_gaudi2.o",
    pin("5a3167d1559769f45ebcd3bfaa6b0a004883476e675d18ebe4f394b3b8d52ba08b2e60e99347cd9ba3e61b67f8af0874"),
);
/// 16 query heads over 2.
pub(crate) const ATTN_PREP_G2Q8: Object = (
    "df_attn_prep_g2q8_gaudi2.o",
    pin("b27a04314c73e611df10d0b7249d8e2a75ac552341cccea064b76da66322b45fc7952666cd2246887be6ea067c16cd65"),
);
pub(crate) const CTX: Object = (
    "df_ctx_gaudi2.o",
    pin("47732aaf3d9c81d8cb0c51122b88f22e629f279cba33cc00161e02e7180056ad99a3262fd6efcddf3d715508c9de6c32"),
);
pub(crate) const CTX_RING: Object = (
    "ds_ctxr_gaudi2.o",
    pin("67a4d8a838ad407ac1c6741f30ed712dac0c872aa554ae45701c56dc01faeda1ff76d4125ef914afba369c7da4c7420b"),
);
/// A block row attends to the block rows up to its own.
pub(crate) const SOFTMAX: Object = (
    "ds_softmax_gaudi2.o",
    pin("4041bf0aba283b3352613da0c90b9cd4b8338f7fec1be0d2647e511450b0a7e655980075989354cc4810069cbc765a82"),
);
pub(crate) const SOFTMAX_RING: Object = (
    "ds_softr_gaudi2.o",
    pin("0d0483d7c39f52c1a84963993e2b0c2391fb6231c198842147371471fc4e2b48bcfc1bba6c1a5eea17990daf90a42cfe"),
);
/// A block row attends to the whole block.
pub(crate) const SOFTMAX_BOTH: Object = (
    "df_softmax_gaudi2.o",
    pin("4632ea541f3fd04ff9e48847b02645a00771acc704ddf2d95101cac7bef0ec7adad8f65a056440c0af84e37f74cd6aad"),
);
pub(crate) const SOFTMAX_BOTH_RING: Object = (
    "df_softr_gaudi2.o",
    pin("edfb3b3824270049ef3e448af70f899d7dedfbb3167ffe0ee83ee846fb879774b71b43d143663aa4c04563eb23ba0089"),
);
/// 32 query heads over 8 of keys and values.
pub(crate) const POST: Object = (
    "df_post_gaudi2.o",
    pin("9f9689246e94bf31d6f7b34a52ef088490dc0e28b54d933477d1e6e9d0d4f62b78d47069e657aec1f8c2295226c69257"),
);
/// 16 query heads over 2.
pub(crate) const POST_G2Q8: Object = (
    "df_post_g2q8_gaudi2.o",
    pin("5af682114ef4c58c3a402a48d16c123a8e3e53dd7ae5918b6d1cba82c37673fb7fbd505042ca0339b8099f8b0801d3b2"),
);
pub(crate) const TOPK1: Object = ("df_topk1_gaudi2.o", super::direct_select::TOPK1_PIN);
pub(crate) const TOPK2: Object = ("df_topk2_gaudi2.o", super::direct_select::TOPK2_PIN);
pub(crate) const SCORE: Object = ("df_score_gaudi2.o", super::direct_select::SCORE_PIN);
pub(crate) const WALK: Object = (
    "df_walk_gaudi2.o",
    pin("dd56b5d0630084a7b20f930fdf552900183a6b6e39ddef126b4990ea9ebc0f44f8dd87dac6b2a9e00865100694149951"),
);
pub(crate) const IDS: Object = (
    "df_ids_gaudi2.o",
    pin("1b78892893d5d673c0503831960f6225dec899fe646afe9789887df824180935f8e87021de1d2091e889199dcea7e8c4"),
);
pub(crate) const NEXT: Object = (
    "df_next_gaudi2.o",
    pin("f7c367fb03cf41b80e27a4a4c310ca4cd682f6fb84c772549d4ba79d042a4d3828001a972822437d6370050aaebb11e0"),
);
/// The coefficients of a convolution as FP32 (a plain cast, flat).
pub(crate) const CAST: Object = (
    "direct_df_cast_gaudi2.o",
    pin("bfd1f2116e8e7d590637b1cddd1be6ff2905247b831f69aa0173bb1937e582cf2f69d7fd50039e4a2794dc8ac7bde079"),
);

/// How one of the drafter's kernels runs on its node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Launch {
    pub object: Object,
    pub ops: &'static [Operand],
    pub scalars: Vec<u32>,
    /// Points of the one-dimensional index space.
    pub points: u32,
}

/// Rows of the block one launch of the block attention takes at most.
const BLOCK_ROWS: u32 = 64;
/// The aligned sweeps of a wrapped window's two slot ranges never meet in a ring this much longer.
const RING_GUARD: u32 = 256;

/// Which build serves `heads` query heads over `kv` of keys and values.
fn build(heads: u32, kv: u32, wide: Object, narrow: Object) -> Option<Object> {
    match (heads, kv) {
        (32, 8) => Some(wide),
        (16, 2) => Some(narrow),
        _ => None,
    }
}

/// `n` channels as whole vectors of 128 lanes.
fn vectors(n: u32) -> Option<u32> {
    (n > 0 && n.is_multiple_of(128)).then_some(n / 128)
}

macro_rules! ops {
    ($($op:expr),+) => {{
        const OPS: &[Operand] = &[$($op),+];
        OPS
    }};
}

/// The launch of a node of kernel `guid` with the parameter words `params` and operands of `dims`
/// (inputs, then outputs, fastest axis first), or `None` where the kernel is not one of the
/// drafter's or was not written for these shapes.
// TODO(rusty-bends-overhaul): the object, scalar words and index space are those the glue gives the
// node, and the kernel touches no element outside operands of these shapes.
pub(crate) fn launch(guid: &str, params: &[u32], dims: &[&[u32]]) -> Option<Launch> {
    const B: Operand = Input(Bf16);
    const F: Operand = Input(F32);
    const I: Operand = Input(I32);
    const OB: Operand = Output(Bf16);
    const OF: Operand = Output(F32);
    const OI: Operand = Output(I32);
    let run = |object, ops, scalars: &[u32], points| Some(Launch { object, ops, scalars: scalars.to_vec(), points });
    match (guid, params, dims) {
        // the side's offset in the coefficients, and that of its second tap
        ("gaudium_df_conv", &[side, tap], [&[h, t], &[kp, a], &[w, 2], &[c, d]]) if [a, d] == [t; 2] && [w, c] == [h; 2] && t > 0 => {
            conv_side(h, kp, side, tap)?;
            run(CONV, ops![B, F, F, OB], &[t, side, tap], vectors(h)?)
        }
        ("gaudium_df_convb", &[side, tap, block], [&[h, t], &[kp, a], &[w, 2], &[c, d]])
            if [a, d] == [t; 2] && [w, c] == [h; 2] && t > 0 && block > 0 && t.is_multiple_of(block) =>
        {
            conv_side(h, kp, side, tap)?;
            run(CONVB, ops![B, F, F, OB], &[t, side, tap, block], vectors(h)?)
        }
        ("gaudium_df_attn_prep", [], [&[q, t], &[kv, a], &[v, b], &[128], &[128], &[128, c], &[128, s], &[1], &[128, rows, g], &[128, 128, x], &[128, 128, y]])
            if [a, b] == [t; 2] && v == kv && c == s && c > 0 && (1..=BLOCK_ROWS).contains(&t) && [x, y] == [g; 2] && vectors(kv) == Some(g) =>
        {
            let heads = vectors(q)?;
            let object = build(heads, g, ATTN_PREP, ATTN_PREP_G2Q8)?;
            (rows == heads / g * t).then_some(())?;
            run(object, ops![B, B, B, F, F, F, F, I, OB, OB, OB], &[t], heads + g)
        }
        // the rows of the context into its caches: one row per position, or a ring
        ("gaudium_df_ctx" | "gaudium_ds_ctxr", [], [&[kv, t], &[v, a], &[128], &[128, c], &[128, s], &[1], &[d], &[2], &[128, rows, g], &[128, e, f]])
            if [a, d] == [t; 2] && v == kv && c == s && c > 0 && (1..=rows).contains(&t) && [e, f] == [rows, g] && vectors(kv) == Some(g) =>
        {
            const OPS: &[Operand] = &[B, B, F, F, F, I, I, I, OB, OB];
            if guid == "gaudium_df_ctx" {
                return run(CTX, OPS, &[t], g);
            }
            vectors(rows)?;
            run(CTX_RING, OPS, &[t, rows], g)
        }
        ("gaudium_ds_softmax" | "gaudium_df_softmax", &[t, window], [&[keys, rows, g], &[128, a, b], &[1], &[2], out, &[128, c, d]])
            if [a, c] == [rows; 2] && [b, d] == [g; 2] && *out == [keys, rows, g] && block_rows(t, rows) && window >= 2 && vectors(keys).is_some() =>
        {
            let object = if guid == "gaudium_ds_softmax" { SOFTMAX } else { SOFTMAX_BOTH };
            run(object, ops![F, F, I, I, OB, OB], &[t, keys, window], rows.checked_mul(g)?)
        }
        ("gaudium_ds_softr" | "gaudium_df_softr", &[t, window], [&[ring, rows, g], &[128, a, b], &[1], &[2], out, &[128, c, d]])
            if [a, c] == [rows; 2] && [b, d] == [g; 2] && *out == [ring, rows, g] && block_rows(t, rows) && window >= 2
                && vectors(ring).is_some() && ring - RING_GUARD.min(ring) >= window =>
        {
            let object = if guid == "gaudium_ds_softr" { SOFTMAX_RING } else { SOFTMAX_BOTH_RING };
            run(object, ops![F, F, I, I, OB, OB], &[t, ring, window], rows.checked_mul(g)?)
        }
        ("gaudium_df_post", [], [&[128, rows, g], &[q, t]]) if g > 0 && t > 0 => {
            let heads = vectors(q)?;
            let object = build(heads, g, POST, POST_G2Q8)?;
            (rows == heads / g * t).then_some(())?;
            run(object, ops![B, OB], &[t], heads)
        }
        // the best 16 of each part of the vocabulary in every row, then of the row
        ("gaudium_df_topk1", [], [&[vocab, t], &[64, parts, a], &[64, b, c]])
            if [a, c] == [t; 2] && b == parts && t > 0 && (1..=64).contains(&parts) && vectors(vocab)?.div_ceil(parts) <= 128 =>
        {
            run(TOPK1, ops![B, OF, OI], &[parts, vocab / 128], parts * t)
        }
        ("gaudium_df_topk2", [], [&[64, parts, t], &[64, a, b], &[16, c], &[16, d]]) if a == parts && [b, c, d] == [t; 3] && t > 0 && (1..=64).contains(&parts) => {
            run(TOPK2, ops![F, I, OI, OF], &[parts], t)
        }
        // the pairs of candidates of neighbouring rows, by the selector's tables of the vocabulary
        ("gaudium_df_score", [], [&[16, t], &[16, a], &[256, b], &[256, vocab], &[256, v], &[c], &[16, 16, steps]])
            if [a, b, c] == [t; 3] && v == vocab && vocab > 0 && steps > 0 && steps.checked_add(1) == Some(t) =>
        {
            run(SCORE, ops![I, F, B, B, B, I, OF], &[], steps)
        }
        ("gaudium_df_walk", [], [&[16, 16, steps], &[16, t], &[a], &[b], &[c]]) if [a, b, c] == [steps; 3] && steps > 0 && steps.checked_add(1) == Some(t) => {
            run(WALK, ops![F, I, OI, OI, OI], &[], 1)
        }
        // the block's ids: the anchor, then the mask
        ("gaudium_df_ids", &[mask], [&[1, t], &[1], &[block]]) if t > 0 && block > 1 => run(IDS, ops![I, I, OI], &[mask], 1),
        // the next step's: the anchor and the chain, which fills the step
        ("gaudium_df_next", &[chain], [&[1, t], &[1], &[a], &[b], &[c], &[n]]) if t > 0 && [a, b, c] == [chain; 3] && chain > 0 && chain.checked_add(1) == Some(n) => {
            run(NEXT, ops![I, I, I, I, I, OI], &[chain], 1)
        }
        _ => None,
    }
}

/// Whether `rows` are whole query groups of a block of `t`.
fn block_rows(t: u32, rows: u32) -> bool {
    (1..=BLOCK_ROWS).contains(&t) && rows > 0 && rows.is_multiple_of(t)
}

/// A side of a convolution of `h` channels, in groups of 16 with two taps a side, lies in its
/// `kp` coefficients.
fn conv_side(h: u32, kp: u32, side: u32, tap: u32) -> Option<()> {
    vectors(h)?;
    (kp == h / 4 && tap == h / 16 && [0, h / 8].contains(&side)).then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(guid: &str, params: &[u32], dims: &[Vec<u32>]) -> Option<Launch> {
        launch(guid, params, &dims.iter().map(|d| &d[..]).collect::<Vec<_>>())
    }

    /// Every kernel of a block of 8 rows, for the two head counts and at two widths of the model.
    /// The shapes of a node agree in every operand: one that differs has no launch.
    #[test]
    fn a_node_has_a_launch_only_where_its_operands_agree() {
        for (h, heads, g, verify) in [(2048u32, 32u32, 8u32, 8u32), (2048, 16, 2, 8), (5120, 32, 8, 16)] {
            let (t, v, ring, rope) = (8u32, 248_320u32, 4352u32, 262_400u32);
            let rows = heads / g * t;
            let nodes: Vec<(&str, Vec<u32>, Vec<Vec<u32>>, Vec<u32>, u32)> = vec![
                ("gaudium_df_conv", vec![h / 8, h / 16], vec![vec![h, t], vec![h / 4, t], vec![h, 2], vec![h, t]], vec![t, h / 8, h / 16], h / 128),
                ("gaudium_df_convb", vec![0, h / 16, t], vec![vec![h, 2 * t], vec![h / 4, 2 * t], vec![h, 2], vec![h, 2 * t]], vec![2 * t, 0, h / 16, t], h / 128),
                (
                    "gaudium_df_attn_prep",
                    vec![],
                    vec![vec![128 * heads, t], vec![128 * g, t], vec![128 * g, t], vec![128], vec![128], vec![128, rope], vec![128, rope], vec![1], vec![128, rows, g], vec![128, 128, g], vec![128, 128, g]],
                    vec![t],
                    heads + g,
                ),
                (
                    "gaudium_ds_ctxr",
                    vec![],
                    vec![vec![128 * g, 512], vec![128 * g, 512], vec![128], vec![128, rope], vec![128, rope], vec![1], vec![512], vec![2], vec![128, ring, g], vec![128, ring, g]],
                    vec![512, ring],
                    g,
                ),
                ("gaudium_df_softr", vec![t, 2048], vec![vec![ring, rows, g], vec![128, rows, g], vec![1], vec![2], vec![ring, rows, g], vec![128, rows, g]], vec![t, ring, 2048], rows * g),
                ("gaudium_df_softmax", vec![t, 2048], vec![vec![4096, rows, g], vec![128, rows, g], vec![1], vec![2], vec![4096, rows, g], vec![128, rows, g]], vec![t, 4096, 2048], rows * g),
                ("gaudium_df_post", vec![], vec![vec![128, rows, g], vec![128 * heads, t]], vec![t], heads),
                ("gaudium_df_topk1", vec![], vec![vec![v, t], vec![64, 32, t], vec![64, 32, t]], vec![32, v / 128], 32 * t),
                ("gaudium_df_topk2", vec![], vec![vec![64, 32, t], vec![64, 32, t], vec![16, t], vec![16, t]], vec![32], t),
                ("gaudium_df_score", vec![], vec![vec![16, t], vec![16, t], vec![256, t], vec![256, v], vec![256, v], vec![t], vec![16, 16, t - 1]], vec![], t - 1),
                ("gaudium_df_walk", vec![], vec![vec![16, 16, t - 1], vec![16, t], vec![t - 1], vec![t - 1], vec![t - 1]], vec![], 1),
                ("gaudium_df_ids", vec![7], vec![vec![1, verify], vec![1], vec![t]], vec![7], 1),
                ("gaudium_df_next", vec![t - 1], vec![vec![1, verify], vec![1], vec![t - 1], vec![t - 1], vec![t - 1], vec![t]], vec![t - 1], 1),
            ];
            for (guid, params, dims, scalars, points) in nodes {
                let l = at(guid, &params, &dims).unwrap_or_else(|| panic!("no launch of {guid} at {h}, {heads} heads"));
                assert_eq!((l.scalars, l.points, l.ops.len()), (scalars, points, dims.len()), "{guid}");
                for i in 0..dims.len() {
                    // (the block's ids and the verified rows are free sizes of their nodes)
                    if guid == "gaudium_df_ids" || guid == "gaudium_df_next" && i == 0 {
                        continue;
                    }
                    let mut other = dims.clone();
                    *other[i].last_mut().unwrap() += 1;
                    assert_eq!(at(guid, &params, &other), None, "{guid} operand {i}");
                }
                assert_eq!(at(guid, &params, &dims[1..]), None, "{guid}");
                assert_eq!(at(guid, &[params.clone(), vec![1]].concat(), &dims), None, "{guid}");
            }
        }
    }

    #[test]
    fn other_builds_and_rings_too_short_for_their_window_have_none() {
        let post = |g: u32, heads: u32| at("gaudium_df_post", &[], &[vec![128, heads / g * 8, g], vec![128 * heads, 8]]);
        assert_eq!(post(8, 32).unwrap().object, POST);
        assert_eq!(post(2, 16).unwrap().object, POST_G2Q8);
        assert!(post(4, 32).is_none());
        let soft = |guid: &str, ring: u32| at(guid, &[8, 2048], &[vec![ring, 32, 8], vec![128, 32, 8], vec![1], vec![2], vec![ring, 32, 8], vec![128, 32, 8]]);
        assert_eq!(soft("gaudium_ds_softr", 2304).unwrap().object, SOFTMAX_RING);
        assert_eq!(soft("gaudium_df_softr", 2304).unwrap().object, SOFTMAX_BOTH_RING);
        assert!(soft("gaudium_df_softr", 2176).is_none() && soft("gaudium_df_softr", 128).is_none());
        // a side of the convolution past its coefficients
        assert!(at("gaudium_df_conv", &[512, 128], &[vec![2048, 8], vec![512, 8], vec![2048, 2], vec![2048, 8]]).is_none());
        assert!(at("gaudium_other", &[], &[]).is_none());
    }
}
