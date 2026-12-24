//! Contracts for the sizes of a checkpoint that `catalog.rs` lists nothing for: the listed text
//! of a kernel, or its build for the model's heads, with the operands, scalars and index space
//! its rule gives the node's own shapes. Each one is made once and kept, as the listed ones are.
use super::{paged::{QS_PIN, SOFT16_PIN, VN8P_PIN, VN8R_PIN, VN8_PIN}, *};
use g2cf_exec::{
    packets::PacketError,
    tpc::{IndexSpace, KernelSpec, Operand, Tensor, ValidateArgs},
};
use crate::engine::{direct_abi::Sig, qwen3::direct::Result};
use std::{collections::BTreeMap, sync::RwLock};

pub(in super::super) const ADD_NORMP_PIN: [u8; 48] = pin("a976bc2f96fcb6fedb03efb6c4efcd1b14974fc30bc57122f7a11926ef9a8819ca26525936d7663250fae7075bb83499");
pub(in super::super) const ATTN128_COMBINEX_PIN: [u8; 48] = pin("2afab3b07e5db186860e532ca7ade7f8dd9de6c325036ca82985468af2aed80378cab4f1265753517f85570e8722c2f5");
// the same fold two rows at a time (-DROW_PAIR)
const ATTN128_COMBINE_PAIR_PIN: [u8; 48] = pin("b6855ab02ae7b7d164b44b58cbb39f7baacc91bd7810725cc81c89f589308876fdd0c07bad31af9b74d1b4efcfebe089");
pub(in super::super) const ATTN128_PREP_PIN: [u8; 48] = pin("3ea8f0a72841f8def8bb02c3e44487383b841cd18a98ce4266e691c790701d8af255580bdc9b8a551003a8125619364a");
pub(in super::super) const ATTN128_POST_PIN: [u8; 48] = pin("7e9b97205c2da4a4ac897c4bc8d13e37b5a3642a4056ba42178869dd5002e338ffbe0355b5a8fcf35d607375324a5f2d");
/// Picks the recurrence of the prompt tiles of a model without the native one.
pub(crate) const BLOCK_GDN_ENV: &str = "GAUDIUM_DIRECT_BLOCK_GDN";

/// Whether prompt tiles run the recurrence four rows at a time, which rounds differently from the
/// single rows of a reply (`BLOCK_GDN_ENV=0`: one row at a time in every tile).
// TODO(rusty-bends-overhaul): one process binds one form of the recurrence in every prompt tile.
fn block_gdn() -> bool {
    static BLOCK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BLOCK.get_or_init(|| std::env::var(BLOCK_GDN_ENV).map_or(true, |v| v.trim() != "0"))
}

// the taps kernel built for residual streams of 4,096 channels
const DIRECT_DS_TAPS4096_PIN: [u8; 48] = pin("ab6bd2f5596f97636f15350069c7fd8613abf1c9621f9d2c131c717a556651ac177708b94d2d7ea23c36f1e319369d36");
// the same of eight streams of 2,048
const DIRECT_DS_TAPS8X2048_PIN: [u8; 48] = pin("0fe7b2ee32a31e62ab9f6e62dd366b43ad763362640cb741e7152a9ea514321dd6058b964a48780c5573ccff8422346b");
// two K/V heads of 256 channels with eight of queries each
const ATTN_PREP_G2Q8_PIN: [u8; 48] = pin("b0aee66178ded6d4ce0f48772a9747e5ecc51ee9afb01a4c52a562fa771d1259d706b27eceef6c7fa65e94a7723ee6ee");
const ATTN_POST_G2Q8_PIN: [u8; 48] = pin("cbcf6544252939a7aea78611f32393bce553ade229470fe43cd5d2fe8684c20b1c545def48342c0c05b5b3c8bc9271a1");
const ATTN_POST_FP8_G2Q8_PIN: [u8; 48] = pin("7c22b739c0d5bbe52d206467f2f8931bd85ccc4834862a6b083433cbe1c2ceb6a0486f0c1cf1b093d1cf1bdcc3829dbd");
// a recurrence of 16 key and 32 value heads
const GDN_PREP_K16R2_PIN: [u8; 48] = pin("07d477acb8b40fd1c7e128605ab4accf178b8d0455fc7e0edc413b3de7eb948cf1d65d917476def7255609bcb71de7e4");
const GDN_F32B_PIN: [u8; 48] = pin("765f2a44d9baedf2d1911f8e94b3a884dab3d837fee3685d46e03d7571da5c0f4bbdcedc279aa649473638fd6d29d601");
const GDN_POST_K16R2_PIN: [u8; 48] = pin("26b0264a886cc120ed191ba71e32cbc3b151791612c4e47081d2bf4f8a8b04fb4b5387f1a3dac4b7ca9951acfbc45d4f");
// the same for prompts, 32 rows at a time
const GDN_POST_PROMPT_K16R2_PIN: [u8; 48] = pin("8e38654172e869f1f639f4f4de9d4de33609f0f29eb4afd8b47df99dde15b43d3a65543c5170ff5f2d392d526c622b27");
const GDN_POST_FP8_K16R2_PIN: [u8; 48] = pin("6d0c25a68f5ada955c3d1ff055a5789f73d0b7498c123dc6ac2f18c8d8408753d91929689fd908f5a32965f340d8d9d2");
// the router of eight experts of 256 with a shared one behind a gate, and the shared expert's
// activation
const MOE_ROUTE_PIN: [u8; 48] = pin("607c92bfbc5205c66fad3b780253328825f5740cf94c3bda9a91f562d89f210c341ad40cc77c713bf011cd8fd726ec38");
const MOE_ACT_PIN: [u8; 48] = pin("d5196a5458272b725ea8f970d58120f7abc07db47bb7d0e500c936a6afe622b203be848b3c19fd301cc3d87975ee811f");

// a tile of several texts: every row's own position, and the rows it attends to (-DPACKED)
const ATTN128_PREP_PACK_PIN: [u8; 48] = pin("454fa89b00c4e86185115c6abef588dcfdcc34ee8fdaf1c653b603e11002ac1f5dc867391fda1148e67cb299f2ea4290");
const ATTN_SOFTMAX_PACK_PIN: [u8; 48] = pin("ad2fe9a979a43d86a616c3510700c095552719a022844d7ae71bf932052dfec123100c0de787023f92e57fc4915e9794");

/// Whether the kernels that fix a size at their build are built for `m`: attention heads of 128
/// channels, eight of keys and values with four of queries each, and the drafter's taps; or two
/// heads of 256 channels with eight of queries each, a recurrence of 16 key and 32 value heads, and
/// the router of 256 experts with a shared one.
// TODO(rusty-bends-overhaul): a model that passes has a contract for every node of its graphs.
pub(in super::super) fn built(m: &crate::model_spec::ModelSpec) -> bool {
    let heads = (m.hidden, m.head_dim, m.n_kv_heads, m.n_heads);
    if !m.is_moe() {
        return heads == (4096, 128, 8, 32) && m.n_full_attention_layers() == m.n_layers as usize;
    }
    heads == (2048, 256, 2, 16)
        && (m.gdn_k_heads, m.gdn_v_heads, m.gdn_k_dim, m.gdn_v_dim) == (16, 32, 128, 128)
        && (m.n_experts, m.experts_per_tok, m.moe_intermediate, m.shared_expert_intermediate) == (256, 8, 512, 512)
}

/// How a kernel runs on one node's shapes.
pub(in super::super) struct Shape {
    pub file: &'static str,
    pub text: [u8; 48],
    pub ops: &'static [Operand],
    pub scalars: Vec<u32>,
    pub space: IndexSpace,
}

/// `n` steps over the TPCs, as evenly as whole steps go.
fn line(n: u32) -> Option<IndexSpace> {
    (n > 0).then(|| space([n, 1, 1, 1, 1], [n.div_ceil(24), 1, 1, 1, 1]))
}

/// `rows` rows of `heads` heads: a box is a block of rows of every head, or of one row and as few
/// heads as the TPCs allow where there are fewer rows than TPCs.
fn grid(rows: u32, heads: u32) -> Option<IndexSpace> {
    if rows == 0 || heads == 0 {
        return None;
    }
    let bx = if rows >= 24 { [rows.div_ceil(24), heads] } else { [1, (1..=heads).find(|by| rows * heads.div_ceil(*by) <= 24)?] };
    Some(space([rows, heads, 1, 1, 1], [bx[0], bx[1], 1, 1, 1]))
}

/// [`grid`] for a kernel that takes its rows two at a time: a block of rows is whole pairs.
fn pairs(rows: u32, heads: u32) -> Option<IndexSpace> {
    if rows < 24 {
        return grid(rows, heads);
    }
    Some(space([rows, heads, 1, 1, 1], [rows.div_ceil(24).next_multiple_of(2), heads, 1, 1, 1]))
}

macro_rules! ops {
    ($($op:expr),+) => {{
        const OPS: &[Operand] = &[$($op),+];
        OPS
    }};
}

/// Whether a flat or channel extent is whole 128-lane BF16 vectors.
fn whole(n: u32) -> bool {
    n > 0 && n.is_multiple_of(128)
}

/// The rule of each kernel: the relations of its operands' shapes it was written for, and the
/// index space and scalars they give.
// TODO(rusty-bends-overhaul): the index space of a rule covers exactly the elements of its
// outputs, and the kernel reads no element outside its operands at these shapes and scalars.
fn rule(guid: &str, params: &[u32], dims: &[&[u32]]) -> Option<Shape> {
    const B: Operand = Input(Bf16);
    const F: Operand = Input(F32);
    const I: Operand = Input(I32);
    const OB: Operand = Output(Bf16);
    const OF: Operand = Output(F32);
    const OI: Operand = Output(I32);
    const O8: Operand = Output(Fp8_143);
    const ONE: u32 = 1f32.to_bits();
    let shape = |file, text, ops, scalars: &[u32], space: Option<IndexSpace>| {
        Some(Shape { file, text, ops, scalars: scalars.to_vec(), space: space? })
    };
    match (guid, params, dims) {
        ("add_fwd_bf16", [], [&[n], &[a], &[b]]) if whole(n) && [a, b] == [n; 2] => {
            shape("direct_df_add_gaudi2.o", DIRECT_DF_ADD_PIN, ops![B, B, OB], &[], line(n / 128))
        }
        ("mult_fwd_bf16", [], [&[n], &[a], &[b]]) if whole(n) && [a, b] == [n; 2] => {
            shape("direct_df_mul_gaudi2.o", DIRECT_DF_MUL_PIN, ops![B, B, OB], &[], line(n / 128))
        }
        ("silu_fwd_bf16", [], [&[n], &[a]]) if whole(n) && a == n => {
            shape("direct_silu_gaudi2.o", DIRECT_SILU_PIN, ops![B, OB], &[], line(n / 128))
        }
        ("scale", [], [&[n, t], &[w], &[a, b]]) if whole(n) && w == n && [a, b] == [n, t] => {
            shape("direct_chscale_gaudi2.o", DIRECT_CHSCALE_PIN, ops![B, B, OB], &[t], line(n / 128))
        }
        ("gather_fwd_bf16", [1], [&[h, v], &[t], &[a, b]]) if whole(h) && v > 0 && [a, b] == [h, t] => {
            shape("direct_df_embed_gaudi2.o", DIRECT_DF_EMBED_PIN, ops![B, I, OB], &[], line(t))
        }
        ("argmax_fwd_bf16", [0], [&[v, t], &[1, a]]) if whole(v) && a == t => {
            shape("ga_argmax_gaudi2.o", GA_ARGMAX_PIN, ops![B, OI], &[], line(t))
        }
        ("rms_norm_fwd_bf16", [1, eps, 0, 0, 0, 0, 0, 0, 0 | 256], [&[h, t], &[w], &[a, b]]) if whole(h) && w == h && [a, b] == [h, t] => {
            shape("ga_rmsnorm_gaudi2.o", GA_RMSNORM_PIN, ops![B, B, OB], &[*eps], line(t))
        }
        // the sum, and its norm by one plus the weight, or by the weight itself (a second parameter)
        ("gaudium_fused_add_norm", [t] | [t, 1], [&[h, a], x, &[w], y, z]) if whole(h) && a == *t && w == h && [x, y, z].iter().all(|d| **d == [h, *t]) => {
            let (file, text) = if params.len() == 1 { ("add_norm_gaudi2.o", ADD_NORM_PIN) } else { ("add_normp_gaudi2.o", ADD_NORMP_PIN) };
            shape(file, text, ops![B, B, B, OB, OB], &[*t], line(*t))
        }
        // the same sum and norm with the norm in FP8, and in BF16 too where a drafter reads it
        ("gaudium_fused_add_norm_fp8", [t], [&[h, a], x, &[w], &[1], y, z @ ..])
            if h > 0 && h <= 6144 && h.is_multiple_of(256) && a == *t && w == h && matches!(z.len(), 1 | 2)
                && [*x, *y].iter().chain(z).all(|d| **d == [h, *t]) =>
        {
            if z.len() == 1 {
                shape("add_norm_fp8_gaudi2.o", ADD_NORM_FP8_PIN, ops![B, B, B, F, OB, O8], &[*t], line(*t))
            } else {
                shape("add_norm_fp8y_gaudi2.o", ADD_NORM_FP8Y_PIN, ops![B, B, B, F, OB, OB, O8], &[*t], line(*t))
            }
        }
        // per-slot activation steering: y[r, c] = bf16(x[r, c] - dose[slot] * (x[r] . r) * r[c])
        ("gaudium_steer", [slots], [&[h, t], &[w], &[d0, s], &[oh, ot]])
            if whole(h)
                && *slots > 0
                && w == h
                && d0 == crate::engine::direct_steer::DOSE_ELEMS as u32
                && s == *slots
                && t.is_multiple_of(*slots)
                && [oh, ot] == [h, t] =>
        {
            let rows_per_slot = t / *slots;
            shape(
                crate::engine::direct_steer::STEER_KERNEL.file,
                crate::engine::direct_steer::STEER_KERNEL.pin,
                ops![B, F, F, OB],
                &[],
                crate::engine::direct_steer::steer_space(rows_per_slot, *slots).ok(),
            )
        }
        // the gated product of two raw projections, their scales and the FP8 cast (one value,
        // repeated over at least the vector the kernel reads): a point is 256 channels of a row
        ("direct_scaled_swiglu", [], [&[n, t], &[a, b], &[gs], &[us], &[s], &[c, d]])
            if n > 0 && n.is_multiple_of(256) && whole(s) && [a, gs, us, c] == [n; 4] && [b, d] == [t; 2] =>
        {
            let columns = n / 256;
            let bx = match t {
                0 => return None,
                // (a row on as many TPCs as there are for each)
                1..16 => [columns.div_ceil(24 / t), 1],
                _ => [columns.div_ceil(6), t.div_ceil(4)],
            };
            shape("direct_swiglu_gaudi2.o", DIRECT_SWI_PIN, ops![B, B, B, B, B, O8], &[], Some(space([columns, t, 1, 1, 1], [bx[0], bx[1], 1, 1, 1])))
        }
        // `n` pages of `keys` rows (one, or the four of a group of paged attention), or the one page
        // `origin` rows after the cursor's
        ("gaudium_attn_softmax_chunk", [t, n, 0, 0, 1, origin], [&[keys, rows, slots], &[1], out, stats])
            if whole(keys) && rows.is_multiple_of(*t) && slots.is_multiple_of(*n) && (*n == 1 || *origin == 0)
                && origin.is_multiple_of(4096) && **out == [keys, rows, slots] && **stats == [64, 2, rows, slots] =>
        {
            shape("attn_softmax_chunkx_gaudi2.o", ATTN_SOFTMAX_CHUNKX_PIN, ops![F, I, OB, OF], &[*t, *n, keys, 0, 0, *origin], grid(rows, slots))
        }
        // the same softmax of BF16 scores in the unit of the scaled queries, into FP8 probabilities
        ("gaudium_attn_softmax16", [t, n, 0, origin, 1], [&[keys, rows, slots], &[1], out, stats])
            if keys > 0 && keys <= 4096 && keys.is_multiple_of(512) && rows.is_multiple_of(*t) && slots.is_multiple_of(*n)
                && (*n == 1 || *origin == 0) && origin.is_multiple_of(4096) && **out == [keys, rows, slots] && **stats == [64, 2, rows, slots] =>
        {
            shape("attn_softmax16poly_gaudi2.o", SOFT16_PIN, ops![B, I, O8, OF], &[*t, *n, 0, *origin], pairs(rows, slots))
        }
        // the queries in that unit
        ("gaudium_attn_qs16", [], [&[width, rows, heads], out]) if whole(width) && **out == [width, rows, heads] => {
            shape("attn_qs16_gaudi2.o", QS_PIN, ops![B, OB], &[], grid(rows, heads))
        }
        // whole pages of values for FP8 products; and pages or 512-row steps of a layer's cache,
        // whose `heads` K/V heads of a page follow each other, into its FP8 copy
        ("gaudium_attn_vnat8", [], [&[width, 4096, slots], out]) if whole(width) && slots > 0 && **out == [width, 4096, slots] => {
            shape("attn_vnat8_gaudi2.o", VN8_PIN, ops![B, O8], &[ONE], Some(space([256, slots, 1, 1, 1], [11, slots, 1, 1, 1])))
        }
        ("gaudium_attn_vnat8p", [heads], [&[width, 4096, slots], &[2], out])
            if whole(width) && *heads > 0 && slots > 0 && slots.is_multiple_of(*heads) && **out == [width, 4096, slots] =>
        {
            shape("attn_vnat8p_gaudi2.o", VN8P_PIN, ops![B, I, O8], &[ONE, *heads], Some(space([256, *heads, 1, 1, 1], [11, *heads, 1, 1, 1])))
        }
        ("gaudium_attn_vnat8r", [heads, slot @ (0 | 1)], [&[width, 4096, slots], &[4], out])
            if whole(width) && *heads > 0 && heads.is_multiple_of(2) && slots > 0 && slots.is_multiple_of(*heads) && **out == [width, 4096, slots] =>
        {
            shape("attn_vnat8r_gaudi2.o", VN8R_PIN, ops![B, I, O8], &[ONE, *heads, *slot], Some(space([32, *heads, 1, 1, 1], [3, heads / 2, 1, 1, 1])))
        }
        // the fold of `n` pages, one row at a time or (a second parameter of 2) two
        ("gaudium_attn128_combine", [n, build @ (1 | 2)], [&[128, rows, slots], stats, &[128, r, heads]])
            if r == rows && heads.checked_mul(*n) == Some(slots) && **stats == [64, 2, rows, slots] =>
        {
            let (file, text) = if *build == 1 { ("attn128_combinex_gaudi2.o", ATTN128_COMBINEX_PIN) } else { ("attn128_combine_pair_gaudi2.o", ATTN128_COMBINE_PAIR_PIN) };
            shape(file, text, ops![F, F, OF], &[*n], grid(rows, heads))
        }
        // heads of 128 channels, eight of keys and values with four of queries each (the build)
        ("gaudium_attn128_prep", [0], [&[4096, t], &[1024, k], &[1024, v], &[128], &[128], &[128, c], &[128, s], &[1], &[128, rows, 8], &[128, 4096, slots], &[128, 4096, n]])
            if [k, v] == [t; 2] && c == s && c >= 4096 && rows == 4 * t && n == slots && slots > 0 && slots.is_multiple_of(8) =>
        {
            shape("attn128_prep_g8q4_gaudi2.o", ATTN128_PREP_PIN, ops![B, B, B, F, F, F, F, I, OB, OB, OB], &[t, 0, 1, 4096], line(40))
        }
        // the same with the position of every row, whose keys fill the first `t` rows of one page
        // and zeros the rest of its first `keys`
        ("gaudium_attn128_prep_pack", [keys], [&[4096, t], &[1024, k], &[1024, v], &[128], &[128], &[128, c], &[128, s], &[p], &[128, rows, 8], &[128, 4096, 8], &[128, 4096, 8]])
            if [k, v, p] == [t; 3] && c == s && c >= 4096 && rows == 4 * t && t <= *keys && whole(*keys) && *keys <= 4096 =>
        {
            shape("attn128_prepp_g8q4_gaudi2.o", ATTN128_PREP_PACK_PIN, ops![B, B, B, F, F, F, F, I, OB, OB, OB], &[t, 0, 1, *keys], line(40))
        }
        // the first `keys` rows of one page, of which row `r` reads those from its first bound up to its second
        ("gaudium_attn_softmax_pack", [t, 1, 0, 0, 1, 0], [&[keys, rows, slots], &[2, b], out, stats])
            if keys > 0 && keys <= 4096 && keys.is_multiple_of(256) && b == *t && rows.is_multiple_of(*t)
                && **out == [keys, rows, slots] && **stats == [64, 2, rows, slots] =>
        {
            shape("attn_softmax_pack_gaudi2.o", ATTN_SOFTMAX_PACK_PIN, ops![F, I, OB, OF], &[*t, 1, keys, 0, 0], grid(rows, slots))
        }
        ("gaudium_attn128_post", [], [&[128, rows, 8], &[4096, t], &[4096, a]]) if a == t && rows == 4 * t => {
            shape("attn128_post_g8q4_gaudi2.o", ATTN128_POST_PIN, ops![F, B, OB], &[t], line(32))
        }
        // two K/V heads of 256 channels with eight of queries each (the build)
        ("gaudium_attn_prep", [0], [&[8192, t], &[512, k], &[512, v], &[256], &[256], &[128, c], &[128, s], &[1], &[256, rows, 2], &[256, 4096, slots], &[256, 4096, n]])
            if [k, v] == [t; 2] && c == s && c >= 4096 && rows == 8 * t && n == slots && slots > 0 && slots.is_multiple_of(2) =>
        {
            shape("attn_prep_g2q8_gaudi2.o", ATTN_PREP_G2Q8_PIN, ops![B, B, B, F, F, F, F, I, OB, OB, OB], &[t, 0, 1, 4096], line(18))
        }
        ("gaudium_attn_post_f32", [], [&[256, rows, 2], &[8192, t], &[4096, a]]) if a == t && rows == 8 * t => {
            shape("attn_post_f32_g2q8_gaudi2.o", ATTN_POST_G2Q8_PIN, ops![F, B, OB], &[t], line(16))
        }
        ("gaudium_attn_post_f32_fp8", [], [&[256, rows, 2], &[8192, t], &[1], &[4096, a]]) if a == t && rows == 8 * t => {
            shape("attn_post_f32_fp8_g2q8_gaudi2.o", ATTN_POST_FP8_G2Q8_PIN, ops![F, B, F, O8], &[t], line(16))
        }
        ("gaudium_attn_combine", [n, build @ (1 | 2)], [&[256, rows, slots], stats, &[256, r, 2]])
            if r == rows && n.checked_mul(2) == Some(slots) && **stats == [64, 2, rows, slots] =>
        {
            let (file, text) = if *build == 1 { ("attn_combinex_gaudi2.o", ATTN_COMBINEX_PIN) } else { ("attn_combine_pair_gaudi2.o", ATTN_COMBINE_PAIR_PIN) };
            shape(file, text, ops![F, F, OF], &[*n], grid(rows, 2))
        }
        // the convolution of a recurrence of 16 key and 32 value heads: the last rows only (0), or
        // those after every row for a step that may be cut short (18)
        ("gaudium_gdn_prep", [flags @ (0 | 18)], [&[12288, t], &[8192, 4], &[8192, 3, ring], &[8192], &[slot], q, k, v, &[8192, 3], &[8192, 3, kept]])
            if t > 0 && matches!(slot, 1 | 2) && [q, k, v].iter().all(|d| **d == [128, 32, t])
                && (if *flags == 0 { [ring, kept] == [1; 2] } else { ring >= t && kept == t }) =>
        {
            // (a box is four neighbouring blocks of 128 channels: they share the loads of a head)
            shape("gdn_prepsd_k16r2_gaudi2.o", GDN_PREP_K16R2_PIN, ops![B, F, F, F, I, OF, OF, OF, OF, OF], &[t, *flags], Some(space([64, 1, 1, 1, 1], [4, 1, 1, 1, 1])))
        }
        // the recurrence itself: prompts take four rows at a pass over the state (a step is half a
        // head), single tokens one (a step is a head)
        ("gaudium_gdn_f32", [0], [&[64, 256, 32, 1], q, k, v, &[64, a], &[64, b], &[slot], o, &[64, 256, 32], &[64, 256, 32, 1]])
            if a > 0 && b == a && matches!(slot, 1 | 2) && [q, k, v, o].iter().all(|d| **d == [128, 32, a]) =>
        {
            const OPS: &[Operand] = &[F, F, F, F, F, F, I, OF, OF, OF];
            if a >= 32 && a.is_multiple_of(4) && block_gdn() {
                shape("gdn_f32b_gaudi2.o", GDN_F32B_PIN, OPS, &[a, 0], line(64))
            } else {
                shape("gdn_f32v_gaudi2.o", GDN_F32V_PIN, OPS, &[a, 0], line(32))
            }
        }
        // the recurrence of a step that may be cut short, after the kept rows of the last one
        ("gaudium_gdn_f32r", [0], [&[64, 256, 32], q, k, v, &[64, a], &[64, b], &[128, 32, 16], &[64, 8, 32, 16], &[64, 16], &[1], &[1], &[1], o, &[64, 256, 32], &[64, 8, 32, kept]])
            if matches!(a, 8 | 16) && [b, kept] == [a; 2] && [q, k, v, o].iter().all(|d| **d == [128, 32, a]) =>
        {
            shape("gdn_f32r_gaudi2.o", GDN_F32R_PIN, ops![F, F, F, F, F, F, F, F, F, I, I, I, OF, OF, OF], &[a, 0], line(32))
        }
        ("gaudium_gdn_post", [0], [&[128, 32, t], &[12288, a], &[128], &[4096, b]]) if [a, b] == [t; 2] && t > 0 && (t <= 32 || t.is_multiple_of(32)) => {
            let (file, text) = if t <= 32 { ("gdn_postd_k16r2_gaudi2.o", GDN_POST_K16R2_PIN) } else { ("gdn_postdp_k16r2_gaudi2.o", GDN_POST_PROMPT_K16R2_PIN) };
            shape(file, text, ops![F, B, F, OB], &[t, 0], line(32))
        }
        ("gaudium_gdn_post_fp8", [0], [&[128, 32, t], &[12288, a], &[128], &[1], &[4096, b]]) if [a, b] == [t; 2] && (1..=32).contains(&t) => {
            shape("gdn_postd_fp8_k16r2_gaudi2.o", GDN_POST_FP8_K16R2_PIN, ops![F, B, F, F, O8], &[t, 0], line(16))
        }
        // the eight best of 256 experts of every row with their weights, and the shared expert's
        ("gaudium_moe_route", [1], [&[256, t], &[1, a], &[8, b], &[8, c], &[256, d], &[192, 2, e], &[8, f]]) if [a, b, c, d, e, f] == [t; 6] => {
            shape("moe_routesg_gaudi2.o", MOE_ROUTE_PIN, ops![B, B, OI, OF, OB, OF, OB], &[8, 1], line(t))
        }
        ("gaudium_moe_act", [512, 256], [&[512, t], &[512, a], &[192, 2, b], &[512, c]]) if t > 0 && [a, b, c] == [t; 3] => {
            shape("moe_act_gaudi2.o", MOE_ACT_PIN, ops![B, B, F, OB], &[512, 256], Some(space([1, t, 1, 1, 1], [1, t.div_ceil(24), 1, 1, 1])))
        }
        ("gaudium_ds_base", [], [&[h, 16], &[w], &[16, 16], &[a, _], &[16, 16]]) if whole(h) && [w, a] == [h; 2] => {
            shape("ds_base_gaudi2.o", DS_BASE_PIN, ops![B, F, I, B, OF], &[h], line(15))
        }
        ("gaudium_ds_codes", [], [&[c, 16], &[a, _], &[16], &[b, 16]]) if whole(c) && [a, b] == [c; 2] => {
            shape("ds_codes_gaudi2.o", DS_CODES_PIN, ops![B, B, I, OB], &[c, (c as f32).sqrt().to_bits()], line(16))
        }
        ("gaudium_ds_read", [], [&[h, 16], &[a, 16], &[64, 16]]) if whole(h) && a == h => {
            shape("ds_read_gaudi2.o", DS_READ_PIN, ops![B, OB, OF], &[h], line(16))
        }
        ("gaudium_ds_finish", [], [&[h, 16], &[a, 16], &[64, 16], &[w], &[b, 16], &[c, 16]]) if whole(h) && [a, w, b, c] == [h; 4] => {
            shape("ds_finish_gaudi2.o", DS_FINISH_PIN, ops![B, B, F, F, OB, OB], &[h], line(16))
        }
        ("gaudium_ds_score", [], [&[16, 16], &[16, 16], &[p, 16], &[64, 16], &[r], &[q, a], &[g, b], &[16], &[16, 16, 15]])
            if whole(r) && r <= 512 && p == 3 * r && q == 2 * r && g == r && a == b =>
        {
            shape("ds_score_gaudi2.o", DS_SCORE_PIN, ops![I, F, B, F, F, B, B, I, OF], &[r], line(240))
        }
        ("concat", [0], [&[h, t], b, c, d, e, &[y, a]]) if a == t && y == 5 * h && [b, c, d, e].iter().all(|x| **x == [h, t]) => {
            // (the width of a stream is built into the kernel)
            let (file, text) = match h {
                4096 => ("direct_ds_taps4096_gaudi2.o", DIRECT_DS_TAPS4096_PIN),
                5120 => ("direct_ds_taps_gaudi2.o", DIRECT_DS_TAPS_PIN),
                _ => return None,
            };
            shape(file, text, ops![B, B, B, B, B, OB], &[], line(h / 128))
        }
        ("concat", [0], [&[2048, t], b, c, d, e, f, g, h, &[16384, a]]) if a == t && [b, c, d, e, f, g, h].iter().all(|x| **x == [2048, t]) => {
            shape("direct_ds_taps8x2048_gaudi2.o", DIRECT_DS_TAPS8X2048_PIN, ops![B, B, B, B, B, B, B, B, OB], &[], line(16))
        }
        // the coefficients of a drafter's convolutions
        ("cast_bf16_to_f32", [0], [&[n], &[a]]) if whole(n) && a == n => {
            let (file, text) = direct_dflash2::CAST;
            shape(file, text, ops![B, OF], &[], line(n / 128))
        }
        // a block drafter's own kernels
        _ => {
            let l = direct_dflash2::launch(guid, params, dims)?;
            Some(Shape { file: l.object.0, text: l.object.1, ops: l.ops, scalars: l.scalars, space: line(l.points)? })
        }
    }
}
type Key = (String, Vec<u32>, Vec<Vec<u32>>);
struct Made {
    by_shape: BTreeMap<Key, &'static Entry>,
    /// The contracts of each kernel text. A text's place here picks its check of [`CHECKS`].
    by_text: Vec<([u8; 48], Vec<&'static Sig>)>,
}
/// (Every launch is checked against it, by planners that run side by side.)
static MADE: RwLock<Made> = RwLock::new(Made { by_shape: BTreeMap::new(), by_text: Vec::new() });

/// The contract the rule of `guid` gives a node of these parameters and operands, if it has one.
// TODO(rusty-bends-overhaul): one node shape has one contract, whose operands are the node's.
pub(in super::super) fn made(guid: &str, params: &[u32], args: &[(Operand, &[u32])]) -> Result<Option<Program>> {
    let dims: Vec<&[u32]> = args.iter().map(|a| a.1).collect();
    let Some(shape) = rule(guid, params, &dims).or_else(|| super::super::sampler::rule(guid, params, &dims)) else {
        return Ok(None);
    };
    if !shape.ops.iter().copied().eq(args.iter().map(|a| a.0)) {
        return Ok(None);
    }
    let key = (guid.to_owned(), params.to_vec(), dims.iter().map(|d| d.to_vec()).collect::<Vec<_>>());
    keep(key, shape).map(Some)
}

/// The contract kept under `key`, made of `shape` the first time.
fn keep(key: Key, shape: Shape) -> Result<Program> {
    if let Some(e) = MADE.read().unwrap_or_else(|e| e.into_inner()).by_shape.get(&key) {
        return Ok(e.program);
    }
    let mut table = MADE.write().unwrap_or_else(|e| e.into_inner());
    // (another planner may have made it since)
    if let Some(e) = table.by_shape.get(&key) {
        return Ok(e.program);
    }
    let known = table.by_text.iter().position(|t| t.0 == shape.text);
    let slot = known.unwrap_or(table.by_text.len());
    let validate = *CHECKS.as_flattened().get(slot).ok_or("too many kernel texts with contracts of their own")?;
    let fixed: Vec<&'static [u32]> = key.2.iter().map(|d| &*Box::leak(d.clone().into_boxed_slice())).collect();
    let scalars: &'static [u32] = Box::leak(shape.scalars.into_boxed_slice());
    let sig: &'static Sig = Box::leak(Box::new(Sig { ops: shape.ops, dims: Box::leak(fixed.into_boxed_slice()), space: shape.space, scalars }));
    let entry: &'static Entry = Box::leak(Box::new(Entry {
        guid: Box::leak(key.0.clone().into_boxed_str()),
        params: Box::leak(key.1.clone().into_boxed_slice()),
        program: Program {
            file: shape.file,
            spec: KernelSpec { text_sha384: shape.text, operands: sig.ops, scalar_words: scalars.len(), validate },
            sig,
        },
    }));
    if known.is_none() {
        table.by_text.push((shape.text, vec![]));
    }
    table.by_text[slot].1.push(sig);
    table.by_shape.insert(key, entry);
    Ok(entry.program)
}

/// The operands, scalars and index space of a launch are those of a contract of the kernel text at
/// `A * 16 + B` of the table: the SDK hands a check no kernel, so each text has a check of its own.
// TODO(rusty-bends-overhaul): a launch passes only by a contract made for its own kernel text.
fn check<const A: usize, const B: usize>(x: &[Tensor], p: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let table = MADE.read().unwrap_or_else(|e| e.into_inner());
    let own = table.by_text.get(A * 16 + B).map_or(&[][..], |t| &t.1);
    let mut found = own.iter().filter(|s| s.scalars == p && s.space == *g);
    found.any(|s| s.validate(x, p, g).is_ok()).then_some(()).ok_or(PacketError::Job)
}

const fn checks<const A: usize>() -> [ValidateArgs; 16] {
    [
        check::<A, 0>, check::<A, 1>, check::<A, 2>, check::<A, 3>, check::<A, 4>, check::<A, 5>, check::<A, 6>, check::<A, 7>,
        check::<A, 8>, check::<A, 9>, check::<A, 10>, check::<A, 11>, check::<A, 12>, check::<A, 13>, check::<A, 14>, check::<A, 15>,
    ]
}
/// The check of each place of [`Made::by_text`].
static CHECKS: [[ValidateArgs; 16]; 8] = [checks::<0>(), checks::<1>(), checks::<2>(), checks::<3>(), checks::<4>(), checks::<5>(), checks::<6>(), checks::<7>()];

#[cfg(test)]
mod tests {
    use super::*;
    /// Every listed contract of the 27B a rule covers is what the rule makes of its shapes: the
    /// same text, operands, scalars and steps, each step in one of at most 24 boxes.
    #[test]
    fn the_rules_give_the_listed_contracts_at_the_listed_shapes() {
        let mut seen = std::collections::BTreeSet::new();
        for e in entries().chain(super::super::super::sampler::entries()) {
            let sig = e.program.sig;
            if !sig.dims.iter().all(|d| crate::engine::direct_abi::fixed(d)) {
                continue;
            }
            let Some(made) = rule(e.guid, e.params, sig.dims).or_else(|| super::super::super::sampler::rule(e.guid, e.params, sig.dims)) else {
                continue;
            };
            let what = format!("{} {:?} {:?}", e.guid, e.params, sig.dims);
            assert_eq!((made.file, made.text, made.ops, &*made.scalars), (e.program.file, e.program.spec.text_sha384, sig.ops, sig.scalars), "{what}");
            assert_eq!((made.space.base, made.space.grid, made.space.first_tpc), (sig.space.base, sig.space.grid, sig.space.first_tpc), "{what}");
            let boxes: u32 = (0..5).map(|i| made.space.grid[i].div_ceil(made.space.box_size[i])).product();
            assert!((1..=24).contains(&boxes), "{what}: {:?}", made.space);
            seen.insert(e.guid);
        }
        let want = "add_fwd_bf16 argmax_fwd_bf16 concat direct_scaled_swiglu gather_fwd_bf16 gaudium_attn_qs16 gaudium_attn_softmax16 gaudium_attn_softmax_chunk gaudium_attn_vnat8 gaudium_df_attn_prep gaudium_df_ctx gaudium_df_ids gaudium_df_next gaudium_df_post gaudium_df_topk1 gaudium_df_topk2 gaudium_df_walk \
            gaudium_ds_base gaudium_ds_codes gaudium_ds_finish gaudium_ds_read gaudium_ds_score gaudium_ds_softmax gaudium_ds_softr gaudium_fused_add_norm \
            gaudium_fused_add_norm_fp8 gaudium_samp_bmax gaudium_samp_final gaudium_samp_gumbel gaudium_samp_init gaudium_samp_part gaudium_samp_red \
            mult_fwd_bf16 rms_norm_fwd_bf16 scale silu_fwd_bf16";
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), want.split_whitespace().collect::<Vec<_>>());
    }

    /// The kernels of the 35B's own sizes run at every width of a step, each over its whole
    /// operand in at most 24 boxes, by the build that is written for the width.
    #[test]
    fn a_mixture_has_its_own_contracts_at_every_width() {
        for t in [1, 8, 16, 64, 128, 256, 512] {
            let (qkv, state, rows) = ([128, 32, t], [64, 256, 32, 1], 8 * t);
            let ring = [8192, 3, if matches!(t, 8 | 16) { 16 } else { 1 }];
            let (flags, kept) = if matches!(t, 8 | 16) { (18, t) } else { (0, 1) };
            let mut runs = vec![
                ("gaudium_attn_prep", vec![0], vec![vec![8192, t], vec![512, t], vec![512, t], vec![256], vec![256], vec![128, 262_144], vec![128, 262_144], vec![1], vec![256, rows, 2], vec![256, 4096, 128], vec![256, 4096, 128]], "attn_prep_g2q8_gaudi2.o", 18),
                ("gaudium_attn_combine", vec![4, 1], vec![vec![256, rows, 8], vec![64, 2, rows, 8], vec![256, rows, 2]], "attn_combinex_gaudi2.o", rows * 2),
                ("gaudium_attn_post_f32", vec![], vec![vec![256, rows, 2], vec![8192, t], vec![4096, t]], "attn_post_f32_g2q8_gaudi2.o", 16),
                ("gaudium_gdn_prep", vec![flags], vec![vec![12288, t], vec![8192, 4], ring.to_vec(), vec![8192], vec![1], qkv.to_vec(), qkv.to_vec(), qkv.to_vec(), vec![8192, 3], vec![8192, 3, kept]], "gdn_prepsd_k16r2_gaudi2.o", 64),
                ("gaudium_gdn_post", vec![0], vec![qkv.to_vec(), vec![12288, t], vec![128], vec![4096, t]], if t <= 16 { "gdn_postd_k16r2_gaudi2.o" } else { "gdn_postdp_k16r2_gaudi2.o" }, 32),
                ("gaudium_moe_route", vec![1], vec![vec![256, t], vec![1, t], vec![8, t], vec![8, t], vec![256, t], vec![192, 2, t], vec![8, t]], "moe_routesg_gaudi2.o", t),
                ("gaudium_moe_act", vec![512, 256], vec![vec![512, t], vec![512, t], vec![192, 2, t], vec![512, t]], "moe_act_gaudi2.o", t),
            ];
            if !matches!(t, 8 | 16) {
                let (file, steps) = if t == 1 { ("gdn_f32v_gaudi2.o", 32) } else { ("gdn_f32b_gaudi2.o", 64) };
                runs.push(("gaudium_gdn_f32", vec![0], vec![state.to_vec(), qkv.to_vec(), qkv.to_vec(), qkv.to_vec(), vec![64, t], vec![64, t], vec![if t == 1 { 1 } else { 2 }], qkv.to_vec(), vec![64, 256, 32], state.to_vec()], file, steps));
            }
            for (guid, params, mut dims, file, steps) in runs {
                let views = |d: &[Vec<u32>]| rule(guid, &params, &d.iter().map(|d| &d[..]).collect::<Vec<_>>());
                let made = views(&dims).unwrap_or_else(|| panic!("no contract of {guid} at {t}"));
                assert_eq!((made.file, made.space.grid.iter().product::<u32>()), (file, steps), "{guid} at {t}");
                let boxes: u32 = (0..5).map(|i| made.space.grid[i].div_ceil(made.space.box_size[i])).product();
                assert!((1..=24).contains(&boxes) && made.ops.len() == dims.len(), "{guid} at {t}: {boxes} boxes");
                // a result of another width is another node
                *dims.last_mut().unwrap().last_mut().unwrap() += 1;
                assert!(views(&dims).is_none(), "{guid} at {t}");
            }
        }
    }

    /// The halved attention of heads of 128 channels: every launch covers its rows in one box per
    /// TPC at most, and the softmax takes them in whole pairs.
    #[test]
    fn the_halved_attention_of_narrow_heads_has_contracts() {
        let space = |guid: &str, params: &[u32], dims: &[&[u32]]| {
            let s = rule(guid, params, dims).unwrap_or_else(|| panic!("{guid} {params:?} {dims:?}")).space;
            let boxes: u32 = (0..5).map(|i| s.grid[i].div_ceil(s.box_size[i])).product();
            assert!((1..=24).contains(&boxes), "{guid} {dims:?}: {boxes} boxes");
            s
        };
        for t in [64, 128, 256, 512] {
            space("gaudium_attn_qs16", &[], &[&[128, 4 * t, 8], &[128, 4 * t, 8]]);
            for (rows, slots) in [(4 * t, 8), (4 * t, 1), (2 * t, 1)] {
                let score = [4096, rows, slots];
                let s = space("gaudium_attn_softmax16", &[t, 1, 0, 8192, 1], &[&score, &[1], &score, &[64, 2, rows, slots]]);
                assert!(s.box_size[0].is_multiple_of(2) && s.grid[0] == rows && s.box_size[1] == slots);
            }
        }
        let cache = [128, 4096, 64];
        let s = space("gaudium_attn_vnat8r", &[8, 1], &[&cache, &[4], &cache]);
        assert_eq!((s.grid[0], s.grid[1]), (32, 8));
        space("gaudium_attn_vnat8p", &[8], &[&cache, &[2], &cache]);
        space("gaudium_attn_vnat8", &[], &[&cache, &cache]);
        // (pages of another number of heads, or a slot past the two ranges)
        assert!(rule("gaudium_attn_vnat8r", &[6, 0], &[&cache, &[4], &cache]).is_none());
        assert!(rule("gaudium_attn_vnat8r", &[8, 2], &[&cache, &[4], &cache]).is_none());
    }

    /// A launch is checked against the contracts of its own kernel text, whatever other kernels have
    /// registered: here one of the same operands and index space that takes a scalar.
    #[test]
    fn a_look_alike_of_another_kernel_opens_nothing() -> Result<()> {
        use g2cf_exec::arena::Arena;
        let dims: [&[u32]; 3] = [&[8192]; 3];
        let of = |guid: &str| (guid.to_owned(), vec![], dims.iter().map(|d| d.to_vec()).collect::<Vec<_>>());
        let own = rule("add_fwd_bf16", &[], &dims).ok_or("no rule")?;
        let foreign = keep(of("test_look_alike"), Shape { file: "none.o", text: [7; 48], ops: own.ops, scalars: vec![1], space: own.space })?;
        let args: Vec<_> = own.ops.iter().copied().zip(dims).collect();
        let own = made("add_fwd_bf16", &[], &args)?.ok_or("no contract")?;
        let mut ar = Arena::hbm(0x1001_6000_8000_0000, 1 << 20)?;
        let views = [0; 3].map(|_| ar.persistent(16_384, 128).unwrap());
        let x = own.args(&views)?;
        let holds = |p: Program, scalars: &[u32]| (p.spec.validate)(&x, scalars, &own.sig.space).is_ok();
        assert_eq!([holds(own, &[]), holds(own, &[1])], [true, false]);
        assert_eq!([holds(foreign, &[]), holds(foreign, &[1])], [false, true]);
        Ok(())
    }

    /// A contract is made once, holds for its own launch only, and never for shapes that disagree.
    #[test]
    fn a_made_contract_is_the_nodes_own() -> Result<()> {
        use g2cf_exec::arena::Arena;
        let io = |n: u32, out: u32| [(Input(Bf16), vec![n]), (Input(Bf16), vec![n]), (Output(Bf16), vec![out])];
        let make = |a: &[(Operand, Vec<u32>)]| made("add_fwd_bf16", &[], &a.iter().map(|(o, d)| (*o, &d[..])).collect::<Vec<_>>());
        let p = make(&io(4096, 4096))?.ok_or("no contract")?;
        assert!(std::ptr::eq(p.sig, make(&io(4096, 4096))?.ok_or("no contract")?.sig));
        assert_eq!((p.sig.space.grid[0], p.sig.space.box_size[0]), (32, 2));
        assert!(make(&io(4096, 8192))?.is_none() && make(&io(4000, 4000))?.is_none());
        let mut swapped = io(4096, 4096);
        swapped.reverse();
        assert!(make(&swapped)?.is_none());
        let mut ar = Arena::hbm(0x1001_6000_8000_0000, 1 << 20)?;
        let views = [0; 3].map(|_| ar.persistent(8192, 128).unwrap());
        let args = p.args(&views)?;
        assert!((p.spec.validate)(&args, &[], &p.sig.space).is_ok());
        assert!((p.spec.validate)(&args, &[1], &p.sig.space).is_err());
        assert!((p.spec.validate)(&args[..2], &[], &p.sig.space).is_err());
        assert!((p.spec.validate)(&args, &[], &line(33).unwrap()).is_err());
        Ok(())
    }
}
