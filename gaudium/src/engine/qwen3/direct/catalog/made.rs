//! Contracts for the sizes of a checkpoint that `catalog.rs` lists nothing for: the listed text
//! of a kernel, or its build for the model's heads, with the operands, scalars and index space
//! its rule gives the node's own shapes. Each one is made once and kept, as the listed ones are.
use crate::engine::direct_abi::leak_slice;
use super::{paged::SOFT16_PIN, *};
use g2cf_exec::{
    packets::PacketError,
    tpc::{IndexSpace, KernelSpec, Operand, Tensor, ValidateArgs},
};
use crate::engine::{direct_abi::{Sig, HALVES, ONE}, direct_gdn::graph::{GDN_ONE, GDN_ONE_FP8, GDN_ONE_SCALED, GDN_ONE_SIDES, GDN_ONE_SIDES_FP8, GDN_ONE_SIDES_FP8_SCALED, GDN_ONE_SILU, GDN_ONE_SILU_SIDES}, qwen3::direct::Result};
use std::{collections::BTreeMap, sync::RwLock};

const ADD_NORM_FP8C_PIN: [u8; 48] = pin("5c4cb0a43b1d69ed62d35f6e0c9fb8b77a3fbc9e7a025525f0cbe7d98a94929c04091c44ba40c047a3d01906cb5cb666");
const DS_BASE8_PIN: [u8; 48] = pin("1531f739843bcf371bc8b6afa608887cd4ef2188fda2f59d557d7ad28ce4b7b49f2bfd8db42208e1c3e15223c46eee19");
const GDN_PREPGSC_PIN: [u8; 48] = pin("8af3a6b86a1965a6839aa90a6ca441d2bc24421b3dc1083b65ba5d3a68bd3a6fb4b994b7687a3187adcf6dbf3d6b0710");
const GDN_POSTD_FP8C_PIN: [u8; 48] = pin("e1d8587e86adb32fd599b3421e98d4eff9c56265b6ade952ec935d8718783c352aa28146aeebbfa18cba85cecc9ae508");
const ADD_NORM_FP8YC_PIN: [u8; 48] = pin("0b1c916534593ea14c85555ef29239d63fa0fa37edfd4d5d2af8832d3a590bd4807106eac41474509cbbf4b1618c9dc1");
pub(in super::super) const ADD_NORMP_PIN: [u8; 48] = pin("ef84f394be111a64ade61bc66f9936dacf6e7897037290e63e546a3d35e8b7c760c8c85ae79f32c4ab1378ff6b7a9e6d");
pub(in super::super) const ATTN128_COMBINEX_PIN: [u8; 48] = pin("2afab3b07e5db186860e532ca7ade7f8dd9de6c325036ca82985468af2aed80378cab4f1265753517f85570e8722c2f5");
// the same fold two rows at a time (-DROW_PAIR)
const ATTN128_COMBINE_PAIR_PIN: [u8; 48] = pin("b6855ab02ae7b7d164b44b58cbb39f7baacc91bd7810725cc81c89f589308876fdd0c07bad31af9b74d1b4efcfebe089");
pub(in super::super) const ATTN128_PREP_PIN: [u8; 48] = pin("3ea8f0a72841f8def8bb02c3e44487383b841cd18a98ce4266e691c790701d8af255580bdc9b8a551003a8125619364a");
pub(in super::super) const ATTN128_POST_PIN: [u8; 48] = pin("16c5810f3372f8d5337a267c87d367feb1e4e0f4254d701b1b277a87ef5995111179d504d480d8a6b93df66a10b581c3");
// the taps kernel built for residual streams of 4,096 channels
const DIRECT_DS_TAPS4096_PIN: [u8; 48] = pin("ab6bd2f5596f97636f15350069c7fd8613abf1c9621f9d2c131c717a556651ac177708b94d2d7ea23c36f1e319369d36");
// the same of eight streams of 2,048
const DIRECT_DS_TAPS8X2048_PIN: [u8; 48] = pin("0fe7b2ee32a31e62ab9f6e62dd366b43ad763362640cb741e7152a9ea514321dd6058b964a48780c5573ccff8422346b");
// two K/V heads of 256 channels with eight of queries each
pub(in super::super) const ATTN_PREP_G2Q8_PIN: [u8; 48] = pin("b0aee66178ded6d4ce0f48772a9747e5ecc51ee9afb01a4c52a562fa771d1259d706b27eceef6c7fa65e94a7723ee6ee");
pub(in super::super) const ATTN_POST_G2Q8_PIN: [u8; 48] = pin("cbcf6544252939a7aea78611f32393bce553ade229470fe43cd5d2fe8684c20b1c545def48342c0c05b5b3c8bc9271a1");
const ATTN_POST_FP8_G2Q8_PIN: [u8; 48] = pin("7c22b739c0d5bbe52d206467f2f8931bd85ccc4834862a6b083433cbe1c2ceb6a0486f0c1cf1b093d1cf1bdcc3829dbd");
/// The recurrence of a step on the state per chunk (`kernels/tpc/gdn_grid.h`), for 16 key heads with
/// two and with three value heads each: the conv prep of a step of up to 64 rows, the convolution of a
/// wider tile, the recurrence of up to 16 rows and of up to 64, and the norm of q and k behind that
/// convolution, for the matrix engines (`direct_gdn`).
// kernel mode: direct_prompt_prepa_gaudi2.c: no_out = flags & 16
// kernel mode: direct_prompt_prepa_gaudi2.c: has_bias = flags & 1
// kernel mode: gdn_prep_dec_gaudi2.c: no_out = flags & 16
// kernel mode: gdn_prep_dec_gaudi2.c: has_bias = flags & 1
const GDN_BUILDS: [[(&str, [u8; 48]); 5]; 2] = [
    [
        ("gdn_prepg_k16r2_gaudi2.o", pin("a8cfdcaafcb5eeaa7152eb3389a6419b36934aec77b0f5e001ac3496c3453b2b8145777b4ed482e1ceebcdbb469bbcf5")),
        ("direct_prompt_prepa_gaudi2.o", pin("22b642824d491a7a08c03ee5b0dd2899e589ea829d831108db7a6ea06fdbb9c29e95d4168fa02b618bf671f8befac2f9")),
        ("gdn_grid_k16r2_gaudi2.o", pin("a13fa9aac542d18a5e6e0989cf6054104176b252a00fe7661927fd097e35124c43d81d4e2ca2d4dd8c8f6a45612a9aa3")),
        ("gdn_grid_tile_k16r2_gaudi2.o", pin("2e6c9f0b9c7965338b6f7796eaa5a49a7e76151c9d72c564e8e7d839ded2452f55f87c06451225759cbd94c0098907ca")),
        ("gdn_unitj_k16r2_gaudi2.o", pin("73b4b481724978f2f38f538c634cbac55bf76ade3ea10142d4b1efb48fd2d435c0b9cdd98bd93808ee259a6c440e5874")),
    ],
    [
        ("gdn_prepg_gaudi2.o", pin("4ac1fff6421a5b11056512d072f37fe963a45ed2ec61ee0bdbd2ddde97be1d841c586961774773a9fb6608367269975a")),
        ("direct_prompt_prepa_gaudi2.o", pin("22b642824d491a7a08c03ee5b0dd2899e589ea829d831108db7a6ea06fdbb9c29e95d4168fa02b618bf671f8befac2f9")),
        ("gdn_grid_gaudi2.o", pin("34f627163d59ef424712bf5b3183e7ea01a935ec78a776c2df758c8160f7a8d5a3788ee6bb86940398a531e5e8d6ae2a")),
        ("gdn_grid_tile_gaudi2.o", pin("db7132192b71a06cc5cad6e0f4697225446889755f4c499f5e8ce16709f56438ac00061ab78e8434fff74d7b25733ed7")),
        ("gdn_unitj_gaudi2.o", pin("1eb96783c888ef815cf9cbc7194d43e264b3f2d487e3a7481d295073332916d77b92c0d18079166ac0cd5feaf16be5ed")),
    ],
];

/// The conv prep of a whole step with both sides of its kept rows in one operand (`-DGDN_SIDES`), for
/// two and for three value heads.
const GDN_SIDES: [(&str, [u8; 48]); 2] = [
    ("gdn_prepgs_k16r2_gaudi2.o", pin("02b2635976f0b9f045dfd3321101dadd4a2a41495f03718c4b526f6a54969559c92752942a34f94595f0bf031cd81399")),
    ("gdn_prepgs_gaudi2.o", pin("a4460b58dcadce76b619a9b7c06ed6ccd57781a26fea2dbbad6712c38124f3bf807435e575609ed6c4bb5cd464b680ba")),
];

/// The builds for `values` value heads.
fn gdn_builds(values: u32) -> Option<&'static [(&'static str, [u8; 48]); 5]> {
    match values {
        32 => Some(&GDN_BUILDS[0]),
        48 => Some(&GDN_BUILDS[1]),
        _ => None,
    }
}

// a recurrence of 16 key and 32 value heads
const GDN_POST_K16R2_PIN: [u8; 48] = pin("26b0264a886cc120ed191ba71e32cbc3b151791612c4e47081d2bf4f8a8b04fb4b5387f1a3dac4b7ca9951acfbc45d4f");
// the same for prompts, two heads a step
const GDN_POST_PROMPT_K16R2_PIN: [u8; 48] = pin("acca12a348cb61c68848380597921faf400bea7ac502bdf5fa96c2990a37c63d79c72c84e13710822b61230ef31cda39");
// the same for 48 value heads
const GDN_POST_PROMPT_PIN: [u8; 48] = pin("f8b68ae6a516c523a3962143d00ca9eff8776abc7ec2753f116e4cf1cae8410e887944e04f7d6ca4e92b048797b3e122");
const GDN_POST_FP8_K16R2_PIN: [u8; 48] = pin("6d0c25a68f5ada955c3d1ff055a5789f73d0b7498c123dc6ac2f18c8d8408753d91929689fd908f5a32965f340d8d9d2");
// the router of eight experts of 256 with a shared one behind a gate, and the shared expert's
// activation
const MOE_ROUTE_PIN: [u8; 48] = pin("ed6e7b9fea82745a6b42d389a9ee83af4ac7eeb0d4428aa814d728fd5dcc13e34fc99aeae6ed2657cab566e204bfe742");
const MOE_ACT_PIN: [u8; 48] = pin("d5196a5458272b725ea8f970d58120f7abc07db47bb7d0e500c936a6afe622b203be848b3c19fd301cc3d87975ee811f");

// a tile of several texts: every row's own position, and the rows it attends to (-DPACKED)
const ATTN128_PREP_PACK_PIN: [u8; 48] = pin("454fa89b00c4e86185115c6abef588dcfdcc34ee8fdaf1c653b603e11002ac1f5dc867391fda1148e67cb299f2ea4290");
const ATTN_SOFTMAX_PACK_PIN: [u8; 48] = pin("c16c0393cc2c603b186becf6f55a41f6c941ad2c72337c189861a79eda7fa21cad49e7da03ce6b6b45246907428468e2");

// The front end of attention over K/V rows that hold every head, by the channels of a head and the
// numbers of the cache: BF16, BF16 keys with FP8 values, or FP8.
const ATTN_ROWS: [[(&str, [u8; 48]); 3]; 2] = [
    [
        ("attn_rows_gaudi2.o", pin("0f341c015ec14481571ee9b09c314c901997262ca7be8720bf94cb5807e546db9e4487c01324899500db609b1d6dd128")),
        ("attn_rowsv8_gaudi2.o", pin("899637d0dc9a2199f8cfacd01f00fa9323ceae0015ea15d0c0d9b4cfd48c308995b66e4c009cb80ffa0f787f4d4d0aa7")),
        ("attn_rowskv8_gaudi2.o", pin("11b28cf73430be2f2c880e96fa06c962bef4d2d57fbe1c1f4d1cb9683abf335a4382b36c067aa18440e4ef2e5e993250")),
    ],
    [
        ("attn128_rows_gaudi2.o", pin("b5883403e9cf460e7f04ebbf187fc7dbfacc8bab3b7d021d4169bfe499cecb71e7901163e2aef069df22464103c1f3e4")),
        ("attn128_rowsv8_gaudi2.o", pin("19b5ab69ed5d73256e537a0beecb23a98363352f9fca706827a207ea9fc449fa7988c33917ef2348e0d851a021ead38e")),
        ("attn128_rowskv8_gaudi2.o", pin("99cd67ea3a1f9b50bf0860319fcff3146da6b45518030e816fbd4023701e22f0ea5a19a378ef23d8d6ecb77b0ae6d74f")),
    ],
];
// the fold of products that several K/V heads share, for heads of 256 and of 128 channels
const ATTN_COMBINEJ: [(&str, [u8; 48]); 2] = [
    ("attn_combinej_gaudi2.o", pin("d3bfe125406e44c23a2fa7a3fbe8f62ce8e246cf10bbbceb34c5db99c44671cb93be9f20d3a06d59a4534b509966fb45")),
    ("attn128_combinej_gaudi2.o", pin("003c7b9d5360103f13b42a92deff525cf4280292c155bf8a61276d09d81c32de798c675444e17454c4ca2f21deb2de42")),
];

// one query row a token for the context radar, in BF16 or FP8
const ATTN_WATCH: [(&str, [u8; 48]); 2] = [
    ("attn_watch_gaudi2.o", pin("9b8d17dd9ce5dfae95c1604dd95571c555714239b1155401e8b110305049c27f25524bc75eb7b9998de1239eb07e7fa5")),
    ("attn_watch8_gaudi2.o", pin("2c84573812b1f1ee2e53c1d60efdb266d1f81151c908717a115f0f9eb36c3e933ef1742ae3fe9732fa1ee9a498a69e04")),
];

/// Whether the kernels that fix a size at their build are built for `m`: attention heads of 128
/// channels, eight of keys and values with four of queries each, and the drafter's taps; or two
/// heads of 256 channels with eight of queries each, a recurrence of 16 key and 32 value heads, and
/// the router of 256 experts with a shared one.
// TODO(proof #1217): a model that passes has a contract for every node of its graphs.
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
    /// Operands the kernel takes another view of than the node's whole tensor: the place of each
    /// and its signature dimensions (`direct_abi::tensor`).
    pub views: Vec<(usize, Vec<u32>)>,
}

/// `n` steps over the TPCs, as evenly as whole steps go.
fn line(n: u32) -> Option<IndexSpace> {
    (n > 0).then(|| space([n, 1, 1, 1, 1], [n.div_ceil(24), 1, 1, 1, 1]))
}

/// The same for a kernel that does nothing at a point past its data: in a step of fewer rows than cores every core gets a
/// box. A core without one starts the next kernel late, by up to 12 us (measured, #1460).
// TODO(proof #1217): the first `n` points are those of `line`, and the kernel leaves the others alone.
fn every_core(n: u32, rows: u32) -> Option<IndexSpace> {
    if rows >= 24 {
        return line(n);
    }
    (n > 0).then(|| space([24 * n.div_ceil(24), 1, 1, 1, 1], [n.div_ceil(24), 1, 1, 1, 1]))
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

/// [`grid`] for a kernel that takes its rows two at a time: a block of rows is whole pairs, or one
/// row where every row has a TPC of its own.
fn pairs(rows: u32, heads: u32) -> Option<IndexSpace> {
    if rows <= 24 {
        return grid(rows, heads);
    }
    Some(space([rows, heads, 1, 1, 1], [rows.div_ceil(24).next_multiple_of(2), heads, 1, 1, 1]))
}

/// `points` steps for each of `rows` rows: a box is a block of rows with every step of them, or
/// where there are fewer rows than TPCs the smallest box of steps and rows that they all fit.
// TODO(proof #1217): the boxes cover every step of every row once, and there are at most 24.
fn split(points: u32, rows: u32) -> Option<IndexSpace> {
    if points == 0 || rows == 0 {
        return None;
    }
    let bx = if rows >= 24 {
        [points, rows.div_ceil(24)]
    } else {
        let boxes = (1..=points).flat_map(|a| (1..=rows).map(move |b| [a, b]));
        boxes.filter(|b| points.div_ceil(b[0]) * rows.div_ceil(b[1]) <= 24).min_by_key(|b| (b[0] * b[1], b[1]))?
    };
    Some(space([points, rows, 1, 1, 1], [bx[0], bx[1], 1, 1, 1]))
}

macro_rules! ops {
    ($($op:expr),+) => {{
        const OPS: &[Operand] = &[$($op),+];
        OPS
    }};
}

/// Whether the rows, the weights and the bias of a recurrence's convolution are those of `c` channels
/// and `hv` value heads.
fn gdn_rows(dims: &[&[u32]], c: u32, hv: u32) -> bool {
    [c, c + 128 * hv].contains(&dims[0][0]) && dims[1][0] == c && dims[3] == [c]
}

/// Whether a flat or channel extent is whole 128-lane BF16 vectors.
fn whole(n: u32) -> bool {
    n > 0 && n.is_multiple_of(128)
}

/// The rule of each kernel: the relations of its operands' shapes it was written for, and the
/// index space and scalars they give.
// TODO(proof #1217): the index space of a rule covers exactly the elements of its
// outputs, and the kernel reads no element outside its operands at these shapes and scalars.
fn rule(guid: &str, params: &[u32], dims: &[&[u32]]) -> Option<Shape> {
    const B: Operand = Input(Bf16);
    const F: Operand = Input(F32);
    const I: Operand = Input(I32);
    const OB: Operand = Output(Bf16);
    const OF: Operand = Output(F32);
    const OI: Operand = Output(I32);
    const O8: Operand = Output(Fp8_143);
    const I8: Operand = Input(Fp8_143);
    let shape = |file, text, ops, scalars: &[u32], space: Option<IndexSpace>| {
        Some(Shape { file, text, ops, scalars: scalars.to_vec(), space: space?, views: vec![] })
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
            shape("direct_chscale_gaudi2.o", DIRECT_CHSCALE_PIN, ops![B, B, OB], &[t], every_core(n / 128, t))
        }
        ("gather_fwd_bf16", [1], [&[h, v], &[t], &[a, b]]) if whole(h) && v > 0 && [a, b] == [h, t] => {
            shape("direct_df_embed_gaudi2.o", DIRECT_DF_EMBED_PIN, ops![B, I, OB], &[], line(t))
        }
        ("argmax_fwd_bf16", [0], [&[v, t], &[1, a]]) if whole(v) && a == t => {
            shape("ga_argmax_gaudi2.o", GA_ARGMAX_PIN, ops![B, OI], &[], line(t))
        }
        // The best of the first `n` scores of each row, of a model whose tokens fill no whole blocks
        // (`lm_head::add_best`): the kernel goes by the size of its operand, and leaves out what a
        // last block holds behind it.
        ("argmax_fwd_bf16", [0, n], [&[v, t], &[1, a]]) if whole(v) && (1..v).contains(n) && a == t => {
            let whole = shape("ga_argmax_gaudi2.o", GA_ARGMAX_PIN, ops![B, OI], &[], line(t))?;
            Some(Shape { views: vec![(0, vec![*n, t, crate::engine::direct_abi::FIRST, v])], ..whole })
        }
        ("rms_norm_fwd_bf16", [1, eps, 0, 0, 0, 0, 0, 0, 0 | 256], [&[h, t], &[w], &[a, b]]) if whole(h) && w == h && [a, b] == [h, t] => {
            shape("ga_rmsnorm_gaudi2.o", GA_RMSNORM_PIN, ops![B, B, OB], &[*eps], line(t))
        }
        // the sum, and its norm by one plus the weight, or by the weight itself (a second parameter)
        ("gaudium_fused_add_norm", [t] | [t, 1], [&[h, a], x, &[w], y, z]) if whole(h) && a == *t && w == h && [x, y, z].iter().all(|d| **d == [h, *t]) => {
            let (file, text) = if params.len() == 1 { ("add_norm_gaudi2.o", ADD_NORM_PIN) } else { ("add_normp_gaudi2.o", ADD_NORMP_PIN) };
            shape(file, text, ops![B, B, B, OB, OB], &[*t], every_core(*t, *t))
        }
        // the same sum and norm with the norm in FP8, and in BF16 too where a drafter reads it
        ("gaudium_fused_add_norm_fp8", [t], [&[h, a], x, &[w], &[1], y, z @ ..])
            if h > 0 && h <= 6144 && h.is_multiple_of(256) && a == *t && w == h && matches!(z.len(), 1 | 2)
                && [*x, *y].iter().chain(z).all(|d| **d == [h, *t]) =>
        {
            if z.len() == 1 {
                shape("add_norm_fp8_gaudi2.o", ADD_NORM_FP8_PIN, ops![B, B, B, F, OB, O8], &[*t], every_core(*t, *t))
            } else {
                shape("add_norm_fp8y_gaudi2.o", ADD_NORM_FP8Y_PIN, ops![B, B, B, F, OB, OB, O8], &[*t], every_core(*t, *t))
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
        // the queries, keys and values of `t` rows with `gq` query heads for every K/V head, of which
        // `j` share a product: a query row has the channels of all of them, zeros but at its own. The
        // numbers of the cache are BF16 (0), BF16 keys and FP8 values (1) or FP8 with the layer's
        // scales (2)
        ("gaudium_attn_rows", [gq, j, form @ 0..=2], [&[qg, t], &[w, a], &[x, b], &[dh, ..], &[dn, ..], &[128, c], &[128, s], &[1], scales @ .., q, k, v])
            if matches!(dh, 128 | 256) && dn == dh && whole(w) && w.is_multiple_of(256) && w.is_multiple_of(dh) && x == w && [a, b] == [t; 2]
                && *gq > 0 && j.is_power_of_two() && (w / dh).is_multiple_of(*j) && u64::from(qg) >= u64::from(w) * u64::from(*gq)
                && k == v && k.len() == 2 && k[0] == w && k[1] >= t && c == s && c >= k[1]
                && (if *form == 2 { scales == [&[32][..]] } else { scales.is_empty() })
                && *q == &[dh * j, w / dh * gq * t][..] =>
        {
            const OPS: [&[Operand]; 3] = [&[B, B, B, F, F, F, F, I, OB, OB, OB], &[B, B, B, F, F, F, F, I, OB, OB, O8], &[B, B, B, F, F, F, F, I, F, O8, O8, O8]];
            let (file, text) = ATTN_ROWS[usize::from(dh == 128)][*form as usize];
            shape(file, text, OPS[*form as usize], &[t, *gq, *j], split(w / 256 * (gq + 1), t))
        }
        // a row a token for the context radar: `scale` times the sum of the `rows` query rows of the K/V
        // heads that share a product, at the channels of each
        ("gaudium_attn_watch", [rows, scale, fp8 @ (0 | 1)], [&[wide, all], &[w, t]])
            if *rows > 0 && wide > 0 && wide.is_multiple_of(128) && whole(w) && w.is_multiple_of(256) && w.is_multiple_of(wide) && (w / wide * rows).checked_mul(t) == Some(all) =>
        {
            let (file, text) = ATTN_WATCH[*fp8 as usize];
            let ops = if *fp8 == 1 { ops![Input(Fp8_143), O8] } else { ops![B, OB] };
            shape(file, text, ops, &[t, *rows, *scale], split(w / (128 << fp8), t))
        }
        // the fold of `n` pages of products that several K/V heads share
        ("gaudium_attn_combinej", [n], [&[wide, rows, half, blocks @ (1 | HALVES), products], stats, &[dh, r, heads]])
            if matches!(dh, 128 | 256) && r == rows && heads > 0 && (blocks == HALVES || half == 1)
                && half.is_power_of_two() && wide.is_multiple_of(dh) && wide / dh == half
                && heads.is_multiple_of(half * (blocks & 3))
                && heads.checked_mul(*n).is_some_and(|slots| products * half * (blocks & 3) == slots && **stats == [64, 2, rows, slots]) =>
        {
            let (file, text) = ATTN_COMBINEJ[usize::from(dh == 128)];
            shape(file, text, ops![F, F, OF], &[*n], pairs(rows, heads))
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
            if whole(keys) && keys <= 4096 && b == *t && rows.is_multiple_of(*t)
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
        // the convolution of a recurrence: the last rows only (0), or those after every row for a step
        // that may be cut short (18). The projection comes with or without the output gate behind it.
        ("gaudium_gdn_prep", [flags @ (0 | 18)], [&[_, t], &[_, 4], &[c, 3, ring], &[_], &[slot], q @ &[128, hv, _], k, v, &[_, 3], &[_, 3, kept]])
            if t > 0 && matches!(slot, 1 | 2) && c == 128 * (32 + hv) && [q, k, v].iter().all(|d| **d == [128, hv, t])
                && gdn_rows(dims, c, hv) && dims[8] == [c, 3] && dims[9][0] == c
                && (if *flags == 0 { [ring, kept] == [1; 2] } else { ring >= t && kept == t }) =>
        {
            let (file, text) = gdn_builds(hv)?[0];
            // (a box is four neighbouring blocks of 128 channels: they share the loads of a head)
            shape(file, text, ops![B, F, F, F, I, OF, OF, OF, OF, OF], &[t, *flags], Some(space([32 + hv, 1, 1, 1, 1], [4, 1, 1, 1, 1])))
        }
        // the same of a whole step, which reads the row a word names on one side and writes to the other
        // TODO(proof #1217): the operand holds two sides of at least the step's rows. The engine
        // checks the word before every launch (`sides`).
        ("gaudium_gdn_prep_sides", [], [&[z, t], &[c, 4], &[1], q @ &[128, hv, _], k, v, &[kept, 3, rows]])
            if matches!(t, 1..=16) && c == 128 * (32 + hv) && [c, c + 128 * hv].contains(&z) && kept == c
                && [q, k, v].iter().all(|d| **d == [128, hv, t]) && rows.is_multiple_of(2) && t <= rows / 2 =>
        {
            let (file, text) = match hv { 32 => GDN_SIDES[0], 48 => GDN_SIDES[1], _ => return None };
            // (the build of 48 value heads leaves the points past its blocks alone)
            shape(file, text, ops![B, F, I, OF, OF, OF, OF], &[t], Some(space([if hv == 48 { 96 } else { 32 + hv }, 1, 1, 1, 1], [4, 1, 1, 1, 1])))
        }
        // the same of a tile of whole chunks: q and k by row for the norm below, v by chunk
        ("gaudium_gdn_prep", [0], [&[_, t], &[_, 4], &[c, 3, 1], &[_], &[slot], y, &[128, 64, hv, n], last, none])
            if t == 64 * n && n > 1 && matches!(slot, 1 | 2) && c == 128 * (32 + hv) && gdn_rows(dims, c, hv)
                && **y == [128, t, 32] && **last == [c, 3] && **none == [c, 3, 1] =>
        {
            let (file, text) = gdn_builds(hv)?[1];
            // (a box: neighbouring blocks of 128 channels and whole chunks of rows, 24 boxes at most)
            let across = 24 / n.min(4);
            shape(file, text, ops![B, F, F, F, I, OF, OF, OF, OF], &[t, 64 << 16, 64], Some(space([32 + hv, n, 1, 1, 1], [(32 + hv).div_ceil(across), n.div_ceil(4), 1, 1, 1])))
        }
        // the norm of q and k, in the stacks of the matrix engines' products: a step of the space is 16 rows of a block
        ("gaudium_gdn_unit", [], [&[128, t, 32], &[128, 128, hv, n], of_key, k])
            if t == 64 * n && n > 1 && **of_key == [128, 128, 16, n] && **k == [128, 64, 16, n] =>
        {
            let (file, text) = gdn_builds(hv)?[4];
            shape(file, text, ops![F, OF, OF, OF], &[t, 64, 16], line(2 * t))
        }
        // the recurrence of a step of up to 64 rows: a step of the space is a key head
        // TODO(proof #1217): 64 rows meet one chunk end at most, and a step of two rows or more has two slots.
        ("gaudium_gdn_grid", [], [&[128, hv, t], k, v, &[64, a], &[64, b], &[1], &[1], states, keys, pending, o])
            if matches!(t, 1..=16 | 64) && [a, b] == [t; 2] && [k, v, o].iter().all(|d| **d == [128, hv, t])
                && **states == [128, 128, hv, 2] && **keys == [64, 256, 16, 2] && **pending == [64, 192, hv, 2] =>
        {
            let (file, text) = gdn_builds(hv)?[if t > 16 { 3 } else { 2 }];
            // (the build of 48 value heads for up to 16 rows leaves the points past its key heads alone)
            shape(file, text, ops![F, F, F, F, F, I, I, OF, OF, OF, OF], &[t], if hv == 48 { every_core(16, t) } else { line(16) })
        }
        // the whole layer of one row, whose gate lies behind the rest of its projection
        // TODO(proof #1217): the launch loads no element that it stores, but for the keys, of which it
        // takes this row's lane from its own.
        // In a whole step it reads the row a word names on one side of its convolution rows and writes to the other.
        // TODO(proof #1217): the operand holds two sides. The engine checks the word before every launch (`sides`).
        (GDN_ONE | GDN_ONE_FP8 | GDN_ONE_SIDES | GDN_ONE_SIDES_FP8, [], [&[z, 1], &[c, 4], ..]) if c > 4096 && c.is_multiple_of(128) => {
            let (fp8, sides) = (usize::from(matches!(guid, GDN_ONE_FP8 | GDN_ONE_SIDES_FP8)), matches!(guid, GDN_ONE_SIDES | GDN_ONE_SIDES_FP8));
            let hv = c / 128 - 32;
            let at = 3 - usize::from(sides);
            let (ring, gate) = (*dims.get(if sides { 9 + fp8 } else { 2 })?.get(2)?, *dims.get(at + 4)?.first()?);
            let mut want = vec![vec![z, 1], vec![c, 4]];
            want.extend((!sides).then(|| vec![c, 3, ring]));
            want.extend([vec![1], vec![128, 1], vec![64], vec![64], vec![gate, 1], vec![128], vec![1]]);
            want.extend((fp8 == 1).then(|| vec![1]));
            want.push(if sides { vec![c, 3, ring] } else { vec![c, 3] });
            want.extend([vec![128, 128, hv, 2], vec![64, 256, 16, 2], vec![64, 192, hv, 2], vec![128 * hv, 1]]);
            let whole = c + 128 * hv;
            if !want.iter().eq(dims) || ![c, whole].contains(&z) || ![128 * hv, whole].contains(&gate) || sides && !ring.is_multiple_of(2) {
                return None;
            }
            let (file, text) = if sides { GDN_ONE_SILU_SIDES } else { GDN_ONE_SILU }[match hv { 32 => 0, 48 => 1, _ => return None }][fp8];
            let ops = match (sides, fp8) {
                (false, 0) => ops![B, F, F, I, B, F, F, B, F, I, OF, OF, OF, OF, OB],
                (false, _) => ops![B, F, F, I, B, F, F, B, F, I, F, OF, OF, OF, OF, O8],
                (true, 0) => ops![B, F, I, B, F, F, B, F, I, OF, OF, OF, OF, OB],
                (true, _) => ops![B, F, I, B, F, F, B, F, I, F, OF, OF, OF, OF, O8],
            };
            shape(file, pin(text), ops, &[], line(hv / 2))
        }
        // The same in a whole step behind the raw FP8 product of the whole projection. The scale of each of its channels lies behind
        // the scale of the output.
        // TODO(proof #1217): the table has an element for every channel of the product.
        (GDN_ONE_SIDES_FP8_SCALED, [], [&[16384, 1], &[10240, 4], &[1], &[128, 1], &[64], &[64], &[16384, 1], &[128], &[1], &[1], &[16384], &[10240, 3, ring], &[128, 128, 48, 2], &[64, 256, 16, 2], &[64, 192, 48, 2], &[6144, 1]])
            if ring > 0 && ring.is_multiple_of(2) =>
        {
            shape(GDN_ONE_SCALED.0, pin(GDN_ONE_SCALED.1), ops![B, F, I, B, F, F, B, F, I, F, B, OF, OF, OF, OF, O8], &[], line(24))
        }
        // a few rows' sum and FP8 norm behind the raw FP8 product, with the product's scale per channel in front of the results
        // TODO(proof #1217): the table has an element for every channel of the product.
        ("gaudium_fused_add_norm_fp8_scaled", [t @ 1..=16], [&[h, a], x, &[w], &[1], &[c], y, z @ ..])
            if a == *t && h > 0 && h <= 6144 && h.is_multiple_of(256) && [w, c] == [h; 2] && matches!(z.len(), 1 | 2)
                && [*x, *y].iter().chain(z).all(|d| **d == [h, *t]) =>
        {
            let every = every_core(*t, *t);
            if z.len() == 1 {
                shape("add_norm_fp8c_gaudi2.o", ADD_NORM_FP8C_PIN, ops![B, B, B, F, B, OB, O8], &[*t], every)
            } else {
                shape("add_norm_fp8yc_gaudi2.o", ADD_NORM_FP8YC_PIN, ops![B, B, B, F, B, OB, OB, O8], &[*t], every)
            }
        }
        // The convolution of a whole step and the output norm of its recurrence behind the raw FP8 product of the whole projection, with
        // that product's scale per channel in front of the results.
        // TODO(proof #1217): the table has an element for every channel of the product.
        ("gaudium_gdn_prep_sides_scaled", [], [&[16384, t @ 2..=16], &[10240, 4], &[1], &[16384], q @ &[128, 48, _], k, v, &[10240, 3, rows]])
            if [q, k, v].iter().all(|d| **d == [128, 48, t]) && rows.is_multiple_of(2) && t <= rows / 2 =>
        {
            shape("gdn_prepgsc_gaudi2.o", GDN_PREPGSC_PIN, ops![B, F, I, B, OF, OF, OF, OF], &[t], Some(space([96, 1, 1, 1, 1], [4, 1, 1, 1, 1])))
        }
        ("gaudium_gdn_post_fp8_scaled", [0], [&[128, 48, t @ 2..=16], &[16384, a], &[128], &[1], &[16384], &[6144, b]]) if [a, b] == [t; 2] => {
            shape("gdn_postd_fp8c_gaudi2.o", GDN_POSTD_FP8C_PIN, ops![F, B, F, F, B, O8], &[t, 0], line(24))
        }
        // the gates of a few rows, of one lane or of several: one row on one core, more with a box for every core
        ("gaudium_gdn_gate", [], [&[128, t], &[64], &[64], &[64, a], &[64, b]]) if [a, b] == [t; 2] && (1..=32).contains(&t) => {
            if t == 1 {
                return shape("gdn_gate_gaudi2.o", GDN_GATE_PIN, ops![B, F, F, OF, OF], &[t], Some(ONE));
            }
            // (a point is one row)
            shape("gdn_gate_rows_gaudi2.o", GDN_GATE_ROWS_PIN, ops![B, F, F, OF, OF], &[t, 1], every_core(t, t))
        }
        // the output norm and gate of as few for 48 value heads, behind the whole projection
        ("gaudium_gdn_post", [0], [&[128, 48, t], &[16384, a], &[128], &[6144, b]]) if [a, b] == [t; 2] && (1..=32).contains(&t) => {
            shape("gdn_postd_gaudi2.o", GDN_POSTD_PIN, ops![F, B, F, OB], &[t, 0], line(48))
        }
        ("gaudium_gdn_post_fp8", [0], [&[128, 48, t], &[16384, a], &[128], &[1], &[6144, b]]) if [a, b] == [t; 2] && (1..=32).contains(&t) => {
            shape("gdn_postd_fp8_gaudi2.o", GDN_POSTD_FP8_PIN, ops![F, B, F, F, O8], &[t, 0], line(24))
        }
        // a prompt tile's
        ("gaudium_gdn_post", [0], [&[128, 48, t], &[16384, a], &[128], &[6144, b]]) if [a, b] == [t; 2] && t > 32 && t.is_multiple_of(32) => {
            shape("gdn_post_wide_gaudi2.o", GDN_POST_PROMPT_PIN, ops![F, B, F, OB], &[t, 0], line(24))
        }
        ("gaudium_gdn_post", [0], [&[128, 32, t], &[12288, a], &[128], &[4096, b]]) if [a, b] == [t; 2] && t > 0 && (t <= 32 || t.is_multiple_of(32)) => {
            let (file, text, steps) = if t <= 32 { ("gdn_postd_k16r2_gaudi2.o", GDN_POST_K16R2_PIN, 32) } else { ("gdn_post_wide_k16r2_gaudi2.o", GDN_POST_PROMPT_K16R2_PIN, 16) };
            shape(file, text, ops![F, B, F, OB], &[t, 0], line(steps))
        }
        ("gaudium_gdn_post_fp8", [0], [&[128, 32, t], &[12288, a], &[128], &[1], &[4096, b]]) if [a, b] == [t; 2] && (1..=32).contains(&t) => {
            shape("gdn_postd_fp8_k16r2_gaudi2.o", GDN_POST_FP8_K16R2_PIN, ops![F, B, F, F, O8], &[t, 0], line(16))
        }
        // the eight best of 256 experts of every row with their weights, and the shared expert's
        ("gaudium_moe_route", [1], [&[256, t], &[1, a], &[8, b], &[8, c], &[256, d], &[192, 2, e], &[8, f]]) if [a, b, c, d, e, f] == [t; 6] => {
            shape("moe_routesg_gaudi2.o", MOE_ROUTE_PIN, ops![F, B, OI, OF, OB, OF, OB], &[8, 1], line(t))
        }
        ("gaudium_moe_act", [512, 256], [&[512, t], &[512, a], &[192, 2, b], &[512, c]]) if t > 0 && [a, b, c] == [t; 3] => {
            shape("moe_act_gaudi2.o", MOE_ACT_PIN, ops![B, B, F, OB], &[512, 256], Some(space([1, t, 1, 1, 1], [1, t.div_ceil(24), 1, 1, 1])))
        }
        ("gaudium_ds_base", [], [&[h, 16], &[w], &[16, 16], &[a, _], &[16, 16]]) if whole(h) && [w, a] == [h; 2] => {
            shape("ds_base_gaudi2.o", DS_BASE_PIN, ops![B, F, I, B, OF], &[h], line(15))
        }
        // the same from the FP8 output matrix, whose rows have a scale each
        // TODO(proof #1217): every candidate is a row of the matrix and of its scales.
        ("gaudium_ds_base_fp8", [], [&[h, 16], &[w], &[16, 16], &[a, v], &[s], &[16, 16]]) if h > 0 && h.is_multiple_of(256) && [w, a] == [h; 2] && s == v => {
            shape("ds_base8_gaudi2.o", DS_BASE8_PIN, ops![B, F, I, I8, F, OF], &[h], line(15))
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
            Some(Shape { file: l.object.0, text: l.object.1, ops: l.ops, scalars: l.scalars, space: line(l.points)?, views: vec![] })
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
// TODO(proof #1217): one node shape has one contract, whose operands are the node's.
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
    let view = |i: usize, d: &Vec<u32>| shape.views.iter().find(|v| v.0 == i).map_or(d, |v| &v.1).clone();
    let fixed: Vec<&'static [u32]> = key.2.iter().enumerate().map(|(i, d)| leak_slice(view(i, d))).collect();
    let scalars: &'static [u32] = leak_slice(shape.scalars);
    let sig: &'static Sig = Box::leak(Box::new(Sig { ops: shape.ops, dims: leak_slice(fixed), space: shape.space, scalars }));
    let entry: &'static Entry = Box::leak(Box::new(Entry {
        guid: key.0.clone().leak(),
        params: leak_slice(key.1.clone()),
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
// TODO(proof #1217): a launch passes only by a contract made for its own kernel text.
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
        let want = "add_fwd_bf16 argmax_fwd_bf16 concat direct_scaled_swiglu gather_fwd_bf16 gaudium_attn_softmax16 gaudium_attn_softmax_chunk gaudium_df_attn_prep gaudium_df_ctx gaudium_df_ids gaudium_df_next gaudium_df_post gaudium_df_topk1 gaudium_df_topk2 gaudium_df_walk \
            gaudium_ds_base gaudium_ds_codes gaudium_ds_finish gaudium_ds_read gaudium_ds_score gaudium_ds_softmax gaudium_ds_softr gaudium_fused_add_norm \
            gaudium_fused_add_norm_fp8 gaudium_gdn_gate gaudium_gdn_post gaudium_gdn_post_fp8 gaudium_samp_bmax gaudium_samp_final gaudium_samp_gumbel gaudium_samp_init gaudium_samp_part gaudium_samp_red \
            mult_fwd_bf16 rms_norm_fwd_bf16 scale silu_fwd_bf16";
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), want.split_whitespace().collect::<Vec<_>>());
    }

    /// The base scores from an FP8 output matrix: a scale for every row of it, and channels in whole FP8 vectors.
    #[test]
    fn the_fp8_base_scores_take_a_scale_for_every_row() {
        let of = |h: u32, v: u32, scales: u32| rule("gaudium_ds_base_fp8", &[], &[&[h, 16], &[h], &[16, 16], &[h, v], &[scales], &[16, 16]]);
        for (h, v) in [(5120, 248_320), (4096, 151_936), (256, 128)] {
            let made = of(h, v, v).unwrap();
            assert_eq!((made.file, made.scalars, made.space.grid), ("ds_base8_gaudi2.o", vec![h], [15, 1, 1, 1, 1]));
        }
        for (h, v, scales) in [(5120, 248_320, 248_319), (5120, 248_320, 98_304), (5120, 248_320, 1), (5248, 248_320, 248_320), (0, 8, 8)] {
            assert!(of(h, v, scales).is_none(), "{h} {v} {scales}");
        }
    }

    /// The kernels of the 35B's own sizes run at every width of a step, each over its whole
    /// operand in at most 24 boxes, by the build that is written for the width.
    #[test]
    fn a_mixture_has_its_own_contracts_at_every_width() {
        for t in [1, 8, 16, 64, 128, 256, 512] {
            let (qkv, rows) = ([128, 32, t], 8 * t);
            let ring = [8192, 3, if matches!(t, 8 | 16) { 16 } else { 1 }];
            let (flags, kept) = if matches!(t, 8 | 16) { (18, t) } else { (0, 1) };
            let mut runs = vec![
                ("gaudium_attn_prep", vec![0], vec![vec![8192, t], vec![512, t], vec![512, t], vec![256], vec![256], vec![128, 262_144], vec![128, 262_144], vec![1], vec![256, rows, 2], vec![256, 4096, 128], vec![256, 4096, 128]], "attn_prep_g2q8_gaudi2.o", 18),
                ("gaudium_attn_combine", vec![4, 1], vec![vec![256, rows, 8], vec![64, 2, rows, 8], vec![256, rows, 2]], "attn_combinex_gaudi2.o", rows * 2),
                ("gaudium_attn_post_f32", vec![], vec![vec![256, rows, 2], vec![8192, t], vec![4096, t]], "attn_post_f32_g2q8_gaudi2.o", 16),
                ("gaudium_gdn_prep", vec![flags], vec![vec![12288, t], vec![8192, 4], ring.to_vec(), vec![8192], vec![1], qkv.to_vec(), qkv.to_vec(), qkv.to_vec(), vec![8192, 3], vec![8192, 3, kept]], "gdn_prepg_k16r2_gaudi2.o", 64),
                ("gaudium_gdn_post", vec![0], vec![qkv.to_vec(), vec![12288, t], vec![128], vec![4096, t]], if t <= 16 { "gdn_postd_k16r2_gaudi2.o" } else { "gdn_post_wide_k16r2_gaudi2.o" }, if t <= 16 { 32 } else { 16 }),
                ("gaudium_moe_route", vec![1], vec![vec![256, t], vec![1, t], vec![8, t], vec![8, t], vec![256, t], vec![192, 2, t], vec![8, t]], "moe_routesg_gaudi2.o", t),
                ("gaudium_moe_act", vec![512, 256], vec![vec![512, t], vec![512, t], vec![192, 2, t], vec![512, t]], "moe_act_gaudi2.o", t),
            ];
            if t <= 64 {
                let file = if t > 16 { "gdn_grid_tile_k16r2_gaudi2.o" } else { "gdn_grid_k16r2_gaudi2.o" };
                let state = [vec![128, 128, 32, 2], vec![64, 256, 16, 2], vec![64, 192, 32, 2]];
                let rows = [qkv.to_vec(), qkv.to_vec(), qkv.to_vec(), vec![64, t], vec![64, t], vec![1], vec![1]];
                runs.push(("gaudium_gdn_grid", vec![], rows.into_iter().chain(state).chain([qkv.to_vec()]).collect(), file, 16));
            } else {
                let n = t / 64;
                let made = [vec![128, t, 32], vec![128, 64, 32, n], vec![8192, 3], vec![8192, 3, 1]];
                let conv = [vec![12288, t], vec![8192, 4], vec![8192, 3, 1], vec![8192], vec![2]];
                runs.push(("gaudium_gdn_prep", vec![0], conv.into_iter().chain(made).collect(), "direct_prompt_prepa_gaudi2.o", 64 * n));
                runs.push(("gaudium_gdn_unit", vec![], vec![vec![128, t, 32], vec![128, 128, 32, n], vec![128, 128, 16, n], vec![128, 64, 16, n]], "gdn_unitj_k16r2_gaudi2.o", 2 * t));
            }
            if t <= 16 {
                // a whole step has both sides of the kept rows in one operand
                let sides = |side: u32| vec![vec![12288, t], vec![8192, 4], vec![1], qkv.to_vec(), qkv.to_vec(), qkv.to_vec(), vec![8192, 3, 2 * side]];
                runs.push(("gaudium_gdn_prep_sides", vec![], sides(16), "gdn_prepgs_k16r2_gaudi2.o", 64));
                let made = |dims: &[Vec<u32>]| rule("gaudium_gdn_prep_sides", &[], &dims.iter().map(|d| &d[..]).collect::<Vec<_>>());
                assert!(made(&sides(t)).is_some() && (t == 1 || made(&sides(t - 1)).is_none()), "sides of fewer rows than the step's");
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
            for (rows, slots) in [(4 * t, 8), (4 * t, 1), (2 * t, 1)] {
                let score = [4096, rows, slots];
                let s = space("gaudium_attn_softmax16", &[t, 1, 0, 8192, 1], &[&score, &[1], &score, &[64, 2, rows, slots]]);
                assert!(s.box_size[0].is_multiple_of(2) && s.grid[0] == rows && s.box_size[1] == slots);
            }
        }
    }

    /// Attention over K/V rows that hold every head: a front end for each number format, head width and
    /// count of tokens, and the fold of products that several heads share. No launch has more boxes than
    /// there are TPCs, and shapes that disagree have no contract.
    #[test]
    fn rows_that_hold_every_head_have_contracts() {
        let boxes = |s: &IndexSpace| -> u32 { (0..5).map(|i| s.grid[i].div_ceil(s.box_size[i])).product() };
        let files = [["attn_rows_gaudi2.o", "attn_rowsv8_gaudi2.o", "attn_rowskv8_gaudi2.o"], ["attn128_rows_gaudi2.o", "attn128_rowsv8_gaudi2.o", "attn128_rowskv8_gaudi2.o"]];
        for (heads, width, gq) in [(8, 128, 4), (4, 256, 6), (2, 256, 8)] {
            let w = heads * width;
            for t in [1, 8, 16, 64, 128, 256, 512] {
                for (j, form) in [1, 2, 4, 8].into_iter().filter(|j| *j <= heads).flat_map(|j| [(j, 0), (j, 1), (j, 2)]) {
                    let launch = |j: u32, form: u32, scales: bool, q: [u32; 2], keys: [u32; 2], values: [u32; 2], rope: u32| {
                        let (gated, kv, turns) = ([2 * w * gq, t], [w, t], [128, rope]);
                        let mut dims: Vec<&[u32]> = vec![&gated, &kv, &kv, std::slice::from_ref(&width), std::slice::from_ref(&width), &turns, &turns, &[1]];
                        if scales {
                            dims.push(&[32]);
                        }
                        dims.extend([&q[..], &keys, &values]);
                        rule("gaudium_attn_rows", &[gq, j, form], &dims)
                    };
                    let (kv8, q, cache) = (form == 2, [width * j, heads * gq * t], [w, 262_144]);
                    let made = launch(j, form, kv8, q, cache, cache, 262_144).unwrap_or_else(|| panic!("no front end of {heads} heads, {t} tokens, {j} a product, format {form}"));
                    assert_eq!(made.file, files[usize::from(width == 128)][form as usize]);
                    assert_eq!((made.space.grid, &made.scalars[..]), ([w / 256 * (gq + 1), t, 1, 1, 1], &[t, gq, j][..]));
                    assert!((1..=24).contains(&boxes(&made.space)) && made.ops.len() == 11 + usize::from(kv8), "{heads} heads, {t} tokens");
                    for none in [
                        launch(3, form, kv8, [width * 3, q[1]], cache, cache, 262_144),
                        launch(2 * heads, form, kv8, [2 * w, q[1]], cache, cache, 262_144),
                        launch(j, form, !kv8, q, cache, cache, 262_144),
                        launch(j, form, kv8, [q[0], q[1] + 1], cache, cache, 262_144),
                        launch(j, form, kv8, q, cache, [w, 4096], 262_144),
                        launch(j, form, kv8, q, [w, t - 1], [w, t - 1], 262_144),
                        launch(j, form, kv8, q, cache, cache, 4096),
                        launch(j, 3, kv8, q, cache, cache, 262_144),
                    ] {
                        assert!(none.is_none(), "{heads} heads, {t} tokens, {j} a product, format {form}");
                    }
                }
                for j in [1, 2, 4, 8].into_iter().filter(|j| *j <= heads) {
                    let (q, out) = ([width * j, heads * gq * t], [w, t]);
                    for (fp8, file) in [(0, "attn_watch_gaudi2.o"), (1, "attn_watch8_gaudi2.o")] {
                        let made = rule("gaudium_attn_watch", &[j * gq, 7, fp8], &[&q, &out]).unwrap_or_else(|| panic!("no radar row of {heads} heads, {t} tokens, {j} a product"));
                        assert_eq!((made.file, made.space.grid, &made.scalars[..]), (file, [w / (128 << fp8), t, 1, 1, 1], &[t, j * gq, 7][..]));
                        assert!((1..=24).contains(&boxes(&made.space)));
                    }
                    assert!(rule("gaudium_attn_watch", &[2 * j * gq, 7, 0], &[&q, &out]).is_none() && rule("gaudium_attn_watch", &[j * gq, 7, 0], &[&q, &[w, t + 1]]).is_none());
                }
                for (j, n) in [1, 2, 4, 8].into_iter().filter(|j| *j <= heads).flat_map(|j| [1, 9, 64].map(|n| (j, n))) {
                    let part = if j == 1 { [width, gq * t, 1, 1, heads * n] } else { [width * j / 2, gq * t, j / 2, HALVES, heads * n / j] };
                    let (stats, out) = ([64, 2, gq * t, heads * n], [width, gq * t, heads]);
                    let made = rule("gaudium_attn_combinej", &[n], &[&part, &stats, &out]).unwrap_or_else(|| panic!("no fold of {n} pages, {heads} heads, {t} tokens, {j} a product"));
                    assert!(made.space.grid == [gq * t, heads, 1, 1, 1] && boxes(&made.space) <= 24 && made.scalars == [n], "{heads} heads, {t} tokens");
                    assert!(rule("gaudium_attn_combinej", &[n + 1], &[&part, &stats, &out]).is_none());
                    assert!(rule("gaudium_attn_combinej", &[n], &[&part, &[64, 2, gq * t, heads], &[width, gq * t, 1]]).is_none());
                    // (all of the outputs of products that stored two blocks each)
                    assert!(j == 1 || rule("gaudium_attn_combinej", &[n], &[&[width * j, gq * t, heads * n], &stats, &out]).is_none());
                }
            }
        }
    }

    /// The boxes of a split cover every step of every row, on 24 TPCs at most, and leave none idle
    /// where the steps go round.
    #[test]
    fn a_split_covers_every_step_of_every_row() {
        assert!(split(0, 1).is_none() && split(1, 0).is_none());
        for points in 1..=40 {
            for rows in [1, 2, 3, 8, 16, 23, 24, 25, 64, 100, 512] {
                let s = split(points, rows).unwrap();
                let n: u32 = (0..2).map(|i| s.grid[i].div_ceil(s.box_size[i])).product();
                assert!(n <= 24 && s.grid[..2] == [points, rows] && s.box_size[0] <= points && s.box_size[1] <= rows, "{points} {rows}");
                assert!(s.box_size[0] * s.box_size[1] <= 2 * (points * rows).div_ceil(24).max(points * u32::from(rows >= 24)), "{points} {rows}: {:?}", s.box_size);
            }
        }
    }

    /// A launch is checked against the contracts of its own kernel text, whatever other kernels have
    /// registered: here one of the same operands and index space that takes a scalar.
    #[test]
    fn a_look_alike_of_another_kernel_opens_nothing() -> Result<()> {
        use g2cf_exec::arena::Arena;
        let dims: [&[u32]; 3] = [&[8192]; 3];
        let of = |guid: &str| (guid.to_owned(), vec![], dims.iter().map(|d| d.to_vec()).collect::<Vec<_>>());
        let own = rule("add_fwd_bf16", &[], &dims).ok_or("no rule")?;
        let foreign = keep(of("test_look_alike"), Shape { file: "none.o", text: [7; 48], ops: own.ops, scalars: vec![1], space: own.space, views: vec![] })?;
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

    /// The pick among the first scores of rows is the kernel of the pick over whole rows, on a view
    /// of those scores alone: a launch over the whole rows is not that contract's, and a count that
    /// is no part of a row has none.
    #[test]
    fn the_pick_among_the_first_scores_reads_those_alone() -> Result<()> {
        use g2cf_exec::arena::Arena;
        let (tokens, vocab) = (248_168u32, 248_192u32);
        let mut ar = Arena::hbm(0x1001_6000_8000_0000, 1 << 30)?;
        for t in [1u32, 8, 16] {
            let dims: [&[u32]; 2] = [&[vocab, t], &[1, t]];
            let io = [(Input(Bf16), dims[0]), (Output(I32), dims[1])];
            let own = made("argmax_fwd_bf16", &[0, tokens], &io)?.ok_or("no contract")?;
            let whole = made("argmax_fwd_bf16", &[0], &io)?.ok_or("no contract")?;
            assert_eq!((own.file, own.spec.text_sha384, own.sig.space, own.sig.scalars), (whole.file, whole.spec.text_sha384, whole.sig.space, whole.sig.scalars));
            assert_eq!(own.sig.dims, [&[tokens, t, crate::engine::direct_abi::FIRST, vocab][..], &[1, t][..]]);
            assert_eq!(whole.sig.dims, dims);
            let views = [ar.persistent(u64::from(vocab) * u64::from(t) * 2, 128)?, ar.persistent(u64::from(t) * 4, 128)?];
            let (bound, all) = (own.args(&views)?, whole.args(&views)?);
            assert_eq!((bound[0].size, bound[0].stride), ([tokens, t, 1, 1, 1], [1, if t > 1 { vocab } else { 0 }, 0, 0, 0]), "{t}");
            assert_eq!(all[0].size[..2], [vocab, t]);
            // each contract takes its own view and not the other's
            assert!(own.sig.validate(&bound, &[], &own.sig.space).is_ok() && own.sig.validate(&all, &[], &own.sig.space).is_err());
            assert!(whole.sig.validate(&all, &[], &whole.sig.space).is_ok() && whole.sig.validate(&bound, &[], &whole.sig.space).is_err());
            for n in [0, vocab, vocab + 1] {
                assert!(made("argmax_fwd_bf16", &[0, n], &io)?.is_none(), "{n} of {vocab}");
            }
            // (rows that are no whole blocks have no kernel)
            let odd: [&[u32]; 2] = [&[tokens, t], &[1, t]];
            assert!(made("argmax_fwd_bf16", &[0, 100], &[(Input(Bf16), odd[0]), (Output(I32), odd[1])])?.is_none());
        }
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
