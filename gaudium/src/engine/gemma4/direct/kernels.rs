//! The TPC kernels of Gemma 4 on Direct-SCAL: the family's attention, norm and readout kernels
//! (the ones its graph path launches) and the shared Direct gather, scale and add kernels.
//!
//! Each kernel takes its geometry from the views and scalars of a launch, so one text serves
//! every layer kind and every size. Each contract below states what the reviewed text touches
//! for a launch; a launch that breaks it is refused before staging. The attention front end's
//! rows may be strided; every other view is dense, because a program's dataflow check admits a
//! read only of bytes written through the same view or through dense ones (the row norm writes
//! whole padded rows for that: `ga_rmsnorm_pad`).
use crate::engine::direct_abi::{pin, TableKernel, TableKernels};
use crate::core::kv_cache::KV8_TABLE_LEN;
use crate::engine::direct_dflash2 as df;
use crate::engine::direct_pages::row_pipe::softmax_f8_contract;
use crate::engine::fp8_onescale::sidx;
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::{dag::Operation, PacketError},
    runtime::dag::DagBinder,
    tpc::{
        Authenticated, Cache, Element,
        Element::{Bf16, F32, Fp8_143, I32},
        IndexSpace,
        Operand::{Input, Output},
        Tensor,
    },
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// TPC cores of a Gaudi 2.
const CORES: u32 = 24;

/// The f32 bits of the family's norm epsilon (1e-6).
pub(crate) const EPS_BITS: u32 = 0x3586_37bd;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum K {
    Norm = 0,
    Prep,
    PrepK,
    /// The query-only front end of shared-key layers.
    QPrep,
    SoftRing,
    SoftChunk,
    Core4,
    Core8,
    Gelu,
    SoftCap,
    Argmax,
    ChScale,
    Embed,
    ResNorm,
    ResNormS,
    /// [`K::SoftRing`] with the rest of a row's image in its window.
    SoftRingX,
    /// [`K::SoftCap`] that also masks up to [`BAN_RUNS`] runs of token ids.
    SoftCapBan,
    /// The producers of the matrix engine's FP8 operands: the kernels above with the last output
    /// in FP8, cast by the layer's factors ([`Cast`]).
    Norm8,
    Core4x8,
    Core8x8,
    Gelu8,
    ResNorm8,
    ResNormS8,
    /// The per-layer inputs of a pass, for every layer at once (the E sizes).
    Ple,
    /// The global attention kernels with q, K, V and the weights in FP8, by the layer's K/V scale
    /// table (`core::kv_cache::Kv8Layer`).
    PrepKv8,
    PrepKKv8,
    QPrepKv8,
    /// The softmax over the bf16 scores of such a layer, and the merges of its partials: a chunk's
    /// reference counts whole octaves, so the merge weighs by exact powers of two.
    SoftChunkKv8,
    Core8Oct,
    Core8Octx8,
    /// A chunk of FP8 values in halves of 256 channels, as the matrix engine's row loop reads them
    /// for a prompt tile, and the merges of partials in such halves.
    Halves,
    Core8Half,
    Core8Halfx8,
    /// The front end of a block drafter's layer, whose values have no norm, the keys and values of its
    /// context rows, and the end of its attention for heads of 128 channels (the K::Core4 of wider ones).
    PrepV,
    ContextKv,
    Core2,
    /// `silu(g) u`, the sum of two buffers and the f32 values of one: the rest of its layers.
    SwiGlu,
    Add,
    Widen,
    /// The two-tap convolution over the blocks of a DFlash2 drafter, the choice of its drafts, and the
    /// tokens that a step verifies ([`direct_dflash2`]).
    ConvB,
    TopK1,
    TopK2,
    Score,
    Walk,
    Next,
}

/// What the merge of a layer's chunks finds: statistics in natural units, or those of
/// [`K::SoftChunkKv8`] in whole octaves, with whole partials or halves of 256 channels, each a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Merge {
    Plain,
    Octaves,
    Halves,
}

/// The factor a kernel casts its output to FP8 by: a slot ([`sidx`]) of a layer's scale table.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cast {
    /// f32 `[64]`.
    pub(crate) table: Span,
    pub(crate) slot: u32,
}

/// The runs of neighbouring ids a [`K::SoftCapBan`] masks, and the most ids of one.
pub(crate) const BAN_RUNS: usize = 4;
pub(crate) const BAN_MAX: u32 = 1 << 15;

/// `bf16(gelu_tanh(g)) u`. The shared vision encoder's gated MLP runs it as well.
pub(crate) const GATED_GELU: TableKernel = TableKernel {
    file: "ga_gelu_gaudi2.o",
    pin: pin("a9348c01694ad09c107b4ed3f5c16123460689108316269078dbf7cee22ed1cc55b276b8818e1f785d39c35cbe6353cf"),
    operands: &[Input(Bf16), Input(Bf16), Output(Bf16)],
    scalars: 0,
    validate: gelu,
};

pub(crate) static KERNELS: [TableKernel; 45] = [
    TableKernel {
        file: "ga_rmsnorm_pad_gaudi2.o",
        pin: pin("a3499d86549c1ecbaf9136e69ec95641af0abba5af6f2644252d9128a894c1bd403f025125127c14b9204f8d54b15091"),
        operands: &[Input(Bf16), Input(Bf16), Output(Bf16)],
        scalars: 1,
        validate: norm,
    },
    TableKernel {
        file: "ga_prep_gaudi2.o",
        pin: pin("fac7940c8236aa7c146b98ced671e63028a919346811e4b7fe2bca8b3d0e9e552b939639e1c71ed0571371dd864bc7bb"),
        operands: &[
            Input(Bf16),
            Input(Bf16),
            Input(Bf16),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(I32),
            Output(Bf16),
            Output(Bf16),
            Output(Bf16),
        ],
        scalars: 9,
        validate: prep,
    },
    TableKernel {
        file: "ga_prepk_gaudi2.o",
        pin: pin("f63804105bf73e1a675d2866a8ee688dc7c3359c60948fe946a0879abc6b02ea5bb27f78443ad0b3066eb3e1ecabcc2a"),
        operands: &[
            Input(Bf16),
            Input(Bf16),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(I32),
            Output(Bf16),
            Output(Bf16),
            Output(Bf16),
        ],
        scalars: 9,
        validate: prepk,
    },
    TableKernel {
        file: "ga_qprep_gaudi2.o",
        pin: pin("69d15a6937a724f25342ffad597b01435bd0fed419cf7a169423863037a2dfb064a9fbca951980c974f80874d7c5945f"),
        operands: &[Input(Bf16), Input(F32), Input(F32), Input(F32), Input(I32), Output(Bf16)],
        scalars: 8,
        validate: qprep,
    },
    TableKernel {
        file: "ga_softmax_ring_gaudi2.o",
        pin: pin("942c27690a02ec9000cd66672b087911f9dcbd9a54fa45ee70c032b1a3d8ae2cb6c1a9f930973e5f3075d3f49967b8be"),
        operands: &[Input(F32), Input(I32), Output(Bf16), Output(F32)],
        scalars: 4,
        validate: soft_ring,
    },
    TableKernel {
        file: "attn_softmax_chunkx_gaudi2.o",
        pin: pin("b6ba598921e917a7cff9da93f7aa86927833eada1935a775d27f1080256d5099236345119537f7517f2bedf77d450bfb"),
        operands: &[Input(F32), Input(I32), Output(Bf16), Output(F32)],
        scalars: 6,
        validate: soft_chunk,
    },
    TableKernel {
        file: "ga_core4_gaudi2.o",
        pin: pin("2d73b8479e9581de869549bdeaae9d01a1e0e7b6c33a081a336b2a6e4d2b1c5e3e8099d9dd6535795d42a71edf430bc4"),
        operands: &[Input(F32), Input(F32), Output(Bf16)],
        scalars: 4,
        validate: core4,
    },
    TableKernel {
        file: "ga_core8_gaudi2.o",
        pin: pin("b9d321d778a8207659335bc2b8facb0cec10da7d5db5b4947f92d7facdaaabbe2dbc039047088806d9e5947dbd0f8079"),
        operands: &[Input(F32), Input(F32), Output(Bf16)],
        scalars: 4,
        validate: core8,
    },
    GATED_GELU,
    TableKernel {
        file: "ga_softcap_gaudi2.o",
        pin: pin("d437610156470915b0ab6d8834a02167cdc176823d1caca578f8cccdc201b68aa9dcac52d875603be436553cc5d43d47"),
        operands: &[Input(Bf16), Output(Bf16)],
        scalars: 1,
        validate: softcap,
    },
    TableKernel {
        file: "ga_argmax_gaudi2.o",
        pin: pin("b3513d245953dc9f0cc2bb95b6315a408ab0c4a724cd52ea53d9295c932aab7266f474def25090d02089f81498380c4f"),
        operands: &[Input(Bf16), Output(I32)],
        scalars: 0,
        validate: argmax,
    },
    TableKernel {
        file: "direct_chscale_gaudi2.o",
        pin: pin("a0b08a7521498eb5716d4b5bbbab5c177ba5403e349026a33b014f6bd1b0e4f2ff27cd127f139f525197cc6aca79c2db"),
        operands: &[Input(Bf16), Input(Bf16), Output(Bf16)],
        scalars: 1,
        validate: chscale,
    },
    TableKernel {
        file: "direct_df_embed_gaudi2.o",
        pin: pin("f5e4497ecdbf9f854aba49249b7def6875f543492c9fe7e78d2572926c99baae5e7eb730140df400e3a7dccfb1ff794f"),
        operands: &[Input(Bf16), Input(I32), Output(Bf16)],
        scalars: 0,
        validate: embed,
    },
    TableKernel {
        file: "ga_resnorm_gaudi2.o",
        pin: pin("3d79497c212a5e745cb194c085ce054012887b9200f2126f061b05d6b55491d6ca163ff765e2c57cd2d32d807c2a5a38"),
        operands: &[Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Output(Bf16), Output(Bf16)],
        scalars: 1,
        validate: resnorm,
    },
    TableKernel {
        file: "ga_resnorms_gaudi2.o",
        pin: pin("1d0200be9bea271ac563c8f442d354e31b68a9fb9d3cb33449bed94dfccbabce9a2d27a024a468a8d1485fd81cbc0da7"),
        operands: &[Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Output(Bf16), Output(Bf16)],
        scalars: 1,
        validate: resnorms,
    },
    TableKernel {
        file: "ga_softmax_ringx_gaudi2.o",
        pin: pin("359535bca2e3349adbb7328f0da8b7c7312385a28f7a57dd5f2f60b84c333b7b5ececbfbdf6297cd389a192e90c0b294"),
        operands: &[Input(F32), Input(I32), Input(I32), Output(Bf16), Output(F32)],
        scalars: 4,
        validate: soft_ringx,
    },
    TableKernel {
        file: "ga_softcap_ban_gaudi2.o",
        pin: pin("f8cf7e5e0a5500f145519a1426ee27363221cb1925f1894b37f29ece020df23296dc566bb57e092825cf42c8925458f9"),
        operands: &[Input(Bf16), Output(Bf16)],
        scalars: 1 + 2 * BAN_RUNS,
        validate: softcap_ban,
    },
    TableKernel {
        file: "ga_rmsnorm_fp8_gaudi2.o",
        pin: pin("6082b560694f65351317eaf844a10b876a61fb518fb76b1f4ce539b248a365c850bcd1930ffb8c424f5af6d8406b5b6b"),
        operands: &[Input(Bf16), Input(Bf16), Input(F32), Output(Fp8_143)],
        scalars: 2,
        validate: norm8,
    },
    TableKernel {
        file: "ga_core4_fp8_gaudi2.o",
        pin: pin("4ca49b7b21ac1611720d6dc1d83bfc15c08fa1d485e6b4960d3065167682d6bd2e2d569fd4e9ec34d57fcb0eb8170697"),
        operands: &[Input(F32), Input(F32), Input(F32), Output(Fp8_143)],
        scalars: 5,
        validate: core4_8,
    },
    TableKernel {
        file: "ga_core8_fp8_gaudi2.o",
        pin: pin("617efa5cb35899e725476d9022cfda10ae08c92cef4fc49053b9e82f2dd75133a64ee499ae8705412dc5691436673f22"),
        operands: &[Input(F32), Input(F32), Input(F32), Output(Fp8_143)],
        scalars: 5,
        validate: core8_8,
    },
    TableKernel {
        file: "ga_gelu_fp8_gaudi2.o",
        pin: pin("4058f95fc5fa3fae8974e35c08ff4004738f23acda30f63ce39d6b1d6bae67462cec850c1a3fe8ebd5997602bdc100ce"),
        operands: &[Input(Bf16), Input(Bf16), Input(F32), Output(Fp8_143)],
        scalars: 2,
        validate: gelu8,
    },
    TableKernel {
        file: "ga_resnorm_fp8_gaudi2.o",
        pin: pin("acbe934f092b57fbdbccbe6f62fea99ec4a7c50aa7eb832d1517ab26ca6ea64bf7419d6a60084920dd06dfc26830a0af"),
        operands: &[Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Output(Bf16), Output(Fp8_143)],
        scalars: 2,
        validate: resnorm8,
    },
    TableKernel {
        file: "ga_resnorms_fp8_gaudi2.o",
        pin: pin("a6dc4936b556b09db2cf9e07e27e95d716ddce5a44051146ae20bcaad6fa68647630f5d686628136ce42f65ecd808c81"),
        operands: &[Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Output(Bf16), Output(Fp8_143)],
        scalars: 2,
        validate: resnorms8,
    },
    TableKernel {
        file: "ga_ple_gaudi2.o",
        pin: pin("e5b5a66b1c4a6022cc7f587bd418e27d1f21373f88bd7b04696e55a9fb29fc611c06fbe15d0a3124e313ed8e19e6e6be"),
        operands: &[Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(I32), Output(Bf16)],
        scalars: 4,
        validate: ple,
    },
    TableKernel {
        file: "ga_prep_kv8_gaudi2.o",
        pin: pin("50d0ff3d8bb02744e513602e2e4c6ea29fa5ac778af4c3f8fa5eacd021aa6c1fdb9bc130a710492e6f52e4f878360037"),
        operands: &[
            Input(Bf16),
            Input(Bf16),
            Input(Bf16),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(I32),
            Input(F32),
            Output(Fp8_143),
            Output(Fp8_143),
            Output(Fp8_143),
        ],
        scalars: 9,
        validate: prep_kv8,
    },
    TableKernel {
        file: "ga_prepk_kv8_gaudi2.o",
        pin: pin("176d41bc874a0c4b07d5550437f3f4f43fd2100bfaf267aa7d97098700297171af1c0596346fa745124ed4648395b0b9"),
        operands: &[
            Input(Bf16),
            Input(Bf16),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(I32),
            Input(F32),
            Output(Fp8_143),
            Output(Fp8_143),
            Output(Fp8_143),
        ],
        scalars: 9,
        validate: prepk_kv8,
    },
    TableKernel {
        file: "ga_qprep_kv8_gaudi2.o",
        pin: pin("8572309a6730105af8de3ed93a5fa0675d2283e3488e298a0e2c24553baaa1fab3939e8ac60a60a5e678a9c6b4c1e31c"),
        operands: &[Input(Bf16), Input(F32), Input(F32), Input(F32), Input(I32), Input(F32), Output(Fp8_143)],
        scalars: 8,
        validate: qprep_kv8,
    },
    TableKernel {
        file: "attn_softmax8t_gaudi2.o",
        pin: pin("9d7111a043c62194c6c1c25aa430f7fe9ac6506d271904433bb4e13e1979eb3bd7812cc1cfc407119d265621aefa9738"),
        operands: &[Input(Bf16), Input(I32), Input(F32), Output(Fp8_143), Output(F32)],
        scalars: 4,
        validate: soft_chunk_kv8,
    },
    TableKernel {
        file: "ga_core8_oct_gaudi2.o",
        pin: pin("8c69c44c725ba20832358b670a141934b2369ff8bab5fef3996a5e6567ef03490986636da46e656a7adbb9adeef169c6"),
        operands: &[Input(F32), Input(F32), Output(Bf16)],
        scalars: 4,
        validate: core8,
    },
    TableKernel {
        file: "ga_core8_fp8_oct_gaudi2.o",
        pin: pin("23f6d4d9aa351b2e461013c1982d963a671d44303fedcada4b01e363785053b9481a311cd3e7be6af72003675d0aa12f"),
        operands: &[Input(F32), Input(F32), Input(F32), Output(Fp8_143)],
        scalars: 5,
        validate: core8_8,
    },
    TableKernel {
        file: "ga_halves_gaudi2.o",
        pin: pin("849bd6c32ed26e4d240935ed1aa1178541bd2f1a85fc7c08aa72a52bc1471c4f8f0719cc2662c0de9c494d031c1ba3a3"),
        operands: &[Input(Fp8_143), Output(Fp8_143)],
        scalars: 1,
        validate: halves,
    },
    TableKernel {
        file: "ga_core8_half_gaudi2.o",
        pin: pin("523295a3312e6644630ff317c42e05833c9504dfa54eb8b8d69c68b2a06d787e68636d01828a44fe7a243530ac8f3278"),
        operands: &[Input(F32), Input(F32), Output(Bf16)],
        scalars: 4,
        validate: core8_half,
    },
    TableKernel {
        file: "ga_core8_fp8_half_gaudi2.o",
        pin: pin("1a8eccc4ab2c6277174ba160f6450743957b0fd76e18bacd63a43533352d53a665f287a58f19522f9af6c500a00f0527"),
        operands: &[Input(F32), Input(F32), Input(F32), Output(Fp8_143)],
        scalars: 5,
        validate: core8_8_half,
    },
    TableKernel {
        file: "ga_prepv_gaudi2.o",
        pin: pin("d666de4f3159ec95d460ea96de36915843119cbdad115cd59ad8fac5b8aaa3e8464f06152cbc6d291fe6d5652b3a3fb3"),
        operands: &[
            Input(Bf16),
            Input(Bf16),
            Input(Bf16),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(I32),
            Output(Bf16),
            Output(Bf16),
            Output(Bf16),
        ],
        scalars: 9,
        validate: prepv,
    },
    TableKernel {
        file: "ga_kv_gaudi2.o",
        pin: pin("2bbcef9f47f5d272f61ef78712b77e1ea41cd2b74a7e310e55d0a5927ccf19418bf1ea13ef6ecf51f908f92dcfb09069"),
        operands: &[Input(Bf16), Input(Bf16), Input(F32), Input(F32), Input(F32), Input(I32), Output(Bf16), Output(Bf16)],
        scalars: 7,
        validate: context_kv,
    },
    TableKernel {
        file: "ga_core2_gaudi2.o",
        pin: pin("e5fb5111c433107d696244263e35179c23ed250f03a56bc53a4056e75ef57ccdc828e2a7917334b82631cba7e622e58d"),
        operands: &[Input(F32), Input(F32), Output(Bf16)],
        scalars: 4,
        validate: core2,
    },
    TableKernel {
        file: "mg_swiglu_bf16_gaudi2.o",
        pin: pin("b072848b7036e99d1ab5a327e4f10538f1c24cf842bb67e829cd5ed10cf02a64698988223c8be3b9245d1913f8d441d6"),
        operands: &[Input(Bf16), Input(Bf16), Output(Bf16)],
        scalars: 1,
        validate: swiglu,
    },
    TableKernel {
        file: "direct_df_add_gaudi2.o",
        pin: pin("16d49ab0209ccb98965f7732fd15980c4c6d3b50bc68238f47372f47f5327671f83681b64b889e0bd1d24d9a91d90d3d"),
        operands: &[Input(Bf16), Input(Bf16), Output(Bf16)],
        scalars: 0,
        validate: add,
    },
    TableKernel { file: df::CAST.0, pin: df::CAST.1, operands: &[Input(Bf16), Output(F32)], scalars: 0, validate: widen },
    TableKernel { file: df::CONVB.0, pin: df::CONVB.1, operands: &[Input(Bf16), Input(F32), Input(F32), Output(Bf16)], scalars: 4, validate: convb },
    TableKernel { file: df::TOPK1.0, pin: df::TOPK1.1, operands: &[Input(Bf16), Output(F32), Output(I32)], scalars: 2, validate: topk1 },
    TableKernel { file: df::TOPK2.0, pin: df::TOPK2.1, operands: &[Input(F32), Input(I32), Output(I32), Output(F32)], scalars: 1, validate: topk2 },
    TableKernel {
        file: df::SCORE.0,
        pin: df::SCORE.1,
        operands: &[Input(I32), Input(F32), Input(Bf16), Input(Bf16), Input(Bf16), Input(I32), Output(F32)],
        scalars: 0,
        validate: score,
    },
    TableKernel { file: df::WALK.0, pin: df::WALK.1, operands: &[Input(F32), Input(I32), Output(I32), Output(I32), Output(I32)], scalars: 0, validate: walk },
    TableKernel {
        file: df::NEXT.0,
        pin: df::NEXT.1,
        operands: &[Input(I32), Input(I32), Input(I32), Input(I32), Input(I32), Output(I32)],
        scalars: 1,
        validate: next,
    },
];

// ---------------------------------------------------------------------------------------------
// Views
// ---------------------------------------------------------------------------------------------

/// A dense view of `dims` (innermost first) at the start of `s`, exactly as long as it.
pub(crate) fn dense(s: Span, el: Element, dims: &[u32]) -> Result<Tensor> {
    let bytes = dims.iter().try_fold(el.bytes(), |p, &d| p.checked_mul(u64::from(d))).ok_or("view size overflow")?;
    Ok(Tensor::dense(s.subspan(0, bytes)?, dims)?)
}

/// `rows` rows of `c` elements, `pitch` elements apart, at the start of `s`.
pub(crate) fn rows(s: Span, el: Element, c: u32, rows: u32, pitch: u32) -> Result<Tensor> {
    if pitch < c || rows == 0 || c == 0 {
        return Err(format!("row view {c} x {rows} with pitch {pitch}").into());
    }
    if pitch == c || rows == 1 {
        return dense(s, el, &[c, rows]);
    }
    let elems = u64::from(pitch) * u64::from(rows - 1) + u64::from(c);
    Ok(Tensor { buffer: s.subspan(0, elems * el.bytes())?, size: [c, rows, 1, 1, 1], stride: [1, pitch, 0, 0, 0] })
}

/// An index space over `grid` (one or two axes) in equal boxes, at most one per core, split so
/// that the largest box is as small as it can be.
// TODO(rusty-bends-overhaul): the boxes cover the grid and there are at most CORES of them.
pub(crate) fn space(grid: [u32; 2]) -> IndexSpace {
    let [a, b] = [grid[0].max(1), grid[1].max(1)];
    let (mut best, mut size) = ([a, b], u64::MAX);
    for parts0 in (1..=a.min(CORES)).rev() {
        let boxes = [a.div_ceil(parts0), b.div_ceil((CORES / parts0).min(b))];
        let n = u64::from(boxes[0]) * u64::from(boxes[1]);
        if n < size {
            (best, size) = (boxes, n);
        }
    }
    IndexSpace { base: [0; 5], grid: [a, b, 1, 1, 1], box_size: [best[0], best[1], 1, 1, 1], first_tpc: 0 }
}

// ---------------------------------------------------------------------------------------------
// Contracts
// ---------------------------------------------------------------------------------------------

fn ok(pass: bool) -> std::result::Result<(), PacketError> {
    if pass { Ok(()) } else { Err(PacketError::Job) }
}

/// A view of exactly `dims` (trailing axes one), aligned, unit-stride inside a row, dense
/// across the outer axes; `strided_rows` allows axis 1 a pitch of at least axis 0.
fn shaped(t: &Tensor, dims: &[u32], strided_rows: bool) -> bool {
    let mut want = [1u32; 5];
    want[..dims.len()].copy_from_slice(dims);
    if t.size != want || !t.buffer.address().is_multiple_of(CACHE_LINE) || t.stride[0] != 1 {
        return false;
    }
    let mut step = want[0];
    for i in 1..5 {
        if want[i] == 1 {
            if t.stride[i] != 0 {
                return false;
            }
            continue;
        }
        let pitch_ok = if i == 1 && strided_rows { t.stride[1] >= want[0] } else { t.stride[i] == step };
        if !pitch_ok {
            return false;
        }
        step = t.stride[i].saturating_mul(want[i]);
    }
    true
}

/// No output shares a byte with another operand.
fn apart(t: &[Tensor], first_output: usize) -> bool {
    (first_output..t.len()).all(|o| (0..t.len()).all(|i| i == o || !t[o].buffer.overlaps(t[i].buffer)))
}

fn grid(sp: &IndexSpace, g: [u32; 2]) -> bool {
    sp.base == [0; 5] && sp.grid == [g[0], g[1], 1, 1, 1]
}

// TODO(rusty-bends-overhaul): an FP8 producer reads slots below 64 of a table of 64 factors and
// stores whole 256-channel vectors.
/// The operands of an FP8 producer without its scale table (at `at`), when the table and the
/// slots are in range and the rows are whole vectors.
fn uncast(t: &[Tensor], at: usize, slots: &[u32]) -> Option<Vec<Tensor>> {
    let table = t.get(at)?;
    let rows = t.last()?.size[0].is_multiple_of(256);
    let ok = rows && slots.iter().all(|&s| s < 64) && shaped(table, &[64], false) && !t[at + 1..].iter().any(|o| o.buffer.overlaps(table.buffer));
    ok.then(|| t.iter().enumerate().filter(|&(i, _)| i != at).map(|(_, x)| *x).collect())
}

fn norm8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [eps, slot] = s else { return Err(PacketError::Job) };
    let plain = uncast(t, 2, &[*slot]).filter(|p| p[1].size[0].is_multiple_of(256)).ok_or(PacketError::Job)?;
    norm(&plain, &[*eps], sp)
}

fn core4_8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let (slot, s) = s.split_last().ok_or(PacketError::Job)?;
    core(&uncast(t, 2, &[*slot]).ok_or(PacketError::Job)?, s, sp, 256)
}

fn core8_8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let (slot, s) = s.split_last().ok_or(PacketError::Job)?;
    core(&uncast(t, 2, &[*slot]).ok_or(PacketError::Job)?, s, sp, 512)
}

fn gelu8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(s.len() == 2)?;
    gelu(&uncast(t, 2, s).ok_or(PacketError::Job)?, &[], sp)
}

fn resnorm_cast(t: &[Tensor], s: &[u32], sp: &IndexSpace, scaled: bool) -> std::result::Result<(), PacketError> {
    let [eps, slot] = s else { return Err(PacketError::Job) };
    let plain = uncast(t, 4 + usize::from(scaled), &[*slot]).filter(|p| p[1].size[0].is_multiple_of(256)).ok_or(PacketError::Job)?;
    ok(resnorm_common(&plain, &[*eps], sp, scaled))
}

fn resnorm8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    resnorm_cast(t, s, sp, false)
}

fn resnorms8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    resnorm_cast(t, s, sp, true)
}

/// The operands of a kernel with FP8 K/V without the layer's K/V scale table (at `at`), when the
/// table is whole and no output touches it.
// TODO(rusty-bends-overhaul): the FP8 kernels read entries below 18 of a table of 32 and write what
// their bf16 builds write, at one byte an element.
fn untabled(t: &[Tensor], at: usize) -> std::result::Result<Vec<Tensor>, PacketError> {
    let table = t.get(at).ok_or(PacketError::Job)?;
    ok(shaped(table, &[KV8_TABLE_LEN as u32], false) && !t[at + 1..].iter().any(|o| o.buffer.overlaps(table.buffer)))?;
    Ok(t.iter().enumerate().filter(|&(i, _)| i != at).map(|(_, x)| *x).collect())
}

/// `t` with operand `at`, whose rows lie in halves of 256 channels (each a batch), as the rows of
/// `dh` channels it has the bytes of.
// TODO(rusty-bends-overhaul): half j of batch b is batch dh / 256 b + j, so the halves take the bytes
// of the whole rows, each once.
fn joined(mut t: Vec<Tensor>, at: usize, dh: u32) -> std::result::Result<Vec<Tensor>, PacketError> {
    let [half, rows, batches, ..] = t.get(at).ok_or(PacketError::Job)?.size;
    let n = dh / 256;
    ok(heads(dh) && half == 256 && batches.is_multiple_of(n) && shaped(&t[at], &[256, rows, batches], false))?;
    t[at] = Tensor::dense(t[at].buffer, &[dh, rows, batches / n]).map_err(|_| PacketError::Job)?;
    Ok(t)
}

fn prep_kv8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(s.last() == Some(&0))?; // no ring holds FP8
    prep(&untabled(t, 8)?, s, sp)
}

fn prepk_kv8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(s.last() == Some(&0))?;
    prepk(&untabled(t, 7)?, s, sp)
}

fn qprep_kv8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    qprep(&untabled(t, 5)?, s, sp)
}

// TODO(rusty-bends-overhaul): ga_halves writes every byte of y once, 64 rows a point.
/// Whole rows `{256 h, c, b}` and their halves `{256, c, h b}`.
fn halves(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([x, _], [h]) = (t, s) else { return Err(PacketError::Job) };
    let [dh, c, b, ..] = x.size;
    ok(c.is_multiple_of(64) && c > 0 && *h == dh / 256 && shaped(x, &[dh, c, b], false) && apart(t, 1) && grid(sp, [c / 64, b]))?;
    let whole = joined(t.to_vec(), 1, dh)?;
    ok(whole[1].size == x.size)
}

/// The merges of partials that come in halves.
fn core8_half(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    core8(&joined(t.to_vec(), 0, 512)?, s, sp)
}

fn core8_8_half(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    core8_8(&joined(t.to_vec(), 0, 512)?, s, sp)
}

/// The shared FP8 softmax with whole heads in each launch, whole chunks of keys, and an offset that
/// is 0, or -1 for the one row that does not see its own position.
// TODO(rusty-bends-overhaul): row r sees the keys below cursor + coff + r % T + 1, and all of them
// lie in the chunks from pbase on or before it.
fn soft_chunk_kv8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([c, r, ..], [st, _, coff, pbase]) = (t.first().ok_or(PacketError::Job)?.size, s) else { return Err(PacketError::Job) };
    ok(*st > 0 && r.is_multiple_of(*st) && c > 0 && pbase.is_multiple_of(c) && (*coff == 0 || (*coff as i32 == -1 && *st == 1)))?;
    softmax_f8_contract(&untabled(t, 2)?, s, sp)
}

fn heads(dh: u32) -> bool {
    dh == 256 || dh == 512
}

// TODO(rusty-bends-overhaul): ga_rmsnorm reads row p < P of x {C, P} and w {C} and writes row p
// of y; C is a multiple of 128.
// TODO(rusty-bends-overhaul): the norm reads and writes `p` dense rows of `c` padded channels and
// `n <= c` weights; the stores stay inside its output rows.
/// Dense rows of `c` padded channels in and out, a weight of the `n` real ones.
fn norm(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [c, p, ..] = t.first().ok_or(PacketError::Job)?.size;
    let n = t.get(1).ok_or(PacketError::Job)?.size[0];
    ok(t.len() == 3
        && s.len() == 1
        && c.is_multiple_of(128)
        && n.is_multiple_of(128)
        && (1..=c).contains(&n)
        && shaped(&t[0], &[c, p], false)
        && shaped(&t[1], &[n], false)
        && shaped(&t[2], &[c, p], false)
        && apart(t, 2)
        && grid(sp, [p, 1]))
}

/// The front end's geometry from its views: `(dh, nh, nkv, t, rv)`.
fn front(q: &Tensor, k: &Tensor, qn: &Tensor, rc: &Tensor, raw: bool) -> Option<(u32, u32, u32, u32, u32)> {
    let dh = qn.size[0];
    let (qw, tq) = (q.size[0], q.size[1]);
    if !(heads(dh) || raw && dh == 128) || !qw.is_multiple_of(dh) || !k.size[0].is_multiple_of(dh) || k.size[1] != tq {
        return None;
    }
    let (nh, nkv) = (qw / dh, k.size[0] / dh);
    let rv = rc.size[0] / 128;
    (nkv > 0 && nh.is_multiple_of(nkv) && rc.size[0].is_multiple_of(128) && rv >= 1 && rv <= (dh / 256).max(1))
        .then_some((dh, nh, nkv, tq, rv))
}

/// The scalars and outputs of a front end with geometry `g` and `ins` inputs before `qb`.
// TODO(rusty-bends-overhaul): ga_prep writes qb {dh, gq T, nkv nch} whole and one row per
// position into the caches: slot pos & (C - 1) of a ring (C a power of two), or row pos % C of
// batch (pos / C) nkv + g of a chunk-major cache; the host keeps cursor + coff + T within the
// cache's chunks.
fn prep_common(t: &[Tensor], s: &[u32], sp: &IndexSpace, v: Option<&Tensor>, raw: bool) -> bool {
    let n = t.len();
    let (q, k, qn, kn, rc, rs, cur) = match v {
        Some(_) => (&t[0], &t[1], &t[3], &t[4], &t[5], &t[6], &t[7]),
        None => (&t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6]),
    };
    let Some((dh, nh, nkv, tq, rv)) = front(q, k, qn, rc, raw) else { return false };
    let (qb, kc, vc) = (&t[n - 3], &t[n - 2], &t[n - 1]);
    let gq = nh / nkv;
    let [_, cap, nb, ..] = kc.size;
    let nch = qb.size[2] / nkv;
    let l = rc.size[1];
    let [st, coff, s_nch, s_c, s_nkv, s_gq, s_nv, s_rv, ring] = s else { return false };
    let v_ok = v.is_none_or(|v| shaped(v, &[nkv * dh, tq], true));
    v_ok
        && shaped(q, &[nh * dh, tq], true)
        && shaped(k, &[nkv * dh, tq], true)
        && shaped(qn, &[dh], false)
        && shaped(kn, &[dh], false)
        && shaped(rc, &[128 * rv, l], false)
        && shaped(rs, &[128 * rv, l], false)
        && shaped(cur, &[1], false)
        && nch >= 1
        && shaped(qb, &[dh, gq * tq, nkv * nch], false)
        && cap.is_multiple_of(128)
        && nb.is_multiple_of(nkv)
        && shaped(kc, &[dh, cap, nb], false)
        && shaped(vc, &[dh, cap, nb], false)
        && (*ring == 0 || (*ring == 1 && cap.is_power_of_two() && nb == nkv))
        && [*st, *s_nch, *s_c, *s_nkv, *s_gq, *s_nv, *s_rv] == [tq, nch, cap, nkv, gq, dh / 128, rv]
        && *coff as i32 <= 0
        && apart(t, n - 3)
        && grid(sp, [nh + nkv, 1])
}

fn prep(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(t.len() == 11 && prep_common(t, s, sp, t.get(2), false))
}

fn prepk(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(t.len() == 10 && prep_common(t, s, sp, None, false))
}

/// The front end of a block drafter's layer: [`prep`] into a ring, also for heads of 128 channels.
fn prepv(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(t.len() == 11 && s.last() == Some(&1) && prep_common(t, s, sp, t.get(2), true))
}

// TODO(rusty-bends-overhaul): ga_kv writes slot (cursor + coff + t) & (C - 1) of the rings {dh, C, nkv} for the
// rows t < T <= C of k and v {nkv dh, T}, and no other byte.
fn context_kv(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([k, v, kn, rc, rs, cur, kc, vc], &[st, coff, s_c, s_nkv, s_nv, s_rv, ring]) = (t, s) else { return Err(PacketError::Job) };
    let ([dh, ..], [width, n, ..], [_, cap, nkv, ..], [lanes, l, ..]) = (kn.size, k.size, kc.size, rc.size);
    ok((heads(dh) || dh == 128)
        && nkv > 0
        && dh.checked_mul(nkv) == Some(width)
        && [k, v].iter().all(|x| shaped(x, &[width, n], true))
        && shaped(kn, &[dh], false)
        && [rc, rs].iter().all(|x| shaped(x, &[128 * s_rv, l], false))
        && lanes == 128 * s_rv
        && (1..=(dh / 256).max(1)).contains(&s_rv)
        && shaped(cur, &[1], false)
        && [kc, vc].iter().all(|x| shaped(x, &[dh, cap, nkv], false))
        && cap.is_power_of_two()
        && cap.is_multiple_of(128)
        && n <= cap
        && ring == 1
        && coff as i32 <= 0
        && [st, s_c, s_nkv, s_nv] == [n, cap, nkv, dh / 128]
        && apart(t, 6)
        && grid(sp, [nkv, 1]))
}

// TODO(rusty-bends-overhaul): ga_qprep writes qb {dh, gq T, nkv nch} whole from q {nh dh, T}.
fn qprep(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    if t.len() != 6 {
        return Err(PacketError::Job);
    }
    let (q, qn, rc, rs, cur, qb) = (&t[0], &t[1], &t[2], &t[3], &t[4], &t[5]);
    let dh = qn.size[0];
    let [_, rows_b, nb, ..] = qb.size;
    let [st, coff, s_nch, s_nkv, s_gq, s_nv, s_rv, same] = s else { return Err(PacketError::Job) };
    let tq = q.size[1];
    let nh = q.size[0] / dh.max(1);
    let rv = rc.size[0] / 128;
    let l = rc.size[1];
    ok(heads(dh)
        && q.size[0] == nh * dh
        && *s_nkv > 0
        && nh.is_multiple_of(*s_nkv)
        && *s_gq == nh / s_nkv
        && rows_b == s_gq * tq
        && nb == s_nkv * s_nch
        && *s_nch >= 1
        && [*st, *s_nv, *s_rv] == [tq, dh / 128, rv]
        && rv >= 1
        && rv <= dh / 256
        && *same <= 1
        && *coff as i32 <= 0
        && shaped(q, &[nh * dh, tq], true)
        && shaped(qn, &[dh], false)
        && shaped(rc, &[128 * rv, l], false)
        && shaped(rs, &[128 * rv, l], false)
        && shaped(cur, &[1], false)
        && shaped(qb, &[dh, rows_b, nb], false)
        && apart(t, 5)
        && grid(sp, [nh, 1]))
}

// TODO(rusty-bends-overhaul): ga_softmax_ring writes every slot of P {RING, R, G} and every
// row's statistics; RING is a power of two, a multiple of 256, at most 4096. Every slot a row sees lies in
// the pieces its box reads, in ascending order, and every other slot adds 0 to the row's sums.
fn soft_ring(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(t.len() == 4 && ring_softmax(t, s, sp))
}

/// The ring softmax that also reads, by row, how many positions after its own the row attends.
fn soft_ringx(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ext = s.first().is_some_and(|&n| t.get(2).is_some_and(|e| shaped(e, &[n], false)));
    ok(t.len() == 5 && ext && ring_softmax(t, s, sp))
}

/// Scores and the cursor first, weights and statistics last.
fn ring_softmax(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> bool {
    let ([st, coff, w, mode], Some(out)) = (s, t.len().checked_sub(2).filter(|&n| n >= 2)) else { return false };
    let [ring, r, g, ..] = t[0].size;
    ring.is_power_of_two()
        && ring.is_multiple_of(256)
        && ring <= 4096
        && *st > 0
        && r.is_multiple_of(*st)
        && *w > 0
        && *w <= ring
        && *mode <= 1
        && *coff as i32 <= 0
        && shaped(&t[0], &[ring, r, g], false)
        && shaped(&t[1], &[1], false)
        && shaped(&t[out], &[ring, r, g], false)
        && shaped(&t[out + 1], &[64, 2, r, g], false)
        && apart(t, out)
        && grid(sp, [r * g, 1])
}

// TODO(rusty-bends-overhaul): attn_softmax_chunk writes every column of P {C, R, B} and every
// (row, batch) statistic, one point per (row, batch); C is a multiple of 512 up to 4096, B a
// multiple of nch, and batch b holds the keys from pbase + (b / (B / nch)) C.
fn soft_chunk(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [c, r, b, ..] = t.first().ok_or(PacketError::Job)?.size;
    let [st, nch, s_c, coff, mode, pbase] = s else { return Err(PacketError::Job) };
    ok(t.len() == 4
        && c.is_multiple_of(512)
        && c <= 4096
        && *s_c == c
        && *nch >= 1
        && b.is_multiple_of(*nch)
        && *st > 0
        && r.is_multiple_of(*st)
        && *mode <= 1
        && *coff == 0
        && pbase.is_multiple_of(c)
        && shaped(&t[0], &[c, r, b], false)
        && shaped(&t[1], &[1], false)
        && shaped(&t[2], &[c, r, b], false)
        && shaped(&t[3], &[64, 2, r, b], false)
        && apart(t, 2)
        && grid(sp, [r, b]))
}

// TODO(rusty-bends-overhaul): ga_core reads nch chunk-major partials and statistics of each
// (row hl T + t, group g) and writes channels [dh h, dh (h + 1)) of row t of core {dh gq G, T},
// h = gq g + hl: every head of every row once.
fn core(t: &[Tensor], s: &[u32], sp: &IndexSpace, dh: u32) -> std::result::Result<(), PacketError> {
    let [nch, st, gq, g] = s else { return Err(PacketError::Job) };
    let r = gq * st;
    ok(t.len() == 3
        && *nch >= 1
        && *st > 0
        && *gq > 0
        && *g > 0
        && shaped(&t[0], &[dh, r, g * nch], false)
        && shaped(&t[1], &[64, 2, r, g * nch], false)
        && shaped(&t[2], &[dh * gq * g, *st], false)
        && apart(t, 2)
        && grid(sp, [r, *g]))
}

fn core2(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    core(t, s, sp, 128)
}

// TODO(rusty-bends-overhaul): mg_swiglu maps every 256-element block of g, u {F, T} once into a row as wide.
fn swiglu(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(s == [0])?;
    gelu(t, &[], sp)
}

/// Flat views of `n` elements, a point every 128.
fn flat(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let n = t.first().ok_or(PacketError::Job)?.size[0];
    ok(s.is_empty() && n > 0 && n.is_multiple_of(128) && t.iter().all(|x| shaped(x, &[n], false)) && apart(t, t.len() - 1) && grid(sp, [n / 128, 1]))
}

fn add(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(t.len() == 3)?;
    flat(t, s, sp)
}

fn widen(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(t.len() == 2)?;
    flat(t, s, sp)
}

/// A launch of the drafter's kernel `guid` over views of `ranks` axes, as [`df::launch`] derives it from
/// their sizes; operand `pitched` may have rows further apart than they are long.
fn drafter(guid: &str, params: &[u32], ranks: &[usize], pitched: Option<usize>, t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(t.len() == ranks.len())?;
    let dims: Vec<&[u32]> = t.iter().zip(ranks).map(|(x, &n)| &x.size[..n]).collect();
    let want = df::launch(guid, params, &dims).ok_or(PacketError::Job)?;
    let first = want.ops.iter().take_while(|o| matches!(o, Input(_))).count();
    ok(want.scalars == s && grid(sp, [want.points, 1]) && apart(t, first) && t.iter().zip(&dims).enumerate().all(|(i, (x, d))| shaped(x, d, pitched == Some(i))))
}

fn convb(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    drafter("gaudium_df_convb", s.get(1..).ok_or(PacketError::Job)?, &[2; 4], Some(1), t, s, sp)
}

fn topk1(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    drafter("gaudium_df_topk1", &[], &[2, 3, 3], None, t, s, sp)
}

fn topk2(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    drafter("gaudium_df_topk2", &[], &[3, 3, 2, 2], None, t, s, sp)
}

fn score(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    drafter("gaudium_df_score", &[], &[2, 2, 2, 2, 2, 1, 3], None, t, s, sp)
}

fn walk(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    drafter("gaudium_df_walk", &[], &[3, 2, 1, 1, 1], None, t, s, sp)
}

fn next(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    drafter("gaudium_df_next", s, &[2, 1, 1, 1, 1, 1], None, t, s, sp)
}

fn core4(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    core(t, s, sp, 256)
}

fn core8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    core(t, s, sp, 512)
}

// TODO(rusty-bends-overhaul): ga_resnorm reads row p < P of x, res {C, P} and the weights {N},
// keeps the row's N <= 6144 sums in its 48 local vectors and writes row p of sum and y whole.
/// `x, w1, res, (ls), w2 -> sum, y`: dense rows of `c` padded channels, weights of the `n` real.
fn resnorm_common(t: &[Tensor], s: &[u32], sp: &IndexSpace, scaled: bool) -> bool {
    let ins = 4 + usize::from(scaled);
    if t.len() != ins + 2 || s.len() != 1 {
        return false;
    }
    let ([c, p, ..], n) = (t[0].size, t[1].size[0]);
    c.is_multiple_of(128)
        && n.is_multiple_of(128)
        && (1..=c.min(6144)).contains(&n)
        && [0, 2, ins, ins + 1].iter().all(|&i| shaped(&t[i], &[c, p], false))
        && [1, ins - 1].iter().all(|&i| shaped(&t[i], &[n], false))
        && (!scaled || shaped(&t[3], &[c], false))
        && apart(t, ins)
        && grid(sp, [p, 1])
}

fn resnorm(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(resnorm_common(t, s, sp, false))
}

fn resnorms(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(resnorm_common(t, s, sp, true))
}

// TODO(rusty-bends-overhaul): ga_gelu maps every 256-element block of g, u {F, T} once.
fn gelu(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [f, n, ..] = t.first().ok_or(PacketError::Job)?.size;
    ok(t.len() == 3
        && s.is_empty()
        && f.is_multiple_of(256)
        && t.iter().all(|x| shaped(x, &[f, n], false))
        && apart(t, 2)
        && grid(sp, [f / 256, n]))
}

// TODO(rusty-bends-overhaul): ga_softcap maps every 256-element block of x {V, T} once.
fn softcap(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [v, n, ..] = t.first().ok_or(PacketError::Job)?.size;
    ok(t.len() == 2
        && s.len() == 1
        && v.is_multiple_of(256)
        && t.iter().all(|x| shaped(x, &[v, n], false))
        && apart(t, 1)
        && grid(sp, [v / 256, n]))
}

// TODO(rusty-bends-overhaul): ga_softcap_ban writes what ga_softcap writes, and masks only ids of
// its runs, each at most BAN_MAX ids inside the row.
fn softcap_ban(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let (Some((cap, runs)), Some(x)) = (s.split_first(), t.first()) else { return Err(PacketError::Job) };
    softcap(t, &[*cap], sp)?;
    let (runs, rest) = runs.as_chunks::<2>();
    ok(runs.len() == BAN_RUNS && rest.is_empty() && runs.iter().all(|&[first, n]| n <= BAN_MAX && first.checked_add(n).is_some_and(|end| end <= x.size[0])))
}

// TODO(rusty-bends-overhaul): ga_argmax scans column t < T of x {V, T}, V < 2^24, and writes
// idx[t] (the lowest index achieving the finite maximum, or 0 if any element in 0..V is non-finite).
fn argmax(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [v, n, ..] = t.first().ok_or(PacketError::Job)?.size;
    ok(t.len() == 2
        && s.is_empty()
        && v < (1 << 24)
        && v.is_multiple_of(128)
        && shaped(&t[0], &[v, n], false)
        && shaped(&t[1], &[1, n], false)
        && apart(t, 1)
        && grid(sp, [n, 1]))
}

// TODO(rusty-bends-overhaul): direct_chscale owns one 128-channel interval of x, y {C, T} per
// point and reads s {C}.
fn chscale(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [c, n, ..] = t.first().ok_or(PacketError::Job)?.size;
    ok(t.len() == 3
        && s == [n]
        && c.is_multiple_of(128)
        && shaped(&t[0], &[c, n], false)
        && shaped(&t[1], &[c], false)
        && shaped(&t[2], &[c, n], false)
        && apart(t, 2)
        && grid(sp, [c / 128, 1]))
}

// TODO(rusty-bends-overhaul): direct_df_embed writes row r < T of rows {C, T} from row ids[r]
// of table {C, V}, or zeros for an id outside the table.
fn embed(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [c, v, ..] = t.first().ok_or(PacketError::Job)?.size;
    let n = t.get(1).ok_or(PacketError::Job)?.size[0];
    ok(t.len() == 3
        && s.is_empty()
        && c.is_multiple_of(128)
        && shaped(&t[0], &[c, v], false)
        && shaped(&t[1], &[n], false)
        && shaped(&t[2], &[c, n], false)
        && apart(t, 2)
        && grid(sp, [n, 1]))
}

// TODO(rusty-bends-overhaul): ga_ple writes row t < T of layer l < L of out {D, T, L} once, from
// block l of row t of proj {D L, T} and of row ids[t] of the table, whose halves {D L, V0} and
// {D L, V1} follow each other; an id outside the table loads nothing of it.
fn ple(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [proj, w, lo, hi, ids, out] = t else { return Err(PacketError::Job) };
    let ([d, ..], [_, n, layers, ..]) = (w.size, out.size);
    let width = d.checked_mul(layers).ok_or(PacketError::Job)?;
    ok(s.len() == 4
        && s[1..].iter().all(|&x| x <= 0xffff)
        && d.is_multiple_of(128)
        && shaped(proj, &[width, n], false)
        && shaped(w, &[d], false)
        && [lo, hi].iter().all(|x| shaped(x, &[width, x.size[1]], false))
        && hi.buffer.address() == lo.buffer.address() + lo.buffer.bytes()
        && lo.size[1].checked_add(hi.size[1]).is_some_and(|v| v <= i32::MAX as u32)
        && shaped(ids, &[1, n], true)
        && shaped(out, &[d, n, layers], false)
        && apart(t, 5)
        && grid(sp, [n, layers]))
}

// ---------------------------------------------------------------------------------------------
// Launches
// ---------------------------------------------------------------------------------------------

/// The staged kernels of one session, with a launch per kernel.
/// Where a program's launches are bound: on a session, or on the host against the buffers a
/// session would own ([`Kernels::host`]).
#[derive(Clone, Copy)]
pub(crate) enum Bind<'a, 'b> {
    Card(&'a DagBinder<'b>),
    // Built only by the host check of the tests (`runtime::host_check`).
    #[cfg_attr(not(test), allow(dead_code))]
    Host(&'a [Span]),
}

enum Table<'k> {
    Card(TableKernels<'k>),
    #[cfg_attr(not(test), allow(dead_code))]
    Host { code: Vec<Authenticated<'k>>, owned: Vec<Span>, text: Span },
    /// No kernel files: each launch is checked against its contract and written down.
    #[cfg(test)]
    Dry(std::cell::RefCell<Vec<String>>),
}

pub(crate) struct Kernels<'k> {
    table: Table<'k>,
}

/// Which positions the rows of a pass stand at and attend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sight {
    /// Row `t` stands at `cursor + t` and attends the positions up to its own.
    Causal,
    /// Every row stands at the cursor and attends the positions below it: a drafter's pass.
    Below,
}

/// The query half of a front end, for a layer that reads another layer's keys.
pub(crate) struct Query {
    /// q `{nh dh, t}`.
    pub(crate) q: Tensor,
    pub(crate) qn: Span,
    pub(crate) rope: (Span, Span),
    pub(crate) cursor: Span,
    pub(crate) qb: Span,
    pub(crate) dh: u32,
    pub(crate) nkv: u32,
    pub(crate) rv: u32,
    pub(crate) positions: u32,
    /// The K/V scale table of a layer whose cache holds FP8.
    pub(crate) kv8: Option<Span>,
}

/// A front end's launch: the rows of the pass, the caches, the positions.
pub(crate) struct Front {
    /// q `{nh dh, t}`, k and v `{nkv dh, t}` row views (v absent: the k_eq_v build).
    pub(crate) q: Tensor,
    pub(crate) k: Tensor,
    pub(crate) v: Option<Tensor>,
    pub(crate) qn: Span,
    pub(crate) kn: Span,
    pub(crate) rope: (Span, Span),
    pub(crate) cursor: Span,
    pub(crate) qb: Span,
    pub(crate) kc: Span,
    pub(crate) vc: Span,
    pub(crate) dh: u32,
    pub(crate) nkv: u32,
    /// Slots of a ring, or positions of one chunk.
    pub(crate) cap: u32,
    /// Batches of the caches: `nkv` for a ring, `nkv chunks` for a global cache.
    pub(crate) batches: u32,
    pub(crate) ring: bool,
    pub(crate) rv: u32,
    pub(crate) positions: u32,
    /// The K/V scale table of a layer whose cache holds FP8.
    pub(crate) kv8: Option<Span>,
    /// The values as they are, without a norm: a block drafter's layer.
    pub(crate) raw: bool,
}

/// Adds a layer's K/V scale table to a launch's inputs, if its cache holds FP8. Returns the format of
/// the outputs behind it.
fn kv8_table(t: &mut Vec<Tensor>, table: Option<Span>) -> Result<Element> {
    let Some(table) = table else { return Ok(Bf16) };
    t.push(dense(table, F32, &[KV8_TABLE_LEN as u32])?);
    Ok(Fp8_143)
}

impl<'k> Kernels<'k> {
    /// The table as staged in a session.
    pub(crate) fn card(table: TableKernels<'k>) -> Self {
        Self { table: Table::Card(table) }
    }

    /// Bind the real launch contracts to the planned buffers and a separate kernel window.
    #[cfg(test)]
    pub(crate) fn host(files: Option<&'k crate::engine::direct_abi::TableTexts>, data: &[Span], text: Span) -> Result<Self> {
        let code = crate::engine::direct_abi::host_table(&KERNELS, files)?;
        let mut owned = data.to_vec();
        owned.push(text);
        Ok(Self { table: Table::Host { code, owned, text } })
    }

    /// The table without its kernel files. A copy stands in for each launch.
    #[cfg(test)]
    pub(crate) fn dry() -> Self {
        Self { table: Table::Dry(Default::default()) }
    }

    /// The launches written down since the last call.
    #[cfg(test)]
    pub(crate) fn launches(&self) -> Vec<String> {
        match &self.table {
            Table::Dry(all) => all.take(),
            _ => Vec::new(),
        }
    }

    fn go(&self, b: Bind<'_, '_>, k: K, t: &[Tensor], s: &[u32], g: [u32; 2]) -> Result<Operation> {
        #[cfg(test)]
        if let Table::Dry(all) = &self.table {
            let def = &KERNELS[k as usize];
            if (t.len(), s.len()) != (def.operands.len(), def.scalars) {
                return Err(format!("{}: {} operands, {} scalars", def.file, t.len(), s.len()).into());
            }
            // (the session's binding refuses a longer view)
            let elements = |t: &Tensor, o| match o {
                &(Input(el) | Output(el)) => t.buffer.bytes() / el.bytes(),
            };
            if t.iter().zip(def.operands).any(|(t, o)| elements(t, o) > i32::MAX as u64) {
                return Err(format!("{}: a view of 2^31 elements or more", def.file).into());
            }
            (def.validate)(t, s, &space(g)).map_err(|e| format!("{}: {e}", def.file))?;
            all.borrow_mut().push(format!("{} {t:?} {s:?} {g:?}", def.file));
            let line = |at: u64| Ok::<_, Box<dyn std::error::Error>>(g2cf_exec::arena::Arena::hbm(at, 4096)?.backing().subspan(0, 128)?);
            let from = t[0].buffer.address() & !4095;
            return Ok(Operation::Edma(g2cf_exec::packets::dag::EdmaTransfer::linear(line(from)?, line(from ^ (1 << 38))?, 128, Bf16)?));
        }
        let launch = match (b, &self.table) {
            (Bind::Card(b), Table::Card(table)) => table.launch_tensors(b, k as usize, t, s, space(g))?,
            (Bind::Host(_), Table::Host { code, owned, text }) => code[k as usize]
                .launch(owned, *text, t, s, space(g), Cache::Prefetch)
                .map_err(|e| format!("bind {}: {e}", KERNELS[k as usize].file))?,
            _ => return Err("a launch bound apart from its kernels".into()),
        };
        Ok(Operation::Tpc(launch))
    }

    /// `y = rmsnorm(x) w` over the first `c` channels of `n` dense rows of `pitch` channels; the
    /// rest of each row of `y` is written zero. With `cast`, `y` is FP8.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn norm(&self, b: Bind<'_, '_>, x: Span, w: Span, y: Span, c: u32, n: u32, pitch: u32, cast: Option<Cast>) -> Result<Operation> {
        let (x, w) = (dense(x, Bf16, &[pitch, n])?, dense(w, Bf16, &[c])?);
        self.cast(b, [K::Norm, K::Norm8], &[x, w], &[], (y, &[pitch, n]), &[EPS_BITS], cast, [n, 1])
    }

    /// Launches `k[0]`, or `k[1]` whose last output `out` is FP8 cast by `cast`: `ins`, the scale
    /// table if any, `mid`, `out`; the slot follows the other scalars.
    #[allow(clippy::too_many_arguments)]
    fn cast(&self, b: Bind<'_, '_>, k: [K; 2], ins: &[Tensor], mid: &[Tensor], (out, dims): (Span, &[u32]), s: &[u32], cast: Option<Cast>, g: [u32; 2]) -> Result<Operation> {
        let (mut t, mut s) = (ins.to_vec(), s.to_vec());
        if let Some(c) = cast {
            t.push(dense(c.table, F32, &[64])?);
            s.push(c.slot);
        }
        t.extend(mid);
        t.push(dense(out, if cast.is_some() { Fp8_143 } else { Bf16 }, dims)?);
        self.go(b, k[usize::from(cast.is_some())], &t, &s, g)
    }

    /// The attention front end of `n` rows at positions `cursor + coff + row`.
    pub(crate) fn front(&self, b: Bind<'_, '_>, f: &Front, n: u32, coff: i32) -> Result<Operation> {
        let nh = f.q.size[0] / f.dh;
        let gq = nh / f.nkv;
        let rope = |s| dense(s, F32, &[128 * f.rv, f.positions]);
        let mut t = vec![f.q, f.k];
        t.extend(f.v);
        t.extend([
            dense(f.qn, F32, &[f.dh])?,
            dense(f.kn, F32, &[f.dh])?,
            rope(f.rope.0)?,
            rope(f.rope.1)?,
            dense(f.cursor, I32, &[1])?,
        ]);
        let el = kv8_table(&mut t, f.kv8)?;
        t.extend([dense(f.qb, el, &[f.dh, gq * n, f.nkv])?, dense(f.kc, el, &[f.dh, f.cap, f.batches])?, dense(f.vc, el, &[f.dh, f.cap, f.batches])?]);
        let s = [n, coff as u32, 1, f.cap, f.nkv, gq, f.dh / 128, f.rv, u32::from(f.ring)];
        let k = match (f.v.is_some(), f.kv8.is_some()) {
            (true, false) if f.raw => K::PrepV,
            _ if f.raw => return Err("a drafter's front end without values of its own, or over FP8 K/V".into()),
            (true, false) => K::Prep,
            (false, false) => K::PrepK,
            (true, true) => K::PrepKv8,
            (false, true) => K::PrepKKv8,
        };
        self.go(b, k, &t, &s, [nh + f.nkv, 1])
    }

    /// The query blocks of `n` rows of a layer without keys of its own.
    pub(crate) fn query(&self, b: Bind<'_, '_>, f: &Query, n: u32, sight: Sight) -> Result<Operation> {
        let nh = f.q.size[0] / f.dh;
        let gq = nh / f.nkv;
        let rope = |s| dense(s, F32, &[128 * f.rv, f.positions]);
        let mut t = vec![f.q, dense(f.qn, F32, &[f.dh])?, rope(f.rope.0)?, rope(f.rope.1)?, dense(f.cursor, I32, &[1])?];
        let el = kv8_table(&mut t, f.kv8)?;
        t.push(dense(f.qb, el, &[f.dh, gq * n, f.nkv])?);
        let s = [n, 0, 1, f.nkv, gq, f.dh / 128, f.rv, u32::from(sight == Sight::Below)];
        self.go(b, if f.kv8.is_some() { K::QPrepKv8 } else { K::QPrep }, &t, &s, [nh, 1])
    }

    /// Masked softmax of `r` rows per group over a sliding ring of `ring` slots, `window` positions
    /// back; with `ext`, row `t` of the pass also attends the `ext[t]` positions after its own.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn soft_ring(&self, b: Bind<'_, '_>, [sc, cur, p, st]: [Span; 4], ext: Option<Span>, ring: u32, r: u32, g: u32, n: u32, window: u32, sight: Sight) -> Result<Operation> {
        let mut t = vec![dense(sc, F32, &[ring, r, g])?, dense(cur, I32, &[1])?];
        if let Some(ext) = ext {
            t.push(dense(ext, I32, &[n])?);
        }
        t.extend([dense(p, Bf16, &[ring, r, g])?, dense(st, F32, &[64, 2, r, g])?]);
        let k = if ext.is_some() { K::SoftRingX } else { K::SoftRing };
        // Below the cursor the window counts the positions seen, not the row's own among them.
        let (window, below) = if sight == Sight::Below { (window + 1, 1) } else { (window, 0) };
        self.go(b, k, &t, &[n, 0, window, below], [r * g, 1])
    }

    /// Masked softmax of `r` rows per group over `nch` chunks of `c` positions from `first`. With a
    /// K/V scale table the scores are the bf16 sums of FP8 rows, and the weights and statistics carry
    /// its multipliers, which cancel in the merge.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn soft_chunk(&self, b: Bind<'_, '_>, [sc, cur, p, st]: [Span; 4], c: u32, r: u32, g: u32, n: u32, first: u32, nch: u32, sight: Sight, kv8: Option<Span>) -> Result<Operation> {
        let mut t = vec![dense(sc, if kv8.is_some() { Bf16 } else { F32 }, &[c, r, g * nch])?, dense(cur, I32, &[1])?];
        let el = kv8_table(&mut t, kv8)?;
        t.extend([dense(p, el, &[c, r, g * nch])?, dense(st, F32, &[64, 2, r, g * nch])?]);
        let below = u32::from(sight == Sight::Below);
        if kv8.is_some() {
            return self.go(b, K::SoftChunkKv8, &t, &[n, nch, below.wrapping_neg(), first], [r, g * nch]);
        }
        self.go(b, K::SoftChunk, &t, &[n, nch, c, 0, below, first], [r, g * nch])
    }

    /// `b` chunks of `c` rows of FP8 values, `dh` channels each, in halves of 256 channels.
    pub(crate) fn halves(&self, bind: Bind<'_, '_>, v: Span, out: Span, dh: u32, c: u32, b: u32) -> Result<Operation> {
        let h = dh / 256;
        self.go(bind, K::Halves, &[dense(v, Fp8_143, &[dh, c, b])?, dense(out, Fp8_143, &[256, c, h * b])?], &[h], [c / 64, b])
    }

    /// The merge of `nch` chunk-major partials of `g` groups of `gq n` rows of width `dh` into
    /// `n` rows of `gq g dh` channels (FP8 with `cast`). `merge`: what made them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn core(&self, b: Bind<'_, '_>, part: Span, st: Span, core: Span, dh: u32, gq: u32, n: u32, g: u32, nch: u32, merge: Merge, cast: Option<Cast>) -> Result<Operation> {
        let r = gq * n;
        let halves = if merge == Merge::Halves { dh / 256 } else { 1 };
        let t = [dense(part, F32, &[dh / halves, r, g * nch * halves])?, dense(st, F32, &[64, 2, r, g * nch])?];
        let k = match (dh, merge) {
            (512, Merge::Plain) => [K::Core8, K::Core8x8],
            (512, Merge::Octaves) => [K::Core8Oct, K::Core8Octx8],
            (512, Merge::Halves) => [K::Core8Half, K::Core8Halfx8],
            (128, Merge::Plain) if cast.is_none() => [K::Core2; 2],
            (256, Merge::Plain) => [K::Core4, K::Core4x8],
            _ => return Err(format!("no such merge for heads of {dh} channels").into()),
        };
        self.cast(b, k, &t, &[], (core, &[dh * gq * g, n]), &[nch, n, gq, g], cast, [r, g])
    }

    /// The end of a sublayer and the next one's input norm, over the first `c` channels of `n`
    /// rows of `pitch`: `sum = (res + rmsnorm(x) w1) [ls]`, `y = rmsnorm(sum) w2` (FP8 with `cast`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resnorm(&self, b: Bind<'_, '_>, [x, w1, res, w2]: [Span; 4], ls: Option<Span>, [sum, y]: [Span; 2], [c, n, pitch]: [u32; 3], cast: Option<Cast>) -> Result<Operation> {
        let (rows, w) = (|s| dense(s, Bf16, &[pitch, n]), |s| dense(s, Bf16, &[c]));
        let mut t = vec![rows(x)?, w(w1)?, rows(res)?];
        if let Some(ls) = ls {
            t.push(dense(ls, Bf16, &[pitch])?);
        }
        t.push(w(w2)?);
        let k = if ls.is_some() { [K::ResNormS, K::ResNormS8] } else { [K::ResNorm, K::ResNorm8] };
        self.cast(b, k, &t, &[rows(sum)?], (y, &[pitch, n]), &[EPS_BITS], cast, [n, 1])
    }

    /// `m = gelu(g) u`. With a scale `table` the factors on `g` and `u` cancel and `m` is FP8.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gelu(&self, b: Bind<'_, '_>, g: Span, u: Span, m: Span, f: u32, n: u32, table: Option<Span>) -> Result<Operation> {
        let t = [dense(g, Bf16, &[f, n])?, dense(u, Bf16, &[f, n])?];
        let s = if table.is_some() { &[sidx::MLP_GATE][..] } else { &[] };
        let cast = table.map(|table| Cast { table, slot: sidx::ACT });
        self.cast(b, [K::Gelu, K::Gelu8], &t, &[], (m, &[f, n]), s, cast, [f / 256, n])
    }

    /// The soft cap of `n` rows of logits. The ids of `bans` (first id and count of each run) get
    /// the lowest finite value.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn softcap(&self, b: Bind<'_, '_>, x: Span, y: Span, v: u32, n: u32, cap: f32, bans: &[[u32; 2]]) -> Result<Operation> {
        let t = [dense(x, Bf16, &[v, n])?, dense(y, Bf16, &[v, n])?];
        if bans.is_empty() {
            return self.go(b, K::SoftCap, &t, &[cap.to_bits()], [v / 256, n]);
        }
        if bans.len() > BAN_RUNS {
            return Err(format!("{} runs of suppressed tokens", bans.len()).into());
        }
        let mut s = [0; 1 + 2 * BAN_RUNS];
        s[0] = cap.to_bits();
        s[1..].as_chunks_mut::<2>().0[..bans.len()].copy_from_slice(bans);
        self.go(b, K::SoftCapBan, &t, &s, [v / 256, n])
    }

    pub(crate) fn argmax(&self, b: Bind<'_, '_>, x: Span, idx: Span, v: u32, n: u32) -> Result<Operation> {
        let t = [dense(x, Bf16, &[v, n])?, dense(idx, I32, &[1, n])?];
        self.go(b, K::Argmax, &t, &[], [n, 1])
    }

    /// `y = x s` per channel over `n` rows of `c` channels.
    pub(crate) fn chscale(&self, b: Bind<'_, '_>, x: Span, s: Span, y: Span, c: u32, n: u32) -> Result<Operation> {
        let t = [dense(x, Bf16, &[c, n])?, dense(s, Bf16, &[c])?, dense(y, Bf16, &[c, n])?];
        self.go(b, K::ChScale, &t, &[n], [c / 128, 1])
    }

    /// The per-layer inputs `[layers][n][d]` of `n` rows: each layer's block of the projection
    /// `proj [n][layers d]`, normed by `w`, and of the token's row of `table [v][layers d]`. `ids`:
    /// the tokens, `pitch` words apart. `scales`: bf16 factors of the projection, the table and the
    /// sum ([`crate::engine::gemma4_packer::ple_scales`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ple(&self, b: Bind<'_, '_>, [proj, w, table, ids, out]: [Span; 5], [d, layers, v, n]: [u32; 4], pitch: u32, scales: [u16; 3]) -> Result<Operation> {
        // A view holds less than 2^31 elements: the table goes in as its two halves.
        let (half, row) = (v / 2, u64::from(d * layers) * 2);
        let from = |first: u32, n: u32| -> Result<Tensor> { dense(table.subspan(u64::from(first) * row, u64::from(n) * row)?, Bf16, &[d * layers, n]) };
        let t = [
            dense(proj, Bf16, &[d * layers, n])?,
            dense(w, Bf16, &[d])?,
            from(0, half)?,
            from(half, v - half)?,
            rows(ids, I32, 1, n, pitch)?,
            dense(out, Bf16, &[d, n, layers])?,
        ];
        let [ps, ts, mix] = scales.map(u32::from);
        self.go(b, K::Ple, &t, &[EPS_BITS, ps, ts, mix], [n, layers])
    }

    /// Row `ids[r]` of `table {c, v}` to row `r < n` of `rows`.
    pub(crate) fn embed(&self, b: Bind<'_, '_>, table: Span, ids: Span, out: Span, c: u32, v: u32, n: u32) -> Result<Operation> {
        let t = [dense(table, Bf16, &[c, v])?, dense(ids, I32, &[n])?, dense(out, Bf16, &[c, n])?];
        self.go(b, K::Embed, &t, &[], [n, 1])
    }

    /// The keys and values of `n` context rows of a block drafter's layer at positions `cursor + row` of
    /// its rings `{dh, ring, nkv}`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn context_kv(&self, b: Bind<'_, '_>, [k, v]: [Tensor; 2], kn: Span, rope: (Span, Span), positions: u32, cursor: Span, rings: [Span; 2], [dh, ring, nkv, rv]: [u32; 4]) -> Result<Operation> {
        let table = |s| dense(s, F32, &[128 * rv, positions]);
        let to = |s| dense(s, Bf16, &[dh, ring, nkv]);
        let t = [k, v, dense(kn, F32, &[dh])?, table(rope.0)?, table(rope.1)?, dense(cursor, I32, &[1])?, to(rings[0])?, to(rings[1])?];
        self.go(b, K::ContextKv, &t, &[k.size[1], 0, ring, nkv, dh / 128, rv, 1], [nkv, 1])
    }

    /// `m = silu(g) u` over `n` rows of `f` channels.
    pub(crate) fn swiglu(&self, b: Bind<'_, '_>, [g, u, m]: [Span; 3], f: u32, n: u32) -> Result<Operation> {
        let rows = |s| dense(s, Bf16, &[f, n]);
        self.go(b, K::SwiGlu, &[rows(g)?, rows(u)?, rows(m)?], &[0], [f / 256, n])
    }

    /// `sum = x + y` over `n` bf16 elements.
    pub(crate) fn add(&self, b: Bind<'_, '_>, [x, y, sum]: [Span; 3], n: u32) -> Result<Operation> {
        self.go(b, K::Add, &[dense(x, Bf16, &[n])?, dense(y, Bf16, &[n])?, dense(sum, Bf16, &[n])?], &[], [n / 128, 1])
    }

    /// `y = x`, `n` bf16 elements as f32.
    pub(crate) fn widen(&self, b: Bind<'_, '_>, x: Span, y: Span, n: u32) -> Result<Operation> {
        self.go(b, K::Widen, &[dense(x, Bf16, &[n])?, dense(y, F32, &[n])?], &[], [n / 128, 1])
    }

    /// One side of a DFlash2 convolution of `h` channels over `n` rows, blocks of `block` rows of their own:
    /// `coef` holds the `h / 4` coefficients of each row, `pitch` apart.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv(&self, b: Bind<'_, '_>, [x, coef, base, y]: [Span; 4], side: u32, [h, n, block, pitch]: [u32; 4]) -> Result<Operation> {
        let t = [dense(x, Bf16, &[h, n])?, rows(coef, F32, h / 4, n, pitch)?, dense(base, F32, &[h, 2])?, dense(y, Bf16, &[h, n])?];
        self.go(b, K::ConvB, &t, &[n, side * (h / 8), h / 16, block], [h / 128, 1])
    }

    /// The best 16 of each of [`PARTS`] parts of `n` rows of `v` logits, then of each row: `parts` holds
    /// the values and ids between the two launches, `best` the ids and scores `{16, n}` behind them.
    pub(crate) fn topk(&self, b: Bind<'_, '_>, logits: Span, parts: [Span; 2], best: [Span; 2], v: u32, n: u32) -> Result<[Operation; 2]> {
        let between = [dense(parts[0], F32, &[64, PARTS, n])?, dense(parts[1], I32, &[64, PARTS, n])?];
        let first = self.go(b, K::TopK1, &[dense(logits, Bf16, &[v, n])?, between[0], between[1]], &[PARTS, v / 128], [PARTS * n, 1])?;
        let t = [between[0], between[1], dense(best[0], I32, &[16, n])?, dense(best[1], F32, &[16, n])?];
        Ok([first, self.go(b, K::TopK2, &t, &[PARTS], [n, 1])?])
    }

    /// How well each candidate of the `n` rows of a block follows each of the row before.
    /// `[ids, scores, projection, before, after, tokens]`: the candidates of [`Kernels::topk`], the
    /// projected rows, the selector's two tables of `v` tokens and the block's tokens.
    pub(crate) fn score(&self, b: Bind<'_, '_>, [ids, own, proj, before, after, tokens]: [Span; 6], out: Span, v: u32, n: u32) -> Result<Operation> {
        let table = |s| dense(s, Bf16, &[256, v]);
        let t = [dense(ids, I32, &[16, n])?, dense(own, F32, &[16, n])?, dense(proj, Bf16, &[256, n])?, table(before)?, table(after)?, dense(tokens, I32, &[n])?, dense(out, F32, &[16, 16, n - 1])?];
        self.go(b, K::Score, &t, &[], [n - 1, 1])
    }

    /// The best chain through those scores, and by row the second and third choice behind it.
    pub(crate) fn walk(&self, b: Bind<'_, '_>, scores: Span, ids: Span, chain: [Span; 3], n: u32) -> Result<Operation> {
        let one = |s| dense(s, I32, &[n - 1]);
        let t = [dense(scores, F32, &[16, 16, n - 1])?, dense(ids, I32, &[16, n])?, one(chain[0])?, one(chain[1])?, one(chain[2])?];
        self.go(b, K::Walk, &t, &[], [1, 1])
    }

    /// The tokens of a step that verifies `k` drafts: `token`, then the first of `drafts`. `zero`: a word
    /// that holds 0.
    pub(crate) fn next(&self, b: Bind<'_, '_>, token: Span, zero: Span, drafts: Span, out: Span, k: u32) -> Result<Operation> {
        let d = dense(drafts, I32, &[k])?;
        self.go(b, K::Next, &[dense(token, I32, &[1, 1])?, dense(zero, I32, &[1])?, d, d, d, dense(out, I32, &[k + 1])?], &[k], [1, 1])
    }
}

/// The parts of the vocabulary that [`Kernels::topk`] works in.
pub(crate) const PARTS: u32 = crate::engine::direct_select::DEFAULT_CHUNKS;

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    struct Slab(Span, u64);

    impl Slab {
        fn new() -> Self {
            Slab(Arena::hbm(0x1001_6000_8000_0000, 1 << 34).unwrap().backing(), 0)
        }
        fn take(&mut self, bytes: u64) -> Span {
            let s = self.0.subspan(self.1, bytes).unwrap();
            self.1 += bytes.next_multiple_of(128);
            s
        }
    }

    fn check(k: K, t: &[Tensor], s: &[u32], g: [u32; 2]) -> std::result::Result<(), PacketError> {
        (KERNELS[k as usize].validate)(t, s, &space(g))
    }

    #[test]
    fn spaces_never_take_more_than_one_box_per_core() {
        for g in [[1, 1], [5, 1], [24, 1], [25, 1], [8192, 1], [60, 1], [60, 512], [1024, 8], [16, 1], [1, 512]] {
            let s = space(g);
            assert!(crate::engine::direct_abi::worker_count(s).unwrap() <= 24, "{g:?}");
            assert!((0..2).all(|i| s.box_size[i] >= 1 && s.box_size[i] <= g[i]), "{g:?}: {:?}", s.box_size);
        }
    }

    #[test]
    fn the_table_matches_its_order() {
        assert_eq!(KERNELS[K::Embed as usize].file, "direct_df_embed_gaudi2.o");
        assert_eq!(KERNELS[K::SoftChunk as usize].file, "attn_softmax_chunkx_gaudi2.o");
        assert_eq!(KERNELS[K::Norm as usize].file, "ga_rmsnorm_pad_gaudi2.o");
        assert_eq!(KERNELS[K::Core8 as usize].file, "ga_core8_gaudi2.o");
        assert_eq!(KERNELS[K::ResNormS as usize].file, "ga_resnorms_gaudi2.o");
        assert_eq!(KERNELS[K::SoftCapBan as usize].file, "ga_softcap_ban_gaudi2.o");
        assert_eq!(KERNELS[K::Norm8 as usize].file, "ga_rmsnorm_fp8_gaudi2.o");
        assert_eq!(KERNELS[K::ResNormS8 as usize].file, "ga_resnorms_fp8_gaudi2.o");
        assert_eq!(KERNELS[K::Core8Halfx8 as usize].file, "ga_core8_fp8_half_gaudi2.o");
        assert_eq!(KERNELS[K::Core2 as usize].file, "ga_core2_gaudi2.o");
        assert_eq!(KERNELS[K::ConvB as usize].file, "df_convb_gaudi2.o");
        assert_eq!(KERNELS[K::Next as usize].file, "df_next_gaudi2.o");
    }

    #[test]
    fn a_soft_cap_masks_ids_inside_its_row_only() {
        let mut m = Slab::new();
        let v = 262_144;
        let bytes = 2 * u64::from(v) * 2;
        let t = [dense(m.take(bytes), Bf16, &[v, 2]).unwrap(), dense(m.take(bytes), Bf16, &[v, 2]).unwrap()];
        let run = |runs: [u32; 8]| {
            let mut s = [30f32.to_bits(); 9];
            s[1..].copy_from_slice(&runs);
            check(K::SoftCapBan, &t, &s, [v / 256, 2])
        };
        // 12B: the ends of an image and of an audio clip
        assert_eq!(run([258_882, 2, 0, 0, 0, 0, 0, 0]), Ok(()));
        assert_eq!(run([v - 1, 1, 0, BAN_MAX, 5, 1, 9, 9]), Ok(()));
        for bad in [[v - 1, 2, 0, 0, 0, 0, 0, 0], [0, 0, 0, BAN_MAX + 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, u32::MAX, 2]] {
            assert!(run(bad).is_err(), "{bad:?}");
        }
        assert!(check(K::SoftCapBan, &t, &[30f32.to_bits()], [v / 256, 2]).is_err(), "runs left out");
        assert!(check(K::SoftCapBan, &[t[0], t[0]], &[0; 9], [v / 256, 2]).is_err(), "in place");
    }

    #[test]
    fn an_fp8_producer_needs_its_table_a_slot_of_it_and_whole_vectors() {
        let mut m = Slab::new();
        let (g, u, y) = (m.take(1536 * 2), m.take(1536 * 2), m.take(1536));
        let table = m.take(256);
        let bf = |s, c: u32| dense(s, Bf16, &[c, 1]).unwrap();
        let t = [bf(g, 1536), bf(u, 1536), dense(table, F32, &[64]).unwrap(), dense(y, Fp8_143, &[1536, 1]).unwrap()];
        assert_eq!(check(K::Gelu8, &t, &[sidx::MLP_GATE, sidx::ACT], [6, 1]), Ok(()));
        assert!(check(K::Gelu8, &t, &[sidx::MLP_GATE, 64], [6, 1]).is_err(), "a slot past the table");
        assert!(check(K::Gelu8, &t[..3], &[sidx::MLP_GATE, sidx::ACT], [6, 1]).is_err());
        let t = [t[0], dense(u, Bf16, &[1536]).unwrap(), t[2], t[3]];
        assert_eq!(check(K::Norm8, &t, &[EPS_BITS, sidx::ATTN_IN], [1, 1]), Ok(()));
        let odd = [bf(g, 1408), dense(u, Bf16, &[1408]).unwrap(), t[2], dense(y, Fp8_143, &[1408, 1]).unwrap()];
        assert!(check(K::Norm8, &odd, &[EPS_BITS, sidx::ATTN_IN], [1, 1]).is_err(), "half a vector");
    }

    #[test]
    fn a_padded_row_norm_is_admitted_and_an_overlapping_or_strided_one_refused() {
        let mut m = Slab::new();
        let (x, w, y) = (m.take(512 * 4096 * 2), m.take(3840 * 2), m.take(512 * 4096 * 2));
        let t = [dense(x, Bf16, &[4096, 512]).unwrap(), dense(w, Bf16, &[3840]).unwrap(), dense(y, Bf16, &[4096, 512]).unwrap()];
        assert_eq!(check(K::Norm, &t, &[EPS_BITS], [512, 1]), Ok(()));
        let bad = [t[0], t[1], t[0]];
        assert!(check(K::Norm, &bad, &[EPS_BITS], [512, 1]).is_err());
        assert!(check(K::Norm, &t, &[EPS_BITS], [511, 1]).is_err());
        let strided = [rows(x, Bf16, 3840, 512, 4096).unwrap(), t[1], rows(y, Bf16, 3840, 512, 4096).unwrap()];
        assert!(check(K::Norm, &strided, &[EPS_BITS], [512, 1]).is_err(), "the matrix engine reads whole rows");
        let wide = [t[0], dense(m.take(4224 * 2), Bf16, &[4224]).unwrap(), t[2]];
        assert!(check(K::Norm, &wide, &[EPS_BITS], [512, 1]).is_err(), "more weights than channels");
    }

    #[test]
    fn a_global_front_end_writes_a_chunk_major_cache_and_a_ring_needs_a_power_of_two() {
        let mut m = Slab::new();
        // 12B global layer: 16 heads of 512, one kv head, k_eq_v, 64 chunks.
        let (t_rows, dh, nkv, nh, chunks) = (512u32, 512u32, 1u32, 16u32, 64u32);
        let q = rows(m.take(512 * 8192 * 2), Bf16, nh * dh, t_rows, nh * dh).unwrap();
        let k = rows(m.take(512 * 512 * 2), Bf16, nkv * dh, t_rows, 512).unwrap();
        let qn = dense(m.take(dh as u64 * 4), F32, &[dh]).unwrap();
        let kn = dense(m.take(dh as u64 * 4), F32, &[dh]).unwrap();
        let rc = dense(m.take(128 * 262_144 * 4), F32, &[128, 262_144]).unwrap();
        let rs = dense(m.take(128 * 262_144 * 4), F32, &[128, 262_144]).unwrap();
        let cur = dense(m.take(128), I32, &[1]).unwrap();
        let qb = dense(m.take((dh * 16 * t_rows * 2) as u64), Bf16, &[dh, 16 * t_rows, 1]).unwrap();
        let cache = |m: &mut Slab| dense(m.take(dh as u64 * 4096 * chunks as u64 * 2), Bf16, &[dh, 4096, chunks]).unwrap();
        let (kc, vc) = (cache(&mut m), cache(&mut m));
        let t = [q, k, qn, kn, rc, rs, cur, qb, kc, vc];
        let s = [t_rows, 0, 1, 4096, 1, 16, 4, 1, 0];
        assert_eq!(check(K::PrepK, &t, &s, [17, 1]), Ok(()));
        let ring = [t_rows, 0, 1, 4096, 1, 16, 4, 1, 1];
        assert!(check(K::PrepK, &t, &ring, [17, 1]).is_err(), "a ring is one chunk");
        let wrong_rv = [t_rows, 0, 1, 4096, 1, 16, 4, 2, 0];
        assert!(check(K::PrepK, &t, &wrong_rv, [17, 1]).is_err());
    }

    #[test]
    fn chunk_softmax_and_combine_admit_a_tile_against_one_chunk() {
        let mut m = Slab::new();
        let (c, r, g) = (4096u32, 16 * 512u32, 1u32);
        let sc = m.take(c as u64 * r as u64 * g as u64 * 4);
        let cur = m.take(128);
        let p = m.take(c as u64 * r as u64 * g as u64 * 2);
        let st = m.take(512 * r as u64 * g as u64 * 64);
        let t = [
            dense(sc, F32, &[c, r, g]).unwrap(),
            dense(cur, I32, &[1]).unwrap(),
            dense(p, Bf16, &[c, r, g]).unwrap(),
            dense(st, F32, &[64, 2, r, g]).unwrap(),
        ];
        assert_eq!(check(K::SoftChunk, &t, &[512, 1, c, 0, 0, 8192], [r, g]), Ok(()));
        assert!(check(K::SoftChunk, &t, &[512, 1, 2048, 0, 0, 0], [r, g]).is_err());
        assert!(check(K::SoftChunk, &t, &[512, 1, c, 0, 0, 100], [r, g]).is_err(), "a base inside a chunk");
        // the same launch over FP8 K/V, and the one row that sees only the positions before its own
        let n = u64::from(c) * u64::from(r) * u64::from(g);
        let sum = dense(m.take(n * 2), Bf16, &[c, r, g]).unwrap();
        let (table, w8) = (dense(m.take(128), F32, &[32]).unwrap(), dense(m.take(n), Fp8_143, &[c, r, g]).unwrap());
        let t8 = [sum, t[1], table, w8, t[3]];
        assert_eq!(check(K::SoftChunkKv8, &t8, &[512, 1, 0, 8192], [r, g]), Ok(()));
        for s in [[512, 1, 0, 100], [512, 1, u32::MAX, 0], [511, 1, 0, 0], [0, 1, 0, 0]] {
            assert!(check(K::SoftChunkKv8, &t8, &s, [r, g]).is_err(), "{s:?}");
        }
        assert_eq!(check(K::SoftChunkKv8, &t8, &[1, 1, u32::MAX, 0], [r, g]), Ok(()));
        let part = m.take(512 * r as u64 * 4 * 64);
        let out = m.take(512 * 16 * 512 * 2);
        let t = [
            dense(part, F32, &[512, r, 64]).unwrap(),
            dense(st, F32, &[64, 2, r, 64]).unwrap(),
            dense(out, Bf16, &[512 * 16, 512]).unwrap(),
        ];
        assert_eq!(check(K::Core8, &t, &[64, 512, 16, 1], [r, 1]), Ok(()));
        assert!(check(K::Core4, &t, &[64, 512, 16, 1], [r, 1]).is_err());
        assert!(check(K::Core8, &t, &[64, 256, 32, 1], [r, 1]).is_err(), "the heads and rows of another shape");
    }

    #[test]
    fn several_groups_of_chunks_launch_one_point_per_row_and_batch() {
        // 31B: 4 K/V heads of 8 query heads; 5 chunks of one decode row.
        let mut m = Slab::new();
        let (c, r, b) = (4096u32, 8u32, 20u32);
        let t = [
            dense(m.take(u64::from(c * r * b) * 4), F32, &[c, r, b]).unwrap(),
            dense(m.take(128), I32, &[1]).unwrap(),
            dense(m.take(u64::from(c * r * b) * 2), Bf16, &[c, r, b]).unwrap(),
            dense(m.take(u64::from(r * b) * 512), F32, &[64, 2, r, b]).unwrap(),
        ];
        assert_eq!(check(K::SoftChunk, &t, &[1, 5, c, 0, 0, 0], [r, b]), Ok(()));
        assert!(check(K::SoftChunk, &t, &[1, 5, c, 0, 0, 0], [r * b, 1]).is_err());
        let s = space([r, b]);
        assert!(s.box_size[0] * s.box_size[1] <= 8, "{:?}: 160 points over 24 cores", s.box_size);
    }

    #[test]
    fn a_fused_residual_norm_writes_apart_from_what_it_reads_and_holds_its_row() {
        let mut m = Slab::new();
        let mut row = |n: u64| dense(m.take(n * 4096 * 2), Bf16, &[4096, n as u32]).unwrap();
        let (x, res, sum, y) = (row(512), row(512), row(512), row(512));
        let ls = row(1);
        let ls = dense(ls.buffer, Bf16, &[4096]).unwrap();
        let w = |s: Tensor| dense(s.buffer, Bf16, &[3840]).unwrap();
        let (w1, w2) = (w(row(1)), w(row(1)));
        assert_eq!(check(K::ResNorm, &[x, w1, res, w2, sum, y], &[EPS_BITS], [512, 1]), Ok(()));
        assert_eq!(check(K::ResNormS, &[x, w1, res, ls, w2, sum, y], &[EPS_BITS], [512, 1]), Ok(()));
        assert!(check(K::ResNorm, &[x, w1, res, w2, res, y], &[EPS_BITS], [512, 1]).is_err(), "in place");
        assert!(check(K::ResNorm, &[x, w1, res, ls, sum, y], &[EPS_BITS], [512, 1]).is_err(), "two widths");
    }
}
