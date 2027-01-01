//! Shared queries-as-rows paged attention (`Q K^T -> softmax16 -> P V -> combine`) for
//! Direct-SCAL engines with 128-channel heads (paired-KV `V [256, keys]` layout) and
//! reusable device cursors (`attn_cursors`).
//!
//! Eliminates per-step/per-tile K/V re-staging and dead query padding by reading sequential
//! `k_cache` and paired `v_cache` directly in place, keeping score and probability ping-pong
//! slots in device SRAM, and overlapping MME (`Q K^T`, `P V`) with TPC (`softmax16`).
use super::grid::part;
use super::kernels::{box_edge, space, CORES};
use super::program::matrix_bytes;
use super::Error;
use crate::engine::{
    direct_abi::{pin, TableKernel, TableKernels, TableTexts},
    draft_rows::BLOCK,
};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::{
        dag::{EdmaTransfer, Node, Operation},
        PacketError,
    },
    runtime::dag::{DagBinder, DagSession, StagedKernel},
    tpc::{
        Element,
        Element::{Bf16, Fp8_143, F32, I32},
        IndexSpace, Launch,
        Operand::{Input, Output},
        Tensor,
    },
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Fp8Matrix, Gemm};
use std::path::Path;

/// Queries-as-rows shared paged-attention TPC kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowKernel {
    /// Device-side group cursor table `cur - g * group_keys` (`attn_cursors_gaudi2.o`, shared with Qwen3.8).
    Cursors = 0,
    /// Two-row pipelined BF16-score causal softmax (`attn_softmax16_bf_gaudi2.o`, `-DPOLY8 -DMASKPIPE`).
    SoftmaxBf = 1,
    /// Sliding-window circular-ring BF16-score softmax (`attn_softmax16_ring_gaudi2.o`).
    SoftmaxRing = 2,
    /// Direct 128-dim paired-V combine & normalize (`attn128_combine_vp_gaudi2.o`).
    CombineVp = 3,
    /// Online group-accumulating 128-dim paired-V combine (`attn128_combine_vp_acc_gaudi2.o`).
    CombineVpAcc = 4,
    /// Single-chunk final normalize `ao_acc / s_acc` (`attn128_combinex_gaudi2.o`, shared with Qwen3-8B).
    CombineFinish = 5,
    /// The causal softmax with FP8 weights `128 P`, rounded straight to their codes (`attn_softmax8_gaudi2.o`).
    SoftmaxF8 = 6,
    /// The same over the slots of a window's ring (`attn_softmax8_ring_gaudi2.o`).
    SoftmaxRingF8 = 7,
    /// `CombineVpAcc` for the stats of the FP8 softmax: whole-octave page references, exact powers of
    /// two between pages (`attn128_combine_vp_oct_gaudi2.o`).
    CombineVpOct = 8,
    /// `SoftmaxBf` for the rows of a drafted block (`attn_softmax16_tree_gaudi2.o`), see [`RowUnit::block`].
    SoftmaxTree = 9,
    /// `SoftmaxRing` for them (`attn_softmax16_ring_tree_gaudi2.o`).
    SoftmaxRingTree = 10,
    /// `SoftmaxF8` for them (`attn_softmax8_tree_gaudi2.o`).
    SoftmaxTreeF8 = 11,
    /// `SoftmaxRingF8` for them (`attn_softmax8_ring_tree_gaudi2.o`).
    SoftmaxRingTreeF8 = 12,
}

/// Words of the table a block's softmax reads: a place and a mask of seen rows for each of its rows.
pub(crate) const BLOCK_TABLE: u32 = 2 * BLOCK as u32;

const DEFS: [TableKernel; 13] = [
    TableKernel {
        file: "attn_cursors_gaudi2.o",
        pin: pin("2457deeb283cea0536f5af41683e3d4827424503335caad7fa46cb9caec81689bef1b0dbcc07f6eccfab118037dba64c"),
        operands: &[Input(I32), Output(I32)],
        scalars: 1,
        validate: cursors_contract,
    },
    TableKernel {
        file: "attn_softmax16_bf_gaudi2.o",
        pin: pin("8fab38799b77492472f99c0ff533e6fd059b16c456baa48f943fcbcb0e9f6a83afa7fdce160d348b8cad9ec46ca387f4"),
        operands: &[Input(Bf16), Input(I32), Output(Bf16), Output(F32)],
        scalars: 4,
        validate: softmax_bf_contract,
    },
    TableKernel {
        file: "attn_softmax16_ring_gaudi2.o",
        pin: pin("e2e370942478c3e90c3643f91e75cee6365a324df37d64f267075ab355bbbac00539823461367ed1b0228e08492e6745"),
        operands: &[Input(Bf16), Input(I32), Output(Bf16), Output(F32)],
        scalars: 4,
        validate: softmax_ring_contract,
    },
    TableKernel {
        file: "attn128_combine_vp_gaudi2.o",
        pin: pin("85ddc84959df88186e64937f1e63aa795162a9de407d4b8a5e7cba25e6e4a0560426fc81157ee25211976be220b2bf9e"),
        operands: &[Input(F32), Input(F32), Output(F32)],
        scalars: 1,
        validate: combine_vp_contract,
    },
    TableKernel {
        file: "attn128_combine_vp_acc_gaudi2.o",
        pin: pin("407d44fefa77c1e82c85a8bb4049e9cc2ac26f876a436f5229ef47dddd217f57808ae3660b335702ec18c99ba838b85d"),
        operands: &[Input(F32), Input(F32), Output(F32), Output(F32)],
        scalars: 2,
        validate: combine_vp_acc_contract,
    },
    TableKernel {
        file: "attn128_combinex_gaudi2.o",
        pin: pin("2afab3b07e5db186860e532ca7ade7f8dd9de6c325036ca82985468af2aed80378cab4f1265753517f85570e8722c2f5"),
        operands: &[Input(F32), Input(F32), Output(F32)],
        scalars: 1,
        validate: combine_finish_contract,
    },
    TableKernel {
        file: "attn_softmax8_gaudi2.o",
        pin: pin("55256ef81cbad683fdf4b8f19a79185aaa68a84d26c929d335ac7d8ffe4ac8fb18d408583791ec54f8a0a76879285d9d"),
        operands: &[Input(Bf16), Input(I32), Output(Fp8_143), Output(F32)],
        scalars: 4,
        validate: softmax_f8_contract,
    },
    TableKernel {
        file: "attn_softmax8_ring_gaudi2.o",
        pin: pin("a8e7e6c8fb7a93f77a544acc2d3b3e3b54f657f1374ac90d6e31ba26f01f0536331efcdd8b3ec498a8bd41c914c93a0b"),
        operands: &[Input(Bf16), Input(I32), Output(Fp8_143), Output(F32)],
        scalars: 4,
        validate: softmax_ring_f8_contract,
    },
    TableKernel {
        file: "attn128_combine_vp_oct_gaudi2.o",
        pin: pin("06a26e508ca76bb62be0bb3feeae336e4d579a8bfca71256042fe377c99819218f446a6b601ee9f87bed6cff12a3df56"),
        operands: &[Input(F32), Input(F32), Output(F32), Output(F32)],
        scalars: 2,
        validate: combine_vp_acc_contract,
    },
    TableKernel {
        file: "attn_softmax16_tree_gaudi2.o",
        pin: pin("3df20ad6e1949bf51fa2c0ce81d28b0e1da1f2f9baa2fcdf1d1b22646c661c42fb3329f348f68c02fbdf26ede941d85e"),
        operands: &[Input(Bf16), Input(I32), Input(I32), Output(Bf16), Output(F32)],
        scalars: 4,
        validate: |t, scalars, sp| block_contract(softmax_contract, Bf16, t, scalars, sp),
    },
    TableKernel {
        file: "attn_softmax16_ring_tree_gaudi2.o",
        pin: pin("3ac4f8457ea1b65db49513337b08fcd5ef8f8b73296eaa9988ae17865f142228eee611fbfbdfdd1149595cf9de5e1ba0"),
        operands: &[Input(Bf16), Input(I32), Input(I32), Output(Bf16), Output(F32)],
        scalars: 4,
        validate: |t, scalars, sp| block_contract(ring_contract, Bf16, t, scalars, sp),
    },
    TableKernel {
        file: "attn_softmax8_tree_gaudi2.o",
        pin: pin("4898ded72204936c19baa7d04daf0ea9675fb4c42d6083eab8dd55ca5f7615e288a43d7ea9fb474d6e41f8ad92e99ce9"),
        operands: &[Input(Bf16), Input(I32), Input(I32), Output(Fp8_143), Output(F32)],
        scalars: 4,
        validate: |t, scalars, sp| block_contract(softmax_contract, Fp8_143, t, scalars, sp),
    },
    TableKernel {
        file: "attn_softmax8_ring_tree_gaudi2.o",
        pin: pin("28c4c42138193eb5c5adba40a4d974a3268d89a94f1f60a8cf35acbe266e4da6c707de2b6da9ca22ab48ddb773bff982"),
        operands: &[Input(Bf16), Input(I32), Input(I32), Output(Fp8_143), Output(F32)],
        scalars: 4,
        validate: |t, scalars, sp| block_contract(ring_contract, Fp8_143, t, scalars, sp),
    },
];

fn dims(t: &Tensor, el: Element, rank: usize) -> Option<[u32; 5]> {
    let d = t.size;
    let used = &d[..rank];
    let bytes = used.iter().try_fold(el.bytes(), |p, &s| p.checked_mul(u64::from(s)))?;
    (d[rank..].iter().all(|&s| s == 1)
        && t.buffer.address().is_multiple_of(CACHE_LINE)
        && bytes == t.buffer.bytes()
        && Tensor::dense(t.buffer, used).ok() == Some(*t))
    .then_some(d)
}

fn covers(space: &IndexSpace, grid: [u32; 5]) -> bool {
    space.base == [0; 5] && space.grid == grid
}

fn disjoint(a: &Tensor, b: &Tensor) -> bool {
    !a.buffer.overlaps(b.buffer)
}

fn ok(pass: bool) -> Result<(), PacketError> {
    if pass { Ok(()) } else { Err(PacketError::Job) }
}

// TODO(proof #1217): cursors writes word 0 of each 128-byte line g in 0..groups.
fn cursors_contract(t: &[Tensor], scalars: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [cur, lines] = t else { return Err(PacketError::Job) };
    let (Some(cd), Some(ld)) = (dims(cur, I32, 1), dims(lines, I32, 2)) else {
        return Err(PacketError::Job);
    };
    ok(scalars.len() == 1
        && scalars[0] > 0
        && cd[0] >= 1
        && ld[0] == 32
        && ld[1] >= 1
        && covers(sp, [1, 1, 1, 1, 1])
        && disjoint(cur, lines))
}

fn softmax_bf_contract(t: &[Tensor], scalars: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    softmax_contract(Bf16, t, scalars, sp)
}

pub(crate) fn softmax_f8_contract(t: &[Tensor], scalars: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    softmax_contract(Fp8_143, t, scalars, sp)
}

/// Key positions after which attn_softmax8's rounding of small weights repeats. Programs of one lane count a page's positions from
/// the start of its chunk, those of several lanes from the start of the context: chunks are whole multiples of this, so a key has
/// the same weight in both.
pub(crate) const SOFTMAX_F8_PERIOD: u32 = 4096;

// TODO(proof #1217): attn_softmax16 and attn_softmax8 read [C, R, B] scores and cursor[0] and
// write [C, R, B] weights of its build's element and [64, 2, R, B] F32 stats within their dense views.
// TODO(proof #1217): a node's first key position is a multiple of 512, a block of attn_softmax8's rounding, so a key's
// weight depends on its position and not on the tile, block or lane that computes it.
fn softmax_contract(weights: Element, t: &[Tensor], scalars: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [scores, cursor, probs, stats] = t else { return Err(PacketError::Job) };
    let (Some(sd), Some(cd), Some(pd), Some(td)) = (
        dims(scores, Bf16, 3),
        dims(cursor, I32, 1),
        dims(probs, weights, 3),
        dims(stats, F32, 4),
    ) else {
        return Err(PacketError::Job);
    };
    let &[block_t, nch, _coff, pbase] = scalars else { return Err(PacketError::Job) };
    ok(sd == pd
        && sd[0] > 0
        && sd[0] <= 4096
        && sd[0].is_multiple_of(512)
        && sd[1] > 0
        && sd[2] > 0
        && nch > 0
        && sd[2].is_multiple_of(nch)
        && pbase.is_multiple_of(512)
        && block_t > 0
        && cd[0] >= 1
        && td[0] == 64
        && td[1] == 2
        && td[2] == sd[1]
        && td[3] == sd[2]
        && covers(sp, [sd[1], sd[2], 1, 1, 1])
        && disjoint(scores, probs)
        && disjoint(scores, stats)
        && disjoint(probs, stats)
        && disjoint(cursor, probs)
        && disjoint(cursor, stats))
}

fn softmax_ring_contract(t: &[Tensor], scalars: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    ring_contract(Bf16, t, scalars, sp)
}

fn softmax_ring_f8_contract(t: &[Tensor], scalars: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    ring_contract(Fp8_143, t, scalars, sp)
}

// TODO(proof #1217): attn_softmax16_ring and attn_softmax8 -DRING read [ring, R, B] scores and cursor[0] and
// write [ring, R, B] weights of its build's element and [64, 2, R, B] F32 stats within their dense views.
fn ring_contract(weights: Element, t: &[Tensor], scalars: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [scores, cursor, probs, stats] = t else { return Err(PacketError::Job) };
    let (Some(sd), Some(cd), Some(pd), Some(td)) = (
        dims(scores, Bf16, 3),
        dims(cursor, I32, 1),
        dims(probs, weights, 3),
        dims(stats, F32, 4),
    ) else {
        return Err(PacketError::Job);
    };
    let &[block_t, _t0, window, ring] = scalars else { return Err(PacketError::Job) };
    // (attn_softmax8 works through a row in blocks of 512 keys, attn_softmax16_ring in blocks of 256)
    let step = if weights == Fp8_143 { 512 } else { 256 };
    ok(sd == pd
        && ring == sd[0]
        && ring > 0
        && ring <= 4096
        && ring.is_multiple_of(step)
        && window > 0
        && window <= ring
        && block_t > 0
        && sd[1] > 0
        && sd[2] > 0
        && cd[0] >= 1
        && td[0] == 64
        && td[1] == 2
        && td[2] == sd[1]
        && td[3] == sd[2]
        && covers(sp, [sd[1], sd[2], 1, 1, 1])
        && disjoint(scores, probs)
        && disjoint(scores, stats)
        && disjoint(probs, stats)
        && disjoint(cursor, probs)
        && disjoint(cursor, stats))
}

/// The softmax of a drafted block: the operands of the plain one, `plain`, with the table of the block's rows behind the cursor.
// TODO(proof #1217): the table holds a place and a mask for every row of a token block, which has at most `BLOCK` rows,
// and the outputs lie apart from it.
fn block_contract(
    plain: fn(Element, &[Tensor], &[u32], &IndexSpace) -> Result<(), PacketError>,
    weights: Element,
    t: &[Tensor],
    scalars: &[u32],
    sp: &IndexSpace,
) -> Result<(), PacketError> {
    let &[scores, cursor, table, probs, stats] = t else { return Err(PacketError::Job) };
    ok(dims(&table, I32, 1).is_some_and(|d| d[0] == BLOCK_TABLE)
        && scalars.first().is_some_and(|&block_t| block_t as usize <= BLOCK)
        && disjoint(&table, &probs)
        && disjoint(&table, &stats))?;
    plain(weights, &[scores, cursor, probs, stats], scalars, sp)
}

// TODO(proof #1217): combine_vp reads head (g & 1) * 128..+128 from [256, R, G*nch]
// and writes [128, R, G] normalised F32 output.
fn combine_vp_contract(t: &[Tensor], scalars: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [part, stats, ao] = t else { return Err(PacketError::Job) };
    let (Some(pd), Some(sd), Some(ad)) =
        (dims(part, F32, 3), dims(stats, F32, 4), dims(ao, F32, 3))
    else {
        return Err(PacketError::Job);
    };
    let &[nch] = scalars else { return Err(PacketError::Job) };
    ok(nch > 0
        && pd[0] == 256
        && ad[0] == 128
        && pd[1] == ad[1]
        && pd[2] == ad[2].saturating_mul(nch)
        && sd[0] == 64
        && sd[1] == 2
        && sd[2] == ad[1]
        && sd[3] == pd[2]
        && covers(sp, [ad[1], ad[2], 1, 1, 1])
        && disjoint(part, ao)
        && disjoint(stats, ao))
}

// TODO(proof #1217): combine_vp_acc folds [256, R, G*nch] partials, nch at most the 4 pages
// its kernel is unrolled for, into [128, R, G] ao_acc and [64, 2, R, G] stats_acc without aliasing
// inputs and outputs.
fn combine_vp_acc_contract(t: &[Tensor], scalars: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [part, stats, ao_acc, st_acc] = t else { return Err(PacketError::Job) };
    let (Some(pd), Some(sd), Some(ad), Some(td)) = (
        dims(part, F32, 3),
        dims(stats, F32, 4),
        dims(ao_acc, F32, 3),
        dims(st_acc, F32, 4),
    ) else {
        return Err(PacketError::Job);
    };
    let &[nch, first] = scalars else { return Err(PacketError::Job) };
    ok((1..=4).contains(&nch)
        && first <= 1
        && pd[0] == 256
        && ad[0] == 128
        && pd[1] == ad[1]
        && pd[2] == ad[2].saturating_mul(nch)
        && sd[0] == 64
        && sd[1] == 2
        && sd[2] == ad[1]
        && sd[3] == pd[2]
        && td[0] == 64
        && td[1] == 2
        && td[2] == ad[1]
        && td[3] == ad[2]
        && covers(sp, [ad[1], ad[2], 1, 1, 1])
        && disjoint(part, ao_acc)
        && disjoint(part, st_acc)
        && disjoint(stats, ao_acc)
        && disjoint(stats, st_acc)
        && disjoint(ao_acc, st_acc))
}

// TODO(proof #1217): combine_finish reads [128, R, G] ao_acc and [64, 2, R, G] stats_acc
// (nch = 1) and writes normalised [128, R, G] F32 output.
fn combine_finish_contract(t: &[Tensor], scalars: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [part, stats, ao] = t else { return Err(PacketError::Job) };
    let (Some(pd), Some(sd), Some(ad)) =
        (dims(part, F32, 3), dims(stats, F32, 4), dims(ao, F32, 3))
    else {
        return Err(PacketError::Job);
    };
    let &[nch] = scalars else { return Err(PacketError::Job) };
    ok(nch == 1
        && pd[0] == 128
        && ad == pd
        && sd[0] == 64
        && sd[1] == 2
        && sd[2] == ad[1]
        && sd[3] == ad[2]
        && covers(sp, [ad[1], ad[2], 1, 1, 1])
        && disjoint(part, ao)
        && disjoint(stats, ao))
}

/// Authenticated ELF texts for queries-as-rows paged attention.
pub(crate) struct RowPageTexts(TableTexts);

impl RowPageTexts {
    pub(crate) fn load(dir: &Path) -> Result<Self, Error> {
        TableTexts::load(&DEFS, dir).map(Self)
    }

    pub(crate) fn stage(&self, session: &mut DagSession) -> Result<RowPageKernels<'_>, Error> {
        Ok(RowPageKernels { table: self.0.stage(session)?, fp8: false })
    }
    /// The kernels an earlier [`Self::stage`] put on the card ([`RowPageKernels::handles`]).
    pub(crate) fn staged(&self, handles: Vec<StagedKernel>) -> Result<RowPageKernels<'_>, Error> {
        Ok(RowPageKernels { table: self.0.staged(handles)?, fp8: false })
    }
}

pub(crate) struct RowPageKernels<'k> {
    table: TableKernels<'k>,
    fp8: bool,
}

/// What binds the launches of these kernels: a session's binder, or the SDK's own check on a host.
pub(crate) trait RowBinder {
    fn bind(&self, table: &TableKernels<'_>, kernel: usize, views: &[(Span, &[u32])], scalars: &[u32], sp: IndexSpace) -> Result<Launch, Error>;
}

impl RowBinder for DagBinder<'_> {
    fn bind(&self, table: &TableKernels<'_>, kernel: usize, views: &[(Span, &[u32])], scalars: &[u32], sp: IndexSpace) -> Result<Launch, Error> {
        table.launch(self, kernel, views, scalars, sp)
    }
}

/// A host's stand-in for a session that owns `buffers`: launches pass the contracts of their kernels, whose text is not needed.
#[cfg(test)]
pub(crate) struct HostBinder {
    code: Vec<g2cf_exec::tpc::Authenticated<'static>>,
    window: Span,
    owned: Vec<Span>,
}

#[cfg(test)]
impl HostBinder {
    pub(crate) fn new(buffers: &[Span]) -> Result<Self, Error> {
        use g2cf_exec::{arena::Arena, tpc::KERNEL_BYTES};
        let window = Arena::hbm(0x1001_6010_0000_0000, KERNEL_BYTES)?.backing();
        Ok(Self { code: crate::engine::direct_abi::host_table(&DEFS, None)?, window, owned: [buffers, &[window]].concat() })
    }

    /// What a load would make of `nodes`: every edge its data needs, or the SDK's refusal.
    pub(crate) fn edges(&self, nodes: Vec<Node>, reuse: &[Span]) -> Result<Vec<Node>, Error> {
        Ok(g2cf_exec::packets::dag::Dag::with_tiled_reuse(nodes, &self.owned, reuse)?)
    }
}

#[cfg(test)]
impl RowBinder for HostBinder {
    fn bind(&self, _: &TableKernels<'_>, kernel: usize, views: &[(Span, &[u32])], scalars: &[u32], sp: IndexSpace) -> Result<Launch, Error> {
        let args = views.iter().map(|&(s, d)| Tensor::dense(s, d)).collect::<Result<Vec<_>, _>>()?;
        Ok(self.code[kernel].launch(&self.owned, self.window, &args, scalars, sp, g2cf_exec::tpc::Cache::Prefetch)?)
    }
}

impl RowPageKernels<'_> {
    /// Kernels without a card, for [`HostBinder`].
    #[cfg(test)]
    pub(crate) fn on_host(fp8: bool) -> Self {
        Self { table: TableKernels::on_host(&DEFS), fp8 }
    }

    pub(crate) fn handles(&self) -> Vec<StagedKernel> {
        self.table.handles()
    }
    /// Multiply FP8 weights by values stored as FP8 in the row order of the weights
    /// (`mg_attn_prep_v8_gaudi2.o`), in every pipeline and merge of this load: prompt tiles, single
    /// rows, drafted blocks and lanes then compute a row the same way. The weights are `128 P`; the
    /// softmax writes half their sum, so the division of the last merge gives twice the average of the
    /// stored values: the output itself where `V / 2` is stored.
    // TODO(proof #1217): one load never mixes the two weight forms, so the stats a merge
    // reads always come from the softmax whose references it expects.
    pub(crate) fn with_fp8_values(mut self, on: bool) -> Self {
        self.fp8 = on;
        self
    }

    pub(crate) fn launch(
        &self,
        b: &impl RowBinder,
        kernel: RowKernel,
        views: &[(Span, &[u32])],
        scalars: &[u32],
        sp: IndexSpace,
    ) -> Result<Launch, Error> {
        b.bind(&self.table, kernel as usize, views, scalars, sp)
    }
}

fn bf(s: Span, stride: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), stride)
}

fn fp8(s: Span, stride: u32) -> Fp8Matrix {
    Fp8Matrix::new(s.address(), s.bytes(), stride, 7)
}

/// Device-side group cursor table launch (`attn_cursors_gaudi2.o`): fills `groups` 128-byte lines
/// with `cur - g * group_keys`.
pub(crate) fn cursors(
    b: &impl RowBinder,
    k: &RowPageKernels<'_>,
    cursor: Span,
    lines: Span,
    groups: u32,
    group_keys: u32,
) -> Result<Operation, Error> {
    Ok(Operation::Tpc(k.launch(
        b,
        RowKernel::Cursors,
        &[(cursor, &[1]), (lines, &[32, groups])],
        &[group_keys],
        space([1, 1], [1, 1]),
    )?))
}

/// Direct paired-V combine + normalize (`attn128_combine_vp_gaudi2.o`), e.g. for SWA (`nch = 1`).
pub(crate) fn combine_vp(
    b: &impl RowBinder,
    k: &RowPageKernels<'_>,
    rows: u32,
    groups: u32,
    nch: u32,
    ao_part: Span,
    stats: Span,
    ao_out: Span,
) -> Result<Operation, Error> {
    let bx = combine_box(rows, groups);
    Ok(Operation::Tpc(k.launch(
        b,
        RowKernel::CombineVp,
        &[
            (ao_part, &[256, rows, groups * nch]),
            (stats, &[64, 2, rows, groups * nch]),
            (ao_out, &[128, rows, groups]),
        ],
        &[nch],
        space([rows, groups], bx),
    )?))
}

/// Online group-accumulating paired-V combine (`attn128_combine_vp_acc_gaudi2.o`, or
/// `attn128_combine_vp_oct_gaudi2.o` for FP8 weights).
#[allow(clippy::too_many_arguments)]
pub(crate) fn combine_vp_acc(
    b: &impl RowBinder,
    k: &RowPageKernels<'_>,
    rows: u32,
    groups: u32,
    nch: u32,
    first: bool,
    ao_part: Span,
    stats: Span,
    ao_acc: Span,
    stats_acc: Span,
) -> Result<Operation, Error> {
    let bx = combine_box(rows, groups);
    Ok(Operation::Tpc(k.launch(
        b,
        if k.fp8 { RowKernel::CombineVpOct } else { RowKernel::CombineVpAcc },
        &[
            (ao_part, &[256, rows, groups * nch]),
            (stats, &[64, 2, rows, groups * nch]),
            (ao_acc, &[128, rows, groups]),
            (stats_acc, &[64, 2, rows, groups]),
        ],
        &[nch, u32::from(first)],
        space([rows, groups], bx),
    )?))
}

/// Final `ao_acc / s_acc` normalisation (`attn128_combinex_gaudi2.o`, `nch = 1`).
pub(crate) fn combine_finish(
    b: &impl RowBinder,
    k: &RowPageKernels<'_>,
    rows: u32,
    groups: u32,
    ao_acc: Span,
    stats_acc: Span,
    ao_out: Span,
) -> Result<Operation, Error> {
    let bx = combine_box(rows, groups);
    Ok(Operation::Tpc(k.launch(
        b,
        RowKernel::CombineFinish,
        &[
            (ao_acc, &[128, rows, groups]),
            (stats_acc, &[64, 2, rows, groups]),
            (ao_out, &[128, rows, groups]),
        ],
        &[1],
        space([rows, groups], bx),
    )?))
}

/// Linear eDMA chunk stage for partial tail chunks in prefill and >327K context fallback:
/// copies one 16K K chunk (`8 MiB`), 4 paired V pages (`8 MiB`), and the chunk's 128-byte
/// cursor cache line (`cur - c * 16384`) so shared staged page DAGs require zero host upload.
pub(crate) fn stage_chunk_edma(
    k_src: Span,
    k_dst: Span,
    v_src: Span,
    v_dst: Span,
    cur_src: Span,
    cur_dst: Span,
) -> Result<[Operation; 3], Error> {
    if k_src.bytes() != k_dst.bytes()
        || v_src.bytes() != v_dst.bytes()
        || cur_src.bytes() != cur_dst.bytes()
    {
        return Err("eDMA chunk stage byte size mismatch".into());
    }
    let kt = EdmaTransfer::linear(
        k_src,
        k_dst,
        u32::try_from(k_src.bytes())?,
        g2cf_exec::tpc::Element::Bf16,
    )?;
    let vt = EdmaTransfer::linear(
        v_src,
        v_dst,
        u32::try_from(v_src.bytes())?,
        g2cf_exec::tpc::Element::Bf16,
    )?;
    let ct = EdmaTransfer::linear(
        cur_src,
        cur_dst,
        u32::try_from(cur_src.bytes())?,
        g2cf_exec::tpc::Element::I32,
    )?;
    Ok([Operation::Edma(kt), Operation::Edma(vt), Operation::Edma(ct)])
}

/// The box of at most one box per core that leaves the fullest core the fewest rows, its row edge
/// even so `ROW_PAIR` pairs every row.
// TODO(proof #1217): the boxes are at most `CORES`, and every row pair lies in one box.
fn combine_box(rows: u32, groups: u32) -> [u32; 2] {
    let edge = |strips: u32| box_edge(rows, strips).next_multiple_of(2).min(rows);
    let boxes = (1..=CORES).map(|strips| {
        let r = edge(strips);
        [r, box_edge(groups, CORES / rows.div_ceil(r))]
    });
    boxes.min_by_key(|&[r, g]| r * g).unwrap_or([rows, groups])
}

/// Box split for softmax16 (even row height so the 2-row software pipeline hits every row).
fn softmax_box(rows: u32, batch: u32) -> [u32; 2] {
    if batch >= CORES {
        [rows, box_edge(batch, CORES)]
    } else {
        let per = (CORES / batch.max(1)).max(1);
        let mut r = box_edge(rows, per);
        if rows >= 2 && r % 2 == 1 {
            r += 1;
        }
        [r.min(rows), 1]
    }
}

/// Softmax kind of one queries-as-rows attention unit.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RowMask {
    /// Causal page softmax (`attn_softmax16_bf_gaudi2.o`): `cursor` is the group cursor.
    Causal {
        cursor: Span,
        block_t: u32,
        coff: u32,
        pbase: u32,
    },
    /// Circular sliding-window ring softmax (`attn_softmax16_ring_gaudi2.o`).
    Ring {
        cursor: Span,
        block_t: u32,
        t0: u32,
        window: u32,
        ring: u32,
    },
}

impl RowMask {
    /// The mask of the page `keys` positions further on. A ring is one page.
    fn pages_on(self, keys: u32) -> Result<Self, Error> {
        match self {
            Self::Causal { cursor, block_t, coff, pbase } => Ok(Self::Causal { cursor, block_t, coff, pbase: pbase + keys }),
            Self::Ring { .. } if keys == 0 => Ok(self),
            Self::Ring { .. } => Err("a ring is one page".into()),
        }
    }
}

/// Operands of one queries-as-rows unit (`Q [rows, 128]`, `K [keys, 128]`, `V [keys, 256]`). The values
/// are BF16 in token order, or FP8 in the order [`RowPageKernels::with_fp8_values`] names.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowUnit {
    pub(crate) queries: Span,
    pub(crate) keys: Span,
    pub(crate) key_rows: u32,
    pub(crate) values_pair: Span,
    pub(crate) partial: Span,
    pub(crate) stats: Span,
    pub(crate) mask: RowMask,
    /// The table of a drafted block whose rows need not stand one behind the other, as
    /// [`Rows::table`](crate::engine::draft_rows::Rows::table) makes it; `block_t` counts its rows. None: each row stands
    /// behind the one before it and sees all of them.
    pub(crate) block: Option<Span>,
}

/// A run of positions as whole pages: the units of every page and K/V head, page after page, each page's heads side by side.
/// `partial` and `stats` hold them in that order.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowRun<'u> {
    /// Of each head.
    pub(crate) queries: &'u [Span],
    /// Of each page and head.
    pub(crate) keys: &'u [Span],
    /// Of each page, the columns of its heads side by side.
    pub(crate) values: &'u [Span],
    pub(crate) key_rows: u32,
    pub(crate) partial: Span,
    pub(crate) stats: Span,
    /// Of the first page; the others follow it.
    pub(crate) mask: RowMask,
    /// [`RowUnit::block`].
    pub(crate) block: Option<Span>,
}

/// Value columns a product computes: those of two K/V heads.
const PAIR: usize = 2;

/// How many pages of `heads` units one softmax launch takes when a slot holds `room` units, or 0 where each unit goes alone.
/// The products of the values join the rows of a page's heads, so both need all of them.
// TODO(proof #1217): the units of a launch fit into a slot, and a launch never splits a page's heads.
fn joined_pages(room: u64, heads: usize, pages: usize) -> usize {
    if heads != PAIR || room < heads as u64 { 0 } else { ((room / heads as u64) as usize).min(pages) }
}

/// The launches of a run, each as its first unit, its heads and its pages: joined ones while there is a place of its own for the
/// scores of each (`places`, of `room` units), else one for each unit.
///
/// A program may write scores again only with a write that covers all that was read there. The scores of a joined launch are read
/// at once and written head by head, so no launch may take the place of an earlier one.
// TODO(proof #1217): the launches cover every unit once, in order; a joined one fits into its place, and there are at most `places`.
fn launches(room: u64, places: usize, heads: usize, pages: usize) -> Vec<(usize, usize, usize)> {
    // (all launches of one size: a slot of probabilities is written again as a whole)
    let joined = (1..=joined_pages(room, heads, pages)).rev().find(|n| pages.is_multiple_of(*n)).unwrap_or(0);
    if joined == 0 || pages.div_ceil(joined) > places {
        return (0..heads * pages).map(|u| (u, 1, 1)).collect();
    }
    (0..pages).step_by(joined).map(|p| (p * heads, heads, joined)).collect()
}

/// Queries-as-rows pipeline over `N` score slots and `N` probability slots, taken in turns.
///
/// Issue order: `Q K^T[i] -> P V[i - N + 1] -> softmax[i]`. The matrix engine works through its
/// products in that order, so with two slots `P V[i - 1]` waits for the softmax that `Q K^T[i]`
/// ran beside, and each unit has one point where both engine kinds wait for each other. A third
/// slot puts a whole unit between a softmax and its product.
pub(crate) struct RowPipeline<'a, 'k, const N: usize = 2> {
    kernels: &'a RowPageKernels<'k>,
    rows: u32,
    dim: u32,
    score_slots: [Span; N],
    prob_slots: [Span; N],
    last_sm: [Option<usize>; N],
    last_pv: [Vec<usize>; N],
    next: usize,
    held: std::collections::VecDeque<(Vec<Operation>, usize, usize)>,
    fp8: bool,
    /// Places for the scores of joined launches, one for each, that no launch has taken yet.
    places: std::collections::VecDeque<Span>,
    /// The units of a launch, once there was one: a slot of probabilities is written again in the same size.
    units: Option<u32>,
}

impl<'a, 'k, const N: usize> RowPipeline<'a, 'k, N> {
    // TODO(proof #1217): all slots are pairwise disjoint, so `Q K^T[i]` never
    // overwrites scores still read by `softmax[i-N]` and `softmax[i]` never overwrites
    // probabilities still read by `P V[i-N]`.
    pub(crate) fn new(
        kernels: &'a RowPageKernels<'k>,
        rows: u32,
        dim: u32,
        score_slots: [Span; N],
        prob_slots: [Span; N],
    ) -> Result<Self, Error> {
        let all = [score_slots, prob_slots].concat();
        let apart = all
            .iter()
            .enumerate()
            .all(|(i, s)| all[..i].iter().all(|o| !o.overlaps(*s)));
        if !apart || N < 2 || rows == 0 || dim != 128 {
            return Err("row attention pipeline needs two disjoint slots of each kind and dim == 128".into());
        }
        Ok(Self {
            kernels,
            rows,
            dim,
            score_slots,
            prob_slots,
            last_sm: [None; N],
            last_pv: [const { Vec::new() }; N],
            next: 0,
            held: Default::default(),
            fp8: kernels.fp8,
            places: Default::default(),
            units: None,
        })
    }

    /// With `places` for the scores of joined launches ([`Self::run`]), all of one size.
    // TODO(proof #1217): the places are pairwise disjoint and overlap no slot.
    pub(crate) fn with_places(mut self, places: &[Span]) -> Result<Self, Error> {
        let slots = [self.score_slots, self.prob_slots].concat();
        let apart = places.iter().enumerate().all(|(i, p)| slots.iter().chain(&places[..i]).all(|o| !o.overlaps(*p)));
        if !apart || places.iter().any(|p| p.bytes() != places[0].bytes()) {
            return Err("the scores of joined launches need disjoint places of one size".into());
        }
        self.places = places.iter().copied().collect();
        Ok(self)
    }

    fn release(&mut self, nodes: &mut Vec<Node>) -> Option<usize> {
        let (products, sm_id, slot) = self.held.pop_front()?;
        self.last_pv[slot].clear();
        for op in products {
            self.last_pv[slot].push(nodes.len());
            nodes.push(Node { op, after: vec![sm_id] });
        }
        self.last_pv[slot].last().copied()
    }

    /// Issue any pending `P V` without consuming the pipeline (e.g. before a chunk combine).
    #[allow(dead_code)]
    pub(crate) fn flush(&mut self, nodes: &mut Vec<Node>) -> Option<usize> {
        let mut last = None;
        while let Some(id) = self.release(nodes) {
            last = Some(id);
        }
        last
    }

    /// Issue the last units' `P V` and finish the pipeline.
    pub(crate) fn finish(mut self, nodes: &mut Vec<Node>) -> Option<usize> {
        self.flush(nodes)
    }

    /// Append one unit: `Q K^T`, release the `P V` of `N - 1` units before, `softmax`, hold this unit's `P V`.
    /// `extra_after` lets callers gate a new chunk's `P V` / `softmax` behind an earlier chunk combine
    /// when `partial` / `stats` buffers are reused across chunks inside one multi-chunk DAG.
    pub(crate) fn unit(
        &mut self,
        b: &impl RowBinder,
        nodes: &mut Vec<Node>,
        u: &RowUnit,
        extra_sm_after: Option<usize>,
        extra_pv_after: Option<usize>,
    ) -> Result<usize, Error> {
        let run = RowRun {
            queries: &[u.queries],
            keys: &[u.keys],
            values: &[u.values_pair],
            key_rows: u.key_rows,
            partial: u.partial,
            stats: u.stats,
            mask: u.mask,
            block: u.block,
        };
        let id = self.launch(b, nodes, &run)?;
        // (the softmax precedes the `P V`, so waiting there gates both)
        for ex in [extra_sm_after, extra_pv_after].into_iter().flatten() {
            if !nodes[id].after.contains(&ex) {
                nodes[id].after.push(ex);
            }
        }
        Ok(id)
    }

    /// Append the units of a run, as many pages to a softmax launch as a slot holds, and one `P V` for the rows of all heads of
    /// a page. Steps of few rows then start a few full operations instead of many tiny ones. The sums stay those of single
    /// units: a page of a head is one row of scores, one maximum and one product row whatever is launched beside it.
    /// `started` is called once, behind the first launch, which has released the last `P V` of what came before.
    pub(crate) fn run(
        &mut self,
        b: &impl RowBinder,
        nodes: &mut Vec<Node>,
        r: &RowRun<'_>,
        mut started: impl FnMut(&mut Vec<Node>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let (heads, pages) = (r.queries.len(), r.values.len());
        if heads == 0 || pages == 0 || r.keys.len() != heads * pages {
            return Err(format!("a run of {pages} pages and {heads} heads has {} key pages", r.keys.len()).into());
        }
        let unit = matrix_bytes(self.rows, r.key_rows, 2);
        let room = self.prob_slots.iter().chain(self.places.front()).map(|s| s.bytes()).min().unwrap_or(0) / unit;
        let (part, stat) = (matrix_bytes(self.rows, 256, 4), matrix_bytes(self.rows, 128, 4));
        for (i, (first, h, n)) in launches(room, self.places.len(), heads, pages).into_iter().enumerate() {
            let (page, head, units) = (first / heads, first % heads, h * n);
            let one = RowRun {
                queries: &r.queries[head..head + h],
                keys: &r.keys[first..first + units],
                values: &r.values[page..page + n],
                partial: r.partial.subspan(first as u64 * part, units as u64 * part)?,
                stats: r.stats.subspan(first as u64 * stat, units as u64 * stat)?,
                mask: r.mask.pages_on(page as u32 * r.key_rows)?,
                ..*r
            };
            self.launch(b, nodes, &one)?;
            if i == 0 {
                started(nodes)?;
            }
        }
        Ok(())
    }

    /// The operations of units that share one softmax launch: a `Q K^T` each, the launch, and a `P V` for each page.
    fn launch(&mut self, b: &impl RowBinder, nodes: &mut Vec<Node>, u: &RowRun<'_>) -> Result<usize, Error> {
        let slot = self.next;
        self.next = (slot + 1) % N;
        let (heads, pages) = (u.queries.len() as u32, u.values.len() as u32);
        let units = heads * pages;
        let one_sc = matrix_bytes(self.rows, u.key_rows, 2);
        let el: u64 = if self.fp8 { 1 } else { 2 };
        let one_pr = matrix_bytes(self.rows, u.key_rows, el);
        let before = *self.units.get_or_insert(units);
        if before != units {
            return Err(format!("a program of row attention launches {before} units and then {units}").into());
        }
        // (a place of its own has no earlier reader to wait for)
        let (scores, reader) = if units == 1 {
            (self.score_slots[slot], self.last_sm[slot])
        } else {
            (self.places.pop_front().ok_or("a joined launch of row attention has no place for its scores")?, None)
        };
        let sc = scores.subspan(0, u64::from(units) * one_sc)?;
        let pr = self.prob_slots[slot].subspan(0, u64::from(units) * one_pr)?;
        let stats_out = u.stats.subspan(0, u64::from(units) * 64 * 2 * u64::from(self.rows) * 4)?;

        // 1) S = Q K^T -> score_slots[slot], unit after unit
        let mut sm_after = Vec::with_capacity(units as usize + 2);
        for (i, &keys) in u.keys.iter().enumerate() {
            let q = u.queries[i % heads as usize].subspan(0, matrix_bytes(self.rows, self.dim, 2))?;
            let k = keys.subspan(0, matrix_bytes(u.key_rows, self.dim, 2))?;
            let to = sc.subspan(i as u64 * one_sc, one_sc)?;
            let qk = Gemm::bf16_nk(
                self.rows,
                self.dim,
                u.key_rows,
                bf(q, self.dim),
                bf(k, self.dim),
                bf(to, u.key_rows),
            )
            .map_err(|e| format!("row QKt {}x{}x{}: {e}", self.rows, self.dim, u.key_rows))?;
            let qk = match self.rows {
                1024..=8192 => qk.with_row_block(512).unwrap_or(qk),
                256 | 512 => qk.with_row_block(256).unwrap_or(qk),
                128 => qk.with_row_block(128).unwrap_or(qk),
                _ => qk,
            };
            sm_after.push(nodes.len());
            nodes.push(Node {
                op: Operation::Gemm(qk),
                after: reader.into_iter().collect(),
            });
        }

        // 2) Overlap an earlier launch's P V on MME while TPC runs softmax
        if self.held.len() + 1 == N {
            self.release(nodes);
        }

        // 3) Softmax: score_slots[slot] -> prob_slots[slot] + stats_out
        let (kernel, cursor, scalars) = match u.mask {
            RowMask::Causal { cursor, block_t, coff, pbase } => (
                match (self.fp8, u.block.is_some()) {
                    (false, false) => RowKernel::SoftmaxBf,
                    (false, true) => RowKernel::SoftmaxTree,
                    (true, false) => RowKernel::SoftmaxF8,
                    (true, true) => RowKernel::SoftmaxTreeF8,
                },
                cursor,
                [block_t, pages, coff, pbase],
            ),
            RowMask::Ring { cursor, block_t, t0, window, ring } => (
                match (self.fp8, u.block.is_some()) {
                    (false, false) => RowKernel::SoftmaxRing,
                    (false, true) => RowKernel::SoftmaxRingTree,
                    (true, false) => RowKernel::SoftmaxRingF8,
                    (true, true) => RowKernel::SoftmaxRingTreeF8,
                },
                cursor,
                [block_t, t0, window, ring],
            ),
        };
        let (scores, sums) = ([u.key_rows, self.rows, units], [64, 2, self.rows, units]);
        let mut views: Vec<(Span, &[u32])> = vec![(sc, &scores), (cursor, &[1])];
        views.extend(u.block.map(|table| (table, &[BLOCK_TABLE][..])));
        views.extend([(pr, &scores[..]), (stats_out, &sums[..])]);
        let sm_op = Operation::Tpc(self.kernels.launch(b, kernel, &views, &scalars, space([self.rows, units], softmax_box(self.rows, units)))?);
        let sm_id = nodes.len();
        self.last_sm[slot] = Some(sm_id);
        sm_after.extend_from_slice(&self.last_pv[slot]);
        nodes.push(Node {
            op: sm_op,
            after: sm_after,
        });

        // 4) Hold P V: prob_slots[slot] @ V_pair[keys, 256] -> partial[rows of the page's heads, 256] F32
        let rows = self.rows * heads;
        let (page_pr, page_part) = (u64::from(heads) * one_pr, matrix_bytes(rows, 256, 4));
        let mut held = Vec::with_capacity(pages as usize);
        for (page, values) in u.values.iter().enumerate() {
            let pr = pr.subspan(page as u64 * page_pr, page_pr)?;
            let v = values.subspan(0, matrix_bytes(u.key_rows, 256, el))?;
            let part_out = u.partial.subspan(page as u64 * page_part, page_part)?;
            let out = Fp32Matrix::new(part_out.address(), part_out.bytes(), 256);
            let pv = if self.fp8 {
                Fp32Gemm::fp8_143(rows, u.key_rows, 256, BLayout::Kn, fp8(pr, u.key_rows), fp8(v, 256), out)
            } else {
                Fp32Gemm::new(rows, u.key_rows, 256, BLayout::Kn, bf(pr, u.key_rows), bf(v, 256), out)
            }
            .map_err(|e| format!("row PV256 {rows}x{}x256: {e}", u.key_rows))?;
            held.push(Operation::Fp32(if self.fp8 && rows >= 1024 {
                // (a page of FP8 values stays in the matrix engine's input buffers over all rows)
                pv.with_split_loop(true).ok_or("FP8 value rows")?
            } else if rows >= 1024 {
                pv.with_split_loop(false).or_else(|| pv.with_split_rows()).unwrap_or(pv)
            } else if rows >= 256 {
                pv.with_split_rows().unwrap_or(pv)
            } else {
                pv
            }));
        }
        self.held.push_back((held, sm_id, slot));
        Ok(sm_id)
    }
}

/// Partition helper re-exported for callers slicing page/head views.
#[allow(dead_code)]
pub(crate) fn slice(span: Span, count: u64, index: u64) -> Result<Span, Error> {
    part(span, count, index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    #[test]
    fn boxes_cover_rows_in_even_strips_for_row_pair_kernels() {
        for (rows, groups) in [(16, 2), (256, 2), (1024, 16), (1024, 1)] {
            let s = softmax_box(rows, groups);
            assert!(s[0] >= 2 && s[0] % 2 == 0 && s[0] <= rows, "softmax ({rows},{groups}) -> {s:?}");
        }
    }

    #[test]
    fn a_run_is_joined_only_where_every_launch_has_a_place_for_its_scores() {
        for room in [1u64, 2, 3, 4, 8, 16] {
            for places in [0usize, 1, 2, 4] {
                for heads in [1usize, 2] {
                    for pages in 1..=4usize {
                        let all = launches(room, places, heads, pages);
                        // every unit once, in order
                        let units: Vec<usize> = all.iter().flat_map(|&(first, h, n)| first..first + h * n).collect();
                        assert_eq!(units, (0..heads * pages).collect::<Vec<_>>(), "{room} {places} {heads} {pages}");
                        let joined = all.iter().filter(|(_, h, n)| h * n > 1).count();
                        assert!(joined == 0 || joined == all.len() && joined <= places, "{room} {places} {heads} {pages}");
                        assert!(all.iter().all(|(_, h, n)| (h * n) as u64 <= room.max(1)));
                    }
                }
            }
        }
        assert_eq!(launches(8, 1, 2, 4), [(0, 2, 4)]);
        assert_eq!(launches(4, 3, 2, 3), [(0, 2, 1), (2, 2, 1), (4, 2, 1)]);
        assert_eq!(launches(8, 0, 2, 4).len(), 8);
        assert_eq!(launches(2, 4, 2, 4), [(0, 2, 1), (2, 2, 1), (4, 2, 1), (6, 2, 1)]);
    }

    /// The programs of several lanes: a page of each lane after the other, in slots of one page. With a place for the scores of every
    /// launch the SDK takes them, and one launch more is refused by name before that.
    #[test]
    fn joined_launches_of_many_lanes_never_share_a_place() {
        let mut ar = Arena::hbm(0x1001_6000_8000_0000, 8 << 30).unwrap();
        let mut take = |bytes: u64| ar.persistent(bytes, 128).unwrap();
        let (rows, keys, lanes) = (16u32, 4096u32, 16usize);
        let page = 2 * matrix_bytes(rows, keys, 2);
        for fp8 in [false, true] {
            let slots: Vec<Span> = (0..4 + lanes).map(|_| take(page)).collect();
            let (q, k, v, line) = (take(2 * matrix_bytes(rows, 128, 2)), take(2 * matrix_bytes(keys, 128, 2)), take(matrix_bytes(keys, 256, 2)), take(128));
            let half = |s: Span| [s.subspan(0, s.bytes() / 2).unwrap(), s.subspan(s.bytes() / 2, s.bytes() / 2).unwrap()];
            let sums: Vec<[Span; 2]> = (0..=lanes).map(|_| [take(2 * matrix_bytes(rows, 256, 4)), take(2 * matrix_bytes(rows, 128, 4))]).collect();
            let owned = [&slots[..], &[q, k, v, line], &sums.concat()].concat();
            let (b, rk) = (HostBinder::new(&owned).unwrap(), RowPageKernels::on_host(fp8));
            let build = |runs: usize| -> Result<Vec<Node>, Error> {
                let mut nodes = Vec::new();
                let mut pipe = RowPipeline::<2>::new(&rk, rows, 128, [slots[0], slots[1]], [slots[2], slots[3]])?.with_places(&slots[4..])?;
                for [partial, stats] in &sums[..runs] {
                    pipe.run(&b, &mut nodes, &RowRun {
                        queries: &half(q), keys: &half(k), values: &[v], key_rows: keys, partial: *partial, stats: *stats,
                        mask: RowMask::Causal { cursor: line.subspan(0, 4)?, block_t: 1, coff: 0, pbase: 0 }, block: None,
                    }, |_| Ok(()))?;
                }
                pipe.finish(&mut nodes);
                Ok(nodes)
            };
            b.edges(build(lanes).unwrap(), &slots[..4]).unwrap_or_else(|e| panic!("FP8 values {fp8}: {e}"));
            assert!(build(lanes + 1).err().unwrap().to_string().contains("launches 2 units and then 1"));
        }
    }

    #[test]
    fn launches_join_whole_pages_that_fit_a_slot() {
        // (units a slot holds, heads, pages) -> pages of a launch
        for ((room, heads, pages), joined) in [((16, 2, 4), 4), ((8, 2, 4), 4), ((5, 2, 4), 2), ((2, 2, 4), 1), ((1, 2, 4), 0), ((16, 1, 4), 0), ((16, 2, 1), 1)] {
            assert_eq!(joined_pages(room, heads, pages), joined, "{room} units, {heads} heads, {pages} pages");
        }
        // A launch of a chunk gives every core a box, in rows by twos.
        assert_eq!((softmax_box(16, 8), softmax_box(16, 2), softmax_box(16, 1)), ([6, 1], [2, 1], [2, 1]));
    }

    #[test]
    fn merges_use_the_cores_in_even_strips() {
        for (rows, groups, fullest) in [(1024, 16, 684), (16, 2, 2), (256, 2, 22), (16, 32, 22), (16, 8, 6), (1, 2, 1)] {
            let [r, g] = combine_box(rows, groups);
            assert!(rows.div_ceil(r) * groups.div_ceil(g) <= CORES, "({rows},{groups}) -> [{r},{g}]");
            assert!(r <= rows && g <= groups && (r % 2 == 0 || r == rows), "({rows},{groups}) -> [{r},{g}]");
            assert_eq!(r * g, fullest, "({rows},{groups}) -> [{r},{g}]");
        }
    }

    /// The FP8 softmax rounds by key position in blocks of 512 keys: its pages start on one.
    #[test]
    fn pages_start_on_a_block_of_the_rounding() {
        let slab = Arena::hbm(0x1001_6000_0000_0000, 1 << 28).unwrap().backing();
        let view = |i: u64, el: Element, dims: &[u32]| {
            let bytes = dims.iter().fold(el.bytes(), |p, &d| p * u64::from(d));
            Tensor::dense(slab.subspan(i << 26, bytes).unwrap(), dims).unwrap()
        };
        for weights in [Bf16, Fp8_143] {
            let t = [view(0, Bf16, &[4096, 32, 1]), view(1, I32, &[1]), view(2, weights, &[4096, 32, 1]), view(3, F32, &[64, 2, 32, 1])];
            let takes = |pbase: u32| softmax_contract(weights, &t, &[16, 1, 0, pbase], &space([32, 1], [2, 1])).is_ok();
            assert!([0, 512, 4096, 1 << 20].into_iter().all(takes));
            assert!(![1, 256, 4096 + 128].into_iter().any(takes));
        }
    }

    /// A window's ring is whole blocks of its softmax: the last block of any other ring would end past the row.
    #[test]
    fn rings_are_whole_blocks_of_their_softmax() {
        let slab = Arena::hbm(0x1001_6000_0000_0000, 1 << 26).unwrap().backing();
        let takes = |weights: Element, ring: u32| {
            let rows = 32u32;
            let view = |i: u64, el: Element, dims: &[u32]| {
                let bytes = dims.iter().fold(el.bytes(), |p, &d| p * u64::from(d));
                Tensor::dense(slab.subspan(i << 24, bytes).unwrap(), dims).unwrap()
            };
            let t = [
                view(0, Bf16, &[ring, rows, 1]),
                view(1, I32, &[1]),
                view(2, weights, &[ring, rows, 1]),
                view(3, F32, &[64, 2, rows, 1]),
            ];
            ring_contract(weights, &t, &[16, 0, 256, ring], &space([rows, 1], [2, 1])).is_ok()
        };
        for ring in [512, 1024, 2560, 4096] {
            assert!(takes(Bf16, ring) && takes(Fp8_143, ring), "{ring}");
        }
        for ring in [256, 768, 2304] {
            assert!(takes(Bf16, ring) && !takes(Fp8_143, ring), "{ring}");
        }
        assert!(!takes(Bf16, 640) && !takes(Fp8_143, 640));
    }

    /// The FP8 value product of every page and window width stays one looped operation.
    #[test]
    fn fp8_values_multiply_in_one_loop() {
        let at = 0x1001_6000_0000_0000;
        for keys in [2560u32, 4096] {
            let (m, k) = (u64::from(1024u32), u64::from(keys));
            let g = Fp32Gemm::fp8_143(
                1024,
                keys,
                256,
                BLayout::Kn,
                Fp8Matrix::new(at, m * k, keys, 7),
                Fp8Matrix::new(at + (32 << 20), k * 256, 256, 7),
                Fp32Matrix::new(at + (64 << 20), m * 256 * 4, 256),
            );
            assert!(g.unwrap().with_split_loop(true).is_some(), "{keys} keys");
        }
    }

    #[test]
    fn all_row_kernel_pins_are_nonzero() {
        for d in &DEFS {
            assert!(d.pin.iter().any(|&b| b != 0), "zero pin for {}", d.file);
        }
    }
}
