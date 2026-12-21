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
use crate::engine::direct_abi::pin;
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    kernel::Kernel as Elf,
    packets::{
        dag::{EdmaTransfer, Node, Operation},
        PacketError,
    },
    runtime::dag::{DagBinder, DagSession, StagedKernel},
    tpc::{
        Authenticated, Cache, Element,
        Element::{Bf16, F32, I32},
        IndexSpace, KernelSpec, Launch,
        Operand::{self, Input, Output},
        Tensor,
    },
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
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
}

const COUNT: usize = 6;

struct Def {
    file: &'static str,
    pin: [u8; 48],
    operands: &'static [Operand],
    scalars: usize,
    validate: fn(&[Tensor], &[u32], &IndexSpace) -> Result<(), PacketError>,
}

const DEFS: [Def; COUNT] = [
    Def {
        file: "attn_cursors_gaudi2.o",
        pin: pin("2457deeb283cea0536f5af41683e3d4827424503335caad7fa46cb9caec81689bef1b0dbcc07f6eccfab118037dba64c"),
        operands: &[Input(I32), Output(I32)],
        scalars: 1,
        validate: cursors_contract,
    },
    Def {
        file: "attn_softmax16_bf_gaudi2.o",
        pin: pin("8fab38799b77492472f99c0ff533e6fd059b16c456baa48f943fcbcb0e9f6a83afa7fdce160d348b8cad9ec46ca387f4"),
        operands: &[Input(Bf16), Input(I32), Output(Bf16), Output(F32)],
        scalars: 4,
        validate: softmax_bf_contract,
    },
    Def {
        file: "attn_softmax16_ring_gaudi2.o",
        pin: pin("e2e370942478c3e90c3643f91e75cee6365a324df37d64f267075ab355bbbac00539823461367ed1b0228e08492e6745"),
        operands: &[Input(Bf16), Input(I32), Output(Bf16), Output(F32)],
        scalars: 4,
        validate: softmax_ring_contract,
    },
    Def {
        file: "attn128_combine_vp_gaudi2.o",
        pin: pin("85ddc84959df88186e64937f1e63aa795162a9de407d4b8a5e7cba25e6e4a0560426fc81157ee25211976be220b2bf9e"),
        operands: &[Input(F32), Input(F32), Output(F32)],
        scalars: 1,
        validate: combine_vp_contract,
    },
    Def {
        file: "attn128_combine_vp_acc_gaudi2.o",
        pin: pin("27c9ad87380e9309d5eddaf527b873c8b94811094e705f0c04917e92dd15e4f0494ddd9d8b757527020973a1666eddce"),
        operands: &[Input(F32), Input(F32), Output(F32), Output(F32)],
        scalars: 2,
        validate: combine_vp_acc_contract,
    },
    Def {
        file: "attn128_combinex_gaudi2.o",
        pin: pin("2afab3b07e5db186860e532ca7ade7f8dd9de6c325036ca82985468af2aed80378cab4f1265753517f85570e8722c2f5"),
        operands: &[Input(F32), Input(F32), Output(F32)],
        scalars: 1,
        validate: combine_finish_contract,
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

// TODO(rusty-bends-overhaul): cursors writes word 0 of each 128-byte line g in 0..groups.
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

// TODO(rusty-bends-overhaul): attn_softmax16_bf reads [C, R, B] scores and cursor[0] and
// writes [C, R, B] BF16 weights and [64, 2, R, B] F32 stats within their dense views.
fn softmax_bf_contract(t: &[Tensor], scalars: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [scores, cursor, probs, stats] = t else { return Err(PacketError::Job) };
    let (Some(sd), Some(cd), Some(pd), Some(td)) = (
        dims(scores, Bf16, 3),
        dims(cursor, I32, 1),
        dims(probs, Bf16, 3),
        dims(stats, F32, 4),
    ) else {
        return Err(PacketError::Job);
    };
    let &[block_t, nch, _coff, _pbase] = scalars else { return Err(PacketError::Job) };
    ok(sd == pd
        && sd[0] > 0
        && sd[0] <= 4096
        && sd[0].is_multiple_of(512)
        && sd[1] > 0
        && sd[2] > 0
        && nch > 0
        && sd[2].is_multiple_of(nch)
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

// TODO(rusty-bends-overhaul): attn_softmax16_ring reads [ring, R, B] scores and cursor[0] and
// writes [ring, R, B] BF16 weights and [64, 2, R, B] F32 stats within their dense views.
fn softmax_ring_contract(t: &[Tensor], scalars: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [scores, cursor, probs, stats] = t else { return Err(PacketError::Job) };
    let (Some(sd), Some(cd), Some(pd), Some(td)) = (
        dims(scores, Bf16, 3),
        dims(cursor, I32, 1),
        dims(probs, Bf16, 3),
        dims(stats, F32, 4),
    ) else {
        return Err(PacketError::Job);
    };
    let &[block_t, _t0, window, ring] = scalars else { return Err(PacketError::Job) };
    ok(sd == pd
        && ring == sd[0]
        && ring > 0
        && ring <= 4096
        && ring.is_multiple_of(256)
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

// TODO(rusty-bends-overhaul): combine_vp reads head (g & 1) * 128..+128 from [256, R, G*nch]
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

// TODO(rusty-bends-overhaul): combine_vp_acc folds [256, R, G*nch] partials into [128, R, G]
// ao_acc and [64, 2, R, G] stats_acc without aliasing inputs and outputs.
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
    ok(nch > 0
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

// TODO(rusty-bends-overhaul): combine_finish reads [128, R, G] ao_acc and [64, 2, R, G] stats_acc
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
pub(crate) struct RowPageTexts {
    files: [Vec<u8>; COUNT],
}

impl RowPageTexts {
    pub(crate) fn load(dir: &Path) -> Result<Self, Error> {
        let mut files: [Vec<u8>; COUNT] = Default::default();
        for (def, slot) in DEFS.iter().zip(&mut files) {
            let bytes = std::fs::read(dir.join(def.file))
                .map_err(|e| format!("load {}: {e}", def.file))?;
            if bytes.is_empty() || bytes.len() > 2 << 20 {
                return Err(format!("invalid kernel size of {}", def.file).into());
            }
            *slot = bytes;
        }
        let texts = Self { files };
        for i in 0..COUNT {
            texts.authenticate(i)?;
        }
        Ok(texts)
    }

    fn authenticate(&self, i: usize) -> Result<Authenticated<'_>, Error> {
        let def = &DEFS[i];
        KernelSpec {
            text_sha384: def.pin,
            operands: def.operands,
            scalar_words: def.scalars,
            validate: def.validate,
        }
        .authenticate(Elf::elf(&self.files[i], ".text")?)
        .map_err(|e| format!("authenticate {}: {e}", def.file).into())
    }

    pub(crate) fn stage(&self, session: &mut DagSession) -> Result<RowPageKernels<'_>, Error> {
        let mut code = Vec::with_capacity(COUNT);
        let mut handles = Vec::with_capacity(COUNT);
        for i in 0..COUNT {
            let k = self.authenticate(i)?;
            handles.push(session.stage_kernel(&k)?);
            code.push(k);
        }
        Ok(RowPageKernels { code, handles })
    }
}

pub(crate) struct RowPageKernels<'k> {
    code: Vec<Authenticated<'k>>,
    handles: Vec<StagedKernel>,
}

impl RowPageKernels<'_> {
    pub(crate) fn launch(
        &self,
        b: &DagBinder<'_>,
        kernel: RowKernel,
        views: &[(Span, &[u32])],
        scalars: &[u32],
        sp: IndexSpace,
    ) -> Result<Launch, Error> {
        let i = kernel as usize;
        let tensors = views
            .iter()
            .map(|&(span, dims)| Tensor::dense(span, dims))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("{}: {e}", DEFS[i].file))?;
        b.tpc_launch(
            self.handles[i],
            &self.code[i],
            &tensors,
            scalars,
            sp,
            Cache::Prefetch,
        )
        .map_err(|e| format!("bind {}: {e}", DEFS[i].file).into())
    }
}

fn bf(s: Span, stride: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), stride)
}

/// Device-side group cursor table launch (`attn_cursors_gaudi2.o`): fills `groups` 128-byte lines
/// with `cur - g * group_keys`.
pub(crate) fn cursors(
    b: &DagBinder<'_>,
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
    b: &DagBinder<'_>,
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

/// Online group-accumulating paired-V combine (`attn128_combine_vp_acc_gaudi2.o`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn combine_vp_acc(
    b: &DagBinder<'_>,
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
        RowKernel::CombineVpAcc,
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
    b: &DagBinder<'_>,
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

/// Box split across 24 TPC cores, keeping box row height even so `ROW_PAIR` pairs every row.
fn combine_box(rows: u32, groups: u32) -> [u32; 2] {
    if groups >= CORES {
        [rows, box_edge(groups, CORES)]
    } else {
        let per = (CORES / groups.max(1)).max(1);
        let mut r = box_edge(rows, per);
        if rows >= 2 && r % 2 == 1 {
            r += 1;
        }
        [r.min(rows), 1]
    }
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

/// Operands of one queries-as-rows unit (`Q [rows, 128]`, `K [keys, 128]`, `V [keys, 256]`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowUnit {
    pub(crate) queries: Span,
    pub(crate) keys: Span,
    pub(crate) key_rows: u32,
    pub(crate) values_pair: Span,
    pub(crate) partial: Span,
    pub(crate) stats: Span,
    pub(crate) mask: RowMask,
}

/// Ping-pong queries-as-rows pipeline over two score slots and two probability slots.
///
/// Issue order: `Q K^T[i] -> P V[i - 1] -> softmax[i]`, so MME stays continuously busy while
/// TPC softmax overlaps the adjacent MME products.
pub(crate) struct RowPipeline<'a, 'k> {
    kernels: &'a RowPageKernels<'k>,
    rows: u32,
    dim: u32,
    score_slots: [Span; 2],
    prob_slots: [Span; 2],
    last_sm: [Option<usize>; 2],
    last_pv: [Option<usize>; 2],
    next: usize,
    held: Option<(Operation, usize, usize)>,
}

impl<'a, 'k> RowPipeline<'a, 'k> {
    // TODO(rusty-bends-overhaul): all four ping-pong slots are pairwise disjoint, so
    // `Q K^T[i]` never overwrites scores still read by `softmax[i-2]` and `softmax[i]`
    // never overwrites probabilities still read by `P V[i-2]`.
    pub(crate) fn new(
        kernels: &'a RowPageKernels<'k>,
        rows: u32,
        dim: u32,
        score_slots: [Span; 2],
        prob_slots: [Span; 2],
    ) -> Result<Self, Error> {
        let all = [score_slots[0], score_slots[1], prob_slots[0], prob_slots[1]];
        let apart = all
            .iter()
            .enumerate()
            .all(|(i, s)| all[..i].iter().all(|o| !o.overlaps(*s)));
        if !apart || rows == 0 || dim != 128 {
            return Err("row attention pipeline needs four disjoint slots and dim == 128".into());
        }
        Ok(Self {
            kernels,
            rows,
            dim,
            score_slots,
            prob_slots,
            last_sm: [None; 2],
            last_pv: [None; 2],
            next: 0,
            held: None,
        })
    }

    fn release(&mut self, nodes: &mut Vec<Node>) -> Option<usize> {
        let (pv, sm_id, slot) = self.held.take()?;
        let id = nodes.len();
        self.last_pv[slot] = Some(id);
        nodes.push(Node {
            op: pv,
            after: vec![sm_id],
        });
        Some(id)
    }

    /// Issue any pending `P V` without consuming the pipeline (e.g. before a chunk combine).
    #[allow(dead_code)]
    pub(crate) fn flush(&mut self, nodes: &mut Vec<Node>) -> Option<usize> {
        self.release(nodes)
    }

    /// Issue the final unit's `P V` and finish the pipeline.
    pub(crate) fn finish(mut self, nodes: &mut Vec<Node>) -> Option<usize> {
        self.release(nodes)
    }

    /// Append one unit: `Q K^T`, release previous `P V`, `softmax`, hold this unit's `P V`.
    /// `extra_after` lets callers gate a new chunk's `P V` / `softmax` behind an earlier chunk combine
    /// when `partial` / `stats` buffers are reused across chunks inside one multi-chunk DAG.
    pub(crate) fn unit(
        &mut self,
        b: &DagBinder<'_>,
        nodes: &mut Vec<Node>,
        u: &RowUnit,
        extra_sm_after: Option<usize>,
        extra_pv_after: Option<usize>,
    ) -> Result<usize, Error> {
        let slot = self.next;
        self.next ^= 1;
        let sc_bytes = matrix_bytes(self.rows, u.key_rows, 2);
        let sc = self.score_slots[slot].subspan(0, sc_bytes)?;
        let pr = self.prob_slots[slot].subspan(0, sc_bytes)?;
        let q = u.queries.subspan(0, matrix_bytes(self.rows, self.dim, 2))?;
        let k = u.keys.subspan(0, matrix_bytes(u.key_rows, self.dim, 2))?;
        let v = u.values_pair.subspan(0, matrix_bytes(u.key_rows, 256, 2))?;
        let part_out = u.partial.subspan(0, matrix_bytes(self.rows, 256, 4))?;
        let stats_out = u.stats.subspan(0, 64 * 2 * u64::from(self.rows) * 4)?;

        // 1) S = Q K^T -> score_slots[slot]
        let qk = Gemm::bf16_nk(
            self.rows,
            self.dim,
            u.key_rows,
            bf(q, self.dim),
            bf(k, self.dim),
            bf(sc, u.key_rows),
        )
        .map_err(|e| format!("row QKt {}x{}x{}: {e}", self.rows, self.dim, u.key_rows))?;
        let qk = match self.rows {
            1024..=8192 => qk.with_row_block(512).unwrap_or(qk),
            256 | 512 => qk.with_row_block(256).unwrap_or(qk),
            128 => qk.with_row_block(128).unwrap_or(qk),
            _ => qk,
        };
        let qk_id = nodes.len();
        nodes.push(Node {
            op: Operation::Gemm(qk),
            after: self.last_sm[slot].into_iter().collect(),
        });

        // 2) Overlap previous unit's P V on MME while TPC runs softmax
        self.release(nodes);

        // 3) Softmax: score_slots[slot] -> prob_slots[slot] + stats_out
        let sm_op = match u.mask {
            RowMask::Causal { cursor, block_t, coff, pbase } => Operation::Tpc(self.kernels.launch(
                b,
                RowKernel::SoftmaxBf,
                &[
                    (sc, &[u.key_rows, self.rows, 1]),
                    (cursor, &[1]),
                    (pr, &[u.key_rows, self.rows, 1]),
                    (stats_out, &[64, 2, self.rows, 1]),
                ],
                &[block_t, 1, coff, pbase],
                space([self.rows, 1], softmax_box(self.rows, 1)),
            )?),
            RowMask::Ring { cursor, block_t, t0, window, ring } => Operation::Tpc(self.kernels.launch(
                b,
                RowKernel::SoftmaxRing,
                &[
                    (sc, &[u.key_rows, self.rows, 1]),
                    (cursor, &[1]),
                    (pr, &[u.key_rows, self.rows, 1]),
                    (stats_out, &[64, 2, self.rows, 1]),
                ],
                &[block_t, t0, window, ring],
                space([self.rows, 1], softmax_box(self.rows, 1)),
            )?),
        };
        let sm_id = nodes.len();
        self.last_sm[slot] = Some(sm_id);
        let mut sm_after = vec![qk_id];
        if let Some(prev_pv) = self.last_pv[slot] {
            sm_after.push(prev_pv);
        }
        if let Some(ex) = extra_sm_after {
            sm_after.push(ex);
        }
        nodes.push(Node {
            op: sm_op,
            after: sm_after,
        });

        // 4) Hold P V: prob_slots[slot] @ V_pair[keys, 256] -> partial[rows, 256] F32
        let pv = Fp32Gemm::new(
            self.rows,
            u.key_rows,
            256,
            BLayout::Kn,
            bf(pr, u.key_rows),
            bf(v, 256),
            Fp32Matrix::new(part_out.address(), part_out.bytes(), 256),
        )
        .map_err(|e| format!("row PV256 {}x{}x256: {e}", self.rows, u.key_rows))?;
        let pv = if self.rows >= 1024 {
            pv.with_split_loop(false).or_else(|| pv.with_split_rows()).unwrap_or(pv)
        } else if self.rows >= 256 {
            pv.with_split_rows().unwrap_or(pv)
        } else {
            pv
        };
        // If `extra_pv_after` is set (reusing partial buffer across chunks), attach it via a
        // wait on `sm_id` or wait directly when released; simplest is encoding it on `sm_id`
        // since `sm_id` precedes `pv` and is cheap to gate.
        if let Some(ex) = extra_pv_after {
            if !nodes[sm_id].after.contains(&ex) {
                nodes[sm_id].after.push(ex);
            }
        }
        self.held = Some((Operation::Fp32(pv), sm_id, slot));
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

    #[test]
    fn boxes_cover_rows_in_even_strips_for_row_pair_kernels() {
        for (rows, groups) in [(16, 2), (256, 2), (1024, 16), (1024, 1)] {
            let b = combine_box(rows, groups);
            assert!(b[0] >= 2 && b[0] % 2 == 0 && b[0] <= rows, "combine ({rows},{groups}) -> {b:?}");
            let s = softmax_box(rows, groups);
            assert!(s[0] >= 2 && s[0] % 2 == 0 && s[0] <= rows, "softmax ({rows},{groups}) -> {s:?}");
        }
    }

    #[test]
    fn all_six_row_kernel_pins_are_nonzero() {
        for d in &DEFS {
            assert!(d.pin.iter().any(|&b| b != 0), "zero pin for {}", d.file);
        }
    }
}
