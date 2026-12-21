//! On-card DFlash2 candidate selection for Direct-SCAL engines, shared by the model families.
//!
//! Runs the four pinned selector kernels (`df_topk1`, `df_topk2`, `df_score`, `df_walk`) and
//! the hidden-projection GEMM (`hidden @ hidden_projection^T`) on the card, returning only the
//! `rows - 1` drafted token IDs instead of downloading full-vocabulary draft logits to the host.
//!
//! Geometry (`vocab_pad`, `vocab`, `rows`, `hidden`, `rank`, `chunks`) comes from the caller's
//! model description; every kernel contract checks its tensor extents, alignment, disjointness
//! and VLM bounds before staging.
use crate::engine::direct_pages::kernels::{box_edge, space, CORES};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    kernel::Kernel as Elf,
    packets::{
        dag::{Node, Operation},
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
use g2cf_mme_desc::{Bf16Matrix, Gemm};
use std::path::Path;

pub(crate) type Error = Box<dyn std::error::Error>;

/// Top-K candidates extracted per draft row by `df_topk1` / `df_topk2` and scored by `df_score`.
pub(crate) const TOPK: u32 = 16;
/// Selector codebook rank expected by `df_score`.
pub(crate) const RANK: u32 = 256;
/// Default vocabulary chunk count for `df_topk1` / `df_topk2` (<= 32 keeps `df_topk2` in registers).
pub(crate) const DEFAULT_CHUNKS: u32 = 32;

const fn pin(hex: &str) -> [u8; 48] {
    let h = hex.as_bytes();
    assert!(h.len() == 96);
    let mut v = [0; 48];
    let mut i = 0;
    while i < h.len() {
        let n = match h[i] {
            c @ b'0'..=b'9' => c - b'0',
            c @ b'a'..=b'f' => c - b'a' + 10,
            _ => panic!("invalid pin"),
        };
        v[i / 2] = (v[i / 2] << 4) | n;
        i += 1;
    }
    v
}

pub(crate) const TOPK1_PIN: [u8; 48] = pin("1ab33abc82b2424e0702c39621a2b144ddd035a585a9cda2a0b210b53b92cae8f074de096468dca87bb6d0071a8aaab8");
pub(crate) const TOPK2_PIN: [u8; 48] = pin("90f44fd35632e484f7dd21726d99d60445e0f754c1ac80ca64346124a58bc2e040ed2aa63c15180c7e3a31c3f4ee9ca7");
pub(crate) const SCORE_PIN: [u8; 48] = pin("e42ffc994401261e43c96efd57139a310d705a221f539c91d06477be6a430c66364a3db0ba4d9e9e159e0d4b31d653da");
pub(crate) const WALK_PIN: [u8; 48] = pin("dd56b5d0630084a7b20f930fdf552900183a6b6e39ddef126b4990ea9ebc0f44f8dd87dac6b2a9e00865100694149951");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SelectKernel {
    Topk1 = 0,
    Topk2 = 1,
    Score = 2,
    Walk = 3,
}

const COUNT: usize = 4;

struct Def {
    file: &'static str,
    pin: [u8; 48],
    operands: &'static [Operand],
    scalars: usize,
    validate: fn(&[Tensor], &[u32], &IndexSpace) -> Result<(), PacketError>,
}

const DEFS: [Def; COUNT] = [
    Def {
        file: "df_topk1_gaudi2.o",
        pin: TOPK1_PIN,
        operands: &[Input(Bf16), Output(F32), Output(I32)],
        scalars: 2,
        validate: topk1_contract,
    },
    Def {
        file: "df_topk2_gaudi2.o",
        pin: TOPK2_PIN,
        operands: &[Input(F32), Input(I32), Output(I32), Output(F32)],
        scalars: 1,
        validate: topk2_contract,
    },
    Def {
        file: "df_score_gaudi2.o",
        pin: SCORE_PIN,
        operands: &[
            Input(I32),
            Input(F32),
            Input(Bf16),
            Input(Bf16),
            Input(Bf16),
            Input(I32),
            Output(F32),
        ],
        scalars: 0,
        validate: score_contract,
    },
    Def {
        file: "df_walk_gaudi2.o",
        pin: WALK_PIN,
        operands: &[Input(F32), Input(I32), Output(I32), Output(I32), Output(I32)],
        scalars: 0,
        validate: walk_contract,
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

// TODO(rusty-bends-overhaul): prove df_topk1's VLM buffer CODE[256] is never exceeded
// (2 * ceil(VB / CH) <= 256) and every point (c, t) writes inside pv/pi {64, CH, T}.
fn topk1_contract(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let [logits, pv, pi] = t else { return Err(PacketError::Job) };
    let (Some(ld), Some(pvd), Some(pid)) =
        (dims(logits, Bf16, 2), dims(pv, F32, 3), dims(pi, I32, 3))
    else {
        return Err(PacketError::Job);
    };
    let &[ch, vb] = scalars else { return Err(PacketError::Job) };
    let rows = ld[1];
    let nv = vb.checked_add(ch.saturating_sub(1)).map(|n| n / ch.max(1)).unwrap_or(u32::MAX);
    ok(ch > 0
        && ch <= 64
        && vb > 0
        && ld[0] == vb.saturating_mul(128)
        && nv <= 128
        && rows >= 2
        && pvd == [64, ch, rows, 1, 1]
        && pid == [64, ch, rows, 1, 1]
        && covers(space, [ch.saturating_mul(rows), 1, 1, 1, 1])
        && disjoint(logits, pv)
        && disjoint(logits, pi)
        && disjoint(pv, pi))
}

// TODO(rusty-bends-overhaul): prove df_topk2 reads CH <= 64 chunk lists per row and
// writes exact top-16 ids/vals {16, T} with disjoint inputs and outputs.
fn topk2_contract(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let [pv, pi, ids, vals] = t else { return Err(PacketError::Job) };
    let (Some(pvd), Some(pid), Some(id), Some(vd)) = (
        dims(pv, F32, 3),
        dims(pi, I32, 3),
        dims(ids, I32, 2),
        dims(vals, F32, 2),
    ) else {
        return Err(PacketError::Job);
    };
    let &[ch] = scalars else { return Err(PacketError::Job) };
    let rows = pvd[2];
    ok(ch > 0
        && ch <= 64
        && rows >= 2
        && pvd == [64, ch, rows, 1, 1]
        && pid == [64, ch, rows, 1, 1]
        && id == [TOPK, rows, 1, 1, 1]
        && vd == [TOPK, rows, 1, 1, 1]
        && covers(space, [rows, 1, 1, 1, 1])
        && disjoint(pv, ids)
        && disjoint(pv, vals)
        && disjoint(pi, ids)
        && disjoint(pi, vals)
        && disjoint(ids, vals))
}

// TODO(rusty-bends-overhaul): prove df_score indexes pred/succ only with in-vocab token IDs
// (ensured by masking padded logits below all real logits) and writes scores {16, 16, T-1}.
fn score_contract(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let [cand, unary, hproj, pred, succ, ids_blk, scores] = t else {
        return Err(PacketError::Job);
    };
    let (Some(cd), Some(ud), Some(hd), Some(pd), Some(sd), Some(id), Some(od)) = (
        dims(cand, I32, 2),
        dims(unary, F32, 2),
        dims(hproj, Bf16, 2),
        dims(pred, Bf16, 2),
        dims(succ, Bf16, 2),
        dims(ids_blk, I32, 1),
        dims(scores, F32, 3),
    ) else {
        return Err(PacketError::Job);
    };
    let rows = cd[1];
    let steps = rows.saturating_sub(1);
    ok(scalars.is_empty()
        && rows >= 2
        && cd == [TOPK, rows, 1, 1, 1]
        && ud == [TOPK, rows, 1, 1, 1]
        && hd == [RANK, rows, 1, 1, 1]
        && pd[0] == RANK
        && pd[1] > 0
        && sd == pd
        && id == [rows, 1, 1, 1, 1]
        && od == [TOPK, TOPK, steps, 1, 1]
        && covers(space, [steps, 1, 1, 1, 1])
        && t[..6].iter().all(|inp| disjoint(inp, scores)))
}

// TODO(rusty-bends-overhaul): prove df_walk reads scores {16, 16, S} and cand {16, S+1} and
// writes three disjoint {S} i32 outputs.
fn walk_contract(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let [scores, cand, drafts, alts, alts2] = t else { return Err(PacketError::Job) };
    let (Some(sd), Some(cd), Some(d0), Some(d1), Some(d2)) = (
        dims(scores, F32, 3),
        dims(cand, I32, 2),
        dims(drafts, I32, 1),
        dims(alts, I32, 1),
        dims(alts2, I32, 1),
    ) else {
        return Err(PacketError::Job);
    };
    let steps = sd[2];
    ok(scalars.is_empty()
        && steps >= 1
        && sd == [TOPK, TOPK, steps, 1, 1]
        && cd == [TOPK, steps + 1, 1, 1, 1]
        && d0 == [steps, 1, 1, 1, 1]
        && d1 == [steps, 1, 1, 1, 1]
        && d2 == [steps, 1, 1, 1, 1]
        && covers(space, [1, 1, 1, 1, 1])
        && disjoint(scores, drafts)
        && disjoint(scores, alts)
        && disjoint(scores, alts2)
        && disjoint(cand, drafts)
        && disjoint(cand, alts)
        && disjoint(cand, alts2)
        && disjoint(drafts, alts)
        && disjoint(drafts, alts2)
        && disjoint(alts, alts2))
}

/// Model-derived geometry for on-card DFlash2 candidate selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SelectGeometry {
    /// Padded vocabulary columns of the draft logit tensor (multiple of 128).
    pub(crate) vocab_pad: u32,
    /// Real vocabulary rows of the predecessor/successor codebooks.
    pub(crate) vocab: u32,
    /// Block rows (`1 + draft_k`; row 0 is the anchor, rows `1..rows` are drafted).
    pub(crate) rows: u32,
    /// Drafter hidden dimension (`final_hidden` width).
    pub(crate) hidden: u32,
    /// Vocabulary chunks for `df_topk1` / `df_topk2` (e.g. `DEFAULT_CHUNKS = 32`).
    pub(crate) chunks: u32,
}

impl SelectGeometry {
    pub(crate) fn steps(self) -> u32 {
        self.rows.saturating_sub(1)
    }

    pub(crate) fn validate(self) -> Result<(), Error> {
        if self.vocab == 0
            || self.vocab > self.vocab_pad
            || !self.vocab_pad.is_multiple_of(128)
            || self.rows < 2
            || self.hidden == 0
            || !self.hidden.is_multiple_of(128)
            || self.chunks == 0
            || self.chunks > 64
        {
            return Err(format!("invalid on-card selector geometry {self:?}").into());
        }
        let vb = self.vocab_pad / 128;
        if vb.div_ceil(self.chunks) > 128 {
            return Err(format!(
                "selector vocab_pad {} exceeds df_topk1 VLM limit for {} chunks",
                self.vocab_pad, self.chunks
            )
            .into());
        }
        Ok(())
    }
}

/// On-card weights of the DFlash2 candidate selector.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SelectWeights {
    /// `[hidden, RANK]` BF16 (transposed from `[RANK, hidden]` on host for `BLayout::Kn`).
    pub(crate) hidden_proj_t: Span,
    /// `[RANK, vocab]` BF16 predecessor codebook.
    pub(crate) pred: Span,
    /// `[RANK, vocab]` BF16 successor codebook.
    pub(crate) succ: Span,
}

impl SelectWeights {
    pub(crate) fn alloc(ar: &mut Arena, g: SelectGeometry) -> Result<Self, Error> {
        g.validate()?;
        let mut take = |bytes: u64| ar.persistent(bytes, CACHE_LINE);
        let cb = u64::from(g.vocab) * u64::from(RANK) * 2;
        Ok(Self {
            hidden_proj_t: take(u64::from(g.hidden) * u64::from(RANK) * 2)?,
            pred: take(cb)?,
            succ: take(cb)?,
        })
    }
}

/// On-card scratch spans of the DFlash2 candidate selector.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SelectScratch {
    pub(crate) pv: Span,
    pub(crate) pi: Span,
    pub(crate) cand: Span,
    pub(crate) unary: Span,
    pub(crate) hproj: Span,
    pub(crate) scores: Span,
    pub(crate) drafts: Span,
    pub(crate) alts: Span,
    pub(crate) alts2: Span,
}

impl SelectScratch {
    pub(crate) fn alloc(ar: &mut Arena, g: SelectGeometry) -> Result<Self, Error> {
        g.validate()?;
        let mut take = |bytes: u64| ar.persistent(bytes, CACHE_LINE);
        let r = u64::from(g.rows);
        let ch = u64::from(g.chunks);
        let s = u64::from(g.steps());
        let topk = u64::from(TOPK);
        Ok(Self {
            pv: take(64 * ch * r * 4)?,
            pi: take(64 * ch * r * 4)?,
            cand: take(topk * r * 4)?,
            unary: take(topk * r * 4)?,
            hproj: take(u64::from(RANK) * r * 2)?,
            scores: take(topk * topk * s * 4)?,
            drafts: take(s * 4)?,
            alts: take(s * 4)?,
            alts2: take(s * 4)?,
        })
    }

    pub(crate) fn spans(&self) -> [Span; 9] {
        [
            self.pv,
            self.pi,
            self.cand,
            self.unary,
            self.hproj,
            self.scores,
            self.drafts,
            self.alts,
            self.alts2,
        ]
    }
}

/// Loaded kernel ELFs, authenticated before staging.
pub(crate) struct SelectTexts {
    files: [Vec<u8>; COUNT],
}

impl SelectTexts {
    pub(crate) fn load(dir: &Path) -> Result<Self, Error> {
        let mut files: [Vec<u8>; COUNT] = Default::default();
        for (def, slot) in DEFS.iter().zip(&mut files) {
            let bytes = std::fs::read(dir.join(def.file)).map_err(|e| format!("load {}: {e}", def.file))?;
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

    pub(crate) fn stage(&self, session: &mut DagSession) -> Result<SelectKernels<'_>, Error> {
        let mut code = Vec::with_capacity(COUNT);
        let mut handles = Vec::with_capacity(COUNT);
        for i in 0..COUNT {
            let k = self.authenticate(i)?;
            handles.push(session.stage_kernel(&k)?);
            code.push(k);
        }
        Ok(SelectKernels { code, handles })
    }
}

pub(crate) struct SelectKernels<'k> {
    code: Vec<Authenticated<'k>>,
    handles: Vec<StagedKernel>,
}

impl SelectKernels<'_> {
    fn launch(
        &self,
        b: &DagBinder<'_>,
        kernel: SelectKernel,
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
        b.tpc_launch(self.handles[i], &self.code[i], &tensors, scalars, sp, Cache::Prefetch)
            .map_err(|e| format!("bind {}: {e}", DEFS[i].file).into())
    }
}

/// Append the five on-card candidate-selector nodes (`hproj`, `df_topk1`, `df_topk2`, `df_score`,
/// `df_walk`) to `nodes`.
///
/// `logits`: `[vocab_pad, rows]` BF16 with any padding slots `>= vocab` masked below real logits.
/// `hidden`: `[hidden, rows]` BF16 drafter final hidden states.
/// `ids`: `[rows]` I32 draft block token IDs (word 0 = anchor).
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_select_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    kernels: &SelectKernels<'_>,
    g: SelectGeometry,
    w: SelectWeights,
    sc: SelectScratch,
    logits: Span,
    hidden: Span,
    ids: Span,
    after_logits: Vec<usize>,
    after_hidden: Vec<usize>,
) -> Result<usize, Error> {
    g.validate()?;
    let vb = g.vocab_pad / 128;
    let steps = g.steps();

    // H(h_row) = final_hidden [rows, hidden] @ hidden_proj_t [hidden, RANK] -> [rows, RANK] BF16.
    // Runs on MME in parallel with df_topk1/df_topk2 on TPC.
    let hproj_gemm = Gemm::bf16(
        g.rows,
        g.hidden,
        RANK,
        Bf16Matrix::new(hidden.address(), hidden.bytes(), g.hidden),
        Bf16Matrix::new(w.hidden_proj_t.address(), w.hidden_proj_t.bytes(), RANK),
        Bf16Matrix::new(sc.hproj.address(), sc.hproj.bytes(), RANK),
    )?;
    let n_hproj = nodes.len();
    nodes.push(Node { op: Operation::Gemm(hproj_gemm), after: after_hidden });

    let pts = g.chunks * g.rows;
    let topk1 = kernels.launch(
        b,
        SelectKernel::Topk1,
        &[
            (logits, &[g.vocab_pad, g.rows]),
            (sc.pv, &[64, g.chunks, g.rows]),
            (sc.pi, &[64, g.chunks, g.rows]),
        ],
        &[g.chunks, vb],
        space([pts, 1], [box_edge(pts, CORES), 1]),
    )?;
    let n_topk1 = nodes.len();
    nodes.push(Node { op: Operation::Tpc(topk1), after: after_logits });

    let topk2 = kernels.launch(
        b,
        SelectKernel::Topk2,
        &[
            (sc.pv, &[64, g.chunks, g.rows]),
            (sc.pi, &[64, g.chunks, g.rows]),
            (sc.cand, &[TOPK, g.rows]),
            (sc.unary, &[TOPK, g.rows]),
        ],
        &[g.chunks],
        space([g.rows, 1], [box_edge(g.rows, CORES), 1]),
    )?;
    let n_topk2 = nodes.len();
    nodes.push(Node { op: Operation::Tpc(topk2), after: vec![n_topk1] });

    let score = kernels.launch(
        b,
        SelectKernel::Score,
        &[
            (sc.cand, &[TOPK, g.rows]),
            (sc.unary, &[TOPK, g.rows]),
            (sc.hproj, &[RANK, g.rows]),
            (w.pred, &[RANK, g.vocab]),
            (w.succ, &[RANK, g.vocab]),
            (ids, &[g.rows]),
            (sc.scores, &[TOPK, TOPK, steps]),
        ],
        &[],
        space([steps, 1], [box_edge(steps, CORES), 1]),
    )?;
    let n_score = nodes.len();
    nodes.push(Node { op: Operation::Tpc(score), after: vec![n_topk2, n_hproj] });

    let walk = kernels.launch(
        b,
        SelectKernel::Walk,
        &[
            (sc.scores, &[TOPK, TOPK, steps]),
            (sc.cand, &[TOPK, g.rows]),
            (sc.drafts, &[steps]),
            (sc.alts, &[steps]),
            (sc.alts2, &[steps]),
        ],
        &[],
        space([1, 1], [1, 1]),
    )?;
    let n_walk = nodes.len();
    nodes.push(Node { op: Operation::Tpc(walk), after: vec![n_score] });
    Ok(n_walk)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(address: u64, el: Element, dims: &[u32]) -> Tensor {
        let bytes = dims.iter().fold(el.bytes(), |p, &d| p * u64::from(d));
        let arena = Arena::hbm(address, bytes.next_multiple_of(4096)).unwrap();
        Tensor::dense(arena.backing().subspan(0, bytes).unwrap(), dims).unwrap()
    }

    const BASE: u64 = 0x1001_6000_8000_0000;

    #[test]
    fn contracts_accept_arbitrary_model_geometries_and_reject_violations() {
        let g = SelectGeometry { vocab_pad: 202_240, vocab: 202_048, rows: 16, hidden: 6656, chunks: 32 };
        g.validate().unwrap();
        let vb = g.vocab_pad / 128;
        let pts = g.chunks * g.rows;

        let logits = view(BASE, Bf16, &[g.vocab_pad, g.rows]);
        let pv = view(BASE + (1 << 28), F32, &[64, g.chunks, g.rows]);
        let pi = view(BASE + (2 << 28), I32, &[64, g.chunks, g.rows]);
        let sp1 = space([pts, 1], [box_edge(pts, CORES), 1]);
        assert_eq!(topk1_contract(&[logits, pv, pi], &[g.chunks, vb], &sp1), Ok(()));
        // Reject VLM overflow (nv > 128) or wrong scalar count
        assert!(topk1_contract(&[logits, pv, pi], &[8, vb], &sp1).is_err());
        assert!(topk1_contract(&[logits, pv, pv], &[g.chunks, vb], &sp1).is_err());

        let cand = view(BASE + (3 << 28), I32, &[TOPK, g.rows]);
        let unary = view(BASE + (4 << 28), F32, &[TOPK, g.rows]);
        let sp2 = space([g.rows, 1], [1, 1]);
        assert_eq!(topk2_contract(&[pv, pi, cand, unary], &[g.chunks], &sp2), Ok(()));
        assert!(topk2_contract(&[pv, pi, cand, unary], &[65], &sp2).is_err());

        let hproj = view(BASE + (5 << 28), Bf16, &[RANK, g.rows]);
        let pred = view(BASE + (6 << 28), Bf16, &[RANK, g.vocab]);
        let succ = view(BASE + (7 << 28), Bf16, &[RANK, g.vocab]);
        let ids = view(BASE + (8 << 28), I32, &[g.rows]);
        let scores = view(BASE + (9 << 28), F32, &[TOPK, TOPK, g.steps()]);
        let sp3 = space([g.steps(), 1], [1, 1]);
        assert_eq!(score_contract(&[cand, unary, hproj, pred, succ, ids, scores], &[], &sp3), Ok(()));
        assert!(score_contract(&[cand, unary, hproj, pred, succ, ids, scores], &[1], &sp3).is_err());

        let d0 = view(BASE + (10 << 28), I32, &[g.steps()]);
        let d1 = view(BASE + (11 << 28), I32, &[g.steps()]);
        let d2 = view(BASE + (12 << 28), I32, &[g.steps()]);
        let sp4 = space([1, 1], [1, 1]);
        assert_eq!(walk_contract(&[scores, cand, d0, d1, d2], &[], &sp4), Ok(()));
        assert!(walk_contract(&[scores, cand, d0, d0, d2], &[], &sp4).is_err());
    }

    #[test]
    fn weights_and_scratch_allocate_disjoint_aligned_spans() {
        let mut ar = Arena::hbm(BASE, 1 << 30).unwrap();
        let g = SelectGeometry { vocab_pad: 202_240, vocab: 202_048, rows: 16, hidden: 6656, chunks: 32 };
        let w = SelectWeights::alloc(&mut ar, g).unwrap();
        let sc = SelectScratch::alloc(&mut ar, g).unwrap();
        let mut all = vec![w.hidden_proj_t, w.pred, w.succ];
        all.extend(sc.spans());
        for (i, a) in all.iter().enumerate() {
            assert!(a.address().is_multiple_of(CACHE_LINE));
            assert!(all[..i].iter().all(|b| !a.overlaps(*b)));
        }
    }
}
