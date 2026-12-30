//! The operations of Gemma 4 passes, as Direct programs.
//!
//! A decode step runs a group of whole layers per program: the sliding layers up to a global
//! layer, and that layer. Each layer of a step has buffers of its own, so a step program writes
//! no byte twice, and the step taps find every layer's rows after it. A step's programs exist once per width of a
//! ladder of chunk counts ([`direct_spare::sizes`](crate::engine::direct_spare::sizes)): the pass runs those of the narrowest width that holds its
//! positions, and the softmax masks the keys past them. A prompt tile runs one program per unit
//! ([`Unit`]: a sliding layer, or a global layer's front or tail) over buffers its layers share;
//! programs of a few chunks each and one merge per chunk count run between a global layer's two
//! units. Two tiles run as pairs: one program holds a unit of the first tile and the unit before
//! it of the second, interleaved so that the kernels of one run beside the matrix work of the
//! other ([`Prog::beside`]).
//!
//! The end of a sublayer (its norm and the residual) and the norm of the next one's input are one
//! kernel, so a layer finds its normed input in `Acts::h` and leaves the next layer's there.
//!
//! [`Prog`] records what each operation reads and writes; the shared [`predecessors`] orders it
//! after the producers it reads and the readers and writer of bytes it overwrites (the matrix
//! engine's dependency inference adds no edges for a rewrite).
use super::kernels::{rows, Bind, Cast, Front, Kernels, Merge, Query, Sight};
use super::plan::{global_el, prompt_layers, score_el, Acts, Decoder, Dense, Drafter, Embedder, LayerKv, Layout, Ring, CHUNK, MAX_ROWS, STEP_ROWS, TILE};
use crate::engine::direct_dense::{bf16_nk, f32_rows, f32_tiles, fp8_f32_rows, fp8_nk, fp8_scores, product_blocks};
use crate::engine::fp8_onescale::sidx;
use crate::engine::direct_list::merge_pair_by;
use crate::engine::direct_spare::ByWidth;
use crate::engine::direct_order::{chains, predecessors, Access};
use crate::engine::gemma4_packer::ple_scales;
use crate::fp8::f32_to_bf16_rne;
use g2cf_exec::{
    arena::Span,
    packets::dag::{Dag, Node, Operation},
    tpc::Element::Bf16,
};
use g2cf_mme_desc::BLayout;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The leading `bytes` of `s`.
pub(super) fn lead(s: Span, bytes: u64) -> Result<Span> {
    Ok(s.subspan(0, bytes)?)
}

/// Bytes `[at, at + bytes)` of `s`.
fn part(s: Span, at: u64, bytes: u64) -> Result<Span> {
    Ok(s.subspan(at, bytes)?)
}

/// The operations of one program in issue order, with the edges each needs.
#[derive(Default)]
pub(crate) struct Prog {
    #[cfg(feature = "rapid-family")]
    pub(super) rapid_step: bool,
    ops: Vec<Operation>,
    /// The bytes each operation reads and writes.
    bytes: Vec<Access>,
    marks: Vec<(usize, String)>,
    /// Estimated duration of each operation in tenths of a microsecond.
    time: Vec<u32>,
    /// The first operation of the second of two tiles that share the program.
    second: Option<usize>,
    /// Edges `(before, after)` the bytes do not show.
    control: Vec<(usize, usize)>,
}

/// Estimated duration of an operation, in tenths of a microsecond, from the bytes it touches. The
/// estimates only rank the ways to interleave two tiles; every order computes the same.
fn estimate(op: &Operation, reads: &[Span], writes: &[Span]) -> u32 {
    let bytes = |v: &[Span]| v.iter().map(|s| s.bytes() as f64).sum::<f64>();
    let t = match op {
        Operation::Tpc(_) => (bytes(reads) + bytes(writes)) / TPC_BYTES,
        // C[n][m] = A[n][k] B[k][m] takes n k m products, the root of the three element counts'
        // product. An f32 result has half the elements per byte.
        _ => {
            let wide = match op {
                Operation::Gemm(g) if matches!(g.input(), g2cf_mme_desc::Input::Fp8_143 { .. }) => 2.0,
                Operation::Gemm(_) => 8.0,
                _ => 16.0,
            };
            (reads.iter().chain(writes).map(|s| s.bytes() as f64).product::<f64>() / wide).sqrt() / MME_PRODUCTS
        }
    };
    (t as u32).max(1)
}

/// What the kernels and the matrix engines get through in a tenth of a microsecond.
const TPC_BYTES: f64 = 1.0e5;
const MME_PRODUCTS: f64 = 1.8e7;

impl Prog {
    /// Names the operations from here on in a refused program's error.
    pub(crate) fn mark(&mut self, what: impl Into<String>) {
        self.marks.push((self.ops.len(), what.into()));
    }

    /// Where a program that could not be written stopped.
    #[cfg(test)]
    pub(crate) fn place(&self) -> String {
        let (from, what) = self.marks.last().map_or((0, "start"), |(at, what)| (*at, what));
        format!("operation {} of {what}", self.ops.len() - from)
    }

    pub(crate) fn push(&mut self, op: Operation, reads: &[Span], writes: &[Span]) {
        let ranges = |v: &[Span]| v.iter().map(|s| s.address()..s.address() + s.bytes()).collect();
        self.time.push(estimate(&op, reads, writes));
        self.bytes.push(Access { reads: ranges(reads), writes: ranges(writes) });
        self.ops.push(op);
    }

    /// One matrix product that takes several operations.
    fn extend(&mut self, ops: Vec<Operation>, reads: &[Span], writes: &[Span]) {
        let (at, parts) = (self.ops.len(), ops.len().max(1) as u32);
        for op in ops {
            self.push(op, reads, writes);
        }
        for t in &mut self.time[at..] {
            *t = (*t / parts).max(1);
        }
    }

    /// The operations from `first` on are independent products of one group, more than one reader
    /// can wait for: they run in chains.
    fn chain(&mut self, first: usize) {
        self.control.extend(chains(first..self.ops.len()));
    }

    /// The operations from here on belong to a second tile: it shares no byte that either writes
    /// with the first, and the two are interleaved to keep both engines busy.
    pub(crate) fn beside(&mut self) {
        self.second = Some(self.ops.len());
    }

    /// The bytes the last operation writes.
    #[cfg(test)]
    pub(crate) fn last_writes(&self) -> &[std::ops::Range<u64>] {
        self.bytes.last().map_or(&[], |b| &b.writes)
    }

    /// The operations as text: each product, a kernel's place, and the bytes each touches.
    #[cfg(test)]
    pub(crate) fn text(&self) -> String {
        let op = |op: &Operation| match op {
            Operation::Gemm(g) => format!("{g:?}"),
            Operation::Fp32(g) => format!("{g:?}"),
            Operation::DenseF32(g) => format!("{g:?}"),
            Operation::Edma(_) => "launch".into(),
            _ => "other".into(),
        };
        let mut out: Vec<String> = self.ops.iter().zip(&self.bytes).map(|(o, b)| format!("{} {:?} {:?}", op(o), b.reads, b.writes)).collect();
        out.push(format!("{:?} {:?}", self.second, self.control));
        out.join("\n")
    }

    /// Each operation's name for a timing report: the mark it falls under and its kind.
    pub(crate) fn labels(&self) -> Vec<String> {
        self.ops
            .iter()
            .enumerate()
            .map(|(i, op)| {
                let mark = self.marks.iter().rev().find(|(at, _)| *at <= i).map_or("", |(_, m)| m.as_str());
                let kind = match op {
                    Operation::Gemm(_) => "gemm",
                    Operation::Fp32(_) => "fp32 gemm",
                    Operation::DenseF32(_) => "dense f32",
                    Operation::Reduction(_) => "reduction",
                    Operation::Tpc(_) => "kernel",
                    Operation::Edma(_) => "edma",
                    Operation::CompactMme(_) => "compact mme",
                    Operation::ExternalSignal(_) => "external signal",
                    Operation::ExternalWait(_) => "external wait",
                };
                format!("{mark}: {kind}")
            })
            .collect()
    }

    /// The program's nodes with the matrix engine's inferred edges added. `reuse` lists every
    /// span the program writes more than once.
    pub(crate) fn finish(self, b: Bind<'_, '_>, reuse: &[Span], what: &str) -> Result<Vec<Node>> {
        use crate::engine::direct_trace::{edges_by, skip, thin};
        let infer = |n: Vec<Node>| match b {
            Bind::Card(b) => b.with_tiled_reuse(n, reuse).map_err(|e| e.to_string()),
            Bind::Host(data) => Dag::with_tiled_reuse(n, data, reuse).map_err(|e| e.to_string()),
        };
        let Self { ops, bytes, marks, mut time, second, control, .. } = self;
        let after = predecessors(&bytes, &control).map_err(|e| format!("{what}: {e}"))?;
        let mut nodes: Vec<Node> = ops.into_iter().zip(after).map(|(op, after)| Node { op, after }).collect();
        let Some(at) = second else {
            return Ok(thin(edges_by(infer, nodes, &marks, what)?, skip()?));
        };
        let mut later = nodes.split_off(at);
        for n in &mut later {
            for a in &mut n.after {
                *a = a.checked_sub(at).ok_or_else(|| format!("{what}: the second tile waits for the first"))?;
            }
        }
        let late = time.split_off(at);
        let (early_marks, late_marks): (Vec<_>, Vec<_>) = marks.into_iter().partition(|m| m.0 < at);
        let late_marks: Vec<_> = late_marks.into_iter().map(|(i, m)| (i - at, m)).collect();
        let streams = [(edges_by(infer, nodes, &early_marks, what)?, time), (edges_by(infer, later, &late_marks, what)?, late)];
        let score = |_: &Operation, t: u32| t;
        let nodes = merge_pair_by(infer, streams, Some(&score)).map_err(|e| format!("{what}: {e}"))?;
        Ok(thin(nodes, skip()?))
    }
}

/// Rows of an operation whose inputs come from launches of a row each.
const BLOCK: u32 = 32;

/// Where a pass's operations read and write.
pub(crate) struct Emit<'a> {
    pub(crate) k: &'a Kernels<'a>,
    pub(crate) l: &'a Layout,
    /// The decoder whose layers the pass runs: the target's or the drafter's.
    pub(crate) m: &'a Decoder,
    pub(crate) sight: Sight,
    /// Optional staged steering kernel (target decoder only; always `None` when `--steer` is off
    /// or on drafter passes).
    pub(crate) steer: Option<&'a crate::engine::direct_steer::SteerKernel<'a>>,
}

impl<'a> Emit<'a> {
    /// The target's passes.
    pub(crate) fn new(k: &'a Kernels<'a>, l: &'a Layout) -> Self {
        Self { k, l, m: &l.dec, sight: Sight::Causal, steer: None }
    }

    /// Attaches the staged steering kernel for target passes.
    pub(crate) fn with_steer(mut self, steer: Option<&'a crate::engine::direct_steer::SteerKernel<'a>>) -> Self {
        self.steer = steer;
        self
    }

    /// The drafter's passes.
    pub(crate) fn drafter(&self, dr: &'a Drafter) -> Self {
        Self { k: self.k, l: self.l, m: &dr.dec, sight: Sight::Below, steer: None }
    }

    fn hp(&self) -> u32 {
        self.m.hp
    }

    fn hid(&self) -> u32 {
        self.m.d.hid as u32
    }

    /// `n` rows of a hidden-width buffer.
    fn hidden(&self, s: Span, n: u32) -> Result<Span> {
        lead(s, u64::from(n) * u64::from(self.hp()) * 2)
    }

    /// The spans a program may write more than once: the residual stream, a tile's normed layer
    /// input (the first layer's program writes its own and the next one's), the token ids, and the
    /// score, weight and value buffers that consecutive chunks take in turn.
    pub(crate) fn reuse(&self) -> Vec<Span> {
        let mut v = Vec::new();
        for a in &self.l.tile {
            v.extend(a.flow.x);
            v.extend([a.h, a.h8, a.flow.ids]);
        }
        v.extend(self.l.glob.scores);
        v.extend(self.l.glob.probs);
        v.extend(self.l.glob.values.iter().flatten());
        v.extend(self.l.glob.units.iter().flatten().flatten());
        v
    }

    /// The cast of a dense product's input to FP8, by factor `slot` of `layer`: none for a BF16
    /// matrix, and none behind the last layer, whose output the readout reads.
    // TODO(proof #1217): the rows a layer's FP8 matrices multiply are FP8, cast by that
    // layer's own factor, and every other row is bf16.
    fn cast(&self, layer: usize, slot: u32) -> Option<Cast> {
        let w = self.m.layers.get(layer)?;
        let of = match slot {
            sidx::ATTN_IN => w.q,
            sidx::AO => w.o,
            sidx::MLP_IN => w.gate,
            _ => w.down,
        };
        w.scales.filter(|_| of.fp8).map(|table| Cast { table, slot })
    }

    /// Where a tile on `a` has the normed input of `layer`, or of the readout behind the last one.
    pub(crate) fn input(&self, layer: usize, a: &Acts) -> Span {
        if self.cast(layer, sidx::ATTN_IN).is_some() { a.h8 } else { a.h }
    }

    /// `n` rows of a hidden-width buffer that kernels write with `cast`.
    fn normed(&self, s: Span, n: u32, cast: Option<Cast>) -> Result<Span> {
        lead(s, u64::from(n) * u64::from(self.hp()) * if cast.is_some() { 1 } else { 2 })
    }

    /// `c = a W^T` over `n` rows: `a [n][w.k]` in the matrix's format, `c [n][w.n]` bf16. One product
    /// where the matrix engine takes all rows, else one for each of [`product_blocks`].
    pub(super) fn project(&self, p: &mut Prog, _b: Bind<'_, '_>, a: Span, w: super::plan::Mat, c: Span, n: u32) -> Result<()> {
        let a = lead(a, u64::from(n) * u64::from(w.k) * w.el())?;
        let c = lead(c, u64::from(n) * u64::from(w.n) * 2)?;
        let nk = if w.fp8 { fp8_nk } else { bf16_nk };
        let part = |s: Span, first: u32, rows: u32| s.subspan(s.bytes() / u64::from(n) * u64::from(first), s.bytes() / u64::from(n) * u64::from(rows));
        for (first, rows) in product_blocks(n) {
            let (a, c) = (part(a, first, rows)?, part(c, first, rows)?);
            let g = nk(rows, w.k, w.n, [a, w.span, c]).map_err(|e| format!("projection {rows}x{}x{}: {e}", w.k, w.n))?;
            p.push(Operation::Gemm(g), &[a, w.span], &[c]);
        }
        Ok(())
    }

    /// The pass input for `n` rows: `a.x[0] = embed[id] * sqrt(hid)`, the per-layer inputs, and
    /// `layer`'s norm of it.
    pub(crate) fn embed(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32) -> Result<()> {
        self.gather_rows(p, b, a, n)?;
        self.per_layer(p, b, a, a.flow.ids, 1, n)?;
        self.first_norm(p, b, layer, a, n)
    }

    /// The per-layer inputs of the `n` rows of the pass input `a.x[0]`, for every layer, on a model
    /// that has them. `ids`: the rows' tokens, `pitch` words apart.
    fn per_layer(&self, p: &mut Prog, b: Bind<'_, '_>, a: &Acts, ids: Span, pitch: u32, n: u32) -> Result<()> {
        let (l, d) = (self.l, &self.l.d);
        let (Some(w), Some(out)) = (&l.ple, a.flow.ple) else { return Ok(()) };
        p.mark("per-layer inputs");
        self.project(p, b, a.x[0], w.proj, w.rows, n)?;
        let all = u64::from(n) * u64::from(w.proj.n) * 2;
        let (proj, out) = (lead(w.rows, all)?, lead(out, all)?);
        let ids = lead(ids, (u64::from(n - 1) * u64::from(pitch) + 1) * 4)?;
        let shape = [d.ple as u32, d.n_layers as u32, l.embed.n, n];
        let op = self.k.ple(b, [proj, w.norm, w.table, ids, out], shape, pitch, ple_scales(d).map(f32_to_bf16_rne))?;
        p.push(op, &[proj, w.norm, w.table, ids], &[out]);
        Ok(())
    }

    /// `a.x[0] = embed[id] * sqrt(hid)`.
    pub(crate) fn gather_rows(&self, p: &mut Prog, b: Bind<'_, '_>, a: &Acts, n: u32) -> Result<()> {
        p.mark("embed");
        let l = self.l;
        let ids = lead(a.flow.ids, u64::from(n) * 4)?;
        let (emb, x0) = (self.hidden(a.flow.emb, n)?, self.hidden(a.x[0], n)?);
        let op = self.k.embed(b, l.embed.span, ids, emb, self.hp(), l.embed.n, n)?;
        p.push(op, &[l.embed.span, ids], &[emb]);
        let op = self.k.chscale(b, emb, l.embed_scale, x0, self.hp(), n)?;
        p.push(op, &[emb, l.embed_scale], &[x0]);
        Ok(())
    }

    /// `layer`'s norm of the pass input.
    fn first_norm(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32) -> Result<()> {
        p.mark("first norm");
        let cast = self.cast(layer, sidx::ATTN_IN);
        let (x0, w, h) = (self.hidden(a.x[0], n)?, self.m.layers[layer].w_in, self.normed(self.input(layer, a), n, cast)?);
        let op = self.k.norm(b, x0, w, h, self.hid(), n, self.hp(), cast)?;
        let mut reads = vec![x0, w];
        reads.extend(cast.map(|c| c.table));
        p.push(op, &reads, &[h]);
        Ok(())
    }

    /// Projections and the attention front end of `layer` over the `n` normed rows of `a.h`: the
    /// query block, and the layer's keys and values written into its ring or cache.
    pub(crate) fn pre(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32) -> Result<()> {
        self.queries(p, b, layer, a, n)?;
        self.front(p, b, layer, a, n)
    }

    /// The projections of `layer` over the `n` normed rows of `a.h`.
    pub(crate) fn queries(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32) -> Result<()> {
        p.mark(format!("layer {layer} projections"));
        let w = &self.m.layers[layer];
        let h = self.input(layer, a);
        self.project(p, b, h, w.q, a.q, n)?;
        if self.m.d.is_shared(layer) {
            return Ok(());
        }
        if let Some(wk) = w.k {
            self.project(p, b, h, wk, a.k, n)?;
        }
        if let Some(wv) = w.v {
            self.project(p, b, h, wv, a.v, n)?;
        }
        Ok(())
    }

    /// The attention front end of `layer` over `n` projected rows ([`Self::queries`]).
    pub(crate) fn front(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32) -> Result<()> {
        p.mark(format!("layer {layer} front"));
        let (l, d) = (self.m, &self.m.d);
        let w = &l.layers[layer];
        let glob = d.is_global(layer);
        let (nkv, dh) = d.heads(glob);
        let (nkv, dh, nh) = (nkv as u32, dh as u32, d.nh as u32);
        let gq = nh / nkv;
        let qb_bytes = u64::from(dh) * u64::from(gq * n) * u64::from(nkv) * if glob { global_el(d) } else { 2 };
        let qb = lead(if glob { a.gqb } else { a.ring.qb }, qb_bytes)?;
        let qrows = lead(a.q, u64::from(n) * u64::from(w.q.n) * 2)?;
        let cur = lead(a.flow.cursor, 4)?;
        let rope = if glob { l.rope_g } else { l.rope_s };
        let rv = if glob { d.g_pairs } else { d.s_pairs }.div_ceil(128) as u32;
        let q = rows(qrows, Bf16, nh * dh, n, w.q.n)?;
        if d.is_shared(layer) {
            let f = Query { q, qn: w.qn, rope, cursor: a.flow.cursor, qb, dh, nkv, rv, positions: l.ctx, kv8: w.kv8 };
            let op = self.k.query(b, &f, n, self.sight)?;
            let mut reads = vec![qrows, w.qn, rope.0, rope.1, cur];
            reads.extend(w.kv8);
            p.push(op, &reads, &[qb]);
            return Ok(());
        }
        let (Some(wk), Some(kn), Some(kv)) = (w.k, w.kn, l.kv[layer]) else {
            return Err(format!("layer {layer} has no keys of its own").into());
        };
        let krows = lead(a.k, u64::from(n) * u64::from(wk.n) * 2)?;
        let vrows = w.v.map(|wv| lead(a.v, u64::from(n) * u64::from(wv.n) * 2)).transpose()?;
        let f = Front {
            q,
            k: rows(krows, Bf16, nkv * dh, n, wk.n)?,
            v: match (w.v, vrows) {
                (Some(wv), Some(vr)) => Some(rows(vr, Bf16, nkv * dh, n, wv.n)?),
                _ => None,
            },
            qn: w.qn,
            kn,
            rope,
            cursor: a.flow.cursor,
            qb,
            kc: kv.k,
            vc: kv.v,
            dh,
            nkv,
            cap: if glob { CHUNK } else { d.ring as u32 },
            batches: if glob { nkv * l.chunks() } else { nkv },
            ring: !glob,
            rv,
            positions: l.ctx,
            kv8: w.kv8,
            raw: false,
        };
        let mut reads = vec![qrows, krows, w.qn, kn, rope.0, rope.1, cur];
        reads.extend(vrows);
        reads.extend(w.kv8);
        let op = self.k.front(b, &f, n, 0)?;
        p.push(op, &reads, &[qb, kv.k, kv.v]);
        Ok(())
    }

    /// The attention core of a sliding layer over its ring, into `a.core`.
    pub(crate) fn ring(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32) -> Result<()> {
        p.mark(format!("layer {layer} ring"));
        let d = &self.m.d;
        let (nkv, dh) = d.heads(false);
        let (nkv, dh) = (nkv as u32, dh as u32);
        let gq = d.nh as u32 / nkv;
        // A step's row is text: only a prompt tile holds image rows.
        let ext = a.flow.ext.filter(|_| n == TILE);
        let [pt, st] = self.over_ring(p, b, a.ring, self.m.seen[layer], a.flow.cursor, ext, [nkv, dh, gq, n], [d.ring as u32, d.window as u32])?;
        self.combine(p, b, layer, a, [pt, st], [dh, gq, n, nkv, 1])
    }

    /// The attention of `n` rows over the ring `kv`: every kv head's partial output and statistics.
    /// `ext`: by row, how many positions after its own it sees.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn over_ring(&self, p: &mut Prog, b: Bind<'_, '_>, rg: Ring, kv: LayerKv, cursor: Span, ext: Option<Span>, [nkv, dh, gq, n]: [u32; 4], [ring, window]: [u32; 2]) -> Result<[Span; 2]> {
        let r = gq * n;
        let (rq, rk, rs) = (u64::from(r) * u64::from(dh), u64::from(ring) * u64::from(dh), u64::from(r) * u64::from(ring));
        for g in 0..u64::from(nkv) {
            let (q, k, s) = (part(rg.qb, g * rq * 2, rq * 2)?, part(kv.k, g * rk * 2, rk * 2)?, part(rg.scores, g * rs * 4, rs * 4)?);
            p.extend(f32_rows(r, dh, ring, BLayout::Nk, [q, k, s])?, &[q, k], &[s]);
        }
        let all = |s: Span, el: u64| lead(s, rs * u64::from(nkv) * el);
        let (sc, pr) = (all(rg.scores, 4)?, all(rg.probs, 2)?);
        let st = lead(rg.stats, u64::from(r) * u64::from(nkv) * 512)?;
        let cur = lead(cursor, 4)?;
        let ext = ext.map(|e| lead(e, u64::from(n) * 4)).transpose()?;
        let op = self.k.soft_ring(b, [sc, cur, pr, st], ext, ring, r, nkv, n, window, self.sight)?;
        let mut reads = vec![sc, cur];
        reads.extend(ext);
        p.push(op, &reads, &[pr, st]);
        for g in 0..u64::from(nkv) {
            let (pg, v, o) = (part(rg.probs, g * rs * 2, rs * 2)?, part(kv.v, g * rk * 2, rk * 2)?, part(rg.part, g * rq * 4, rq * 4)?);
            p.extend(f32_rows(r, ring, dh, BLayout::Kn, [pg, v, o])?, &[pg, v], &[o]);
        }
        Ok([lead(rg.part, rq * u64::from(nkv) * 4)?, st])
    }

    /// `nch` chunks of a global layer's attention from chunk `first`: scores, weights, and each
    /// chunk's partial output and statistics. The scores and weights use the leading batches of
    /// buffer pair `slot`.
    // TODO(proof #1217): chunk c of the cache meets score, weight, partial and statistics
    // batches of its own; partials and statistics are indexed by the chunk, not by the program.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn chunks(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32, first: u32, nch: u32) -> Result<()> {
        self.score(p, layer, a.gqb, n, first, nch, 0)?;
        self.weigh(p, b, layer, a, n, [first, nch], [0, self.chunk_shape(n).1[0]], [0, 1], 0)?;
        self.gather(p, b, layer, n, [first, nch], 1, 0)
    }

    /// A tile's chunks `first..first + count` of a global layer, one after the other: the matrix
    /// engine scores a chunk in one buffer pair while the kernels weigh the chunk before it in the
    /// other. Each kv head's weights are a launch of their own, or one for each row block its scores
    /// were made in, and so are its values: a chunk may rewrite a buffer only where its write covers
    /// all that the chunk before it there read at once.
    // TODO(proof #1217): chunk i uses pair i % 2, and is scored only after chunk i - 2's
    // weights are gathered.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn chunk_run(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32, first: u32, count: u32) -> Result<()> {
        if let Some(places) = self.m.glob.units {
            return self.unit_run(p, b, layer, a, n, first..first + count, places);
        }
        let slot = |c: u32| ((c - first) % 2) as usize;
        let mut blocks = 1;
        for c in first..first + count {
            if c == first {
                blocks = self.score(p, layer, a.gqb, n, c, 1, slot(c))?;
            }
            for head in 0..self.chunk_shape(n).1[0] {
                for block in 0..blocks {
                    self.weigh(p, b, layer, a, n, [c, 1], [head, 1], [block, blocks], slot(c))?;
                }
            }
            if c + 1 < first + count {
                self.score(p, layer, a.gqb, n, c + 1, 1, slot(c + 1))?;
            }
            self.gather(p, b, layer, n, [c, 1], blocks, slot(c))?;
        }
        Ok(())
    }

    /// The same in units of one query head's rows against one chunk, whose scores and weights stay in SRAM: the
    /// matrix engine scores a unit in one of `places` while the kernels weigh the unit before it in the other,
    /// and then takes that one's weights to the values.
    // TODO(proof #1217): the units cover every row of every query head and chunk once, and one that takes a
    // place waits for the last reader of what lay there.
    #[allow(clippy::too_many_arguments)]
    fn unit_run(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32, chunks: std::ops::Range<u32>, places: [[Span; 2]; 2]) -> Result<()> {
        p.mark(format!("layer {layer} chunks {}..{} units", chunks.start, chunks.end));
        let (kv, gl) = (self.m.seen[layer], self.m.glob);
        let ([_, rk, _], [nkv, dh, r]) = self.chunk_shape(n);
        let (gq, cur) = (r / n, lead(a.flow.cursor, 4)?);
        let (n64, dh64, keys) = (u64::from(n), u64::from(dh), u64::from(n) * u64::from(CHUNK));
        let of = |s: Span, i: u32, bytes: u64| part(s, u64::from(i) * bytes, bytes);
        let mut waiting: Option<(Vec<Operation>, [Span; 2], Span)> = None;
        let heads = chunks.flat_map(|c| (0..nkv * gq).map(move |head| (c, head)));
        for ((c, head), turn) in heads.zip([0, 1].into_iter().cycle()) {
            let (group, at) = (c * nkv + head / gq, c * nkv * gq + head);
            let [sc, pr] = [lead(places[turn][0], keys * 4)?, lead(places[turn][1], keys * 2)?];
            let (q, k) = (of(a.gqb, head, n64 * dh64 * 2)?, of(kv.k, group, rk)?);
            let score = f32_tiles(n, dh, CHUNK, BLayout::Nk, [n, CHUNK], [q, k, sc])?;
            p.extend(score.into_iter().map(Operation::Fp32).collect(), &[q, k], &[sc]);
            let st = of(gl.stats, at, n64 * 512)?;
            p.push(self.k.soft_chunk(b, [sc, cur, pr, st], CHUNK, n, 1, n, c * CHUNK, 1, self.sight, None)?, &[sc, cur], &[pr, st]);
            let (v, out) = (of(kv.v, group, rk)?, of(gl.part, at, n64 * dh64 * 4)?);
            let value = f32_rows(n, CHUNK, dh, BLayout::Kn, [pr, v, out])?;
            if let Some((ops, reads, out)) = waiting.replace((value, [pr, v], out)) {
                p.extend(ops, &reads, &[out]);
            }
        }
        if let Some((ops, reads, out)) = waiting {
            p.extend(ops, &reads, &[out]);
        }
        Ok(())
    }

    /// Bytes of one kv head's query rows and chunk keys, its scores (elements), the kv
    /// heads and the query rows per head of an `n`-row pass over a global layer.
    fn chunk_shape(&self, n: u32) -> ([u64; 3], [u32; 3]) {
        let d = &self.m.d;
        let (nkv, dh) = d.heads(true);
        let (nkv, dh) = (nkv as u32, dh as u32);
        let r = d.nh as u32 / nkv * n;
        let (r64, dh64, c) = (u64::from(r), u64::from(dh), u64::from(CHUNK));
        ([r64 * dh64 * global_el(d), c * dh64 * global_el(d), r64 * c], [nkv, dh, r])
    }

    /// The scores of `nch` chunks from `first`. Returns the row blocks the product of one kv head took.
    #[allow(clippy::too_many_arguments)]
    fn score(&self, p: &mut Prog, layer: usize, qb: Span, n: u32, first: u32, nch: u32, slot: usize) -> Result<u32> {
        p.mark(format!("layer {layer} chunks {first}..{} scores", first + nch));
        let kv = self.m.seen[layer];
        let ([rq, rk, rs], [nkv, dh, r]) = self.chunk_shape(n);
        let gl = self.m.glob;
        let (el, at, group) = (score_el(&self.m.d), u64::from(first * nkv), p.ops.len());
        let mut blocks = 1;
        for i in 0..u64::from(nkv * nch) {
            let g = i % u64::from(nkv);
            let (q, k, s) = (part(qb, g * rq, rq)?, part(kv.k, (at + i) * rk, rk)?, part(gl.scores[slot], i * rs * el, rs * el)?);
            if !self.m.d.kv8 {
                let ops = f32_rows(r, dh, CHUNK, BLayout::Nk, [q, k, s])?;
                blocks = ops.len() as u32;
                p.extend(ops, &[q, k], &[s]);
                continue;
            }
            // each block on its own bytes, so that its weights wait for no other
            let (ops, mut done) = (fp8_scores(r, dh, CHUNK, [q, k, s])?, 0);
            blocks = ops.len() as u32;
            for op in ops {
                let (first, rows) = (done, u64::from(op.dimensions()[0]));
                done += rows;
                let of = |s: Span| part(s, first * (s.bytes() / u64::from(r)), rows * (s.bytes() / u64::from(r)));
                p.push(Operation::Gemm(op), &[of(q)?, k], &[of(s)?]);
            }
        }
        p.chain(group);
        Ok(blocks)
    }

    /// The weights of `heads` kv heads from `head` on, for `nch` chunks from `first`: every head
    /// when the launch takes several chunks. `[block, blocks]`: of one head, only that part of its rows.
    // TODO(proof #1217): the blocks of a head cover its rows once, and each holds whole query
    // heads (a multiple of `n` rows), so a row's position in the pass is its place in the block mod `n`.
    #[allow(clippy::too_many_arguments)]
    fn weigh(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32, [first, nch]: [u32; 2], [head, heads]: [u32; 2], [block, blocks]: [u32; 2], slot: usize) -> Result<()> {
        p.mark(format!("chunks {first}..{} weights", first + nch));
        let ([_, _, rs], [nkv, _, r]) = self.chunk_shape(n);
        if head + heads > nkv || nch > 1 && heads != nkv {
            return Err(format!("weights of kv heads {head}+{heads} of {nkv} over {nch} chunks").into());
        }
        let r = r / blocks.max(1);
        if block >= blocks || blocks > 1 && (heads * nch != 1 || !r.is_multiple_of(n) || r * blocks != self.chunk_shape(n).1[2]) {
            return Err(format!("weights of row block {block} of {blocks} over {heads} kv heads and {n} rows").into());
        }
        let gl = self.m.glob;
        let (at, batches, el) = (u64::from(head), u64::from(heads * nch), global_el(&self.m.d));
        let kv8 = self.m.layers[layer].kv8;
        let (rows, skip) = (rs / u64::from(blocks), u64::from(block) * rs / u64::from(blocks));
        let part_of = |s: Span, el: u64| part(s, (at * rs + skip) * el, rows * batches * el);
        let (sc, pr) = (part_of(gl.scores[slot], score_el(&self.m.d))?, part_of(gl.probs[slot], el)?);
        let stats = u64::from(r) * 512;
        let st = part(gl.stats, ((u64::from(first * nkv) + at) * u64::from(blocks) + u64::from(block)) * stats, batches * stats)?;
        let cur = lead(a.flow.cursor, 4)?;
        let op = self.k.soft_chunk(b, [sc, cur, pr, st], CHUNK, r, heads, n, first * CHUNK, nch, self.sight, kv8)?;
        let mut reads = vec![sc, cur];
        reads.extend(kv8);
        p.push(op, &reads, &[pr, st]);
        Ok(())
    }

    /// The partial outputs of `nch` chunks from `first`, in `blocks` row blocks: those the weights were
    /// made in, since a later chunk rewrites them block by block.
    #[allow(clippy::too_many_arguments)]
    fn gather(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, n: u32, [first, nch]: [u32; 2], blocks: u32, slot: usize) -> Result<()> {
        p.mark(format!("layer {layer} chunks {first}..{} values", first + nch));
        let kv = self.m.seen[layer];
        let ([_, rk, rs], [nkv, dh, r]) = self.chunk_shape(n);
        let gl = self.m.glob;
        let (at, merge) = (u64::from(first * nkv), self.merge_of(layer, n));
        let values = if self.m.d.kv8 { fp8_f32_rows } else { f32_rows };
        // a tile reads one chunk's FP8 values from a copy in halves
        let apart = match gl.values {
            Some(v) if merge == Merge::Halves && nch == 1 => Some(v[slot]),
            None if merge == Merge::Halves => return Err("no buffer for a chunk's FP8 values".into()),
            _ if merge == Merge::Halves => return Err("a tile gathers one chunk at a time".into()),
            _ => None,
        };
        if let Some(copy) = apart {
            let v = part(kv.v, at * rk, rk * u64::from(nkv))?;
            let op = self.k.halves(b, v, copy, dh, CHUNK, nkv)?;
            p.push(op, &[v], &[copy]);
        }
        let halves = if apart.is_some() { dh / 256 } else { 1 };
        let (el, out) = (global_el(&self.m.d), u64::from(r) * u64::from(dh) * 4);
        let group = p.ops.len();
        for i in 0..u64::from(nkv * nch) {
            let from = apart.map_or_else(|| part(kv.v, (at + i) * rk, rk), |copy| part(copy, i * rk, rk))?;
            let (pg, v, o) = (part(gl.probs[slot], i * rs * el, rs * el)?, from, part(gl.part, (at + i) * out, out)?);
            let of = |s: Span, i: u32, n: u32| part(s, u64::from(i) * (s.bytes() / u64::from(n)), s.bytes() / u64::from(n));
            for half in 0..halves {
                let (v, o) = (of(v, half, halves)?, of(o, half, halves)?);
                for block in 0..blocks {
                    let (pg, o) = (of(pg, block, blocks)?, of(o, block, blocks)?);
                    p.extend(values(r / blocks, CHUNK, dh / halves, BLayout::Kn, [pg, v, o])?, &[pg, v], &[o]);
                }
            }
        }
        p.chain(group);
        Ok(())
    }

    /// How `n` rows of `layer` put their chunks together. A prompt tile over FP8 values works in halves
    /// of 256 channels, where the matrix engine takes all its rows in one activation; a step's few
    /// rows take one activation over the whole width.
    // TODO(proof #1217): the partials of a pass and their merge have one form.
    fn merge_of(&self, layer: usize, n: u32) -> Merge {
        match self.m.layers[layer].kv8 {
            None => Merge::Plain,
            Some(_) if n > MAX_ROWS => Merge::Halves,
            Some(_) => Merge::Octaves,
        }
    }

    /// The attention output `a.core` of `layer` from the partials and statistics of its chunks, for
    /// `[dh, gq, n, nkv, chunks]`.
    fn combine(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, [pt, st]: [Span; 2], [dh, gq, n, nkv, nch]: [u32; 5]) -> Result<()> {
        let cast = self.cast(layer, sidx::AO);
        let el = if cast.is_some() { 1 } else { 2 };
        let core = lead(a.core, u64::from(dh) * u64::from(gq * n) * u64::from(nkv) * el)?;
        let op = self.k.core(b, pt, st, core, dh, gq, n, nkv, nch, self.merge_of(layer, n), cast)?;
        let mut reads = vec![pt, st];
        reads.extend(cast.map(|c| c.table));
        p.push(op, &reads, &[core]);
        Ok(())
    }

    /// Every row of a prompt tile through `layer` over the first `nch` chunks, for a layer the load's
    /// tiles leave out ([`super::plan::prompt_layers`]).
    pub(crate) fn whole_layer(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, nch: u32) -> Result<()> {
        let a = &self.l.tile[0];
        self.pre(p, b, layer, a, TILE)?;
        if self.l.d.is_global(layer) {
            self.chunk_run(p, b, layer, a, TILE, 0, nch)?;
            self.merge(p, b, layer, a, TILE, nch)?;
        } else {
            self.ring(p, b, layer, a, TILE)?;
        }
        self.post(p, b, layer, a, self.input(layer + 1, a), TILE)
    }

    /// The merge of the first `nch` chunks of global layer `layer`'s attention into `a.core`.
    pub(crate) fn merge(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32, nch: u32) -> Result<()> {
        p.mark(format!("layer {layer} merge {nch}"));
        let d = &self.m.d;
        let (nkv, dh) = d.heads(true);
        let (nkv, dh) = (nkv as u32, dh as u32);
        let gq = d.nh as u32 / nkv;
        let rows = u64::from(gq * n) * u64::from(nkv);
        let gl = self.m.glob;
        let pt = lead(gl.part, rows * u64::from(dh) * u64::from(nch) * 4)?;
        let st = lead(gl.stats, rows * u64::from(nch) * 512)?;
        self.combine(p, b, layer, a, [pt, st], [dh, gq, n, nkv, nch])
    }

    /// One unit of a prompt tile of `n` rows on the buffers `a`. The first unit embeds the tile's ids,
    /// unless `placed`: then the pass input is in `a.x[0]`, image rows among it.
    pub(crate) fn unit(&self, p: &mut Prog, b: Bind<'_, '_>, u: Unit, a: &Acts, placed: bool, n: u32) -> Result<()> {
        let (Unit::Sliding { layer } | Unit::Front { layer, .. } | Unit::Tail { layer }) = u;
        if layer == 0 && !matches!(u, Unit::Tail { .. }) {
            if placed {
                self.per_layer(p, b, a, a.flow.ids, 1, n)?;
                self.first_norm(p, b, 0, a, n)?;
            } else {
                self.embed(p, b, 0, a, n)?;
            }
        }
        match u {
            Unit::Sliding { .. } => {
                self.pre(p, b, layer, a, n)?;
                self.ring(p, b, layer, a, n)?;
                self.post(p, b, layer, a, self.input(layer + 1, a), n)
            }
            Unit::Front { .. } => {
                self.pre(p, b, layer, a, n)?;
                self.chunk_run(p, b, layer, a, n, 0, 1)
            }
            Unit::Tail { .. } => self.post(p, b, layer, a, self.input(layer + 1, a), n),
        }
    }

    /// The rest of `layer` after its attention core (`a.core`): output projection and its
    /// residual, the MLP, its residual and the layer scalar into `a.x[1]`, and the next layer's
    /// input norm into `next` (after the last layer the final norm).
    pub(crate) fn post(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, next: Span, n: u32) -> Result<()> {
        p.mark(format!("layer {layer} post"));
        let (l, d) = (self.m, &self.m.d);
        let w = &l.layers[layer];
        let (nkv, dh) = d.heads(d.is_global(layer));
        let gq = d.nh / nkv;
        if u64::from(w.o.k) != gq * nkv * dh || w.down.k != w.gate.n || w.up.n != w.gate.n {
            return Err(format!("layer {layer}: padded widths do not chain (o {}x{}, gate {}, down {})", w.o.n, w.o.k, w.gate.n, w.down.k).into());
        }
        let shape = [self.hid(), n, self.hp()];
        self.project(p, b, a.core, w.o, a.o, n)?;
        let cast = self.cast(layer, sidx::MLP_IN);
        let (o, x0, x1, h2) = (self.hidden(a.o, n)?, self.hidden(a.x[0], n)?, self.hidden(a.flow.x[1], n)?, self.normed(a.h2, n, cast)?);
        let op = self.k.resnorm(b, [o, w.w_pa, x0, w.w_post], None, [x1, h2], shape, cast)?;
        let mut reads = vec![o, w.w_pa, x0, w.w_post];
        reads.extend(cast.map(|c| c.table));
        p.push(op, &reads, &[x1, h2]);
        self.project(p, b, a.h2, w.gate, a.gate, n)?;
        self.project(p, b, a.h2, w.up, a.up, n)?;
        let f = w.gate.n;
        let fb = u64::from(n) * u64::from(f) * 2;
        let (g, u, m) = (lead(a.gate, fb)?, lead(a.up, fb)?, lead(a.m, fb / 2 * w.down.el())?);
        let table = self.cast(layer, sidx::ACT).map(|c| c.table);
        let op = self.k.gelu(b, g, u, m, f, n, table)?;
        let mut reads = vec![g, u];
        reads.extend(table);
        p.push(op, &reads, &[m]);
        self.project(p, b, a.m, w.down, a.mo, n)?;
        let mo = self.hidden(a.mo, n)?;
        // The sublayer the layer ends with: its output, that output's norm and the stream it joins.
        let [x, wx, res] = match (&w.ple, &a.ple, a.flow.ple) {
            (Some((pg, pp, w_pl)), Some(pa), Some(rows)) => {
                p.mark(format!("layer {layer} per-layer input"));
                let (xs, unread) = (self.hidden(pa.x, n)?, self.hidden(pa.y, n)?);
                let op = self.k.resnorm(b, [mo, w.w_pf, x1, w.w_pf], None, [xs, unread], shape, None)?;
                p.push(op, &[mo, w.w_pf, x1], &[xs, unread]);
                self.project(p, b, pa.x, *pg, pa.gate, n)?;
                let bytes = u64::from(n) * u64::from(pg.n) * 2;
                let (g, own, m) = (lead(pa.gate, bytes)?, part(rows, layer as u64 * bytes, bytes)?, lead(pa.m, bytes)?);
                let op = self.k.gelu(b, g, own, m, pg.n, n, None)?;
                p.push(op, &[g, own], &[m]);
                self.project(p, b, pa.m, *pp, pa.o, n)?;
                [self.hidden(pa.o, n)?, *w_pl, xs]
            }
            (None, None, _) => [mo, w.w_pf, x1],
            _ => return Err(format!("layer {layer}: a per-layer input without its buffers").into()),
        };
        let w_next = l.layers.get(layer + 1).map_or(l.w_final, |x| x.w_in);
        let cast = self.cast(layer + 1, sidx::ATTN_IN);
        if let (Some(sk), Some(st)) = (self.steer, self.l.steer.as_ref().filter(|st| st.layer == layer)) {
            let is_tile = a.x[0] == a.x[1];
            let (raw_out, unread, steered_out) = if is_tile {
                let slot = usize::from(a.x[0] == self.l.tile[1].x[0]);
                (self.hidden(st.tile_x[slot], n)?, self.hidden(st.tile_unread[slot], n)?, self.hidden(a.x[1], n)?)
            } else {
                (self.hidden(a.x[1], n)?, self.hidden(st.step_unread, n)?, self.hidden(st.step_out, n)?)
            };
            let op = self.k.resnorm(b, [x, wx, res, w_next], Some(w.ls), [raw_out, unread], shape, None)?;
            p.push(op, &[x, wx, res, w.ls, w_next], &[raw_out, unread]);
            let (dose, dose_lanes) = if is_tile {
                (st.spans.lane_dose(0)?, 1)
            } else {
                (st.spans.doses, st.spans.lanes)
            };
            if !n.is_multiple_of(dose_lanes) {
                return Err(format!("steering row count {n} is not a multiple of dose slots {dose_lanes}").into());
            }
            if let Bind::Card(db) = b {
                let op = sk.launch(db, [raw_out, st.spans.r, dose, steered_out], self.hp(), n / dose_lanes, dose_lanes)?;
                p.push(op, &[raw_out, st.spans.r, dose], &[steered_out]);
            }
            let y = self.normed(next, n, cast)?;
            let op = self.k.norm(b, steered_out, w_next, y, self.hid(), n, self.hp(), cast)?;
            let mut reads = vec![steered_out, w_next];
            reads.extend(cast.map(|c| c.table));
            p.push(op, &reads, &[y]);
            return self.tapped(p, b, layer, a, steered_out, n);
        }
        let (y, out) = (self.normed(next, n, cast)?, self.hidden(a.x[1], n)?);
        let op = self.k.resnorm(b, [x, wx, res, w_next], Some(w.ls), [out, y], shape, cast)?;
        let mut reads = vec![x, wx, res, w.ls, w_next];
        reads.extend(cast.map(|c| c.table));
        p.push(op, &reads, &[out, y]);
        self.tapped(p, b, layer, a, out, n)
    }

    /// The dense product of the image embedder, `sum = x dense^T` in f32.
    pub(crate) fn soft_dense(&self, p: &mut Prog, e: &Dense, rows: u32) -> Result<()> {
        p.mark("image dense");
        p.extend(f32_rows(rows, e.w.k, e.w.n, BLayout::Nk, [e.x, e.w.span, e.sum])?, &[e.x, e.w.span], &[e.sum]);
        Ok(())
    }

    /// The projection of the image embedder's normed rows to the decoder's width.
    pub(crate) fn soft_project(&self, p: &mut Prog, b: Bind<'_, '_>, e: &Embedder) -> Result<()> {
        p.mark("image projection");
        self.project(p, b, e.n, e.proj, e.out, e.size.rows())
    }

    /// The projection `w` of a clip's normed rows to the decoder's width, through the same buffers.
    pub(crate) fn clip_project(&self, p: &mut Prog, b: Bind<'_, '_>, e: &Embedder, w: super::plan::Mat) -> Result<()> {
        p.mark("audio projection");
        self.project(p, b, e.n, w, e.out, e.size.rows())
    }

    /// The normed row `sel` of a tile of `n` rows (the last layer leaves them in `a.h`) as the
    /// readout's input.
    pub(crate) fn select(&self, p: &mut Prog, b: Bind<'_, '_>, a: &Acts, n: u32) -> Result<()> {
        p.mark("select");
        let l = self.l;
        let (h, sel, fin) = (self.hidden(a.h, n)?, lead(l.sel, 4)?, self.hidden(l.fin, 1)?);
        let op = self.k.embed(b, h, sel, fin, self.hp(), n, 1)?;
        p.push(op, &[h, sel], &[fin]);
        Ok(())
    }

    /// The row `sel` of a tile of `n` rows as the input of the layers its units leave out ([`Tail`]): the
    /// residual stream in front of them, its norm and the row's per-layer inputs.
    ///
    /// [`Tail`]: super::plan::Tail
    // TODO(proof #1217): the layers behind a tile's units read, for its last row, what
    // units that ran every layer would have left them.
    pub(crate) fn resume(&self, p: &mut Prog, b: Bind<'_, '_>, a: &Acts, n: u32) -> Result<()> {
        p.mark("last row");
        let l = self.l;
        let tail = l.tail.ok_or("a model whose tiles run every layer")?;
        let to = &l.step[tail.from];
        let (x, sel, row) = (self.hidden(a.x[1], n)?, lead(l.sel, 4)?, self.hidden(to.x[0], STEP_ROWS)?);
        let op = self.k.embed(b, x, sel, row, self.hp(), n, STEP_ROWS)?;
        p.push(op, &[x, sel], &[row]);
        self.first_norm(p, b, tail.from, to, STEP_ROWS)?;
        if let (Some(from), Some(own)) = (a.flow.ple, to.flow.ple) {
            // one row of every layer's block: row `sel` of layer 0 is row `sel + n` of layer 1
            let (ple, layers) = (l.d.ple as u32, l.d.n_layers as u32);
            let (sel, own) = (lead(tail.sel, u64::from(layers) * 4)?, lead(own, u64::from(layers * ple) * 2)?);
            let op = self.k.embed(b, from, sel, own, ple, n * layers, layers)?;
            p.push(op, &[from, sel], &[own]);
        }
        Ok(())
    }

    /// The readout of the first `n` normed rows of `fin`: tied projection, soft cap, the mask of
    /// the tokens the model must not emit, and each row's greedy token into `ids`.
    pub(crate) fn readout(&self, p: &mut Prog, b: Bind<'_, '_>, n: u32, ids: Span) -> Result<()> {
        p.mark("readout");
        let l = self.l;
        let vocab = l.embed.n;
        self.project(p, b, l.fin, l.embed, l.logits, n)?;
        let bytes = u64::from(n) * u64::from(vocab) * 2;
        let (lg, cp) = (lead(l.logits, bytes)?, lead(l.capped, bytes)?);
        // the mask comes before the pick: the card's choice and every row the host reads agree
        let op = self.k.softcap(b, lg, cp, vocab, n, l.d.softcap, &l.suppress)?;
        p.push(op, &[lg], &[cp]);
        let ids = lead(ids, u64::from(n) * 4)?;
        let op = self.k.argmax(b, cp, ids, vocab, n)?;
        p.push(op, &[cp], &[ids]);
        Ok(())
    }

    /// The pass input of a step that verifies the drafts: the scaled embeddings of the `n` tokens
    /// in the drafter's token lines, and the first layer's norm of them.
    pub(crate) fn embed_drafted(&self, p: &mut Prog, b: Bind<'_, '_>, dr: &Drafter, n: u32) -> Result<()> {
        p.mark("embed drafts");
        let l = self.l;
        let a = &l.step[0];
        let row = u64::from(self.hp()) * 2;
        for i in 0..n {
            let (id, out) = (lead(dr.token(i)?, 4)?, part(a.flow.emb, u64::from(i) * row, row)?);
            let op = self.k.embed(b, l.embed.span, id, out, self.hp(), l.embed.n, 1)?;
            p.push(op, &[l.embed.span, id], &[out]);
        }
        // (a launch may wait for 64 others: the rows of many lanes are more gathers than that)
        // TODO(proof #1217): the blocks hold every row once.
        for first in (0..n).step_by(BLOCK as usize) {
            let rows = BLOCK.min(n - first);
            let block = |s: Span| part(s, u64::from(first) * row, u64::from(rows) * row);
            let (emb, x0) = (block(a.flow.emb)?, block(a.x[0])?);
            let op = self.k.chscale(b, emb, l.embed_scale, x0, self.hp(), rows)?;
            p.push(op, &[emb, l.embed_scale], &[x0]);
        }
        let pitch = (dr.token(0)?.bytes() / 4) as u32;
        self.per_layer(p, b, a, dr.tokens(n)?, pitch, n)?;
        self.first_norm(p, b, 0, a, n)
    }

    /// The token half of row `lane` of `lanes` in the input of drafter pass `i`: the scaled embedding of
    /// that lane's token line `i`.
    fn draft_token(&self, p: &mut Prog, b: Bind<'_, '_>, dr: &Drafter, i: u32, [lane, lanes]: [u32; 2]) -> Result<()> {
        let (l, hp) = (self.l, self.hp());
        let (id, out) = (lead(dr.token_of(i, lane, lanes)?, 4)?, dr.input_of(i, lane, lanes)?[0]);
        // Pass 0 makes two inputs: each token has its own row of the gathered embeddings.
        let emb = part(dr.acts[0].flow.emb, u64::from(i * lanes + lane) * out.bytes(), out.bytes())?;
        let op = self.k.embed(b, l.embed.span, id, emb, hp, l.embed.n, 1)?;
        p.push(op, &[l.embed.span, id], &[emb]);
        let op = self.k.chscale(b, emb, l.embed_scale, out, hp, 1)?;
        p.push(op, &[emb, l.embed_scale], &[out]);
        Ok(())
    }

    /// Pass `i` of the drafter over the first `nch` chunks of the target's cache: from input row
    /// `i` to the draft in token line `i + 1` and input row `i + 1`. Pass 0 makes its own input,
    /// from token line 0 and the verified row the host selects.
    // TODO(proof #1217): pass i reads input row i, which one program wrote whole, and
    // writes token line i + 1 and input row i + 1; it writes no byte of the target's caches.
    pub(crate) fn draft(&self, p: &mut Prog, b: Bind<'_, '_>, dr: &Drafter, i: u32, nch: u32) -> Result<()> {
        let n = STEP_ROWS;
        self.draft_in(p, b, dr, i, n)?;
        let e = self.drafter(dr);
        let d = &e.m.d;
        for (layer, a) in dr.acts.iter().enumerate() {
            e.pre(p, b, layer, a, n)?;
            if d.is_global(layer) {
                e.chunks(p, b, layer, a, n, 0, nch)?;
                e.merge(p, b, layer, a, n, nch)?;
            } else {
                e.ring(p, b, layer, a, n)?;
            }
            e.post(p, b, layer, a, dr.acts.get(layer + 1).map_or(dr.y, |x| x.h), n)?;
        }
        self.draft_out(p, b, dr, i, n)
    }

    /// What pass `i` of the drafter does before its layers, for a row of each of `lanes` lanes.
    pub(crate) fn draft_in(&self, p: &mut Prog, b: Bind<'_, '_>, dr: &Drafter, i: u32, lanes: u32) -> Result<()> {
        p.mark(format!("draft {i} input"));
        for lane in (0..lanes).filter(|_| i == 0) {
            let (rows, sel) = (self.hidden(dr.states, dr.state_rows)?, part(dr.sel, u64::from(lane) * super::plan::LINE, 4)?);
            let state = dr.input_of(0, lane, lanes)?[1];
            let op = self.k.embed(b, rows, sel, state, self.hp(), dr.state_rows, 1)?;
            p.push(op, &[rows, sel], &[state]);
            self.draft_token(p, b, dr, 0, [lane, lanes])?;
        }
        let first = &dr.acts[0];
        // (each lane's row comes from two launches, and an operation waits for 64 others at most)
        // TODO(proof #1217): the blocks hold every lane once.
        let (inputs, to) = (dr.inputs(i)?, self.drafter(dr).hidden(first.x[0], lanes)?);
        for lane in (0..lanes).step_by(BLOCK as usize) {
            let rows = BLOCK.min(lanes - lane);
            let block = |s: Span| part(s, s.bytes() / u64::from(lanes) * u64::from(lane), s.bytes() / u64::from(lanes) * u64::from(rows));
            self.project(p, b, block(inputs)?, dr.pre, block(to)?, rows)?;
        }
        self.drafter(dr).first_norm(p, b, 0, first, lanes)
    }

    /// What it does behind them: each lane's draft, and what the next pass reads.
    pub(crate) fn draft_out(&self, p: &mut Prog, b: Bind<'_, '_>, dr: &Drafter, i: u32, lanes: u32) -> Result<()> {
        p.mark(format!("draft {i} readout"));
        let (vocab, row) = (dr.table.n, u64::from(dr.dec.hp) * 2);
        self.project(p, b, dr.y, dr.table, self.l.logits, lanes)?;
        for lane in 0..lanes {
            let bytes = u64::from(vocab) * 2;
            let (lg, id) = (part(self.l.logits, u64::from(lane) * bytes, bytes)?, lead(dr.token_of(i + 1, lane, lanes)?, 4)?);
            let op = self.k.argmax(b, lg, id, vocab, 1)?;
            p.push(op, &[lg], &[id]);
            if i + 1 < dr.k {
                self.draft_token(p, b, dr, i + 1, [lane, lanes])?;
                let state = dr.input_of(i + 1, lane, lanes)?[1];
                self.project(p, b, part(dr.y, u64::from(lane) * row, row)?, dr.post, state, 1)?;
            }
        }
        Ok(())
    }
}

/// The layers of each of a step's programs, in order: a run of sliding layers and the global
/// layer after them. The programs of one step share the global buffers one layer at a time. No
/// program holds layers on both sides of a prompt's [`Tail`].
///
/// [`Tail`]: super::plan::Tail
// TODO(proof #1217): the groups cover every layer exactly once, in order, and none holds
// two global layers.
pub(crate) fn groups(d: &crate::engine::gemma4::G4Dims) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    for l in 0..d.n_layers {
        if d.is_global(l) || l + 1 == d.n_layers || l + 1 == prompt_layers(d) {
            out.push(start..l + 1);
            start = l + 1;
        }
    }
    out
}

/// The chunks one prompt program covers after a global layer's first.
pub(crate) const RUN: u32 = 4;

/// A prompt tile's programs, in order, over the layers it runs ([`prompt_layers`]). Between a global layer's front, which ends with chunk 0 of
/// its cache, and its tail run the programs of its other chunks and their merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unit {
    /// A sliding layer.
    Sliding { layer: usize },
    /// The `global`-th global layer.
    Front { layer: usize, global: usize },
    Tail { layer: usize },
}

// TODO(proof #1217): with the second tile one unit behind the first, a layer's keys and
// values of the first tile are written before the second tile's rows read them, and the global
// buffers are never held by both.
pub(crate) fn units(d: &crate::engine::gemma4::G4Dims) -> Vec<Unit> {
    let mut global = 0;
    let mut out = Vec::new();
    for layer in 0..prompt_layers(d) {
        if d.is_global(layer) {
            out.extend([Unit::Front { layer, global }, Unit::Tail { layer }]);
            global += 1;
        } else {
            out.push(Unit::Sliding { layer });
        }
    }
    out
}

/// The chunks a program must hold to run position `pos`.
// TODO(proof #1217): chunks_of(pos) * CHUNK > pos.
pub(crate) const fn chunks_of(pos: u32) -> u32 {
    pos / CHUNK + 1
}

/// The counts of [`direct_spare::sizes`](crate::engine::direct_spare::sizes) that serve every step alone: each doubling, and the load's own.
// TODO(proof #1217): coarse(c) is a subset of sizes(c) that ends with c.
pub(crate) fn coarse(chunks: u32) -> Vec<u32> {
    (0..).map(|i| 1 << i).take_while(|&w| w < chunks).chain([chunks]).collect()
}

/// The runs that cover chunks `1..nch` in order, from `by_first[c - 1]`, the runs a load has from
/// chunk `c` on by their length. `None` when they leave a chunk out.
// TODO(proof #1217): the runs cover 1..nch once each, in order.
pub(crate) fn chunk_runs<T>(by_first: &[ByWidth<T>], nch: u32) -> Option<Vec<&T>> {
    let (mut c, mut out) = (1, Vec::new());
    while c < nch {
        let (len, t) = by_first.get(c as usize - 1)?.within(nch - c)?;
        out.push(t);
        c += len;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::gemma4::tests::{b12, b31, e2b, e4b};

    #[test]
    fn groups_cover_every_layer_once_in_order_with_one_global_layer_at_most() {
        for spec in [e2b(), e4b(), b12(), b31()] {
            let d = super::super::plan::dims(&spec).unwrap();
            let g = groups(&d);
            assert!(prompt_layers(&d) == d.n_layers || g.iter().any(|r| r.start == prompt_layers(&d)));
            assert_eq!(g.iter().cloned().flatten().collect::<Vec<_>>(), (0..d.n_layers).collect::<Vec<_>>());
            assert!(g.iter().all(|r| r.clone().filter(|&l| d.is_global(l)).count() <= 1));
        }
    }

    #[test]
    fn two_tiles_one_unit_apart_never_share_the_global_buffers_and_read_written_keys() {
        for spec in [e2b(), e4b(), b12(), b31()] {
            let d = super::super::plan::dims(&spec).unwrap();
            let u = units(&d);
            let layer = |u: Unit| match u {
                Unit::Sliding { layer } | Unit::Front { layer, .. } | Unit::Tail { layer } => layer,
            };
            assert_eq!(u.iter().filter(|x| !matches!(x, Unit::Tail { .. })).map(|&x| layer(x)).collect::<Vec<_>>(), (0..prompt_layers(&d)).collect::<Vec<_>>());
            // the tiles write every key a later pass reads
            assert!((0..d.n_layers).all(|l| d.kv_source(l) < prompt_layers(&d)));
            for w in u.windows(2) {
                // The first tile runs w[1] beside the second tile's w[0]: never two fronts, and
                // the first tile wrote the keys of w[0]'s layer in an earlier program.
                assert!(!matches!((w[0], w[1]), (Unit::Front { .. }, Unit::Front { .. })));
                assert!(layer(w[0]) < layer(w[1]) || matches!((w[0], w[1]), (Unit::Front { .. }, Unit::Tail { .. })));
            }
        }
    }

    /// A load's runs over `chunks` chunks: single ones, and those of `more` where they fit.
    fn runs(chunks: u32, more: &[u32]) -> Vec<ByWidth<(u32, u32)>> {
        (1..chunks)
            .map(|first| {
                let mut v = ByWidth::default();
                for &len in more.iter().filter(|&&len| (first - 1) % RUN == 0 && first + len <= chunks) {
                    v.insert(len, (first, len));
                }
                v.insert(1, (first, 1));
                v
            })
            .collect()
    }

    #[test]
    fn the_runs_of_a_tile_cover_every_chunk_after_the_first_once() {
        for more in [&[][..], &[RUN], &[4, 2, 3]] {
            for chunks in 1..=64u32 {
                let have = runs(chunks, more);
                for nch in 1..=chunks {
                    let got = chunk_runs(&have, nch).unwrap();
                    assert_eq!(got.iter().flat_map(|&&(c, len)| c..c + len).collect::<Vec<_>>(), (1..nch).collect::<Vec<_>>(), "{nch} of {chunks}");
                    // a load with every length runs whole blocks and one rest
                    assert!(more.len() < 3 || got.len() as u32 == (nch - 1).div_ceil(RUN));
                }
                assert!(chunk_runs(&have, chunks + 1).is_none());
            }
        }
    }

    #[test]
    fn the_coarse_widths_serve_every_position() {
        for chunks in 1..=64u32 {
            let (all, few) = (crate::engine::direct_spare::sizes(chunks), coarse(chunks));
            assert!(few.iter().all(|w| all.contains(w)) && few.windows(2).all(|x| x[0] < x[1]), "{few:?}");
            let mut have = ByWidth::default();
            few.iter().rev().for_each(|&w| have.insert(w, w));
            assert_eq!(have.widths(), few);
            for need in 1..=chunks {
                let got = *have.serving(chunks_of(need * CHUNK - 1)).unwrap().1;
                assert!(got >= need && got < 2 * need, "{need} chunks run {got}");
            }
            assert_eq!(have.serving(chunks_of(chunks * CHUNK)), None);
        }
    }
}
