//! The operations of Gemma 4 passes, as Direct programs.
//!
//! A decode step runs a group of whole layers per program: the sliding layers up to a global
//! layer, and that layer. Each layer of a step has buffers of its own, so the only bytes a step
//! program writes twice are the residual stream's. A step's programs exist once per width of a
//! ladder of chunk counts ([`widths`]): the pass runs those of the narrowest width that holds its
//! positions, and the softmax masks the keys past them. A prompt tile runs one program per layer,
//! or per part of a global layer, over the tile's shared buffers; there a global layer's
//! attention runs one program per chunk of its cache, and one program per chunk count merges the
//! chunks.
//!
//! The end of a sublayer (its norm and the residual) and the norm of the next one's input are one
//! kernel, so a layer finds its normed input in `Acts::h` and leaves the next layer's there.
//!
//! [`Prog`] records what each operation reads and writes and gives every operation an edge
//! from each earlier one it must follow: the producer it reads, and the readers and writer of
//! bytes it overwrites (the matrix engine's dependency inference adds no edges for a rewrite).
use super::kernels::{rows, Bind, Front, Kernels};
use super::plan::{Acts, Layout, CHUNK, TILE};
use crate::engine::direct_dense::{bf16_nk, f32_rows};
use g2cf_exec::{
    arena::Span,
    packets::dag::{Dag, Node, Operation},
    tpc::Element::Bf16,
};
use g2cf_mme_desc::BLayout;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The leading `bytes` of `s`.
fn lead(s: Span, bytes: u64) -> Result<Span> {
    Ok(s.subspan(0, bytes)?)
}

/// Bytes `[at, at + bytes)` of `s`.
fn part(s: Span, at: u64, bytes: u64) -> Result<Span> {
    Ok(s.subspan(at, bytes)?)
}

/// The operations of one program in issue order, with the edges each needs.
#[derive(Default)]
pub(crate) struct Prog {
    nodes: Vec<Node>,
    /// Earlier accesses not yet covered by a later write: (bytes, operation, written).
    seen: Vec<(Span, usize, bool)>,
    marks: Vec<(usize, String)>,
}

impl Prog {
    /// Names the operations from here on in a refused program's error.
    pub(crate) fn mark(&mut self, what: impl Into<String>) {
        self.marks.push((self.nodes.len(), what.into()));
    }

    // TODO(rusty-bends-overhaul): every operation follows each earlier one that wrote bytes it
    // reads or touched bytes it writes; an access dropped from `seen` lies inside a later write
    // that follows it.
    pub(crate) fn push(&mut self, op: Operation, reads: &[Span], writes: &[Span]) {
        let at = self.nodes.len();
        let mut after: Vec<usize> = self
            .seen
            .iter()
            .filter(|(s, _, w)| writes.iter().any(|x| x.overlaps(*s)) || (*w && reads.iter().any(|r| r.overlaps(*s))))
            .map(|&(_, i, _)| i)
            .collect();
        after.sort_unstable();
        after.dedup();
        self.seen.retain(|(s, _, _)| !writes.iter().any(|x| x.contains(*s)));
        self.seen.extend(reads.iter().map(|&s| (s, at, false)));
        self.seen.extend(writes.iter().map(|&s| (s, at, true)));
        self.nodes.push(Node { op, after });
    }

    fn extend(&mut self, ops: Vec<Operation>, reads: &[Span], writes: &[Span]) {
        for op in ops {
            self.push(op, reads, writes);
        }
    }

    /// Each operation's name for a timing report: the mark it falls under and its kind.
    pub(crate) fn labels(&self) -> Vec<String> {
        self.nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let mark = self.marks.iter().rev().find(|(at, _)| *at <= i).map_or("", |(_, m)| m.as_str());
                let kind = match n.op {
                    Operation::Gemm(_) => "gemm",
                    Operation::Fp32(_) => "fp32 gemm",
                    Operation::DenseF32(_) => "dense f32",
                    Operation::Reduction(_) => "reduction",
                    Operation::Tpc(_) => "kernel",
                    Operation::Edma(_) => "edma",
                    Operation::CompactMme(_) => "compact mme",
                };
                format!("{mark}: {kind}")
            })
            .collect()
    }

    /// The program's nodes with the matrix engine's inferred edges added. `reuse` lists every
    /// span the program writes more than once.
    pub(crate) fn finish(self, b: Bind<'_, '_>, reuse: &[Span], what: &str) -> Result<Vec<Node>> {
        use crate::engine::direct_trace::{edges, edges_by, skip, thin};
        let nodes = match b {
            Bind::Card(b) => edges(b, self.nodes, reuse, &self.marks, what)?,
            Bind::Host(data) => edges_by(|n| Dag::with_tiled_reuse(n, data, reuse).map_err(|e| e.to_string()), self.nodes, &self.marks, what)?,
        };
        Ok(thin(nodes, skip()?))
    }
}

/// Where a pass's operations read and write.
pub(crate) struct Emit<'a> {
    pub(crate) k: &'a Kernels<'a>,
    pub(crate) l: &'a Layout,
    /// The final logit soft cap.
    pub(crate) cap: f32,
}

impl Emit<'_> {
    fn hp(&self) -> u32 {
        self.l.hp
    }

    fn hid(&self) -> u32 {
        self.l.d.hid as u32
    }

    /// `n` rows of a hidden-width buffer.
    fn hidden(&self, s: Span, n: u32) -> Result<Span> {
        lead(s, u64::from(n) * u64::from(self.hp()) * 2)
    }

    /// The spans a pass rewrites: the residual stream, a tile's normed layer input (the first
    /// layer's program writes its own and the next one's) and the token ids.
    pub(crate) fn reuse(&self) -> Vec<Span> {
        let mut v = self.l.x.to_vec();
        v.extend([self.l.tile.h, self.l.ids]);
        v
    }

    /// `c = a W^T` over `n` rows: `a [n][w.k]`, `c [n][w.n]`.
    fn project(&self, p: &mut Prog, _b: Bind<'_, '_>, a: Span, w: super::plan::Mat, c: Span, n: u32) -> Result<()> {
        let a = lead(a, u64::from(n) * u64::from(w.k) * 2)?;
        let c = lead(c, u64::from(n) * u64::from(w.n) * 2)?;
        let g = bf16_nk(n, w.k, w.n, [a, w.span, c]).map_err(|e| format!("projection {n}x{}x{}: {e}", w.k, w.n))?;
        p.push(Operation::Gemm(g), &[a, w.span], &[c]);
        Ok(())
    }

    /// The pass input for `n` rows: `x[0] = embed[id] * sqrt(hid)`, and `layer`'s norm of it.
    pub(crate) fn embed(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32) -> Result<()> {
        p.mark("embed");
        let l = self.l;
        let ids = lead(l.ids, u64::from(n) * 4)?;
        let (emb, x0) = (self.hidden(l.emb, n)?, self.hidden(l.x[0], n)?);
        let op = self.k.embed(b, l.embed.span, ids, emb, self.hp(), l.embed.n, n)?;
        p.push(op, &[l.embed.span, ids], &[emb]);
        let op = self.k.chscale(b, emb, l.embed_scale, x0, self.hp(), n)?;
        p.push(op, &[emb, l.embed_scale], &[x0]);
        let (w, h) = (l.layers[layer].w_in, self.hidden(a.h, n)?);
        let op = self.k.norm(b, x0, w, h, self.hid(), n, self.hp())?;
        p.push(op, &[x0, w], &[h]);
        Ok(())
    }

    /// Projections and the attention front end of `layer` over the `n` normed rows of `a.h`: the
    /// query block, and the layer's keys and values written into its ring or cache.
    pub(crate) fn pre(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32) -> Result<()> {
        p.mark(format!("layer {layer} front"));
        let (l, d) = (self.l, &self.l.d);
        let w = &l.layers[layer];
        let glob = d.is_global(layer);
        let (nkv, dh) = d.heads(glob);
        let (nkv, dh, nh) = (nkv as u32, dh as u32, d.nh as u32);
        let gq = nh / nkv;
        if d.is_shared(layer) || d.ple > 0 {
            return Err("Gemma 4 Direct: shared-key layers and per-layer inputs come with the E sizes".into());
        }
        let (Some(wk), Some(kn), Some(kv)) = (w.k, w.kn, l.kv[layer]) else {
            return Err(format!("layer {layer} has no keys of its own").into());
        };
        self.project(p, b, a.h, w.q, a.q, n)?;
        self.project(p, b, a.h, wk, a.k, n)?;
        if let Some(wv) = w.v {
            self.project(p, b, a.h, wv, a.v, n)?;
        }
        let qb_bytes = u64::from(dh) * u64::from(gq * n) * u64::from(nkv) * 2;
        let qb = lead(if glob { l.glob.qb } else { a.ring.qb }, qb_bytes)?;
        let qrows = lead(a.q, u64::from(n) * u64::from(w.q.n) * 2)?;
        let krows = lead(a.k, u64::from(n) * u64::from(wk.n) * 2)?;
        let vrows = w.v.map(|wv| lead(a.v, u64::from(n) * u64::from(wv.n) * 2)).transpose()?;
        let rope = if glob { l.rope_g } else { l.rope_s };
        let pairs = if glob { d.g_pairs } else { d.s_pairs };
        let f = Front {
            q: rows(qrows, Bf16, nh * dh, n, w.q.n)?,
            k: rows(krows, Bf16, nkv * dh, n, wk.n)?,
            v: match (w.v, vrows) {
                (Some(wv), Some(vr)) => Some(rows(vr, Bf16, nkv * dh, n, wv.n)?),
                _ => None,
            },
            qn: w.qn,
            kn,
            rope,
            cursor: l.cursor,
            qb,
            kc: kv.k,
            vc: kv.v,
            dh,
            nkv,
            cap: if glob { CHUNK } else { d.ring as u32 },
            batches: if glob { nkv * l.chunks() } else { nkv },
            ring: !glob,
            rv: pairs.div_ceil(128) as u32,
            positions: l.ctx,
        };
        let cur = lead(l.cursor, 4)?;
        let mut reads = vec![qrows, krows, w.qn, kn, rope.0, rope.1, cur];
        reads.extend(vrows);
        let op = self.k.front(b, &f, n, 0)?;
        p.push(op, &reads, &[qb, kv.k, kv.v]);
        Ok(())
    }

    /// The attention core of a sliding layer over its ring, into `a.core`.
    pub(crate) fn ring(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32) -> Result<()> {
        p.mark(format!("layer {layer} ring"));
        let (l, d) = (self.l, &self.l.d);
        let kv = l.kv[layer].ok_or("a sliding layer without a ring")?;
        let (nkv, dh) = d.heads(false);
        let (nkv, dh) = (nkv as u32, dh as u32);
        let gq = d.nh as u32 / nkv;
        let (r, ring) = (gq * n, d.ring as u32);
        let (rq, rk, rs) = (u64::from(r) * u64::from(dh), u64::from(ring) * u64::from(dh), u64::from(r) * u64::from(ring));
        let rg = a.ring;
        for g in 0..u64::from(nkv) {
            let (q, k, s) = (part(rg.qb, g * rq * 2, rq * 2)?, part(kv.k, g * rk * 2, rk * 2)?, part(rg.scores, g * rs * 4, rs * 4)?);
            p.extend(f32_rows(r, dh, ring, BLayout::Nk, [q, k, s])?, &[q, k], &[s]);
        }
        let all = |s: Span, el: u64| lead(s, rs * u64::from(nkv) * el);
        let (sc, pr) = (all(rg.scores, 4)?, all(rg.probs, 2)?);
        let st = lead(rg.stats, u64::from(r) * u64::from(nkv) * 512)?;
        let cur = lead(l.cursor, 4)?;
        let op = self.k.soft_ring(b, [sc, cur, pr, st], ring, r, nkv, n, d.window as u32)?;
        p.push(op, &[sc, cur], &[pr, st]);
        for g in 0..u64::from(nkv) {
            let (pg, v, o) = (part(rg.probs, g * rs * 2, rs * 2)?, part(kv.v, g * rk * 2, rk * 2)?, part(rg.part, g * rq * 4, rq * 4)?);
            p.extend(f32_rows(r, ring, dh, BLayout::Kn, [pg, v, o])?, &[pg, v], &[o]);
        }
        let (pt, core) = (lead(rg.part, rq * u64::from(nkv) * 4)?, lead(a.core, rq * u64::from(nkv) * 2)?);
        let op = self.k.core(b, pt, st, core, dh, gq, n, nkv, 1)?;
        p.push(op, &[pt, st], &[core]);
        Ok(())
    }

    /// `nch` chunks of a global layer's attention from chunk `first`: scores, weights, and each
    /// chunk's partial output and statistics. The scores and weights use the leading batches of
    /// their buffers.
    // TODO(rusty-bends-overhaul): chunk c of the cache meets score, weight, partial and statistics
    // batches of its own; partials and statistics are indexed by the chunk, not by the program.
    pub(crate) fn chunks(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, n: u32, first: u32, nch: u32) -> Result<()> {
        p.mark(format!("layer {layer} chunks {first}..{}", first + nch));
        let (l, d) = (self.l, &self.l.d);
        let kv = l.kv[layer].ok_or("a global layer without a cache")?;
        let (nkv, dh) = d.heads(true);
        let (nkv, dh) = (nkv as u32, dh as u32);
        let gq = d.nh as u32 / nkv;
        let r = gq * n;
        let (rq, rk, rs) = (u64::from(r) * u64::from(dh), u64::from(CHUNK) * u64::from(dh), u64::from(r) * u64::from(CHUNK));
        let gl = l.glob;
        let batches = u64::from(nkv) * u64::from(nch);
        let at = u64::from(first) * u64::from(nkv);
        for i in 0..batches {
            let g = i % u64::from(nkv);
            let (q, k, s) = (part(gl.qb, g * rq * 2, rq * 2)?, part(kv.k, (at + i) * rk * 2, rk * 2)?, part(gl.scores, i * rs * 4, rs * 4)?);
            p.extend(f32_rows(r, dh, CHUNK, BLayout::Nk, [q, k, s])?, &[q, k], &[s]);
        }
        let (sc, pr) = (lead(gl.scores, rs * batches * 4)?, lead(gl.probs, rs * batches * 2)?);
        let st = part(gl.stats, at * u64::from(r) * 512, batches * u64::from(r) * 512)?;
        let cur = lead(l.cursor, 4)?;
        let op = self.k.soft_chunk(b, [sc, cur, pr, st], CHUNK, r, nkv, n, first * CHUNK, nch)?;
        p.push(op, &[sc, cur], &[pr, st]);
        for i in 0..batches {
            let (pg, v, o) = (part(gl.probs, i * rs * 2, rs * 2)?, part(kv.v, (at + i) * rk * 2, rk * 2)?, part(gl.part, (at + i) * rq * 4, rq * 4)?);
            p.extend(f32_rows(r, CHUNK, dh, BLayout::Kn, [pg, v, o])?, &[pg, v], &[o]);
        }
        Ok(())
    }

    /// The merge of the first `nch` chunks of a global layer's attention into `a.core`.
    pub(crate) fn merge(&self, p: &mut Prog, b: Bind<'_, '_>, a: &Acts, n: u32, nch: u32) -> Result<()> {
        p.mark(format!("merge {nch}"));
        let d = &self.l.d;
        let (nkv, dh) = d.heads(true);
        let (nkv, dh) = (nkv as u32, dh as u32);
        let gq = d.nh as u32 / nkv;
        let rows = u64::from(gq * n) * u64::from(nkv);
        let gl = self.l.glob;
        let pt = lead(gl.part, rows * u64::from(dh) * u64::from(nch) * 4)?;
        let st = lead(gl.stats, rows * u64::from(nch) * 512)?;
        let core = lead(a.core, rows * u64::from(dh) * 2)?;
        let op = self.k.core(b, pt, st, core, dh, gq, n, nkv, nch)?;
        p.push(op, &[pt, st], &[core]);
        Ok(())
    }

    /// The rest of `layer` after its attention core (`a.core`): output projection and its
    /// residual, the MLP, its residual and the layer scalar into `x[0]`, and the next layer's
    /// input norm into `next` (after the last layer the final norm).
    pub(crate) fn post(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, next: Span, n: u32) -> Result<()> {
        p.mark(format!("layer {layer} post"));
        let (l, d) = (self.l, &self.l.d);
        let w = &l.layers[layer];
        let (nkv, dh) = d.heads(d.is_global(layer));
        let gq = d.nh / nkv;
        if u64::from(w.o.k) != gq * nkv * dh || w.down.k != w.gate.n || w.up.n != w.gate.n {
            return Err(format!("layer {layer}: padded widths do not chain (o {}x{}, gate {}, down {})", w.o.n, w.o.k, w.gate.n, w.down.k).into());
        }
        let shape = [self.hid(), n, self.hp()];
        self.project(p, b, a.core, w.o, a.o, n)?;
        let (o, x0, x1, h2) = (self.hidden(a.o, n)?, self.hidden(l.x[0], n)?, self.hidden(l.x[1], n)?, self.hidden(a.h2, n)?);
        let op = self.k.resnorm(b, [o, w.w_pa, x0, w.w_post], None, [x1, h2], shape)?;
        p.push(op, &[o, w.w_pa, x0, w.w_post], &[x1, h2]);
        self.project(p, b, a.h2, w.gate, a.gate, n)?;
        self.project(p, b, a.h2, w.up, a.up, n)?;
        let f = w.gate.n;
        let fb = u64::from(n) * u64::from(f) * 2;
        let (g, u, m) = (lead(a.gate, fb)?, lead(a.up, fb)?, lead(a.m, fb)?);
        let op = self.k.gelu(b, g, u, m, f, n)?;
        p.push(op, &[g, u], &[m]);
        self.project(p, b, a.m, w.down, a.mo, n)?;
        let w_next = l.layers.get(layer + 1).map_or(l.w_final, |x| x.w_in);
        let (mo, y) = (self.hidden(a.mo, n)?, self.hidden(next, n)?);
        let op = self.k.resnorm(b, [mo, w.w_pf, x1, w_next], Some(w.ls), [x0, y], shape)?;
        p.push(op, &[mo, w.w_pf, x1, w.ls, w_next], &[x0, y]);
        Ok(())
    }

    /// A tile's normed row `sel` (of the last layer's `tile.h`) as the readout's input.
    pub(crate) fn select(&self, p: &mut Prog, b: Bind<'_, '_>) -> Result<()> {
        p.mark("select");
        let l = self.l;
        let (h, sel, fin) = (self.hidden(l.tile.h, TILE)?, lead(l.sel, 4)?, self.hidden(l.fin, 1)?);
        let op = self.k.embed(b, h, sel, fin, self.hp(), TILE, 1)?;
        p.push(op, &[h, sel], &[fin]);
        Ok(())
    }

    /// The readout of the normed row `fin`: tied projection, soft cap, and the greedy token into
    /// `ids[0]`.
    pub(crate) fn readout(&self, p: &mut Prog, b: Bind<'_, '_>) -> Result<()> {
        p.mark("readout");
        let l = self.l;
        let vocab = l.embed.n;
        self.project(p, b, l.fin, l.embed, l.logits, 1)?;
        let (lg, cp) = (lead(l.logits, u64::from(vocab) * 2)?, lead(l.capped, u64::from(vocab) * 2)?);
        let op = self.k.softcap(b, lg, cp, vocab, 1, self.cap)?;
        p.push(op, &[lg], &[cp]);
        let id = lead(l.ids, 4)?;
        let op = self.k.argmax(b, cp, id, vocab, 1)?;
        p.push(op, &[cp], &[id]);
        Ok(())
    }
}

/// The layers of each of a step's programs, in order: a run of sliding layers and the global
/// layer after them. The programs of one step share the global buffers one layer at a time.
// TODO(rusty-bends-overhaul): the groups cover every layer exactly once, in order, and none holds
// two global layers.
pub(crate) fn groups(d: &crate::engine::gemma4::G4Dims) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    for l in 0..d.n_layers {
        if d.is_global(l) || l + 1 == d.n_layers {
            out.push(start..l + 1);
            start = l + 1;
        }
    }
    out
}

/// The chunk counts a step has programs for, ascending to `chunks`: every count up to 8, then
/// four per doubling, so a pass reads at most a quarter more keys than its chunks hold.
// TODO(rusty-bends-overhaul): widths(c) ascends strictly from 1 to c.
pub(crate) fn widths(chunks: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut w = 1;
    while w < chunks {
        out.push(w);
        w += if w < 8 { 1 } else { 1 << (w.ilog2() - 2) };
    }
    out.push(chunks);
    out
}

/// The narrowest of `widths` that holds position `pos`.
// TODO(rusty-bends-overhaul): the width at the returned index covers pos + 1 positions.
pub(crate) fn width_for(widths: &[u32], pos: u32) -> Option<usize> {
    let need = pos / CHUNK + 1;
    let i = widths.partition_point(|&w| w < need);
    (i < widths.len()).then_some(i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::gemma4::tests::{b12, b31};

    #[test]
    fn groups_cover_every_layer_once_in_order_with_one_global_layer_at_most() {
        for spec in [b12(), b31()] {
            let d = super::super::plan::dims(&spec).unwrap();
            let g = groups(&d);
            assert_eq!(g.iter().cloned().flatten().collect::<Vec<_>>(), (0..d.n_layers).collect::<Vec<_>>());
            assert!(g.iter().all(|r| r.clone().filter(|&l| d.is_global(l)).count() <= 1));
        }
    }

    #[test]
    fn widths_ascend_to_the_load_and_hold_every_position_closely() {
        for chunks in 1..=64u32 {
            let w = widths(chunks);
            assert_eq!((w[0], w.last().copied()), (1, Some(chunks)), "{chunks}");
            assert!(w.windows(2).all(|x| x[0] < x[1]), "{w:?}");
            for need in 1..=chunks {
                for pos in [(need - 1) * CHUNK, need * CHUNK - 1] {
                    let got = w[width_for(&w, pos).unwrap()];
                    assert!(got >= need && got * 4 <= need * 5, "{need} chunks run {got} of {w:?}");
                }
            }
            assert_eq!(width_for(&w, chunks * CHUNK), None);
        }
    }

    #[test]
    fn edges_follow_producers_and_rewrites() {
        use g2cf_exec::arena::Arena;
        let s = Arena::hbm(0x1001_6000_8000_0000, 1 << 20).unwrap().backing();
        let (a, b, c) = (s.subspan(0, 4096).unwrap(), s.subspan(4096, 4096).unwrap(), s.subspan(8192, 4096).unwrap());
        let mut p = Prog::default();
        let op = || {
            let g = g2cf_mme_desc::Gemm::bf16_long_nk(
                1,
                4096,
                512,
                g2cf_mme_desc::Bf16Matrix::new(0x1001_6000_8000_0000, 8192, 4096),
                g2cf_mme_desc::Bf16Matrix::new(0x1001_6000_8001_0000, 1 << 22, 4096),
                g2cf_mme_desc::Bf16Matrix::new(0x1001_6000_8080_0000, 1024, 512),
            )
            .unwrap();
            Operation::Gemm(g)
        };
        p.push(op(), &[a], &[b]); // 0: a -> b
        p.push(op(), &[b], &[c]); // 1: b -> c (reads 0)
        p.push(op(), &[c], &[a]); // 2: c -> a (reads 1; rewrites a, read by 0)
        p.push(op(), &[a], &[b]); // 3: a -> b (reads 2; rewrites b, written by 0 and read by 1)
        let after: Vec<Vec<usize>> = p.nodes.iter().map(|n| n.after.clone()).collect();
        assert_eq!(after, vec![vec![], vec![0], vec![0, 1], vec![0, 1, 2]]);
    }
}
