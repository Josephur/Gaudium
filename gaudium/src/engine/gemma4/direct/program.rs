//! The operations of Gemma 4 passes, as Direct programs.
//!
//! A decode step runs a run of whole layers per program: from the attention residual of one
//! global layer, through the sliding layers after it, to the front end of the next global
//! layer. Each layer of a step has buffers of its own, so the only bytes a step program writes
//! twice are the residual stream's. A prompt tile runs one program per layer, or per part of a
//! global layer, over the tile's shared buffers. A global layer's attention runs one program
//! per chunk of its cache, and one program per chunk count merges the chunks.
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

    /// The spans a pass rewrites: the residual stream and the token ids.
    pub(crate) fn reuse(&self) -> Vec<Span> {
        let mut v = self.l.x.to_vec();
        v.push(self.l.ids);
        v
    }

    /// `y = rmsnorm(x) w` over the hidden channels of `n` rows of padded buffers.
    fn norm(&self, p: &mut Prog, b: Bind<'_, '_>, x: Span, w: Span, y: Span, n: u32) -> Result<()> {
        let (x, y) = (self.hidden(x, n)?, self.hidden(y, n)?);
        let op = self.k.norm(b, x, w, y, self.hid(), n, self.hp())?;
        p.push(op, &[x, w], &[y]);
        Ok(())
    }

    /// `c = a W^T` over `n` rows: `a [n][w.k]`, `c [n][w.n]`.
    fn project(&self, p: &mut Prog, _b: Bind<'_, '_>, a: Span, w: super::plan::Mat, c: Span, n: u32) -> Result<()> {
        let a = lead(a, u64::from(n) * u64::from(w.k) * 2)?;
        let c = lead(c, u64::from(n) * u64::from(w.n) * 2)?;
        let g = bf16_nk(n, w.k, w.n, [a, w.span, c]).map_err(|e| format!("projection {n}x{}x{}: {e}", w.k, w.n))?;
        p.push(Operation::Gemm(g), &[a, w.span], &[c]);
        Ok(())
    }

    fn add(&self, p: &mut Prog, b: Bind<'_, '_>, x: Span, y: Span, sum: Span, n: u32) -> Result<()> {
        let (x, y, sum) = (self.hidden(x, n)?, self.hidden(y, n)?, self.hidden(sum, n)?);
        let op = self.k.add(b, x, y, sum, n * self.hp())?;
        p.push(op, &[x, y], &[sum]);
        Ok(())
    }

    /// The pass input: `x[0] = embed[id] * sqrt(hid)` for `n` rows.
    pub(crate) fn embed(&self, p: &mut Prog, b: Bind<'_, '_>, n: u32) -> Result<()> {
        p.mark("embed");
        let l = self.l;
        let ids = lead(l.ids, u64::from(n) * 4)?;
        let (emb, x0) = (self.hidden(l.emb, n)?, self.hidden(l.x[0], n)?);
        let op = self.k.embed(b, l.embed.span, ids, emb, self.hp(), l.embed.n, n)?;
        p.push(op, &[l.embed.span, ids], &[emb]);
        let op = self.k.chscale(b, emb, l.embed_scale, x0, self.hp(), n)?;
        p.push(op, &[emb, l.embed_scale], &[x0]);
        Ok(())
    }

    /// Norm, projections and the attention front end of `layer` over `n` rows: the query block,
    /// and the layer's keys and values written into its ring or cache.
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
        self.norm(p, b, l.x[0], w.w_in, a.h, n)?;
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

    /// The attention core of a sliding layer over its ring, combined into `a.ring.ao`.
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
        let (pt, ao) = (lead(rg.part, rq * u64::from(nkv) * 4)?, lead(rg.ao, rq * u64::from(nkv) * 4)?);
        let op = self.k.combine(b, pt, st, ao, dh, r, nkv, 1)?;
        p.push(op, &[pt, st], &[ao]);
        Ok(())
    }

    /// One chunk of a global layer's attention: scores, weights and the chunk's partial
    /// output and statistics.
    pub(crate) fn chunk(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, n: u32, c: u32) -> Result<()> {
        p.mark(format!("layer {layer} chunk {c}"));
        let (l, d) = (self.l, &self.l.d);
        let kv = l.kv[layer].ok_or("a global layer without a cache")?;
        let (nkv, dh) = d.heads(true);
        let (nkv, dh) = (nkv as u32, dh as u32);
        let gq = d.nh as u32 / nkv;
        let r = gq * n;
        let (rq, rk, rs) = (u64::from(r) * u64::from(dh), u64::from(CHUNK) * u64::from(dh), u64::from(r) * u64::from(CHUNK));
        let gl = l.glob;
        for g in 0..u64::from(nkv) {
            let batch = u64::from(c) * u64::from(nkv) + g;
            let (q, k, s) = (part(gl.qb, g * rq * 2, rq * 2)?, part(kv.k, batch * rk * 2, rk * 2)?, part(gl.scores, g * rs * 4, rs * 4)?);
            p.extend(f32_rows(r, dh, CHUNK, BLayout::Nk, [q, k, s])?, &[q, k], &[s]);
        }
        let sc = lead(gl.scores, rs * u64::from(nkv) * 4)?;
        let pr = lead(gl.probs, rs * u64::from(nkv) * 2)?;
        let sb = u64::from(r) * u64::from(nkv) * 512;
        let st = part(gl.stats, u64::from(c) * sb, sb)?;
        let cur = lead(l.cursor, 4)?;
        let op = self.k.soft_chunk(b, [sc, cur, pr, st], CHUNK, r, nkv, n, c * CHUNK)?;
        p.push(op, &[sc, cur], &[pr, st]);
        for g in 0..u64::from(nkv) {
            let batch = u64::from(c) * u64::from(nkv) + g;
            let (pg, v, o) = (part(gl.probs, g * rs * 2, rs * 2)?, part(kv.v, batch * rk * 2, rk * 2)?, part(gl.part, batch * rq * 4, rq * 4)?);
            p.extend(f32_rows(r, CHUNK, dh, BLayout::Kn, [pg, v, o])?, &[pg, v], &[o]);
        }
        Ok(())
    }

    /// The merge of the first `nch` chunks of a global layer's attention into `glob.ao`.
    pub(crate) fn merge(&self, p: &mut Prog, b: Bind<'_, '_>, n: u32, nch: u32) -> Result<()> {
        p.mark(format!("merge {nch}"));
        let d = &self.l.d;
        let (nkv, dh) = d.heads(true);
        let (nkv, dh) = (nkv as u32, dh as u32);
        let r = d.nh as u32 / nkv * n;
        let rq = u64::from(r) * u64::from(dh) * u64::from(nkv);
        let gl = self.l.glob;
        let pt = lead(gl.part, rq * u64::from(nch) * 4)?;
        let st = lead(gl.stats, u64::from(r) * u64::from(nkv) * u64::from(nch) * 512)?;
        let ao = lead(gl.ao, rq * 4)?;
        let op = self.k.combine(b, pt, st, ao, dh, r, nkv, nch)?;
        p.push(op, &[pt, st], &[ao]);
        Ok(())
    }

    /// The rest of `layer` after its attention core (`ring.ao` or `glob.ao`): output
    /// projection and its residual, the MLP and its residual, the layer scalar into `x[0]`.
    pub(crate) fn post(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, n: u32) -> Result<()> {
        p.mark(format!("layer {layer} post"));
        let (l, d) = (self.l, &self.l.d);
        let w = &l.layers[layer];
        let glob = d.is_global(layer);
        let (nkv, dh) = d.heads(glob);
        let (nkv, dh) = (nkv as u32, dh as u32);
        let gq = d.nh as u32 / nkv;
        let ao_bytes = u64::from(dh) * u64::from(gq * n) * u64::from(nkv) * 4;
        let ao = lead(if glob { l.glob.ao } else { a.ring.ao }, ao_bytes)?;
        if w.o.k != gq * nkv * dh || w.down.k != w.gate.n || w.up.n != w.gate.n {
            return Err(format!("layer {layer}: padded widths do not chain (o {}x{}, gate {}, down {})", w.o.n, w.o.k, w.gate.n, w.down.k).into());
        }
        let core = lead(a.core, u64::from(n) * u64::from(w.o.k) * 2)?;
        let op = self.k.post(b, ao, core, dh, gq, nkv, n)?;
        p.push(op, &[ao], &[core]);
        self.project(p, b, a.core, w.o, a.o, n)?;
        self.norm(p, b, a.o, w.w_pa, a.pa, n)?;
        self.add(p, b, l.x[0], a.pa, l.x[1], n)?;
        self.norm(p, b, l.x[1], w.w_post, a.h2, n)?;
        self.project(p, b, a.h2, w.gate, a.gate, n)?;
        self.project(p, b, a.h2, w.up, a.up, n)?;
        let f = w.gate.n;
        let fb = u64::from(n) * u64::from(f) * 2;
        let (g, u, m) = (lead(a.gate, fb)?, lead(a.up, fb)?, lead(a.m, fb)?);
        let op = self.k.gelu(b, g, u, m, f, n)?;
        p.push(op, &[g, u], &[m]);
        self.project(p, b, a.m, w.down, a.mo, n)?;
        self.norm(p, b, a.mo, w.w_pf, a.pf, n)?;
        self.add(p, b, l.x[1], a.pf, l.x[2], n)?;
        let (x2, x0) = (self.hidden(l.x[2], n)?, self.hidden(l.x[0], n)?);
        let op = self.k.chscale(b, x2, w.ls, x0, self.hp(), n)?;
        p.push(op, &[x2, w.ls], &[x0]);
        Ok(())
    }

    /// The readout of the pass's last row of `x[0]`: final norm, tied projection, soft cap, and
    /// the greedy token into `ids[0]`. A step's one row is read in place; a tile's row `sel` is
    /// gathered first (in a program of its own, so no earlier write in it covers part of `x[0]`).
    pub(crate) fn readout(&self, p: &mut Prog, b: Bind<'_, '_>, n: u32) -> Result<()> {
        p.mark("readout");
        let l = self.l;
        let row = if n == 1 {
            l.x[0]
        } else {
            let x0 = self.hidden(l.x[0], TILE)?;
            let sel = lead(l.sel, 4)?;
            let last = self.hidden(l.last, 1)?;
            let op = self.k.embed(b, x0, sel, last, self.hp(), TILE, 1)?;
            p.push(op, &[x0, sel], &[last]);
            l.last
        };
        self.norm(p, b, row, l.w_final, l.fin, 1)?;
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

/// How a step's programs cover the layers: the global layers in order, and for each program
/// the layers it runs whole and the global layer whose front end ends it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Segment {
    /// The global layer whose attention residual opens the program.
    pub(crate) after: Option<usize>,
    /// Layers run whole.
    pub(crate) whole: std::ops::Range<usize>,
    /// The global layer whose front end closes the program.
    pub(crate) front: Option<usize>,
}

/// The step's programs, in order: one per global layer and one after the last.
// TODO(rusty-bends-overhaul): the segments cover every layer exactly once, in order: a global
// layer's front end closes one segment and its post opens the next.
pub(crate) fn segments(d: &crate::engine::gemma4::G4Dims) -> Vec<Segment> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut after = None;
    for l in 0..d.n_layers {
        if d.is_global(l) {
            out.push(Segment { after, whole: start..l, front: Some(l) });
            after = Some(l);
            start = l + 1;
        }
    }
    out.push(Segment { after, whole: start..d.n_layers, front: None });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::gemma4::tests::{b12, b31};

    #[test]
    fn segments_cover_every_layer_once_in_order() {
        for spec in [b12(), b31()] {
            let d = super::super::plan::dims(&spec).unwrap();
            let segs = segments(&d);
            assert_eq!(segs.len(), (0..d.n_layers).filter(|&l| d.is_global(l)).count() + 1);
            let mut seen = Vec::new();
            for s in &segs {
                seen.extend(s.after.map(|g| (g, "post")));
                for l in s.whole.clone() {
                    assert!(!d.is_global(l));
                    seen.push((l, "whole"));
                }
                seen.extend(s.front.map(|g| (g, "front")));
            }
            let order: Vec<usize> = seen.iter().map(|x| x.0).collect();
            let mut want: Vec<usize> = Vec::new();
            for l in 0..d.n_layers {
                want.push(l);
                if d.is_global(l) {
                    want.push(l);
                }
            }
            assert_eq!(order, want);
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
