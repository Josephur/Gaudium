//! Drafting on Gemma 4 Direct with a published block drafter (DFlash, DFlash2).
//!
//! The drafter reads no token of the context: it takes the target's residual stream behind a few of its
//! layers. A pass of the target projects those rows as it leaves them, and behind the last of these layers
//! writes keys and values of every row into rings of the drafter's own ([`Emit::tapped`]). They lie behind
//! the target's rings in one allocation, so whatever keeps, parks or saves a prompt keeps them with it.
//!
//! One pass then drafts the whole block ([`Emit::block`]): the last token and a row of masks for each token
//! to come, at the positions from that token on. Its rows stand in the same rings until the target has
//! verified them: the step writes its own rows over them. The drafts only choose what the target verifies.
//!
//! The heads are the target's kernels at the drafter's widths. The convolutions and the selector of a
//! DFlash2 checkpoint are the shared ones (`engine/direct_dflash2.rs`).
use super::kernels::{rows, Bind, Front, Merge, PARTS};
use super::plan::{pad, Acts, Bump, LayerKv, Layout, Mat, Ring, LINE, STATS_ROW, STEP_ROWS, TILE};
use super::program::{lead, Emit, Prog};
use super::runtime::{put, put_mat, Result};
use crate::core::gemma4::{deinterleave_channel_table, natural_channel};
use crate::engine::direct_load::Pool;
use crate::engine::gemma4::spec::dflash::G4DFlash;
use crate::engine::gemma4::G4Dims;
use crate::engine::gemma4_packer::{build_g4_rope_tables, lane_order_row};
use crate::engine::shared::drafts::dflash2::packer_dflash2::{conv_base, f32_bytes};
use crate::fp8::bf16_to_f32;
use crate::live_report::LiveReporter;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::{arena::Span, tpc::Element::Bf16};
use std::borrow::Cow;

/// Slots of the longest ring the ring softmax takes.
const LONGEST: u32 = 4096;
/// Candidates of a row and the width of the selector's tables.
const BEST: u64 = 16;
const RANK: u64 = 256;
/// The most rows of a block: their tokens and places fill a line each.
const MAX_BLOCK: u64 = LINE / 4;

/// A block drafter as a load plans it.
#[derive(Clone, Debug)]
pub(crate) struct BlockDraft {
    pub(crate) spec: G4DFlash,
    /// The drafts of a step, at most one less than the block's rows.
    pub(crate) k: u32,
}

impl BlockDraft {
    /// A drafter this backend has kernels for, behind the target `d`.
    // TODO(rusty-bends-overhaul): an admitted drafter reads layers that every prompt row runs, in order, each
    // once, and every row it writes stays in its rings until no later row sees it.
    pub(super) fn new(spec: &G4DFlash, k: u64, d: &G4Dims) -> std::result::Result<Self, String> {
        let bad = |what: String| Err(format!("Gemma 4 Direct, block drafter {}: {what}", spec.dir.display()));
        spec.check_target(d, k + 1)?;
        let h = spec.heads;
        if !matches!(h.width, 128 | 256) || h.kv == 0 || h.queries / h.kv > 8 {
            return bad(format!("{} query and {} key heads of {} channels", h.queries, h.kv, h.width));
        }
        if spec.hid != pad(spec.hid) || !spec.inter.is_multiple_of(256) || k == 0 || spec.block > MAX_BLOCK {
            return bad(format!("rows of {} and {} channels in blocks of {}", spec.hid, spec.inter, spec.block));
        }
        let last = super::plan::prompt_layers(d);
        if spec.taps.is_empty() || !spec.taps.is_sorted_by(|a, b| a < b) || spec.taps.iter().any(|&l| l >= last) {
            return bad(format!("it reads layers {:?}; a prompt runs the first {last}, in order", spec.taps));
        }
        if spec.full.iter().any(|&full| !full) && spec.ring(TILE.into()) > LONGEST.into() {
            return bad(format!("a window of {} positions", spec.window));
        }
        Ok(Self { spec: spec.clone(), k: k as u32 })
    }

    /// Slots of a layer's ring, and the positions a row of it sees: a full layer sees all that a ring holds.
    fn ring(&self, full: bool) -> [u32; 2] {
        if full { [LONGEST, LONGEST - TILE] } else { [self.spec.ring(TILE.into()) as u32, self.spec.window as u32] }
    }

    /// Bytes of the keys, or the values, of each layer.
    fn ring_bytes(&self) -> impl Iterator<Item = u64> + '_ {
        let h = self.spec.heads;
        self.spec.full.iter().map(move |&full| u64::from(self.ring(full)[0]) * h.kv * h.width * 2)
    }

    /// Bytes of all its rings.
    pub(super) fn rings(&self) -> u64 {
        self.ring_bytes().map(|b| 2 * b).sum()
    }

    /// Its layers' keys and values from byte `at` of `rings` on.
    // TODO(rusty-bends-overhaul): the drafter's rings tile the end of the allocation, once each.
    pub(super) fn kv(&self, rings: Span, mut at: u64) -> std::result::Result<Vec<LayerKv>, String> {
        let mut next = |bytes: u64| {
            let s = rings.subspan(at, bytes).map_err(|e| format!("Gemma 4 Direct drafter rings: {e}"));
            at += bytes;
            s
        };
        self.ring_bytes().map(|b| Ok(LayerKv { k: next(b)?, v: next(b)? })).collect()
    }
}

/// A two-tap convolution: the projection of a row's coefficients, and its fixed part before and behind the
/// sublayer it wraps, f32 `[2][hid]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Conv {
    pub(crate) proj: Mat,
    pub(crate) base: [Span; 2],
}

/// The weights of one layer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockWeights {
    pub(crate) w_in: Span,
    pub(crate) w_post: Span,
    pub(crate) q: Mat,
    pub(crate) k: Mat,
    pub(crate) v: Mat,
    pub(crate) o: Mat,
    pub(crate) gate: Mat,
    pub(crate) up: Mat,
    pub(crate) down: Mat,
    /// The norm weights of its heads; those of the queries hold the scale of the scores too.
    pub(crate) qn: Span,
    pub(crate) kn: Span,
    /// Around the attention and around the MLP.
    pub(crate) conv: Option<[Conv; 2]>,
}

/// The tables that pick the drafts among the best candidates of each row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Selector {
    pub(crate) proj: Mat,
    pub(crate) before: Span,
    pub(crate) after: Span,
}

/// A pass's rows on their way into the rings: the products of its tapped rows, their running sums, the
/// normed sum, and by layer the keys and values.
#[derive(Clone, Debug)]
pub(crate) struct ContextActs {
    pub(crate) taps: Vec<Span>,
    pub(crate) sums: Vec<Span>,
    pub(crate) h: Span,
    pub(crate) kv: Vec<[Span; 2]>,
}

/// What a convolution makes: its coefficients, bf16 and f32 `[rows][conv.proj.n]`, and its rows on either side.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConvActs {
    pub(crate) raw: Span,
    pub(crate) coef: Span,
    pub(crate) side: [Span; 2],
}

/// The buffers of a layer in a pass of the block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockActs {
    pub(crate) h: Span,
    pub(crate) q: Span,
    pub(crate) k: Span,
    pub(crate) v: Span,
    pub(crate) ring: Ring,
    pub(crate) core: Span,
    pub(crate) o: Span,
    pub(crate) x1: Span,
    pub(crate) h2: Span,
    pub(crate) gate: Span,
    pub(crate) up: Span,
    pub(crate) m: Span,
    pub(crate) mo: Span,
    pub(crate) x: Span,
    pub(crate) conv: Option<[ConvActs; 2]>,
}

/// What the choice of a DFlash2 block goes through: the parts' best and the rows' (values and ids each), the
/// projected rows and the scores of the pairs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SelectActs {
    pub(crate) parts: [Span; 2],
    pub(crate) best: [Span; 2],
    pub(crate) proj: Span,
    pub(crate) scores: Span,
}

/// The drafter's weights, before its buffers are laid out.
#[derive(Clone, Debug)]
pub(crate) struct Weights {
    pub(crate) taps: Vec<Mat>,
    pub(crate) w_context: Span,
    pub(crate) layers: Vec<BlockWeights>,
    pub(crate) w_final: Span,
    pub(crate) selector: Option<Selector>,
    /// Its rope tables, where the target's sliding layers have others.
    pub(crate) rope: Option<(Span, Span)>,
}

/// A block drafter in a layout.
#[derive(Clone, Debug)]
pub(crate) struct Block {
    pub(crate) of: BlockDraft,
    pub(crate) w: Weights,
    pub(crate) rope: (Span, Span),
    pub(crate) kv: Vec<LayerKv>,
    /// The rows of the first tile and of a step, and those of the second tile.
    pub(crate) context: [ContextActs; 2],
    pub(crate) emb: Span,
    pub(crate) acts: Vec<BlockActs>,
    pub(crate) y: Span,
    pub(crate) logits: Span,
    pub(crate) select: Option<SelectActs>,
    /// The drafts of a pass and the second and third choices behind them, i32 `[block - 1]` each.
    pub(crate) chain: [Span; 3],
    /// What the host writes, a line each: the block's tokens, by row how many later ones it sees, and a zero.
    pub(crate) input: Span,
    /// The tokens of a step, and in the line behind them the target's choice behind each.
    pub(crate) tok: Span,
    pub(crate) out: Span,
}

impl Weights {
    /// The drafter's weights at the end of a layout's; `w` counts their bytes.
    pub(super) fn build(a: &mut Bump, x: &BlockDraft, d: &G4Dims, ctx: u32, w: &mut u64) -> std::result::Result<Self, String> {
        let (c, bf) = (&x.spec, 2u64);
        let (hid, heads) = (c.hid, c.heads);
        let mut take = |bytes: u64| {
            let s = a.take(bytes)?;
            *w += s.bytes();
            Ok::<_, String>(s)
        };
        let mat = |take: &mut dyn FnMut(u64) -> std::result::Result<Span, String>, n: u64, k: u64| {
            Ok::<_, String>(Mat { span: take(pad(n) * pad(k) * bf)?, n: pad(n) as u32, k: pad(k) as u32, src: [n as u32, k as u32], fp8: false })
        };
        let taps = c.taps.iter().map(|_| mat(&mut take, hid, hid)).collect::<std::result::Result<_, _>>()?;
        let w_context = take(hid * bf)?;
        let layer = |_: &bool| -> std::result::Result<BlockWeights, String> {
            let conv = |take: &mut dyn FnMut(u64) -> std::result::Result<Span, String>| Ok::<_, String>(Conv { proj: mat(take, hid / 4, hid)?, base: [take(2 * hid * 4)?, take(2 * hid * 4)?] });
            Ok(BlockWeights {
                w_in: take(hid * bf)?,
                w_post: take(hid * bf)?,
                q: mat(&mut take, heads.queries * heads.width, hid)?,
                k: mat(&mut take, heads.kv * heads.width, hid)?,
                v: mat(&mut take, heads.kv * heads.width, hid)?,
                o: mat(&mut take, hid, heads.queries * heads.width)?,
                gate: mat(&mut take, c.inter, hid)?,
                up: mat(&mut take, c.inter, hid)?,
                down: mat(&mut take, hid, c.inter)?,
                qn: take(heads.width * 4)?,
                kn: take(heads.width * 4)?,
                conv: if c.second { Some([conv(&mut take)?, conv(&mut take)?]) } else { None },
            })
        };
        let layers = c.full.iter().map(layer).collect::<std::result::Result<_, _>>()?;
        let w_final = take(hid * bf)?;
        let selector = if c.second {
            let tables = c.vocab * RANK * bf;
            Some(Selector { proj: mat(&mut take, RANK, hid)?, before: take(tables)?, after: take(tables)? })
        } else {
            None
        };
        // (128 channel pairs of heads as wide turn alike at the same base)
        let shared = heads.width == 256 && d.heads(false).1 == 256 && d.s_pairs == 128 && c.theta == d.s_theta;
        let table = 128 * 4 * u64::from(ctx);
        let rope = if shared { None } else { Some((take(table)?, take(table)?)) };
        Ok(Self { taps, w_context, layers, w_final, selector, rope })
    }
}

impl Block {
    /// The drafter's buffers at the end of a layout's: `acts` counts the bytes of its passes, `io` those the
    /// host reads and writes.
    pub(super) fn build(a: &mut Bump, x: &BlockDraft, w: Weights, target_rope: (Span, Span), kv: Vec<LayerKv>, acts: &mut u64, io: &mut u64) -> std::result::Result<Self, String> {
        let (c, bf) = (&x.spec, 2u64);
        let (hid, h, t, n) = (c.hid, c.heads, u64::from(TILE), c.block);
        let mut take = |bytes: u64| {
            let s = a.take(bytes)?;
            *acts += s.bytes();
            Ok::<_, String>(s)
        };
        let spans = |take: &mut dyn FnMut(u64) -> std::result::Result<Span, String>, n: usize, bytes: u64| (0..n).map(|_| take(bytes)).collect::<std::result::Result<Vec<_>, _>>();
        // The two tiles of a pair are a layer apart: no program has the keys and values of both.
        let rows = t * h.kv * h.width * bf;
        let keys = c.full.iter().map(|_| Ok([take(rows)?, take(rows)?])).collect::<std::result::Result<Vec<_>, String>>()?;
        let mut one = || Ok::<_, String>(ContextActs { taps: spans(&mut take, c.taps.len(), t * hid * bf)?, sums: spans(&mut take, c.taps.len() - 1, t * hid * bf)?, h: take(t * hid * bf)?, kv: keys.clone() });
        let context = [one()?, one()?];
        let emb = take(n * hid * bf)?;
        let gq = h.queries / h.kv * n;
        let layer = |&full: &bool| -> std::result::Result<BlockActs, String> {
            let ring = u64::from(x.ring(full)[0]);
            let mut row = |channels: u64| take(n * channels * bf);
            let (h_, q, k, v) = (row(hid)?, row(h.queries * h.width)?, row(h.kv * h.width)?, row(h.kv * h.width)?);
            let (core, o, x1, h2) = (row(h.queries * h.width)?, row(hid)?, row(hid)?, row(hid)?);
            let (gate, up, m, mo, x) = (row(c.inter)?, row(c.inter)?, row(c.inter)?, row(hid)?, row(hid)?);
            let coefs = pad(hid / 4);
            let mut conv = || Ok::<_, String>(ConvActs { raw: row(coefs)?, coef: row(2 * coefs)?, side: [row(hid)?, row(hid)?] });
            let conv = if c.second { Some([conv()?, conv()?]) } else { None };
            let ring = Ring {
                qb: take(h.width * gq * h.kv * bf)?,
                scores: take(ring * gq * h.kv * 4)?,
                probs: take(ring * gq * h.kv * bf)?,
                part: take(h.width * gq * h.kv * 4)?,
                stats: take(STATS_ROW * gq * h.kv)?,
            };
            Ok(BlockActs { h: h_, q, k, v, ring, core, o, x1, h2, gate, up, m, mo, x, conv })
        };
        let layers = c.full.iter().map(layer).collect::<std::result::Result<_, _>>()?;
        let y = take(n * hid * bf)?;
        let logits = take(n * c.vocab * bf)?;
        let select = if c.second {
            let part = 64 * u64::from(PARTS) * n * 4;
            Some(SelectActs { parts: [take(part)?, take(part)?], best: [take(BEST * n * 4)?, take(BEST * n * 4)?], proj: take(RANK * n * bf)?, scores: take(BEST * BEST * (n - 1) * 4)? })
        } else {
            None
        };
        let mut line = |n: u64| {
            let s = a.take(n * LINE)?;
            *io += s.bytes();
            Ok::<_, String>(s)
        };
        let chain = [line(1)?, line(1)?, line(1)?];
        let (input, tok, out) = (line(3)?, line(1)?, line(1)?);
        let rope = w.rope.unwrap_or(target_rope);
        Ok(Self { of: x.clone(), w, rope, kv, context, emb, acts: layers, y, logits, select, chain, input, tok, out })
    }

    fn line(&self, i: u64) -> Result<Span> {
        Ok(self.input.subspan(i * LINE, LINE)?)
    }

    /// What the host writes in front of a pass that drafts behind `token`.
    // TODO(rusty-bends-overhaul): row t of a block of n sees the n - 1 - t rows behind it and no other.
    pub(super) fn words(&self, token: u32) -> Vec<u32> {
        let (n, line) = (self.of.spec.block as usize, MAX_BLOCK as usize);
        let mut words = vec![0; 3 * line];
        words[..n].fill(self.of.spec.mask_id as u32);
        words[0] = token;
        for (t, w) in words[line..line + n].iter_mut().enumerate() {
            *w = (n - 1 - t) as u32;
        }
        words
    }

    /// The target's choices of a step of `n` rows.
    pub(super) fn picks(&self, n: u32) -> Result<Span> {
        lead(self.out, u64::from(n) * 4)
    }

    /// The buffers `a` of a step that verifies the block's drafts: it reads its tokens where the drafter
    /// leaves them.
    pub(super) fn step(&self, a: &Acts) -> Acts {
        Acts { flow: super::plan::Flow { ids: self.tok, ..a.flow }, ..*a }
    }

    #[cfg(test)]
    pub(super) fn spans(&self) -> Vec<Span> {
        let mut v = vec![self.w.w_context, self.w.w_final, self.emb, self.y, self.logits, self.input, self.tok, self.out];
        v.extend(self.chain);
        v.extend(self.w.taps.iter().map(|m| m.span));
        v.extend(self.w.rope.iter().flat_map(|r| [r.0, r.1]));
        v.extend(self.w.selector.iter().flat_map(|s| [s.proj.span, s.before, s.after]));
        for w in &self.w.layers {
            v.extend([w.w_in, w.w_post, w.qn, w.kn]);
            v.extend([w.q, w.k, w.v, w.o, w.gate, w.up, w.down].map(|m| m.span));
            v.extend(w.conv.iter().flatten().flat_map(|c| [c.proj.span, c.base[0], c.base[1]]));
        }
        v.extend(self.kv.iter().flat_map(|kv| [kv.k, kv.v]));
        for c in &self.context {
            v.extend(c.taps.iter().chain(&c.sums).chain([&c.h]));
        }
        v.extend(self.context[0].kv.iter().flatten());
        for a in &self.acts {
            v.extend([a.h, a.q, a.k, a.v, a.core, a.o, a.x1, a.h2, a.gate, a.up, a.m, a.mo, a.x]);
            v.extend([a.ring.qb, a.ring.scores, a.ring.probs, a.ring.part, a.ring.stats]);
            v.extend(a.conv.iter().flatten().flat_map(|c| [c.raw, c.coef, c.side[0], c.side[1]]));
        }
        v.extend(self.select.iter().flat_map(|s| [s.parts[0], s.parts[1], s.best[0], s.best[1], s.proj, s.scores]));
        v
    }
}

impl Emit<'_> {
    /// Behind `layer` of a pass of `n` rows of the target, whose output is `x`: the drafter's product of them
    /// where it reads that layer, and behind the last such layer the keys and values of the rows. (The size's
    /// own drafter runs layers too: nobody reads those.)
    // TODO(rusty-bends-overhaul): every row of the target, of a tile, a step or a verified draft, is in the
    // drafter's rings at its own position before a block that follows it runs.
    pub(super) fn tapped(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize, a: &Acts, x: Span, n: u32) -> Result<()> {
        let Some(bl) = self.l.block.as_ref().filter(|_| std::ptr::eq(self.m, &self.l.dec)) else { return Ok(()) };
        let Some(i) = bl.of.spec.taps.iter().position(|&l| l == layer) else { return Ok(()) };
        p.mark(format!("layer {layer} for the drafter"));
        let c = &bl.context[usize::from(a.flow.x[0] == self.l.tile[1].flow.x[0])];
        self.project(p, b, x, bl.w.taps[i], c.taps[i], n)?;
        if i + 1 < c.taps.len() {
            return Ok(());
        }
        p.mark("context of the drafter");
        let (hid, hp) = (bl.of.spec.hid as u32, self.l.hp);
        let bytes = u64::from(n) * u64::from(hp) * 2;
        let mut sum = lead(c.taps[0], bytes)?;
        for (&tap, &to) in c.taps[1..].iter().zip(&c.sums) {
            let (tap, to) = (lead(tap, bytes)?, lead(to, bytes)?);
            p.push(self.k.add(b, [sum, tap, to], n * hp)?, &[sum, tap], &[to]);
            sum = to;
        }
        let h = lead(c.h, bytes)?;
        p.push(self.k.norm(b, sum, bl.w.w_context, h, hid, n, hp, None)?, &[sum, bl.w.w_context], &[h]);
        let (heads, cur) = (bl.of.spec.heads, lead(a.flow.cursor, 4)?);
        let (dh, nkv) = (heads.width as u32, heads.kv as u32);
        for (((w, kv), &[k, v]), &full) in bl.w.layers.iter().zip(&bl.kv).zip(&c.kv).zip(&bl.of.spec.full) {
            self.project(p, b, h, w.k, k, n)?;
            self.project(p, b, h, w.v, v, n)?;
            let bytes = u64::from(n) * u64::from(w.k.n) * 2;
            let (k, v) = (lead(k, bytes)?, lead(v, bytes)?);
            let row = |s| rows(s, Bf16, nkv * dh, n, w.k.n);
            let op = self.k.context_kv(b, [row(k)?, row(v)?], w.kn, bl.rope, self.l.ctx, a.flow.cursor, [kv.k, kv.v], [dh, bl.of.ring(full)[0], nkv, 1])?;
            p.push(op, &[k, v, w.kn, bl.rope.0, bl.rope.1, cur], &[kv.k, kv.v]);
        }
        Ok(())
    }

    /// Side `side` of convolution `c` over the `n` rows `x` of a block.
    #[allow(clippy::too_many_arguments)]
    fn convolve(&self, p: &mut Prog, b: Bind<'_, '_>, c: &Conv, a: &ConvActs, side: usize, x: Span, n: u32) -> Result<Span> {
        let (hid, pitch) = (c.proj.k, c.proj.n);
        let (x, coef, y) = (lead(x, u64::from(n * hid) * 2)?, lead(a.coef, u64::from(n * pitch) * 4)?, a.side[side]);
        let op = self.k.conv(b, [x, coef, c.base[side], y], side as u32, [hid, n, n, pitch])?;
        p.push(op, &[x, coef, c.base[side]], &[y]);
        Ok(y)
    }

    /// The coefficients of convolution `c` for the rows `h`, and its first side over them.
    fn convolved(&self, p: &mut Prog, b: Bind<'_, '_>, c: &Conv, a: &ConvActs, h: Span, n: u32) -> Result<Span> {
        self.project(p, b, h, c.proj, a.raw, n)?;
        p.push(self.k.widen(b, a.raw, a.coef, n * c.proj.n)?, &[a.raw], &[a.coef]);
        self.convolve(p, b, c, a, 0, h, n)
    }

    /// A pass of the drafter: from the host's words ([`Block::words`]) and the position in `cursor` to the
    /// tokens of a step.
    // TODO(rusty-bends-overhaul): the pass writes the drafter's own buffers, its rings at the positions of the
    // block, and the step's tokens; no byte of the target's caches.
    pub(super) fn block(&self, p: &mut Prog, b: Bind<'_, '_>) -> Result<()> {
        let l = self.l;
        let bl = l.block.as_ref().ok_or("a load without a block drafter")?;
        let (c, n) = (&bl.of.spec, bl.of.spec.block as u32);
        let (hid, hp, h) = (c.hid as u32, l.hp, c.heads);
        let (dh, nkv, gq) = (h.width as u32, h.kv as u32, (h.queries / h.kv) as u32);
        let cursor = l.step[0].flow.cursor;
        let (ids, ext) = (lead(bl.line(0)?, u64::from(n) * 4)?, lead(bl.line(1)?, u64::from(n) * 4)?);
        let cur = lead(cursor, 4)?;
        p.mark("block input");
        // (plain rows of the target's table: the drafter was trained on them)
        p.push(self.k.embed(b, l.embed.span, ids, bl.emb, hp, l.embed.n, n)?, &[l.embed.span, ids], &[bl.emb]);
        let mut x = bl.emb;
        for (i, ((w, a), kv)) in bl.w.layers.iter().zip(&bl.acts).zip(&bl.kv).enumerate() {
            let full = c.full[i];
            p.mark(format!("block layer {i} attention"));
            p.push(self.k.norm(b, x, w.w_in, a.h, hid, n, hp, None)?, &[x, w.w_in], &[a.h]);
            let conv = |i: usize| w.conv.as_ref().zip(a.conv.as_ref()).map(|(c, a)| (&c[i], &a[i]));
            let from = conv(0).map_or(Ok(a.h), |(c, to)| self.convolved(p, b, c, to, a.h, n))?;
            for (m, to) in [(w.q, a.q), (w.k, a.k), (w.v, a.v)] {
                self.project(p, b, from, m, to, n)?;
            }
            let [ring, window] = bl.of.ring(full);
            let front = Front {
                q: rows(a.q, Bf16, gq * nkv * dh, n, w.q.n)?,
                k: rows(a.k, Bf16, nkv * dh, n, w.k.n)?,
                v: Some(rows(a.v, Bf16, nkv * dh, n, w.v.n)?),
                qn: w.qn,
                kn: w.kn,
                rope: bl.rope,
                cursor,
                qb: a.ring.qb,
                kc: kv.k,
                vc: kv.v,
                dh,
                nkv,
                cap: ring,
                batches: nkv,
                ring: true,
                rv: 1,
                positions: l.ctx,
                kv8: None,
                raw: true,
            };
            p.push(self.k.front(b, &front, n, 0)?, &[a.q, a.k, a.v, w.qn, w.kn, bl.rope.0, bl.rope.1, cur], &[a.ring.qb, kv.k, kv.v]);
            let later = (full || !c.causal).then_some(ext);
            let [part, stats] = self.over_ring(p, b, a.ring, *kv, cursor, later, [nkv, dh, gq, n], [ring, window])?;
            p.push(self.k.core(b, part, stats, a.core, dh, gq, n, nkv, 1, Merge::Plain, None)?, &[part, stats], &[a.core]);
            self.project(p, b, a.core, w.o, a.o, n)?;
            let out = conv(0).map_or(Ok(a.o), |(c, to)| self.convolve(p, b, c, to, 1, a.o, n))?;
            p.push(self.k.add(b, [x, out, a.x1], n * hp)?, &[x, out], &[a.x1]);
            p.mark(format!("block layer {i} MLP"));
            p.push(self.k.norm(b, a.x1, w.w_post, a.h2, hid, n, hp, None)?, &[a.x1, w.w_post], &[a.h2]);
            let from = conv(1).map_or(Ok(a.h2), |(c, to)| self.convolved(p, b, c, to, a.h2, n))?;
            self.project(p, b, from, w.gate, a.gate, n)?;
            self.project(p, b, from, w.up, a.up, n)?;
            p.push(self.k.swiglu(b, [a.gate, a.up, a.m], w.gate.n, n)?, &[a.gate, a.up], &[a.m]);
            self.project(p, b, a.m, w.down, a.mo, n)?;
            let out = conv(1).map_or(Ok(a.mo), |(c, to)| self.convolve(p, b, c, to, 1, a.mo, n))?;
            p.push(self.k.add(b, [a.x1, out, a.x], n * hp)?, &[a.x1, out], &[a.x]);
            x = a.x;
        }
        p.mark("block readout");
        p.push(self.k.norm(b, x, bl.w.w_final, bl.y, hid, n, hp, None)?, &[x, bl.w.w_final], &[bl.y]);
        self.project(p, b, bl.y, l.embed, bl.logits, n)?;
        self.choose(p, b, bl, ids, n)?;
        let (token, zero, tok) = (lead(ids, 4)?, lead(bl.line(2)?, 4)?, lead(bl.tok, u64::from(bl.of.k + STEP_ROWS) * 4)?);
        let drafts = lead(bl.chain[0], u64::from(bl.of.k) * 4)?;
        p.push(self.k.next(b, token, zero, drafts, tok, bl.of.k)?, &[token, zero, drafts], &[tok]);
        Ok(())
    }

    /// The drafts of a block of `n` rows from its logits: row `t` predicts the token of its own position.
    fn choose(&self, p: &mut Prog, b: Bind<'_, '_>, bl: &Block, ids: Span, n: u32) -> Result<()> {
        let vocab = self.l.embed.n;
        let [chain, second, third] = bl.chain;
        let steps = u64::from(n - 1) * 4;
        let (Some(w), Some(a)) = (&bl.w.selector, &bl.select) else {
            let row = u64::from(vocab) * 2;
            let (logits, chain) = (bl.logits.subspan(row, u64::from(n - 1) * row)?, lead(chain, steps)?);
            p.push(self.k.argmax(b, logits, chain, vocab, n - 1)?, &[logits], &[chain]);
            return Ok(());
        };
        let bytes = |s: Span, n: u64| lead(s, n * 4);
        let best = [bytes(a.best[0], BEST * u64::from(n))?, bytes(a.best[1], BEST * u64::from(n))?];
        let [first, then] = self.k.topk(b, bl.logits, a.parts, best, vocab, n)?;
        p.push(first, &[bl.logits], &a.parts);
        p.push(then, &a.parts, &best);
        self.project(p, b, bl.y, w.proj, a.proj, n)?;
        let scores = bytes(a.scores, BEST * BEST * u64::from(n - 1))?;
        let reads = [best[0], best[1], a.proj, w.before, w.after, ids];
        p.push(self.k.score(b, reads, scores, vocab, n)?, &reads, &[scores]);
        let chain = [lead(chain, steps)?, lead(second, steps)?, lead(third, steps)?];
        p.push(self.k.walk(b, scores, best[0], chain, n)?, &[scores, best[0]], &chain);
        Ok(())
    }
}

/// `raw`'s rows of `row` bytes in the order in which the kernels take a head's channels.
fn in_lanes(raw: &[u8], row: usize) -> Vec<u8> {
    let mut out = vec![0; raw.len()];
    for (r, from) in raw.chunks_exact(row).enumerate() {
        let to = lane_order_row(r as u64) as usize * row;
        out[to..to + row].copy_from_slice(from);
    }
    out
}

/// Norm weights bf16 `[dh]`, times `scale`, as the front ends read them.
fn head_norm(raw: &[u8], scale: f32) -> Vec<u8> {
    let all: Vec<f32> = raw.as_chunks::<2>().0.iter().map(|&x| bf16_to_f32(u16::from_le_bytes(x)) * scale).collect();
    f32_bytes(&deinterleave_channel_table(&all))
}

/// The rope tables of `n` positions for heads of 128 channels, whose two halves turn against each other
/// inside one vector: the lanes of the first half hold the sine's negative.
// TODO(rusty-bends-overhaul): lanes j and j ^ 16 of either vector hold channels c and c ^ 64.
fn rope_128(theta: f64, n: usize) -> (Vec<u8>, Vec<u8>) {
    let lanes: Vec<(f64, f32)> = (0..2)
        .flat_map(|h| (0..64).map(move |j| natural_channel(h, j)))
        .map(|c| (theta.powf(-2.0 * (c % 64) as f64 / 128.0), if c < 64 { -1.0 } else { 1.0 }))
        .collect();
    let angle = move |(at, (f, sign)): (usize, (f64, f32))| {
        let (s, c) = (at as f64 * f).sin_cos();
        (c as f32, s as f32 * sign)
    };
    let (c, s): (Vec<f32>, Vec<f32>) = (0..n).flat_map(|at| lanes.iter().map(move |&l| (at, l))).map(angle).unzip();
    (f32_bytes(&c), f32_bytes(&s))
}

/// Names the drafter's weights.
pub(super) fn load<'env>(pool: &Pool<'_, 'env>, l: &Layout, store: &'env SafetensorsStore, live: &LiveReporter) -> Result<()> {
    let bl = l.block.as_ref().ok_or("a layout without its drafter")?;
    let c = &bl.of.spec;
    let hid = c.hid as usize;
    live.set_phase("loading", "uploading the Gemma 4 block drafter");
    let of = |name: &str, elements: u64| -> Result<Cow<'env, [u8]>> {
        let raw = store.tensor_data(name)?;
        if raw.len() as u64 != elements * 2 || store.get(name)?.dtype != "BF16" {
            return Err(format!("block drafter {name}: {} bytes, not {elements} bf16 values", raw.len()).into());
        }
        Ok(raw)
    };
    let mat = |name: &str, m: Mat| of(name, u64::from(m.src[0]) * u64::from(m.src[1]));
    // fc [hid][taps hid] is a product for each tapped layer
    let (taps, row) = (c.taps.len(), hid * 2);
    let fc = of("fc.weight", (hid * hid * taps) as u64)?;
    for (i, &m) in bl.w.taps.iter().enumerate() {
        let own: Vec<u8> = fc.chunks_exact(row * taps).flat_map(|r| &r[i * row..(i + 1) * row]).copied().collect();
        put_mat(pool, &format!("fc {i}"), m, own)?;
    }
    put(pool, "hidden_norm", bl.w.w_context, of("hidden_norm.weight", c.hid)?)?;
    put(pool, "norm", bl.w.w_final, of("norm.weight", c.hid)?)?;
    let scale = 1.0 / (c.heads.width as f32).sqrt();
    for (i, w) in bl.w.layers.iter().enumerate() {
        let name = |x: &str| format!("layers.{i}.{x}");
        for (to, x) in [(w.w_in, "input_layernorm.weight"), (w.w_post, "post_attention_layernorm.weight")] {
            put(pool, &name(x), to, of(&name(x), c.hid)?)?;
        }
        for (to, x, scale) in [(w.qn, "self_attn.q_norm.weight", scale), (w.kn, "self_attn.k_norm.weight", 1.0)] {
            put(pool, &name(x), to, head_norm(&of(&name(x), c.heads.width)?, scale))?;
        }
        for (m, x) in [(w.q, "self_attn.q_proj.weight"), (w.k, "self_attn.k_proj.weight"), (w.v, "self_attn.v_proj.weight")] {
            put_mat(pool, &name(x), m, in_lanes(&mat(&name(x), m)?, row))?;
        }
        for (m, x) in [(w.o, "self_attn.o_proj.weight"), (w.gate, "mlp.gate_proj.weight"), (w.up, "mlp.up_proj.weight"), (w.down, "mlp.down_proj.weight")] {
            put_mat(pool, &name(x), m, mat(&name(x), m)?)?;
        }
        for (conv, x) in w.conv.iter().flatten().zip(["attention_conv", "mlp_conv"]) {
            let proj = name(&format!("{x}.kernel_projection.weight"));
            put_mat(pool, &proj, conv.proj, mat(&proj, conv.proj)?)?;
            let base = name(&format!("{x}.base_kernel"));
            let raw = of(&base, 4 * c.hid)?;
            for (side, &to) in conv.base.iter().enumerate() {
                put(pool, &format!("{base} {side}"), to, conv_base(&raw, side, hid))?;
            }
        }
    }
    if let Some(s) = &bl.w.selector {
        let proj = "candidate_selector.hidden_projection.weight";
        put_mat(pool, proj, s.proj, mat(proj, s.proj)?)?;
        for (to, x) in [(s.before, "candidate_selector.predecessor_codebook"), (s.after, "candidate_selector.successor_codebook")] {
            put(pool, x, to, of(x, c.vocab * RANK)?)?;
        }
    }
    if let Some((cos, sin)) = bl.w.rope {
        let n = l.ctx as usize;
        let (c_, s) = if c.heads.width == 128 { rope_128(c.theta, n) } else { build_g4_rope_tables(c.heads.width, 128, c.theta, n) };
        put(pool, "drafter rope 0", cos, c_)?;
        put(pool, "drafter rope 1", sin, s)?;
    }
    Ok(())
}

/// What [`load`] makes in host memory, as `runtime::made_on_host` counts it.
// TODO(rusty-bends-overhaul): every matrix and table the drafter's load copies in host memory is one of these.
pub(super) fn made_on_host(bl: &Block) -> Vec<[u64; 2]> {
    let mats = bl.w.taps.iter().chain(bl.w.layers.iter().flat_map(|w| [&w.q, &w.k, &w.v]));
    let mut all: Vec<[u64; 2]> = mats.map(|m| [m.span.bytes(), 0]).collect();
    all.extend(bl.w.rope.map(|(c, s)| [c.bytes() + s.bytes(); 2]));
    all
}
