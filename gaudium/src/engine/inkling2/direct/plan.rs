//! The device memory of a Direct Inkling 2 load, from the graphs it runs, before any allocation.
//!
//! The persistent buffers are the decode step's at the widest context bucket (weights, global
//! K/V caches, sliding rings and convolution histories, the step's named activations); a prompt
//! tile adds its row buffers and the largest scratch area any of its application graphs needs
//! (intermediates packed by lifetime, [`super::bind::scratch`]). Nothing is keyed on a model
//! name or a fixed context list: every byte comes from the checkpoint's description, the context
//! and the tile.

use super::bind::{self, up};
use super::lower;
use crate::engine::inkling2::{
    build_embed_graph, build_final_graph, build_head_graph, is_hist_name, is_kv_name,
    is_prefill_special, is_weight_name, source_buffers_keep, try_build_app_graph, try_build_step_graph, IkDims,
    CURSOR_BYTES, IK_CHUNK, PF_DUMMIES,
};
use crate::engine::direct_experts::{pieces, routes};
use crate::engine::direct_prefix::Kept;
use crate::engine::mem_report::MemReport;
use crate::synapse::graph::GraphBuilder;
use crate::verified::HbmCat;
use g2cf_exec::tpc::KERNEL_BYTES;
use std::collections::BTreeMap;

/// The widest prompt tile the plan tries first; it halves down to [`MIN_TILE`] when a context
/// does not fit. A tile reads most of an expert bank whatever its width, so wide ones cost least a row.
pub(crate) const MAX_TILE: u64 = 1024;
pub(crate) const MIN_TILE: u64 = 8;

/// Device bytes of one configuration, by category.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Plan {
    pub max_ctx: u64,
    pub tile: u64,
    /// Weights and tables (expert codes as packed, dense matrices in the layout the products read).
    pub weights: u64,
    /// Global layers' K/V caches, which grow with the context.
    pub kv: u64,
    /// Sliding K/V rings and short-convolution histories (bounded).
    pub rings: u64,
    /// The step's named activations and the prompt tile's row buffers.
    pub acts: u64,
    /// The largest lifetime-packed scratch of a prompt graph.
    pub scratch: u64,
    /// One instruction window per kernel text, and the route words and run tables.
    pub code: u64,
    /// Every persistent buffer by name with its bytes (the arena allocates exactly these).
    pub buffers: BTreeMap<String, u64>,
}

/// The most matrix launches the K/V products of one global application aim for: past this the
/// step's dispatch, not its HBM traffic, sets the decode rate.
pub(crate) const APP_LAUNCHES: u64 = 2048;

/// Rows of one K/V chunk at `max_ctx` positions: the graph's own chunk, doubled while the two
/// products per K/V head and chunk exceed [`APP_LAUNCHES`] and the chunk stays within what one
/// product reduces over and one launch of the softmax holds.
// TODO(rusty-bends-overhaul): the result is IK_CHUNK * 2^k <= super::kernels::MAX_CHUNK, and
// either its products fit APP_LAUNCHES or twice it exceeds MAX_CHUNK.
pub(crate) fn chunk_rows(d: &IkDims, max_ctx: u64) -> u64 {
    let mut c = IK_CHUNK;
    while 2 * d.nkv * max_ctx.div_ceil(c) > APP_LAUNCHES && 2 * c <= super::kernels::MAX_CHUNK {
        c *= 2;
    }
    c
}

/// K/V chunks that hold `max_ctx` positions.
// TODO(rusty-bends-overhaul): chunks(d, n) * d.chunk >= n and (chunks(d, n) - 1) * d.chunk < n.
pub(crate) fn chunks(d: &IkDims, max_ctx: u64) -> u64 {
    max_ctx.div_ceil(d.chunk)
}

fn add(a: u64, b: u64) -> Result<u64, String> {
    a.checked_add(b).ok_or_else(|| "Inkling 2 Direct plan overflows u64".to_string())
}

impl Plan {
    /// All bytes the load allocates in its arena.
    pub(crate) fn total(&self) -> Result<u64, String> {
        [self.weights, self.kv, self.rings, self.acts, self.scratch, self.code]
            .into_iter()
            .try_fold(0, add)?
            .checked_next_multiple_of(4096)
            .ok_or_else(|| "Inkling 2 Direct plan overflows u64".to_string())
    }

    /// The memory plan as a session reserves it (the arena plus the SDK's pools and headroom).
    pub(crate) fn serving_bytes(&self) -> Result<u64, String> {
        crate::engine::direct_owner::stock_total(self.total()?)
    }

    /// The plan itemised by category, with the session's reserve and page padding, and the
    /// bytes it adds up to ([`Plan::serving_bytes`]).
    // TODO(rusty-bends-overhaul): the report's items add up to serving_bytes(), category by
    // category as total() counts them.
    pub(crate) fn mem_report(&self, kept: &Kept) -> Result<(MemReport, u64), String> {
        let mut r = MemReport::default();
        for (name, &bytes) in &self.buffers {
            let b = up(bytes)?;
            let (cat, part) = if is_weight_name(name) {
                (HbmCat::CatWeights, "weights")
            } else if is_kv_name(name) && !name.ends_with("ring") {
                (HbmCat::CatKv, "global K/V")
            } else if is_kv_name(name) || is_hist_name(name) {
                (HbmCat::CatCheckpoints, "rings and histories")
            } else {
                (HbmCat::CatOther, "step activations")
            };
            r.add(cat, part, name, b);
        }
        let named: u64 = self.buffers.iter().filter(|(n, _)| !is_weight_name(n) && !is_kv_name(n) && !is_hist_name(n)).map(|(_, &b)| up(b)).sum::<Result<u64, String>>()?;
        r.add(HbmCat::CatOther, "prompt rows", "row buffers, ids and cursor", self.acts - named);
        r.add(HbmCat::CatScratch, "prompt scratch", "lifetime-packed intermediates", self.scratch);
        r.add(HbmCat::CatOther, "kernel code", "instruction windows, run tables and route words", self.code);
        r.set_source("weights", "checkpoint");
        if kept.slots > 0 {
            r.add(HbmCat::CatKv, "kv-prefix", "rings and histories at kept prompt positions", kept.slots_bytes);
        }
        if kept.park.is_some() {
            r.add(HbmCat::CatKv, "kv-park", "prompts parked beside the held one (--prefix-park-gb)", kept.park_bytes());
        }
        let (r, total) = crate::engine::direct_owner::stock_report(r, add(self.total()?, kept.bytes())?)?;
        Ok((r, total))
    }
}

/// The most K/V chunks a prompt tile of `rows` rows may read at `max_ctx` positions: a kernel
/// addresses a tensor's elements with a signed 32-bit offset, and the scores of a global
/// application hold one element per query row and head and position.
// TODO(rusty-bends-overhaul): n = tile_chunks(..) => n * (gq * rows * nkv * chunk) <= i32::MAX
// and n <= chunks(d, max_ctx).
pub(crate) fn tile_chunks(d: &IkDims, rows: u64, max_ctx: u64) -> u64 {
    (i32::MAX as u64 / (d.gq * rows * d.nkv * d.chunk)).min(chunks(d, max_ctx))
}

/// The widest prompt tile at position `pos`: the plan's `tile`, halved until the chunks it reads
/// (`bucket` of the position after it) are within [`tile_chunks`].
pub(crate) fn tile_rows(d: &IkDims, tile: u64, max_ctx: u64, pos: u64, bucket: &dyn Fn(u64) -> u64) -> u64 {
    let mut t = tile;
    while t > 1 && bucket(pos + t) > tile_chunks(d, t, max_ctx) {
        t /= 2;
    }
    t
}

/// The tile that reads the next of `left` prompt rows with `room` positions to go: the rows it
/// takes and its width, a width of an expert pass within `widest`. The last rows are padded up to
/// the next width where the context has the room, else split.
// TODO(rusty-bends-overhaul): 1 <= rows <= width <= min(widest, room) and rows <= left, for every
// left, widest and room of at least 1.
pub(crate) fn tile_at(left: u64, widest: u64, room: u64) -> (u64, u64) {
    let fit = || pieces::WIDTHS.iter().copied().filter(|&w| w <= widest.min(room));
    let t = fit().find(|&w| w >= left).or_else(|| fit().last()).unwrap_or(1);
    (left.min(t), t)
}

/// The prompt graphs of a tile: embedding, every application kind at the widest context the tile
/// reads, the final mix and the head; then the applications of the narrower tiles that read the
/// rest of the context.
fn prompt_graphs(d: &IkDims, tile: u64, max_ctx: u64) -> Result<Vec<GraphBuilder>, String> {
    let mut g = vec![build_embed_graph(d, tile, &[]), build_final_graph(d, tile, &[]), build_head_graph(d, &[])];
    let mut t = tile;
    loop {
        let nch = tile_chunks(d, t, max_ctx);
        for kind in d.kinds() {
            g.push(try_build_app_graph(d, kind, t, max_ctx, nch.max(1), &[])?);
        }
        if t == 1 || nch >= chunks(d, max_ctx) {
            return Ok(g);
        }
        t /= 2;
    }
}

/// A named tensor of a prompt graph that no other graph reads: the application's attention
/// scores, dequantised experts and the like, recomputed by every application. Direct packs them
/// with the graph's intermediates.
// TODO(rusty-bends-overhaul): the readout ("tokens") and every tensor another graph reads stay
// persistent.
pub(crate) fn prompt_scratch(name: &str) -> bool {
    !(is_prefill_special(name) || is_weight_name(name) || is_kv_name(name) || is_hist_name(name) || name == READOUT)
}

/// A prompt graph as Direct runs it: its private tensors in scratch, its small launches merged.
pub(crate) fn prompt_lower(g: &GraphBuilder) -> Result<lower::Lowered, String> {
    let mut l = lower::lower_with(g, &prompt_scratch)?;
    super::fuse::fuse(&mut l, &prompt_scratch)?;
    Ok(l)
}

/// The step graph as Direct runs it: its small kernel launches merged ([`super::fuse`]). No other
/// graph reads what a merge drops: the prompt graphs name those tensors as their scratch.
pub(crate) fn step_lower(g: &GraphBuilder) -> Result<lower::Lowered, String> {
    let mut l = lower::lower(g)?;
    super::fuse::fuse(&mut l, &prompt_scratch)?;
    Ok(l)
}

/// The head's arg-max, which the host reads after the prompt's last tile.
pub(crate) const READOUT: &str = "tokens";

/// The plan of `d` (routed experts as loaded) at `max_ctx` positions (a positive multiple of
/// [`IK_CHUNK`]) with prompt tiles of `tile` rows.
// TODO(rusty-bends-overhaul): every persistent buffer a graph of the load names is in `buffers`
// with at least the bytes any graph's view of it has, and total() is the sum of the categories.
pub(crate) fn build(d: &IkDims, max_ctx: u64, tile: u64) -> Result<Plan, String> {
    if max_ctx == 0 || max_ctx % IK_CHUNK != 0 || tile == 0 {
        return Err(format!("context {max_ctx} must be a positive multiple of {IK_CHUNK}, tile {tile} positive"));
    }
    let nch = chunks(d, max_ctx);
    let mut p = Plan { max_ctx, tile, ..Default::default() };
    let step = try_build_step_graph(d, max_ctx, nch, 1, &[])?;
    let ls = step_lower(&step)?;
    for b in ls.buffers.iter().filter(|b| b.persistent) {
        let e = p.buffers.entry(b.name.clone()).or_insert(0);
        *e = (*e).max(b.bytes);
    }
    for (name, &bytes) in &p.buffers {
        let b = up(bytes)?;
        let cat = if is_weight_name(name) {
            &mut p.weights
        } else if is_kv_name(name) && !name.ends_with("ring") {
            &mut p.kv
        } else if is_kv_name(name) || is_hist_name(name) {
            &mut p.rings
        } else {
            &mut p.acts
        };
        *cat = add(*cat, b)?;
    }
    for g in prompt_graphs(d, tile, max_ctx)? {
        let l = prompt_lower(&g)?;
        p.scratch = p.scratch.max(bind::scratch(&l)?.1);
    }
    // A prompt tile's row buffers: the sources it keeps between applications, one stand-in per
    // state input an application leaves unused, the final rows; then the tile's ids and cursor.
    let (_, rows) = source_buffers_keep(&d.wires[..d.n_apps], d.fin_states(), &d.keep_srcs);
    let row = up(2 * d.hid * tile)?;
    let n_rows = u64::try_from(rows + PF_DUMMIES + 1).map_err(|e| e.to_string())?;
    p.acts = add(p.acts, row.checked_mul(n_rows).ok_or("row buffers overflow")?)?;
    p.acts = add(p.acts, up(4 * tile)?)?;
    p.acts = add(p.acts, up(CURSOR_BYTES)?)?;
    p.scratch = p.scratch.max(super::banks::area(d)?);
    // Every text of the table is staged, and the pass's; then what routing adds to the session.
    let windows = super::kernels::DEFS.len() as u64 + pieces::windows().map_err(|e| e.to_string())?;
    p.code = KERNEL_BYTES * windows + routes::SETUP;
    Ok(p)
}

/// The widest tile from [`MAX_TILE`] down to [`MIN_TILE`] whose plan at `max_ctx` fits `budget`
/// bytes as a session reserves it; otherwise the refusal names the bytes the smallest tile needs.
// TODO(rusty-bends-overhaul): Ok(p) => p.serving_bytes() <= budget and no wider tile fits; Err
// iff even MIN_TILE does not fit.
pub(crate) fn fit(d: &IkDims, max_ctx: u64, budget: u64) -> Result<Plan, String> {
    let mut tile = MAX_TILE;
    loop {
        let p = build(d, max_ctx, tile)?;
        let need = p.serving_bytes()?;
        if need <= budget {
            return Ok(p);
        }
        if tile <= MIN_TILE {
            return Err(crate::engine::direct_hbm::no_room(format!(
                "Inkling 2 Direct: a context of {max_ctx} needs {need} bytes of HBM ({} weights, {} K/V, {} rings, {} activations, {} scratch at {tile}-row prompt tiles), {budget} are free",
                p.weights, p.kv, p.rings, p.acts, p.scratch
            )));
        }
        tile /= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tile_is_as_wide_as_an_expert_pass() {
        for (want, left, widest, room) in [((174, 256), 174, 256, 9000), ((256, 256), 4270, 256, 9000), ((128, 128), 174, 256, 200), ((1, 1), 1, 256, 1), ((1, 1), 3, 4, 7)] {
            assert_eq!(tile_at(left, widest, room), want);
        }
        for left in 1..600 {
            for widest in [1, 4, 64, 256] {
                for room in [left, left + 1, left + 700] {
                    let (rows, t) = tile_at(left, widest, room);
                    assert!((1..=t).contains(&rows) && rows <= left && t <= widest && t <= room && pieces::WIDTHS.contains(&t));
                }
            }
        }
    }

    #[test]
    fn buffers_take_whole_lines() {
        for n in [1, 4, 32, bind::ALIGN, bind::ALIGN + 1, 3 << 20] {
            let l = up(n).unwrap();
            assert!(l >= n && l % bind::ALIGN == 0 && l - n < bind::ALIGN);
        }
        assert!(up(u64::MAX).is_err());
    }
    use crate::engine::inkling2::{packer::IkExpertFmt, tests::mini};

    fn mini_routed(rows: u64) -> IkDims {
        let fmts = (0..24).map(|l| if l % 6 == 5 { IkExpertFmt::W8 } else { IkExpertFmt::W4 }).collect();
        IkDims::from_spec(&mini(), rows).unwrap().with_routed(true, fmts).with_pieces()
    }

    /// Every multiple of 4,096 up to the Mini's 1,048,576 positions has a plan; the context's
    /// growth lands in the K/V caches, linearly, the per-position log-scale table, the step's
    /// attention buffers and the prompt graphs' scratch.
    #[test]
    fn every_context_bucket_has_a_plan_linear_in_kv() {
        let d = mini_routed(MAX_TILE);
        let one = build(&d, IK_CHUNK, MAX_TILE).unwrap();
        let mut last = one.clone();
        for nch in (2..=256u64).step_by(if cfg!(debug_assertions) { 31 } else { 1 }).chain([256]) {
            let p = build(&d, nch * IK_CHUNK, MAX_TILE).unwrap();
            // The log-scale table `tau` has one f32 per position; the other weights are fixed.
            assert_eq!(p.weights, one.weights + 4 * (p.max_ctx - one.max_ctx), "weights at {nch}");
            assert_eq!(p.rings, one.rings, "rings at {nch}");
            assert_eq!(p.kv, one.kv * nch, "K/V at {nch}");
            assert!(p.total().unwrap() > last.total().unwrap() || nch == last.max_ctx / IK_CHUNK);
            last = p;
        }
        // 1M positions: 8 global applications x 8 heads x 128 x 1M x 2 (K and V) x 2 bytes.
        assert_eq!(last.kv, 8 * 8 * 128 * (1 << 20) * 2 * 2);
        eprintln!("1M plan: {last:?}", last = Plan { buffers: Default::default(), ..last });
        // On a card with 94 GiB free the full context still reads prompts in tiles.
        let p = fit(&d, 256 * IK_CHUNK, 94 << 30).unwrap();
        eprintln!("1M fit: tile {} serving {}", p.tile, p.serving_bytes().unwrap());
        assert!(p.tile >= MIN_TILE);
    }

    /// The head's arg-max lands in the buffer the host reads, not in the graph's scratch.
    #[test]
    fn the_prompt_head_writes_the_readout() {
        let d = mini_routed(MAX_TILE);
        let l = lower::lower_with(&build_head_graph(&d, &[]), &prompt_scratch).unwrap();
        let b = l.buffers.iter().find(|b| b.name == READOUT).expect("the head names its readout");
        assert!(b.persistent);
        assert!(l.buffers.iter().any(|b| b.name == "logits" && !b.persistent));
    }

    /// FP8 experts halve the banks and add one BF16 scale a column; the K/V and rings stay as they are.
    #[test]
    fn fp8_experts_change_the_banks_alone() {
        let of = |fp8| build(&mini_routed(MAX_TILE).with_fp8_banks(fp8), 4 * IK_CHUNK, MAX_TILE).unwrap();
        let (bf, fp) = (of(false), of(true));
        let d = mini_routed(1);
        let (whole, half) = (d.pieces().unwrap(), d.with_fp8_banks(true).pieces().unwrap());
        let bytes = |e: crate::engine::direct_experts::pieces::Experts| e.banks().iter().sum::<u64>() + e.bank_scales().map_or(0, |s| s.iter().sum());
        assert_eq!(whole.banks(), half.banks().map(|b| 2 * b));
        assert_eq!(bf.weights - fp.weights, 24 * (bytes(whole) - bytes(half)));
        // (the step keeps its pass's scratch among its tensors, and that holds codes too)
        assert!((bf.kv, bf.rings) == (fp.kv, fp.rings) && fp.acts < bf.acts && fp.scratch <= bf.scratch);
        eprintln!("weights {} -> {}", bf.weights, fp.weights);
    }

    /// Every position of a context reads its prompt in tiles whose scores a kernel can address and
    /// whose application graph the plan's scratch counted; short contexts keep the full tile.
    #[test]
    fn prompt_tiles_narrow_only_where_the_scores_would_not_be_addressable() {
        for max_ctx in [IK_CHUNK, 64 * IK_CHUNK, 256 * IK_CHUNK] {
            let mut d = mini_routed(MAX_TILE);
            d.chunk = chunk_rows(&d, max_ctx);
            let bucket = |end: u64| crate::engine::inkling2::step_bucket(end.div_ceil(d.chunk), chunks(&d, max_ctx));
            let mut last = MAX_TILE;
            for pos in (0..max_ctx).step_by(1024) {
                let t = tile_rows(&d, MAX_TILE, max_ctx, pos, &bucket);
                assert!(t >= MIN_TILE && t <= last, "{t} rows at {pos}");
                assert!(d.gq * t * d.nkv * d.chunk * bucket(pos + t) <= i32::MAX as u64);
                last = t;
            }
            assert_eq!(tile_rows(&d, MAX_TILE, max_ctx, 0, &bucket), MAX_TILE);
            // The scores of the deepest tile fit, and those of one twice as tall would not.
            assert!(last == MAX_TILE || d.gq * 2 * last * d.nkv * d.chunk * chunks(&d, max_ctx) > i32::MAX as u64);
        }
    }

    #[test]
    fn the_memory_report_adds_up_to_the_serving_bytes() {
        let d = mini_routed(MAX_TILE);
        let p = build(&d, 4 * IK_CHUNK, MAX_TILE).unwrap();
        let (r, total) = p.mem_report(&Kept::default()).unwrap();
        assert_eq!(total, p.serving_bytes().unwrap());
        assert!(r.matches_plan(total));
        let t = r.totals();
        assert_eq!((t[0], t[1], t[2], t[3]), (p.weights, p.kv, p.rings, p.scratch));
        assert!(t[4] >= p.acts + p.code);
    }

    #[test]
    fn a_context_that_does_not_fit_is_refused_with_its_bytes() {
        let d = mini_routed(MAX_TILE);
        let p = build(&d, 4 * IK_CHUNK, MAX_TILE).unwrap();
        let need = p.serving_bytes().unwrap();
        assert_eq!(fit(&d, 4 * IK_CHUNK, need).unwrap().tile, MAX_TILE);
        let small = build(&d, 4 * IK_CHUNK, MIN_TILE).unwrap().serving_bytes().unwrap();
        let e = fit(&d, 4 * IK_CHUNK, small - 1).unwrap_err();
        assert!(e.contains(&small.to_string()) && e.contains(&(small - 1).to_string()), "{e}");
    }
}
