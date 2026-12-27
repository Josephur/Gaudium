//! One step that verifies the drafts of several lanes, and one pass that drafts for them: where their rows
//! lie, the kernels over all of them, and the programs. The operations are those of one lane
//! ([`StepViews`], [`DraftViews`]): products and kernels that take each row by itself run once over the
//! rows of every lane, the attention over a lane's own caches runs for each. The lanes are
//! [`super::batch`]'s.
use super::{
    abi::{space, Program, Slot, Texts},
    batch::dyn_prog,
    catalog::Slots,
    layout::{Kept, ModelLayout, Retain, DECODE_QUAD_SLOTS, PF_PAGES, PF_SWA_FUSED},
    runtime::{INPLACE_CHUNKS, build_block_embed_nodes, prepare_decode_chunk_dag, prepare_decode_end, decode_parts, prepare_decode_part, prepare_decode_plan_with, Lbf16Ctx, PackedStep, DecodePlan, StepViews, MG_GRID},
    spec::{asked, chosen, prepare_block, prepare_context, tables, Context, DraftHead, DraftViews},
    fusion::WIDTH, sample,
    Result, DG_FC_IN, DG_KP, HIDDEN, N_LAYERS, ROWS, VOCAB, VOCAB_PAD,
};
use crate::engine::{
    direct_batch_worker::request_widths,
    direct_close::all,
    direct_lane_drafts::Drafting,
    direct_lanes::{Ask, LanePace, Verified, Way},
    direct_load::check_stop,
    direct_pages::row_pipe::{RowPageKernels, BLOCK_TABLE},
    direct_prefix,
    direct_refusal::preparation_failed,
    direct_row_list,
    direct_select::SelectKernels,
    direct_steer::{SteerKernel, SteerSpans},
    direct_trace::{run_drafter, run_marked},
    insight::direct::lanes::StepPlanes,
    draft_rows::{Rows, BLOCK},
    GenParams,
};
use crate::sampler::DevSampleParams;
use std::rc::Rc;
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::Operand,
};

/// Rows of one product of a drafted step: a row's result does not depend on how many share the product
/// up to there (`direct_dense`).
pub(super) const MAX_JOINT_ROWS: u32 = 256;
/// Lanes that can draft together.
pub(super) const MAX_JOINT_LANES: u32 = MAX_JOINT_ROWS / ROWS;
/// Lanes whose chunks one program reads: as many units as the program of four chunks of one lane has.
const LANES_PER_CHUNK: usize = DECODE_QUAD_SLOTS;
/// Bytes of a lane's tokens in a step.
const TOKENS: u64 = ROWS as u64 * 4;

/// Program `p` of a drafted block's rows, over `rows` of them. A core takes as many as it must.
// TODO(rusty-bends-overhaul): the program differs from the block's in the number of rows alone, and takes
// each once in at most 24 boxes.
pub(super) fn over(p: Program, rows: u32) -> Program {
    let scaled = |n: u32| if n == ROWS { rows } else { n };
    let entries = p.sig.ops.iter().zip(p.sig.dims).map(|(&op, dims)| {
        let mut dims = dims.to_vec();
        match &mut dims[..] {
            [all] if *all == DG_KP * ROWS => *all = DG_KP * rows,
            [.., last] => *last = scaled(*last),
            [] => {}
        }
        (op, dims)
    });
    let entries: Vec<(Operand, Vec<u32>)> = entries.collect();
    let (mut grid, mut size) = (p.sig.space.grid, p.sig.space.box_size);
    // (the cast has no axis of rows: it goes over whole vectors of the coefficients)
    let flat = DG_KP * ROWS / 128;
    if grid[0] == flat {
        grid[0] = DG_KP * rows / 128;
        size[0] = grid[0].div_ceil(24);
    } else if let Some(axis) = (0..grid.len()).rev().find(|&i| grid[i] == ROWS) {
        let others: u32 = (0..grid.len()).filter(|&i| i != axis).map(|i| grid[i].div_ceil(size[i])).product();
        grid[axis] = rows;
        size[axis] = rows.div_ceil(24 / others);
    }
    dyn_prog(p.file, p.spec.text_sha384, space(grid, size), p.sig.scalars.to_vec(), entries)
}

/// The kernels of the steps of several lanes.
#[derive(Clone, Copy)]
pub(super) struct Wide {
    /// Over the rows of a drafted step.
    pub(super) slots: Slots,
    /// Over a row of each lane: the copy of a tapped row, the sum, the norm; and the way of one row into
    /// a drafter ring.
    pub(super) copy: Slot,
    step: [Slot; 3],
}

impl Wide {
    pub(super) fn load(texts: &mut Texts, dir: &std::path::Path, one: Slots, lanes: u32) -> Result<Self> {
        let mut of = |slot: Slot, rows: u32| {
            let p = texts.programs[slot];
            texts.load(over(p, rows), dir)
        };
        let rows = ROWS * lanes;
        let mut slots = one;
        for slot in [
            &mut slots.embed_rows, &mut slots.rmsnorm_rows, &mut slots.post_norm_add_rows, &mut slots.swiglu_rows, &mut slots.copy_rows,
            &mut slots.rmsnorm_plain_rows, &mut slots.row_list[1], &mut slots.dg_embed, &mut slots.dg_add, &mut slots.dg_cast,
        ] {
            *slot = of(*slot, rows)?;
        }
        for slot in slots.head_cap[1].iter_mut().chain(slots.ends.block_resnorm()) {
            *slot = of(*slot, rows)?;
        }
        if let Some(norm) = &mut slots.head_norm8 {
            norm[1] = of(norm[1], rows)?;
        }
        if let Some(f) = &mut slots.fp8 {
            for slot in [&mut f.norm_in_rows, &mut f.swiglu_rows, &mut f.dg_rmsnorm_both].into_iter().chain(f.ends.block_resnorm()) {
                *slot = of(*slot, rows)?;
            }
        }
        // (its first scalar is the number of rows)
        let p = texts.programs[one.dg_ctx_prep];
        let single = over(p, 1);
        let mut scalars = p.sig.scalars.to_vec();
        scalars[0] = 1;
        let entries = single.sig.ops.iter().copied().zip(single.sig.dims.iter().map(|d| d.to_vec())).collect();
        let single = texts.load(dyn_prog(p.file, p.spec.text_sha384, single.sig.space, scalars, entries), dir)?;
        let mut of = |slot: Slot| {
            let p = texts.programs[slot];
            texts.load(over(p, lanes), dir)
        };
        Ok(Self { slots, copy: of(one.copy_rows)?, step: [of(one.dg_add)?, of(one.rmsnorm_plain_rows)?, single] })
    }
}

/// Where the rows of a drafted step of several lanes lie.
#[derive(Clone)]
pub(super) struct JointLayout {
    /// All rows, one lane behind the other.
    pub(super) all: ModelLayout,
    /// Each lane's of them, with its own caches.
    pub(super) lanes: Vec<ModelLayout>,
    /// The one-lane layout over each lane's caches: those of a step a lane takes alone. Such steps share
    /// the rest of it, and leave their planes where the lane's part of a shared step's lies. (None where a
    /// lane has chunks that are staged: those have programs of their own.)
    pub(super) own: Vec<ModelLayout>,
    /// What the host writes before a step (every lane's tokens, position and table), and before a pass
    /// of the drafter (its tokens twice, for the embedding and for the selection, and its position).
    words: Span,
    asks: Span,
    /// The rows of a step of one row a lane that the drafter reads, one tapped layer behind the other.
    pub(super) step_taps: Span,
    /// The tables of every lane's drafts.
    pub(super) tables: Span,
    /// What the attention of the window layers of a program gives.
    outs: [Span; PF_SWA_FUSED],
}

/// The first `bytes` of line `i` of `lanes` lines behind byte `first` of `whole`.
fn lines(whole: Span, first: u64, lanes: u64, i: u64, bytes: u64) -> Result<Span> {
    debug_assert!(i < lanes && bytes <= CACHE_LINE);
    Ok(whole.subspan(first + i * CACHE_LINE, bytes)?)
}

impl JointLayout {
    /// Of `n` lanes with the one-lane layout `one`, in spans from `take`. `caches`: the K and V of a
    /// layer of a lane; `rings`: each lane's drafter ring block; `retain`: the planes its readers take.
    // TODO(rusty-bends-overhaul): the rows of two lanes are disjoint parts of the same buffers, and a
    // lane's caches are its own.
    pub(super) fn build(
        one: &ModelLayout,
        n: u32,
        mut take: impl FnMut(u64) -> Result<Span>,
        caches: impl Fn(usize, u32) -> Result<(Span, Span)>,
        rings: &[Span],
        retain: Option<Retain>,
    ) -> Result<Self> {
        if !(1..=MAX_JOINT_LANES).contains(&n) || rings.len() != n as usize || !one.draft.present {
            return Err(format!("{n} lanes cannot draft together").into());
        }
        let (mut all, mut lanes, count) = (one.clone(), vec![one.clone(); n as usize], u64::from(n));
        let mut alone = if one.kv_chunks as usize > INPLACE_CHUNKS { Vec::new() } else { lanes.clone() };
        let sizes: Vec<u64> = all.block_rows().iter().map(|s| s.bytes()).collect();
        for (at, bytes) in sizes.into_iter().enumerate() {
            if !bytes.is_multiple_of(CACHE_LINE) {
                return Err("a lane's rows of a drafted step end inside a cache line".into());
            }
            let whole = take(count * bytes)?;
            *all.block_rows()[at] = whole;
            for (i, lane) in lanes.iter_mut().enumerate() {
                *lane.block_rows()[at] = whole.subspan(i as u64 * bytes, bytes)?;
            }
        }
        let packed = (count * TOKENS).next_multiple_of(CACHE_LINE);
        let (words, asks) = (take(packed + 2 * count * CACHE_LINE)?, take(packed + 2 * count * CACHE_LINE)?);
        (all.block.tok_ids, all.draft.ids) = (words.subspan(0, count * TOKENS)?, asks.subspan(0, count * TOKENS)?);
        let (_, table) = tables(&one.draft.select_sc)?;
        let each = table.next_multiple_of(CACHE_LINE);
        let tables = take(count * each)?;
        if let Some(retain) = retain {
            // TODO(rusty-bends-overhaul): every kept query block has its own lane's exact query width.
            let bytes = [count * u64::from(ROWS * HIDDEN) * 2, all.block.q_grouped.bytes()];
            all.block.keep(Some(Kept::take(retain, bytes, &mut take)?));
        }
        for (i, lane) in lanes.iter_mut().enumerate() {
            let i = i as u64;
            lane.block.cursor = lines(words, packed, count, i, 4)?;
            lane.block.rows = lines(words, packed + count * CACHE_LINE, count, i, u64::from(BLOCK_TABLE) * 4)?;
            lane.draft.ids = lines(asks, packed, count, i, TOKENS)?;
            lane.draft.cursor = lines(asks, packed + count * CACHE_LINE, count, i, 4)?;
            let (from, own) = (one.draft.select_sc.cand.address(), tables.subspan(i * each, each)?);
            for s in [&mut lane.draft.select_sc.cand, &mut lane.draft.select_sc.scores] {
                *s = own.subspan(s.address() - from, s.bytes())?;
            }
            let (block, ring) = (one.rings[1], rings[i as usize]);
            for lane in std::iter::once(lane).chain(alone.get_mut(i as usize)) {
                lane.block.keep(all.block.kept.map(|k| k.part(i, count)).transpose()?);
                for (l, s) in lane.layers.iter_mut().enumerate() {
                    (s.k_cache, s.v_cache) = caches(l, i as u32)?;
                }
                for s in lane.draft.layers.iter_mut().flat_map(|l| [&mut l.k_cache, &mut l.v_cache]) {
                    *s = ring.subspan(s.address() - block.address(), s.bytes())?;
                }
            }
        }
        let step_taps = take(count * u64::from(DG_FC_IN) * 2)?;
        let out = all.fp8.as_ref().map_or(all.block.ao_flat, |f| f.block.ao).bytes();
        let mut outs = [step_taps; PF_SWA_FUSED];
        for s in &mut outs {
            *s = take(out)?;
        }
        Ok(Self { all, lanes, own: alone, words, asks, step_taps, tables, outs })
    }

    /// The places in the card's SRAM, once `one` has its own ([`super::runtime::place_sram`]) in `sram`:
    /// the slots of the attention, which lanes take in turn; the partial sums of the window layers of
    /// every lane; and those of the chunks of the lanes that share a program, which no other runs beside.
    // TODO(rusty-bends-overhaul): spans of one program are disjoint and inside the pool.
    pub(super) fn place(&mut self, one: &ModelLayout, sram: Span) -> Result<()> {
        let pages = &one.pages;
        let slots = pages.decode_scores.into_iter().chain(pages.decode_probs);
        let mut at = slots.map(|s| s.address() + s.bytes() - sram.address()).max().unwrap_or(0);
        let mut take = |bytes: u64| -> Result<Span> {
            at += bytes;
            Ok(sram.subspan(at - bytes, bytes)?)
        };
        for l in std::iter::once(&mut self.all).chain(&mut self.lanes) {
            (l.pages.decode_scores, l.pages.decode_probs) = (pages.decode_scores, pages.decode_probs);
        }
        // TODO(rusty-bends-overhaul): bind the relocated banks, never the HBM placeholders
        // cloned before SRAM placement. A wide step and a prompt never run together.
        self.all.lbf16 = one.lbf16;
        for own in &mut self.own {
            own.pages = *pages;
            own.lbf16 = one.lbf16;
        }
        for (i, l) in self.lanes.iter_mut().enumerate() {
            let turn = i % LANES_PER_CHUNK;
            (l.pages.decode_ao_part[0], l.pages.decode_stats[0]) = (pages.decode_ao_part[turn], pages.decode_stats[turn]);
            if one.lbf16.is_some() {
                // Packed programs drain after each window layer. Only slot zero is live.
                // TODO(rusty-bends-overhaul): disjoint lane slices of the idle 512-row prompt
                // sums leave both SRAM decompression banks and the score slots untouched.
                let slice = |whole: Span, one: Span| whole.subspan(i as u64 * one.bytes(), one.bytes());
                l.pages.decode_swa_part[0] = slice(pages.pf_swa_part[0], pages.decode_swa_part[0])?;
                l.pages.decode_swa_stats[0] = slice(pages.pf_swa_stats[0], pages.decode_swa_stats[0])?;
                continue;
            }
            for s in l.pages.decode_swa_part.iter_mut().chain(&mut l.pages.decode_swa_stats) {
                *s = take(s.bytes())?;
            }
        }
        Ok(())
    }

    /// What the host writes before a step of the lanes at `at`, whose rows are `blocks`.
    // TODO(rusty-bends-overhaul): each word lies where its span is: `words` is exactly the buffer.
    pub(super) fn step_words(&self, at: &[u32], blocks: &[Rows]) -> (Span, Vec<u8>) {
        let mut out: Vec<u8> = blocks.iter().flat_map(|b| b.tokens).flat_map(|t| (t as i32).to_le_bytes()).collect();
        out.resize(out.len().next_multiple_of(CACHE_LINE as usize), 0);
        at.iter().for_each(|&w| crate::engine::direct_lane_drafts::line(&mut out, w));
        blocks.iter().for_each(|b| out.extend(b.table()));
        (self.words, out)
    }

    /// What it writes before the drafts behind the tokens `last` at `at`.
    pub(super) fn draft_words(&self, at: &[u32], last: &[u32]) -> (Span, Vec<u8>) {
        let mut out: Vec<u8> = last.iter().flat_map(|&t| asked(t)).collect();
        out.resize(out.len().next_multiple_of(CACHE_LINE as usize), 0);
        for &t in last {
            out.extend(asked(t));
            out.resize(out.len().next_multiple_of(CACHE_LINE as usize), 0);
        }
        at.iter().for_each(|&w| crate::engine::direct_lane_drafts::line(&mut out, w));
        (self.asks, out)
    }

    /// Lane `lane`'s tables among the bytes of [`Self::tables`].
    pub(super) fn tables_of<'a>(&self, raw: &'a [u8], lane: usize) -> Result<&'a [u8]> {
        let each = raw.len() / self.lanes.len();
        raw.get(lane * each..(lane + 1) * each).ok_or_else(|| "short drafter tables".into())
    }

    #[cfg(test)]
    pub(super) fn outs(&self) -> [Span; PF_SWA_FUSED] {
        self.outs
    }

    /// Whether a step has room for the rows of lanes at `at`.
    // TODO(rusty-bends-overhaul): every row of a drafted step, also of a lane that waits, is inside the
    // lane's caches.
    pub(super) fn fits(&self, mut at: impl Iterator<Item = u32>) -> bool {
        at.all(|pos| pos.checked_add(ROWS).is_some_and(|end| end <= self.all.max_kv_tokens()))
    }
}

/// What the programs are prepared with.
pub(super) struct Making<'a, 'k> {
    pub(super) packed: Option<&'a Lbf16Ctx<'k>>,
    pub(super) bound: &'a super::abi::Bound<'k>,
    pub(super) rows: &'a RowPageKernels<'k>,
    pub(super) select: &'a SelectKernels<'k>,
    pub(super) texts: &'a Texts,
    pub(super) one: Slots,
    pub(super) wide: Wide,
    pub(super) steer: Option<(&'a SteerKernel<'k>, usize, &'a SteerSpans)>,
}

/// The programs of the drafted steps of several lanes.
pub(super) struct JointPlan {
    embed: PreparedDag,
    groups: Vec<Vec<PreparedDag>>,
    /// Of the full-attention layer of each group: by chunk, and for the first one by pages, of the lanes
    /// that share a program.
    first: Vec<[Vec<PreparedDag>; PF_PAGES]>,
    chunks: Vec<Vec<Vec<PreparedDag>>>,
    end: PreparedDag,
    /// The rows of a drafted step, and those of a step of one row a lane, for the drafter.
    context: PreparedDag,
    pub(super) step_context: PreparedDag,
    /// The drafter's pass.
    draft: Vec<PreparedDag>,
    /// The steps each lane takes alone (none: it takes those of all lanes).
    own: Vec<OwnPlan>,
}

impl JointPlan {
    /// `lines`: the position of each lane in a step of one row.
    pub(super) fn prepare(session: &mut DagSession, m: &Making<'_, '_>, l: &JointLayout, lines: &[Span], head: DraftHead) -> Result<Self> {
        let (slots, bound, rk, texts) = ([m.one, m.wide.slots], m.bound, m.rows, m.texts);
        let views = StepViews::joint(slots, &l.all, &l.lanes, l.outs);
        let reuse = views.reuse();
        let banks = l.all.decode_banks(m.packed.is_some())?;
        let packed = m.packed.zip(banks.as_ref()).map(|(ctx, (banks, outs))| PackedStep::new(ctx, banks, *outs));
        let embed = session.prepare(|b| build_block_embed_nodes(b, bound, rk, m.wide.slots, texts, &l.all, &l.lanes))?;
        let (mut groups, mut first, mut chunks) = (Vec::new(), Vec::new(), Vec::new());
        for g in 0..N_LAYERS / 4 {
            check_stop()?;
            groups.push(direct_prefix::each(session, decode_parts(g, packed.is_some()), |session, part| {
                prepare_decode_part(session, bound, rk, &views, texts, m.steer, &reuse, part, packed)
            }, |session, dag| Ok(session.release(dag)?))?);
            let layer = 4 * g + PF_SWA_FUSED;
            let mut of = |chunk: usize, pages: usize| -> Result<Vec<PreparedDag>> {
                l.lanes.chunks(LANES_PER_CHUNK).map(|some| {
                    prepare_decode_chunk_dag(session, rk, &StepViews::joint(slots, &l.all, some, l.outs), Some((layer, chunk)), pages, chunk == 0)
                }).collect()
            };
            let pages = (1..=PF_PAGES).map(|pages| of(0, pages)).collect::<Result<Vec<_>>>()?;
            first.push(pages.try_into().map_err(|_| "a chunk of other pages")?);
            chunks.push((1..l.all.kv_chunks as usize).map(|c| of(c, PF_PAGES)).collect::<Result<_>>()?);
        }
        let end = prepare_decode_end(session, bound, m.wide.slots, &views, texts, m.steer, &reuse, packed)?;
        let own = |cursor: fn(&ModelLayout) -> Span| l.lanes.iter().map(|x| (cursor(x), x)).collect();
        let context = prepare_context(session, bound, texts, &l.all, &Context {
            what: "drafted lanes context",
            each: ROWS,
            taps: l.all.block.taps_cat,
            lanes: own(|x| x.block.cursor),
            kernels: [m.wide.slots.dg_add, m.wide.slots.rmsnorm_plain_rows, m.one.dg_ctx_prep],
        })?;
        let step_context = prepare_context(session, bound, texts, &l.all, &Context {
            what: "lanes step context",
            each: 1,
            taps: l.step_taps,
            lanes: lines.iter().copied().zip(&l.lanes).collect(),
            kernels: m.wide.step,
        })?;
        let draft = prepare_block(session, bound, m.select, texts, &DraftViews::joint(slots, &l.all, &l.lanes), head)?;
        Ok(Self { embed, groups, first, chunks, end, context, step_context, draft, own: Vec::new() })
    }

    /// The programs of a step whose farthest lane that writes ends at row `end`, with the drafter's
    /// context of its rows if a lane `drafts`.
    // TODO(rusty-bends-overhaul): the chunks hold every key of every lane that writes, up to `end`.
    pub(super) fn step(&self, end: u32, drafts: bool) -> Vec<&PreparedDag> {
        let mut seq = vec![&self.embed];
        for (g, group) in self.groups.iter().enumerate() {
            seq.extend(group);
            seq.extend(&self.first[g][MG_GRID.group_pages(end, 0).max(1) - 1]);
            let more = self.chunks[g].iter().enumerate().take_while(|&(i, _)| MG_GRID.group_pages(end, i + 1) > 0);
            seq.extend(more.flat_map(|(_, programs)| programs));
        }
        seq.push(&self.end);
        seq.extend(drafts.then_some(&self.context));
        seq
    }

    /// Every program, to be released.
    fn all(self) -> impl Iterator<Item = PreparedDag> {
        let Self { embed, groups, first, chunks, end, context, step_context, draft, own } = self;
        let (first, chunks) = (first.into_iter().flatten().flatten(), chunks.into_iter().flatten().flatten());
        let shared = [embed, end, context, step_context].into_iter().chain(draft).chain(groups.into_iter().flatten()).chain(first).chain(chunks);
        own.into_iter().flat_map(OwnPlan::programs).chain(shared)
    }
}

/// The programs of a drafted step that a lane takes alone: those of a load of one lane.
struct OwnPlan {
    step: DecodePlan,
    context: PreparedDag,
    draft: PreparedDag,
}

/// What `make` prepares for each of `lanes` lanes, all or none: `None` and why where the command pages, of
/// which `free` tells how many are left, do not hold them all. `guess`: what one lane may take, which only
/// spares a try that cannot end well.
// TODO(rusty-bends-overhaul): a want of command pages never fails the load, and whatever else does, or a
// program that could not be given back, is never taken for one.
fn of_each_lane<S, T>(
    space: &mut S,
    lanes: usize,
    guess: usize,
    free: impl Fn(&S) -> usize,
    mut make: impl FnMut(&mut S, usize) -> Result<T>,
    give_back: impl Fn(&mut S, T) -> Result<()>,
) -> Result<(Vec<T>, Option<String>)> {
    let (before, mut each, mut out) = (free(space), guess, Vec::with_capacity(lanes));
    for i in 0..lanes {
        let left = free(space);
        // (behind the first lane, what those before it took)
        let (why, lacks) = if own_steps_fit(left, each, if i == 0 { 1 } else { lanes - i }) {
            match make(space, i).map_err(|e| format!("({left} pages available): {e}")) {
                Ok(made) => {
                    out.push(made);
                    each = before.saturating_sub(free(space)).div_ceil(i + 1);
                    continue;
                }
                Err(why) => (format!("lane {i} {why}"), direct_prefix::short_of_pages(&why)),
            }
        } else {
            (format!("{each} command pages each for its own, {left} free"), true)
        };
        let given = all(out.into_iter().map(|made| give_back(space, made)));
        return if lacks && given.is_ok() { Ok((Vec::new(), Some(why))) } else { Err(preparation_failed(why, given)) };
    }
    Ok((out, None))
}

/// Whether the own steps of `lanes` more lanes, of `each` command pages, fit in `free`.
fn own_steps_fit(free: usize, each: usize, lanes: usize) -> bool {
    each.checked_mul(lanes).is_some_and(|pages| pages <= free)
}

impl OwnPlan {
    /// A program that fails gives back all that was prepared before it.
    fn prepare(session: &mut DagSession, m: &Making<'_, '_>, own: &ModelLayout, head: DraftHead) -> Result<Self> {
        let (slots, bound, texts) = (m.one, m.bound, m.texts);
        let step = prepare_decode_plan_with(session, bound, m.rows, slots, texts, own, None, true, m.packed)?;
        let made = direct_prefix::each(session, [true, false], |session, context| {
            if !context {
                return prepare_block(session, bound, m.select, texts, &DraftViews::one(slots, own), head)?.pop().ok_or("no program that drafts".into());
            }
            prepare_context(session, bound, texts, own, &Context {
                what: "a lane's own context",
                each: ROWS,
                taps: own.block.taps_cat,
                lanes: vec![(own.block.cursor, own)],
                kernels: [slots.dg_add, slots.rmsnorm_plain_rows, slots.dg_ctx_prep],
            })
        }, |session, dag| Ok(session.release(dag)?));
        match made.and_then(|made| <[_; 2]>::try_from(made).map_err(|_| "a lane's own steps lack a program".into())) {
            Ok([context, draft]) => Ok(Self { step, context, draft }),
            Err(e) => Err(preparation_failed(e, direct_prefix::release(session, step.all()))),
        }
    }

    /// Those of every lane, or none: a steered step takes a dose for each lane, and without them few busy
    /// lanes take the step of all, whose programs took `shared` command pages. They are loaded behind
    /// everything else of the load, in what that left.
    // TODO(rusty-bends-overhaul): nothing of a load is prepared behind them, so they take no page that
    // an encoder or a reader needs; and a want of command pages never fails the load.
    fn all(session: &mut DagSession, m: &Making<'_, '_>, l: &JointLayout, head: DraftHead, shared: usize) -> Result<Vec<Self>> {
        if m.steer.is_some() {
            return Ok(Vec::new());
        }
        let (made, lacks) = of_each_lane(session, l.own.len(), shared, DagSession::free_command_pages, |session, i| {
            check_stop()?;
            Self::prepare(session, m, &l.own[i], head)
        }, |session, own| direct_prefix::release(session, own.programs()))?;
        if let Some(why) = lacks {
            eprintln!("[mg-batch] few busy lanes draft in the steps of all lanes: {why}");
        }
        Ok(made)
    }

    /// Every program, to be released.
    fn programs(self) -> impl Iterator<Item = PreparedDag> {
        self.step.all().chain([self.context, self.draft])
    }
}

/// The copy of the rows `from` of tapped layer `tap` to where the drafter reads those of a step of one
/// row a lane.
pub(super) fn tap_views(step_taps: Span, tap: usize, from: Span) -> Result<[Span; 2]> {
    Ok([from, step_taps.subspan(tap as u64 * from.bytes(), from.bytes())?])
}

/// The card's memory, for the words and the readbacks of a step.
pub(super) struct Card<'a> {
    pub(super) session: &'a mut DagSession,
    pub(super) hbm: ResidentBuffer,
    /// Where the layout begins.
    pub(super) base: u64,
}

impl Card<'_> {
    fn put(&mut self, (to, bytes): (Span, Vec<u8>)) -> Result<()> {
        if bytes.len() as u64 > to.bytes() {
            return Err("more words than a step takes".into());
        }
        Ok(self.session.upload_range(self.hbm, to.address() - self.base, &bytes)?)
    }

    pub(super) fn get(&mut self, from: Span) -> Result<Vec<u8>> {
        self.read(from, from.bytes())
    }

    /// `bytes` from the first of `from` on, also behind it.
    fn read(&mut self, from: Span, bytes: u64) -> Result<Vec<u8>> {
        self.session.audit_sobs()?;
        Ok(self.session.download_range(self.hbm, from.address() - self.base, bytes)?)
    }
}

/// The rows of the last step, for the picks: `each` a lane, one lane behind the other from lane `first` on.
struct Read {
    first: usize,
    each: usize,
    /// The list of the best scores of every row, and where the rows lie.
    lists: Rc<Vec<u8>>,
    logits: Span,
}

/// The rows a lane had in its last drafted step: where they began, and their lists, from row `list` on.
struct Had {
    rows: Rows,
    from: u32,
    lists: Rc<Vec<u8>>,
    list: usize,
}

/// How lanes that draft do it.
pub(super) struct Drafts {
    plan: JointPlan,
    /// The way of a prompt tile's rows into the drafter's rings of the staging.
    prompt: PreparedDag,
    lanes: Vec<Drafting>,
    pace: LanePace,
    /// How the lanes take their next drafted step.
    way: Way,
    read: Option<Read>,
    /// What each lane had in its last step, if that was a drafted one.
    rows: Vec<Option<Had>>,
    /// The rows of the last step whose scores are not finite.
    unread: Vec<(usize, usize)>,
}

impl Drafts {
    pub(super) fn new(plan: JointPlan, prompt: PreparedDag, lanes: usize) -> Self {
        let drafting = (0..lanes).map(|_| Drafting::default()).collect();
        Self { plan, prompt, lanes: drafting, pace: LanePace::new(lanes), way: Way::Round, read: None, rows: (0..lanes).map(|_| None).collect(), unread: Vec::new() }
    }

    /// Loads the steps the lanes take alone, behind everything else of the load (see [`OwnPlan::all`]).
    pub(super) fn open_own(&mut self, session: &mut DagSession, m: &Making<'_, '_>, l: &JointLayout, head: DraftHead, shared: usize) -> Result<()> {
        self.plan.own = OwnPlan::all(session, m, l, head, shared)?;
        Ok(())
    }

    /// Lane `lane` takes a request that drafts with `widths`.
    pub(super) fn begins(&mut self, lane: usize, widths: &[u64]) {
        (self.lanes[lane], self.rows[lane]) = (Drafting::of(widths), None);
        self.pace.begins(lane, widths);
    }

    /// Lane `lane` has no request.
    pub(super) fn retired(&mut self, lane: usize) {
        (self.lanes[lane], self.rows[lane]) = (Drafting::default(), None);
    }

    /// A tile of the staging's prompt was read.
    pub(super) fn tile(&self, session: &mut DagSession) -> Result<()> {
        Ok(run_drafter(session, &[&self.prompt], "drafter prompt context")?)
    }

    /// The lanes took a step of one row each, which took `ms`: its rows go to the drafter's rings.
    pub(super) fn stepped(&mut self, session: &mut DagSession, ms: f64) -> Result<()> {
        (self.read, self.unread) = (None, Vec::new());
        self.rows.fill_with(|| None);
        if self.lanes.iter().any(Drafting::drafts) {
            run_drafter(session, &[&self.plan.step_context], "drafter context of the lanes")?;
        }
        self.pace.shared(ms);
        Ok(())
    }

    /// Whether the lanes `at` (each with its position) take a drafted step next: one of all lanes, or
    /// each its own, which is the faster one while few decode: the step of all has rows for whoever waits.
    pub(super) fn round(&mut self, l: &JointLayout, at: &[(usize, usize)]) -> bool {
        let can = at.iter().any(|x| self.lanes[x.0].drafts()) && l.fits(at.iter().map(|x| x.1 as u32));
        let own = can && !self.plan.own.is_empty();
        self.way = self.pace.way(at.iter().map(|x| x.0), own, can);
        self.way != Way::Step
    }

    /// Whether such a step has room for the rows it writes: `at` is every lane's position.
    pub(super) fn fits(&self, l: &JointLayout, asks: &[Ask<'_>], at: &[u32]) -> bool {
        match self.way {
            Way::Own => l.fits(asks.iter().map(|a| at[a.lane])),
            _ => l.fits(at.iter().copied()),
        }
    }

    /// Whether the last step was a drafted one.
    fn drafted(&self) -> bool {
        self.read.as_ref().is_some_and(|r| r.each == BLOCK)
    }

    /// Where the last step left its rows.
    pub(super) fn planes(&self) -> StepPlanes {
        match self.way {
            _ if !self.drafted() => StepPlanes::Shared(1),
            Way::Own => StepPlanes::Own { width: ROWS, odd: false },
            _ => StepPlanes::Shared(ROWS),
        }
    }

    /// One step that verifies the drafts of the lanes `asks`: every lane writes its rows from `at` of it on,
    /// or the first of `asks` takes a step of its own.
    // TODO(rusty-bends-overhaul): a lane's own step reads and writes that lane's caches alone, and its
    // rows are the same as in a shared one.
    pub(super) fn verify(&mut self, card: &mut Card<'_>, l: &JointLayout, asks: &[Ask<'_>], at: &[u32]) -> Result<Vec<Verified>> {
        let (from, n) = (std::time::Instant::now(), self.lanes.len());
        let mut last = vec![0; n];
        for ask in asks {
            last[ask.lane] = u32::try_from(ask.last)?;
        }
        if at.len() != n || !self.fits(l, asks, at) || last.iter().any(|&t| t as usize >= VOCAB) {
            return Err("drafted rows outside the lanes or the vocabulary".into());
        }
        let (asks, own) = match (self.way, asks) {
            (Way::Own, [ask, ..]) => (&asks[..1], Some((ask.lane, &l.own[ask.lane], self.plan.own.get(ask.lane).ok_or("a lane without steps of its own")?))),
            _ => (asks, None),
        };
        // (the row of a lane that drafts nothing is the first of rows nobody reads)
        let mut rows: Vec<Rows> = last.iter().map(|&t| Rows::chain([t; BLOCK])).collect();
        let mut ks = vec![0; n];
        if asks.iter().any(|a| self.lanes[a.lane].shared(a.left).is_some()) {
            let raw = if let Some((lane, x, plan)) = own {
                card.put((x.draft.ids, asked(last[lane]).to_vec()))?;
                card.put((x.draft.cursor, at[lane].to_le_bytes().to_vec()))?;
                run_drafter(card.session, &[&plan.draft], "drafts of a lane")?;
                let sc = &x.draft.select_sc;
                card.read(sc.cand, tables(sc)?.1)?
            } else {
                card.put(l.draft_words(at, &last))?;
                run_drafter(card.session, &self.plan.draft.iter().collect::<Vec<_>>(), "drafts of the lanes")?;
                card.get(l.tables)?
            };
            for ask in asks.iter().filter(|a| self.lanes[a.lane].shared(a.left).is_some()) {
                let sampled = sample::device(ask.params);
                // (rows beside the chain only guess: what a request's own picker says of them comes with the next step)
                let side = ask.params.force_tokens.is_none() && direct_row_list::serves(sampled.as_ref());
                let sure = if side { self.sure(ask.lane, (last[ask.lane], at[ask.lane]), sampled.as_ref())? } else { Vec::new() };
                let sc = &l.lanes[ask.lane].draft.select_sc;
                let guesses = sampled.as_ref().filter(|p| sample::guesses(p));
                let raw = if own.is_some() { &raw } else { l.tables_of(&raw, ask.lane)? };
                let of = chosen(raw, sc, (last[ask.lane], at[ask.lane]), &sure, side, guesses)?;
                // TODO(rusty-bends-overhaul): a lane drafts no token behind the last one of its reply.
                ks[ask.lane] = of.chain.min(ask.left - 1);
                rows[ask.lane] = of;
            }
        }
        let end = asks.iter().map(|a| at[a.lane] + ROWS).max().ok_or("a step without a lane")?;
        let (first, block) = if let Some((lane, x, plan)) = own {
            let b = &x.block;
            card.put((b.tok_ids, rows[lane].tokens.iter().flat_map(|&t| (t as i32).to_le_bytes()).collect()))?;
            card.put((b.cursor, at[lane].to_le_bytes().to_vec()))?;
            card.put((b.rows, rows[lane].table().to_vec()))?;
            let mut seq = Vec::new();
            plan.step.append(end, true, true, &[], &mut seq);
            seq.push(&plan.context);
            run_marked(card.session, &seq, true, "drafted step of a lane")?;
            (lane, b)
        } else {
            card.put(l.step_words(at, &rows))?;
            run_marked(card.session, &self.plan.step(end, true), true, "drafted step of the lanes")?;
            (0, &l.all.block)
        };
        let lists = Rc::new(card.get(block.lists)?);
        let ms = from.elapsed().as_secs_f64() * 1e3;
        if own.is_none() {
            self.pace.round(ms);
        }
        for ask in asks {
            self.lanes[ask.lane].stepped(ks[ask.lane] as u32, ms);
        }
        let read = Read { first, each: BLOCK, lists: lists.clone(), logits: block.logits_out };
        let all = own.is_none();
        let out = self.told(card, read, asks, |lane| rows[lane].tokens[..=ks[lane]].to_vec())?;
        if all {
            self.rows.fill_with(|| None);
        }
        for &Ask { lane, .. } in asks {
            self.rows[lane] = Some(Had { rows: rows[lane], from: at[lane], lists: lists.clone(), list: (lane - first) * BLOCK });
        }
        Ok(out)
    }

    /// The tokens behind `token` at `at` of lane `lane` that rows beside the chain of its last step tell.
    // TODO(rusty-bends-overhaul): they are drafts like any other, which the next step verifies.
    fn sure(&self, lane: usize, (token, at): (u32, u32), sampled: Option<&DevSampleParams>) -> Result<Vec<u32>> {
        let Some(had) = &self.rows[lane] else { return Ok(Vec::new()) };
        beside(&had.rows, had.from, (token, at), |row, pos| {
            Ok(direct_row_list::pick(direct_row_list::of_row(&had.lists, had.list + row)?, VOCAB, sampled, pos)?)
        })
    }

    /// The same for lanes that took a step of one row each: `lists` and `logits` are those rows'.
    pub(super) fn alone(&mut self, card: &mut Card<'_>, asks: &[Ask<'_>], lists: Vec<u8>, logits: Span) -> Result<Vec<Verified>> {
        self.way = Way::Round;
        for ask in asks {
            self.lanes[ask.lane].stepped(0, 0.0);
        }
        let last = |lane: usize| asks.iter().filter(|a| a.lane == lane).map(|a| a.last as u32).collect();
        self.told(card, Read { first: 0, each: 1, lists: Rc::new(lists), logits }, asks, last)
    }

    /// What each of `asks` read (`input`) and the card's greedy tokens behind its rows, as far as the reply
    /// goes: a row behind a token that is not the largest one has none that matters.
    // TODO(rusty-bends-overhaul): a greedy token is the first one of the row's largest score, by its list
    // or by the row, and a row with a score that is no finite number is told apart.
    fn told(&mut self, card: &mut Card<'_>, read: Read, asks: &[Ask<'_>], input: impl Fn(usize) -> Vec<u32>) -> Result<Vec<Verified>> {
        self.unread.clear();
        let mut out = Vec::with_capacity(asks.len());
        for ask in asks {
            let input = input(ask.lane);
            let mut greedy = vec![0; input.len()];
            // (draws come from the lists by themselves, and forced tokens go on behind any row)
            let (own, forced) = (ask.params.temperature <= 0.0, ask.params.force_tokens.is_some());
            for row in (0..input.len()).take_while(|_| own) {
                let list = direct_row_list::of_row(&read.lists, read.at(ask.lane, row)?)?;
                let token = match direct_row_list::pick(list, VOCAB, None, 0)? {
                    Some(token) => token,
                    None => {
                        let raw = card.get(read.row(ask.lane, row)?)?;
                        let words: Vec<u16> = raw.as_chunks::<2>().0[..VOCAB].iter().map(|&w| u16::from_le_bytes(w)).collect();
                        if !crate::logit_row::finite(&words) {
                            self.unread.push((ask.lane, row));
                            break;
                        }
                        crate::logit_row::largest(&words)
                    }
                };
                greedy[row] = token as i32;
                if !forced && input.get(row + 1).is_some_and(|&t| t != token) {
                    break;
                }
            }
            out.push(Verified { input: input.into_iter().map(|t| t as i32).collect(), greedy });
        }
        self.read = Some(read);
        Ok(out)
    }

    /// The scores behind row `row` of lane `lane` in the last verified step.
    pub(super) fn row(&self, lane: usize, row: usize) -> Result<Span> {
        self.read.as_ref().ok_or("no step was verified")?.row(lane, row)
    }

    /// The list of that row's best scores.
    pub(super) fn list(&self, lane: usize, row: usize) -> Result<Vec<u8>> {
        let read = self.read.as_ref().ok_or("no step was verified")?;
        Ok(direct_row_list::of_row(&read.lists, read.at(lane, row)?)?.to_vec())
    }

    pub(super) fn unread(&self, lane: usize, row: usize) -> bool {
        self.unread.contains(&(lane, row))
    }

    /// Lane `lane` keeps the first `picked` rows of the last step. (One that had no room for drafts says
    /// nothing about them.)
    pub(super) fn done(&mut self, lane: usize, picked: usize) -> Result<()> {
        if !self.drafted() {
            return Ok(());
        }
        self.lanes[lane].done(lane, picked, self.way != Way::Own, &mut self.pace)?;
        Ok(())
    }

    /// Every program, to be released.
    pub(super) fn all(self) -> impl Iterator<Item = PreparedDag> {
        self.plan.all().chain([self.prompt])
    }
}

/// The tokens behind `token` at `at`, as rows of a step that began at `from` tell them beside its chain:
/// `pick` gives the token behind a row at a position, or None where it cannot tell.
fn beside(rows: &Rows, from: u32, (mut token, at): (u32, u32), pick: impl Fn(usize, u32) -> Result<Option<u32>>) -> Result<Vec<u32>> {
    // (the token was picked behind the last row of the chain that the lane kept)
    let kept = at.checked_sub(from + 1).map(|row| row as usize).filter(|&row| row <= rows.chain);
    let (Some(mut row), mut out) = (kept, Vec::new()) else { return Ok(Vec::new()) };
    while let Some(r) = rows.beside(row, token) {
        let Some(next) = pick(r, from + u32::from(rows.depth[r]))? else { break };
        (row, token) = (r, next);
        out.push(next);
    }
    Ok(out)
}

impl Read {
    /// Which row of the step row `row` of lane `lane` is.
    // TODO(rusty-bends-overhaul): never one of another lane.
    fn at(&self, lane: usize, row: usize) -> Result<usize> {
        let lane = lane.checked_sub(self.first).filter(|_| row < self.each).ok_or("rows of a lane that took no step")?;
        Ok(lane * self.each + row)
    }

    fn row(&self, lane: usize, row: usize) -> Result<Span> {
        let bytes = u64::from(VOCAB_PAD) * 2;
        Ok(self.logits.subspan(self.at(lane, row)? as u64 * bytes, bytes)?)
    }
}

/// The draft widths of a request of the lanes.
pub(super) fn widths(params: &GenParams) -> std::result::Result<Vec<u64>, String> {
    request_widths(&[WIDTH], params)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::catalog::Fp8Slots;

    /// The own steps of the lanes left take no more command pages than are free.
    #[test]
    fn own_steps_need_pages_for_every_lane_left() {
        assert!(own_steps_fit(8775, 585, 15) && !own_steps_fit(8774, 585, 15));
        assert!(own_steps_fit(0, 585, 0) && !own_steps_fit(usize::MAX, usize::MAX, 2));
    }

    /// The lanes have a step each or none has. A want of command pages leaves the load as it was before the
    /// first; another failure, or a program that is not given back, ends it with every cause.
    #[test]
    fn cleanup_errors_of_a_lanes_own_steps_end_the_load() {
        use g2cf_exec::packets::PacketError::CommandSpace;
        struct Pages { free: usize, back: Vec<usize> }
        let of = |free, fails: Option<(usize, &'static str)>, lost: &'static [usize]| {
            let mut space = Pages { free, back: vec![] };
            let made = of_each_lane(&mut space, 4, 10, |s| s.free, |s, i| match fails {
                Some((lane, why)) if lane == i => Err(if why.is_empty() { CommandSpace.into() } else { why.into() }),
                _ => {
                    s.free -= 10;
                    Ok(i)
                }
            }, |s, i| {
                s.back.push(i);
                if lost.contains(&i) { return Err(format!("own step {i} is lost").into()) }
                s.free += 10;
                Ok(())
            });
            (made.map_err(|e| e.to_string()), space.free, space.back)
        };
        assert_eq!(of(40, None, &[]), (Ok((vec![0, 1, 2, 3], None)), 0, vec![]));
        let (made, free, back) = of(39, None, &[]);
        assert!(matches!(made, Ok((none, Some(_))) if none.is_empty()));
        assert_eq!((free, back), (39, vec![0]));
        let (made, free, back) = of(99, Some((2, "")), &[]);
        assert!(matches!(made, Ok((none, Some(why))) if none.is_empty() && why.contains(&CommandSpace.to_string())));
        assert_eq!((free, back), (99, vec![0, 1]));
        // (every one is still given back behind one that is lost)
        let (made, _, back) = of(99, Some((3, "")), &[0, 2]);
        let why = made.unwrap_err();
        assert_eq!(back, [0, 1, 2]);
        assert!([&CommandSpace.to_string(), "own step 0 is lost", "own step 2 is lost"].iter().all(|t| why.contains(*t)) && !direct_prefix::short_of_pages(&why), "{why}");
        let (made, free, back) = of(99, Some((1, "the card is lost")), &[]);
        assert_eq!((made, free, back), (Err("lane 1 (89 pages available): the card is lost".into()), 99, vec![0]));
        let (made, ..) = of(39, None, &[0]);
        assert!(made.unwrap_err().contains("own step 0 is lost"));
    }

    /// A lane's own step holds that lane's rows alone.
    #[test]
    fn the_rows_of_a_lanes_own_step_are_found_from_its_first() {
        let row = u64::from(VOCAB_PAD) * 2;
        let logits = g2cf_exec::arena::Arena::hbm(0x1001_6000_8000_0000, 1 << 30).unwrap().persistent(32 * row, CACHE_LINE).unwrap();
        let own = Read { first: 3, each: BLOCK, lists: Rc::default(), logits: logits.subspan(0, 16 * row).unwrap() };
        assert_eq!((own.at(3, 0).unwrap(), own.at(3, 15).unwrap(), own.row(3, 2).unwrap().address()), (0, 15, logits.address() + 2 * row));
        assert!(own.at(2, 0).is_err() && own.at(3, 16).is_err() && own.row(4, 0).is_err());
        let all = Read { first: 0, logits, ..own };
        assert_eq!(all.row(1, 3).unwrap().address(), logits.address() + 19 * row);
    }

    /// A token beside the chain that the target chose tells what follows it, at its own place and nowhere else.
    #[test]
    fn rows_beside_the_chain_tell_what_follows_the_last_token() {
        let mut rows = Rows::chain([0; BLOCK]);
        rows.tokens[..6].copy_from_slice(&[7, 11, 12, 21, 31, 41]);
        rows.chain = 2;
        // 21 beside 11, 31 behind it, and 41 beside 12
        (rows.depth[3], rows.sees[3]) = (1, 0b1001);
        (rows.depth[4], rows.sees[4]) = (2, 0b11001);
        (rows.depth[5], rows.sees[5]) = (2, 0b100011);
        for r in 6..BLOCK {
            (rows.depth[r], rows.sees[r]) = (0, 1 | 1 << r);
        }
        let of = |token, at| beside(&rows, 100, (token, at), |row, pos| Ok(Some(match (row, pos) { (3, 101) => 31, (4, 102) => 32, (5, 102) => 42, x => panic!("{x:?}") }))).unwrap();
        assert_eq!(of(21, 101), [31, 32]);
        assert_eq!(of(41, 102), [42]);
        // the chain itself, another place, no step before it, and a row behind the chain
        assert!([(11, 101), (21, 102), (21, 100), (21, 99), (41, 104)].iter().all(|&(t, at)| of(t, at).is_empty()));
        assert!(beside(&rows, 100, (21, 101), |_, _| Ok(None)).unwrap().is_empty());
    }

    /// The programs over the rows of several lanes take every row once, in no more boxes than there are
    /// cores, and a program of one lane's rows is the block's own.
    #[test]
    fn the_programs_of_several_lanes_have_a_box_for_every_core_at_most() {
        let dir = std::path::Path::new("");
        for (lanes, fp8) in (1..=MAX_JOINT_LANES).flat_map(|n| [(n, false), (n, true)]) {
            let mut texts = Texts::new();
            texts.unread = true;
            let mut one = Slots::load_all(&mut texts, dir, fp8).unwrap();
            if fp8 {
                one.fp8 = Some(Fp8Slots::load_all(&mut texts, dir).unwrap());
            }
            let block = texts.programs.len();
            let wide = Wide::load(&mut texts, dir, one, lanes).unwrap();
            assert!(texts.programs.len() > block + 15);
            for p in &texts.programs[block..] {
                let (space, ops) = (p.sig.space, p.sig.ops);
                let boxes = crate::engine::direct_abi::worker_count(space).unwrap_or_else(|e| panic!("{} of {lanes} lanes: {e}", p.file));
                assert!(boxes <= 24 && ops.len() == p.sig.dims.len(), "{}", p.file);
            }
            for (few, many) in [(one.embed_rows, wide.slots.embed_rows), (one.dg_add, wide.slots.dg_add), (one.dg_cast, wide.slots.dg_cast), (one.head_cap[1][0], wide.slots.head_cap[1][0])] {
                let (a, b) = (texts.programs[few], texts.programs[many]);
                assert_eq!((a.file, a.sig.scalars), (b.file, b.sig.scalars));
                let units = |p: Program| p.sig.space.grid.iter().map(|&n| u64::from(n)).product::<u64>();
                assert_eq!(units(b), u64::from(lanes) * units(a), "{}", a.file);
                let sizes = |p: Program| p.sig.dims.iter().map(|d| d.iter().map(|&n| u64::from(n)).product::<u64>()).collect::<Vec<_>>();
                assert!(sizes(a).iter().zip(sizes(b)).all(|(&a, b)| b == a || b == a * u64::from(lanes)), "{}", a.file);
                assert!(lanes == 1 || sizes(a).last() != sizes(b).last(), "{}", a.file);
            }
        }
    }
}
