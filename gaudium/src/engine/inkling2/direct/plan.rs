//! The device memory of a Direct Inkling 2 load, from the graphs it runs, before any allocation.
//!
//! The persistent buffers are the decode step's at the widest context bucket (weights, global
//! K/V caches, sliding rings and convolution histories, and what another graph or a reader takes from a
//! step); a prompt tile adds its row buffers. All graphs share one scratch area, the largest any of them
//! needs (intermediates packed by lifetime, [`super::bind::scratch`]). Nothing is keyed on a model
//! name or a fixed context list: every byte comes from the checkpoint's description, the context
//! and the tile.

use super::bind::{self, up};
pub(crate) use super::lower::{STEER_DIR, STEER_DOSE, STEER_IN};
use super::{draft, lower, pages::Paged};
use crate::engine::direct_steer::DOSE_CELL_BYTES;
use crate::engine::inkling2::{
    build_embed_graph_ir, build_final_graph_ir, build_head_graph_ir, is_hist_name, is_kv_name,
    is_prefill_special, is_weight_name, source_buffers_keep, split_name, try_build_app_graph_ir,
    try_build_lanes_step_graph, try_build_step_graph_ir, IkDims, CURSOR_BYTES, IK_CHUNK, PF_DUMMIES,
};
use crate::engine::direct_experts::pieces;
use crate::engine::direct_lanes::LaneKeep;
use crate::engine::direct_owner;
use crate::engine::direct_prefix::Kept;
use crate::engine::direct_row_list::LIST_BYTES;
use crate::engine::mem_report::MemReport;
use crate::engine::shared::session_size;
use crate::graph::GraphBuilder;
use crate::decisions::HbmCat;
use g2cf_exec::tpc::KERNEL_BYTES;
use std::collections::{BTreeMap, BTreeSet};

/// The widest prompt tile the plan tries first; it halves down to [`MIN_TILE`] when a context
/// does not fit. A tile reads most of an expert bank whatever its width, so wide ones cost least a row.
pub(crate) const MAX_TILE: u64 = 1024;
pub(crate) const MIN_TILE: u64 = 8;

/// What the readers of the step taps take, and what they read of a step ([`super::taps`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TapRows {
    /// HBM they take beside the arena.
    pub bytes: u64,
    /// The application whose queries the context radar reads.
    pub radar: Option<usize>,
    /// The application whose rows the mind reader reads.
    pub probed: Option<usize>,
    /// The application outputs selected for the capture file.
    pub capture: BTreeSet<usize>,
    /// Whether the observatory reads the rows and the experts of all of them.
    pub all: bool,
    /// Whether every tensor of a lane's own step is read (`--dump`).
    pub every: bool,
}

impl TapRows {
    /// Whether they read tensor `name` of a step: the queries lie by themselves for each lane of a shared one.
    // TODO(proof #1217): every plane the readers of a step are given is one this names.
    fn reads(&self, name: &str) -> bool {
        let (place, own) = of(name);
        let Some(('A', Some(app), what)) = split_name(own) else { return false };
        match (place, what) {
            (None, "out") => self.all || self.probed == Some(app) || self.capture.contains(&app),
            (None, "rids") => self.all,
            (None | Some(Place::Lane(_)), "qb") => self.radar == Some(app),
            _ => false,
        }
    }
}

/// The buffer that keeps tensor `name` of the lane at place `place` of a shared step for the readers.
/// (A name of [`Place::Lane`] is a buffer of one lane, whatever its place in a step.)
pub(crate) fn tap_name(place: usize, name: &str) -> String {
    format!("tap{place}_{name}")
}

/// Device bytes of one configuration, by category.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Plan {
    pub max_ctx: u64,
    pub tile: u64,
    /// What a prompt tile's global attention computes at once ([`IkDims::attend`]).
    pub attend: u64,
    /// The rows of the tiles that attend page by page ([`IkDims::paged`]).
    pub paged: u64,
    /// Weights and tables (expert codes as packed, dense matrices in the layout the products read).
    pub weights: u64,
    /// Global layers' K/V caches, which grow with the context.
    pub kv: u64,
    /// Sliding K/V rings and short-convolution histories (bounded).
    pub rings: u64,
    /// What a step keeps for another graph or a reader, and the prompt tile's row buffers.
    pub acts: u64,
    /// The largest lifetime-packed scratch of a graph.
    pub scratch: u64,
    /// That of the decode steps ([`steps_scratch`]), which no prompt tile changes.
    pub steps: u64,
    /// The data arena's allowance for instruction windows (including the row lists).
    pub code: u64,
    /// Extra shared space for the commands of a wide profile.
    pub more_commands: u64,
    /// The lanes of a load of several, and what they keep of their prompts.
    pub lanes: usize,
    pub keep: LaneKeep,
    /// Bytes of the positions lanes keep and of the places of parked prompts.
    pub kept: u64,
    pub park: u64,
    /// The readers of the step taps.
    pub taps: TapRows,
    /// Steered application index when `--steer` is configured (`None` when steering is off).
    pub steer_app: Option<usize>,
    /// The weights of the vision tower and what the host writes for it, beside this arena. It works in
    /// the prompt scratch.
    pub vision: [u64; 2],
    /// Every persistent buffer by name with its bytes (the arena allocates exactly these).
    pub buffers: BTreeMap<String, u64>,
}

/// The positions a prompt tile starts at, its own and its second half's, a line each.
pub(crate) const CURSORS: u64 = bind::ALIGN + CURSOR_BYTES;

/// The widest tile that is tried with its attention in halves before half its rows. A tile reads most of an
/// expert bank whatever its width: the wider ones share that among rows enough to give way as they always did.
const HALVED: u64 = 256;

/// K/V chunks that hold `max_ctx` positions.
// TODO(proof #1217): chunks(d, n) * d.chunk >= n and (chunks(d, n) - 1) * d.chunk < n.
pub(crate) fn chunks(d: &IkDims, max_ctx: u64) -> u64 {
    max_ctx.div_ceil(d.chunk)
}

/// What a named buffer of a load is, which decides how it is counted, kept and cleared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// Weights and tables, the drafter's too.
    Weight,
    /// Rows a prompt only appends: they grow with the context.
    Cache,
    /// Rings and histories, which later rows overwrite.
    Ring,
    /// What a step computes again.
    Act,
    /// The rings and histories behind a position of a prompt that a lane keeps.
    Kept,
    /// The first rows of the caches, of a prompt parked beside the lanes.
    Park,
}

/// The place `name` belongs to and what it is called there: of lane 3, `s3_A7_kring` is `A7_kring`.
/// The buffers of a load of one lane, which read the prompts of all, have no place.
// TODO(proof #1217): of(place_name(p, n)) == (Some(p), n), and no buffer of a graph of one
// lane has a place.
pub(crate) fn of(name: &str) -> (Option<Place>, &str) {
    fn split<'a>(name: &'a str, at: &str) -> Option<(usize, &'a str)> {
        let (i, n) = name.strip_prefix(at)?.split_once('_')?;
        Some((i.parse().ok()?, n))
    }
    match (split(name, "s"), split(name, "park")) {
        (Some((i, n)), _) => (Some(Place::Lane(i)), n),
        (_, Some((i, n))) => (Some(Place::Shelf(i)), n),
        _ => (None, name),
    }
}

/// A set of caches beside those the prompts are read on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Place {
    Lane(usize),
    /// A prompt parked beside the lanes.
    Shelf(usize),
}

impl Place {
    /// What buffer `name` is called here.
    pub(crate) fn name(self, name: &str) -> String {
        match self {
            Place::Lane(i) => format!("s{i}_{name}"),
            Place::Shelf(i) => format!("park{i}_{name}"),
        }
    }
}

/// The buffer of kept position `i`.
pub(crate) fn kept_name(i: u64) -> String {
    format!("kept{i}")
}

/// The lists of the best scores of a step's rows ([`crate::engine::direct_row_list`]).
pub(crate) const ROW_LISTS: &str = "row_lists";

/// What the drafter's next block starts from, which a pass of the model leaves.
pub(crate) const CARRY: &str = "mt_c3";

/// Whether every lane has a buffer `name` of its own: what one step leaves for the next, and what
/// the host writes for it.
pub(crate) fn of_lane(d: &IkDims, name: &str) -> bool {
    matches!(class(d, name), Class::Cache | Class::Ring) || name == CARRY || (HOST_WORDS.contains(&name) && name != READOUT)
}

/// The class of buffer `name` of a load of `d`.
// TODO(proof #1217): every buffer a step reads that an earlier step wrote is a Cache or a
// Ring.
pub(crate) fn class(d: &IkDims, name: &str) -> Class {
    let name = match of(name) {
        (Some(Place::Shelf(_)), _) => return Class::Park,
        (_, name) => name,
    };
    if name.strip_prefix("kept").is_some_and(|i| i.parse::<u64>().is_ok()) {
        return Class::Kept;
    }
    if let Some(layer) = name.strip_prefix("mts_L").and_then(|n| n.split('_').next()?.parse::<usize>().ok()) {
        let window = d.drafter.as_ref().and_then(|c| c.local.get(layer).copied());
        return if window == Some(false) { Class::Cache } else { Class::Ring };
    }
    if is_weight_name(name) || name.starts_with("mtw_") || name == STEER_DIR {
        Class::Weight
    } else if is_kv_name(name) && !name.ends_with("ring") {
        Class::Cache
    } else if is_kv_name(name) || is_hist_name(name) {
        Class::Ring
    } else {
        Class::Act
    }
}

/// Whether a row of the append-only cache `name`, of any place, holds every K/V head of a position. The others
/// keep the rows of a head one behind another.
// TODO(proof #1217): exactly the caches whose tensors are `[heads x channels, rows, chunks]`.
pub(crate) fn heads_in_a_row(name: &str) -> bool {
    let name = of(name).1;
    name.ends_with("_vcache") || name.starts_with("mts_L") && name.ends_with("_v")
}

fn add(a: u64, b: u64) -> Result<u64, String> {
    a.checked_add(b).ok_or_else(|| "Inkling 2 Direct plan overflows u64".to_string())
}

impl Plan {
    /// Where the unsteered residual of application `app` lives after a decode or shared step:
    /// `steer_in` at the steered application, `A{app}_out` everywhere else.
    pub(crate) fn step_residual_name(&self, app: usize) -> String {
        if self.steer_app == Some(app) {
            STEER_IN.to_string()
        } else {
            format!("A{app}_out")
        }
    }

    /// Where the unsteered residual of application `app` lives after a prompt tile:
    /// `Slot::Named("steer_in")` at the steered application, `Slot::Src(app + 1)` everywhere else.
    #[allow(dead_code)]
    pub(crate) fn prompt_residual_slot(&self, app: usize) -> super::prompt::Slot {
        if self.steer_app == Some(app) {
            super::prompt::Slot::Named(STEER_IN.to_string())
        } else {
            super::prompt::Slot::Src(app + 1)
        }
    }

    /// All bytes the load allocates in its arena.
    pub(crate) fn total(&self) -> Result<u64, String> {
        [self.weights, self.kv, self.rings, self.acts, self.scratch, self.code, self.kept, self.park]
            .into_iter()
            .chain(self.vision)
            .try_fold(0, add)?
            .checked_next_multiple_of(4096)
            .ok_or_else(|| "Inkling 2 Direct plan overflows u64".to_string())
    }

    /// The memory plan as a session reserves it (the arena, the readers of the step taps, and the SDK's
    /// pools and headroom).
    pub(crate) fn serving_bytes(&self) -> Result<u64, String> {
        let arena = self.session_arena(0)?;
        session_size::routed_reservation(arena, self.more_commands).map(|r| session_size::bytes(&r))
    }

    /// The caller data passed to the SDK, including readers and kept positions beside the arena.
    pub(super) fn session_arena(&self, kept: u64) -> Result<u64, String> {
        add(add(self.total()?, kept)?, self.taps.bytes)
    }

    /// The plan itemised by category, with the session's reserve and page padding, and the
    /// bytes it adds up to ([`Plan::serving_bytes`]).
    // TODO(proof #1217): the report's items add up to serving_bytes(), category by
    // category as total() counts them.
    pub(crate) fn mem_report(&self, d: &IkDims, kept: &Kept) -> Result<(MemReport, u64), String> {
        let mut r = MemReport::default();
        let mut named = 0;
        for (name, &bytes) in &self.buffers {
            let b = up(bytes)?;
            let drafter = of(name).1.starts_with("mt");
            let (cat, part) = match class(d, name) {
                Class::Weight if name == STEER_DIR => (HbmCat::CatWeights, "steer direction"),
                Class::Weight if drafter => (HbmCat::CatWeights, "drafter weights"),
                Class::Weight => (HbmCat::CatWeights, "weights"),
                Class::Cache if drafter => (HbmCat::CatKv, "drafter K/V"),
                Class::Cache => (HbmCat::CatKv, "global K/V"),
                Class::Ring => (HbmCat::CatCheckpoints, "rings and histories"),
                Class::Act if name == STEER_DOSE || name == STEER_IN => {
                    named = add(named, b)?;
                    (HbmCat::CatScratch, "steer workspace")
                }
                Class::Act => {
                    named = add(named, b)?;
                    (HbmCat::CatOther, "step activations")
                }
                Class::Kept => (HbmCat::CatKv, "kv-prefix"),
                Class::Park => (HbmCat::CatKv, "kv-park"),
            };
            r.add(cat, part, name, b);
        }
        r.add(HbmCat::CatOther, "prompt rows", "row buffers, ids and cursor", self.acts - named);
        r.add(HbmCat::CatScratch, "prompt scratch", "lifetime-packed intermediates", self.scratch);
        r.add(HbmCat::CatOther, "kernel code", "allowance for instruction windows", self.code);
        r.set_source("weights", "checkpoint");
        if self.vision != [0; 2] {
            r.add(HbmCat::CatWeights, "vision-weights", "bf16 vision tower and adapter", self.vision[0]);
            r.add(HbmCat::CatScratch, "vision-scratch", "vision encoder inputs", self.vision[1]);
        }
        if kept.slots > 0 {
            r.add(HbmCat::CatKv, "kv-prefix", "rings and histories at kept prompt positions", kept.slots_bytes);
        }
        if kept.park.is_some() {
            r.add(HbmCat::CatKv, "kv-park", "prompts parked beside the held one (--prefix-park-gb)", kept.park_bytes());
        }
        if self.taps.bytes > 0 {
            r.add(HbmCat::CatScratch, "nic-taps", "radar and probe readers", self.taps.bytes);
        }
        session_size::routed_report(r, self.session_arena(kept.bytes())?, self.more_commands)
    }
}

/// The most K/V chunks a prompt tile of `rows` rows may read at `max_ctx` positions: a kernel
/// addresses a tensor's elements with a signed 32-bit offset, and the scores of a global
/// application hold one element per query row and head and position. A tile that attends page by page has no
/// such tensor: [`Paged::tiles`] admits it only where every one of its launches reaches its elements.
// TODO(proof #1217): n = tile_chunks(..) => n <= chunks(d, max_ctx), and for a tile that computes all its
// scores at once n * (gq * rows * nkv * chunk) <= i32::MAX.
pub(crate) fn tile_chunks(d: &IkDims, rows: u64, max_ctx: u64) -> u64 {
    let all = chunks(d, max_ctx);
    if d.pages(rows, all) { all } else { (i32::MAX as u64 / (d.gq * rows * d.nkv * d.chunk)).min(all) }
}

/// The prompt tile at position `pos` of a prompt with `left` rows to go, at most `tile` wide: the rows it takes
/// and its width. Each width is asked for itself whether it may read as many chunks (`bucket` of the position
/// after it) as it does there ([`tile_chunks`]). One that attends page by page may at depths where narrower
/// ones may not, so the widest says nothing of the others.
// TODO(proof #1217): (rows, t) = next_tile(..) => bucket(pos + t) <= tile_chunks(d, t, max_ctx) or t = 1, so the
// load's scratch holds the tile.
pub(crate) fn next_tile(d: &IkDims, tile: u64, max_ctx: u64, pos: u64, left: u64, bucket: &dyn Fn(u64) -> u64) -> (u64, u64) {
    tile_at(left, max_ctx - pos, &|t| t <= tile && bucket(pos + t) <= tile_chunks(d, t, max_ctx))
}

/// The tile that reads the next of `left` prompt rows with `room` positions to go: the rows it
/// takes and its width, one or an expert pass's from [`MIN_TILE`] on that `may` be. The last rows are
/// padded up to the next width where the context has the room, else split.
// TODO(proof #1217): 1 <= rows <= width <= room and rows <= left, and may(width) or width = 1, for every
// left and room of at least 1.
pub(crate) fn tile_at(left: u64, room: u64, may: &dyn Fn(u64) -> bool) -> (u64, u64) {
    let fit = || pieces::WIDTHS.iter().copied().filter(|&w| (w == 1 || w >= MIN_TILE) && w <= room && may(w));
    let t = fit().find(|&w| w >= left).or_else(|| fit().last()).unwrap_or(1);
    (left.min(t), t)
}

/// The context lengths, in chunks, of what a lane of `most` chunks runs alone: prompt tiles and steps.
fn lane_lengths(most: u64) -> std::collections::BTreeSet<u64> {
    (1..=most).map(|need| crate::engine::inkling2::step_bucket(need, most)).collect()
}

/// The applications a load with tiles of `tile` rows is planned by, as rows and K/V chunks: the tile over
/// every context length it reads, then the narrower tiles that read the rest of the context. The longest
/// alone does not do: it may attend in halves where a shorter one attends whole, and its programs are cut
/// elsewhere.
// TODO(proof #1217): no application of a width up to `tile` over any context the load reads needs
// more scratch than the largest of these.
fn prompt_shapes(d: &IkDims, tile: u64, max_ctx: u64) -> Vec<(u64, u64)> {
    let (mut of, mut t, lengths) = (vec![], tile, lane_lengths(chunks(d, max_ctx)));
    loop {
        let nch = tile_chunks(d, t, max_ctx);
        of.push((t, nch.max(1)));
        // (tiles of pages are lowered for the whole context, whatever they read)
        of.extend(lengths.range(..nch).filter(|&&n| !d.pages(t, n)).map(|&n| (t, n)));
        if t == 1 || nch >= chunks(d, max_ctx) && !d.pages(t, nch) {
            return of;
        }
        t /= 2;
    }
}

/// The prompt graphs of a tile: embedding, the final mix, the head and every application kind of
/// [`prompt_shapes`].
fn prompt_graphs(d: &IkDims, tile: u64, max_ctx: u64) -> Result<Vec<GraphBuilder>, String> {
    let mut g = vec![build_embed_graph_ir(d, tile, &[]), build_final_graph_ir(d, tile, &[]), build_head_graph_ir(d, &[])];
    for (t, nch) in prompt_shapes(d, tile, max_ctx) {
        for kind in d.kinds() {
            g.push(try_build_app_graph_ir(d, kind, t, max_ctx, nch, &[])?);
        }
    }
    Ok(g)
}

/// A named tensor of a prompt graph that no other graph reads: the application's attention
/// scores, dequantised experts and the like, recomputed by every application. Direct packs them
/// with the graph's intermediates.
// TODO(proof #1217): the readout ("tokens") and every tensor another graph reads stay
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

/// The step graph with a buffer for every tensor it names, its small kernel launches merged
/// ([`super::fuse`]): what `--dump` runs. No other graph reads what a merge drops: the prompt graphs name
/// those tensors as their scratch.
pub(crate) fn step_lower(g: &GraphBuilder) -> Result<lower::Lowered, String> {
    step_lower_steered(g, None, 0)
}

/// As [`step_lower`], optionally injecting one `gaudium_steer` projection after application
/// `steer_app` (no change when `steer_app` is `None`).
pub(crate) fn step_lower_steered(g: &GraphBuilder, steer_app: Option<usize>, hid: u64) -> Result<lower::Lowered, String> {
    let mut l = lower::lower(g)?;
    super::fuse::fuse(&mut l, &prompt_scratch)?;
    if let Some(app) = steer_app {
        lower::inject_steer(&mut l, app, hid, 1)?;
    }
    Ok(l)
}

/// The most rows of a step that several lanes share.
pub(crate) const SHARED_ROWS: u64 = 16;

/// The steps lanes of a load of `lanes` share: how many of them, and the rows of each. An expert pass
/// has only the widths of [`pieces::WIDTHS`], and a lane reads at most `most` rows.
// TODO(proof #1217): every shape has a pass of its rows, and lanes of the load to fill it.
pub(crate) fn shared_shapes(lanes: usize, most: u64) -> impl Iterator<Item = (usize, u64)> {
    let of = move || pieces::WIDTHS.into_iter();
    of().filter(move |&n| n >= 2 && n <= lanes as u64)
        .flat_map(move |n| of().filter(move |t| *t <= most && n * t <= SHARED_ROWS && pieces::WIDTHS.contains(&(n * t))).map(move |t| (n as usize, t)))
}

/// The lanes of the step of `n` lanes that all of `asks` (rising) share in a load of `lanes`: any two of
/// them, or the group of `n` they lie in, whose other lanes rest (`None`: they lie in two, or it would
/// reach past the last lane).
// TODO(proof #1217): the lanes rise, are n lanes of the load and hold every one of asks.
pub(crate) fn group(n: usize, lanes: usize, asks: &[usize]) -> Option<Vec<usize>> {
    if n == 2 && asks.len() == 2 {
        return Some(asks.to_vec());
    }
    let first = asks.first()? / n * n;
    let of = first..first + n;
    (of.end <= lanes && asks.iter().all(|a| of.contains(a))).then(|| of.collect())
}

/// The most lanes of a load that prepares a shared step for any two of them.
const PAIRED: usize = 4;

/// The sets of `n` lanes (a bit each) whose shared steps a load of `lanes` prepares ahead.
pub(crate) fn sets(n: usize, lanes: usize) -> Vec<u64> {
    if n == 2 && lanes <= PAIRED {
        return (0..lanes).flat_map(|b| (0..b).map(move |a| 1 << a | 1 << b)).collect();
    }
    (0..=lanes - n).step_by(n).map(|first| ((1 << n) - 1) << first).collect()
}

/// The context chunks a step of a load with several lanes reads where it needs `need`: the powers of two
/// from two on. Its programs name the buffers of its lanes, so each length more is a program more for
/// every lane and group, and a step of lanes reads what the longest of them needs.
// TODO(proof #1217): min(need, most) <= lanes_chunks(need, most) <= most.
pub(crate) fn lanes_chunks(need: u64, most: u64) -> u64 {
    need.max(2).next_power_of_two().min(most)
}

/// How many of [`wanted_steps`] a load prepares before it serves.
pub(crate) const CORE_STEPS: usize = 4;

/// How many of them stay prepared while others can make room.
pub(crate) const KEPT_STEPS: usize = CORE_STEPS + 1;

/// The steps a load of `lanes` lanes prepares ahead, in the order they are worth it: the context chunks,
/// how many lanes (1: a lane's own) and the rows of each. First those that always serve: one row and
/// four of a lane alone, one and two of every lane together; at last the same for the next longer
/// context. With no drafts a lane has one row (`most`).
pub(crate) fn wanted_steps(lanes: usize, most: u64, chunks: u64) -> Vec<(u64, usize, u64)> {
    let shared: Vec<_> = shared_shapes(lanes, most).collect();
    let all = shared.iter().map(|s| s.0).max().unwrap_or(1);
    let first = [(1, 1), (all, 1), (1, 4), (all, 2)];
    let (short, next) = (lanes_chunks(1, chunks), lanes_chunks(4, chunks));
    let more = [(2, 4), (all, 4), (1, 8), (2, 2), (2, 1), (1, 2)].into_iter().chain(shared.iter().copied());
    let mut out: Vec<_> = first.into_iter().chain(more).map(|(n, t)| (short, n, t)).chain(first.map(|(n, t)| (next, n, t))).collect();
    let mut seen = std::collections::BTreeSet::new();
    out.retain(|&(nch, n, t)| t <= most && (n == 1 || shared.contains(&(n, t))) && seen.insert((nch, n, t)));
    out
}

/// The tensors of a step of load `p` that are scratch. What another graph, the host or a reader of the step
/// taps reads of it has buffers: a lane's own, the picks, the logits, the rows the drafter's contexts read,
/// those on both sides of the steering and [`TapRows::reads`].
// TODO(proof #1217): a tensor in scratch is written by the step before it is read, and nothing but
// the step reads it.
fn step_private<'a>(d: &'a IkDims, p: &'a Plan) -> impl Fn(&str) -> bool + 'a {
    let taps = draft::step_taps(d);
    let steer_out = p.steer_app.map(|a| format!("A{a}_out"));
    move |name| match of(name) {
        _ if p.taps.reads(name) => false,
        (Some(_), own) => !of_lane(d, own),
        (None, own) => {
            !of_lane(d, own)
                && class(d, own) != Class::Weight
                && own != READOUT
                && own != "logits"
                && !taps.iter().any(|t| t == own)
                && steer_out.as_deref() != Some(own)
        }
    }
}

/// The step of `t` rows that a lane of load `p` takes alone over `nch` chunks of its context. A load that
/// steers has its `gaudium_steer` projection behind the application.
pub(crate) fn lane_lower(d: &IkDims, p: &Plan, nch: u64, t: u64) -> Result<lower::Lowered, String> {
    let g = try_build_step_graph_ir(d, p.max_ctx, nch, t, &[])?;
    if p.taps.every {
        return step_lower_steered(&g, p.steer_app, d.hid);
    }
    let private = step_private(d, p);
    let mut l = lower::lower_with(&g, &private)?;
    super::fuse::fuse(&mut l, &private)?;
    if let Some(app) = p.steer_app {
        lower::inject_steer(&mut l, app, d.hid, 1)?;
    }
    Ok(l)
}

/// The rows of the steps a lane takes alone: one, and with the drafter each width up to its block.
pub(crate) fn lane_rows(d: &IkDims) -> impl Iterator<Item = u64> {
    let block = d.drafter.as_ref().map_or(1, |c| c.block);
    pieces::WIDTHS.into_iter().filter(move |&w| w <= block)
}

/// The context lengths, in chunks, of the steps of a load of `lanes` lanes of `most` chunks: those a lane
/// takes alone, and those several share.
// TODO(proof #1217): every length the runtime asks a step for is one of them.
fn step_lengths(lanes: usize, most: u64) -> [std::collections::BTreeSet<u64>; 2] {
    let shared = if lanes > 1 { (1..=most).map(|n| lanes_chunks(n, most)).collect() } else { Default::default() };
    [&lane_lengths(most) | &shared, shared]
}

/// The scratch the decode steps of load `p` need: the most of any of them. A program is cut elsewhere in a
/// step of fewer rows or over a shorter context, and one of its programs may then need more than any of the
/// largest step's.
// TODO(proof #1217): every step the runtime prepares needs at most this.
pub(crate) fn steps_scratch(d: &IkDims, p: &Plan) -> Result<u64, String> {
    let [own, shared] = step_lengths(p.lanes, chunks(d, p.max_ctx));
    let block = d.drafter.as_ref().map_or(1, |c| c.block);
    let mut steps: Vec<(u64, usize, u64)> = own.iter().flat_map(|&nch| lane_rows(d).map(move |t| (nch, 1, t))).collect();
    steps.extend(shared.iter().flat_map(|&nch| shared_shapes(p.lanes, block).map(move |(n, t)| (nch, n, t))));
    let drafter = super::draft::geom(d, p.max_ctx, p.tile)?;
    let need = |&(nch, n, t): &(u64, usize, u64)| -> Result<u64, String> {
        let l = match &drafter {
            _ if n > 1 => lanes_lower(d, p, nch, t, n)?,
            Some(g) => super::draft::step(g, d, p, nch, t)?,
            None => lane_lower(d, p, nch, t)?,
        };
        Ok(bind::scratch(&l)?.1)
    };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16).min(steps.len());
    let work = || {
        let mut most = 0;
        while let Some(step) = steps.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            most = most.max(need(step)?);
        }
        Ok::<u64, String>(most)
    };
    crate::threads::scope_result(|s| {
        let all: Vec<_> = (0..threads).map(|_| s.spawn(&work)).collect();
        all.into_iter().try_fold(0, |most, t| Ok(most.max(crate::threads::wait(t).map_err(|_| "a step could not be planned".to_string())??)))
    })
}

/// The step of `t` rows of each of `n` lanes of load `p` over `nch` chunks of their contexts, whose other
/// tensors are scratch ([`step_private`]). A load that steers has one `gaudium_steer` projection across the
/// `n` slots behind its application.
pub(crate) fn lanes_lower(d: &IkDims, p: &Plan, nch: u64, t: u64, n: usize) -> Result<lower::Lowered, String> {
    let private = step_private(d, p);
    let mut l = lower::lower_with(&try_build_lanes_step_graph(d, p.max_ctx, nch, t, n)?, &private)?;
    super::fuse::fuse(&mut l, &private)?;
    if let Some(app) = p.steer_app {
        let slots = u32::try_from(n).map_err(|_| format!("steer lane count {n} exceeds u32"))?;
        lower::inject_steer(&mut l, app, d.hid, slots)?;
    }
    for b in l.buffers.iter_mut().filter(|b| b.persistent) {
        match of(&b.name) {
            (Some(Place::Lane(i)), own) if !of_lane(d, own) => b.name = tap_name(i, own),
            _ => {}
        }
    }
    Ok(l)
}

/// The head's arg-max, which the host reads after the prompt's last tile.
pub(crate) const READOUT: &str = "tokens";

/// What the host reads and writes at every step: its picks and drafts, then its inputs.
pub(crate) const HOST_WORDS: [&str; 6] = [READOUT, "ids", "cursor", "mt_anchor", "mt_ctl", "mt_fidx"];

/// The buffers of a load of `d` in the order they are placed: [`HOST_WORDS`] lie together, so that one
/// transfer moves those of a step; the rings and histories of each place lie together in the order of
/// their names, so that one copy moves them.
// TODO(proof #1217): every buffer of the plan comes once.
pub(crate) fn placed<'a>(d: &IkDims, buffers: &'a BTreeMap<String, u64>) -> Vec<(&'a str, u64)> {
    let mut all: Vec<(&str, u64)> = buffers.iter().map(|(n, &b)| (n.as_str(), b)).collect();
    all.sort_by_cached_key(|&(name, _)| {
        let (place, own) = of(name);
        match HOST_WORDS.iter().position(|&w| w == own) {
            // (the picks belong to no lane)
            Some(at) => (0, place.filter(|_| at > 0), at, name),
            None => (1, place, match class(d, name) { Class::Weight | Class::Act => 0, Class::Ring => 1, _ => 2 }, name),
        }
    });
    all
}

/// The plan of `d` (routed experts as loaded) at `max_ctx` positions (a positive multiple of
/// [`IK_CHUNK`]) with prompt tiles of `tile` rows.
// TODO(proof #1217): every persistent buffer a graph of the load names is in `buffers`
// with at least the bytes any graph's view of it has, and total() is the sum of the categories.
#[cfg(test)]
pub(crate) fn build(d: &IkDims, max_ctx: u64, tile: u64) -> Result<Plan, String> {
    build_lanes(d, max_ctx, tile, 1, LaneKeep::default())
}

/// The same for `lanes` lanes that keep `keep` of their prompts. Beside the buffers of one lane, on
/// which every prompt is read, each has its own of what a step leaves for the next.
// TODO(proof #1217): a buffer of a lane has the bytes of the one it stands for.
#[cfg(test)]
pub(crate) fn build_lanes(d: &IkDims, max_ctx: u64, tile: u64, lanes: usize, keep: LaneKeep) -> Result<Plan, String> {
    build_lanes_steered(d, max_ctx, tile, lanes, keep, None)
}

/// As [`build_lanes`], optionally accounting for `--steer` at application `steer_app` (zero extra
/// buffers or code windows when `steer_app` is `None`).
#[cfg(test)]
pub(crate) fn build_lanes_steered(
    d: &IkDims,
    max_ctx: u64,
    tile: u64,
    lanes: usize,
    keep: LaneKeep,
    steer_app: Option<usize>,
) -> Result<Plan, String> {
    build_load(d, Plan { max_ctx, tile, attend: u64::MAX, lanes, keep, steer_app, ..Default::default() })
}

/// The plan of the load `p` describes: its context, prompt tile and lanes, what they keep, the application
/// it steers and what its step taps read. The rest of `p` is empty.
pub(crate) fn build_load(d: &IkDims, mut p: Plan) -> Result<Plan, String> {
    let Plan { max_ctx, tile, attend, lanes, keep, steer_app, .. } = p;
    p.paged = if d.paged == 0 { 0 } else { Paged::tiles(d, tile, max_ctx) };
    let d = &IkDims { attend, paged: p.paged, ..d.clone() };
    if max_ctx == 0 || max_ctx % IK_CHUNK != 0 || tile == 0 {
        return Err(format!("context {max_ctx} must be a positive multiple of {IK_CHUNK}, tile {tile} positive"));
    }
    if let Some(app) = steer_app {
        if app >= d.n_apps {
            return Err(format!("Inkling 2 Direct: steering application {app} is out of range (model has {} applications)", d.n_apps));
        }
    }
    let nch = chunks(d, max_ctx);
    let geom = draft::geom(d, max_ctx, tile)?;
    if p.steps == 0 {
        p.steps = steps_scratch(d, &p)?;
    }
    p.scratch = p.steps;
    let mut graphs = vec![lane_lower(d, &p, nch, 1)?];
    if let Some(g) = &geom {
        graphs.extend([lane_lower(d, &p, nch, g.c.block)?, draft::block(g, nch, g.c.block, 1)?, draft::context(g, g.ctx_rows)?, draft::fold(g, draft::FOLD_ROWS)?]);
    }
    for l in &graphs {
        // (what a drafter graph calls by another name is a buffer of the step or a row of the tile)
        for b in l.buffers.iter().filter(|b| b.persistent && !b.name.starts_with("mti_")) {
            // the fold runs in windows of its result and of the unembedding
            let bytes = match (b.name.as_str(), &geom) {
                ("mtw_fold", Some(g)) => 2 * g.c.rank * g.vocab_pad,
                _ => b.bytes,
            };
            let e = p.buffers.entry(b.name.clone()).or_insert(0);
            *e = (*e).max(bytes);
        }
        p.scratch = p.scratch.max(bind::scratch(l)?.1);
    }
    // (of the shapes with the most rows: the others have less of everything)
    let block = d.drafter.as_ref().map_or(1, |c| c.block);
    let shapes: Vec<_> = shared_shapes(lanes, block).collect();
    if let Some(g) = &geom {
        for &(n, t) in shapes.iter().filter(|s| s.1 > 1) {
            p.scratch = p.scratch.max(bind::scratch(&draft::block(g, nch, t, n)?)?.1);
        }
    }
    let most = shapes.iter().map(|&(n, t)| n as u64 * t).max();
    // (a step of one lane has the rows of the drafter's block at most)
    p.buffers.insert(ROW_LISTS.into(), LIST_BYTES * most.unwrap_or(1).max(block));
    for (n, t) in shapes.into_iter().filter(|&(n, t)| Some(n as u64 * t) == most) {
        let l = lanes_lower(d, &p, nch, t, n)?;
        for b in l.buffers.iter().filter(|b| b.persistent && of(&b.name).0.is_none()) {
            let e = p.buffers.entry(b.name.clone()).or_insert(0);
            *e = (*e).max(b.bytes);
        }
    }
    if steer_app.is_some() {
        let dose_bytes = DOSE_CELL_BYTES * (lanes.max(1) as u64);
        let in_bytes = 2 * d.hid * tile.max(SHARED_ROWS);
        let dir_bytes = 4 * d.hid;
        p.buffers.entry(STEER_DIR.into()).and_modify(|e| *e = (*e).max(dir_bytes)).or_insert(dir_bytes);
        p.buffers.entry(STEER_DOSE.into()).and_modify(|e| *e = (*e).max(dose_bytes)).or_insert(dose_bytes);
        p.buffers.entry(STEER_IN.into()).and_modify(|e| *e = (*e).max(in_bytes)).or_insert(in_bytes);
    }
    if lanes > 1 {
        let one = std::mem::take(&mut p.buffers);
        // TODO(proof #1217): each kept position fits every separately aligned ring and history, each shelf all its cache chunks.
        let state = one.iter().filter(|(name, _)| class(d, name) == Class::Ring).try_fold(0, |total, (_, &bytes)| add(total, up(bytes)?))?;
        // (a shelf holds chunks of every cache of a lane, in the order of their names)
        let shelved = |name: &str| keep.shelves > 0 && of_lane(d, name) && class(d, name) == Class::Cache;
        let chunk_bytes: Vec<u64> = one.iter().filter(|(name, _)| shelved(name)).map(|(_, &bytes)| bytes / nch).collect();
        let retention = keep.retention(lanes as u64, state, d.chunk, &chunk_bytes)?;
        let mut cache = 0;
        for (name, &bytes) in &one {
            if of_lane(d, name) {
                p.buffers.extend((0..lanes).map(|j| (Place::Lane(j).name(name), bytes)));
                if shelved(name) {
                    let held = retention.cache_bytes(cache)?;
                    cache += 1;
                    p.buffers.extend((0..keep.shelves as usize).map(|i| (Place::Shelf(i).name(name), held)));
                }
            }
        }
        p.buffers.extend(retention.state_sizes().enumerate().map(|(i, bytes)| (kept_name(i as u64), bytes)));
        p.buffers.extend(one);
    }
    for (name, &bytes) in &p.buffers {
        let b = up(bytes)?;
        let cat = match class(d, name) {
            Class::Weight => &mut p.weights,
            Class::Cache => &mut p.kv,
            Class::Ring => &mut p.rings,
            Class::Act => &mut p.acts,
            Class::Kept => &mut p.kept,
            Class::Park => &mut p.park,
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
    p.acts = add(p.acts, up(CURSORS)?)?;
    p.scratch = p.scratch.max(super::banks::area(d)?);
    // Count the existing data allowance for each kernel text. The SDK adds its own storage.
    let windows = super::kernels::DEFS.len() as u64
        + pieces::windows().map_err(|e| e.to_string())?
        + u64::from(steer_app.is_some())
        + 1;
    p.code = KERNEL_BYTES * windows;
    p.more_commands = direct_owner::wide_commands(lanes);
    Ok(p)
}

/// The widest tile from [`MAX_TILE`] down to [`MIN_TILE`] whose plan at `max_ctx` fits `budget`
/// bytes as a session reserves it; otherwise the refusal names the bytes the smallest tile needs.
// TODO(proof #1217): Ok(p) => p.serving_bytes() <= budget and no wider tile fits; Err
// iff even MIN_TILE does not fit.
#[cfg(test)]
pub(crate) fn fit(d: &IkDims, max_ctx: u64, budget: u64) -> Result<Plan, String> {
    fit_lanes(d, max_ctx, budget, 1, LaneKeep::default(), TapRows::default(), [0; 3], MIN_TILE)
}

/// The same for `lanes` lanes that keep `keep` of their prompts and the readers `taps`, beside the `held`
/// weights and the `inputs` of a vision tower that works in `work` bytes of the scratch, with tiles down to
/// `least` rows.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_lanes(d: &IkDims, max_ctx: u64, budget: u64, lanes: usize, keep: LaneKeep, taps: TapRows, vision: [u64; 3], least: u64) -> Result<Plan, String> {
    fit_lanes_steered(d, max_ctx, budget, lanes, keep, taps, vision, least, None)
}

/// As [`fit_lanes`], optionally accounting for `--steer` at application `steer_app`.
/// A tile of [`HALVED`] rows or fewer that does not fit is tried with its largest attention in halves
/// before a narrower one: that computes the same with half the scratch, where half a tile reads the experts
/// twice.
// TODO(proof #1217): the scratch holds the widest prompt program and the encoder's workspace.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_lanes_steered(
    d: &IkDims,
    max_ctx: u64,
    budget: u64,
    lanes: usize,
    keep: LaneKeep,
    taps: TapRows,
    [held, inputs, work]: [u64; 3],
    least: u64,
    steer_app: Option<usize>,
) -> Result<Plan, String> {
    let work = up(work)?;
    let load = Plan { max_ctx, lanes, keep, taps, vision: [held, inputs], steer_app, ..Default::default() };
    let steps = steps_scratch(d, &load)?;
    let planned = |tile, attend| -> Result<(Plan, u64), String> {
        let mut p = build_load(d, Plan { tile, attend, steps, ..load.clone() })?;
        p.scratch = p.scratch.max(work);
        let need = p.serving_bytes()?;
        Ok((p, need))
    };
    let mut tile = MAX_TILE;
    loop {
        let (mut p, mut need) = planned(tile, u64::MAX)?;
        if need <= budget {
            return Ok(p);
        }
        // (a load takes a while to plan: where the narrowest tile does not fit, nothing between does)
        if tile == MAX_TILE && least < tile {
            let narrowest = planned(least, u64::MAX)?;
            if narrowest.1 > budget {
                (tile, (p, need)) = (least, narrowest);
            }
        }
        if (least + 1..=HALVED).contains(&tile) {
            let (halved, need) = planned(tile, tile * tile_chunks(d, tile, max_ctx) / 2)?;
            if need <= budget {
                return Ok(halved);
            }
        }
        if tile <= least {
            return Err(crate::engine::direct_hbm::no_room(format!(
                "Inkling 2 Direct: a context of {max_ctx}{} needs {need} bytes of HBM ({} weights, {} K/V, {} rings, {} activations, {} scratch at {tile}-row prompt tiles{}), {budget} are free",
                if lanes > 1 { format!(" on each of {lanes} lanes") } else { String::new() },
                p.weights, p.kv, p.rings, p.acts, p.scratch,
                if held == 0 { String::new() } else { format!(", {} for images (--vision-max-patches)", held + inputs) }
            )));
        }
        tile /= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The planned scratch holds every prompt program a load can run: tiles of every width, over every
    /// length they read, for every context up to the longest, whole and in halves.
    // TODO(proof #1217): see [`prompt_shapes`].
    #[test]
    fn the_scratch_holds_every_tile_over_every_context() {
        let widths: Vec<u64> = pieces::WIDTHS.into_iter().filter(|&w| w == 1 || (MIN_TILE..=MAX_TILE).contains(&w)).collect();
        let longest = 1u64 << 20;
        let of = |g: &GraphBuilder| bind::scratch(&prompt_lower(g).unwrap()).unwrap().1;
        // What the applications of `t` rows over 1, 2, .. chunks need, whole or in halves.
        let needs = |fp8: bool, t: u64, halves: bool| -> Vec<u64> {
            let d = IkDims { attend: if halves { 0 } else { u64::MAX }, ..draft::tests::drafting(fp8) };
            let need = |nch| d.kinds().into_iter().map(|k| of(&try_build_app_graph_ir(&d, k, t, longest, nch, &[]).unwrap())).max().unwrap();
            (1..=tile_chunks(&d, t, longest)).map(need).collect()
        };
        let mut all = std::collections::BTreeMap::new();
        std::thread::scope(|s| {
            let of = |fp8| widths.iter().flat_map(move |&t| [(fp8, t, false), (fp8, t, true)]);
            let asks = [false, true].into_iter().flat_map(of).filter(|&(_, t, h)| !h || (2..=HALVED).contains(&t));
            let runs: Vec<_> = asks.map(|k| (k, s.spawn(move || needs(k.0, k.1, k.2)))).collect();
            all.extend(runs.into_iter().map(|(k, r)| (k, r.join().unwrap())));
        });
        let (mut loads, mut bad) = (0, vec![]);
        for fp8 in [false, true] {
            let d = draft::tests::drafting(fp8);
            for max_ctx in (1..=longest / IK_CHUNK).map(|n| n * IK_CHUNK) {
                let lengths = lane_lengths(chunks(&d, max_ctx));
                for &tile in widths.iter().filter(|&&w| w >= MIN_TILE) {
                    let half = (tile > MIN_TILE && tile <= HALVED).then(|| tile * tile_chunks(&d, tile, max_ctx) / 2);
                    for attend in [Some(u64::MAX), half].into_iter().flatten() {
                        let d = IkDims { attend, ..d.clone() };
                        let need = |t, nch: u64| all[&(fp8, t, d.halved(t, nch))][nch as usize - 1];
                        let planned = prompt_shapes(&d, tile, max_ctx).into_iter().map(|(t, nch)| need(t, nch)).max().unwrap();
                        let runs = widths.iter().filter(|&&t| t <= tile).flat_map(|&t| lengths.range(..=tile_chunks(&d, t, max_ctx)).map(move |&nch| (t, nch)));
                        let (most, t, nch) = runs.map(|(t, nch)| (need(t, nch), t, nch)).max().unwrap();
                        if most > planned {
                            bad.push(format!("FP8 {fp8}, {max_ctx} positions, tiles of {tile}, halves {}: {t} rows over {nch} chunks need {most}, {planned} planned", attend != u64::MAX));
                        }
                        // (the plan's own graphs, over its own context, need the same)
                        if [49_152, 262_144].contains(&max_ctx) && tile == HALVED {
                            let own = prompt_graphs(&d, tile, max_ctx).unwrap().iter().map(of).max().unwrap();
                            assert_eq!(own, planned, "FP8 {fp8}, {max_ctx} positions");
                        }
                        loads += 1;
                    }
                }
            }
        }
        eprintln!("{loads} plans, {} too small", bad.len());
        assert!(loads > 2000 && bad.is_empty(), "{} of {loads} plans:\n{}", bad.len(), bad[..bad.len().min(20)].join("\n"));
    }

    /// Any two lanes share a step, more of them inside a fixed group, and every step a load prepares ahead
    /// exists.
    #[test]
    fn the_steps_of_lanes_come_in_groups() {
        assert_eq!([group(2, 4, &[2, 3]), group(2, 4, &[0, 2]), group(4, 4, &[1, 2])], [Some(vec![2, 3]), Some(vec![0, 2]), Some(vec![0, 1, 2, 3])]);
        assert!([group(2, 3, &[2]), group(2, 4, &[0, 1, 2]), group(4, 8, &[3, 4]), group(2, 3, &[])].iter().all(Option::is_none));
        assert_eq!((sets(2, 3), sets(2, 8), sets(4, 7)), (vec![0b11, 0b101, 0b110], vec![3, 3 << 2, 3 << 4, 3 << 6], vec![15]));
        for (lanes, n) in (2..=16).flat_map(|l| [1, 2, 4, 8, 16].map(|n| (l, n))).filter(|(l, n)| n <= l) {
            assert!(sets(n, lanes).iter().all(|s: &u64| s.count_ones() as usize == n && s >> lanes == 0));
        }
        assert_eq!(wanted_steps(4, 8, 8)[..CORE_STEPS + 1], [(2, 1, 1), (2, 4, 1), (2, 1, 4), (2, 4, 2), (2, 2, 4)]);
        assert!(wanted_steps(4, 8, 8).ends_with(&[(4, 1, 1), (4, 4, 1), (4, 1, 4), (4, 4, 2)]));
        assert_eq!([1, 2, 3, 5, 9].map(|need| lanes_chunks(need, 12)), [2, 2, 4, 8, 12]);
        assert_eq!((lanes_chunks(1, 1), lanes_chunks(12, 12)), (1, 12));
        assert_eq!(wanted_steps(2, 1, 1), [(1, 1, 1), (1, 2, 1)]);
        for lanes in 2..=16 {
            let all = wanted_steps(lanes, 8, 1);
            assert!(all.iter().all(|&(_, n, t)| n == 1 || shared_shapes(lanes, 8).any(|s| s == (n, t))), "{lanes}: {all:?}");
            assert_eq!(all.len(), 4 + shared_shapes(lanes, 8).count());
        }
    }

    #[test]
    fn a_tile_is_as_wide_as_an_expert_pass() {
        for (want, left, widest, room) in [((174, 256), 174, 256, 9000), ((256, 256), 4270, 256, 9000), ((128, 128), 174, 256, 200), ((1, 1), 1, 256, 1), ((1, 1), 3, 4, 7)] {
            assert_eq!(tile_at(left, room, &|w| w <= widest), want);
        }
        for left in 1..600 {
            for widest in [1, 4, 64, 256] {
                for room in [left, left + 1, left + 700] {
                    let (rows, t) = tile_at(left, room, &|w| w <= widest);
                    assert!((1..=t).contains(&rows) && rows <= left && t <= widest && t <= room && pieces::WIDTHS.contains(&t));
                }
            }
        }
    }

    /// The words the host moves at a step lie together, each lane's behind one another, and no buffer
    /// is lost.
    #[test]
    fn the_words_of_a_step_lie_together_and_no_buffer_is_lost() {
        let d = mini_routed(MAX_TILE);
        let names = ["A0_kcache", "cursor", "ids", "mt_anchor", "mt_ctl", "mt_fidx", "s0_cursor", "s0_ids", "s1_cursor", "s1_ids", "tokens", "w_embed"];
        let plan: BTreeMap<String, u64> = names.iter().enumerate().map(|(i, &n)| (n.into(), i as u64)).collect();
        let order = placed(&d, &plan);
        let first: Vec<_> = order.iter().take(10).map(|p| p.0).collect();
        assert_eq!((&first[..6], &first[6..]), (&HOST_WORDS[..], &["s0_ids", "s0_cursor", "s1_ids", "s1_cursor"][..]));
        assert_eq!(order.iter().copied().collect::<BTreeMap<_, _>>(), plan.iter().map(|(n, &b)| (n.as_str(), b)).collect());
    }

    #[test]
    fn a_buffer_names_its_place() {
        for (place, prefix) in [(Place::Lane(12), "s12_"), (Place::Shelf(3), "park3_")] {
            assert_eq!(place.name("A7_kring"), format!("{prefix}A7_kring"));
            assert_eq!(of(&place.name("A7_kring")), (Some(place), "A7_kring"));
        }
        for name in ["scores", "A7_scores", "s_x", "tau", "park", &kept_name(3)] {
            assert_eq!(of(name), (None, name));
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

    /// The image encoder's bytes are part of what a load reserves and reports, and a load too large with
    /// them alone gets narrower tiles or says so.
    // TODO(proof #1217): a plan with images and its serving bytes fit the budget together.
    #[test]
    fn a_plan_counts_the_image_encoder() {
        let d = mini_routed(MAX_TILE);
        let vision = [700 << 20, 100 << 20, 500 << 20];
        let of = |budget, vision, least| fit_lanes(&d, 4 * IK_CHUNK, budget, 1, LaneKeep::default(), TapRows::default(), vision, least);
        let plain = of(94 << 30, [0; 3], MIN_TILE).unwrap();
        let shown = of(94 << 30, vision, MIN_TILE).unwrap();
        assert_eq!((shown.tile, &shown.buffers), (plain.tile, &plain.buffers));
        assert_eq!(shown.total().unwrap() - plain.total().unwrap(), vision[0] + vision[1]);
        let need = plain.serving_bytes().unwrap();
        assert!(of(need, [0; 3], MAX_TILE).is_ok());
        let why = of(need, vision, MAX_TILE).unwrap_err();
        assert!(why.contains(&format!("{} for images (--vision-max-patches)", vision[0] + vision[1])), "{why}");
        assert!(of(need, vision, MIN_TILE).is_ok_and(|p| p.tile < MAX_TILE && p.serving_bytes().unwrap() <= need));
        // the encoder works in the prompt scratch, which grows only where that is smaller
        assert_eq!(shown.scratch, plain.scratch);
        let work = plain.scratch + 1;
        assert_eq!(of(94 << 30, [1, 1, work], MIN_TILE).unwrap().scratch, up(work).unwrap());
    }

    /// Whichever step, block or context of the drafter a load runs, wherever a request stands, its
    /// intermediates fit the scratch, with the narrowest prompt tiles too.
    #[test]
    fn every_step_fits_the_scratch_of_its_load() {
        use crate::engine::inkling2::direct::draft::{self, tests::drafting};
        for (fp8, max_ctx, lanes) in [(true, 262_144, 1), (false, 1_048_576, 1), (true, 262_144, 4), (true, 65_536, 16), (false, 16_384, 2)] {
            let d = drafting(fp8);
            let p = build_lanes(&d, max_ctx, MIN_TILE, lanes, LaneKeep::default()).unwrap();
            let g = draft::geom(&d, max_ctx, MIN_TILE).unwrap().unwrap();
            let most = chunks(&d, max_ctx);
            let fits = |l: lower::Lowered, what: &dyn Fn() -> String| {
                let need = bind::scratch(&l).unwrap().1;
                assert!(need <= p.scratch, "fp8 {fp8}, {lanes} x {max_ctx}: {} needs {need} of {}", what(), p.scratch);
                need
            };
            let (mut own, mut shared, mut first) = (0, 0, 0);
            let lengths: std::collections::BTreeSet<u64> = (1..=most).flat_map(|n| [crate::engine::inkling2::step_bucket(n, most), if lanes > 1 { lanes_chunks(n, most) } else { 1 }]).collect();
            for &nch in &lengths {
                for t in lane_rows(&d) {
                    let need = fits(draft::step(&g, &d, &p, nch, t).unwrap(), &|| format!("a step of {t} rows over {nch} chunks"));
                    (own, first) = (own.max(need), if (nch, t) == (most, 8) { need } else { first });
                    if t > 1 {
                        fits(draft::block(&g, nch, t, 1).unwrap(), &|| format!("a block for {t} rows over {nch} chunks"));
                    }
                }
                for (n, t) in shared_shapes(lanes, 8).filter(|_| lanes > 1 && lanes_chunks(nch, most) == nch) {
                    shared = shared.max(fits(lanes_lower(&d, &p, nch, t, n).unwrap(), &|| format!("a step of {n} x {t} rows over {nch} chunks")));
                    if t > 1 {
                        fits(draft::block(&g, nch, t, n).unwrap(), &|| format!("a block for {n} x {t} rows over {nch} chunks"));
                    }
                }
            }
            for t in lane_rows(&d) {
                fits(draft::context(&g, t).unwrap(), &|| format!("a context of {t} rows"));
            }
            assert_eq!(p.steps, own.max(shared));
            eprintln!("fp8 {fp8}, {lanes} x {max_ctx}: a lane's steps need {own} (the largest one {first}), shared ones {shared}, plan {}", p.scratch);
        }
    }

    /// The head's arg-max lands in the buffer the host reads, not in the graph's scratch.
    #[test]
    fn the_prompt_head_writes_the_readout() {
        let d = mini_routed(MAX_TILE);
        let l = lower::lower_with(&build_head_graph_ir(&d, &[]), &prompt_scratch).unwrap();
        let b = l.buffers.iter().find(|b| b.name == READOUT).expect("the head names its readout");
        assert!(b.persistent);
        assert!(l.buffers.iter().any(|b| b.name == "logits" && !b.persistent));
    }

    /// A tensor another graph of the load reads from its buffer is no scratch of the one that writes it.
    #[test]
    fn scratch_with_the_name_of_a_buffer_is_refused() {
        let l = lower::lower_with(&build_head_graph_ir(&mini_routed(MAX_TILE), &[]), &prompt_scratch).unwrap();
        let mut arena = g2cf_exec::arena::Arena::hbm(0x1001_6000_0000_0000, 8 << 30).unwrap();
        let mut span = |bytes: u64| arena.persistent(up(bytes).unwrap(), bind::ALIGN).unwrap();
        let area = span(bind::scratch(&l).unwrap().1);
        let mut names: std::collections::BTreeMap<_, _> = l.buffers.iter().filter(|b| b.persistent).map(|b| (b.name.clone(), span(b.bytes))).collect();
        assert_eq!(bind::spans(&l, &names, area).unwrap().len(), l.buffers.len());
        let logits = l.buffers.iter().find(|b| b.name == "logits").unwrap();
        names.insert("logits".into(), span(logits.bytes));
        assert!(bind::spans(&l, &names, area).unwrap_err().contains("logits has a buffer"));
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
        eprintln!("weights {} -> {}, acts {} -> {}, steps {} -> {}, scratch {} -> {}", bf.weights, fp.weights, bf.acts, fp.acts, bf.steps, fp.steps, bf.scratch, fp.scratch);
        // (what a step keeps between its graphs has no codes in it; its scratch does)
        assert_eq!((bf.kv, bf.rings, bf.acts), (fp.kv, fp.rings, fp.acts));
        assert!(fp.steps <= bf.steps && fp.scratch <= bf.scratch);
    }

    /// Every position of a context reads its prompt in tiles whose scores a kernel can address and
    /// whose application graph the plan's scratch counted; short contexts keep the full tile.
    #[test]
    fn prompt_tiles_narrow_only_where_the_scores_would_not_be_addressable() {
        for max_ctx in [IK_CHUNK, 64 * IK_CHUNK, 256 * IK_CHUNK] {
            let d = mini_routed(MAX_TILE);
            let bucket = |end: u64| crate::engine::inkling2::step_bucket(end.div_ceil(d.chunk), chunks(&d, max_ctx));
            let mut last = MAX_TILE;
            for pos in (0..max_ctx).step_by(1024) {
                let t = next_tile(&d, MAX_TILE, max_ctx, pos, u64::MAX, &bucket).1;
                assert!(t >= MIN_TILE && t <= last, "{t} rows at {pos}");
                assert!(d.gq * t * d.nkv * d.chunk * bucket(pos + t) <= i32::MAX as u64);
                last = t;
            }
            assert_eq!(next_tile(&d, MAX_TILE, max_ctx, 0, u64::MAX, &bucket).1, MAX_TILE);
            // The scores of the deepest tile fit, and those of one twice as tall would not.
            assert!(last == MAX_TILE || d.gq * 2 * last * d.nkv * d.chunk * chunks(&d, max_ctx) > i32::MAX as u64);
        }
    }

    /// Every tile a prompt can ask for, whatever is left of it and however wide a lane may read, is one the plan
    /// counted, in a load whose widest tiles attend page by page too: there a tile of half their rows may read
    /// fewer chunks than they do. (A rest of 512 rows behind 184,832 once ran as one of 512 that was not planned.)
    #[test]
    fn every_tile_of_a_prompt_is_a_planned_one() {
        for (pages, paged) in [(64, MAX_TILE), (64, 0), (8, MAX_TILE), (256, 0)] {
            let d = IkDims { paged, ..mini_routed(MAX_TILE) };
            let max_ctx = pages * IK_CHUNK;
            let shapes: std::collections::BTreeSet<_> = prompt_shapes(&d, MAX_TILE, max_ctx).into_iter().collect();
            let bucket = |end: u64| crate::engine::inkling2::step_bucket(end.div_ceil(d.chunk), chunks(&d, max_ctx));
            let mut paged_late = 0;
            for pos in (0..max_ctx).step_by(8).filter(|p| p % 512 == 0 || p % 5_000 < 8) {
                for left in [1, 7, 100, 256, 257, 300, 511, 512, 513, 1023, 1024, 5000] {
                    for tile in [MAX_TILE, MAX_TILE / 2] {
                        let (rows, t) = next_tile(&d, tile, max_ctx, pos, left.min(max_ctx - pos), &bucket);
                        let nch = bucket(pos + t);
                        assert!(1 <= rows && rows <= t && rows <= left && t <= tile && pos + t <= max_ctx);
                        assert!(nch <= tile_chunks(&d, t, max_ctx) && (d.pages(t, nch) || shapes.iter().any(|&(w, n)| !d.pages(w, n) && w >= t && n >= nch)), "{t} rows over {nch} chunks at {pos}, {left} left");
                        paged_late += u64::from(d.pages(t, nch) && rows <= 512 && nch > 42);
                    }
                }
            }
            assert_eq!(paged_late > 0, paged > 0 && pages > 42);
            assert_eq!(next_tile(&d, MAX_TILE, max_ctx, 0, u64::MAX, &bucket), (MAX_TILE, MAX_TILE));
        }
    }

    #[test]
    fn the_memory_report_adds_up_to_the_serving_bytes() {
        let d = mini_routed(MAX_TILE);
        let p = build(&d, 4 * IK_CHUNK, MAX_TILE).unwrap();
        let (r, total) = p.mem_report(&d, &Kept::default()).unwrap();
        assert_eq!(total, p.serving_bytes().unwrap());
        assert!(r.matches_plan(total));
        let t = r.totals();
        assert_eq!((t[0], t[1], t[2], t[3]), (p.weights, p.kv, p.rings, p.scratch));
        assert!(t[4] >= p.acts + p.code);
    }

    #[test]
    fn the_routed_report_matches_the_open_with_private_storage_beside_data() {
        let d = mini_routed(MAX_TILE);
        for more in [0, session_size::MORE_COMMANDS] {
            let mut p = build(&d, 4 * IK_CHUNK, MAX_TILE).unwrap();
            p.more_commands = more;
            p.taps.bytes = 8192;
            let kept = Kept { slots: 1, slots_bytes: 4096, park: None };
            let arena = p.total().unwrap() + kept.slots_bytes + p.taps.bytes;
            let config = session_size::config(p.session_arena(kept.bytes()).unwrap(), true, more).unwrap();
            let open = session_size::reserved(config, session_size::profile(true, more > 0)).unwrap();
            let (report, total) = p.mem_report(&d, &kept).unwrap();
            assert_eq!(open.data, arena + (64 << 20));
            assert_eq!(open.compact, 3 << 20);
            assert_eq!(open.need.hbm_shared, (128 << 20) + more);
            assert!(report.matches_plan(total) && total == session_size::bytes(&open));
        }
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
