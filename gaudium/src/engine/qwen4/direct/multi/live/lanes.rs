//! Several lanes of the block verifier's target at K=0.
//!
//! The prompt tiles of the one-lane load read every prompt on that load's own caches, the staging
//! of [`direct_lanes`]; a batched step of one row a lane decodes. Both run on one copy of the
//! weights: the step's model layout puts what the two have in common where the one-lane load has it
//! and the lanes' own caches and states behind it ([`RowsPlan::beside`]).
//!
//! - **State.** A prompt tile leaves the staging's state on side 0 at slot 0 (`settle`), whatever
//!   its rows, and the state of the chunk of the next row in the slot of that chunk ([`chunk`]). From
//!   there it goes to the side of the lane's pair the next step reads, or, when another lane's prompt
//!   comes first, to a place of the lane's own that no step writes.
//! - **Kept positions** are that same state in one of the lane's slots, every 64 rows as on one
//!   lane, and a prompt starts from a slot of zeros.
//! - **Idle lanes** write a row behind the ones they keep (`parked`).
//!
//! With a drafter each lane has a copy of all that lies behind the weights of a one-lane load
//! ([`Apart`]). Lanes that write together share a verify step of the same number of rows each; one
//! that writes alone takes a one-lane load's steps, bound to its copy, as far as the command pages
//! hold them for every lane.
mod readouts;

pub(crate) use readouts::plan as readers;
use super::*;
use crate::engine::{
    direct_batch_pick::{HostRows, Lane as ServerLane},
    direct_files::{Contents, Files},
    direct_host::{self, Copies, HostSide, LaneRows},
    direct_batch_worker::{request_widths, BatchLaneAdmit, LaneServer, Reply as Answered, Serve, Stepped},
    direct_beside::Beside,
    direct_lanes::{self, Ask, LaneEngine, LaneLoop, LaneStage, Refused, StagePairs, Stride, Verified},
    direct_image::ImageLimits,
    direct_owner::{self, LaneViews},
    direct_vit::{qwen_vl::QwenVision, room::Running},
    insight::direct::{lanes::{LaneEvent, LaneTaps, StepPlanes}, VerifiedArcs},
    lane_reuse::Kept,
    qwen3::{direct::image::{Images, Pictures}, prefix_cache::{ImageId, PrefixStats}},
    qwen4::KV_CHUNK,
    EngineConfig, GenParams,
};
use crate::engine::qwen4::direct::{decode::vision_site, planner::{Layout, Parts, RING}};
use crate::engine::qwen3::spec::{LaneShare, SharedWidth};
use super::{confidence::Expected, kept::{store_key, SAVED_GRID}};
use crate::prompt_store::{Key, Store};
use crate::verified::{q4_pair_slot, HbmCat};
use crate::vision::{PreparedImage, VisionReport, VisionSpec};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Chunks the caches of a lane move in, at most: a chunk has programs of its own for every lane.
const CHUNKS: u64 = 16;

/// How the lanes of a load decode.
enum Decode {
    /// In one step of a row a lane, whose layout stands on that of the prompt programs.
    Together(Box<RowsPlan>),
    /// In verify steps of all lanes, or of one on the same caches.
    Apart(Apart),
}

/// Lanes that draft. Behind the one-lane layout lies the own part of the staging's drafter,
/// then lane by lane a copy of all behind the layout's weights with a drafter's own part.
struct Apart {
    max_ctx: u64,
    /// Parts for lanes: as many as a shared step has.
    slots: usize,
    /// Bytes of the drafter: its weights, the own part of one lane, what the lanes share.
    drafter: [u64; 3],
    /// The verify steps the lanes share, on the caches of all ([`RowsPlan::build_shared_ctx`]).
    shared: Vec<RowsPlan>,
}

impl Apart {
    /// Where the part of lane `lane` starts.
    // TODO(rusty-bends-overhaul): the parts of two lanes, the staging and the places are disjoint.
    fn at(&self, one: &Layout, lane: usize) -> u64 {
        one.bytes() + self.drafter[1] + lane as u64 * (one.own_bytes() + self.drafter[1])
    }

    /// The own part of a lane and that of its drafter.
    fn lane(&self, one: &Layout, model: Span, lane: usize) -> Result<[Span; 2]> {
        let at = self.at(one, lane);
        Ok([model.subspan(at, one.own_bytes())?, model.subspan(at + one.own_bytes(), self.drafter[1])?])
    }

    /// The own parts of all lanes, each without that of its drafter.
    fn parts(&self, one: &Layout, model: Span) -> Result<Parts> {
        let bytes = self.at(one, self.slots) - self.drafter[1] - self.at(one, 0);
        Ok(Parts::new(model.subspan(self.at(one, 0), bytes)?, self.slots as u64, one.own_bytes())?)
    }

    /// The own part of the staging's drafter.
    fn staging(&self, one: &Layout, model: Span) -> Result<Span> {
        Ok(model.subspan(one.bytes(), self.drafter[1])?)
    }
}

/// How the lanes of a load decode, and the places beside their caches.
pub(in crate::engine::qwen4::direct) struct LanePlan {
    decode: Decode,
    lanes: usize,
    /// Prompt positions each lane keeps.
    slots: u64,
    /// Bytes of the state behind a prompt.
    state: u64,
}

impl LanePlan {
    fn new(step: RowsPlan, one: &Layout, lanes: usize, slots: u64) -> Result<Self> {
        Self::of(Decode::Together(Box::new(step.beside(one)?)), one, lanes, slots)
    }

    fn of(decode: Decode, one: &Layout, lanes: usize, slots: u64) -> Result<Self> {
        let mut plan = Self { decode, lanes, slots, state: 0 };
        plan.state = plan.lane_state(one, 0, false, 0)?.iter().map(|s| s.2.next_multiple_of(CACHE_LINE)).sum();
        Ok(plan)
    }

    /// The step all lanes take together.
    pub(super) fn step(&self) -> Option<&RowsPlan> {
        match &self.decode {
            Decode::Together(step) => Some(step),
            Decode::Apart(_) => None,
        }
    }

    /// Every step but those of the one-lane widths.
    pub(super) fn steps(&self) -> impl Iterator<Item = &RowsPlan> {
        self.step().into_iter().chain(self.apart().into_iter().flat_map(|a| &a.shared))
    }

    pub(super) fn steps_mut(&mut self) -> &mut [RowsPlan] {
        match &mut self.decode {
            Decode::Together(step) => std::slice::from_mut(step),
            Decode::Apart(apart) => &mut apart.shared,
        }
    }

    fn apart(&self) -> Option<&Apart> {
        match &self.decode {
            Decode::Together(_) => None,
            Decode::Apart(apart) => Some(apart),
        }
    }

    /// What the drafter takes outside the model buffer: its weights, and what the lanes share.
    pub(super) fn drafter(&self) -> [u64; 2] {
        self.apart().map_or([0; 2], |a| [a.drafter[0], a.drafter[2]])
    }

    fn max_ctx(&self) -> u64 {
        match &self.decode {
            Decode::Together(step) => step.max_ctx,
            Decode::Apart(apart) => apart.max_ctx,
        }
    }

    /// Bytes of the model buffer in front of the places.
    fn layout_bytes(&self, one: &Layout) -> u64 {
        match &self.decode {
            Decode::Together(step) => step.layout.bytes(),
            Decode::Apart(apart) => apart.at(one, apart.slots),
        }
    }

    /// The caches of the staging and of lane `lane` ([`Layout::lane_caches`]).
    fn lane_caches(&self, one: &Layout, lane: usize) -> Result<Vec<(u64, u64, u64)>> {
        Ok(match &self.decode {
            Decode::Together(step) => step.layout.lane_caches(one, lane)?,
            Decode::Apart(apart) => one.caches_by_kind().into_iter().map(|(at, n)| (at, apart.at(one, lane) + at - one.weights, n)).collect(),
        })
    }

    /// The state of the staging, and where a step of either parity of lane `lane` reads it
    /// ([`Layout::lane_state`]). `pending`: with the rows of the chunk that the next row lies in;
    /// `side`: that of the chunk ([`chunk`]).
    fn lane_state(&self, one: &Layout, lane: usize, pending: bool, side: usize) -> Result<Vec<(u64, [u64; 2], u64)>> {
        Ok(match &self.decode {
            Decode::Together(step) => step.layout.lane_state(one, lane, pending, side)?,
            Decode::Apart(apart) => {
                let part = apart.at(one, lane);
                let own = one.committed_state(pending, side).into_iter().map(|(at, n)| (at[0], at.map(|at| part + at - one.weights), n));
                own.chain([(one.bytes(), [part + one.own_bytes(); 2], apart.drafter[1])]).collect()
            }
        })
    }

    /// All that lane `lane` alone holds between two steps: its caches, its state for steps of either parity
    /// and what its drafter knows.
    // TODO(rusty-bends-overhaul): no byte of another lane, of the staging or of a kept position.
    fn own(&self, one: &Layout, model: Span, lane: usize) -> Result<Vec<Span>> {
        let mut all: BTreeMap<u64, u64> = self.lane_caches(one, lane)?.into_iter().map(|(_, at, n)| (at, n)).collect();
        // (the state of a chunk has a place for each side)
        for side in [0, 1] {
            all.extend(self.lane_state(one, lane, true, side)?.into_iter().flat_map(|(_, at, n)| at.map(|at| (at, n))));
        }
        all.into_iter().map(|(at, n)| Ok(model.subspan(at, n.next_multiple_of(CACHE_LINE))?)).collect()
    }

    /// The rows of the staging and what its drafter knows. (Its state is another one with every prompt.)
    fn staged(&self, one: &Layout, model: Span) -> Result<Vec<Span>> {
        let rows = model.subspan(one.weights, one.kv)?;
        Ok([rows].into_iter().chain(self.apart().map(|a| a.staging(one, model)).transpose()?).collect())
    }

    /// Places for a state: one a lane whose prompt is paused, its kept positions, and the zeros.
    fn places(&self) -> u64 {
        self.lanes as u64 * (1 + self.slots) + 1
    }

    /// Bytes of the model buffer: the layout, then the places.
    pub(super) fn model_bytes(&self, one: &Layout) -> u64 {
        self.layout_bytes(one) + self.places() * self.state
    }

    /// What the lanes add to the memory plan of the one-lane load laid out as `one`.
    // TODO(rusty-bends-overhaul): the lines add up to model_bytes() less the bytes of `one`.
    pub(super) fn lines(&self, one: &Layout) -> Vec<(HbmCat, &'static str, &'static str, u64)> {
        let kept = self.lanes as u64 * self.slots;
        let places = (self.places() - kept) * self.state;
        let [kv, recurrent, step_io, draft] = match &self.decode {
            Decode::Together(step) => {
                let all = &step.layout;
                [all.kv - one.kv, all.recurrent - one.recurrent, all.step_io - one.step_io, 0]
            }
            Decode::Apart(apart) => {
                let n = apart.slots as u64;
                [n * one.kv, n * one.recurrent, n * one.step_io, (n + 1) * apart.drafter[1]]
            }
        };
        let mut lines = vec![
            (HbmCat::CatKv, "lanes", "attention caches", kv),
            (HbmCat::CatCheckpoints, "lanes", "recurrent state", recurrent + places),
            (HbmCat::CatScratch, "lanes", "step I/O", step_io),
            (HbmCat::CatCheckpoints, "prefix cache", "the lanes' kept prompt positions", kept * self.state),
        ];
        if draft > 0 {
            lines.push((HbmCat::CatCheckpoints, "DFlash2", "context and block state of the lanes", draft));
        }
        lines
    }

    /// Rows of a chunk of the staged caches.
    // TODO(rusty-bends-overhaul): whole KV chunks, at most CHUNKS of them cover the context.
    fn chunk_rows(&self) -> u64 {
        (self.max_ctx() / KV_CHUNK).div_ceil(CHUNKS) * KV_CHUNK
    }

    /// The staging's state, with that of a chunk on side `side`, and its place number `n`. Prompts are
    /// paused and kept on multiples of 64 rows only, where no row of a chunk is pending.
    // TODO(rusty-bends-overhaul): no state goes to a place behind another row.
    fn place(&self, one: &Layout, model: Span, n: u64, side: usize) -> Result<Vec<(Span, Span)>> {
        if n >= self.places() {
            return Err("no such place for a state".into());
        }
        let mut at = self.layout_bytes(one) + n * self.state;
        self.lane_state(one, 0, false, side)?
            .into_iter()
            .map(|(from, _, bytes)| {
                let to = model.subspan(at, bytes)?;
                at += bytes.next_multiple_of(CACHE_LINE);
                Ok((model.subspan(from, bytes)?, to))
            })
            .collect()
    }

    /// The places of the kept positions, lane by lane, then the zeros: each from both sides of the
    /// chunks ([`kept_form`]).
    fn kept(&self, one: &Layout, model: Span) -> Result<Vec<Vec<(Span, Span)>>> {
        (self.lanes as u64..self.places()).flat_map(|n| [0, 1].map(|side| self.place(one, model, n, side))).collect()
    }

    /// Where lane `lane`'s kept prompts lie, for host memory: its own caches, and the state of each of
    /// its positions (whose bytes are the same from either side of the chunks).
    // TODO(rusty-bends-overhaul): a slot's spans are its place, all of it and nothing else.
    fn saved(&self, one: &Layout, model: Span, lane: usize, heads: u64) -> Result<LaneRows> {
        let caches: BTreeMap<u64, (u64, u64)> = self.lane_caches(one, lane)?.into_iter().map(|(from, to, n)| (from, (to, n))).collect();
        let place = |at: u64, bytes: u64| match caches.get(&at) {
            Some(&(to, n)) if n == bytes => Ok(model.subspan(to, n)?),
            _ => Err("a lane without one of the caches".into()),
        };
        let rows = super::kept::saved_rows_at(place, one, heads, self.max_ctx())?;
        let first = self.lanes as u64 + lane as u64 * self.slots;
        let slot = |n: u64| Ok(self.place(one, model, n, 0)?.into_iter().map(|p| p.1).collect());
        Ok(LaneRows { rows, first: vec![], slots: (first..first + self.slots).map(slot).collect::<Result<_>>()? })
    }

    /// What a file holds of a lane's prompt. (Its state is what the staging leaves behind a prompt tile,
    /// less than the one-lane load keeps, so those have files of their own.)
    // TODO(rusty-bends-overhaul): the same for any number of lanes and any context.
    fn contents(&self, one: &Layout, model: Span, heads: u64) -> Result<Contents> {
        let LaneRows { rows, slots, .. } = self.saved(one, model, 0, heads)?;
        let state = slots.into_iter().next().ok_or("a lane keeps no position")?;
        Ok(Contents { rows, group: SAVED_GRID, state, drafter: vec![] })
    }

    /// The slot of the zeros behind the kept positions.
    fn zeros(&self) -> usize {
        self.lanes * self.slots as usize
    }

    /// What moves between the staging and lane `lane`. The state's first forms are the lane's place
    /// from both sides of the chunks, the others the sides of its pairs ([`landing`]).
    fn pairs(&self, one: &Layout, model: Span, lane: usize) -> Result<StagePairs> {
        let at = |(a, b, bytes): (u64, u64, u64)| -> Result<(Span, Span)> { Ok((model.subspan(a, bytes)?, model.subspan(b, bytes)?)) };
        let landings = |i: usize, side: usize| -> Result<Vec<_>> { self.lane_state(one, lane, true, side)?.into_iter().map(|(a, to, n)| at((a, to[i], n))).collect() };
        let load = [0, 1].map(|side| self.place(one, model, lane as u64, side)).into_iter().collect::<Result<Vec<_>>>()?;
        let caches = self.lane_caches(one, lane)?;
        let (all, rows) = (self.max_ctx(), self.chunk_rows());
        let chunk = |from: u64| {
            let to = (from + rows).min(all);
            caches.iter().map(|&(a, b, bytes)| at((a + bytes / all * from, b + bytes / all * from, bytes / all * (to - from)))).collect()
        };
        if caches.iter().any(|c| !c.2.is_multiple_of(all)) {
            return Err("a cache without whole rows".into());
        }
        Ok(StagePairs {
            save: load.iter().cloned().map(Ok).chain([(0, 0), (0, 1), (1, 0), (1, 1)].map(|(i, side)| landings(i, side))).collect::<Result<_>>()?,
            load,
            chunks: (0..all).step_by(rows as usize).map(chunk).collect::<Result<_>>()?,
            spared: vec![],
            within: Some([model; 2]),
        })
    }
}

/// The side of the staging that has the state of the chunk of row `row`: chunks take turns.
fn chunk(row: usize) -> usize {
    row / RING as usize % 2
}

/// The form of [`LanePlan::pairs`] that puts the state behind `rows` rows where a step of parity `odd`
/// reads it.
// TODO(rusty-bends-overhaul): the side is the one the step's `cs_in` binds, and the chunk's the one the
// staging's last tile wrote.
fn landing(odd: bool, rows: usize) -> usize {
    2 + 2 * usize::from(q4_pair_slot(false, odd)) + chunk(rows)
}

/// The number in [`LanePlan::kept`] of the place `slot` for a state on side `side` of the chunks.
fn kept_form(slot: usize, side: usize) -> usize {
    2 * slot + side
}

/// The plans of `lanes` lanes of `ctx` positions without their kernels: the prompt widths, the step
/// and the memory, which may be more than the card has. `wide`: with a prompt tile above 64 rows, or not
/// at all. `drafter`: the bytes of one ([`speculate::Plans::memory`]), with which the lanes decode
/// apart. `taps`: the readers of the lanes ([`readers`]); `site`: where their images are encoded.
#[allow(clippy::too_many_arguments)]
fn plans(spec: &ModelSpec, lanes: u64, ctx: u64, wide: bool, slots: u64, drafter: Option<[u64; 3]>, taps: Option<&DirectPlan>, site: Option<&Site>) -> Result<(Vec<RowsPlan>, LanePlan, Memory)> {
    let width = super::super::batch::step_width_for_lanes(u32::try_from(lanes)?)?;
    if lanes < 2 {
        return Err("the lanes of a load are at least two".into());
    }
    let limit = hbm_limit()?;
    let mut widths = Widths::new(spec, ctx)?;
    let (own, tiles): (&[u64], &[u64]) = (if drafter.is_some() { &VERIFY } else { &[] }, if wide { &[32, 512] } else { &[32] });
    widths.ahead(&[RING].iter().chain(own).chain(tiles).map(|&t| (t, false)).collect::<Vec<_>>());
    let mut plans = vec![widths.plan((RING, false))?];
    let mut plan = match drafter {
        None => LanePlan::new(RowsPlan::build_batched_ctx(spec, width, ctx)?, &plans[0].layout, lanes as usize, slots)?,
        Some(drafter) => {
            for t in VERIFY {
                plans.push(widths.plan((t, false))?);
            }
            let shared = shared_rows(width).into_iter();
            let shared = shared.map(|t| RowsPlan::build_shared_ctx(spec, width, t, ctx, &plans[0].layout)).collect::<std::result::Result<_, _>>()?;
            LanePlan::of(Decode::Apart(Apart { max_ctx: ctx, slots: width as usize, drafter, shared }), &plans[0].layout, lanes as usize, slots)?
        }
    };
    // The steps of the lanes add in the order of the prompt tiles only where their groups fit.
    let grouped = groups::room(&mut plan.steps_mut().iter_mut().chain(plans.iter_mut().filter(|p| !prompt_only(p.rows))).collect::<Vec<_>>())?;
    let with = |plans: &[RowsPlan], arena, scratch| Memory::of(spec, Path::new(""), None, plans, taps, site, 0, Default::default(), arena, Some(&plan), scratch, 0);
    let memory = |plans: &[RowsPlan], arena| with(plans, arena, 0);
    let least = memory(&plans, ARENAS[1])?;
    if least.planned() > limit {
        // (counting the routes of a step lowers all of it; the caller refuses this plan by its size)
        return Ok((plans, plan, least));
    }
    let step_routes = plan.steps().map(route_bytes).sum::<Result<u64>>()?;
    let fits = |arena| {
        move |plans: &[RowsPlan]| {
            let routes = plans.iter().map(route_bytes).sum::<Result<u64>>()? + step_routes;
            Ok(routes <= ROUTE_ARENA && memory(plans, arena)?.planned() <= limit)
        }
    };
    widen(&mut widths, &mut plans, &[&[32]], fits(ARENAS[1]))?;
    if wide {
        widen(&mut widths, &mut plans, &[&WIDE], fits(ARENAS[0]))?;
        if !plans.iter().any(|p| p.prompt_only) {
            return Err(crate::engine::direct_hbm::no_room("no room for a prompt tile above 64 rows").into());
        }
    }
    let arena = command_arena(true, limit, |arena| Ok(memory(&plans, arena)?.planned()))?;
    // TODO(rusty-bends-overhaul): room for the groups never takes a load past the limit.
    let roomy = with(&plans, arena, grouped)?;
    let memory = if roomy.planned() <= limit { Memory { ordered: true, ..roomy } } else { memory(&plans, arena)? };
    Ok((plans, plan, memory))
}

/// What a request to the lanes of `cfg` may show.
pub(crate) fn image_input(cfg: &EngineConfig) -> Answered<Option<VisionSpec>> {
    Ok(vision_site(cfg, &crate::engine::model_spec(&cfg.model_dir)?)?.map(|(vs, _)| vs))
}

/// The checkpoint in the weight formats of `cfg`, and what converts them.
fn model_spec(cfg: &EngineConfig) -> Answered<(ModelSpec, packed::Fp8Source)> {
    let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
    spec.moe_routed = true;
    let fp8 = super::super::super::decode::direct_precision(cfg, &mut spec, None).map_err(|e| e.to_string())?;
    Ok((spec, fp8))
}

/// Rows of the steps of a lane that drafts, and the drafts they verify.
const VERIFY: [u64; 4] = [1, 2, 4, 8];
/// The same steps in the order they are loaded while the command pages last ([`order`]). Beside eight
/// lanes one or two fit: 4 rows, which write more tokens a second than 8 for a lane alone that drafts, and
/// for one that does not where the 1 row it needs finds no room.
pub(super) const OWN: [u64; 4] = [4, 1, 8, 2];
/// Rows of each lane in the steps the lanes share. A lane at K=0, and one at the end of its context,
/// has a row in the first.
const SHARED: [u64; 3] = [1, 2, 4];
/// Those that fit when a step has `slots` lanes.
fn shared_rows(slots: u64) -> Vec<u64> {
    SHARED.into_iter().filter(|t| slots * t <= RING).collect()
}
pub(in crate::engine::qwen4::direct) const DRAFTS: [u64; 3] = [1, 3, 7];

/// Rows a lane wants of its next verify step. `drafts`: the drafter's, the last token first (empty: it
/// has not run behind this row yet, and the step that lets it repeats the token); `best`: the rows it
/// holds worth verifying; `widths`: the drafts the request may have; `left`: the tokens it still takes.
// TODO(rusty-bends-overhaul): 1, 2, 4 or 8 rows, and one of a request that may have no drafts.
fn wanted(drafts: &[i32], best: usize, widths: &[u64], left: usize) -> Result<usize> {
    let most = allowed(drafts, best, widths, left);
    if !VERIFY.contains(&(most as u64)) {
        return Err(format!("no verify step of {most} rows").into());
    }
    Ok(most)
}

/// Refuses a request the lanes cannot serve as it asks; the other lanes go on.
fn admitted(prompt: &[u32], p: &GenParams, max_ctx: usize) -> std::result::Result<(), Refused> {
    let prompt: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    super::super::batch::validate_lane(&prompt, p, max_ctx).map_err(|e| Refused(e.to_string()))
}

/// The drafts the steps of a load verify, from the rows each has of a lane: the steps its lanes share,
/// and those of one that writes alone. None: nothing drafts.
// TODO(rusty-bends-overhaul): exactly the loaded steps of more than one row, each once.
fn drafts_of(shared: &[u64], own: &[u64]) -> Vec<u64> {
    DRAFTS.into_iter().filter(|k| shared.iter().chain(own).any(|t| *t == k + 1)).collect()
}

/// How the replies of lanes that verify these drafts are named (`None`: they do not draft).
fn drafting(drafts: &[u64]) -> Option<&'static str> {
    Some(match drafts {
        [1, 3, 7] => "dflash2 K=1,3,7 Direct-SCAL lanes",
        [1, 3] => "dflash2 K=1,3 Direct-SCAL lanes",
        [1, 7] => "dflash2 K=1,7 Direct-SCAL lanes",
        [3, 7] => "dflash2 K=3,7 Direct-SCAL lanes",
        [1] => "dflash2 K=1 Direct-SCAL lanes",
        [3] => "dflash2 K=3 Direct-SCAL lanes",
        [7] => "dflash2 K=7 Direct-SCAL lanes",
        _ => return None,
    })
}

/// The rows of a lane's next step, if `best` of them hold drafts worth verifying.
fn allowed(drafts: &[i32], best: usize, widths: &[u64], left: usize) -> usize {
    match widths {
        [] => 1,
        // (one token more needs no drafts)
        _ if left < 2 => 1,
        &[k] => k as usize + 1,
        _ if drafts.is_empty() => 2,
        _ => best,
    }
}

/// The rows a lane verifies when it may have `t`: its last token, then drafts.
// TODO(rusty-bends-overhaul): they start with the last token and are no more than `t`.
fn verify_block(last: i32, drafts: &[i32], widths: &[u64], left: usize, t: usize) -> Result<Vec<i32>> {
    let most = allowed(drafts, t, widths, left).min(t);
    if most == 1 {
        return Ok(vec![last]);
    }
    if drafts.is_empty() {
        return Ok(vec![last; most]);
    }
    if drafts.first() != Some(&last) || drafts.len() < most {
        return Err("drafts behind another token".into());
    }
    Ok(drafts[..most].to_vec())
}

/// Which of the steps of `rows` rows a lane takes when `want` are wanted and `room` are left: the
/// narrowest that has them all, or else the widest.
// TODO(rusty-bends-overhaul): the step ends inside the context.
fn fitting(rows: impl Iterator<Item = usize> + Clone, want: usize, room: usize) -> Option<usize> {
    let rows = rows.filter(|&t| t <= room);
    rows.clone().filter(|&t| t >= want).min().or(rows.max())
}

/// What a lane may have in a step that lanes share, and the rows that step must have at least.
/// `expected`: what its drafter promises.
// TODO(rusty-bends-overhaul): a lane without drafts has one row, one whose request named their number
// has all of them, and the step of one that drafts has two rows, which its drafter runs behind.
fn share(drafts: &[i32], expected: &Expected, widths: &[u64], left: usize) -> (LaneShare, usize) {
    match allowed(drafts, expected.len(), widths, left) {
        1 => (LaneShare { least: 1, tokens: vec![1.] }, 1),
        // (its drafter has not run yet: a second row would repeat the first)
        2 if drafts.is_empty() => (LaneShare { least: 1, tokens: vec![1.] }, 2),
        most => {
            let named = widths.len() == 1;
            let tokens = if drafts.is_empty() { vec![1.; most] } else { expected[..most.min(expected.len())].to_vec() };
            (LaneShare { least: if named { most } else { 1 }, tokens }, if named { most } else { 2 })
        }
    }
}

/// The steps of `rows` rows a lane that have the `need` some lane needs and no more than `room`. The
/// drafters run behind a step of more than one row: where nobody drafts it is that.
// TODO(rusty-bends-overhaul): every option has the rows each lane needs and ends inside the context.
fn options(rows: impl Iterator<Item = usize>, need: usize, room: usize) -> Vec<usize> {
    rows.filter(|&t| t >= need && t <= room && (need > 1 || t == 1)).collect()
}

/// The bytes of the drafter of `cfg` at its context (`None`: it has none).
fn drafter_bytes(cfg: &EngineConfig, spec: &ModelSpec) -> Result<Option<[u64; 3]>> {
    let Some(dir) = drafter_dir(cfg) else { return Ok(None) };
    let widths = [RING, 2, 4, 8].map(|t| (t, false));
    let mut own = Widths::new(spec, cfg.max_ctx)?;
    own.ahead(&widths);
    let targets = widths.into_iter().map(|w| own.plan(w)).collect::<std::result::Result<Vec<_>, _>>()?;
    let width = super::super::batch::step_width_for_lanes(u32::try_from(cfg.lanes)?)?;
    Ok(Some(speculate::Plans::create(dir, &cfg.kernels_dir, spec, &targets)?.memory_of_lanes(width, &shared_rows(width))))
}

fn drafter_dir(cfg: &EngineConfig) -> Option<&Path> {
    cfg.spec.as_ref().and_then(crate::engine::qwen3::spec::SpecConfig::draft_model)
}

/// `cfg` with what its lanes have room for beside their context ([`direct_lanes::lanes_config`]),
/// the memory plan with it and what that has beside the context. `profile`: whether the load has a
/// staged NIC profile.
fn planned(cfg: &EngineConfig, spec: &ModelSpec, profile: bool) -> Answered<(EngineConfig, Memory, Beside)> {
    // (a shorter context needs no larger drafter)
    let drafter = drafter_bytes(cfg, spec).map_err(|e| e.to_string())?;
    let taps = readers(cfg, spec, profile)?;
    let site = vision_site(cfg, spec)?.map(|(_, site)| site);
    let of = |c: &EngineConfig| {
        plans(spec, c.lanes, c.max_ctx, c.direct_tall == Some(true), c.prefix_slots, drafter, taps.as_ref(), site.as_ref()).map_err(|e| e.to_string())
    };
    let kept = super::super::super::decode::prefix_slots(cfg);
    let wide = super::super::super::wide_prompt::reads_wide(spec);
    let got = direct_lanes::lanes_config(cfg, hbm_limit()?, kept, wide, |c| Ok(of(c)?.2.planned()))?;
    let (plans, _, memory) = of(&got)?;
    let tiles: Vec<u64> = plans.iter().filter(|p| p.prompt_only).map(|p| p.rows).collect();
    let asked = EngineConfig { prefix_slots: kept, ..cfg.clone() };
    let mut beside = Beside::of(&asked, &got, wide, &tiles, &memory.report);
    beside.ordered = memory.ordered;
    beside.short |= wide && (!beside.ordered || !tiles.contains(&WIDE[0]));
    Ok((got, memory, beside))
}

/// The prompt tiles above 64 rows the lanes may have, the first that fits.
const WIDE: [u64; 3] = [512, 256, 128];

/// The memory plan of the lanes of `cfg` and its total. `profile`: whether the load has a staged NIC
/// profile.
fn plan_report(cfg: &EngineConfig, spec: &ModelSpec, profile: bool) -> Answered<(MemReport, u64)> {
    let (_, memory, _) = planned(cfg, spec, profile)?;
    Ok((memory.report.clone(), memory.planned()))
}

/// The bytes of [`plan_report`], and what the lanes have beside their context.
pub(crate) fn serving_lanes(cfg: &EngineConfig, spec: &ModelSpec, profile: bool) -> Answered<(u64, Beside)> {
    let (_, memory, beside) = planned(cfg, spec, profile)?;
    Ok((memory.planned(), beside))
}

impl Setup {
    /// The load of [`plans`], with its kernels from `pins`. Its prompt tiles always commit their
    /// state: a step of one row a lane has nothing to replay.
    fn lanes(spec: &ModelSpec, pins: &Path, cfg: &EngineConfig, taps: Option<&DirectPlan>, site: Option<&Site>) -> Result<Self> {
        let (mut plans, mut plan, Memory { scratch, config, report, .. }) =
            plans(spec, cfg.lanes, cfg.max_ctx, cfg.direct_tall == Some(true), cfg.prefix_slots, drafter_bytes(cfg, spec)?, taps, site)?;
        let (in_place, libraries) = kernels(&mut plans, Some(&mut plan), pins, true, scratch, None)?;
        let steps = plan.steps().map(|step| proof(step, pins, false)).collect::<Result<_>>()?;
        let draft = drafter_dir(cfg).map(|dir| speculate::Plans::create(dir, pins, spec, &plans)).transpose()?;
        let bytes = |a: &Apart| draft.as_ref().map(|d| d.memory_of_lanes(a.slots as u64, &shared_rows(a.slots as u64)));
        if draft.is_some() != plan.apart().is_some() || plan.apart().is_some_and(|a| bytes(a) != Some(a.drafter)) {
            return Err("the drafter of the lanes differs from its plan".into());
        }
        Ok(Self {
            plans,
            libraries,
            draft,
            shortlist: None,
            scratch,
            prefill_commit: true,
            in_place,
            room: 0,
            kept: [0; 2],
            parked: Default::default(),
            // (a block of several wide tiles is one lane's: never measured with more)
            block: None,
            lanes: Some((plan, steps)),
            steer_rows: 0,
            config,
            report,
        })
    }
}

/// The next tile of a lane's prompt from row `pos` and the prompt rows in it: the one a one-lane load
/// reads ([`request::prompt_block`]), but the last rows of a prompt take a padded tile that commits
/// its state, never one of 8 rows, which leaves its rows to replay.
// TODO(rusty-bends-overhaul): every tile commits, starts on a multiple of 64 and ends there or at
// the prompt's end, and none runs past the context.
fn lane_block(prompt: &[i32], pos: usize, limit: usize, widths: &[usize], keep: Option<usize>, edge: usize) -> Result<(Vec<i32>, usize)> {
    let left = prompt.len().checked_sub(pos).filter(|&n| n > 0).ok_or("a prompt tile behind its prompt")?;
    if !pos.is_multiple_of(RING as usize) {
        return Err(format!("a lane's prompt tile starts at row {pos}").into());
    }
    if left <= RING as usize {
        let t = widths.iter().copied().filter(|&t| t >= left).min().ok_or("no prompt tile for the last rows")?;
        let mut block = prompt[pos..].to_vec();
        block.resize(t, block[left - 1]);
        return if pos + t <= limit { Ok((block, left)) } else { Err("Direct prompt tile exceeds context".into()) };
    }
    request::prompt_block(prompt, pos, limit, widths, true, keep.filter(|&at| at < prompt.len()), edge)
}

/// Where the row the next picks come from lies.
#[derive(Clone, Copy)]
enum Row {
    /// Of every lane, in the last step's output at this parity.
    Step(bool),
    /// Of one lane alone: row `row` of its last prompt tile of `t` rows, and its greedy token.
    Prompt { lane: usize, t: usize, row: usize, token: i32 },
}

/// What the lanes decode with.
enum Decoder<'b> {
    /// A step of a row a lane.
    Together(Pair<'b>),
    /// Verify steps of their own, with the drafter, and those the lanes share.
    Apart(Vec<Turn<'b>>, Shared<'b>),
}

/// The steps the lanes take together, and the drafters behind them.
struct Shared<'b> {
    steps: Vec<Pair<'b>>,
    drafts: Vec<speculate::Joint>,
}

/// The verify steps and the drafter of one lane, and where it stands.
struct Turn<'b> {
    pairs: Vec<Pair<'b>>,
    drafter: speculate::Device,
    /// The drafts behind the last step (none: no step has run yet).
    next: speculate::Drafts,
    last: Last,
    /// What the drafter has to run behind, and whether that is a step the lanes shared.
    behind: Option<(speculate::Behind, bool)>,
}

/// The last verify step of a lane.
#[derive(Default)]
struct Last {
    /// Its rows, and the greedy token behind each.
    input: Vec<i32>,
    greedy: Vec<i32>,
    odd: bool,
    /// Whether it was one the lanes share.
    shared: bool,
    /// Whether the step had more rows than this lane asked for.
    padded: bool,
}

/// The engine behind the shared lane loop.
struct Lanes<'a, 'b> {
    model: Resident<'a, 'b>,
    plan: &'b LanePlan,
    /// The layout of a one-lane load.
    one: &'b Layout,
    decoder: Decoder<'b>,
    stage: LaneStage,
    kept: Kept,
    views: LaneViews,
    eos: Vec<u32>,
    /// Rows of the prompt widths that loaded.
    widths: Vec<usize>,
    /// The parity of the next step, the same for every lane that writes.
    odd: bool,
    /// Where each lane's prompt stands in the staging, and later its embedding context.
    at: Vec<Lane>,
    out: Row,
    /// The card's own picks behind the last step the lanes shared at a row each.
    picks: Vec<i32>,
    /// The zeros that the load cleared from.
    zero: Span,
    /// The lanes that got a row whose scores are not finite since the loop asked, and whether a lane may
    /// still hold a value that is not.
    spoiled: Vec<usize>,
    unsound: Vec<bool>,
    /// The rows of the last step or tile whose scores are not finite: the lane, and the row of its own.
    unread: Vec<(usize, usize)>,
    /// The last step or tile, while its rows are picked from and its drafters read it: so long the encoder
    /// has no place to work ([`crate::engine::direct_vit::room`]).
    running: Option<Running>,
    /// What the steps the lanes share have cost by their rows, and the one that is under way: its rows a
    /// lane, and those of all lanes in use.
    pace: SharedWidth,
    round: Option<(usize, usize, Instant)>,
    /// What the lanes' requests show (`None`: the load takes text alone).
    pictures: Option<Pictures>,
    /// The encoder of it on the card (`None`: it is on the host).
    card: Option<QwenVision>,
    /// The drafts the loaded steps verify ([`drafts_of`]).
    drafted: Vec<u64>,
    /// What shows the steps to those who asked, and where the last one left its rows.
    readers: Option<LaneTaps>,
    planes: StepPlanes,
}

impl<'a, 'b> Lanes<'a, 'b> {
    /// `taps`: the readers to start, the checkpoint they name, and the NIC cores that were verified.
    fn prepare(mut model: Resident<'a, 'b>, setup: &'b Setup, store: &SafetensorsStore, cfg: &EngineConfig, taps: Option<(DirectPlan, &Path, &VerifiedArcs)>) -> Result<Self> {
        let (plan, libs) = setup.lanes.as_ref().ok_or("a load of one lane")?;
        let one = &setup.plans[0].layout;
        let pages = model.session.s.free_command_pages();
        let Proposer::Lanes(zero) = model.draft else { return Err("the lanes of a load of one".into()) };
        let decoder = match (&plan.decode, &libs[..]) {
            (Decode::Together(step), [lib]) => {
                let s = &mut model.session;
                let auth = lib.authenticate(rows::Rows::new(step.rows.min(8).try_into()?)?)?;
                Decoder::Together(Pair::build(s.s, s.lease, s.buf, step, &auth, false).map_err(|e| format!("Direct lanes step: {e}"))?)
            }
            (Decode::Apart(apart), libs) => Self::apart(&mut model, setup, plan, apart, libs, store)?,
            _ => return Err("the lanes' step and its kernels differ".into()),
        };
        let s = &mut model.session;
        let stepped = s.s.free_command_pages();
        let span = s.buf.model.span();
        // Before the optional prompt widths: without these copies there are no lanes.
        let stage = LaneStage::prepare(s.s, plan.lanes, 0, plan.chunk_rows() as usize, |lane| plan.pairs(one, span, lane), &plan.kept(one, span)?)?;
        let staged = s.s.free_command_pages();
        let (mut decoder, mut own, mut taps, mut readers) = (decoder, vec![], taps, None);
        let wanted: &[u64] = if matches!(decoder, Decoder::Apart(..)) { &OWN } else { &[] };
        let loaded = model.add_parts(setup, Some(wanted), &mut |model, loaded, part| {
            // TODO(rusty-bends-overhaul): a position's row adds its values in the same order in a prompt tile
            // and in a reply step ([`Resident::add_width`]), or nothing is loaded.
            if !loaded.contains(&RING) {
                return Err(format!("no room for the {RING}-row prompt programs beside {} lanes{}", plan.lanes, direct_lanes::pool_note(model.session.s)).into());
            }
            match (part, &plan.decode, &mut decoder) {
                (order::Part::Readers, ..) => {
                    let bind = |(taps, checkpoint, verified)| readouts::bind(taps, &mut model.session, setup, checkpoint, verified);
                    readers = taps.take().map(bind).transpose()?;
                }
                (order::Part::Own(t), Decode::Apart(apart), Decoder::Apart(turns, _)) => own.extend(Self::own_step(model, setup, apart, turns, t)?.then_some(t)),
                _ => return Err(format!("lanes that write together have no {part:?}").into()),
            }
            Ok(())
        })?;
        let widest = loaded.iter().copied().max().unwrap_or(RING);
        // (host memory takes rows in whole blocks of the V permutation)
        let tile = super::kept::grid(loaded.iter().copied(), direct_host::asked());
        let kept = Kept { tile, wide: (widest / tile).max(1), slots: plan.slots, state: plan.state, chunk: stage.chunk_rows() };
        eprintln!(
            "[gaudium] Qwen4 Direct lanes: {} of {} positions ({}), {} kept prompt positions a lane ({:.2} GiB each), command pages: {} of the steps, {} of the copies, {} free",
            plan.lanes,
            plan.max_ctx(),
            match &plan.decode {
                Decode::Together(step) => format!("steps of {} rows", step.rows),
                Decode::Apart(apart) => format!(
                    "verify steps of {:?} rows a lane for all of them, of {own:?} rows for one that writes alone, and the drafter",
                    apart.shared.iter().map(|p| p.rows / apart.slots as u64).collect::<Vec<_>>()
                ),
            },
            kept.slots,
            kept.state as f64 / (1u64 << 30) as f64,
            pages - stepped,
            stepped - staged,
            model.session.s.free_command_pages(),
        );
        let shared = plan.apart().map_or(vec![], |a| a.shared.iter().map(|p| p.rows / a.slots as u64).collect());
        let drafted = drafts_of(&shared, &own);
        if plan.apart().is_some() && drafted.is_empty() {
            eprintln!("[gaudium] Qwen4 Direct lanes: no drafting, every reply runs at K=0: no step of more than one row a lane is loaded");
        }
        let fresh = Lane::with_limit(&model.session.ple.cfg, plan.max_ctx() as usize);
        let (pictures, card) = model.vision.take().map(|tower| tower.of_lanes(cfg)).transpose()?.map_or((None, None), |(p, card)| (Some(p), card));
        Ok(Self {
            drafted,
            readers,
            planes: StepPlanes::Shared(1),
            eos: model.spec.eos_token_ids.iter().filter_map(|&x| u32::try_from(x).ok()).collect(),
            views: LaneViews::new(u32::try_from(plan.lanes)?),
            widths: loaded.into_iter().map(|t| t as usize).collect(),
            at: vec![fresh; plan.lanes],
            odd: false,
            pace: SharedWidth::default(),
            round: None,
            pictures,
            card,
            out: Row::Step(false),
            picks: Vec::new(),
            zero,
            spoiled: Vec::new(),
            unread: Vec::new(),
            unsound: vec![false; plan.lanes],
            running: None,
            model,
            plan,
            one,
            decoder,
            stage,
            kept,
        })
    }

    /// The verify steps the lanes share, and the drafter: a device for each lane, and that of the
    /// staging, whose context programs the prompt widths bring.
    fn apart(model: &mut Resident<'a, 'b>, setup: &'b Setup, plan: &LanePlan, apart: &'b Apart, libs: &[Library], store: &SafetensorsStore) -> Result<Decoder<'b>> {
        let (one, drafter) = (&setup.plans[0].layout, setup.draft.as_ref().ok_or("lanes that draft without a drafter")?);
        let s = &mut model.session;
        let span = s.buf.model.span();
        // (a shared step may have more slots than there are lanes)
        let owns = (0..apart.slots).map(|lane| apart.lane(one, span, lane)).collect::<Result<Vec<_>>>()?;
        let mut shared = Vec::new();
        for (p, lib) in apart.shared.iter().zip(libs) {
            let free = s.s.free_command_pages();
            let auth = lib.authenticate(rows::Rows::new(p.rows.min(8).try_into()?)?)?;
            let bound = p.bind_lanes(span, apart.parts(one, span)?, s.buf.scratch.span())?;
            let made = Pair::of_bindings(s.s, &mut s.code, s.lease, s.buf, p, &auth, false, &[false, true], Cores::Inside, &[bound], None)
                .map_err(|e| format!("Direct lanes shared T{}: {e}", p.rows))?;
            shared.extend(made);
            eprintln!("[gaudium] Qwen4 Direct step of {} x {} rows takes {} command pages", apart.slots, p.rows / apart.slots as u64, free - s.s.free_command_pages());
        }
        let free = s.s.free_command_pages();
        let parts: Vec<Span> = [apart.staging(one, span)?].into_iter().chain(owns.iter().map(|o| o[1])).collect();
        let (scratch, sram) = (s.buf.scratch.span(), s.buf.sram.map(|b| b.span()));
        let bind = |lane: usize, p: &'b RowsPlan| Ok(p.bind_lane(span, owns[lane][0], scratch, sram)?);
        let (staging, devices, drafts) = drafter.prepare_lanes(s, &parts, &setup.plans, bind, &shared, apart.slots as u64).map_err(|e| format!("Direct lanes DFlash2: {e}"))?;
        eprintln!("[gaudium] Qwen4 Direct drafter behind them: {} command pages", free - s.s.free_command_pages());
        s.live.set_notes("loading DFlash2 weights");
        drafter.load(s, devices.first().ok_or("a drafter of no lane")?, model.spec, store)?;
        model.draft = Proposer::Flash(Box::new(staging));
        let turn = |drafter| Turn { pairs: vec![], drafter, next: Default::default(), last: Default::default(), behind: None };
        Ok(Decoder::Apart(devices.into_iter().take(plan.lanes).map(turn).collect(), Shared { steps: shared, drafts }))
    }

    /// Adds the verify steps of `t` rows of a lane that writes alone, with their drafter, for every lane or
    /// for none: `false` where the command pages do not hold them.
    // TODO(rusty-bends-overhaul): a width that is left out leaves no program behind.
    fn own_step(model: &mut Resident<'a, 'b>, setup: &'b Setup, apart: &Apart, turns: &mut [Turn<'b>], t: u64) -> Result<bool> {
        let (one, drafter) = (&setup.plans[0].layout, setup.draft.as_ref().ok_or("lanes that draft without a drafter")?);
        let Resident { session: s, draft: Proposer::Flash(staging), .. } = model else { return Err("lanes that draft without a drafter".into()) };
        let span = s.buf.model.span();
        let targets = (0..turns.len()).map(|lane| Ok(apart.lane(one, span, lane)?[0])).collect::<Result<Vec<_>>>()?;
        let (p, lib) = setup.plans.iter().zip(&setup.libraries).find(|(p, _)| p.rows == t).ok_or("missing verify width")?;
        let auth = lib.authenticate(rows::Rows::new(t.try_into()?)?)?;
        let free = s.s.free_command_pages();
        let made = Pair::of_lanes(s.s, &mut s.code, s.lease, s.buf, p, &auth, setup.prefill_commit, &[false, true], Cores::Inside, &targets, None).and_then(|pairs| {
            match drafter.add_own(s, staging, turns.iter_mut().map(|t| &mut t.drafter).zip(&pairs)) {
                Ok(()) => Ok(pairs),
                Err(e) => super::super::cleanup::finish(Err(e), "release a lane's own steps", super::super::cleanup::release_all(pairs, |p| p.release(s.s))),
            }
        });
        match made {
            Ok(pairs) => {
                turns.iter_mut().zip(pairs).for_each(|(turn, pair)| turn.pairs.push(pair));
                eprintln!("[gaudium] Qwen4 Direct T{t} steps of {} lanes alone take {} command pages", targets.len(), free - s.s.free_command_pages());
                Ok(true)
            }
            Err(e) if short_of_pages(&e.to_string()) => {
                eprintln!("[gaudium] Qwen4 Direct T{t} steps of {} lanes alone: no room in the command pages ({} free), left out", targets.len(), s.s.free_command_pages());
                Ok(false)
            }
            Err(e) => Err(format!("Direct lanes T{t}: {e}").into()),
        }
    }

    /// The lane at the start of a prompt whose first `rows` rows are read.
    fn lane_at(&self, read: &[i32]) -> Lane {
        let mut lane = Lane::with_limit(&self.model.session.ple.cfg, self.plan.max_ctx() as usize);
        lane.pos = read.len();
        lane.ctx.advance(read);
        lane
    }

    /// Before the staging takes the rows of another prompt: it has no row that is not finite behind them,
    /// where the tiles read whole chunks ([`super::old_rows`]).
    // TODO(rusty-bends-overhaul): behind a tile whose scores are not finite, no prompt of another lane
    // is read before the rows are cleared.
    fn sound_staging(&mut self) -> Result<()> {
        if !self.model.session.old_rows.bad() {
            return Ok(());
        }
        self.stage.leave(self.model.session.s)?;
        let spans = self.plan.staged(self.one, self.model.session.buf.model.span())?;
        self.clear(&spans, "the area where prompts are read")?;
        self.model.session.old_rows.cleared();
        Ok(())
    }

    fn clear(&mut self, spans: &[Span], what: &str) -> Result<()> {
        let (s, began) = (&mut self.model.session, Instant::now());
        let pages = s.s.free_command_pages();
        super::reset::once(s, self.zero, spans)?;
        eprintln!(
            "[gaudium] Qwen4 Direct lanes: scores that are not finite, so {what} is cleared: {:.2} GiB in {:.1} ms, {pages} command pages free",
            spans.iter().map(|s| s.bytes()).sum::<u64>() as f64 / (1u64 << 30) as f64,
            began.elapsed().as_secs_f64() * 1e3,
        );
        Ok(())
    }

    /// The rows of the last step or tile whose scores are not finite are those of these lanes. (A shared
    /// step may have more slots than there are lanes.)
    // TODO(rusty-bends-overhaul): a lane is sound only while every row written to it since it was cleared
    // had finite scores, or none.
    fn spoil(&mut self, rows: Vec<(usize, usize)>) {
        self.unread = rows;
        for lane in self.unread.iter().map(|row| row.0).filter(|&lane| lane < self.plan.lanes) {
            self.unsound[lane] = true;
            if !self.spoiled.contains(&lane) {
                self.spoiled.push(lane);
            }
        }
    }

    /// What the steps of lane `lane` read of its request's pictures.
    fn shown(&self, lane: usize) -> Result<Option<Arc<placed::Pictures>>> {
        let Some(p) = &self.pictures else { return Ok(None) };
        let of = |images: &Images| placed::Pictures::new(self.model.spec, p.images.spec.mrope_section, images.clone());
        Ok(p.placed[lane].as_ref().map(of).transpose()?.map(Arc::new))
    }

    /// The step the lanes take together.
    fn step(&self) -> Result<&Pair<'b>> {
        match &self.decoder {
            Decoder::Together(step) => Ok(step),
            Decoder::Apart(..) => Err("lanes without a step of their own rows".into()),
        }
    }

    /// The draft widths of a request to these lanes (none: it runs at K=0).
    fn draft_widths(&self, params: &GenParams) -> Vec<u64> {
        // (a request that pins a width was refused, and the rows of a step follow what is loaded)
        let loaded: &[u64] = if self.drafted.is_empty() { &[] } else { &DRAFTS };
        request_widths(loaded, params).unwrap_or_default()
    }

    /// Host memory behind the lanes' kept prompts (`--cache-ram`).
    fn host_sides(&mut self) -> Result<Option<Vec<HostSide>>> {
        if self.kept.slots == 0 {
            return Ok(None);
        }
        let s = &mut self.model.session;
        let (model, heads) = (s.buf.model, self.model.spec.n_kv_heads);
        let rows = (0..self.plan.lanes).map(|lane| self.plan.saved(self.one, model.span(), lane, heads)).collect::<Result<Vec<_>>>()?;
        let lease = s.lease;
        HostSide::open_lanes(s.s, &rows, self.kept.tile, vec![model], &|| lease.verify())
    }

    /// The files of the lanes' prompts (`--prompt-store`).
    fn files(&self, cfg: &EngineConfig, spec: &ModelSpec, hosts: Option<&[HostSide]>) -> Result<Option<Files>> {
        let of = || self.plan.contents(self.one, self.model.session.buf.model.span(), self.model.spec.n_kv_heads);
        Files::open(cfg.prompt_store.as_ref(), hosts, of, SAVED_GRID, |store, of| {
            let weights = super::super::super::decode::stored_weights(cfg, spec);
            let key = store_key("Qwen4 Direct lanes 2", [&cfg.kernels_dir, &cfg.model_dir], drafter_dir(cfg), &weights, self.one.weights, self.model.saved_tiles(), of)?;
            Ok(vec![Store::new(store, Key(key))])
        })
    }

    fn read(&mut self, span: Span) -> Result<Vec<u8>> {
        let s = &mut self.model.session;
        s.lease.verify()?;
        s.buf.read(s.s, span)
    }
}

impl LaneEngine for Lanes<'_, '_> {
    fn lanes(&self) -> usize {
        self.plan.lanes
    }

    fn max_ctx(&self) -> usize {
        self.plan.max_ctx() as usize
    }

    fn eos_ids(&self) -> &[u32] {
        &self.eos
    }

    fn method(&self) -> &'static str {
        super::super::batch::METHOD
    }

    fn method_of(&self, params: &GenParams) -> &'static str {
        if self.draft_widths(params).is_empty() {
            return self.method();
        }
        drafting(&self.drafted).unwrap_or(self.method())
    }

    fn drafts(&self) -> bool {
        matches!(self.decoder, Decoder::Apart(..))
    }

    // One lane alone takes its own step, several the one they share, which has as many rows of each. So
    // the lanes that write are on one side between two rounds, and one that joins lands there.
    // TODO(rusty-bends-overhaul): the step starts at each lane's own row with its last token and ends
    // inside the context, and what the staging expects next stays with it.
    fn verify(&mut self, asks: &[Ask<'_>], parked: &[u32]) -> Result<Vec<Verified>> {
        let widths: Vec<Vec<u64>> = asks.iter().map(|ask| self.draft_widths(ask.params)).collect();
        let Decoder::Apart(turns, Shared { steps, .. }) = &mut self.decoder else { return Err("lanes without verify steps".into()) };
        let limit = self.plan.max_ctx() as usize;
        let (mut want, mut need, mut room, mut lanes) = (1, 1, limit, Vec::new());
        for (ask, widths) in asks.iter().zip(&widths) {
            let at = self.at.get(ask.lane).ok_or("no such lane")?;
            if at.pos != ask.pos || at.odd != self.odd {
                return Err(format!("lane {} asks for row {}, its state is behind another", ask.lane, ask.pos).into());
            }
            let next = &turns[ask.lane].next;
            want = want.max(wanted(&next.tokens, next.best, widths, ask.left)?);
            let (own, rows) = share(&next.tokens, &next.expected, widths, ask.left);
            need = need.max(rows);
            lanes.push(own);
            room = room.min(limit - ask.pos);
        }
        let s = &mut self.model.session;
        s.lease.before_program()?;
        let alone = match asks {
            [ask] => fitting(turns[ask.lane].pairs.iter().map(|p| p.plan.rows as usize), want, room),
            _ => None,
        };
        let of_all = self.plan.apart().ok_or("lanes without verify steps")?.slots;
        let rows = steps.iter().map(|p| p.plan.rows as usize / of_all);
        let (t, most) = match alone {
            Some(t) => (t, vec![t]),
            None => match self.pace.choose(&options(rows.clone(), need, room), &lanes) {
                Some(chosen) => chosen,
                None => {
                    let t = fitting(rows, need, room).ok_or("no verify step has room")?;
                    (t, vec![t; asks.len()])
                }
            },
        };
        let mut used = Vec::new();
        let mut inputs = Vec::new();
        for ((ask, widths), most) in asks.iter().zip(&widths).zip(most) {
            let drafts = &turns[ask.lane].next.tokens;
            let mut input = verify_block(ask.last, drafts, widths, ask.left, most)?;
            // (a lane whose drafter has not run yet repeats its last token)
            ask.preview(if drafts.is_empty() { &[] } else { &input })?;
            used.push(input.len());
            input.resize(t, ask.last);
            inputs.push(input);
        }
        self.round = alone.is_none().then(|| (t, used.iter().sum(), Instant::now()));
        // (a step leaves its rows in the same place on either side of the states)
        self.planes = if alone.is_some() { StepPlanes::Own { width: t as u32, odd: false } } else { StepPlanes::Shared(t as u32) };
        let greedy = if alone.is_some() {
            let (turn, at) = (&mut turns[asks[0].lane], &mut self.at[asks[0].lane]);
            let ahead = s.ahead.take();
            std::mem::swap(&mut s.pairs, &mut turn.pairs);
            let done = s.step(at, &inputs[0]);
            std::mem::swap(&mut s.pairs, &mut turn.pairs);
            s.ahead = ahead;
            let done = done?;
            self.running = Some(done.running);
            vec![done.tokens]
        } else {
            let step = steps.iter().find(|p| p.plan.rows as usize == of_all * t).ok_or("missing shared step")?;
            let mut seats: Vec<Seat<'_>> = (0..of_all).map(|lane| Seat::Parked(parked.get(lane).map_or(0, |&row| row as usize))).collect();
            for (lane, at) in self.at.iter_mut().enumerate() {
                if let Some(j) = asks.iter().position(|ask| ask.lane == lane) {
                    seats[lane] = Seat::Lane(at, &inputs[j], used[j]);
                }
            }
            let (mut all, running) = s.step_shared(step, &mut seats, t, self.odd)?;
            self.running = Some(running);
            asks.iter().map(|ask| std::mem::take(&mut all[ask.lane])).collect()
        };
        // (its own step has the rows of one lane, a shared one those of a slot after the other)
        let bad = s.not_finite.iter().map(|&row| if alone.is_some() { (asks[0].lane, row) } else { (row / t, row % t) }).collect();
        self.spoil(bad);
        let Decoder::Apart(turns, _) = &mut self.decoder else { return Err("lanes without verify steps".into()) };
        let mut out = Vec::new();
        for (((ask, input), greedy), used) in asks.iter().zip(inputs).zip(greedy).zip(used) {
            out.push(Verified { input: input[..used].to_vec(), greedy: greedy[..used].to_vec() });
            let turn = &mut turns[ask.lane];
            turn.next = Default::default();
            turn.last = Last { padded: used < t, input, greedy, odd: self.odd, shared: alone.is_none() };
        }
        self.odd = !self.odd;
        Ok(out)
    }

    fn verified_row(&mut self, lane: usize, row: usize) -> Result<Vec<u8>> {
        let Decoder::Apart(turns, Shared { steps, .. }) = &self.decoder else { return Err("lanes without verify steps".into()) };
        let turn = turns.get(lane).ok_or("no such lane")?;
        let (last, t) = (&turn.last, turn.last.input.len());
        let of = |pairs: &[Pair<'_>], rows: usize, name: &str| -> Result<Span> {
            let pair = pairs.iter().find(|p| p.plan.rows == rows as u64).ok_or("missing readout width")?;
            Ok(pair.bindings.tensor(name, last.odd)?)
        };
        let logits = if last.shared { of(steps, self.plan.apart().map_or(0, |a| a.slots) * t, &format!("s{lane}_logit_col"))? } else { of(&turn.pairs, t, "logits")? };
        let span = request::logits_row(logits, t, row)?;
        self.read(span)
    }

    fn verify_done(&mut self, lane: usize, picked: &[i32], left: usize, params: &GenParams) -> Result<()> {
        let widths = self.draft_widths(params);
        let Decoder::Apart(turns, Shared { drafts, .. }) = &mut self.decoder else { return Err("lanes without verify steps".into()) };
        let (turn, at, s) = (&mut turns[lane], &mut self.at[lane], &mut self.model.session);
        let Last { input, greedy, shared, padded, .. } = std::mem::take(&mut turn.last);
        let n = picked.len();
        if n == 0 || n > input.len() || picked[..n - 1] != input[1..n] {
            return Err("picks that are not the step's".into());
        }
        if input.len() > 1 && !widths.is_empty() {
            let mut reply = Reply { tokens: greedy, count: n, repicked: false, running: self.running.clone().ok_or("a step that ended before its picks")? };
            picked.iter().enumerate().for_each(|(row, &id)| reply.replace(row, id));
            // (the card may have accepted rows this lane did not ask for)
            reply.repicked |= padded;
            s.lease.before_program()?;
            let joint = shared.then_some((drafts.as_slice(), lane));
            turn.behind = Some((turn.drafter.behind(s, joint, at, &reply, n, left)?, shared));
        }
        at.advance(&input, n)
    }

    // The drafters read the step's activations, which the next step or prompt tile of any lane writes
    // over: they run before that.
    fn round_done(&mut self) -> Result<()> {
        let Decoder::Apart(turns, Shared { drafts, .. }) = &mut self.decoder else { return Ok(()) };
        let mut together = false;
        let mut lanes = Vec::new();
        for (lane, turn) in turns.iter_mut().enumerate() {
            let Some((behind, shared)) = turn.behind.take() else { continue };
            together |= shared;
            lanes.push((lane, &turn.drafter, behind));
        }
        let next = speculate::propose_all(&mut self.model.session, together.then_some(drafts.as_slice()), &lanes)?;
        let of: Vec<usize> = lanes.iter().map(|l| l.0).collect();
        of.into_iter().zip(next).for_each(|(lane, next)| turns[lane].next = next);
        if let Some((rows, used, since)) = self.round.take() {
            self.pace.observe(rows, used, since.elapsed().as_secs_f64() * 1e3);
        }
        Ok(())
    }

    fn vocab(&self) -> [usize; 2] {
        [VOCAB; 2]
    }

    fn tile_rows(&self) -> Option<usize> {
        self.widths.iter().copied().max()
    }

    fn tiled_rows(&self, len: usize) -> usize {
        len
    }

    // TODO(rusty-bends-overhaul): between two tiles of a lane its cursor, state and embedding
    // context are those behind the same rows.
    fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, _stride: Stride, keep: Option<usize>) -> Result<usize> {
        let prompt: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        self.model.session.lease.before_program()?;
        if base == 0 || !self.stage.holds(lane) {
            self.sound_staging()?;
        }
        if base == 0 {
            self.stage.resume(self.model.session.s, lane, lane, 0, kept_form(self.plan.zeros(), 0), 0)?;
            self.at[lane] = self.lane_at(&[]);
        } else {
            self.stage.stage(self.model.session.s, lane, base, chunk(base))?;
            if self.at[lane].pos != base {
                self.at[lane] = self.lane_at(&prompt[..base]);
            }
        }
        self.at[lane].pictures = self.shown(lane)?;
        let edge = self.model.session.in_place;
        let limit = self.max_ctx();
        let (input, n) = lane_block(&prompt, base, limit, &self.widths, keep, edge)?;
        let end = base + n;
        // The embedding rows of the tile expected next are read while the card works on this one.
        let next = (end < prompt.len()).then(|| lane_block(&prompt, end, limit, &self.widths, None, edge)).transpose()?.map(|b| b.0);
        let s = &mut self.model.session;
        let mut at = self.at[lane].clone();
        at.edge = edge;
        // (another lane's tile may have written the control word)
        at.device_rp_first = None;
        let reply = s.step_with(&mut at, &input, Some(n), next)?;
        let bad = s.not_finite.clone();
        if self.unsound[lane] {
            // (its own rows were staged, and one that is not finite need not show in every tile)
            s.old_rows.failed();
        }
        if let Proposer::Flash(drafter) = &self.model.draft {
            // (its proposal behind the prompt's last row is the lane's first step's)
            drafter.propose(s, &at, &reply, n, true, true)?;
        }
        at.advance(&input, n)?;
        if n == input.len() {
            s.settle(&mut at, n)?;
        } else {
            let settle = s.settle.as_ref().ok_or("prompt tiles without their state copies")?;
            settle.short(s.s, s.buf.model, &s.pairs[0].plan.layout, &mut at)?;
        }
        if !at.settled() || at.pos != end {
            return Err("a lane's prompt tile left another state".into());
        }
        self.at[lane] = at;
        self.out = Row::Prompt { lane, t: input.len(), row: n - 1, token: reply.tokens[n - 1] };
        self.running = Some(reply.running);
        self.stage.read(lane, end, chunk(end))?;
        // (its request reads the row behind the tile's last row of the prompt alone)
        self.spoil(bad.into_iter().map(|row| (lane, if row == n - 1 { 0 } else { 1 + row })).collect());
        Ok(end)
    }

    fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
        self.model.session.lease.before_program()?;
        self.stage.done(self.model.session.s, lane, rows, landing(self.odd, rows))?;
        if let Decoder::Apart(turns, _) = &mut self.decoder {
            // (the control word of its own steps is another lane's prompt's or older)
            self.at[lane].device_rp_first = None;
            self.at[lane].odd = self.odd;
            turns[lane].next = Default::default();
        }
        Ok(())
    }

    fn prompt_dropped(&mut self, lane: usize) {
        self.stage.dropped(lane);
    }

    fn prompt_stopped(&mut self, lane: usize) -> Result<bool> {
        self.model.session.lease.before_program()?;
        self.stage.stopped(self.model.session.s, lane)
    }

    fn kept(&self) -> Option<Kept> {
        Some(self.kept)
    }

    fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
        self.model.session.lease.before_program()?;
        self.sound_staging()?;
        self.stage.resume(self.model.session.s, lane, from, rows, kept_form(slot, chunk(rows)), chunk(rows))?;
        // (the next tile reads the prompt up to there)
        self.at[lane].pos = 0;
        self.views.cached(self.model.session.live, lane, rows);
        Ok(())
    }

    fn keep(&mut self, slot: usize) -> Result<()> {
        self.model.session.lease.before_program()?;
        self.stage.keep(self.model.session.s, kept_form(slot, self.stage.form()))
    }

    fn copies(&mut self, work: Copies) -> Result<()> {
        let s = &mut self.model.session;
        let lease = s.lease;
        direct_host::with_copies(s.s, &[s.buf.model], &|| lease.verify(), work)
    }

    // TODO(rusty-bends-overhaul): a lane that reads no token writes a row behind those it keeps, the
    // last of the context at most, which no request goes on from.
    fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], _need_logits: bool) -> Result<()> {
        let b = self.plan.lanes;
        if [tok_ids.len(), cursors.len(), parked.len()] != [b; 3] {
            return Err("a step of other lanes".into());
        }
        let Decoder::Together(step) = &self.decoder else { return Err("lanes without a step of their own rows".into()) };
        let s = &mut self.model.session;
        s.lease.before_program()?;
        if crate::signals::term_requested() {
            return Err(STOPPED_BETWEEN_PROGRAMS.into());
        }
        self.running = Some(s.room.step());
        let t = step.plan.rows as usize;
        let last = step.plan.max_ctx as i32 - 1;
        let (mut tokens, mut at) = (vec![0i32; t], vec![0i32; t]);
        let mut ple = vec![0u8; 4096 * t];
        let (mut placed, mut ways) = (placed::Placed::default(), vec![0; t]);
        for lane in 0..b {
            at[lane] = if cursors[lane] < 0 { (parked[lane] as i32).min(last) } else { cursors[lane] };
            if cursors[lane] < 0 {
                continue;
            }
            let token = i32::try_from(tok_ids[lane]).ok().filter(|&id| id < VOCAB as i32).ok_or("a token outside the vocabulary")?;
            if at[lane] > last || at[lane] as usize != self.at[lane].pos {
                return Err(format!("lane {lane} steps at row {}, its state is behind row {}", at[lane], self.at[lane].pos).into());
            }
            tokens[lane] = token;
            // (a token behind a picture: the way to the row of its position)
            (_, ways[lane]) = placed.tile(self.at[lane].pictures.as_deref(), step.plan.max_ctx, at[lane] as usize, &[token])?;
        }
        // The rows of every active lane are looked up together so all disk misses run in parallel.
        let table = &s.ple.tables[0].1;
        let active_lanes: Vec<usize> = (0..b).filter(|lane| cursors[*lane] >= 0).collect();
        if !active_lanes.is_empty() {
            let batch_inputs: Vec<(&PleContext, &[i32])> = active_lanes
                .iter()
                .map(|&lane| (&self.at[lane].ctx, &tokens[lane..=lane]))
                .collect();
            let mut batch_out = vec![0u8; active_lanes.len() * 4096];
            table.lookup_batch_bf16_bytes(&batch_inputs, &mut batch_out)?;
            for (k, &lane) in active_lanes.iter().enumerate() {
                ple[lane * 4096..(lane + 1) * 4096]
                    .copy_from_slice(&batch_out[k * 4096..(k + 1) * 4096]);
                let (l, token) = (&mut self.at[lane], tokens[lane]);
                l.ctx.advance(&[token]);
                l.pos += 1;
            }
        }
        super::super::super::finite(&[&ple])?;
        let odd = self.odd;
        let put = |s: &mut Session<'_, '_>, name: &str, bytes: &[u8]| s.buf.put(s.s, step.bindings.tensor(name, odd)?, bytes);
        put(s, "L1_ple_emb", &ple)?;
        put(s, "ids", &ids(&tokens))?;
        let live: Vec<bool> = (0..t).map(|lane| cursors.get(lane).is_some_and(|&at| at >= 0)).collect();
        s.s.upload_range(s.buf.ids, 0, &shared_lines(&tokens, &live))?;
        placed.write(s.s, s.buf, &step.bindings, step.plan.max_ctx)?;
        for (lane, (&row, way)) in at.iter().zip(ways).enumerate() {
            s.buf.put(s.s, step.bindings.cursor(&format!("s{lane}_cursor"), odd)?, &placed::cursor(row as usize, way)?)?;
        }
        if let Some(values) = &mut s.values {
            values.before(s.s, step.plan, s.room.loans())?;
        }
        for part in &step.programs[usize::from(odd)] {
            s.lease.before_program()?;
            let r = s.s.run(&part.program)?;
            part.planned.check(step.plan.rows as usize, &r)?;
            direct_trace::tally(&mut s.counters, &r, false);
        }
        self.picks = words(&s.buf.read(s.s, step.bindings.tensor("tokens", odd)?)?)?;
        let bad = s.not_finite(&self.picks, step.bindings.tensor("logits", odd)?, |_| true)?;
        self.spoil(bad.into_iter().map(|lane| (lane, 0)).collect());
        self.odd = !odd;
        self.out = Row::Step(odd);
        self.planes = StepPlanes::Shared(1);
        Ok(())
    }

    // TODO(rusty-bends-overhaul): a token read off the card is one of the vocabulary.
    fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        let b = self.plan.lanes;
        let tokens = match self.out {
            Row::Step(_) => self.picks.clone(),
            Row::Prompt { lane, token, .. } => (0..b).map(|l| if l == lane { token } else { 0 }).collect(),
        };
        let own = tokens.get(..b).ok_or("a short row of tokens")?;
        own.iter().map(|&id| u32::try_from(id).ok().filter(|&id| id < VOCAB as u32).ok_or_else(|| format!("invalid lane prediction {id}").into())).collect()
    }

    fn logit_rows(&mut self) -> Result<Vec<u8>> {
        let (b, bytes) = (self.plan.lanes, 2 * VOCAB);
        match self.out {
            Row::Step(odd) => self.read(self.step()?.bindings.tensor("logits", odd)?.subspan(0, (b * bytes) as u64)?),
            Row::Prompt { lane, t, row, .. } => {
                let pair = self.model.session.pairs.iter().find(|p| p.plan.rows == t as u64).ok_or("missing readout width")?;
                let span = request::logits_row(pair.bindings.tensor("logits", false)?, t, row)?;
                let mut all = vec![0; b * bytes];
                all[lane * bytes..(lane + 1) * bytes].copy_from_slice(&self.read(span)?);
                Ok(all)
            }
        }
    }

    fn lane_admitted(&mut self, lane: usize, prompt_len: usize) {
        self.views.admit(self.model.session.live, lane, prompt_len);
    }

    fn lane_drafted(&mut self, drafts: usize) {
        self.views.drafted(drafts);
    }

    fn lane_advanced(&mut self, lane: usize, pos: usize, elapsed: Duration) {
        self.views.advanced(self.model.session.live, lane, pos, elapsed);
    }

    fn lane_retired(&mut self, lane: usize) {
        self.views.retire(lane);
        if let Some(p) = &mut self.pictures {
            p.images.inputs.forget(lane);
        }
    }

    // TODO(rusty-bends-overhaul): the loop reads all it takes from a step or a tile before it says so here,
    // and no lane's drafts wait behind the step.
    fn lanes_stepped(&mut self) {
        let drafting = matches!(&self.decoder, Decoder::Apart(turns, _) if turns.iter().any(|t| t.behind.is_some()));
        self.running.take_if(|_| !drafting);
        self.views.completed(self.model.session.live);
    }

    fn lanes_cleared(&mut self) {
        self.views.clear(self.model.session.live);
        if let Some(p) = &mut self.pictures {
            p.images.inputs.clear();
        }
    }

    // TODO(rusty-bends-overhaul): a request starts in a sound lane, before any row comes back into it.
    fn lane_starts(&mut self, lane: usize, request: &mut ServerLane<u32>) -> Result<()> {
        admitted(&request.prompt, &request.params, self.max_ctx())?;
        let limits = [VOCAB as u64, self.plan.max_ctx()];
        self.pictures.as_mut().map_or(Ok(()), |p| p.begin(lane, &request.prompt, limits)).map_err(|e| Refused(e.to_string()))?;
        self.clear_lane(lane)
    }

    fn spoiled(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.spoiled)
    }

    fn unread(&self, lane: usize, row: usize) -> bool {
        self.unread.contains(&(lane, row))
    }

    fn clear_lane(&mut self, lane: usize) -> Result<()> {
        if !self.unsound[lane] {
            return Ok(());
        }
        let spans = self.plan.own(self.one, self.model.session.buf.model.span(), lane)?;
        self.clear(&spans, &format!("lane {lane}"))?;
        self.unsound[lane] = false;
        Ok(())
    }

    fn prepare_rows(&mut self, lane: usize, from: usize) -> Result<bool> {
        let (Some(p), Some(widest)) = (&mut self.pictures, self.widths.iter().max()) else { return Ok(false) };
        let s = &mut self.model.session;
        p.encode(lane, from..from + widest, s.s, s.lease, self.card.as_ref(), Some(&mut s.room))
    }

    fn waits(&mut self, lane: usize, up_to: Duration) -> bool {
        self.pictures.as_mut().is_some_and(|p| p.images.inputs.waits(lane, up_to))
    }

    fn marks(&self, lane: usize) -> Vec<ImageId> {
        self.pictures.as_ref().and_then(|p| p.placed[lane].as_ref()).map_or_else(Vec::new, |images| images.ids.clone())
    }

    fn tell(&mut self, event: LaneEvent<'_>) {
        if let Some(readers) = &mut self.readers {
            readers.told(self.model.session.s, event, self.planes);
        }
    }
}

/// The open lanes of a load, as its worker and the batch command serve them.
struct Server<'a, 'b> {
    engine: Lanes<'a, 'b>,
    lanes: LaneLoop,
    ledger: [u64; 5],
}

impl LaneServer for Server<'_, '_> {
    fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }

    fn draft_widths(&self) -> Option<Vec<u64>> {
        Some(self.engine.drafted.clone())
    }

    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.lanes.prefix_stats()
    }

    fn prefix_stats_of(&self, lane: usize) -> Option<PrefixStats> {
        self.lanes.prefix_stats_of(lane)
    }

    fn image_input(&self) -> Option<(&VisionSpec, ImageLimits)> {
        self.engine.pictures.as_ref().map(|p| (&p.images.spec, p.images.limits))
    }

    fn set_images(&mut self, lane: usize, images: Vec<PreparedImage>) {
        if let Some(p) = &mut self.engine.pictures {
            p.images.inputs.bring(lane, images);
        }
    }

    fn vision_report(&mut self) -> Option<VisionReport> {
        self.vision_report_of(0)
    }

    fn vision_report_of(&mut self, lane: usize) -> Option<VisionReport> {
        self.engine.pictures.as_ref()?.report(lane)
    }

    fn clear_all(&mut self) {
        self.lanes.clear(&mut self.engine);
    }

    fn idle(&mut self, stop: &mut dyn FnMut() -> bool) -> Answered<()> {
        self.lanes.idle(&mut self.engine, stop).map_err(|e| e.to_string())
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], host: HostRows<'_>) -> Stepped {
        let done = self.lanes.step(&mut self.engine, admits, cancels, host);
        // TODO(rusty-bends-overhaul): behind a failed step of the lanes nobody reads its workspace (behind
        // any other the lanes say when: [`LaneEngine::lanes_stepped`]).
        if done.is_err() {
            self.engine.running = None;
            self.engine.views.ended(self.engine.model.session.live, "error");
        }
        Ok(done?)
    }
}

/// Loads the target with `cfg.lanes` lanes, hands them to `serve` and closes the card. `parent`: the
/// process that holds the card's queue for this one.
pub(crate) fn serve(cfg: &EngineConfig, h6: &Path, parent: Option<u32>, serve: Serve<'_>) -> Answered<()> {
    use super::super::batch::{firmware, load_h6, open_compact_session, open_ple, verify_h6};
    let (spec, fp8) = model_spec(cfg)?;
    let ple_prefix_reserve = crate::engine::qwen4::ple_storage::direct_prefix_reserve(cfg);
    crate::engine::qwen4_ple::plan_direct_ple_dir(&cfg.model_dir, cfg.ple_tier, ple_prefix_reserve)?;
    let profile = direct_owner::staged_profile().is_some();
    let (cfg, ..) = planned(cfg, &spec, profile)?;
    let taps = readers(&cfg, &spec, profile)?;
    let vision = vision_site(&cfg, &spec)?;
    let setup = Setup::lanes(&spec, &cfg.kernels_dir, &cfg, taps.as_ref(), vision.as_ref().map(|(_, site)| site)).map_err(|e| e.to_string())?;
    let store = SafetensorsStore::open(&cfg.model_dir).map_err(|e| format!("open safetensors: {e}"))?;
    let ple = open_ple(&cfg.model_dir, &store, &spec)?;
    let h6 = load_h6(h6)?;
    let coefficients = verify_h6(&h6)?;
    crate::signals::register_direct()?;
    // (ahead of the grant: a refusal here leaves the card to the other models)
    let firmware = firmware()?;
    let (_exclusive, lease) = direct_owner::acquire(parent)?;
    let live = LiveReporter::for_active_device(&cfg.model_dir);
    live.set_phase("loading", "opening Direct-SCAL lanes");
    setup.report.publish_live(&live);
    let verified = VerifiedArcs::default();
    let mut session = open_compact_session(firmware, setup.config, &lease, &verified)?;
    let served = (|| -> Result<()> {
        session.install_h6(&coefficients)?;
        let model = setup.load(&mut session, &lease, &live, &ple, &store, &spec, &fp8, vision, &cfg.kernels_dir, None)?;
        let mut engine = Lanes::prepare(model, &setup, &store, &cfg, taps.map(|plan| (plan, cfg.model_dir.as_path(), &verified)))?;
        let hosts = engine.host_sides()?;
        let files = engine.files(&cfg, &spec, hosts.as_deref())?;
        lease.before_program()?;
        live.set_phase("idle", "Direct-SCAL lanes ready");
        if let Err(e) = ple.start_direct_ram(cfg.ple_tier.unwrap_or_default(), ple_prefix_reserve) {
            eprintln!("[gaudium] PLE background RAM loader not started: {e}");
        }
        let mut server = Server { lanes: LaneLoop::new(&engine).with_host(hosts).with_files(files), engine, ledger: setup.report.totals() };
        let served = serve(&mut server);
        // (their cores let go of the card's memory before it goes)
        let readers = server.engine.readers.take().map_or(Ok(()), LaneTaps::close);
        served.and(readers)?;
        server.engine.model.session.verify()
    })();
    ple.log_direct_stats("total");
    live.set_phase("closing", "releasing Direct-SCAL lanes");
    let closed = session.close();
    direct_owner::finish_command(served.map_err(|e| e.to_string()), closed)
}

/// The plan for [`plan_report`] of a model directory.
pub(crate) fn report(cfg: &EngineConfig, profile: bool) -> Answered<(ModelSpec, MemReport, u64)> {
    let (spec, _) = model_spec(cfg)?;
    let (report, total) = plan_report(cfg, &spec, profile)?;
    Ok((spec, report, total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    pub(super) fn spec() -> ModelSpec {
        let mut spec = crate::engine::qwen4::tests::spec_35b();
        spec.moe_routed = true;
        spec
    }

    /// The targets of copies, those that several of them write once.
    fn targets<'a>(lists: impl IntoIterator<Item = &'a Vec<(Span, Span)>>) -> Vec<Span> {
        let all = lists.into_iter().flatten().map(|(_, to)| ((to.address(), to.bytes()), *to));
        all.collect::<BTreeMap<_, _>>().into_values().collect()
    }

    /// The checkpoint as `--precision fp8` (`dense`) or `hybrid-moe-fp8` loads it.
    pub(super) fn fp8(dense: bool) -> ModelSpec {
        let spec = super::super::super::super::decode::resolved_fp8_spec(dense);
        assert!(spec.moe_routed && spec.fp8_moe_experts && spec.fp8_weights == dense);
        spec
    }

    /// What is cleared of a lane is all that its prompts bring, and of the staging all that its tiles read
    /// behind their prompt: nothing of another lane, of a kept position or of the weights.
    fn cleared_as_they_lie(plan: &LanePlan, one: &Layout, model: Span) {
        let mut taken = plan.staged(one, model).unwrap();
        for lane in 0..plan.lanes {
            let (own, pairs) = (plan.own(one, model, lane).unwrap(), plan.pairs(one, model, lane).unwrap());
            for to in targets(pairs.save[2..].iter().chain(&pairs.chunks)) {
                assert!(own.iter().any(|s| s.contains(to)), "lane {lane} keeps {to:?}");
            }
            for (from, _) in pairs.chunks.iter().flatten() {
                assert!(taken[0].contains(*from), "the staging keeps {from:?}");
            }
            taken.extend(own);
        }
        taken.extend(targets(&plan.kept(one, model).unwrap()));
        assert!(taken.iter().all(|s| s.address() >= model.address() + one.weights && s.address().is_multiple_of(CACHE_LINE) && s.bytes().is_multiple_of(CACHE_LINE)));
        taken.sort_by_key(|s| s.address());
        assert!(taken.windows(2).all(|w| !w[0].overlaps(w[1])), "a clear reaches past its lane");
    }

    /// Host memory takes of a lane the caches its prompts are copied to, and the places its positions
    /// are kept in, laid out alike in every lane.
    fn saved_as_they_lie(plan: &LanePlan, one: &Layout, model: Span, spec: &ModelSpec) {
        let kept = plan.kept(one, model).unwrap();
        let mut layouts = vec![];
        for lane in 0..plan.lanes {
            let saved = plan.saved(one, model, lane, spec.n_kv_heads).unwrap();
            let mut caches: Vec<Span> = saved.rows.iter().flat_map(|r| r.caches.clone()).collect();
            let mut chunks: Vec<Span> = plan.pairs(one, model, lane).unwrap().chunks[0].iter().map(|p| p.1).collect();
            [&mut caches, &mut chunks].map(|all| all.sort_by_key(|s| s.address()));
            assert_eq!(caches.iter().map(|s| s.address()).collect::<Vec<_>>(), chunks.iter().map(|s| s.address()).collect::<Vec<_>>());
            assert_eq!(caches.iter().map(|s| s.bytes()).sum::<u64>(), one.kv);
            assert_eq!(saved.slots.len() as u64, plan.slots);
            for (n, slot) in saved.slots.iter().enumerate() {
                let place: Vec<Span> = kept[kept_form(lane * plan.slots as usize + n, 0)].iter().map(|p| p.1).collect();
                assert_eq!(*slot, place);
            }
            if plan.slots > 0 {
                plan.contents(one, model, spec.n_kv_heads).unwrap().check_lane(&saved, SAVED_GRID, SAVED_GRID).unwrap();
            }
            layouts.push(saved.layout(128).unwrap().fingerprint());
        }
        assert!(layouts.iter().all(|l| *l == layouts[0]));
    }

    /// A prompt that a load saved comes back into one with other lanes and another context, but not into
    /// one whose lanes keep a drafter's state too.
    #[test]
    fn a_file_of_a_lane_fits_any_load_with_the_same_state() {
        let layout = |lanes, ctx, slots, drafter| {
            let (widths, plan, _) = plans(&spec(), lanes, ctx, false, slots, drafter, None, None).unwrap();
            let one = &widths[0].layout;
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 200 << 30).unwrap();
            let model = arena.persistent(plan.model_bytes(one), CACHE_LINE).unwrap();
            plan.contents(one, model, spec().n_kv_heads).unwrap().layout()
        };
        assert_eq!(layout(2, 16_384, 1, None), layout(4, 8192, 3, None));
        assert_ne!(layout(2, 8192, 1, None), layout(2, 8192, 1, Some([1 << 30, 13_107_968, 1 << 20])));
    }

    #[test]
    fn a_request_the_lanes_cannot_serve_is_refused() {
        let greedy = GenParams { max_new: 8, ..Default::default() };
        let asks = |spec_k, force_draft_k| GenParams { spec_k, force_draft_k, ..greedy.clone() };
        for free in [asks(None, None), asks(Some(0), None)] {
            assert!(admitted(&[1, 2], &free, 64).is_ok());
        }
        // what else the lanes cannot serve ends the one request as well
        assert!(admitted(&[], &greedy, 64).is_err() && admitted(&[1; 65], &greedy, 64).is_err());
    }

    #[test]
    fn a_load_drafts_what_its_steps_verify() {
        let shared = |lanes| shared_rows(super::super::super::batch::step_width_for_lanes(lanes).unwrap());
        // 33 lanes and more share steps of one row each: with no room for a step of one lane alone, or
        // for that of one row only, nothing drafts
        for lanes in [33, 48, 64] {
            for own in [&[][..], &[1]] {
                assert_eq!((shared(lanes), drafts_of(&shared(lanes), own)), (vec![1], vec![]));
            }
            assert_eq!(drafts_of(&shared(lanes), &OWN), DRAFTS);
            assert_eq!(drafts_of(&shared(lanes), &OWN[..1]), [3]);
        }
        assert_eq!(drafting(&[]), None);
        // pages that end before the narrower steps of one lane leave a hole
        assert_eq!(drafts_of(&shared(32), &[8, 1]), [1, 7]);
        assert_eq!([2, 16, 32].map(|lanes| drafts_of(&shared(lanes), &[])), [vec![1, 3], vec![1, 3], vec![1]]);
        // every set that can come out has a name of its own, which says just these widths
        for set in 1..8u32 {
            let ks: Vec<u64> = DRAFTS.into_iter().enumerate().filter(|(i, _)| set >> i & 1 == 1).map(|(_, k)| k).collect();
            let said = ks.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
            assert_eq!(drafting(&ks), Some(format!("dflash2 K={said} Direct-SCAL lanes").as_str()));
        }
    }

    /// The step of the lanes reads the weights where the prompt programs do, and writes nothing of
    /// theirs: every lane's caches and states, and every place for a state, are bytes of their own.
    #[test]
    fn the_lanes_share_the_weights_and_own_everything_they_write() {
        for (spec, lanes, ctx, slots) in [(spec(), 3, 8192, 3), (fp8(true), 2, 262_144, 0)] {
            let (widths, plan, memory) = plans(&spec, lanes, ctx, true, slots, None, None, None).unwrap();
            let one = &widths[0].layout;
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 200 << 30).unwrap();
            let model = arena.persistent(plan.model_bytes(one), CACHE_LINE).unwrap();
            let scratch = arena.persistent(memory.scratch, CACHE_LINE).unwrap();
            let (tile, step) = (widths[0].bind(model, scratch).unwrap(), plan.step().unwrap().bind(model, scratch).unwrap());
            let mut shared = 0;
            for (name, bytes) in plan.step().unwrap().layout.weights_iter() {
                assert_eq!(step.bank(name).unwrap(), tile.bank(name).unwrap(), "{name}");
                shared += bytes.next_multiple_of(CACHE_LINE);
            }
            // (and the rows behind the tables, which the tiles and the steps of all lanes read)
            for name in ["embed_table~", "rope_c~", "rope_s~"] {
                assert_eq!(step.bank(name).unwrap(), tile.bank(name).unwrap(), "{name}");
                shared += tile.bank(name).unwrap().bytes().next_multiple_of(CACHE_LINE);
            }
            assert!(shared <= one.weights && one.weights - shared < 1 << 20, "{shared} of {} shared", one.weights);
            let own = model.subspan(one.bytes(), model.bytes() - one.bytes()).unwrap();
            let staging = model.subspan(one.weights, one.bytes() - one.weights).unwrap();
            let mut taken: Vec<Span> = Vec::new();
            for lane in 0..lanes as usize {
                let p = plan.pairs(one, model, lane).unwrap();
                assert!(p.chunks.len() as u64 <= CHUNKS && (p.save.len(), p.load.len()) == (6, 2));
                assert_eq!(p.chunks.iter().flatten().map(|c| c.0.bytes()).sum::<u64>(), one.kv);
                // the state goes where the next step of either parity reads it, from the side of the
                // staging that has the chunk of the next row
                for (odd, rows) in [(false, 4096), (false, 100), (true, 40), (true, 192)] {
                    let mut states = 0;
                    for l in 0..LAYERS {
                        for input in ["gs", "gk", "gd", "cs_in", "ps_in"] {
                            let Ok(to) = step.tensor(&format!("s{lane}_L{l}_{input}"), odd) else { continue };
                            let from = tile.tensor(&format!("L{l}_{input}"), false).unwrap();
                            // (two slots of a chunk state in the staging, one in the lane)
                            let at = if input.starts_with('g') { (rows / 64) as u64 % 2 * (from.bytes() / 2) } else { 0 };
                            assert!(!input.starts_with('g') || from.bytes() == 2 * to.bytes());
                            let from = from.subspan(at, to.bytes()).unwrap();
                            assert!(p.save[landing(odd, rows)].contains(&(from, to)), "lane {lane} L{l} {input} {odd} {rows}");
                            states += 1;
                        }
                    }
                    assert_eq!((states, p.save[landing(odd, rows)].len()), (30 * 4 + 1, 30 * 4 + 1));
                }
                // a place takes no pending rows: a prompt is paused and kept on multiples of 64
                assert_eq!((p.save[0].len(), &p.save[..2]), (30 * 2 + 1, &p.load[..]));
                for (a, b) in p.chunks.iter().chain(&p.save).flatten() {
                    assert!(staging.contains(*a) && own.contains(*b));
                }
                taken.extend(targets(p.chunks.iter().chain(&p.save)));
            }
            let kept = plan.kept(one, model).unwrap();
            for (a, b) in kept.iter().flatten() {
                assert!(staging.contains(*a) && own.contains(*b));
            }
            for (slot, sides) in kept.chunks(2).enumerate() {
                assert_eq!(kept[kept_form(slot, 1)], sides[1]);
                assert_eq!(targets(&sides[..1]), targets(&sides[1..]), "a place takes either side of the chunks");
                taken.extend(targets(sides));
            }
            taken.sort_by_key(|s| s.address());
            assert!(taken.windows(2).all(|w| !w[0].overlaps(w[1])), "two places of the lanes overlap");
            assert_eq!(kept.len(), kept_form(plan.zeros(), 1) + 1);
            saved_as_they_lie(&plan, one, model, &spec);
            cleared_as_they_lie(&plan, one, model);
            // both parities issue one step, inside the arena the widths share
            assert!(widths.iter().chain([plan.step().unwrap()]).map(|p| route_bytes(p).unwrap()).sum::<u64>() <= ROUTE_ARENA);
            assert!(memory.report.matches_plan(memory.planned()) && memory.report.unclassified().is_empty());
        }
    }

    /// Lanes that draft: each owns a copy of all a one-lane load writes and of its drafter's own part,
    /// its steps read the state where the copies put it, and the plan counts every byte.
    #[test]
    fn lanes_that_draft_share_the_weights_alone() {
        let drafter = [1200 << 20, 12 << 20, 21 << 20];
        for (spec, lanes, ctx, slots) in [(fp8(true), 2, 131_072, 3), (fp8(false), 4, 8192, 1), (spec(), 7, 8192, 0)] {
            let (widths, plan, memory) = plans(&spec, lanes, ctx, true, slots, Some(drafter), None, None).unwrap();
            assert_eq!(widths.iter().map(|p| p.rows).collect::<Vec<_>>(), [64, 1, 2, 4, 8, 32, 512]);
            assert!(plan.step().is_none() && memory.planned() <= hbm_limit().unwrap());
            assert!(memory.report.matches_plan(memory.planned()) && memory.report.unclassified().is_empty());
            assert!(widths.iter().chain(plan.steps()).map(|p| route_bytes(p).unwrap()).sum::<u64>() <= ROUTE_ARENA);
            let (one, apart) = (&widths[0].layout, plan.apart().unwrap());
            assert_eq!(plan.steps().map(|p| p.rows).collect::<Vec<_>>(), SHARED.map(|t| lanes.next_power_of_two() * t));
            assert!(plan.steps().all(|p| p.scratch_bytes <= memory.scratch));
            let added: u64 = plan.lines(one).iter().map(|l| l.3).sum();
            assert_eq!(added, plan.model_bytes(one) - one.bytes());
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 200 << 30).unwrap();
            let model = arena.persistent(plan.model_bytes(one), CACHE_LINE).unwrap();
            let scratch = arena.persistent(memory.scratch, CACHE_LINE).unwrap();
            let staging = [model.subspan(one.weights, one.own_bytes()).unwrap(), apart.staging(one, model).unwrap()];
            let mut taken = staging.to_vec();
            let tile = widths[0].bind(model, scratch).unwrap();
            let parts = apart.parts(one, model).unwrap();
            assert_eq!(parts.len(), lanes.next_power_of_two());
            for lane in lanes as usize..parts.len() as usize {
                // (a slot without a lane writes too)
                taken.extend(apart.lane(one, model, lane).unwrap());
            }
            for lane in 0..lanes as usize {
                let own = apart.lane(one, model, lane).unwrap();
                assert_eq!(parts.get(lane).unwrap(), own[0]);
                taken.extend(own);
                let p = plan.pairs(one, model, lane).unwrap();
                for (a, b) in p.chunks.iter().chain(&p.save[2..]).flatten() {
                    assert!(staging.iter().any(|s| s.contains(*a)) && own.iter().any(|s| s.contains(*b)));
                }
                assert!(p.save[..2].iter().flatten().all(|(_, to)| !own.iter().any(|s| s.overlaps(*to))));
                assert!(p.save[2..].iter().all(|to| to.contains(&(staging[1], own[1]))), "the drafter's part moves with the state");
                for t in widths.iter().filter(|p| VERIFY.contains(&p.rows)) {
                    let step = t.bind_lane(model, own[0], scratch, None).unwrap();
                    assert_eq!(step.bank("embed_tokens").ok(), tile.bank("embed_tokens").ok());
                    for l in 0..LAYERS {
                        for input in ["gs", "gk", "gd", "cs_in", "ps_in"] {
                            let name = format!("L{l}_{input}");
                            for (odd, rows) in [(false, 128), (false, 70), (true, 128), (true, 70)] {
                                let (Ok(from), Ok(to)) = (tile.tensor(&name, false), step.tensor(&name, odd)) else { continue };
                                // (each chunk state has a slot for the even and one for the odd chunks)
                                let bytes = if input.starts_with('g') { from.bytes() / 2 } else { from.bytes() / RING };
                                let at = if input.starts_with('g') { rows as u64 / 64 % 2 * bytes } else { 0 };
                                let copy = (from.subspan(at, bytes).unwrap(), to.subspan(at, bytes).unwrap());
                                assert!(p.save[landing(odd, rows)].contains(&copy), "lane {lane} T{} {name} {odd} {rows}", t.rows);
                            }
                        }
                    }
                }
            }
            saved_as_they_lie(&plan, one, model, &spec);
            cleared_as_they_lie(&plan, one, model);
            for sides in plan.kept(one, model).unwrap().chunks(2) {
                assert!(sides.iter().flatten().all(|(a, _)| staging.iter().any(|s| s.contains(*a))));
                taken.extend(targets(sides));
            }
            taken.sort_by_key(|s| s.address());
            assert!(taken.windows(2).all(|w| !w[0].overlaps(w[1])), "two places of the lanes overlap");
        }
    }

    /// The drafter behind a step of 16 lanes is two programs: an operation of one that drafts for all
    /// would wait for more others than the runtime takes. Each lane drafts from its own rows, and only
    /// lanes of different programs have their scores in one place.
    #[test]
    fn the_drafts_of_many_lanes_take_several_programs() {
        use super::super::super::super::draft::{DraftPlan, Geometry, Layout, Seat};
        use super::super::super::drafter::{self, Carve, Mode};
        use super::super::speculate::{seats, shares};
        let (ctx, lanes, mut cfg) = (4096, 16, crate::engine::qwen4::tests::drafter_cfg());
        cfg.nvd = 98_304;
        cfg.plan_context(ctx, 64, true);
        let (widths, plan, memory) = plans(&fp8(true), lanes, ctx, true, 0, Some([1200 << 20, 12 << 20, 21 << 20]), None, None).unwrap();
        let (one, apart) = (&widths[0].layout, plan.apart().unwrap());
        for step in apart.shared.iter().filter(|p| p.rows > lanes) {
            let t = step.rows / lanes;
            let net = DraftPlan::build(&fp8(true), &cfg, Geometry { rows: t, lmax: ctx }).unwrap();
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 200 << 30).unwrap();
            let mut span = |bytes| arena.persistent(bytes, CACHE_LINE).unwrap();
            let (model, scratch) = (span(plan.model_bytes(one)), span(memory.scratch));
            let [weights, whole, taps] = [net.storage.weights, lanes * net.scratch_bytes(Layout::Whole), lanes * 5 * 4096 * t].map(&mut span);
            let shared = step.bind_lanes(model, apart.parts(one, model).unwrap(), scratch).unwrap();
            let target = widths.iter().find(|p| p.rows == t).unwrap();
            let own: Vec<_> = (0..lanes as usize).map(|lane| {
                let mem = Carve { weights, own: span(net.storage.own()), whole, taps, seat: Seat::ALONE };
                (target.bind_lane(model, apart.lane(one, model, lane).unwrap()[0], scratch, None).unwrap(), mem)
            }).collect();
            let programs = shares(lanes, |n| drafter::holds(&net, &seats(&shared, t, &own, 0..n), Mode::Full)).unwrap();
            assert_eq!(programs, [0..8, 8..16], "{t} rows of each");
            let mut taken: Vec<Span> = vec![];
            for program in programs {
                let io: Vec<_> = seats(&shared, t, &own, program.clone()).iter().map(|&(own, rows, mem)| drafter::buffers(&net, own, rows, mem).unwrap()).collect();
                for (i, (lane, a)) in program.zip(&io).enumerate() {
                    assert_eq!(a["tokens"], shared.tensor(&format!("s{lane}_tokens"), false).unwrap());
                    assert!(whole.contains(a["blk_scores"]) && !whole.overlaps(a["next_ids"]));
                    assert!(io[..i].iter().all(|b| !b["blk_scores"].overlaps(a["blk_scores"])), "two lanes of a program write their scores to one place");
                    assert!(taken.iter().all(|b| !b.overlaps(a["next_ids"])), "two lanes write their drafts to one place");
                    taken.push(a["next_ids"]);
                }
            }
            assert_eq!(taken.len(), lanes as usize);
        }
        // any number of lanes: each is in one program, and none has more than it holds
        for (lanes, most) in [(1, 8), (7, 8), (12, 8), (32, 8), (33, 8), (64, 8), (5, 1)] {
            let all = shares(lanes, |n| Ok(n <= most)).unwrap();
            assert!(all.iter().all(|r| r.end - r.start <= most));
            assert_eq!(all.into_iter().flatten().collect::<Vec<_>>(), (0..lanes).collect::<Vec<_>>());
        }
        assert!(shares(4, |_| Ok(false)).is_err());
    }

    /// The groups of every step of a load fit the workspace its prompt tiles have anyway, and its
    /// route words the arena all widths share.
    #[test]
    fn the_groups_of_the_lanes_fit_the_workspace_of_the_load() {
        let drafter = [1200 << 20, 12 << 20, 21 << 20];
        std::thread::scope(|scope| {
            for (spec, lanes, ctx, drafter) in [(spec(), 2, 262_144, Some(drafter)), (spec(), 4, 65_536, Some(drafter)), (spec(), 8, 32_768, Some(drafter)), (fp8(true), 16, 32_768, Some(drafter)), (fp8(true), 64, 16_384, None)] {
                scope.spawn(move || {
                    let (mut widths, mut plan, memory) = plans(&spec, lanes, ctx, true, 1, drafter, None, None).unwrap();
                    let plain: Vec<_> = plan.steps().map(|p| p.scratch_bytes).collect();
                    let mut steps: Vec<_> = widths.iter_mut().filter(|p| !prompt_only(p.rows)).chain(plan.steps_mut()).collect();
                    let grouped = groups::take(&mut steps, 8192).unwrap();
                    assert!(grouped <= memory.scratch, "{lanes} x {ctx}: {} MiB of {}", grouped >> 20, memory.scratch >> 20);
                    let routes = widths.iter().chain(plan.steps()).map(|p| route_bytes(p).unwrap()).sum::<u64>();
                    assert!(routes <= ROUTE_ARENA);
                    // (and a load without room for them goes back to the steps it was planned with)
                    for (p, plain) in plan.steps_mut().iter_mut().zip(plain) {
                        p.ungroup(plain);
                        assert_eq!((p.groups_until(), p.scratch_bytes), (0, plain));
                    }
                });
            }
        });
    }

    #[test]
    fn a_shared_step_has_the_rows_every_lane_needs() {
        let expected: Expected = [1., 1.9, 2.7, 3.3, 3.8, 4.2, 4.5, 4.7];
        let drafts: Vec<i32> = (7..15).collect();
        let lane = |least, tokens: &[f64]| LaneShare { least, tokens: tokens.to_vec() };
        // a lane without drafts, one that has a token left, and one whose drafter has not run yet
        assert_eq!(share(&drafts, &expected, &[], 100), (lane(1, &[1.]), 1));
        assert_eq!(share(&drafts, &expected, &DRAFTS, 1), (lane(1, &[1.]), 1));
        assert_eq!(share(&[], &expected, &DRAFTS, 100), (lane(1, &[1.]), 2));
        // one that may have as many as pay, and one whose request named three
        assert_eq!(share(&drafts, &expected, &DRAFTS, 100), (lane(1, &expected), 2));
        assert_eq!(share(&drafts, &expected, &[3], 100), (lane(4, &expected[..4]), 4));
        assert_eq!(share(&[], &expected, &[3], 100), (lane(4, &[1.; 4]), 4));
        let of = |need, room| options([1, 2, 4].into_iter(), need, room);
        assert_eq!([of(1, 100), of(2, 100), of(4, 100)], [vec![1], vec![2, 4], vec![4]]);
        // near the end of the context, and more drafts than a shared step has rows
        assert_eq!([of(2, 3), of(4, 3), of(8, 100)], [vec![2], vec![], vec![]]);
    }

    #[test]
    fn a_verify_step_starts_with_the_last_token_and_ends_inside_the_context() {
        let drafts: Vec<i32> = (7..15).collect();
        // K=0, one token more, the first step of a request, and what the drafter's scores ask for
        assert_eq!(wanted(&drafts, 8, &[], 100).unwrap(), 1);
        assert_eq!(wanted(&drafts, 8, &DRAFTS, 1).unwrap(), 1);
        assert_eq!(wanted(&[], 0, &DRAFTS, 100).unwrap(), 2);
        assert_eq!(wanted(&[], 0, &[7], 100).unwrap(), 8);
        assert_eq!([2, 4, 8].map(|best| wanted(&drafts, best, &DRAFTS, 100).unwrap()), [2, 4, 8]);
        assert!(wanted(&drafts, 3, &DRAFTS, 100).is_err());
        // the narrowest step with every row wanted, else the widest there is room for
        for (steps, want, room, t) in [
            (&[1usize, 2, 4][..], 8, 100, Some(4)),
            (&[1, 2, 4], 2, 100, Some(2)),
            (&[1, 2, 4], 4, 3, Some(2)),
            (&[8, 1], 2, 100, Some(8)),
            (&[8, 1], 2, 7, Some(1)),
            (&[8], 1, 100, Some(8)),
            (&[8], 1, 7, None),
            (&[], 1, 100, None),
        ] {
            assert_eq!(fitting(steps.iter().copied(), want, room), t, "{steps:?} {want} {room}");
        }
        // a lane verifies as many of its drafts as the step has rows, but those it may not have
        let block = |drafts: &[i32], widths: &[u64], left, t| verify_block(7, drafts, widths, left, t);
        for t in VERIFY.map(|t| t as usize) {
            assert_eq!(block(&drafts, &DRAFTS, 100, t).unwrap(), drafts[..t]);
            assert_eq!(block(&drafts, &[1], 100, t).unwrap(), drafts[..t.min(2)]);
            assert_eq!(block(&drafts, &[7], 100, t).unwrap(), drafts[..t]);
            assert_eq!(block(&drafts, &[], 100, t).unwrap(), [7]);
            assert_eq!(block(&drafts, &DRAFTS, 1, t).unwrap(), [7]);
            assert_eq!(block(&[], &DRAFTS, 100, t).unwrap(), vec![7; t.min(2)]);
        }
        assert!(verify_block(8, &drafts, &DRAFTS, 100, 8).is_err(), "drafts behind another token");
    }

    /// The tiles of a prompt commit their state, start on the grid and end at a row to keep; before
    /// the last 64 rows they are those of a one-lane load.
    #[test]
    fn a_lane_reads_its_prompt_in_tiles_that_commit() {
        let widths = [64, 512, 32];
        for len in [1usize, 2, 16, 17, 32, 33, 40, 64, 65, 96, 512, 513, 1000, 4096, 5000, 8192] {
            let prompt: Vec<i32> = (0..len as i32).collect();
            for keep in [None, Some(64), Some(448), Some(4032)] {
                let (mut pos, mut read) = (0, Vec::<i32>::new());
                while pos < len {
                    let keep = keep.filter(|&at| at > pos && at < len);
                    let (tile, n) = lane_block(&prompt, pos, 8192, &widths, keep, 4096).unwrap();
                    assert!(widths.contains(&tile.len()) && pos.is_multiple_of(64) && n <= tile.len());
                    assert!(tile.len() <= 64 || n == tile.len() && pos + n < len, "a wide tile at the prompt's end");
                    assert!(keep.is_none_or(|at| pos + n <= at) && (pos >= 4096 || pos + n <= 4096));
                    if len - pos > 64 {
                        assert_eq!((tile.clone(), n), request::prompt_block(&prompt, pos, 8192, &widths, true, keep, 4096).unwrap());
                    }
                    read.extend(&tile[..n]);
                    pos += n;
                }
                assert_eq!(read, prompt, "{len} rows, keep {keep:?}");
            }
        }
        // the context ends on the grid, so the last tile has room; no width, no tile
        assert_eq!(lane_block(&[7; 4095], 4032, 4096, &widths, None, 0).unwrap().1, 63);
        assert!(lane_block(&[7; 40], 32, 4096, &widths, None, 0).is_err());
        assert!(lane_block(&[7; 40], 0, 4096, &[32], None, 0).is_err());
        assert!(lane_block(&[7; 40], 40, 4096, &widths, None, 0).is_err());
    }

    /// Lanes that do not fit are refused with what they need and the largest context that fits; what
    /// is optional goes first.
    #[test]
    fn lanes_that_do_not_fit_are_refused_with_the_largest_context() {
        let spec = spec();
        let cfg = |lanes, max_ctx, prefix_slots| EngineConfig { lanes, max_ctx, prefix_slots, ..EngineConfig::new("m".into(), "k".into()) };
        // (64 lanes of 4096 positions fit without either: `grouped_lanes_only_bind_…`)
        let (c, memory, _) = planned(&cfg(16, 32_768, 3), &spec, false).unwrap();
        assert_eq!((c.max_ctx, c.direct_tall, c.prefix_slots), (32_768, Some(true), 3));
        assert!(memory.planned() <= hbm_limit().unwrap());
        let e = planned(&cfg(64, 8192, 3), &spec, false).err().unwrap();
        assert!(e.contains("64 lanes of 8192 positions do not fit") && e.contains("the largest context that fits is 4096"), "{e}");
        assert!(plans(&spec, 1, 4096, false, 0, None, None, None).is_err() && plans(&spec, 65, 4096, false, 0, None, None, None).is_err() && plans(&spec, 2, 4095, false, 0, None, None, None).is_err());
    }

    /// One encoder serves all lanes: its weights and inputs are all that images add to the plan, and its
    /// layers work where the steps of the lanes do.
    #[test]
    fn images_add_one_encoder_to_the_plan_of_the_lanes() {
        let spec = spec();
        let site = Site::Card(crate::engine::direct_vit::qwen_vl::tower(&crate::vision::test_util::qwen38_vision_spec(), 4096).unwrap());
        let [tower, encoding, encoder] = site.hbm_parts().unwrap();
        assert!(tower > 0 && encoding > 0);
        let of = |site| plans(&spec, 3, 8192, false, 1, None, None, site).unwrap().2;
        let (text, images) = (of(None), of(Some(&site)));
        assert_eq!((images.report.part_bytes("vision tower"), images.report.part_bytes("vision workspace")), (tower, encoding));
        assert_eq!(images.scratch, text.scratch.max(encoder));
        // (page padding aside)
        assert!((images.planned() - text.planned()).abs_diff(tower + encoding + images.scratch - text.scratch) < 4096);
        assert!(images.report.matches_plan(images.planned()));
    }

    /// Text lanes that loaded before the lanes read images: the encoder does not fit beside them, so the
    /// server leaves images out where they are only its default.
    #[test]
    fn the_lanes_that_fill_a_card_have_no_room_for_images() {
        let site = Site::Card(crate::engine::direct_vit::qwen_vl::tower(&crate::vision::test_util::qwen38_vision_spec(), 4096).unwrap());
        let of = |site| plans(&fp8(true), 8, 262_144, false, 0, None, None, site).unwrap().2.planned();
        let (text, images) = std::thread::scope(|scope| {
            let [text, images] = [None, Some(&site)].map(|site| scope.spawn(move || of(site)));
            (text.join().unwrap(), images.join().unwrap())
        });
        let limit = hbm_limit().unwrap();
        assert!(text <= limit && limit < images, "{text} and {images} of {limit}");
    }

    /// A step of the lanes reads nothing in the workspace that neither it nor the host wrote for it:
    /// images are encoded there between two of them ([`crate::engine::direct_vit::room`]).
    #[test]
    fn a_step_of_the_lanes_reads_nothing_an_earlier_launch_left() {
        use super::super::super::audit::{audit, inside, overlap};
        let drafter = [1200 << 20, 12 << 20, 21 << 20];
        std::thread::scope(|scope| {
            for (spec, lanes, ctx, drafter) in [(spec(), 4, 40_960, Some(drafter)), (fp8(true), 3, 65_536, Some(drafter)), (fp8(false), 4, 8192, None), (spec(), 16, 8192, None)] {
                scope.spawn(move || {
                    let (widths, plan, memory) = plans(&spec, lanes, ctx, true, 0, drafter, None, None).unwrap();
                    let one = &widths[0].layout;
                    let mut arena = Arena::hbm(0x1001_6000_0000_0000, 200 << 30).unwrap();
                    let model = arena.persistent(plan.model_bytes(one), CACHE_LINE).unwrap();
                    let scratch = arena.persistent(memory.scratch, CACHE_LINE).unwrap();
                    let ids = arena.persistent(64 * 1024, CACHE_LINE).unwrap();
                    let routes = arena.persistent(ROUTE_ARENA, CACHE_LINE).unwrap();
                    for p in plan.steps() {
                        let b = match plan.apart() {
                            Some(apart) => p.bind_lanes(model, apart.parts(one, model).unwrap(), scratch).unwrap(),
                            None => p.bind(model, scratch).unwrap(),
                        };
                        let own = (0..lanes.next_power_of_two()).flat_map(|j| ["ids", "a_in", "cursor", "rp_first"].map(|n| format!("s{j}_{n}")));
                        let names: Vec<String> = own.chain(["L1_ple_emb".to_owned(), "ids".to_owned()]).collect();
                        for odd in [false, true] {
                            let given: Vec<Span> = names.iter().filter_map(|n| b.tensor(n, odd).ok()).collect();
                            let s = Bound { p, b, odd, id_lines: ids.subspan(0, line_bytes(p.rows)).unwrap(), prefill_commit: false }.lower_paired(routes, behind(p).unwrap_or(Reach::whole(p))).unwrap();
                            let mut before = audit(&s.ops, &s.pairs, &s.labels, &vec![vec![]; s.ops.len()]).before;
                            before.retain(|(_, at)| overlap(*at, scratch));
                            assert!(before.iter().any(|(_, at)| inside(b.tensor("L1_ple_emb", odd).unwrap(), *at)));
                            for (call, at) in before {
                                assert!(given.iter().any(|&g| inside(g, at)), "{lanes} x {ctx}, {} rows, odd {odd}: {call} reads {at:x?} of the workspace", p.rows);
                            }
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn grouped_lanes_only_bind_the_lists_used_by_the_publisher() {
        let spec = spec();
        for (lanes, lists) in [(32u64, 4), (64, 5)] {
            let (_, plan, memory) = plans(&spec, lanes, KV_CHUNK, false, 0, None, None, None).unwrap();
            let p = plan.step().unwrap();
            assert_eq!(p.rows, lanes);
            assert_eq!(route_batches(p.rows), lists);
            assert!(p.scratch_bytes < 2 << 30 && memory.planned() <= hbm_limit().unwrap());
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, hbm_limit().unwrap()).unwrap();
            let model = arena.persistent(p.layout.bytes(), CACHE_LINE).unwrap();
            let scratch = arena.persistent(p.scratch_bytes, CACHE_LINE).unwrap();
            let b = p.bind(model, scratch).unwrap();
            let mut ranges = Vec::new();
            for layer in 0..LAYERS {
                let mut plane = |field: &str, bytes| {
                    let key = format!("L{layer}_mw_{field}");
                    let span = b.tensor(&key, false).unwrap();
                    assert_eq!(b.tensor(&key, true).unwrap(), span);
                    assert!(span.overlaps(scratch) && !span.overlaps(model));
                    assert_eq!(span.bytes(), bytes);
                    assert!(span.address().is_multiple_of(CACHE_LINE));
                    ranges.push((span.address(), span.address() + span.bytes()));
                };
                plane("pos", p.rows * 8 * 4);
                plane("scnt", lists * 64 * 4);
                for field in ["xg2", "yb2"] {
                    plane(field, lists * 64 * 8 * 2048 * 2);
                }
                for i in 0..lists {
                    plane(&format!("w{i}_GU"), 64 * 8 * 1024 * 2);
                    plane(&format!("w{i}_ACT"), 64 * 8 * 512 * 2);
                }
                for field in ["GU", "ACT"] {
                    let name = format!("L{layer}_mw_w{lists}_{field}");
                    assert!(b.tensor(&name, false).is_err());
                }
            }
            ranges.sort_unstable();
            assert!(ranges.windows(2).all(|pair| pair[0].1 <= pair[1].0));
        }
    }
}
