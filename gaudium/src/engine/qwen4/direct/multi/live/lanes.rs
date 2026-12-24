//! Several lanes of the block verifier's target at K=0.
//!
//! The prompt tiles of the one-lane load read every prompt on that load's own caches, the staging
//! of [`direct_lanes`]; a batched step of one row a lane decodes. Both run on one copy of the
//! weights: the step's model layout puts what the two have in common where the one-lane load has it
//! and the lanes' own caches and states behind it ([`RowsPlan::beside`]).
//!
//! - **State.** A prompt tile leaves the staging's state on side 0 at slot 0 (`settle`), whatever
//!   its rows. From there it goes to the side of the lane's pair the next step reads, or, when
//!   another lane's prompt comes first, to a place of the lane's own that no step writes.
//! - **Kept positions** are that same state in one of the lane's slots, every 64 rows as on one
//!   lane, and a prompt starts from a slot of zeros.
//! - **Idle lanes** write a row behind the ones they keep (`parked`).
//!
//! With a drafter each lane has a copy of all that lies behind the weights of a one-lane load
//! ([`Apart`]). Lanes that write together share a verify step of the same number of rows each; one
//! that writes alone takes a one-lane load's steps, bound to its copy, as far as the command pages
//! hold them for every lane.
use super::*;
use crate::engine::{
    direct_batch_pick::{HostRows, Lane as ServerLane},
    direct_batch_worker::{request_widths, BatchLaneAdmit, BatchLaneStepResult, LaneServer, Reply as Answered, Serve},
    direct_lanes::{self, Ask, LaneEngine, LaneLoop, LaneStage, StagePairs, Stride, Verified},
    direct_owner::{self, LaneViews},
    lane_reuse::Kept,
    qwen3::prefix_cache::PrefixStats,
    qwen4::KV_CHUNK,
    EngineConfig, GenParams,
};
use crate::engine::qwen4::direct::planner::{Layout, Parts, RING};
use crate::verified::{q4_pair_slot, HbmCat};
use std::time::Duration;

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
        plan.state = plan.lane_state(one, 0)?.iter().map(|s| s.2.next_multiple_of(CACHE_LINE)).sum();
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
    /// ([`Layout::lane_state`]).
    fn lane_state(&self, one: &Layout, lane: usize) -> Result<Vec<(u64, [u64; 2], u64)>> {
        Ok(match &self.decode {
            Decode::Together(step) => step.layout.lane_state(one, lane)?,
            Decode::Apart(apart) => {
                let part = apart.at(one, lane);
                let own = one.committed_state().into_iter().map(|(at, n)| (at[0], at.map(|at| part + at - one.weights), n));
                own.chain([(one.bytes(), [part + one.own_bytes(); 2], apart.drafter[1])]).collect()
            }
        })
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

    /// The staging's state and its place number `n`.
    fn place(&self, one: &Layout, model: Span, n: u64) -> Result<Vec<(Span, Span)>> {
        if n >= self.places() {
            return Err("no such place for a state".into());
        }
        let mut at = self.layout_bytes(one) + n * self.state;
        self.lane_state(one, 0)?
            .into_iter()
            .map(|(from, _, bytes)| {
                let to = model.subspan(at, bytes)?;
                at += bytes.next_multiple_of(CACHE_LINE);
                Ok((model.subspan(from, bytes)?, to))
            })
            .collect()
    }

    /// The places of the kept positions, lane by lane, then the zeros.
    fn kept(&self, one: &Layout, model: Span) -> Result<Vec<Vec<(Span, Span)>>> {
        (self.lanes as u64..self.places()).map(|n| self.place(one, model, n)).collect()
    }

    /// The slot of the zeros behind the kept positions.
    fn zeros(&self) -> usize {
        self.lanes * self.slots as usize
    }

    /// What moves between the staging and lane `lane`. The state's first form is the lane's place,
    /// the others the sides of its pairs ([`landing`]).
    fn pairs(&self, one: &Layout, model: Span, lane: usize) -> Result<StagePairs> {
        let at = |(a, b, bytes): (u64, u64, u64)| -> Result<(Span, Span)> { Ok((model.subspan(a, bytes)?, model.subspan(b, bytes)?)) };
        let state = self.lane_state(one, lane)?;
        let side = |i: usize| state.iter().map(|&(a, to, n)| at((a, to[i], n))).collect::<Result<Vec<_>>>();
        let spare = self.place(one, model, lane as u64)?;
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
            save: vec![spare.clone(), side(0)?, side(1)?],
            load: vec![spare],
            chunks: (0..all).step_by(rows as usize).map(chunk).collect::<Result<_>>()?,
            spared: vec![],
            within: Some([model; 2]),
        })
    }
}

/// The form of [`LanePlan::pairs`] that puts a state where a step of parity `odd` reads it.
// TODO(rusty-bends-overhaul): the side is the one the step's `S_in` binds.
fn landing(odd: bool) -> usize {
    1 + usize::from(q4_pair_slot(false, odd))
}

/// The plans of `lanes` lanes of `ctx` positions without their kernels: the prompt widths, the step
/// and the memory, which may be more than the card has. `wide`: with a prompt tile above 64 rows, or not
/// at all. `drafter`: the bytes of one ([`speculate::Plans::memory`]), with which the lanes decode
/// apart.
fn plans(spec: &ModelSpec, lanes: u64, ctx: u64, wide: bool, slots: u64, drafter: Option<[u64; 3]>) -> Result<(Vec<RowsPlan>, LanePlan, Memory)> {
    let width = super::super::batch::step_width_for_lanes(u32::try_from(lanes)?)?;
    if lanes < 2 {
        return Err("the lanes of a load are at least two".into());
    }
    let limit = hbm_limit()?;
    let mut plans = vec![RowsPlan::build_replay_ctx(spec, RING, ctx)?];
    let plan = match drafter {
        None => LanePlan::new(RowsPlan::build_batched_ctx(spec, width, ctx)?, &plans[0].layout, lanes as usize, slots)?,
        Some(drafter) => {
            for t in VERIFY {
                plans.push(RowsPlan::build_replay_ctx(spec, t, ctx)?);
            }
            let shared = SHARED.iter().filter(|&&t| width * t <= RING);
            let shared = shared.map(|&t| RowsPlan::build_shared_ctx(spec, width, t, ctx, &plans[0].layout)).collect::<std::result::Result<_, _>>()?;
            LanePlan::of(Decode::Apart(Apart { max_ctx: ctx, slots: width as usize, drafter, shared }), &plans[0].layout, lanes as usize, slots)?
        }
    };
    let memory = |plans: &[RowsPlan], arena| Memory::of(spec, Path::new(""), None, plans, None, None, 0, Default::default(), arena, Some(&plan), 0);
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
    widen(spec, ctx, &mut plans, &[&[32]], fits(ARENAS[1]))?;
    if wide {
        widen(spec, ctx, &mut plans, &[&[512, 256, 128]], fits(ARENAS[0]))?;
        if !plans.iter().any(|p| p.prompt_only) {
            return Err("no room for a prompt tile above 64 rows".into());
        }
    }
    let arena = command_arena(true, limit, |arena| Ok(memory(&plans, arena)?.planned()))?;
    let memory = memory(&plans, arena)?;
    Ok((plans, plan, memory))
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
/// The same steps, the first the last to go when the command pages do not hold all: the widest takes
/// any drafts at little more time than a narrower one.
const OWN: [u64; 4] = [8, 1, 2, 4];
/// Rows of each lane in the steps the lanes share. A lane at K=0, and one at the end of its context,
/// has a row in the first.
const SHARED: [u64; 3] = [1, 2, 4];
pub(in crate::engine::qwen4::direct) const DRAFTS: [u64; 3] = [1, 3, 7];

/// Rows a lane wants of its next verify step. `drafts`: the drafter's, the last token first (empty: it
/// has not run behind this row yet, and the step that lets it repeats the token); `best`: the rows it
/// holds worth verifying; `widths`: the drafts the request may have; `left`: the tokens it still takes.
// TODO(rusty-bends-overhaul): 1, 2, 4 or 8 rows, and one of a request that may have no drafts.
fn wanted(drafts: &[i32], best: usize, widths: &[u64], left: usize) -> Result<usize> {
    let most = match widths {
        [] => 1,
        // (one token more needs no drafts)
        _ if left < 2 => 1,
        &[k] => k as usize + 1,
        _ if drafts.is_empty() => 2,
        _ => best,
    };
    if !VERIFY.contains(&(most as u64)) {
        return Err(format!("no verify step of {most} rows").into());
    }
    Ok(most)
}

/// The rows a lane verifies in a step of `t`: its last token, then drafts.
// TODO(rusty-bends-overhaul): they start with the last token and are 1, 2, 4 or 8, no more than `t`.
fn verify_block(last: i32, drafts: &[i32], widths: &[u64], left: usize, t: usize) -> Result<Vec<i32>> {
    // (rows the step has anyway cost nothing: they hold as many drafts as the request may have)
    let most = wanted(drafts, t, widths, left)?.min(t);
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

/// The bytes of the drafter of `cfg` at its context (`None`: it has none).
fn drafter_bytes(cfg: &EngineConfig, spec: &ModelSpec) -> Result<Option<[u64; 3]>> {
    let Some(dir) = drafter_dir(cfg) else { return Ok(None) };
    let targets = [RING, 2, 4, 8].into_iter().map(|t| RowsPlan::build_replay_ctx(spec, t, cfg.max_ctx)).collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(Some(speculate::Plans::create(dir, &cfg.kernels_dir, spec, &targets)?.memory()))
}

fn drafter_dir(cfg: &EngineConfig) -> Option<&Path> {
    cfg.spec.as_ref().and_then(crate::engine::qwen3::spec::SpecConfig::draft_model)
}

/// `cfg` with what its lanes have room for beside their context ([`direct_lanes::lanes_config`]),
/// and the memory plan with it.
fn planned(cfg: &EngineConfig, spec: &ModelSpec) -> Answered<(EngineConfig, Memory)> {
    // (a shorter context needs no larger drafter)
    let drafter = drafter_bytes(cfg, spec).map_err(|e| e.to_string())?;
    let of = |c: &EngineConfig| {
        plans(spec, c.lanes, c.max_ctx, c.direct_tall == Some(true), c.prefix_slots, drafter).map(|(_, _, m)| m).map_err(|e| e.to_string())
    };
    let kept = super::super::super::decode::prefix_slots(cfg);
    let wide = super::super::super::wide_prompt::reads_wide(spec);
    let cfg = direct_lanes::lanes_config(cfg, hbm_limit()?, kept, wide, |c| Ok(of(c)?.planned()))?;
    let memory = of(&cfg)?;
    Ok((cfg, memory))
}

/// The memory plan of the lanes of `cfg` and its total.
pub(crate) fn plan_report(cfg: &EngineConfig, spec: &ModelSpec) -> Answered<(MemReport, u64)> {
    let (_, memory) = planned(cfg, spec)?;
    Ok((memory.report.clone(), memory.planned()))
}

impl Setup {
    /// The load of [`plans`], with its kernels from `pins`. Its prompt tiles always commit their
    /// state: a step of one row a lane has nothing to replay.
    fn lanes(spec: &ModelSpec, pins: &Path, cfg: &EngineConfig) -> Result<Self> {
        let (plans, plan, Memory { scratch, config, report, .. }) =
            plans(spec, cfg.lanes, cfg.max_ctx, cfg.direct_tall == Some(true), cfg.prefix_slots, drafter_bytes(cfg, spec)?)?;
        let (in_place, libraries) = kernels(&plans, pins, true)?;
        let steps = plan.steps().map(|step| proof(step, pins, false)).collect::<Result<_>>()?;
        let draft = drafter_dir(cfg).map(|dir| speculate::Plans::create(dir, pins, spec, &plans)).transpose()?;
        if draft.as_ref().map(speculate::Plans::memory) != plan.apart().map(|a| a.drafter) {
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
            kept: [0; 2],
            parked: Default::default(),
            // (a block of several wide tiles is one lane's: never measured with more)
            block: None,
            lanes: Some((plan, steps)),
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
    Apart(Vec<Turn<'b>>, Vec<Pair<'b>>),
}

/// The verify steps and the drafter of one lane, and where it stands.
struct Turn<'b> {
    pairs: Vec<Pair<'b>>,
    drafter: speculate::Device,
    /// The drafts behind the last step, its last token first, and the rows worth verifying (empty: no
    /// step has run yet).
    next: (Vec<i32>, usize),
    last: Last,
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
}

impl<'a, 'b> Lanes<'a, 'b> {
    fn prepare(mut model: Resident<'a, 'b>, setup: &'b Setup, store: &SafetensorsStore) -> Result<Self> {
        let (plan, libs) = setup.lanes.as_ref().ok_or("a load of one lane")?;
        let one = &setup.plans[0].layout;
        let pages = model.session.s.free_command_pages();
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
        let loaded = model.add_prompt_widths(setup)?;
        if !loaded.contains(&RING) {
            return Err(format!("no room for the {RING}-row prompt programs beside {} lanes{}", plan.lanes, direct_lanes::pool_note(model.session.s)).into());
        }
        let mut decoder = decoder;
        let own = match (&plan.decode, &mut decoder) {
            (Decode::Apart(apart), Decoder::Apart(turns, _)) => Self::own_steps(&mut model, setup, apart, turns)?,
            _ => vec![],
        };
        let widest = loaded.iter().copied().max().unwrap_or(RING);
        let kept = Kept { tile: RING, wide: widest / RING, slots: plan.slots, state: plan.state };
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
        let fresh = Lane::with_limit(&model.session.ple.cfg, plan.max_ctx() as usize);
        Ok(Self {
            eos: model.spec.eos_token_ids.iter().filter_map(|&x| u32::try_from(x).ok()).collect(),
            views: LaneViews::new(u32::try_from(plan.lanes)?),
            widths: loaded.into_iter().map(|t| t as usize).collect(),
            at: vec![fresh; plan.lanes],
            odd: false,
            out: Row::Step(false),
            model,
            plan,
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
        let owns = (0..plan.lanes).map(|lane| apart.lane(one, span, lane)).collect::<Result<Vec<_>>>()?;
        let mut shared = Vec::new();
        for (p, lib) in apart.shared.iter().zip(libs) {
            let free = s.s.free_command_pages();
            let auth = lib.authenticate(rows::Rows::new(p.rows.min(8).try_into()?)?)?;
            let bound = p.bind_lanes(span, apart.parts(one, span)?, s.buf.scratch.span())?;
            let made = Pair::of_bindings(s.s, &mut s.code, s.lease, s.buf, p, &auth, false, false, &[false, true], false, &[bound])
                .map_err(|e| format!("Direct lanes shared T{}: {e}", p.rows))?;
            shared.extend(made);
            eprintln!("[gaudium] Qwen4 Direct step of {} x {} rows takes {} command pages", apart.slots, p.rows / apart.slots as u64, free - s.s.free_command_pages());
        }
        let free = s.s.free_command_pages();
        let parts: Vec<Span> = [apart.staging(one, span)?].into_iter().chain(owns.iter().map(|o| o[1])).collect();
        let (scratch, sram) = (s.buf.scratch.span(), s.buf.sram.map(|b| b.span()));
        let bind = |lane: usize, p: &'b RowsPlan| Ok(p.bind_lane(span, owns[lane][0], scratch, sram)?);
        let (staging, devices) = drafter.prepare_lanes(s, &parts, &setup.plans, bind, &shared, apart.slots as u64).map_err(|e| format!("Direct lanes DFlash2: {e}"))?;
        eprintln!("[gaudium] Qwen4 Direct drafter behind them: {} command pages", free - s.s.free_command_pages());
        s.live.set_notes("loading DFlash2 weights");
        drafter.load(s, devices.first().ok_or("a drafter of no lane")?, model.spec, store)?;
        model.draft = Proposer::Flash(Box::new(staging));
        let turn = |drafter| Turn { pairs: vec![], drafter, next: Default::default(), last: Default::default() };
        Ok(Decoder::Apart(devices.into_iter().map(turn).collect(), shared))
    }

    /// The verify steps of a lane that writes alone, with their drafter: each width for every lane or
    /// for none, as far as the command pages go. Returns the widths.
    // TODO(rusty-bends-overhaul): a width that is left out leaves no program behind.
    fn own_steps(model: &mut Resident<'a, 'b>, setup: &'b Setup, apart: &Apart, turns: &mut [Turn<'b>]) -> Result<Vec<u64>> {
        let (one, drafter) = (&setup.plans[0].layout, setup.draft.as_ref().ok_or("lanes that draft without a drafter")?);
        let Resident { session: s, draft: Proposer::Flash(staging), .. } = model else { return Err("lanes that draft without a drafter".into()) };
        let span = s.buf.model.span();
        let targets = (0..turns.len()).map(|lane| Ok(apart.lane(one, span, lane)?[0])).collect::<Result<Vec<_>>>()?;
        let mut loaded = Vec::new();
        for t in OWN {
            let (p, lib) = setup.plans.iter().zip(&setup.libraries).find(|(p, _)| p.rows == t).ok_or("missing verify width")?;
            let auth = lib.authenticate(rows::Rows::new(t.try_into()?)?)?;
            let free = s.s.free_command_pages();
            let made = Pair::of_lanes(s.s, &mut s.code, s.lease, s.buf, p, &auth, false, setup.prefill_commit, &[false, true], false, &targets).and_then(|pairs| {
                match drafter.add_own(s, staging, turns.iter_mut().map(|t| &mut t.drafter).zip(&pairs)) {
                    Ok(()) => Ok(pairs),
                    Err(e) => super::super::cleanup::finish(Err(e), "release a lane's own steps", super::super::cleanup::release_all(pairs, |p| p.release(s.s))),
                }
            });
            match made {
                Ok(pairs) => {
                    turns.iter_mut().zip(pairs).for_each(|(turn, pair)| turn.pairs.push(pair));
                    loaded.push(t);
                    eprintln!("[gaudium] Qwen4 Direct T{t} steps of {} lanes alone take {} command pages", targets.len(), free - s.s.free_command_pages());
                }
                Err(e) if short_of_pages(&e.to_string()) => {
                    eprintln!("[gaudium] Qwen4 Direct T{t} steps of {} lanes alone: no room in the command pages ({} free), left out", targets.len(), s.s.free_command_pages());
                }
                Err(e) => return Err(format!("Direct lanes T{t}: {e}").into()),
            }
        }
        Ok(loaded)
    }

    /// The lane at the start of a prompt whose first `rows` rows are read.
    fn lane_at(&self, read: &[i32]) -> Lane {
        let mut lane = Lane::with_limit(&self.model.session.ple.cfg, self.plan.max_ctx() as usize);
        (lane.pos, lane.rp_first) = (read.len(), read.len());
        lane.ctx.advance(read);
        lane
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
        let loaded: &[u64] = if self.drafts() { &DRAFTS } else { &[] };
        // (the parent refused a width that is not loaded)
        request_widths(loaded, params).unwrap_or_default()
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
        match self.draft_widths(params).as_slice() {
            [] => self.method(),
            [1] => "dflash2 K=1 Direct-SCAL lanes",
            [3] => "dflash2 K=3 Direct-SCAL lanes",
            [7] => "dflash2 K=7 Direct-SCAL lanes",
            _ => "dflash2 K=1,3,7 Direct-SCAL lanes",
        }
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
        let Decoder::Apart(turns, steps) = &mut self.decoder else { return Err("lanes without verify steps".into()) };
        let limit = self.plan.max_ctx() as usize;
        let (mut want, mut room) = (1, limit);
        for (ask, widths) in asks.iter().zip(&widths) {
            let at = self.at.get(ask.lane).ok_or("no such lane")?;
            if at.pos != ask.pos || at.odd != self.odd {
                return Err(format!("lane {} asks for row {}, its state is behind another", ask.lane, ask.pos).into());
            }
            let next = &turns[ask.lane].next;
            want = want.max(wanted(&next.0, next.1, widths, ask.left)?);
            room = room.min(limit - ask.pos);
        }
        let s = &mut self.model.session;
        s.lease.before_program()?;
        let alone = match asks {
            [ask] => fitting(turns[ask.lane].pairs.iter().map(|p| p.plan.rows as usize), want, room),
            _ => None,
        };
        let of_all = self.plan.apart().ok_or("lanes without verify steps")?.slots;
        let t = alone.or_else(|| fitting(steps.iter().map(|p| p.plan.rows as usize / of_all), want, room)).ok_or("no verify step has room")?;
        let mut used = Vec::new();
        let mut inputs = Vec::new();
        for (ask, widths) in asks.iter().zip(&widths) {
            let mut input = verify_block(ask.last, &turns[ask.lane].next.0, widths, ask.left, t)?;
            used.push(input.len());
            input.resize(t, ask.last);
            inputs.push(input);
        }
        let greedy = if alone.is_some() {
            let (turn, at) = (&mut turns[asks[0].lane], &mut self.at[asks[0].lane]);
            let ahead = s.ahead.take();
            std::mem::swap(&mut s.pairs, &mut turn.pairs);
            let done = s.step(at, &inputs[0]);
            std::mem::swap(&mut s.pairs, &mut turn.pairs);
            s.ahead = ahead;
            vec![done?.tokens]
        } else {
            let step = steps.iter().find(|p| p.plan.rows as usize == of_all * t).ok_or("missing shared step")?;
            let mut seats: Vec<Seat<'_>> = (0..of_all).map(|lane| Seat::Parked(parked.get(lane).map_or(0, |&row| row as usize))).collect();
            for (lane, at) in self.at.iter_mut().enumerate() {
                if let Some(j) = asks.iter().position(|ask| ask.lane == lane) {
                    seats[lane] = Seat::Lane(at, &inputs[j]);
                }
            }
            let mut all = s.step_shared(step, &mut seats, t, self.odd)?;
            asks.iter().map(|ask| std::mem::take(&mut all[ask.lane])).collect()
        };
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
        let Decoder::Apart(turns, steps) = &self.decoder else { return Err("lanes without verify steps".into()) };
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

    // The drafter reads the step's activations, which the next step of any lane writes over: it runs
    // before that.
    fn verify_done(&mut self, lane: usize, picked: &[i32], left: usize, params: &GenParams) -> Result<()> {
        let widths = self.draft_widths(params);
        let Decoder::Apart(turns, _) = &mut self.decoder else { return Err("lanes without verify steps".into()) };
        let (turn, at, s) = (&mut turns[lane], &mut self.at[lane], &mut self.model.session);
        let Last { input, greedy, shared, padded, .. } = std::mem::take(&mut turn.last);
        let n = picked.len();
        if n == 0 || n > input.len() || picked[..n - 1] != input[1..n] {
            return Err("picks that are not the step's".into());
        }
        if input.len() > 1 && !widths.is_empty() {
            let mut reply = Reply { tokens: greedy, count: n, repicked: false };
            picked.iter().enumerate().for_each(|(row, &id)| reply.replace(row, id));
            // (the card may have accepted rows this lane did not ask for)
            reply.repicked |= padded;
            s.lease.before_program()?;
            let drafts = turn.drafter.propose(s, at, &reply, n, false, false, shared)?;
            let best = turn.drafter.choose(s, input.len(), left)?;
            turn.next = (drafts, best);
        }
        at.advance(&input, n, false)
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
        if base == 0 {
            self.stage.resume(self.model.session.s, lane, lane, 0, self.plan.zeros())?;
            self.at[lane] = self.lane_at(&[]);
        } else {
            self.stage.stage(self.model.session.s, lane, base, 0)?;
            if self.at[lane].pos != base {
                self.at[lane] = self.lane_at(&prompt[..base]);
            }
        }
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
        let (reply, committed) = s.step_with(&mut at, &input, None, Some(n), next)?;
        if !committed {
            return Err("a lane's prompt tile committed no state".into());
        }
        if let Proposer::Flash(drafter) = &self.model.draft {
            // (its proposal behind the prompt's last row is the lane's first step's)
            drafter.propose(s, &at, &reply, n, true, true, false)?;
        }
        at.advance(&input, n, true)?;
        if n == input.len() {
            s.settle(&mut at, n, true)?;
        } else {
            let settle = s.settle.as_ref().ok_or("prompt tiles without their state copies")?;
            settle.short(s.s, s.buf.model, &s.pairs[0].plan.layout, &mut at)?;
        }
        if !at.settled() || at.pos != end {
            return Err("a lane's prompt tile left another state".into());
        }
        self.at[lane] = at;
        self.out = Row::Prompt { lane, t: input.len(), row: n - 1, token: reply.tokens[n - 1] };
        self.stage.read(lane, end, 0)?;
        Ok(end)
    }

    fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
        self.model.session.lease.before_program()?;
        self.stage.done(self.model.session.s, lane, rows, landing(self.odd))?;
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
        self.stage.resume(self.model.session.s, lane, from, rows, slot)?;
        // (the next tile reads the prompt up to there)
        self.at[lane].pos = 0;
        self.views.cached(self.model.session.live, lane, rows);
        Ok(())
    }

    fn keep(&mut self, slot: usize) -> Result<()> {
        self.model.session.lease.before_program()?;
        self.stage.keep(self.model.session.s, slot)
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
            return Err("stop requested between steps".into());
        }
        let t = step.plan.rows as usize;
        let last = step.plan.max_ctx as i32 - 1;
        let (mut tokens, mut at) = (vec![0i32; t], vec![0i32; t]);
        let mut ple = vec![0u8; 4096 * t];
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
        let mut lines = vec![0; t * CACHE_LINE as usize];
        for (line, id) in lines.chunks_exact_mut(CACHE_LINE as usize).zip(&tokens) {
            line[..4].copy_from_slice(&id.to_le_bytes());
        }
        s.s.upload_range(s.buf.ids, 0, &lines)?;
        for (lane, row) in at.iter().enumerate() {
            put(s, &format!("s{lane}_cursor"), &row.to_le_bytes())?;
        }
        for part in &step.programs[usize::from(odd)] {
            s.lease.before_program()?;
            let r = s.s.run(&part.program)?;
            if r.mme_passthrough != part.stock || !rows::counters(step.widths, part.batches, r.mme_patched.into(), r.mme_skipped.into()) {
                return Err(format!(
                    "lanes step routing {}/{}/{} expected stock={}",
                    r.mme_patched, r.mme_skipped, r.mme_passthrough, part.stock
                )
                .into());
            }
        }
        self.odd = !odd;
        self.out = Row::Step(odd);
        Ok(())
    }

    // TODO(rusty-bends-overhaul): a token read off the card is one of the vocabulary.
    fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        let b = self.plan.lanes;
        let tokens = match self.out {
            Row::Step(odd) => words(&self.read(self.step()?.bindings.tensor("tokens", odd)?)?)?,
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

    fn lane_advanced(&mut self, lane: usize, pos: usize, elapsed: Duration) {
        self.views.advanced(self.model.session.live, lane, pos, elapsed);
    }

    fn lane_retired(&mut self, lane: usize) {
        self.views.retire(lane);
    }

    fn lanes_stepped(&mut self) {
        self.views.completed(self.model.session.live);
    }

    fn lanes_cleared(&mut self) {
        self.views.clear(self.model.session.live);
    }

    fn lane_starts(&mut self, _lane: usize, request: &mut ServerLane<u32>) -> Result<()> {
        let prompt: Vec<i32> = request.prompt.iter().map(|&t| t as i32).collect();
        super::super::batch::validate_request(&prompt, &request.params, self.max_ctx())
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

    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.lanes.prefix_stats()
    }

    fn prefix_stats_of(&self, lane: usize) -> Option<PrefixStats> {
        self.lanes.prefix_stats_of(lane)
    }

    fn clear_all(&mut self) {
        self.lanes.clear(&mut self.engine);
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], host: HostRows<'_>) -> Answered<BatchLaneStepResult> {
        let done = self.lanes.step(&mut self.engine, admits, cancels, host);
        if done.is_err() {
            self.engine.views.ended(self.engine.model.session.live, "error");
        }
        done.map_err(|e| e.to_string())
    }
}

/// Loads the target with `cfg.lanes` lanes, hands them to `serve` and closes the card. `parent`: the
/// process that holds the card's queue for this one.
pub(crate) fn serve(cfg: &EngineConfig, h6: &Path, parent: Option<u32>, serve: Serve<'_>) -> Answered<()> {
    use super::super::batch::{firmware, load_h6, open_compact_session, open_ple, verify_h6};
    let (spec, fp8) = model_spec(cfg)?;
    let ple_prefix_reserve = crate::engine::qwen4::ple_storage::direct_prefix_reserve(cfg);
    crate::engine::qwen4_ple::plan_direct_ple_dir(&cfg.model_dir, cfg.ple_tier, ple_prefix_reserve)?;
    let (cfg, _) = planned(cfg, &spec)?;
    let setup = Setup::lanes(&spec, &cfg.kernels_dir, &cfg).map_err(|e| e.to_string())?;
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
    let mut session = open_compact_session(firmware, setup.config, &lease)?;
    let served = (|| -> Result<()> {
        session.install_h6(&coefficients)?;
        let model = setup.load(&mut session, &lease, &live, &ple, &store, &spec, &fp8, None, &cfg.kernels_dir)?;
        let engine = Lanes::prepare(model, &setup, &store)?;
        lease.before_program()?;
        live.set_phase("idle", "Direct-SCAL lanes ready");
        if let Err(e) = ple.start_direct_ram(cfg.ple_tier.unwrap_or_default(), ple_prefix_reserve) {
            eprintln!("[gaudium] PLE background RAM loader not started: {e}");
        }
        let mut server = Server { lanes: LaneLoop::new(&engine), engine, ledger: setup.report.totals() };
        serve(&mut server)?;
        server.engine.model.session.verify()
    })();
    ple.log_direct_stats("total");
    live.set_phase("closing", "releasing Direct-SCAL lanes");
    let closed = session.close();
    direct_owner::finish_command(served.map_err(|e| e.to_string()), closed)
}

/// The plan for [`plan_report`] of a model directory.
pub(crate) fn report(cfg: &EngineConfig) -> Answered<(ModelSpec, MemReport, u64)> {
    let (spec, _) = model_spec(cfg)?;
    let (report, total) = plan_report(cfg, &spec)?;
    Ok((spec, report, total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    fn spec() -> ModelSpec {
        let mut spec = crate::engine::qwen4::tests::spec_35b();
        spec.moe_routed = true;
        spec
    }

    /// The checkpoint as `--precision fp8` (`dense`) or `hybrid-moe-fp8` loads it.
    fn fp8(dense: bool) -> ModelSpec {
        let spec = super::super::super::super::decode::resolved_fp8_spec(dense);
        assert!(spec.moe_routed && spec.fp8_moe_experts && spec.fp8_weights == dense);
        spec
    }

    /// The step of the lanes reads the weights where the prompt programs do, and writes nothing of
    /// theirs: every lane's caches and states, and every place for a state, are bytes of their own.
    #[test]
    fn the_lanes_share_the_weights_and_own_everything_they_write() {
        for (spec, lanes, ctx, slots) in [(spec(), 3, 8192, 3), (fp8(true), 2, 262_144, 0)] {
            let (widths, plan, memory) = plans(&spec, lanes, ctx, true, slots, None).unwrap();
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
            assert!(shared <= one.weights && one.weights - shared < 1 << 20, "{shared} of {} shared", one.weights);
            let own = model.subspan(one.bytes(), model.bytes() - one.bytes()).unwrap();
            let staging = model.subspan(one.weights, one.bytes() - one.weights).unwrap();
            let mut taken: Vec<Span> = Vec::new();
            for lane in 0..lanes as usize {
                let p = plan.pairs(one, model, lane).unwrap();
                assert!(p.chunks.len() as u64 <= CHUNKS && p.save.len() == 3);
                assert_eq!(p.chunks.iter().flatten().map(|c| c.0.bytes()).sum::<u64>(), one.kv);
                // the state goes where the next step of either parity reads it
                for odd in [false, true] {
                    for l in 0..LAYERS {
                        for (kind, input) in [("S", "S_in"), ("cs", "cs_in"), ("ps", "ps_in")] {
                            let Ok(to) = step.tensor(&format!("s{lane}_L{l}_{input}"), odd) else { continue };
                            let from = tile.tensor(&format!("L{l}_{input}"), false).unwrap().subspan(0, to.bytes()).unwrap();
                            assert!(p.save[landing(odd)].contains(&(from, to)), "lane {lane} L{l} {kind} {odd}");
                        }
                    }
                }
                for (a, b) in p.chunks.iter().chain(&p.save).flatten() {
                    assert!(staging.contains(*a) && own.contains(*b));
                    taken.push(*b);
                }
            }
            for (a, b) in plan.kept(one, model).unwrap().iter().flatten() {
                assert!(staging.contains(*a) && own.contains(*b));
                taken.push(*b);
            }
            taken.sort_by_key(|s| s.address());
            assert!(taken.windows(2).all(|w| !w[0].overlaps(w[1])), "two places of the lanes overlap");
            assert_eq!(plan.kept(one, model).unwrap().len(), plan.zeros() + 1);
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
            let (widths, plan, memory) = plans(&spec, lanes, ctx, true, slots, Some(drafter)).unwrap();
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
                for (a, b) in p.chunks.iter().chain(&p.save[1..]).flatten() {
                    assert!(staging.iter().any(|s| s.contains(*a)) && own.iter().any(|s| s.contains(*b)));
                }
                assert!(p.save[0].iter().all(|(_, to)| !own.iter().any(|s| s.overlaps(*to))));
                assert!(p.save[1..].iter().all(|side| side.contains(&(staging[1], own[1]))), "the drafter's part moves with the state");
                for t in widths.iter().filter(|p| VERIFY.contains(&p.rows)) {
                    let step = t.bind_lane(model, own[0], scratch, None).unwrap();
                    assert_eq!(step.bank("embed_tokens").ok(), tile.bank("embed_tokens").ok());
                    for l in 0..LAYERS {
                        for input in ["S_in", "cs_in", "ps_in"] {
                            let name = format!("L{l}_{input}");
                            for odd in [false, true] {
                                let (Ok(from), Ok(to)) = (tile.tensor(&name, false), step.tensor(&name, odd)) else { continue };
                                let side = &p.save[landing(odd)];
                                let bytes = side.iter().find(|(a, _)| a.address() == from.address()).map(|(a, _)| a.bytes()).unwrap();
                                let copy = (from.subspan(0, bytes).unwrap(), to.subspan(0, bytes).unwrap());
                                assert!(side.contains(&copy), "lane {lane} T{} {name} {odd}", t.rows);
                            }
                        }
                    }
                }
            }
            for (a, b) in plan.kept(one, model).unwrap().iter().flatten() {
                assert!(staging.iter().any(|s| s.contains(*a)));
                taken.push(*b);
            }
            taken.sort_by_key(|s| s.address());
            assert!(taken.windows(2).all(|w| !w[0].overlaps(w[1])), "two places of the lanes overlap");
        }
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
        let (c, memory) = planned(&cfg(16, 32_768, 3), &spec).unwrap();
        assert_eq!((c.max_ctx, c.direct_tall, c.prefix_slots), (32_768, Some(true), 3));
        assert!(memory.planned() <= hbm_limit().unwrap());
        let e = planned(&cfg(64, 8192, 3), &spec).err().unwrap();
        assert!(e.contains("64 lanes of 8192 positions do not fit") && e.contains("the largest context that fits is 4096"), "{e}");
        assert!(plans(&spec, 1, 4096, false, 0, None).is_err() && plans(&spec, 65, 4096, false, 0, None).is_err() && plans(&spec, 2, 4095, false, 0, None).is_err());
    }

    #[test]
    fn grouped_lanes_only_bind_the_lists_used_by_the_publisher() {
        let spec = spec();
        for (lanes, lists) in [(32u64, 4), (64, 5)] {
            let (_, plan, memory) = plans(&spec, lanes, KV_CHUNK, false, 0, None).unwrap();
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
