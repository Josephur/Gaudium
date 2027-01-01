//! Several lanes of an Inkling 2 load, behind the shared lane driver ([`crate::engine::direct_lanes`]).
//!
//! The buffers of a one-lane load are the staging: the prompt programs read every lane's prompt there,
//! and a prompt that is read moves into the lane's own caches, rings and histories
//! ([`plan::of_lane`]). From there a lane writes in one of two ways, each with the bits of one lane alone:
//!
//! - a step of its own: the programs of a one-lane step on that lane's buffers;
//! - a step the writing lanes share: their rows go through every product together, but for the
//!   attention, which each lane runs over its own caches. With drafts, each lane's block comes before
//!   it and its context behind it.
//!
//! [`pace::Pace`] takes the way that makes the most tokens a millisecond, by what the steps took.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::image::Pictures;
use super::pace;
use super::plan::{self, kept_name, Place, Plan, CARRY};
use super::prompt::Programs;
use super::reuse;
use super::runtime::{check_host, Engine as Card, Turn};
use super::worker::{admit, holds_readers, Admitted, METHODS};
use crate::engine::direct_close::{both, Left};
use crate::engine::direct_refusal::preparation_failed;
use crate::engine::direct_batch_pick::{HostRows, Lane};
use crate::engine::direct_batch_worker::{self, BatchLaneAdmit, BatchLaneServer, LaneServer, Reply, Stepped};
use crate::engine::direct_experts::pieces;
use crate::engine::direct_files::Files;
use crate::engine::direct_host::{self, Copies, HostSide};
use crate::engine::direct_image::ImageLimits;
use crate::engine::direct_lanes::{Ask, LaneEngine, LaneLoop, LaneProgress, LaneStage, Refused, StagePairs, Stride, Verified};
use crate::engine::direct_state::PromptState;
use crate::engine::direct_steer::{self, LaneSteerState, SteerStart};
use crate::engine::inkling2::IkDims;
use crate::engine::insight::direct::lanes::{LaneEvent, StepPlanes};
use crate::engine::lane_media::{Fault, LaneImages};
use crate::engine::lane_reuse::{Kept, Shelves};
use crate::engine::shared::prefix_cache::{ImageId, PrefixStats};
use crate::engine::shared::spec::{DraftBudget, StepTook};
use crate::engine::{EngineConfig, GenParams};
use crate::vision::{PreparedImage, VisionReport, VisionSpec};
use g2cf_exec::arena::Span;
use std::collections::BTreeMap;
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// What the engine keeps of a lane beside its buffers.
#[derive(Default)]
struct Seat {
    /// Tokens of the request's prompt.
    prompt: usize,
    /// What chooses the drafts of its steps (`None`: it makes none).
    drafts: Option<DraftBudget>,
    /// The row of its last pass whose context the next block starts from.
    markov: u64,
    /// The drafts of its last step.
    last: u64,
    /// What that step took of its request's time (`None`: others paid for its drafts).
    took: Option<StepTook>,
    /// Its first row in that step.
    row: usize,
    /// The programs its prompt's tiles prepared and released, and those of the steps it waited for.
    read: Programs,
    wrote: Programs,
}

impl Seat {
    /// What a step with `drafts` drafts makes of tokens, `left` at most.
    fn tokens(&self, drafts: u64, left: usize) -> f64 {
        pace::tokens(self.drafts.as_ref(), drafts, left)
    }
}

/// A step that lanes share: the part of each, the rows of all, and what each lane that asked pays for the
/// drafts in it, in plain steps ([`DraftBudget::share`]).
struct Shared {
    turns: Vec<Turn>,
    rows: u64,
    parts: Vec<Option<f64>>,
}

/// The lanes of an open load.
pub(super) struct Engine {
    card: Card,
    stage: Option<LaneStage>,
    kept: Kept,
    /// The images of the lanes' requests (`None`: the load reads text alone).
    pictures: Option<Pictures>,
    /// The draft counts of the load.
    counts: Vec<u64>,
    eos: Vec<u32>,
    seats: Vec<Seat>,
    /// Lanes that still have a step of their own to take in this round: a shared one would write rows of
    /// those that had theirs.
    apart: usize,
    /// The lane whose prompt ended last, and the choice behind it.
    first: (usize, i32),
    /// Per-lane activation steering state (`None` when `--steer` is off).
    steer: Option<LaneSteerState>,
    /// Shared host-side committed-row reader for per-token steering readouts (`None` when `--steer` is off).
    host_rows: Option<crate::engine::insight::direct::host_rows::HostRows>,
    /// Per-token steering readout state (`None` when `--steer` is off).
    steer_readout: Option<direct_steer::SteerReadout>,
    /// Where the last step left its rows.
    planes: StepPlanes,
}

/// What moves between the buffers the prompts are read on and place `place`: the state behind the rows
/// (of a lane) whole, the caches by chunks.
fn stage_pairs(d: &IkDims, plan: &Plan, at: &BTreeMap<String, Span>, within: Span, place: Place) -> Result<StagePairs> {
    let of = |place| reuse::state(d, plan, at, place, within);
    let carry = at.get(CARRY).copied().zip(at.get(&place.name(CARRY)).copied());
    of(None)?.stage_pairs(&of(Some(place))?, carry, [within; 2])
}

/// The copies of the state the prompts leave into every kept position's place, the lanes' first.
fn kept_pairs(d: &IkDims, plan: &Plan, at: &BTreeMap<String, Span>, within: Span) -> Result<Vec<Vec<(Span, Span)>>> {
    let places = (0..plan.keep.places(plan.lanes as u64)).map(|i| at.get(&kept_name(i)).copied().ok_or("a kept position without its place"));
    reuse::state(d, plan, at, None, within)?.kept_pairs(&places.collect::<std::result::Result<Vec<_>, _>>()?, [within; 2])
}

impl Engine {
    /// The copies between the buffers the prompts are read on, the lanes and what they keep.
    fn prepare_stage(card: &mut Card) -> Result<LaneStage> {
        let (d, plan, at) = (card.model.d.clone(), card.model.plan.clone(), card.buffers().clone());
        let (lanes, shelves, within) = (plan.lanes, plan.keep.shelves as usize, card.area().span());
        let (session, lease) = card.card();
        lease.before_program()?;
        let before = session.free_command_pages();
        let place = |i: usize| if i < lanes { Place::Lane(i) } else { Place::Shelf(i - lanes) };
        let stage = LaneStage::prepare(session, lanes, (shelves, 1), d.chunk as usize, |i| stage_pairs(&d, &plan, &at, within, place(i)), &kept_pairs(&d, &plan, &at, within)?)?;
        eprintln!("[ik2-direct] {lanes} lanes: {} command pages of copies, {} free", before - session.free_command_pages(), session.free_command_pages());
        if crate::engine::direct_owner::wide_commands(lanes) == 0 {
            eprintln!("[ik2-direct] {lanes} lanes without the 224 MiB command area (GAUDIUM_DIRECT_ROUTED_PROFILE, docs/g2cfirm.md): their steps are prepared again and again, and several requests may take longer together than one after the other");
        }
        Ok(stage)
    }

    /// Host memory behind the lanes' kept prompts (`--cache-ram`), and their files (`--prompt-store`).
    fn saved(&mut self, cfg: &EngineConfig) -> Result<(Option<Vec<HostSide>>, Option<Files>)> {
        let slots = self.kept.slots;
        let lane = |j: usize| -> Result<_> {
            let of = (0..slots).map(|i| self.card.buffers().get(&kept_name(j as u64 * slots + i)).copied().ok_or("a lane without its kept positions"));
            Ok((self.card.state(Some(Place::Lane(j)))?, of.collect::<std::result::Result<Vec<_>, _>>()?))
        };
        let lanes = (0..self.seats.len()).map(lane).collect::<Result<Vec<_>>>()?;
        let (key, area) = (reuse::key(&self.card.model.d, &self.card.model.plan, cfg), self.card.area());
        let (session, lease) = self.card.card();
        PromptState::open_lanes(session, &lanes, &[area], cfg.prompt_store.as_ref(), &key, &|| lease.before_program().map_err(|e| e.to_string()))
    }

    /// The staging, for one of its moves.
    fn staged<T>(&mut self, f: impl FnOnce(&mut LaneStage, &mut g2cf_exec::runtime::dag::DagSession) -> Result<T>) -> Result<T> {
        let (session, lease) = self.card.card();
        lease.before_program()?;
        f(self.stage.as_mut().ok_or("a load without its staging")?, session)
    }

    /// The drafts lane `ask` may have in a step: none where a token is forced, or is the reply's last.
    fn room(&self, ask: &Ask<'_>) -> u64 {
        let made = ask.pos + 1 - self.seats[ask.lane].prompt;
        let forced = ask.params.force_tokens.as_ref().is_some_and(|f| made < f.len());
        if forced || ask.left <= 1 { 0 } else { self.card.drafts_at(ask.pos as u64) as u64 }
    }

    /// The drafts of lane `ask`'s own step ([`Pace::drafts`]).
    // TODO(proof #1217): own_drafts(ask) <= room(ask).
    fn own_drafts(&self, ask: &Ask<'_>) -> u64 {
        self.card.choose(Some(Place::Lane(ask.lane)), self.seats[ask.lane].drafts.as_ref(), ask.pos as u64, self.room(ask) as usize, ask.left)
    }

    /// The step the lanes that ask share, if it makes more tokens a millisecond than steps of their own.
    /// One with drafts is a choice only where the lanes that draft can pay for it. Its programs name the buffers of its lanes, so there is
    /// a step for every two lanes and for each group of four, and so on ([`plan::group`]): resting lanes
    /// fill it, which write behind the rows they keep. One without drafts that is not prepared yet has to pay for its
    /// preparation in the steps that can follow, of lanes that draft none ([`pace::Pace::join`]).
    // TODO(proof #1217): every lane that asks has one part, and every part lies inside the context.
    fn shared(&self, asks: &[Ask<'_>], parked: &[u32]) -> Option<Shared> {
        let ctx = self.max_ctx() as u64;
        let block = self.card.model.drafter.as_ref().map_or(1, |g| g.c.block);
        let (mut own, mut tokens) = (0.0, 0.0);
        let steps = asks.iter().map(|a| a.left as f64 / self.seats[a.lane].tokens(self.own_drafts(a), a.left)).fold(f64::MAX, f64::min);
        for a in asks {
            let n = self.own_drafts(a);
            own += self.card.pace.ms(1, n + 1, self.card.own_ready(Some(Place::Lane(a.lane)), a.pos as u64, n), steps);
            tokens += self.seats[a.lane].tokens(n, a.left);
        }
        let mut lanes: Vec<usize> = asks.iter().map(|a| a.lane).collect();
        lanes.sort_unstable();
        let mut choice = pace::Choice::over(tokens / own);
        let plain = asks.iter().all(|a| self.seats[a.lane].drafts.is_none());
        for (n, rows) in plan::shared_shapes(self.seats.len(), block) {
            let Some(group) = plan::group(n, self.seats.len(), &lanes) else { continue };
            // (a count the user named is taken, not the fastest)
            if !asks.iter().all(|a| self.seats[a.lane].drafts.as_ref().is_none_or(|p| p.allows(rows - 1, self.room(a)))) {
                continue;
            }
            let turn = |a: &Ask<'_>| {
                let seat = &self.seats[a.lane];
                let drafts = rows > 1 && self.room(a) >= rows - 1 && seat.drafts.as_ref().is_some_and(|p| p.has(rows - 1));
                Turn { lane: a.lane, tok: a.last, pos: a.pos as u64, drafts, follow: seat.drafts.is_some(), markov: seat.markov }
            };
            let resting = |lane: usize| Turn { lane, tok: 0, pos: parked[lane].into(), drafts: false, follow: false, markov: 0 };
            let turns: Vec<Turn> = group.into_iter().map(|lane| asks.iter().find(|a| a.lane == lane).map_or_else(|| resting(lane), turn)).collect();
            let made: f64 = asks.iter().map(|a| self.seats[a.lane].tokens(if turns.iter().any(|t| t.lane == a.lane && t.drafts) { rows - 1 } else { 0 }, a.left)).sum();
            if turns.iter().any(|t| t.pos + rows > ctx) {
                continue;
            }
            let ready = self.card.shared_ready(&turns, rows);
            let join = plain && rows == 1 && !ready.0;
            let ms = if join {
                let rounds = pace::rounds(asks.iter().map(|a| (a.left, a.pos)), ready.1 * self.card.model.d.chunk);
                let alone = asks.iter().map(|a| self.card.alone(Some(Place::Lane(a.lane)), a.pos as u64));
                let Some(ms) = self.card.pace.join((n, ready.1), rounds, alone, steps) else { continue };
                ms
            } else {
                self.card.pace.ms(n, rows, ready, steps)
            };
            let rate = made / ms;
            if !choice.wants(join, rate) {
                continue;
            }
            let parts = if rows == 1 {
                Some(vec![Some(0.0); asks.len()])
            } else {
                let seen = |a: &Ask<'_>| self.seats[a.lane].drafts.as_ref().filter(|_| turns.iter().any(|t| t.lane == a.lane && t.drafts));
                self.card.pace.share(n, [ready.1, self.card.shared_ready(&turns, 1).1], rows, &asks.iter().map(seen).collect::<Vec<_>>())
            };
            if let Some(parts) = parts {
                choice.take(join, rate, Shared { turns, rows, parts });
            }
        }
        choice.done()
    }

    fn check_steer_fault(&self) -> Result<()> {
        if let Some(st) = &self.steer {
            st.check_fault("Inkling 2 Direct")?;
        }
        Ok(())
    }

    fn upload_steer_doses(&mut self, doses: &[f32]) -> Result<()> {
        if let Err(e) = self.card.steer_set_doses(doses) {
            if let Some(st) = &mut self.steer {
                st.record_fault(e.clone());
            }
            return Err(e.into());
        }
        Ok(())
    }

    /// A step the lanes `asks` share.
    fn step_shared(&mut self, asks: &[Ask<'_>], Shared { turns, rows, parts }: &Shared) -> Result<Vec<Verified>> {
        let rows = *rows;
        let doses: Option<Vec<f32>> = self.steer.as_ref().map(|st| {
            turns
                .iter()
                .map(|t| if asks.iter().any(|a| a.lane == t.lane) { st.active_dose(t.lane) } else { 0.0 })
                .collect()
        });
        if let Some(d) = &doses {
            self.upload_steer_doses(d)?;
        }
        let read = self.card.lanes_step(turns, rows)?;
        self.planes = StepPlanes::Set { each: self.card.width, lanes: turns.iter().fold(0, |set, t| set | 1 << t.lane) };
        if let Some(d) = &doses {
            if let Some(st) = self.steer.as_mut().filter(|st| st.should_verify()) {
                self.card.verify_steer_step((turns.len() as u64 * rows) as u32, d)?;
                st.bump_verified();
            }
        }
        let mut out = vec![];
        for (i, (turn, (drafts, mut greedy))) in turns.iter().zip(read).enumerate() {
            let Some((ask, part)) = asks.iter().zip(parts).find(|(a, _)| a.lane == turn.lane) else { continue };
            greedy.truncate(drafts.len() + 1);
            let seat = &mut self.seats[turn.lane];
            (seat.markov, seat.last, seat.row) = (0, drafts.len() as u64, i * rows as usize);
            // (in plain steps of this group: its programs are the load's, not the request's)
            seat.took = part.map(|part| StepTook { ms: 1.0 + part, plain: 1.0 });
            out.push(Verified { input: std::iter::once(ask.last).chain(drafts).collect(), greedy });
        }
        Ok(out)
    }

    /// The next step of `asks`: one that all of them share, or the first one's own.
    fn verify_some(&mut self, asks: &[Ask<'_>], parked: &[u32]) -> Result<Vec<Verified>> {
        self.check_steer_fault()?;
        let ask = asks.first().ok_or("a step of no lane")?;
        if self.apart == 0 && asks.len() > 1 {
            if let Some(step) = self.shared(asks, parked) {
                return self.step_shared(asks, &step);
            }
        }
        self.apart = asks.len() - 1;
        let dose = self.steer.as_ref().map(|st| st.active_dose(ask.lane));
        if let Some(d) = dose {
            self.upload_steer_doses(&[d])?;
        }
        let (n, pos) = (self.own_drafts(ask), ask.pos as u64);
        let seat = &self.seats[ask.lane];
        (self.card.lane, self.card.markov, self.card.follow) = (Some(Place::Lane(ask.lane)), seat.markov, seat.drafts.is_some());
        let (drafts, greedy) = match n {
            0 => (vec![], vec![self.card.step(ask.last, pos)?]),
            n => self.card.draft_step(ask.last, pos, n)?,
        };
        self.planes = StepPlanes::Own { width: self.card.width, odd: false };
        if let Some(d) = dose {
            if let Some(st) = self.steer.as_mut().filter(|st| st.should_verify()) {
                let verify_rows = if n == 0 {
                    1u32
                } else {
                    pieces::WIDTHS.into_iter().find(|&w| w > n).unwrap_or(1) as u32
                };
                self.card.verify_steer_step(verify_rows, &[d])?;
                st.bump_verified();
            }
        }
        let took = self.card.spent();
        let seat = &mut self.seats[ask.lane];
        (seat.markov, seat.last, seat.row, seat.took) = (self.card.markov, n, 0, Some(took));
        Ok(vec![Verified { input: std::iter::once(ask.last).chain(drafts).collect(), greedy }])
    }

    fn row(&mut self, row: usize) -> Result<Vec<u8>> {
        Ok(self.card.logits_of(row)?.iter().flat_map(|v| v.to_le_bytes()).collect())
    }
}

impl LaneEngine for Engine {
    fn lanes(&self) -> usize {
        self.seats.len()
    }

    fn max_ctx(&self) -> usize {
        self.card.model.plan.max_ctx as usize
    }

    fn eos_ids(&self) -> &[u32] {
        &self.eos
    }

    fn method(&self) -> &'static str {
        METHODS[0]
    }

    fn method_of(&self, params: &GenParams) -> &'static str {
        METHODS[usize::from(direct_batch_worker::request_widths(&self.counts, params).is_ok_and(|c| !c.is_empty()))]
    }

    /// Every lane takes steps of its own, with drafts or without.
    fn drafts(&self) -> bool {
        true
    }

    fn vocab(&self) -> [usize; 2] {
        [self.card.model.spec.vocab as usize; 2]
    }

    fn tile_rows(&self) -> Option<usize> {
        Some(self.card.model.plan.tile as usize)
    }

    fn tiled_rows(&self, len: usize) -> usize {
        len
    }

    fn lane_starts(&mut self, lane: usize, request: &mut Lane<u32>) -> Result<()> {
        self.check_steer_fault()?;
        // (first: a refused request takes the images it brought along)
        let begun = match &mut self.pictures {
            Some(p) => p.begin(lane, &request.prompt.iter().map(|&t| t as i32).collect::<Vec<_>>()),
            None => Ok(()),
        };
        let (ctx, vocab, n) = (self.max_ctx(), self.card.model.spec.vocab, request.prompt.len());
        let fail_clear = |steer: &mut Option<LaneSteerState>,
                          readout: &mut Option<crate::engine::direct_steer::SteerReadout>| {
            if let Some(st) = steer.as_mut() {
                st.clear_pending(lane);
            }
            if let Some(ro) = readout.as_mut() {
                ro.end(lane);
            }
        };
        if let Err(why) = begun {
            // (its dose goes with it, or the lane's next request would have it)
            fail_clear(&mut self.steer, &mut self.steer_readout);
            return Err(Refused(why).into());
        }
        if n == 0 || n >= ctx || request.prompt.iter().any(|&t| u64::from(t) >= vocab) {
            fail_clear(&mut self.steer, &mut self.steer_readout);
            return Err(Refused(format!("Inkling 2 Direct: a prompt of {n} tokens does not fit a context of {ctx}")).into());
        }
        let widths = match direct_batch_worker::request_widths(&self.counts, &request.params) {
            Ok(w) => w,
            Err(why) => {
                fail_clear(&mut self.steer, &mut self.steer_readout);
                return Err(Refused(why).into());
            }
        };
        let drafts = DraftBudget::new(&widths);
        if let Some(st) = &mut self.steer {
            match st.take_next_start(lane) {
                SteerStart::Fixed(dose) => {
                    let clean = crate::steer::dose_real(crate::steer::dose_fixed(f64::from(dose)));
                    let mark = self.card.steer_plan().and_then(|p| direct_steer::fixed_dose_mark(p, clean));
                    st.set_started(lane, clean, mark);
                }
                SteerStart::Auto { reading, verdict_row } => {
                    if verdict_row >= n {
                        st.clear_pending(lane);
                        if let Some(ro) = self.steer_readout.as_mut() {
                            ro.end(lane);
                        }
                        return Err(Refused(format!(
                            "Inkling 2 Direct: auto steering verdict row {verdict_row} is past prompt length {n}"
                        ))
                        .into());
                    }
                    st.set_auto_probe(lane, reading, verdict_row);
                }
            }
        }
        self.seats[lane] = Seat { prompt: n, drafts, ..Seat::default() };
        Ok(())
    }

    fn marks(&self, lane: usize) -> Vec<ImageId> {
        Pictures::beside(self.pictures.as_ref(), lane, self.steer.as_ref().and_then(|st| st.mark(lane)))
    }

    fn prepare_rows(&mut self, lane: usize, from: usize) -> Result<bool> {
        let at = from..from + self.card.model.plan.tile as usize;
        let (Some(p), card) = (&mut self.pictures, &mut self.card) else { return Ok(false) };
        p.images.inputs.prepare(lane, at, |images| card.encode(images)).map_err(Fault::of_lane)
    }

    fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, keep: Option<usize>) -> Result<usize> {
        self.check_steer_fault()?;
        if let Some(dose) = self.steer.as_ref().map(|st| st.active_dose(lane)) {
            self.upload_steer_doses(&[dose])?;
        }
        self.staged(|s, session| s.stage(session, lane, base, 0))?;
        self.card.lane = None;
        let whole = prompt.len();
        let end = keep.filter(|&k| k > base).map_or(whole, |k| k.min(whole));
        let rows = base..(base + self.card.model.plan.tile as usize).min(end);
        let shown = self.pictures.as_ref().map_or(Ok(vec![]), |p| p.images.inputs.lane(lane).rows_in(rows, self.card.model.spec.hidden as usize))?;
        let before = self.card.programs;
        let (next, token) = self.card.tile(base as u64, end as u64, whole as u64, stride == Stride::Half, &|row| prompt[row as usize] as i32, &shown)?;
        self.seats[lane].read.add(self.card.programs.since(before));
        self.seats[lane].markov = self.card.markov;
        if let Some(token) = token {
            self.first = (lane, token);
        }
        self.staged(|s, _| s.read(lane, next as usize, 0))?;
        Ok(next as usize)
    }

    fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
        self.staged(|s, session| s.done(session, lane, rows, 0))
    }

    fn prompt_dropped(&mut self, lane: usize) {
        if let Some(s) = &mut self.stage {
            s.dropped(lane);
        }
    }

    fn kept(&self) -> Option<Kept> {
        Some(self.kept)
    }

    fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
        self.check_steer_fault()?;
        self.staged(|s, session| s.resume(session, lane, from, rows, slot, 0))?;
        self.card.owner.cached(lane, rows);
        Ok(())
    }

    fn keep(&mut self, slot: usize) -> Result<()> {
        self.check_steer_fault()?;
        self.staged(|s, session| s.keep(session, slot))
    }

    fn shelves(&self) -> Shelves {
        let count = self.stage.as_ref().map_or(0, |s| s.places() - self.seats.len());
        let Ok(state) = self.card.state(Some(Place::Shelf(0))) else { return Shelves::default() };
        state.shelves(count)
    }

    fn park(&mut self, lane: usize, shelf: usize, rows: usize, state: Option<[usize; 2]>) -> Result<()> {
        self.staged(|s, session| s.park(session, lane, shelf, rows, state))
    }

    fn copies(&mut self, work: Copies) -> Result<()> {
        let area = self.card.area();
        let (session, lease) = self.card.card();
        direct_host::with_copies(session, &[area], &|| lease.before_program().map_err(|e| e.to_string()), work)
    }

    fn prompt_stopped(&mut self, lane: usize) -> Result<bool> {
        self.check_steer_fault()?;
        self.staged(|s, session| s.stopped(session, lane))
    }

    fn step_parked(&mut self, _tok_ids: &[u32], _cursors: &[i32], _parked: &[u32], _need_logits: bool) -> Result<()> {
        Err("the lanes of Inkling 2 Direct take steps of their own".into())
    }

    fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        let mut of = vec![0; self.seats.len()];
        of[self.first.0] = u32::try_from(self.first.1)?;
        Ok(of)
    }

    fn logit_rows(&mut self) -> Result<Vec<u8>> {
        let row = self.row(0)?;
        let mut of = vec![0; self.seats.len() * row.len()];
        of[self.first.0 * row.len()..][..row.len()].copy_from_slice(&row);
        Ok(of)
    }

    /// The step the lanes share, or the first one's own.
    fn verify(&mut self, asks: &[Ask<'_>], parked: &[u32]) -> Result<Vec<Verified>> {
        let before = self.card.programs;
        let made = self.verify_some(asks, parked)?;
        let programs = self.card.programs.since(before);
        asks.iter().for_each(|a| self.seats[a.lane].wrote.add(programs));
        Ok(made)
    }

    fn verified_row(&mut self, lane: usize, row: usize) -> Result<Vec<u8>> {
        self.row(self.seats[lane].row + row)
    }

    fn verified_list(&mut self, lane: usize, row: usize) -> Result<Option<Vec<u8>>> {
        Ok(self.card.list_of(self.seats[lane].row + row)?)
    }

    fn verify_done(&mut self, lane: usize, picked: &[i32], _left: usize, _params: &GenParams) -> Result<()> {
        let seat = &mut self.seats[lane];
        let kept = picked.len().checked_sub(1).ok_or("a step without a token")?;
        seat.markov = kept as u64;
        if let Some(p) = &mut seat.drafts {
            p.saw(seat.last, kept, seat.took);
        }
        Ok(())
    }

    fn tell(&mut self, event: LaneEvent<'_>) {
        let doses = self.steer.as_ref().map_or(&[][..], LaneSteerState::active_doses);
        self.card.tell(
            event,
            self.planes,
            self.steer_readout.as_mut(),
            self.host_rows.as_mut(),
            doses,
        );
    }

    fn progress(&mut self) -> LaneProgress<'_> {
        self.card.owner.progress()
    }

    fn lane_retired(&mut self, lane: usize) {
        let seat = &mut self.seats[lane];
        seat.drafts = None;
        let (read, wrote) = (std::mem::take(&mut seat.read), std::mem::take(&mut seat.wrote));
        if [read, wrote].iter().any(|p| p.made + p.gone > 0) {
            crate::log_behind!("[ik2-direct] lane {lane}, {} prompt tokens: programs for its prompt {read}; for its reply {wrote}", seat.prompt);
        }
        if let Some(p) = &mut self.pictures {
            p.ended(lane);
        }
        if let Some(st) = &mut self.steer {
            let zeros = vec![0.0f32; self.seats.len()];
            let card = &mut self.card;
            st.retire_lane(lane, || card.steer_set_doses(&zeros));
        }
    }

    fn lane_fault(&self) -> Result<()> {
        self.check_steer_fault()
    }

    fn auto_probe_row(&self, lane: usize) -> Option<usize> {
        self.steer.as_ref().and_then(|st| st.auto_probe_row(lane))
    }

    fn resolve_auto_verdict(
        &mut self,
        lane: usize,
        from_tile: Option<(usize, usize)>,
    ) -> Result<Option<direct_steer::AutoVerdict>> {
        self.check_steer_fault()?;
        let Some((reading, vrow)) = self.steer.as_mut().and_then(|st| st.take_auto_probe(lane)) else {
            return Ok(None);
        };
        let rel_row = match from_tile {
            Some((base, end)) if base <= vrow && vrow < end => vrow - base,
            other => return Err(format!("Inkling 2 Direct: auto verdict row {vrow} outside prompt tile {other:?}").into()),
        };
        let verdict = self.card.steer_eval_auto(reading, rel_row)?;
        if let Some(ro) = self.steer_readout.as_mut() {
            ro.note_prompt_verdict(lane, &verdict);
        }
        if verdict.armed && verdict.dose != 0.0 {
            let clean = crate::steer::dose_real(crate::steer::dose_fixed(f64::from(verdict.dose)));
            let mark = self.card.steer_plan().and_then(|p| direct_steer::fixed_dose_mark(p, clean));
            if let Some(st) = &mut self.steer {
                st.set_started(lane, clean, mark);
            }
        }
        Ok(Some(verdict))
    }

    fn lanes_cleared(&mut self) {
        self.apart = 0;
        self.card.owner.clear();
        if let Some(ro) = self.steer_readout.as_mut() {
            ro.clear_all();
        }
        if let Some(p) = &mut self.pictures {
            (0..self.seats.len()).for_each(|lane| p.ended(lane));
        }
        if let Some(st) = &mut self.steer {
            let zeros = vec![0.0f32; self.seats.len()];
            let card = &mut self.card;
            st.reset_all(|l| if l == 0 { card.steer_set_doses(&zeros) } else { Ok(()) });
        }
    }
}

/// A load that serves several lanes.
pub(super) struct Server {
    engine: Engine,
    lanes: LaneLoop,
}

impl Server {
    fn open(cfg: &EngineConfig, h6: &Path, parent: Option<u32>) -> Reply<Self> {
        let Admitted { options, model, counts, report, total, .. } = admit(cfg, h6, holds_readers(), parent)?;
        report.log_plan();
        check_host(&model, options.images.as_ref(), options.images.as_ref().map(|i| LaneImages::stage(cfg, &i.spec)))?;
        let mut card = Card::open(&options, model, &Default::default())?;
        let pictures = options.images.map(|i| Pictures::new(cfg, options.lanes, i.spec));
        let made = (|| -> Result<_> {
            if !report.matches_plan(total) || report.totals() != card.owner.ledger {
                return Err("the memory plan changed during loading".into());
            }
            let (state, stage) = (card.state(None)?, Engine::prepare_stage(&mut card)?);
            let kept = Kept::of(state.every, card.model.plan.keep.slots, state.each(), stage.chunk_rows());
            Ok((stage, kept))
        })();
        let (stage, kept) = match made {
            Ok(v) => v,
            Err(e) => return Err(card.ends(format!("Inkling 2 Direct lanes: {e}"))),
        };
        let eos = card.model.eos.iter().filter_map(|&x| u32::try_from(x).ok()).collect();
        let n_lanes = card.model.plan.lanes;
        let seats = (0..n_lanes).map(|_| Seat::default()).collect();
        let steer = card.steer_digest().map(|_| LaneSteerState::new(n_lanes));
        let (host_rows, _) = match card.bind_host_rows() {
            Ok(both) => both,
            Err(e) => return Err(card.ends(format!("Inkling 2 Direct lanes: {e}"))),
        };
        let steer_readout = card.steer_plan().map(|p| direct_steer::SteerReadout::new(p, n_lanes));
        let mut engine = Engine { card, stage: Some(stage), kept, pictures, counts, eos, seats, apart: 0, first: (0, 0), steer, host_rows, steer_readout, planes: StepPlanes::Own { width: 1, odd: false } };
        let (hosts, files) = match engine.saved(cfg) {
            Ok(both) => both,
            Err(e) => return Err(engine.ends(format!("Inkling 2 Direct lanes: {e}"))),
        };
        engine.card.note_sram_peak();
        engine.card.owner.live.set_phase("idle", "ready");
        let lanes = LaneLoop::new(&engine).with_host(hosts).with_files(files);
        Ok(Self { engine, lanes })
    }
}

impl BatchLaneServer for Server {
    fn open_with_parent(cfg: &EngineConfig, h6: &Path, _lanes: u32, parent: Option<u32>) -> Reply<Self> {
        Self::open(cfg, h6, parent)
    }

    fn close(mut self, left: Left) -> Reply<()> {
        self.engine.close(left)
    }
}

impl Engine {
    fn close(&mut self, left: Left) -> Reply<()> {
        let stage = self.stage.take();
        let released = left.verified(|| stage.map_or(Ok(()), |s| s.release(self.card.card().0)));
        both(released, self.card.close(left)).map_err(|e| e.to_string())
    }

    /// The error of a load that ends with `why`, whose card is closed.
    fn ends(&mut self, why: String) -> String {
        let released = self.stage.take().map_or(Ok(()), |s| s.release(self.card.card().0));
        self.card.ends(preparation_failed(why, released).to_string())
    }
}

impl LaneServer for Server {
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
        self.engine.pictures.as_ref()?.images.inputs.lane(lane).report()
    }

    fn hbm_bytes(&self) -> [u64; 5] {
        self.engine.card.owner.ledger
    }

    fn steer_digest(&self) -> Option<[u64; 2]> {
        self.engine.card.steer_digest()
    }

    fn check_healthy(&self) -> Reply<()> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())
    }

    fn set_steer_dose_next(&mut self, lane: usize, dose: f32, mode: u8) -> Reply<()> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())?;
        let Some(st) = &mut self.engine.steer else {
            return Ok(());
        };
        st.set_next(lane, dose)?;
        if let Some(ro) = self.engine.steer_readout.as_mut() {
            ro.set_next(lane, mode, dose);
        }
        Ok(())
    }

    fn set_steer_auto_next(&mut self, lane: usize, reading: Option<usize>, verdict_row: usize) -> Reply<()> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())?;
        let Some(st) = &mut self.engine.steer else {
            return Ok(());
        };
        st.set_next_start(lane, SteerStart::Auto { reading, verdict_row })?;
        if let Some(ro) = self.engine.steer_readout.as_mut() {
            ro.set_next(lane, direct_steer::WIRE_MODE_AUTO_UNARMED, 0.0);
        }
        Ok(())
    }

    fn set_steer_dose_live(&mut self, lane: usize, dose: f32, mode: u8) -> Reply<()> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())?;
        let Some(st) = &mut self.engine.steer else {
            return Ok(());
        };
        st.check_lane(lane)?;
        let clean = crate::steer::dose_real(crate::steer::dose_fixed(f64::from(dose)));
        if st.note_live_dose(lane, clean) {
            self.lanes.steer_taint(lane);
        }
        if let Some(ro) = self.engine.steer_readout.as_mut() {
            ro.note_live(lane, mode, clean);
        }
        Ok(())
    }

    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.lanes.prefix_stats()
    }

    fn prefix_stats_of(&self, lane: usize) -> Option<PrefixStats> {
        self.lanes.prefix_stats_of(lane)
    }

    fn idle(&mut self, stop: &mut dyn FnMut() -> bool) -> Reply<()> {
        self.lanes.idle(&mut self.engine, stop).map_err(|e| e.to_string())?;
        self.engine.card.prepare_lanes(usize::MAX, stop)
    }

    fn clear_all(&mut self) {
        self.lanes.clear(&mut self.engine);
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], host: HostRows<'_>) -> Stepped {
        self.engine.card.before_step()?;
        self.lanes.step(&mut self.engine, admits, cancels, host).map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::super::draft::tests::drafting;
    use super::super::plan::{self, Class, MAX_TILE};
    use super::*;
    use crate::engine::direct_lanes::LaneKeep;
    use crate::engine::inkling2::IK_CHUNK;
    use g2cf_exec::arena::Arena;

    /// A plan of `lanes` lanes and where its buffers lie.
    fn laid(lanes: usize, keep: LaneKeep) -> (IkDims, Plan, BTreeMap<String, Span>, Span) {
        let max_ctx = 4 * IK_CHUNK;
        let d = drafting(true);
        let p = plan::build_lanes(&d, max_ctx, MAX_TILE, lanes, keep).unwrap();
        let mut arena = Arena::hbm(0x1001_6000_8000_0000, 256 << 30).unwrap();
        let at = plan::placed(&d, &p.buffers).into_iter().map(|(n, b)| (n.to_string(), arena.persistent(super::super::bind::up(b).unwrap(), super::super::bind::ALIGN).unwrap())).collect();
        (d, p, at, arena.backing())
    }

    /// Every lane has what a step leaves for the next and what the host writes for it, beside the
    /// buffers of one lane alone; nothing else is there more than once.
    #[test]
    fn a_lane_adds_its_caches_its_state_and_its_words() {
        let (d, one, ..) = laid(1, LaneKeep::default());
        let (_, many, ..) = laid(3, LaneKeep::default());
        assert_eq!(many.buffers.len(), one.buffers.len() + 3 * one.buffers.keys().filter(|n| plan::of_lane(&d, n)).count());
        assert_eq!((many.kv, many.rings, many.weights, many.scratch), (4 * one.kv, 4 * one.rings, one.weights, one.scratch));
        assert!(many.acts - one.acts < 1 << 25, "{}", many.acts - one.acts);
        for (name, bytes) in &one.buffers {
            assert!(many.buffers.get(name).is_some_and(|b| b >= bytes));
            assert_eq!(many.buffers.get(&Place::Lane(2).name(name)), plan::of_lane(&d, name).then_some(bytes), "{name}");
        }
        // what a graph of a step reads and no weight, act of its own or lane buffer is: nothing
        assert!(["mt_c3", "cursor", "ids", "mt_fidx"].iter().all(|n| plan::of_lane(&d, n)) && !plan::of_lane(&d, plan::READOUT));
    }

    /// A step the lanes share leaves in scratch only what it writes before it reads it, and everything
    /// else has its buffer in the plan, as wide as any shape of the step needs it.
    #[test]
    fn a_shared_step_finds_its_buffers_in_the_plan() {
        assert_eq!(plan::shared_shapes(4, 8).collect::<Vec<_>>(), [(2, 1), (2, 2), (2, 4), (2, 8), (4, 1), (4, 2), (4, 4)]);
        for lanes in [4, 8, 16] {
            let (d, p, ..) = laid(lanes, LaneKeep::default());
            finds_its_buffers(&d, &p);
        }
    }

    fn finds_its_buffers(d: &IkDims, p: &Plan) {
        for (n, t) in plan::shared_shapes(p.lanes, 8) {
            for (nch, block) in [(1, false), (4, false), (4, true)] {
                let g = super::super::draft::geom(d, p.max_ctx, p.tile).unwrap().unwrap();
                if block && t == 1 {
                    continue;
                }
                let l = if block { super::super::draft::block(&g, nch, t, n) } else { plan::lanes_lower(d, p, nch, t, n) }.unwrap();
                let mut written = std::collections::BTreeSet::new();
                for op in &l.ops {
                    for v in &op.inputs {
                        assert!(l.buffers[v.buffer].persistent || written.contains(&v.buffer), "{}: {} is read first", op.node, l.buffers[v.buffer].name);
                    }
                    written.extend(op.outputs.iter().map(|v| v.buffer));
                }
                let mut private = 0;
                for b in &l.buffers {
                    match b.persistent {
                        true => assert!(p.buffers.get(&b.name).is_some_and(|&have| b.bytes <= have), "{n} x {t}: {}", b.name),
                        false => private += b.bytes,
                    }
                }
                let all = super::super::bind::scratch(&l).unwrap().1;
                assert!(all <= p.scratch, "{n} x {t} over {nch} chunks: {all} of {}", p.scratch);
                if nch == 4 && !block {
                    eprintln!("{n} lanes of {t} rows: {private} bytes of tensors in {all} of scratch, the plan has {}", p.scratch);
                }
            }
        }
    }

    /// Lanes whose replies are never parked have no shelf, and asking for one finds none.
    #[test]
    fn lanes_without_shelves_have_none_to_offer() {
        for (keep, count) in [(LaneKeep { slots: 2, shelves: 0, rows: 0 }, 0), (LaneKeep { slots: 2, shelves: 1, rows: 2 * IK_CHUNK }, 1)] {
            let (d, p, at, within) = laid(2, keep);
            let of = reuse::state(&d, &p, &at, Some(Place::Shelf(0)), within).unwrap().shelves(count);
            assert_eq!((of.count, of.rows > 0, of.row_bytes > 0), (count, count > 0, count > 0));
        }
    }

    /// The copies between the prompts' buffers and a place move every cache by its chunks and the state
    /// whole, each byte once, between places that share none.
    #[test]
    fn the_staging_moves_every_buffer_of_a_lane_once() {
        // Two shelves after ten slots exercise numeric position order across kept9 and kept10.
        let keep = LaneKeep { slots: 5, shelves: 2, rows: IK_CHUNK + 1 };
        let (d, p, at, within) = laid(2, keep);
        let held = |place: Option<Place>, of: &[Class]| -> u64 { p.buffers.iter().filter(|(n, _)| plan::of(n).0 == place && of.contains(&plan::class(&d, n))).map(|(_, &b)| b).sum() };
        let state = held(None, &[Class::Ring]);
        assert_eq!(p.kept, 12 * state);
        // Each shelf holds two of four chunks of every cache.
        assert_eq!(p.park, held(None, &[Class::Cache]));
        let mut seen: Vec<Span> = vec![];
        for (place, chunks) in [(Place::Lane(0), 4), (Place::Lane(1), 4), (Place::Shelf(0), 2), (Place::Shelf(1), 2)] {
            let s = stage_pairs(&d, &p, &at, within, place).unwrap();
            assert_eq!((s.chunks.len(), s.save == s.load), (chunks, true));
            assert!(s.save.iter().chain(&s.chunks).flatten().all(|(a, b)| a.bytes() == b.bytes()));
            for name in p.buffers.keys().filter(|n| plan::of(n).0.is_none() && plan::class(&d, n) == Class::Cache) {
                let (src, dst) = (at[name], at[&place.name(name)]);
                let bytes = src.bytes() / 4;
                assert_eq!(dst.bytes(), chunks as u64 * bytes);
                for (i, pairs) in s.chunks.iter().enumerate() {
                    let chunk = |span: Span| span.subspan(i as u64 * bytes, bytes).unwrap();
                    assert!(pairs.contains(&(chunk(src), chunk(dst))), "{place:?} {name} chunk {i}");
                }
            }
            let to: Vec<Span> = s.save.iter().chain(&s.chunks).flatten().map(|p| p.1).collect();
            let carry = p.buffers.get(&place.name(CARRY)).copied().unwrap_or(0);
            assert_eq!(to.iter().map(|s| s.bytes()).sum::<u64>(), held(Some(place), &[Class::Cache, Class::Ring, Class::Park]) + carry);
            seen.extend(to);
            eprintln!("{place:?}: {} state copies, {} transfers in all", s.save.iter().flatten().count(), s.pages().unwrap());
            assert!(s.pages().unwrap() < 160);
        }
        let kept = kept_pairs(&d, &p, &at, within).unwrap();
        assert_eq!(kept.len(), 12);
        // Host memory takes a lane's rows and positions, the drafter's among them, and a file takes them from there.
        for lane in 0..2u64 {
            let s = reuse::state(&d, &p, &at, Some(Place::Lane(lane as usize)), within).unwrap();
            let slots: Vec<_> = (0..keep.slots).map(|i| at[&kept_name(lane * keep.slots + i)]).collect();
            let rows = || s.lane_rows(&slots).unwrap();
            assert!(rows().slots.iter().all(|slot| slot.iter().map(|s| s.bytes()).sum::<u64>() == state));
            s.contents_of(rows()).unwrap().check_lane(&rows(), s.every, s.every).unwrap();
        }
        for (i, k) in kept.iter().enumerate() {
            let dst = at[&kept_name(i as u64)];
            assert_eq!(dst.bytes(), state);
            assert_eq!(k.iter().map(|x| x.0.bytes()).sum::<u64>(), state);
            assert!(k.iter().all(|(_, s)| dst.address() <= s.address() && s.address() + s.bytes() <= dst.address() + dst.bytes()));
            seen.extend(k.iter().map(|x| x.1));
        }
        seen.sort_by_key(|s| s.address());
        assert!(seen.windows(2).all(|w| w[0].address() + w[0].bytes() <= w[1].address()));
    }

    /// What the lanes keep, as the plan named and sized it before its sizes had one owner (befd9c99a): the
    /// buffers of every kept position and of every shelf by name, size and place in the order they are laid,
    /// and the bytes by category. Any other name, order or size fails.
    #[test]
    fn the_kept_buffers_of_the_lanes_are_those_of_the_recorded_plans() {
        use crate::engine::direct_lanes::retention_mark;
        let keep = |slots, shelves, rows| LaneKeep { slots, shelves, rows };
        let cases = [
            ("positions", 2, keep(2, 0, 0)),
            ("two chunks of four", 2, keep(2, 1, 2 * IK_CHUNK)),
            ("one row more", 2, keep(5, 2, IK_CHUNK + 1)),
            ("one row less", 3, keep(1, 3, IK_CHUNK - 1)),
            ("the whole context", 4, keep(3, 1, 4 * IK_CHUNK)),
            ("nothing kept", 3, keep(0, 0, 0)),
        ];
        let mut found = vec![];
        for (name, lanes, kept) in cases {
            let (d, p, at, within) = laid(lanes, kept);
            let held = |n: &str| n.starts_with("kept") || matches!(plan::of(n).0, Some(Place::Shelf(_)));
            let order: Vec<&str> = plan::placed(&d, &p.buffers).into_iter().map(|(n, _)| n).filter(|n| held(n)).collect();
            let names = order.iter().flat_map(|n| n.bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
            let places = order.iter().map(|&n| (at[n].address() - within.address(), p.buffers[n]));
            let shelved = order.iter().filter(|n| !n.starts_with("kept")).count();
            found.push((name, order.len() - shelved, shelved, p.kept, p.park, p.kv, names, retention_mark(places)));
        }
        let recorded: Vec<(&str, usize, usize, u64, u64, u64, u64, u64)> = vec![
            ("positions", 4, 0, 6_643_777_536, 0, 1_811_939_328, 16_689_452_893_875_109_985, 5_118_624_960_140_663_238),
            ("two chunks of four", 5, 18, 8_304_721_920, 301_989_888, 1_811_939_328, 3_084_389_220_410_527_406, 8_422_086_655_367_179_183),
            ("one row more", 12, 36, 19_931_332_608, 603_979_776, 1_811_939_328, 2_516_109_450_552_973_895, 557_721_471_033_043_379),
            ("one row less", 6, 54, 9_965_666_304, 452_984_832, 2_415_919_104, 5_881_553_737_865_804_493, 17_745_685_898_723_931_122),
            ("the whole context", 13, 18, 21_592_276_992, 603_979_776, 3_019_898_880, 5_440_160_945_681_462_831, 2_950_655_348_825_643_991),
            ("nothing kept", 0, 0, 0, 0, 2_415_919_104, 14_695_981_039_346_656_037, 14_695_981_039_346_656_037),
        ];
        assert_eq!(found, recorded);
    }

    /// One lane keeps nothing whatever is asked, and what does not fit is refused in the words of the sizes.
    #[test]
    fn one_lane_keeps_nothing_and_the_refusals_are_the_recorded_ones() {
        let d = drafting(true);
        let of = |lanes, keep| plan::build_lanes(&d, 4 * IK_CHUNK, MAX_TILE, lanes, keep);
        let (bare, asked) = (of(1, LaneKeep::default()).unwrap(), of(1, LaneKeep { slots: u64::MAX, shelves: 3, rows: u64::MAX }).unwrap());
        assert_eq!((asked.buffers, asked.kept, asked.park), (bare.buffers, 0, 0));
        const SIZES: &str = "Direct lane prefix retention exceeds the addressable size";
        for keep in [LaneKeep { slots: u64::MAX, shelves: 0, rows: 0 }, LaneKeep { slots: u64::MAX / 2, shelves: 2, rows: IK_CHUNK }, LaneKeep { slots: 1 << 50, shelves: 0, rows: 0 }, LaneKeep { slots: 1, shelves: 1, rows: u64::MAX }] {
            assert_eq!(of(2, keep).unwrap_err(), SIZES, "{keep:?}");
        }
    }

    #[test]
    fn invalid_retention_sizes_fail_before_reserving_positions() {
        let d = drafting(true);
        for keep in [LaneKeep { slots: u64::MAX, ..Default::default() }, LaneKeep { slots: 1, shelves: 1, rows: u64::MAX }] {
            let err = plan::build_lanes(&d, 4 * IK_CHUNK, MAX_TILE, 2, keep).unwrap_err();
            assert!(err.contains("prefix retention"), "{err}");
        }
    }

    /// Steered shared steps find `steer_in`, `steer_dir`, `steer_dose`, and `A{sl}_out` in the
    /// plan across every shared shape, including drafter taps and looped applications.
    #[test]
    fn steered_shared_step_finds_its_buffers_in_the_plan() {
        let max_ctx = 4 * IK_CHUNK;
        let d = drafting(true);
        for sl in [5usize, 30] {
            let p = plan::build_lanes_steered(&d, max_ctx, MAX_TILE, 4, LaneKeep::default(), Some(sl)).unwrap();
            for (n, t) in plan::shared_shapes(p.lanes, 8) {
                for nch in [1u64, 4] {
                    let l = plan::lanes_lower(&d, &p, nch, t, n).unwrap();
                    let mut written = std::collections::BTreeSet::new();
                    for op in &l.ops {
                        for v in &op.inputs {
                            assert!(
                                l.buffers[v.buffer].persistent || written.contains(&v.buffer),
                                "sl={sl} {n}x{t}: {}: {} is read first",
                                op.node,
                                l.buffers[v.buffer].name
                            );
                        }
                        written.extend(op.outputs.iter().map(|v| v.buffer));
                    }
                    for b in l.buffers.iter().filter(|b| b.persistent) {
                        assert!(
                            p.buffers.get(&b.name).is_some_and(|&have| b.bytes <= have),
                            "sl={sl} {n}x{t}: {}",
                            b.name
                        );
                    }
                    let all = super::super::bind::scratch(&l).unwrap().1;
                    assert!(all <= p.scratch, "sl={sl} {n}x{t} over {nch} chunks: {all} of {}", p.scratch);
                }
            }
        }
    }
}
