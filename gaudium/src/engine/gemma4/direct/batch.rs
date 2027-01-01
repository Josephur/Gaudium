//! Several lanes of a Gemma 4 load, behind the shared lane driver ([`crate::engine::direct_lanes`]).
//!
//! The one-lane load is the staging: its prompt programs read every lane's prompt on its own
//! caches, and a prompt that is read moves into the lane's. A step gives each lane one row. The
//! rows share every matrix product but those of the attention, which each lane runs as a pass of
//! one row over its own caches, so a lane's reply has the bits of one lane alone.
//!
//! - Body programs hold what lies between two global layers, for all lanes: the rest of the one,
//!   the sliding layers, and the queries of the other.
//! - Between two of them each writing lane runs its attention over the global cache, in the
//!   programs of the narrowest width that holds its own rows: a short chat pays nothing for a long
//!   one beside it, and an idle lane costs nothing there.
//! - A lane that writes alone runs the step of a one-lane load over its own caches, so lanes nobody
//!   uses cost nothing at all.
//! - The writing lanes may also take steps of their own in turn, with drafts if the load has a drafter,
//!   or draft together and verify in one step they share, which has the rows of a lane's drafts instead
//!   of one. The way that takes the least time a token is taken ([`LanePace`]). All write the same tokens.
//! - The images, videos and audio clips of a lane's request are encoded in front of the tile that reads
//!   them, as many images at a time as share a run of the encoder ([`Media`]).
use super::engine::Admitted;
use super::image::Placed;
use super::kernels::{Bind, Kernels, Sight};
use super::media::Media;
use super::plan::{Acts, LaneLayout, Layout, Round, Seat, CHUNK, LINE, STEP_ROWS, TILE};
use super::draft::{Maker, Steps, Widths};
use super::program::{chunks_of, coarse, Emit, Prog};
use super::reuse::{self, rows, INTERVAL};
use super::runtime::{set, Prepare, Resident, Result};
use super::worker::{check_prompt, open_resident, METHODS};
use crate::engine::direct_batch_pick::{HostRows, Lane};
use crate::engine::direct_batch_worker::{request_widths, BatchLaneAdmit, BatchLaneServer, LaneServer, Reply, Stepped};
use crate::engine::direct_files::Files;
use crate::engine::direct_host::{self, Copies, HostSide};
use crate::engine::direct_lane_drafts::{line, round_reply, round_words, Drafting};
use crate::engine::direct_lanes::{Ask, LaneEngine, LaneLoop, LanePace, LaneProgress, LaneStage, Refused, StagePairs, Stride, Verified, Way};
use crate::engine::direct_owner::{self, Owner};
use crate::engine::direct_state::PromptState;
use crate::engine::direct_spare::{ByWidth, LeftOut};
use crate::engine::insight::direct::lanes::{LaneEvent, StepPlanes};
use crate::engine::lane_reuse::{Kept, Shelves};
use crate::engine::lane_media::Fault;
use crate::engine::shared::prefix_cache::{ImageId, PrefixStats};
use crate::engine::{direct_audio::{AudioInput, Clip}, direct_image::ImageLimits, EngineConfig, GenParams};
use crate::vision::{PreparedImage, VisionReport, VisionSpec};
use g2cf_exec::arena::Span;
use g2cf_exec::runtime::dag::{DagSession, PreparedDag};
use std::path::Path;
use std::time::Instant;

/// The copies between the staging, the caches of `layout`, and the lanes. `within`: the buffers of both.
pub(super) fn prepare_stage(session: &mut DagSession, layout: &Layout, l: &LaneLayout, within: [Span; 2]) -> Result<LaneStage> {
    let kept: Vec<Vec<(Span, Span)>> = l.kept.iter().map(|&k| vec![(layout.rings, k)]).collect();
    let before = session.free_command_pages();
    let stage = LaneStage::prepare(session, l.seats.len(), (l.shelves.len(), 1), CHUNK as usize, |place| match l.seats.get(place) {
        Some(seat) => stage_pairs(layout, seat, within),
        None => shelf_pairs(layout, &l.shelves[place - l.seats.len()], within),
    }, &kept)?;
    eprintln!("[g4-direct] {} lanes of {} positions: {} command pages of copies, {} free", l.seats.len(), layout.ctx, before - session.free_command_pages(), session.free_command_pages());
    Ok(stage)
}

/// The programs of a step the lanes share.
pub(super) struct Shared<P> {
    /// By pass, what runs for all lanes, in order: one part more than the global layers, which run between
    /// them, each of one or several programs. A step of the target is one pass, the drafter makes one a
    /// draft.
    body: Vec<Vec<Vec<P>>>,
    /// By global layer, then by lane, the attention over the lane's own cache, by chunk count.
    seats: Vec<Vec<ByWidth<P>>>,
}

/// The programs of the lanes' steps.
pub(super) struct LanePrograms<P> {
    plain: Shared<P>,
    /// The step that verifies the drafts of all lanes. Spare: without it they take turns.
    drafted: Option<Shared<P>>,
    /// The passes that make the drafts of all lanes for it. Spare: without them each lane's own run.
    drafts: Option<Shared<P>>,
    /// By lane, the steps of that lane alone. Spare: without one the lane takes the step of all lanes.
    alone: Vec<Steps<P>>,
}

impl<P> LanePrograms<P> {
    pub(super) fn all(self) -> impl Iterator<Item = P> {
        let alone = self.alone.into_iter().flat_map(Steps::all);
        self.plain.all().chain(self.drafted.into_iter().chain(self.drafts).flat_map(Shared::all)).chain(alone)
    }

    /// Makes the step that verifies the drafts of all lanes and the passes that make them, each whole or
    /// not at all.
    pub(super) fn add_drafted<M: Prepare<P = P>>(
        &mut self,
        k: &Kernels<'_>,
        l: &LaneLayout,
        steer: Option<&crate::engine::direct_steer::SteerKernel<'_>>,
        m: &mut M,
        left: &mut LeftOut,
    ) -> Result<()> {
        let Some(r) = &l.drafted else { return Ok(()) };
        self.drafted = target(k, l, r, steer, m, true)?;
        if self.drafted.is_some() {
            self.drafts = drafts(k, l, r, m)?;
        }
        for (what, have) in [("the drafted step of all", &self.drafted), ("the draft passes of all", &self.drafts)] {
            if have.is_none() {
                left.add(what.into(), format!("{} lanes", l.seats.len()));
            }
        }
        Ok(())
    }

    /// Makes the steps of a lane alone over each of `widths` chunks while there is room.
    pub(super) fn add_alone<M: Prepare<P = P>>(
        &mut self,
        k: &Kernels<'_>,
        l: &LaneLayout,
        widths: impl IntoIterator<Item = u32>,
        steer: Option<&crate::engine::direct_steer::SteerKernel<'_>>,
        m: &mut M,
        left: &mut LeftOut,
    ) -> Result<()> {
        for nch in widths {
            for (lane, (seat, have)) in l.seats.iter().zip(&mut self.alone).enumerate() {
                have.add(&Emit::new(k, &seat.own).with_steer(steer), nch, m, left, true, &format!(" of lane {lane} alone"))?;
            }
        }
        Ok(())
    }

    /// The step of the one lane that writes, by lane and position; `None` when others write too or
    /// no such step was made.
    // TODO(proof #1217): the step returned is that of the only writing lane, over chunks that
    // hold its position.
    fn alone(&self, at: &[Option<u32>]) -> Option<(usize, u32, &[P])> {
        let mut writes = at.iter().enumerate().filter_map(|(lane, pos)| Some((lane, (*pos)?)));
        let ((lane, pos), None) = (writes.next()?, writes.next()) else { return None };
        Some((lane, pos, self.alone.get(lane)?.plain.serving(chunks_of(pos))?.1))
    }

    /// The steps of `lane` alone.
    pub(super) fn lane(&self, lane: usize) -> Option<&Steps<P>> {
        self.alone.get(lane)
    }

    /// The draft counts that some lane has programs for, of those `asked` for.
    fn drafts(&self, asked: &[u64]) -> Vec<u64> {
        asked.iter().copied().filter(|k| self.alone.iter().any(|s| s.drafts(Maker::Own).contains(k))).collect()
    }
}

impl<P> Shared<P> {
    fn all(self) -> impl Iterator<Item = P> {
        self.body.into_iter().flatten().flatten().chain(self.seats.into_iter().flatten().flat_map(ByWidth::into_values))
    }

    /// Whether a lane has programs up to position `pos`.
    fn reaches(&self, pos: u32) -> bool {
        self.seats.iter().flatten().all(|s| s.serving(chunks_of(pos)).is_some())
    }

    /// A step's programs. `at`: each lane's last position in it, `None` for one that does not write.
    // TODO(proof #1217): in every pass a writing lane runs every global layer once, over chunks
    // that hold its position, after the body that makes its query and before the one that reads its
    // output.
    fn step(&self, at: &[Option<u32>]) -> Result<Vec<&P>> {
        let mut seq = Vec::with_capacity(self.body.len() * (self.seats.len() * (at.len() + 1) + 1));
        for (i, body) in self.body.iter().flat_map(|pass| pass.iter().enumerate()) {
            seq.extend(body);
            for (seat, pos) in self.seats.get(i).into_iter().flatten().zip(at) {
                if let Some(pos) = pos {
                    seq.push(seat.serving(chunks_of(*pos)).ok_or("a lane past the widest programs")?.1);
                }
            }
        }
        Ok(seq)
    }
}

/// Layers that run over rows of all lanes: the target's or the drafter's.
struct Pass<'a> {
    /// What the lanes share, and by lane the attention over its own caches.
    all: Emit<'a>,
    seats: Vec<Emit<'a>>,
    /// The layers' buffers, and by lane its rows of them.
    step: &'a [Acts],
    acts: &'a [Vec<Acts>],
    /// Rows of a lane.
    each: u32,
    /// The normed output of the last layer.
    out: Span,
}

/// The most operations of a program.
const MAX_OPERATIONS: usize = 4096;

type Edge<'f> = &'f dyn Fn(u32, &mut Prog, Bind<'_, '_>) -> Result<()>;

impl Pass<'_> {
    fn rows(&self) -> u32 {
        self.each * self.seats.len() as u32
    }

    /// The projections of `layer` for every lane's rows, and each lane's front end over its own caches.
    fn queries(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize) -> Result<()> {
        self.all.queries(p, b, layer, &self.step[layer], self.rows())?;
        self.seats.iter().zip(self.acts).try_for_each(|(e, a)| e.front(p, b, layer, &a[layer], self.each))
    }

    /// The rest of `layer` behind its attention, for every lane's rows.
    fn rest(&self, p: &mut Prog, b: Bind<'_, '_>, layer: usize) -> Result<()> {
        let next = self.step.get(layer + 1).map_or(self.out, |x| x.h);
        self.all.post(p, b, layer, &self.step[layer], next, self.rows())
    }

    /// The layers of each program of the bodies, by the global layer behind it. A body has several where
    /// its layers take more operations than a program holds.
    // TODO(proof #1217): the programs of a body hold its layers once, in order, and none of them
    // more than MAX_OPERATIONS operations.
    fn parts(&self, globals: &[usize]) -> Vec<Vec<std::ops::Range<usize>>> {
        let (lanes, nkv) = (self.seats.len(), self.all.m.d.heads(false).0 as usize);
        // per lane the front end, the scores and values of each head, the weights and their merge; the rest
        // of a layer's operations hold all rows, in a few blocks. The ends of a pass have some per row.
        let (layer, ends) = (lanes * (2 * nkv + 3) + 32, 6 * self.rows() as usize + 64);
        let most = (MAX_OPERATIONS.saturating_sub(ends) / layer).max(1);
        (0..=globals.len()).map(|i| {
            let first = i.checked_sub(1).map_or(0, |g| globals[g] + 1);
            let end = globals.get(i).copied().unwrap_or(self.step.len());
            if first == end {
                return vec![first..end];
            }
            (first..end).step_by(most).map(|at| at..(at + most).min(end)).collect()
        }).collect()
    }

    /// Program `part` of body `i`, which holds what lies between global layers `i - 1` and `i`: the rest of
    /// the first (the first layer's input before the first), the sliding layers `layers`, and the queries of
    /// the second, or the last layer's output.
    // TODO(proof #1217): the bodies and the global layers between them run every layer once, in
    // order.
    fn body(&self, globals: &[usize], i: usize, layers: std::ops::Range<usize>, [first, last]: [bool; 2], p: &mut Prog, b: Bind<'_, '_>) -> Result<()> {
        if let Some(g) = i.checked_sub(1).filter(|_| first) {
            self.rest(p, b, globals[g])?;
        }
        for layer in layers {
            self.queries(p, b, layer)?;
            self.seats.iter().zip(self.acts).try_for_each(|(e, a)| e.ring(p, b, layer, &a[layer], self.each))?;
            self.rest(p, b, layer)?;
        }
        globals.get(i).filter(|_| last).map_or(Ok(()), |&g| self.queries(p, b, g))
    }

    /// Makes `passes` passes with `ends` before and behind their layers; `spare` ones whole or not at
    /// all. Their attention over the global caches is the same in each.
    // TODO(proof #1217): a step that is left out leaves no program behind.
    fn make<M: Prepare>(&self, what: &str, passes: u32, ends: [Edge<'_>; 2], m: &mut M, spare: bool) -> Result<Option<Shared<M::P>>> {
        let d = &self.all.m.d;
        let globals: Vec<usize> = (0..d.n_layers).filter(|&x| d.is_global(x)).collect();
        let (lanes, rows, parts) = (self.seats.len(), self.each, self.parts(&globals));
        // (which body, which of its programs)
        let of: Vec<(usize, usize)> = parts.iter().enumerate().flat_map(|(i, v)| (0..v.len()).map(move |j| (i, j))).collect();
        let bodies = set(m, spare, passes as usize * of.len(), |n| {
            let (i, j) = of[n % of.len()];
            let more = if parts[i].len() > 1 { format!(", layers {:?}", parts[i][j]) } else { String::new() };
            format!("{what} {} of {lanes} lanes, {rows} rows each, part {i}{more}", n / of.len())
        }, |n, p, b| {
            let (pass, (i, j)) = ((n / of.len()) as u32, of[n % of.len()]);
            let edge = [j == 0, j + 1 == parts[i].len()];
            if i == 0 && edge[0] {
                ends[0](pass, p, b)?;
            }
            self.body(&globals, i, parts[i][j].clone(), edge, p, b)?;
            if i + 1 == parts.len() && edge[1] { ends[1](pass, p, b) } else { Ok(()) }
        })?;
        let Some(bodies) = bodies else { return Ok(None) };
        let mut body: Vec<Vec<Vec<M::P>>> = (0..passes).map(|_| parts.iter().map(|_| vec![]).collect()).collect();
        bodies.into_iter().enumerate().for_each(|(n, x)| body[n / of.len()][of[n % of.len()].0].push(x));
        let mut made = Shared { body, seats: globals.iter().map(|_| self.seats.iter().map(|_| ByWidth::default()).collect()).collect() };
        for (&g, of) in globals.iter().zip(0..) {
            for (lane, (e, a)) in self.seats.iter().zip(self.acts).enumerate() {
                for nch in coarse(self.all.l.chunks()) {
                    let one = set(m, spare, 1, |_| format!("{what}, lane {lane} layer {g}, {rows} rows over {nch} chunks"), |_, p, b| {
                        e.chunks(p, b, g, &a[g], rows, 0, nch)?;
                        e.merge(p, b, g, &a[g], rows, nch)
                    })?;
                    let Some(one) = one.and_then(|mut v| v.pop()) else {
                        m.release(made.all().collect())?;
                        return Ok(None);
                    };
                    made.seats[of][lane].insert(nch, one);
                }
            }
        }
        Ok(Some(made))
    }
}

/// Makes the programs of the lanes' steps.
pub(super) fn programs<M: Prepare>(
    k: &Kernels<'_>,
    l: &LaneLayout,
    ks: Option<&Widths>,
    steer: Option<&crate::engine::direct_steer::SteerKernel<'_>>,
    m: &mut M,
) -> Result<LanePrograms<M::P>> {
    let plain = target(k, l, &l.plain, steer, m, false)?.ok_or("a step without its programs")?;
    Ok(LanePrograms { plain, drafted: None, drafts: None, alone: l.seats.iter().map(|_| Steps::new(ks)).collect() })
}

/// The step `r` of the target, steered if the load is: from the tokens to the choices.
fn target<M: Prepare>(
    k: &Kernels<'_>,
    l: &LaneLayout,
    r: &Round,
    steer: Option<&crate::engine::direct_steer::SteerKernel<'_>>,
    m: &mut M,
    spare: bool,
) -> Result<Option<Shared<M::P>>> {
    let all = Emit::new(k, &r.step).with_steer(steer);
    let seats = l.seats.iter().map(|s| Emit { k, l: &r.step, m: &s.own.dec, sight: Sight::Causal, steer: None }).collect();
    let pass = Pass { all, seats, step: &r.step.step, acts: &r.acts, each: r.each, out: r.step.fin };
    let (e, rows) = (Emit::new(k, &r.step), r.step.rows);
    let first = |_, p: &mut Prog, b: Bind<'_, '_>| match &r.step.draft {
        Some(dr) => e.embed_drafted(p, b, dr, rows),
        None => e.embed(p, b, 0, &r.step.step[0], rows),
    };
    pass.make("step", 1, [&first, &|_, p, b| e.readout(p, b, rows, r.picks)], m, spare)
}

/// The drafter's passes for the step `r`, a row of every lane each, whole or not at all.
fn drafts<M: Prepare>(k: &Kernels<'_>, l: &LaneLayout, r: &Round, m: &mut M) -> Result<Option<Shared<M::P>>> {
    let dr = r.step.draft.as_ref().ok_or("lanes without a drafter")?;
    let e = Emit::new(k, &r.step);
    let own = |s: &'_ Seat| -> Result<_> { Ok(s.own.draft.as_ref().ok_or("a lane without its drafter")?.dec.clone()) };
    let decs = l.seats.iter().map(own).collect::<Result<Vec<_>>>()?;
    let seats = decs.iter().map(|m| Emit { m, ..e.drafter(dr) }).collect();
    let pass = Pass { all: e.drafter(dr), seats, step: &dr.acts, acts: &r.drafting, each: STEP_ROWS, out: dr.y };
    let lanes = l.seats.len() as u32;
    pass.make("draft", dr.k, [&|i, p, b| e.draft_in(p, b, dr, i, lanes), &|i, p, b| e.draft_out(p, b, dr, i, lanes)], m, true)
}

/// What moves between the staging `one` and a lane: the rings whole, the global caches by chunks.
/// `within`: the allocations of the two.
fn stage_pairs(one: &Layout, seat: &Seat, within: [Span; 2]) -> Result<StagePairs> {
    let state = reuse::state_of(one)?;
    state.stage_pairs(&state.at(&rows(&seat.own).caches, &[seat.rings])?, None, within)
}

/// The same for a shelf, whose rings are a kept position's: chunks of the caches alone.
fn shelf_pairs(one: &Layout, shelf: &[Span], within: [Span; 2]) -> Result<StagePairs> {
    let state = reuse::state_of(one)?;
    state.stage_pairs(&state.at(shelf, &[])?, None, within)
}

/// The lanes of an open load.
struct Engine {
    resident: Resident,
    owner: Owner,
    stage: Option<LaneStage>,
    kept: Kept,
    /// The images and clips of the lanes' requests (`None`: the load reads text alone).
    media: Option<Media>,
    eos: Vec<u32>,
    /// The lane whose step was the last one, where it ran alone: its choice and its row are then in
    /// the one-lane buffers.
    alone: Option<usize>,
    /// The draft widths the load has programs for (empty: it does not draft), and each lane's drafting.
    widths: Vec<u64>,
    drafting: Vec<Drafting>,
    pace: LanePace,
    /// How the lanes take their next steps, and whether the last one verified the drafts of all.
    way: Way,
    round: bool,
    /// Where the last step left the rows the step taps read.
    planes: StepPlanes,
    /// Per-lane steering host state (`None` when `--steer` is not configured: zero allocations,
    /// zero per-admission writes, and zero per-round diagnostic checks on the off path).
    steer: Option<crate::engine::direct_steer::LaneSteerState>,
    /// Shared host-side committed-row reader for per-token steering readouts (`None` when `--steer` is off).
    host_rows: Option<crate::engine::insight::direct::host_rows::HostRows>,
    /// Per-token steering readout state (`None` when `--steer` is off).
    steer_readout: Option<crate::engine::direct_steer::SteerReadout>,
}

impl Engine {
    fn check_steer_fault(&self) -> Result<()> {
        if let Some(st) = &self.steer {
            st.check_fault("")?;
        }
        Ok(())
    }

    fn own(&self) -> Result<&LaneLayout> {
        Ok(&self.resident.lanes.as_ref().ok_or("a load without lanes")?.1)
    }

    fn programs(&self) -> Result<&LanePrograms<PreparedDag>> {
        Ok(self.resident.progs.as_ref().and_then(|p| p.lanes.as_ref()).ok_or("Gemma 4 Direct programs were released")?)
    }

    /// Whether a step that verifies the drafts of all lanes has room and programs for lanes at `at`.
    // TODO(proof #1217): every row of such a step, also of a lane that waits, is below the
    // context.
    fn fits_round(&self, mut at: impl Iterator<Item = u32>) -> bool {
        let Ok((rows, step)) = self.own().and_then(|l| Ok((l.drafted.as_ref().ok_or("no such step")?.each, self.programs()?.drafted.as_ref().ok_or("no such step")?))) else { return false };
        at.all(|pos| pos + rows <= self.resident.layout.ctx && step.reaches(pos + rows - 1))
    }

    /// One step that verifies the drafts of every lane that writes. The drafter runs before it, over all
    /// lanes at once if there is room for its programs.
    fn verify_all(&mut self, asks: &[Ask<'_>], parked: &[u32]) -> Result<Vec<Verified>> {
        self.check_steer_fault()?;
        let from = Instant::now();
        let l = self.own()?;
        let ([to, back], rows) = (l.drafts.ok_or("lanes without a drafter")?, l.drafted.as_ref().ok_or("lanes without a drafted step")?.each as usize);
        let (mut at, mut ends, mut ks) = (parked.to_vec(), vec![None; self.lanes()], vec![0; self.lanes()]);
        // (the passes of all lanes read a state of a lane that waits too: one of its own)
        // TODO(proof #1217): every state a step or a draft pass reads for a lane is that lane's.
        let mut states = (0..self.lanes()).map(|lane| self.state(lane)).collect::<Result<Vec<_>>>()?;
        let mut tokens = vec![0; self.lanes()];
        for ask in asks {
            let (pos, own) = (u32::try_from(ask.pos)?, &self.drafting[ask.lane]);
            (at[ask.lane], ends[ask.lane]) = (pos, Some(pos + rows as u32 - 1));
            (states[ask.lane], tokens[ask.lane]) = (own.state, u32::try_from(ask.last)?);
            ks[ask.lane] = own.shared(ask.left).and_then(|k| self.resident.draft_room(Some(ask.lane), pos, Maker::Own, k)).unwrap_or(0);
        }
        self.resident.put_bytes(to, &round_words(&at, &states, &tokens, rows))?;
        self.owner.lease.before_program()?;
        let r = &mut self.resident;
        let programs = r.progs.as_ref().and_then(|p| p.lanes.as_ref()).ok_or("Gemma 4 Direct programs were released")?;
        let mut seq = Vec::new();
        // (one lane that drafts beside others that do not has passes of its own)
        let starts: Vec<_> = ks.iter().zip(&at).map(|(&k, &pos)| (k > 0).then_some(pos)).collect();
        let many = starts.iter().flatten().count() > 1;
        let together = programs.drafts.as_ref().filter(|p| many && starts.iter().flatten().all(|&pos| p.reaches(pos)));
        if let Some(p) = together {
            seq = p.step(&starts)?;
        }
        for (lane, &k) in ks.iter().enumerate().filter(|x| together.is_none() && *x.1 > 0) {
            let passes = programs.lane(lane).and_then(|s| s.draft.as_ref()?.draft.serving(chunks_of(at[lane]))).ok_or("a lane without its draft passes")?;
            seq.extend(&passes.1[..k as usize]);
        }
        let drafters = seq.len();
        seq.extend(programs.drafted.as_ref().ok_or("lanes without a drafted step")?.step(&ends)?);
        crate::engine::direct_trace::run_marked_step(&mut r.session, &seq, drafters, true, "Gemma 4 drafted lanes step")?;
        if let Some(st) = self.steer.as_mut().filter(|st| st.should_verify()) {
            r.verify_steer_round(true, st.active_doses())?;
            st.bump_verified();
        }
        let raw = r.read(back, back.bytes())?;
        let ms = from.elapsed().as_secs_f64() * 1e3;
        self.pace.round(ms);
        (self.round, self.alone, self.planes) = (true, None, StepPlanes::Shared(rows as u32));
        asks.iter().map(|ask| {
            let k = ks[ask.lane];
            self.drafting[ask.lane].stepped(k, ms);
            Ok(round_reply(&raw, self.lanes(), ask.lane, rows, ask.last, k as usize)?)
        }).collect()
    }

    /// The staging, for one of its moves.
    fn staged<T>(&mut self, f: impl FnOnce(&mut LaneStage, &mut Resident) -> Result<T>) -> Result<T> {
        self.owner.lease.before_program()?;
        f(self.stage.as_mut().ok_or("a load without its staging")?, &mut self.resident)
    }

    /// Runs the step of the only writing lane, if that is so and the load has it. Nothing of another
    /// lane is written: a prompt it reads keeps its rows in the staging's caches.
    fn step_alone(&mut self, writes: &[Option<u32>], ids: &[u32]) -> Result<Option<usize>> {
        let r = &mut self.resident;
        let missing = "Gemma 4 Direct programs were released";
        self.round = false;
        let Some((lane, pos, _)) = r.progs.as_ref().and_then(|p| p.lanes.as_ref()).ok_or(missing)?.alone(writes) else { return Ok(None) };
        let from = Instant::now();
        let cursor = r.lanes.as_ref().and_then(|l| l.1.seats.get(lane)).ok_or("a load without this lane")?.own.step[0].flow.cursor;
        r.put_words(cursor, &[pos])?;
        r.put_words(r.layout.tile[0].flow.ids, &[ids[lane]])?;
        self.owner.lease.before_program()?;
        let step = r.progs.as_ref().and_then(|p| p.lanes.as_ref()?.alone(writes)).ok_or(missing)?.2;
        crate::engine::direct_trace::run_marked(&mut r.session, &step.iter().collect::<Vec<_>>(), true, "Gemma 4 step of a lane alone")?;
        if let Some(st) = self.steer.as_mut().filter(|st| st.should_verify()) {
            r.verify_steer_alone(1, st.active_dose(lane))?;
            st.bump_verified();
        }
        self.drafting[lane].state = self.state(lane)?;
        self.drafting[lane].stepped(0, from.elapsed().as_secs_f64() * 1e3);
        self.planes = StepPlanes::Own { width: STEP_ROWS, odd: false };
        Ok(Some(lane))
    }

    /// Host memory behind the lanes' kept prompts (`--cache-ram`), and their files (`--prompt-store`).
    fn saved(&mut self, cfg: &EngineConfig, fp8: bool) -> Result<(Option<Vec<HostSide>>, Option<Files>)> {
        let slots = self.kept.slots as usize;
        let lanes = reuse::lanes(self.own()?, slots)?;
        let (lease, r) = (&self.owner.lease, &mut self.resident);
        let hbm = r.lanes.as_ref().ok_or("a load without lanes")?.0;
        PromptState::open_lanes(&mut r.session, &lanes, &[hbm], cfg.prompt_store.as_ref(), &reuse::key(cfg, fp8, &r.layout), &|| lease.before_program().map_err(|e| e.to_string()))
    }

    /// Where the states of `lane`'s own steps begin among those of all lanes.
    fn state(&self, lane: usize) -> Result<u32> {
        Ok(u32::try_from(lane * self.resident.layout.rows as usize)?)
    }

}

impl LaneEngine for Engine {
    fn lanes(&self) -> usize {
        self.own().map_or(0, |l| l.seats.len())
    }

    fn max_ctx(&self) -> usize {
        self.resident.layout.ctx as usize
    }

    fn eos_ids(&self) -> &[u32] {
        &self.eos
    }

    fn method(&self) -> &'static str {
        METHODS[0]
    }

    fn vocab(&self) -> [usize; 2] {
        [self.resident.layout.d.vocab as usize; 2]
    }

    fn tile_rows(&self) -> Option<usize> {
        Some(TILE as usize)
    }

    fn tiled_rows(&self, len: usize) -> usize {
        len
    }

    /// The request runs under the rules of one lane: the family's draw, and a reply that ends with
    /// the context.
    fn lane_starts(&mut self, lane: usize, request: &mut Lane<u32>) -> Result<()> {
        self.check_steer_fault()?;
        let prompt: Vec<i32> = request.prompt.iter().map(|&t| t as i32).collect();
        let ctx = self.max_ctx();
        let fail_clear = |steer: &mut Option<crate::engine::direct_steer::LaneSteerState>,
                          readout: &mut Option<crate::engine::direct_steer::SteerReadout>| {
            if let Some(st) = steer.as_mut() {
                st.clear_pending(lane);
            }
            if let Some(ro) = readout.as_mut() {
                ro.end(lane);
            }
        };
        if let Err(e) = self.media.as_mut().map_or(Ok(()), |m| m.begin(lane, &prompt)) {
            fail_clear(&mut self.steer, &mut self.steer_readout);
            return Err(Refused(e).into());
        }
        if let Err(e) = check_prompt(&prompt, ctx, self.vocab()[1]) {
            fail_clear(&mut self.steer, &mut self.steer_readout);
            return Err(Refused(e).into());
        }
        (request.params.coupled, request.params.draft_trunc) = (true, true);
        let widths = match request_widths(&self.widths, &request.params) {
            Ok(w) => w,
            Err(e) => {
                fail_clear(&mut self.steer, &mut self.steer_readout);
                return Err(Refused(e).into());
            }
        };
        self.drafting[lane] = Drafting::of(&widths);
        self.pace.begins(lane, &widths);
        request.params.max_new = request.params.max_new.min((ctx - prompt.len()) as u64);
        if let Some(st) = &mut self.steer {
            match st.take_next_start(lane) {
                crate::engine::direct_steer::SteerStart::Fixed(dose) => {
                    let (clean, mark) = self.resident.steer_set_lane(lane, dose)?;
                    st.set_started(lane, clean, mark);
                }
                crate::engine::direct_steer::SteerStart::Auto { reading, verdict_row } => {
                    if let Err(why) = self.resident.check_auto_verdict_row(prompt.len(), verdict_row) {
                        st.clear_pending(lane);
                        if let Some(ro) = self.steer_readout.as_mut() {
                            ro.end(lane);
                        }
                        return Err(Refused(why).into());
                    }
                    let _ = self.resident.steer_set_lane(lane, 0.0)?;
                    st.set_auto_probe(lane, reading, verdict_row);
                }
            }
        }
        Ok(())
    }

    fn marks(&self, lane: usize) -> Vec<ImageId> {
        let mut out = Vec::new();
        if let Some(m) = self.steer.as_ref().and_then(|st| st.mark(lane)) {
            out.push(m);
        }
        if let Some(media) = &self.media {
            out.extend_from_slice(media.marks(lane));
        }
        out
    }

    fn uncut(&self, lane: usize) -> &[(usize, usize)] {
        self.media.as_ref().map_or(&[], |m| &m.placed(lane).blocks)
    }

    fn prepare_rows(&mut self, lane: usize, from: usize) -> Result<bool> {
        let Some(media) = &mut self.media else { return Ok(false) };
        media.prepare(lane, from, &mut self.resident, &self.owner.lease).map_err(Fault::of_lane)
    }

    fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, _keep: Option<usize>) -> Result<usize> {
        self.check_steer_fault()?;
        if let Some(st) = &self.steer {
            self.resident.steer_prepare_prefill(st.active_dose(lane))?;
        }
        self.staged(|s, r| s.stage(&mut r.session, lane, base, 0))?;
        let none = Placed::default();
        let placed = self.media.as_ref().map_or(&none, |m| m.placed(lane));
        let end = self.resident.prompt_tiles(prompt, placed, base, stride == Stride::Free, &self.owner.lease)?;
        self.staged(|s, _| s.read(lane, end, 0))?;
        Ok(end)
    }

    /// Lands the prompt in the lane's own caches, and its readout in the lane's row of the step's.
    fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
        if let Some(heard) = self.media.as_ref().and_then(|m| m.heard(lane)) {
            crate::log_behind!("[g4-direct] lane {lane} audio: {heard}");
        }
        self.staged(|s, r| s.done(&mut r.session, lane, rows, 0))?;
        let (token, row) = (self.resident.token()?, self.resident.logits(0)?);
        self.alone = None;
        let l = self.own()?;
        let (pick, capped) = (l.plain.picks.subspan(lane as u64 * 4, 4)?, l.plain.step.capped.subspan((lane * row.len()) as u64, row.len() as u64)?);
        self.resident.put_bytes(pick, &token.to_le_bytes())?;
        self.resident.put_bytes(capped, &row)?;
        if !self.widths.is_empty() {
            let (from, to) = (self.resident.layout.fin, self.own()?.seats[lane].own.fin);
            let state = self.resident.read(from, u64::from(self.resident.layout.hp) * 2)?;
            self.resident.put_bytes(to, &state)?;
            self.drafting[lane].state = self.state(lane)?;
        }
        Ok(())
    }

    fn method_of(&self, params: &GenParams) -> &'static str {
        METHODS[usize::from(request_widths(&self.widths, params).is_ok_and(|w| !w.is_empty()))]
    }

    fn drafts(&self) -> bool {
        !self.widths.is_empty()
    }

    fn apart(&mut self, at: &[(usize, usize)]) -> bool {
        let Ok(programs) = self.programs() else { return false };
        let own = |&(lane, pos): &(usize, usize)| programs.lane(lane).is_some_and(|s| s.plain.serving(chunks_of(pos as u32)).is_some());
        let own = at.iter().all(own);
        // (own steps must be possible too: a lane that waits near the end of its context leaves the
        // others no room for a drafted step, and `verify` then takes those)
        let round = own && at.iter().any(|x| self.drafting[x.0].drafts()) && self.fits_round(at.iter().map(|x| x.1 as u32));
        self.way = self.pace.way(at.iter().map(|x| x.0), own, round);
        self.way != Way::Step
    }

    /// (all lanes in one step, or one at a time in programs that write no other)
    fn verify(&mut self, asks: &[Ask<'_>], parked: &[u32]) -> Result<Vec<Verified>> {
        self.resident.lister.stale();
        if self.way == Way::Round && asks.len() > 1 && self.fits_round(parked.iter().copied()) {
            return self.verify_all(asks, parked);
        }
        self.round = false;
        let &Ask { lane, last, pos, left, .. } = asks.first().ok_or("a verify step without a lane")?;
        let (at, token) = (u32::try_from(pos)?, u32::try_from(last)?);
        let own = &self.drafting[lane];
        let k = own.own(left).and_then(|k| self.resident.draft_room(Some(lane), at, Maker::Own, k));
        let Some(k) = k else {
            let (mut writes, mut ids) = (vec![None; self.lanes()], vec![0; self.lanes()]);
            (writes[lane], ids[lane]) = (Some(at), token);
            self.step_alone(&writes, &ids)?.ok_or("a lane without steps of its own")?;
            return Ok(vec![Verified { input: vec![last], greedy: vec![self.resident.token()? as i32] }]);
        };
        let from = Instant::now();
        let out = self.resident.speculate(Some(lane), at, token, own.state, Maker::Own, k, &self.owner.lease)?;
        if let Some(st) = self.steer.as_mut().filter(|st| st.should_verify()) {
            self.resident.verify_steer_alone(k + 1, st.active_dose(lane))?;
            st.bump_verified();
        }
        self.drafting[lane].stepped(k, from.elapsed().as_secs_f64() * 1e3);
        self.planes = StepPlanes::Own { width: k + STEP_ROWS, odd: false };
        let words = |v: Vec<u32>| v.into_iter().map(|x| x as i32);
        Ok(vec![Verified { input: std::iter::once(last).chain(words(out.drafts)).collect(), greedy: words(out.picks).collect() }])
    }

    fn verified_row(&mut self, lane: usize, row: usize) -> Result<Vec<u8>> {
        if self.round {
            let r = self.own()?.drafted.as_ref().ok_or("lanes without a drafted step")?;
            let bytes = r.step.d.vocab * 2;
            let of = r.step.capped.subspan((lane as u64 * u64::from(r.each) + row as u64) * bytes, bytes)?;
            return self.resident.read(of, bytes);
        }
        self.resident.logits(u32::try_from(row)?)
    }

    fn verified_list(&mut self, lane: usize, row: usize) -> Result<Option<Vec<u8>>> {
        let round = if self.round { Some(self.own()?.drafted.as_ref().ok_or("lanes without a drafted step")?.each as usize) } else { None };
        let r = &mut self.resident;
        let ([i, row], together) = round.map_or(([0, row], r.layout.rows as usize), |each| ([2, lane * each + row], each));
        r.lister.row(&mut r.session, &self.owner.lease, i, row, together).map(Some)
    }

    // TODO(proof #1217): the state a lane's next drafts start from is the row that chose its
    // last token.
    fn verify_done(&mut self, lane: usize, picked: &[i32], _left: usize, _params: &GenParams) -> Result<()> {
        // (a step of all lanes leaves its states where the lane's own steps leave theirs)
        let (first, own) = (self.state(lane)?, &mut self.drafting[lane]);
        own.state = first + own.done(lane, picked.len(), self.round, &mut self.pace)? as u32;
        Ok(())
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
        self.staged(|s, r| s.resume(&mut r.session, lane, from, rows, slot, 0))?;
        self.owner.cached(lane, rows);
        Ok(())
    }

    fn keep(&mut self, slot: usize) -> Result<()> {
        self.check_steer_fault()?;
        self.staged(|s, r| s.keep(&mut r.session, slot))
    }

    fn shelves(&self) -> Shelves {
        let (Ok(l), Some(stage)) = (self.own(), &self.stage) else { return Shelves::default() };
        let one = &self.resident.layout;
        let shelf = l.shelves.first().and_then(|first| reuse::state_of(one).ok()?.at(first, &[]).ok());
        shelf.map_or_else(Shelves::default, |s| s.shelves(stage.places() - l.seats.len()))
    }

    fn park(&mut self, lane: usize, shelf: usize, rows: usize, state: Option<[usize; 2]>) -> Result<()> {
        self.staged(|s, r| s.park(&mut r.session, lane, shelf, rows, state))
    }

    fn copies(&mut self, work: Copies) -> Result<()> {
        let hbm = self.resident.lanes.as_ref().ok_or("a load without lanes")?.0;
        let lease = &self.owner.lease;
        direct_host::with_copies(&mut self.resident.session, &[hbm], &|| lease.before_program().map_err(|e| e.to_string()), work)
    }

    fn prompt_stopped(&mut self, lane: usize) -> Result<bool> {
        self.check_steer_fault()?;
        self.staged(|s, r| s.stopped(&mut r.session, lane))
    }

    /// A lane without output writes its row at `parked[lane]`, behind the rows it keeps, where the
    /// next prompt tile or step of it writes again.
    fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], _need_logits: bool) -> Result<()> {
        self.check_steer_fault()?;
        let (n, ctx) = (self.lanes(), self.resident.layout.ctx);
        if [tok_ids.len(), cursors.len(), parked.len()] != [n; 3] {
            return Err("a step of other lanes".into());
        }
        let writes: Vec<Option<u32>> = cursors.iter().map(|&c| u32::try_from(c).ok()).collect();
        let at: Vec<u32> = writes.iter().zip(parked).map(|(w, &p)| w.unwrap_or(p)).collect();
        if let Some(pos) = at.iter().find(|&&pos| pos >= ctx) {
            return Err(format!("decode position {pos} beyond the {ctx}-position lanes").into());
        }
        self.alone = self.step_alone(&writes, tok_ids)?;
        if self.alone.is_some() {
            return Ok(());
        }
        let inputs = self.own()?.inputs;
        self.resident.put_bytes(inputs, &step_words(&at, tok_ids, inputs.bytes() as usize))?;
        self.owner.lease.before_program()?;
        let r = &mut self.resident;
        let programs = r.progs.as_ref().and_then(|p| p.lanes.as_ref()).ok_or("Gemma 4 Direct programs were released")?;
        let from = Instant::now();
        crate::engine::direct_trace::run_marked(&mut r.session, &programs.plain.step(&writes)?, true, "Gemma 4 lanes step")?;
        if let Some(st) = self.steer.as_mut().filter(|st| st.should_verify()) {
            r.verify_steer_round(false, st.active_doses())?;
            st.bump_verified();
        }
        self.pace.shared(from.elapsed().as_secs_f64() * 1e3);
        self.planes = StepPlanes::Shared(STEP_ROWS);
        // (their states lie behind those of the lanes' own steps)
        let first = self.state(n)?;
        for (lane, own) in self.drafting.iter_mut().enumerate().filter(|x| writes[x.0].is_some()) {
            own.state = first + lane as u32;
        }
        Ok(())
    }

    fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        if let Some(lane) = self.alone {
            let mut of = vec![0; self.lanes()];
            of[lane] = self.resident.token()?;
            return Ok(of);
        }
        let (picks, n) = (self.own()?.plain.picks, self.lanes() as u64);
        let raw = self.resident.read(picks, n * 4)?;
        Ok(raw.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect())
    }

    fn row_lists(&mut self) -> Result<Option<Vec<u8>>> {
        let (n, r) = (self.lanes(), &mut self.resident);
        if let Some(lane) = self.alone {
            r.lister.stale();
            let list = r.lister.row(&mut r.session, &self.owner.lease, 0, 0, 1)?;
            let mut of = vec![0; n * list.len()];
            of[lane * list.len()..][..list.len()].copy_from_slice(&list);
            return Ok(Some(of));
        }
        r.lister.all(&mut r.session, &self.owner.lease, 1).map(Some)
    }

    fn logit_rows(&mut self) -> Result<Vec<u8>> {
        if let Some(lane) = self.alone {
            let row = self.resident.logits(0)?;
            let mut of = vec![0; self.lanes() * row.len()];
            of[lane * row.len()..][..row.len()].copy_from_slice(&row);
            return Ok(of);
        }
        let (capped, bytes) = (self.own()?.plain.step.capped, self.lanes() as u64 * self.resident.layout.d.vocab * 2);
        self.resident.read(capped, bytes)
    }

    fn tell(&mut self, event: LaneEvent<'_>) {
        let Resident { session, lane_taps, .. } = &mut self.resident;
        if let Some(taps) = lane_taps {
            taps.told(session, event, self.planes);
        }
        if let (Some(ro), Some(rows), Some(st)) = (
            self.steer_readout.as_mut(),
            self.host_rows.as_mut(),
            self.steer.as_ref(),
        ) {
            ro.told(session, rows, event, self.planes, st.active_doses());
        }
    }

    fn progress(&mut self) -> LaneProgress<'_> {
        self.owner.progress()
    }

    fn lane_retired(&mut self, lane: usize) {
        if let Some(st) = &mut self.steer {
            let resident = &mut self.resident;
            st.retire_lane(lane, || resident.steer_set_lane(lane, 0.0).map(|_| ()));
        }
        if let Some(m) = &mut self.media {
            m.ended(lane);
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
        _from_tile: Option<(usize, usize)>,
    ) -> Result<Option<crate::engine::direct_steer::AutoVerdict>> {
        let Some((reading, vrow)) = self.steer.as_mut().and_then(|st| st.take_auto_probe(lane)) else {
            return Ok(None);
        };
        let (verdict, clean, mark) = self.resident.steer_eval_auto_lane(lane, reading, vrow)?;
        if let Some(ro) = self.steer_readout.as_mut() {
            ro.note_prompt_verdict(lane, &verdict);
        }
        if verdict.armed && verdict.dose != 0.0 {
            if let Some(st) = &mut self.steer {
                st.set_started(lane, clean, mark);
            }
        }
        Ok(Some(verdict))
    }

    fn lanes_cleared(&mut self) {
        self.owner.clear();
        if let Some(ro) = self.steer_readout.as_mut() {
            ro.clear_all();
        }
        if let Some(st) = &mut self.steer {
            let resident = &mut self.resident;
            st.reset_all(|lane| resident.steer_set_lane(lane, 0.0).map(|_| ()));
        }
        if let Some(m) = &mut self.media {
            (0..self.drafting.len()).for_each(|lane| m.ended(lane));
        }
    }
}

/// The host's words of a step, `bytes` long: the tokens, and each lane's position in a line of its own
/// at the end.
fn step_words(at: &[u32], ids: &[u32], bytes: usize) -> Vec<u8> {
    let mut out: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    out.resize(bytes - at.len() * LINE as usize, 0);
    at.iter().for_each(|&pos| line(&mut out, pos));
    out
}

/// A Gemma 4 load that serves several lanes.
pub(super) struct Server {
    engine: Engine,
    lanes: LaneLoop,
}

impl LaneServer for Server {
    fn hbm_bytes(&self) -> [u64; 5] {
        self.engine.owner.ledger
    }

    fn image_input(&self) -> Option<(&VisionSpec, ImageLimits)> {
        self.engine.media.as_ref().map(|m| (&m.images.spec, m.images.limits))
    }

    fn set_images(&mut self, lane: usize, images: Vec<PreparedImage>) {
        if let Some(m) = &mut self.engine.media {
            m.images.inputs.bring(lane, images);
        }
    }

    fn audio_input(&self) -> Option<AudioInput> {
        self.engine.media.as_ref()?.audio.as_ref().map(|a| a.0)
    }

    fn set_clips(&mut self, lane: usize, clips: Vec<Clip>) {
        if let Some((_, inputs)) = self.engine.media.as_mut().and_then(|m| m.audio.as_mut()) {
            inputs.bring(lane, clips);
        }
    }

    fn vision_report(&mut self) -> Option<VisionReport> {
        self.vision_report_of(0)
    }

    fn vision_report_of(&mut self, lane: usize) -> Option<VisionReport> {
        self.engine.media.as_ref()?.images.inputs.lane(lane).report()
    }

    fn draft_widths(&self) -> Option<Vec<u64>> {
        Some(self.engine.widths.clone())
    }

    fn steer_digest(&self) -> Option<[u64; 2]> {
        self.engine.resident.steer_digest()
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
        st.set_next_start(lane, crate::engine::direct_steer::SteerStart::Auto { reading, verdict_row })?;
        if let Some(ro) = self.engine.steer_readout.as_mut() {
            ro.set_next(lane, crate::engine::direct_steer::WIRE_MODE_AUTO_UNARMED, 0.0);
        }
        Ok(())
    }

    fn set_steer_dose_live(&mut self, lane: usize, dose: f32, mode: u8) -> Reply<()> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())?;
        let Some(st) = &mut self.engine.steer else {
            return Ok(());
        };
        st.check_lane(lane)?;
        let (clean, _) = self.engine.resident.steer_set_lane(lane, dose)?;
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
        self.lanes.idle(&mut self.engine, stop).map_err(|e| e.to_string())
    }

    fn clear_all(&mut self) {
        self.lanes.clear(&mut self.engine);
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], host: HostRows<'_>) -> Stepped {
        Ok(self.lanes.step(&mut self.engine, admits, cancels, host)?)
    }
}

impl BatchLaneServer for Server {
    fn open_with_parent(cfg: &EngineConfig, h6: &Path, _lanes: u32, parent: Option<u32>) -> Reply<Self> {
        let (adm, owner, mut resident) = open_resident(cfg, h6, parent)?;
        let Admitted { spec, eos, kept, draft, images, audio, .. } = adm;
        let stage = resident.stage.take();
        let kept = Kept::of(INTERVAL, kept.slots, resident.layout.rings.bytes(), stage.as_ref().map_or(u64::from(CHUNK), LaneStage::chunk_rows));
        let eos = eos.iter().filter_map(|&x| u32::try_from(x).ok()).collect();
        let lanes = resident.lanes.as_ref().map_or(0, |l| l.1.seats.len());
        let drafting = (0..lanes).map(|_| Drafting::default()).collect();
        let programs = resident.progs.as_ref().and_then(|p| p.lanes.as_ref());
        let widths = draft.first().zip(programs).map_or_else(Vec::new, |((own, _), p)| p.drafts(&own.ks));
        let media = images.map(|(geo, _)| Media::new(cfg, lanes, geo.spec, audio, resident.layout.d.image_blocks));
        let steer = resident.steer_digest().map(|_| crate::engine::direct_steer::LaneSteerState::new(lanes));
        let (host_rows, steer_readout) = match (resident.steer_plan(), resident.lanes.as_ref()) {
            (Some(plan), Some((own, lane_layout))) => {
                let mut rows: Vec<u32> = std::iter::once(STEP_ROWS)
                    .chain(widths.iter().map(|&k| k as u32 + 1))
                    .collect();
                rows.sort_unstable();
                rows.dedup();
                match super::taps::bind_lane_host_rows(&resident.layout, &rows, resident.hbm, (*own, lane_layout), Some(plan)) {
                    Ok(hr) => (hr, Some(crate::engine::direct_steer::SteerReadout::new(plan, lanes))),
                    Err(e) => {
                        let why = direct_owner::load_failed(e, resident.close());
                        owner.live.set_phase("idle", "Gemma 4 Direct load failed");
                        return Err(why);
                    }
                }
            }
            _ => (None, None),
        };
        let mut engine = Engine {
            resident,
            owner,
            stage,
            kept,
            media,
            eos,
            alone: None,
            widths,
            drafting,
            pace: LanePace::new(lanes),
            way: Way::Step,
            round: false,
            planes: StepPlanes::Shared(STEP_ROWS),
            steer,
            host_rows,
            steer_readout,
        };
        let (hosts, files) = match engine.saved(cfg, spec.fp8_weights) {
            Ok(both) => both,
            Err(e) => {
                let Engine { mut resident, owner, stage, .. } = engine;
                resident.stage = stage;
                let why = direct_owner::load_failed(crate::engine::direct_refusal::settled(format!("Gemma 4 Direct lanes: {e}"), &mut resident.session), resident.close());
                owner.live.set_phase("idle", "Gemma 4 Direct load failed");
                return Err(why);
            }
        };
        crate::engine::mem_report::note_sram_peak(&engine.owner.live, &engine.resident.session);
        engine.owner.live.set_phase("idle", "ready");
        let lanes = LaneLoop::new(&engine).with_host(hosts).with_files(files);
        Ok(Self { engine, lanes })
    }

    fn close(self, _: crate::engine::direct_close::Left) -> Reply<()> {
        let Engine { mut resident, owner, stage, steer, .. } = self.engine;
        if let Some(st) = steer.filter(|st| st.verified_steps() > 0) {
            eprintln!(
                "[g4-batch] GAUDIUM_STEER_VERIFY: {} batched steps verified with 0 mismatches across {} lanes",
                st.verified_steps(),
                resident.lanes.as_ref().map_or(0, |l| l.1.seats.len()),
            );
        }
        resident.stage = stage;
        let closed = resident.close().map_err(|e| format!("close Gemma 4 Direct: {e}"));
        owner.live.set_phase("idle", "closed");
        closed
    }
}

#[cfg(test)]
mod tests {
    use super::super::plan::{dims, Draft, Extra, Soft};
    use super::super::runtime::{host_check, kernel_files, Emitter};
    use super::*;
    use crate::engine::gemma4::tests::{b12, b31, e2b, e4b};
    use crate::engine::direct_lanes::LaneKeep;
    use crate::engine::gemma4::G4Dims;
    use crate::model_spec::ModelSpec;

    fn laid(spec: ModelSpec, ctx: u32, lanes: u32, slots: u64, kv8: bool) -> (Layout, LaneLayout) {
        let one = Layout::plan(&G4Dims { kv8, ..dims(&spec).unwrap() }, ctx, &Extra::default()).unwrap();
        let l = LaneLayout::build(&one, lanes, LaneKeep { slots, ..LaneKeep::default() }, one.end.next_multiple_of(4096), u64::MAX).unwrap();
        (one, l)
    }

    /// Whether no two of `spans` share a byte.
    fn apart(mut spans: Vec<Span>) -> bool {
        spans.sort_by_key(|s| s.address());
        spans.windows(2).all(|w| w[0].address() + w[0].bytes() <= w[1].address())
    }

    #[test]
    fn each_lane_has_caches_rows_and_kept_rings_of_its_own() {
        for (spec, kv8) in [e2b(), e4b(), b12(), b31()].into_iter().flat_map(|s| [(s.clone(), false), (s, true)]) {
            let (one, l) = laid(spec, 8192, 3, 2, kv8);
            let d = &one.d;
            assert_eq!((l.seats.len(), l.kept.len(), l.plain.step.rows), (3, 6, 3));
            assert_eq!((l.bytes.kv_global, l.bytes.kv_ring), (3 * one.bytes.kv_global, 3 * one.bytes.kv_ring));
            assert!(l.bytes.total().is_multiple_of(4096) && l.base >= one.end);
            let mut spans = l.kept.clone();
            spans.extend([l.inputs, l.plain.picks, l.plain.step.fin, l.plain.step.logits, l.plain.step.capped]);
            for s in &l.seats {
                spans.push(s.rings);
                spans.extend(rows(&s.own).caches);
            }
            // what the lanes' attention writes, layer by layer
            for g in 0..d.n_layers {
                for a in l.plain.acts.iter().map(|a| &a[g]) {
                    spans.extend([a.q, a.core, a.ring.qb, a.ring.scores, a.ring.probs, a.ring.part, a.ring.stats]);
                    spans.extend((!d.is_shared(g)).then_some([a.k, a.v]).into_iter().flatten().filter(|s| s.bytes() < l.plain.step.step[g].k.bytes()));
                    spans.extend(d.is_global(g).then_some(a.gqb));
                }
                spans.extend([l.plain.step.step[g].h, l.plain.step.step[g].h2, l.plain.step.step[g].x[1]]);
            }
            let end = l.base + l.bytes.total();
            assert!(spans.iter().all(|s| s.address() >= l.base && s.address() + s.bytes() <= end));
            assert!(apart(spans));
            // a layer without keys of its own reads those of its lane
            for s in &l.seats {
                for g in 0..d.n_layers {
                    assert_eq!(s.own.seen[g].k.address(), s.own.kv[d.kv_source(g)].unwrap().k.address());
                }
            }
        }
    }

    /// The image and audio embedders of E2B and E4B, of 12B, and of 31B.
    const SMALL: Soft = Soft { budget: 280, values: None, hid: 768, samples: None };
    const UNIFIED: Soft = Soft { budget: 280, values: Some(6912), hid: 3840, samples: Some(640) };
    const TOWERED: Soft = Soft { budget: 280, values: None, hid: 1152, samples: None };

    #[test]
    fn lanes_without_room_are_refused_and_images_take_none_of_it() {
        let d = dims(&b12()).unwrap();
        let one = Layout::plan(&d, 4096, &Extra::default()).unwrap();
        let kept = LaneKeep { slots: 1, ..LaneKeep::default() };
        let bytes = LaneLayout::plan(&one, 2, kept).unwrap().bytes.total();
        let at = one.end.next_multiple_of(4096);
        assert!(LaneLayout::build(&one, 2, kept, at, bytes).is_ok());
        assert!(LaneLayout::build(&one, 2, kept, at, bytes - 4096).is_err());
        assert!(LaneLayout::plan(&one, 0, kept).is_err() && LaneLayout::plan(&one, 65, kept).is_err());
        let images = Layout::plan(&d, 4096, &Extra { soft: Some(UNIFIED), ..Extra::default() }).unwrap();
        assert!(images.total() > one.total() && images.tile[0].flow.ext.is_some());
        let beside = LaneLayout::plan(&images, 2, kept).unwrap();
        assert_eq!(beside.bytes.total(), bytes);
        let steps = [Some(&beside.plain), beside.drafted.as_ref()].into_iter().flatten();
        assert!(steps.flat_map(|r| &r.step.step).all(|a| a.flow.ext.is_none()), "a step reads no image");
    }

    #[test]
    fn the_staging_moves_every_cache_of_a_lane_once() {
        for spec in [e4b(), b31()] {
            let (one, l) = laid(spec, 12_288, 2, 0, true);
            let whole = |base: u64, bytes: u64| g2cf_exec::arena::Arena::hbm(base, bytes).unwrap().backing();
            let within = [whole(one.base, one.end - one.base), whole(l.base, l.bytes.total())];
            for s in &l.seats {
                let p = stage_pairs(&one, s, within).unwrap();
                assert_eq!((p.chunks.len(), p.save.len(), p.load.len()), (3, 1, 1));
                let moved = |side: fn(&(Span, Span)) -> Span| p.save.iter().chain(&p.chunks).flatten().map(side).collect::<Vec<_>>();
                for (spans, dec) in [(moved(|x| x.0), &one.dec), (moved(|x| x.1), &s.own.dec)] {
                    let all: u64 = dec.kv.iter().flatten().map(|kv| kv.k.bytes() + kv.v.bytes()).sum();
                    assert_eq!(spans.iter().map(|s| s.bytes()).sum::<u64>(), all);
                    assert!(apart(spans));
                }
                assert!(p.pages().unwrap() > 0);
            }
        }
    }

    /// What the lanes keep, as the load laid it out before its sizes had one owner (befd9c99a): the rings of
    /// every kept position, lane after lane and then the shelves', and each shelf's caches, by offset and
    /// size from the lanes' base on, and the bytes by category. Any other order, padding or size fails.
    #[test]
    fn the_kept_places_of_the_lanes_are_those_of_the_recorded_layouts() {
        use crate::engine::direct_lanes::retention_mark;
        let keep = |slots, shelves, rows| LaneKeep { slots, shelves, rows };
        let cases = [
            ("E2B", e2b(), false, false, 2, keep(2, 1, 8192)),
            ("E2B kv8", e2b(), true, false, 3, keep(1, 2, 4097)),
            ("E4B", e4b(), false, false, 2, keep(3, 2, 8192)),
            ("E4B kv8 drafting", e4b(), true, true, 4, keep(2, 3, 4096)),
            ("12B", b12(), false, false, 3, keep(2, 1, 4095)),
            ("12B drafting", b12(), false, true, 2, keep(1, 1, 12_288)),
            ("31B kv8", b31(), true, false, 2, keep(3, 2, 8192)),
            ("31B no shelves", b31(), false, false, 2, keep(2, 0, 0)),
            ("31B nothing kept", b31(), false, false, 2, keep(0, 0, 0)),
        ];
        let mut found = vec![];
        for (name, spec, kv8, drafting, lanes, kept) in cases {
            let d = G4Dims { kv8, ..dims(&spec).unwrap() };
            let draft = drafting.then(|| Draft { d: super::super::draft::tests::assist(&d).decoder_dims(&d), k: 4 });
            let one = Layout::plan(&d, 12_288, &Extra { draft, ..Extra::default() }).unwrap();
            let base = one.end.next_multiple_of(4096);
            let l = LaneLayout::build(&one, lanes, kept, base, u64::MAX).unwrap();
            let places = l.kept.iter().chain(l.shelves.iter().flatten()).map(|s| (s.address() - base, s.bytes()));
            found.push((name, l.kept.len(), l.shelves.iter().map(Vec::len).sum::<usize>(), l.bytes.kept, l.bytes.park, l.bytes.total(), retention_mark(places)));
            // the plan has the same bytes, and a page less than them is refused by the allocator
            assert_eq!(LaneLayout::plan(&one, lanes, kept).unwrap().bytes, l.bytes, "{name}");
            let short = LaneLayout::build(&one, lanes, kept, base, l.bytes.total() - 4096).unwrap_err();
            assert!(short.starts_with("Gemma 4 Direct"), "{name}: {short}");
        }
        let recorded: Vec<(&str, usize, usize, u64, u64, u64, u64)> = vec![
            ("E2B", 5, 6, 50_331_648, 62_914_560, 304_500_736, 12_663_465_301_107_275_753),
            ("E2B kv8", 5, 12, 37_748_736, 75_497_472, 286_793_728, 11_446_042_369_750_403_249),
            ("E4B", 8, 16, 251_658_240, 352_321_536, 1_108_705_280, 1_602_830_766_325_000_301),
            ("E4B kv8 drafting", 11, 24, 335_544_320, 226_492_416, 1_351_135_232, 5_524_078_938_743_308_858),
            ("12B", 7, 16, 4_026_531_840, 738_197_504, 7_443_279_872, 13_418_650_841_542_922_645),
            ("12B drafting", 3, 16, 1_342_177_280, 872_415_232, 4_207_431_680, 9_741_414_007_048_068_621),
            ("31B kv8", 8, 40, 10_066_329_600, 4_026_531_840, 18_544_209_920, 5_677_627_263_287_654_415),
            ("31B no shelves", 4, 0, 6_710_886_400, 0, 12_169_195_520, 18_212_536_076_081_002_261),
            ("31B nothing kept", 0, 0, 0, 0, 5_458_309_120, 14_695_981_039_346_656_037),
        ];
        assert_eq!(found, recorded);
    }

    /// What is refused, and by whom first: the sizes before the allocator, the allocator where it has no room.
    #[test]
    fn the_refusals_of_kept_places_are_the_recorded_ones() {
        let one = Layout::plan(&dims(&e4b()).unwrap(), 12_288, &Extra::default()).unwrap();
        let base = one.end.next_multiple_of(4096);
        let refused = |kept, room| LaneLayout::build(&one, 2, kept, base, room).unwrap_err();
        const SIZES: &str = "Direct lane prefix retention exceeds the addressable size";
        // positions, their rings together, and the chunks of a shelf's cache
        assert_eq!(refused(LaneKeep { slots: u64::MAX, shelves: 0, rows: 0 }, u64::MAX), SIZES);
        assert_eq!(refused(LaneKeep { slots: u64::MAX / 2, shelves: 2, rows: 4096 }, u64::MAX), SIZES);
        assert_eq!(refused(LaneKeep { slots: 1 << 50, shelves: 0, rows: 0 }, u64::MAX), SIZES);
        assert_eq!(refused(LaneKeep { slots: 1, shelves: 1, rows: u64::MAX }, u64::MAX), SIZES);
        // a load that is sized finds no room: the allocator refuses, at the first span past its end
        let kept = LaneKeep { slots: 2, shelves: 1, rows: 8192 };
        let l = LaneLayout::build(&one, 2, kept, base, u64::MAX).unwrap();
        let first_shelf_cache = l.shelves[0][0].address() - base;
        const NO_ROOM: &str = "Gemma 4 Direct layout: allocation exceeds the available span (the load does not fit the card's memory)";
        assert_eq!(refused(kept, first_shelf_cache), NO_ROOM);
        assert_eq!(refused(kept, l.kept[0].address() - base), NO_ROOM);
        // the lanes themselves come first
        assert_eq!(LaneLayout::build(&one, 0, LaneKeep { slots: u64::MAX, shelves: 0, rows: 0 }, base, u64::MAX).unwrap_err(), "Gemma 4 Direct runs up to 64 lanes, not 0");
    }

    /// Shelves lie beside everything a lane or a step has, take whole chunks of every global cache and
    /// the rings of one position, and are in the plan byte for byte.
    #[test]
    fn a_shelf_holds_the_first_chunks_of_every_global_cache() {
        for (spec, kv8) in [(e4b(), false), (b31(), true)] {
            let (one, bare) = laid(spec, 12_288, 2, 3, kv8);
            let keep = LaneKeep { slots: 3, shelves: 2, rows: 8192 };
            let l = LaneLayout::build(&one, 2, keep, bare.base, u64::MAX).unwrap();
            assert_eq!((l.shelves.len(), l.kept.len(), l.bytes.kept), (2, 8, bare.bytes.kept));
            assert_eq!(l.bytes.total(), LaneLayout::plan(&one, 2, keep).unwrap().bytes.total());
            let of = rows(&one);
            let two: u64 = of.caches.iter().map(|c| c.bytes() / of.chunks * 2).sum();
            assert_eq!((of.chunks, l.bytes.park), (3, 2 * (two + one.rings.bytes())));
            let mut spans: Vec<Span> = l.kept.iter().chain(l.shelves.iter().flatten()).copied().collect();
            spans.extend([l.inputs, l.plain.picks, l.plain.step.fin, l.plain.step.logits, l.plain.step.capped]);
            for s in &l.seats {
                spans.push(s.rings);
                spans.extend(rows(&s.own).caches);
            }
            assert!(apart(spans));
            let whole = |base: u64, bytes: u64| g2cf_exec::arena::Arena::hbm(base, bytes).unwrap().backing();
            let within = [whole(one.base, one.end - one.base), whole(l.base, l.bytes.total())];
            for shelf in &l.shelves {
                let (there, lane) = (shelf_pairs(&one, shelf, within).unwrap(), stage_pairs(&one, &l.seats[0], within).unwrap());
                assert_eq!((there.chunks.len(), there.save.len(), there.load.len()), (2, 0, 0));
                for (a, b) in there.chunks.iter().zip(&lane.chunks) {
                    assert!(a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.0 == b.0 && a.1.bytes() == b.1.bytes()));
                }
                assert_eq!(there.chunks.iter().flatten().map(|p| p.1.bytes()).sum::<u64>(), two);
            }
        }
    }

    /// [`Prepare`] that keeps each program's name.
    struct Names {
        /// Whether there is room for spare programs.
        room: bool,
    }

    impl Prepare for Names {
        type P = String;

        fn make(&mut self, what: &str, f: &mut Emitter<'_>) -> Result<String> {
            f(&mut Prog::default(), Bind::Host(&[]))?;
            Ok(what.into())
        }

        fn spare(&mut self, what: &str, f: &mut Emitter<'_>) -> Result<Option<String>> {
            if self.room { self.make(what, f).map(Some) } else { Ok(None) }
        }

        fn release(&mut self, _: Vec<String>) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_step_runs_each_writing_lane_over_its_own_chunks_alone() {
        let (_, l) = laid(e4b(), 16_384, 3, 0, false);
        let globals: Vec<usize> = (0..l.plain.step.d.n_layers).filter(|&x| l.plain.step.d.is_global(x)).collect();
        let programs = programs(&Kernels::dry(), &l, None, None, &mut Names { room: false }).unwrap();
        let seq = programs.plain.step(&[Some(4095), None, Some(8192)]).unwrap();
        let mut want = Vec::new();
        for i in 0..=globals.len() {
            want.push(format!("step 0 of 3 lanes, 1 rows each, part {i}"));
            if let Some(g) = globals.get(i) {
                want.extend([format!("step, lane 0 layer {g}, 1 rows over 1 chunks"), format!("step, lane 2 layer {g}, 1 rows over 4 chunks")]);
            }
        }
        assert_eq!(seq.into_iter().cloned().collect::<Vec<_>>(), want);
        assert!(programs.plain.step(&[Some(16_384), None, None]).is_err());
        assert_eq!(programs.all().count(), globals.len() + 1 + globals.len() * 3 * 3);
    }

    #[test]
    fn a_lane_that_writes_alone_runs_its_own_step() {
        let (_, l) = laid(e4b(), 16_384, 3, 0, true);
        let k = Kernels::dry();
        let mut programs = programs(&k, &l, None, None, &mut Names { room: true }).unwrap();
        assert!(programs.alone(&[None, Some(5), None]).is_none(), "no such step was made");
        programs.add_alone(&k, &l, [4, 1], None, &mut Names { room: true }, &mut LeftOut::default()).unwrap();
        for (pos, nch) in [(0, 1), (4095, 1), (4096, 4), (16_383, 4)] {
            let (lane, at, step) = programs.alone(&[None, Some(pos), None]).unwrap();
            assert_eq!((lane, at), (1, pos));
            assert!(step.iter().all(|name| name.starts_with("1-row step") && name.ends_with(&format!("over {nch} chunks"))));
        }
        assert!(programs.alone(&[Some(1), Some(5), None]).is_none() && programs.alone(&[None; 3]).is_none());
        // without room for them every lane takes the step of all
        let (mut left, mut full) = (LeftOut::default(), super::programs(&k, &l, None, None, &mut Names { room: false }).unwrap());
        full.add_alone(&k, &l, [1], None, &mut Names { room: false }, &mut left).unwrap();
        assert!(full.alone(&[Some(1), None, None]).is_none() && !left.is_empty());
    }

    /// A lane's drafter reads the lane's caches and the states of all lanes, and its steps leave theirs
    /// in rows of its own.
    #[test]
    fn each_lane_drafts_on_its_own_caches_and_states() {
        for spec in [e2b(), b31()] {
            let d = G4Dims { kv8: true, ..dims(&spec).unwrap() };
            let draft = Some(Draft { d: super::super::draft::tests::assist(&d).decoder_dims(&d), k: 4 });
            let one = Layout::plan(&d, 8192, &Extra { draft, ..Extra::default() }).unwrap();
            let l = LaneLayout::build(&one, 3, LaneKeep { slots: 1, ..LaneKeep::default() }, one.end.next_multiple_of(4096), u64::MAX).unwrap();
            let row = u64::from(one.hp) * 2;
            assert!(one.rows == 5 && l.plain.step.draft.is_none());
            let states = l.seats[0].own.draft.as_ref().unwrap().states;
            assert_eq!((states.bytes(), l.plain.step.fin.address()), (18 * row, states.address() + 15 * row));
            for (lane, s) in l.seats.iter().enumerate() {
                let dr = s.own.draft.as_ref().unwrap();
                assert_eq!((dr.states.address(), dr.state_rows), (states.address(), 18));
                assert_eq!((s.own.fin.address(), s.own.fin.bytes()), (states.address() + lane as u64 * 5 * row, 5 * row));
                for (x, kv) in dr.dec.seen.iter().enumerate() {
                    let of = if dr.dec.d.is_global(x) { d.src_g } else { d.src_s }.unwrap();
                    assert_eq!(kv.k.address(), s.own.kv[of].unwrap().k.address());
                }
            }
            let mut programs = programs(&Kernels::dry(), &l, Some(&[vec![4, 2], vec![]]), None, &mut Names { room: true }).unwrap();
            assert!(programs.lane(0).unwrap().room(8192, 0, Maker::Own, 4).is_none(), "no such step was made");
            programs.add_alone(&Kernels::dry(), &l, [2, 1], None, &mut Names { room: true }, &mut LeftOut::default()).unwrap();
            let steps = programs.lane(2).unwrap();
            let room = |pos, k| steps.room(8192, pos, Maker::Own, k);
            assert_eq!([room(0, 4), room(0, 3), room(0, 1), room(4095, 4), room(8187, 4), room(8188, 4), room(8190, 4)], [Some(4), Some(2), None, Some(4), Some(4), Some(2), None]);
        }
    }

    /// The step that verifies the drafts of all lanes reads each lane's own token lines, gives every lane
    /// rows of its own in every buffer, and leaves its states where the lane's own steps leave theirs.
    #[test]
    fn a_drafted_step_of_all_lanes_has_rows_for_each() {
        for spec in [e4b(), b31()] {
            let d = G4Dims { kv8: true, ..dims(&spec).unwrap() };
            let draft = Some(Draft { d: super::super::draft::tests::assist(&d).decoder_dims(&d), k: 4 });
            let one = Layout::plan(&d, 8192, &Extra { draft, ..Extra::default() }).unwrap();
            let l = LaneLayout::build(&one, 3, LaneKeep::default(), one.end.next_multiple_of(4096), u64::MAX).unwrap();
            let r = l.drafted.as_ref().unwrap();
            assert_eq!((r.each, r.step.rows, r.acts.len()), (5, 15, 3));
            let all = r.step.draft.as_ref().unwrap();
            let [to, back] = l.drafts.unwrap();
            let mut spans = vec![l.inputs, r.step.logits, r.step.capped, r.picks, l.plain.step.capped, l.plain.step.fin];
            for (lane, (s, acts)) in l.seats.iter().zip(&r.acts).enumerate() {
                let dr = s.own.draft.as_ref().unwrap();
                for row in 0..5 {
                    assert_eq!(all.token(lane as u32 * 5 + row).unwrap(), dr.token(row).unwrap());
                }
                assert_eq!(s.own.fin, r.step.fin.subspan(lane as u64 * s.own.fin.bytes(), s.own.fin.bytes()).unwrap());
                let line = l.cursors.subspan(lane as u64 * LINE, LINE).unwrap();
                assert!(acts.iter().chain(&dr.acts).chain(&s.own.step).all(|a| a.flow.cursor == line));
                // where the host writes and reads them
                assert_eq!([line.address() - to.address(), dr.sel.address() - to.address()], [lane as u64, 3 + lane as u64].map(|x| x * LINE));
                assert_eq!(dr.tok.address() - to.address(), (6 + 5 * lane as u64) * LINE);
                assert_eq!(dr.tok.address() - back.address(), 5 * lane as u64 * LINE);
                // a lane's own steps leave their choices right behind its tokens, in the line whose token the
                // next lane's steps have written first: one short read of the host holds both
                assert_eq!((dr.out.address(), dr.out.bytes()), (dr.tok.address() + dr.tok.bytes(), LINE));
                assert_eq!(dr.picks(5).unwrap().address() + 5 * 4 - dr.token(0).unwrap().address(), 660);
                spans.extend([dr.tok, dr.sel, s.rings]);
                spans.extend((lane == 2).then_some(dr.out));
                for (g, a) in acts.iter().enumerate() {
                    spans.extend([a.q, a.core, a.ring.qb, a.ring.scores, a.ring.probs, a.ring.part, a.ring.stats]);
                    spans.extend(d.is_global(g).then_some(a.gqb));
                }
                // the drafter's rows, the lane's own caches and position
                assert!(r.drafting[lane].iter().all(|a| a.flow.cursor == line));
                for (g, a) in r.drafting[lane].iter().enumerate() {
                    spans.extend([a.q, a.core, a.ring.qb, a.ring.scores, a.ring.probs, a.ring.part, a.ring.stats]);
                    spans.extend(dr.dec.d.is_global(g).then_some(a.gqb));
                }
                for i in 0..all.k {
                    assert_eq!(all.token_of(i, lane as u32, 3).unwrap(), dr.token(i).unwrap());
                    spans.extend(all.input_of(i, lane as u32, 3).unwrap());
                }
            }
            spans.push(all.y);
            assert_eq!((all.sel.address(), all.states, all.state_rows), (l.seats[0].own.draft.as_ref().unwrap().sel.address(), l.seats[0].own.draft.as_ref().unwrap().states, 18));
            assert_eq!(r.picks.address() + r.picks.bytes(), back.address() + back.bytes());
            assert!(apart(spans));
        }
    }

    #[test]
    fn a_drafted_step_is_made_whole_or_not_at_all() {
        let d = G4Dims { kv8: true, ..dims(&e4b()).unwrap() };
        let draft = Some(Draft { d: super::super::draft::tests::assist(&d).decoder_dims(&d), k: 4 });
        let one = Layout::plan(&d, 16_384, &Extra { draft, ..Extra::default() }).unwrap();
        let l = LaneLayout::build(&one, 2, LaneKeep::default(), one.end.next_multiple_of(4096), u64::MAX).unwrap();
        let k = Kernels::dry();
        let mut programs = programs(&k, &l, Some(&[vec![4], vec![]]), None, &mut Names { room: true }).unwrap();
        let mut left = LeftOut::default();
        programs.add_drafted(&k, &l, None, &mut Names { room: false }, &mut left).unwrap();
        assert!(programs.drafted.is_none() && programs.drafts.is_none() && !left.is_empty());
        programs.add_drafted(&k, &l, None, &mut Names { room: true }, &mut LeftOut::default()).unwrap();
        let step = programs.drafted.as_ref().unwrap();
        // (the rows of lane 1 are in its second chunk)
        let seq = step.step(&[None, Some(4096)]).unwrap();
        let of: Vec<_> = seq.iter().filter(|name| name.contains(", lane")).collect();
        assert!(!of.is_empty() && of.iter().all(|name| name.starts_with("step, lane 1 ") && name.ends_with("5 rows over 2 chunks")), "{of:?}");
        assert!(step.reaches(16_383) && !step.reaches(16_384));
        // the drafter: four passes of all lanes, each with the attention of the lanes that draft
        let drafts = programs.drafts.as_ref().unwrap();
        let global = l.seats[0].own.draft.as_ref().unwrap().dec.d.is_global(3);
        assert!(global && drafts.body.len() == 4);
        let of = |i| [format!("draft {i} of 2 lanes, 1 rows each, part 0"), "draft, lane 1 layer 3, 1 rows over 2 chunks".into(), format!("draft {i} of 2 lanes, 1 rows each, part 1")];
        assert_eq!(drafts.step(&[None, Some(4096)]).unwrap().into_iter().cloned().collect::<Vec<_>>(), (0..4).flat_map(of).collect::<Vec<_>>());
        // the load announces a width once a lane has steps for it
        assert!(programs.drafts(&[4]).is_empty());
        programs.add_alone(&k, &l, [1], None, &mut Names { room: true }, &mut LeftOut::default()).unwrap();
        assert_eq!(programs.drafts(&[4]), [4]);
    }

    #[test]
    fn a_steps_words_are_a_line_of_position_each_and_the_tokens() {
        let out = step_words(&[5, 6], &[7, 8], 2 * 128 + 8);
        let word = |at: usize| u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
        assert_eq!([word(0), word(4), word(8), word(136)], [7, 8, 5, 6]);
        assert_eq!(out.iter().filter(|&&b| b != 0).count(), 4);
    }

    /// The lanes' programs bind and pass the dataflow check.
    #[test]
    fn every_program_of_the_lanes_binds_and_passes_the_dataflow_check() {
        let files = kernel_files();
        // (side by side: the programs of 64 lanes alone take a minute)
        let cases = [
            (e2b(), 2, false, true, Some(SMALL)),
            (e4b(), 4, true, true, Some(SMALL)),
            (e4b(), 3, false, false, None),
            (b12(), 4, true, true, Some(UNIFIED)),
            (b12(), 16, false, false, None),
            (b12(), 16, true, true, None),
            (e4b(), 33, false, true, None),
            (e4b(), 64, true, true, None),
            (e2b(), 64, false, false, None),
            (b12(), 64, true, true, None),
            (b31(), 64, false, false, None),
            (b31(), 2, true, true, Some(TOWERED)),
        ];
        let files = files.as_ref();
        std::thread::scope(|s| {
            for (spec, lanes, fp8, kv8, soft) in cases {
                s.spawn(move || {
                    let d = G4Dims { fp8, kv8, ..dims(&spec).unwrap() };
                    // (with FP8 matrices the size's own drafter beside them)
                    let draft = fp8.then(|| Draft { d: G4Dims { fp8: lanes != 4, ..super::super::draft::tests::assist(&d).decoder_dims(&d) }, k: 4 });
                    let extra = Extra { draft, soft, ..Extra::default() };
                    let ops = |lanes| host_check(&d, 8192, &extra, lanes, files, vec![], usize::MAX).unwrap_or_else(|e| panic!("{} layers, {lanes:?} (fp8 {fp8}, FP8 K/V {kv8}): {e}", d.n_layers));
                    let (one, many) = (ops(None), ops(Some((lanes, LaneKeep { slots: 1, ..LaneKeep::default() }))));
                    eprintln!("{} layers: {one} operations, {many} with {lanes} lanes", d.n_layers);
                    assert!(many > one);
                });
            }
        });
    }

    #[test]
    fn steered_gemma4_lanes_itemise_buffers_and_bind_disjoint_dose_cells() {
        use crate::engine::direct_steer::{SteerPlan, DOSE_CELL_BYTES};
        use crate::steer::{Direction, Layer, RuleSpec, SteerPatch, Steering};
        use std::sync::Arc;
        for (spec, lanes, fp8, with_draft) in [(e2b(), 2u32, false, false), (e2b(), 3, true, true), (b12(), 2, true, true)] {
            let d = G4Dims { fp8, kv8: true, ..dims(&spec).unwrap() };
            let hid = d.hid as usize;
            let mut dir = vec![0.0f32; hid];
            dir[0] = 1.0;
            let (weights, w_unit, quant_cos) = crate::steer::quantise(&dir);
            let layer = (d.n_layers / 2) as u64;
            let patch = SteerPatch {
                name: "g4-lane-test".into(),
                title: "test".into(),
                what: "test".into(),
                base_label: "b".into(),
                target_label: "t".into(),
                model: "g4".into(),
                hidden: d.hid,
                x_base: 127,
                layers: vec![Layer {
                    layer,
                    dir: Direction { direction: dir, weights, w_unit, quant_cos, threshold: 0.5, mean_base: 0.0, std_base: 1.0, mean_target: 1.0 },
                }],
                trigger: 0,
                prompt: vec![],
                rule: RuleSpec { alpha: 1.0, release: 0.2, ramp: 0.0, hold: None },
                alpha_min: -4.0,
                alpha_max: 4.0,
            };
            let steering = Arc::new(Steering::new(patch));
            let digest = crate::engine::direct_steer::patch_digest(&steering);
            let draft = with_draft.then(|| Draft { d: super::super::draft::tests::assist(&d).decoder_dims(&d), k: 4 });
            let padded = d.hid.next_multiple_of(128);
            let steer = SteerPlan {
                steering,
                layer: layer as usize,
                hidden: d.hid,
                padded_hidden: padded,
                lanes,
                max_rows: TILE,
                digest,
            };
            let plain_one = Layout::plan(&d, 8192, &Extra { draft: draft.clone(), ..Extra::default() }).unwrap();
            let plain_l = LaneLayout::build(&plain_one, lanes, LaneKeep::default(), plain_one.end.next_multiple_of(4096), u64::MAX).unwrap();
            assert_eq!(plain_l.bytes.steer_scratch, 0);
            assert!(plain_l.steer.is_none());

            let one = Layout::plan(&d, 8192, &Extra { draft, steer: Some(steer), ..Extra::default() }).unwrap();
            assert_eq!(one.steer.expect("staging must carry steer layout").spans.lanes, 1);
            let l = LaneLayout::build(&one, lanes, LaneKeep::default(), one.end.next_multiple_of(4096), u64::MAX).unwrap();
            let ls = l.steer.expect("steered lanes must allocate G4LaneSteer");
            assert!(l.bytes.steer_scratch > 0);
            assert_eq!(ls.lanes, lanes);
            assert_eq!(ls.drafted_doses.is_some(), with_draft);
            let sl = layer as usize;
            let pst = l.plain.step.steer.expect("plain round must carry steer layout");
            assert_eq!(pst.spans.lanes, lanes);
            assert_eq!(l.plain.step.step[sl + 1].x[0], pst.step_out);
            let mut spans = vec![ls.plain_doses, pst.step_out, pst.step_unread];
            if let Some(dr) = &l.drafted {
                let dst = dr.step.steer.expect("drafted round must carry steer layout");
                assert_eq!(dst.spans.lanes, lanes * dr.each);
                assert_eq!(dr.step.step[sl + 1].x[0], dst.step_out);
                spans.extend([ls.drafted_doses.unwrap(), dst.step_out, dst.step_unread]);
            }
            assert!(apart(spans), "lane steer buffers must be disjoint");
            for (i, s) in l.seats.iter().enumerate() {
                let sst = s.own.steer.expect("each seat must carry steer layout");
                assert_eq!(sst.spans.lanes, 1);
                assert_eq!(sst.spans.doses.address(), ls.plain_doses.address() + i as u64 * DOSE_CELL_BYTES);
            }
        }
    }

    #[test]
    fn tail_layer_back_gt_zero_refuses_only_that_lane_before_device_work() {
        // Shared-KV tail layer 17 >= prompt_layers 15: back == 0 (vrow == len - 1) is accepted;
        // back == 1 (vrow == len - 2) is rejected before any device work.
        assert!(Resident::check_auto_verdict_row_for(17, 15, 64, 63).is_ok());
        let err = Resident::check_auto_verdict_row_for(17, 15, 64, 62).unwrap_err();
        assert!(err.contains("shared-KV tail layer 17"), "unexpected error: {err}");
        // Pre-tail layer 10 < prompt_layers 15 allows back > 0.
        assert!(Resident::check_auto_verdict_row_for(10, 15, 64, 62).is_ok());
    }
}
