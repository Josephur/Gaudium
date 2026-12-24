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
use super::engine::Admitted;
use super::image::Placed;
use super::kernels::{Bind, Kernels, Sight};
use super::plan::{LaneLayout, Layout, Seat, CHUNK, STEP_ROWS, TILE};
use super::draft::step_programs;
use super::program::{chunks_of, coarse, Emit, Prog};
use super::reuse::{self, rows, INTERVAL};
use super::runtime::{set, Prepare, Resident, Result};
use super::worker::{check_prompt, open_resident, METHODS};
use crate::engine::direct_batch_pick::{HostRows, Lane};
use crate::engine::direct_batch_worker::{BatchLaneAdmit, BatchLaneServer, BatchLaneStepResult, LaneServer, Reply};
use crate::engine::direct_files::Files;
use crate::engine::direct_host::{self, Copies, HostSide};
use crate::engine::direct_lanes::{LaneEngine, LaneLoop, LaneStage, StagePairs, Stride};
use crate::engine::direct_owner::{self, Owner};
use crate::engine::direct_spare::{ByWidth, LeftOut};
use crate::engine::lane_reuse::{Kept, Shelves};
use crate::engine::qwen3::prefix_cache::PrefixStats;
use crate::engine::EngineConfig;
use g2cf_exec::arena::Span;
use std::path::Path;
use std::time::Duration;

/// The programs of the lanes' steps.
pub(super) struct LanePrograms<P> {
    /// What runs for all lanes, in order: one more than the global layers, which run between them.
    body: Vec<P>,
    /// By global layer, then by lane, the attention over the lane's own cache, by chunk count.
    seats: Vec<Vec<ByWidth<P>>>,
    /// By lane, then by chunk count, the step of that lane alone. Spare: without one the lane takes
    /// the step of all lanes.
    alone: Vec<ByWidth<Vec<P>>>,
}

impl<P> LanePrograms<P> {
    pub(super) fn all(self) -> impl Iterator<Item = P> {
        let alone = self.alone.into_iter().flat_map(ByWidth::into_values).flatten();
        self.body.into_iter().chain(self.seats.into_iter().flatten().flat_map(ByWidth::into_values)).chain(alone)
    }

    /// Makes the steps of a lane alone over each of `widths` chunks while there is room.
    pub(super) fn add_alone<M: Prepare<P = P>>(&mut self, e: &Emit<'_>, l: &LaneLayout, widths: impl IntoIterator<Item = u32>, m: &mut M, left: &mut LeftOut) -> Result<()> {
        for nch in widths {
            for (lane, (seat, have)) in l.seats.iter().zip(&mut self.alone).enumerate() {
                let own = Emit { k: e.k, l: e.l, m: &seat.dec, sight: Sight::Causal };
                match step_programs(&own, nch, STEP_ROWS, m, true)? {
                    Some(v) => have.insert(nch, v),
                    None => left.add(format!("steps of lane {lane} alone over chunks"), nch.to_string()),
                }
            }
        }
        Ok(())
    }

    /// The step of the one lane that writes, by lane and position; `None` when others write too or
    /// no such step was made.
    // TODO(rusty-bends-overhaul): the step returned is that of the only writing lane, over chunks that
    // hold its position.
    fn alone(&self, at: &[Option<u32>]) -> Option<(usize, u32, &[P])> {
        let mut writes = at.iter().enumerate().filter_map(|(lane, pos)| Some((lane, (*pos)?)));
        let ((lane, pos), None) = (writes.next()?, writes.next()) else { return None };
        Some((lane, pos, self.alone.get(lane)?.serving(chunks_of(pos))?.1))
    }

    /// A step's programs. `at`: each lane's position, `None` for one that does not write.
    // TODO(rusty-bends-overhaul): a writing lane runs every global layer once, over chunks that hold
    // its position, after the body that makes its query and before the one that reads its output.
    fn step(&self, at: &[Option<u32>]) -> Result<Vec<&P>> {
        let mut seq = Vec::with_capacity(self.body.len() + self.seats.len() * at.len());
        for (i, body) in self.body.iter().enumerate() {
            seq.push(body);
            for (seat, pos) in self.seats.get(i).into_iter().flatten().zip(at) {
                if let Some(pos) = pos {
                    seq.push(seat.serving(chunks_of(*pos)).ok_or("a lane past the widest programs")?.1);
                }
            }
        }
        Ok(seq)
    }
}

/// The passes of one lane.
fn seated<'a>(k: &'a Kernels<'a>, l: &'a LaneLayout, seat: &'a Seat) -> Emit<'a> {
    Emit { k, l: &l.step, m: &seat.dec, sight: Sight::Causal }
}

/// The projections of `layer` for every lane's row, and each lane's front end over its own caches.
fn queries(k: &Kernels<'_>, l: &LaneLayout, p: &mut Prog, b: Bind<'_, '_>, layer: usize) -> Result<()> {
    Emit::new(k, &l.step).queries(p, b, layer, &l.step.step[layer], l.step.rows)?;
    l.seats.iter().try_for_each(|s| seated(k, l, s).front(p, b, layer, &s.acts[layer], STEP_ROWS))
}

/// The rest of `layer` behind its attention, for every lane's row.
fn rest(k: &Kernels<'_>, l: &LaneLayout, p: &mut Prog, b: Bind<'_, '_>, layer: usize) -> Result<()> {
    let acts = &l.step.step;
    let next = acts.get(layer + 1).map_or(l.step.fin, |x| x.h);
    Emit::new(k, &l.step).post(p, b, layer, &acts[layer], next, l.step.rows)
}

/// Body program `i` of a step: from global layer `i - 1` on (the tokens before the first) to the
/// queries of global layer `i` (to the choices behind the last).
// TODO(rusty-bends-overhaul): the bodies and the global layers between them run every layer once, in
// order.
fn body(k: &Kernels<'_>, l: &LaneLayout, globals: &[usize], i: usize, p: &mut Prog, b: Bind<'_, '_>) -> Result<()> {
    let all = Emit::new(k, &l.step);
    let first = match i.checked_sub(1).map(|g| globals[g]) {
        Some(g) => {
            rest(k, l, p, b, g)?;
            g + 1
        }
        None => {
            all.embed(p, b, 0, &l.step.step[0], l.step.rows)?;
            0
        }
    };
    let next = globals.get(i).copied();
    for layer in first..next.unwrap_or(l.step.d.n_layers) {
        queries(k, l, p, b, layer)?;
        l.seats.iter().try_for_each(|s| seated(k, l, s).ring(p, b, layer, &s.acts[layer], STEP_ROWS))?;
        rest(k, l, p, b, layer)?;
    }
    match next {
        Some(g) => queries(k, l, p, b, g),
        None => all.readout(p, b, l.step.rows, l.picks),
    }
}

/// Makes the programs of the lanes' steps.
pub(super) fn programs<M: Prepare>(k: &Kernels<'_>, l: &LaneLayout, m: &mut M) -> Result<LanePrograms<M::P>> {
    let d = &l.step.d;
    let globals: Vec<usize> = (0..d.n_layers).filter(|&x| d.is_global(x)).collect();
    let lanes = l.seats.len();
    let made = set(m, false, globals.len() + 1, |i| format!("step of {lanes} lanes, part {i}"), |i, p, b| body(k, l, &globals, i, p, b))?;
    let mut seats = Vec::with_capacity(globals.len());
    for &g in &globals {
        let mut of = Vec::with_capacity(lanes);
        for (lane, s) in l.seats.iter().enumerate() {
            let mut widths = ByWidth::default();
            for nch in coarse(l.step.chunks()) {
                let one = m.make(&format!("lane {lane} layer {g} over {nch} chunks"), &mut |p, b| {
                    let (e, a) = (seated(k, l, s), &s.acts[g]);
                    e.chunks(p, b, g, a, STEP_ROWS, 0, nch)?;
                    e.merge(p, b, g, a, STEP_ROWS, nch)
                })?;
                widths.insert(nch, one);
            }
            of.push(widths);
        }
        seats.push(of);
    }
    Ok(LanePrograms { body: made.ok_or("a step without its programs")?, seats, alone: l.seats.iter().map(|_| ByWidth::default()).collect() })
}

/// What moves between the staging `one` and a lane: the rings whole, the global caches by chunks.
/// `within`: the allocations of the two.
// TODO(rusty-bends-overhaul): the pairs hold every cache of the layout once, and chunk `c` holds the
// rows `c * CHUNK..(c + 1) * CHUNK` of each global one.
fn stage_pairs(one: &Layout, seat: &Seat, within: [Span; 2]) -> Result<StagePairs> {
    let state = vec![vec![(one.rings, seat.rings)]];
    let of = rows(one);
    let own = rows(&seat.dec);
    let chunk = |c: u64| -> Result<Vec<(Span, Span)>> {
        of.caches.iter().zip(&own.caches).map(|(a, b)| {
            let each = a.bytes() / of.chunks;
            Ok((a.subspan(c * each, each)?, b.subspan(c * each, each)?))
        }).collect()
    };
    Ok(StagePairs { save: state.clone(), load: state, chunks: (0..of.chunks).map(chunk).collect::<Result<_>>()?, spared: vec![], within: Some(within) })
}

/// The same for a shelf, whose rings are a kept position's: chunks of the caches alone.
fn shelf_pairs(one: &Layout, shelf: &[Span], within: [Span; 2]) -> Result<StagePairs> {
    let of = rows(one);
    let each = |c: &Span| c.bytes() / of.chunks;
    let chunks = shelf.first().zip(of.caches.first()).map_or(0, |(s, c)| s.bytes() / each(c));
    let chunk = |c: u64| -> Result<Vec<(Span, Span)>> { of.caches.iter().zip(shelf).map(|(a, b)| Ok((a.subspan(c * each(a), each(a))?, b.subspan(c * each(a), each(a))?))).collect() };
    Ok(StagePairs { chunks: (0..chunks).map(chunk).collect::<Result<_>>()?, within: Some(within), ..StagePairs::default() })
}

/// The lanes of an open load.
struct Engine {
    resident: Resident,
    owner: Owner,
    stage: Option<LaneStage>,
    kept: Kept,
    eos: Vec<u32>,
    /// The lane whose step was the last one, where it ran alone: its choice and its row are then in
    /// the one-lane buffers.
    alone: Option<usize>,
}

impl Engine {
    fn own(&self) -> Result<&LaneLayout> {
        Ok(&self.resident.lanes.as_ref().ok_or("a load without lanes")?.1)
    }

    fn upload(&mut self, to: Span, bytes: &[u8]) -> Result<()> {
        let (hbm, l) = self.resident.lanes.as_ref().ok_or("a load without lanes")?;
        Ok(self.resident.session.upload_range(*hbm, to.address() - l.base, bytes)?)
    }

    fn download(&mut self, from: Span, bytes: u64) -> Result<Vec<u8>> {
        let (hbm, l) = self.resident.lanes.as_ref().ok_or("a load without lanes")?;
        Ok(self.resident.session.download_range(*hbm, from.address() - l.base, bytes)?)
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
        let Some((lane, pos, _)) = r.progs.as_ref().and_then(|p| p.lanes.as_ref()).ok_or(missing)?.alone(writes) else { return Ok(None) };
        r.put_words(r.layout.step[0].flow.cursor, &[pos])?;
        r.put_words(r.layout.tile[0].flow.ids, &[ids[lane]])?;
        self.owner.lease.before_program()?;
        let step = r.progs.as_ref().and_then(|p| p.lanes.as_ref()?.alone(writes)).ok_or(missing)?.2;
        crate::engine::direct_trace::run_marked(&mut r.session, &step.iter().collect::<Vec<_>>(), true, "Gemma 4 step of a lane alone")?;
        Ok(Some(lane))
    }

    /// Host memory behind the lanes' kept prompts (`--cache-ram`), and their files (`--prompt-store`).
    fn saved(&mut self, cfg: &EngineConfig, fp8: bool) -> Result<(Option<Vec<HostSide>>, Option<Files>)> {
        let slots = self.kept.slots as usize;
        let hosts = if slots == 0 { None } else {
            let own = self.own()?;
            let lanes = (0..own.seats.len()).map(|lane| reuse::lane_rows(own, lane, slots)).collect::<Result<Vec<_>>>()?;
            let (lease, r) = (&self.owner.lease, &mut self.resident);
            let hbm = r.lanes.as_ref().ok_or("a load without lanes")?.0;
            HostSide::open_lanes(&mut r.session, &lanes, INTERVAL, vec![hbm], &|| lease.before_program().map_err(|e| e.to_string()))?
        };
        let contents = || {
            let own = reuse::lane_rows(self.own()?, 0, slots)?;
            let (Some(rows), Some(rings)) = (own.rows.into_iter().next(), own.slots.first().and_then(|s| s.first())) else { return Err("a lane keeps no position".into()) };
            Ok(reuse::contents(rows, *rings))
        };
        let files = Files::open(cfg.prompt_store.as_ref(), hosts.as_deref(), contents, INTERVAL, |store, of| Ok(vec![reuse::store_of(store, of, cfg, fp8)?]))?;
        Ok((hosts, files))
    }

    /// The copies between the staging and the lanes.
    fn prepare_stage(resident: &mut Resident) -> Result<LaneStage> {
        let Resident { session, hbm, layout, lanes, .. } = resident;
        let (own, l) = lanes.as_ref().ok_or("a load without lanes")?;
        let within = [hbm.span(), own.span()];
        let kept: Vec<Vec<(Span, Span)>> = l.kept.iter().map(|&k| vec![(layout.rings, k)]).collect();
        let before = session.free_command_pages();
        let stage = LaneStage::prepare(session, l.seats.len(), l.shelves.len(), CHUNK as usize, |place| match l.seats.get(place) {
            Some(seat) => stage_pairs(layout, seat, within),
            None => shelf_pairs(layout, &l.shelves[place - l.seats.len()], within),
        }, &kept)?;
        eprintln!("[g4-direct] {} lanes of {} positions: {} command pages of copies, {} free", l.seats.len(), layout.ctx, before - session.free_command_pages(), session.free_command_pages());
        Ok(stage)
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
    fn lane_starts(&mut self, _lane: usize, request: &mut Lane<u32>) -> Result<()> {
        let prompt: Vec<i32> = request.prompt.iter().map(|&t| t as i32).collect();
        let ctx = self.max_ctx();
        check_prompt(&prompt, ctx, self.vocab()[1])?;
        (request.params.coupled, request.params.draft_trunc) = (true, true);
        request.params.max_new = request.params.max_new.min((ctx - prompt.len()) as u64);
        Ok(())
    }

    fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, _keep: Option<usize>) -> Result<usize> {
        self.staged(|s, r| s.stage(&mut r.session, lane, base, 0))?;
        let end = self.resident.prompt_tiles(prompt, &Placed::default(), base, stride == Stride::Free, &self.owner.lease)?;
        self.staged(|s, _| s.read(lane, end, 0))?;
        Ok(end)
    }

    /// Lands the prompt in the lane's own caches, and its readout in the lane's row of the step's.
    fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
        self.staged(|s, r| s.done(&mut r.session, lane, rows, 0))?;
        let (token, row) = (self.resident.token()?, self.resident.logits(0)?);
        self.alone = None;
        let l = self.own()?;
        let (pick, capped) = (l.picks.subspan(lane as u64 * 4, 4)?, l.step.capped.subspan((lane * row.len()) as u64, row.len() as u64)?);
        self.upload(pick, &token.to_le_bytes())?;
        self.upload(capped, &row)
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
        self.staged(|s, r| s.resume(&mut r.session, lane, from, rows, slot))?;
        self.owner.cached(lane, rows);
        Ok(())
    }

    fn keep(&mut self, slot: usize) -> Result<()> {
        self.staged(|s, r| s.keep(&mut r.session, slot))
    }

    fn shelves(&self) -> Shelves {
        let (Ok(l), Some(stage)) = (self.own(), &self.stage) else { return Shelves::default() };
        let Some(first) = l.shelves.first() else { return Shelves::default() };
        let (of, bytes) = (rows(&self.resident.layout), first.iter().map(|s| s.bytes()).sum::<u64>());
        let chunk: u64 = of.caches.iter().map(|c| c.bytes() / of.chunks).sum();
        let held = bytes / chunk * of.chunk_rows;
        Shelves { count: stage.places() - l.seats.len(), rows: held, row_bytes: bytes / held }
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
        self.staged(|s, r| s.stopped(&mut r.session, lane))
    }

    /// A lane without output writes its row at `parked[lane]`, behind the rows it keeps, where the
    /// next prompt tile or step of it writes again.
    fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], _need_logits: bool) -> Result<()> {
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
        self.upload(inputs, &step_words(&at, tok_ids, inputs.bytes() as usize))?;
        self.owner.lease.before_program()?;
        let r = &mut self.resident;
        let programs = r.progs.as_ref().and_then(|p| p.lanes.as_ref()).ok_or("Gemma 4 Direct programs were released")?;
        crate::engine::direct_trace::run_marked(&mut r.session, &programs.step(&writes)?, true, "Gemma 4 lanes step")
    }

    fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        if let Some(lane) = self.alone {
            let mut of = vec![0; self.lanes()];
            of[lane] = self.resident.token()?;
            return Ok(of);
        }
        let (picks, n) = (self.own()?.picks, self.lanes() as u64);
        let raw = self.download(picks, n * 4)?;
        Ok(raw.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect())
    }

    fn logit_rows(&mut self) -> Result<Vec<u8>> {
        if let Some(lane) = self.alone {
            let row = self.resident.logits(0)?;
            let mut of = vec![0; self.lanes() * row.len()];
            of[lane * row.len()..][..row.len()].copy_from_slice(&row);
            return Ok(of);
        }
        let (capped, bytes) = (self.own()?.step.capped, self.lanes() as u64 * self.resident.layout.d.vocab * 2);
        self.download(capped, bytes)
    }

    fn lane_admitted(&mut self, lane: usize, prompt_len: usize) {
        self.owner.admit(lane, prompt_len);
    }

    fn lane_advanced(&mut self, lane: usize, pos: usize, elapsed: Duration) {
        self.owner.advanced(lane, pos, elapsed);
    }

    fn lane_retired(&mut self, lane: usize) {
        self.owner.retire(lane);
    }

    fn lanes_stepped(&mut self) {
        self.owner.completed();
    }

    fn lanes_cleared(&mut self) {
        self.owner.clear();
    }
}

/// The host's words of a step, `bytes` long: each lane's position in a line of its own, then the tokens.
fn step_words(at: &[u32], ids: &[u32], bytes: usize) -> Vec<u8> {
    let mut out = vec![0; bytes];
    let line = (bytes - ids.len() * 4) / at.len().max(1);
    for (lane, pos) in at.iter().enumerate() {
        out[lane * line..][..4].copy_from_slice(&pos.to_le_bytes());
    }
    for (i, id) in ids.iter().enumerate() {
        out[at.len() * line + i * 4..][..4].copy_from_slice(&id.to_le_bytes());
    }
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

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], host: HostRows<'_>) -> Reply<BatchLaneStepResult> {
        self.lanes.step(&mut self.engine, admits, cancels, host).map_err(|e| e.to_string())
    }
}

impl BatchLaneServer for Server {
    fn open_with_parent(cfg: &EngineConfig, h6: &Path, _lanes: u32, parent: Option<u32>) -> Reply<Self> {
        let (adm, owner, mut resident) = open_resident(cfg, h6, parent)?;
        let Admitted { spec, eos, kept, .. } = adm;
        let stage = match Engine::prepare_stage(&mut resident) {
            Ok(s) => s,
            Err(e) => {
                let why = direct_owner::load_failed(format!("Gemma 4 Direct lanes: {e}"), resident.close());
                owner.live.set_phase("idle", "Gemma 4 Direct load failed");
                return Err(why);
            }
        };
        let kept = Kept::of(INTERVAL, kept.slots, resident.layout.rings.bytes());
        let eos = eos.iter().filter_map(|&x| u32::try_from(x).ok()).collect();
        let mut engine = Engine { resident, owner, stage: Some(stage), kept, eos, alone: None };
        let (hosts, files) = match engine.saved(cfg, spec.fp8_weights) {
            Ok(both) => both,
            Err(e) => {
                let Engine { mut resident, owner, stage, .. } = engine;
                stage.into_iter().for_each(|s| s.release(&mut resident.session));
                let why = direct_owner::load_failed(format!("Gemma 4 Direct lanes: {e}"), resident.close());
                owner.live.set_phase("idle", "Gemma 4 Direct load failed");
                return Err(why);
            }
        };
        engine.owner.live.set_phase("idle", "ready");
        let lanes = LaneLoop::new(&engine).with_host(hosts).with_files(files);
        Ok(Self { engine, lanes })
    }

    fn close(self) -> Reply<()> {
        let Engine { mut resident, owner, stage, .. } = self.engine;
        if let Some(s) = stage {
            s.release(&mut resident.session);
        }
        let closed = resident.close().map_err(|e| format!("close Gemma 4 Direct: {e}"));
        owner.live.set_phase("idle", "closed");
        closed
    }
}

#[cfg(test)]
mod tests {
    use super::super::kernels::KERNELS;
    use super::super::plan::{dims, Extra};
    use super::super::runtime::{host_check, Emitter};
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
            assert_eq!((l.seats.len(), l.kept.len(), l.step.rows), (3, 6, 3));
            assert_eq!((l.bytes.kv_global, l.bytes.kv_ring), (3 * one.bytes.kv_global, 3 * one.bytes.kv_ring));
            assert!(l.bytes.total().is_multiple_of(4096) && l.base >= one.end);
            let mut spans = l.kept.clone();
            spans.extend([l.inputs, l.picks, l.step.fin, l.step.logits, l.step.capped]);
            for s in &l.seats {
                spans.push(s.rings);
                spans.extend(rows(&s.dec).caches);
            }
            // what the lanes' attention writes, layer by layer
            for g in 0..d.n_layers {
                for a in l.seats.iter().map(|s| &s.acts[g]) {
                    spans.extend([a.q, a.core, a.ring.qb, a.ring.scores, a.ring.probs, a.ring.part, a.ring.stats]);
                    spans.extend((!d.is_shared(g)).then_some([a.k, a.v]).into_iter().flatten().filter(|s| s.bytes() < l.step.step[g].k.bytes()));
                    spans.extend(d.is_global(g).then_some(a.gqb));
                }
                spans.extend([l.step.step[g].h, l.step.step[g].h2, l.step.step[g].x[1]]);
            }
            let end = l.base + l.bytes.total();
            assert!(spans.iter().all(|s| s.address() >= l.base && s.address() + s.bytes() <= end));
            assert!(apart(spans));
            // a layer without keys of its own reads those of its lane
            for s in &l.seats {
                for g in 0..d.n_layers {
                    assert_eq!(s.dec.seen[g].k.address(), s.dec.kv[d.kv_source(g)].unwrap().k.address());
                }
            }
        }
    }

    #[test]
    fn lanes_without_room_or_beside_other_inputs_are_refused() {
        let d = dims(&b12()).unwrap();
        let one = Layout::plan(&d, 4096, &Extra::default()).unwrap();
        let kept = LaneKeep { slots: 1, ..LaneKeep::default() };
        let bytes = LaneLayout::plan(&one, 2, kept).unwrap().bytes.total();
        let at = one.end.next_multiple_of(4096);
        assert!(LaneLayout::build(&one, 2, kept, at, bytes).is_ok());
        assert!(LaneLayout::build(&one, 2, kept, at, bytes - 4096).is_err());
        assert!(LaneLayout::plan(&one, 0, kept).is_err() && LaneLayout::plan(&one, 33, kept).is_err());
        let soft = Some(super::super::plan::Soft { budget: 280, values: None, hid: 1152, samples: None });
        let images = Layout::plan(&d, 4096, &Extra { soft, ..Extra::default() }).unwrap();
        assert!(LaneLayout::plan(&images, 2, kept).unwrap_err().contains("images"));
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
                for (spans, dec) in [(moved(|x| x.0), &one.dec), (moved(|x| x.1), &s.dec)] {
                    let all: u64 = dec.kv.iter().flatten().map(|kv| kv.k.bytes() + kv.v.bytes()).sum();
                    assert_eq!(spans.iter().map(|s| s.bytes()).sum::<u64>(), all);
                    assert!(apart(spans));
                }
                assert!(p.pages().unwrap() > 0);
            }
        }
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
            spans.extend([l.inputs, l.picks, l.step.fin, l.step.logits, l.step.capped]);
            for s in &l.seats {
                spans.push(s.rings);
                spans.extend(rows(&s.dec).caches);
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
        let globals: Vec<usize> = (0..l.step.d.n_layers).filter(|&x| l.step.d.is_global(x)).collect();
        let programs = programs(&Kernels::dry(), &l, &mut Names { room: false }).unwrap();
        let seq = programs.step(&[Some(4095), None, Some(8192)]).unwrap();
        let mut want = Vec::new();
        for i in 0..=globals.len() {
            want.push(format!("step of 3 lanes, part {i}"));
            if let Some(g) = globals.get(i) {
                want.extend([format!("lane 0 layer {g} over 1 chunks"), format!("lane 2 layer {g} over 4 chunks")]);
            }
        }
        assert_eq!(seq.into_iter().cloned().collect::<Vec<_>>(), want);
        assert!(programs.step(&[Some(16_384), None, None]).is_err());
        assert_eq!(programs.all().count(), globals.len() + 1 + globals.len() * 3 * 3);
    }

    #[test]
    fn a_lane_that_writes_alone_runs_its_own_step() {
        let (one, l) = laid(e4b(), 16_384, 3, 0, true);
        let k = Kernels::dry();
        let mut programs = programs(&k, &l, &mut Names { room: true }).unwrap();
        assert!(programs.alone(&[None, Some(5), None]).is_none(), "no such step was made");
        programs.add_alone(&Emit::new(&k, &one), &l, [4, 1], &mut Names { room: true }, &mut LeftOut::default()).unwrap();
        for (pos, nch) in [(0, 1), (4095, 1), (4096, 4), (16_383, 4)] {
            let (lane, at, step) = programs.alone(&[None, Some(pos), None]).unwrap();
            assert_eq!((lane, at), (1, pos));
            assert!(step.iter().all(|name| name.starts_with("1-row step") && name.ends_with(&format!("over {nch} chunks"))));
        }
        assert!(programs.alone(&[Some(1), Some(5), None]).is_none() && programs.alone(&[None; 3]).is_none());
        // without room for them every lane takes the step of all
        let (mut left, mut full) = (LeftOut::default(), super::programs(&k, &l, &mut Names { room: false }).unwrap());
        full.add_alone(&Emit::new(&k, &one), &l, [1], &mut Names { room: false }, &mut left).unwrap();
        assert!(full.alone(&[Some(1), None, None]).is_none() && !left.is_empty());
    }

    #[test]
    fn a_steps_words_are_a_line_of_position_each_and_the_tokens() {
        let out = step_words(&[5, 6], &[7, 8], 2 * 128 + 8);
        let word = |at: usize| u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
        assert_eq!([word(0), word(128), word(256), word(260)], [5, 6, 7, 8]);
        assert_eq!(out.iter().filter(|&&b| b != 0).count(), 4);
    }

    /// The lanes' programs bind and pass the dataflow check, with the kernel files of
    /// `GAUDIUM_KERNELS` (skipped when they are not there).
    #[test]
    fn every_program_of_the_lanes_binds_and_passes_the_dataflow_check() {
        let Some(dir) = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from) else {
            eprintln!("skipped: GAUDIUM_KERNELS names no kernel directory");
            return;
        };
        let files: Vec<Vec<u8>> = KERNELS.iter().map(|k| std::fs::read(dir.join(k.file)).unwrap_or_default()).collect();
        if files.iter().any(Vec::is_empty) {
            eprintln!("skipped: {} lacks a kernel of the table", dir.display());
            return;
        }
        for (spec, lanes, fp8, kv8) in [(e2b(), 2, false, true), (e4b(), 4, true, true), (e4b(), 3, false, false), (b12(), 4, true, true), (b12(), 16, false, false), (b31(), 2, true, true)] {
            let d = G4Dims { fp8, kv8, ..dims(&spec).unwrap() };
            let ops = |lanes| host_check(&d, 8192, &Extra::default(), lanes, &files, vec![], 0).unwrap_or_else(|e| panic!("{} layers, {lanes:?} (fp8 {fp8}, FP8 K/V {kv8}): {e}", d.n_layers));
            let (one, many) = (ops(None), ops(Some((lanes, LaneKeep { slots: 1, ..LaneKeep::default() }))));
            eprintln!("{} layers: {one} operations, {many} with {lanes} lanes", d.n_layers);
            assert!(many > one);
        }
    }
}
