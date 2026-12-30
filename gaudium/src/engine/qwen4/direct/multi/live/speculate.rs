//! Drafting on the served load: the drafter's programs and what each lane's drafter has still to read.

use super::super::super::draft::{
    store::{self, Checkpoint, Options},
    DraftPlan, Layout, Seat,
};
use super::super::drafter::{self, Carve, Handles, Images, Mode, ProgramSet};
use super::*;
use crate::engine::{direct_load::WeightFiles, ModelSpec};
use std::ops::Range;

pub(super) struct Plans {
    checkpoint: Checkpoint,
    networks: Vec<DraftPlan>,
    images: Images,
    slab: u64,
    tmp: u64,
    taps: u64,
}
/// Only the last 64 rows of a final block cross the one-row target readout.
pub(super) struct DraftTail {
    taps: Vec<(Span, Vec<u8>)>,
    cursor: Span,
}

// TODO(rusty-bends-overhaul): the last slice of a part holds whole rows of exactly
// the same size as the drafter's residuals.
fn draft_suffix(src: Span, dst: Span, rows: u64) -> Result<Span> {
    if rows < SLICE || !rows.is_multiple_of(SLICE) || dst.bytes().checked_mul(rows / SLICE) != Some(src.bytes()) {
        return Err("wrong width of draft slice".into());
    }
    Ok(src.subspan(src.bytes() - dst.bytes(), dst.bytes())?)
}

impl DraftTail {
    // TODO(rusty-bends-overhaul): the draft step ends exactly at the prompt boundary,
    // and its last token is the chosen anchor even when the target picked it greedily.
    pub(super) fn restore(self, s: &mut Session<'_, '_>, lane: &Lane, r: &mut Reply) -> Result<Lane> {
        let mut last = lane.clone();
        let offset = r.tokens.len().checked_sub(SLICE as usize).ok_or("no draft slice")?;
        last.pos = lane.pos.checked_add(offset).ok_or("draft cursor overflow")?;
        s.lease.verify()?;
        s.soil();
        for (dst, bytes) in self.taps {
            s.buf.put(s.s, dst, &bytes)?;
        }
        s.buf.put(s.s, self.cursor, &placed::cursor(last.pos, 0)?)?;
        r.tokens.drain(..offset);
        r.repicked = true;
        Ok(last)
    }
}

struct Width {
    rows: usize,
    /// The whole drafter (`None` on the staging of several lanes, which reads prompts only, and on a
    /// lane without a step of its own of these rows).
    all: Option<ProgramSet>,
    /// Its reading of committed rows alone (`None` on a lane, whose prompts the staging reads).
    context: Option<ProgramSet>,
    io: BTreeMap<String, Span>,
}
pub(super) struct Device {
    mem: Carve,
    /// The drafter's context rings and block state, which a request reset clears.
    clear: Span,
    /// The allocations of the drafter's own (what lies in the target's is not among them).
    areas: Vec<ResidentBuffer>,
    widths: Vec<Width>,
    /// The context programs of a prompt tile wider than the drafter's own widths, one per
    /// [`SLICE`] of its rows.
    wide: Vec<(usize, Vec<ProgramSet>)>,
    /// (`None`: the lanes of a load start from a state of zeros they keep)
    reset: Option<reset::Reset>,
    handles: Handles,
}

/// The whole drafter of every lane behind a step they share. A program reads the weights once for all
/// lanes it drafts for; more lanes than one holds ([`drafter::prepare_held`]) take several, which use the
/// same activations in turn.
pub(super) struct Joint {
    /// Rows of each lane in the step.
    rows: usize,
    /// Each program and its lanes.
    programs: Vec<(Range<usize>, ProgramSet)>,
    /// The buffers of each lane.
    lanes: Vec<BTreeMap<String, Span>>,
}

/// The rows of a lane that its drafter has still to read: from position `first` on, `rows` of them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Waits {
    first: usize,
    rows: usize,
}

impl Waits {
    /// The lane kept the row at position `at`: where that waits, among the lane's places.
    // TODO(rusty-bends-overhaul): the rows that wait are of positions that follow each other, and no more
    // than one pass of the drafter reads.
    fn keep(&mut self, at: usize) -> Result<usize> {
        if self.rows == 0 {
            self.first = at;
        }
        if self.full() || self.first + self.rows != at {
            return Err(format!("row {at} for a drafter that waits for row {} of {self:?}", self.first + self.rows).into());
        }
        self.rows += 1;
        Ok(self.rows - 1)
    }

    fn full(&self) -> bool {
        self.rows == drafter::KEPT as usize
    }
}

/// What brings the rows of the steps without drafts to the drafters. Such a step leaves only the taps of
/// its rows behind, and a lane's drafter reads them [`drafter::KEPT`] at a time, or before it drafts again:
/// its rings then hold the same rows as if it had drafted all the time.
pub(super) struct Fed {
    /// The slots of the step that the lanes share.
    words: usize,
    waits: Vec<Waits>,
    places: ResidentBuffer,
    /// Behind the step of one row that the lanes share, and behind that of each lane alone.
    shared: ProgramSet,
    own: Vec<ProgramSet>,
    /// What reads the rows of each lane, from the position in `cursor` on.
    reads: Vec<ProgramSet>,
    cursor: Span,
}

/// The words that name the places of the rows of `lanes` lanes, and behind them each lane's places.
// TODO(rusty-bends-overhaul): the words and the places of the lanes are disjoint.
fn places(all: Span, lanes: u64) -> Result<(Span, Vec<Span>)> {
    let words = (4 * lanes).next_multiple_of(CACHE_LINE);
    let of = (0..lanes).map(|lane| Ok(all.subspan(words + lane * drafter::KEPT_BYTES, drafter::KEPT_BYTES)?));
    Ok((all.subspan(0, 4 * lanes)?, of.collect::<Result<_>>()?))
}

/// Bytes of [`places`].
pub(super) fn places_bytes(lanes: u64) -> u64 {
    (4 * lanes).next_multiple_of(CACHE_LINE) + lanes * drafter::KEPT_BYTES
}

impl Fed {
    /// The lanes `rows` (each with its position) kept the row of the last step, which was one they shared or
    /// that of one alone.
    // TODO(rusty-bends-overhaul): a row goes to a place of its own lane, and none that waits is written over.
    pub(super) fn keep(&mut self, s: &mut Session<'_, '_>, by: &Device, rows: &[(usize, usize)], shared: bool) -> Result<()> {
        let mut at = vec![-1; if shared { self.words } else { 1 }];
        for &(lane, pos) in rows {
            let place = self.waits.get_mut(lane).ok_or("no such lane")?.keep(pos)?;
            let (word, before) = if shared { (lane, lane * 5 * drafter::KEPT as usize) } else { (0, 0) };
            at[word] = i32::try_from(before + place)?;
        }
        s.lease.before_program()?;
        s.s.upload_range(self.places, 0, &ids(&at))?;
        match rows {
            [] => return Ok(()),
            _ if shared => by.run(s, &self.shared)?,
            &[(lane, _)] => by.run(s, self.own.get(lane).ok_or("a lane without a step of its own")?)?,
            _ => return Err("several lanes in the step of one".into()),
        }
        for &(lane, _) in rows {
            if self.waits[lane].full() {
                self.read(s, by, lane)?;
            }
        }
        Ok(())
    }

    /// The drafter of lane `lane` reads what waits for it. (The pass has more rows than may wait: those behind
    /// are of positions the lane has not reached, and it writes them again before a drafter looks at them.)
    pub(super) fn read(&mut self, s: &mut Session<'_, '_>, by: &Device, lane: usize) -> Result<()> {
        let Waits { first, rows } = std::mem::take(self.waits.get_mut(lane).ok_or("no such lane")?);
        if rows == 0 {
            return Ok(());
        }
        s.lease.before_program()?;
        s.buf.put(s.s, self.cursor, &control(first)?)?;
        by.run(s, &self.reads[lane])
    }

    /// Lane `lane` starts another request: nothing waits for its drafter.
    pub(super) fn begins(&mut self, lane: usize) {
        self.waits[lane] = Waits::default();
    }

    /// Whether a lane that writes alone has its rows kept.
    pub(super) fn alone(&self) -> bool {
        !self.own.is_empty()
    }
}

/// The fewest programs that hold `lanes` lanes between them, at most `most` lanes each, and those of each.
/// `make` makes the one of some lanes (`None`: one program does not hold them), and `undo` takes back those
/// made in vain.
// TODO(rusty-bends-overhaul): every lane is in one program, `make` made each of them, and only the programs
// of one whole pass over the lanes are returned.
pub(super) fn shares<C, T>(
    cx: &mut C,
    lanes: u64,
    most: u64,
    mut make: impl FnMut(&mut C, Range<u64>) -> Result<Option<T>>,
    undo: impl Fn(&mut C, Vec<(Range<u64>, T)>) -> Result<()>,
) -> Result<Vec<(Range<u64>, T)>> {
    let mut before = None;
    for programs in lanes.div_ceil(most.max(1)).max(1)..=lanes {
        let each = lanes.div_ceil(programs);
        if before.replace(each) == Some(each) {
            continue;
        }
        let mut made = Vec::new();
        let stopped = (0..lanes).step_by(each as usize).find_map(|first| {
            let of = first..lanes.min(first + each);
            match make(cx, of.clone()) {
                Ok(Some(program)) => {
                    made.push((of, program));
                    None
                }
                Ok(None) => Some(Ok(())),
                Err(e) => Some(Err(e)),
            }
        });
        match stopped {
            None => return Ok(made),
            Some(Ok(())) => undo(cx, made)?,
            Some(Err(e)) => return super::super::cleanup::finish(Err(e), "release draft programs", undo(cx, made)),
        }
    }
    Err("no program holds a lane's drafter".into())
}

/// The lanes `of` as one program drafts for them behind `step`, which has `t` rows of every lane.
/// `lanes`: the own buffers of each and its memory.
// TODO(rusty-bends-overhaul): two lanes of a program have different seats, and a lane reads its own rows.
pub(super) fn seats<'a>(step: &'a RowsBindings<'a>, t: u64, lanes: &'a [(RowsBindings<'a>, Carve)], of: Range<u64>) -> Vec<drafter::Drafting<'a>> {
    let seat = |lane| Seat { lane: lane - of.start, of: of.end - of.start };
    of.clone().map(|lane| {
        let (own, mem) = &lanes[lane as usize];
        (own, Some(drafter::Slice { bindings: step, row: lane * t }), Carve { seat: seat(lane), ..*mem })
    }).collect()
}

/// Rows of a lane's step its drafter has not run behind yet.
pub(super) struct Behind {
    rows: usize,
    /// The last token the lane kept, and how many more it takes.
    anchor: i32,
    left: usize,
}

/// What a drafter proposes behind a lane's last token.
#[derive(Default)]
pub(super) struct Drafts {
    /// That token, then the drafts (empty: the drafter has not run).
    pub tokens: Vec<i32>,
    /// The rows worth verifying when the lane is alone.
    pub best: usize,
    /// The tokens expected of steps of other rows.
    pub expected: super::confidence::Expected,
}

/// Which programs a width of the drafter gets.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Need {
    Both,
    /// The staging of several lanes.
    Context,
}
/// Rows of one drafter context program of a wider prompt tile.
const SLICE: u64 = 64;
/// Validates a Qwen4 Direct DFlash2 drafter checkpoint against `spec` and `lmax` (geometry and
/// every required Safetensors header without reading payloads) before opening any card or starting
/// first-load FP8 calibration.
// TODO(rusty-bends-overhaul): every admitted Qwen4 Direct DFlash2 load opens a valid drafter
// checkpoint matching the target's exact geometry and required BF16 tensor headers before
// calibration or device acquisition.
pub(in crate::engine::qwen4::direct) fn admit_drafter(
    dir: &Path,
    spec: &ModelSpec,
    lmax: u64,
) -> Result<Checkpoint> {
    let ckpt = Checkpoint::open(dir, spec, Options { lmax, ..Options::direct() })?;
    let reference = drafter::config(spec, dir, lmax)?;
    let dc = ckpt.config();
    if dc.taps != reference.taps
        || dc.ring != reference.ring
        || dc.nvd != reference.nvd
        || ckpt.lmax() != lmax
        || dc.block != 8
        || dc.lookup.rows != 0
        || dc.ring != 2432
        || dc.nvd != 98304
    {
        return Err("unexpected draft geometry".into());
    }
    let sample = ckpt.plan(spec, 8)?;
    ckpt.check_weights(&sample)?;
    Ok(ckpt)
}

/// Writes a sparse `model.safetensors` into `dir` containing valid BF16 headers for every tensor
/// required by Qwen4 Direct's DFlash2 weight slab (derived from the production `DraftPlan` and
/// `DFlash2Cfg` schema), optionally omitting `skip` or corrupting `zero_bytes` to
/// `data_offsets: [0, 0]`.
#[cfg(test)]
pub(crate) fn draft_headers_with(dir: &Path, skip: Option<&str>, zero_bytes: Option<&str>) {
    let spec = crate::engine::qwen4::tests::spec_35b();
    let dc = drafter::config(&spec, dir, 4096).unwrap();
    let plan = super::super::super::draft::DraftPlan::build(
        &spec,
        &dc,
        super::super::super::draft::Geometry { rows: 8, lmax: 4096 },
    )
    .unwrap();
    let names: Vec<&str> = plan.weights().map(|(n, ..)| n).collect();
    let tensors = dc.required_tensors(names).unwrap();
    crate::engine::shared::drafts::dflash2::write_sparse_bf16_headers(
        dir, &tensors, skip, zero_bytes,
    );
}

/// Writes a sparse `model.safetensors` into `dir` containing valid BF16 headers for every tensor
/// required by Qwen4 Direct's DFlash2 weight slab, optionally omitting `skip`.
#[cfg(test)]
pub(crate) fn draft_headers(dir: &Path, skip: Option<&str>) {
    draft_headers_with(dir, skip, None);
}

impl Plans {
    pub(super) fn create(
        dir: &Path,
        pins: &Path,
        spec: &ModelSpec,
        targets: &[RowsPlan],
    ) -> Result<Self> {
        let lmax = targets.first().ok_or("missing target plan")?.max_ctx;
        let ckpt = admit_drafter(dir, spec, lmax)?;
        let mut networks = Vec::new();
        let mut images = Images::default();
        for target in targets.iter().filter(|v| v.rows > 1 && !v.prompt_only) {
            if target.max_ctx != lmax {
                return Err("draft and verifier contexts differ".into());
            }
            let p = ckpt.plan(spec, target.rows)?;
            images.audit(&p, target, None, Mode::Full, pins)?;
            images.audit(&p, target, None, Mode::Context, pins)?;
            networks.push(p);
        }
        images.keeper(pins)?;
        // A wider prompt tile is read in slices by the 64-row network.
        for wide in targets.iter().filter(|v| v.prompt_only) {
            let own = targets.iter().find(|v| v.rows == SLICE).ok_or("a wide prompt tile without the 64-row width")?;
            let p = networks.iter().find(|p| p.geometry.rows == SLICE).ok_or("missing 64-row drafter")?;
            for row in (0..wide.rows).step_by(SLICE as usize) {
                images.audit(p, own, Some((wide, row)), Mode::Context, pins)?;
            }
        }
        let slab = networks.first().ok_or("no draft widths")?.storage.bytes();
        if networks.iter().any(|p| p.storage != networks[0].storage) {
            return Err("incompatible DFlash2 matrix storage".into());
        }
        let tmp = networks
            .iter()
            .map(|p| p.scratch_bytes(Layout::Whole))
            .max()
            .ok_or("no drafter")?;
        let taps = networks
            .iter()
            .map(|p| 5 * 4096 * p.geometry.rows)
            .max()
            .unwrap();
        Ok(Self {
            checkpoint: ckpt,
            networks,
            images,
            slab,
            tmp,
            taps,
        })
    }
    /// The drafter's files, for the load ([`Checkpoint::take_files`]).
    pub(super) fn take_files(&mut self) -> Result<SafetensorsStore> {
        Ok(self.checkpoint.take_files()?)
    }
    /// Bytes of [`Device::kept`].
    pub(super) fn kept_bytes(&self) -> u64 {
        let s = &self.networks[0].storage;
        s.caches + s.state + self.tmp + self.taps
    }
    pub(super) fn memory(&self) -> [u64; 3] {
        let weights = self.networks[0].storage.weights;
        [weights, self.slab - weights, self.tmp + self.taps]
    }
    /// The bytes of the activations and of the taps when `lanes` lanes draft together behind steps of
    /// `shared` rows each, and one alone behind any.
    fn wide(&self, lanes: u64, shared: &[u64]) -> [u64; 2] {
        let joint = self.networks.iter().filter(|p| shared.contains(&p.geometry.rows));
        joint.fold([self.tmp, self.taps], |[tmp, taps], p| {
            [tmp.max(lanes * p.scratch_bytes(Layout::Whole)), taps.max(lanes * 5 * 4096 * p.geometry.rows)]
        })
    }
    /// [`Self::memory`] of a load of several lanes.
    pub(super) fn memory_of_lanes(&self, lanes: u64, shared: &[u64]) -> [u64; 3] {
        let [weights, own, _] = self.memory();
        [weights, own, self.wide(lanes, shared).iter().sum()]
    }
    /// Bytes of a lane's own part, its context rings and block state.
    pub(super) fn own_bytes(&self) -> u64 {
        self.networks[0].storage.own()
    }

    /// Representative drafter plan for host-memory accounting of its shared weights.
    pub(super) fn base_plan(&self) -> &DraftPlan {
        &self.networks[0]
    }

    /// The drafter of a load of several lanes: the staging's device, whose context programs join
    /// with the prompt widths, one of each lane, whose own steps join later ([`Self::add_own`]), and
    /// that behind each of the steps the lanes share, of `slots` slots. `owns`: the places of their own parts in the
    /// model buffer, the staging's first; `bind`: a target width's bindings of a lane. The programs run
    /// one at a time and share the weights, the activations and the taps. `waiting`: with the places of
    /// [`Self::add_fed`].
    // TODO(rusty-bends-overhaul): no device writes another's own part, and what they share is
    // written by a program before that program reads it.
    pub(super) fn prepare_lanes<'p>(
        &self,
        s: &mut Session<'_, '_>,
        owns: &[Span],
        targets: &'p [RowsPlan],
        bind: impl Fn(usize, &'p RowsPlan) -> Result<RowsBindings<'p>>,
        shared: &[Pair<'_>],
        (slots, rows): (u64, &[u64]),
        waiting: bool,
    ) -> Result<(Device, Vec<Device>, Vec<Joint>)> {
        if owns.len() < 2 || owns.len() as u64 > slots + 1 || owns.iter().any(|o| o.bytes() != self.own_bytes()) {
            return Err("draft lanes without their own places".into());
        }
        let weights = s.s.alloc_hbm(self.networks[0].storage.weights)?;
        let [whole, taps] = self.wide(owns.len() as u64 - 1, rows);
        let (whole, taps) = (s.s.alloc_hbm(whole)?, s.s.alloc_hbm(taps)?);
        let waiting = if waiting { Some(s.s.alloc_hbm(places_bytes(slots))?) } else { None };
        for b in [whole, taps].into_iter().chain(waiting) {
            s.lease.before_program()?;
            let zeros = vec![0; b.bytes().min(8 << 20) as usize];
            for at in (0..b.bytes()).step_by(8 << 20) {
                s.s.upload_range(b, at, &zeros[..(b.bytes() - at).min(8 << 20) as usize])?;
            }
        }
        let areas: Vec<_> = [weights, whole, taps].into_iter().chain(waiting).collect();
        let device = |own: Span| Device {
            mem: Carve { weights: weights.span(), own, whole: whole.span(), taps: taps.span(), seat: Seat::ALONE },
            clear: own,
            areas: areas.clone(),
            widths: Vec::new(),
            wide: Vec::new(),
            reset: None,
            handles: Handles::new(),
        };
        let (staging, mut handles) = (device(owns[0]), Handles::new());
        let mut lanes = Vec::new();
        for (lane, &own) in owns[1..].iter().enumerate() {
            let mut dev = device(own);
            for p in self.networks.iter().filter(|p| !prompt_only(p.geometry.rows)) {
                let t = p.geometry.rows;
                let own = bind(lane, targets.iter().find(|v| v.rows == t).ok_or("width drift")?)?;
                let io = drafter::buffers(p, &own, None, dev.mem)?;
                dev.widths.push(Width { rows: t as usize, all: None, context: None, io });
            }
            lanes.push(dev);
        }
        let mems: Vec<Carve> = lanes.iter().map(|dev| dev.mem).collect();
        let mut joint = Vec::new();
        for step in shared {
            let more = self.joint(s, &mut handles, &mems, targets, &bind, step, &joint)?;
            joint.extend(more);
        }
        Ok((Device { handles, ..staging }, lanes, joint))
    }

    /// The whole drafter of every lane behind the step `step` they share (`None`: one of a row a lane has
    /// none). `mems`: the memory of each lane; `bind`: as for [`Self::prepare_lanes`]; `before`: the drafters behind
    /// other steps of the same lanes, whose programs show how many lanes one holds.
    // TODO(rusty-bends-overhaul): a step whose drafter finds no room leaves no program behind.
    fn joint<'p>(&self, s: &mut Session<'_, '_>, handles: &mut Handles, mems: &[Carve], targets: &'p [RowsPlan], bind: &impl Fn(usize, &'p RowsPlan) -> Result<RowsBindings<'p>>, step: &Pair<'_>, before: &[Joint]) -> Result<Option<Joint>> {
        // (a slot of the step without a lane has no drafter)
        let (lanes, t) = (mems.len() as u64, step.plan.attention_rows());
        let Some(p) = self.networks.iter().find(|p| p.geometry.rows == t) else { return Ok(None) };
        let target = targets.iter().find(|v| v.rows == t).ok_or("width drift")?;
        let own = mems.iter().enumerate().map(|(lane, &mem)| Ok((bind(lane, target)?, mem))).collect::<Result<Vec<_>>>()?;
        let seats = |of| seats(&step.bindings, t, &own, of);
        let most = before.iter().flat_map(|j| &j.programs).map(|(of, _)| of.len() as u64).max().unwrap_or(lanes);
        let free = s.s.free_command_pages();
        let why = |e| format!("drafts of {lanes} lanes behind their T{t} step ({free} pages available): {e}");
        let made = shares(
            &mut (&mut *s, handles),
            lanes,
            most,
            |(s, handles), of| drafter::prepare_held(s.s, &self.images, handles, p, &seats(of), Mode::Full),
            |(s, _), made| super::super::cleanup::release_all(made, |(_, program): (_, ProgramSet)| s.s.release(program.dag)),
        );
        let made = made.map_err(why)?;
        if let [(first, _), _, ..] = &made[..] {
            eprintln!("[gaudium] Qwen4 Direct drafts of {lanes} lanes behind their step of {t} rows: {} programs of up to {} lanes", made.len(), first.end);
        }
        let (mut programs, mut io) = (Vec::new(), Vec::new());
        for (of, program) in made {
            for (own, rows, mem) in seats(of.clone()) {
                io.push(drafter::buffers(p, own, rows, mem)?);
            }
            programs.push((of.start as usize..of.end as usize, program));
        }
        Ok(Some(Joint { rows: t as usize, programs, lanes: io }))
    }

    /// The drafter behind a step the lanes share that loads after the others. `staging`: the device that
    /// holds the lanes' kernels; `owns`: the drafter's part of each lane.
    pub(super) fn add_shared<'p>(&self, s: &mut Session<'_, '_>, staging: &mut Device, owns: &[Span], targets: &'p [RowsPlan], bind: impl Fn(usize, &'p RowsPlan) -> Result<RowsBindings<'p>>, step: &Pair<'_>, before: &[Joint]) -> Result<Option<Joint>> {
        let mems: Vec<Carve> = owns.iter().map(|&own| Carve { own, ..staging.mem }).collect();
        self.joint(s, &mut staging.handles, &mems, targets, &bind, step, before)
    }

    /// What brings the rows of the lanes' steps of one row to their drafters: `step` is the one they share,
    /// `alone` those of each (none: no lane has one). `staging`, `owns`: as for [`Self::add_shared`]. All of it
    /// or nothing is loaded.
    // TODO(rusty-bends-overhaul): a drafter reads the places of its own lane, and writes its own rings.
    pub(super) fn add_fed(&self, s: &mut Session<'_, '_>, staging: &mut Device, owns: &[Span], step: &Pair<'_>, alone: &[&Pair<'_>]) -> Result<Fed> {
        let (slots, waiting) = (step.plan.rows, *staging.areas.get(3).ok_or("lanes without places for their rows")?);
        let p = self.networks.iter().find(|p| p.geometry.rows == drafter::KEPT).ok_or("missing 64-row drafter")?;
        let (words, lanes) = places(waiting.span(), slots)?;
        let all = waiting.span().subspan(lanes[0].address() - waiting.span().address(), slots * drafter::KEPT_BYTES)?;
        let free = s.s.free_command_pages();
        let pairs = std::mem::take(&mut s.pairs);
        let mut made = Vec::new();
        let done = (|| -> Result<Span> {
            let tile = &pairs.iter().find(|v| v.plan.rows == drafter::KEPT).ok_or("width drift")?.bindings;
            made.push(drafter::prepare_keeper(s.s, &self.images, &mut staging.handles, &step.bindings, words, all)?);
            for (pair, &place) in alone.iter().zip(&lanes) {
                made.push(drafter::prepare_keeper(s.s, &self.images, &mut staging.handles, &pair.bindings, words.subspan(0, 4)?, place)?);
            }
            for (&own, &taps) in owns.iter().zip(&lanes) {
                let mem = Carve { own, taps, ..staging.mem };
                made.push(drafter::prepare(s.s, &self.images, &mut staging.handles, p, &[(tile, None, mem)], Mode::Kept)?);
            }
            Ok(tile.tensor("cursor", false)?)
        })();
        s.pairs = pairs;
        match done {
            Ok(cursor) => {
                let reads = made.split_off(1 + alone.len());
                let own = made.split_off(1);
                let shared = made.pop().ok_or("no program behind the shared step")?;
                Ok(Fed { words: slots as usize, waits: vec![Waits::default(); owns.len()], places: waiting, shared, own, reads, cursor })
            }
            Err(e) => super::super::cleanup::finish(Err(format!("rows for the drafters ({free} pages available): {e}").into()), "release what feeds the drafters", super::super::cleanup::release_all(made, |p| s.s.release(p.dag))),
        }
    }

    /// Adds the whole drafter behind each lane's own step of one width, for all lanes or none (a step
    /// of one row has no drafter). `staging`: the device that holds the lanes' kernels.
    pub(super) fn add_own<'d, 'p: 'd>(&self, s: &mut Session<'_, '_>, staging: &mut Device, lanes: impl Iterator<Item = (&'d mut Device, &'d Pair<'p>)>) -> Result<()> {
        let mut made = Vec::new();
        for (dev, pair) in lanes {
            let Some(p) = self.networks.iter().find(|p| p.geometry.rows == pair.plan.rows) else { continue };
            // TODO(rusty-bends-overhaul): a corrected token goes where this program reads it.
            let same = drafter::buffers(p, &pair.bindings, None, dev.mem).and_then(|io| Ok(io == dev.width(p.geometry.rows as usize)?.io));
            let program = match same {
                Ok(true) => drafter::prepare(s.s, &self.images, &mut staging.handles, p, &[(&pair.bindings, None, dev.mem)], Mode::Full),
                Ok(false) => Err("its step has the tokens in another place".into()),
                Err(e) => Err(e),
            };
            match program {
                Ok(program) => made.push((p.geometry.rows as usize, dev, program)),
                Err(e) => {
                    let e = format!("draft T{}: {e}", p.geometry.rows);
                    let cleanup = super::super::cleanup::release_all(made, |(.., program)| s.s.release(program.dag));
                    return super::super::cleanup::finish(Err(e.into()), "release draft programs", cleanup);
                }
            }
        }
        for (rows, dev, program) in made {
            dev.widths.iter_mut().find(|w| w.rows == rows).ok_or("width drift")?.all = Some(program);
        }
        Ok(())
    }

    pub(super) fn prepare(&self, s: &mut Session<'_, '_>) -> Result<Device> {
        let areas = [
            s.s.alloc_hbm(self.slab)?,
            s.s.alloc_hbm(self.tmp)?,
            s.s.alloc_hbm(self.taps)?,
        ];
        let weights = self.networks[0].storage.weights;
        let clear = self.networks[0].cleared(areas[0].span())?;
        let mem = Carve {
            weights: areas[0].span().subspan(0, weights)?,
            own: clear,
            whole: areas[1].span(),
            taps: areas[2].span(),
            seat: Seat::ALONE,
        };
        let mut handles = Handles::new();
        let mut widths = vec![];
        // Only the target widths already loaded: the prompt widths join through `add_width`.
        let loaded: Vec<u64> = s.pairs.iter().map(|v| v.plan.rows).collect();
        for p in self.networks.iter().filter(|p| loaded.contains(&p.geometry.rows)) {
            let pairs = std::mem::take(&mut s.pairs);
            let made = self.width(s, &pairs, &mut handles, mem, p, Need::Both);
            s.pairs = pairs;
            widths.push(made?);
        }
        let reset = reset::Reset::new(s, [clear, mem.whole, mem.taps], areas)
            .map_err(|e| format!("DFlash2 reset: {e}"))?;
        let dev = Device {
            areas: areas.to_vec(),
            mem,
            clear,
            widths,
            wide: Vec::new(),
            reset: Some(reset),
            handles,
        };
        dev.verify(s)?;
        Ok(dev)
    }

    /// The programs of the drafter at one loaded target width, one of `pairs`; on failure none
    /// stays prepared.
    fn width(&self, s: &mut Session<'_, '_>, pairs: &[Pair<'_>], handles: &mut Handles, mem: Carve, p: &DraftPlan, need: Need) -> Result<Width> {
        let v = &pairs
            .iter()
            .find(|v| v.plan.rows == p.geometry.rows)
            .ok_or("width drift")?
            .bindings;
        let free = s.s.free_command_pages();
        let all = match need {
            Need::Context => None,
            Need::Both => Some(
                drafter::prepare(s.s, &self.images, handles, p, &[(v, None, mem)], Mode::Full)
                    .map_err(|e| format!("draft T{} ({free} pages available): {e}", p.geometry.rows))?,
            ),
        };
        let free = s.s.free_command_pages();
        let context = match need {
            Need::Both | Need::Context => match drafter::prepare(s.s, &self.images, handles, p, &[(v, None, mem)], Mode::Context) {
                Ok(c) => Some(c),
                Err(e) => {
                    let e = format!("context T{} ({free} pages available): {e}", p.geometry.rows);
                    let cleanup = super::super::cleanup::release_all(all, |a| s.s.release(a.dag));
                    return super::super::cleanup::finish(Err(e.into()), "release draft program", cleanup);
                }
            },
        };
        let io = drafter::buffers(p, v, None, mem)?;
        Ok(Width {
            all,
            context,
            rows: p.geometry.rows as usize,
            io,
        })
    }

    /// Adds the drafter's programs for a target width loaded after [`Self::prepare`].
    pub(super) fn add_width(&self, s: &mut Session<'_, '_>, dev: &mut Device, rows: u64) -> Result<()> {
        if rows > SLICE {
            return self.add_wide(s, dev, rows);
        }
        let Some(p) = self.networks.iter().find(|p| p.geometry.rows == rows) else {
            return Ok(());
        };
        let need = if dev.reset.is_some() { Need::Both } else { Need::Context };
        let pairs = std::mem::take(&mut s.pairs);
        let made = self.width(s, &pairs, &mut dev.handles, dev.mem, p, need);
        s.pairs = pairs;
        let w = made?;
        for p in w.programs() {
            s.s.verify_program(&p.dag)?;
        }
        dev.widths.push(w);
        Ok(())
    }

    /// The context programs of a wide prompt tile: all of its slices, or none stays prepared.
    fn add_wide(&self, s: &mut Session<'_, '_>, dev: &mut Device, rows: u64) -> Result<()> {
        let p = self.networks.iter().find(|p| p.geometry.rows == SLICE).ok_or("missing 64-row drafter")?;
        let find = |t: u64| s.pairs.iter().find(|v| v.plan.rows == t).ok_or("width drift");
        let (own, wide) = (&find(SLICE)?.bindings, &find(rows)?.bindings);
        let mut slices = Vec::new();
        for row in (0..rows).step_by(SLICE as usize) {
            let free = s.s.free_command_pages();
            let slice = Some(drafter::Slice { bindings: wide, row });
            match drafter::prepare(s.s, &self.images, &mut dev.handles, p, &[(own, slice, dev.mem)], Mode::Context) {
                Ok(c) => slices.push(c),
                Err(e) => {
                    let e = format!("context T{rows} row {row} ({free} pages available): {e}");
                    let cleanup = super::super::cleanup::release_all(slices, |c| s.s.release(c.dag));
                    return super::super::cleanup::finish(Err(e.into()), "release draft slices", cleanup);
                }
            }
        }
        dev.wide.push((rows as usize, slices));
        Ok(())
    }

    pub(super) fn load(
        &self,
        s: &mut Session<'_, '_>,
        dev: &Device,
        spec: &ModelSpec,
        files: &WeightFiles,
    ) -> Result<()> {
        let [own] = &files.drafters[..] else { return Err("a load without the files of its drafter".into()) };
        let readout = store::readout(&files.model, spec)?;
        let plan = &self.networks[0];
        let mut parts = BTreeSet::new();
        let loaded = self.checkpoint.stream(
            own,
            plan,
            spec,
            Some(readout),
            dev.mem.weights,
            |name, dst, bytes| {
                let write = || -> Result<()> {
                    s.lease.verify()?;
                    if !parts.insert(name.to_owned())
                        || bytes.len() as u64 != dst.bytes()
                        || !dev.mem.weights.contains(dst)
                    {
                        return Err("invalid draft target".into());
                    }
                    let base = dst.address() - dev.mem.weights.address();
                    if base + dst.bytes() > plan.storage.weights {
                        return Err("drafter load would overwrite state".into());
                    }
                    for (i, part) in bytes.chunks(8 << 20).enumerate() {
                        s.lease.before_program()?;
                        let at = base + ((i as u64) << 23);
                        s.s.upload_range(dev.areas[0], at, part)?;
                        for off in [0, part.len().saturating_sub(128)] {
                            let expected = &part[off..][..(part.len() - off).min(128)];
                            if s.s.download_range(
                                dev.areas[0],
                                at + off as u64,
                                expected.len() as u64,
                            )? != expected
                            {
                                return Err(format!("drafter weight mismatch {name}").into());
                            }
                        }
                    }
                    Ok(())
                };
                let mut write = write;
                write().map_err(|e| format!("DFlash load {name}: {e}"))
            },
        )?;
        if loaded.tensors != 95 || loaded.bytes == 0 || loaded.tensors != plan.weights().count() {
            return Err("drafter weights incomplete".into());
        }
        let vocab = words(&dev.get(s, dev.width(4)?.at("df_dv_ids")?)?)?;
        if vocab != self.checkpoint.draft_vocab(spec)
            || vocab.iter().any(|&i| !(0..VOCAB as i32).contains(&i))
        {
            return Err("invalid draft vocabulary".into());
        }
        dev.verify(s)
    }
}

impl Width {
    fn at(&self, name: &str) -> Result<Span> {
        self.io
            .get(name)
            .copied()
            .ok_or_else(|| format!("missing draft tensor {name}").into())
    }
    fn programs(&self) -> impl Iterator<Item = &ProgramSet> {
        self.all.iter().chain(&self.context)
    }
}
impl Device {
    /// The zeros its request reset copies from.
    pub(super) fn zero(&self) -> Result<Span> {
        Ok(self.reset.as_ref().ok_or("a drafter without a reset")?.zero())
    }
    fn width(&self, t: usize) -> Result<&Width> {
        self.widths
            .iter()
            .find(|x| x.rows == t)
            .ok_or_else(|| format!("draft width {t}").into())
    }
    pub(super) fn verify(&self, s: &mut Session<'_, '_>) -> Result<()> {
        s.lease.verify()?;
        if let Some(reset) = &self.reset {
            reset.verify(s)?;
        }
        for p in self.widths.iter().flat_map(Width::programs) {
            s.s.verify_program(&p.dag)?;
        }
        for c in self.wide.iter().flat_map(|(_, slices)| slices) {
            s.s.verify_program(&c.dag)?;
        }
        Ok(())
    }

    /// Reads a full prompt tile wider than the drafter's widths as context, slice by slice, or a
    /// block of such tiles one after another.
    // TODO(rusty-bends-overhaul): slice i reads tile rows 64i..64(i+1) at cursor pos + 64i, and
    // the slices of all tiles cover the rows once, in order.
    fn read_wide(&self, s: &mut Session<'_, '_>, l: &Lane, r: &Reply, leave_last: bool) -> Result<()> {
        let rows = r.tokens.len();
        let tile = s.block.as_ref().filter(|b| b.rows == rows).map_or(rows, |b| b.part);
        let (_, slices) = self.wide.iter().find(|(t, _)| *t == tile).ok_or("missing wide draft context")?;
        if slices.len() * SLICE as usize != tile || !rows.is_multiple_of(tile) || l.pos.checked_add(rows).is_none_or(|end| end > l.limit) {
            return Err("invalid wide draft tile".into());
        }
        let cursor = self.width(SLICE as usize)?.at("cursor")?;
        for part in 0..rows / tile {
            if let Some(block) = s.block.as_ref().filter(|b| b.rows == rows) {
                block.show(s.s, part, &r.running)?;
            }
            let stop = leave_last && part + 1 == rows / tile;
            for (i, c) in slices.iter().take(slices.len() - usize::from(stop)).enumerate() {
                s.buf.put(s.s, cursor, &control(l.pos + part * tile + i * SLICE as usize)?)?;
                self.run(s, c)?;
            }
        }
        Ok(())
    }
    /// Read all but the last slice, saving that slice before the target reuses its workspace.
    // TODO(rusty-bends-overhaul): the final block's five residuals come from its final part
    // after show(), and each saved suffix is exactly one drafter width.
    pub(super) fn before_readout(&self, s: &mut Session<'_, '_>, l: &Lane, r: &Reply) -> Result<DraftTail> {
        self.read_wide(s, l, r, true)?;
        let block = s.block.as_ref().filter(|b| b.rows == r.tokens.len()).ok_or("no final block")?;
        let pair = |t| s.pairs.iter().find(|p| p.plan.rows == t).ok_or("missing draft width");
        let from = &pair(block.part as u64)?.bindings;
        let to = &pair(SLICE)?.bindings;
        let mut taps = Vec::new();
        for name in crate::engine::qwen4::graphs::Q4_DRAFT_TAPS {
            let src = from.tensor(name, false)?;
            let dst = to.tensor(name, false)?;
            taps.push((dst, s.buf.read(s.s, draft_suffix(src, dst, block.part as u64)?)?));
        }
        Ok(DraftTail { taps, cursor: to.cursor("cursor", false)? })
    }

    fn get(&self, s: &mut Session<'_, '_>, x: Span) -> Result<Vec<u8>> {
        for &b in &self.areas {
            if b.span().contains(x) {
                return s.s.download_range(b, x.address() - b.address(), x.bytes());
            }
        }
        s.buf.read(s.s, x)
    }
    // TODO(rusty-bends-overhaul): padded cache rows and speculative
    // block state are finite even if this request never writes those rows.
    /// What a kept prompt position holds of the drafter: everything a request reset clears.
    pub(super) fn kept(&self) -> [Span; 3] {
        [self.clear, self.mem.whole, self.mem.taps]
    }
    /// The drafter's context rings and block state, for a card that goes on behind another one's rows.
    pub(super) fn state(&self) -> Result<(ResidentBuffer, Range<u64>)> {
        let area = self.areas.iter().find(|a| a.span().contains(self.clear)).ok_or("the drafter's state lies in no allocation")?;
        Ok((*area, self.clear.address()..self.clear.address() + self.clear.bytes()))
    }
    /// The allocations [`Self::kept`] lies in.
    pub(super) fn areas(&self) -> &[ResidentBuffer] {
        &self.areas
    }
    pub(super) fn clear_rows(&self, s: &mut Session<'_, '_>) -> Result<()> {
        self.reset.as_ref().ok_or("the lanes of a load start their own prompts")?.rows(s)
    }
    pub(super) fn fresh(&self, s: &mut Session<'_, '_>) -> Result<Lane> {
        self.reset.as_ref().ok_or("the lanes of a load start their own prompts")?.run(s)?;
        Ok(Lane::new(s))
    }
    fn run(&self, s: &mut Session<'_, '_>, p: &ProgramSet) -> Result<()> {
        s.lease.verify()?;
        if crate::signals::term_requested() {
            return Err(STOPPED_BETWEEN_PROGRAMS.into());
        }
        let r = s.s.run(&p.dag)?;
        direct_trace::tally(&mut s.counters, &r, true);
        if (r.mme_passthrough, r.mme_patched, r.mme_skipped) != (p.stock, 0, 0) {
            return Err(Failed::step_refused(format!(
                "draft dispatch reports {}/{}/{} expected {}",
                r.mme_passthrough, r.mme_patched, r.mme_skipped, p.stock
            ))
            .into());
        }
        Ok(())
    }
    fn before(
        &self,
        s: &mut Session<'_, '_>,
        // the rows and the buffers of the drafter that runs next
        (t, io): (usize, &BTreeMap<String, Span>),
        l: &Lane,
        r: &Reply,
        n: usize,
        prime: bool,
    ) -> Result<()> {
        let at = |name: &str| io.get(name).copied().ok_or_else(|| format!("missing draft tensor {name}"));
        if r.tokens.len() != t || n == 0 || n > t || l.pos.checked_add(t).is_none_or(|end| end > l.limit) || (!prime && r.count != n) {
            return Err("invalid draft cursor".into());
        }
        // TODO(rusty-bends-overhaul): both draft kernels must see the last
        // committed choice and its exact acceptance index. The worker has
        // drained the verifier, including its greedy accept, before rebinding.
        if r.repicked {
            s.lease.verify()?;
            s.buf.put(s.s, at("tokens")?, &ids(&r.tokens))?;
        }
        if prime || r.repicked {
            s.buf.put(s.s, at("a_out")?, &control(n - 1)?)?;
            s.buf.put(s.s, at("cursor_out")?, &control(l.pos + n)?)?;
        }
        Ok(())
    }
    pub(super) fn choose(
        &self,
        s: &mut Session<'_, '_>,
        previous: usize,
        left: usize,
    ) -> Result<usize> {
        let v = self.width(previous)?;
        s.lease.verify()?;
        let bytes = self.get(s, v.at("blk_scores")?)?;
        super::confidence::choose(&bytes, left)
    }
    pub(super) fn propose(
        &self,
        s: &mut Session<'_, '_>,
        l: &Lane,
        r: &Reply,
        n: usize,
        prime: bool,
        context_only: bool,
    ) -> Result<Vec<i32>> {
        let t = r.tokens.len();
        if t > SLICE as usize {
            if n != t || !prime || !context_only {
                return Err("a wide prompt tile is context only".into());
            }
            self.read_wide(s, l, r, false)?;
            return Ok(Vec::new());
        }
        let v = self.width(t)?;
        self.before(s, (t, &v.io), l, r, n, prime)?;
        if context_only {
            self.run(s, v.context.as_ref().ok_or("a lane's drafter reads no prompt")?)?;
            return Ok(Vec::new());
        }
        self.run(s, v.all.as_ref().ok_or("the staging drafts nothing")?)?;
        block_behind(&self.get(s, v.at("next_ids")?)?, r.tokens[n - 1])
    }

    /// The drafter reads no context row before position `first` of the lane's request (one that starts
    /// has 0: its state is of zeros but for the rows of its prompt).
    // TODO(rusty-bends-overhaul): a drafter reads no row of a position that it was not given.
    pub(super) fn starts_at(&self, s: &mut Session<'_, '_>, first: usize) -> Result<()> {
        let at = self.widths.first().ok_or("a lane without a drafter")?.at("df_nofix")?;
        s.lease.before_program()?;
        s.buf.put(s.s, at, &ids(&[i32::try_from(first)?, -1]))
    }

    /// The lane keeps `n` rows of a step and takes at most `left` more tokens: its drafter may run
    /// ([`propose_all`]), behind one the lanes shared if it is given.
    // TODO(rusty-bends-overhaul): a corrected token is written where the program that runs reads it.
    pub(super) fn behind(&self, s: &mut Session<'_, '_>, joint: Option<(&[Joint], usize)>, l: &Lane, r: &Reply, n: usize, left: usize) -> Result<Behind> {
        let rows = r.tokens.len();
        let io = match joint {
            None => &self.width(rows)?.io,
            Some((all, lane)) => of_rows(all, rows)?.lanes.get(lane).ok_or("a lane without a drafter")?,
        };
        self.before(s, (rows, io), l, r, n, false)?;
        Ok(Behind { rows, anchor: r.tokens[n - 1], left })
    }
}

/// The eight tokens of a drafter's output, the first the one it was asked to go on from.
// TODO(rusty-bends-overhaul): every token is one of the vocabulary.
fn block_behind(bytes: &[u8], anchor: i32) -> Result<Vec<i32>> {
    let next = words(bytes)?;
    if next.len() != 8 || next[0] != anchor || next.iter().any(|t| !(0..VOCAB as i32).contains(t)) {
        return Err(format!("invalid next anchor {anchor}, block {next:?}").into());
    }
    Ok(next)
}

fn of_rows(joint: &[Joint], rows: usize) -> Result<&Joint> {
    joint.iter().find(|j| j.rows == rows).ok_or_else(|| "no drafter behind this shared step".into())
}

/// Runs the drafters behind the last step, which all of `lanes` took part in: of each its number (in
/// their order), its device and what it kept. `joint`: behind one the lanes shared, a program drafts
/// for all of its lanes, also for one that is not among `lanes`, whose block state and rings no one
/// reads.
// TODO(rusty-bends-overhaul): a program's drafts are read before the next one writes the activations.
pub(super) fn propose_all(s: &mut Session<'_, '_>, joint: Option<&[Joint]>, lanes: &[(usize, &Device, Behind)]) -> Result<Vec<Drafts>> {
    let [(_, first, Behind { rows, .. }), others @ ..] = lanes else { return Ok(vec![]) };
    if others.iter().any(|(.., b)| b.rows != *rows) || (joint.is_none() && !others.is_empty()) {
        return Err("lanes that took different steps".into());
    }
    let joint = joint.map(|all| of_rows(all, *rows)).transpose()?;
    let read = |s: &mut Session<'_, '_>, (lane, dev, b): &(usize, &Device, Behind)| -> Result<Drafts> {
        let io = match joint {
            Some(j) => j.lanes.get(*lane).ok_or("a lane without a drafter")?,
            None => &dev.width(*rows)?.io,
        };
        let at = |name: &str| io.get(name).copied().ok_or_else(|| format!("missing draft tensor {name}"));
        // (its rings and output are its own, the scores among what the lanes share)
        let own = |s: &mut Session<'_, '_>, name: &str| -> Result<Vec<u8>> { dev.get(s, at(name)?) };
        let next = block_behind(&own(s, "next_ids")?, b.anchor).map_err(|e| format!("lane {lane} drafts: {e}"))?;
        let (best, expected) = super::confidence::expect(&own(s, "blk_scores")?, b.left)?;
        Ok(Drafts { tokens: next, best, expected })
    };
    let Some(joint) = joint else {
        first.run(s, first.width(*rows)?.all.as_ref().ok_or("a lane without a drafter")?)?;
        return Ok(vec![read(s, &lanes[0])?]);
    };
    let mut drafts = Vec::new();
    for (of, program) in &joint.programs {
        let mine: Vec<_> = lanes.iter().filter(|l| of.contains(&l.0)).collect();
        if !mine.is_empty() {
            first.run(s, program)?;
        }
        for lane in mine {
            drafts.push(read(s, lane)?);
        }
    }
    if drafts.len() != lanes.len() {
        return Err("a lane without a drafter".into());
    }
    Ok(drafts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_saved_draft_slice_starts_at_the_last_context_cursor() -> Result<()> {
        let mut a = Arena::hbm(0x1001_6000_0000_0000, 1 << 30)?;
        let dst = a.persistent(SLICE * 16384, CACHE_LINE)?;
        for rows in [128, 256, 512] {
            let src = a.persistent(rows * 16384, CACHE_LINE)?;
            let last = draft_suffix(src, dst, rows)?;
            assert_eq!(last.address(), src.address() + (rows - SLICE) * 16384);
            assert_eq!(last.bytes(), dst.bytes());
            assert!(draft_suffix(src, dst, rows - 1).is_err());
            assert!(draft_suffix(src, dst, rows / 2).is_err());
        }
        Ok(())
    }

    /// Any row that goes on from the last one waits behind it, and after a pass of the drafter the first
    /// place is free again.
    #[test]
    fn rows_wait_in_order_until_a_pass_is_full() {
        let mut lane = Waits::default();
        for at in 100..100 + drafter::KEPT as usize {
            assert!(!lane.full());
            assert_eq!(lane.keep(at).unwrap(), at - 100);
        }
        assert!(lane.full() && lane.keep(164).is_err());
        assert_eq!(std::mem::take(&mut lane), Waits { first: 100, rows: 64 });
        assert_eq!(lane.keep(164).unwrap(), 0);
        // (a row between that the drafter was given in another way, or not at all)
        assert!(lane.keep(166).is_err() && lane.keep(164).is_err());
        assert_eq!(lane.keep(165).unwrap(), 1);
    }

    #[test]
    fn every_lane_has_places_of_its_own() {
        use g2cf_exec::arena::Arena;
        for lanes in [2, 4, 8, 16, 32] {
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 1 << 30).unwrap();
            let all = arena.persistent(places_bytes(lanes), CACHE_LINE).unwrap();
            let (words, of) = places(all, lanes).unwrap();
            assert_eq!((words.bytes(), of.len() as u64), (4 * lanes, lanes));
            for (i, a) in of.iter().enumerate() {
                assert!(a.bytes() == drafter::KEPT_BYTES && a.address().is_multiple_of(CACHE_LINE) && !a.overlaps(words));
                assert!(of[..i].iter().all(|b| !a.overlaps(*b)));
                // where the kernel of the shared step puts the lane's first row
                assert_eq!(a.address() - of[0].address(), i as u64 * 5 * drafter::KEPT * 4096);
            }
        }
    }

    #[test]
    fn shared_slab_weight_names_match_draft_plan_weights() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let dir = std::env::temp_dir().join(format!("gaudium-q4-schema-parity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"architectures": ["DFlash2DraftModel"], "is_causal": true, "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5, "intermediate_size": 6144, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128, "rms_norm_eps": 1e-06, "rope_theta": 10000000, "sliding_window": 2048, "use_sliding_window": true, "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 248077, "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [19, 23, 27, 31, 35]}}"#,
        )
        .unwrap();
        let dc = drafter::config(&spec, &dir, 4096).unwrap();
        let plan = crate::engine::qwen4::direct::draft::DraftPlan::build(
            &spec,
            &dc,
            crate::engine::qwen4::direct::draft::Geometry { rows: 8, lmax: 4096 },
        )
        .unwrap();
        let plan_set: std::collections::BTreeSet<_> = dc
            .required_tensors(plan.weights().map(|(n, ..)| n))
            .unwrap()
            .into_iter()
            .collect();
        let slab_names = dc.slab_weight_names();
        let shared_set: std::collections::BTreeSet<_> = dc
            .required_tensors(slab_names.iter().map(String::as_str))
            .unwrap()
            .into_iter()
            .collect();
        assert_eq!(plan_set, shared_set);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
