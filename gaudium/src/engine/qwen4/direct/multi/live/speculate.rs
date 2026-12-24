use super::super::super::draft::{
    store::{self, Checkpoint, Options},
    DraftPlan, Layout, Seat,
};
use super::super::drafter::{self, Carve, Handles, Images, Mode, ProgramSet};
use super::*;
use crate::engine::ModelSpec;
use std::ops::Range;

pub(super) struct Plans {
    checkpoint: Checkpoint,
    networks: Vec<DraftPlan>,
    images: Images,
    slab: u64,
    tmp: u64,
    taps: u64,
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
/// lanes it drafts for; more lanes than one holds ([`drafter::holds`]) take several, which use the
/// same activations in turn.
pub(super) struct Joint {
    /// Rows of each lane in the step.
    rows: usize,
    /// Each program and its lanes.
    programs: Vec<(Range<usize>, ProgramSet)>,
    /// The buffers of each lane.
    lanes: Vec<BTreeMap<String, Span>>,
}

/// The lanes of each program when one holds as many of `lanes` lanes as `holds` says.
// TODO(rusty-bends-overhaul): every lane is in one program, and no program has more than it holds.
pub(super) fn shares(lanes: u64, holds: impl Fn(u64) -> Result<bool>) -> Result<Vec<Range<u64>>> {
    let mut each = lanes.max(1);
    while !holds(each)? {
        if each == 1 {
            return Err("no program holds a lane's drafter".into());
        }
        each = each.div_ceil(2);
    }
    Ok((0..lanes).step_by(each as usize).map(|first| first..lanes.min(first + each)).collect())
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
impl Plans {
    pub(super) fn create(
        dir: &Path,
        pins: &Path,
        spec: &ModelSpec,
        targets: &[RowsPlan],
    ) -> Result<Self> {
        let lmax = targets.first().ok_or("missing target plan")?.max_ctx;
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
    /// Bytes of [`Device::kept`].
    pub(super) fn kept_bytes(&self) -> u64 {
        let s = &self.networks[0].storage;
        s.caches + s.state + self.tmp + self.taps
    }
    pub(super) fn memory(&self) -> [u64; 3] {
        let weights = self.networks[0].storage.weights;
        [weights, self.slab - weights, self.tmp + self.taps]
    }
    /// The bytes of the activations and of the taps when `slots` lanes draft together behind steps of
    /// `shared` rows each, and one alone behind any.
    fn wide(&self, slots: u64, shared: &[u64]) -> [u64; 2] {
        let joint = self.networks.iter().filter(|p| shared.contains(&p.geometry.rows));
        joint.fold([self.tmp, self.taps], |[tmp, taps], p| {
            [tmp.max(slots * p.scratch_bytes(Layout::Whole)), taps.max(slots * 5 * 4096 * p.geometry.rows)]
        })
    }
    /// [`Self::memory`] of a load of several lanes.
    pub(super) fn memory_of_lanes(&self, slots: u64, shared: &[u64]) -> [u64; 3] {
        let [weights, own, _] = self.memory();
        [weights, own, self.wide(slots, shared).iter().sum()]
    }
    /// Bytes of a lane's own part, its context rings and block state.
    pub(super) fn own_bytes(&self) -> u64 {
        self.networks[0].storage.own()
    }

    /// The drafter of a load of several lanes: the staging's device, whose context programs join
    /// with the prompt widths, one of each lane, whose own steps join later ([`Self::add_own`]), and
    /// that behind each of the steps the lanes share, of `slots` slots. `owns`: the places of their own parts in the
    /// model buffer, the staging's first; `bind`: a target width's bindings of a lane. The programs run
    /// one at a time and share the weights, the activations and the taps.
    // TODO(rusty-bends-overhaul): no device writes another's own part, and what they share is
    // written by a program before that program reads it.
    pub(super) fn prepare_lanes<'p>(
        &self,
        s: &mut Session<'_, '_>,
        owns: &[Span],
        targets: &'p [RowsPlan],
        bind: impl Fn(usize, &'p RowsPlan) -> Result<RowsBindings<'p>>,
        shared: &[Pair<'_>],
        slots: u64,
    ) -> Result<(Device, Vec<Device>, Vec<Joint>)> {
        if owns.len() < 2 || owns.len() as u64 != slots + 1 || owns.iter().any(|o| o.bytes() != self.own_bytes()) {
            return Err("draft lanes without their own places".into());
        }
        let weights = s.s.alloc_hbm(self.networks[0].storage.weights)?;
        let of_lanes: Vec<u64> = shared.iter().map(|step| step.plan.rows / slots).collect();
        let [whole, taps] = self.wide(slots, &of_lanes);
        let (whole, taps) = (s.s.alloc_hbm(whole)?, s.s.alloc_hbm(taps)?);
        for b in [whole, taps] {
            s.lease.before_program()?;
            let zeros = vec![0; b.bytes().min(8 << 20) as usize];
            for at in (0..b.bytes()).step_by(8 << 20) {
                s.s.upload_range(b, at, &zeros[..(b.bytes() - at).min(8 << 20) as usize])?;
            }
        }
        let areas = vec![weights, whole, taps];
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
        let mut joint = Vec::new();
        for step in shared {
            let t = step.plan.rows / slots;
            // (a step of one row a lane has no drafter)
            let Some(p) = self.networks.iter().find(|p| p.geometry.rows == t) else { continue };
            let target = targets.iter().find(|v| v.rows == t).ok_or("width drift")?;
            let own = lanes.iter().enumerate().map(|(lane, dev)| Ok((bind(lane, target)?, dev.mem))).collect::<Result<Vec<_>>>()?;
            let seats = |of| seats(&step.bindings, t, &own, of);
            let why = |e| format!("drafts of {slots} lanes behind their T{t} step: {e}");
            let shares = shares(slots, |n| drafter::holds(p, &seats(0..n), Mode::Full)).map_err(why)?;
            if let [first, _, ..] = &shares[..] {
                eprintln!("[gaudium] Qwen4 Direct drafts behind the step of {slots} x {t} rows: {} programs of up to {} lanes", shares.len(), first.end);
            }
            let (mut programs, mut io) = (Vec::new(), Vec::new());
            for of in shares {
                let seats = seats(of.clone());
                let program = drafter::prepare(s.s, &self.images, &mut handles, p, &seats, Mode::Full).map_err(why)?;
                programs.push((of.start as usize..of.end as usize, program));
                for (own, rows, mem) in seats {
                    io.push(drafter::buffers(p, own, rows, mem)?);
                }
            }
            joint.push(Joint { rows: t as usize, programs, lanes: io });
        }
        Ok((Device { handles, ..staging }, lanes, joint))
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
        target: &SafetensorsStore,
    ) -> Result<()> {
        let readout = store::readout(target, spec)?;
        let plan = &self.networks[0];
        let mut parts = BTreeSet::new();
        let loaded = self.checkpoint.stream(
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
        if loaded.tensors != 96 || loaded.bytes == 0 || loaded.tensors != plan.weights().count() {
            return Err("drafter weights incomplete".into());
        }
        if dev.get(s, dev.width(4)?.at("df_nofix")?)? != self.checkpoint.bound(0)? {
            return Err("bad request bound".into());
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
    fn read_wide(&self, s: &mut Session<'_, '_>, l: &Lane, r: &Reply) -> Result<()> {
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
            for (i, c) in slices.iter().enumerate() {
                s.buf.put(s.s, cursor, &control(l.pos + part * tile + i * SLICE as usize)?)?;
                self.run(s, c)?;
            }
        }
        Ok(())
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
            self.read_wide(s, l, r)?;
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
