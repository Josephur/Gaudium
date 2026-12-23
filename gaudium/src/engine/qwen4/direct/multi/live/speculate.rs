use super::super::super::draft::{
    store::{self, Checkpoint, Options},
    DraftPlan, Layout,
};
use super::super::drafter::{self, Carve, Handles, Images, Mode, ProgramSet};
use super::*;
use crate::engine::ModelSpec;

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
    all: ProgramSet,
    context: ProgramSet,
    io: BTreeMap<String, Span>,
}
pub(super) struct Device {
    mem: Carve,
    /// The drafter's context rings and block state, which a request reset clears.
    clear: Span,
    areas: [ResidentBuffer; 3],
    widths: Vec<Width>,
    reset: reset::Reset,
    handles: Handles,
}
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
        for target in targets.iter().filter(|v| v.rows > 1) {
            if target.max_ctx != lmax {
                return Err("draft and verifier contexts differ".into());
            }
            let p = ckpt.plan(spec, target.rows)?;
            images.audit(&p, target, Mode::Full, pins)?;
            images.audit(&p, target, Mode::Context, pins)?;
            networks.push(p);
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
    pub(super) fn prepare(&self, s: &mut Session<'_, '_>) -> Result<Device> {
        let areas = [
            s.s.alloc_hbm(self.slab)?,
            s.s.alloc_hbm(self.tmp)?,
            s.s.alloc_hbm(self.taps)?,
        ];
        let mem = Carve {
            slab: areas[0].span(),
            whole: areas[1].span(),
            taps: areas[2].span(),
        };
        let mut handles = Handles::new();
        let mut widths = vec![];
        // Only the target widths already loaded: the prompt widths join through `add_width`.
        let loaded: Vec<u64> = s.pairs.iter().map(|v| v.plan.rows).collect();
        for p in self.networks.iter().filter(|p| loaded.contains(&p.geometry.rows)) {
            widths.push(self.width(s, &mut handles, mem, p)?);
        }
        let clear = self.networks[0].cleared(mem.slab)?;
        let reset = reset::Reset::new(s, [clear, mem.whole, mem.taps], areas)
            .map_err(|e| format!("DFlash2 reset: {e}"))?;
        let dev = Device {
            areas,
            mem,
            clear,
            widths,
            reset,
            handles,
        };
        dev.verify(s)?;
        Ok(dev)
    }

    /// Both programs of the drafter at one loaded target width; on failure none stays prepared.
    fn width(&self, s: &mut Session<'_, '_>, handles: &mut Handles, mem: Carve, p: &DraftPlan) -> Result<Width> {
        let v = &s
            .pairs
            .iter()
            .find(|v| v.plan.rows == p.geometry.rows)
            .ok_or("width drift")?
            .bindings;
        let free = s.s.free_command_pages();
        let all = drafter::prepare(s.s, &self.images, handles, p, v, mem, Mode::Full)
            .map_err(|e| format!("draft T{} ({free} pages available): {e}", p.geometry.rows))?;
        let free = s.s.free_command_pages();
        let context = match drafter::prepare(s.s, &self.images, handles, p, v, mem, Mode::Context) {
            Ok(c) => c,
            Err(e) => {
                let e = format!("context T{} ({free} pages available): {e}", p.geometry.rows);
                return super::super::cleanup::finish(Err(e.into()), "release draft program", s.s.release(all.dag));
            }
        };
        let io = drafter::buffers(p, v, mem)?;
        Ok(Width {
            all,
            context,
            rows: p.geometry.rows as usize,
            io,
        })
    }

    /// Adds the drafter's programs for a target width loaded after [`Self::prepare`].
    pub(super) fn add_width(&self, s: &mut Session<'_, '_>, dev: &mut Device, rows: u64) -> Result<()> {
        let Some(p) = self.networks.iter().find(|p| p.geometry.rows == rows) else {
            return Ok(());
        };
        let w = self.width(s, &mut dev.handles, dev.mem, p)?;
        s.s.verify_program(&w.all.dag)?;
        s.s.verify_program(&w.context.dag)?;
        dev.widths.push(w);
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
            dev.mem.slab,
            |name, dst, bytes| {
                let write = || -> Result<()> {
                    s.lease.verify()?;
                    if !parts.insert(name.to_owned())
                        || bytes.len() as u64 != dst.bytes()
                        || !dev.mem.slab.contains(dst)
                    {
                        return Err("invalid draft target".into());
                    }
                    let base = dst.address() - dev.mem.slab.address();
                    if base + dst.bytes() > plan.storage.weights {
                        return Err("drafter load would overwrite state".into());
                    }
                    for (i, part) in bytes.chunks(8 << 20).enumerate() {
                        s.lease.verify()?;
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
}
impl Device {
    fn width(&self, t: usize) -> Result<&Width> {
        self.widths
            .iter()
            .find(|x| x.rows == t)
            .ok_or_else(|| format!("draft width {t}").into())
    }
    pub(super) fn verify(&self, s: &mut Session<'_, '_>) -> Result<()> {
        s.lease.verify()?;
        self.reset.verify(s)?;
        for v in &self.widths {
            s.s.verify_program(&v.all.dag)?;
            s.s.verify_program(&v.context.dag)?;
        }
        Ok(())
    }
    fn get(&self, s: &mut Session<'_, '_>, x: Span) -> Result<Vec<u8>> {
        for b in self.areas {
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
    pub(super) fn areas(&self) -> [ResidentBuffer; 3] {
        self.areas
    }
    pub(super) fn fresh(&self, s: &mut Session<'_, '_>) -> Result<Lane> {
        self.reset.run(s)?;
        Ok(Lane::new(s))
    }
    fn run(&self, s: &mut Session<'_, '_>, p: &ProgramSet) -> Result<()> {
        s.lease.verify()?;
        if crate::signals::term_requested() {
            return Err("stop between draft launches".into());
        }
        let r = s.s.run(&p.dag)?;
        if let Some((_, draft)) = &mut s.counters {
            draft.add(&r);
        }
        if (r.mme_passthrough, r.mme_patched, r.mme_skipped) != (p.stock, 0, 0) {
            return Err(format!(
                "draft dispatch reports {}/{}/{} expected {}",
                r.mme_passthrough, r.mme_patched, r.mme_skipped, p.stock
            )
            .into());
        }
        Ok(())
    }
    fn before(
        &self,
        s: &mut Session<'_, '_>,
        v: &Width,
        l: &Lane,
        r: &Reply,
        n: usize,
        prime: bool,
    ) -> Result<()> {
        let t = v.rows;
        if r.tokens.len() != t || n == 0 || n > t || l.pos.checked_add(t).is_none_or(|end| end > l.limit) || (!prime && r.count != n) {
            return Err("invalid draft cursor".into());
        }
        // TODO(rusty-bends-overhaul): both draft kernels must see the last
        // committed choice and its exact acceptance index. The worker has
        // drained the verifier, including its greedy accept, before rebinding.
        if r.repicked {
            s.lease.verify()?;
            s.buf.put(s.s, v.at("tokens")?, &ids(&r.tokens))?;
        }
        if prime || r.repicked {
            s.buf.put(s.s, v.at("a_out")?, &control(n - 1)?)?;
            s.buf.put(s.s, v.at("cursor_out")?, &control(l.pos + n)?)?;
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
        let v = self.width(r.tokens.len())?;
        self.before(s, v, l, r, n, prime)?;
        if context_only {
            self.run(s, &v.context)?;
            return Ok(Vec::new());
        }
        self.run(s, &v.all)?;
        let next = words(&self.get(s, v.at("next_ids")?)?)?;
        let anchor = r.tokens[n - 1];
        if next.len() != 8
            || next[0] != anchor
            || next.iter().any(|&t| !(0..VOCAB as i32).contains(&t))
        {
            return Err(format!("invalid next anchor {anchor}, block {next:?}").into());
        }
        Ok(next)
    }
}
