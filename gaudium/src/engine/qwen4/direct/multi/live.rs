mod confidence;
mod image;
mod request;
mod reset;
mod speculate;
mod taps;
use super::super::planner::WIDTHS;
use super::*;
use crate::engine::insight::direct::{observer::Reports, DirectPlan};
use crate::{
    engine::{
        mem_report::MemReport,
        qwen4::HostPle,
        qwen4_ple::PleContext,
        ModelSpec,
    },
    live_report::LiveReporter,
    safetensors::SafetensorsStore,
};
use g2cf_exec::{runtime::dag::DagConfig, tpc::H6_BYTES};
use std::time::Instant;
pub(in crate::engine::qwen4::direct) use taps::Taps;

const VOCAB: usize = 248320;

pub(super) struct Part {
    pub(super) program: PreparedDag,
    pub(super) stock: u32,
    pub(super) batches: u32,
}

pub(super) struct Pair<'a> {
    pub(super) plan: &'a RowsPlan,
    pub(super) bindings: RowsBindings<'a>,
    pub(super) programs: [Vec<Part>; 2],
    // When vision is enabled, projected rows replace just the token
    // gathers. Both paths share one target program per state parity.
    lookup: [Option<PreparedDag>; 2],
    pub(super) storage: ResidentBuffer,
    pub(super) published: Vec<u32>,
    pub(super) widths: rows::Rows,
}
#[derive(Clone, Copy)]
pub(super) struct Buffers {
    pub(super) model: ResidentBuffer,
    pub(super) scratch: ResidentBuffer,
    pub(super) ids: ResidentBuffer,
}
impl Buffers {
    pub(super) fn owner(self, part: Span) -> Result<(ResidentBuffer, u64)> {
        for s in [self.model, self.scratch, self.ids] {
            if s.span().contains(part) {
                return Ok((s, part.address() - s.address()));
            }
        }
        Err("unowned tensor".into())
    }
    pub(super) fn put(self, s: &mut DagSession, part: Span, bytes: &[u8]) -> Result<()> {
        let (b, at) = self.owner(part)?;
        if part.bytes() != bytes.len() as u64 {
            return Err(format!(
                "unexpected transfer length {} want {}",
                bytes.len(),
                part.bytes()
            )
            .into());
        }
        s.upload_range(b, at, bytes)
    }
    pub(super) fn read(self, s: &mut DagSession, part: Span) -> Result<Vec<u8>> {
        let (b, at) = self.owner(part)?;
        s.download_range(b, at, part.bytes())
    }
}
impl<'a> Pair<'a> {
    pub(super) fn build(
        s: &mut DagSession,
        lease: &Lease,
        buf: Buffers,
        p: &'a RowsPlan,
        auth: &Auth<'_>,
    ) -> Result<Self> {
        Self::with_vision(s, lease, buf, p, auth, false)
    }

    fn with_vision(
        s: &mut DagSession,
        lease: &Lease,
        buf: Buffers,
        p: &'a RowsPlan,
        auth: &Auth<'_>,
        vision: bool,
    ) -> Result<Self> {
        let t = p.rows;
        let width = rows::Rows::new(t.min(8).try_into()?)?;
        let mut set = Active::new();
        let storage = s.alloc_compact_routes(ROUTES)?;
        let bind = || p.bind(buf.model.span(), buf.scratch.span());
        let seq = Bound {
            p,
            b: bind()?,
            odd: false,
            id_lines: buf.ids.span().subspan(0, line_bytes(t))?,
        }
        .lower(storage.span())?;
        let layout = window::pack(&seq.ops, auth)?;
        let entries = window::entries(&layout, auth)?;
        let mut slots = BTreeMap::new();
        for (&name, k) in auth {
            lease.verify()?;
            let (handle, entry) = if let Some((index, entry)) = entries.get(name) {
                let handle = if let Some(&h) = slots.get(index) {
                    h
                } else {
                    let h = s.stage_kernel(entry)?;
                    slots.insert(*index, h);
                    h
                };
                (handle, entry)
            } else {
                (s.stage_kernel(k)?, k)
            };
            set.insert(name, (handle, entry));
        }
        let mut pairs = vec![];
        let mut lookup = [None, None];
        let mut counts = None;
        for odd in [false, true] {
            lease.verify()?;
            let b = Bound {
                p,
                b: bind()?,
                odd,
                id_lines: buf.ids.span().subspan(0, line_bytes(t))?,
            };
            let seq = b.lower(storage.span())?;
            let curr = (seq.stock, seq.published.clone());
            if counts.as_ref().is_some_and(|c| c != &curr) {
                return Err("route offset drift".into());
            }
            counts = Some(curr);
            // TODO(rusty-bends-overhaul): stock positions are cleared and checked
            // before either parity can be selected or any kernel reaches hardware.
            let clear = vec![0; storage.bytes() as usize];
            s.upload(storage, &clear)?;
            if s.download(storage)? != clear {
                return Err("route init drift".into());
            }
            let mut parts = vec![];
            for mut section in seq.sections(p)? {
                if vision && t == image::ROWS as u64 && parts.is_empty() {
                    let prefix = image::split_lookup(&mut section, t)?;
                    let dag = s.prepare_tiled_mixed_pipeline(|binder| {
                        let nodes = prefix.iter().map(|op| {
                            Ok(Node { op: op.bind(binder, &set)?, after: vec![] })
                        }).collect::<Result<Vec<_>>>()?;
                        binder.with_tiled_dependencies(nodes)
                    }).map_err(|e| format!("prepare token gathers T{t} odd={odd}: {e}"))?;
                    if dag.uses_compact_mme() || dag.increments() == 0 {
                        return Err("invalid token gather prefix".into());
                    }
                    s.verify_program(&dag)?;
                    lookup[usize::from(odd)] = Some(dag);
                }
                let mandatory = section.controls();
                let dag = s
                    .prepare_tiled_mixed_pipeline(|binder| {
                        let operations = section
                            .ops
                            .iter()
                            .zip(mandatory)
                            .enumerate()
                            .map(|(i, (op, after))| {
                                Ok(Node {
                                    op: op
                                        .bind(binder, &set)
                                        .map_err(|e| format!("node {i}: {e}"))?,
                                    after,
                                })
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let nodes = binder
                            .with_tiled_dependencies(operations)
                            .map_err(|e| format!("dependencies: {e}"))?;
                        Ok(nodes)
                    })
                    .map_err(|e| {
                        format!(
                            "prepare T{t} odd={odd} part {} ({} nodes, {} pages available): {e}",
                            parts.len(),
                            section.ops.len(),
                            s.free_command_pages()
                        )
                    })?;
                let wins = dag.window_increments();
                if !dag.uses_compact_mme()
                    || wins.is_empty()
                    || wins.iter().any(|&n| n == 0 || n >= 128)
                    || wins.iter().sum::<u32>() != dag.increments()
                {
                    return Err(format!("unexpected completion plan T{t}: {wins:?}").into());
                }
                s.verify_program(&dag)?;
                parts.push(Part {
                    program: dag,
                    stock: section.ops.iter().map(Work::stock).sum(),
                    batches: section.layers * route_batches(t) as u32,
                });
            }
            pairs.push(parts);
        }
        let (_, published) = counts.ok_or("no resident programs")?;
        Ok(Self {
            plan: p,
            bindings: bind()?,
            programs: pairs.try_into().map_err(|_| "missing program parity")?,
            lookup,
            storage,
            published,
            widths: width,
        })
    }
    fn verify(&self, s: &mut DagSession) -> Result<()> {
        for dag in self.lookup.iter().flatten() {
            s.verify_program(dag)?;
        }
        for part in self.programs.iter().flatten() {
            s.verify_program(&part.program)?;
        }
        Ok(())
    }
}
struct Session<'s, 'p> {
    live: &'s crate::live_report::LiveReporter,
    s: &'s mut DagSession,
    lease: &'s Lease,
    buf: Buffers,
    ple: &'s HostPle,
    pairs: Vec<Pair<'p>>,
    counters: Option<(Reports, Reports)>,
}
fn control(value: usize) -> Result<[u8; 4]> {
    Ok(i32::try_from(value)?.to_le_bytes())
}
fn ids(data: &[i32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn words(data: &[u8]) -> Result<Vec<i32>> {
    let (a, b) = data.as_chunks::<4>();
    if !b.is_empty() {
        return Err("truncated word data".into());
    }
    Ok(a.iter().copied().map(i32::from_le_bytes).collect())
}
#[derive(Debug)]
struct Reply {
    tokens: Vec<i32>,
    count: usize,
    /// The chosen prefix differs from the greedy tokens still on the device.
    repicked: bool,
}
struct Lane {
    limit: usize,
    pos: usize,
    odd: bool,
    prev: usize,
    slot: usize,
    ctx: PleContext,
}
impl Lane {
    fn new(s: &Session<'_, '_>) -> Self {
        Self {
            limit: s.pairs[0].plan.max_ctx as usize,
            pos: 0, odd: false, prev: 1, slot: 0,
            ctx: PleContext::new(&s.ple.cfg),
        }
    }

    // TODO(rusty-bends-overhaul): only committed inputs advance PLE and
    // cursor. The previous step's row, never the proposal width, selects state.
    fn advance(&mut self, t: &[i32], count: usize) -> Result<()> {
        if count == 0
            || count > t.len()
            || self
                .pos
                .checked_add(count)
                .is_none_or(|p| p > self.limit)
        {
            return Err("invalid committed prefix".into());
        }
        self.ctx.advance(&t[..count]);
        self.pos += count;
        self.slot = count - 1;
        self.prev = t.len();
        self.odd = !self.odd;
        Ok(())
    }
}
impl Session<'_, '_> {
    fn verify(&mut self) -> Result<()> {
        self.lease.verify()?;
        if std::fs::read_to_string("/proc/self/maps")?.contains("libSynapse.so") {
            return Err("Synapse mapped".into());
        }
        for p in &self.pairs {
            p.verify(self.s)?;
        }
        Ok(())
    }
    fn step(&mut self, l: &Lane, input: &[i32]) -> Result<Reply> {
        self.step_with(l, input, None)
    }
    fn step_with(&mut self, l: &Lane, input: &[i32], residual: Option<&[u8]>) -> Result<Reply> {
        self.lease.verify()?;
        if crate::signals::term_requested() {
            return Err("stop requested between steps".into());
        }
        let t = input.len();
        let pair = self
            .pairs
            .iter()
            .find(|p| p.plan.rows == t as u64)
            .ok_or("width unavailable")?;
        if input.iter().any(|&i| !(0..248320).contains(&i))
            || l.slot >= l.prev
            || l.limit as u64 != pair.plan.max_ctx
            || l.pos.checked_add(t).is_none_or(|v| v > l.limit)
        {
            return Err("invalid state cursor or token".into());
        }
        let span = |n: &str| pair.bindings.tensor(n, l.odd);
        let start = self.counters.map(|_| Instant::now());
        let mut ple = vec![0; 4096 * t];
        self.ple.tables[0]
            .1
            .lookup_bf16_bytes(&l.ctx, input, &mut ple)?;
        super::super::finite(&[&ple])?;
        let prepared = start.map(|_| Instant::now());
        self.buf.put(self.s, span("L1_ple_emb")?, &ple)?;
        self.buf.put(self.s, span("ids")?, &ids(input))?;
        if t > 1 {
            let mut id_lines = vec![0; t * CACHE_LINE as usize];
            for (line, id) in id_lines.chunks_exact_mut(CACHE_LINE as usize).zip(input) {
                line[..4].copy_from_slice(&id.to_le_bytes());
            }
            self.s.upload_range(self.buf.ids, 0, &id_lines)?;
        }
        self.buf.put(self.s, span("cursor")?, &control(l.pos)?)?;
        self.buf.put(self.s, span("a_in")?, &control(l.slot)?)?;
        self.lease.verify()?;
        let uploaded = prepared.map(|_| Instant::now());
        let parity = usize::from(l.odd);
        // TODO(rusty-bends-overhaul): exactly one producer of the initial
        // residual completes before the first layer can read it.
        match (&pair.lookup[parity], residual) {
            (None, Some(_)) => return Err("no image-input program".into()),
            (None, None) => {}
            (Some(_), Some(rows)) => self.buf.put(self.s, span("R0")?, rows)?,
            (Some(prefix), None) => {
                let r = self.s.run(prefix)?;
                if r.compute_increments != prefix.increments()
                    || (r.mme_passthrough, r.mme_patched, r.mme_skipped) != (0, 0, 0)
                {
                    return Err("invalid token gather completion".into());
                }
                if let Some((stats, _)) = &mut self.counters {
                    stats.add(&r);
                }
                self.lease.verify()?;
            }
        }
        for part in &pair.programs[parity] {
            let r = self.s.run(&part.program)?;
            if r.mme_passthrough != part.stock
                || !rows::counters(
                    pair.widths,
                    part.batches,
                    r.mme_patched.into(),
                    r.mme_skipped.into(),
                )
            {
                return Err(format!(
                    "T{t} step routing {}/{}/{} expected stock={}",
                    r.mme_patched, r.mme_skipped, r.mme_passthrough, part.stock
                )
                .into());
            }
            if let Some((stats, _)) = &mut self.counters {
                stats.add(&r);
            }
            self.lease.verify()?;
        }
        let readback = uploaded.map(|_| Instant::now());
        let tokens = words(&self.buf.read(self.s, span("tokens")?)?)?;
        if tokens.len() != t || tokens.iter().any(|x| !(0..248320).contains(x)) {
            return Err(format!("invalid row readout {tokens:?}").into());
        }
        let count = 1 + tokens
            .iter()
            .zip(&input[1..])
            .take_while(|(a, b)| a == b)
            .count();
        if let (Some((stats, _)), Some(start), Some(prepared), Some(uploaded), Some(readback)) =
            (&mut self.counters, start, prepared, uploaded, readback)
        {
            stats.prepare += prepared - start;
            stats.upload += uploaded - prepared;
            stats.readout += readback.elapsed();
        }
        Ok(Reply {
            tokens,
            count,
            repicked: false,
        })
    }
}

/// Host plans are immutable. All widths must use the same checkpoint
/// layout before the owner is allowed to open the card.
pub(in crate::engine::qwen4::direct) struct Setup {
    plans: Vec<RowsPlan>,
    libraries: Vec<Library>,
    draft: Option<speculate::Plans>,
    scratch: u64,
    pub(in crate::engine::qwen4::direct) config: DagConfig,
    pub(in crate::engine::qwen4::direct) report: MemReport,
}
impl Setup {
    pub(in crate::engine::qwen4::direct) fn build(
        spec: &ModelSpec,
        pins: &Path,
        dir: Option<&Path>,
        max_ctx: u64,
        taps: Option<&DirectPlan>,
    ) -> Result<Self> {
        use super::super::decode::{COMPACT, SETUP};
        use crate::verified::HbmCat::*;
        // A long session never launches wide prefill. Its K/V gathers need
        // only as many rows as the largest verification step.
        let widest = if max_ctx == super::super::super::KV_CHUNK { super::super::planner::RING } else { 8 };
        let plans = WIDTHS
            .into_iter()
            .filter(|&t| t <= widest)
            .map(|t| RowsPlan::build_ctx_capped(spec, t, max_ctx, widest))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let layout = &plans[0].layout;
        let banks = packed::catalog(&plans[0])?;
        for p in &plans[1..] {
            if p.layout != *layout || packed::catalog(p)? != banks {
                return Err("incompatible target layouts".into());
            }
        }
        let libraries = plans
            .iter()
            .map(|p| proof(p, pins))
            .collect::<Result<Vec<_>>>()?;
        let draft = dir.map(|dir| speculate::Plans::create(dir, pins, spec, &plans)).transpose()?;
        let [weights, state, temp] = draft.as_ref().map_or([0; 3], speculate::Plans::memory);
        let scratch = plans
            .iter()
            .map(|p| p.scratch_bytes)
            .max()
            .ok_or("missing target widths")?;
        let ids = line_bytes(super::super::planner::RING);
        // TODO(rusty-bends-overhaul): reserved model, largest target step,
        // draft and zero storage cover each allocation once, including page rounding.
        let nic = taps.map_or(0, DirectPlan::hbm_bytes);
        let projection = if taps.is_some_and(DirectPlan::observes) {
            taps::check_object(pins)?;
            taps::BYTES
        } else {
            0
        };
        let used = [
            nic,
            projection,
            layout.bytes(),
            scratch,
            weights,
            state,
            temp,
            ids,
            reset::BYTES,
        ]
        .into_iter()
        .try_fold(0u64, u64::checked_add)
        .ok_or("Direct HBM overflow")?;
        let hbm_bytes = used
            .checked_add(4096)
            .and_then(|b| b.checked_next_multiple_of(4096))
            .ok_or("Direct alignment overflow")?;
        let config = DagConfig {
            hbm_bytes,
            shared_bytes: g2cf_exec::runtime::dag::MAX_SHARED_BYTES,
        }
        .validate_compact()?;
        let mut report = MemReport::new();
        for (cat, part, label, bytes) in [
            (CatWeights, "target", "weights and tables", layout.weights),
            (CatKv, "target", "attention caches", layout.kv),
            (CatCheckpoints, "target", "replay state", layout.recurrent),
            (CatScratch, "target", "step I/O", layout.step_io),
            (CatScratch, "target", "reusable activations", scratch),
            (CatScratch, "target", "token and route staging", ids),
            (CatWeights, "DFlash2", "weights and vocabulary", weights),
            (CatCheckpoints, "DFlash2", "context and block state", state),
            (CatScratch, "DFlash2", "activations and residual taps", temp),
            (CatOther, "NIC", "attention and probe staging", nic),
            (
                CatOther,
                "NIC",
                "verified route planes and offsets",
                projection,
            ),
            (CatOther, "reset", "zero source", reset::BYTES),
            (CatOther, "model", "page padding", config.hbm_bytes - used),
            (
                CatOther,
                "SCAL",
                "commands and kernels",
                config.shared_bytes,
            ),
            (CatOther, "SCAL", "setup pages", SETUP),
            (CatOther, "SCAL", "H6 coefficients", H6_BYTES),
            (CatOther, "SCAL", "Compact tables", COMPACT),
        ] {
            report.add(cat, part, label, bytes)
        }
        report.set_source("SCAL", if draft.is_some() { "Direct-SCAL DFlash2" } else { "Direct-SCAL DFusion" });
        if !report.matches_plan(config.hbm_bytes + config.shared_bytes + SETUP + H6_BYTES + COMPACT)
            || !report.unclassified().is_empty()
        {
            return Err("incomplete Direct verifier memory plan".into());
        }
        Ok(Self {
            plans,
            libraries,
            draft,
            scratch,
            config,
            report,
        })
    }

    pub(in crate::engine::qwen4::direct) fn load<'a, 'b>(
        &'b self,
        s: &'a mut DagSession,
        lease: &'a Lease,
        live: &'a LiveReporter,
        ple: &'a HostPle,
        store: &SafetensorsStore,
        spec: &'a ModelSpec,
        vision: Option<(crate::vision::VisionSpec, u64)>,
    ) -> Result<Resident<'a, 'b>> {
        lease.verify()?;
        let cap = self.plans[0].layout.bytes();
        if !s.has_compact_mme() || s.hbm_max_alloc() < cap {
            return Err("Direct verifier needs one contiguous model segment".into());
        }
        let buf = Buffers {
            model: s.alloc_hbm(cap)?,
            scratch: s.alloc_hbm(self.scratch)?,
            ids: s.alloc_hbm(line_bytes(super::super::planner::RING))?,
        };
        let mut pairs = vec![];
        for (p, lib) in self.plans.iter().zip(&self.libraries) {
            let auth = lib.authenticate(rows::Rows::new(p.rows.min(8).try_into()?)?)?;
            pairs.push(
                Pair::with_vision(s, lease, buf, p, &auth, vision.is_some())
                    .map_err(|e| format!("Direct target T{} setup: {e}", p.rows))?,
            );
        }
        let mut session = Session {
            live,
            s,
            lease,
            buf,
            ple,
            pairs,
            counters: None,
        };
        let draft = match &self.draft {
            Some(plans) => Proposer::Flash(Box::new(
                plans.prepare(&mut session).map_err(|e| format!("Direct DFlash2 setup: {e}"))?,
            )),
            None => Proposer::Seed(
                reset::Reset::new(&mut session, [], [])
                    .map_err(|e| format!("Direct target reset setup: {e}"))?,
            ),
        };
        session.verify()?;
        packed::upload(
            &self.plans[0],
            &session.pairs[0].bindings,
            store,
            spec,
            session.s,
            buf.model,
            lease,
            live,
        )?;
        if let (Some(plans), Proposer::Flash(device)) = (&self.draft, &draft) {
            live.set_notes("loading DFlash2 weights");
            plans.load(&mut session, device, spec, store)?;
        }
        let vision = vision.map(|(vs, budget)| image::Tower::load(store, vs, budget)).transpose()?;
        let model = Resident {
            vision,
            session,
            draft,
            spec,
        };
        Ok(model)
    }
}
enum Proposer {
    Flash(Box<speculate::Device>),
    Seed(reset::Reset),
}

impl Proposer {
    fn fresh(&self, s: &mut Session<'_, '_>) -> Result<Lane> {
        match self {
            Self::Flash(device) => device.fresh(s),
            Self::Seed(reset) => {
                reset.run(s)?;
                Ok(Lane::new(s))
            }
        }
    }
}

pub(in crate::engine::qwen4::direct) struct Resident<'a, 'b> {
    session: Session<'a, 'b>,
    draft: Proposer,
    vision: Option<image::Tower>,
    spec: &'a ModelSpec,
}
impl Resident<'_, '_> {
    pub(in crate::engine::qwen4::direct) fn finish_vision(&mut self) -> Result<Option<crate::vision::VisionReport>> {
        match self.vision.as_mut() {
            Some(tower) => tower.finish(&mut self.session, self.spec),
            None => Ok(None),
        }
    }

    pub(in crate::engine::qwen4::direct) fn verify(&mut self) -> Result<()> {
        self.session.verify()?;
        match &self.draft {
            Proposer::Flash(device) => device.verify(&mut self.session),
            Proposer::Seed(reset) => reset.verify(&mut self.session),
        }
    }
}
