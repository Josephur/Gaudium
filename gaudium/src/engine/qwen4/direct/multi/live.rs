//! The served Qwen4 load on its card: the session, its programs, the lanes and the requests.

mod block;
mod calibrate;
mod confidence;
mod image;
mod kept;
mod old_rows;
mod placed;
pub(in crate::engine::qwen4::direct) mod lanes;
mod order;
pub(in crate::engine::qwen4::direct) use kept::Parked;
mod request;
#[cfg(feature = "rapid-family")]
pub(in crate::engine::qwen4::direct) mod rapid;
pub(super) mod reset;
mod rotate;
pub(super) mod settle;
mod speculate;
pub(in crate::engine::qwen4::direct) use speculate::admit_drafter;
#[cfg(test)]
pub(crate) use speculate::{draft_headers, draft_headers_with};
mod taps;
use super::super::planner::{Commit, RING, WIDTHS};
use super::batch::WidePrompt;
use super::*;
use crate::engine::{direct_close::{both, Failed}, direct_experts::reports, shared::lease::STOPPED_BETWEEN_PROGRAMS};
use crate::{decisions, engine::direct_refusal::{left_something, CODE_WINDOW_REFUSALS}};
use crate::engine::{direct_trace, direct_vit::{qwen_vl::{Early, Site}, room::{Room, Running}}};
use crate::engine::insight::direct::{observer::Reports, DirectPlan};
use crate::{
    engine::{
        direct_load::WeightFiles,
        mem_report::MemReport,
        qwen4::HostPle,
        qwen4_ple::{PleAhead, PleContext},
        ModelSpec,
    },
    live_report::LiveReporter,
    safetensors::SafetensorsStore,
};
use g2cf_exec::runtime::dag::{DagConfig, DagReservation, RunReport as Ran};
use crate::engine::shared::session_size;
use std::time::Instant;
pub(in crate::engine::qwen4::direct) use taps::Taps;

const VOCAB: usize = 248320;

pub(super) struct Part {
    pub(super) program: PreparedDag,
    pub(super) planned: Planned,
    /// The names of its operations, when steps are to be timed (`GAUDIUM_DIRECT_STEP_PROF`).
    pub(super) names: Vec<String>,
}

/// What the report of a part has to say.
#[derive(Clone, Copy, Debug)]
pub(super) struct Planned {
    /// The expert pass of a layer, and how many of them the part holds.
    pass: Pass,
    passes: u32,
    /// Those whose experts take only the prompt's rows of a padded tile ([`Section::trimmed`]).
    trimmed: u32,
    /// The descriptors of its own.
    stock: u32,
}

impl Planned {
    /// `section` of a step of `rows` rows.
    // TODO(proof #1217): a part holds whole passes, one for each of its layers.
    pub(super) fn of(rows: u64, section: &Section<'_>) -> Self {
        let stock = section.ops.iter().map(Work::stock).sum();
        Self { pass: step_experts(rows, SlotShape::of_rows(rows)), passes: section.layers, trimmed: section.trimmed(), stock }
    }

    /// Refuses the report of a part that ran other descriptors than its plan has. `used`: the rows of the
    /// step that are not padding.
    // TODO(proof #1217): a report passes only with exactly the part's own descriptors and as many
    // routed ones as its expert passes can take ([`Pass::ran_padded`]), whether the part was timed or not.
    pub(super) fn check(&self, used: usize, r: &Ran) -> Result<()> {
        if r.mme_passthrough != self.stock || !self.pass.ran_padded(self.passes.into(), (self.trimmed.into(), used), r.mme_patched.into(), r.mme_skipped.into()) {
            let Self { pass, stock, .. } = self;
            return Err(Failed::step_refused(format!("T{} step routing {}/{}/{} expected stock={stock}", pass.rows, r.mme_patched, r.mme_skipped, r.mme_passthrough)).into());
        }
        Ok(())
    }
}

/// One more form of a width's attention cores.
struct Form {
    reach: Reach,
    /// In the order of the cores in the width's own program, each in one or more parts.
    cores: Vec<Vec<Part>>,
}

/// A narrow width's whole step once more, for the first positions of a long context.
struct Front {
    reach: Reach,
    programs: [Vec<Part>; 2],
    /// [`Pair::observer`] of these programs, which publish into words of their own.
    observer: Option<PreparedDag>,
}

impl Front {
    fn into_programs(self) -> impl Iterator<Item = PreparedDag> {
        self.programs.into_iter().flatten().map(|part| part.program).chain(self.observer)
    }
}

/// A narrow step prepared once more, and where it publishes the experts of its rows.
struct Made {
    programs: [Vec<Part>; 2],
    words: ResidentBuffer,
    published: Vec<u32>,
}

pub(super) struct Pair<'a> {
    pub(super) plan: &'a RowsPlan,
    pub(super) bindings: RowsBindings<'a>,
    pub(super) programs: [Vec<Part>; 2],
    /// Which parts of a program are of an attention core (none, where they were not cut out): those
    /// of one core follow each other, and other parts lie between two cores. They gather, and reach
    /// the whole context.
    cores: Vec<bool>,
    /// The other forms of those cores.
    forms: Vec<Form>,
    /// The step's programs for fronts of the context ([`Self::add_front`]).
    fronts: Vec<Front>,
    /// The first position [`Self::programs`] serve; the steps before it need a front ([`behind`]).
    from: u64,
    pub(super) storage: ResidentBuffer,
    pub(super) published: Vec<u32>,
    /// Shows the observatory the experts [`Self::programs`] published ([`taps::Observation`]; `None`: it is
    /// off, or this is a prompt width).
    observer: Option<PreparedDag>,
    pub(super) widths: rows::Rows,
    /// A prompt tile that settles its lane (`Sequence::commits`).
    pub(super) commits: bool,
}
#[derive(Clone, Copy)]
pub(super) struct Buffers {
    pub(super) model: ResidentBuffer,
    pub(super) scratch: ResidentBuffer,
    pub(super) ids: ResidentBuffer,
    /// On-chip memory for the scratch of the narrow steps ([`RowsPlan::bind_on_chip`]).
    pub(super) sram: Option<ResidentBuffer>,
}
impl Buffers {
    pub(super) fn owner(self, part: Span) -> Result<(ResidentBuffer, u64)> {
        for s in [self.model, self.scratch, self.ids].into_iter().chain(self.sram) {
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
/// How the programs of a pair hold the attention of its step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cores {
    /// Within the rest of the step.
    Inside,
    /// Programs of their own, beside which [`Pair::add_forms`] puts further forms.
    Apart,
    /// Every row there can be is read in place. So no program gathers, which would take command pages
    /// and never run. `apart`: programs of their own.
    InPlace { apart: bool },
}

impl Cores {
    /// For the prompt width `p` of a load that reads `positions` in place, in tiles that commit their
    /// state or do not.
    // TODO(proof #1217): without a program that gathers, no position of the context needs one.
    fn of(p: &RowsPlan, commit: bool, positions: u64) -> Self {
        match (commit && positions >= p.max_ctx, p.prompt_only || commit && positions > 0) {
            (true, _) => Self::InPlace { apart: p.prompt_only },
            // (without forms in place only the wide tile has another one)
            (false, true) => Self::Apart,
            (false, false) => Self::Inside,
        }
    }

    fn apart(self) -> bool {
        matches!(self, Self::Apart | Self::InPlace { apart: true })
    }

    /// The positions the first programs of a pair of `p` serve.
    fn reach(self, p: &RowsPlan) -> Reach {
        match self {
            Self::InPlace { .. } => Reach { until: p.max_ctx, in_place: true, behind: false },
            _ => behind(p).unwrap_or(Reach::whole(p)),
        }
    }
}

impl<'a> Pair<'a> {
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        s: &mut DagSession,
        code: &mut Code,
        lease: &Lease,
        buf: Buffers,
        p: &'a RowsPlan,
        auth: &Auth<'_>,
        prefill_commit: bool,
        // The state parities to prepare programs for ([`settle`]: a prompt width that commits
        // its state needs only the even one).
        parities: &[bool],
        cores: Cores,
        steer: Option<SteerBind>,
    ) -> Result<Self> {
        let own = own_span(buf, p)?;
        let steers = steer.as_ref().map_or(&[][..], std::slice::from_ref);
        Self::of_lanes(s, code, lease, buf, p, auth, prefill_commit, parities, cores, &[own], steers)?.pop().ok_or_else(|| "no programs".into())
    }

    /// One pair for each of `owns`, the places of a lane's caches, states and step I/O. The lanes'
    /// steps run one at a time, so the pairs share the kernels, the routes and the scratch.
    /// `steers` is empty when steering is off, length 1 for a single shared binding, or `owns.len()`
    /// for per-lane bindings.
    // TODO(proof #1217): all pairs are prepared or none stays, and a pair writes nothing of
    // another lane's.
    #[allow(clippy::too_many_arguments)]
    fn of_lanes(
        s: &mut DagSession,
        code: &mut Code,
        lease: &Lease,
        buf: Buffers,
        p: &'a RowsPlan,
        auth: &Auth<'_>,
        prefill_commit: bool,
        parities: &[bool],
        cores: Cores,
        owns: &[Span],
        steers: &[SteerBind],
    ) -> Result<Vec<Self>> {
        let bind = |&own: &Span| p.bind_lane(buf.model.span(), own, buf.scratch.span(), buf.sram.map(|b| b.span()));
        let binds = owns.iter().map(bind).collect::<std::result::Result<Vec<_>, _>>()?;
        Self::of_bindings(s, code, lease, buf, p, auth, prefill_commit, parities, cores, &binds, steers)
    }

    /// One pair for each of `binds`, which are bindings of `p`.
    /// `steers` is empty when steering is off, length 1 for a binding shared across every entry of
    /// `binds`, or `binds.len()` for one binding per entry.
    #[allow(clippy::too_many_arguments)]
    fn of_bindings(
        s: &mut DagSession,
        code: &mut Code,
        lease: &Lease,
        buf: Buffers,
        p: &'a RowsPlan,
        auth: &Auth<'_>,
        prefill_commit: bool,
        parities: &[bool],
        cores: Cores,
        binds: &[RowsBindings<'a>],
        steers: &[SteerBind],
    ) -> Result<Vec<Self>> {
        if !steers.is_empty() && steers.len() != 1 && steers.len() != binds.len() {
            return Err("mismatched per-lane steering bindings".into());
        }
        let steer_at = |i: usize| -> Option<SteerBind> {
            match steers {
                [] => None,
                [one] => Some(*one),
                many => Some(many[i]),
            }
        };
        let t = p.rows;
        let storage = s.alloc_compact_routes(route_bytes(p)?)?;
        let seq = Bound {
            p,
            b: *binds.first().ok_or("programs of no lane")?,
            odd: false,
            id_lines: buf.ids.span().subspan(0, line_bytes(t))?,
            prefill_commit,
        }
        .lower_paired_steered(storage.span(), cores.reach(p), steer_at(0))?;
        let layout = window::pack(&seq.ops, auth)?;
        let entries = window::entries(&layout, auth)?;
        let mut set = Active::new();
        // (the library has the kernels of every form of the step, and each window takes command pages)
        let used = |name: &str| seq.ops.iter().any(|op| matches!(op, Work::Kernel(k, ..) if k.file == name));
        stage_into(&mut set, s, code, lease, auth, auth.iter().filter(|(name, _)| used(name)), &entries)?;
        let mut lanes: Vec<Self> = Vec::new();
        for (i, &b) in binds.iter().enumerate() {
            match Self::of_lane(s, lease, buf, p, &set, prefill_commit, parities, cores, storage, b, steer_at(i)) {
                Ok(pair) => lanes.push(pair),
                Err(e) => {
                    let cleanup = super::cleanup::release_all(lanes, |pair| pair.release(s));
                    return super::cleanup::finish(Err(e), "release the pairs of other lanes", cleanup);
                }
            }
        }
        Ok(lanes)
    }

    /// The programs of one lane from staged kernels.
    #[allow(clippy::too_many_arguments)]
    fn of_lane(
        s: &mut DagSession,
        lease: &Lease,
        buf: Buffers,
        p: &'a RowsPlan,
        set: &Active<'_>,
        prefill_commit: bool,
        parities: &[bool],
        built: Cores,
        storage: ResidentBuffer,
        bindings: RowsBindings<'a>,
        steer: Option<SteerBind>,
    ) -> Result<Self> {
        let t = p.rows;
        let width = rows::Rows::new(t.min(8).try_into()?)?;
        // TODO(proof #1217): own each section before readback, so
        // failing either parity also unwinds the partially built parity.
        let mut pairs = [Vec::new(), Vec::new()];
        let mut cores = Vec::new();
        let mut tiles = PIECE_TILES;
        let prepared = (|| -> Result<_> {
            let mut counts = None;
            for &odd in parities {
                lease.verify()?;
                let b = Bound {
                    p,
                    b: bindings,
                    odd,
                    id_lines: buf.ids.span().subspan(0, line_bytes(t))?,
                    prefill_commit,
                };
                let seq = b.lower_paired_steered(storage.span(), built.reach(p), steer)?;
                let curr = (seq.stock, seq.published.clone(), seq.commits);
                if counts.as_ref().is_some_and(|c| c != &curr) {
                    return Err("route offset drift".into());
                }
                counts = Some(curr);
                // TODO(proof #1217): stock positions are cleared and checked
                // before either parity can be selected or any kernel reaches hardware.
                let clear = vec![0; storage.bytes() as usize];
                s.upload(storage, &clear)?;
                if s.download(storage)? != clear {
                    return Err("route init drift".into());
                }
                let parts = &mut pairs[usize::from(odd)];
                cores.clear();
                for section in seq.split(p, built.apart())? {
                    lease.before_program()?;
                    let name = format!("T{t} odd={odd} part {}", parts.len());
                    let first = parts.len();
                    parts.extend(prepare_part(s, set, &section, &mut tiles, &name, t)?);
                    cores.resize(parts.len(), section.core);
                    for part in &parts[first..] {
                        check_plan(&part.program, section.layers > 0).map_err(|e| format!("{name}: {e}"))?;
                        s.verify_program(&part.program)?;
                    }
                }
            }
            let (_, published, commits) = counts.ok_or("no resident programs")?;
            Ok((published, commits))
        })();
        let (published, commits) = match prepared {
            Ok(value) => value,
            Err(e) => {
                let cleanup = super::cleanup::release_all(
                    pairs.into_iter().flatten().map(|part| part.program),
                    |p| s.release(p),
                );
                return super::cleanup::finish(Err(e), "release incomplete pair", cleanup);
            }
        };
        Ok(Self {
            plan: p,
            bindings,
            programs: pairs,
            cores,
            forms: Vec::new(),
            fronts: Vec::new(),
            from: behind(p).map_or(0, |_| p.groups_until()),
            storage,
            published,
            observer: None,
            widths: width,
            commits,
        })
    }
    /// Returns every program of the pair to the session (its route storage stays allocated).
    fn release(self, s: &mut DagSession) -> Result<()> {
        let [even, odd] = self.programs;
        let forms = self.forms.into_iter().flat_map(|form| form.cores).flatten();
        let fronts = self.fronts.into_iter().flat_map(Front::into_programs);
        super::cleanup::release_all(
            even.into_iter().chain(odd).chain(forms).map(|part| part.program).chain(fronts).chain(self.observer),
            |p| s.release(p),
        )
    }

    /// Prepares the attention cores of the even program once more for each of `reaches`, as long
    /// as there are command pages, and returns how many forms found room.
    // TODO(proof #1217): a form is added whole or not at all, and holds one part for every
    // core of the program, on the same buffers.
    fn add_forms(&mut self, s: &mut DagSession, code: &mut Code, lease: &Lease, buf: Buffers, lib: &Library, reaches: &[Reach]) -> Result<usize> {
        let p = self.plan;
        if reaches.is_empty() {
            // (a context of one chunk has no shorter form)
            return Ok(0);
        }
        if !self.programs[1].is_empty() || !self.cores.contains(&true) {
            return Err("attention forms belong to an even program with its cores cut out".into());
        }
        let bound = Bound {
            p,
            b: p.bind_on_chip(buf.model.span(), buf.scratch.span(), buf.sram.map(|b| b.span()))?,
            odd: false,
            id_lines: buf.ids.span().subspan(0, line_bytes(p.rows))?,
            prefill_commit: self.commits,
        };
        let steps = reaches.iter().map(|&reach| bound.lower_reach(self.storage.span(), reach)).collect::<Result<Vec<_>>>()?;
        let steps = steps.iter().map(|seq| Ok(seq.split(p, true)?.into_iter().filter(|part| part.core).collect())).collect::<Result<Vec<Vec<_>>>>()?;
        let ops = || steps.iter().flatten().flat_map(|part| part.ops);
        let mut auth = lib.authenticate(self.widths)?;
        auth.retain(|&name, _| ops().any(|op| matches!(op, Work::Kernel(k, ..) if k.file == name)));
        let layout = window::pack(ops(), &auth)?;
        let entries = window::entries(&layout, &auth)?;
        let set = match stage(s, code, lease, &auth, &entries) {
            Ok(set) => set,
            Err(e) if short_of_pages(&e.to_string()) => return Ok(0),
            Err(e) => return Err(e),
        };
        for (n, (&reach, step)) in reaches.iter().zip(&steps).enumerate() {
            let (mut cores, mut tiles) = (Vec::new(), PIECE_TILES);
            let name = format!("T{} {reach:?}", p.rows);
            let added = (|| -> Result<()> {
                for part in step {
                    lease.before_program()?;
                    cores.push(prepare_part(s, &set, part, &mut tiles, &name, p.rows)?);
                    for part in cores.last().into_iter().flatten() {
                        check_plan(&part.program, false).map_err(|e| format!("{name}: {e}"))?;
                        s.verify_program(&part.program)?;
                    }
                }
                if cores.len() != self.cores.chunk_by(PartialEq::eq).filter(|parts| parts[0]).count() {
                    return Err("an attention form with another number of cores".into());
                }
                Ok(())
            })();
            match added {
                Ok(()) => self.forms.push(Form { reach, cores }),
                Err(e) => {
                    let cleanup = super::cleanup::release_all(cores.into_iter().flatten().map(|part| part.program), |p| s.release(p));
                    return match super::cleanup::finish(Err(e), "release incomplete attention form", cleanup) {
                        Err(e) if short_of_pages(&e.to_string()) => Ok(n),
                        other => other,
                    };
                }
            }
        }
        Ok(reaches.len())
    }

    /// Prepares the step once more for the first `until` positions of the context, in both
    /// parities, and returns whether there was room for its commands and the code of its kernels.
    // TODO(proof #1217): a front is added whole or not at all, computes what the step of
    // the whole context does for every tile that ends inside it, and publishes its routes into
    // words of its own, which its own observer reads where the load has a `watch`.
    #[allow(clippy::too_many_arguments)]
    fn add_front(&mut self, s: &mut DagSession, code: &mut Code, lease: &Lease, buf: Buffers, lib: &Library, reach: Reach, watch: Option<&taps::Observation>, steer: Option<SteerBind>) -> Result<bool> {
        // ([`Self::serve_all`] cannot do without the same programs, so the want of a code window is only
        // passed over here)
        let made = if_room(self.step_to(s, code, lease, buf, lib, reach, steer, None))?.flatten();
        let Some(Made { programs, words, published }) = made else { return Ok(false) };
        match watch.map(|w| w.program(s, self.plan.rows, 1 + self.fronts.len(), words, &published)).transpose() {
            Ok(observer) => {
                self.fronts.push(Front { reach, programs, observer });
                Ok(true)
            }
            Err(e) => {
                let cleanup = super::cleanup::release_all(programs.into_iter().flatten().map(|part| part.program), |p| s.release(p));
                match super::cleanup::finish(Err(e), "release a front without its observer", cleanup) {
                    Err(e) if short_of_pages(&e.to_string()) => Ok(false),
                    other => other,
                }
            }
        }
    }

    /// Prepares the programs of the whole context again, in the pages of the ones there are, so that
    /// they serve every position. They write into the route words of those: the arena of the words gives nothing
    /// back, and what the front that found no room took may have been the last of it.
    // TODO(proof #1217): afterwards the pair serves every step inside the context, and its
    // observer reads the words these programs write, or the load fails.
    #[allow(clippy::too_many_arguments)]
    fn serve_all(&mut self, s: &mut DagSession, code: &mut Code, lease: &Lease, buf: Buffers, lib: &Library, watch: Option<&taps::Observation>, steer: Option<SteerBind>) -> Result<()> {
        if self.from == 0 {
            return Ok(());
        }
        let reach = Reach::whole(self.plan);
        let old = std::mem::take(&mut self.programs);
        let lens = old.each_ref().map(Vec::len);
        super::cleanup::release_all(old.into_iter().flatten().map(|part| part.program).chain(self.observer.take()), |p| s.release(p))?;
        let made = self.step_to(s, code, lease, buf, lib, reach, steer, Some(self.storage))?.ok_or("no command pages for the reply steps of the whole context")?;
        (self.programs, self.storage, self.published) = (made.programs, made.words, made.published);
        self.observer = watch.map(|w| w.program(s, self.plan.rows, 0, self.storage, &self.published)).transpose()?;
        if self.programs.each_ref().map(Vec::len) != lens {
            return Err("the steps of a context changed their programs".into());
        }
        self.from = 0;
        Ok(())
    }

    /// The programs of [`Self::add_front`] (`None`: no command pages or route words for them). `own`: the
    /// route words of a step that is prepared again.
    #[allow(clippy::too_many_arguments)]
    fn step_to(&self, s: &mut DagSession, code: &mut Code, lease: &Lease, buf: Buffers, lib: &Library, reach: Reach, steer: Option<SteerBind>, own: Option<ResidentBuffer>) -> Result<Option<Made>> {
        let p = self.plan;
        if self.cores.contains(&true) || !self.forms.is_empty() || p.prompt_only {
            return Err("a front belongs to a step in whole programs of both parities".into());
        }
        // (an arena without room for the route words refuses and stays as it is)
        let words = route_words(own, |b| b.bytes(), reach_route_bytes(p, reach)?, |bytes| s.alloc_compact_routes(bytes))?;
        let Some(storage) = words else { return Ok(None) };
        let clear = vec![0; storage.bytes() as usize];
        s.upload(storage, &clear)?;
        if s.download(storage)? != clear {
            return Err("route init drift".into());
        }
        let step = |odd| {
            Bound {
                p,
                b: p.bind_on_chip(buf.model.span(), buf.scratch.span(), buf.sram.map(|b| b.span()))?,
                odd,
                id_lines: buf.ids.span().subspan(0, line_bytes(p.rows))?,
                prefill_commit: self.commits,
            }
            .lower_paired_steered(storage.span(), reach, steer)
        };
        let steps = [step(false)?, step(true)?];
        if steps[0].published != steps[1].published || steps.iter().any(|seq| seq.commits != self.commits) {
            return Err("parity changes the schedule".into());
        }
        let auth = lib.authenticate(self.widths)?;
        let layout = window::pack(&steps[0].ops, &auth)?;
        let entries = window::entries(&layout, &auth)?;
        let mut programs = [Vec::new(), Vec::new()];
        let added = (|| -> Result<()> {
            let set = stage(s, code, lease, &auth, &entries)?;
            for (parity, seq) in steps.iter().enumerate() {
                for section in seq.sections(p)? {
                    lease.before_program()?;
                    let name = format!("T{} odd={parity} front {}", p.rows, reach.until);
                    let mut tiles = PIECE_TILES;
                    for part in prepare_part(s, &set, &section, &mut tiles, &name, p.rows)? {
                        let check = check_plan(&part.program, section.layers > 0).map_err(|e| format!("{name}: {e}"));
                        programs[parity].push(part);
                        check?;
                    }
                }
                for part in &programs[parity] {
                    s.verify_program(&part.program)?;
                }
            }
            Ok(())
        })();
        let Err(e) = added else {
            let [even, _] = steps;
            return Ok(Some(Made { programs, words: storage, published: even.published }));
        };
        let cleanup = super::cleanup::release_all(programs.into_iter().flatten().map(|part| part.program), |p| s.release(p));
        match super::cleanup::finish(Err(e), "release incomplete front", cleanup) {
            Err(e) if short_of_pages(&e.to_string()) => Ok(None),
            other => other.map(|()| None),
        }
    }

    /// The front that serves the step from `pos`: the shortest one it ends inside.
    fn front(&self, pos: usize) -> Option<&Front> {
        let own = |r: &Reach| serves(r.until, pos, self.plan.rows as usize) && (!r.behind || pos as u64 >= self.plan.groups_until());
        self.fronts.iter().filter(|f| own(&f.reach)).min_by_key(|f| f.reach.until)
    }

    /// The front up to `until` that this width gets next to those it has.
    fn front_to(&self, until: u64) -> Reach {
        front_to(until, self.plan.groups_until(), self.plan.rows, self.fronts.iter().map(|f| f.reach))
    }

    /// The program that shows the observatory the experts of the step from `pos`.
    // TODO(proof #1217): it reads the words that the parts [`Self::parts`] picks for `pos` wrote.
    fn observer(&self, pos: usize) -> Option<&PreparedDag> {
        self.front(pos).map_or(self.observer.as_ref(), |front| front.observer.as_ref())
    }

    /// The parts of a step of `t` rows from `pos` that reads the cache in place up to `edge`.
    // TODO(proof #1217): every part of the program runs once and in order, a core in the
    // shortest form that serves the step, all its parts of the one form.
    fn parts(&self, parity: usize, pos: usize, edge: usize) -> Result<Vec<&Part>> {
        if let Some(front) = self.front(pos) {
            return Ok(front.programs[parity].iter().collect());
        }
        if (pos as u64) < self.from {
            return Err(format!("no program of {} rows from position {pos}", self.plan.rows).into());
        }
        let form = self.form(pos, edge).filter(|_| parity == 0);
        Ok(with_cores(&self.programs[parity], &self.cores, form.map(|f| &f.cores[..])))
    }

    /// The form of the attention cores for a step from `pos` (`None`: the program's own).
    fn form(&self, pos: usize, edge: usize) -> Option<&Form> {
        let t = self.plan.rows as usize;
        self.forms
            .iter()
            .filter(|f| serves(f.reach.until, pos, t) && (!f.reach.in_place || serves(edge as u64, pos, t)))
            .min_by_key(|f| (!f.reach.in_place, f.reach.until))
    }

    /// The parts of core `n` alone, as [`Self::parts`] picks them for the even program.
    fn core(&self, n: usize, pos: usize, edge: usize) -> Result<&[Part]> {
        let own = || nth_core(&self.programs[0], &self.cores, n);
        let core = self.form(pos, edge).map_or_else(own, |f| f.cores.get(n).map(|core| &core[..]));
        Ok(core.ok_or("a step without this attention core")?)
    }
    fn verify(&self, s: &mut DagSession) -> Result<()> {
        let forms = self.forms.iter().flat_map(|form| form.cores.iter().flatten());
        let fronts = self.fronts.iter().flat_map(|front| front.programs.iter().flatten());
        for part in self.programs.iter().flatten().chain(forms).chain(fronts) {
            s.verify_program(&part.program)?;
        }
        for dag in self.observer.iter().chain(self.fronts.iter().filter_map(|front| front.observer.as_ref())) {
            s.verify_program(dag)?;
        }
        Ok(())
    }
}

/// The forms the wide tile `p` could still get beside its own program and the `loaded` ones.
// TODO(proof #1217): never one that is there already, and none for a context of one chunk.
fn shorter(p: &RowsPlan, commit: bool, positions: u64, loaded: usize) -> Vec<Reach> {
    // (the first of them is the pair's own where that reads in place)
    let own = usize::from(matches!(Cores::of(p, commit, positions), Cores::InPlace { .. }));
    in_place::reaches(p, positions).split_off(own + loaded)
}

/// The part of the model buffer behind the weights that the one-lane layout of `p` takes.
fn own_span(buf: Buffers, p: &RowsPlan) -> Result<Span> {
    Ok(buf.model.span().subspan(p.layout.weights, p.layout.own_bytes())?)
}

/// The instruction windows a session holds, by their bytes. Each takes 16 command pages for as long
/// as the session lives, and the forms of a step launch the same kernels. The windows a part had before it
/// found no room stay here too, for the parts behind it.
struct Code<W = StagedKernel>(Vec<(Vec<u8>, W)>);

impl Code {
    fn stage(&mut self, s: &mut DagSession, k: &Authenticated<'_>) -> Result<StagedKernel> {
        self.window(k.image(), || s.stage_kernel(k))
    }
}

impl<W: Copy> Code<W> {
    /// The window that holds `image`: the one there is, or the one that `stage` makes.
    // TODO(proof #1217): two kernels share a window exactly when their bytes are equal.
    fn window(&mut self, image: Vec<u8>, stage: impl FnOnce() -> Result<W>) -> Result<W> {
        if let Some((_, held)) = self.0.iter().find(|(bytes, _)| *bytes == image) {
            return Ok(*held);
        }
        let staged = stage()?;
        self.0.push((image, staged));
        Ok(staged)
    }
}

/// Stages every kernel of `auth`, those that share an instruction window once.
fn stage<'x>(s: &mut DagSession, code: &mut Code, lease: &Lease, auth: &'x Auth<'x>, entries: &'x BTreeMap<&'static str, (usize, Authenticated<'x>)>) -> Result<Active<'x>> {
    let mut set = Active::new();
    stage_into(&mut set, s, code, lease, auth, auth.iter(), entries)?;
    Ok(set)
}

/// [`stage`] for some of the kernels of a library.
fn stage_into<'x>(
    set: &mut Active<'x>,
    s: &mut DagSession,
    code: &mut Code,
    lease: &Lease,
    auth: &'x Auth<'x>,
    kernels: impl Iterator<Item = (&'x &'static str, &'x Authenticated<'x>)>,
    entries: &'x BTreeMap<&'static str, (usize, Authenticated<'x>)>,
) -> Result<()> {
    #[cfg(not(feature = "rapid-family"))]
    let _ = auth;
    let mut slots = BTreeMap::new();
    for (&name, k) in kernels {
        lease.before_program()?;
        let (handle, entry) = if let Some((index, entry)) = entries.get(name) {
            let handle = if let Some(&h) = slots.get(index) {
                h
            } else {
                let h = code.stage(s, entry)?;
                slots.insert(*index, h);
                h
            };
            (handle, entry)
        } else {
            (code.stage(s, k)?, k)
        };
        #[cfg(feature = "rapid-family")]
        set.insert(
            name,
            (handle, entry, auth.words.get(name).copied().flatten()),
        );
        #[cfg(not(feature = "rapid-family"))]
        set.insert(name, (handle, entry));
    }
    Ok(())
}

/// The `parts` of a program in order, with `form` in place of its cores, whose parts `core` marks.
// TODO(proof #1217): the parts that are no core's stay, and core n becomes form[n].
fn with_cores<'p, T>(parts: &'p [T], core: &[bool], form: Option<&'p [Vec<T>]>) -> Vec<&'p T> {
    let Some(form) = form else { return parts.iter().collect() };
    let (mut out, mut at, mut form) = (Vec::new(), 0, form.iter());
    for run in core.chunk_by(PartialEq::eq) {
        let own = &parts[at..at + run.len()];
        out.extend(if run[0] { form.next().map_or(own, |other| &other[..]) } else { own });
        at += run.len();
    }
    out
}

/// The parts of core `n`, of those of a program that `core` marks.
// TODO(proof #1217): the cores taken one by one are those `with_cores` replaces, in order.
fn nth_core<'p, T>(parts: &'p [T], core: &[bool], n: usize) -> Option<&'p [T]> {
    let mut at = 0;
    let runs = core.chunk_by(PartialEq::eq).map(|run| {
        at += run.len();
        (run[0], at - run.len()..at)
    });
    parts.get(runs.filter(|(core, _)| *core).nth(n)?.1)
}

/// Prepares one section of a `t`-row step, an attention core in as many programs as it takes.
fn prepare_part(s: &mut DagSession, set: &Active<'_>, section: &Section<'_>, tiles: &mut u32, name: &str, t: u64) -> Result<Vec<Part>> {
    section.in_pieces(
        s,
        tiles,
        |s, part| {
            let free = s.free_command_pages();
            let program = prepare(s, set, part).map_err(|e| format!("prepare {name} ({} nodes, {free} pages available): {e}", part.ops.len()))?;
            #[cfg(feature = "rapid-family")]
            crate::engine::rapid_family::remember(&program);
            Ok(Part { program, planned: Planned::of(t, part), names: if direct_trace::step_prof() { part.labels.to_vec() } else { vec![] } })
        },
        |s, parts| super::cleanup::release_all(parts.into_iter().map(|part| part.program), |p| s.release(p)),
    )
}

/// Prepares one section of a step as a program.
fn prepare(s: &mut DagSession, set: &Active<'_>, section: &Section<'_>) -> Result<PreparedDag> {
    let mandatory = section.controls();
    let nodes = |binder: &DagBinder<'_>| {
        let ops = section.ops.iter().zip(mandatory).enumerate();
        ops.map(|(i, (op, after))| Ok(Node { op: op.bind(binder, set).map_err(|e| format!("node {i}: {e}"))?, after })).collect::<Result<Vec<_>>>()
    };
    #[cfg(feature = "rapid-family")]
    use crate::engine::rapid_family::{record, Mode};
    let companions = section.pairs.clone();
    if !section.reuse.is_empty() {
        let reuse = &section.reuse;
        return s.prepare_tiled_windows_reusing(reuse, |binder| {
            let nodes = binder.with_tiled_reuse(nodes(binder)?, reuse).map_err(|e| format!("dependencies: {e}"))?;
            #[cfg(feature = "rapid-family")]
            let nodes = record(nodes, || Mode::Reusing(reuse.to_vec()));
            Ok(nodes)
        });
    }
    if companions.is_empty() {
        return s.prepare_tiled_mixed_pipeline(|binder| {
            let nodes = binder.with_tiled_dependencies(nodes(binder)?).map_err(|e| format!("dependencies: {e}"))?;
            #[cfg(feature = "rapid-family")]
            let nodes = record(nodes, || Mode::Tiled);
            Ok(nodes)
        });
    }
    s.prepare_parallel_gemms(|binder| {
        let nodes = binder.with_parallel_dependencies(nodes(binder)?, &companions).map_err(|e| format!("dependencies: {e}"))?;
        #[cfg(feature = "rapid-family")]
        let nodes = record(nodes, || Mode::Parallel(companions.clone()));
        Ok((nodes, companions))
    })
}

/// Whether a prepared section completes as planned: with routed products exactly where it holds
/// experts, and in windows the completion counter can tell apart.
fn check_plan(dag: &PreparedDag, experts: bool) -> Result<()> {
    let wins = dag.window_increments();
    if dag.uses_compact_mme() != experts
        || wins.is_empty()
        || wins.iter().any(|&n| n == 0 || n >= 128)
        || wins.iter().sum::<u32>() != dag.increments()
    {
        return Err(format!("unexpected completion plan: {wins:?}").into());
    }
    Ok(())
}

/// Device state for activation steering on Qwen4 Direct (1-lane and multi-lane).
pub(super) struct SteerDevice {
    pub(super) plan: crate::engine::direct_steer::SteerPlan,
    pub(super) buf: ResidentBuffer,
    pub(super) arena: SteerArena,
    pub(super) cached_doses: Vec<f32>,
    pub(super) cached_prefill: f32,
    pub(super) verify: bool,
    pub(super) verify_steps: u64,
    pub(super) verify_rows: u64,
    pub(super) verify_mismatches: u64,
}

impl SteerDevice {
    fn open_for(
        s: &mut DagSession,
        lease: &Lease,
        plan: &crate::engine::direct_steer::SteerPlan,
        max_rows: u64,
        slots: u32,
    ) -> Result<Self> {
        lease.verify()?;
        let total = SteerArena::total_bytes_for(max_rows, slots)?;
        let buf = s.alloc_hbm(total)?;
        let arena = SteerArena::cut_for(plan.layer, buf.span(), max_rows, slots)?;
        let trigger = &plan.steering.patch.layers[plan.steering.patch.trigger];
        let dir_bytes = crate::engine::direct_steer::direction_bytes(&trigger.dir.direction, STEER_HIDDEN)?;
        s.upload_range(buf, arena.dir.address() - buf.address(), &dir_bytes)?;
        let zero = crate::engine::direct_steer::dose_cell_bytes(0.0);
        for slot in 0..slots as usize {
            let cell = arena.lane_dose(slot)?;
            let off = cell.address() - buf.address();
            s.upload_range(buf, off, &zero)?;
            if s.download_range(buf, off, crate::engine::direct_steer::DOSE_CELL_BYTES)? != zero {
                return Err("Qwen4 Direct steering dose readback mismatch".into());
            }
        }
        if slots > 1 {
            let off = arena.prefill_dose.address() - buf.address();
            s.upload_range(buf, off, &zero)?;
            if s.download_range(buf, off, crate::engine::direct_steer::DOSE_CELL_BYTES)? != zero {
                return Err("Qwen4 Direct steering prefill dose readback mismatch".into());
            }
        }
        if s.download_range(buf, arena.dir.address() - buf.address(), STEER_DIR_BYTES)? != dir_bytes {
            return Err("Qwen4 Direct steering direction readback mismatch".into());
        }
        Ok(Self {
            plan: plan.clone(),
            buf,
            arena,
            cached_doses: vec![0.0; slots as usize],
            cached_prefill: 0.0,
            verify: crate::engine::direct_steer::verify_enabled(),
            verify_steps: 0,
            verify_rows: 0,
            verify_mismatches: 0,
        })
    }

    pub(super) fn set_dose(&mut self, s: &mut DagSession, lease: &Lease, dose: f32) -> Result<()> {
        self.set_lane_dose(s, lease, 0, dose)?;
        self.cached_prefill = dose;
        Ok(())
    }

    pub(super) fn set_lane_dose(&mut self, s: &mut DagSession, lease: &Lease, lane: usize, dose: f32) -> Result<()> {
        let slot = self.cached_doses.get_mut(lane).ok_or_else(|| format!("steering lane {lane} out of range"))?;
        if slot.to_bits() == dose.to_bits() {
            return Ok(());
        }
        // Invalidate before upload so a failed H2D never leaves a stale cached value.
        *slot = f32::NAN;
        lease.verify()?;
        let cell = self.arena.lane_dose(lane)?;
        let bytes = crate::engine::direct_steer::dose_cell_bytes(dose);
        let off = cell.address() - self.buf.address();
        s.upload_range(self.buf, off, &bytes)?;
        self.cached_doses[lane] = dose;
        if self.arena.slots == 1 {
            self.cached_prefill = dose;
        }
        Ok(())
    }

    pub(super) fn set_prefill_dose(&mut self, s: &mut DagSession, lease: &Lease, dose: f32) -> Result<()> {
        if self.arena.slots == 1 {
            return self.set_lane_dose(s, lease, 0, dose);
        }
        if self.cached_prefill.to_bits() == dose.to_bits() {
            return Ok(());
        }
        // Invalidate before upload so a failed H2D never leaves a stale cached value.
        self.cached_prefill = f32::NAN;
        lease.verify()?;
        let bytes = crate::engine::direct_steer::dose_cell_bytes(dose);
        let off = self.arena.prefill_dose.address() - self.buf.address();
        s.upload_range(self.buf, off, &bytes)?;
        self.cached_prefill = dose;
        Ok(())
    }

    pub(super) fn eval_auto(
        &self,
        s: &mut DagSession,
        lease: &Lease,
        reading: Option<usize>,
        rel_row: usize,
    ) -> Result<crate::engine::direct_steer::AutoVerdict> {
        lease.verify()?;
        let span = self.arena.row_span(rel_row as u64)?;
        let off = span.address() - self.buf.address();
        let row = s.download_range(self.buf, off, span.bytes())?;
        Ok(crate::engine::direct_steer::eval_prompt_verdict(
            &self.plan.steering.patch,
            reading,
            &row,
        )?)
    }

    pub(super) fn verify_rows(&mut self, s: &mut DagSession, lease: &Lease, buf: Buffers, r_out: Span, doses: &[f32]) -> Result<()> {
        if !self.verify || doses.is_empty() {
            return Ok(());
        }
        lease.verify()?;
        let len = (doses.len() as u64) * STEER_ROW_BYTES;
        let x_off = self.arena.input.address() - self.buf.address();
        let x = s.download_range(self.buf, x_off, len)?;
        let y = buf.read(s, r_out.subspan(0, len)?)?;
        let trigger = &self.plan.steering.patch.layers[self.plan.steering.patch.trigger];
        let label = format!("Qwen4 Direct layer {}", self.arena.layer);
        match crate::engine::direct_steer::verify_rows_exact(
            &label,
            &x,
            &y,
            STEER_HIDDEN as usize,
            &trigger.dir.direction,
            doses,
        ) {
            Ok(()) => {
                self.verify_steps += 1;
                self.verify_rows += doses.len() as u64;
                Ok(())
            }
            Err(e) => {
                self.verify_steps += 1;
                self.verify_rows += doses.len() as u64;
                self.verify_mismatches += 1;
                Err(e.into())
            }
        }
    }

    fn verify_step(&mut self, s: &mut DagSession, lease: &Lease, buf: Buffers, r_out: Span, rows: usize) -> Result<()> {
        if !self.verify || rows == 0 {
            return Ok(());
        }
        let doses = vec![self.cached_prefill; rows];
        self.verify_rows(s, lease, buf, r_out, &doses)
    }
}

impl Drop for SteerDevice {
    fn drop(&mut self) {
        if self.verify && self.verify_steps > 0 {
            eprintln!(
                "[gaudium] GAUDIUM_STEER_VERIFY: {} steps, {} rows, {} mismatches",
                self.verify_steps, self.verify_rows, self.verify_mismatches
            );
        }
    }
}

struct Session<'s, 'p> {
    live: &'s crate::live_report::LiveReporter,
    s: &'s mut DagSession,
    lease: &'s Lease,
    buf: Buffers,
    ple: &'s HostPle,
    pairs: Vec<Pair<'p>>,
    code: Code,
    shortlist: Option<super::super::shortlist::DeviceShortlist>,
    /// Optional single-lane activation steering state (`None` when `--steer` is off).
    steer: Option<SteerDevice>,
    /// What the target's and the drafter's programs report, for the observatory of one lane. (`None`: they are
    /// counted for whoever asks, [`direct_trace::tally`].)
    counters: Option<[Reports; 2]>,
    /// What shows the experts of reply steps to the observatory, where a load has it.
    watch: Option<taps::Observation>,
    /// Set when the prompt widths hold only their even programs.
    settle: Option<settle::Settle>,
    /// Several wide tiles in one pass, where the load has room for it.
    block: Option<block::Block>,
    /// The other cards that read this load's prompt blocks with it.
    rotate: Option<crate::engine::multi_card::relay::Relay>,
    /// Embedding rows of the next prompt tile, read during the last one.
    ahead: Option<PleAhead>,
    /// Positions the prompt tiles read in place ([`in_place::positions`]; 0: none).
    in_place: usize,
    /// Whether every prompt width above 8 rows has the program that does.
    near: bool,
    /// Whether the workspace of the steps is free for the picture encoder.
    room: Room,
    /// What earlier requests left in the K/V rows.
    old_rows: old_rows::OldRows,
    /// Where the narrow steps put the values they copied (`None`: none takes groups).
    values: Option<groups::Values>,
    /// The rows of the last step of one lane whose scores are known not to be finite.
    not_finite: Vec<usize>,
}
fn control(value: usize) -> Result<[u8; 4]> {
    Ok(i32::try_from(value)?.to_le_bytes())
}
/// `tokens`, one a cache line, as the embedding gathers of a step above one row read them.
fn token_lines(tokens: &[i32]) -> Vec<u8> {
    let mut lines = vec![0; tokens.len() * CACHE_LINE as usize];
    for (line, id) in lines.chunks_exact_mut(CACHE_LINE as usize).zip(tokens) {
        line[..4].copy_from_slice(&id.to_le_bytes());
    }
    lines
}
/// [`token_lines`] of a step that lanes share. `live`: the rows whose result somebody reads; the others
/// follow their experts ([`direct_experts::routes_from`]).
fn shared_lines(tokens: &[i32], live: &[bool]) -> Vec<u8> {
    let mut lines = token_lines(tokens);
    for (line, from) in lines.chunks_exact_mut(CACHE_LINE as usize).zip(direct_experts::routes_from(live)) {
        line[4..8].copy_from_slice(&from.to_le_bytes());
    }
    lines
}
/// Runs a part of a prompt or verify step, timed or not, and checks its report ([`Planned::check`]).
fn launch(
    s: &mut DagSession,
    lease: &Lease,
    counters: &mut Option<[Reports; 2]>,
    part: &Part,
    used: usize,
    marked: &mut Option<direct_trace::Marked>,
) -> Result<()> {
    let r = match marked {
        Some(marked) => marked.run_ops(s, "verify step", &part.names, &part.program)?,
        #[cfg(feature = "rapid-family")]
        None => crate::engine::rapid_family::submit(s, &part.program)?,
        #[cfg(not(feature = "rapid-family"))]
        None => s.run(&part.program)?,
    };
    part.planned.check(used, &r)?;
    direct_trace::tally(counters, &r, false);
    Ok(lease.verify()?)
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
    /// The drafter and the picks still read what the step left in its workspace: nobody else works
    /// there while the reply lasts.
    running: Running,
}
#[derive(Clone)]
struct Lane {
    limit: usize,
    pos: usize,
    odd: bool,
    prev: usize,
    slot: usize,
    /// Last control word uploaded to device `sp_rp_first` (`Some(0)` immediately after reset).
    device_rp_first: Option<i32>,
    /// Prompt tiles that end at or before this position read the cache in place.
    edge: usize,
    /// The pictures of the lane's request.
    pictures: Option<std::sync::Arc<placed::Pictures>>,
    ctx: PleContext,
}
impl Lane {
    fn new(s: &Session<'_, '_>) -> Self {
        Self::with_limit(&s.ple.cfg, s.pairs[0].plan.max_ctx as usize)
    }
    fn with_limit(cfg: &crate::engine::qwen4_ple::PleConfig, limit: usize) -> Self {
        Self {
            limit,
            pos: 0, odd: false, prev: 1, slot: 0,
            device_rp_first: Some(0), edge: 0, pictures: None,
            ctx: PleContext::new(cfg),
        }
    }

    /// Whether the lane is where a reset lane is, apart from its cursor: a prompt tile above 64
    /// rows starts there.
    fn settled(&self) -> bool {
        !self.odd && self.slot == 0
    }

    // TODO(proof #1217): only committed inputs advance PLE and
    // cursor. The previous step's row, never the proposal width, selects conv/PLE state.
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
/// Whether a program for the first `until` positions may run `t` rows from `pos`: it reads no key
/// and writes no score past `until`.
// TODO(proof #1217): no program runs a step that ends past its limit, and the program of
// the whole context serves every step inside the context.
fn serves(until: u64, pos: usize, t: usize) -> bool {
    pos.checked_add(t).is_some_and(|end| end as u64 <= until)
}

/// Build the per-row `live` mask for a shared multi-lane step of width `t` per seat:
/// `used` active rows (`0..used`) per active lane are `true`; parked seats (`used == 0`) and
/// trailing unused rows (`used..t`) are `false`.
pub(super) fn shared_live_mask(used_per_seat: impl IntoIterator<Item = usize>, t: usize) -> Vec<bool> {
    used_per_seat
        .into_iter()
        .flat_map(|used| (0..t).map(move |row| row < used))
        .collect()
}

/// Inspect every `pick == 0` row matching `of` and return the indices of rows with non-finite
/// logits (NaN or +/-Inf). Rows where `full_row(row)` holds are read across their full `2 * VOCAB`
/// BF16 span; other rows (parked/idle slots and trailing unused rows) are read across only their
/// first `CACHE_LINE` bytes.
// TODO(proof #1217): when on-card argmax returns 0 (`NO_PICK`), every row matching `of`
// is inspected — full `2 * VOCAB` bytes when `full_row(row)` holds (catching partial non-finite
// rows on active requests) and the first `CACHE_LINE` bytes otherwise (catching non-finite values
// copied into `Values` by parked/idle/unused rows without a 500 KiB read per healthy idle slot).
pub(super) fn scan_not_finite_rows(
    tokens: &[i32],
    logits: Span,
    of: impl Fn(usize) -> bool,
    full_row: impl Fn(usize) -> bool,
    mut read: impl FnMut(Span) -> Result<Vec<u8>>,
) -> Result<Vec<usize>> {
    let bytes = 2 * VOCAB as u64;
    if logits.bytes() != bytes * tokens.len() as u64 {
        return Err("scores of other rows".into());
    }
    let mut rows = Vec::new();
    for row in old_rows::asked(tokens).filter(|&row| of(row)) {
        // Active rows read the full `2 * VOCAB` span so a partially non-finite row (finite first
        // cache line, NaN/Inf later) is always detected. Parked/idle/unused rows only need the
        // first `CACHE_LINE` because a non-finite K/V value copied into `Values` makes every score
        // of its row non-finite.
        let len = if full_row(row) { bytes } else { CACHE_LINE };
        let sample = read(logits.subspan(row as u64 * bytes, len)?)?;
        if super::super::finite(&[&sample]).is_err() {
            rows.push(row);
        }
    }
    Ok(rows)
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
        if let Some(sl) = &self.shortlist {
            sl.verify(self.s)?;
        }
        if let Some(settle) = &self.settle {
            settle.verify(self.s)?;
        }
        if let Some(block) = &self.block {
            block.verify(self.s)?;
        }
        if let Some(values) = &self.values {
            values.verify(self.s)?;
        }
        Ok(())
    }
    /// Something else than a step works in the scratch, or a request begins.
    fn soil(&mut self) {
        if let Some(values) = &mut self.values {
            values.soil();
        }
    }
    /// After a full prompt tile of `t` rows: the lane goes on even at slot 0, when the prompt
    /// widths hold only their even programs. A tile of a width with both stays as it is.
    fn settle(&mut self, l: &mut Lane, t: usize) -> Result<()> {
        // (a block leaves what the last of its tiles leaves)
        let last = self.block.as_ref().filter(|b| b.rows == t).map_or(t, |b| b.part);
        match &self.settle {
            Some(settle) if settle.covers(last) => settle.tile(self.s, l, t, last),
            _ => Ok(()),
        }
    }
    /// The rows for which `of` holds and whose scores are not finite, of a step that is over. `tokens`: what
    /// the card picked behind each of its rows. `logits`: their scores, one row behind the other.
    /// Rows where `full_row` holds are read across all `VOCAB` logits; other rows are checked via
    /// their first `CACHE_LINE` bytes.
    // TODO(proof #1217): every row is looked at whose copies the next step may find in the
    // place of the values: of a step of up to 8 rows a lane all, whoever asked for them (full
    // `2 * VOCAB` for `live` active-request rows; first `CACHE_LINE` for parked/idle/unused rows).
    fn not_finite(
        &mut self,
        tokens: &[i32],
        logits: Span,
        of: impl Fn(usize) -> bool,
        full_row: impl Fn(usize) -> bool,
    ) -> Result<Vec<usize>> {
        let (buf, s) = (&mut self.buf, &mut *self.s);
        let rows = scan_not_finite_rows(tokens, logits, of, full_row, |span| buf.read(s, span))?;
        if let Some(values) = &mut self.values {
            values.read(rows.is_empty());
        }
        Ok(rows)
    }
    fn step(&mut self, l: &mut Lane, input: &[i32]) -> Result<Reply> {
        self.step_with(l, input, None, None)
    }
    /// One step of `input`. The first `valid` rows of a prompt tile are the prompt's, and `next` is the
    /// tile expected after it: its embedding rows are read while the card works.
    fn step_with(&mut self, l: &mut Lane, input: &[i32], valid: Option<usize>, next: Option<Vec<i32>>) -> Result<Reply> {
        self.lease.verify()?;
        if crate::signals::term_requested() {
            return Err(STOPPED_BETWEEN_PROGRAMS.into());
        }
        let running = self.room.step();
        let t = input.len();
        if l.odd && self.pairs.iter().any(|p| p.plan.rows == t as u64 && p.programs[1].is_empty()) {
            self.settle.as_ref().ok_or("an odd lane on an even-only width")?.turn(self.s, l)?;
        }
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
        // TODO(proof #1217): nothing reads the state of the recurrence between a wide tile
        // and the copy of it.
        if l.prev as u64 > RING && !l.settled() {
            return Err("a wide prompt tile whose states were not copied".into());
        }
        let wide = pair.plan.prompt_only;
        // TODO(proof #1217): a prompt-only tile starts at slot 0, and all of its rows are
        // prompt rows.
        if wide && (!l.settled() || valid != Some(t)) {
            return Err("a wide prompt tile starts from a settled even state".into());
        }
        if valid == Some(0) {
            return Err("a prompt tile without a prompt row".into());
        }
        replay::chunk_step(l.pos, t, valid.unwrap_or(0))?;
        let rp_word = if wide { 0 } else { replay::encode_rp_control(valid.unwrap_or(0), t)? };
        let span = |n: &str| pair.bindings.tensor(n, l.odd);
        let start = self.counters.map(|_| Instant::now());
        let table = &self.ple.tables[0].1;
        let ahead = self.ahead.take().and_then(|a| a.matching(&l.ctx, input));
        let ple = match ahead {
            Some(rows) => rows,
            None => {
                let mut rows = vec![0; 4096 * t];
                if cfg!(feature = "q4-direct-single") && valid.is_some() && t <= 64 {
                    // Avoid spawning a worker per group of 16 embedding rows on short prompts.
                    table.lookup_with_worker_limit(&l.ctx, input, &mut rows, 8)?;
                } else {
                    table.lookup_bf16_bytes(&l.ctx, input, &mut rows)?;
                }
                rows
            }
        };
        super::super::finite(&[&ple])?;
        let prepared = start.map(|_| Instant::now());
        // TODO(proof #1217): the embedding rows are the one part of its scratch a step reads
        // before it writes it, and a step of another width writes over them (`super::audit`): no
        // step of another width runs between this upload and the step.
        self.buf.put(self.s, span("L1_ple_emb")?, &ple)?;
        let mut placed = placed::Placed::default();
        let (rows, way) = placed.tile(l.pictures.as_deref(), pair.plan.max_ctx, l.pos, input)?;
        placed.write(self.s, self.buf, &pair.bindings, pair.plan.max_ctx)?;
        if t > 1 {
            self.s.upload_range(self.buf.ids, 0, &token_lines(&rows))?;
        }
        if !wide {
            // (a step of one row looks its token up here; a wider one compares its tokens with these)
            self.buf.put(self.s, span("ids")?, &ids(if t == 1 { &rows } else { input }))?;
        }
        self.buf.put(self.s, pair.bindings.cursor("cursor", l.odd)?, &placed::cursor(l.pos, way)?)?;
        self.buf.put(self.s, span(if wide { "zero_slot" } else { "a_in" })?, &control(l.slot)?)?;
        if !wide && l.device_rp_first != Some(rp_word) {
            self.buf
                .put(self.s, span("sp_rp_first")?, &rp_word.to_le_bytes())?;
            l.device_rp_first = Some(rp_word);
        }
        self.lease.verify()?;
        let uploaded = prepared.map(|_| Instant::now());
        let parity = usize::from(l.odd);
        self.old_rows.step();
        if let Some(values) = &mut self.values {
            values.before(self.s, pair.plan, self.room.loans())?;
        }
        let active_rows = valid.unwrap_or(t);
        // TODO(proof #1217): the reader ends inside the step, also when a program fails.
        let (done, ahead) = crate::threads::scope(|scope| {
            let reader = next.map(|tokens| {
                let mut ctx = l.ctx.clone();
                ctx.advance(&input[..valid.unwrap_or(t)]);
                scope.spawn(move || PleAhead::read(table, ctx, tokens))
            });
            let done = (|| -> Result<()> {
                let mut marked = (t <= 8).then(direct_trace::mark_step).flatten();
                for part in pair.parts(parity, l.pos, l.edge)? {
                    launch(self.s, self.lease, &mut self.counters, part, active_rows, &mut marked)?;
                }
                marked.into_iter().for_each(|m| m.finish(&format!("a lane's own step of {t} rows")));
                Ok(())
            })();
            (done, reader.and_then(|r| crate::threads::wait(r).ok()).flatten())
        })?;
        done?;
        self.ahead = ahead;
        if let Some(st) = self.steer.as_mut().filter(|st| st.verify && (valid.is_some() || st.arena.slots == 1)) {
            let layer_name = format!("L{}_R_out", st.arena.layer);
            let preserved = (!pair.plan.prompt_only && !pair.plan.striped_indexer)
                || crate::engine::qwen4::graphs::Q4_DRAFT_TAPS.contains(&layer_name.as_str());
            if preserved {
                let r_out = pair.bindings.tensor(&layer_name, l.odd)?;
                st.verify_step(self.s, self.lease, self.buf, r_out, active_rows)?;
            }
        }
        let readback = uploaded.map(|_| Instant::now());
        // TODO(proof #1217): a tile without a vocabulary product never holds the prompt's
        // last row, so no caller uses its tokens.
        let tokens = if wide { vec![0; t] } else { words(&self.buf.read(self.s, span("tokens")?)?)? };
        if tokens.len() != t || tokens.iter().any(|x| !(0..248320).contains(x)) {
            return Err(format!("invalid row readout {tokens:?}").into());
        }
        self.not_finite.clear();
        if !wide {
            // (behind the prompt only the last row is asked: a state that is not finite reaches it)
            let read = |row: usize| t <= 8 || row + 1 == t || valid.is_none_or(|n| row < n);
            self.not_finite = self.not_finite(&tokens, span("logits")?, read, |_| true)?;
            self.old_rows.read(self.not_finite.is_empty());
        }
        let count = 1 + tokens
            .iter()
            .zip(&input[1..])
            .take_while(|(a, b)| a == b)
            .count();
        if let (Some([stats, _]), Some(start), Some(prepared), Some(uploaded), Some(readback)) =
            (&mut self.counters, start, prepared, uploaded, readback)
        {
            stats.prepare += prepared - start;
            stats.upload += uploaded - prepared;
            stats.readout += readback.elapsed();
        }
        Ok(Reply { tokens, count, repicked: false, running })
    }
}

/// A line for every prompt width of `asked` that `plans` lack though they hold no wider one of its
/// tier, and one for a tile in the smaller workspace. `refused` is what a load with a width would
/// have planned.
// TODO(proof #1217): every width asked for is in the plans, narrower than one of its tier
// that is, or named here.
fn left_out(asked: &[&[u64]], plans: &[RowsPlan], refused: &BTreeMap<u64, u64>, ctx: u64, limit: u64) -> Vec<String> {
    let gib = |bytes: u64| bytes as f64 / f64::from(1 << 30);
    let taken = |t: &u64| plans.iter().any(|p| p.rows == *t);
    let missing = asked.iter().flat_map(|tier| tier.iter().take_while(|t| !taken(t)));
    let mut lines: Vec<_> = missing
        .map(|t| match refused.get(t) {
            Some(&need) => format!(
                "T{t} prompt tiles at a context of {ctx}: a load with their workspace takes {:.2} GiB of HBM, {:.2} GiB may be planned, left out",
                gib(need),
                gib(limit)
            ),
            None => format!("T{t} prompt tiles at a context of {ctx}: no room for their index product or route words, left out"),
        })
        .collect();
    lines.extend(plans.iter().filter(|p| p.packed).map(|p| {
        format!("T{} prompt tiles at a context of {ctx}: attention in one more program a layer, for a workspace of {:.2} GiB", p.rows, gib(p.scratch_bytes))
    }));
    lines
}

impl Session<'_, '_> {
    /// One step of `pair`, whose slots have `t` rows each: the card's greedy token behind every row of
    /// a lane, and none of a parked slot, which writes its rows where `seats` has it, or before the end
    /// of the context; and the step, which lasts until its rows are read.
    // TODO(proof #1217): every lane reads and writes the side of `odd`, every row ends inside
    // its lane's context, and the step commits nothing: `Lane::advance` does.
    fn step_shared(&mut self, pair: &Pair<'_>, seats: &mut [Seat<'_>], t: usize, odd: bool) -> Result<(Vec<Vec<i32>>, Running)> {
        self.lease.verify()?;
        if crate::signals::term_requested() {
            return Err(STOPPED_BETWEEN_PROGRAMS.into());
        }
        if t == 0 || seats.len() * t != pair.plan.rows as usize {
            return Err("lanes that cannot share a step".into());
        }
        let running = self.room.step();
        let table = &self.ple.tables[0].1;
        table.request(seats.iter().filter_map(|seat| match seat {
            Seat::Lane(l, input, used) => Some((&l.ctx, &input[..(*used).min(input.len())])),
            Seat::Parked(_) => None,
        }));
        let mut ple = vec![0; 4096 * seats.len() * t];
        let mut tokens = Vec::with_capacity(seats.len() * t);
        let mut placed = placed::Placed::default();
        let (mut looked_up, mut ways) = (Vec::with_capacity(seats.len() * t), Vec::with_capacity(seats.len()));
        let live = shared_live_mask(
            seats.iter().map(|seat| match seat {
                Seat::Lane(_, _, used) => *used,
                Seat::Parked(_) => 0,
            }),
            t,
        );
        for (seat, rows) in seats.iter().zip(ple.chunks_exact_mut(4096 * t)) {
            let Seat::Lane(l, input, used) = seat else {
                tokens.resize(tokens.len() + t, 0);
                looked_up.resize(tokens.len(), 0);
                ways.push(0);
                continue;
            };
            if input.len() != t
                || !(1..=t).contains(used)
                || l.odd != odd
                || input.iter().any(|i| !(0..VOCAB as i32).contains(i))
                || l.slot >= l.prev
                || l.limit as u64 != pair.plan.max_ctx
                || l.pos.checked_add(t).is_none_or(|end| end > l.limit)
            {
                return Err("invalid state cursor or token".into());
            }
            replay::chunk_step(l.pos, t, 0)?;
            table.lookup_bf16_bytes(&l.ctx, &input[..*used], &mut rows[..4096 * used])?;
            tokens.extend_from_slice(input);
            let (rows, way) = placed.tile(l.pictures.as_deref(), pair.plan.max_ctx, l.pos, input)?;
            looked_up.extend_from_slice(&rows);
            ways.push(way);
        }
        super::super::finite(&[&ple])?;
        let span = |name: &str| pair.bindings.tensor(name, odd);
        self.buf.put(self.s, span("L1_ple_emb")?, &ple)?;
        placed.write(self.s, self.buf, &pair.bindings, pair.plan.max_ctx)?;
        self.s.upload_range(self.buf.ids, 0, &shared_lines(&looked_up, &live))?;
        // (a slot that no lane has is no part of the step)
        for (j, seat) in seats.iter_mut().enumerate().take(pair.plan.lanes() as usize) {
            let own = |name: &str| span(&format!("s{j}_{name}"));
            // TODO(proof #1217): a parked slot's rows end inside the context, before the last
            // 64 of which a request may go on, and it replays nothing.
            let (pos, slot) = match seat {
                Seat::Lane(l, ..) => (l.pos, l.slot),
                Seat::Parked(row) => ((*row).min(pair.plan.max_ctx as usize - t), 0),
            };
            self.buf.put(self.s, own("ids")?, &ids(&tokens[j * t..(j + 1) * t]))?;
            self.buf.put(self.s, pair.bindings.cursor(&format!("s{j}_cursor"), odd)?, &placed::cursor(pos, ways[j])?)?;
            self.buf.put(self.s, own("a_in")?, &control(slot)?)?;
            let word = replay::encode_rp_control(0, t)?;
            match seat {
                Seat::Lane(l, ..) if l.device_rp_first == Some(word) => continue,
                Seat::Lane(l, ..) => l.device_rp_first = Some(word),
                Seat::Parked(_) => {}
            }
            self.buf.put(self.s, own("rp_first")?, &word.to_le_bytes())?;
        }
        self.lease.verify()?;
        if let Some(values) = &mut self.values {
            values.before(self.s, pair.plan, self.room.loans())?;
        }
        let mut marked = direct_trace::mark_step();
        for part in &pair.programs[usize::from(odd)] {
            launch(self.s, self.lease, &mut self.counters, part, seats.len() * t, &mut marked)?;
        }
        marked.into_iter().for_each(|m| m.finish(&format!("a step of {} lanes of {t} rows", seats.len())));
        if let Some(st) = self.steer.as_mut().filter(|st| st.verify) {
            let layer_name = format!("L{}_R_out", st.arena.layer);
            let preserved = !pair.plan.striped_indexer
                || crate::engine::qwen4::graphs::Q4_DRAFT_TAPS.contains(&layer_name.as_str());
            if preserved {
                let r_out = pair.bindings.tensor(&layer_name, odd)?;
                let doses: Vec<f32> = (0..seats.len())
                    .flat_map(|j| std::iter::repeat_n(st.cached_doses.get(j).copied().unwrap_or(0.0), t))
                    .collect();
                st.verify_rows(self.s, self.lease, self.buf, r_out, &doses)?;
            }
        }
        let lines = words(&self.buf.read(self.s, pair.bindings.lane_tokens()?)?)?;
        let all: Vec<i32> = lines.chunks_exact(CACHE_LINE as usize / 4).flat_map(|line| &line[..t.min(line.len())]).copied().collect();
        // TODO(proof #1217): what a slot without a lane has among the tokens and scores is of no
        // step, and nothing looks at it.
        let used = pair.plan.lanes() as usize * t;
        if all.len() != seats.len() * t || all[..used].iter().any(|x| !(0..VOCAB as i32).contains(x)) {
            return Err(format!("invalid row readout {all:?}").into());
        }
        // (a slot without a lane has no scores)
        // Check every `pick == 0` row so a non-finite copy into `Values` on a parked slot or
        // trailing unused row still soils `Values` and spoils its lane: read the full `2 * VOCAB`
        // row for `live` active-request rows and only the first `CACHE_LINE` (128 B) for
        // parked/unused rows.
        // TODO(proof #1217): every row of `step_shared` is checked on `pick == 0` so
        // `Values` stays finite, with full-row reads restricted to `live` active-request rows.
        self.not_finite = self.not_finite(&all, span("logits")?, |row| row < used, |row| {
            live.get(row).copied().unwrap_or(false)
        })?;
        let picks = seats.iter().zip(all.chunks_exact(t)).map(|(seat, own)| if matches!(seat, Seat::Parked(_)) { vec![] } else { own.to_vec() });
        Ok((picks.collect(), running))
    }
}

/// What a slot of a step that lanes share works on.
enum Seat<'l> {
    /// A lane, the tokens it reads, and how many of them, from the first, it wants the result of.
    Lane(&'l mut Lane, &'l [i32], usize),
    /// Nothing: its rows go behind this one, which a request may go on from.
    Parked(usize),
}

/// The widths of a one-lane load and its command arena, by what fits.
struct Chosen {
    plans: Vec<RowsPlan>,
    prefill_commit: bool,
    arena: u64,
    /// The workspace in which the narrow steps add rows in the order of the cache ([`ordered_scratch`];
    /// 0: the card has no room for it).
    room: u64,
}

impl Chosen {
    /// `planned`: what a load with these widths, this arena and at least this workspace takes of the
    /// card, of which `limit` may be planned. `commit`: whether prompt tiles may commit their rows.
    fn of(spec: &ModelSpec, max_ctx: u64, commit: bool, batch: Option<WidePrompt>, limit: u64, planned: impl Fn(&[RowsPlan], u64, u64) -> Result<u64>) -> Result<Self> {
        // Every context reads its prompt on the single-lane prompt layout: K and V gathers in
        // the step's own workspace, the indexer striped where a product would overflow one
        // completion window. The verify widths always load; the 32-row prompt width joins them
        // where its plan still fits, then the 64-row one.
        let mut widths = Widths::new(spec, max_ctx)?;
        // JSONL keeps its documented tile limit. It uses the same order and
        // scratch decision as a server, irrespective of its prompt widths.
        let wide = commit && super::super::wide_prompt::reads_wide(spec) && batch != Some(WidePrompt::Off);
        let requested = batch.and_then(WidePrompt::rows);
        // (what a load with room for everything asks for, side by side)
        let extra: &[u64] = match (wide, batch) {
            (false, _) => &[],
            (true, Some(WidePrompt::Rows128)) => &[128],
            (true, Some(WidePrompt::Rows256)) => &[256, 128],
            _ => &[512, 128],
        };
        let likely = [1, 2, 4, 8, 32, 64].into_iter().chain(extra.iter().copied());
        widths.ahead(&likely.map(|t| (t, false)).collect::<Vec<_>>())?;
        let mut plans = [1, 2, 4, 8].into_iter().map(|t| widths.plan((t, false))).collect::<std::result::Result<Vec<_>, _>>()?;
        // The order in which rows are added decides the last bits of a reply, a prompt tile only how fast
        // it is read: room for the first comes before the tiles.
        // TODO(proof #1217): it never makes a load fail that fits without it.
        let ordered = ordered_scratch(&mut plans, None)?;
        let room = if planned(&plans, ARENAS[1], ordered)? <= limit { ordered } else { 0 };
        let planned = |plans: &[RowsPlan], arena| planned(plans, arena, room);
        // (what a load with each width that did not fit would take, the least of its forms)
        let refused = std::cell::RefCell::new(BTreeMap::new());
        let fits = |arena| {
            let (refused, planned) = (&refused, &planned);
            move |plans: &[RowsPlan]| {
                let planned = planned(plans, arena)?;
                if planned > limit {
                    let rows = plans.last().map_or(0, |p| p.rows);
                    refused.borrow_mut().entry(rows).and_modify(|least: &mut u64| *least = planned.min(*least)).or_insert(planned);
                }
                Ok(planned <= limit)
            }
        };
        let mut asked: Vec<&[u64]> = vec![&[32], &[64]];
        widen(&mut widths, &mut plans, &asked, fits(ARENAS[1]))?;
        let widest = plans.iter().map(|p| p.rows).max().ok_or("missing target widths")?;
        let prefill_commit = commit && prompt_only(widest);
        if prefill_commit && widest == 64 && wide {
            // A wider committed tile, where its workspace fits beside everything else and the
            // command arena its programs need.
            asked.push(requested.as_ref().map_or(&[512, 256, 128][..], std::slice::from_ref));
            widen(&mut widths, &mut plans, &asked[2..], fits(ARENAS[0]))?;
            // Behind the last wide tile up to seven of 64 rows remain, whose recurrence walks row by
            // row. Tiles of 128 rows take most of them with the matrix products of the wide ones.
            // (behind the widest in the list: the prompt block is made of the first wide one)
            if plans.iter().any(|p| p.rows > 128) {
                asked.push(&[128]);
                widen(&mut widths, &mut plans, &asked[3..], fits(ARENAS[0]))?;
            }
        }
        if let Some(t) = requested {
            if !plans.iter().any(|p| p.rows == t) {
                return Err(format!("requested Qwen4 prompt tile of {t} rows requires committed prefill and room for its workspace").into());
            }
        }
        for line in left_out(&asked, &plans, &refused.borrow(), max_ctx, limit) {
            eprintln!("[gaudium] Qwen4 Direct {line}");
        }
        // (the whole load with one kept position, as the widths: more positions give way to it)
        let arena = command_arena(prompt_only(widest), limit, |arena| planned(&plans, arena))?;
        Ok(Self { plans, prefill_commit, arena, room })
    }
}

/// Host plans are immutable. All widths must use the same checkpoint
/// layout before the owner is allowed to open the card.
pub(in crate::engine::qwen4::direct) struct Setup {
    plans: Vec<RowsPlan>,
    libraries: Vec<Library>,
    draft: Option<speculate::Plans>,
    shortlist: Option<super::super::shortlist::Objects>,
    scratch: u64,
    prefill_commit: bool,
    /// Positions whose rows every step adds in the order of the cache ([`in_place::positions`]; 0: none).
    in_place: u64,
    /// The least workspace of a one-lane load, whatever its widths take.
    room: u64,
    /// Several wide tiles in one pass ([`block`]).
    block: Option<block::Objects>,
    /// Kept prompt positions and their bytes each, and what parks beside them.
    kept: [u64; 2],
    parked: kept::Parked,
    /// Several lanes, with the kernels of each of their steps ([`lanes::LanePlan::steps`]; `None`: one lane).
    lanes: Option<(lanes::LanePlan, Vec<Library>)>,
    /// Max rows and dose slots allocated for steering (`(0, 0)` when `--steer` is off).
    steer_rows: u64,
    steer_slots: u32,
    pub(in crate::engine::qwen4::direct) config: DagConfig,
    pub(in crate::engine::qwen4::direct) report: MemReport,
}
impl Setup {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::qwen4::direct) fn build(
        spec: &ModelSpec,
        pins: &Path,
        dir: Option<&Path>,
        max_ctx: u64,
        taps: Option<&DirectPlan>,
        site: Option<&Site>,
        slots: u64,
        parked: kept::Parked,
        steer: Option<&crate::engine::direct_steer::SteerPlan>,
        batch: Option<WidePrompt>,
    ) -> Result<Self> {
        Self::build_within(hbm_limit()?, spec, pins, dir, max_ctx, taps, site, slots, parked, steer, batch)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::qwen4::direct) fn build_within(
        limit: u64,
        spec: &ModelSpec,
        pins: &Path,
        dir: Option<&Path>,
        max_ctx: u64,
        taps: Option<&DirectPlan>,
        site: Option<&Site>,
        slots: u64,
        parked: kept::Parked,
        steer: Option<&crate::engine::direct_steer::SteerPlan>,
        batch: Option<WidePrompt>,
    ) -> Result<Self> {
        let steer_layer = steer.map(|s| s.layer);
        let steer_slots = u32::from(steer.is_some());
        let steer_max = |plans: &[RowsPlan], blk: Option<&block::Objects>| -> u64 {
            if steer.is_none() {
                0
            } else {
                blk.map_or_else(
                    || plans.iter().map(|p| p.rows).max().unwrap_or(RING),
                    block::Objects::rows,
                )
            }
        };
        // One kept prompt position counts here: further ones never cost a prompt width, the
        // default count shrinks to what is left (`direct_prefix::fit_kept`).
        let memory = |plans: &[RowsPlan], slots, arena, room, srows| {
            Memory::of(spec, pins, dir, plans, taps, site, slots, Default::default(), arena, None, room, (srows, steer_slots))
        };
        let Chosen { mut plans, prefill_commit, arena, room: ordered } =
            Chosen::of(spec, max_ctx, replay::prefill_commit_env()?, batch, limit, |plans, arena, room| {
                let srows = steer_max(plans, None);
                Ok(memory(plans, slots.min(1), arena, room, srows)?.planned())
            })?;
        let mut block = if prefill_commit {
            let readout = batch.is_none() && steer_layer.is_none() && block::readout_enabled(spec, std::env::var(block::READOUT))?;
            block::Objects::plan(&plans, pins, steer_layer, readout)?
        } else {
            None
        };
        // TODO(proof #1217): a load that fits without a prompt block fits: the block is
        // left out when its workspace does not.
        let taken = |b: &block::Objects| {
            let srows = steer_max(&plans, Some(b));
            Ok::<_, Box<dyn std::error::Error>>(memory(&plans, slots.min(1), arena, b.scratch.max(ordered), srows)?.planned())
        };
        if block.as_ref().map(taken).transpose()?.is_some_and(|bytes| bytes > limit) {
            eprintln!("[gaudium] Qwen4 Direct prompt block: no room for its workspace, left out");
            block = None;
        }
        let steer_rows = steer_max(&plans, block.as_ref());
        let room = block.as_ref().map_or(0, |b| b.scratch).max(ordered);
        // TODO(proof #1217): a load that fits without the copies fits: they are left out
        // when they do not.
        let names = rows_twice(&plans)?;
        if !names.is_empty() {
            let mut with = plans[0].layout.clone();
            let more = with.add_rows(names.iter().map(String::as_str))?;
            let gib = more as f64 / f64::from(1 << 30);
            let taken = memory(&plans, slots.min(1), arena, room, steer_rows)?.planned();
            if taken + more.next_multiple_of(4096) <= limit {
                plans.iter_mut().for_each(|p| p.layout = with.clone());
                eprintln!("[gaudium] Qwen4 Direct wide prompt tiles read {} BF16 weights by rows, {gib:.2} GiB more", names.len());
            } else {
                eprintln!("[gaudium] Qwen4 Direct wide prompt tiles: no room for BF16 weights by rows ({gib:.2} GiB), they read them by columns");
            }
        }
        let Memory { draft, scratch, slot, config, report, .. } = Memory::of(spec, pins, dir, &plans, taps, site, slots, parked, arena, None, room, (steer_rows, steer_slots))?;
        let (in_place, libraries) = kernels(&mut plans, None, pins, prefill_commit, scratch, steer_layer)?;
        let shortlist = super::super::shortlist::Objects::load_if_present(pins)?;
        Ok(Self {
            plans,
            libraries,
            draft,
            shortlist,
            scratch,
            prefill_commit,
            in_place,
            room,
            block,
            kept: [slots, slot],
            parked,
            lanes: None,
            steer_rows,
            steer_slots,
            config,
            report,
        })
    }

    /// The files of this load: the model's, opened here, and the drafter's, which the plan opened. The load
    /// owns them from now on, so they close behind the last weight while this plan goes on serving.
    // TODO(proof #1217): a load copies the drafter from the very files its plan was checked against.
    pub(in crate::engine::qwen4::direct) fn files(&mut self, model: &Path) -> Result<WeightFiles> {
        let mut files = WeightFiles::open(model, [])?;
        files.drafters.extend(self.draft.as_mut().map(speculate::Plans::take_files).transpose()?);
        Ok(files)
    }

    /// Refuses this load if host or cgroup memory cannot satisfy its weight/drafter/vision stages
    /// plus any `lane_media` shelf, before loading host vision or opening the card.
    // TODO(proof #1217): every `Setup`-based Direct Qwen4 load calls `check_host` once
    // through `direct_load::host::check` before host vision load or device acquisition.
    pub(in crate::engine::qwen4::direct) fn check_host(
        &self,
        spec: &ModelSpec,
        fp8_cache: Option<&Path>,
        vision: Option<(&crate::vision::VisionSpec, &Site)>,
        lane_media: Option<crate::hostmem::Stage>,
    ) -> std::result::Result<(), String> {
        super::super::host::check_host(&super::super::host::HostLoad {
            spec,
            plan: &self.plans[0],
            fp8_cache,
            draft: self.draft.as_ref().map(speculate::Plans::base_plan),
            vision,
            lane_media,
            threads: crate::engine::direct_load::packing::load_threads(),
        })
    }

    /// The same one-lane plan with another number of kept positions and what parks beside them. The
    /// graphs, widths, kernels and arena [`Self::build`] chose depend only on whether any position is
    /// kept, so just the memory is planned again.
    // TODO(proof #1217): the result equals a plan built with these counts.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::qwen4::direct) fn recount(
        &mut self,
        spec: &ModelSpec,
        pins: &Path,
        dir: Option<&Path>,
        taps: Option<&DirectPlan>,
        site: Option<&Site>,
        slots: u64,
        parked: kept::Parked,
    ) -> Result<()> {
        if self.lanes.is_some() || (slots == 0) != (self.kept[0] == 0) {
            return Err("a plan of another shape".into());
        }
        let Memory { draft, scratch, slot, config, report, .. } =
            Memory::of(spec, pins, dir, &self.plans, taps, site, slots, parked, self.config.shared_bytes, None, self.room, (self.steer_rows, self.steer_slots))?;
        (self.draft, self.scratch, self.config, self.report) = (draft, scratch, config, report);
        (self.kept, self.parked) = ([slots, slot], parked);
        Ok(())
    }

    /// What `ask` (`--prefix-park-gb`) gets beside this plan, which parks nothing, in `usable` bytes.
    pub(in crate::engine::qwen4::direct) fn park(&self, ask: &crate::prefix_park::Config, usable: Option<u64>) -> Result<kept::Parked> {
        if self.kept[0] == 0 {
            return Ok(kept::Parked::default());
        }
        let p = &self.plans[0];
        kept::Parked::grant(ask, &p.layout, p.max_ctx, self.kept, self.report.total_bytes(), usable)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::qwen4::direct) fn load<'a, 'b>(
        &'b self,
        s: &'a mut DagSession,
        lease: &'a Lease,
        live: &'a LiveReporter,
        ple: &'a HostPle,
        files: &WeightFiles,
        spec: &'a ModelSpec,
        fp8: &packed::Fp8Source,
        vision: Option<(crate::vision::VisionSpec, Early)>,
        kernels: &Path,
        steer_plan: Option<&crate::engine::direct_steer::SteerPlan>,
    ) -> Result<Resident<'a, 'b>> {
        lease.verify()?;
        let cap = self.lanes.as_ref().map_or(self.plans[0].layout.bytes(), |(plan, _)| plan.model_bytes(&self.plans[0].layout));
        if !s.has_compact_mme() || s.hbm_max_alloc() < cap {
            return Err("Direct verifier needs one contiguous model segment".into());
        }
        let chip = self.plans.iter().map(RowsPlan::chip_bytes).max().unwrap_or(0);
        let free_sram = s.sram_remaining();
        let gather_sram = if self.plans.iter().any(sram_gather::admits) {
            if sram_gather::enabled()? {
                match sram_gather::budget(free_sram, 0) {
                    Some(bytes) => {
                        eprintln!(
                            "[gaudium] Qwen4 Direct prompt QSA gather: SRAM half-split ({:.2} MiB of {:.2} MiB free, 0 B co-resident)",
                            bytes as f64 / f64::from(1 << 20),
                            free_sram as f64 / f64::from(1 << 20),
                        );
                        bytes
                    }
                    None => {
                        eprintln!(
                            "[gaudium] Qwen4 Direct prompt QSA gather: HBM fallback ({:.2} MiB SRAM free < {:.2} MiB required)",
                            free_sram as f64 / f64::from(1 << 20),
                            sram_gather::required_bytes() as f64 / f64::from(1 << 20),
                        );
                        0
                    }
                }
            } else {
                eprintln!("[gaudium] Qwen4 Direct prompt QSA gather: HBM fallback ({}=0)", sram_gather::ENV);
                0
            }
        } else {
            0
        };
        let buf = Buffers {
            model: s.alloc_hbm(cap)?,
            scratch: s.alloc_hbm(self.scratch)?,
            ids: s.alloc_hbm(staging(self.plans.iter().chain(self.lanes.iter().flat_map(|(plan, _)| plan.steps()))))?,
            sram: match chip.max(gather_sram) {
                0 => None,
                bytes => {
                    let b = s.alloc_sram(bytes)?;
                    // (every byte has been written before a partial write can read its line)
                    s.upload(b, &vec![0; usize::try_from(b.bytes())?])?;
                    Some(b)
                }
            },
        };
        let steer = match steer_plan {
            Some(plan) => {
                if self.steer_rows == 0 || self.steer_slots == 0 {
                    return Err("Qwen4 Direct steering was not planned".into());
                }
                Some(SteerDevice::open_for(s, lease, plan, self.steer_rows, self.steer_slots)?)
            }
            None => None,
        };
        // The verify widths first: the prompt widths join after every program the load needs
        // ([`Resident::add_prompt_widths`]).
        let (mut pairs, mut code) = (vec![], Code(vec![]));
        // (lanes that decode apart have verify widths of their own)
        for (p, lib) in self.plans.iter().zip(&self.libraries).filter(|(p, _)| self.lanes.is_none() && !prompt_only(p.rows)) {
            let auth = lib.authenticate(rows::Rows::new(p.rows.min(8).try_into()?)?)?;
            let sb = steer.as_ref().map(|st| st.arena.bind_slice(0, p.rows)).transpose()?;
            pairs.push(
                Pair::prepare(s, &mut code, lease, buf, p, &auth, self.prefill_commit, &[false, true], Cores::Inside, sb)
                    .map_err(|e| format!("Direct target T{} setup: {e}", p.rows))?,
            );
        }
        let shortlist = match &self.shortlist {
            Some(objs) => {
                let mut logits_by_width =
                    Vec::with_capacity(super::super::shortlist::SHORTLIST_WIDTHS.len());
                for t in super::super::shortlist::SHORTLIST_WIDTHS {
                    let pair = pairs
                        .iter()
                        .find(|p| p.plan.rows == t)
                        .ok_or("missing shortlist target width")?;
                    let logits = pair.bindings.tensor("logits", false)?;
                    if logits != pair.bindings.tensor("logits", true)? {
                        return Err("parity-dependent DFlash2 logits span".into());
                    }
                    logits_by_width.push((t, logits));
                }
                Some(super::super::shortlist::DeviceShortlist::prepare(
                    s,
                    lease,
                    objs,
                    &logits_by_width,
                    8,
                    super::super::shortlist::PrepareMode::TiledMixedPipeline,
                )?)
            }
            None => None,
        };
        let mut session = Session {
            live,
            s,
            lease,
            buf,
            ple,
            pairs,
            code,
            shortlist,
            steer,
            counters: None,
            watch: None,
            // Set once the prompt widths are in.
            settle: None,
            block: None,
            rotate: None,
            ahead: None,
            in_place: usize::try_from(self.in_place)?,
            near: false,
            room: Room::default(),
            old_rows: Default::default(),
            values: None,
            not_finite: Vec::new(),
        };
        let (draft, zero) = match self.draft.as_ref().filter(|_| self.lanes.is_none()) {
            Some(plans) => {
                let device = plans.prepare(&mut session).map_err(|e| format!("Direct DFlash2 setup: {e}"))?;
                let zero = device.zero()?;
                (Proposer::Flash(Box::new(device)), zero)
            }
            None => {
                let reset = reset::Reset::target(session.s, lease, buf, &self.plans[0])
                    .map_err(|e| format!("Direct target reset setup: {e}"))?;
                let zero = reset.zero();
                if self.lanes.is_some() {
                    // (all is cleared once, and a lane's prompt starts from a state of zeros)
                    reset.release(session.s)?;
                    (Proposer::Lanes(zero), zero)
                } else {
                    (Proposer::Seed(reset), zero)
                }
            }
        };
        let steps = self.plans.iter().chain(self.lanes.iter().flat_map(|(plan, _)| plan.steps())).filter(|p| p.groups_until() > 0);
        session.values = groups::Values::prepare(session.s, steps, buf.scratch.span(), zero)?;
        session.verify()?;
        packed::upload_with(
            &self.plans[0],
            &self.plans[0].bind(buf.model.span(), buf.scratch.span())?,
            &files.model,
            spec,
            fp8,
            session.s,
            buf.model,
            lease,
            live,
        )?;
        if let (Some(plans), Proposer::Flash(device)) = (&self.draft, &draft) {
            live.set_notes("loading DFlash2 weights");
            plans.load(&mut session, device, spec, files)?;
        }
        let vision = vision
            .map(|(vs, early)| {
                live.set_notes("loading the vision encoder");
                image::Tower::load(session.s, kernels, &files.model, vs, early, buf.scratch)
            })
            .transpose()?;
        let model = Resident {
            vision,
            session,
            draft,
            // (they take the command pages the prompt widths leave: `Resident::keep_positions`)
            kept: kept::Kept::off(),
            spec,
        };
        Ok(model)
    }
}
/// The bytes of scratch in which the narrow steps among `plans`, and those of `lanes`, add their first
/// rows in the order of the cache ([`in_place::positions`]).
fn ordered_scratch(plans: &mut [RowsPlan], lanes: Option<&mut lanes::LanePlan>) -> Result<u64> {
    let mut steps: Vec<_> = plans.iter_mut().filter(|p| !prompt_only(p.rows)).collect();
    steps.extend(lanes.into_iter().flat_map(|l| l.steps_mut()));
    groups::room(&mut steps)
}

/// The positions whose rows every step adds in the order of the cache ([`in_place::positions`]), and
/// the kernels of every width. The narrow steps of `plans` and of its `lanes` add them in groups
/// (`multi::groups`), the prompt tiles read them in place, whatever tiles there are. Only a load
/// without the scratch for that (`scratch` bytes) adds all rows in the order of the gather, and says so.
// TODO(proof #1217): every step of a load adds a row in the same order, and two loads whose
// position returned is not 0 do too.
fn kernels(plans: &mut [RowsPlan], lanes: Option<&mut lanes::LanePlan>, pins: &Path, prefill_commit: bool, scratch: u64, steer_layer: Option<usize>) -> Result<(u64, Vec<Library>)> {
    let max_ctx = plans.first().ok_or("missing target widths")?.max_ctx;
    let apart = lanes.is_some();
    let mut in_place = in_place::positions(max_ctx);
    if in_place > 0 {
        let mut steps: Vec<_> = plans.iter_mut().filter(|p| !prompt_only(p.rows)).collect();
        steps.extend(lanes.into_iter().flat_map(|l| l.steps_mut()));
        let plain: Vec<u64> = steps.iter().map(|p| p.scratch_bytes).collect();
        let grouped = groups::take(&mut steps, in_place)?;
        if apart {
            steps.iter_mut().for_each(|p| p.whole());
        }
        if grouped > scratch {
            steps.iter_mut().zip(plain).for_each(|(p, plain)| p.ungroup(plain));
            let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
            eprintln!(
                "[gaudium] Qwen4 Direct: the reply steps need {:.1} MiB of workspace to add the first {in_place} positions as every other load does, this load has {:.1} MiB: its replies may differ in their last bits from those of other loads",
                mib(grouped),
                mib(scratch)
            );
            in_place = 0;
        }
    }
    for p in plans.iter().filter(|p| prefill_commit && prompt_only(p.rows)) {
        if !in_place::holds(p, in_place)? {
            return Err(format!("the workspace of a {}-row prompt tile does not hold the first {in_place} positions", p.rows).into());
        }
    }
    let library = |p: &RowsPlan| {
        let mut lib = proof_steered(p, pins, prefill_commit && !p.prompt_only, steer_layer)?;
        let forms = if prompt_only(p.rows) {
            p.prompt_only || (in_place > 0 && prefill_commit)
        } else {
            // Even without the scratch for groups a single lane prepares shorter index products.
            !apart || in_place > 0
        };
        if forms {
            in_place::add_kernels(&mut lib, p, in_place, pins)?;
        }
        if sram_gather::admits(p) {
            sram_gather::add_kernels(&mut lib, p, pins)?;
        }
        Ok::<_, Box<dyn std::error::Error>>(lib)
    };
    let libraries = in_parallel(plans, |p| library(p).map_err(|e| e.to_string()))?.into_iter().collect::<std::result::Result<Vec<_>, _>>()?;
    Ok((in_place, libraries))
}

/// The BF16 weights that the widest prompt tile of `plans` would read faster by rows, all its rows in
/// one pass: every one but those whose products round otherwise that way (4,096 inputs, summed in two
/// halves), are too narrow for it or have a form of their own (`wide_streams`).
pub(super) fn rows_twice(plans: &[RowsPlan]) -> Result<BTreeSet<String>> {
    use crate::engine::direct_dense::{fits, panel};
    let mut out = BTreeSet::new();
    for d in plans.iter().filter(|p| p.prompt_only && panel(p.rows as u32)).flat_map(|p| &p.dense) {
        let w = &d.operands[1];
        if w.ends_with("hc_W_dn") {
            continue;
        }
        let (name, n) = match w.strip_suffix("_W_dn_inj") {
            Some(prefix) => (format!("{prefix}_W_dn"), 256),
            None => (w.clone(), d.shape.n),
        };
        if (d.shape.operands, d.shape.output) == ("bf16", "bf16") && d.shape.k != 4096 && fits(d.shape.k.try_into()?, n.try_into()?) {
            out.insert(name);
        }
    }
    Ok(out)
}

/// Bytes of the token lines and route offsets of the widest step of `plans`, at least a full
/// replay ring's.
fn staging<'p>(plans: impl IntoIterator<Item = &'p RowsPlan>) -> u64 {
    line_bytes(plans.into_iter().map(|p| p.rows).fold(RING, u64::max))
}

/// The shared-HBM arenas for commands and kernels, the larger one first: the most a Compact
/// session takes, and the size every load fits. A prompt tile's command pages grow with its rows
/// and the context (a page per 64 rows, attention layer and 4,096 positions), so a long context
/// or a wide tile needs the larger one.
const ARENAS: [u64; 2] = [
    g2cf_exec::runtime::dag::MAX_COMPACT_SHARED_BYTES,
    g2cf_exec::runtime::dag::MAX_SHARED_BYTES,
];

/// The command arena of a load: the larger one when prompt widths need it (`wide`) and the whole
/// plan (`planned`, by arena) still fits `limit`.
// TODO(proof #1217): the larger arena is chosen only when the plan with it fits the
// limit, so a plan that fits with the smaller one is never refused for its arena.
fn command_arena(wide: bool, limit: u64, planned: impl Fn(u64) -> Result<u64>) -> Result<u64> {
    let [large, small] = ARENAS;
    Ok(if wide && planned(large)? <= limit { large } else { small })
}

/// What a verifier with given target plans takes of the card.
struct Memory {
    draft: Option<speculate::Plans>,
    scratch: u64,
    /// Bytes of one kept prompt position.
    slot: u64,
    config: DagConfig,
    taken: DagReservation,
    report: MemReport,
    /// Several lanes have the room to add in the order of the prompt tiles.
    ordered: bool,
}

impl Memory {
    #[allow(clippy::too_many_arguments)]
    fn of(
        spec: &ModelSpec,
        pins: &Path,
        dir: Option<&Path>,
        plans: &[RowsPlan],
        taps: Option<&DirectPlan>,
        site: Option<&Site>,
        slots: u64,
        parked: kept::Parked,
        arena: u64,
        // The step of several lanes, whose regions lie behind the one-lane load's.
        lanes: Option<&lanes::LanePlan>,
        // The least workspace, for a prompt block or the groups of the narrow steps (0: none).
        room: u64,
        // (max rows, dose slots) for activation steering ((0, 0): steering off).
        steer: (u64, u32),
    ) -> Result<Self> {
        use super::super::decode::{reserved, scal_lines};
        use crate::decisions::HbmCat::*;
        let layout = &plans.first().ok_or("missing target widths")?.layout;
        let banks = packed::catalog(&plans[0])?;
        for p in &plans[1..] {
            if p.layout != *layout || p.max_ctx != plans[0].max_ctx || !packed::uses_only(p, &banks)? {
                return Err("incompatible target layouts".into());
            }
        }
        let shortlist_bytes = lanes.map_or_else(|| super::super::shortlist::reserved_bytes(8), lanes::LanePlan::list_bytes);
        let draft = dir.map(|dir| speculate::Plans::create(dir, pins, spec, plans)).transpose()?;
        let [weights, state, temp] = match (&draft, lanes) {
            (Some(draft), _) => draft.memory(),
            // (their own parts lie in the model buffer)
            (None, Some(lanes)) => { let [weights, temp] = lanes.drafter(); [weights, 0, temp] }
            (None, None) => [0; 3],
        };
        let steps = || plans.iter().chain(lanes.into_iter().flat_map(lanes::LanePlan::steps));
        // (the encoder's layers work where the steps do: [`Room`])
        let [tower, encoding, encoder] = site.map(Site::hbm_parts).transpose()?.unwrap_or_default();
        let scratch = steps().map(|p| p.scratch_bytes).max().ok_or("missing target widths")?.max(room).max(encoder);
        let ids = staging(steps());
        let model = lanes.map_or(layout.bytes(), |l| l.model_bytes(layout));
        let slot = match slots {
            0 => 0,
            _ => kept::slot_bytes(layout, ids, draft.as_ref().map_or(0, speculate::Plans::kept_bytes))?,
        };
        // (and the live state's own record of its lane)
        let lane = if slots == 0 { 0 } else { kept::RECORD as u64 };
        let prefix = slots.checked_mul(slot).and_then(|n| n.checked_add(lane)).ok_or("Direct prefix cache overflow")?;
        let park = parked.bytes(layout, plans[0].max_ctx, slot)?;
        // TODO(proof #1217): reserved model, largest target step,
        // draft, shortlist and zero storage cover each allocation once, including page rounding.
        let nic = taps.map_or(0, DirectPlan::hbm_bytes);
        // (of several lanes the observatory reads the rows alone, and copies them where `nic` has room)
        let projection = if lanes.is_none() && taps.is_some_and(DirectPlan::observes) {
            taps::check_object(pins)?;
            taps::BYTES
        } else {
            0
        };
        let (steer_dir, steer_work) = if steer.0 > 0 && steer.1 > 0 {
            SteerArena::part_bytes_for(steer.0, steer.1)?
        } else {
            (0, 0)
        };
        let used = [
            tower,
            encoding,
            nic,
            projection,
            model,
            scratch,
            shortlist_bytes,
            steer_dir,
            steer_work,
            weights,
            state,
            temp,
            ids,
            prefix,
            park,
            reset::BYTES,
        ]
        .into_iter()
        .try_fold(0u64, u64::checked_add)
        .ok_or("Direct HBM overflow")?;
        let hbm_bytes = used
            .checked_add(4096 + crate::engine::direct_trace::notes_room())
            .and_then(|b| b.checked_next_multiple_of(4096))
            .ok_or("Direct alignment overflow")?;
        let config = DagConfig {
            hbm_bytes,
            shared_bytes: arena,
        };
        let taken = reserved(config)?;
        let mut report = MemReport::new();
        for (cat, part, label, bytes) in [
            (CatWeights, "target", "weights and tables", layout.weights),
            (CatKv, "target", "attention caches", layout.kv),
            (CatCheckpoints, "target", "replay state", layout.recurrent),
            (CatScratch, "target", "step I/O", layout.step_io),
            (CatScratch, "target", "reusable activations", scratch),
            (CatScratch, "target", "token and route staging", ids),
            (CatCheckpoints, "prefix cache", "kept prompt positions", prefix),
            (CatCheckpoints, "prefix cache", "parked prompts", park),
            (CatScratch, "shortlist", "Direct logit shortlist", shortlist_bytes),
            (CatWeights, "DFlash2", "weights and vocabulary", weights),
            (CatCheckpoints, "DFlash2", "context and block state", state),
            (CatScratch, "DFlash2", "activations and residual taps", temp),
            (CatWeights, "vision tower", "BF16 encoder and merger", tower),
            (CatScratch, "vision workspace", "encoder inputs", encoding),
            (CatOther, "NIC", "attention and probe staging", nic),
            (
                CatOther,
                "NIC",
                "verified route planes and offsets",
                projection,
            ),
            (CatOther, "reset", "zero source", reset::BYTES),
            (CatOther, "model", "page padding", config.hbm_bytes - used),
        ] {
            report.add(cat, part, label, bytes)
        }
        for (label, bytes) in scal_lines(&taken) {
            report.add(CatOther, "SCAL", label, bytes)
        }
        for (cat, part, label, bytes) in lanes.map(|l| l.lines(layout)).into_iter().flatten() {
            report.add(cat, part, label, bytes)
        }
        if steer_dir > 0 {
            report.add(CatWeights, "steer direction", "unit steering vector (f32)", steer_dir);
            report.add(CatScratch, "steer workspace", "dose cell and steering residual buffers", steer_work);
        }
        report.set_source("SCAL", if lanes.is_some() { "Direct-SCAL lanes" } else if draft.is_some() { "Direct-SCAL DFlash2" } else { "Direct-SCAL block verifier" });
        if !report.matches_plan(session_size::bytes(&taken))
            || !report.unclassified().is_empty()
        {
            return Err("incomplete Direct verifier memory plan".into());
        }
        Ok(Self { draft, scratch, slot, config, taken, report, ordered: false })
    }

    /// Every byte the plan takes on the card, SDK reservations included.
    fn planned(&self) -> u64 {
        session_size::bytes(&self.taken)
    }
}

enum Proposer {
    Flash(Box<speculate::Device>),
    /// No drafter on the card: a request drafts from the host's DFusion seed, or runs at K=0.
    Seed(reset::Reset),
    /// Several lanes ([`lanes`]) before their drafters, if any, and the zeros their load clears from.
    Lanes(Span),
}

impl Proposer {
    fn fresh(&self, s: &mut Session<'_, '_>) -> Result<Lane> {
        match self {
            Self::Flash(device) => device.fresh(s),
            Self::Seed(reset) => {
                reset.run(s)?;
                Ok(Lane::new(s))
            }
            Self::Lanes(_) => Err("the lanes of a load start their own prompts".into()),
        }
    }

    /// Clears the K/V rows, which nothing is to be copied from any more.
    fn clear_rows(&self, s: &mut Session<'_, '_>) -> Result<()> {
        match self {
            Self::Flash(device) => device.clear_rows(s)?,
            Self::Seed(reset) => reset.rows(s)?,
            Self::Lanes(_) => return Err("the lanes of a load clear their own rows".into()),
        }
        s.old_rows.cleared();
        Ok(())
    }
}

pub(in crate::engine::qwen4::direct) struct Resident<'a, 'b> {
    session: Session<'a, 'b>,
    draft: Proposer,
    kept: kept::Kept,
    vision: Option<image::Tower>,
    spec: &'a ModelSpec,
}
/// The fronts the narrow steps get programs for, the longest first. Below the last one the index
/// product is a few percent of a step.
fn step_fronts(max_ctx: u64) -> impl Iterator<Item = u64> {
    fronts(max_ctx).filter(|&until| until >= 65_536)
}
/// Extra attention forms whose kernels a narrow step needs. Its whole context can end partway
/// through an index plane even though its fronts end on whole planes. One front per additional
/// layout suffices, since the grid is bound separately at each launch.
// TODO(proof #1217): the whole step and these forms cover both score texts used by its fronts.
pub(super) fn step_forms(p: &RowsPlan, positions: u64) -> Result<Vec<Reach>> {
    let mut forms = Vec::new();
    if positions > 0 {
        forms.push(in_place::front_of(p, positions)?);
        forms.extend(behind(p));
    }
    if !p.is_whole() {
        let planar = p.score_planes(p.max_ctx).is_some();
        let mut fronts = step_fronts(p.max_ctx).map(|until| Reach { until, ..Reach::whole(p) });
        if let Some(other) = fronts.find(|r| p.score_planes(r.index(p)).is_some() != planar) {
            forms.push(other);
        }
    }
    Ok(forms)
}
/// What the programs of a narrow step for the whole context serve where its rows take groups and it
/// has fronts: the steps behind the shortest of [`step_fronts`], whose rows take none, so they stay as
/// narrow as without groups. `None`: every step, as in a load of several lanes, whose steps have no
/// fronts.
// TODO(proof #1217): every step that a front does not serve starts at or behind the
// position up to which rows take groups.
pub(super) fn behind(p: &RowsPlan) -> Option<Reach> {
    let front = step_fronts(p.max_ctx).last().filter(|_| p.groups_until() > 0 && !p.is_whole())?;
    (front >= p.groups_until() + p.rows).then_some(Reach { behind: true, ..Reach::whole(p) })
}
/// The front up to `until` of a step of `rows` rows whose rows take groups before position `groups`,
/// beside the fronts it has. Where a shorter one serves every step that may hold such a row, this one
/// serves the steps behind it alone and takes none, as the program of the whole context does
/// ([`behind`]): on the card that is 2 % of a step.
// TODO(proof #1217): every step that starts before `groups` is served by a front with groups.
fn front_to(until: u64, groups: u64, rows: u64, mut has: impl Iterator<Item = Reach>) -> Reach {
    let behind = groups > 0 && has.any(|r| !r.behind && !r.in_place && r.until < until && r.until >= groups + rows);
    Reach { until, in_place: false, behind }
}
/// A width only prompt tiles use. The verify widths (1, 2, 4, 8) are part of every load.
fn prompt_only(rows: u64) -> bool {
    rows > 8
}

/// How the session says that no run of command pages is free.
const NO_PAGES: &str = "insufficient free shared HBM command pages";
/// Whether a program failed only for want of shared command pages
/// (`direct_prefix::short_of_pages`), and all behind it was released.
// TODO(proof #1217): a load never goes on behind programs that could not be released.
fn short_of_pages(e: &str) -> bool {
    !e.contains(super::cleanup::ALSO) && crate::engine::direct_prefix::short_of_pages(e)
}
/// Whether programs found no room beside all others: neither their commands, nor the code of their
/// kernels, which goes to the top of the command pages.
/// The session says both before it changes anything. An upload, a check or a release that failed ends the load
/// ([`decisions::part_left_out`], proved in `safety/load_parts.rt`).
fn no_room(e: &str) -> bool {
    let window = CODE_WINDOW_REFUSALS.iter().any(|why| e.contains(why));
    decisions::part_left_out(short_of_pages(e), window, left_something(e))
}
/// What was made of a part that a load can do without, `None` where it found no room ([`no_room`]). For
/// such parts only: a load that lacks the code of a program it needs is refused.
fn if_room<T>(made: Result<T>) -> Result<Option<T>> {
    match made {
        Ok(made) => Ok(Some(made)),
        Err(e) if no_room(&e.to_string()) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The prompt block of a load, as [`block::Block::prepare`] `made` it: `None` where its route words, its commands
/// or the code of its kernels found no room. Every prompt is then read tile by tile.
fn block_if_room<T>(rows: u64, made: Result<Option<T>>) -> Result<Option<T>> {
    let made = if_room(made).map_err(|e| format!("Direct prompt block of {rows} rows: {e}"))?;
    Ok(made.flatten())
}

/// The route words of a step that needs `needed` bytes of them: its `own`, where it is prepared again, or those
/// that `take` gets from the arena (`None`: the arena is full). [`decisions::route_words_to_take`], proved in
/// `safety/load_parts.rt`.
fn route_words<W>(own: Option<W>, bytes: impl Fn(&W) -> u64, needed: u64, take: impl FnOnce(u64) -> Result<W>) -> Result<Option<W>> {
    let more = decisions::route_words_to_take(own.as_ref().map_or(0, bytes), needed, own.is_some());
    let more = more.ok_or("the route words of a step do not hold it a second time")?;
    match own {
        Some(own) => Ok(Some(own)),
        None => block::optional_routes(take(more)),
    }
}

impl<'a, 'b> Resident<'a, 'b> {
    /// Adds the parts of [`order::order`] behind every other program of a load of one lane, each as far as
    /// the command pages go, and returns the prompt widths it loaded.
    pub(in crate::engine::qwen4::direct) fn add_prompt_widths(&mut self, setup: &'b Setup) -> Result<Vec<u64>> {
        self.add_parts(setup, None, &mut |_, _, part| Err(format!("a load of one lane has no {part:?}").into()))
    }

    /// Adds the parts of [`order::order`], each kept only if its programs find shared command pages: a
    /// context whose programs grow with it then has what saves most, instead of failing. `own`: the steps of
    /// several lanes that write alone, as wanted; `of_lanes` adds those and the lanes' readers, and is told
    /// the prompt widths loaded so far. Returns all of them.
    // TODO(proof #1217): a part is loaded only if every program of it prepared, and leaves none
    // behind otherwise; every loaded width settles its lane or none.
    fn add_parts(&mut self, setup: &'b Setup, lanes: Option<[&[u64]; 2]>, of_lanes: &mut dyn FnMut(&mut Self, &[u64], order::Part) -> Result<()>) -> Result<Vec<u64>> {
        let widths: Vec<u64> = setup.plans.iter().map(|p| p.rows).filter(|&t| prompt_only(t)).collect();
        // (the steps of lanes serve the whole context)
        let fronts: Vec<u64> = if lanes.is_some() { vec![] } else { step_fronts(setup.plans[0].max_ctx).collect() };
        let behind = self.session.pairs.iter().any(|p| p.from > 0);
        if behind && fronts.is_empty() {
            return Err("steps that need a front without one".into());
        }
        let to = |until| move |pair: &Pair<'_>| Ok(pair.front_to(until));
        let (mut loaded, mut last) = (Vec::new(), widths.len());
        for part in order::order(&widths, lanes, &fronts, behind) {
            self.session.lease.verify()?;
            match part {
                order::Part::Width(t) => {
                    last -= 1;
                    // A wider tile speaks through the 64-row drafter. A tile of 128 rows does the work of
                    // one of 32 (three steps of 8 rows take as long).
                    if (t <= RING || loaded.contains(&RING)) && !(t == 32 && loaded.contains(&128)) && self.add_width(setup, t)? {
                        loaded.push(t);
                    }
                    if last == 0 {
                        self.note_widths(setup, &loaded);
                    }
                }
                order::Part::Own(_) | order::Part::Shared(_) | order::Part::Readers | order::Part::Fed => of_lanes(self, &loaded, part)?,
                order::Part::Kept => self.keep_positions(setup, &loaded)?,
                order::Part::Block => self.add_block(setup, &loaded)?,
                order::Part::Front(until) => {
                    if !self.add_front(setup, to(until))? && self.session.pairs.iter().any(|p| p.from > 0 && p.fronts.is_empty()) {
                        let s = &mut self.session;
                        let steer_arena = s.steer.as_ref().map(|st| st.arena);
                        for pair in &mut s.pairs {
                            let at = setup.plans.iter().position(|p| p.rows == pair.plan.rows).ok_or("a width without a plan")?;
                            let sb = steer_arena.map(|a| a.bind_slice(0, pair.plan.rows)).transpose()?;
                            pair.serve_all(s.s, &mut s.code, s.lease, s.buf, &setup.libraries[at], s.watch.as_ref(), sb)?;
                        }
                    }
                }
                order::Part::InPlace if setup.in_place > 0 => {
                    self.add_front(setup, |pair| in_place::front_of(pair.plan, setup.in_place))?;
                }
                order::Part::InPlace => {}
                order::Part::Short => self.add_short_forms(setup)?,
            }
        }
        if lanes.is_none() && self.session.block.is_some() && setup.block.as_ref().is_some_and(|b| b.readout) {
            self.session.add_readout(setup)?;
        }
        Ok(loaded)
    }

    /// Adds the prompt tiles of `t` rows with all they need, or nothing: `false` where the command pages
    /// do not hold it. With the GDN prefill commit a width needs its even program only ([`settle`]). The
    /// steps of up to 8 rows add the first [`Setup::in_place`] positions as a tile that reads them in
    /// place does, so a tile without the program for that is not loaded.
    // TODO(proof #1217): a width that is left out leaves no program behind. One that is loaded
    // beside steps with groups holds a form that reaches `Session::in_place`: no tile above 8 rows
    // gathers a row before it.
    fn add_width(&mut self, setup: &'b Setup, t: u64) -> Result<bool> {
        let (p, lib) = setup.plans.iter().zip(&setup.libraries).find(|(p, _)| p.rows == t).ok_or("a prompt width without a plan")?;
        let commit = setup.prefill_commit;
        let prefill = commit && !p.prompt_only;
        let parities: &[bool] = if commit { &[false] } else { &[false, true] };
        let cores = Cores::of(p, commit, setup.in_place);
        let s = &mut self.session;
        let before = s.s.free_command_pages();
        let auth = lib.authenticate(rows::Rows::new(p.rows.min(8).try_into()?)?)?;
        let sb = s.steer.as_ref().map(|st| st.arena.bind_slice(0, p.rows)).transpose()?;
        let made = Pair::prepare(s.s, &mut s.code, s.lease, s.buf, p, &auth, prefill, parities, cores, sb);
        let added = made.and_then(|pair| {
            s.pairs.push(pair);
            let draft = &mut self.draft;
            let rest = (|| {
                let pair = s.pairs.last_mut().ok_or("missing prompt pair")?;
                pair.verify(s.s)?;
                if commit && matches!(cores, Cores::Apart) {
                    let mut reaches = in_place::reaches(p, setup.in_place);
                    if setup.in_place > 0 {
                        // (the longest, and the gather of the wide tile right behind it; the shorter ones
                        // come last of all)
                        let first = reaches.iter().skip(1).take_while(|r| p.prompt_only && !r.in_place).count();
                        reaches.truncate(1 + first);
                    }
                    if pair.add_forms(s.s, &mut s.code, s.lease, s.buf, lib, &reaches)? == 0 && setup.in_place > 0 {
                        return Err(format!("attention in place up to {}: {NO_PAGES}", setup.in_place).into());
                    }
                }
                if commit {
                    settle::Settle::add(s, t).map_err(|e| format!("state copies: {e}"))?;
                }
                match (&setup.draft, draft) {
                    (Some(plans), Proposer::Flash(device)) => plans.add_width(s, device, t),
                    _ => Ok(()),
                }
            })();
            rest.or_else(|e| {
                let undo = settle::Settle::drop_width(s, t);
                let pair = s.pairs.pop().ok_or("missing prompt pair")?;
                super::cleanup::finish(Err(e), "release prompt pair", both(undo, pair.release(s.s)))
            })
        });
        let free = s.s.free_command_pages();
        match added {
            Ok(()) => {
                eprintln!("[gaudium] Qwen4 Direct T{t} prompt tiles take {} command pages", before.saturating_sub(free));
                s.near = commit && setup.in_place > 0;
                Ok(true)
            }
            Err(e) if short_of_pages(&e.to_string()) => {
                eprintln!("[gaudium] Qwen4 Direct T{t} prompt tiles: no room in the command pages ({free} free), left out");
                Ok(false)
            }
            Err(e) => Err(format!("Direct prompt width T{t}: {e}").into()),
        }
    }

    /// Says which prompt widths found room and how they read the cache.
    fn note_widths(&self, setup: &Setup, loaded: &[u64]) {
        let (s, positions) = (&self.session, setup.in_place);
        eprintln!("[gaudium] Qwen4 Direct prompt widths {loaded:?} loaded, {} command pages free", s.s.free_command_pages());
        if s.pairs.iter().any(|p| p.programs.iter().flatten().any(|part| part.planned.trimmed > 0)) {
            eprintln!("[gaudium] Qwen4 Direct T64 padded-row route trim enabled ({}, {})", group::GROUP_TRIM, group::COMB_PAD);
        }
        let how = match (positions, s.near) {
            (0, _) => "every tile gathers".to_owned(),
            (_, true) if positions >= setup.plans[0].max_ctx => format!("in place up to position {positions}, the whole context; no program gathers"),
            (_, true) => format!("in place up to position {positions}, gathered from there on"),
            (_, false) if setup.prefill_commit => "no tile found room, prompts are read in steps of 8 rows".to_owned(),
            (_, false) => format!("tiles that commit no state have no program that reads in place, prompts are read up to {positions} in steps of 8 rows ({}=0 is set)", replay::PREFILL_COMMIT_ENV),
        };
        eprintln!("[gaudium] Qwen4 Direct prompt attention: {how}");
    }

    /// The narrow steps once more, each for the first positions `reach` gives it: a load for a long
    /// context then writes a short conversation as fast as a load for a short one. Every width or none,
    /// so that a drafted step costs what a plain one does.
    // TODO(proof #1217): afterwards every narrow width has the front `reach` gives it, or
    // none has and their programs are released.
    fn add_front(&mut self, setup: &Setup, reach: impl Fn(&Pair<'_>) -> Result<Reach>) -> Result<bool> {
        let s = &mut self.session;
        let before = s.s.free_command_pages();
        let (mut all, mut made) = (true, vec![]);
        let mut narrow = s.pairs.iter_mut().filter(|p| !prompt_only(p.plan.rows)).peekable();
        if narrow.peek().is_none() {
            return Ok(false);
        }
        let steer_arena = s.steer.as_ref().map(|st| st.arena);
        for pair in narrow {
            let at = setup.plans.iter().position(|p| p.rows == pair.plan.rows).ok_or("a narrow width without a plan")?;
            let reach = reach(pair)?;
            let sb = steer_arena.map(|a| a.bind_slice(0, pair.plan.rows)).transpose()?;
            made.push((pair.plan.rows, reach));
            all = pair.add_front(s.s, &mut s.code, s.lease, s.buf, &setup.libraries[at], reach, s.watch.as_ref(), sb)?;
            if !all {
                break;
            }
        }
        if !all {
            let gone = s.pairs.iter_mut().flat_map(|pair| {
                let (rows, made) = (pair.plan.rows, &made);
                pair.fronts.extract_if(.., move |f| made.contains(&(rows, f.reach)))
            });
            super::cleanup::release_all(gone.flat_map(Front::into_programs), |p| s.s.release(p))?;
        }
        let free = s.s.free_command_pages();
        let list: Vec<_> = made.iter().map(|(rows, r)| format!("T{rows} to {}{}", r.until, if r.in_place { " in place" } else if r.behind { " without groups" } else { "" })).collect();
        let list = list.join(", ");
        if all {
            eprintln!("[gaudium] Qwen4 Direct reply steps once more for the first positions ({list}): {} command pages, {free} free", before.saturating_sub(free));
        } else {
            eprintln!("[gaudium] Qwen4 Direct reply steps once more for the first positions ({list}): no room in the command pages ({before} free), left out");
        }
        Ok(all)
    }

    /// The prompt block, behind every program a load needs: a load without room for its commands or the code
    /// of its kernels reads its prompts tile by tile. Its programs are gone then. The route words and the windows
    /// it had by then stay taken, no more of either than a block that loads takes.
    fn add_block(&mut self, setup: &Setup, loaded: &[u64]) -> Result<()> {
        let Some(own) = &setup.block else { return Ok(()) };
        let Some(tile) = own.tile(&setup.plans, loaded) else {
            eprintln!("[gaudium] Qwen4 Direct prompt block of {} rows: its tile has no room, left out", own.rows());
            return Ok(());
        };
        let s = &mut self.session;
        s.lease.verify()?;
        let before = s.s.free_command_pages();
        let rows = own.rows();
        let made = block::Block::prepare(s, tile, own, matches!(self.draft, Proposer::Flash(_)));
        s.block = block_if_room(rows, made)?;
        let free = s.s.free_command_pages();
        let taken = before.saturating_sub(free);
        if s.block.is_some() {
            eprintln!("[gaudium] Qwen4 Direct prompt block of {rows} rows: {taken} command pages, {free} free");
        } else {
            eprintln!("[gaudium] Qwen4 Direct prompt block of {rows} rows: no room in the command pages ({before} free), left out ({taken} pages hold code of its kernels)");
        }
        Ok(())
    }

    /// The forms of the widest tile that leave out the chunks a step does not reach yet, last of all and
    /// only into command pages nothing else took. Where the code of their kernels has no room either, the
    /// load goes on without them.
    // TODO(proof #1217): every step has a form without them.
    fn add_short_forms(&mut self, setup: &Setup) -> Result<()> {
        let s = &mut self.session;
        let Some(pair) = s.pairs.iter_mut().find(|p| p.plan.prompt_only).filter(|_| s.near) else { return Ok(()) };
        let at = setup.plans.iter().position(|p| p.rows == pair.plan.rows).ok_or("a prompt width without a plan")?;
        let short = shorter(pair.plan, setup.prefill_commit, setup.in_place, pair.forms.len());
        if short.is_empty() {
            return Ok(());
        }
        let before = s.s.free_command_pages();
        // (the kernels are staged before the first form, so without room for one there is no form)
        let n = if_room(pair.add_forms(s.s, &mut s.code, s.lease, s.buf, &setup.libraries[at], &short))?.unwrap_or(0);
        let list = short[..n].iter().map(|r| r.until.to_string()).collect::<Vec<_>>().join(", ");
        let free = s.s.free_command_pages();
        eprintln!("[gaudium] Qwen4 Direct prompt attention: {n} of {} shorter wide-tile programs ({list}): {} command pages, {free} free", short.len(), before.saturating_sub(free));
        Ok(())
    }

    /// Prepares the kept prompt positions for the prompt `widths` that loaded ([`kept::table`]).
    /// Last: a prompt width speeds up every request, so where the command space is short
    /// it is a position that is left out.
    fn keep_positions(&mut self, setup: &Setup, widths: &[u64]) -> Result<()> {
        let [slots, bytes] = setup.kept;
        if slots == 0 {
            return Ok(());
        }
        let draft = match &self.draft {
            Proposer::Flash(device) => device.kept().to_vec(),
            Proposer::Seed(_) | Proposer::Lanes(_) => Vec::new(),
        };
        let s = &mut self.session;
        let lane = s.s.alloc_hbm(kept::RECORD as u64)?;
        let (plan, model) = (&setup.plans[0], s.buf.model.span());
        let live = kept::live(model, s.buf.ids.span(), &plan.layout, &draft, lane.span())?;
        if crate::engine::direct_prefix::slot_bytes(&live) != bytes {
            return Err("a Direct prefix slot differs from its plan".into());
        }
        // (a kept position far from a prompt's end lies on whole blocks too)
        let block = setup.block.as_ref().filter(|b| b.tile(&setup.plans, widths).is_some()).map(block::Objects::rows);
        let widths: Vec<u64> = widths.iter().copied().chain(block).collect();
        let rows = kept::saved_rows(model, &plan.layout, self.spec.n_kv_heads, plan.max_ctx)?;
        let parked = kept::rows(model, &plan.layout, plan.max_ctx)?;
        self.kept = kept::Kept::prepare(s, slots, &live, lane, &widths, &rows, &[s.buf.model], parked, setup.parked)?;
        Ok(())
    }
}

impl Resident<'_, '_> {
    /// Stamps the live record with the session's prepared SRAM peak; see
    /// [`crate::engine::mem_report::note_sram_peak`].
    pub(in crate::engine::qwen4::direct) fn note_sram_peak(&self) {
        crate::engine::mem_report::note_sram_peak(self.session.live, &self.session.s);
    }

    /// Joins the other cards of `group`, once every part of the load is there. Waits for all of them.
    pub(in crate::engine::qwen4::direct) fn join(&mut self, group: &crate::engine::multi_card::relay::Group) -> Result<()> {
        let s = &mut self.session;
        let block = s.block.as_ref().ok_or("cards read prompts together in blocks, and this load has no room for one")?;
        let plan = s.pairs[0].plan;
        let shape = [self.spec.n_kv_heads, plan.max_ctx, block.rows as u64];
        let drafter = match &self.draft {
            Proposer::Flash(device) => Some(device.state()?.1),
            Proposer::Seed(_) | Proposer::Lanes(_) => None,
        };
        s.rotate = Some(rotate::open(group, s.buf.model.span(), &plan.layout, shape, &block.uses, drafter)?);
        Ok(())
    }

    /// The prompt widths that found room, whether they commit the recurrent state, and how far they read
    /// the cache in place, for the key of the files of one lane or several. After [`Resident::add_prompt_widths`].
    fn saved_tiles(&self) -> String {
        let s = &self.session;
        kept::tiles(s.pairs.iter().map(|p| (p.plan.rows, p.commits || p.plan.prompt_only)), s.in_place)
    }

    /// Keeps prompts on disk too (`--prompt-store`; [`kept::store_key`]).
    pub(in crate::engine::qwen4::direct) fn keep_on_disk(
        &mut self,
        cfg: &crate::prompt_store::Config,
        weights: &str,
        kernels: &Path,
        target: &Path,
        draft: Option<&Path>,
    ) -> Result<()> {
        use crate::{engine::direct_files::{Contents, Disk}, prompt_store::{Key, Store, FLAG_DIR}};
        if !self.kept.enabled() {
            eprintln!("[gaudium] saved prompts: off ({FLAG_DIR} needs a kept prompt position, and this load keeps none)");
            return Ok(());
        }
        let s = &self.session;
        let (plan, model) = (s.pairs[0].plan, s.buf.model.span());
        let (spans, areas) = match &self.draft {
            Proposer::Flash(device) => (device.kept().to_vec(), device.areas().to_vec()),
            Proposer::Seed(_) | Proposer::Lanes(_) => Default::default(),
        };
        let lane = self.kept.lane().ok_or("a kept position without its lane")?;
        let of = Contents {
            rows: kept::saved_rows(model, &plan.layout, self.spec.n_kv_heads, plan.max_ctx)?,
            group: kept::SAVED_GRID,
            state: kept::live(model, s.buf.ids.span(), &plan.layout, &[], lane.span())?,
            drafter: spans,
        };
        let drafter = of.drafter(draft, "as the target's")?;
        let key = kept::store_key("Qwen4 Direct 5", [kernels, target], draft, weights, plan.layout.own_weights(), self.saved_tiles(), &of)?;
        let areas = [&[s.buf.model, s.buf.ids, lane][..], &areas].concat();
        self.kept.set_disk(Disk::new(cfg, vec![Store::new(cfg, Key(key)).with_drafter(drafter)], areas, of)?)
    }

    /// While no request waits (`stop` says that one does): what the kept prompts have to do.
    pub(in crate::engine::qwen4::direct) fn idle(&mut self, stop: &mut dyn FnMut() -> bool) -> Result<()> {
        self.kept.idle(&mut self.session, stop)
    }

    /// Before a request, with nothing in flight ([`reports::Counters::before_step`]).
    pub(in crate::engine::qwen4::direct) fn before_request(&mut self, on: &mut reports::Counters) -> Result<()> {
        on.before_step(&mut *self.session.s)
    }

    /// The prefix cache's counters (`None`: this load keeps no prompt position).
    pub(in crate::engine::qwen4::direct) fn prefix_stats(&self) -> Option<crate::engine::shared::prefix_cache::PrefixStats> {
        self.kept.stats()
    }

    /// What parking did for the last request (`None`: this load parks nothing).
    pub(in crate::engine::qwen4::direct) fn park_last(&self) -> Option<crate::engine::shared::park::ParkReport> {
        self.kept.park_last()
    }

    pub(in crate::engine::qwen4::direct) fn finish_vision(&mut self) -> Result<Option<crate::vision::VisionReport>> {
        match self.vision.as_mut() {
            Some(tower) => Ok(tower.finish()),
            None => Ok(None),
        }
    }

    pub(in crate::engine::qwen4::direct) fn verify(&mut self) -> Result<()> {
        self.session.verify()?;
        self.kept.verify(&mut self.session)?;
        match &self.draft {
            Proposer::Flash(device) => device.verify(&mut self.session),
            Proposer::Seed(reset) => reset.verify(&mut self.session),
            Proposer::Lanes(_) => Ok(()),
        }
    }
}

#[cfg(test)]
mod setup_tests {
    use super::*;

    #[test]
    fn jsonl_tiles_keep_the_server_order_budget_and_count_every_reservation() -> Result<()> {
        use super::super::super::decode::resolved_fp8_spec;
        for spec in [crate::engine::qwen4::tests::spec_35b(), resolved_fp8_spec(true), resolved_fp8_spec(false)] {
            let memory = |plans: &[RowsPlan], arena, room| {
                Memory::of(&spec, Path::new("."), None, plans, None, None, 0, Default::default(), arena, None, room, (0, 0))
            };
            let planned = |plans: &[RowsPlan], arena, room| Ok(memory(plans, arena, room)?.planned());
            let limit = hbm_limit()?;
            let server = Chosen::of(&spec, KV_CHUNK, true, None, limit, planned)?;
            for mode in [WidePrompt::Off, WidePrompt::Rows128, WidePrompt::Rows256] {
                let c = Chosen::of(&spec, KV_CHUNK, true, Some(mode), limit, planned)?;
                assert_eq!(c.plans.iter().map(|p| p.rows).max(), Some(mode.rows().unwrap_or(64)));
                assert_eq!(c.room, server.room);
                let m = memory(&c.plans, c.arena, c.room)?;
                assert!(m.report.matches_plan(m.planned()) && m.planned() <= limit);
                assert!(m.report.totals().iter().all(|&n| n > 0));
            }
            assert!(Chosen::of(&spec, KV_CHUNK, false, Some(WidePrompt::Rows128), limit, planned).is_err());
        }
        Ok(())
    }

    /// A block goes with the tile it was planned for: over a narrower one, which a load may have alone, it
    /// would have another number of rows.
    #[test]
    fn a_block_without_its_tile_is_left_out() -> Result<()> {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let plans = [RowsPlan::build_replay_ctx(&spec, 64, 8192)?, RowsPlan::build_wide_prompt_ctx(&spec, 512, 8192)?, RowsPlan::build_wide_prompt_ctx(&spec, 128, 8192)?];
        for rows in [1024, 2048] {
            let block = block::Objects::of(512, rows / 512);
            assert_eq!(block.rows(), rows as u64);
            assert_eq!(block.tile(&plans, &[64, 512, 128]).map(|p| p.rows), Some(512));
            assert!(block.tile(&plans, &[64, 128]).is_none() && block.tile(&plans, &[64]).is_none());
        }
        Ok(())
    }

    /// The plan of `passes` layers of a step of `rows` rows.
    fn plan_of(rows: u64, passes: u32, stock: u32) -> Planned {
        Planned { pass: step_experts(rows, SlotShape::of_rows(rows)), passes, trimmed: 0, stock }
    }

    /// A long prompt of one word gives every row the same experts.
    #[test]
    fn a_wide_tile_of_one_word_leaves_lists_empty() {
        let zero = std::time::Duration::ZERO;
        let ran = |rows, passes: u32, slots: u32| {
            let words = passes * 128 * route_batches(rows) as u32;
            let r = Ran { sobs: [0; 8], compute_increments: 0, doorbell: zero, submit_to_drain: zero, mme_patched: 2 * slots, mme_skipped: words - 2 * slots, mme_passthrough: 0 };
            plan_of(rows, passes, 0).check(rows as usize, &r).is_ok()
        };
        // (17 slots of a layer is what a card reported for 128 rows of two words in turns)
        assert!(ran(128, 1, 17));
        // (and 366 for a block of 2048 rows of a text, more than any tile takes)
        assert!(ran(2048, 1, 366));
        for (rows, least, most) in [(64, 64, 288), (128, 16, 268), (256, 32, 284), (512, 64, 316), (1024, 128, 380), (2048, 256, 508)] {
            for passes in [1, 40] {
                assert!(ran(rows, passes, passes * least) && ran(rows, passes, passes * most), "{rows}");
                assert!(!ran(rows, passes, passes * least - 1) && !ran(rows, passes, passes * most + 1), "{rows}");
            }
        }
    }

    #[test]
    fn a_part_that_ran_other_descriptors_than_planned_is_refused() {
        let zero = std::time::Duration::ZERO;
        let ran = |mme_patched, mme_skipped, mme_passthrough| Ran {
            sobs: [0; 8], compute_increments: 0, doorbell: zero, submit_to_drain: zero, mme_patched, mme_skipped, mme_passthrough,
        };
        let check = |r: Ran| plan_of(8, 1, 5).check(8, &r);
        assert!(check(ran(100, 28, 5)).is_ok());
        for wrong in [ran(100, 28, 4), ran(100, 28, 6), ran(100, 27, 5), ran(0, 0, 5)] {
            assert!(check(wrong).unwrap_err().to_string().contains("expected stock=5"));
        }
    }

    /// The attention form for the front of the context takes a tile up to its limit, not one row
    /// past it, and the program's own takes what is left.
    #[test]
    fn a_form_replaces_whole_cores_and_nothing_else() {
        // two cores, of two parts and of one, around other parts
        let parts = ["a", "x1", "x2", "b", "y", "c"];
        let core = [false, true, true, false, true, false];
        let of = |form: Option<&[Vec<&'static str>]>| with_cores(&parts, &core, form).into_iter().copied().collect::<Vec<_>>();
        assert_eq!(of(None), parts);
        assert_eq!(of(Some(&[vec!["X"], vec!["Y1", "Y2", "Y3"]])), ["a", "X", "b", "Y1", "Y2", "Y3", "c"]);
        let one = |n| nth_core(&parts, &core, n);
        assert_eq!([one(0), one(1), one(2)], [Some(&["x1", "x2"][..]), Some(&["y"][..]), None]);
    }

    #[test]
    fn a_front_form_serves_only_tiles_that_end_inside_its_limit() {
        for ctx in [65_536u64, 262_144, 1_048_576] {
            let until = front(ctx).unwrap();
            for t in [128usize, 256, 512] {
                let edge = until as usize - t;
                assert!(serves(until, 0, t) && serves(until, edge, t));
                assert!(!serves(until, edge + 8, t) && !serves(until, edge + 64, t) && !serves(until, until as usize, t));
                assert!(serves(ctx, edge + 8, t) && serves(ctx, ctx as usize - t, t) && !serves(ctx, ctx as usize - t + 8, t));
                assert!(!serves(ctx, usize::MAX, t));
            }
        }
    }

    /// A load rounded up by one KV chunk uses flat scores for the whole context and planes for
    /// its narrow front. The same library must bind both, even without workspace for groups.
    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn a_partial_plane_load_binds_both_score_layouts() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        let spec = crate::engine::qwen4::tests::spec_35b();
        let ctx = (1 << 18) + KV_CHUNK;
        for grouped in [true, false] {
            let mut plans = [RowsPlan::build_replay_ctx(&spec, 1, ctx)?];
            let scratch = if grouped { ordered_scratch(&mut plans, None)? } else { 0 };
            let (positions, libs) = kernels(&mut plans, None, Path::new(&dir), true, scratch, None)?;
            assert_eq!(positions > 0, grouped);
            let p = &plans[0];
            let front = Reach { until: step_fronts(ctx).next().unwrap(), ..Reach::whole(p) };
            assert_eq!(p.score_planes(front.index(p)), Some(5));
            assert_eq!(p.score_planes(p.max_ctx), None);
            for reach in [behind(p).unwrap_or(Reach::whole(p)), front] {
                let mut desk = offline::Desk::new(p, p.scratch_bytes)?;
                let step = Bound {
                    p,
                    b: p.bind(desk.model, desk.scratch)?,
                    odd: false,
                    id_lines: desk.id_lines,
                    prefill_commit: true,
                }.lower_paired(desk.routes, reach)?;
                desk.count(&step.sections(p)?, &libs[0], p.rows)?;
            }
        }
        Ok(())
    }

    /// A program for the front of the context finds every kernel it launches among those of its
    /// width, in each weight format and at each length.
    #[test]
    fn the_programs_for_a_front_launch_only_staged_kernels() {
        let files = |ops: &[Work]| -> std::collections::BTreeSet<&'static str> {
            ops.iter().filter_map(|w| if let Work::Kernel(k, ..) = w { Some(k.file) } else { None }).collect()
        };
        let specs = [crate::engine::qwen4::tests::spec_35b(), super::super::super::decode::resolved_fp8_spec(true)];
        for spec in &specs {
            for (rows, ctx) in [(1, 1 << 20), (8, 1 << 20), (1, 1 << 18), (1, (1 << 18) + KV_CHUNK)] {
                let p = RowsPlan::build_replay_ctx(spec, rows, ctx).unwrap();
                let [model, scratch, id_lines, storage] = step_spans(&p, ROUTE_ARENA).unwrap();
                let bound = Bound { p: &p, b: p.bind(model, scratch).unwrap(), odd: false, id_lines, prefill_commit: false };
                let mut staged = files(&bound.lower(storage).unwrap().ops);
                let forms = step_forms(&p, 0).unwrap();
                assert_eq!(forms.len(), usize::from(ctx == (1 << 18) + KV_CHUNK));
                for reach in forms {
                    let step = bound.lower_reach(storage, reach).unwrap();
                    for core in step.split(&p, true).unwrap().iter().filter(|part| part.core) {
                        staged.extend(files(core.ops));
                    }
                }
                for until in step_fronts(ctx) {
                    let front = files(&bound.lower_paired(storage, Reach { until, in_place: false, behind: false }).unwrap().ops);
                    assert!(front.is_subset(&staged), "T{rows} {ctx} {until}: {:?}", front.difference(&staged));
                }
            }
        }
    }

    /// Only a front that a shorter one with groups stands before leaves the groups out, and then every
    /// step finds a program that adds its rows in their order.
    #[test]
    fn a_front_behind_the_groups_needs_a_shorter_one_before_them() {
        let reach = |until, behind| Reach { until, in_place: false, behind };
        let (long, short, groups) = (1 << 18, 1 << 16, 1 << 15);
        for rows in [1, 2, 4, 8] {
            let next = |until, has: &[Reach]| front_to(until, groups, rows, has.iter().copied());
            assert_eq!(next(short, &[]), reach(short, false));
            assert_eq!(next(long, &[reach(short, false)]), reach(long, true));
            // (the shorter one found no room, or serves no step up to the groups' end)
            assert_eq!(next(long, &[]), reach(long, false));
            assert_eq!(next(long, &[reach(groups, false)]), reach(long, false));
            assert_eq!(next(long, &[reach(short, true)]), reach(long, false));
            assert_eq!(next(long, &[Reach { in_place: true, ..reach(short, false) }]), reach(long, false));
            assert_eq!(next(short, &[reach(long, false)]), reach(short, false));
            assert_eq!(front_to(long, 0, rows, [reach(short, false)].into_iter()), reach(long, false), "no row takes groups");
            // every step before the end of the groups is served by the shorter front
            assert!((0..groups).step_by(97).all(|pos| serves(short, pos as usize, rows as usize)));
        }
    }

    #[test]
    fn only_a_shortage_of_command_pages_leaves_a_prompt_width_out() {
        let sdk = "insufficient free shared HBM command pages";
        assert!(short_of_pages(&format!("prepare T64 odd=true part 3 (812 nodes, 40 pages available): {sdk}")));
        assert!(short_of_pages(&format!("draft T32: {sdk}")));
        assert!(short_of_pages("prepare T32 odd=true part 0 (3397 nodes, 1847 pages available): invalid packet length or count"));
        assert!(!short_of_pages("invalid packet length or count"));
        assert!(!short_of_pages("route offset drift"));
        for (released, short) in [(Ok(()), true), (Err("a program is lost".into()), false)] {
            let e = super::super::cleanup::finish::<()>(Err(NO_PAGES.into()), "release prompt pair", released).unwrap_err();
            assert_eq!(short_of_pages(&e.to_string()), short, "{e}");
        }
        assert!([1, 2, 4, 8].iter().all(|&t| !prompt_only(t)) && prompt_only(32) && prompt_only(64));
    }

    /// The programs a load can do without stay away where the session has no room for their commands or
    /// for the code of their kernels, and only there.
    #[test]
    fn an_optional_part_stays_away_only_where_it_finds_no_room() {
        let full = [CODE_WINDOW_REFUSALS[0], CODE_WINDOW_REFUSALS[1], NO_PAGES];
        for why in full {
            assert!(if_room::<()>(Err(why.into())).unwrap().is_none(), "{why}");
            assert!(if_room::<()>(Err(format!("T8 front 262144: {why}").into())).unwrap().is_none(), "{why}");
            // a want of room behind which something was not given back ends the load with both reasons
            let undone = |undo| if_room(super::super::cleanup::finish::<()>(Err(why.into()), "release incomplete front", undo));
            assert!(undone(Ok(())).unwrap().is_none());
            let lost = undone(Err("a program is lost".into())).unwrap_err().to_string();
            assert!(lost.starts_with(why) && lost.contains("a program is lost"), "{lost}");
            assert!(if_room::<()>(Err(format!("{why} (close: the card is lost)").into())).is_err());
        }
        let broken = [
            "TPC kernel code readback mismatch",
            "stale kernel code reservation",
            "shared pool code underflow",
            "DAG session tainted by previous hardware or transfer error",
            "upload kernel code: DMA timed out",
            "invalid packet length or count",
            "parity changes the schedule",
            STOPPED_BETWEEN_PROGRAMS,
        ];
        for why in broken {
            assert_eq!(if_room::<()>(Err(why.into())).unwrap_err().to_string(), why);
        }
        assert_eq!(if_room(Ok(3)).unwrap(), Some(3));
        // (the programs a load needs have no such way out: the refusal reaches the load, and gives the card back)
        for why in CODE_WINDOW_REFUSALS {
            assert!(!short_of_pages(why) && !short_of_pages(&format!("Direct prompt width T64: {why}")), "{why}");
        }
    }

    /// A prompt block that finds room for some of its kernels only: the load goes on without it, the windows it
    /// had by then serve the parts behind it, and nothing is staged twice. A block that fails for any other
    /// reason, or leaves something behind, ends the load.
    #[test]
    fn a_prompt_block_without_room_for_its_code_is_left_out() {
        // a session with `room` windows left, which refuses the next one before it changes anything
        struct Pool { room: usize, made: usize }
        impl Pool {
            fn stage(&mut self, code: &mut Code<usize>, kernels: &[u8], why: &str) -> Result<Vec<usize>> {
                let windows = kernels.iter().map(|&k| code.window(vec![k], || {
                    self.room = self.room.checked_sub(1).ok_or(why)?;
                    self.made += 1;
                    Ok(self.made)
                }));
                windows.collect()
            }
        }
        const TILE: [u8; 2] = [1, 2];
        const BLOCK: [u8; 4] = [2, 3, 4, 5];
        for why in CODE_WINDOW_REFUSALS {
            for room in 0..=3 {
                let (mut pool, mut code) = (Pool { room: 2 + room, made: 0 }, Code(vec![]));
                let tile = pool.stage(&mut code, &TILE, why).unwrap();
                let block = block_if_room(2048, pool.stage(&mut code, &BLOCK, why).map(Some)).unwrap();
                assert_eq!(block.is_some(), room == 3, "{room} windows");
                // what it had stays, and no more than a block that loads takes
                assert_eq!((pool.room, pool.made, code.0.len()), (0, 2 + room, 2 + room));
                // the tiles have their code, and a part behind it takes none for what is there
                assert_eq!(pool.stage(&mut code, &TILE, why).unwrap(), tile);
                assert_eq!(pool.stage(&mut code, &BLOCK[..1 + room], why).unwrap().len(), 1 + room);
                assert_eq!(pool.made, 2 + room);
            }
        }
        assert_eq!(block_if_room::<()>(2048, Ok(None)).unwrap(), None);
        assert_eq!(block_if_room::<()>(2048, Err(format!("prepare block: {NO_PAGES}").into())).unwrap(), None);
        for why in [
            "TPC kernel code readback mismatch",
            "route words of a prompt block differ",
            "a prompt block without its workspace or its state copies",
            "block of 2048 rows, launch 3: unexpected completion plan: []",
            "DAG session tainted by previous hardware or transfer error",
            "kernel digest mismatch",
            STOPPED_BETWEEN_PROGRAMS,
        ] {
            let e = block_if_room::<()>(2048, Err(why.into())).unwrap_err().to_string();
            assert_eq!(e, format!("Direct prompt block of 2048 rows: {why}"));
        }
        for why in CODE_WINDOW_REFUSALS.into_iter().chain([NO_PAGES]) {
            let lost = super::super::cleanup::finish(Err(why.into()), "release a prompt block", Err("a program is lost".into()));
            let e = block_if_room::<()>(2048, lost).unwrap_err().to_string();
            assert!(e.contains(why) && e.contains("a program is lost"), "{e}");
        }
    }

    /// The front that the steps of the whole context stand behind took the last route words and found no room
    /// for its code. Those steps are prepared again over the whole context, in the words they have.
    #[test]
    fn steps_prepared_again_need_no_words_beside_those_a_lost_front_took() -> Result<()> {
        let ctx = 1 << 20;
        for spec in [crate::engine::qwen4::tests::spec_35b(), super::super::super::decode::resolved_fp8_spec(true)] {
            for rows in [1, 2, 4, 8] {
                let mut p = RowsPlan::build_replay_ctx(&spec, rows, ctx)?;
                p.group(in_place::positions(ctx))?;
                let p = &p;
                assert!(behind(p).is_some(), "T{rows} needs a front");
                let front = Reach { until: step_fronts(ctx).last().unwrap(), ..Reach::whole(p) };
                let [table, short, whole] = [route_bytes(p)?, reach_route_bytes(p, front)?, reach_route_bytes(p, Reach::whole(p))?];
                let [model, scratch, id_lines, space] = step_spans(p, ROUTE_ARENA)?;
                let mut arena = Arena::hbm(space.address(), table + short)?;
                let mut take = |bytes| Ok(arena.persistent(bytes, CACHE_LINE)?);
                let own = route_words(None, |s: &Span| s.bytes(), table, &mut take)?.unwrap();
                let lost = route_words(None, |s: &Span| s.bytes(), short, &mut take)?.unwrap();
                assert!(!own.overlaps(lost));
                // nothing is left, so a second table for the whole context finds no place
                assert!(route_words(None, |s: &Span| s.bytes(), whole, &mut take)?.is_none(), "T{rows}");
                let again = route_words(Some(own), |s| s.bytes(), whole, |_| Err("a step prepared again took words".into()))?;
                assert_eq!(again, Some(own));
                for odd in [false, true] {
                    let step = Bound { p, b: p.bind(model, scratch)?, odd, id_lines, prefill_commit: true }.lower_paired(own, Reach::whole(p))?;
                    let words: u64 = step.ops.iter().map(|op| u64::from(op.wds())).sum();
                    assert!(4 * words <= own.bytes(), "T{rows} odd={odd}");
                }
                assert!(route_words(Some(own), |_| whole - CACHE_LINE, whole, |_| unreachable!()).is_err());
            }
        }
        // any other failure of the arena ends the load
        let broken = route_words::<()>(None, |_| 0, 128, |_| Err("DAG session tainted by previous hardware or transfer error".into()));
        assert!(broken.is_err());
        Ok(())
    }

    #[test]
    fn preparation_rollback_failure_disables_serving_capacity_fallbacks() {
        use crate::engine::{direct_prefix, direct_refusal};
        use g2cf_exec::packets::PacketError;

        struct Settled;

        impl direct_refusal::Session for Settled {
            fn settle(&mut self) -> std::result::Result<(), String> {
                Ok(())
            }

            fn close(self) -> std::result::Result<(), String> {
                Ok(())
            }
        }

        const RELEASE: &str = "missing Compact MME table slot during release";
        for released in [true, false] {
            let mut attempted = Vec::new();
            let error = direct_prefix::each(
                &mut attempted,
                [0, 1],
                |_, item| {
                    if item == 0 {
                        Ok(item)
                    } else {
                        Err(PacketError::CommandSpace.into())
                    }
                },
                |attempted, item| {
                    attempted.push(item);
                    if released { Ok(()) } else { Err(RELEASE.into()) }
                },
            )
            .unwrap_err();
            assert_eq!(attempted, [0]);
            assert_eq!(
                error.downcast_ref::<PacketError>(),
                released.then_some(&PacketError::CommandSpace),
            );
            let why = format!("(40 pages available): {error}");
            assert!(why.contains(&PacketError::CommandSpace.to_string()));
            assert_eq!(why.contains(RELEASE), !released);
            assert_eq!(direct_prefix::short_of_pages(&why), released);
            assert_eq!(short_of_pages(&why), released);
            assert_eq!(direct_refusal::left_something(&why), !released);
            assert_eq!(
                direct_refusal::is_refused(&direct_refusal::settled(why, &mut Settled)),
                released,
            );
        }
    }

    /// At the longest context every format still reads its prompt in 128-row tiles beside a picture
    /// encoder and DFlash2, with the larger command arena, whose pages hold the reply steps' programs for the
    /// front of the context.
    #[test]
    fn the_longest_context_keeps_a_wide_tile_beside_pictures() {
        use super::super::super::{decode::resolved_fp8_spec, draft};
        let ctx = 1_048_576;
        let vs = crate::vision::test_util::qwen38_vision_spec();
        let site = Site::Card(crate::engine::direct_vit::qwen_vl::tower(&crate::vision::VisionSpec { out_hidden: 2048, ..vs }, 4096).unwrap());
        let mut some = resolved_fp8_spec(true);
        some.bf16_sites = ["L0_me", "L2_core", "L3_core", "L7_me", "L39_me"].map(str::to_owned).into();
        let specs = [("BF16", crate::engine::qwen4::tests::spec_35b()), ("FP8", resolved_fp8_spec(true)), ("FP8 experts", resolved_fp8_spec(false)), ("FP8 with BF16 sites", some)];
        std::thread::scope(|scope| {
            for (name, spec) in &specs {
                let site = &site;
                scope.spawn(move || {
                    let limit = hbm_limit().unwrap();
                    let nic = DirectPlan::planned(crate::engine::qwen4::insight::tap_model(spec), ctx, true, true, true).unwrap().hbm_bytes() + taps::BYTES;
                    // DFlash2 beside every width that feeds it, as `speculate::Plans::memory` counts it
                    let mut cfg = crate::engine::qwen4::tests::drafter_cfg();
                    cfg.nvd = 98_304;
                    cfg.plan_context(ctx, 64, true);
                    let nets: Vec<_> = draft::WIDTHS.iter().map(|&rows| draft::DraftPlan::build(spec, &cfg, draft::Geometry { rows, lmax: ctx }).unwrap()).collect();
                    let drafter = nets[0].storage.bytes() + nets.iter().map(|p| p.scratch_bytes(draft::Layout::Whole)).max().unwrap() + 5 * 4096 * 64;
                    let planned = |plans: &[RowsPlan], arena, room| {
                        Ok(Memory::of(spec, Path::new("."), None, plans, None, Some(site), 0, Default::default(), arena, None, room, (0, 0))?.planned() + nic + drafter)
                    };
                    let c = Chosen::of(spec, ctx, true, None, limit, planned).unwrap();
                    let widths: Vec<u64> = c.plans.iter().map(|p| p.rows).collect();
                    eprintln!("{name}: {widths:?}, drafter {drafter}, NIC {nic}, {:.2} of {:.2} GiB", planned(&c.plans, c.arena, c.room).unwrap() as f64 / (1u64 << 30) as f64, limit as f64 / (1u64 << 30) as f64);
                    assert!(c.prefill_commit && widths.iter().any(|&t| t >= 128), "{name}: {widths:?}");
                    assert_eq!(c.arena, ARENAS[0], "{name}");
                });
            }
        });
    }

    /// A load that reads its whole context in place holds no program that gathers, at any prompt width.
    #[test]
    fn a_context_read_in_place_to_its_end_loads_no_gather() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        const CTX: u64 = 16_384;
        for t in [32, 64, 512] {
            let p = if t > 64 { RowsPlan::build_wide_prompt_ctx(&spec, t, CTX) } else { RowsPlan::build_replay_ctx(&spec, t, CTX) }.unwrap();
            let gathers = |cores: Cores| {
                let [model, scratch, id_lines, storage] = step_spans(&p, ROUTE_ARENA).unwrap();
                let bound = Bound { p: &p, b: p.bind(model, scratch).unwrap(), odd: false, id_lines, prefill_commit: !p.prompt_only };
                bound.lower_paired(storage, cores.reach(&p)).unwrap().labels.iter().filter(|l| l.contains("_qsa_gather")).count()
            };
            let whole = Cores::of(&p, true, CTX);
            assert_eq!(whole, Cores::InPlace { apart: t > 64 }, "T{t}");
            assert_eq!(gathers(whole), 0, "T{t}");
            // one position short of it, or tiles that do not commit: a program that gathers stays
            for other in [Cores::of(&p, true, CTX - KV_CHUNK), Cores::of(&p, false, CTX), Cores::of(&p, true, 0)] {
                assert!(gathers(other) > 0, "T{t} {other:?}");
            }
        }
    }

    /// A lane of 4,096 positions is one chunk: the widest tile reads it in place, and there is no shorter form.
    #[test]
    fn a_context_of_one_chunk_has_no_shorter_form() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        for (chunks, want) in [(1, vec![]), (2, vec![1]), (8, vec![4, 2, 1]), (16, vec![4, 2, 1])] {
            let ctx = chunks * KV_CHUNK;
            let p = RowsPlan::build_wide_prompt_ctx(&spec, 512, ctx).unwrap();
            let positions = in_place::positions(ctx);
            // (the program that reaches all positions in place is a form of its own where another one gathers)
            let loaded = usize::from(positions < ctx);
            let short: Vec<_> = shorter(&p, true, positions, loaded).iter().map(|r| r.until / KV_CHUNK).collect();
            assert_eq!(short, want, "{chunks} chunks");
        }
    }

    #[test]
    fn the_command_arena_never_costs_a_load_its_context() {
        let [large, small] = ARENAS;
        assert!(large > small && large % 4096 == 0);
        for rest in [0u64, 1 << 30, 90 << 30] {
            let plan = |arena| Ok(rest + arena);
            // The larger arena at an exact fit, the smaller one from a byte less, and also when
            // neither fits: the caller refuses that plan with its numbers.
            assert_eq!(command_arena(true, rest + large, plan).unwrap(), large);
            assert_eq!(command_arena(true, rest + large - 1, plan).unwrap(), small);
            assert_eq!(command_arena(true, rest + small, plan).unwrap(), small);
            assert_eq!(command_arena(true, rest, plan).unwrap(), small);
            assert_eq!(command_arena(false, u64::MAX, plan).unwrap(), small, "no prompt width");
        }
        assert!(command_arena(true, 0, |_| Err("no plan".into())).is_err());
    }

    /// A partially non-finite row whose first cache line is finite (e.g. NaN or +/-Inf past
    /// `CACHE_LINE` bytes) must still be flagged by `scan_not_finite_rows` so single-lane greedy
    /// refuses token 0 and marks `old_rows::OldRows` spoiled.
    #[test]
    fn scan_not_finite_rows_detects_partial_nonfinite_after_first_cache_line_for_single_lane() {
        let row_bytes = 2 * VOCAB;
        let base = 0x1001_6000_0000_0000u64;
        let mut arena = Arena::hbm(base, 4 * row_bytes as u64).unwrap();
        let logits = arena.persistent(2 * row_bytes as u64, CACHE_LINE).unwrap();
        let finite_bf16 = 0x3f80u16.to_le_bytes(); // +1.0

        for &(bad_bits, bad_index, label) in &[
            (0x7fc0u16, (CACHE_LINE as usize / 2) + 7, "qNaN past first cache line"),
            (0x7f80u16, VOCAB - 1, "+Inf at last vocab entry"),
            (0xff80u16, VOCAB - 1, "-Inf at last vocab entry"),
        ] {
            let mut backing = vec![0u8; 2 * row_bytes];
            for chunk in backing.chunks_exact_mut(2) {
                chunk.copy_from_slice(&finite_bf16);
            }
            // Row 0 has a finite first cache line and a single non-finite entry later in the row.
            backing[bad_index * 2..bad_index * 2 + 2].copy_from_slice(&bad_bits.to_le_bytes());
            // Confirm the first cache line itself looks completely finite (what the old bug read).
            assert!(crate::engine::qwen4::direct::finite(&[&backing[..CACHE_LINE as usize]]).is_ok(), "{label}");

            let mut read_spans = Vec::new();
            let tokens = [0i32, 0i32]; // row 0: partial non-finite (NO_PICK); row 1: genuine finite token 0
            let bad = scan_not_finite_rows(&tokens, logits, |_| true, |_| true, |span| {
                read_spans.push(span);
                let off = (span.address() - logits.address()) as usize;
                let len = span.bytes() as usize;
                Ok(backing[off..off + len].to_vec())
            })
            .unwrap();

            assert_eq!(bad, vec![0], "{label}: only row 0 should be flagged non-finite");
            assert_eq!(
                read_spans.iter().map(|s| s.bytes()).collect::<Vec<_>>(),
                vec![row_bytes as u64, row_bytes as u64],
                "{label}: every asked pick==0 row must be read across all 2*VOCAB bytes"
            );

            // Single-lane path: `old_rows.read(not_finite.is_empty())` marks old rows bad, and
            // `bad.contains(&0)` refuses to emit token 0.
            let mut old = old_rows::OldRows::default();
            old.step();
            old.read(bad.is_empty());
            assert!(old.bad() && old.unsure(), "{label}: single-lane old_rows must be spoiled");
        }
    }

    /// In `step_shared` with 1 active lane of 4 (`t = 4`, `used = 2`, 3 parked lanes), using the
    /// production `shared_live_mask`:
    /// - Idle/parked/unused rows with `pick == 0` trigger ONLY `CACHE_LINE` (128 B) reads (never
    ///   full `2 * VOCAB` reads), and `pick != 0` triggers zero reads.
    /// - Only `live` active rows with `pick == 0` trigger full `2 * VOCAB` reads (catching partial
    ///   NaN/Inf past the first cache line).
    #[test]
    fn step_shared_reads_cache_line_for_parked_and_full_row_for_live() {
        let (lanes, t, active_lane, used) = (4usize, 4usize, 1usize, 2usize);
        let total_rows = lanes * t;
        let row_bytes = 2 * VOCAB;
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, (total_rows as u64 + 1) * row_bytes as u64).unwrap();
        let logits = arena.persistent(total_rows as u64 * row_bytes as u64, CACHE_LINE).unwrap();
        let live = shared_live_mask((0..lanes).map(|seat| if seat == active_lane { used } else { 0 }), t);
        assert_eq!(live.iter().filter(|&&v| v).count(), used);

        let finite_bf16 = 0x3f80u16.to_le_bytes();
        let make_slice = |len: usize, poison_at: Option<(usize, u16)>| {
            let mut buf = vec![0u8; len];
            for chunk in buf.chunks_exact_mut(2) {
                chunk.copy_from_slice(&finite_bf16);
            }
            if let Some((idx, bits)) = poison_at {
                if idx * 2 + 2 <= len {
                    buf[idx * 2..idx * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
            buf
        };
        let active_row0 = active_lane * t;
        let active_row1 = active_lane * t + 1;

        // Case A: active rows pick != 0, 14 parked/unused rows pick == 0 (finite) -> 0 full-row reads,
        // only 128-byte CACHE_LINE checks on the 14 parked/unused rows.
        {
            let mut picks = vec![0i32; total_rows];
            picks[active_row0] = 42;
            picks[active_row1] = 99;
            let mut reads = Vec::new();
            let bad = scan_not_finite_rows(
                &picks,
                logits,
                |_| true,
                |r| live.get(r).copied().unwrap_or(false),
                |span| {
                    reads.push(span);
                    Ok(make_slice(span.bytes() as usize, None))
                },
            )
            .unwrap();
            assert_eq!(reads.len(), 14);
            assert!(reads.iter().all(|s| s.bytes() == CACHE_LINE), "idle/parked/unused must read only CACHE_LINE");
            assert!(bad.is_empty());
        }

        // Case B: active row 0 has genuine finite pick == 0, 1 parked row picks == 0, other idle pick != 0
        // -> active row 0 reads full 2*VOCAB, parked row reads CACHE_LINE, non-zero picks read nothing.
        {
            let mut picks = vec![7i32; total_rows];
            picks[active_row0] = 0;
            picks[active_row1] = 99;
            picks[0] = 0; // parked lane 0 row 0
            let mut reads = Vec::new();
            let bad = scan_not_finite_rows(
                &picks,
                logits,
                |_| true,
                |r| live.get(r).copied().unwrap_or(false),
                |span| {
                    reads.push(span);
                    Ok(make_slice(span.bytes() as usize, None))
                },
            )
            .unwrap();
            assert_eq!(reads.len(), 2);
            assert_eq!((reads[0].address(), reads[0].bytes()), (logits.address(), CACHE_LINE));
            assert_eq!(
                (reads[1].address(), reads[1].bytes()),
                (logits.address() + active_row0 as u64 * row_bytes as u64, row_bytes as u64)
            );
            assert!(bad.is_empty());
        }

        // Case C: active row 1 has finite first cache line + qNaN past CACHE_LINE (pick == 0) ->
        // read across full 2*VOCAB bytes and flagged; parked rows at pick == 0 read only CACHE_LINE.
        {
            let mut picks = vec![0i32; total_rows];
            picks[active_row0] = 42;
            picks[active_row1] = 0;
            let mut reads = Vec::new();
            let bad = scan_not_finite_rows(
                &picks,
                logits,
                |_| true,
                |r| live.get(r).copied().unwrap_or(false),
                |span| {
                    reads.push(span);
                    let row = ((span.address() - logits.address()) / row_bytes as u64) as usize;
                    let poison = (row == active_row1).then_some(((CACHE_LINE as usize / 2) + 5, 0x7fc0u16));
                    Ok(make_slice(span.bytes() as usize, poison))
                },
            )
            .unwrap();
            let full_reads: Vec<_> = reads.iter().filter(|s| s.bytes() == row_bytes as u64).collect();
            assert_eq!(full_reads.len(), 1, "only the 1 live active pick==0 row may read 2*VOCAB");
            assert_eq!(full_reads[0].address(), logits.address() + active_row1 as u64 * row_bytes as u64);
            assert!(reads.iter().filter(|s| s.bytes() != row_bytes as u64).all(|s| s.bytes() == CACHE_LINE));
            assert_eq!(bad, vec![active_row1]);
        }
    }

    /// A DFlash2 verifier reads prompts in 64-row tiles wherever they fit beside the verify
    /// widths, on the release objects (`GAUDIUM_KERNELS`) and the checkpoints
    /// (`GAUDIUM_QWEN4_DIR`, `GAUDIUM_DFLASH2_DIR`).
    #[test]
    #[ignore = "reads the release objects and both checkpoints"]
    fn dflash2_verifiers_take_the_widest_prompt_tiles_that_fit() {
        let pins = std::path::PathBuf::from(std::env::var("GAUDIUM_KERNELS").unwrap());
        let model = std::path::PathBuf::from(std::env::var("GAUDIUM_QWEN4_DIR").unwrap());
        let drafter = std::path::PathBuf::from(std::env::var("GAUDIUM_DFLASH2_DIR").unwrap());
        let mut spec = crate::engine::model_spec(&model).unwrap();
        spec.moe_routed = true;
        for ctx in [4096u64, 131_072, 262_144, 524_288, 1_048_576] {
            let t = Instant::now();
            match Setup::build(&spec, &pins, Some(&drafter), ctx, None, None, 1, Default::default(), None, None) {
                Ok(s) => {
                    let widths: Vec<u64> = s.plans.iter().map(|p| p.rows).collect();
                    assert_eq!(&widths[..4], &[1, 2, 4, 8]);
                    assert!(s.report.total_bytes() <= hbm_limit().unwrap() || widths.len() == 4);
                    eprintln!(
                    "ctx={ctx} widths={:?} planned={:.2}GiB arena={}MiB scratch={:.2}GiB commit={} ({:.1}s)",
                    s.plans.iter().map(|p| p.rows).collect::<Vec<_>>(),
                    s.report.total_bytes() as f64 / (1u64 << 30) as f64,
                    s.config.shared_bytes.div_ceil(1 << 20),
                    s.scratch as f64 / (1u64 << 30) as f64,
                    s.prefill_commit,
                    t.elapsed().as_secs_f64()
                )}
                Err(e) => panic!("ctx={ctx}: {e}"),
            }
        }
        // A served load also holds a card vision tower, the NIC observatory buffers and kept prompt
        // positions: every prompt width up to 64 rows still fits beside them at 1M, and the wide
        // tile joins them at 262,144 (at 1M: `the_longest_context_keeps_a_wide_tile_beside_pictures`).
        let vs = crate::vision::VisionSpec::from_model_dir(&model).unwrap();
        let site = Site::Card(crate::engine::direct_vit::qwen_vl::tower(&vs, 4096).unwrap());
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        for (ctx, slots) in [(262_144, 8), (1_048_576, 0)] {
            let taps =
                DirectPlan::planned(crate::engine::qwen4::insight::tap_model(&spec), ctx, true, true, true).unwrap();
            let s = Setup::build(&spec, &pins, Some(&drafter), ctx, Some(&taps), Some(&site), slots, Default::default(), None, None).unwrap();
            let widths: Vec<u64> = s.plans.iter().map(|p| p.rows).collect();
            let planned = s.report.total_bytes();
            let narrow = Memory::of(
                &spec, &pins, Some(&drafter), &s.plans[..WIDTHS.len()], Some(&taps), Some(&site), slots, Default::default(), ARENAS[1], None, 0, (0, 0),
            )
            .unwrap();
            eprintln!(
                "served ctx={ctx} widths={widths:?} planned={:.2}GiB arena={}MiB, up to 64 rows {:.2}GiB",
                gib(planned),
                s.config.shared_bytes.div_ceil(1 << 20),
                gib(narrow.report.total_bytes())
            );
            assert!(planned <= hbm_limit().unwrap() && widths.starts_with(&WIDTHS));
            assert!(ctx > 262_144 || (widths.len() > WIDTHS.len()) == s.prefill_commit);
            // The wide tile leaves the later loads their command pages only in the larger arena.
            assert!(widths.len() == WIDTHS.len() || s.config.shared_bytes == ARENAS[0]);
            // More positions than the card holds take neither a width nor the arena: their count
            // gives way (`direct_prefix::fit_kept`).
            if slots > 0 {
                let many = Setup::build(&spec, &pins, Some(&drafter), ctx, Some(&taps), Some(&site), 64, Default::default(), None, None).unwrap();
                assert!(many.report.total_bytes() > hbm_limit().unwrap());
                assert_eq!(many.plans.iter().map(|p| p.rows).collect::<Vec<_>>(), widths);
                assert_eq!(many.config.shared_bytes, s.config.shared_bytes);
                // a plan counted again is the plan built with that count
                let parked = kept::Parked { slots: 2, rows: 4096 };
                let mut again = many;
                again.recount(&spec, &pins, Some(&drafter), Some(&taps), Some(&site), slots, parked).unwrap();
                let built = Setup::build(&spec, &pins, Some(&drafter), ctx, Some(&taps), Some(&site), slots, parked, None, None).unwrap();
                let read = |s: &Setup| (s.report.totals(), s.report.total_bytes(), s.scratch, s.kept, format!("{:?}", s.config), s.block.as_ref().map(|b| b.scratch));
                assert_eq!(read(&again), read(&built));
                assert!(again.recount(&spec, &pins, Some(&drafter), Some(&taps), Some(&site), 0, Default::default()).is_err());
            }
        }
    }
}
