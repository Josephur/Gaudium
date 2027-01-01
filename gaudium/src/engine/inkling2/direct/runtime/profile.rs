//! `--profile` of Inkling 2 Direct: the programs of the last step and prompt tile, timed one by one and written to files as they are measured.
//!
//! A graph is measured in pieces that the engine never runs alone. A piece that begins in the middle reads
//! results of the operations before it, and those lie in a scratch that later operations and other graphs
//! use too. [`Stored`] knows what is still there, and what is missing is computed again before the piece
//! runs. A router on leftover bytes names whatever expert they give, none at all where its scores are not
//! finite, and the firmware refuses the route word (#1209).
//!
//! A piece the session refuses while it plans was never sent, so the rest goes on. Behind a failure of one
//! that was sent, whatever the session says of itself, nothing more is. The files keep what was measured until then and say why they end.

use super::*;
use crate::engine::direct_order::{overlap, Access};
use crate::engine::direct_refusal::{of_planning, Session};
use std::io::Write;
use std::ops::Range;

/// Runs of a piece whose median is its time.
const RUNS: usize = 21;

/// Which operations of a graph have their results in the scratch, while pieces of it run in any order.
struct Stored {
    /// What each operation reads and writes, by address.
    touches: Vec<Access>,
    /// The operations whose results each one reads from the scratch.
    from: Vec<Vec<usize>>,
    /// The bytes of the scratch each one writes.
    writes: Vec<Vec<Range<u64>>>,
    there: Vec<bool>,
}

impl Stored {
    /// Nothing of the graph `l` has run yet.
    fn new(l: &Lowered, spans: &[Span]) -> Result<Self> {
        let mut writers: Vec<Vec<(usize, &lower::Operand)>> = vec![Vec::new(); l.buffers.len()];
        let (mut from, mut writes) = (Vec::with_capacity(l.ops.len()), Vec::with_capacity(l.ops.len()));
        for (i, op) in l.ops.iter().enumerate() {
            let scratch = |v: &&lower::Operand| !l.buffers[v.buffer].persistent;
            let of = |v: &lower::Operand| writers[v.buffer].iter().filter(|(_, o)| o.meets(v)).map(|w| w.0).collect::<Vec<_>>();
            from.push(op.inputs.iter().filter(scratch).flat_map(of).collect());
            let mut bytes = Vec::new();
            for v in op.outputs.iter().filter(scratch) {
                // (what is written again has the later writer alone)
                writers[v.buffer].retain(|(_, o)| o.offset < v.offset || o.offset + o.bytes > v.offset + v.bytes);
                writers[v.buffer].push((i, v));
                let at = bind::view(spans, v)?;
                bytes.push(at.address()..at.address() + at.bytes());
            }
            writes.push(bytes);
        }
        Ok(Self { touches: bind::accesses(l, spans)?, from, writes, there: vec![false; l.ops.len()] })
    }

    /// Whether all that the operations `ops` read of the scratch from operations before them is there.
    // TODO(proof #1217): true only if the last write to every such byte was made by the operation the graph
    // names as its writer, in a run whose own reads were there too.
    fn ready(&self, ops: &Range<usize>) -> bool {
        ops.clone().all(|i| self.from[i].iter().all(|&w| w >= ops.start || self.there[w]))
    }

    /// The operations `ops` ran in their order, the last of them to its end or not.
    // TODO(proof #1217): no operation counts as there once another wrote a byte of its results.
    fn ran(&mut self, ops: Range<usize>, whole: bool) {
        for i in ops {
            for j in (0..self.there.len()).filter(|&j| j != i) {
                self.there[j] = self.there[j] && !overlap(&self.writes[i], &self.writes[j]);
            }
            self.there[i] = whole;
        }
    }

    /// Whether the operations `ops` find the same inputs in every one of several runs: none of them writes
    /// over what one before it read or wrote.
    // TODO(proof #1217): true only if a run of `ops` leaves every byte they read from outside as it was.
    fn repeats(&self, ops: &Range<usize>) -> bool {
        ops.clone().all(|i| {
            let new = &self.touches[i].writes;
            (ops.start..i).all(|j| !overlap(new, &self.touches[j].reads) && !overlap(new, &self.touches[j].writes))
        })
    }
}

/// One graph to measure, bound to its places.
struct Part {
    what: String,
    l: Lowered,
    spans: Vec<Span>,
    edges: Vec<Vec<usize>>,
    stored: Stored,
    /// The pages its attention reads and the SRAM their units take in turn, where it attends by [`pages`].
    pages: Option<(u64, Span)>,
}

impl Part {
    fn new(what: String, l: Lowered, names: &BTreeMap<String, Span>, scratch: Span) -> Result<Self> {
        let spans = bind::spans(&l, names, scratch)?;
        let (edges, stored) = (bind::edges(&l, &spans)?, Stored::new(&l, &spans)?);
        Ok(Self { what, l, spans, edges, stored, pages: None })
    }

    fn nodes(&self, op: usize) -> Result<usize> {
        program::Size::of(&self.l.ops[op], &self.spans).map(|z| z.nodes)
    }

    fn program(&self, ops: Range<usize>) -> Result<program::Program> {
        let nodes = ops.clone().map(|i| self.nodes(i)).sum::<Result<usize>>()?;
        Ok(program::Program { ops, nodes })
    }

    /// The first page of each program that `p` runs as: groups of pages, or itself alone (none).
    // TODO(proof #1217): the groups of a program of pages are those a served tile runs, each once.
    fn groups(&self, p: &program::Program) -> Result<Vec<Option<u64>>> {
        match (&self.l.ops[p.ops.start].work, self.pages) {
            (lower::Work::Pages(_), Some((count, _))) => Ok(pages::Part::all(count)
                .filter_map(|part| if let pages::Part::Pages(first) = part { Some(Some(first)) } else { None })
                .collect()),
            (lower::Work::Pages(_), None) => Err(format!("{}: pages without their SRAM", self.what)),
            _ => Ok(vec![None]),
        }
    }

    /// The pieces of the pages from `first` on, their order and their SRAM.
    fn group(&self, p: &program::Program, first: u64) -> Result<(Vec<pages::Piece>, Vec<(usize, usize)>, Span)> {
        let op = &self.l.ops[p.ops.start];
        let (lower::Work::Pages(paged), Some((_, sram))) = (&op.work, self.pages) else { return Err(format!("{}: no pages", op.node)) };
        let (pieces, order) = paged.group(op, &self.spans, first, sram)?;
        Ok((pieces, order, sram))
    }

    /// The programs that compute what the operations `ops` read from the scratch: none where it is there,
    /// else those of everything before them.
    fn before(&self, ops: &Range<usize>) -> Result<Vec<program::Program>> {
        if self.stored.ready(ops) {
            return Ok(Vec::new());
        }
        let all = program::programs(&self.l, &self.spans)?;
        all.into_iter().filter(|p| p.ops.start < ops.start).map(|p| self.program(p.ops.start..p.ops.end.min(ops.start))).collect()
    }

    /// The operations of the application each piece of [`Engine::chain`] is of: one sliding and one global
    /// application, or the graph's only one.
    fn applications(&self, d: &IkDims) -> Vec<Range<usize>> {
        let app = |op: &lower::Op| op.node.strip_prefix('A').and_then(|n| n.split('_').next()?.parse::<usize>().ok());
        let ops = &self.l.ops;
        let picks = if ops.iter().any(|o| app(o).is_some()) {
            vec![Some(d.n_apps / 2), d.apps.iter().rposition(|a| !a.sliding)]
        } else {
            vec![None]
        };
        picks
            .into_iter()
            .filter_map(|pick| Some(ops.iter().position(|o| app(o) == pick)?..ops.iter().rposition(|o| app(o) == pick)? + 1))
            .collect()
    }
}

/// Why a piece has no time.
#[derive(Debug)]
enum Miss {
    /// It was refused before anything was sent, and the session goes on.
    Refused(String),
    /// Nothing more may be sent.
    Ends(Failed),
}

impl From<String> for Miss {
    fn from(why: String) -> Self {
        Self::Refused(why)
    }
}

impl From<Miss> for Failed {
    fn from(m: Miss) -> Self {
        match m {
            Miss::Refused(why) => why.into(),
            Miss::Ends(e) => e,
        }
    }
}

type Tried<T> = std::result::Result<T, Miss>;

type Boxed = Box<dyn std::error::Error>;

/// The lowering of a piece has no nodes for it.
#[derive(Debug)]
struct Unbound(String);

impl std::fmt::Display for Unbound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unbound {}

/// The error `e` of a preparation: refused only if it was made while the piece was planned on the host and
/// the session still works.
fn unprepared(e: Boxed, session: &mut impl Session) -> Miss {
    let planned = e.is::<Unbound>() || of_planning(&e);
    let e = Failed::from(e);
    if planned && session.settle().is_ok() { Miss::Refused(e.into()) } else { Miss::Ends(e) }
}

/// The error `e` of a piece that was sent, or may have been.
fn sent(e: impl Into<Failed>) -> Miss {
    Miss::Ends(e.into())
}

/// One piece from its preparation to its release. `run` says of its own error whether it was sent.
// TODO(proof #1217): only a piece that was never sent is refused and lets others follow it, and a session
// that a failure broke is asked for no release.
fn piece<S: Session, P, T>(
    session: &mut S,
    prepare: impl FnOnce(&mut S) -> std::result::Result<P, Boxed>,
    run: impl FnOnce(&mut S, &P) -> Tried<T>,
    release: impl FnOnce(&mut S, P) -> std::result::Result<(), Boxed>,
) -> Tried<T> {
    let made = prepare(session).map_err(|e| unprepared(e, session))?;
    match run(session, &made) {
        Err(Miss::Ends(e)) => {
            // (the first failure is the one that is told)
            if session.settle().is_ok() {
                if let Err(also) = release(session, made) {
                    eprintln!("[ik2-direct] profile: release a program behind a failure: {also}");
                }
            }
            Err(Miss::Ends(e))
        }
        ran => {
            release(session, made).map_err(sent)?;
            ran
        }
    }
}

/// What a table of times lacks: how many rows, and why the first.
#[derive(Default)]
struct Gaps(usize, String);

impl Gaps {
    fn add(&mut self, row: impl std::fmt::Display, why: &str) {
        if self.0 == 0 {
            self.1 = format!("{row}: {}", one_line(why));
        }
        self.0 += 1;
    }

    fn told(&self) -> Option<String> {
        (self.0 > 0).then(|| format!("{} rows have no time, the first {}", self.0, self.1))
    }
}

/// The files of a profile. What is measured is on disk before the next program runs, and a file that holds
/// everything ends with [`COMPLETE`].
pub(in crate::engine::inkling2::direct) struct Sheets {
    dir: PathBuf,
    open: Vec<&'static str>,
}

const COMPLETE: &str = "# complete";
const FILES: [&str; 4] = ["chain", "step", "draft", "prompt"];

impl Sheets {
    /// Empties every file, so that none keeps lines of an earlier profile.
    pub(in crate::engine::inkling2::direct) fn create(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let sheets = Self { dir: dir.into(), open: FILES.to_vec() };
        for file in FILES {
            let path = sheets.path(file);
            std::fs::write(&path, "").map_err(|e| format!("write {}: {e}", path.display()))?;
        }
        Ok(sheets)
    }

    fn path(&self, file: &str) -> PathBuf {
        self.dir.join(format!("{file}.tsv"))
    }

    fn add(&self, file: &str, text: &str) -> Result<()> {
        let path = self.path(file);
        let mut to = std::fs::OpenOptions::new().append(true).open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        to.write_all(text.as_bytes()).map_err(|e| format!("write {}: {e}", path.display()))
    }

    /// Ends `file`: it holds all of its programs, or not because of `why`. One without a line holds none.
    fn end(&mut self, file: &str, why: Option<&str>) -> Result<()> {
        self.open.retain(|f| *f != file);
        let empty = std::fs::metadata(self.path(file)).is_ok_and(|m| m.len() == 0);
        let why = why.or(empty.then_some("nothing was measured"));
        self.add(file, &why.map_or(format!("{COMPLETE}\n"), |why| format!("# incomplete: {}\n", one_line(why))))
    }

    /// Ends every file that is still open behind the failure `why`.
    pub(in crate::engine::inkling2::direct) fn stop(&mut self, why: &str) -> Result<()> {
        self.open.clone().into_iter().map(|file| self.end(file, Some(why))).fold(Ok(()), Result::and)
    }
}

impl Drop for Sheets {
    fn drop(&mut self) {
        if let Err(e) = self.stop("the command ended before this was measured") {
            eprintln!("[ik2-direct] profile: {e}");
        }
    }
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl Engine {
    /// Runs the programs of the step at position `pos`, of a drafting step there and of the last prompt
    /// tile once each with queue markers and writes every dispatch (program, engine, start and end in
    /// microseconds, nodes, operations) to `dir/step.tsv`, `dir/draft.tsv` and `dir/prompt.tsv`, and [`Self::chain`] to `dir/chain.tsv`. All of them
    /// launch as listed, whatever the load's [`StepOrder`]. The caches keep what the runs write: for the end of a measurement.
    /// Returns what is not in the files because the session had no program for it. Behind an error the
    /// engine can only be closed ([`Failed::left`]).
    pub(in crate::engine::inkling2::direct) fn profile(&mut self, pos: u64, sheets: &mut Sheets) -> std::result::Result<Vec<String>, Failed> {
        self.owner.live.set_phase("decode", "profile");
        let ms = self.time_step(pos)?;
        eprintln!("[ik2-direct] a step at position {pos}: {ms:.2} ms (median of 9)");
        let mut missing = Vec::new();
        // The words and rows a drafting step reads are those of one at `pos`.
        let drafts = self.drafts_at(pos) as u64;
        let drafting = if drafts > 0 {
            self.draft_step(0, pos, drafts)?;
            self.kept(1);
            let rows = pieces::WIDTHS.into_iter().find(|&w| w > drafts).ok_or("no step that wide")?;
            Self::drafting(self.step_chunks(pos + rows - 1), rows).to_vec()
        } else {
            Vec::new()
        };
        self.step(0, pos)?;
        self.release_prepared()?;
        let max_ctx = self.model.plan.max_ctx;
        let typical = [Some(self.model.d.n_apps / 2), self.model.d.apps.iter().rposition(|a| !a.sliding)];
        let mut gaps = Gaps::default();
        for (file, keys) in [("draft", drafting), ("step", vec![StepKey::One(self.bucket(pos))])] {
            let mut why = (file == "draft" && keys.is_empty()).then(|| format!("no drafting step at position {pos}"));
            for key in keys {
                let (l, what) = self.step_graph(key)?;
                let names = self.step_names((None, key), &l)?;
                let mut part = Part::new(what, l, &names, self.scratch)?;
                self.chained(&mut part, sheets, &mut gaps)?;
                why = self.traced(&mut part, file, sheets)?;
                if why.is_some() {
                    // (what the next graph reads may be what this one did not write)
                    break;
                }
            }
            sheets.end(file, why.as_deref())?;
            missing.extend(why.map(|why| format!("{file}.tsv: {why}")));
        }
        let mut why = no_tile(&self.last_keys);
        for key in tile_graphs(&self.last_keys) {
            let (d, g) = (&self.model.d, self.model.drafter.as_ref());
            let (l, what) = prompt_graph(d, g, max_ctx, key)?;
            let names = prompt_names(&self.rows, &self.bufs, d, g, self.model.plan.steer_app, key, &l)?;
            let mut part = Part::new(what, l, &names, self.scratch)?;
            if let PromptKey::Part(a, t, pages::Part::Merge(nch)) = key {
                part.what = format!("application {a} T={t} C={nch} by pages");
                part.pages = Some((nch, self.pages_sram.ok_or("no SRAM for the pages of a prompt tile")?));
                sheets.add("chain", &format!("# {}: attends page by page, its operations are in prompt.tsv\n", part.what))?;
            } else if !matches!(key, PromptKey::App(a, ..) if !typical.contains(&Some(a))) {
                self.chained(&mut part, sheets, &mut gaps)?;
            }
            why = self.traced(&mut part, "prompt", sheets)?;
            if why.is_some() {
                break;
            }
        }
        for (file, why) in [("prompt", why), ("chain", gaps.told())] {
            sheets.end(file, why.as_deref())?;
            missing.extend(why.map(|why| format!("{file}.tsv: {why}")));
        }
        Ok(missing)
    }

    /// Releases every program the engine keeps ready, of steps and prompt tiles alike: `--time-at` alone
    /// prepares those of every depth and draft count it visits, and a load of one lane never gives a step's
    /// back. The last run is drained. What a profile measures it prepares again from the graphs, and the
    /// scratch and every buffer stay. The logits of the last step are not read any more.
    fn release_prepared(&mut self) -> std::result::Result<(), Failed> {
        self.last_logits = None;
        let (session, routes) = (self.session.as_mut().expect("an open engine has a session"), &mut self.routes);
        let (gone, released) = emptied(&mut self.steps, &mut self.prompt, |step| step.release(session, routes));
        self.programs.gone += gone as u64;
        released.map_err(|e| Failed::from(e).at("release the prepared programs"))
    }

    /// [`Self::chain`] of `part`.
    fn chained(&mut self, part: &mut Part, sheets: &Sheets, gaps: &mut Gaps) -> std::result::Result<(), Failed> {
        self.owner.live.set_phase("decode", format!("profile: {}", part.what));
        match self.chain(part, sheets, gaps) {
            Err(Miss::Refused(why)) => {
                gaps.add(&part.what, &why);
                Ok(())
            }
            other => other.map_err(Failed::from),
        }
    }

    /// Prepares the first `keep` nodes of program `p` of `part`, for a queue trace (`plain`) or as a step
    /// runs them, hands them to `run` and releases them ([`piece`]). Of a program of pages the group from
    /// page `group` on, whole and in the one form it has.
    fn with<T>(&mut self, part: &Part, p: &program::Program, group: Option<u64>, keep: usize, plain: bool, run: impl FnOnce(&mut DagSession, &PreparedDag, &program::Census) -> Tried<T>) -> Tried<T> {
        self.owner.lease.before_program().map_err(sent)?;
        if let Some(first) = group {
            let (pieces, order, sram) = part.group(p, first)?;
            let (kernels, session) = (&self.kernels, self.session.as_mut().expect("an open engine has a session"));
            return piece(
                session,
                |session| prepare_pages(session, kernels, pieces, order, sram),
                |session, ready| run(session, &ready.dag, &ready.census),
                |session, ready| session.release(ready.dag),
            );
        }
        let (census, words) = program::place(&part.l, &part.spans, p, &mut self.routes)?;
        let (kernels, routes, session) = (&self.kernels, &mut self.routes, self.session.as_mut().expect("an open engine has a session"));
        let bind = |b: &DagBinder<'_>| {
            let mut nodes = program::nodes(&part.l, &part.spans, &part.edges, p, words, &mut launcher(kernels, b)).map_err(Unbound)?;
            nodes.truncate(keep);
            Ok(nodes)
        };
        let ran = piece(
            session,
            |session| if plain { session.prepare(bind) } else { session.prepare_tiled_mixed_pipeline(bind) },
            |session, dag| run(session, dag, &census),
            |session, dag| session.release(dag),
        );
        if let (Some(w), false) = (words, matches!(ran, Err(Miss::Ends(_)))) {
            routes.release(session, w.table).map_err(sent)?;
        }
        ran
    }

    /// Computes what the operations `ops` read from the scratch, unless it is there.
    fn inputs(&mut self, part: &mut Part, ops: &Range<usize>) -> Tried<()> {
        for p in part.before(ops)? {
            for group in part.groups(&p)? {
                self.with(part, &p, group, usize::MAX, false, |session, dag, census| {
                    for r in direct_trace::run_reported(session, &[dag], false, "ik2 profile inputs").map_err(sent)? {
                        census.check(r.mme_patched, r.mme_skipped, r.mme_passthrough).map_err(|e| sent(Failed::step_refused(e)))?;
                    }
                    Ok(())
                })?;
            }
            part.stored.ran(p.ops, true);
        }
        if part.stored.ready(ops) { Ok(()) } else { Err(format!("the inputs of {} do not lie in the scratch together", part.l.ops[ops.start].node).into()) }
    }

    /// The median time in microseconds of [`RUNS`] runs of one program of the first `keep` nodes of
    /// operations `ops`, launch and drain included.
    fn median(&mut self, part: &mut Part, ops: Range<usize>, keep: usize) -> Tried<f64> {
        if !part.stored.repeats(&ops) {
            return Err(format!("{} writes over what this program read", part.l.ops[ops.end - 1].node).into());
        }
        self.inputs(part, &ops)?;
        let p = part.program(ops.clone())?;
        let us = self.with(part, &p, None, keep, false, |session, dag, _| times(session, dag, RUNS, "ik2 chain"));
        part.stored.ran(ops, us.is_ok() && keep >= p.nodes);
        us
    }

    /// Times one application of each kind as the step runs it (windowed programs, grouped lists;
    /// a trace has neither): for every operation, the median time of the program that ends with
    /// it and what it adds to the one before, in microseconds, launch and drain included. A row without a
    /// time is one of `gaps`.
    fn chain(&mut self, part: &mut Part, sheets: &Sheets, gaps: &mut Gaps) -> Tried<()> {
        let what = part.what.clone();
        for app in part.applications(&self.model.d) {
            let mut before = 0.0;
            let mut unfit = vec![];
            for last in app.clone() {
                let node = part.l.ops[last].node.clone();
                match self.median(part, app.start..last + 1, usize::MAX) {
                    Ok(us) => {
                        sheets.add("chain", &format!("{what}\t{node}\t{us:.1}\t{:+.1}\n", us - before))?;
                        before = us;
                    }
                    Err(Miss::Refused(why)) => {
                        sheets.add("chain", &format!("# {what}\t{node}: no program of all up to here: {}\n", one_line(&why)))?;
                        gaps.add(format_args!("{what} {node}"), &why);
                        unfit.push(last);
                    }
                    Err(e) => return Err(e),
                }
            }
            // What does not fit one window without the experts behind it is timed with them.
            let Some(at) = app.clone().find(|&i| matches!(part.l.ops[i].work, lower::Work::Experts(_))) else { continue };
            let (mut before, nodes) = (0.0, part.nodes(at)?);
            for n in 1..=nodes {
                match self.median(part, at..at + 1, n) {
                    Ok(us) => {
                        sheets.add("chain", &format!("{what} experts\t{n}\t{us:.1}\t{:+.1}\n", us - before))?;
                        before = us;
                    }
                    Err(Miss::Refused(why)) => {
                        sheets.add("chain", &format!("# {what} experts\t{n} and more: {}\n", one_line(&why)))?;
                        (n..=nodes).for_each(|n| gaps.add(format_args!("{what} experts {n}"), &why));
                        break;
                    }
                    Err(e) => return Err(e),
                }
            }
            let mut after = 0.0;
            for from in unfit.into_iter().filter(|&i| i < at).chain([at]).rev() {
                match self.median(part, from..at + 1, usize::MAX) {
                    Ok(us) => {
                        sheets.add("chain", &format!("{what} to the experts\t{}\t{us:.1}\t{:+.1}\n", part.l.ops[from].node, us - after))?;
                        after = us;
                    }
                    Err(Miss::Refused(why)) => gaps.add(format_args!("{what} {} to the experts", part.l.ops[from].node), &why),
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(())
    }

    /// Every program of `part` in order, each run once with queue markers, or timed whole where it has too
    /// many dispatches for a trace. The reason if one could not run: those behind it read its results.
    fn traced(&mut self, part: &mut Part, file: &str, sheets: &Sheets) -> std::result::Result<Option<String>, Failed> {
        let what = part.what.clone();
        let programs = program::plain(&part.l, &part.spans)?;
        program::own_bytes(&part.l, &part.spans, &programs)?;
        for (i, p) in programs.iter().enumerate() {
            let refused = |why: String| format!("{what} program {i}: {why}");
            match self.inputs(part, &p.ops) {
                Err(Miss::Refused(why)) => return Ok(Some(refused(why))),
                other => other?,
            }
            let mut text = String::new();
            for group in part.groups(p)? {
                let (at, labels) = match group {
                    Some(first) => {
                        let node = &part.l.ops[p.ops.start].node;
                        (format!("{i} pages from {first}"), part.group(p, first)?.0.iter().map(|piece| format!("{node} {}", piece.name())).collect())
                    }
                    None => (i.to_string(), program::labels(&part.l, &part.spans, p)?),
                };
                text += &match self.with(part, p, group, usize::MAX, true, |session, dag, _| trace(session, dag)) {
                    Ok((split, steps)) => {
                        let mut text = format!("# {what} program {at}: {split}\n");
                        for d in steps {
                            let mut names: Vec<&str> = d.nodes.iter().filter_map(|&n| labels.get(n)).map(String::as_str).collect();
                            names.dedup();
                            text += &format!(
                                "{what}/{at}\t{}\t{:.2}\t{:.2}\t{}\t{}\n",
                                d.engine, d.start as f64 / 50.0, d.end as f64 / 50.0, d.nodes.len(), names.join(",")
                            );
                        }
                        text
                    }
                    // Too many dispatches for a trace: the program's own time, launch and drain included.
                    Err(Miss::Refused(why)) => match self.with(part, p, group, usize::MAX, false, |session, dag, _| times(session, dag, 5, "ik2 profile")) {
                        Ok(us) => {
                            let (nodes, mut names) = (if group.is_some() { labels.len() } else { p.nodes }, labels);
                            names.dedup();
                            format!("{what}/{at}\trun\t0.00\t{us:.2}\t{nodes}\t{}\n", names.join(","))
                        }
                        Err(Miss::Refused(e)) => return Ok(Some(refused(format!("neither traced ({why}) nor timed ({e})")))),
                        Err(e) => return Err(Failed::from(e).at(format_args!("{what} program {at}"))),
                    },
                    Err(e) => return Err(Failed::from(e).at(format_args!("{what} program {at}"))),
                };
            }
            part.stored.ran(p.ops.clone(), true);
            sheets.add(file, &text)?;
        }
        Ok(None)
    }
}

/// Empties both tables of prepared programs through `release`: how many there were, and every error.
// TODO(proof #1217): every program is released once, also behind one whose release failed, and no key is
// left without its program.
fn emptied<A, B, P>(steps: &mut BTreeMap<A, P>, prompt: &mut BTreeMap<B, P>, release: impl FnMut(P) -> Result<()>) -> (usize, std::result::Result<(), Boxed>) {
    let of: Vec<P> = std::mem::take(steps).into_values().chain(std::mem::take(prompt).into_values()).collect();
    (of.len(), all(of.into_iter().map(release)))
}

/// The graphs of a tile to measure: an application that attends by pages is one, named by its merge, which
/// says how many pages the tile reads.
// TODO(proof #1217): every application of the tile is in it once.
fn tile_graphs(keys: &[PromptKey]) -> Vec<PromptKey> {
    keys.iter().copied().filter(|key| !matches!(key, PromptKey::Part(_, _, part) if !matches!(part, pages::Part::Merge(_)))).collect()
}

/// Why there is no prompt tile to measure, if the engine read none (`last_keys`).
fn no_tile(last_keys: &[PromptKey]) -> Option<String> {
    last_keys.is_empty().then(|| "no prompt tile ran: the prompt went through the step".into())
}

/// One marked run of `dag`.
fn trace(session: &mut DagSession, dag: &PreparedDag) -> Tried<(direct_trace::Split, Vec<direct_trace::Step>)> {
    direct_trace::try_capture(session, dag).map_err(|e| match e {
        direct_trace::Untraced::Refused(e) if session.finish_uploads().is_ok() => Miss::Refused(e.to_string()),
        direct_trace::Untraced::Refused(e) => sent(e),
        direct_trace::Untraced::Failed(e) => sent(e),
    })
}

/// The median time in microseconds of `runs` runs of `dag`, launch and drain included.
fn times(session: &mut DagSession, dag: &PreparedDag, runs: usize, what: &str) -> Tried<f64> {
    let mut us = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t = Instant::now();
        direct_trace::run_marked(session, &[dag], false, what).map_err(sent)?;
        us.push(t.elapsed().as_secs_f64() * 1e6);
    }
    us.sort_by(f64::total_cmp);
    Ok(us[runs / 2])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `l` bound as in a load, its scratch in one place and every persistent buffer in another.
    fn part(what: &str, l: Lowered) -> Part {
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 96 << 30).unwrap();
        let scratch = arena.persistent(bind::scratch(&l).unwrap().1.max(bind::ALIGN), bind::ALIGN).unwrap();
        let sizes: BTreeMap<_, _> = l.buffers.iter().filter(|b| b.persistent).map(|b| (b.name.clone(), b.bytes)).collect();
        let names = sizes.into_iter().map(|(name, bytes)| (name, arena.persistent(bytes, bind::ALIGN).unwrap())).collect();
        Part::new(what.into(), l, &names, scratch).unwrap()
    }

    /// The graphs of a profile that route experts: a step, a drafting step and the two typical applications
    /// of a prompt tile, at a short and at the longest context.
    fn graphs() -> (IkDims, Vec<Part>) {
        let d = draft::tests::drafting(true);
        let max_ctx = 262_144;
        let g = draft::geom(&d, max_ctx, plan::MAX_TILE).unwrap().unwrap();
        let p = Plan { max_ctx, tile: 1024, lanes: 1, ..Default::default() };
        let global = d.apps.iter().rposition(|a| !a.sliding).unwrap();
        let mut out = vec![];
        for nch in [1, plan::chunks(&d, max_ctx)] {
            out.push(part("step", plan::lane_lower(&d, &p, nch, 1).unwrap()));
            out.push(part("draft", draft::step(&g, &d, &p, nch, g.c.block).unwrap()));
            for (a, t) in [(d.n_apps / 2, 1024), (global, 256)] {
                out.push(part("prompt", prompt_graph(&d, None, max_ctx, PromptKey::App(a, t, nch)).unwrap().0));
            }
        }
        (d, out)
    }

    /// The scratch as bytes: which operation of which graph wrote each last. Knows nothing of [`Stored`].
    #[derive(Default)]
    struct Bytes(Vec<(Range<u64>, (usize, usize))>);

    impl Bytes {
        fn run(&mut self, graph: usize, part: &Part, ops: Range<usize>) {
            for i in ops {
                self.0.extend(part.stored.writes[i].iter().map(|r| (r.clone(), (graph, i))));
            }
        }

        /// The first operation of `ops` with an input in the scratch that is not what its writer in the graph
        /// left there.
        fn misread(&self, graph: usize, part: &Part, ops: &Range<usize>) -> Option<usize> {
            let l = &part.l;
            // (what the piece itself writes first is its own)
            ops.clone().find(|&at| {
                l.ops[at].inputs.iter().filter(|v| !l.buffers[v.buffer].persistent).any(|v| {
                    let of = bind::view(&part.spans, v).unwrap();
                    let of = of.address()..of.address() + of.bytes();
                    let writer = (0..at).rev().find(|&w| l.ops[w].outputs.iter().any(|o| o.meets(v))).unwrap();
                    let last = self.0.iter().rev().find(|(r, _)| r.start < of.end && of.start < r.end);
                    writer < ops.start && last.map(|w| w.1) != Some((graph, writer))
                })
            })
        }
    }

    /// The pieces of [`Engine::chain`] with an expert pass, in its order, and the pass.
    fn pieces(part: &Part, app: &Range<usize>) -> (usize, Vec<Range<usize>>) {
        let at = app.clone().find(|&i| matches!(part.l.ops[i].work, lower::Work::Experts(_))).unwrap();
        let prefixes = app.clone().map(|last| app.start..last + 1);
        let alone = std::iter::repeat_n(at..at + 1, part.nodes(at).unwrap());
        (at, prefixes.chain(alone).chain((app.start..at).rev().map(|from| from..at + 1)).collect())
    }

    /// Every piece of a profile finds in the scratch what its own graph left for it, whatever lay there before.
    #[test]
    fn an_expert_pass_of_a_profile_reads_its_own_routes() {
        let (d, graphs) = graphs();
        for mut part in graphs {
            let apps = part.applications(&d);
            assert!(!apps.is_empty(), "{}", part.what);
            let mut bytes = Bytes::default();
            for app in apps {
                let (at, pieces) = pieces(&part, &app);
                // (the rows, then the routes: `direct_experts::NODE`)
                assert!(!part.l.buffers[part.l.ops[at].inputs[1].buffer].persistent, "{}: no routes in the scratch", part.what);
                for ops in pieces {
                    assert!(part.stored.repeats(&ops), "{} {ops:?}: no time for this piece", part.what);
                    for p in part.before(&ops).unwrap() {
                        assert!(part.stored.ready(&p.ops) && p.nodes <= program::MAX_NODES, "{}", part.what);
                        part.stored.ran(p.ops.clone(), true);
                        bytes.run(0, &part, p.ops);
                    }
                    assert!(part.stored.ready(&ops), "{} {ops:?}", part.what);
                    assert_eq!(bytes.misread(0, &part, &ops), None, "{} {ops:?}", part.what);
                    part.stored.ran(ops.clone(), true);
                    bytes.run(0, &part, ops);
                }
            }
            // The programs of the trace, in order behind all that.
            for p in program::plain(&part.l, &part.spans).unwrap() {
                assert!(part.before(&p.ops).unwrap().is_empty(), "{} {:?}", part.what, p.ops);
                part.stored.ran(p.ops, true);
            }
        }
    }

    /// #1209 without a card: what the pieces of a whole profile read of the scratch that all of its graphs share.
    /// `timed` ran whole ahead of it. `before`: with the programs ahead of a piece, or as it was without them. Which operations read what another
    /// graph wrote, and in how many pieces with an expert pass behind them.
    fn replay(d: &IkDims, graphs: &[Part], timed: &Part, before: bool) -> (usize, BTreeSet<String>) {
        let (mut bytes, mut wrong, mut readers) = (Bytes::default(), 0, BTreeSet::new());
        // the step that is timed ahead of the profile
        bytes.run(0, timed, 0..timed.l.ops.len());
        for (graph, part) in (1..).zip(graphs) {
            // (the same graph as the timed step has the same places)
            let graph = if part.what == timed.what { 0 } else { graph };
            for app in part.applications(d) {
                let routed = app.clone().any(|i| matches!(part.l.ops[i].work, lower::Work::Experts(_)));
                let all = if routed { pieces(part, &app).1 } else { app.clone().map(|last| app.start..last + 1).collect() };
                for ops in all {
                    if let Some(i) = bytes.misread(graph, part, &ops) {
                        if before {
                            bytes.run(graph, part, 0..ops.start);
                            assert_eq!(bytes.misread(graph, part, &ops), None);
                        } else if ops.clone().any(|i| matches!(part.l.ops[i].work, lower::Work::Experts(_))) {
                            wrong += 1;
                            readers.insert(format!("{}: {}", part.what, part.l.ops[i].node));
                        }
                    }
                    bytes.run(graph, part, ops);
                }
            }
            bytes.run(graph, part, 0..part.l.ops.len());
        }
        (wrong, readers)
    }

    #[test]
    fn a_profile_with_a_drafter_read_what_another_graph_left() {
        let d = draft::tests::drafting(true);
        let max_ctx = 262_144;
        let g = draft::geom(&d, max_ctx, plan::MAX_TILE).unwrap().unwrap();
        let p = Plan { max_ctx, tile: 1024, lanes: 1, ..Default::default() };
        for nch in [1, plan::chunks(&d, max_ctx)] {
            // (a request that drafts is followed by steps that keep the drafter's context, the timed ones too)
            let kept = part("kept", draft::step(&g, &d, &p, nch, 1).unwrap());
            let step = || part("step", plan::lane_lower(&d, &p, nch, 1).unwrap());
            let block = part("block", draft::block(&g, nch, g.c.block, 1).unwrap());
            let check = part("check", draft::step(&g, &d, &p, nch, g.c.block).unwrap());
            let plain = replay(&d, &[step()], &step(), false);
            let graphs = [block, check, step()];
            let drafted = replay(&d, &graphs, &kept, false);
            eprintln!("{nch} chunks: pieces that sent an expert pass behind another graph's bytes: {plain:?} without a drafter, {drafted:?} with one");
            assert_eq!(plain.0, 0, "the step alone found its own rows");
            assert!(drafted.0 > 0);
            assert!(replay(&d, &graphs, &step(), false).0 > 0, "nor behind a plain step");
            assert_eq!(replay(&d, &graphs, &kept, true).0, 0);
        }
    }

    /// Results count as there from the end of the operation until one byte of them is written by another.
    #[test]
    fn results_are_gone_once_another_wrote_over_them() {
        let one = |r: Range<u64>| vec![r];
        let mut s = Stored {
            touches: [(0..0, 0..8), (0..8, 8..16), (8..16, 4..6), (0..8, 16..24)].map(|(r, w)| Access { reads: one(r), writes: one(w) }).into(),
            from: vec![vec![], vec![0], vec![1], vec![0]],
            writes: vec![one(0..8), one(8..16), one(4..6), one(16..24)],
            there: vec![false; 4],
        };
        assert!(s.ready(&(0..4)) && !s.ready(&(1..4)) && !s.ready(&(3..4)));
        s.ran(0..1, true);
        assert!(s.ready(&(1..3)) && s.ready(&(3..4)));
        s.ran(1..3, true);
        assert!(s.ready(&(2..3)) && !s.ready(&(1..2)) && !s.ready(&(3..4)), "operation 2 wrote into the result of operation 0");
        s.ran(0..2, false);
        assert!(!s.ready(&(2..3)) && !s.ready(&(3..4)), "cut short");
        // 2 writes over what 0 wrote and 1 read, so a second run of them would not read the same.
        assert!(s.repeats(&(0..2)) && s.repeats(&(2..4)) && !s.repeats(&(0..3)) && !s.repeats(&(1..3)));
    }

    /// The files hold what was measured before the profile stopped, say why it did, and nothing of an earlier one.
    #[test]
    fn a_stopped_profile_leaves_what_it_measured() {
        let dir = std::env::temp_dir().join(format!("gaudium-ik2-profile-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("prompt.tsv"), "an earlier profile\n").unwrap();
        let read = |file: &str| std::fs::read_to_string(dir.join(format!("{file}.tsv"))).unwrap();
        let mut sheets = Sheets::create(&dir).unwrap();
        assert!(FILES.iter().all(|f| read(f).is_empty()));
        sheets.add("draft", "a\t1\n").unwrap();
        sheets.end("draft", None).unwrap();
        sheets.add("step", "b\t2\n").unwrap();
        assert_eq!(read("step"), "b\t2\n", "on disk before the next program");
        sheets.add("chain", "c\t3\n").unwrap();
        sheets.stop("invalid MME report pair\nfor request 11639,  fault 4").unwrap();
        let why = "# incomplete: invalid MME report pair for request 11639, fault 4\n";
        assert_eq!(read("draft"), format!("a\t1\n{COMPLETE}\n"));
        assert_eq!((read("step"), read("chain"), read("prompt")), (format!("b\t2\n{why}"), format!("c\t3\n{why}"), why.to_string()));
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(sheets.add("step", "").is_err(), "a lost folder is told");
    }

    /// A card in memory: whether its session still works, and what was asked of it.
    struct Card {
        works: bool,
        calls: Vec<&'static str>,
    }

    impl Session for Card {
        fn settle(&mut self) -> Result<()> {
            if self.works { Ok(()) } else { Err("DAG session tainted by previous hardware or transfer error".into()) }
        }
        fn close(self) -> Result<()> { Ok(()) }
    }

    /// Only a piece that was never sent is left out. Behind any that was, the profile ends with the error as
    /// it came, though the session still works, as it does where the counters of a finished run do not fit.
    #[test]
    fn a_failure_of_a_piece_that_was_sent_ends_the_profile() {
        let run = |works: bool, prepared: std::result::Result<(), &str>, ran: Tried<u8>| {
            let mut card = Card { works, calls: vec![] };
            let out = piece(
                &mut card,
                |c| { c.calls.push("prepare"); prepared.map_err(Into::into) },
                |c, ()| { c.calls.push("run"); ran },
                |c, ()| { c.calls.push("release"); Ok(()) },
            );
            (out, card.calls)
        };
        let (out, calls) = run(true, Ok(()), Ok(7));
        assert!(matches!(out, Ok(7)) && calls == ["prepare", "run", "release"]);
        // refused while it was planned, by a session that works and by a broken one
        let (out, calls) = run(true, Err("invalid packet length or count"), Ok(7));
        assert!(matches!(out, Err(Miss::Refused(why)) if why == "invalid packet length or count") && calls == ["prepare"]);
        assert!(matches!(run(false, Err("invalid packet length or count"), Ok(7)).0, Err(Miss::Ends(_))));
        // the driver failed while it was prepared, and the session does not know
        let clock = "hlthunk_get_time_sync_info returned -5";
        let (out, calls) = run(true, Err(clock), Ok(7));
        assert!(matches!(out, Err(Miss::Ends(e)) if e.to_string() == clock) && calls == ["prepare"]);
        assert!(matches!(unprepared(Unbound("waits for 65 nodes".into()).into(), &mut Card { works: true, calls: vec![] }), Miss::Refused(_)));
        // the trace's own refusal, ahead of the submission
        let (out, calls) = run(true, Ok(()), Err(Miss::Refused("no pages".into())));
        assert!(matches!(out, Err(Miss::Refused(_))) && calls == ["prepare", "run", "release"]);
        // sent, drained, and its counters are wrong: the session works
        let census = Failed::step_refused("invalid matrix completions");
        let (out, calls) = run(true, Ok(()), Err(sent(census.clone())));
        assert!(matches!(out, Err(Miss::Ends(e)) if e == census) && calls == ["prepare", "run", "release"]);
        // a refused route word: nothing more is asked of the session, and the close learns of it
        let (out, calls) = run(false, Ok(()), Err(sent(Failed::refused_route_word("fault 4"))));
        assert!(matches!(out, Err(Miss::Ends(e)) if e.left() == Left::Refused) && calls == ["prepare", "run"]);
    }

    /// What `--time-at` left prepared made 61 rows of a table go without a time: only prompt programs were
    /// released, and none of a step. All command pages are free ahead of the first piece, also where a release
    /// fails, and the graphs to measure are still known.
    #[test]
    fn a_profile_starts_with_no_program_prepared() {
        const PAGES: usize = 1000;
        let depths = [1u64, 12, 32, 64];
        let steps = || -> BTreeMap<StepUse, usize> { depths.iter().flat_map(|&n| [StepKey::One(n), StepKey::Kept(n), StepKey::Block(n, 8), StepKey::Check(n, 8)]).map(|k| ((None, k), 60)).collect() };
        let keys = [PromptKey::Embed(256), PromptKey::App(24, 256, 0), PromptKey::App(47, 256, 64)];
        let prompt = || -> BTreeMap<PromptKey, usize> { keys.iter().map(|&k| (k, 10)).collect() };
        for fails in [None, Some(2)] {
            let (mut steps, mut prompt) = (steps(), prompt());
            let mut free = PAGES - steps.values().chain(prompt.values()).sum::<usize>();
            assert!(free < 100 && free + prompt.values().sum::<usize>() < 100, "without the steps' pages there is no room");
            let (count, mut seen) = (steps.len() + prompt.len(), 0);
            let (gone, released) = emptied(&mut steps, &mut prompt, |pages| {
                free += pages;
                seen += 1;
                if Some(seen) == fails { Err("a release failed".into()) } else { Ok(()) }
            });
            assert_eq!((free, gone, seen), (PAGES, count, count));
            assert!(steps.is_empty() && prompt.is_empty());
            assert_eq!(released.err().map(|e| e.to_string()), fails.map(|_| "a release failed".to_string()));
        }
        assert_eq!(no_tile(&keys), None, "the tile's graphs are named apart from their programs");
    }

    /// An application that attends by pages is measured once, with every group of a served tile once.
    #[test]
    fn an_application_by_pages_is_one_graph() {
        let mut d = draft::tests::drafting(true);
        let max_ctx = 262_144;
        d.paged = pages::Paged::tiles(&d, 1024, max_ctx);
        assert_eq!(d.paged, 1024, "this model attends by pages");
        let a = d.apps.iter().rposition(|a| !a.sliding).unwrap();
        for nch in [8, 13, 64] {
            let keys: Vec<_> = [PromptKey::Embed(1024)].into_iter().chain(pages::Part::all(nch).map(|p| PromptKey::Part(a, 1024, p))).chain([PromptKey::Final(1024)]).collect();
            let one = PromptKey::Part(a, 1024, pages::Part::Merge(nch));
            assert_eq!(tile_graphs(&keys), [PromptKey::Embed(1024), one, PromptKey::Final(1024)]);
            let mut part = part("pages", prompt_graph(&d, None, max_ctx, one).unwrap().0);
            let programs = program::plain(&part.l, &part.spans).unwrap();
            let paged: Vec<_> = programs.iter().filter(|p| matches!(part.l.ops[p.ops.start].work, lower::Work::Pages(_))).collect();
            assert_eq!((paged.len(), paged[0].ops.len()), (1, 1), "a program of its own");
            assert!(part.groups(paged[0]).is_err(), "no SRAM named");
            let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().persistent(pages::Paged::sram(), bind::ALIGN).unwrap();
            part.pages = Some((nch, sram));
            let mut ran = 0;
            for p in &programs {
                let groups = part.groups(p).unwrap();
                if std::ptr::eq(p, paged[0]) {
                    assert_eq!(groups, (0..nch).step_by(pages::GROUP as usize).map(Some).collect::<Vec<_>>());
                    for first in groups {
                        assert!(!part.group(p, first.unwrap()).unwrap().0.is_empty());
                    }
                    ran += 1;
                } else {
                    assert_eq!(groups, [None]);
                }
            }
            assert_eq!(ran, 1);
        }
    }

    /// `--step-prompt` without `--time-at` runs no tile, so there is none to measure.
    #[test]
    fn a_file_without_a_measurement_is_incomplete() {
        let dir = std::env::temp_dir().join(format!("gaudium-ik2-no-tile-{}", std::process::id()));
        let read = |file: &str| std::fs::read_to_string(dir.join(format!("{file}.tsv"))).unwrap();
        let mut sheets = Sheets::create(&dir).unwrap();
        assert_eq!(no_tile(&[PromptKey::Embed(64)]), None);
        let why = no_tile(&[]);
        sheets.end("prompt", why.as_deref()).unwrap();
        assert_eq!(read("prompt"), format!("# incomplete: {}\n", why.unwrap()));
        // nor does one whose reason nobody gave
        sheets.end("step", None).unwrap();
        assert_eq!(read("step"), "# incomplete: nothing was measured\n");
        std::fs::remove_dir_all(&dir).unwrap();
        sheets.open.clear();
    }

    /// A row that was left out keeps its table from counting as complete.
    #[test]
    fn a_table_with_a_gap_is_incomplete() {
        let mut gaps = Gaps::default();
        assert_eq!(gaps.told(), None);
        gaps.add("step experts 3", "insufficient free shared HBM\ncommand pages");
        gaps.add("step experts 4", "another");
        assert_eq!(gaps.told().unwrap(), "2 rows have no time, the first step experts 3: insufficient free shared HBM command pages");
    }
}
