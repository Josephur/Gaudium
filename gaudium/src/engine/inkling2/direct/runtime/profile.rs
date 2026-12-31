//! `--profile` of Inkling 2 Direct: the programs of the last step and prompt tile, timed one by one and written to files as they are measured.
//!
//! A graph is measured in pieces that the engine never runs alone. A piece that begins in the middle reads
//! results of the operations before it, and those lie in a scratch that later operations and other graphs
//! use too. [`Stored`] knows what is still there, and what is missing is computed again before the piece
//! runs. A router on leftover bytes names whatever expert they give, none at all where its scores are not
//! finite, and the firmware refuses the route word (#1209).
//!
//! A piece the session refuses while it plans was never sent, so the rest goes on. Behind any other failure
//! nothing more is sent. The files keep what was measured until then and say why they end.

use super::*;
use crate::engine::direct_order::{overlap, Access};
use crate::engine::direct_refusal::Session;
use std::io::Write;
use std::ops::Range;

/// Command pages kept free for a trace: one plain program and its marked image.
const PROFILE_PAGES: usize = 4096;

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
}

impl Part {
    fn new(what: String, l: Lowered, names: &BTreeMap<String, Span>, scratch: Span) -> Result<Self> {
        let spans = bind::spans(&l, names, scratch)?;
        let (edges, stored) = (bind::edges(&l, &spans)?, Stored::new(&l, &spans)?);
        Ok(Self { what, l, spans, edges, stored })
    }

    fn nodes(&self, op: usize) -> Result<usize> {
        program::Size::of(&self.l.ops[op], &self.spans).map(|z| z.nodes)
    }

    fn program(&self, ops: Range<usize>) -> Result<program::Program> {
        let nodes = ops.clone().map(|i| self.nodes(i)).sum::<Result<usize>>()?;
        Ok(program::Program { ops, nodes })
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

/// The error `e` of a piece: the session says whether it still works.
// TODO(proof #1217): nothing is sent behind an error that the session did not outlive.
fn miss(e: impl Into<Failed>, session: &mut impl Session) -> Miss {
    let e = e.into();
    match session.settle() {
        Ok(()) => Miss::Refused(e.into()),
        Err(_) => Miss::Ends(e),
    }
}

/// The files of a profile. What is measured is on disk before the next program runs, and a file that holds
/// everything ends with [`COMPLETE`].
struct Sheets {
    dir: PathBuf,
    open: Vec<&'static str>,
}

const COMPLETE: &str = "# complete";
const FILES: [&str; 4] = ["chain", "step", "draft", "prompt"];

impl Sheets {
    /// Empties every file, so that none keeps lines of an earlier profile.
    fn create(dir: &Path) -> Result<Self> {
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

    /// Ends `file`: it holds all of its programs, or not because of `why`.
    fn end(&mut self, file: &str, why: Option<&str>) -> Result<()> {
        self.open.retain(|f| *f != file);
        self.add(file, &why.map_or(format!("{COMPLETE}\n"), |why| format!("# incomplete: {}\n", one_line(why))))
    }

    /// Ends every file that is still open behind the failure `why`.
    fn stop(&mut self, why: &str) -> Result<()> {
        self.open.clone().into_iter().map(|file| self.end(file, Some(why))).fold(Ok(()), Result::and)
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
    pub(crate) fn profile(&mut self, pos: u64, dir: &Path) -> std::result::Result<Vec<String>, Failed> {
        let mut sheets = Sheets::create(dir)?;
        self.measure(pos, &mut sheets).map_err(|e| {
            if let Err(also) = sheets.stop(&e.to_string()) {
                eprintln!("[ik2-direct] profile: {also}");
            }
            e.at(format_args!("profile (what was measured before is in {})", dir.display()))
        })
    }

    fn measure(&mut self, pos: u64, sheets: &mut Sheets) -> std::result::Result<Vec<String>, Failed> {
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
        // A trace needs the command pages; what the caches of programs hold is prepared again.
        while !self.prompt.is_empty() && self.session().free_command_pages() < PROFILE_PAGES {
            self.evict(&[], 0, 0)?;
        }
        let max_ctx = self.model.plan.max_ctx;
        let typical = [Some(self.model.d.n_apps / 2), self.model.d.apps.iter().rposition(|a| !a.sliding)];
        let mut unchained = None;
        for (file, keys) in [("draft", drafting), ("step", vec![StepKey::One(self.bucket(pos))])] {
            let mut why = (file == "draft" && keys.is_empty()).then(|| format!("no drafting step at position {pos}"));
            for key in keys {
                let (l, what) = self.step_graph(key)?;
                let names = self.step_names((None, key), &l)?;
                let mut part = Part::new(what, l, &names, self.scratch)?;
                self.chained(&mut part, sheets, &mut unchained)?;
                why = self.traced(&mut part, file, sheets)?;
                if why.is_some() {
                    // (what the next graph reads may be what this one did not write)
                    break;
                }
            }
            sheets.end(file, why.as_deref())?;
            missing.extend(why.map(|why| format!("{file}.tsv: {why}")));
        }
        let mut why = None;
        for key in self.last_keys.clone() {
            let (d, g) = (&self.model.d, self.model.drafter.as_ref());
            let (l, what) = prompt_graph(d, g, max_ctx, key)?;
            let names = prompt_names(&self.rows, &self.bufs, d, g, self.model.plan.steer_app, key, &l)?;
            let mut part = Part::new(what, l, &names, self.scratch)?;
            if !matches!(key, PromptKey::App(a, ..) if !typical.contains(&Some(a))) {
                self.chained(&mut part, sheets, &mut unchained)?;
            }
            why = self.traced(&mut part, "prompt", sheets)?;
            if why.is_some() {
                break;
            }
        }
        for (file, why) in [("prompt", why), ("chain", unchained)] {
            sheets.end(file, why.as_deref())?;
            missing.extend(why.map(|why| format!("{file}.tsv: {why}")));
        }
        Ok(missing)
    }

    /// [`Self::chain`] of `part`. A graph that the session refused is noted in `missing`, the first one.
    fn chained(&mut self, part: &mut Part, sheets: &Sheets, missing: &mut Option<String>) -> std::result::Result<(), Failed> {
        self.owner.live.set_phase("decode", format!("profile: {}", part.what));
        match self.chain(part, sheets) {
            Err(Miss::Refused(why)) => {
                missing.get_or_insert(format!("{}: {why}", part.what));
                Ok(())
            }
            other => other.map_err(Failed::from),
        }
    }

    /// Prepares the first `keep` nodes of program `p` of `part`, for a queue trace (`plain`) or as a step
    /// runs them, hands them to `run` and releases them.
    fn with<T>(
        &mut self,
        part: &Part,
        p: &program::Program,
        keep: usize,
        plain: bool,
        run: impl FnOnce(&mut DagSession, &PreparedDag, &program::Census) -> std::result::Result<T, Box<dyn std::error::Error>>,
    ) -> Tried<T> {
        self.owner.lease.before_program().map_err(|e| Miss::Ends(e.into()))?;
        let (census, words) = program::place(&part.l, &part.spans, p, &mut self.routes)?;
        let (kernels, session) = (&self.kernels, self.session.as_mut().expect("an open engine has a session"));
        let bind = |b: &DagBinder<'_>| {
            let mut nodes = program::nodes(&part.l, &part.spans, &part.edges, p, words, &mut launcher(kernels, b))?;
            nodes.truncate(keep);
            Ok(nodes)
        };
        let made = if plain { session.prepare(bind) } else { session.prepare_tiled_mixed_pipeline(bind) };
        let ran = match made {
            Ok(dag) => {
                let ran = run(session, &dag, &census);
                // (behind a failure the session takes no release)
                let ran = ran.map_err(|e| miss(e, session));
                if !matches!(ran, Err(Miss::Ends(_))) {
                    session.release(dag).map_err(|e| Miss::Ends(e.into()))?;
                }
                ran
            }
            Err(e) => Err(miss(e, session)),
        };
        if let (Some(w), false) = (words, matches!(ran, Err(Miss::Ends(_)))) {
            self.routes.release(session, w.table).map_err(|e| Miss::Ends(e.into()))?;
        }
        ran
    }

    /// Computes what the operations `ops` read from the scratch, unless it is there.
    fn inputs(&mut self, part: &mut Part, ops: &Range<usize>) -> Tried<()> {
        for p in part.before(ops)? {
            self.with(part, &p, usize::MAX, false, |session, dag, census| {
                for r in direct_trace::run_reported(session, &[dag], false, "ik2 profile inputs")? {
                    census.check(r.mme_patched, r.mme_skipped, r.mme_passthrough).map_err(Failed::step_refused)?;
                }
                Ok(())
            })?;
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
        let us = self.with(part, &p, keep, false, |session, dag, _| times(session, dag, RUNS, "ik2 chain"));
        part.stored.ran(ops, us.is_ok() && keep >= p.nodes);
        us
    }

    /// Times one application of each kind as the step runs it (windowed programs, grouped lists;
    /// a trace has neither): for every operation, the median time of the program that ends with
    /// it and what it adds to the one before, in microseconds, launch and drain included.
    fn chain(&mut self, part: &mut Part, sheets: &Sheets) -> Tried<()> {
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
                        sheets.add("chain", &format!("# {what} experts\t{n}: {}\n", one_line(&why)))?;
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
                    Err(Miss::Refused(_)) => {}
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
            let labels = program::labels(&part.l, &part.spans, p)?;
            let refused = |why: String| format!("{what} program {i}: {why}");
            match self.inputs(part, &p.ops) {
                Err(Miss::Refused(why)) => return Ok(Some(refused(why))),
                other => other?,
            }
            let text = match self.with(part, p, usize::MAX, true, |session, dag, _| direct_trace::capture(session, dag)) {
                Ok((split, steps)) => {
                    let mut text = format!("# {what} program {i}: {split}\n");
                    for d in steps {
                        let mut names: Vec<&str> = d.nodes.iter().filter_map(|&n| labels.get(n)).map(String::as_str).collect();
                        names.dedup();
                        text += &format!(
                            "{what}/{i}\t{}\t{:.2}\t{:.2}\t{}\t{}\n",
                            d.engine, d.start as f64 / 50.0, d.end as f64 / 50.0, d.nodes.len(), names.join(",")
                        );
                    }
                    text
                }
                // Too many dispatches for a trace: the program's own time, launch and drain included.
                Err(Miss::Refused(why)) => match self.with(part, p, usize::MAX, false, |session, dag, _| times(session, dag, 5, "ik2 profile")) {
                    Ok(us) => {
                        let mut names = labels;
                        names.dedup();
                        format!("{what}/{i}\trun\t0.00\t{us:.2}\t{}\t{}\n", p.nodes, names.join(","))
                    }
                    Err(Miss::Refused(e)) => return Ok(Some(refused(format!("neither traced ({why}) nor timed ({e})")))),
                    Err(e) => return Err(Failed::from(e).at(format_args!("{what} program {i}"))),
                },
                Err(e) => return Err(Failed::from(e).at(format_args!("{what} program {i}"))),
            };
            part.stored.ran(p.ops.clone(), true);
            sheets.add(file, &text)?;
        }
        Ok(None)
    }
}

/// The median time in microseconds of `runs` runs of `dag`, launch and drain included.
fn times(session: &mut DagSession, dag: &PreparedDag, runs: usize, what: &str) -> std::result::Result<f64, Box<dyn std::error::Error>> {
    let mut us = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t = Instant::now();
        direct_trace::run_marked(session, &[dag], false, what)?;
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

    /// The scratch as bytes: who wrote each last. Knows nothing of [`Stored`].
    #[derive(Default)]
    struct Bytes(Vec<(Range<u64>, usize)>);

    impl Bytes {
        fn run(&mut self, part: &Part, ops: Range<usize>) {
            for i in ops {
                self.0.extend(part.stored.writes[i].iter().map(|r| (r.clone(), i)));
            }
        }

        /// Whether every scratch input of operation `at` is what its writer in the graph left there.
        fn hold(&self, part: &Part, at: usize) -> bool {
            let l = &part.l;
            l.ops[at].inputs.iter().filter(|v| !l.buffers[v.buffer].persistent).all(|v| {
                let of = bind::view(&part.spans, v).unwrap();
                let of = of.address()..of.address() + of.bytes();
                let last = self.0.iter().rev().find(|(r, _)| r.start < of.end && of.start < r.end);
                let writer = (0..at).rev().find(|&w| l.ops[w].outputs.iter().any(|o| o.meets(v)));
                last.is_some() && last.map(|w| w.1) == writer
            })
        }
    }

    /// The pieces of [`Engine::chain`] with an expert pass, in its order.
    fn pieces(part: &Part, app: &Range<usize>) -> (usize, Vec<Range<usize>>) {
        let at = app.clone().find(|&i| matches!(part.l.ops[i].work, lower::Work::Experts(_))).unwrap();
        let prefixes = app.clone().map(|last| app.start..last + 1);
        let alone = std::iter::repeat_n(at..at + 1, part.nodes(at).unwrap());
        (at, prefixes.chain(alone).chain((app.start..at).rev().map(|from| from..at + 1)).collect())
    }

    /// #1209: every expert pass of a profile runs on the routes of its own graph's rows. Without what
    /// [`Part::before`] runs, an application in the middle of a step takes as its rows what another graph left.
    #[test]
    fn an_expert_pass_of_a_profile_reads_its_own_routes() {
        let (d, graphs) = graphs();
        let (mut stale, mut again) = (BTreeMap::new(), 0);
        for mut part in graphs {
            let apps = part.applications(&d);
            assert!(!apps.is_empty(), "{}", part.what);
            let (mut bytes, mut before) = (Bytes::default(), Bytes::default());
            for app in apps {
                let (at, pieces) = pieces(&part, &app);
                // (the rows, then the routes: `direct_experts::NODE`)
                assert!(!part.l.buffers[part.l.ops[at].inputs[1].buffer].persistent, "{}: no routes in the scratch", part.what);
                let mut timed = 0;
                for ops in pieces {
                    if !part.stored.repeats(&ops) {
                        continue;
                    }
                    // as it was: nothing but the pieces themselves
                    if ops.contains(&at) {
                        let first = (ops.start..=at).any(|i| {
                            let outside = part.stored.from[i].iter().any(|&w| w < ops.start);
                            outside && !before.hold(&part, i)
                        });
                        *stale.entry((part.what.clone(), if ops.start == at { "the pass alone" } else { "from before it" })).or_insert(0) += usize::from(first);
                    }
                    before.run(&part, ops.clone());
                    // as it is
                    for p in part.before(&ops).unwrap() {
                        assert!(part.stored.ready(&p.ops) && p.nodes <= program::MAX_NODES, "{}", part.what);
                        part.stored.ran(p.ops.clone(), true);
                        bytes.run(&part, p.ops);
                        again += 1;
                    }
                    assert!(part.stored.ready(&ops), "{} {ops:?}", part.what);
                    for i in ops.clone().filter(|&i| part.stored.from[i].iter().any(|&w| w < ops.start)) {
                        assert!(bytes.hold(&part, i), "{} {ops:?}: {} reads what another wrote", part.what, part.l.ops[i].node);
                    }
                    part.stored.ran(ops.clone(), true);
                    bytes.run(&part, ops);
                    timed += 1;
                }
                assert!(timed > app.len(), "{}: {timed} pieces of {} operations", part.what, app.len());
            }
            // The programs of the trace, in order behind all that.
            for p in program::plain(&part.l, &part.spans).unwrap() {
                assert!(part.before(&p.ops).unwrap().is_empty(), "{} {:?}", part.what, p.ops);
                part.stored.ran(p.ops, true);
            }
        }
        eprintln!("pieces with an expert pass that read what others left: {stale:?}; {again} programs run ahead of pieces");
        let from = |what: &str| stale[&(what.to_string(), "from before it")];
        assert!(from("step") > 0 && from("draft") > 0 && from("prompt") == 0 && again > 0);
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

    /// A piece without room is left out. Behind a failure on the card nothing more is sent.
    #[test]
    fn only_a_session_that_works_goes_on_behind_an_error() {
        struct Card(Result<()>);
        impl Session for Card {
            fn settle(&mut self) -> Result<()> { self.0.clone() }
            fn close(self) -> Result<()> { Ok(()) }
        }
        let tainted = || Card(Err("DAG session tainted by previous hardware or transfer error".into()));
        assert!(matches!(miss("invalid packet length or count", &mut Card(Ok(()))), Miss::Refused(why) if why == "invalid packet length or count"));
        let fault = "invalid MME report pair for request 11639, fault 4";
        assert!(matches!(miss(fault, &mut tainted()), Miss::Ends(e) if e.to_string() == fault && e.left() == Left::Whole));
        assert!(matches!(miss(Failed::step_refused("counts"), &mut tainted()), Miss::Ends(_)));
    }
}
