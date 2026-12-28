//! Prompt blocks on the card ([`super::super::block`]): several full wide tiles in one pass, with
//! one expert pass a layer over the rows of all of them.
//!
//! A block is an addition to a load, never a condition of it: it takes the command pages, the
//! route words and the workspace that everything else leaves, and without them prompts go on in
//! single tiles. Both ways give the same bits.
use super::super::block::{is_rows, Plan, Step, CURSOR_LINE, EMBEDDING};
use super::*;
use crate::engine::{direct_prefix::copy_programs, multi_card::relay::{Card, Turn}, qwen4::graphs::Q4_DRAFT_TAPS};
use g2cf_exec::{packets::dag::EdmaTransfer, tpc::Element};

/// Rows of a prompt block: unset = [`ROWS`], 0 = none.
pub(crate) const ENV: &str = "GAUDIUM_Q4_DIRECT_PROMPT_BLOCK";
/// The most rows one expert pass takes: from there on the experts are the smaller part of a tile.
const ROWS: u64 = 2048;

/// The rows a block is asked to have.
fn asked() -> Result<u64> {
    let rows = match std::env::var(ENV) {
        Ok(v) => v.trim().parse().map_err(|_| format!("{ENV} expects a number of rows, got {v:?}"))?,
        Err(std::env::VarError::NotPresent) => ROWS,
        Err(e) => return Err(format!("{ENV}: {e}").into()),
    };
    if rows != 0 && !is_rows(rows) {
        return Err(format!("{ENV}={rows}: a prompt block has 0 rows (none), 1024 or 2048").into());
    }
    Ok(rows)
}

/// The host's part of a block, made before the card is opened.
pub(super) struct Objects {
    /// Rows of the tile it is made of.
    tile: u64,
    parts: usize,
    library: Library,
    /// Bytes of its route words.
    routes: u64,
    /// Workspace of the block, that of the tile included.
    pub(super) scratch: u64,
}

impl Objects {
    /// The block of a load with target `plans`: `None` when it asks for none, or reads its prompts
    /// in no wide tile that a block has several of.
    pub(super) fn plan(plans: &[RowsPlan], pins: &Path, steer_layer: Option<usize>) -> Result<Option<Self>> {
        let rows = asked()?;
        let Some(tile) = plans.iter().find(|p| p.prompt_only).filter(|p| rows >= 2 * p.rows && rows.is_multiple_of(p.rows)) else {
            return Ok(None);
        };
        let parts = usize::try_from(rows / tile.rows)?;
        let plan = Plan::new(tile, parts)?;
        let mut a = Arena::hbm(0x1001_6000_0000_0000, 160 << 30)?;
        let mut span = |bytes| a.persistent(bytes, CACHE_LINE);
        let [model, scratch, words, room] = [span(tile.layout.bytes())?, span(plan.bytes)?, span(route_bytes(tile)?)?, span(ROUTE_ARENA)?];
        let steer = match steer_layer {
            Some(layer) => Some(SteerArena::cut(layer, span(SteerArena::total_bytes(rows)?)?, rows)?),
            None => None,
        };
        let (steps, routes) = plan.lower_steered(model, scratch, words, room, steer)?;
        let mut library = Library(BTreeMap::new());
        for step in &steps {
            if let Step::Program { ops, .. } = step {
                library.add(ops, pins)?;
            }
        }
        library.authenticate(rows::Rows::new(8)?)?;
        // (the shortest front of the narrow steps is loaded before the block, too)
        let front = step_fronts(tile.max_ctx).last().map(|until| Reach { until, in_place: false, behind: false });
        let left = plans.iter().try_fold(ROUTE_ARENA, |left, p| {
            let front = front.filter(|_| !prompt_only(p.rows)).map(|reach| reach_route_bytes(p, reach)).transpose()?;
            Ok::<_, Box<dyn std::error::Error>>(left.saturating_sub(route_bytes(p)? + front.unwrap_or(0)))
        })?;
        if routes > left {
            eprintln!("[gaudium] Qwen4 Direct prompt block of {rows} rows: no room for its route words, left out");
            return Ok(None);
        }
        Ok(Some(Self { tile: tile.rows, parts, library, routes, scratch: plan.bytes }))
    }

    /// `parts` tiles of `tile` rows without programs.
    #[cfg(test)]
    pub(super) fn of(tile: u64, parts: usize) -> Self {
        Self { tile, parts, library: Library(BTreeMap::new()), routes: 0, scratch: 0 }
    }

    /// Rows of the block.
    pub(super) fn rows(&self) -> u64 {
        self.tile * self.parts as u64
    }

    /// The tile it is made of, if that one is among the `loaded` widths: over another one it would have
    /// other rows, in a workspace planned for these.
    // TODO(rusty-bends-overhaul): a block is prepared only over the tile it was planned for.
    pub(super) fn tile<'p>(&self, plans: &'p [RowsPlan], loaded: &[u64]) -> Option<&'p RowsPlan> {
        plans.iter().find(|p| p.prompt_only && p.rows == self.tile && loaded.contains(&p.rows))
    }
}

enum Run {
    Program(Part),
    /// A core of the tile's own program, for one part.
    Core { core: usize, part: usize },
}

pub(super) struct Block {
    /// Rows of a part, a tile of the width the block is made of, and of all.
    pub(super) part: usize,
    pub(super) rows: usize,
    runs: Vec<Run>,
    /// By part: where the host writes its cursor, its embedding rows and its token lines.
    inputs: Vec<[Span; 3]>,
    /// By part, the copies that put its residual taps where the drafter reads the tile's.
    taps: Vec<Vec<PreparedDag>>,
    /// What each launch reads and writes of the lane's states and caches.
    pub(super) uses: Vec<crate::engine::multi_card::rotation::Uses>,
}

impl Block {
    /// Prepares the block of the tile `plan` on the session's buffers. `drafted`: a drafter on the
    /// card reads the prompts too.
    // TODO(rusty-bends-overhaul): a block is loaded whole or leaves no program behind.
    pub(super) fn prepare(s: &mut Session<'_, '_>, plan: &RowsPlan, own: &Objects, drafted: bool) -> Result<Self> {
        let block = Plan::new(plan, own.parts)?;
        let scratch = s.buf.scratch.span();
        if block.bytes > scratch.bytes() || s.settle.is_none() {
            return Err("a prompt block without its workspace or its state copies".into());
        }
        let model = s.buf.model.span();
        let words = s.pairs.iter().find(|p| p.plan.rows == plan.rows).ok_or("a prompt block without its tile")?.storage.span();
        let routes = s.s.alloc_compact_routes(own.routes)?;
        // TODO(rusty-bends-overhaul): the words of the other descriptors are zero before any
        // program reads them, and no publisher writes one.
        let clear = vec![0; usize::try_from(routes.bytes())?];
        s.s.upload(routes, &clear)?;
        if s.s.download(routes)? != clear {
            return Err("route words of a prompt block differ".into());
        }
        let (steps, _) = block.lower_steered(model, scratch, words, routes.span(), s.steer.as_ref().map(|st| st.arena))?;
        let auth = own.library.authenticate(rows::Rows::new(8)?)?;
        let ops = steps.iter().filter_map(|step| match step {
            Step::Program { ops, .. } => Some(ops),
            Step::Core { .. } => None,
        });
        let layout = window::pack(ops.flatten(), &auth)?;
        let entries = window::entries(&layout, &auth)?;
        let set = stage(s.s, &mut s.code, s.lease, &auth, &entries)?;
        let rows = block.shape.rows();
        let mut runs = Vec::new();
        let mut taps = Vec::new();
        let mut launches = Vec::new();
        let made = (|| -> Result<()> {
            for step in &steps {
                launches.push(runs.len());
                let section = match (step, step.section()) {
                    (_, Some(section)) => section,
                    (&Step::Core { core, part }, _) => {
                        runs.push(Run::Core { core, part });
                        continue;
                    }
                    _ => return Err("a launch without a program".into()),
                };
                s.lease.before_program()?;
                let name = format!("block of {rows} rows, launch {}", runs.len());
                for part in prepare_part(s.s, &set, &section, &mut PIECE_TILES.clone(), &name, rows)? {
                    let sound = check_plan(&part.program, section.layers > 0).map_err(|e| format!("{name}: {e}"));
                    runs.push(Run::Program(part));
                    sound?;
                }
            }
            launches.push(runs.len());
            if drafted {
                let tile = plan.bind(model, scratch.subspan(0, plan.scratch_bytes)?)?;
                for part in 0..own.parts {
                    let copies = Q4_DRAFT_TAPS.map(|tap| -> Result<EdmaTransfer> {
                        Ok({
                            let [from, to] = [block.tensor(scratch, part, tap)?, tile.tensor(tap, false)?];
                            EdmaTransfer::linear(from, to, u32::try_from(from.bytes())?, Element::U32)?
                        })
                    });
                    taps.push(copy_programs(s.s, &copies.into_iter().collect::<Result<Vec<_>>>()?)?);
                }
            }
            Ok(())
        })();
        let inputs = (0..own.parts)
            .map(|part| {
                let lines = block.token_lines(scratch, part)?.subspan(0, plan.rows * CACHE_LINE)?;
                Ok([block.tensor(scratch, part, CURSOR_LINE)?, block.tensor(scratch, part, EMBEDDING)?, lines])
            })
            .collect::<Result<Vec<_>>>();
        let this = |inputs, uses| Self { part: plan.rows as usize, rows: rows as usize, runs, inputs, taps, uses };
        let uses = made.and_then(|()| rotate::uses(model, &plan.layout, steps.iter().zip(launches.windows(2).map(|w| w[1] - w[0]))));
        match (uses, inputs) {
            (Ok(uses), Ok(inputs)) => {
                let this = this(inputs, uses);
                this.verify(s.s)?;
                Ok(this)
            }
            (Err(e), _) | (_, Err(e)) => {
                super::super::cleanup::finish(Err(e), "release a prompt block", this(vec![], vec![]).release(s.s))
            }
        }
    }

    fn release(self, s: &mut DagSession) -> Result<()> {
        let programs = self.runs.into_iter().filter_map(|run| match run {
            Run::Program(part) => Some(part.program),
            Run::Core { .. } => None,
        });
        super::super::cleanup::release_all(programs.chain(self.taps.into_iter().flatten()), |p| s.release(p))
    }

    pub(super) fn verify(&self, s: &mut DagSession) -> Result<()> {
        for run in &self.runs {
            if let Run::Program(part) = run {
                s.verify_program(&part.program)?;
            }
        }
        for p in self.taps.iter().flatten() {
            s.verify_program(p)?;
        }
        Ok(())
    }

    /// Puts the residual taps of a part where the context programs of the drafter read a tile's. The
    /// block still counts as `running`: its workspace holds them.
    pub(super) fn show(&self, s: &mut DagSession, part: usize, _running: &Running) -> Result<()> {
        settle::run(s, self.taps.get(part).ok_or("a prompt block without its residual taps")?)
    }
}

impl Session<'_, '_> {
    /// Reads a whole block of prompt rows from the lane's cursor. `None`: `cancelled` between two
    /// programs. Then, and when a program fails, the lane still stands in front of the block: a
    /// block writes side 1 of the state pairs, which only [`settle::Settle::tile`] makes the lane's,
    /// its own workspace, and rows of the caches behind the lane's cursor.
    // TODO(rusty-bends-overhaul): the lane is settled, every row of the block is a prompt row and
    // not the prompt's last, and nothing the lane reads changes before the block is done.
    pub(super) fn read_block(&mut self, l: &Lane, input: &[i32], next: Option<Vec<i32>>, cancelled: &impl Fn() -> bool) -> Result<Option<Reply>> {
        self.read_block_in(l, input, next.map(|tokens| (&[][..], tokens)), cancelled, None)
    }

    /// [`Self::read_block`], as the `turn` of this card among several. `next`: the block it reads after
    /// this one, and the tokens between them.
    pub(super) fn read_block_in(&mut self, l: &Lane, input: &[i32], next: Option<(&[i32], Vec<i32>)>, cancelled: &impl Fn() -> bool, mut turn: Option<&mut Turn<'_>>) -> Result<Option<Reply>> {
        self.lease.verify()?;
        let start = self.counters.map(|_| Instant::now());
        let block = self.block.as_ref().filter(|b| b.rows == input.len()).ok_or("no prompt block of this width")?;
        let pair = self.pairs.iter().find(|p| p.plan.rows == block.part as u64).ok_or("a prompt block without its tile")?;
        let limit = l.limit as u64 == pair.plan.max_ctx && l.pos.checked_add(input.len()).is_some_and(|end| end <= l.limit);
        if !l.settled() || !limit || input.iter().any(|id| !(0..VOCAB as i32).contains(id)) {
            return Err("a prompt block starts from a committed even state".into());
        }
        if let Some(values) = &mut self.values {
            values.soil();
        }
        let running = self.room.step();
        let table = &self.ple.tables[0].1;
        let rows = match self.ahead.take().and_then(|a| a.matching(&l.ctx, input)) {
            Some(rows) => rows,
            None => {
                let mut rows = vec![0; 4096 * input.len()];
                table.lookup_bf16_bytes(&l.ctx, input, &mut rows)?;
                rows
            }
        };
        super::super::super::finite(&[&rows])?;
        let prepared = start.map(|_| Instant::now());
        let at = |part: usize| l.pos + part * block.part;
        let mut placed = placed::Placed::default();
        for (part, &[cursor, embedding, lines]) in block.inputs.iter().enumerate() {
            let own = part * block.part..(part + 1) * block.part;
            let (ids, way) = placed.tile(l.pictures.as_deref(), pair.plan.max_ctx, at(part), &input[own.clone()])?;
            self.buf.put(self.s, cursor, &placed::cursor(at(part), way)?)?;
            self.buf.put(self.s, embedding, &rows[4096 * own.start..4096 * own.end])?;
            self.buf.put(self.s, lines, &token_lines(&ids))?;
        }
        placed.write(self.s, self.buf, &pair.bindings, pair.plan.max_ctx)?;
        let place = |name| pair.bindings.tensor(name, false);
        self.buf.put(self.s, place("zero_slot")?, &control(0)?)?;
        let uploaded = prepared.map(|_| Instant::now());
        // (one expert pass over the rows of all parts)
        self.old_rows.step();
        let (done, ahead) = std::thread::scope(|scope| {
            let reader = next.map(|(between, tokens)| {
                let mut ctx = l.ctx.clone();
                ctx.advance(input);
                ctx.advance(between);
                scope.spawn(move || PleAhead::read(table, ctx, tokens))
            });
            let done = (|| -> Result<bool> {
                for (launch_no, run) in block.runs.iter().enumerate() {
                    if cancelled() || crate::signals::term_requested() {
                        return Ok(false);
                    }
                    if let Some(turn) = &mut turn {
                        turn.before(&mut Card { session: self.s, areas: &[self.buf.model] }, launch_no)?;
                    }
                    match run {
                        Run::Program(part) => launch(self.s, self.lease, &mut self.counters, part, block.rows, &mut None)?,
                        &Run::Core { core, part } => {
                            self.buf.put(self.s, place("cursor")?, &control(at(part))?)?;
                            for piece in pair.core(core, at(part), l.edge)? {
                                launch(self.s, self.lease, &mut self.counters, piece, block.rows, &mut None)?;
                            }
                        }
                    }
                    if let Some(turn) = &mut turn {
                        turn.behind(&mut Card { session: self.s, areas: &[self.buf.model] }, launch_no)?;
                    }
                }
                Ok(true)
            })();
            (done, reader.and_then(|r| r.join().ok()).flatten())
        });
        if !done? {
            return Ok(None);
        }
        self.ahead = ahead;
        if let (Some([stats, _]), Some(start), Some(prepared), Some(uploaded)) = (&mut self.counters, start, prepared, uploaded) {
            stats.prepare += prepared - start;
            stats.upload += uploaded - prepared;
        }
        // (no caller uses the tokens of a tile without the prompt's last row)
        Ok(Some(Reply { tokens: vec![0; input.len()], count: 1, repicked: false, running }))
    }
}
