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
/// Finish a complete block with one row of the final layer, or retain narrow final tiles.
pub(super) const READOUT: &str = "GAUDIUM_Q4_DIRECT_BLOCK_READOUT";

// TODO(proof #1217): only the measured converted FP8-all load with BF16 KV
// can change the final tile and its scratch lifetimes.
pub(super) fn readout_enabled(spec: &ModelSpec, flag: std::result::Result<String, std::env::VarError>) -> Result<bool> {
    let enabled = match flag {
        Err(std::env::VarError::NotPresent) => true,
        Ok(v) if v.trim() == "1" => true,
        Ok(v) if v.trim() == "0" => false,
        _ => return Err(format!("{READOUT} expects 0 or 1").into()),
    };
    Ok(enabled && spec.fp8_weights && spec.fp8_moe_experts && spec.bf16_sites.is_empty() && !spec.fp8_values && !spec.fp8_quantized)
}

// TODO(proof #1217): only a route arena capacity error permits narrow tiles.
// Session health and private reservation checks must still fail the load.
pub(super) fn optional_routes<T>(allocation: Result<T>) -> Result<Option<T>> {
    match allocation {
        Ok(words) => Ok(Some(words)),
        Err(e) if e.downcast_ref() == Some(&g2cf_exec::arena::Error::Capacity) => Ok(None),
        Err(e) => Err(e),
    }
}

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
    pub(super) readout: bool,
    library: Library,
    /// Bytes of its route words.
    routes: u64,
    /// Workspace of the block, that of the tile included.
    pub(super) scratch: u64,
}

impl Objects {
    /// The block of a load with target `plans`: `None` when it asks for none, or reads its prompts
    /// in no wide tile that a block has several of.
    pub(super) fn plan(plans: &[RowsPlan], pins: &Path, steer_layer: Option<usize>, readout: bool) -> Result<Option<Self>> {
        let rows = asked()?;
        let Some(tile) = plans.iter().find(|p| p.prompt_only).filter(|p| rows >= 2 * p.rows && rows.is_multiple_of(p.rows)) else {
            return Ok(None);
        };
        let parts = usize::try_from(rows / tile.rows)?;
        let readout = readout && rows == ROWS && tile.rows == 512;
        let plan = Plan::with_readout(tile, parts, readout)?;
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
        Ok(Some(Self { tile: tile.rows, parts, readout, library, routes, scratch: plan.bytes }))
    }

    /// `parts` tiles of `tile` rows without programs.
    #[cfg(test)]
    pub(super) fn of(tile: u64, parts: usize) -> Self {
        Self { tile, parts, readout: false, library: Library(BTreeMap::new()), routes: 0, scratch: 0 }
    }

    /// Rows of the block.
    pub(super) fn rows(&self) -> u64 {
        self.tile * self.parts as u64
    }

    /// The tile it is made of, if that one is among the `loaded` widths: over another one it would have
    /// other rows, in a workspace planned for these.
    // TODO(proof #1217): a block is prepared only over the tile it was planned for.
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
    readout: Option<Readout>,
    /// By part: where the host writes its cursor, its embedding rows and its token lines.
    inputs: Vec<[Span; 3]>,
    /// By part, the copies that put its residual taps where the drafter reads the tile's.
    taps: Vec<Vec<PreparedDag>>,
    /// What each launch reads and writes of the lane's states and caches.
    pub(super) uses: Vec<crate::engine::multi_card::rotation::Uses>,
}

impl Block {
    pub(super) fn has_readout(&self) -> bool {
        self.readout.is_some()
    }

    /// Prepares the block of the tile `plan` on the session's buffers. `drafted`: a drafter on the
    /// card reads the prompts too. `None`: no room for its route words, and nothing was made. An error behind
    /// them has released every program. The words and the windows of the kernels staged so far stay the session's.
    // TODO(proof #1217): a block is loaded whole or leaves no program behind.
    pub(super) fn prepare(s: &mut Session<'_, '_>, plan: &RowsPlan, own: &Objects, drafted: bool) -> Result<Option<Self>> {
        let block = Plan::with_readout(plan, own.parts, own.readout)?;
        let scratch = s.buf.scratch.span();
        if block.bytes > scratch.bytes() || s.settle.is_none() {
            return Err("a prompt block without its workspace or its state copies".into());
        }
        let model = s.buf.model.span();
        let words = s.pairs.iter().find(|p| p.plan.rows == plan.rows).ok_or("a prompt block without its tile")?.storage.span();
        let Some(routes) = optional_routes(s.s.alloc_compact_routes(own.routes))? else { return Ok(None) };
        // TODO(proof #1217): the words of the other descriptors are zero before any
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
        let this = |inputs, uses| Self { part: plan.rows as usize, rows: rows as usize, runs, inputs, taps, uses, readout: None };
        let uses = made.and_then(|()| rotate::uses(model, &plan.layout, steps.iter().zip(launches.windows(2).map(|w| w[1] - w[0]))));
        match (uses, inputs) {
            (Ok(uses), Ok(inputs)) => {
                let this = this(inputs, uses);
                match this.verify(s.s) {
                    Ok(()) => Ok(Some(this)),
                    Err(e) => super::super::cleanup::finish(Err(e), "release a prompt block", this.release(s.s)),
                }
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
        super::super::cleanup::release_all(programs.chain(self.taps.into_iter().flatten()).chain(self.readout.map(|r| r.part.program)), |p| s.release(p))
    }

    pub(super) fn verify(&self, s: &mut DagSession) -> Result<()> {
        for run in &self.runs {
            if let Run::Program(part) = run {
                s.verify_program(&part.program)?;
            }
        }
        for p in self.taps.iter().flatten().chain(self.readout.as_ref().map(|r| &r.part.program)) {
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
    // TODO(proof #1217): the lane is settled, every row of the block is a prompt row,
    // a final block has a separate readout, and nothing the lane reads changes before the block is done.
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
        let (done, ahead) = crate::threads::scope(|scope| {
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
            (done, reader.and_then(|r| crate::threads::wait(r).ok()).flatten())
        })?;
        if !done? {
            return Ok(None);
        }
        self.ahead = ahead;
        if let (Some([stats, _]), Some(start), Some(prepared), Some(uploaded)) = (&mut self.counters, start, prepared, uploaded) {
            stats.prepare += prepared - start;
            stats.upload += uploaded - prepared;
        }
        // A final block gets its token from finish_block while the reply still holds the scratch.
        Ok(Some(Reply { tokens: vec![0; input.len()], count: 1, repicked: false, running }))
    }
}

/// The last attention layer and vocabulary product of the ordinary one-row step. It writes
/// the same K/V row again. The three preceding raw keys of its four-row index entry are in
/// the cache. No convolution or recurrent state is advanced by this program.
struct Readout {
    part: Part,
    inputs: [(Span, Span); 2],
}

// TODO(proof #1217): the suffix contains exactly the final layer and readout, one
// complete routed pass and no acceptance, recurrent or earlier-layer work.
pub(super) fn last_layer(seq: &Sequence) -> Result<Section<'_>> {
    let last = |label: &String| split_layer(label).is_some_and(|(l, _)| l == LAYERS - 1);
    let start = seq.labels.iter().position(last).ok_or("missing final layer")?;
    let end = seq.labels.iter().position(|l| l == "argmax").ok_or("missing final pick")? + 1;
    let labels = seq.labels.get(start..end).ok_or("pick before the last layer")?;
    let ops = &seq.ops[start..end];
    if labels.iter().any(|l| split_layer(l).is_some() && !last(l))
        || !labels.iter().any(|l| l.ends_with("_qsa_prep"))
        || labels.iter().any(|l| l.contains("_gdn"))
        || ops.iter().filter(|op| matches!(op, Work::Routed(..))).count() as u64 != 2 * route_batches(1)
    {
        return Err("unexpected last layer of the one-row step".into());
    }
    Ok(Section {
        ops, labels, pairs: pairs::within(&seq.pairs, start..end), layers: 1,
        beside: seq.beside, core: false, reuse: vec![], explicit: vec![],
    })
}

// TODO(proof #1217): gather both final rows before writing either into shared scratch.
fn last_inputs(block: &Plan<'_>, scratch: Span, one: &RowsBindings<'_>) -> Result<[(Span, Span); 2]> {
    let row = |name: &str| -> Result<_> {
        let from = block.tensor(scratch, block.shape.parts - 1, name)?;
        let to = one.tensor(name, false)?;
        if to.bytes().checked_mul(block.shape.part) != Some(from.bytes()) {
            return Err(format!("unexpected width of {name}").into());
        }
        Ok((from.subspan(from.bytes() - to.bytes(), to.bytes())?, to))
    };
    let [a, b] = super::super::block::LAST_INPUTS.map(row);
    Ok([a?, b?])
}

impl Session<'_, '_> {
    /// Lowest load priority. Without room, leave the existing narrow final tiles in place.
    pub(super) fn add_readout(&mut self, setup: &Setup) -> Result<()> {
        let block = self.block.as_mut().ok_or("readout without a prompt block")?;
        let tile = self.pairs.iter().find(|p| p.plan.rows == block.part as u64).ok_or("missing block tile")?;
        let one = self.pairs.iter().find(|p| p.plan.rows == 1).ok_or("missing reply step")?;
        let plan = Plan::with_readout(tile.plan, block.rows / block.part, true)?;
        let inputs = last_inputs(&plan, self.buf.scratch.span(), &one.bindings)?;
        let at = setup.plans.iter().position(|p| p.rows == 1).ok_or("missing reply kernels")?;
        let auth = setup.libraries[at].authenticate(one.widths)?;
        let p = one.plan;
        // Keep the same offsets as the whole step. Its main program can omit grouped
        // attention before a front, so use separate words when the two schedules differ.
        let storage = if one.from == 0 {
            one.storage
        } else {
            let Some(words) = optional_routes(self.s.alloc_compact_routes(route_bytes(p)?))? else { return Ok(()) };
            let zeros = vec![0; words.bytes() as usize];
            self.s.upload(words, &zeros)?;
            if self.s.download(words)? != zeros {
                return Err("readout route init drift".into());
            }
            words
        };
        let seq = Bound {
            p, b: one.bindings, odd: false, id_lines: self.buf.ids.span().subspan(0, line_bytes(1))?,
            prefill_commit: false,
        }.lower_paired_steered(storage.span(), Reach::whole(p), None)?;
        let section = last_layer(&seq)?;
        let layout = window::pack(&seq.ops, &auth)?;
        let entries = window::entries(&layout, &auth)?;
        let mut set = Active::new();
        let used = |name: &str| section.ops.iter().any(|op| matches!(op, Work::Kernel(k, ..) if k.file == name));
        let before = self.s.free_command_pages();
        let mut make = || -> Result<_> {
            stage_into(&mut set, self.s, &mut self.code, self.lease, &auth, auth.iter().filter(|(name, _)| used(name)), &entries)?;
            self.lease.before_program()?;
            prepare(self.s, &set, &section)
        };
        let Some(program) = if_room(make())? else { return Ok(()) };
        if let Err(e) = check_plan(&program, true).and_then(|_| Ok(self.s.verify_program(&program)?)) {
            #[cfg(feature = "rapid-family")]
            crate::engine::rapid_family::untracked(&program);
            return super::super::cleanup::finish(Err(e), "release block readout", self.s.release(program).map_err(Into::into));
        }
        #[cfg(feature = "rapid-family")]
        crate::engine::rapid_family::remember(&program);
        let part = Part { program, planned: Planned::of(1, &section), names: vec![] };
        block.readout = Some(Readout { part, inputs });
        let free = self.s.free_command_pages();
        eprintln!("[gaudium] Qwen4 Direct prompt block has a one-row readout, {} command pages, {free} free", before.saturating_sub(free));
        Ok(())
    }

    /// Called before the block's scratch is released or the lane advanced.
    // TODO(proof #1217): only the last prompt row of a full committed text block
    // supplies the cursor and residuals, and only its own finite logits can supply a token.
    pub(super) fn finish_block(&mut self, lane: &Lane, reply: &mut Reply) -> Result<()> {
        let block = self.block.as_ref().filter(|b| b.rows == reply.tokens.len()).ok_or("bad final block")?;
        let readout = block.readout.as_ref().ok_or("no final block readout")?;
        let one = self.pairs.iter().find(|p| p.plan.rows == 1).ok_or("no reply width")?;
        let end = lane.pos.checked_add(block.rows).filter(|&end| end <= lane.limit).ok_or("final block exceeds context")?;
        if !lane.settled() || lane.pictures.is_some() {
            return Err("invalid lane for a final text block".into());
        }
        self.lease.verify()?;
        let [a, b] = readout.inputs.map(|(from, _)| self.buf.read(self.s, from));
        let rows = [a?, b?];
        if let Some(values) = &mut self.values {
            values.before(self.s, one.plan, self.room.loans())?;
        }
        for ((_, to), row) in readout.inputs.into_iter().zip(rows) {
            self.buf.put(self.s, to, &row)?;
        }
        self.buf.put(self.s, one.bindings.cursor("cursor", false)?, &placed::cursor(end - 1, 0)?)?;
        launch(self.s, self.lease, &mut self.counters, &readout.part, 1, &mut None)?;
        let tokens = words(&self.buf.read(self.s, one.bindings.tensor("tokens", false)?)?)?;
        if tokens.len() != 1 || !(0..VOCAB as i32).contains(&tokens[0]) {
            return Err("invalid block readout".into());
        }
        self.not_finite = self.not_finite(&tokens, one.bindings.tensor("logits", false)?, |_| true, |_| true)?;
        self.old_rows.read(self.not_finite.is_empty());
        *reply.tokens.last_mut().ok_or("empty final block")? = tokens[0];
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_capacity_can_omit_the_readout_routes() -> Result<()> {
        use g2cf_exec::arena::Error;
        assert_eq!(optional_routes(Ok(17))?, Some(17));
        assert_eq!(optional_routes::<()>(Err(Error::Capacity.into()))?, None);
        assert!(optional_routes::<()>(Err(Error::Alignment.into())).is_err());
        assert!(optional_routes::<()>(Err("unhealthy session".into())).is_err());
        assert!(optional_routes::<()>(Err("route allocation overlapped private reservation".into())).is_err());
        Ok(())
    }

    #[test]
    fn readout_requires_converted_fp8_all_and_can_be_disabled() -> Result<()> {
        use crate::engine::qwen4::{direct::decode::resolved_fp8_spec, tests::spec_35b};
        let mut spec = resolved_fp8_spec(true);
        let enabled = |s: &ModelSpec| readout_enabled(s, Err(std::env::VarError::NotPresent));
        assert!(enabled(&spec)?);
        assert!(!readout_enabled(&spec, Ok("0".into()))?);
        assert!(readout_enabled(&spec, Ok("2".into())).is_err());
        assert!(!enabled(&spec_35b())?);
        assert!(!enabled(&resolved_fp8_spec(false))?);
        spec.fp8_values = true;
        assert!(!enabled(&spec)?);
        spec.fp8_values = false;
        spec.fp8_quantized = true;
        assert!(!enabled(&spec)?);
        spec.fp8_quantized = false;
        spec.bf16_sites.insert("L0_me".to_owned());
        assert!(!enabled(&spec)?);
        Ok(())
    }

    #[test]
    fn a_final_block_supplies_all_inputs_of_the_last_layer() -> Result<()> {
        use crate::engine::qwen4::{direct::decode::resolved_fp8_spec, tests::spec_35b};
        for spec in [spec_35b(), resolved_fp8_spec(false), resolved_fp8_spec(true)] {
            let p = RowsPlan::build_replay_ctx(&spec, 1, 262144)?;
            let tile = RowsPlan::build_wide_prompt_packed(&spec, 512, p.max_ctx)?;
            let plan = Plan::with_readout(&tile, 4, true)?;
            let [model, scratch, id_lines, words] = step_spans(&p, ROUTE_ARENA)?;
            let b = p.bind(model, scratch)?;
            let mut a = Arena::hbm(0x1001_6000_0000_0000, 160 << 30)?;
            let wide = a.persistent(plan.bytes, CACHE_LINE)?;
            let [(x, xt), (y, yt)] = last_inputs(&plan, wide, &b)?;
            assert!(!x.overlaps(y) && !xt.overlaps(yt));
            let seq = Bound { p: &p, b, odd: false, id_lines, prefill_commit: false }
                .lower_paired_steered(words, Reach::whole(&p), None)?;
            let section = last_layer(&seq)?;
            assert_eq!(section.labels.last().unwrap(), "argmax");
            let mut written = BTreeSet::new();
            let mut external = BTreeSet::new();
            let nodes = p.graph.node_io_views();
            for node in nodes.iter().skip_while(|n| !n.name.starts_with("L39_")) {
                for t in &node.inputs {
                    if !t.persistent && !written.contains(t.name) {
                        external.insert(t.name);
                    }
                }
                written.extend(node.outputs.iter().map(|t| t.name));
                if node.name == "argmax" { break; }
            }
            assert_eq!(external, super::super::super::block::LAST_INPUTS.into_iter().collect());
        }
        Ok(())
    }
}
