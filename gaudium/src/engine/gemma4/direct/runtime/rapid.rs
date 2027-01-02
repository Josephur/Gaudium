//! Rebind the plain single-lane programs on a drained, resident Gemma load.
use super::super::engine::{admit, Admitted};
use super::super::reuse;
use super::{Beside, Emit, Emitter, Kernels, OnCard, Prepare, Resident, ResidentBuffer, TableTexts, Widths, KERNELS};
use crate::engine::{
    direct_owner::Owner,
    direct_state::{
        replay::{self, rows_end, Mark},
        PromptState,
    },
    rapid_family::{self, Budget, Config},
};

/// The load of `c`, and the HBM of the position a replay marks: beside the layout, as the kept
/// positions of a serving load are, which give way to it.
fn admitted(c: &Config) -> Result<(Admitted, u64), String> {
    let cfg = c.engine_config()?;
    replay::beside(c.usable, |card| {
        let a = admit(&cfg, Some(card), false)?;
        // (the rings hold a window and a tile at every context)
        let (total, mark) = (a.total, replay::bytes(&reuse::state_of(&a.layout)?));
        Ok((a, total, mark))
    })
}

pub(crate) fn check(c: &Config) -> Result<Budget, String> {
    let (a, mark) = admitted(c)?;
    rapid_family::check_tokens(&c.tokens, a.d.vocab)?;
    a.check_host([])?;
    let arena = a.layout.total().next_multiple_of(4096);
    Ok(Budget {
        blocks: a.d.n_layers,
        usable: c.usable,
        arena,
        weights: a.layout.bytes.weights,
        overhead: a
            .total
            .checked_sub(arena)
            .and_then(|n| n.checked_add(mark))
            .ok_or("Gemma 4 arena exceeds the load plan")?,
    })
}

pub(crate) fn run(c: &Config) -> Result<(), String> {
    let (a, mark) = admitted(c)?;
    a.check_host([])?;
    crate::signals::register_direct()?;
    let texts = TableTexts::load(&KERNELS, &c.kernels).map_err(|e| e.to_string())?;
    let files = a.files(&c.engine_config()?)?;
    let h6 = super::load_h6(&c.h6).map_err(|e| e.to_string())?;
    let coeffs = super::Coefficients::verify(super::H6_VERSION, &h6).map_err(|e| e.to_string())?;
    let owner = Owner::open(&c.model, 1, &a.report, None)?;
    let beside = Beside {
        bytes: a.beside_bytes() + mark,
        fp8: a.fp8.as_ref(),
        suppress: a.suppress.clone(),
        ..Default::default()
    };
    let mut retained = None;
    let mut r = Resident::open_with_texts(
        &a.spec,
        &a.d,
        &c.model,
        &files,
        &c.kernels,
        coeffs,
        a.ctx,
        beside,
        &owner.live,
        &owner.lease,
        &texts,
        Some(&mut retained),
    )
    .map_err(|e| e.to_string())?;
    drop(files);
    let (kernels, sram) = retained.expect("successful load retained Rapid handles");
    let state = reuse::state_of(&r.layout).and_then(|state| {
        owner.lease.before_program()?;
        let mark = Mark::open(&mut r.session, &state).map_err(|e| format!("Gemma 4 marked position: {e}"))?;
        Ok((state, mark))
    });
    let (result, r) = match state {
        Ok((state, mark)) => {
            let mut adapter = Adapter {
                r,
                kernels,
                sram,
                owner: &owner,
                tokens: &c.tokens,
                dir: &c.kernels,
                free: None,
                spares: Vec::new(),
                built: None,
                stream: Vec::new(),
                held: None,
                stale: false,
                state,
                mark,
            };
            owner.live.set_phase("ready", "Rapid Gemma 4 ready");
            (rapid_family::screen(c, &mut adapter), adapter.r)
        }
        Err(e) => (Err(e), r),
    };
    owner.live.set_phase("closing", "Rapid Gemma 4");
    let closed = r.close().map_err(|e| format!("Gemma 4 close: {e}"));
    owner.live.set_phase("idle", "closed");
    rapid_family::finish(result, closed)
}

struct Adapter<'k> {
    r: Resident,
    kernels: Kernels<'k>,
    sram: ResidentBuffer,
    owner: &'k Owner,
    tokens: &'k [i32],
    dir: &'k std::path::Path,
    free: Option<usize>,
    /// What the control's build of this round did with each spare program it came to.
    spares: Vec<(String, Spare)>,
    /// The command pages the control's build left free.
    built: Option<usize>,
    /// The rows read since the request began: a prompt tile takes its tokens by their position.
    stream: Vec<u32>,
    /// The token the next step embeds, as far as the host knows it, and whether it is the card's
    /// own pick: a step that follows its own pick writes nothing, as in serving.
    held: Option<(u32, bool)>,
    /// The score rows are those of another position than the one returned to.
    stale: bool,
    /// What later rows overwrite: the sliding rings, which a marked position holds a copy of.
    state: PromptState,
    /// The marked positions, each with the rows read in front of it.
    mark: Mark<Vec<u32>>,
}

/// What a build did with a spare program it came to.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Spare {
    Made,
    /// Emitted under its number, and without room.
    Short,
    /// Not emitted: the load keeps its last command pages free.
    Kept,
}

/// A load makes spare programs while command pages are left, and the order of a candidate can change
/// the pages a program takes. A build that follows the control's makes the spare programs of the
/// control's and no other, so that the same programs run under both.
struct Pinned<'s, M> {
    on: M,
    spares: &'s mut Vec<(String, Spare)>,
    /// How many of them a build that follows the control's has come to.
    follow: Option<usize>,
}

impl<M: Prepare> Prepare for Pinned<'_, M> {
    type P = M::P;

    fn make(&mut self, what: &str, f: &mut Emitter<'_>) -> super::Result<M::P> {
        self.on.make(what, f)
    }

    // TODO(proof #1217): a build that follows the control's makes each spare program of the control's under the control's number, and no other.
    fn spare(&mut self, what: &str, f: &mut Emitter<'_>) -> super::Result<Option<M::P>> {
        let Some(at) = self.follow.as_mut() else {
            let before = rapid_family::emitted();
            let made = self.on.spare(what, f)?;
            let how = match &made {
                Some(_) => Spare::Made,
                None if rapid_family::emitted() != before => Spare::Short,
                None => Spare::Kept,
            };
            self.spares.push((what.into(), how));
            return Ok(made);
        };
        let how = match self.spares.get(*at) {
            Some((name, how)) if name == what => *how,
            _ => return Err(rapid_family::RebindError::Refused(format!("{what} is not spare program {at} of the control's build").into()).into()),
        };
        *at += 1;
        match how {
            Spare::Made => self.on.make(what, f).map(Some).map_err(|e| {
                crate::engine::direct_prefix::preparation_context(e, |e| {
                    format!("spare program of the control's build: {e}")
                })
            }),
            Spare::Short => {
                rapid_family::pass();
                Ok(None)
            }
            Spare::Kept => Ok(None),
        }
    }

    fn release(&mut self, v: Vec<M::P>) -> super::Result<()> {
        self.on.release(v)
    }

    fn copies(&mut self) -> super::Result<()> {
        self.on.copies()
    }

    fn stage(&mut self, what: &str) {
        self.on.stage(what)
    }
}

/// The token of a replayed row as the card takes it.
// TODO(proof #1217): every replayed token indexes the embedding table.
fn token(id: i32, vocab: u64) -> Result<u32, String> {
    u32::try_from(id).ok().filter(|&t| u64::from(t) < vocab).ok_or_else(|| format!("replayed token {id} outside the vocabulary of {vocab}"))
}

impl Adapter<'_> {
    fn release(&mut self) -> super::Result<()> {
        let r = &mut self.r;
        self.owner.lease.before_program()?;
        r.session.finish_uploads()?;
        // (its copies came out of the pages a load leaves free, behind the programs released here)
        self.mark.retire(&mut r.session)?;
        // TODO(proof #1217): keep the serving list program's pages reserved even when a partial bind needs a full reset.
        if r.progs.is_none() {
            if r.lanes.is_some()
                || r.stage.is_some()
                || r.vit.is_some()
                || r.hearing.is_some()
                || r.taps.is_some()
                || r.lane_taps.is_some()
                || r.steer.is_some()
            {
                return Err("Rapid requires an isolated Gemma 4 text load".into());
            }
            r.lister = super::Lister::none();
            r.session.reset_programs()?;
            r.lister = super::Lister::build(
                &mut r.session,
                self.dir,
                u32::try_from(r.layout.d.vocab)?,
                &[(r.hbm, r.layout.capped, r.layout.lists)],
            )?;
        } else if let Some(old) = r.progs.take() {
            crate::engine::direct_prefix::release(&mut r.session, old.all())?;
        }
        rapid_family::check_pages(&mut self.free, rapid_family::free_command_pages(&r.session))?;
        Ok(())
    }
    fn rebuild(&mut self) -> Result<(), rapid_family::RebindError> {
        let r = &mut self.r;
        let emit = Emit::new(&self.kernels, &r.layout);
        // The control's first build of a round says which spare programs the round has.
        let follow = rapid_family::follows();
        if !follow {
            self.spares.clear();
        }
        let mut binder = Pinned {
            on: OnCard {
                session: &mut r.session,
                emit: &emit,
                made: 0,
                copies: &mut |_| Ok(()),
            },
            spares: &mut self.spares,
            follow: follow.then_some(0),
        };
        let progs = super::build_programs(
            &emit,
            &Widths::default(),
            None,
            &|what| self.owner.live.set_phase("loading", what),
            &mut binder,
        ).map_err(rapid_family::prepare_error)?;
        let came = binder.follow;
        r.progs = Some(progs);
        if came.is_some_and(|n| n != self.spares.len()) {
            return Err(rapid_family::RebindError::Refused(format!("this build came to {} of the {} spare programs of the control's", came.unwrap_or(0), self.spares.len()).into()));
        }
        let free = rapid_family::free_command_pages(&r.session);
        match self.built.filter(|_| follow) {
            None => self.built = Some(free),
            Some(control) if control != free => {
                let more = control as i64 - free as i64;
                eprintln!("[gaudium] Rapid: these programs take {more:+} command pages against the control's; the spare programs are the control's");
                rapid_family::note("spare-programs", &format!("{more:+}"));
            }
            Some(_) => {}
        }
        Ok(())
    }

    fn clear(&mut self) -> super::Result<()> {
        self.owner.lease.before_program()?;
        let state = super::state_span(&self.r.layout, self.r.hbm.span())?;
        super::zero_spans(&mut self.r.session, self.sram, [state])?;
        Ok(())
    }

    fn prefill(&mut self, ids: &[i32]) -> super::Result<()> {
        self.stream = ids.iter().map(|&t| t as u32).collect();
        self.held = None;
        self.tiles(0)
    }

    /// The rows of the stream from `done` on, as serving reads the rest of a long prompt: pairs of
    /// tiles, and the readout behind the last row.
    fn tiles(&mut self, mut done: usize) -> super::Result<()> {
        while done < self.stream.len() {
            done = self.r.prompt_tiles(
                &self.stream,
                &super::Placed::default(),
                done,
                true,
                &self.owner.lease,
            )?;
            self.owner.live.prefill_progress(done as u64);
        }
        Ok(())
    }

    fn context(&self) -> usize {
        self.r.layout.ctx as usize
    }

    // The global caches are only appended to, and a row never reads past its own position: a marked
    // position is the rings, and the rows read in front of it, which a tile takes by their position.
    fn mark_at(&mut self, slot: usize) -> Result<bool, String> {
        let (rows, stream) = (self.stream.len(), self.stream.clone());
        self.guarded(|a, guard| a.mark.save(&mut a.r.session, &a.state, slot, rows, stream, guard))?;
        Ok(true)
    }

    // The rows in front of the position stay as they are on the card, whoever read them and whether
    // this request has read as far. Rows are read next: the pick and the scores are of another position.
    fn rewind_to(&mut self, slot: usize) -> Result<(), String> {
        let stream = self.guarded(|a, guard| {
            let (rows, stream) = a.mark.restore(&mut a.r.session, &a.state, slot, guard)?;
            match stream.len() == rows {
                true => Ok(stream.clone()),
                false => Err(format!("Gemma 4 marked row {rows} with {} rows in front of it", stream.len()).into()),
            }
        })?;
        (self.stream, self.held, self.stale) = (stream, None, true);
        Ok(())
    }

    fn guarded<T>(&mut self, f: impl FnOnce(&mut Self, &dyn Fn() -> Result<(), String>) -> super::Result<T>) -> Result<T, String> {
        let owner = self.owner;
        f(self, &|| owner.lease.before_program()).map_err(|e| e.to_string())
    }
}

impl rapid_family::Resident for Adapter<'_> {
    fn retire(&mut self) -> Result<(), String> {
        self.release().map_err(|e| e.to_string())
    }
    fn control_pages(&self) -> Option<usize> {
        Some(rapid_family::free_command_pages(&self.r.session) + self.mark.pages())
    }
    fn command_pool_pages(&self) -> Option<(usize, usize)> {
        Some((
            self.r.session.free_command_pages(),
            self.r.session.total_command_pages(),
        ))
    }
    fn rebind(&mut self, _: usize, _: usize) -> Result<(), rapid_family::RebindError> {
        self.owner
            .lease
            .before_program()
            .map_err(|e| rapid_family::RebindError::Fatal(e.into()))?;
        rapid_family::stage_active_kernels(&mut self.r.session)?;
        self.rebuild()?;
        // (out of the pages a load leaves free of spare programs for the copies of kept positions)
        self.mark.ready(&mut self.r.session, &self.state)
            .map_err(|e| rapid_family::prepare_error(crate::engine::direct_prefix::preparation_context(e, |e| format!("Gemma 4 marked position: {e}"))))
    }
    fn reset(&mut self, prefix: &[i32]) -> Result<(), String> {
        self.clear().map_err(|e| e.to_string())?;
        self.stream.clear();
        (self.held, self.stale) = (None, false);
        self.mark.clear();
        let prompt = if prefix.is_empty() {
            rapid_family::rows()
        } else {
            prefix.len()
        };
        self.owner
            .live
            .begin_request(prompt as u64, "K=0", "Rapid Gemma 4");
        if !prefix.is_empty() {
            self.prefill(prefix).map_err(|e| e.to_string())?;
            // Greedy serving already has the last pick on the card. Stage Rapid's forced token before timing.
            if let Some(&id) = self.tokens.get(prefix.len()) {
                self.r.set_token(id as u32).map_err(|e| e.to_string())?;
                self.held = Some((id as u32, false));
            }
        }
        Ok(())
    }
    fn stage_decode_token(&mut self, id: i32) -> Result<(), String> {
        let id = token(id, self.r.layout.d.vocab)?;
        if self.held.map(|held| held.0) != Some(id) {
            self.r.set_token(id).map_err(|e| e.to_string())?;
            self.held = Some((id, false));
        }
        Ok(())
    }
    fn heartbeat(&self, detail: &str) {
        self.owner.live.set_phase("ready", detail);
    }
    fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Result<(), String> {
        match (decode, ids) {
            (true, &[id]) => {
                rows_end(pos, 1, self.stream.len(), self.context())?;
                let id = token(id, self.r.layout.d.vocab)?;
                // The step embeds the card's own pick: any other token is written over it first.
                if self.held.take().map(|held| held.0) != Some(id) {
                    self.r.set_token(id).map_err(|e| e.to_string())?;
                }
                self.owner.live.set_phase("decode", "Rapid Gemma 4");
                self.r
                    .step(pos as u32, &self.owner.lease)
                    .map_err(|e| e.to_string())?;
                self.stream.push(id);
                self.owner.live.step(1, 0, 0);
            }
            (false, _) if pos == 0 => self.prefill(ids).map_err(|e| e.to_string())?,
            _ => return Err("Gemma 4 requires uncached prefill or a single decode row".into()),
        }
        self.held = Some((self.r.token().map_err(|e| e.to_string())?, true));
        self.stale = false;
        Ok(())
    }
    fn end_sample(&self, status: &str) {
        self.owner.live.end_request_with(status);
    }
    fn scores(&mut self) -> Result<Vec<f32>, String> {
        if self.stale {
            return Err("Gemma 4 keeps no scores of a marked position".into());
        }
        Ok(self
            .r
            .logits(0)
            .map_err(|e| e.to_string())?
            .chunks_exact(2)
            .map(|b| crate::fp8::bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect())
    }

    fn extend(&mut self, ids: &[i32], pos: usize) -> Result<(), String> {
        let end = rows_end(pos, ids.len(), self.stream.len(), self.context())?;
        let vocab = self.r.layout.d.vocab;
        let ids = ids.iter().map(|&id| token(id, vocab)).collect::<Result<Vec<_>, _>>()?;
        self.stream.extend(ids);
        self.held = None;
        self.owner.live.set_phase("prefill", "Rapid Gemma 4");
        match self.tiles(pos).and_then(|_| self.r.token()) {
            Ok(pick) => (self.held, self.stale) = (Some((pick, true)), false),
            Err(e) => {
                // (the rows of a failed tile are in no cache: the request is over)
                self.stream.truncate(pos);
                return Err(format!("Gemma 4 rows {pos}..{end}: {e}"));
            }
        }
        Ok(())
    }

    // The readout of a tile and of a step leave the card's own pick where the next step reads it.
    fn pick(&mut self) -> Result<i32, String> {
        match self.held {
            Some((id, true)) => i32::try_from(id).map_err(|_| format!("Gemma 4 picked {id}")),
            _ => Err("Gemma 4 has no pick behind a forced token, a return to a marked position or an empty request".into()),
        }
    }

    fn mark(&mut self, slot: usize) -> Result<bool, String> {
        self.mark_at(slot)
    }

    fn rewind(&mut self, slot: usize) -> Result<(), String> {
        self.rewind_to(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::plan::{dims, Extra, TILE};
    use super::super::{plan_for, submission, PromptPlan, Tail};
    use super::*;
    use crate::engine::gemma4::tests::{b12, b31, e2b, e4b};

    /// What the family runner takes of a card.
    const USABLE: u64 = 95 << 30;

    #[test]
    fn every_size_holds_its_longest_context_and_a_marked_position_in_bf16() {
        for (spec, ctx) in [(e2b(), 131_072), (e4b(), 131_072), (b12(), 262_144), (b31(), 262_144)] {
            let d = dims(&spec).unwrap();
            assert!(!d.fp8 && !d.kv8);
            let (l, _, total) = plan_for(&d, ctx, &Extra::default(), Some(USABLE)).unwrap();
            let state = reuse::state_of(&l).unwrap();
            state.check().unwrap();
            // a marked position is every ring, and nothing of the caches that are only appended to
            let mark = replay::bytes(&state);
            assert_eq!(mark, l.rings.bytes().next_multiple_of(4096));
            assert!(state.rows.iter().flat_map(|r| &r.caches).all(|c| !c.overlaps(l.rings)));
            assert!(total + mark <= USABLE, "{} layers at {ctx}: {total} + {mark}", d.n_layers);
            eprintln!("{} layers, {ctx} rows: load {total} B, K/V {} B, marked position {mark} B, {} B free", d.n_layers, l.bytes.kv_global + l.bytes.kv_ring, USABLE - total - mark);
        }
    }

    /// The tiles of a replay that reads `chunk` rows and then steps `probes` rows, again and again. Where
    /// the two fill two tiles from a multiple of two tiles, as the runner's cycles do, one pair reads the
    /// rows, as serving reads the middle of a long prompt.
    #[test]
    fn a_replay_reads_every_row_once_in_order_and_ends_each_call_with_its_readout() {
        let (tile, ctx) = (TILE as usize, 16_384);
        let plan = PromptPlan::new(tile, ctx, true, Tail::Shift);
        let cycles = [(2 * tile - 4, 4), (2 * tile - 64, 64), (2 * tile - 255, 255), (tile, tile)];
        for (chunk, probes) in [(tile, 0), (2 * tile, 0), (4 * tile, 3), (tile, 64), (8 * tile, 1)].into_iter().chain(cycles) {
            let (mut pos, mut calls) = (0, 0);
            while pos + chunk <= ctx {
                let end = pos + chunk;
                let (mut at, mut readouts, mut submissions) = (pos, 0, 0);
                while at < end {
                    submissions += 1;
                    let s = submission(plan, at, end, true, &[], |_| false).unwrap();
                    // a tile begins where the rows read end, or earlier at the end of the context
                    assert!(s.first.start <= at && (s.first.start == at || at > ctx - tile), "{s:?} at {at}");
                    assert!(s.second.is_none_or(|b| b.start == s.first.end && b.end - b.start <= tile));
                    assert!(s.first.end - s.first.start <= tile && s.last().end <= end);
                    readouts += usize::from(s.readout(end).is_some());
                    at = s.last().end;
                }
                assert_eq!((at, readouts), (end, 1));
                assert!(submissions == 1 || chunk + probes != 2 * tile, "{submissions} submissions of {chunk} rows at {pos}");
                calls += 1;
                pos = end + probes.min(ctx - end);
            }
            assert!(calls >= ctx / (chunk + probes) && pos <= ctx);
        }
    }

    /// A block of a replay: 4,096 positions from a multiple of 4,096, all but the last `steps` of them read
    /// in one call. Serving's rule cuts them into whole pairs and the rest, behind which the readout runs.
    /// No tile starts before the rows it is asked for, so no row in front of them is read again.
    #[test]
    fn a_block_of_a_replay_reads_whole_pairs_first_and_its_ragged_rest_last() {
        const BLOCK: usize = 4096;
        let tile = TILE as usize;
        for ctx in [2 * BLOCK, 131_072, 262_144] {
            let plan = PromptPlan::new(tile, ctx, true, Tail::Shift);
            for steps in [0, 1, 32, 255, 256, 257, 512] {
                for block in [0, 1, ctx / BLOCK / 2, ctx / BLOCK - 1] {
                    let (pos, end) = (block * BLOCK, (block + 1) * BLOCK - steps);
                    let (mut at, mut pairs, mut readouts) = (pos, 0, 0);
                    while at < end {
                        let s = submission(plan, at, end, true, &[], |_| false).unwrap();
                        assert_eq!(s.first.start, at, "a tile of rows {pos}..{end} in {ctx}");
                        let whole = s.first.end - at == tile && s.second.is_some_and(|b| b.end - b.start == tile);
                        // (anything but a whole pair ends the rows)
                        assert!(whole || s.last().end == end, "{s:?} of rows {pos}..{end}");
                        pairs += usize::from(whole);
                        readouts += usize::from(s.readout(end).is_some());
                        at = s.last().end;
                    }
                    assert_eq!((at, readouts), (end, 1));
                    assert_eq!(pairs, (BLOCK - steps) / (2 * tile), "{steps} steps in block {block} of {ctx}");
                    assert!(pairs >= 3);
                }
            }
        }
    }

    /// A build into `free` command pages that keeps `keep` of them free of spare programs. A program
    /// takes `unit` pages for each `+` of its name and one more, and is the number it was emitted under.
    struct Pages {
        free: usize,
        unit: usize,
        keep: usize,
        /// Name, number and pages of each program on the card.
        made: Vec<(String, usize, usize)>,
    }

    impl Pages {
        fn new(unit: usize) -> Self {
            Pages { free: 100, unit, keep: 20, made: Vec::new() }
        }
        fn emit(&mut self, what: &str) -> Option<usize> {
            rapid_family::pass();
            let pages = self.unit * (1 + what.matches('+').count());
            self.free = self.free.checked_sub(pages)?;
            self.made.push((what.into(), rapid_family::emitted(), pages));
            Some(rapid_family::emitted())
        }
        fn programs(&self) -> Vec<(String, usize)> {
            self.made.iter().map(|(name, n, _)| (name.clone(), *n)).collect()
        }
    }

    impl Prepare for Pages {
        type P = usize;
        fn make(&mut self, what: &str, _: &mut Emitter<'_>) -> super::super::Result<usize> {
            Ok(self.emit(what).ok_or("no command pages")?)
        }
        fn spare(&mut self, what: &str, _: &mut Emitter<'_>) -> super::super::Result<Option<usize>> {
            Ok(if self.free <= self.keep { None } else { self.emit(what) })
        }
        fn release(&mut self, v: Vec<usize>) -> super::super::Result<()> {
            for n in v {
                let at = self.made.iter().position(|m| m.1 == n).ok_or("a program released twice")?;
                self.free += self.made.remove(at).2;
            }
            Ok(())
        }
    }

    /// Two programs a load needs, a spare set of three and the spare ones named, as
    /// [`super::super::build_programs`] asks for them.
    fn build<M: Prepare>(m: &mut M, spare: &[&str]) -> super::super::Result<()> {
        for what in ["a", "b"] {
            m.make(what, &mut |_, _| Ok(()))?;
        }
        super::super::set(m, true, 3, |i| ["t0", "t-wide+++++++", "t2"][i].to_string(), |_, _, _| Ok(()))?;
        for what in spare {
            m.spare(what, &mut |_, _| Ok(()))?;
        }
        Ok(())
    }

    /// A load that fills its command pages makes other spare programs when the programs of a candidate
    /// take other pages. A build that follows the control's makes the control's, each under its number.
    #[test]
    fn a_build_that_follows_the_controls_makes_the_controls_spare_programs() {
        const SPARE: [&str; 8] = ["s1", "s2", "s3", "s4", "s5", "wide++++", "s6", "s7"];
        let run = |unit: usize, spares: &mut Vec<(String, Spare)>, follow: bool, names: &[&str]| {
            rapid_family::candidate(1024, 0, Default::default(), || {
                let mut m = Pinned { on: Pages::new(unit), spares, follow: follow.then_some(0) };
                let done = build(&mut m, names).map_err(|e| e.to_string());
                (done, m.on.programs(), m.on.free, m.follow)
            })
            .0
        };
        let mut spares = Vec::new();
        let (done, control, free, _) = run(10, &mut spares, false, &SPARE);
        assert!(done.is_ok() && free == 20);
        // The set was released again when its second program found no room, and its third was not asked for.
        // Of the others the wide one was emitted and found no room, and the last was not tried.
        let how: Vec<Spare> = spares.iter().map(|s| s.1).collect();
        let (made, short) = (Spare::Made, Spare::Short);
        assert_eq!(how, [made, short, made, made, made, made, made, short, made, Spare::Kept]);
        let names: Vec<&str> = control.iter().map(|p| p.0.as_str()).collect();
        assert_eq!(names, ["a", "b", "s1", "s2", "s3", "s4", "s5", "s6"]);
        // (numbers 3 and 4 went to the set, 10 to the wide one)
        assert_eq!((control[2].1, control[7].1), (5, 11));
        // by itself a build of shorter programs has room for one more spare program
        let own = run(9, &mut Vec::new(), false, &SPARE).1;
        assert_eq!(own.len(), control.len() + 1);
        // following the control's it makes the same programs under the same numbers, with pages left
        for unit in [9, 10, 12] {
            let (done, made, free, came) = run(unit, &mut spares, true, &SPARE);
            assert!(done.is_ok() && made == control && came == Some(spares.len()), "{unit}: {done:?} {made:?}");
            assert_eq!(free, 100 - 8 * unit);
        }
        // programs too long for the pages of the load: refused, with nothing run under other programs
        let (done, ..) = run(14, &mut spares, true, &SPARE);
        assert!(done.unwrap_err().contains("spare program of the control's build: no command pages"));
        // another list of spare programs than the control's is no build of this load
        let (done, ..) = run(10, &mut spares, true, &["s1", "s3"]);
        assert!(done.unwrap_err().contains("s3 is not spare program 3 of the control's build"));
        assert_eq!(spares.len(), 2 + SPARE.len());
    }

    #[test]
    fn a_replayed_token_indexes_the_embedding_table() {
        assert_eq!(token(0, 262_144), Ok(0));
        assert_eq!(token(262_143, 262_144), Ok(262_143));
        for id in [-1, 262_144, i32::MAX, i32::MIN] {
            assert!(token(id, 262_144).unwrap_err().contains("262144"));
        }
    }
}
