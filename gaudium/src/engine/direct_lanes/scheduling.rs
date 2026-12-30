//! Scheduling: the card side of the slice driver, and the loop that gives the card to one prompt tile or one step of the decoding lanes at a time.

use super::*;

/// The card side of the slice driver: the engine and the lane states.
pub(super) struct LaneCard<'a, E> {
    pub(super) engine: &'a mut E,
    pub(super) table: &'a mut LaneTable,
    pub(super) reuse: &'a mut Option<LaneReuse>,
    pub(super) pace: &'a mut TilePace,
    pub(super) tainted: &'a [bool],
    /// The requests that end because their lane cannot serve them.
    pub(super) refused: &'a mut Vec<(usize, String)>,
    /// `Mode::Auto` prompt-boundary verdicts resolved during prefill tiles in this step.
    pub(super) verdicts: &'a mut Vec<(usize, crate::engine::direct_steer::AutoVerdict)>,
    /// Deferred Case-B `reuse.end` row counts per lane (0 = none).
    pub(super) deferred_end: &'a mut [usize],
    /// The error that ended the last tile: the driver passes only its text on ([`kind_of`]).
    pub(super) failed: &'a mut Option<Failed>,
}

/// A prompt as the tables of kept rows compare it.
pub(super) fn ids(prompt: &[u32]) -> Vec<i32> {
    prompt.iter().map(|&t| t as i32).collect()
}

/// Lane `lane` begins the request `st`: `kept` rows of its prompt lie in the lane, and `reused` anywhere.
pub(super) fn begins(lane: usize, st: &ServerLane, kept: usize, reused: usize) -> LaneEvent<'_> {
    LaneEvent::Begins { lane, tap: st.params.insight.as_ref(), kept, prompt: st.prompt.len(), reused }
}

/// The prompt that lane `lane` holds goes to a shelf when its next request drops it; `report` tells it.
#[allow(clippy::too_many_arguments)]
pub(super) fn shelve(engine: &mut impl LaneEngine, reuse: &mut LaneReuse, lane: usize, prompt: &[i32], marks: &[ImageId], wanted: bool, report: &mut Option<ParkReport>) -> Result<()> {
    let shelves = reuse.shelves();
    if shelves.count == 0 {
        return Ok(());
    }
    let report = report.get_or_insert_with(ParkReport::default);
    if let Some(park) = reuse.park(lane, prompt, marks, wanted) {
        let began = Instant::now();
        engine.tell(LaneEvent::Stages { lane: None });
        engine.park(lane, park.shelf, park.rows, park.state)?;
        (report.parked, report.park_bytes, report.park_ms) = (true, park.rows as u64 * shelves.row_bytes, began.elapsed().as_secs_f64() * 1e3);
    }
    Ok(())
}

impl<E: LaneEngine> LaneCard<'_, E> {
    /// The kept position whose state lane `lane`'s prompt has when it is read up to `row`, or `row`.
    pub(super) fn position(&self, lane: usize, row: usize) -> usize {
        self.reuse.as_ref().map_or(row, |r| position_at(row, self.engine.uncut(lane), r.tile()))
    }

    /// [`LaneReuse::before`] with the engine's copies.
    pub(super) fn before(&mut self, lane: usize, rows: usize, slot: Option<usize>) -> Result<()> {
        match self.reuse.as_mut().filter(|r| r.has_behind()) {
            Some(reuse) => self.engine.copies(&mut |copier| reuse.before(lane, rows, slot, copier)),
            None => Ok(()),
        }
    }

    /// Lane `lane`'s prompt begins: at the rows a lane keeps of it.
    /// Whether its rows came back from host memory for it.
    pub(super) fn begin(&mut self, lane: usize, pre: &mut Prefilling) -> Result<bool> {
        pre.begun = true;
        let Some(reuse) = self.reuse else {
            self.engine.tell(begins(lane, &pre.lane, 0, 0));
            return Ok(false);
        };
        if self.tainted.get(lane).copied().unwrap_or(false) {
            reuse.forget(lane);
            self.engine.tell(begins(lane, &pre.lane, 0, 0));
            return Ok(false);
        }
        // (of the rows the tiles read, the last is always read again)
        let (prompt, marks) = (ids(&pre.lane.prompt[..pre.rows]), self.engine.marks(lane));
        // Under a Phase-1 Mode::Auto probe, `verdict_row` MUST execute fresh in a prompt tile
        // (never skipped by prefix reuse) so we can read its unsteered residual row.
        // Gate `wanted` BEFORE `bring`/`begin` so a cached prefix past `vrow` (e.g. `back > 0`)
        // never triggers a wasted host restore or stale reuse stats.
        let kind = pre.lane.params.reuse().only_if(
            self.engine
                .auto_probe_row(lane)
                .is_none_or(|vrow| reuse.expected(lane, &prompt, &marks, true) <= vrow),
        );
        // TODO(rusty-bends-overhaul): a prompt that is read ahead moves no lane's prompt to a shelf, and
        // goes on from nothing but what a lane or a shelf holds.
        let wanted = kind.keeps();
        if kind != Reuse::Ahead {
            shelve(self.engine, reuse, lane, &prompt, &marks, wanted, &mut pre.lane.park)?;
        }
        if reuse.has_host() {
            self.engine.copies(&mut |copier| reuse.bring(lane, &prompt, &marks, wanted, copier))?;
        }
        let brought = reuse.has_brought(lane);
        let start = reuse.begin(lane, &prompt, &marks, kind)?;
        if self.engine.auto_probe_row(lane).is_some_and(|vrow| start.rows > vrow) {
            reuse.forget(lane);
            self.engine.tell(begins(lane, &pre.lane, 0, 0));
            pre.lane.reused = [0, 0];
            return Ok(brought);
        }
        // TODO(rusty-bends-overhaul): the first tile starts at the row the kept state is behind.
        let rows = stop_row(start.rows, self.engine.uncut(lane));
        // TODO(rusty-bends-overhaul): rows count as kept only where they lay in this lane before.
        let kept = if start.from == lane && !brought { rows } else { 0 };
        self.engine.tell(begins(lane, &pre.lane, kept, rows));
        pre.lane.reused = [rows, start.common];
        if start.rows > 0 {
            if reuse.has_behind() && start.from != lane {
                self.engine.copies(&mut |copier| reuse.before(lane, start.rows, start.copy, copier))?;
            }
            let began = Instant::now();
            self.engine.tell(LaneEvent::Stages { lane: Some(lane) });
            self.engine.resume(lane, start.from, rows, start.slot)?;
            self.engine.tell(LaneEvent::Staged { lane, rows });
            if let Some(r) = pre.lane.park.as_mut().filter(|_| reuse.is_shelf(start.from)) {
                (r.restored, r.restore_bytes, r.restore_ms, r.restore_rows) = (true, start.rows as u64 * reuse.shelves().row_bytes, began.elapsed().as_secs_f64() * 1e3, start.rows as u64);
            }
            if let Some(slot) = start.copy {
                self.engine.keep(slot)?;
            }
            pre.done = rows;
        }
        Ok(brought)
    }
}

impl<E: LaneEngine> SlicedLanes for LaneCard<'_, E> {
    type Pre = Prefilling;
    type Ready = ();
    type Run = ServerLane;

    fn lane_table(&self) -> &LaneTable {
        self.table
    }

    fn lane_table_mut(&mut self) -> &mut LaneTable {
        self.table
    }

    fn tiles_left(pre: &Prefilling) -> u64 {
        tiles_left(pre.rows, pre.done.max(pre.expected), pre.tile)
    }

    fn prefill_slice(&mut self, lane: usize, pre: &mut Prefilling) -> std::result::Result<Slice<()>, String> {
        if !pre.begun {
            let brought = self.begin(lane, pre).map_err(|e| self.told(format_args!("lane {lane} prompt start"), e))?;
            // (that copy was a slice of its own for the lanes that write)
            if brought && !self.table.batch().is_empty() {
                return Ok(Slice::More);
            }
        }
        match self.engine.prepare_rows(lane, pre.done) {
            Ok(false) => {}
            Ok(true) => return Ok(Slice::More),
            Err(e) => {
                pre.refused = e.is::<Refused>();
                return Err(e.to_string());
            }
        }
        let base = pre.done;
        self.engine.tell(LaneEvent::Runs);
        self.engine.tell(LaneEvent::Stages { lane: Some(lane) });
        // (a prompt that is read ahead gives way behind every tile)
        let stride = self.pace.stride(base, pre.lane.params.read_ahead || !self.table.batch().is_empty());
        let reach = base + TILES_AT_ONCE * pre.tile;
        self.before(lane, reach, None).map_err(|e| self.told(format_args!("lane {lane} old prompt"), e))?;
        let from = self.position(lane, base);
        let keep = self.reuse.as_ref().and_then(|r| r.next(lane, from)).map(|at| stop_row(at, self.engine.uncut(lane)));
        let began = Instant::now();
        pre.done = self
            .engine
            .prompt_tile(lane, &pre.lane.prompt[..pre.rows], base, stride, keep)
            .map_err(|e| self.told(format_args!("lane {lane} prompt tile at {base}"), reading(pre.rows.min(reach), e)))?;
        if pre.done <= base || pre.done > pre.rows.min(reach) {
            return Err(format!("lane {lane} read a tile from row {base} to {} of {}", pre.done, pre.rows));
        }
        if let Some(vrow) = self.engine.auto_probe_row(lane) {
            if base <= vrow && vrow < pre.done {
                if let Some(verdict) = self
                    .engine
                    .resolve_auto_verdict(lane, Some((base, pre.done)))
                    .map_err(|e| self.told(format_args!("lane {lane} auto steering verdict"), e))?
                {
                    let restart = verdict.armed && verdict.dose != 0.0;
                    self.verdicts.push((lane, verdict));
                    if restart {
                        // Armed: drop the unsteered probe, notify radar/mind-reader/observatory so
                        // they discard unsteered probe rows, and restart this lane from row 0 at the
                        // armed dose + fixed_dose_mark (sibling lanes decode uninterrupted).
                        self.engine.prompt_dropped(lane);
                        if let Some(r) = self.reuse.as_mut() {
                            r.forget(lane);
                        }
                        self.engine.tell(LaneEvent::Ends { lane });
                        self.engine.tell(LaneEvent::Lost { lane });
                        pre.begun = false;
                        pre.done = 0;
                        pre.expected = 0;
                        pre.lane.reused = [0, 0];
                        return Ok(Slice::More);
                    }
                }
            }
        }
        self.engine.tell(LaneEvent::Staged { lane, rows: pre.done });
        let took = self.engine.tile_time(began.elapsed());
        self.pace.read(base, pre.done, pre.tile, took);
        if let Some(r) = self.reuse.as_mut() {
            r.took(lane, pre.done - base, took);
        }
        let (to, whole) = (self.position(lane, pre.done), self.engine.state_is_whole(lane));
        if let Some(slot) = self.reuse.as_mut().and_then(|r| r.read(lane, from, to, whole)) {
            self.before(lane, 0, Some(slot)).map_err(|e| self.told(format_args!("lane {lane} old position"), e))?;
            self.engine.keep(slot).map_err(|e| self.told(format_args!("lane {lane} kept position"), e))?;
        }
        if pre.done < pre.lane.prompt.len() {
            self.engine.lane_advanced(lane, pre.done, pre.lane.started.elapsed());
        }
        if pre.done < pre.rows {
            return Ok(Slice::More);
        }
        self.engine.prompt_done(lane, pre.rows).map_err(|e| self.told(format_args!("lane {lane} prompt copy"), e))?;
        self.engine.tell(LaneEvent::Read { lane, rows: pre.rows });
        // Defer `r.end` if a Case-B Mode::Auto probe is still pending for `step_parked`, so a
        // probe pass that arms on the next step is never offered to other lanes or `save_behind`.
        if self.engine.auto_probe_row(lane).is_none() {
            self.deferred_end[lane] = 0;
            if let Some(r) = self.reuse {
                r.end(lane, pre.rows, false, false);
            }
        } else {
            self.deferred_end[lane] = pre.rows;
        }
        Ok(Slice::Ready(()))
    }

    fn finish_prefill(&mut self, _lane: usize, pre: Prefilling, (): ()) -> std::result::Result<Option<ServerLane>, String> {
        let mut run = pre.lane;
        // (a prompt read to its end waits at its last row for its first token)
        run.pos = pre.rows.min(run.prompt.len() - 1);
        Ok(Some(run))
    }

    // TODO(rusty-bends-overhaul): only a request that was refused before a tile of it failed ends
    // alone, and its lane is free and holds nothing of it.
    fn fail_prefill(&mut self, lane: usize, pre: Prefilling, err: String) -> std::result::Result<Option<ServerLane>, String> {
        if !pre.refused {
            // (a failed prompt program leaves the card in no known state: the session ends)
            return Err(err);
        }
        self.engine.prompt_dropped(lane);
        self.deferred_end[lane] = 0;
        if let Some(r) = self.reuse {
            r.forget(lane);
        }
        self.engine.lane_ended(lane);
        self.engine.lane_fault().map_err(|e| e.to_string())?;
        self.refused.push((lane, err));
        Ok(None)
    }

    fn waits(&mut self, lane: usize) -> bool {
        self.engine.waits(lane, Duration::ZERO)
    }

    fn drain_prefill(&mut self) -> std::result::Result<(), String> {
        // (every tile runs to completion inside its slice)
        Ok(())
    }

    fn run_done(_run: &ServerLane) -> bool {
        false
    }
}

/// How long a step without other work waits at most for a file or an encoder on the host: a cancel comes
/// in between two.
pub(super) const BESIDE_WAIT: Duration = Duration::from_millis(10);

/// The lane loop of one batched engine, shared by the servers and the batch commands: requests
/// enter free lanes; an engine without tiles feeds each prompt one row per step, one with tiles
/// reads it in them between the decoding lanes' steps.
pub(in crate::engine) struct LaneLoop {
    pub(super) slots: Vec<Option<ServerLane>>,
    pub(super) tiles: Option<Tiles>,
    /// Prompts on disk (`--prompt-store`).
    pub(super) files: Option<Files>,
    /// Requests that have a lane and do not read yet: their prompt may come from a file, or rows go to
    /// or come from host memory while others write.
    pub(super) waiting: Vec<(usize, ServerLane, Option<Fetch>)>,
    /// Bytes of one slice of such a copy.
    pub(super) slice: u64,
    /// The part of the lanes' time that a save behind a request takes.
    pub(super) share: Share,
    /// Per-lane taint set when live steering changes a lane's dose mid-request: prevents mixed-dose
    /// rows from entering or staying in that lane's table, shelves, host RAM, or disk.
    pub(super) tainted: Vec<bool>,
    /// A request since the load ended before its reply was whole: nobody may have seen the scores of its
    /// last step.
    pub(super) doubt: bool,
    /// `Mode::Auto` prompt-boundary verdicts accumulated across settles/steps until returned.
    pub(super) verdicts: Vec<(usize, crate::engine::direct_steer::AutoVerdict)>,
    pub(super) eos_ids: Vec<u32>,
    /// Batched steps run and prompt tiles read.
    pub(in crate::engine) steps: u64,
    pub(in crate::engine) tiles_read: u64,
}

impl LaneLoop {
    pub(in crate::engine) fn new(engine: &impl LaneEngine) -> Self {
        let b = engine.lanes();
        Self {
            slots: (0..b).map(|_| None).collect(),
            tiles: engine.tile_rows().map(|_| Tiles::new(b, engine.kept().and_then(|k| LaneReuse::new(b, k)).map(|r| r.with_shelves(engine.shelves())))),
            eos_ids: engine.eos_ids().to_vec(),
            files: None,
            waiting: Vec::new(),
            slice: HOST_SLICE,
            share: Share::default(),
            tainted: vec![false; b],
            doubt: false,
            verdicts: Vec::new(),
            steps: 0,
            tiles_read: 0,
        }
    }
    /// Puts prompts on disk behind that host memory.
    pub(in crate::engine) fn with_files(mut self, files: Option<Files>) -> Self {
        let reuse = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()).filter(|r| r.has_host());
        if let (Some(files), Some(reuse)) = (files, reuse) {
            reuse.measure(files.speed());
            self.files = Some(files);
        }
        self
    }

    /// Puts host memory behind the rows the lanes keep: a side for each lane (`None`: there is none).
    pub(in crate::engine) fn with_host(mut self, hosts: Option<Vec<HostSide>>) -> Self {
        if let (Some(t), Some(hosts)) = (&mut self.tiles, hosts) {
            // (this loop asks before every write: a prompt a request drops is saved behind it)
            let hosts = hosts.into_iter().map(HostSide::saving_behind).collect();
            t.reuse = t.reuse.take().map(|r| r.with_hosts(hosts));
        }
        self
    }

    /// While no request waits and no lane has work: saves what host memory lacks of the prompts the
    /// lanes hold, until `stop` says that a request has come.
    pub(in crate::engine) fn idle(&mut self, engine: &mut impl LaneEngine, stop: &mut dyn FnMut() -> bool) -> Result<()> {
        let busy = !self.waiting.is_empty() || self.slots.iter().any(Option::is_some) || self.tiles.as_ref().is_some_and(|t| t.pre.iter().any(Option::is_some));
        if let Some(files) = self.files.as_ref().filter(|_| !busy) {
            files.idle();
        }
        match self.tiles.as_mut().and_then(|t| t.reuse.as_mut()) {
            Some(reuse) if !busy && reuse.has_unsaved() => engine.copies(&mut |copier| reuse.save(copier, stop)),
            _ => Ok(()),
        }
    }

    /// What the lanes kept and requests went on from (`None`: they keep nothing).
    pub(in crate::engine) fn prefix_stats(&self) -> Option<PrefixStats> {
        Some(self.with_file_stats(self.tiles.as_ref()?.reuse.as_ref()?.stats()))
    }

    /// The same with what lane `lane`'s own last request went on from.
    pub(in crate::engine) fn prefix_stats_of(&self, lane: usize) -> Option<PrefixStats> {
        Some(self.with_file_stats(self.tiles.as_ref()?.reuse.as_ref()?.stats_of(lane)))
    }

    pub(super) fn with_file_stats(&self, stats: PrefixStats) -> PrefixStats {
        PrefixStats { files: self.files.as_ref().and_then(Files::stats), ..stats }
    }
    /// Lanes that hold a request.
    #[cfg(test)]
    pub(super) fn busy(&self) -> usize {
        let pre = self.tiles.as_ref().map_or(0, |t| t.pre.iter().flatten().count());
        self.slots.iter().flatten().count() + pre + self.waiting.len()
    }

    /// Looks on disk for a prompt that lane `lane`'s request starts like and that saves more of it than
    /// the lanes and host memory hold (`None`: nothing is to be waited for).
    pub(super) fn fetch(&self, engine: &impl LaneEngine, lane: usize, st: &ServerLane) -> Option<Fetch> {
        let (files, reuse) = (self.files.as_ref()?, self.tiles.as_ref()?.reuse.as_ref()?);
        let rows = engine.tiled_rows(st.prompt.len());
        if rows == 0 || !st.params.reuse().keeps() {
            return None;
        }
        let (prompt, marks) = (ids(&st.prompt[..rows]), engine.marks(lane));
        if engine.auto_probe_row(lane).is_some_and(|vrow| reuse.expected(lane, &prompt, &marks, true) > vrow) {
            return None;
        }
        let above = reuse.expected(lane, &prompt, &marks, true) as u64;
        files.fetch(prompt, marks, above)
    }

    /// Whether rows go to host memory or come from it before the first tile of lane `lane`'s request
    /// `st`, more than belongs into one step's time; with `run`, one slice of them is copied. What the
    /// lane holds goes first: its rows are written over.
    pub(super) fn moves_first(&mut self, engine: &mut impl LaneEngine, lane: usize, st: &mut ServerLane, run: bool) -> Result<bool> {
        if self.tainted.get(lane).copied().unwrap_or(false) {
            return Ok(false);
        }
        let Some(reuse) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()).filter(|r| r.has_host()) else { return Ok(false) };
        let rows = engine.tiled_rows(st.prompt.len());
        if rows == 0 {
            return Ok(false);
        }
        let (prompt, marks, bytes) = (ids(&st.prompt[..rows]), engine.marks(lane), self.slice);
        let wanted = st.params.reuse().keeps()
            && engine
                .auto_probe_row(lane)
                .is_none_or(|vrow| reuse.expected(lane, &prompt, &marks, true) <= vrow);
        let saves = reuse.saves_first(lane, &prompt, &marks, wanted);
        if !saves && !reuse.restores_first(lane, &prompt, &marks, wanted, bytes) {
            return Ok(false);
        }
        if run {
            if !saves {
                // TODO(rusty-bends-overhaul): a lane's old prompt is on its shelf before the first byte of
                // another one is written over it.
                shelve(engine, reuse, lane, &prompt, &marks, wanted, &mut st.park)?;
            }
            engine.copies(&mut |copier| if saves { reuse.save_slice(lane, copier, bytes) } else { reuse.restore_slice(lane, &prompt, &marks, wanted, copier, bytes) })?;
            if !saves {
                engine.tell(LaneEvent::Lost { lane });
            }
        }
        Ok(true)
    }

    /// Lane `lane`, which has none, gets its request.
    pub(super) fn enter(&mut self, engine: &mut impl LaneEngine, lane: usize, st: ServerLane) -> Result<()> {
        let lanes_err = |e: crate::core::lanes::LaneError| format!("lanes: {e}");
        let Some(t) = &mut self.tiles else {
            engine.tell(begins(lane, &st, 0, 0));
            self.slots[lane] = Some(st);
            return Ok(());
        };
        t.drv.settle(&mut LaneCard { engine, table: &mut t.table, reuse: &mut t.reuse, pace: &mut t.pace, tainted: &self.tainted, refused: &mut Vec::new(), verdicts: &mut self.verdicts, deferred_end: &mut t.deferred_end, failed: &mut None }, None, &t.pre)?;
        t.table.admit(lane, false).map_err(lanes_err)?;
        let rows = engine.tiled_rows(st.prompt.len());
        let tile = engine.tile_rows().ok_or("an engine without tiles was given one")?;
        if rows == 0 {
            // The steps write this prompt over the rows the lane keeps.
            if let Some(r) = &mut t.reuse {
                r.forget(lane);
            }
            t.table.prefilled(lane).map_err(lanes_err)?;
            engine.tell(begins(lane, &st, 0, 0));
            self.slots[lane] = Some(st);
        } else {
            let expected = t.reuse.as_ref().map_or(0, |r| {
                let p = ids(&st.prompt[..rows]);
                let m = engine.marks(lane);
                let exp = r.expected(lane, &p, &m, st.params.cache_prompt);
                if engine.auto_probe_row(lane).is_some_and(|vrow| exp > vrow) { 0 } else { exp }
            });
            t.pre[lane] = Some(Prefilling { lane: st, rows, done: 0, tile, begun: false, refused: false, expected });
            t.drv.admitted(lane);
        }
        Ok(())
    }

    // TODO(rusty-bends-overhaul): a lane holds at most one request: waiting for a file (in `waiting`),
    // decoding (in `slots`) or having its prompt read (in `tiles.pre`), and the lane table agrees with
    // which.
    pub(in crate::engine) fn step<E: LaneEngine>(
        &mut self,
        engine: &mut E,
        admits: Vec<BatchLaneAdmit>,
        cancels: &[usize],
        mut host: HostRows<'_>,
    ) -> Result<BatchLaneStepResult> {
        let b = self.slots.len();
        let (mut dones, mut refused, mut failed) = (Vec::new(), Vec::new(), None);
        let lanes_err = |e: crate::core::lanes::LaneError| format!("lanes: {e}");

        for &lane in cancels {
            if let Some(i) = self.waiting.iter().position(|w| w.0 == lane) {
                let (_, st, _) = self.waiting.swap_remove(i);
                self.tainted[lane] = false;
                engine.lane_ended(lane);
                engine.lane_fault()?;
                let method = engine.method_of(&st.params);
                dones.push((lane, st.finish(method, false, true)));
            } else if let Some(st) = self.slots.get_mut(lane).and_then(|s| s.take()) {
                self.doubt = true;
                self.tainted[lane] = false;
                engine.lane_ended(lane);
                engine.lane_fault()?;
                if let Some(t) = &mut self.tiles {
                    let deferred = std::mem::take(&mut t.deferred_end[lane]) > 0;
                    if let Some(r) = &mut t.reuse {
                        if deferred {
                            r.forget(lane);
                        } else if st.generated.is_empty() {
                            r.unscored(lane);
                        }
                    }
                    t.table.finish(lane).map_err(lanes_err)?;
                    t.table.release(lane).map_err(lanes_err)?;
                }
                let method = engine.method_of(&st.params);
                dones.push((lane, st.finish(method, false, true)));
            } else if let Some(t) = &mut self.tiles {
                if let Some(mut p) = t.pre.get_mut(lane).and_then(Option::take) {
                    // (every tile ran to completion: nothing of it is in flight)
                    let tainted = self.tainted[lane] || engine.auto_probe_row(lane).is_some();
                    let mut card = LaneCard { engine, table: &mut t.table, reuse: &mut t.reuse, pace: &mut t.pace, tainted: &self.tainted, refused: &mut refused, verdicts: &mut self.verdicts, deferred_end: &mut t.deferred_end, failed: &mut failed };
                    t.drv.settle(&mut card, None, &t.pre)?;
                    if p.begun {
                        self.doubt = true;
                        if !tainted && card.reuse.as_ref().is_none_or(|r| r.has_run(lane)) {
                            // It is read up to the next row its state can be kept at, unless it
                            // waits for work beside the card.
                            let at = card.position(lane, p.done);
                            let stop = card.reuse.as_ref().map_or(at, |r| r.stop(lane, at));
                            while card.position(lane, p.done) < stop && stop < p.rows && !card.waits(lane) {
                                match card.prefill_slice(lane, &mut p) {
                                    Err(_) if p.refused => break,
                                    read => read.map_err(|e| kind_of(e, card.failed.take()))?,
                                };
                                // TODO(rusty-bends-overhaul): between two tiles of one call nothing the
                                // first left is still to be read, so an image can be encoded there.
                                card.engine.lanes_stepped();
                                self.tiles_read += 1;
                            }
                            let state = engine.prompt_stopped(lane)? && engine.state_is_whole(lane);
                            if let Some(slot) = t.reuse.as_mut().and_then(|r| r.end(lane, p.done, true, state)) {
                                if let Some(reuse) = t.reuse.as_mut().filter(|r| r.has_behind()) {
                                    engine.copies(&mut |copier| reuse.before(lane, 0, Some(slot), copier))?;
                                }
                                engine.keep(slot)?;
                            }
                        } else {
                            engine.prompt_dropped(lane);
                        }
                    }
                    self.tainted[lane] = false;
                    engine.lane_ended(lane);
                    engine.lane_fault()?;
                    t.table.fail(lane).map_err(lanes_err)?;
                    t.table.release(lane).map_err(lanes_err)?;
                    let method = engine.method_of(&p.lane.params);
                    dones.push((lane, p.lane.finish(method, false, true)));
                }
            }
        }
        // (a cancelled prompt may have been read on)
        self.drop_spoiled(engine)?;
        for admit in admits {
            if admit.lane >= b || self.slots[admit.lane].is_some()
                || self.tiles.as_ref().is_some_and(|t| t.pre[admit.lane].is_some())
                || self.waiting.iter().any(|w| w.0 == admit.lane)
            {
                return Err(format!("batched admission to busy or missing lane {}", admit.lane).into());
            }
            self.tainted[admit.lane] = false;
            engine.lane_admitted(admit.lane, admit.prompt.len());
            if let Some(r) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()) {
                r.admitted(admit.lane);
            }
            // (the parent refuses these before it takes a lane, too; a batch command has none)
            let wrong = outside(&admit.prompt, engine.vocab()[1]).or_else(|| super::super::qwen4::direct::validate_sampler(&admit.params).err());
            let prompt: Vec<u32> = admit.prompt.into_iter().map(|t| t as u32).collect();
            let mut st = ServerLane::new(prompt, admit.params, ());
            // (the parent refuses a pinned draft width before it takes a lane; a batch command has none)
            let taken = match super::super::option_support::lane_pin(&st.params) {
                Some(why) => Err(Refused(why.into()).into()),
                None if wrong.is_some() => Err(Refused(wrong.unwrap_or_default()).into()),
                None => engine.lane_starts(admit.lane, &mut st),
            };
            if let Err(e) = taken {
                let Refused(why) = *e.downcast::<Refused>()?;
                engine.lane_ended(admit.lane);
                engine.lane_fault()?;
                refused.push((admit.lane, why));
                continue;
            }
            if st.params.reuse() == Reuse::Asked {
                if let Some(r) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()) {
                    r.drop_ahead(&ids(&st.prompt));
                }
            }
            let fetch = self.fetch(engine, admit.lane, &st);
            self.waiting.push((admit.lane, st, fetch));
        }
        // A request waits for its file, and while other lanes write for the lane's old prompt to go to
        // host memory and for its own to come from there: a slice of it between two of their steps.
        // TODO(rusty-bends-overhaul): a call copies one slice at most while a lane writes, and a request
        // waits only while its file comes in or a slice of its lane is left.
        let mut slice = self.slots.iter().any(Option::is_some);
        for (lane, mut st, fetch) in std::mem::take(&mut self.waiting) {
            let ready = fetch.as_ref().is_none_or(|f| f.done(Duration::ZERO));
            if ready && !(self.slots.iter().any(Option::is_some) && self.moves_first(engine, lane, &mut st, slice)?) {
                self.enter(engine, lane, st)?;
                continue;
            }
            slice &= !ready;
            self.waiting.push((lane, st, fetch.filter(|_| !ready)));
        }

        // An engine with tiles gives this call to one prompt tile or to one step of the decoding lanes.
        let mut parked = Vec::new();
        if let Some(t) = &mut self.tiles {
            let decoding = self.slots.iter().any(Option::is_some);
            let mut card = LaneCard { engine, table: &mut t.table, reuse: &mut t.reuse, pace: &mut t.pace, tainted: &self.tainted, refused: &mut refused, verdicts: &mut self.verdicts, deferred_end: &mut t.deferred_end, failed: &mut failed };
            match t.drv.turn(&mut card, &t.pre, decoding, false)? {
                Turn::Idle => {
                    // (no lane has work but what a file or an encoder on the host is to bring)
                    if let Some(fetch) = self.waiting.iter().find_map(|w| w.2.as_ref()) {
                        fetch.done(BESIDE_WAIT);
                    } else if let Some(lane) = t.pre.iter().position(Option::is_some) {
                        engine.waits(lane, BESIDE_WAIT);
                    }
                    engine.lanes_stepped();
                    let steer_verdicts = std::mem::take(&mut self.verdicts);
                    return Ok(BatchLaneStepResult { dones, refused, steer_verdicts, ..Default::default() });
                }
                Turn::Prefill(lane) => {
                    let was = t.pre[lane].as_ref().map_or(0, |p| p.done);
                    let landed = t.drv.prefill(&mut card, &mut self.slots, &mut t.pre, lane).map_err(|e| kind_of(e, failed.take()))?;
                    self.tiles_read += 1;
                    // TODO(rusty-bends-overhaul): kept rows <= rows in the context <= the prompt, and a
                    // turn that read no row tells none.
                    let now = match (&t.pre[lane], &self.slots[lane]) {
                        (Some(p), _) => Some((p.done, p.lane.reused[0])),
                        (None, Some(st)) if landed => Some((engine.tiled_rows(st.prompt.len()), st.reused[0])),
                        _ => None,
                    };
                    let read = now.filter(|n| n.0 > was).map(|(rows, kept)| (lane, [rows as u64, kept.min(rows) as u64]));
                    // A prompt whose tiles read it to its end has its logits: its first token.
                    let first = |st: &ServerLane| engine.tiled_rows(st.prompt.len()) == st.prompt.len();
                    let mut tokens = Vec::new();
                    if landed && self.slots[lane].as_ref().is_some_and(first) {
                        let st = self.slots[lane].as_ref().ok_or("a landed lane holds no request")?;
                        let mut picks = Picks::default();
                        picks.add(lane, st, engine.draw_at(st.pos), &host)?;
                        tokens = self.commit(engine, &[lane], picks, &mut host, &mut dones, &mut refused)?;
                    }
                    self.drop_spoiled(engine)?;
                    engine.lanes_stepped();
                    let steer_verdicts = std::mem::take(&mut self.verdicts);
                    return Ok(BatchLaneStepResult { tokens, dones, refused, steer_verdicts, read, ..Default::default() });
                }
                Turn::Decode => parked = t.parked(),
            }
        }
        self.before_step(engine, &parked)?;
        let t_step = Instant::now();
        let at: Vec<(usize, usize)> = self.slots.iter().enumerate().filter_map(|(i, s)| Some((i, s.as_ref()?.pos))).collect();
        // (a prompt whose last row the tiles left to a step has no token yet that drafts could follow)
        // TODO(rusty-bends-overhaul): a verify step has only lanes with a token of their reply.
        let begun = self.slots.iter().flatten().all(|st| !st.generated.is_empty());
        if begun && engine.apart(&at) {
            let mut done = self.verify_lanes(engine, &mut host, dones, &mut refused, &parked)?;
            self.drop_spoiled(engine)?;
            if !self.verdicts.is_empty() {
                done.steer_verdicts.extend(std::mem::take(&mut self.verdicts));
            }
            if let Some(t) = &mut self.tiles {
                t.drv.step_ended(t_step);
            }
            self.save_behind(engine, Duration::from_micros(micros_since(t_step)))?;
            engine.lanes_stepped();
            return Ok(BatchLaneStepResult { refused, ..done });
        }

        let mut tok_ids = vec![0u32; b];
        let mut cursors = vec![-1i32; b];
        let mut picks = Picks::default();
        let mut producing_lanes = Vec::new();

        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(st) = slot {
                cursors[i] = st.pos as i32;
                st.stepped();
                if st.pos < st.prompt.len() {
                    tok_ids[i] = st.prompt[st.pos];
                    if st.pos + 1 == st.prompt.len() {
                        producing_lanes.push(i);
                    }
                } else {
                    tok_ids[i] = *st.generated.last().unwrap() as u32;
                    producing_lanes.push(i);
                }
            }
        }

        if producing_lanes.is_empty() && cursors.iter().all(|&c| c < 0) {
            engine.lanes_stepped();
            let steer_verdicts = std::mem::take(&mut self.verdicts);
            return Ok(BatchLaneStepResult { dones, refused, steer_verdicts, ..Default::default() });
        }

        for i in producing_lanes {
            let st = self.slots[i].as_ref().unwrap();
            picks.add(i, st, engine.draw_at(st.pos), &host)?;
        }

        let need_logits = !picks.greedy.is_empty() || picks.needs_rows();
        let row = |(lane, st): (usize, &Option<ServerLane>)| st.as_ref().map(|st| Stepped { lane, pos: st.pos, rows: 1, reply: st.pos >= st.prompt.len() });
        let wrote: Vec<Stepped> = self.slots.iter().enumerate().filter_map(row).collect();
        part(Phase::Verify);
        engine.tell(LaneEvent::Runs);
        engine.step_parked(&tok_ids, &cursors, &parked, need_logits)?;
        part(Phase::Readout);
        self.steps += 1;
        // Phase-1 Mode::Auto probes whose verdict_row ran in this step (e.g. Muse Glimmer back==0
        // where tiled_rows == len - 1, or non-tiled batch engines): evaluate before emitting token 0.
        let mut restart_lanes = Vec::new();
        for i in 0..b {
            if let Some(st) = &self.slots[i] {
                if engine.auto_probe_row(i) == Some(st.pos) {
                    let restart = match engine.resolve_auto_verdict(i, None)? {
                        Some(verdict) => {
                            let restart = verdict.armed && verdict.dose != 0.0;
                            self.verdicts.push((i, verdict));
                            restart
                        }
                        None => false,
                    };
                    let deferred = self.tiles.as_mut().map_or(0, |t| std::mem::take(&mut t.deferred_end[i]));
                    if restart {
                        restart_lanes.push(i);
                        picks.drop_lane(i);
                    } else if let Some(r) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()) {
                        let rows = if deferred > 0 { deferred } else { engine.tiled_rows(st.prompt.len()) };
                        if rows > 0 && !self.tainted[i] {
                            r.end(i, rows, false, false);
                        }
                    }
                } else if engine.auto_probe_row(i).is_none() {
                    let deferred = self.tiles.as_mut().map_or(0, |t| std::mem::take(&mut t.deferred_end[i]));
                    if deferred > 0 && !self.tainted[i] {
                        if let Some(r) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()) {
                            r.end(i, deferred, false, false);
                        }
                    }
                }
            }
        }
        let wrote: Vec<Stepped> = wrote
            .into_iter()
            .filter(|s| !restart_lanes.contains(&s.lane))
            .collect();
        if !wrote.is_empty() {
            engine.tell(LaneEvent::Wrote(&wrote));
        }
        let stepped: Vec<usize> = (0..b)
            .filter(|&i| self.slots[i].is_some() && !restart_lanes.contains(&i))
            .collect();
        let tokens = if stepped.is_empty() {
            Vec::new()
        } else {
            self.commit(engine, &stepped, picks, &mut host, &mut dones, &mut refused)?
        };
        self.drop_spoiled(engine)?;
        for lane in restart_lanes {
            if let Some(mut st) = self.slots[lane].take() {
                engine.tell(LaneEvent::Ends { lane });
                engine.tell(LaneEvent::Lost { lane });
                st.pos = 0;
                st.reused = [0, 0];
                if let Some(t) = &mut self.tiles {
                    t.table.finish(lane).map_err(lanes_err)?;
                    t.table.release(lane).map_err(lanes_err)?;
                    if let Some(r) = &mut t.reuse {
                        r.forget(lane);
                    }
                    self.enter(engine, lane, st)?;
                } else {
                    engine.tell(begins(lane, &st, 0, 0));
                    self.slots[lane] = Some(st);
                }
            }
        }
        part(Phase::Other);
        if let Some(t) = &mut self.tiles {
            t.drv.step_ended(t_step);
        }
        self.save_behind(engine, Duration::from_micros(micros_since(t_step)))?;
        engine.lanes_stepped();
        let steer_verdicts = std::mem::take(&mut self.verdicts);
        Ok(BatchLaneStepResult { tokens, dones, refused, steer_verdicts, ..Default::default() })
    }

    /// Before a step: the rows it writes to each lane, behind its position or where it is `parked`, are
    /// in host memory if a prompt behind a request still needs them.
    pub(super) fn before_step(&mut self, engine: &mut impl LaneEngine, parked: &[u32]) -> Result<()> {
        let Some(reuse) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()).filter(|r| r.has_behind()) else { return Ok(()) };
        for (lane, slot) in self.slots.iter().enumerate() {
            let at = slot.as_ref().map_or_else(|| parked.get(lane).map_or(0, |&row| row as usize), |st| st.pos);
            engine.copies(&mut |copier| reuse.before(lane, at + STEP_ROWS, None, copier))?;
        }
        Ok(())
    }

    /// Behind a step that took `step`: a slice of what is left of such a prompt, when it is due.
    pub(super) fn save_behind(&mut self, engine: &mut impl LaneEngine, step: Duration) -> Result<()> {
        let Some(reuse) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()).filter(|r| r.has_behind()) else { return Ok(()) };
        if let Some(bytes) = self.share.due(step) {
            let began = Instant::now();
            engine.copies(&mut |copier| reuse.save_behind(copier, bytes))?;
            self.share.took(Duration::from_micros(micros_since(began)));
        }
        Ok(())
    }

    /// One verify step of every decoding lane, one lane after the other.
    // TODO(rusty-bends-overhaul): the tokens of a lane are those of its request at one row a step:
    // row i + 1 of a step is used only if the pick behind row i is what the step read there.
    pub(super) fn verify_lanes(
        &mut self,
        engine: &mut impl LaneEngine,
        host: &mut HostRows<'_>,
        mut dones: Vec<(usize, crate::engine::GenReport)>,
        refused: &mut Vec<(usize, String)>,
        parked: &[u32],
    ) -> Result<BatchLaneStepResult> {
        let max_ctx = engine.max_ctx();
        let (mut tokens, mut drafted) = (Vec::new(), Vec::new());
        let left = |st: &ServerLane| st.params.max_new.saturating_sub(st.generated.len() as u64).min((max_ctx - st.pos) as u64) as usize;
        let mut steps = std::collections::VecDeque::new();
        for lane in 0..self.slots.len() {
            if self.slots[lane].is_none() {
                continue;
            }
            if steps.is_empty() {
                let mut show = |lane: usize, drafts: &[i32]| host.show_drafts(lane, drafts);
                let previews = Previews::to(&mut show);
                let mut asks = Vec::new();
                for (lane, st) in self.slots.iter().enumerate().skip(lane).filter_map(|(lane, st)| Some((lane, st.as_ref()?))) {
                    let last = *st.generated.last().ok_or("a lane decodes before its first token")?;
                    asks.push(Ask { lane, last, pos: st.pos, left: left(st), params: &st.params, previews: &previews });
                }
                part(Phase::Draft);
                engine.round_done().map_err(|e| located("drafts", e))?;
                part(Phase::Verify);
                engine.tell(LaneEvent::Runs);
                steps.extend(engine.verify(&asks, parked).map_err(|e| located(format_args!("lane {lane} verify step at {}", asks[0].pos), e))?);
                if steps.is_empty() || steps.len() > asks.len() {
                    return Err("a verify step of other lanes".into());
                }
                asks.iter().zip(&mut steps).try_for_each(|(ask, step)| {
                    step.limit(ask.params.draft_tokens);
                    ask.preview(&step.input)
                })?;
            }
            // TODO(rusty-bends-overhaul): the steps come in the order of the lanes that asked, and a lane
            // only ends behind its own.
            let (Some(st), Some(step)) = (self.slots[lane].as_mut(), steps.pop_front()) else { return Err("a verify step without its lane".into()) };
            let last = *st.generated.last().ok_or("a lane decodes before its first token")?;
            if step.input.first() != Some(&last) || step.greedy.len() != step.input.len() {
                return Err(format!("lane {lane} verified other rows").into());
            }
            let (from, pos, mut finished, mut stopped) = (st.generated.len(), st.pos, None, None);
            part(Phase::Readout);
            while finished.is_none() && stopped.is_none() {
                let row = st.generated.len() - from;
                let (Some(&greedy), at) = (step.greedy.get(row), engine.draw_at(st.pos)) else { break };
                if engine.unread(lane, row) {
                    stopped = Some(Stopped::Refused(NOT_FINITE));
                    break;
                }
                let (vocab, card) = (engine.vocab(), std::cell::RefCell::new(&mut *engine));
                let token = match pick_alone(lane, st, at, greedy, vocab, host, || card.borrow_mut().verified_list(lane, row).map_err(|e| e.to_string()), || card.borrow_mut().verified_row(lane, row).map_err(|e| e.to_string()))? {
                    Ok(token) => token,
                    Err(why) => {
                        stopped = Some(why);
                        break;
                    }
                };
                st.generated.push(token);
                st.pos += 1;
                tokens.push((lane, token));
                let eos = st.params.stop_on_eos && (self.eos_ids.contains(&(token as u32)) || st.params.extra_eos_ids.contains(&token));
                if eos || left(st) == 0 {
                    finished = Some((eos, false));
                } else if step.input.get(row + 1) != Some(&token) {
                    break;
                }
            }
            let n = st.generated.len() - from;
            if n > 0 {
                engine.tell(LaneEvent::Wrote(&[Stepped { lane, pos, rows: n, reply: true }]));
            }
            st.stepped();
            st.drafts.step(step.input.len() - 1, n.saturating_sub(1));
            drafted.push((lane, step.input.len() as u64 - 1));
            engine.lane_drafted(step.input.len() - 1);
            engine.lane_advanced(lane, st.pos, st.started.elapsed());
            if let Some(why) = stopped {
                self.stop_lane(engine, lane, why, &mut dones, refused)?;
            } else if let Some((eos, cancelled)) = finished {
                let st = self.slots[lane].take().ok_or("an ended lane holds no request")?;
                let method = engine.method_of(&st.params);
                self.tainted[lane] = false;
                engine.lane_ended(lane);
                engine.lane_fault()?;
                dones.push((lane, st.finish(method, eos, cancelled)));
                if let Some(t) = &mut self.tiles {
                    t.table.finish(lane).and_then(|()| t.table.release(lane)).map_err(|e| format!("lanes: {e}"))?;
                }
            } else {
                part(Phase::Draft);
                engine.verify_done(lane, &st.generated[from..], left(st), &st.params).map_err(|e| located(format_args!("lane {lane} drafts"), e))?;
            }
        }
        part(Phase::Draft);
        engine.round_done().map_err(|e| located("drafts", e))?;
        part(Phase::Other);
        self.steps += 1;
        Ok(BatchLaneStepResult { tokens, dones, drafted, ..Default::default() })
    }

    /// Whether the request of a lane other than `lane` has rows on the card and no token yet: its prompt goes
    /// through the area where that of `lane` was read, and nobody has seen scores of it.
    // TODO(rusty-bends-overhaul): a request whose scores are not finite is named as the cause only when every
    // other one on the card has a token, and every earlier one ended with its reply whole.
    pub(super) fn unseen_beside(&self, lane: usize) -> bool {
        let reads = |l: usize| self.tiles.as_ref().and_then(|t| t.pre.get(l)?.as_ref()).is_some_and(|p| p.begun);
        (0..self.slots.len()).any(|l| l != lane && (reads(l) || self.slots[l].as_ref().is_some_and(|st| st.generated.is_empty())))
    }
    /// Each of `lanes` has read the row at its position: picks its next token where its prompt is
    /// at an end, and ends the requests that are finished with it.
    // TODO(rusty-bends-overhaul): a lane that ends leaves its slot, its live record and the lane
    // table together.
    pub(super) fn commit(
        &mut self,
        engine: &mut impl LaneEngine,
        lanes: &[usize],
        mut picks: Picks,
        host: &mut HostRows<'_>,
        dones: &mut Vec<(usize, crate::engine::GenReport)>,
        refused: &mut Vec<(usize, String)>,
    ) -> Result<Vec<(usize, i32)>> {
        let max_ctx = engine.max_ctx();
        let [stride, vocab] = engine.vocab();
        let mut picked = vec![0i32; self.slots.len()];
        let named = engine.names_largest();
        let lists = if picks.lists(named) { engine.row_lists()? } else { None };
        let from_lists = lists.map(|lists| picks.listed(&lists, vocab, named, host, &mut picked)).transpose()?.unwrap_or_default();
        // TODO(rusty-bends-overhaul): every token the host takes from a row is counted once, by how it came.
        let listed = from_lists.decided.into_iter().map(|lane| (lane, 0));
        for (lane, way) in listed.chain(picks.rows().map(|lane| (lane, 1))) {
            if let Some(st) = &mut self.slots[lane] {
                st.rows[way] += 1;
            }
        }
        for (lane, why) in from_lists.stopped {
            self.stop_lane(engine, lane, why, dones, refused)?;
        }
        if !picks.greedy.is_empty() {
            let argmax = engine.argmax_batch()?;
            for &i in &picks.greedy {
                picked[i] = argmax[i] as i32;
            }
        }
        let mut ended = Vec::new();
        // TODO(rusty-bends-overhaul): no lane takes the card's own pick from scores the engine found not finite.
        for lane in picks.greedy.iter().copied().filter(|&lane| engine.unread(lane, 0)).collect::<Vec<_>>() {
            self.stop_lane(engine, lane, Stopped::Refused(NOT_FINITE), dones, refused)?;
        }
        // TODO(rusty-bends-overhaul): and none takes the token the card names where no score is finite.
        let doubted: Vec<usize> = picks.greedy.iter().copied().filter(|&lane| picked[lane] == NO_PICK && self.slots[lane].is_some()).collect();
        if picks.needs_rows() || !doubted.is_empty() {
            let raw = engine.logit_rows()?;
            for lane in doubted {
                let row = raw.get(lane * stride * 2..).and_then(|r| r.get(..vocab * 2)).ok_or("a lane without its row of scores")?;
                if !crate::logit_row::finite_bytes(row) {
                    self.stop_lane(engine, lane, Stopped::Refused(NOT_FINITE), dones, refused)?;
                }
            }
            for (lane, why) in picks.resolve(&raw, stride, vocab, host, &mut picked)? {
                self.stop_lane(engine, lane, why, dones, refused)?;
            }
        }

        let now = Instant::now();
        let mut tokens = Vec::new();
        for &i in lanes {
            let slot = &mut self.slots[i];
            let mut finished: Option<(bool, bool)> = None;
            if let Some(st) = slot {
                let produced = st.pos + 1 >= st.prompt.len();
                st.pos += 1;
                engine.lane_advanced(i, st.pos, now.duration_since(st.started));
                if produced {
                    let gen_idx = st.generated.len();
                    let tok = if let Some(forced) = st.params.force_tokens.as_ref().and_then(|f| f.get(gen_idx)) {
                        *forced
                    } else {
                        picked[i]
                    };
                    if st.first_tok_at.is_none() {
                        st.first_tok_at = Some(now);
                        if let Some(r) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()) {
                            r.scored(i);
                        }
                        engine.tell(LaneEvent::First { lane: i });
                    }
                    st.generated.push(tok);
                    tokens.push((i, tok));
                    let is_eos = st.params.stop_on_eos
                        && (self.eos_ids.contains(&(tok as u32))
                            || st.params.extra_eos_ids.contains(&tok));
                    if is_eos {
                        finished = Some((true, false));
                    } else if st.generated.len() as u64 >= st.params.max_new || st.pos >= max_ctx {
                        finished = Some((false, false));
                    }
                }
            }
            if let Some((eos, cancelled)) = finished {
                let st = slot.take().unwrap();
                let method = engine.method_of(&st.params);
                self.tainted[i] = false;
                engine.lane_ended(i);
                engine.lane_fault()?;
                ended.push(i);
                dones.push((i, st.finish(method, eos, cancelled)));
            }
        }
        if let Some(t) = &mut self.tiles {
            for lane in ended {
                t.table.finish(lane).and_then(|()| t.table.release(lane)).map_err(|e| format!("lanes: {e}"))?;
            }
        }
        Ok(tokens)
    }
}
