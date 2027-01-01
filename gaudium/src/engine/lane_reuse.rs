//! Which rows of earlier prompts the lanes of a Direct engine still hold, and what a request goes
//! on from.
//!
//! A lane's caches keep the rows of its last prompt: a decode step only appends behind them, and an
//! idle lane's own output goes to a row its engine puts back or nobody reads. Each lane so has a
//! table of kept positions of its own ([`PrefixCache`], as one lane has), and a state beside the
//! rows, where the model has one, in a slot per position.
//!
//! A request reads its lane's table or, where another lane shares more of its prompt, that one's:
//! the rows go through the staging either way, so taking them from another lane costs nothing more.
//! Nothing is taken from a lane whose prompt is being read: part of its rows is not in its caches.
//!
//! A **shelf** (`--prefix-park-gb`) is a place with a lane's caches that never decodes. Before a request
//! writes over a prompt that no other place holds, the prompt goes to a shelf, on the card and through
//! the staging; a request goes on from a shelf as it does from another lane. Places are numbered
//! lanes first, then shelves.
//!
//! With host memory ([`HostSide`]) a prompt that no lane holds any more comes back into the
//! request's own lane first, when that saves more than any lane's rows do.
use crate::core::lanes::{best_offer, Offer};
use crate::decisions::{hc_save_ok, ln_fork_takes, pk_must_park, pk_park_pick, pk_save_first, pk_slot_better, LaneState};
use crate::engine::{
    direct_host::HostSide,
    direct_prefix::{block_captures, next_capture},
    restore_or_read::ReadSpeed,
    qwen3::host_tier::{idle_long_enough, Copier, Goal},
    qwen3::park_tier::images_upto,
    qwen3::prefix_cache::{shared_rows, ImageId, Plan, PrefixCache, PrefixStats, Reuse},
};
use std::{sync::Arc, time::Duration};

/// What the lanes of a load keep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kept {
    /// Rows between two positions a prompt can go on from.
    pub tile: u64,
    /// Of those, how many the widest prompt tile covers: positions well behind a prompt's end fall on
    /// whole ones.
    pub wide: u64,
    /// Positions each lane keeps, with the state behind them.
    pub slots: u64,
    /// Bytes of that state (0: the rows are all there is, and a position is only a number).
    pub state: u64,
    /// Rows a lane's cache is written in at once: its prompt comes to it in whole chunks of so many.
    pub chunk: u64,
}

impl Kept {
    /// `asked` positions a lane; without a state one stands for the end of every tile.
    pub(super) fn of(tile: u64, asked: u64, state: u64, chunk: u64) -> Self {
        Self { tile, wide: 1, slots: if state == 0 { asked.min(1) } else { asked }, state, chunk }
    }
}

/// The shelves of a load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Shelves {
    pub count: usize,
    /// Rows of a prompt one holds: whole chunks of the caches.
    pub rows: u64,
    /// Bytes of a row in all of its caches.
    pub row_bytes: u64,
}

/// A lane's prompt on its way to a shelf ([`LaneReuse::park`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Park {
    /// The place of the shelf.
    pub shelf: usize,
    /// Its rows, from the first on.
    pub rows: usize,
    /// The slot of the lane that holds the state behind them, and the shelf's that it goes to (`None`:
    /// the rows are all there is).
    pub state: Option<[usize; 2]>,
}

/// Where a request's prompt goes on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Start {
    /// Rows it does not read again (0: it starts at its first row, and the rest says nothing).
    pub rows: usize,
    /// Tokens it shares with the prompt it was compared with.
    pub common: usize,
    /// The place whose caches hold the rows, and the slot of the state behind them.
    pub from: usize,
    pub slot: usize,
    /// The slot of the request's own lane that state goes to, when it comes from another lane.
    pub copy: Option<usize>,
}

/// The prompt a lane is reading.
struct Run {
    prompt: Vec<i32>,
    marks: Vec<ImageId>,
    plan: Plan,
    captured: Vec<u64>,
    /// The time of its tiles so far.
    took: Duration,
}

/// The tables of an engine's lanes and shelves. Slots are numbered over all places: lane `l` has those
/// from `l * slots` on, and each shelf one behind those of the lanes.
pub(super) struct LaneReuse {
    kept: Kept,
    lanes: usize,
    shelves: Shelves,
    /// When each shelf was last used, by a count of the uses.
    used: Vec<u64>,
    uses: u64,
    tables: Vec<PrefixCache>,
    runs: Vec<Option<Run>>,
    /// The places whose prompt is read to its end, and whose first token is still to come.
    fresh: Vec<bool>,
    /// The lane whose request was planned last.
    last: usize,
    /// Each lane's side of the host memory behind the lanes (empty: there is none).
    hosts: Vec<HostSide>,
    /// What a prompt that came back into a lane shares with the request it came back for, until
    /// that request begins.
    brought: Option<(usize, (u64, u64))>,
    /// Who wants to know how fast prompts are read.
    speed: Option<Arc<ReadSpeed>>,
}

/// Tokens at the end of a prompt that the chat's next turn may have in another form (the start of the reply).
const TURN_END: u64 = 9;

impl LaneReuse {
    pub(super) fn new(lanes: usize, kept: Kept) -> Option<Self> {
        (kept.slots > 0).then(|| Self {
            kept,
            lanes,
            shelves: Shelves::default(),
            used: Vec::new(),
            uses: 0,
            tables: (0..lanes).map(|_| PrefixCache::new(kept.tile, kept.slots, kept.state, true, 0).wide_blocks(kept.wide)).collect(),
            runs: (0..lanes).map(|_| None).collect(),
            fresh: vec![false; lanes],
            last: 0,
            hosts: Vec::new(),
            brought: None,
            speed: None,
        })
    }

    /// Adds shelves, each with one kept position.
    pub(super) fn with_shelves(mut self, shelves: Shelves) -> Self {
        let kept = self.kept;
        self.tables.truncate(self.lanes);
        self.tables.extend((0..shelves.count).map(|_| PrefixCache::new(kept.tile, 1, kept.state, true, 0).wide_blocks(kept.wide)));
        self.runs.resize_with(self.tables.len(), || None);
        self.fresh.resize(self.tables.len(), false);
        self.used = vec![0; shelves.count];
        self.shelves = shelves;
        self
    }

    /// Adds host memory: a side for each lane, over its own caches and the slots of its table.
    pub(super) fn with_hosts(mut self, hosts: Vec<HostSide>) -> Self {
        debug_assert!(hosts.is_empty() || hosts.len() == self.lanes);
        self.hosts = hosts;
        self
    }

    pub(super) fn has_host(&self) -> bool {
        !self.hosts.is_empty()
    }

    /// Rows between two positions a prompt can go on from.
    pub(super) fn tile(&self) -> usize {
        self.kept.tile as usize
    }

    /// Before [`Self::bring`] and [`Self::begin`] of the same request, between two tiles or steps: where
    /// the prompt lane `lane` holds goes when the request drops it. The caller copies it before it does
    /// anything else.
    // TODO(proof #1217): a prompt goes to a shelf only when the request cannot go on from its
    // last kept position and no other place holds it; never to the shelf the request goes on from; and
    // a shelf holds a kept position's rows, all of them inside its caches.
    pub(super) fn park(&mut self, lane: usize, prompt: &[i32], marks: &[ImageId], wanted: bool) -> Option<Park> {
        if self.shelves.count == 0 || self.runs[lane].is_some() {
            return None;
        }
        let tile = self.kept.tile;
        // (rows that were only read ahead are not worth a shelf)
        let (tokens, images, slots) = self.tables[lane].asked();
        // (without a state a prompt goes on from any whole tile in front of the last row held)
        let cap = (tokens.len() as u64).min(self.shelves.rows);
        let (mut tiles, mut slot) = (cap.saturating_sub(1) / tile, None);
        if self.kept.state > 0 {
            tiles = 0;
            for (t, s) in slots {
                if pk_park_pick(t, self.shelves.rows / tile, tiles) {
                    (tiles, slot) = (t, Some(s));
                }
            }
        }
        if !hc_save_ok(tiles, tile, tokens.len() as u64, self.shelves.rows / tile) {
            return None;
        }
        let rows = tiles * tile;
        // (the table of a shelf names the whole prompt, whose rows it has up to the kept position)
        let (held, images, copied) = match slot {
            Some(_) => (tokens.to_vec(), images.to_vec(), rows),
            None => (tokens[..cap as usize].to_vec(), images_upto(images, rows), cap),
        };
        // (what a lane that reads now holds is about to change)
        let shares = |p: usize| if self.runs[p].is_some() { 0 } else { let (t, i) = self.tables[p].held(); shared_rows(&held, &images, t, i).1 };
        let there = (0..self.tables.len()).find(|&p| p != lane && self.has(p, &held, &images, rows));
        let shared = if wanted { self.tables[lane].peek(prompt, marks, true, false).cap } else { 0 };
        if !pk_must_park(false, shared, rows, there.is_some()) {
            // (a shelf with a later turn is the chat's place from now on, as if this one had gone there)
            if let Some(p) = there.filter(|&p| self.has_read_ahead() && shared < rows && self.tables[p].kept_rows() > rows) {
                self.touch(p);
            }
            return None;
        }
        let goes_on = self.best(lane, prompt, marks, wanted).0;
        let mut best: Option<(usize, u64, bool, u64)> = None;
        for (i, &used) in self.used.iter().enumerate() {
            let p = self.lanes + i;
            if p == goes_on {
                continue;
            }
            let own = self.rows_of(p);
            // The one this prompt goes on from, else one whose prompt another place holds too.
            let first = pk_save_first(own > 0, shares(p), own / tile, tile, tiles);
            let free = own == 0 || self.is_double(p);
            if best.is_none_or(|(_, bf, bfree, bused)| pk_slot_better(first, free, used, bf, bfree, bused)) {
                best = Some((p, first, free, used));
            }
        }
        let shelf = best?.0;
        let to = self.tables[shelf].adopt_restored(&held, &images, tiles, 0);
        self.tables[shelf].restore_done(tiles);
        self.touch(shelf);
        let state = slot.zip(to).map(|(from, to)| [self.slot(lane, from), self.slot(shelf, to)]);
        Some(Park { shelf, rows: copied as usize, state: state.filter(|_| self.kept.state > 0) })
    }

    /// The rows of place `p` a request can go on from: up to its last kept position, or all it holds.
    fn rows_of(&self, p: usize) -> u64 {
        if self.kept.state > 0 { self.tables[p].kept_rows() } else { self.tables[p].held().0.len() as u64 }
    }

    /// Place `p` keeps the first `rows` rows of the prompt `tokens` (`images`), whose last kept position is
    /// there, or a later turn of its chat. Rows that were only read ahead are no such copy: they go to no
    /// shelf. The later turn counts once something was read ahead: a chat that went on from there
    /// no longer has the positions it would have stopped at.
    // TODO(proof #1217): a place that counts gives a request that goes on with the prompt at least
    // `rows` rows, and still has them to give when its lane gets another prompt.
    fn has(&self, p: usize, tokens: &[i32], images: &[ImageId], rows: u64) -> bool {
        if self.runs[p].is_some() {
            return false;
        }
        let (other, marks, slots) = self.tables[p].asked();
        let shared = shared_rows(tokens, images, other, marks).1;
        let later = shared + TURN_END >= tokens.len() as u64 && self.has_read_ahead();
        shared >= rows && (self.kept.state == 0 || slots.iter().map(|s| s.0 * self.kept.tile).any(|at| at == rows || later && at > rows))
    }

    /// Something was read ahead since the start: without it the places are chosen as they always were.
    fn has_read_ahead(&self) -> bool {
        self.tables.iter().any(|t| t.stats().ahead_rows > 0)
    }

    /// Another place holds all that a request could take from place `p`.
    fn is_double(&self, p: usize) -> bool {
        let (tokens, images) = self.tables[p].held();
        (0..self.tables.len()).any(|o| o != p && self.has(o, tokens, images, self.rows_of(p)))
    }

    /// Place `p` was used now.
    fn touch(&mut self, p: usize) {
        self.uses += 1;
        if let Some(used) = p.checked_sub(self.lanes).and_then(|i| self.used.get_mut(i)) {
            *used = self.uses;
        }
    }

    /// The shelves, for the report of a request that used one.
    pub(super) fn shelves(&self) -> Shelves {
        self.shelves
    }

    /// Whether place `p` is a shelf.
    pub(super) fn is_shelf(&self, p: usize) -> bool {
        p >= self.lanes
    }

    /// Before [`Self::begin`] of the same request, between two tiles or steps: what the lane still
    /// holds of a conversation is saved before the request writes over it, and a saved prompt it
    /// starts like comes back into the lane's caches.
    // TODO(proof #1217): a prompt comes back only when it saves more than the rows any lane
    // holds, and only into the lane of the request, which reads nothing then.
    pub(super) fn bring(&mut self, lane: usize, prompt: &[i32], marks: &[ImageId], wanted: bool, copier: &mut dyn Copier) -> Result<(), Box<dyn std::error::Error>> {
        self.brought = None;
        // (a chat that comes back while it is still on its way to host memory)
        let (_, offer) = self.best(lane, prompt, marks, wanted);
        for host in self.hosts.iter_mut().filter(|h| wanted && h.has_behind()) {
            host.save_for(copier, prompt, marks, offer)?;
        }
        if let Some(host) = self.hosts.get_mut(lane) {
            self.brought = host.begin_with(copier, &mut self.tables[lane], prompt, marks, wanted, offer)?.map(|shared| (lane, shared));
        }
        Ok(())
    }

    /// Whether [`Self::bring`] would first save something of what lane `lane` holds.
    pub(super) fn saves_first(&self, lane: usize, prompt: &[i32], marks: &[ImageId], wanted: bool) -> bool {
        self.hosts.get(lane).is_some_and(|h| h.saves_first(&self.tables[lane], prompt, marks, wanted))
    }

    /// Whether a prompt some request writes over is still on its way to host memory.
    pub(super) fn has_behind(&self) -> bool {
        self.hosts.iter().any(HostSide::has_behind)
    }

    /// Before the card writes to lane `lane`'s rows below `rows` or to the rest of their last chunk, to kept
    /// slot `slot`, or to both: what is there and still to go to host memory goes first.
    // TODO(proof #1217): no row and no slot of a lane is written while the prompt behind its
    // request lacks it.
    pub(super) fn before(&mut self, lane: usize, rows: usize, slot: Option<usize>, copier: &mut dyn Copier) -> Result<(), Box<dyn std::error::Error>> {
        let (Kept { tile, chunk, .. }, first) = (self.kept, self.slot(lane, 0));
        let Some(host) = self.hosts.get_mut(lane).filter(|h| h.has_behind()) else { return Ok(()) };
        host.save_behind(copier, Goal::Tiles((rows as u64).next_multiple_of(chunk.max(1)).div_ceil(tile)))?;
        slot.map_or(Ok(()), |s| host.before_slot(copier, s - first))
    }

    /// About `bytes` of what is left of such a prompt.
    pub(super) fn save_behind(&mut self, copier: &mut dyn Copier, bytes: u64) -> Result<(), Box<dyn std::error::Error>> {
        self.hosts.iter_mut().find(|h| h.has_behind()).map_or(Ok(()), |h| h.save_behind(copier, Goal::Rest(bytes)))
    }

    /// One slice of that save, of about `bytes`, between two tiles or steps of other lanes.
    pub(super) fn save_slice(&mut self, lane: usize, copier: &mut dyn Copier, bytes: u64) -> Result<(), Box<dyn std::error::Error>> {
        self.hosts.get_mut(lane).map_or(Ok(()), |h| h.save_slice(copier, &self.tables[lane], bytes))
    }

    /// The same for the saved prompt that [`Self::bring`] would then copy into the lane: whether more
    /// than a slice of about `bytes` is left of it, and one slice.
    pub(super) fn restores_first(&mut self, lane: usize, prompt: &[i32], marks: &[ImageId], wanted: bool, bytes: u64) -> bool {
        let offer = self.best(lane, prompt, marks, wanted).1;
        self.hosts.get_mut(lane).is_some_and(|h| h.restores_first(&self.tables[lane], prompt, marks, wanted, offer, bytes))
    }

    pub(super) fn restore_slice(&mut self, lane: usize, prompt: &[i32], marks: &[ImageId], wanted: bool, copier: &mut dyn Copier, bytes: u64) -> Result<(), Box<dyn std::error::Error>> {
        let offer = self.best(lane, prompt, marks, wanted).1;
        self.hosts.get_mut(lane).map_or(Ok(()), |h| h.restore_slice(copier, &mut self.tables[lane], prompt, marks, wanted, offer, bytes))
    }

    /// A saved prompt came back into lane `lane` for the request that begins there.
    pub(super) fn has_brought(&self, lane: usize) -> bool {
        self.brought.is_some_and(|b| b.0 == lane)
    }

    /// Something a lane holds is not in host memory yet.
    pub(super) fn has_unsaved(&self) -> bool {
        self.hosts.iter().any(HostSide::has_unsaved)
    }

    /// While no lane has work: saves what host memory lacks, until `stop` says that a request waits.
    pub(super) fn save(&mut self, copier: &mut dyn Copier, stop: &mut dyn FnMut() -> bool) -> Result<(), Box<dyn std::error::Error>> {
        if !self.has_unsaved() || !idle_long_enough(stop) {
            return Ok(());
        }
        for ((host, table), run) in self.hosts.iter_mut().zip(&self.tables).zip(&self.runs) {
            if run.is_none() && host.has_unsaved() && !stop() {
                host.save(copier, table, stop)?;
            }
        }
        Ok(())
    }

    /// Tells `speed` how long the prompts take from now on.
    pub(super) fn measure(&mut self, speed: Arc<ReadSpeed>) {
        self.speed = Some(speed);
    }

    /// The tile that lane `lane` read last had `rows` rows and took `took`.
    pub(super) fn took(&mut self, lane: usize, rows: usize, took: Duration) {
        if let Some(run) = &mut self.runs[lane] {
            run.took += took;
        }
        if let Some(host) = self.hosts.get_mut(lane) {
            host.read_tile(rows as u64, took);
        }
    }

    // TODO(proof #1217): no two positions of two places have one slot.
    fn slot(&self, place: usize, of: usize) -> usize {
        let slots = self.kept.slots as usize;
        place.min(self.lanes) * slots + place.saturating_sub(self.lanes) + of
    }

    /// The rows of `prompt` a request can go on from in what lane `lane` holds: up to a kept position,
    /// or, where the rows are all there is, up to the last tile that ends inside both prompts.
    // TODO(proof #1217): the rows are whole tiles, fewer than the two prompts share.
    fn rows(&self, lane: usize, prompt: &[i32], marks: &[ImageId], wanted: bool) -> u64 {
        let held = self.tables[lane].peek(prompt, marks, wanted, false);
        if self.kept.state > 0 || !wanted {
            return held.resume;
        }
        held.cap.min(prompt.len() as u64).saturating_sub(1) / self.kept.tile * self.kept.tile
    }

    /// The lane that holds the most of `prompt` a request in `lane` can go on from, and how much:
    /// its own unless another holds more.
    fn best(&self, lane: usize, prompt: &[i32], marks: &[ImageId], wanted: bool) -> (usize, u64) {
        let rows = |l: usize| self.rows(l, prompt, marks, wanted);
        let state = |l: usize| if self.runs[l].is_some() { LaneState::LnPrefill } else { LaneState::LnDecode };
        let others = (0..self.tables.len()).filter(|&l| l != lane).map(|l| (l, rows(l)));
        others.fold((lane, rows(lane)), |best, x| if ln_fork_takes(state(x.0), best.1, x.1) { x } else { best })
    }

    /// Rows a request in `lane` would not read again if it began now.
    pub(super) fn expected(&self, lane: usize, prompt: &[i32], marks: &[ImageId], wanted: bool) -> usize {
        let saved = self.hosts.get(lane).map_or(0, |h| h.offers(&self.tables[lane], prompt, marks, wanted));
        self.best(lane, prompt, marks, wanted).1.max(saved) as usize
    }

    /// Forgets the rows that were only read ahead for the chat of `prompt`, whatever they were read with:
    /// its request may not go on from them ([`Reuse::Asked`]).
    // TODO(proof #1217): no lane that has a request, and no other chat, loses a row.
    pub(super) fn drop_ahead(&mut self, prompt: &[i32]) {
        for (table, _) in self.tables.iter_mut().zip(&self.runs).filter(|(_, run)| run.is_none()) {
            let same = table.held().0.iter().zip(prompt).take_while(|(a, b)| a == b).count() as u64;
            if same > table.asked_rows() {
                table.drop_ahead();
            }
        }
    }

    /// Lane `lane` gets a request. It may end before its prompt begins here.
    // TODO(proof #1217): one that never begins reports no reuse, and not that of the lane's
    // request before it.
    pub(super) fn admitted(&mut self, lane: usize) {
        self.tables[lane].not_begun();
        if let Some(host) = self.hosts.get_mut(lane) {
            host.not_begun();
        }
    }

    /// Lane `lane` starts to read `prompt` (`marks`: what its rows hold besides its tokens). `reuse`:
    /// it may go on from kept rows, and what becomes of those it reads.
    // TODO(proof #1217): the rows a request goes on from are rows of the same tokens and
    // marks, all in the caches of the lane they are taken from, and the last row is read again.
    pub(super) fn begin(&mut self, lane: usize, prompt: &[i32], marks: &[ImageId], reuse: impl Into<Reuse>) -> Result<Start, String> {
        let reuse = reuse.into();
        let wanted = reuse.wanted();
        let mut restored = self.brought.take().filter(|b| b.0 == lane).map(|b| b.1);
        let (from, rows) = match restored {
            // (its table ends at the position that came back)
            Some(_) => (lane, self.tables[lane].kept_rows()),
            None => self.best(lane, prompt, marks, wanted),
        };
        let mut start = Start { from, ..Start::default() };
        let stateless = self.kept.state == 0;
        if from != lane || stateless && rows > 0 && restored.is_none() {
            let tiles = rows / self.kept.tile;
            if !stateless {
                let held = self.tables[from].held_slots();
                start.slot = self.slot(from, held.iter().find(|s| s.0 == tiles).ok_or("a lane lost a kept position")?.1);
            }
            let (tokens, images) = self.tables[from].held();
            let asked = self.tables[from].asked_rows();
            restored = Some(shared_rows(prompt, marks, tokens, images));
            let own = &mut self.tables[lane];
            // (`None`: a slot of this lane holds that very position)
            let to = own.adopt_restored(&prompt[..rows as usize], marks, tiles, 0);
            own.restore_done(tiles);
            own.asked_up_to(asked);
            start.copy = to.filter(|_| !stateless).map(|to| self.slot(lane, to));
        }
        let mut plan = self.tables[lane].plan_from(prompt, marks, reuse, false, restored);
        if plan.resume != rows || rows >= prompt.len() as u64 || (rows > 0) != plan.resume_slot.is_some() {
            self.tables[lane].clear();
            return Err(format!("lane {lane} would go on at row {} of {}, not at {rows}", plan.resume, prompt.len()));
        }
        if from != lane {
            let vouched = self.tables[from].scored_rows(self.fresh[from]);
            self.tables[lane].vouch_at_most(vouched);
        }
        self.fresh[lane] = false;
        if let Some(host) = self.hosts.get_mut(lane) {
            // (a position costs the first token the save of what its slot holds)
            host.spare(&mut self.tables[lane], &mut plan, prompt.len() as u64 - rows);
        }
        if let Some(host) = self.hosts.get_mut(lane) {
            if from != lane {
                host.rows_replaced();
            }
            host.started(rows, reuse == Reuse::Ahead);
        }
        if from == lane {
            start.slot = self.slot(lane, plan.resume_slot.unwrap_or(0));
        }
        self.touch(from);
        (start.rows, start.common) = (rows as usize, plan.lcp as usize);
        self.runs[lane] = Some(Run { prompt: prompt.to_vec(), marks: marks.to_vec(), plan, captured: Vec::new(), took: Duration::ZERO });
        self.last = lane;
        Ok(start)
    }

    /// The next row behind `pos` whose state lane `lane` is to keep: a tile that ends past it loses it.
    pub(super) fn next(&self, lane: usize, pos: usize) -> Option<usize> {
        let run = self.runs[lane].as_ref()?;
        next_capture(&run.plan, self.kept.tile, pos as u64).map(|at| at as usize)
    }

    /// A tile of lane `lane` read the rows `from..to`. The slot the state behind them goes to now,
    /// if it is one to keep; `whole`: every prompt that starts like this one reaches that state.
    ///
    /// Where no tile ends inside an image, `from` and `to` are the kept positions those rows have the
    /// state of ([`position_at`](crate::engine::direct_prefix::position_at)), and the rows up to `to`
    /// are read with the next tile. So a position stands behind that one, or behind [`Self::end`] if
    /// its rows are all read by then.
    // TODO(proof #1217): a position is readable only behind the copy of its state, which
    // the caller makes before anything else runs, and when every row in front of it was read.
    pub(super) fn read(&mut self, lane: usize, from: usize, to: usize, whole: bool) -> Option<usize> {
        let run = self.runs[lane].as_mut()?;
        let table = &mut self.tables[lane];
        table.tiles_done(&run.prompt, &run.marks, from as u64 / self.kept.tile);
        let (keep, skip) = block_captures(&run.plan, self.kept.tile, from as u64, to as u64, whole);
        skip.into_iter().for_each(|s| table.skip_capture(s));
        let keep = keep?;
        run.captured.push(to as u64 / self.kept.tile);
        Some(self.slot(lane, keep))
    }

    /// Lane `lane` has its prompt's first `rows` rows in its own caches and reads no more of them.
    /// `state`: the staging still holds the state behind them; the slot it goes to now.
    pub(super) fn end(&mut self, lane: usize, rows: usize, stopped: bool, state: bool) -> Option<usize> {
        let run = self.runs[lane].take()?;
        let (table, tile, rows) = (&mut self.tables[lane], self.kept.tile, rows as u64);
        let whole = rows > 0 && rows.is_multiple_of(tile);
        if let Some(speed) = self.speed.as_ref().filter(|_| !stopped && !table.reads_ahead()) {
            speed.note(run.plan.resume, rows, run.took);
        }
        // (a position at the very end that this run did not write is not this run's)
        let held = if whole && !stopped && !run.captured.contains(&(rows / tile)) { rows - 1 } else { rows };
        table.tiles_done(&run.prompt, &run.marks, held / tile);
        table.prefill_end(&run.prompt, &run.marks, held);
        let can_copy = state || self.kept.state == 0;
        let slot = stopped.then(|| table.keep_stop_with(&run.prompt, &run.marks, can_copy)).flatten();
        if slot.is_some() {
            table.tiles_done(&run.prompt, &run.marks, rows / tile);
        }
        table.request_end(true, held);
        if stopped {
            table.unscored();
        }
        self.fresh[lane] = !stopped;
        // (its answer is written behind these rows: everything from its first row on counts as new)
        if let Some(host) = self.hosts.get_mut(lane) {
            host.ended(true);
        }
        slot.map(|s| self.slot(lane, s))
    }

    /// The request of lane `lane` has its first token: its scores were finite.
    pub(super) fn scored(&mut self, lane: usize) {
        self.fresh[lane] = false;
    }

    /// The request of lane `lane` ended behind its prompt, before its first token.
    pub(super) fn unscored(&mut self, lane: usize) {
        self.fresh[lane] = false;
        self.tables[lane].unscored();
    }

    /// Whether lane `lane` currently has an active tracked prompt run (`begin` called, not yet
    /// `end`ed or `forget`ten).
    pub(super) fn has_run(&self, lane: usize) -> bool {
        self.runs.get(lane).is_some_and(Option::is_some)
    }

    /// Lane `lane`'s caches hold nothing to go on from.
    // TODO(proof #1217): forgetting `lane` drops only `lane`'s active run, held table,
    // pending brought mark, and unsaved host state; every other lane and every shelf stay intact.
    pub(super) fn forget(&mut self, lane: usize) {
        self.runs[lane] = None;
        self.fresh[lane] = false;
        self.tables[lane].clear();
        if self.brought.is_some_and(|b| b.0 == lane) {
            self.brought = None;
        }
        if let Some(host) = self.hosts.get_mut(lane) {
            host.ended(false);
        }
    }

    /// Where a prompt read up to row `done` stops when it is cancelled: at the next row that can be a
    /// kept position, or, where the rows are all there is or the request keeps nothing, at once.
    // TODO(proof #1217): less than one kept position's rows are read after a cancel, and a
    // request that keeps nothing reads none.
    pub(super) fn stop(&self, lane: usize, done: usize) -> usize {
        if self.kept.state > 0 && self.tables.get(lane).is_some_and(PrefixCache::may_keep) {
            done.next_multiple_of(self.kept.tile as usize)
        } else {
            done
        }
    }

    /// The first row behind those lane `lane` keeps.
    pub(super) fn held(&self, lane: usize) -> usize {
        self.tables[lane].held().0.len()
    }

    /// The tables' counters together, and the last request's.
    pub(super) fn stats(&self) -> PrefixStats {
        self.stats_of(self.last)
    }

    /// The tables' counters together, and those of lane `lane`'s last request.
    // TODO(proof #1217): a request that ends reports its own reuse, whatever began since.
    pub(super) fn stats_of(&self, lane: usize) -> PrefixStats {
        let last = self.tables[lane].stats();
        let mut all = PrefixStats { slots: 0, held_positions: 0, held_rows: 0, requests: 0, hits: 0, reused_rows: 0, ahead_rows: 0, ..last };
        for s in self.tables.iter().map(PrefixCache::stats) {
            all.slots += s.slots;
            all.held_positions += s.held_positions;
            all.held_rows += s.held_rows;
            all.requests += s.requests;
            all.ahead_rows += s.ahead_rows;
            all.hits += s.hits;
            all.reused_rows += s.reused_rows;
        }
        all.host = self.hosts.get(lane).map(HostSide::stats);
        all
    }
}

/// The prompts a server gave its lanes, by which it chooses one for the next.
pub(super) struct LaneHomes {
    /// Each lane's last prompt, what it showed ([`shown`]) and when the lane got it.
    lanes: Vec<(Vec<i32>, u64, u64)>,
    given: u64,
}

impl LaneHomes {
    pub(super) fn new(lanes: usize) -> Self {
        Self { lanes: vec![(Vec::new(), 0, 0); lanes], given: 0 }
    }

    /// The lane of `free` that takes `prompt`: the one whose conversation it goes on with, else the
    /// one that loses least, else the one that got its last prompt longest ago ([`best_offer`]).
    // TODO(proof #1217): the lane is a free one, and there is one whenever any is free.
    pub(super) fn choose(&self, prompt: &[i32], free: impl Fn(usize) -> bool) -> Option<usize> {
        best_offer(self.lanes.iter().enumerate().filter(|l| free(l.0)).map(|(l, (held, _, at))| {
            let (shared, _) = shared_rows(prompt, &[], held, &[]);
            (l, Offer { resume: shared, shared, loss: held.len() as u64 - shared }, *at)
        }))
    }

    /// The lane whose last prompt was `prompt` and showed `seen`.
    pub(super) fn holding(&self, prompt: &[i32], seen: u64) -> Option<usize> {
        self.lanes.iter().position(|l| !prompt.is_empty() && l.0 == prompt && l.1 == seen)
    }

    pub(super) fn give(&mut self, lane: usize, prompt: &[i32], seen: u64) {
        self.given += 1;
        self.lanes[lane] = (prompt.to_vec(), seen, self.given);
    }
}

/// What tells two prompts of the same tokens apart by what they show: the size of every image and clip,
/// and one of 61 of its values (0: a text). It only finds a lane; what a prompt goes on from is told by
/// the whole images.
pub(super) fn shown<'a>(values: impl Iterator<Item = &'a [u16]>) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut h = DefaultHasher::new();
    let n = values.map(|v| (v.len(), v.iter().step_by(61).for_each(|x| x.hash(&mut h))).0.hash(&mut h)).count();
    if n == 0 { 0 } else { h.finish() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::rope::{positions_id, Positions};

    fn ids(len: usize, salt: i32) -> Vec<i32> {
        (0..len as i32).map(|i| i * 7 + salt).collect()
    }

    /// Reads `prompt` in lane `lane` in tiles of 512 rows; where it went on from.
    fn read(r: &mut LaneReuse, lane: usize, prompt: &[i32], marks: &[ImageId]) -> Start {
        read_with(r, lane, prompt, marks, Reuse::Keep)
    }

    fn read_with(r: &mut LaneReuse, lane: usize, prompt: &[i32], marks: &[ImageId], reuse: Reuse) -> Start {
        let start = r.begin(lane, prompt, marks, reuse).unwrap();
        let mut at = start.rows;
        while at < prompt.len() {
            let to = (at + 512).min(prompt.len());
            r.read(lane, at, to, true);
            at = to;
        }
        assert_eq!(r.end(lane, prompt.len(), false, false), None);
        start
    }

    #[test]
    fn uncached_recovery_after_decode_cancel_keeps_only_shared_rows() {
        // Gemma 4 keeps a position every two 512-row tiles. Distinct chats share a five-token header.
        let chat = |tag| {
            let mut p = ids(2302, tag);
            p[..5].copy_from_slice(&[1, 2, 3, 4, 5]);
            p
        };
        let (e, f, x) = (chat(5), chat(6), chat(7));
        for (order, shared, positions, rows) in [([1, 0], 5, 4, 9218), ([0, 1], 2302, 6, 11515)] {
            let mut r = LaneReuse::new(2, Kept::of(1024, 3, 640 << 20, 4096)).unwrap()
                .with_shelves(Shelves { count: 4, rows: 4096, row_bytes: 16384 });
            let mut homes = LaneHomes::new(2);
            let mut request = |r: &mut LaneReuse, expected, prompt: &[i32], reuse: Reuse| {
                let lane = homes.choose(prompt, |_| true).unwrap();
                assert_eq!(lane, expected);
                homes.give(lane, prompt, 0);
                r.admitted(lane);
                let parked = r.park(lane, prompt, &[], reuse.keeps());
                if reuse == Reuse::Not {
                    assert_eq!(parked.unwrap().rows, 2048);
                }
                let start = read_with(r, lane, prompt, &[], reuse);
                r.scored(lane);
                start
            };
            // Fill the four shelves, then replay F and E in their own lanes.
            for (i, p) in [chat(1), chat(2), chat(3), chat(4), f.clone(), e.clone()].iter().enumerate() {
                assert_eq!(request(&mut r, i % 2, p, Reuse::Keep).rows, 0);
            }
            for lane in order {
                assert_eq!(request(&mut r, lane, [&f, &e][lane], Reuse::Keep).rows, 2048);
            }
            // X takes the older lane. Cancellation during decode leaves its scored prompt intact.
            let [cancelled, other] = order;
            assert_eq!(request(&mut r, cancelled, &x, Reuse::Keep).rows, 0);
            let before = r.stats();
            assert_eq!((before.held_positions, before.held_rows), (8, 13812));
            for (lane, p, common) in [(other, &e, shared), (cancelled, &f, 5)] {
                let start = request(&mut r, lane, p, Reuse::Not);
                assert_eq!((start.common, start.rows, r.held(lane)), (common, 0, common));
            }
            let after = r.stats();
            assert_eq!((after.hits, after.reused_rows), (before.hits, before.reused_rows));
            assert_eq!((after.slots, after.held_positions, after.held_rows), (10, positions, rows));
            // A matching lane keeps its own state. Otherwise the parked prompt supplies it.
            let resumed = request(&mut r, other, &e, Reuse::Keep);
            assert_eq!((resumed.rows, resumed.common), (2048, 2302));
            assert_eq!(resumed.from == other, shared == e.len());
            assert_eq!(request(&mut r, cancelled, &f, Reuse::Keep).rows, 2048);
        }
    }

    #[test]
    fn a_request_goes_on_from_the_lane_that_shares_most() {
        let mut r = LaneReuse::new(3, Kept::of(512, 3, 1 << 20, 512)).unwrap();
        let long = ids(10_000, 0);
        assert_eq!(read(&mut r, 0, &long, &[]).rows, 0);
        assert_eq!(read(&mut r, 1, &long[..3000], &[]), Start { rows: 0, common: 0, from: 1, slot: 3, copy: None }, "lane 0 keeps no position that low");
        let more = [&long[..], &ids(100, 5)].concat();
        assert_eq!(r.expected(2, &more, &[], true), 19 * 512);
        assert_eq!(r.expected(2, &more, &[], false), 0);
        let s = read(&mut r, 2, &more, &[]);
        assert_eq!((s.from, s.rows, s.common), (0, 19 * 512, 10_000));
        assert!(s.slot < 3 && s.copy.is_some_and(|c| (6..9).contains(&c)));
        // its own lane first, and rows of other marks share nothing
        assert_eq!(read(&mut r, 2, &more, &[]).from, 2);
        let long_form: Vec<ImageId> = positions_id(Positions::Long).into_iter().collect();
        assert_eq!(r.expected(2, &more, &long_form, true), 0);
        assert_eq!(read(&mut r, 1, &more, &long_form).rows, 0);
        assert_eq!(r.expected(0, &more, &long_form, true), 19 * 512);
        // nothing is taken from a lane that reads
        r.begin(1, &ids(5000, 3), &[], true).unwrap();
        assert_eq!(r.expected(0, &more, &long_form, true), 0);
        // the newest request took over nothing; the one in lane 2 still tells what it did
        assert_eq!((r.stats().last_reused_rows, r.stats_of(2).last_reused_rows), (0, 19 * 512));
        r.forget(1);
        assert_eq!((r.held(1), r.held(0)), (0, 10_000));
        assert!(LaneReuse::new(2, Kept::of(512, 0, 0, 512)).is_none());
    }

    /// Without a state, positions cost nothing: a prompt that shares only its start goes on too.
    #[test]
    fn rows_alone_are_kept_back_to_the_start() {
        let mut r = LaneReuse::new(2, Kept::of(512, 1, 0, 512)).unwrap();
        let long = ids(60_000, 0);
        read(&mut r, 0, &long, &[]);
        for (shared, rows) in [(500usize, 0), (512, 0), (513, 512), (2000, 1536), (59_000, 58_880)] {
            let other = [&long[..shared], &ids(900, 9)].concat();
            assert_eq!(r.expected(1, &other, &[], true), rows, "{shared}");
            let s = read(&mut r, 1, &other, &[]);
            assert_eq!((s.rows, s.from, s.copy), (rows, if rows > 0 { 0 } else { 1 }, None));
            // and once more in its own lane, up to the last tile inside it
            let again = read(&mut r, 1, &other, &[]);
            assert_eq!((again.from, again.rows), (1, (other.len() - 1) / 512 * 512));
        }
        assert_eq!(r.expected(0, &long, &[], false), 0);
    }

    #[test]
    fn a_prompt_goes_to_a_shelf_only_when_it_would_be_lost() {
        let shelves = |count, rows| Shelves { count, rows, row_bytes: 1 };
        let mut r = LaneReuse::new(2, Kept::of(512, 3, 1 << 20, 512)).unwrap().with_shelves(shelves(2, 16_384));
        let (a, b, c, d) = (ids(10_000, 0), ids(9000, 1), ids(20_000, 2), ids(3000, 3));
        let next = |p: &[i32]| [p, &ids(600, 9)[..]].concat();
        assert_eq!(r.park(0, &a, &[], true), None, "it holds nothing");
        read(&mut r, 0, &a, &[]);
        assert_eq!(r.park(0, &next(&a), &[], true), None, "its own next turn");
        // another prompt, or one that may not reuse
        let first = r.park(0, &b, &[], true).unwrap();
        assert_eq!((first.shelf, first.rows), (2, 19 * 512));
        let [from, to] = first.state.unwrap();
        assert!(from < 3 && to == 6);
        assert_eq!(r.park(0, &next(&a), &[], false), None, "a shelf holds it already");
        read(&mut r, 0, &b, &[]);
        // the parked chat goes on in lane 0, and what lane 0 holds goes to the other shelf
        assert_eq!(r.expected(0, &next(&a), &[], true), 19 * 512);
        let second = r.park(0, &next(&a), &[], true).unwrap();
        assert_eq!((second.shelf, second.rows, second.state.unwrap()[1]), (3, 17 * 512, 7));
        let s = read(&mut r, 0, &next(&a), &[]);
        assert_eq!((s.from, s.rows, s.slot), (2, 19 * 512, 6));
        // a longer turn of a parked chat takes its own shelf; a prompt longer than a shelf stays
        // at the last kept position the shelf has room for, here none
        assert_eq!(r.park(0, &c, &[], true).unwrap().shelf, 2);
        read(&mut r, 0, &c, &[]);
        assert_eq!(r.park(0, &d, &[], true), None);
        read(&mut r, 0, &d, &[]);
        // two chats that are parked and nowhere else: the one used longest ago makes room
        assert_eq!(r.park(0, &a, &[], false).unwrap().shelf, 3);
        assert_eq!((r.expected(1, &next(&b), &[], true), r.expected(1, &next(&a), &[], true)), (0, 20 * 512));
        // without shelves nothing is parked
        assert_eq!(r.with_shelves(shelves(0, 0)).park(0, &a, &[], true), None);
    }

    /// A lane that read a chat's next turn ahead gives a shelf no more than the chat had, and another lane
    /// that goes on from it knows which rows no request has brought yet.
    #[test]
    fn rows_read_ahead_go_to_no_shelf() {
        for state in [0, 1 << 20] {
            let mut r = LaneReuse::new(2, Kept::of(512, 3, state, 512)).unwrap().with_shelves(Shelves { count: 2, rows: 16_384, row_bytes: 1 });
            let (chat, other) = (ids(5000, 0), ids(9000, 1));
            read(&mut r, 1, &other, &[]);
            read(&mut r, 0, &chat, &[]);
            let whole = r.park(0, &other, &[], false).unwrap();
            let mut r = LaneReuse::new(2, Kept::of(512, 3, state, 512)).unwrap().with_shelves(Shelves { count: 2, rows: 16_384, row_bytes: 1 });
            read(&mut r, 1, &other, &[]);
            read(&mut r, 0, &chat, &[]);
            let (opening, held, requests) = ([&chat[..], &ids(4000, 5)].concat(), r.held(1), r.stats().requests);
            let start = r.begin(0, &opening, &[], Reuse::Ahead).unwrap();
            assert_eq!((start.from, start.rows), (0, 9 * 512));
            let mut at = start.rows;
            while at < opening.len() {
                let to = (at + 512).min(opening.len());
                assert!(r.next(0, at).is_some_and(|k| k <= at + 512), "a block behind row {at}");
                r.read(0, at, to, true);
                at = to;
            }
            r.end(0, opening.len(), false, false);
            assert_eq!((r.stats().requests, r.stats().ahead_rows, r.held(1)), (requests, 9000 - 9 * 512, held));
            assert_eq!(r.park(0, &other, &[], false).map(|p| p.rows), Some(whole.rows));
            // the other lane takes the rows over, and they are still no request's
            let start = r.begin(1, &opening, &[], Reuse::Ahead).unwrap();
            assert!(start.from == 0 && start.rows > 5000);
            assert!(r.tables[1].asked().0.len() <= 5000);
        }
    }

    /// A request that may not go on from rows read ahead finds none of its chat in any lane, and all that
    /// requests brought. Another chat keeps what was read ahead for it.
    #[test]
    fn rows_read_ahead_go_for_the_chat_that_may_not_use_them() {
        for state in [0, 1 << 20] {
            let mut r = LaneReuse::new(3, Kept::of(512, 3, state, 512)).unwrap();
            let chats = [ids(5000, 0), ids(6000, 1)];
            let openings = [0, 1].map(|c| [&chats[c][..], &ids(4000, 5 + c as i32)].concat());
            for c in [0, 1] {
                read(&mut r, c, &chats[c], &[]);
            }
            let had = [0, 1].map(|c| r.expected(2, &openings[c], &[], true));
            for c in [0, 1] {
                let from = r.begin(c, &openings[c], &[], Reuse::Ahead).unwrap().rows;
                for at in (from..openings[c].len()).step_by(512) {
                    r.read(c, at, (at + 512).min(openings[c].len()), true);
                }
                r.end(c, openings[c].len(), false, false);
            }
            let next = [&openings[0][..], &ids(300, 8)].concat();
            let other = r.expected(2, &openings[1], &[], true);
            assert!(r.expected(2, &next, &[], true) >= 8 * 1024 && other > had[1]);
            r.drop_ahead(&next);
            r.drop_ahead(&ids(3000, 9));
            assert_eq!([&next, &openings[1]].map(|p| r.expected(2, p, &[], true)), [had[0], other]);
            // (it begins as an ordinary request then, and its rows are a request's)
            assert_eq!(r.begin(0, &next, &[], Reuse::Asked).unwrap().rows, had[0]);
        }
    }

    /// A chat's rows go to a shelf where the only other place that has them has only read them ahead, and to
    /// none where another lane has a later turn of the chat: the shelf is another chat's.
    #[test]
    fn a_shelf_takes_what_no_request_brought_elsewhere_and_no_old_turn() {
        for ahead in [false, true] {
            let mut r = LaneReuse::new(3, Kept::of(512, 2, 1 << 20, 512)).unwrap().with_shelves(Shelves { count: 1, rows: 16_384, row_bytes: 1 });
            let (chat, other) = (ids(5000, 0), ids(9000, 1));
            let (opening, second) = ([&chat[..], &ids(1500, 5)].concat(), [&chat[..], &ids(1500, 5), &ids(100, 6)].concat());
            read(&mut r, 0, &chat, &[]);
            // lane 0 reads the next turn ahead, or not, and lane 1 gets it
            if ahead {
                let from = r.begin(0, &opening, &[], Reuse::Ahead).unwrap().rows;
                for at in (from..opening.len()).step_by(512) {
                    r.read(0, at, (at + 512).min(opening.len()), true);
                }
                r.end(0, opening.len(), false, false);
            }
            read(&mut r, 1, &second, &[]);
            assert_eq!(r.tables[1].held_slots().last().unwrap().0, 12);
            // lane 1 goes to another chat: lane 0 has nothing of its last turn that a request brought
            assert_eq!(r.park(1, &other, &[], true).map(|p| p.rows), Some(12 * 512), "{ahead}");
            read(&mut r, 1, &other, &[]);
            // lane 0 goes to another chat: the shelf has a later turn of its own
            assert_eq!(r.park(0, &ids(3000, 3), &[], true).is_some(), !ahead);
        }
    }

    /// A shelf with a later turn of a chat counts as used when the chat's old turn leaves its lane, but only
    /// once something was read ahead: without that the shelf used longest ago goes first, as ever.
    #[test]
    fn a_shelf_is_newer_for_an_old_turn_only_where_something_was_read_ahead() {
        for (ahead, goes) in [(false, 2), (true, 3)] {
            let mut r = LaneReuse::new(2, Kept::of(512, 1, 0, 512)).unwrap().with_shelves(Shelves { count: 2, rows: 16_384, row_bytes: 1 });
            let chat = ids(3000, 0);
            read(&mut r, 0, &chat, &[]);
            let turns = [[&chat[..], &ids(3000, 5)].concat(), ids(5000, 1), ids(5000, 2)];
            for (i, t) in turns.iter().enumerate() {
                read(&mut r, 1, t, &[]);
                if let Some(next) = turns.get(i + 1) {
                    assert_eq!(r.park(1, next, &[], true).unwrap().shelf, 2 + i);
                }
            }
            if ahead {
                let opening = [&turns[2][..], &ids(1500, 6)].concat();
                let from = r.begin(1, &opening, &[], Reuse::Ahead).unwrap().rows;
                for at in (from..opening.len()).step_by(512) {
                    r.read(1, at, (at + 512).min(opening.len()), true);
                }
                r.end(1, opening.len(), false, false);
            }
            let (third, fourth) = (ids(5000, 3), ids(5000, 4));
            assert_eq!(r.park(0, &third, &[], true), None, "a shelf has a later turn");
            read(&mut r, 0, &third, &[]);
            assert_eq!(r.park(0, &fourth, &[], true).unwrap().shelf, goes, "{ahead}");
        }
    }

    #[test]
    fn rows_without_a_state_are_parked_to_their_end() {
        let mut r = LaneReuse::new(2, Kept::of(512, 1, 0, 512)).unwrap().with_shelves(Shelves { count: 1, rows: 8192, row_bytes: 1 });
        let (a, b) = (ids(5000, 0), ids(9000, 1));
        read(&mut r, 1, &a, &[]);
        assert_eq!(r.park(1, &b, &[], true), Some(Park { shelf: 2, rows: 5000, state: None }));
        read(&mut r, 1, &b, &[]);
        let s = read(&mut r, 0, &[&a[..], &ids(700, 5)].concat(), &[]);
        assert_eq!((s.from, s.rows), (2, 9 * 512));
        // the start of a longer one is worth a place too
        assert_eq!(r.park(1, &a, &[], true), Some(Park { shelf: 2, rows: 8192, state: None }));
        assert_eq!(r.expected(0, &b, &[], true), 17 * 512);
    }

    #[test]
    fn a_conversation_goes_home_and_a_new_one_costs_the_least() {
        let mut h = LaneHomes::new(3);
        let (a, b) = (ids(5000, 1), ids(4000, 2));
        assert_eq!(h.choose(&a, |_| true), Some(0));
        h.give(0, &a, 0);
        assert_eq!(h.choose(&b, |_| true), Some(1), "an empty lane first");
        h.give(1, &b, 0);
        let next = |p: &[i32]| [&p[..p.len() - 5], &ids(50, 7)].concat();
        assert_eq!((h.choose(&next(&a), |_| true), h.choose(&next(&b), |_| true)), (Some(0), Some(1)));
        assert_eq!([&a, &b, &next(&a), &vec![]].map(|p| h.holding(p, 0)), [Some(0), Some(1), None, None]);
        // the same words with a picture, and with another one of its size
        let [one, other] = [[1u16; 500], [2; 500]].map(|p| shown([&p[..]].into_iter()));
        assert!(shown([].into_iter()) == 0 && one != 0 && one != other);
        h.give(2, &a, one);
        assert_eq!([0, one, other].map(|seen| h.holding(&a, seen)), [Some(0), Some(2), None]);
        // its lane is busy, or it shares only a short start
        assert_eq!(h.choose(&next(&a), |l| l != 0), Some(2));
        h.give(2, &ids(10, 3), 0);
        // (10 rows are the least to lose, then the longer unused of two equal losses)
        assert_eq!(h.choose(&[&b[..1500], &ids(3000, 8)].concat(), |_| true), Some(2));
        h.give(2, &ids(5000, 3), 0);
        assert_eq!(h.choose(&ids(3000, 8), |l| l != 1), Some(0));
        assert_eq!(h.choose(&b, |_| false), None);
    }

    #[test]
    fn steering_marks_isolate_lanes_and_shelves_and_forget_touches_only_one_lane() {
        let shelves = Shelves { count: 1, rows: 16_384, row_bytes: 1 };
        let mut r = LaneReuse::new(2, Kept::of(512, 3, 1 << 20, 512)).unwrap().with_shelves(shelves);
        let prompt = ids(6000, 11);
        let m1 = [ImageId { start: 0, len: 0, rows: 0, cols: 0, pixels: [0x5354_4545, 1] }];
        let m2 = [ImageId { start: 0, len: 0, rows: 0, cols: 0, pixels: [0x5354_4545, 2] }];
        let next = [&prompt[..], &ids(200, 99)].concat();

        // Lane 0 reads prompt with dose mark m1; Lane 1 reads same prompt with dose mark m2.
        assert_eq!(read(&mut r, 0, &prompt, &m1).rows, 0);
        // Lane 1 with m2 must share 0 rows with Lane 0's m1.
        assert_eq!(r.expected(1, &next, &m2, true), 0);
        assert_eq!(r.expected(1, &next, &[], true), 0);
        assert_eq!(read(&mut r, 1, &prompt, &m2).rows, 0);

        // Shelve Lane 1's m2 prompt onto shelf 2 by starting an unsteered prompt on Lane 1.
        let other = ids(5500, 22);
        let parked = r.park(1, &other, &[], true).expect("lane 1 m2 prompt parks to shelf 2");
        assert_eq!(parked.shelf, 2);
        read(&mut r, 1, &other, &[]);

        // Now Lane 0 holds m1, Lane 1 holds unsteered `other`, shelf 2 holds m2.
        // Mid-reply dose change on Lane 0 calls forget(0): ONLY Lane 0 is cleared.
        r.forget(0);
        assert!(!r.has_run(0));
        assert_eq!(r.held(0), 0);
        assert_eq!(r.expected(0, &next, &m1, true), 0, "forgotten lane 0 shares nothing");
        // Lane 1's unsteered prompt AND shelf 2's m2 prompt remain completely intact!
        assert_eq!(r.held(1), other.len());
        assert_eq!(r.expected(0, &[&other[..], &ids(200, 3)].concat(), &[], true), 10 * 512);
        assert_eq!(r.expected(0, &next, &m2, true), 11 * 512);
        // Forgotten lane 0 has nothing to park either.
        assert_eq!(r.park(0, &other, &[], true), None);
    }
}
