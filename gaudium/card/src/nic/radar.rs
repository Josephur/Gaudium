//! Context radar: the thread that keeps a NIC core's summaries of the context up to date and
//! asks it for the scores of each decode step.
//!
//! The core keeps one summary per chunk of `chunk_tokens` context positions: the sum of the
//! positions' keys of one full-attention layer, per kv head. For a decode step it sums the
//! step's queries (every query head of each kv head, every accepted row) and forms the dot
//! product with each summary. A dot product of a sum is the sum of the dot products, so a
//! chunk's score is exactly the sum, over the step's accepted tokens and the layer's heads, of
//! the pre-softmax attention scores of the chunk's positions (in the core's fixed-point
//! rounding). It is a similarity of the queries to the chunk as a whole; it is not the
//! attention the model pays (the softmax weighs single positions, and a sum does not).
//!
//! Which rows of the key cache a chunk is (`rd_per`, `rd_kv_chunk`, `rd_row0`, `kv_batch_off`,
//! `kv_range_inside`), how they are cut at address-window ends (`nc_piece_len`) and whether a
//! step's query block is still that step's when the core has read it (`nc_fresh`) are the
//! decision crate's. What is summarised when, and which of several queued steps is scored, is
//! scheduling of a readout and lives here.
//!
//! Every lane of a load has its own summaries: the core keeps one table, and each lane owns one
//! range of it (`rd_lane_chunk`, `rd_lane_cap`), filled from that lane's key cache, or from the
//! caches all prompts are read in while its own is ([`RadarGeometry::staging`]). A score
//! request names the count of summaries from the table's first one (the firmware scores chunks
//! `0..count`), so a lane's score covers its own range and the ranges before it; only its own
//! range is handed to its request. Every report carries the request's tap: a readout reaches the
//! request whose lane's buffers it read, and no other.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use gaudium_base::threads::{self, JoinHandle};

use super::cores::CoreLink;
use super::insight::{InsightTap, Item, RadarFrame};
use super::selftest::CORE_HZ;
use super::twin::RadarShape;
use super::wire::{self, Piece, RadarSetup};
use crate::decisions as v;

/// One lane's key cache of the radar's layer: the address and bytes of its rows, and of its rows'
/// steps when they are packed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyCache {
    pub rows: (u64, u64),
    pub steps: Option<(u64, u64)>,
}

/// A cache whose rows are not packed.
impl From<(u64, u64)> for KeyCache {
    fn from(rows: (u64, u64)) -> Self {
        Self { rows, steps: None }
    }
}

/// Where the radar's data is.
#[derive(Debug, Clone)]
pub struct RadarGeometry {
    /// The engine's unit (layer or application) whose keys and queries the radar reads.
    pub layer: u64,
    /// The core's configuration; `setup.cap` is the whole table, every lane's range.
    pub setup: RadarSetup,
    /// Context positions per chunk (what `setup.shape.pos` allows), and per cache chunk.
    pub chunk_tokens: u64,
    pub kv_chunk: u64,
    /// Physical key groups per chunk. With shared BF16 keys this may be one
    /// even though the radar keeps separate summaries for several query groups.
    pub key_groups: u64,
    /// Each lane's key cache of the layer, by lane.
    pub kcaches: Vec<KeyCache>,
    /// The one the lanes' prompts are read in, one at a time, before its rows go to the lane's own
    /// (`None`: they are read in the lanes' own, or there is one lane).
    pub staging: Option<KeyCache>,
}

impl RadarGeometry {
    fn shape(&self) -> &RadarShape {
        &self.setup.shape
    }

    /// Lanes whose summaries the table holds.
    pub fn lanes(&self) -> u64 {
        self.kcaches.len() as u64
    }

    /// Summaries of the table each lane keeps.
    pub fn per_lane(&self) -> u64 {
        v::rd_lane_cap(self.setup.cap, self.lanes())
    }

    /// Where the rows of chunk `c` for kv head `g` start in `buf` (address and bytes), a buffer with
    /// `row1` bytes for each row of a head. `None`: they do not lie inside it.
    fn run(&self, buf: (u64, u64), c: u64, g: u64, row1: u64) -> Option<u64> {
        let per = v::rd_per(self.kv_chunk, self.chunk_tokens);
        let (ch, row0) = (v::rd_kv_chunk(c, per), v::rd_row0(c, per, self.chunk_tokens));
        let head = v::rd_key_head(g, self.shape().nkv as u64, self.key_groups)?;
        let off = v::kv_batch_off(ch, head, self.key_groups, v::nc_rows_bytes(self.kv_chunk, row1)) + v::nc_row_off(row0, row1);
        let len = v::nc_rows_bytes(self.chunk_tokens, row1);
        (v::kv_range_inside(off, len, buf.1) && wire::in_device_range(buf.0 + off, len)).then_some(buf.0 + off)
    }

    /// The pieces of chunk `c` of lane `lane`'s context: for each kv head one run of
    /// `chunk_tokens` key rows of that lane's cache, cut at address-window ends. `None`: the
    /// chunk does not lie inside the cache, or the lane has none (it is never asked for: the
    /// chunk size was accepted by `rd_chunk_ok` for the cache's context).
    pub fn chunk_pieces(&self, lane: usize, c: u64) -> Option<Vec<Piece>> {
        self.pieces_in(self.kcaches.get(lane)?, c)
    }

    /// [`Self::chunk_pieces`] of the key cache `cache`.
    fn pieces_in(&self, cache: &KeyCache, c: u64) -> Option<Vec<Piece>> {
        let s = self.shape();
        let dh = s.dh as u64;
        if self.key_groups != s.nkv as u64 &&
            (s.packed || cache.steps.is_some() || s.elem != 2 || self.lanes() != 1 || self.staging.is_some())
        {
            return None;
        }
        let mut out = Vec::new();
        for g in 0..s.nkv as u64 {
            out.extend(match cache.steps {
                None => {
                    let row1 = dh * s.elem as u64;
                    let len = v::nc_rows_bytes(self.chunk_tokens, row1);
                    wire::pieces(self.run(cache.rows, c, g, row1)?, len, g, dh, s.elem as u64)?
                }
                Some(steps) => {
                    let (codes, steps) = (self.run(cache.rows, c, g, dh)?, self.run(steps, c, g, 2)?);
                    wire::packed_pieces(codes, steps, self.chunk_tokens, g, dh)?
                }
            });
        }
        Some(out)
    }
}

/// One decode step's report, for one lane.
#[derive(Debug, Clone)]
pub struct StepJob {
    /// The lane whose buffers the step's rows are, and the tap of the request it serves: the
    /// readout goes to this tap, and to no other.
    pub lane: usize,
    pub tap: InsightTap,
    /// The step's launch number and the ring of buffers its loop writes in turn (`nc_fresh`).
    pub launch: u64,
    pub ring: u64,
    /// The step's number in its request (what the readout shows).
    pub step: u64,
    /// The lane's query block of the step (the buffer its launch wrote) and its rows per query
    /// head.
    pub qb_addr: u64,
    pub trows: u64,
    /// The accepted rows, and the reply tokens they are.
    pub rows: Vec<u32>,
    pub gen_from: u64,
    /// Context positions of the lane that hold final keys after this step.
    pub valid: u64,
}

enum Job {
    /// A request begins on a lane: `keep` of the lane's summaries stay, `valid` positions hold
    /// final keys.
    Begin { lane: usize, keep: u64, valid: u64 },
    Valid { lane: usize, positions: u64 },
    /// The staging holds no prompt's rows any more: another one's go there.
    Handed,
    /// It holds `positions` final ones of lane `lane`'s prompt.
    Staged { lane: usize, positions: u64 },
    Step(StepJob),
    Quit,
}

/// The radar of an engine: its thread and what the engine needs to report to it.
pub struct Radar {
    pub geo: RadarGeometry,
    tx: Sender<Job>,
    thread: Option<JoinHandle<()>>,
    /// Chunks summarised so far, by lane (of the context the thread last heard of).
    summarised: Arc<Vec<AtomicU64>>,
    /// Requests begun, by lane: raised before a `Begin` is queued, so the thread can tell that a
    /// chunk it summarised while one was queued may hold rows the new request rewrote.
    epochs: Arc<Vec<AtomicU64>>,
    /// The same of the staging: how often it was handed on.
    handed: Arc<AtomicU64>,
}

impl Radar {
    /// Starts the radar's thread on `core`. `launched` counts the decode-step launches the
    /// engine has made (the clock of `nc_fresh`).
    pub fn start(geo: RadarGeometry, core: Arc<Mutex<CoreLink>>, launched: Arc<AtomicU64>) -> Result<Self, String> {
        super::cores::configure_at_start(&core, "the context radar", |c| geo.setup.configure(c))?;
        let (tx, rx) = channel();
        let counters = || -> Arc<Vec<AtomicU64>> { Arc::new((0..geo.kcaches.len()).map(|_| AtomicU64::new(0)).collect()) };
        let (summarised, epochs, handed) = (counters(), counters(), Arc::new(AtomicU64::new(0)));
        let (g2, s2, e2, h2) = (geo.clone(), Arc::clone(&summarised), Arc::clone(&epochs), Arc::clone(&handed));
        let builder = std::thread::Builder::new()
            .name("gdm-radar".into());
        let thread = threads::spawn_on(builder, move || run(g2, core, rx, launched, s2, e2, h2))
            .map_err(|e| format!("start the radar thread: {e}"))?;
        Ok(Self { geo, tx, thread: Some(thread), summarised, epochs, handed })
    }

    pub fn summarised(&self, lane: usize) -> u64 {
        self.summarised.get(lane).map_or(0, |a| a.load(Ordering::Acquire))
    }

    pub fn begin(&self, lane: usize, keep: u64, valid: u64) {
        if let Some(e) = self.epochs.get(lane) {
            e.fetch_add(1, Ordering::AcqRel);
        }
        let _ = self.tx.send(Job::Begin { lane, keep, valid });
    }

    pub fn valid(&self, lane: usize, positions: u64) {
        let _ = self.tx.send(Job::Valid { lane, positions });
    }

    /// The staging is about to be written over with the rows of another prompt.
    pub fn handed(&self) {
        self.handed.fetch_add(1, Ordering::AcqRel);
        let _ = self.tx.send(Job::Handed);
    }

    /// The staging holds `positions` final rows of lane `lane`'s prompt, and keeps them until it is
    /// handed on.
    pub fn staged(&self, lane: usize, positions: u64) {
        let _ = self.tx.send(Job::Staged { lane, positions });
    }

    pub fn step(&self, job: StepJob) {
        let tap = job.tap.clone();
        tap.sent();
        if self.tx.send(Job::Step(job)).is_err() {
            tap.done();
        }
    }
}

impl Drop for Radar {
    fn drop(&mut self) {
        let _ = self.tx.send(Job::Quit);
        if let Some(t) = self.thread.take() {
            let _ = threads::wait(t);
        }
    }
}

/// What the thread knows of one lane.
#[derive(Default)]
struct LaneState {
    summarised: u64,
    valid: u64,
    /// `Begin` jobs taken in (the engine raises the lane's epoch before it sends one).
    begun: u64,
    /// The newest step reported and not scored yet.
    step: Option<StepJob>,
}

impl LaneState {
    /// The next chunk to summarise, if its rows are final, and whether they are only in the staging,
    /// which holds `staged` positions of the lane's prompt.
    // TODO(proof #1217): every row of the chunk is final where it is read from, and a lane's
    // chunks are summarised once each, in order, inside its range of the table.
    fn next(&self, geo: &RadarGeometry, staged: u64) -> Option<(u64, bool)> {
        let ready = |rows| v::rd_cap(v::rd_ready(rows, geo.chunk_tokens), geo.per_lane());
        let c = self.summarised;
        if c < ready(self.valid) {
            return Some((c, false));
        }
        (c < ready(staged)).then_some((c, true))
    }
}

/// Whether a chunk just summarised counts, with `handled` requests begun on its lane that the
/// thread has taken in and `begun` raised by the engine when the summary ended: a request begun
/// and not yet taken in may have rewritten the key rows it read (a torn summary), so it does not,
/// and the chunk is summarised again once the new request's rows are final. So it is with the times
/// the staging was handed on, of a chunk read there.
// TODO(proof #1217): a summary counts only if every request begun on its lane was taken in before it was read
fn chunk_counts(handled: u64, begun: u64) -> bool {
    handled == begun
}

/// The positions of lane `lane`'s prompt that the staging holds.
fn staged_of(staged: Option<(usize, u64)>, lane: usize) -> u64 {
    staged.filter(|s| s.0 == lane).map_or(0, |s| s.1)
}

fn run(
    geo: RadarGeometry,
    core: Arc<Mutex<CoreLink>>,
    rx: Receiver<Job>,
    launched: Arc<AtomicU64>,
    shared: Arc<Vec<AtomicU64>>,
    epochs: Arc<Vec<AtomicU64>>,
    handed: Arc<AtomicU64>,
) {
    let epoch = |j: usize| epochs.get(j).map_or(0, |e| e.load(Ordering::Acquire));
    let mut lanes: Vec<LaneState> = (0..geo.kcaches.len()).map(|_| LaneState::default()).collect();
    let per = geo.per_lane();
    // whether the core takes work, as its link said when this thread last held it (the link's
    // session state decides; this is only what the thread waits by)
    let mut dead = false;
    // the lane served last, so that lanes take turns
    let mut turn = 0usize;
    // the lane whose prompt the staging holds and its final positions there, and how often the
    // thread knows it to be handed on
    let mut staged: Option<(usize, u64)> = None;
    let mut moved = 0u64;
    loop {
        // every queued report; of several steps of a lane only the newest is scored
        let next_of = |lanes: &[LaneState], j: usize, staged| lanes.get(j).and_then(|l| l.next(&geo, staged_of(staged, j)));
        let busy = !dead && (0..lanes.len()).any(|j| lanes[j].step.is_some() || next_of(&lanes, j, staged).is_some());
        let mut next = if busy { rx.try_recv() } else { threads::recv(&rx).map_err(|_| TryRecvError::Disconnected) };
        loop {
            match next {
                Ok(Job::Begin { lane, keep, valid }) => {
                    if let Some(l) = lanes.get_mut(lane) {
                        if let Some(old) = l.step.take() {
                            old.tap.note_superseded();
                            old.tap.done();
                        }
                        l.summarised = l.summarised.min(keep);
                        l.begun += 1;
                        l.valid = valid;
                    }
                    staged = staged.filter(|s| s.0 != lane);
                }
                Ok(Job::Handed) => (staged, moved) = (None, moved + 1),
                Ok(Job::Staged { lane, positions }) => staged = geo.staging.is_some().then_some((lane, positions)),
                Ok(Job::Valid { lane, positions }) => {
                    if let Some(l) = lanes.get_mut(lane) {
                        l.valid = positions;
                    }
                }
                Ok(Job::Step(s)) => match lanes.get_mut(s.lane) {
                    Some(l) => {
                        l.valid = s.valid;
                        if let Some(old) = l.step.replace(s) {
                            old.tap.note_superseded();
                            old.tap.done();
                        }
                    }
                    None => s.tap.done(),
                },
                Ok(Job::Quit) | Err(TryRecvError::Disconnected) => return,
                Err(TryRecvError::Empty) => break,
            }
            next = rx.try_recv();
        }
        for (a, l) in shared.iter().zip(&lanes) {
            a.store(l.summarised, Ordering::Release);
        }
        let Ok(mut c) = core.lock() else { return };
        // a core verified anew since the radar started is given its configuration again
        super::cores::configure_again(&mut c, "the context radar", |c| geo.setup.configure(c));
        dead = !c.may_work();
        let n = lanes.len().max(1);
        // a step waiting to be scored goes first (the lanes in turn), then a summary of a lane behind
        let scored = (0..n).map(|k| (turn + k) % n).find(|&j| lanes.get(j).is_some_and(|l| l.step.is_some()));
        if let Some(j) = scored {
            turn = (j + 1) % n;
            let s = lanes[j].step.take().expect("a step");
            let have = lanes[j].summarised;
            if !dead && have > 0 {
                // the score covers the table from its first summary to the end of this lane's
                // (the firmware's count); the lane's own range is what its request is shown
                let (first, count) = (v::rd_lane_chunk(j as u64, per, 0), v::rd_lane_chunk(j as u64, per, have));
                match wire::radar_score(&mut c, s.qb_addr, s.trows, &s.rows, count) {
                    Ok((scores, exp, ack)) => {
                        // a query block whose next writer was launched while the core read it is not this step's
                        if v::nc_fresh(s.launch, launched.load(Ordering::Acquire), s.ring) {
                            s.tap.push(Item::Radar(RadarFrame {
                                step: s.step,
                                gen_from: s.gen_from,
                                gen_to: s.gen_from + s.rows.len() as u64,
                                chunk_tokens: geo.chunk_tokens,
                                scores: scores.get(first as usize..).map(<[i32]>::to_vec).unwrap_or_default(),
                                exp,
                                core_us: (f64::from(ack.value) / CORE_HZ * 1e6) as f32,
                            }));
                        } else {
                            s.tap.note_stale(super::insight::Feature::Radar);
                        }
                    }
                    Err(_) => dead = !c.may_work(),
                }
            }
            s.tap.done();
            continue;
        }
        let behind = (0..n).map(|k| (turn + k) % n).find_map(|j| Some((j, next_of(&lanes, j, staged)?)));
        if let (false, Some((j, (c_lane, there)))) = (dead, behind) {
            turn = (j + 1) % n;
            let at = v::rd_lane_chunk(j as u64, per, c_lane);
            let pieces = if there { geo.staging.as_ref().and_then(|s| geo.pieces_in(s, c_lane)) } else { geo.chunk_pieces(j, c_lane) };
            match pieces.map(|p| wire::radar_chunk(&mut c, at, &p)) {
                Some(Ok(_)) => {
                    let whole = chunk_counts(lanes[j].begun, epoch(j)) && (!there || chunk_counts(moved, handed.load(Ordering::Acquire)));
                    lanes[j].summarised += u64::from(whole);
                }
                // a chunk that does not lie in the cache is never asked for; a core that refused
                // or missed the answer is out of use by its link
                _ => dead = true,
            }
            shared[j].store(lanes[j].summarised, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chunk_read_across_a_new_request_is_not_kept() {
        assert!(chunk_counts(3, 3));
        // a request begun while the chunk was read, not yet taken in
        assert!(!chunk_counts(3, 4));
    }

    /// While a prompt is read its rows are in the staging alone: they are summed up there until the
    /// lane's own cache has them, never those of another lane's prompt.
    #[test]
    fn a_prompt_is_summed_up_where_its_rows_are() {
        let two = KeyCache::from((0x1001_6011_0000_0000, 64 * 4 * 4096 * 512));
        let g = RadarGeometry { kcaches: vec![geo(2, 0x1001_6010_0000_0000).kcaches[0], two], staging: Some((0x1001_6012_0000_0000, 64 * 4 * 4096 * 512).into()), ..geo(2, 0) };
        assert_eq!((g.chunk_tokens, g.per_lane()), (256, 512));
        let lane = |summarised, valid| LaneState { summarised, valid, ..LaneState::default() };
        // nothing read yet; a tile that ends inside the second chunk; the rows landed; what is written behind them
        assert_eq!(lane(0, 0).next(&g, 0), None);
        assert_eq!((lane(0, 0).next(&g, 511), lane(1, 0).next(&g, 511)), (Some((0, true)), None));
        assert_eq!((lane(1, 600).next(&g, 600), lane(2, 600).next(&g, 600)), (Some((1, false)), None));
        assert_eq!((lane(1, 256).next(&g, 600), lane(2, 768).next(&g, 0)), (Some((1, true)), Some((2, false))));
        // no more than the lane's range of the table
        assert_eq!(lane(512, 1 << 30).next(&g, 1 << 30), None);
        assert_eq!((staged_of(Some((1, 600)), 0), staged_of(Some((1, 600)), 1), staged_of(None, 0)), (0, 600, 0));
        // the same rows of the caches, each at its own address
        let (own, there) = (g.chunk_pieces(1, 17).unwrap(), g.pieces_in(&g.staging.unwrap(), 17).unwrap());
        for (a, b) in own.iter().zip(&there) {
            assert_eq!((b.addr - a.addr, a.elems, a.head), (1 << 32, b.elems, b.head));
        }
        assert_eq!(own.len(), there.len());
    }

    #[test]
    fn launches_made_ahead_write_four_buffers_in_turn() {
        // today's ring of the loops that keep two launches in flight
        let ring = v::nc_tap_ring(true);
        assert_eq!((ring, v::nc_tap_ring(false)), (4, 2));
        for first_odd in [false, true] {
            // a request's launches: the parity alternates, the turn advances
            let (mut turn, mut slots) = (v::NcTurn::NcTurn0, Vec::new());
            for l in 0..16u64 {
                slots.push(v::nc_tap_slot((l % 2 == 1) != first_odd, v::nc_turn_second(turn)));
                turn = v::nc_turn_next(turn);
            }
            for l in 0..8usize {
                // the next writer of a launch's buffer is the launch a whole ring later, none before
                for d in 1..ring as usize {
                    assert_ne!(slots[l], slots[l + d], "launch {l} and {}", l + d);
                }
                assert_eq!(slots[l], slots[l + ring as usize]);
                assert!(slots[l] < ring);
            }
        }
        // without launches ahead: the parity's two buffers
        assert_eq!((v::nc_tap_slot(false, false), v::nc_tap_slot(true, false)), (0, 1));
    }

    #[test]
    fn a_buffer_is_fresh_until_the_launch_that_writes_it_again_is_made() {
        for ring in [2u64, 4] {
            for l in [0u64, 1, 7, 1000] {
                // launches 0 ..= l + ring - 1 made (a count of l + ring): the next writer is not among them
                assert!(v::nc_fresh(l, l + 1, ring));
                assert!(v::nc_fresh(l, l + ring, ring));
                // launch l + ring is made: whatever the card has finished, the buffer no longer counts
                assert!(!v::nc_fresh(l, l + ring + 1, ring));
                assert!(!v::nc_fresh(l, l + ring + 100, ring));
            }
        }
    }
    use crate::nic::layout as fw;

    fn geo(elem: usize, kaddr: u64) -> RadarGeometry {
        RadarGeometry {
            layer: 35,
            setup: RadarSetup {
                shape: RadarShape { nkv: 4, dh: 256, elem, gq: 6, k_base: 122, hx: vec![0; 4], lut: vec![0; 256], pos: 256, packed: false },
                cap: 1024,
                sum_addr: 0x1001_6005_0000_0000,
            },
            chunk_tokens: 256,
            kv_chunk: 4096,
            key_groups: 4,
            kcaches: vec![(kaddr, 64 * 4 * 4096 * 256 * elem as u64).into()],
            staging: None,
        }
    }

    #[test]
    fn shared_bf16_keys_keep_every_logical_head_and_the_physical_chunk_stride() {
        let base = 0x1001_6010_0000_0000;
        let mut g = geo(2, base);
        g.key_groups = 1;
        g.kcaches[0].rows.1 = 2 * g.kv_chunk * 512;
        for c in [0, 1, 15, 16, 17, 31] {
            let pieces = g.chunk_pieces(0, c).unwrap();
            assert_eq!(pieces.len(), 4);
            for (head, piece) in pieces.iter().enumerate() {
                assert_eq!((piece.head, piece.addr), (head as u64, base + c * 256 * 512));
                assert_eq!((piece.elems, piece.chan), (256 * 256, 0));
            }
        }
        assert!(g.chunk_pieces(0, 32).is_none());
        assert!(g.chunk_pieces(1, 0).is_none());
        g.key_groups = 2;
        assert!(g.chunk_pieces(0, 0).is_none());
        g.key_groups = 1;
        g.staging = Some(g.kcaches[0]);
        assert!(g.chunk_pieces(0, 0).is_none());
        g.staging = None;
        g.kcaches[0].steps = Some((base, 8192));
        assert!(g.chunk_pieces(0, 0).is_none());
        g.kcaches[0].steps = None;
        g.setup.shape.elem = 1;
        assert!(g.chunk_pieces(0, 0).is_none());
    }

    #[test]
    fn a_chunk_is_one_run_of_rows_per_head() {
        let g = geo(2, 0x1001_6010_0000_0000);
        let p = g.chunk_pieces(0, 0).unwrap();
        assert_eq!(p.len(), 4);
        let head = 4096 * 512u64;
        for (h, q) in p.iter().enumerate() {
            assert_eq!((q.addr, q.elems, q.head, q.chan), (0x1001_6010_0000_0000 + h as u64 * head, 256 * 256, h as u64, 0));
        }
        // chunk 17 = cache chunk 1, radar chunk 1 of it: rows 256.. of batch 4 + head
        let p = g.chunk_pieces(0, 17).unwrap();
        assert_eq!(p[2].addr, 0x1001_6010_0000_0000 + (4 + 2) * head + 256 * 512);
        // one-byte elements: half the bytes, the same rows
        let g1 = geo(1, 0x1001_6010_0000_0000);
        let p1 = g1.chunk_pieces(0, 17).unwrap();
        assert_eq!(p1[2].addr, 0x1001_6010_0000_0000 + (4 + 2) * (head / 2) + 256 * 256);
        assert_eq!(p1[2].elems, 256 * 256);
    }

    #[test]
    fn chunks_tile_the_cache_without_overlap() {
        let g = geo(1, 0x1001_6010_0000_0000);
        let mut seen = std::collections::BTreeSet::new();
        for c in 0..1024 {
            for q in g.chunk_pieces(0, c).unwrap() {
                assert!(seen.insert(q.addr), "chunk {c} repeats a run");
                assert!(q.addr + q.elems <= g.kcaches[0].rows.0 + g.kcaches[0].rows.1);
            }
        }
        assert_eq!(seen.len(), 4096);
    }

    #[test]
    fn a_chunk_across_a_window_end_is_cut() {
        // the cache starts 100 rows before a window end
        let kaddr = 0x1001_6010_1000_0000 - 100 * 512;
        let g = geo(2, kaddr);
        let p = g.chunk_pieces(0, 0).unwrap();
        assert_eq!(p.len(), 5);
        assert_eq!((p[0].elems, p[1].elems, p[1].chan), (100 * 256, 156 * 256, 0));
        for q in &p {
            assert!(q.addr % fw::WIN_SPAN + q.elems * 2 <= fw::WIN_SPAN);
        }
    }

    #[test]
    fn a_chunk_past_the_cache_is_refused() {
        let mut g = geo(2, 0x1001_6010_0000_0000);
        g.kcaches[0].rows.1 = 4 * 4096 * 512; // one cache chunk
        assert!(g.chunk_pieces(0, 15).is_some());
        assert!(g.chunk_pieces(0, 16).is_none());
    }

    /// Two lanes of 1,048,576 positions of packed rows: 2 heads of 256 codes, a chunk per 2,048
    /// positions, the second lane's caches each across a window end.
    #[test]
    fn packed_rows_name_the_steps_of_their_own_rows() {
        const KV: u64 = 4096;
        let (nkv, dh, chunks) = (2u64, 256u64, 256u64);
        let (codes, steps) = (chunks * nkv * KV * dh, chunks * nkv * KV * 2);
        let lane0 = KeyCache { rows: (0x1001_6010_0000_0000, codes), steps: Some((0x1001_6020_0000_0000, steps)) };
        // the second lane: a window of the steps ends after 1,000 rows of cache chunk 1 (head 1),
        // and one of the codes 100 bytes into a row of cache chunk 0 (head 0)
        let lane1 = KeyCache {
            rows: (0x1001_6031_0000_0000 - 300 * dh - 100, codes),
            steps: Some((0x1001_6041_0000_0000 - (3 * KV + 1000) * 2, steps)),
        };
        let mut g = geo(2, 0);
        g.key_groups = 2;
        g.setup.shape = RadarShape { nkv: 2, gq: 8, hx: vec![0; 2], pos: 2048, packed: true, ..g.setup.shape };
        (g.chunk_tokens, g.kcaches) = (2048, vec![lane0, lane1]);
        assert_eq!(g.per_lane(), 512);
        for (lane, cache) in [lane0, lane1].into_iter().enumerate() {
            let (c0, s0) = (cache.rows.0, cache.steps.unwrap().0);
            let mut cuts = 0;
            for c in 0..512 {
                let pieces = g.chunk_pieces(lane, c).unwrap();
                assert!(pieces.len() as u64 <= fw::MAX_PIECES);
                cuts += pieces.len() - 2;
                let mut at = [0u64; 2]; // codes seen of each head
                for p in pieces {
                    // the position and the head the piece's codes belong to, and their step's
                    let h = p.head as usize;
                    let pos = c * 2048 + at[h] / dh;
                    let batch = pos / KV * nkv + p.head;
                    assert_eq!(p.chan, at[h] % dh);
                    assert_eq!(p.addr, c0 + (batch * KV + pos % KV) * dh + p.chan);
                    assert_eq!(p.steps, Some(s0 + (batch * KV + pos % KV) * 2));
                    let rows = (p.chan + p.elems).div_ceil(dh);
                    for (a, len) in [(p.addr, p.elems), (p.steps.unwrap(), 2 * rows)] {
                        assert!(a % 2 == 0 && len > 0 && a % fw::WIN_SPAN + len <= fw::WIN_SPAN);
                    }
                    at[h] += p.elems;
                }
                assert_eq!(at, [2048 * dh; 2], "chunk {c} of lane {lane}");
            }
            // a window ends twice inside the second lane's 512 MiB of codes and once inside its
            // steps; the first lane's window ends lie between two heads' rows
            assert_eq!(cuts, [0, 3][lane]);
            assert!(g.chunk_pieces(lane, 512).is_none());
        }
        // the cut inside a row: its step is named by both pieces
        let p = g.chunk_pieces(1, 0).unwrap();
        assert_eq!((p[0].elems, p[1].chan), (300 * dh + 100, 100));
        assert_eq!(p[1].steps, Some(lane1.steps.unwrap().0 + 300 * 2));
        // the cut between two steps
        let p = g.chunk_pieces(1, 2).unwrap();
        assert_eq!((p.len(), p[1].elems, p[2].chan), (3, 1000 * dh, 0));
        assert_eq!(p[2].steps, Some(0x1001_6041_0000_0000));
        // steps at an odd address are never sent
        assert_eq!(wire::packed_pieces(0x1001_6010_0000_0000, 0x1001_6020_0000_0001, 4, 0, dh), None);
    }
}
