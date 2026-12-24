//! Context radar, mind reader and observatory for a load with several lanes.
//!
//! The readers of one lane answer before its next step ([`super::DirectTaps`]). Several lanes must
//! not wait for a reader of one of them, so here each reader is a thread of its own that holds its
//! NIC core ([`Radar`], [`MindReader`]). A step copies the rows they read to the next slot of a ring
//! ([`Ring`]) and goes on. A reader that falls behind loses a readout, and no lane its time: the
//! count of copies tells whether a slot was written again meanwhile (`nc_fresh`), and what was read
//! from such a slot is dropped. The observatory has a reader and a place of its own ([`LaneObserver`]).
//!
//! The lane loop says what happens to its lanes ([`LaneEvent`]). An engine passes that on, with where
//! its last program left its rows ([`StepPlanes`]).
use super::observer::{self, lanes::LaneObserver};
use super::source::{own_planes, Planes};
use super::{DirectPlan, Lanes, TapSource, VerifiedArcs, View, Workspace};
use crate::nic::{
    cores::SharedLink,
    insight::InsightTap,
    layout as fw,
    probes::{self, MindReader},
    radar::{self, Radar},
};
use crate::verified as v;
use g2cf_exec::{arena::{Span, CACHE_LINE}, runtime::dag::DagSession};
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};

/// How long the end of a request waits for the readouts of its last steps.
const END_WAIT: Duration = Duration::from_millis(20);

/// The rows a program wrote for one lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stepped {
    pub(crate) lane: usize,
    /// The context position of the first one.
    pub(crate) pos: usize,
    /// How many of them are final: the lane's last token, then the drafts it kept.
    pub(crate) rows: usize,
    /// Whether they are tokens of the reply (a step may also read the end of a prompt).
    pub(crate) reply: bool,
}

/// What happens to the lanes of a load, as far as their readers have to know.
#[derive(Clone, Copy)]
pub(crate) enum LaneEvent<'a> {
    /// Lane `lane` begins a request of `prompt` tokens. The first `kept` rows of its caches are the
    /// request's already, and `reused` need not be read again, wherever they come from.
    Begins { lane: usize, tap: Option<&'a InsightTap>, kept: usize, prompt: usize, reused: usize },
    /// Rows of another prompt are written over the ones lane `lane` held.
    Lost { lane: usize },
    /// The staging is about to take rows of lane `lane`'s prompt (`None`: rows no request reads). What
    /// it holds of another lane's goes to that lane's own caches first.
    Stages { lane: Option<usize> },
    /// The staging holds the first `rows` rows of lane `lane`'s prompt.
    Staged { lane: usize, rows: usize },
    /// The first `rows` rows of lane `lane` are those of its prompt.
    Read { lane: usize, rows: usize },
    /// The first token of lane `lane`'s reply is chosen.
    First { lane: usize },
    /// A program is about to write over the rows the last one left.
    Runs,
    /// The last program left these rows, and they are chosen from.
    Wrote(&'a [Stepped]),
    /// The request of lane `lane` is over.
    Ends { lane: usize },
}

/// Which planes hold the rows of a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum StepPlanes {
    /// Those of a step one lane takes alone.
    Own { width: u32, odd: bool },
    /// Those of a step the lanes take together, with so many rows each.
    Shared(u32),
}

/// Where the copies of the last steps lie: `slots` places of `slot` bytes, written in turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Ring {
    slot: u64,
    slots: u64,
}

impl Ring {
    /// Lanes that step apart take a slot each, so a reader may be four steps of every lane behind.
    const MOST: u64 = 34;

    // TODO(rusty-bends-overhaul): a slot holds the query blocks and the output rows of the largest
    // step, each from a cache line on, and no byte of a slot is another one's.
    pub(super) fn new(lanes: Lanes, query_row: u64, hidden_row: u64) -> Option<Self> {
        let part = |row: u64| row.checked_mul(lanes.rows)?.checked_next_multiple_of(CACHE_LINE);
        let slot = part(query_row)?.checked_add(part(hidden_row)?).filter(|&n| n > 0)?;
        Some(Self { slot, slots: (4 * lanes.count + 2).min(Self::MOST) })
    }

    pub(super) fn bytes(self) -> Option<u64> {
        self.slot.checked_mul(self.slots)
    }

    /// Where the copy with number `n` lies.
    fn at(self, n: u64) -> u64 {
        n % self.slots * self.slot
    }
}

/// The planes of a step all lanes take.
struct Together {
    /// One query block with the rows of all lanes, or a block for each lane.
    queries: Vec<View>,
    /// The rows of the first lane, then those of the next one.
    hidden: Option<View>,
}

/// The transfers of blocks that go to these places of a copy, in order: the place, the buffer, the
/// address and the bytes of each. Blocks that lie one behind the other there and here take one.
// TODO(rusty-bends-overhaul): every byte of every block comes once, to its own place.
fn transfers<B: Copy + PartialEq>(blocks: &[(u64, (B, Span))]) -> Vec<(u64, B, u64, u64)> {
    let mut out: Vec<(u64, B, u64, u64)> = Vec::new();
    for &(to, (buffer, span)) in blocks {
        match out.last_mut() {
            Some((at, b, from, n)) if *b == buffer && [*at + *n, *from + *n] == [to, span.address()] => *n += span.bytes(),
            _ => out.push((to, buffer, span.address(), span.bytes())),
        }
    }
    out
}

/// The copy of a program's planes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Copied {
    of: StepPlanes,
    /// Its number among the copies.
    launch: u64,
    /// The device addresses of its query rows and of its output rows.
    query: Option<u64>,
    hidden: Option<u64>,
}

#[derive(Default)]
struct Lane {
    /// The request's tap (`None`: it asks for no readout).
    tap: Option<InsightTap>,
    /// Its steps so far, and the reply tokens whose rows they had.
    step: u64,
    emitted: u64,
    /// Its final rows.
    valid: u64,
}

/// One reader's block of a lane's rows: its address, its rows, and which of them the lane's first is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Block {
    address: u64,
    rows: u64,
    first: u64,
}

/// The query block that lane `lane` of `lanes` has in a copy at `base`, `row` bytes a row.
// TODO(rusty-bends-overhaul): the rows named are the lane's own, inside the copied block.
fn query_block(of: StepPlanes, joined: bool, [lane, lanes, row]: [u64; 3], base: u64) -> Block {
    match of {
        StepPlanes::Own { width, .. } => Block { address: base, rows: u64::from(width), first: 0 },
        StepPlanes::Shared(each) if joined => Block { address: base, rows: lanes * u64::from(each), first: lane * u64::from(each) },
        StepPlanes::Shared(each) => Block { address: base + lane * u64::from(each) * row, rows: u64::from(each), first: 0 },
    }
}

/// The readers of a load with several lanes.
pub(crate) struct LaneTaps {
    // (a thread ends before the link of its core closes, and both before the session's memory goes)
    radar: Option<(Radar, SharedLink)>,
    reader: Option<(MindReader, SharedLink)>,
    lanes: Vec<Lane>,
    own: BTreeMap<(usize, u32, bool), Planes>,
    shared: BTreeMap<u32, Together>,
    /// (`None`: neither of the two reads anything)
    ring: Option<Ring>,
    /// The observatory's reader.
    observer: Option<LaneObserver>,
    /// The copies begun: the clock by which a reader tells that its rows were written over.
    copies: Arc<AtomicU64>,
    workspace: Workspace,
    query_row: u64,
    hidden_row: u64,
    max_ctx: u64,
    /// The copy of the last program, for the next lane of it.
    held: Option<Copied>,
    /// The lane whose prompt the staging holds.
    staging: Option<usize>,
    /// Why nothing is read any more.
    stopped: Option<String>,
}

impl LaneTaps {
    /// Resolves every plane the plan reads and starts its readers. Call after discovery and before the
    /// first program. `watched`: the model as the observatory's records name it.
    pub(crate) fn bind(plan: DirectPlan, source: &dyn TapSource, watched: observer::Model, session: &mut DagSession, verified: &VerifiedArcs) -> Result<Self, String> {
        let (count, (query_row, hidden_row)) = (plan.lanes, plan.row_bytes());
        if count < 2 {
            return Err("the readers of several lanes were given one".into());
        }
        if plan.calibration.is_some() {
            return Err("probes are calibrated on one lane".into());
        }
        let (mut keys, own) = own_planes(&plan, source)?;
        if let Some(unit) = plan.radar_unit() {
            keys.extend(source.staged_keys(unit)?);
        }
        let mut shared = BTreeMap::new();
        for each in source.shared() {
            let queries = plan.radar_unit().map_or(Ok(vec![]), |unit| source.query_of_all(unit, each))?;
            let hidden = plan.probe_unit().map(|unit| source.hidden_of_all(unit, each)).transpose()?;
            let rows = count * u64::from(each);
            let whole = |(b, s): &View, bytes: u64| s.bytes() == bytes && b.span().contains(*s);
            let blocks = match queries.len() as u64 {
                0 => plan.radar_unit().is_none(),
                1 => whole(&queries[0], rows * query_row),
                n => n == count && queries.iter().all(|q| whole(q, u64::from(each) * query_row)),
            };
            if each == 0 || !blocks || !hidden.is_none_or(|h| whole(&h, rows * hidden_row)) {
                return Err(format!("the tapped rows of a step of {count} lanes, {each} rows each, are not {rows} rows"));
            }
            shared.insert(each, Together { queries, hidden });
        }
        let fd = plan.admit(session, verified, &keys, plan.observe)?;
        let placed = plan.place(session, &keys)?;
        plan.report(&placed.workspace);
        let observer = placed.lines.map(|place| LaneObserver::start(watched, source, count as usize, place, session, fd)).transpose()?;
        let copies = Arc::new(AtomicU64::new(0));
        let radar = placed.radar.map(|geo| {
            let link = SharedLink::open(fd, fw::ARC_RADAR, fw::ROLE_RADAR)?;
            Ok::<_, String>((Radar::start(geo, link.core(), Arc::clone(&copies))?, link))
        });
        let reader = placed.probes.map(|(setup, set)| {
            let link = SharedLink::open(fd, fw::ARC_PROBES, fw::ROLE_PROBES)?;
            Ok::<_, String>((MindReader::start(set, setup, link.core(), Arc::clone(&copies))?, link))
        });
        Ok(Self {
            radar: radar.transpose()?,
            reader: reader.transpose()?,
            lanes: (0..count).map(|_| Lane::default()).collect(),
            own,
            shared,
            ring: plan.layout.ring,
            observer,
            copies,
            workspace: placed.workspace,
            query_row,
            hidden_row,
            max_ctx: plan.max_ctx,
            held: None,
            staging: None,
            stopped: None,
        })
    }

    /// What the lane loop says. `of`: where the last program left its rows ([`LaneEvent::Wrote`]).
    pub(crate) fn told(&mut self, session: &mut DagSession, event: LaneEvent<'_>, of: StepPlanes) {
        if let Some(Err(why)) = self.observer.as_mut().map(|o| o.told(session, event, of)) {
            eprintln!("[gaudium] the observatory of the lanes stopped: {why}");
            self.observer = None;
        }
        match event {
            LaneEvent::Begins { lane, tap, kept, .. } => self.begins(lane, tap, kept),
            LaneEvent::Lost { lane } => self.forget(lane, 0),
            LaneEvent::Stages { lane } => self.stages(lane),
            LaneEvent::Staged { lane, rows } => self.staged(lane, rows as u64),
            LaneEvent::Read { lane, rows } => self.valid(lane, rows as u64),
            LaneEvent::First { .. } => {}
            LaneEvent::Runs => self.held = None,
            LaneEvent::Wrote(rows) => {
                if let Err(why) = self.wrote(session, of, rows) {
                    self.stop(why);
                }
            }
            LaneEvent::Ends { lane } => self.ends(lane),
        }
    }

    /// The readers leave off, for `why`: the requests go on without readouts, and say so.
    fn stop(&mut self, why: String) {
        eprintln!("[gaudium] the readers of the lanes stopped: {why}");
        for tap in self.lanes.iter().filter_map(|l| l.tap.as_ref()) {
            tap.no_readout(&why);
        }
        self.stopped.get_or_insert(why);
    }

    // TODO(rusty-bends-overhaul): of a lane's summaries only those of whole chunks of the kept rows
    // stay, and no key of it is read before its prompt is.
    fn begins(&mut self, lane: usize, tap: Option<&InsightTap>, kept: usize) {
        let Some(of) = self.lanes.get_mut(lane) else { return };
        *of = Lane { tap: tap.cloned(), ..Lane::default() };
        if let (Some(tap), Some(why)) = (tap, &self.stopped) {
            tap.no_readout(why);
        }
        self.forget(lane, kept as u64);
    }

    /// Of lane `lane`'s summaries those of its first `kept` rows stay; nothing of it is read until it
    /// has final rows again.
    fn forget(&self, lane: usize, kept: u64) {
        if let Some((radar, _)) = &self.radar {
            radar.begin(lane, v::rd_ready(kept, radar.geo.chunk_tokens), 0);
        }
    }

    /// The staging goes from the prompt of the lane it holds to lane `lane`'s. (The other lanes' steps
    /// may write over a row of the one that waits, so nothing of it is read until it has its next tile.)
    // TODO(rusty-bends-overhaul): no key is read from the staging for a lane whose rows it does not hold.
    fn stages(&mut self, lane: Option<usize>) {
        let held = std::mem::replace(&mut self.staging, lane);
        if let Some((radar, _)) = self.radar.as_ref().filter(|_| held.is_some() && held != lane) {
            radar.handed();
        }
    }

    /// The staging holds the first `rows` rows of lane `lane`'s prompt: their keys may be summed up while
    /// the next ones are read, if the request asks for readouts.
    fn staged(&self, lane: usize, rows: u64) {
        let asks = self.stopped.is_none() && self.lanes.get(lane).is_some_and(|l| l.tap.is_some());
        if let Some((radar, _)) = self.radar.as_ref().filter(|_| asks) {
            radar.staged(lane, rows);
        }
    }

    /// The first `rows` rows of lane `lane` are final: their keys may be summed up, if the request asks
    /// for readouts.
    fn valid(&mut self, lane: usize, rows: u64) {
        let Some(of) = self.lanes.get_mut(lane).filter(|l| l.tap.is_some()) else { return };
        of.valid = rows;
        if let Some((radar, _)) = self.radar.as_ref().filter(|_| self.stopped.is_none()) {
            radar.valid(lane, rows);
        }
    }

    fn ends(&mut self, lane: usize) {
        let Some(tap) = self.lanes.get_mut(lane).and_then(|l| l.tap.take()) else { return };
        // (its last step is still with the readers)
        tap.wait_idle(END_WAIT);
        let trouble = [self.radar.as_ref().map(|r| &r.1), self.reader.as_ref().map(|r| &r.1)];
        if let Some(why) = trouble.into_iter().flatten().find_map(SharedLink::trouble) {
            tap.no_readout(&why);
        }
        // (an idle lane may write over its rows)
        if let Some((radar, _)) = &self.radar {
            radar.begin(lane, u64::MAX, 0);
        }
    }

    /// Whether a lane has a summary its queries can be compared with.
    fn scores(&self) -> bool {
        let chunk = self.radar.as_ref().map(|r| r.0.geo.chunk_tokens);
        chunk.is_some_and(|chunk| self.lanes.iter().any(|l| l.tap.is_some() && l.valid >= chunk))
    }

    // TODO(rusty-bends-overhaul): a request gets readouts of its own lane's final rows alone, each reply
    // token once and in order.
    fn wrote(&mut self, session: &mut DagSession, of: StepPlanes, rows: &[Stepped]) -> Result<(), String> {
        let Some(ring) = self.ring.filter(|_| self.stopped.is_none()) else { return Ok(()) };
        let mut asked = Vec::new();
        for r in rows.iter().filter(|r| r.rows > 0) {
            let end = (r.pos + r.rows) as u64;
            if end > self.max_ctx || r.rows > fw::MAX_ROWS as usize {
                return Err(format!("{} rows from {} of a lane of {} positions", r.rows, r.pos, self.max_ctx));
            }
            let lane = self.lanes.get_mut(r.lane).ok_or("rows of no lane")?;
            if lane.tap.is_none() {
                continue;
            }
            lane.valid = end;
            if r.reply {
                asked.push(*r);
            } else if let Some((radar, _)) = &self.radar {
                radar.valid(r.lane, end);
            }
        }
        let scores = self.scores();
        for r in asked {
            let copy = self.copied(session, ring, of, r.lane, scores)?;
            let joined = matches!(of, StepPlanes::Shared(each) if self.shared.get(&each).is_some_and(|s| s.queries.len() == 1));
            let (lanes, lane) = (self.lanes.len() as u64, &mut self.lanes[r.lane]);
            let tap = lane.tap.as_ref().ok_or("a readout nobody asked for")?;
            let (step, base, gen_from) = (lane.step, tap.base(), tap.base() + lane.emitted);
            let ring = ring.slots;
            if let Some((radar, _)) = &self.radar {
                if let Some(at) = copy.query {
                    let block = query_block(of, joined, [r.lane as u64, lanes, self.query_row], at);
                    let first = block.first as u32;
                    radar.step(radar::StepJob {
                        lane: r.lane,
                        tap: tap.clone(),
                        launch: copy.launch,
                        ring,
                        step,
                        qb_addr: block.address,
                        trows: block.rows,
                        rows: (first..first + r.rows as u32).collect(),
                        gen_from,
                        valid: lane.valid,
                    });
                } else {
                    radar.valid(r.lane, lane.valid);
                }
            }
            if let (Some((reader, _)), Some(at)) = (&self.reader, copy.hidden) {
                let first = if let StepPlanes::Shared(each) = of { r.lane as u64 * u64::from(each) } else { 0 };
                reader.step(probes::StepJob {
                    tap: tap.clone(),
                    launch: copy.launch,
                    ring,
                    step,
                    tap_addr: at + first * self.hidden_row,
                    stride: self.hidden_row,
                    rows: (0..r.rows as u32).collect(),
                    gen_from,
                    base,
                });
            }
            lane.step += 1;
            lane.emitted += r.rows as u64;
        }
        Ok(())
    }

    /// The copy of the planes that lane `lane`'s rows of the last program are in, with its queries if
    /// they are to be scored. The lanes of one program share it.
    fn copied(&mut self, session: &mut DagSession, ring: Ring, of: StepPlanes, lane: usize, scores: bool) -> Result<Copied, String> {
        let shared = matches!(of, StepPlanes::Shared(_));
        if let Some(held) = self.held.filter(|h| shared && h.of == of && (h.query.is_some() || !scores)) {
            return Ok(held);
        }
        let planes = match of {
            StepPlanes::Shared(each) => self.shared.get(&each).map(|s| (&s.queries[..], s.hidden)),
            // (a source whose planes do not depend on the parity binds them once, under `false`)
            StepPlanes::Own { width, odd } => {
                let own = self.own.get(&(lane, width, odd)).or_else(|| self.own.get(&(lane, width, false)));
                own.map(|(query, hidden)| (query.as_slice(), *hidden))
            }
        };
        let (queries, hidden) = planes.ok_or_else(|| format!("no tapped planes for {of:?} of lane {lane}"))?;
        let (mut blocks, mut size) = (Vec::new(), 0u64);
        let mut query = None;
        if let Some(first) = queries.first().filter(|_| scores) {
            let share = first.1.bytes();
            // (of a lane that asks for nothing its block stays where it is)
            let asked = |lane: usize| queries.len() == 1 || self.lanes[lane].tap.is_some();
            blocks.extend(queries.iter().enumerate().filter(|q| asked(q.0)).map(|(i, &q)| (i as u64 * share, q)));
            (query, size) = (Some(0), queries.len() as u64 * share);
        }
        let hidden = hidden.map(|rows| {
            let at = size.next_multiple_of(CACHE_LINE);
            blocks.push((at, rows));
            size = at + rows.1.bytes();
            at
        });
        if blocks.is_empty() {
            return Ok(Copied { of, launch: 0, query: None, hidden: None });
        }
        let mut data = vec![0; size as usize];
        for (to, buffer, from, bytes) in transfers(&blocks) {
            let rows = session.download_range(buffer, from - buffer.address(), bytes).map_err(|e| e.to_string())?;
            data[to as usize..][..rows.len()].copy_from_slice(&rows);
        }
        // (counted before the slot is written: from here on what a reader still takes from it is stale)
        let launch = self.copies.fetch_add(1, Ordering::AcqRel);
        let base = self.workspace.put(session, ring.at(launch), &data, ring.slot)?;
        let copy = Copied { of, launch, query: query.map(|at| base + at), hidden: hidden.map(|at| base + at) };
        self.held = Some(copy);
        Ok(copy)
    }

    /// Ends the readers. Every core has let go of the device's memory when this returns.
    pub(crate) fn close(self) -> Result<(), String> {
        let Self { radar, reader, observer, .. } = self;
        let ended = [
            observer.map_or(Ok(()), LaneObserver::close),
            radar.map_or(Ok(()), |(thread, link)| {
                drop(thread);
                link.close()
            }),
            reader.map_or(Ok(()), |(thread, link)| {
                drop(thread);
                link.close()
            }),
        ];
        eprintln!("[gaudium] Direct-SCAL NIC readers of the lanes stopped");
        ended.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    #[test]
    fn the_copies_of_a_step_stay_inside_its_slot_until_the_ring_comes_round() {
        for (lanes, rows, query, hidden) in [(2, 2, 4096, 5120), (4, 20, 8192, 5120), (4, 4, 0, 7680), (16, 80, 2048, 0), (3, 7, 100, 130)] {
            let ring = Ring::new(Lanes { count: lanes, rows }, query, hidden).unwrap();
            let line = |n: u64| n.next_multiple_of(CACHE_LINE);
            assert_eq!(ring.slot, line(rows * query) + line(rows * hidden));
            assert!(ring.slots >= 2 * lanes && ring.slots <= Ring::MOST);
            for n in 0..3 * ring.slots {
                assert!(ring.at(n) + ring.slot <= ring.bytes().unwrap());
                assert!(ring.at(n).is_multiple_of(CACHE_LINE));
                // the copy that writes over it is a whole ring later, when no reader takes it for fresh
                let next = (n + 1..).find(|&m| ring.at(m) == ring.at(n)).unwrap();
                assert_eq!(next, n + ring.slots);
                assert!(v::nc_fresh(n, next, ring.slots) && !v::nc_fresh(n, next + 1, ring.slots));
            }
        }
        assert!(Ring::new(Lanes { count: 2, rows: 2 }, 0, 0).is_none(), "nothing to copy");
        assert!(Ring::new(Lanes { count: 2, rows: u64::MAX }, 4096, 0).is_none());
    }

    #[test]
    fn blocks_that_lie_together_come_in_one_transfer() {
        let slab = Arena::hbm(0x1001_6000_8000_0000, 1 << 20).unwrap().backing();
        let at = |offset, bytes| slab.subspan(offset, bytes).unwrap();
        // four lanes' blocks side by side, of which two or all are asked for, then rows from elsewhere
        let four = |asked: &[u64]| -> Vec<(u64, (u8, Span))> { asked.iter().map(|&l| (l * 256, (0, at(4096 + l * 256, 256)))).collect() };
        let from = |offset: u64| slab.address() + offset;
        assert_eq!(transfers(&four(&[0, 1, 2, 3])), [(0, 0, from(4096), 1024)]);
        assert_eq!(transfers(&four(&[0, 2, 3])), [(0, 0, from(4096), 256), (512, 0, from(4608), 512)]);
        // neither a gap here, nor one there, nor another buffer joins
        let mixed = [(0, (0, at(0, 128))), (256, (0, at(128, 128))), (384, (0, at(512, 128))), (512, (1, at(640, 128)))];
        assert_eq!(transfers(&mixed).len(), 4);
        assert_eq!(transfers::<u8>(&[]), []);
    }

    #[test]
    fn a_lane_reads_the_queries_of_its_own_rows() {
        let base = 0x1000;
        // a block of its own, a block for each lane, one block of all lanes' rows
        let own = StepPlanes::Own { width: 5, odd: false };
        assert_eq!(query_block(own, false, [2, 4, 256], base), Block { address: base, rows: 5, first: 0 });
        for each in [1, 5] {
            let of = StepPlanes::Shared(each);
            let each = u64::from(each);
            let mut seen = Vec::new();
            for lane in 0..4 {
                let a = query_block(of, false, [lane, 4, 256], base);
                assert_eq!(a, Block { address: base + lane * each * 256, rows: each, first: 0 });
                let b = query_block(of, true, [lane, 4, 256], base);
                assert_eq!((b.address, b.rows), (base, 4 * each));
                assert!(b.first + each <= b.rows);
                seen.extend(b.first..b.first + each);
            }
            assert_eq!(seen, (0..4 * each).collect::<Vec<_>>());
        }
    }
}
