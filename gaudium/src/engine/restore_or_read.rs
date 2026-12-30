//! A prompt on disk comes back only while that is faster than reading it again.
//!
//! A thread of its own reads the file, into memory of its own. Whoever waits for it compares the rest of
//! the file, at the rate of the last moments, with the measured time to read the rows again: at every
//! block, and while none comes. When reading is faster it leaves, and the thread, which may hang in the
//! drive, writes to nothing that is used again. A request that no file can serve asks nobody and waits for
//! nothing. Nothing here knows a model or a drive.
use crate::threads::{self, JoinHandle};
use crate::prompt_store::{Body, Card, Fault, Saved, Store};
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
        mpsc::{channel, sync_channel, Receiver, RecvTimeoutError, Sender, SyncSender},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

/// Prompts whose reading time is remembered.
const SEEN: usize = 32;
/// The rate of a drive is that of the last moments: this part of the time reading the prompt takes. A
/// drive that hangs costs a request as much, and the next one; those behind it nothing.
const MOMENT: u32 = 8;
/// Blocks that have come before anything on the card or in host memory is given up for a file.
const FIRST: usize = 4;
/// Blocks the thread is ahead by.
const AHEAD: usize = 2;
/// Longest wait of a load for the names of the files. A drive that answers has done so long before.
const START: Duration = Duration::from_secs(2);
/// Longest wait of a load's end for a thread that writes a file: it has at most two parts of
/// [`super::direct_files`] left to write, 128 MiB.
pub(super) const END: Duration = Duration::from_secs(30);

/// Waits for `thread`, which only asks the drive and has memory of its own, but no longer than `most`. One
/// that hangs is left alone; whether it ended.
// TODO(rusty-bends-overhaul): a thread left alone holds neither the card nor memory that a copy of the
// card uses.
pub(super) fn end_of(thread: JoinHandle<()>, most: Duration) -> bool {
    end_of_with_clock(thread, most, Instant::now, std::thread::sleep)
}

pub(super) fn end_of_with_clock(
    thread: JoinHandle<()>,
    most: Duration,
    now: impl Fn() -> Instant,
    wait: impl Fn(Duration),
) -> bool {
    let began = now();
    while !thread.is_finished() {
        if now().duration_since(began) >= most {
            crate::log_behind!("[gaudium] saved prompts: the drive has not answered for {:.0} s; nobody waits for the file it was to take", most.as_secs_f64());
            return false;
        }
        wait(Duration::from_millis(2));
    }
    let _ = threads::wait(thread);
    true
}

/// How fast a load reads prompts, as it measured it: the rows read, from where to where, and the time.
#[derive(Debug, Default)]
pub(super) struct ReadSpeed {
    seen: Mutex<VecDeque<(u64, u64, Duration)>>,
    /// The note beside the files lacks something of it.
    unwritten: AtomicBool,
}

impl ReadSpeed {
    /// Adds what a load like this one measured before (`text`), older than all that is there.
    // TODO(rusty-bends-overhaul): never more than [`SEEN`], and none measured since goes for one.
    fn recall(&self, text: &str) {
        let line = |l: &str| {
            let mut n = l.split(' ').map(|n| n.parse::<u64>().ok());
            let (from, to, us) = (n.next()??, n.next()??, n.next()??);
            (from < to && us > 0).then(|| (from, to, Duration::from_micros(us)))
        };
        let before: Vec<_> = text.lines().filter_map(line).take(SEEN).collect();
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        for one in before.into_iter().rev() {
            if seen.len() < SEEN {
                seen.push_front(one);
            }
        }
    }

    #[cfg(test)]
    fn of(text: &str) -> Self {
        let speed = Self::default();
        speed.recall(text);
        speed
    }

    fn text(&self) -> String {
        let seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        seen.iter().map(|(from, to, took)| format!("{from} {to} {}\n", took.as_micros())).collect()
    }

    /// A prompt's rows `from..to` took `took` to read.
    pub(super) fn note(&self, from: u64, to: u64, took: Duration) {
        if from < to && took >= Duration::from_micros(1) {
            let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() == SEEN {
                seen.pop_front();
            }
            seen.push_back((from, to, took));
            self.unwritten.store(true, Relaxed);
        }
    }

    #[cfg(test)]
    pub(super) fn forget(&self) {
        self.seen.lock().unwrap().clear();
    }

    /// How long the rows `from..to` take to read (`None`: nothing was read yet): at the best speed seen
    /// at about that length, or at any where there is none. (A few rows behind a long prompt are read far
    /// slower than its bulk.)
    pub(super) fn expect(&self, from: u64, to: u64) -> Option<Duration> {
        let seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let best = |near: bool| {
            let of = seen.iter().filter(|s| !near || s.1 >= to / 2 && s.1 / 2 <= to);
            of.map(|s| s.2.as_secs_f64() / (s.1 - s.0) as f64).min_by(f64::total_cmp)
        };
        let row = best(true).or_else(|| best(false))?;
        Duration::try_from_secs_f64(row * to.saturating_sub(from) as f64).ok()
    }
}

/// Whether to go on waiting for a file on which the drive has spent `now`, with `left` bytes of it to come
/// (`None`: not known yet) and `lately` in the last moment, when its rows take `read` to read.
// TODO(rusty-bends-overhaul): never no before a moment has passed; always no once a moment brought nothing
// while something is to come.
fn go_on(now: Duration, left: Option<u64>, lately: u64, read: Duration) -> bool {
    let moment = read / MOMENT;
    now < moment || left == Some(0) || !read.is_zero() && left.is_some_and(|left| lately > 0 && left as f64 * moment.as_secs_f64() <= lately as f64 * read.as_secs_f64())
}

/// The time the waits for a drive are measured in: the machine's, or that of a test.
#[derive(Clone)]
struct Clock {
    #[cfg(test)]
    test: Option<Arc<crate::prompt_store::TestTime>>,
}

impl Clock {
    fn of(_stores: &[Store]) -> Self {
        Self {
            #[cfg(test)]
            test: _stores.first().and_then(|s| s.time.clone()),
        }
    }

    fn now(&self) -> Instant {
        #[cfg(test)]
        if let Some(test) = &self.test {
            return test.now();
        }
        Instant::now()
    }

    fn sleep(&self, nap: Duration) {
        #[cfg(test)]
        if let Some(test) = &self.test {
            return test.sleep(nap);
        }
        std::thread::sleep(nap);
    }

    fn recv<T>(&self, from: &Receiver<T>, nap: Duration) -> std::result::Result<T, RecvTimeoutError> {
        #[cfg(test)]
        if let Some(test) = &self.test {
            return test.recv(from, nap);
        }
        from.recv_timeout(nap)
    }
}

/// The files of a load, how fast it reads prompts, and the threads that hang in the drive.
#[derive(Clone)]
pub(super) struct Drive {
    pub(super) stores: Arc<Vec<Store>>,
    pub(super) speed: Arc<ReadSpeed>,
    hanging: Arc<AtomicUsize>,
    /// A request has waited for them in vain since the last time there was none.
    owed: Arc<AtomicBool>,
    /// A thread does something beside the requests ([`Self::aside`]).
    aside: Arc<AtomicBool>,
    clock: Clock,
}

/// One end of the pair of a thread that reads a file and the one who waits for it: the second to go finds
/// the first gone. While the waiting one alone is gone the thread counts as `hanging`.
// TODO(rusty-bends-overhaul): the count is that of the threads that run with nobody waiting for them.
struct End {
    one_gone: Arc<Mutex<bool>>,
    waits: bool,
    hanging: Arc<AtomicUsize>,
}

impl End {
    fn pair(hanging: &Arc<AtomicUsize>) -> [Self; 2] {
        let one_gone = Arc::default();
        [true, false].map(|waits| Self { one_gone: Arc::clone(&one_gone), waits, hanging: Arc::clone(hanging) })
    }
}

impl Drop for End {
    fn drop(&mut self) {
        let mut one_gone = self.one_gone.lock().unwrap_or_else(|e| e.into_inner());
        let _ = match (std::mem::replace(&mut *one_gone, true), self.waits) {
            (false, true) => self.hanging.fetch_add(1, Relaxed),
            (true, false) => self.hanging.fetch_sub(1, Relaxed),
            _ => 0,
        };
    }
}

enum Part {
    Found { rows: u64, other_build: bool },
    /// And how long the drive took for it.
    Block(Vec<u8>, Duration),
    End(PathBuf),
    Broken(String),
}

enum Answer {
    Take(Body),
    /// A block's memory, to be used again.
    Spare(Vec<u8>),
}

/// What the thread does: `Err` ends it.
fn read_file(store: &Store, prompt: &[i32], above: u64, tile: u64, to: &SyncSender<Part>, from: &Receiver<Answer>) -> std::result::Result<(), ()> {
    let Some(file) = store.find(prompt, above, tile) else { return Ok(()) };
    to.send(Part::Found { rows: file.rows, other_build: file.other_build }).map_err(drop)?;
    let Ok(Answer::Take(body)) = crate::threads::recv(from) else { return Err(()) };
    let gone = || Fault::Slow("nobody waits for it any more".into());
    let end = Saved::blocks(file, body, &mut |block, took| {
        to.send(Part::Block(block, took)).map_err(|_| gone())?;
        Ok(match from.try_recv() {
            Ok(Answer::Spare(old)) => old,
            _ => Vec::new(),
        })
    });
    to.send(match end {
        Ok(path) => Part::End(path),
        Err(Fault::File(why) | Fault::Card(why) | Fault::Slow(why)) => Part::Broken(why),
    })
    .map_err(drop)
}

/// A file on its way.
struct Incoming {
    parts: Receiver<Part>,
    answers: Sender<Answer>,
    /// The time the drive took for the blocks so far, whatever else the two did meanwhile.
    spent: Duration,
    /// The blocks of the last moment: what was spent by then, and their bytes.
    came: VecDeque<(Duration, u64)>,
    left: Option<u64>,
    clock: Clock,
    _end: End,
}

impl Incoming {
    fn new(parts: Receiver<Part>, answers: Sender<Answer>, clock: Clock, end: End) -> Self {
        Self { parts, answers, spent: Duration::ZERO, came: VecDeque::new(), left: None, clock, _end: end }
    }

    /// Whether to go on waiting ([`go_on`]) after `waited` for the block that is outstanding; if not, why.
    // TODO(rusty-bends-overhaul): time in which nobody waits and no block is read counts for nothing.
    fn worth(&mut self, waited: Duration, read: Duration) -> std::result::Result<(), Fault> {
        let (now, moment) = (self.spent + waited, read / MOMENT);
        while self.came.front().is_some_and(|c| c.0 + moment < now) {
            self.came.pop_front();
        }
        let lately = self.came.iter().map(|c| c.1).sum();
        if go_on(now, self.left, lately, read) {
            return Ok(());
        }
        let (gib, read) = (|bytes: u64| bytes as f64 / (1u64 << 30) as f64, read.as_secs_f64());
        Err(Fault::Slow(match self.left {
            Some(left) if lately > 0 => {
                let rate = lately as f64 / moment.as_secs_f64();
                format!("the drive gives {:.2} GiB/s, so the rest of it, {:.2} GiB, takes {:.1} s, and reading the prompt {read:.1} s", gib(rate as u64), gib(left), left as f64 / rate)
            }
            _ => format!("the drive gave nothing for {:.2} s, and reading the prompt takes {read:.1} s", moment.as_secs_f64()),
        }))
    }

    /// What comes next, as long as that is worth waiting for: reading the prompt takes `read`.
    // TODO(rusty-bends-overhaul): it waits no longer than a moment for a part.
    fn next(&mut self, read: Duration, gone: &dyn Fn() -> bool) -> std::result::Result<Part, Fault> {
        let (began, nap) = (self.clock.now(), (read / MOMENT / 4).clamp(Duration::from_micros(200), Duration::from_millis(20)));
        loop {
            let part = self.clock.recv(&self.parts, nap);
            if gone() {
                return Err(Fault::Card("its request was cancelled".into()));
            }
            match part {
                Ok(Part::Block(block, took)) => {
                    self.spent += took;
                    self.came.push_back((self.spent, block.len() as u64));
                    self.left = self.left.map(|l| l.saturating_sub(block.len() as u64));
                    self.worth(Duration::ZERO, read)?;
                    return Ok(Part::Block(block, took));
                }
                Ok(Part::Broken(why)) => return Err(Fault::File(why)),
                Ok(part) => return Ok(part),
                Err(RecvTimeoutError::Disconnected) => return Err(Fault::File("its thread ended".into())),
                Err(RecvTimeoutError::Timeout) => self.worth(self.clock.now() - began, read)?,
            }
        }
    }
}

/// A file that is there. Nobody reads it yet.
pub(super) struct Found {
    pub(super) rows: u64,
    pub(super) other_build: bool,
    above: u64,
    incoming: Incoming,
}

/// A file that is worth its time so far. Its first blocks are here; nothing was written for it yet.
pub(super) struct Offer {
    pub(super) rows: u64,
    pub(super) other_build: bool,
    /// The time its rows take to read past those the request has without it.
    pub(super) read: Duration,
    incoming: Incoming,
    first: Vec<Vec<u8>>,
    end: Option<PathBuf>,
}

impl Offer {
    /// Passes the file on to `card`, block by block, as long as that is worth it ([`Fault::Slow`]). What
    /// `card` got by the time of an error is a true part of the file from its start on.
    // TODO(rusty-bends-overhaul): `Ok` only behind the last block's checksum, and no block after an `Err`.
    pub(super) fn copy(mut self, card: &mut dyn Card, gone: &dyn Fn() -> bool) -> std::result::Result<PathBuf, Fault> {
        for block in std::mem::take(&mut self.first) {
            card.write(&block).map_err(Fault::Card)?;
            let _ = self.incoming.answers.send(Answer::Spare(block));
        }
        if let Some(path) = self.end.take() {
            return Ok(path);
        }
        loop {
            match self.incoming.next(self.read, gone)? {
                Part::Block(block, _) => {
                    card.write(&block).map_err(Fault::Card)?;
                    let _ = self.incoming.answers.send(Answer::Spare(block));
                }
                Part::End(path) => return Ok(path),
                Part::Found { .. } | Part::Broken(_) => return Err(Fault::File("its thread lost its place".into())),
            }
        }
    }
}

fn not_restored<T>(rows: Option<u64>, why: String) -> Option<T> {
    let what = rows.map_or("a prompt on disk".into(), |r| format!("{r} rows on disk"));
    crate::log_behind!("[gaudium] saved prompts: {what} not restored, the prompt is read: {why}");
    None
}

fn not_looked_for<T>(why: &str) -> Option<T> {
    crate::log_behind!("[gaudium] saved prompts: a prompt that may be on disk is not looked for, the prompt is read: {why}");
    None
}

impl Drive {
    pub(super) fn new(stores: Vec<Store>) -> Self {
        Self::within(stores, START)
    }

    /// A thread of its own asks the drive for the names of the files and the speeds measured before: the
    /// caller has the card open. After `most` it goes on without them; they count from when they come.
    // TODO(rusty-bends-overhaul): it returns after `most`, whatever the drive does.
    fn within(stores: Vec<Store>, most: Duration) -> Self {
        let own = Self { clock: Clock::of(&stores), stores: Arc::new(stores), speed: Arc::default(), hanging: Arc::default(), owed: Arc::default(), aside: Arc::default() };
        own.aside(|own| {
            own.stores.iter().for_each(|s| drop(s.list()));
            own.speed.recall(&own.stores.first().map(Store::speeds).unwrap_or_default());
        });
        let began = own.clock.now();
        while own.aside.load(Relaxed) {
            if own.clock.now() - began >= most {
                eprintln!("[gaudium] saved prompts: the drive has not answered for {:.0} s; the load goes on, and no file is used before it does", most.as_secs_f64());
                break;
            }
            own.clock.sleep(Duration::from_micros(200));
        }
        own
    }

    /// Keeps the measured speeds beside the files, for the first request of the next load, where that is
    /// not done yet. (It asks the drive: never called by one who has a request to serve.)
    pub(super) fn keep_speeds(&self) {
        if let Some(store) = self.stores.first().filter(|_| self.speed.unwritten.swap(false, Relaxed)) {
            store.keep_speeds(&self.speed.text());
        }
    }

    /// The same on a thread of its own, so that a load that saves nothing keeps them too. Called while no
    /// request waits; it takes no time.
    pub(super) fn keep_speeds_aside(&self) {
        if self.speed.unwritten.load(Relaxed) {
            self.aside(Self::keep_speeds);
        }
    }

    /// Lets a thread ask the drive for something no request waits for; not when one still does.
    // TODO(rusty-bends-overhaul): at most one such thread runs, whatever the drive does.
    fn aside(&self, job: impl FnOnce(&Self) + Send + 'static) {
        if self.aside.swap(true, Relaxed) {
            return;
        }
        let own = self.clone();
        let run = move || {
            job(&own);
            own.aside.store(false, Relaxed);
        };
        if crate::threads::spawn_os(std::thread::Builder::new().name("prompt-aside".into()), run).is_err() {
            self.aside.store(false, Relaxed);
        }
    }

    /// Whether a file can serve `prompt` past `above` rows, as far as this program knows without asking the
    /// drive. If not, the files are listed again beside the request: another process may have written one,
    /// which serves the next.
    // TODO(rusty-bends-overhaul): it waits for no thread.
    pub(super) fn may_have(&self, form: usize, prompt: &[i32], above: u64, tile: u64) -> bool {
        let last = (prompt.len() as u64).saturating_sub(1) / tile.max(1) * tile.max(1);
        let Some(store) = self.stores.get(form).filter(|_| last > above) else { return false };
        let there = store.may_have(prompt, above);
        if !there {
            self.aside(move |own| drop(own.stores[form].list()));
        }
        there
    }

    /// Whether the drive has given back every thread that nobody waits for any more. One request waits a
    /// moment for that; the ones behind it do not wait at all until it has.
    // TODO(rusty-bends-overhaul): between two times without such a thread one request waits, for a moment.
    fn answers(&self, moment: Duration, gone: &dyn Fn() -> bool) -> bool {
        let began = self.clock.now();
        while self.hanging.load(Relaxed) > 0 {
            if self.owed.load(Relaxed) || gone() {
                return false;
            }
            if self.clock.now() - began > moment {
                self.owed.store(true, Relaxed);
                return false;
            }
            self.clock.sleep(Duration::from_micros(200));
        }
        self.owed.store(false, Relaxed);
        true
    }

    /// The longest file of a prompt that `prompt` starts like, past `above` rows.
    pub(super) fn look(&self, form: usize, prompt: &[i32], above: u64, tile: u64, gone: &dyn Fn() -> bool) -> Option<Found> {
        if !self.may_have(form, prompt, above, tile) {
            return None;
        }
        let Some(read) = self.speed.expect(above, prompt.len() as u64) else {
            return not_looked_for("this load has not measured yet how fast it reads one");
        };
        // (a thread that nobody waits for any more ends with its block; one that does not hangs in the drive)
        if !self.answers(read / MOMENT, gone) {
            return not_looked_for("the drive still owes an earlier request its file");
        }
        let (tx, parts) = sync_channel(AHEAD);
        let (answers, rx) = channel();
        let [waits, reads] = End::pair(&self.hanging);
        let (stores, ids) = (Arc::clone(&self.stores), prompt.to_vec());
        let mut incoming = Incoming::new(parts, answers, self.clock.clone(), waits);
        let started = crate::threads::spawn_os(
            std::thread::Builder::new().name("prompt-read".into()),
            move || {
                let _reads = reads;
                let _ = read_file(&stores[form], &ids, above, tile, &tx, &rx);
            },
        );
        if let Err(e) = started {
            return not_looked_for(&format!("no thread for it: {e}"));
        }
        match incoming.next(read, gone) {
            Ok(Part::Found { rows, other_build }) => Some(Found { rows, other_build, above, incoming }),
            Err(Fault::Slow(why)) => not_restored(None, why),
            // (there is no such file)
            _ => None,
        }
    }

    /// The first blocks of `file`, when it is worth its time. `body`: the bytes this load takes of it.
    pub(super) fn offer(&self, file: Found, body: Body, gone: &dyn Fn() -> bool) -> Option<Offer> {
        let Found { rows, other_build, above, mut incoming } = file;
        incoming.left = Some(body[0].saturating_add(body[1]));
        incoming.answers.send(Answer::Take(body)).ok()?;
        let read = self.speed.expect(above, rows)?;
        let mut offer = Offer { rows, other_build, read, incoming, first: Vec::new(), end: None };
        while offer.first.len() < FIRST && offer.end.is_none() {
            match offer.incoming.next(read, gone) {
                Ok(Part::Block(block, _)) => offer.first.push(block),
                Ok(Part::End(path)) => offer.end = Some(path),
                Ok(_) => return None,
                Err(Fault::File(why) | Fault::Card(why) | Fault::Slow(why)) => return not_restored(Some(rows), why),
            }
        }
        Some(offer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_store::{of_test, SaveAt, Stall, BLOCK};

    const MS: fn(u64) -> Duration = Duration::from_millis;

    #[test]
    fn a_file_is_waited_for_while_its_rest_comes_sooner_than_the_prompt_is_read() {
        let read = MS(4_000);
        // (for a moment, half a second, anything is waited for)
        for left in [None, Some(0), Some(u64::MAX)] {
            assert!(go_on(MS(499), left, 0, read));
        }
        // a hanging drive, before the file is found, behind it, and with nothing left to come
        assert!(!go_on(MS(500), None, 0, read) && !go_on(MS(500), Some(1), 0, read) && go_on(MS(9_000), Some(0), 0, read));
        // 100 bytes a moment are 800 in the time of the prompt
        assert!(go_on(MS(500), Some(800), 100, read) && !go_on(MS(500), Some(801), 100, read));
        assert!(go_on(MS(60_000), Some(800), 100, read) && !go_on(MS(60_000), Some(u64::MAX), u64::MAX / 9, read));
        // a prompt that takes no time is never waited for
        assert!(!go_on(MS(0), Some(1), 0, MS(0)) && !go_on(MS(1), Some(1), 1, MS(0)));
    }

    #[test]
    fn the_time_to_read_a_prompt_is_that_of_prompts_like_it() {
        let speed = ReadSpeed::default();
        assert_eq!(speed.expect(0, 1000), None);
        speed.note(0, 17, MS(30));
        speed.note(5, 5, MS(30));
        assert_eq!(speed.expect(0, 1700), Some(MS(3_000)));
        // a long prompt, then a few rows behind it: the bulk counts
        speed.note(0, 100_000, MS(20_000));
        speed.note(100_000, 100_100, MS(200));
        assert_eq!(speed.expect(0, 100_000), Some(MS(20_000)));
        assert_eq!(speed.expect(50_000, 100_000), Some(MS(10_000)));
        // nothing near: the best there is
        speed.note(0, 4_000, MS(500));
        assert_eq!(speed.expect(0, 1_000_000), Some(MS(125_000)));
        let again = ReadSpeed::of(&speed.text());
        assert_eq!(*again.seen.lock().unwrap(), *speed.seen.lock().unwrap());
        assert_eq!(ReadSpeed::of("1 0 5\nx\n0 9\n0 9 0\n0 18446744073709551616 4\n0 9 5 7\n").text(), "0 9 5\n");
        (0..100).for_each(|i| speed.note(0, 10 + i, MS(1)));
        assert_eq!(speed.seen.lock().unwrap().len(), SEEN);
    }

    /// Host memory of a test: what came so far, and how long it pauses at a length.
    struct Got(Vec<u8>, Option<(usize, Duration)>, Clock);

    impl Card for Got {
        fn read(&mut self, _: usize) -> std::result::Result<Vec<u8>, String> {
            Err("nothing is saved here".into())
        }
        fn write(&mut self, data: &[u8]) -> std::result::Result<(), String> {
            if let Some((_, pause)) = self.1.filter(|p| p.0 == self.0.len()) {
                self.2.test.as_ref().unwrap().pass(pause);
            }
            self.0.extend_from_slice(data);
            Ok(())
        }
    }

    struct Give(Vec<u8>);

    impl Card for Give {
        fn read(&mut self, bytes: usize) -> std::result::Result<Vec<u8>, String> {
            Ok(self.0.drain(..bytes).collect())
        }
        fn write(&mut self, _: &[u8]) -> std::result::Result<(), String> {
            Err("nothing is restored here".into())
        }
    }

    const BLOCKS: u64 = 40;

    /// Its waits do not depend on how busy the machine is.
    fn store_of(dir: &std::path::Path, save: Option<SaveAt>) -> Store {
        of_test(dir, save).1.in_test_time()
    }

    fn on_disk(name: &str) -> (PathBuf, Drive, Vec<i32>, Vec<u8>) {
        let dir = std::env::temp_dir().join(format!("gaudium-restore-or-read-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = store_of(&dir, Some(SaveAt::Last));
        let (ids, state): (Vec<i32>, Vec<u8>) = ((0..1000).collect(), (0..BLOCKS as usize * BLOCK).map(|i| (i * 7 + i / BLOCK) as u8).collect());
        store.write(&ids[..513], [state.len() as u64, 0], &mut Give(state.clone())).unwrap();
        (dir, Drive::new(vec![store]), ids, state)
    }

    fn all(drive: &Drive, ids: &[i32], pause: Option<(usize, Duration)>) -> (Vec<u8>, Option<std::result::Result<(), Fault>>) {
        let mut got = Got(Vec::new(), pause, drive.clock.clone());
        let Some(file) = drive.look(0, ids, 0, 512, &|| false) else { return (got.0, None) };
        let offer = drive.offer(file, [BLOCKS * BLOCK as u64, 0], &|| false);
        let end = offer.map(|o| o.copy(&mut got, &|| false).map(|_| ()));
        (got.0, end)
    }

    /// From now on a prompt of 1,000 rows takes `read`.
    fn reads_in(drive: &Drive, read: Duration) {
        drive.speed.forget();
        drive.speed.note(0, 1000, read);
    }

    fn until(what: impl Fn() -> bool) {
        while !what() {
            std::thread::sleep(MS(1));
        }
    }

    /// A moment of this is longer than any test: whoever waits for one never ends.
    const FOREVER: Duration = Duration::from_secs(1 << 32);

    /// A drive that hangs at any block costs the request a moment and the next one another. The ones behind
    /// them, and those no file can serve, wait for nothing until it has come back; what was there by then is
    /// a true part of the file.
    #[test]
    fn a_drive_that_hangs_costs_a_moment_and_comes_back() {
        for from in [0, 1, FIRST as u64 + 3, BLOCKS / 2, BLOCKS - 1] {
            let (dir, drive, ids, state) = on_disk(&format!("hangs-{from}"));
            // nothing is known yet: the prompt is read
            assert!(all(&drive, &ids, None).1.is_none());
            let read = MS(1_600);
            reads_in(&drive, read);
            let stall = |from, each| *drive.stores[0].stall.lock().unwrap() = Stall { from, each };
            stall(from, Stall::HANGS);
            let began = drive.clock.now();
            let (got, end) = all(&drive, &ids, None);
            // (a moment, and at most one look more; the file has 512 of the 1,000 rows)
            let (waited, least) = (drive.clock.now() - began, if from == 0 { read } else { read * 512 / 1000 } / MOMENT);
            assert!(waited >= least && waited <= least + MS(20), "block {from}: {waited:?}");
            assert_eq!(got, state[..got.len()], "block {from}");
            match from {
                0 | 1 => assert!(end.is_none() && got.is_empty(), "block {from}"),
                _ => assert!(matches!(end, Some(Err(Fault::Slow(_)))) && got.len() == from as usize * BLOCK, "block {from}: {end:?}, {}", got.len()),
            }
            // (it hangs until the test says otherwise: one thread, and no second one)
            let other: Vec<i32> = ids.iter().map(|i| i + 1).collect();
            let none = |ids: &[i32]| drive.look(0, ids, 0, 512, &|| false).is_none() && drive.hanging.load(Relaxed) == 1;
            reads_in(&drive, FOREVER);
            assert!(none(&other), "block {from}: no file, before anyone waited for the thread");
            reads_in(&drive, read);
            assert!(none(&ids) && drive.owed.load(Relaxed), "block {from}");
            reads_in(&drive, FOREVER);
            assert!(none(&ids) && none(&other) && none(&ids), "block {from}");
            stall(0, MS(0));
            until(|| drive.hanging.load(Relaxed) == 0);
            let (got, end) = all(&drive, &ids, None);
            assert!(got == state && matches!(end, Some(Ok(()))), "block {from}: {end:?}");
            assert!(!drive.owed.load(Relaxed));
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A drive that hangs at the load holds it up for a moment. The files and speeds it names later serve
    /// the requests behind, together with what was measured meanwhile.
    #[test]
    fn a_drive_that_hangs_at_the_load_does_not_hold_it_up() {
        let (dir, first, ids, state) = on_disk("load");
        reads_in(&first, MS(60_000));
        first.keep_speeds();
        let store = store_of(&dir, None);
        let stall = Arc::clone(&store.stall_rest);
        *stall.lock().unwrap() = Stall { from: 0, each: Stall::HANGS };
        let next = crate::prompt_store::at_once(move || Drive::within(vec![store], MS(50)));
        assert!(!next.may_have(0, &ids, 0, 512) && next.speed.expect(0, 1000).is_none());
        next.speed.note(0, 100_000, MS(50_000));
        *stall.lock().unwrap() = Stall::default();
        until(|| next.may_have(0, &ids, 0, 512) && next.speed.expect(0, 1000) == Some(MS(60_000)));
        assert_eq!(next.speed.expect(0, 100_000), Some(MS(50_000)));
        let (got, end) = all(&next, &ids, None);
        assert!(got == state && matches!(end, Some(Ok(()))), "{end:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Whoever takes the blocks stops for longer than a moment: the drive is not taken for one that hangs or
    /// is slow.
    #[test]
    fn a_pause_of_the_one_who_waits_is_not_the_drives() {
        let (dir, drive, ids, state) = on_disk("pause");
        reads_in(&drive, MS(1_600));
        for block in [0, FIRST + AHEAD + 1, BLOCKS as usize / 2] {
            let (got, end) = all(&drive, &ids, Some((block * BLOCK, MS(260))));
            assert!(got == state && matches!(end, Some(Ok(()))), "block {block}: {end:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A slow drive: 40 blocks at 20 ms are 0.8 s, so a prompt that is read in 0.2 s is read, and one that
    /// takes 60 s comes back.
    #[test]
    fn a_slow_drive_brings_back_what_takes_longer_to_read() {
        let (dir, drive, ids, state) = on_disk("slow");
        *drive.stores[0].stall.lock().unwrap() = Stall { from: 0, each: MS(20) };
        reads_in(&drive, MS(200));
        assert!(all(&drive, &ids, None).1.is_none());
        let slow = Drive::new(vec![store_of(&dir, None)]);
        *slow.stores[0].stall.lock().unwrap() = Stall { from: 0, each: MS(20) };
        reads_in(&slow, MS(60_000));
        let (got, end) = all(&slow, &ids, None);
        assert!(got == state && matches!(end, Some(Ok(()))), "{end:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A load that saves nothing leaves its speeds for the next one, which then takes a file at once.
    #[test]
    fn what_a_load_measured_serves_the_first_request_of_the_next() {
        let (dir, first, ids, state) = on_disk("speeds");
        let load = || Drive::new(vec![store_of(&dir, None)]);
        let there = || std::fs::read_dir(&dir).unwrap().flatten().any(|f| f.file_name().to_string_lossy().starts_with(".speed"));
        first.keep_speeds_aside();
        first.keep_speeds();
        assert!(!there(), "nothing was measured");
        reads_in(&first, MS(60_000));
        first.keep_speeds_aside();
        until(there);
        let next = load();
        assert_eq!(next.speed.expect(0, 1000), Some(MS(60_000)));
        assert!(!next.speed.unwritten.load(Relaxed));
        let (got, end) = all(&next, &ids, None);
        assert!(got == state && matches!(end, Some(Ok(()))), "{end:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A prompt without a file starts no thread that anybody waits for. The file another process writes
    /// serves the request behind the one that found none.
    #[test]
    fn a_prompt_without_a_file_waits_for_nothing() {
        let (dir, drive, ids, _) = on_disk("none");
        reads_in(&drive, FOREVER);
        let other: Vec<i32> = ids.iter().map(|i| i + 1).collect();
        for (ids, above) in [(&other[..], 0), (&ids[..], 512), (&ids[..512], 0)] {
            assert!(drive.look(0, ids, above, 512, &|| false).is_none() && drive.hanging.load(Relaxed) == 0);
        }
        until(|| !drive.aside.load(Relaxed));
        of_test(&dir, Some(SaveAt::Last)).1.write(&other[..513], [BLOCK as u64, 0], &mut Give(vec![3; BLOCK])).unwrap();
        assert!(drive.look(0, &other, 0, 512, &|| false).is_none());
        until(|| !drive.aside.load(Relaxed));
        assert_eq!(drive.look(0, &other, 0, 512, &|| false).unwrap().rows, 512);
        // cancelled at once
        assert!(drive.look(0, &ids, 0, 512, &|| true).is_none());
        until(|| drive.hanging.load(Relaxed) == 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
