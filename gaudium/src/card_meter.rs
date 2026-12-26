//! What the card itself counted while a request ran: the bytes its memory moved and how much of
//! the time its engines worked.
//!
//! A Gaudi 2 has a counting unit beside every memory controller and every engine. They count once
//! the driver has put the card in debug mode (`DRM_IOCTL_HL_DEBUG`), and only for the process that
//! opened the card, on the handle it opened: this reads the counters of its own card and of no
//! other. Counting runs beside the engines and changes nothing they do. Starting a unit takes the
//! host about 35 us and reading it about 50 us (measured), so only two of the memory's units count,
//! and they are read about once a second.
//!
//! [`Meter`] turns the reports an engine makes anyway (a request begins, prompt rows are read, a
//! step ends, the request ends) into windows that hold only that request's work. A card, a driver
//! or a process that cannot count leaves a reason in place of the numbers.

use std::ffi::{c_int, c_ulong};
use std::os::fd::RawFd;
use std::time::{Duration, Instant};

/// Age of a request's first window when it is read, so that a short reply shows a number too.
const FIRST: Duration = Duration::from_millis(100);
/// Age of every later one.
const NEXT: Duration = Duration::from_secs(1);
/// Within this time no count can run over: it has 32 bits, and at the memory's full speed of 2,450
/// GB/s each of the twelve controllers serves 2^32 requests in 21.5 s. (A unit has a flag for it,
/// which the driver returns with the counts, but nothing takes it down again before the card is
/// reset: the driver writes 0 to the register that only puts flags up. Measured: on a card where a
/// count had once run over, every unit still showed it after counts of 0.)
const WHOLE: Duration = Duration::from_secs(20);

/// The counting units that are read, each of one memory controller (the twelve are 101 to 112, two
/// for each of the six stacks). The controllers share the traffic evenly: with replies of Qwen3.8,
/// Gemma E4B, Glimmer and Qwen4, any two of them gave the bytes of all twelve within 1.3 % in every
/// 0.2 s, and these two within 0.5 % (measured).
const MEMORY: [u32; 2] = [102, 112];
const CONTROLLERS: usize = 12;
/// Events of a memory controller, of which a unit counts up to six at once. A request either opens
/// a page or finds it open, so the two of a direction together are its requests, each of
/// [`REQUEST`] bytes (measured with copies of known size between host and card, within 0.1 %).
const READS: [u64; 2] = [76, 54];
const WRITES: [u64; 2] = [75, 61];
const REQUEST: f64 = 1024.0;

unsafe extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}
const DEBUG: c_ulong = 0xC028_6445;
const OP_COUNT: u32 = 5;
const OP_MODE: u32 = 7;
/// `struct hl_debug_args` of the driver's interface.
#[repr(C)]
#[derive(Default)]
struct Args {
    input: u64,
    output: u64,
    input_bytes: u32,
    output_bytes: u32,
    op: u32,
    unit: u32,
    enable: u32,
    context: u32,
}

/// `struct hl_debug_params_spmu`.
#[repr(C)]
#[derive(Default)]
struct Events {
    event: [u64; 10],
    count: u32,
    unused: [u32; 3],
}

/// Whether a descriptor's target is a card itself, not its control node.
pub(crate) fn is_card(target: &str) -> bool {
    let n = target.strip_prefix("/dev/accel/accel").or_else(|| target.strip_prefix("/dev/hl"));
    n.is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// What descriptor `fd` of process `pid` refers to.
pub(crate) fn target(pid: &str, fd: RawFd) -> Option<String> {
    std::fs::read_link(format!("/proc/{pid}/fd/{fd}")).ok()?.into_os_string().into_string().ok()
}

/// The descriptors that process `pid` has on a card, with what each refers to.
pub(crate) fn handles(pid: &str) -> std::io::Result<Vec<(RawFd, String)>> {
    let dir = std::fs::read_dir(format!("/proc/{pid}/fd"))?;
    let fds = dir.filter_map(|e| e.ok()?.file_name().to_str()?.parse::<RawFd>().ok());
    Ok(fds.filter_map(|fd| Some((fd, target(pid, fd)?))).filter(|(_, t)| is_card(t)).collect())
}

/// The PCI address of the one card this process has open.
pub(crate) fn this_card() -> Option<String> {
    let found = handles("self").ok()?;
    let [(_, name)] = found.as_slice() else { return None };
    let device = std::fs::canonicalize(format!("/sys/class/accel/{}/device", name.rsplit('/').next()?)).ok()?;
    Some(device.file_name()?.to_str()?.into())
}

/// What starts and reads counting units.
pub(crate) trait Units {
    fn start(&self, unit: u32, events: &[u64]) -> Result<(), String>;
    /// How often each event happened since the start, in 32 bits.
    fn stop(&self, unit: u32, events: usize) -> Result<Vec<u64>, String>;
}

/// The card this process has open, in debug mode until this is dropped.
pub(crate) struct Card {
    fd: RawFd,
    name: String,
}

impl Card {
    // TODO(rusty-bends-overhaul): the handle is one this process opened on a card, and the only one.
    fn open() -> Result<Self, String> {
        let mut found = handles("self").map_err(|e| format!("the card's handle: {e}"))?;
        let (Some((fd, name)), true) = (found.pop(), found.is_empty()) else {
            return Err("this process does not have one card open".into());
        };
        let card = Self { fd, name };
        card.call(Args { op: OP_MODE, enable: 1, ..Default::default() }).map_err(|e| format!("the driver does not let the card count: {e}"))?;
        Ok(card)
    }

    // TODO(rusty-bends-overhaul): no request reaches a descriptor that is no longer this card: the
    // session that opened it may have closed it, and its number may be another file's by now.
    fn call(&self, mut args: Args) -> Result<(), String> {
        if target("self", self.fd).as_ref() != Some(&self.name) {
            return Err("the card was closed".into());
        }
        // SAFETY: `args` and the buffers its callers point it at live past the call, with the sizes
        // it states.
        match unsafe { ioctl(self.fd, DEBUG, &mut args as *mut Args) } {
            0 => Ok(()),
            _ => Err(std::io::Error::last_os_error().to_string()),
        }
    }
}

impl Drop for Card {
    fn drop(&mut self) {
        let _ = self.call(Args { op: OP_MODE, ..Default::default() });
    }
}

impl Units for Card {
    fn start(&self, unit: u32, events: &[u64]) -> Result<(), String> {
        let mut e = Events { count: events.len() as u32, ..Default::default() };
        e.event[..events.len()].copy_from_slice(events);
        let input_bytes = size_of::<Events>() as u32;
        self.call(Args { input: &e as *const Events as u64, input_bytes, op: OP_COUNT, unit, enable: 1, ..Default::default() })
    }

    fn stop(&self, unit: u32, events: usize) -> Result<Vec<u64>, String> {
        // behind the counts: which of them ever ran over (see `WHOLE`), and the unit's cycles
        let mut out = vec![0u64; events + 2];
        let output_bytes = size_of_val(&out[..]) as u32;
        self.call(Args { output: out.as_mut_ptr() as u64, output_bytes, op: OP_COUNT, unit, ..Default::default() })?;
        out.truncate(events);
        Ok(out)
    }
}

/// What the card did in a stretch of a request.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Counted {
    pub secs: f64,
    /// Bytes of its memory.
    pub read: f64,
    pub written: f64,
    /// Decode steps that ended and prompt tiles that were read meanwhile.
    pub steps: u64,
    pub tiles: u64,
}

impl Counted {
    pub fn bytes(&self) -> f64 {
        self.read + self.written
    }

    pub fn add(&mut self, other: &Self) {
        self.secs += other.secs;
        self.read += other.read;
        self.written += other.written;
        self.steps += other.steps;
        self.tiles += other.tiles;
    }
}

/// What an engine reports of its work anyway.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Report {
    /// A request begins on an idle card.
    Begin,
    /// Prompt rows were read.
    Tile,
    /// The first token is out: decoding begins.
    First,
    /// A decode step ended.
    Step,
    /// No request is left.
    End,
}

struct Window {
    since: Instant,
    steps: u64,
    tiles: u64,
    due: Duration,
}

/// Counts what the card does for its requests, on the thread that runs them.
pub(crate) struct Meter<U = Card> {
    open: fn() -> Result<U, String>,
    units: Option<U>,
    refused: Option<String>,
    window: Option<Window>,
}

impl Meter {
    pub fn of_this_card() -> Self {
        Self::new(Card::open)
    }
}

impl<U: Units> Meter<U> {
    fn new(open: fn() -> Result<U, String>) -> Self {
        Self { open, units: None, refused: None, window: None }
    }

    /// Why the newest window has no count, if it has none.
    pub fn refused(&self) -> Option<&str> {
        self.refused.as_deref()
    }

    /// Takes a report, and returns the window it closed.
    // TODO(rusty-bends-overhaul): a window holds the work of one busy spell of the card between two
    // reports, is returned once, and never with a count that ran over; one that is not returned
    // leaves a reason.
    pub fn at(&mut self, report: Report) -> Option<Counted> {
        if report == Report::Begin {
            // (a window that a failed request left open is nobody's, and so is why it has no count)
            self.close();
            self.refused = None;
            self.start(FIRST);
            return None;
        }
        let w = self.window.as_mut()?;
        w.steps += u64::from(report == Report::Step);
        w.tiles += u64::from(report == Report::Tile);
        let next = match report {
            Report::First => Some(FIRST),
            Report::End => None,
            _ if w.since.elapsed() < w.due => return None,
            _ => Some(NEXT),
        };
        let done = self.close();
        if let Some(due) = next {
            self.start(due);
        }
        done
    }

    fn start(&mut self, due: Duration) {
        let run = |u: &U| MEMORY.into_iter().try_for_each(|unit| u.start(unit, &[READS, WRITES].concat()));
        let units = match self.units.take() {
            Some(u) => Ok(u),
            None => (self.open)(),
        };
        match units.and_then(|u| run(&u).map(|()| u)) {
            Ok(u) => {
                self.units = Some(u);
                self.window = Some(Window { since: Instant::now(), steps: 0, tiles: 0, due });
            }
            Err(why) => self.refused = Some(why),
        }
    }

    fn close(&mut self) -> Option<Counted> {
        let (w, u) = (self.window.take()?, self.units.as_ref()?);
        let age = w.since.elapsed();
        let mut sum = [0u64; 4];
        for unit in MEMORY {
            match u.stop(unit, sum.len()) {
                Ok(n) => sum.iter_mut().zip(n).for_each(|(s, n)| *s += n),
                Err(why) => {
                    (self.units, self.refused) = (None, Some(why));
                    return None;
                }
            }
        }
        let secs = age.as_secs_f64();
        self.refused = (age > WHOLE).then(|| format!("the engine was at one step for {secs:.0} s, and the card's counters may run over after {} s", WHOLE.as_secs()));
        let bytes = |n: &[u64]| n.iter().sum::<u64>() as f64 * REQUEST * (CONTROLLERS / MEMORY.len()) as f64;
        self.refused.is_none().then(|| Counted { secs, read: bytes(&sum[..2]), written: bytes(&sum[2..]), steps: w.steps, tiles: w.tiles })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::thread::sleep;

    thread_local! {
        /// The units that count, the counts each returns, and whether the driver refuses.
        static FAKE: RefCell<(Vec<u32>, Vec<u64>, bool)> = const { RefCell::new((Vec::new(), Vec::new(), false)) };
    }

    struct Fake;

    impl Units for Fake {
        fn start(&self, unit: u32, events: &[u64]) -> Result<(), String> {
            assert!(events.len() <= 6);
            FAKE.with_borrow_mut(|f| {
                assert!(!f.0.contains(&unit), "unit {unit} counts already");
                f.0.push(unit);
                if f.2 { Err("no".into()) } else { Ok(()) }
            })
        }
        fn stop(&self, unit: u32, events: usize) -> Result<Vec<u64>, String> {
            FAKE.with_borrow_mut(|f| {
                let at = f.0.iter().position(|&u| u == unit).expect("a unit that counts");
                f.0.remove(at);
                assert_eq!(f.1.len(), events);
                Ok(f.1.clone())
            })
        }
    }

    fn meter() -> Meter<Fake> {
        FAKE.set((Vec::new(), vec![1, 2, 3, 4], false));
        Meter::new(|| Ok(Fake))
    }

    fn running() -> usize {
        FAKE.with_borrow(|f| f.0.len())
    }

    #[test]
    fn a_window_holds_the_work_between_two_reports_and_ends_with_the_request() {
        let mut m = meter();
        assert_eq!(m.at(Report::Step), None, "nothing is counted between requests");
        assert_eq!((m.at(Report::Begin), running()), (None, 2));
        assert_eq!(m.at(Report::Tile), None);
        // the first token closes the prompt's window whatever its age
        let prompt = m.at(Report::First).unwrap();
        assert_eq!((prompt.tiles, prompt.steps, running()), (1, 0, 2));
        assert_eq!((prompt.read, prompt.written), (12.0 * 3.0 * 1024.0, 12.0 * 7.0 * 1024.0));
        assert_eq!(m.at(Report::Step), None);
        sleep(FIRST);
        let first = m.at(Report::Step).unwrap();
        assert!(first.steps == 2 && first.secs >= FIRST.as_secs_f64());
        // the ones behind it are longer
        sleep(FIRST);
        assert_eq!(m.at(Report::Step), None);
        let last = m.at(Report::End).unwrap();
        assert_eq!((last.steps, running()), (1, 0));
        assert_eq!((m.at(Report::End), m.at(Report::Step)), (None, None));
        let mut all = first;
        all.add(&last);
        assert_eq!((all.steps, all.bytes()), (3, 2.0 * 12.0 * 10.0 * 1024.0));
    }

    #[test]
    fn a_request_that_failed_leaves_its_window_to_nobody() {
        let mut m = meter();
        m.at(Report::Begin);
        assert_eq!((m.at(Report::Begin), running()), (None, 2));
        assert_eq!(m.at(Report::First).unwrap().tiles, 0);
    }

    #[test]
    fn a_window_whose_count_may_have_run_over_is_no_count_and_says_so() {
        // the bound: what a controller serves at the memory's full speed fits a count
        let most = crate::live_profile::HBM_PEAK_GBPS * 1e9 / CONTROLLERS as f64 / REQUEST * WHOLE.as_secs_f64();
        assert!(most < 2f64.powi(32) && NEXT < WHOLE);
        let mut m = meter();
        m.at(Report::Begin);
        m.window.as_mut().unwrap().since -= WHOLE;
        assert_eq!((m.at(Report::First), running()), (None, 2));
        assert!(m.refused().unwrap().contains("may run over after 20 s"), "{:?}", m.refused());
        // the next one counts again
        assert_eq!(m.at(Report::Step), None);
        assert!(m.refused().is_some(), "still the newest word");
        assert_eq!((m.at(Report::End).unwrap().steps, m.refused()), (1, None));
        // one that a failed request left open says nothing about the next request
        m.at(Report::Begin);
        m.window.as_mut().unwrap().since -= WHOLE;
        assert_eq!((m.at(Report::Begin), m.refused(), running()), (None, None, 2));
    }

    #[test]
    fn a_card_that_does_not_count_says_why_until_it_does() {
        let mut m = meter();
        FAKE.with_borrow_mut(|f| f.2 = true);
        m.at(Report::Begin);
        assert_eq!((m.at(Report::First), m.at(Report::End), m.refused()), (None, None, Some("no")));
        FAKE.set((Vec::new(), vec![0; 4], false));
        m.at(Report::Begin);
        assert_eq!((m.at(Report::End).map(|c| c.bytes()), m.refused()), (Some(0.0), None));
        let mut none = Meter::<Fake>::new(|| Err("this process does not have one card open".into()));
        none.at(Report::Begin);
        assert!(none.refused().unwrap().contains("one card"));
    }

    #[test]
    fn only_an_open_card_is_counted() {
        for (name, card) in [("/dev/accel/accel0", true), ("/dev/hl12", true), ("/dev/accel/accel_controlD0", false), ("/dev/accel/accel", false), ("/dev/null", false)] {
            assert_eq!(is_card(name), card, "{name}");
        }
        // (a test runs on no card)
        assert!(Card::open().is_err());
        // a descriptor that is another file by now is never asked
        let file = std::fs::File::open("/dev/null").unwrap();
        let gone = Card { fd: std::os::fd::AsRawFd::as_raw_fd(&file), name: "/dev/accel/accel0".into() };
        assert_eq!(gone.start(101, &READS).unwrap_err(), "the card was closed");
    }

    #[test]
    fn the_driver_gets_the_sizes_it_checks() {
        assert_eq!((size_of::<Args>(), size_of::<Events>()), (40, 96));
    }
}
