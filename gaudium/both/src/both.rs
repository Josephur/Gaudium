//! Which language runs a part of the engine that is written in both (feature `rattle`): `GAUDIUM_RATTLE` is
//! `rattle` (as without it), `rust`, or `both`. `both` runs each call in both, compares the answers bit by bit,
//! gives the caller Rust's and keeps the times. A difference is written to standard error and ends a test or a debug build at once.
//! The line names the part, the number of the call and the size of the input, never the input or an answer: those
//! are the text of a request.
//!
//! A panic in Rattle parks its thread for good. On a thread that drives a card nobody would drain and close it any
//! more, so [`close_for_a_card`] shuts Rattle in this process before a card is taken: from then on `run` calls Rust,
//! says so once for each place in the source that still calls, and counts it in [`report`].
use std::collections::BTreeMap;
use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{Relaxed, SeqCst}};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Rust,
    Rattle,
    Both,
}

/// The parts that exist in both languages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Part {
    Json,
    Base64Encode,
    Base64Decode,
    SafetensorsHeader,
    Gguf,
    ModelSpec,
    Bounds,
    /// The decisions of `prefix_park`, `circuit_breaker` and `snapshot_hooks`.
    SafetyCore,
    /// Character classes, normal form, merges and the vocabulary files of a tokenizer.
    Tokenizer,
    /// Ranges, patterns and tries of a reply's grammar.
    Grammar,
    /// The text of a chat, and the `params.json` of NemoChonk.
    ModelText,
    /// The kind, the boxes and the frames of a video file.
    VideoContainer,
    /// The heads of media files: WAV, the image formats, and the words of a PDF file.
    Media,
    /// Chat templates and the replies of a model.
    ServerText,
    /// The sizes of what the lanes of a Direct load keep of their prompts.
    Retention,
}

const PARTS: [Part; 15] = [
    Part::Json, Part::Base64Encode, Part::Base64Decode, Part::SafetensorsHeader, Part::Gguf, Part::ModelSpec,
    Part::Bounds, Part::SafetyCore, Part::Tokenizer, Part::Grammar, Part::ModelText, Part::VideoContainer,
    Part::Media, Part::ServerText, Part::Retention,
];

#[derive(Default)]
struct Count {
    calls: AtomicU64,
    bytes: AtomicU64,
    rust_ns: AtomicU64,
    rattle_ns: AtomicU64,
    differ: AtomicU64,
}

static COUNTS: [Count; PARTS.len()] = [const {
    Count { calls: AtomicU64::new(0), bytes: AtomicU64::new(0), rust_ns: AtomicU64::new(0), rattle_ns: AtomicU64::new(0), differ: AtomicU64::new(0) }
}; PARTS.len()];

pub fn side() -> Side {
    static SIDE: OnceLock<Side> = OnceLock::new();
    *SIDE.get_or_init(|| match std::env::var("GAUDIUM_RATTLE").as_deref() {
        Err(_) | Ok("rattle") => Side::Rattle,
        Ok("rust") => Side::Rust,
        Ok("both") => Side::Both,
        Ok(other) => {
            eprintln!("GAUDIUM_RATTLE={other}: rust, rattle or both");
            std::process::exit(2);
        }
    })
}

/// Equal in every bit: two NaNs with the same bits are, 0.0 and -0.0 are not.
pub trait SameBits {
    fn same_bits(&self, other: &Self) -> bool;
}

/// Rattle runs no more in this process. Never taken back: a close that fails leaves the card to somebody else.
static CLOSED: AtomicBool = AtomicBool::new(false);
/// The calls that are in Rattle now. One that panicked stays in it.
static INSIDE: AtomicUsize = AtomicUsize::new(0);
/// The calls behind the close: how many from each place in the source.
static BEHIND: Mutex<BTreeMap<(Part, &str, u32), u64>> = Mutex::new(BTreeMap::new());
/// How long a call that is in Rattle may take to end. The largest inputs take a fraction of a second.
const LAST_CALLS: Duration = Duration::from_secs(10);

/// A call that may be in Rattle.
struct Inside;

impl Inside {
    // TODO(rusty-bends-overhaul): no call begins in Rattle once CLOSED is seen, and each that began is on the count
    // that `close_for_a_card` waits for.
    fn enter() -> Option<Self> {
        INSIDE.fetch_add(1, SeqCst);
        let inside = Self;
        (!CLOSED.load(SeqCst)).then_some(inside)
    }
}

impl Drop for Inside {
    fn drop(&mut self) {
        INSIDE.fetch_sub(1, SeqCst);
    }
}

/// Call before this process takes a card. Once it returns, no thread of the process is in Rattle or gets there, so no
/// panic there can keep the card. An error: the card must not be taken.
// TODO(rusty-bends-overhaul): Ok means that no call is in Rattle, none will be, and none has panicked.
pub fn close_for_a_card() -> Result<(), String> {
    CLOSED.store(true, SeqCst);
    let start = Instant::now();
    while INSIDE.load(SeqCst) > 0 {
        if panicked() {
            return Err("a panic ends this process: it takes no card".into());
        }
        if start.elapsed() > LAST_CALLS {
            return Err("a call in Rattle does not end: this process takes no card".into());
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    Ok(())
}

/// Whether [`close_for_a_card`] was called.
pub fn closed() -> bool {
    CLOSED.load(SeqCst)
}

fn panicked() -> bool {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    return crate::panic_guard::hit().is_some();
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    false
}

/// A call behind the close. Its first from each place is said.
fn behind(part: Part, from: &'static Location<'static>) {
    let mut places = BEHIND.lock().unwrap_or_else(|e| e.into_inner());
    let calls = places.entry((part, from.file(), from.line())).or_insert(0);
    *calls += 1;
    if *calls == 1 {
        eprintln!("gaudium: {part:?} for {}:{} runs in Rust and not in Rattle: this process holds a card", from.file(), from.line());
    }
}

/// The places in the source that called behind the close, each with its calls.
pub fn calls_behind_the_close() -> Vec<(String, u64)> {
    let places = BEHIND.lock().unwrap_or_else(|e| e.into_inner());
    places.iter().map(|((part, file, line), calls)| (format!("{part:?} for {file}:{line}"), *calls)).collect()
}

#[cfg(feature = "rattle-trial")]
static PANICS: AtomicUsize = AtomicUsize::new(usize::MAX);

/// From now on every call of `part` in Rattle panics there, for tests.
#[cfg(feature = "rattle-trial")]
pub fn panic_in(part: Part) {
    PANICS.store(part as usize, SeqCst);
}

/// The answer to one call of `part` on `bytes` bytes of input, by the language that is asked for.
// TODO(rusty-bends-overhaul): in every mode the caller gets the answer of one language alone, and with `both` Rust's.
#[inline]
#[track_caller]
pub fn run<T: SameBits>(part: Part, bytes: usize, rust: impl Fn() -> T, rattle: impl Fn() -> T) -> T {
    let side = side();
    if side == Side::Rust {
        return rust();
    }
    let Some(_inside) = Inside::enter() else {
        behind(part, Location::caller());
        return rust();
    };
    #[cfg(feature = "rattle-trial")]
    if PANICS.load(SeqCst) == part as usize {
        crate::trial_panic(0);
    }
    match side {
        Side::Rust => rust(),
        Side::Rattle => rattle(),
        Side::Both => compare(part, bytes, rust, rattle).0,
    }
}

/// Both answers, compared and timed. The two take turns at going first, since the second finds the input in the cache.
pub fn compare<T: SameBits>(part: Part, bytes: usize, rust: impl Fn() -> T, rattle: impl Fn() -> T) -> (T, bool) {
    let count = &COUNTS[part as usize];
    let timed = |f: &dyn Fn() -> T, ns: &AtomicU64| {
        let start = Instant::now();
        let answer = f();
        ns.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        answer
    };
    let call = count.calls.fetch_add(1, Relaxed);
    let (a, b) = if call % 2 == 0 {
        let a = timed(&rust, &count.rust_ns);
        (a, timed(&rattle, &count.rattle_ns))
    } else {
        let b = timed(&rattle, &count.rattle_ns);
        (timed(&rust, &count.rust_ns), b)
    };
    count.bytes.fetch_add(bytes as u64, Relaxed);
    let same = a.same_bits(&b);
    if !same {
        count.differ.fetch_add(1, Relaxed);
        eprintln!("gaudium: {}", difference(part, call, bytes));
        if cfg!(any(test, debug_assertions)) {
            panic!("{}", difference(part, call, bytes));
        }
    }
    (a, same)
}

/// What is written of a difference. It is made of these three alone, so that no text of a request gets into a log.
// TODO(rusty-bends-overhaul): neither the input of a call nor an answer reaches a log.
fn difference(part: Part, call: u64, bytes: usize) -> String {
    format!("Rust and Rattle differ in {part:?}, call {call}, {bytes} bytes of input")
}

/// One line for each part that ran in both: calls, bytes, time on each side, answers that differ. Then one for each
/// place that called while the process held a card.
pub fn report() -> String {
    let mut out = String::new();
    for part in PARTS {
        let c = &COUNTS[part as usize];
        let [calls, bytes, rust, rattle, differ] = [&c.calls, &c.bytes, &c.rust_ns, &c.rattle_ns, &c.differ].map(|v| v.load(Relaxed));
        if calls > 0 {
            let ratio = rattle as f64 / rust.max(1) as f64;
            out += &format!("{part:?}: {calls} calls, {bytes} bytes, Rust {:.3} ms, Rattle {:.3} ms ({ratio:.2}), {differ} differ\n", rust as f64 / 1e6, rattle as f64 / 1e6);
        }
    }
    for (place, calls) in calls_behind_the_close() {
        out += &format!("with a card, in Rust alone: {place}, {calls} calls\n");
    }
    out
}

/// A fixed sequence of numbers that look random.
pub struct Dice(pub u64);

impl Dice {
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let v = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        v ^ (v >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

/// Prints a row of a table: the best of many turns of each language, which take turns.
pub fn race(name: &str, bytes: usize, mut rust: impl FnMut(), mut rattle: impl FnMut()) {
    let (start, mut best) = (Instant::now(), [f64::MAX; 2]);
    let turn = |f: &mut dyn FnMut(), calls: u32| {
        let t = Instant::now();
        (0..calls).for_each(|_| f());
        t.elapsed().as_nanos() as f64 / calls as f64
    };
    let calls = (200_000.0 / turn(&mut rust, 1).max(1.0)).clamp(1.0, 20_000.0) as u32;
    let mut turns = 0;
    while turns < 15 || (start.elapsed().as_millis() < 400 && turns < 400) {
        best[0] = best[0].min(turn(&mut rust, calls));
        best[1] = best[1].min(turn(&mut rattle, calls));
        turns += 1;
    }
    let per = |ns: f64| if ns < 1e4 { format!("{ns:.0} ns") } else { format!("{:.3} ms", ns / 1e6) };
    println!("| {name} | {bytes} | {} | {} | {:.2} |", per(best[0]), per(best[1]), best[1] / best[0]);
}

/// An answer without floats: the same if it is equal.
pub struct Same<T>(pub T);

impl<T: PartialEq> SameBits for Same<T> {
    fn same_bits(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

/// For types whose `==` looks at every bit: no float is in them. A crate above names its own types; those of others are
/// in the list here.
#[macro_export]
macro_rules! same_bits_by_eq {
    ($($t:ty),* $(,)?) => {
        $(impl $crate::both::SameBits for $t {
            fn same_bits(&self, other: &Self) -> bool {
                self == other
            }
        })*
    };
}

same_bits_by_eq!(u8, usize, (), std::ops::Range<usize>, Vec<u32>, (u8, usize));

impl SameBits for String {
    fn same_bits(&self, other: &Self) -> bool {
        self == other
    }
}

impl SameBits for Vec<u8> {
    fn same_bits(&self, other: &Self) -> bool {
        self == other
    }
}

impl<T: SameBits> SameBits for Option<T> {
    fn same_bits(&self, other: &Self) -> bool {
        match (self, other) {
            (Some(a), Some(b)) => a.same_bits(b),
            (None, None) => true,
            _ => false,
        }
    }
}

impl SameBits for bool {
    fn same_bits(&self, other: &Self) -> bool {
        self == other
    }
}

impl SameBits for u64 {
    fn same_bits(&self, other: &Self) -> bool {
        self == other
    }
}

impl<T: SameBits, E: PartialEq> SameBits for Result<T, E> {
    fn same_bits(&self, other: &Self) -> bool {
        match (self, other) {
            (Ok(a), Ok(b)) => a.same_bits(b),
            (Err(a), Err(b)) => a == b,
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_difference_is_seen_counted_and_never_reaches_the_caller() {
        let made = std::panic::catch_unwind(|| compare(Part::ModelSpec, 1, || "a".to_string(), || "b".to_string()));
        let said = made.unwrap_err();
        assert_eq!(said.downcast_ref::<String>().unwrap(), "Rust and Rattle differ in ModelSpec, call 0, 1 bytes of input");
        let (answer, same) = compare(Part::ModelSpec, 3, || Some("a".to_string()), || Some("a".to_string()));
        assert!(same && answer.as_deref() == Some("a"));
        let r = report();
        assert!(r.contains("ModelSpec: 2 calls, 4 bytes") && r.contains("1 differ"), "{r}");
        assert!(!Ok::<_, u8>("a".to_string()).same_bits(&Err(1)) && !Some(vec![1u8]).same_bits(&None));
    }
}
