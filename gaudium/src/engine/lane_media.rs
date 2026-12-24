//! The images or audio clips of the requests of one lane, for every family whose lanes read them.
//!
//! Encoding takes the card for as long as many decode steps, so a lane encodes one run of them at a
//! time, just before the tile that holds rows of its first, and the other lanes have their turn between
//! two. An encoder on the host takes longer and works beside the card ([`EncoderThread`]). A
//! conversation sends its earlier ones again with every turn: they keep their rows from one request of
//! the lane to its next.
use super::direct_image::ImageLimits;
use super::direct_lanes::Refused;
use crate::vision::{PreparedImage, VisionReport, VisionSpec};
use std::ops::Range;
use std::sync::{
    atomic::{AtomicBool, Ordering::Relaxed},
    mpsc::{channel, Receiver, RecvTimeoutError, Sender},
    Arc, Weak,
};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// An encoder's soft tokens: BF16 rows as wide as the decoder's.
pub(super) type Rows = Arc<Vec<u16>>;

/// Why inputs get no rows: the request's own fault, or a device failure that ends the engine.
#[derive(Debug)]
pub(crate) enum Fault {
    Request(String),
    Device(String),
}

impl From<String> for Fault {
    fn from(e: String) -> Self {
        Fault::Request(e)
    }
}

impl Fault {
    /// As the engine of several lanes reports it: a request's own fault ends that request alone.
    pub(super) fn of_lane(self) -> Box<dyn std::error::Error> {
        match self {
            Fault::Request(why) => Refused(why).into(),
            Fault::Device(why) => format!("Direct encoder: {why}").into(),
        }
    }
}

/// What an encoder has of the inputs it was offered: rows of the first of them, at least of one, and the
/// milliseconds they took.
pub(super) enum Encoded {
    /// The card just made them: the lane's turn is over.
    Ran(Vec<Vec<u16>>, f64),
    /// They were made beside the card: the lane goes on with its turn.
    Came(Vec<Vec<u16>>, f64),
    /// None yet: it works beside the card, and the lane waits.
    Later,
}

pub(super) struct LaneMedia<T> {
    /// Those of the request the lane admits next.
    next: Vec<Arc<T>>,
    /// Those of the last request that had some, each with its rows once they are encoded.
    held: Vec<(Arc<T>, Option<Rows>)>,
    /// The first row and the rows of each in the prompt; empty for a request without any.
    runs: Vec<(usize, usize)>,
    /// The row its first tile starts at (`None`: none was read yet).
    from: Option<usize>,
    /// How many the encoder ran for.
    encoded: usize,
    encode_ms: f64,
}

impl<T> Default for LaneMedia<T> {
    fn default() -> Self {
        Self { next: Vec::new(), held: Vec::new(), runs: Vec::new(), from: None, encoded: 0, encode_ms: 0.0 }
    }
}

impl<T: PartialEq> LaneMedia<T> {
    /// What the request that the lane admits next holds, in prompt order.
    pub(super) fn bring(&mut self, next: Vec<T>) {
        self.next = next.into_iter().map(Arc::new).collect();
    }

    /// What [`Self::begin`] is to place.
    pub(super) fn brought(&self) -> &[Arc<T>] {
        &self.next
    }

    /// The lane admits that request: `place` finds the rows of what it holds in the prompt. A failed
    /// one leaves a request without any.
    // TODO(rusty-bends-overhaul): run i is that of input i, and an input has rows only if it equals
    // one they were encoded from.
    pub(super) fn begin<E>(&mut self, place: impl FnOnce(&[Arc<T>]) -> Result<Vec<(usize, usize)>, E>) -> Result<(), E> {
        (self.from, self.encoded, self.encode_ms) = (None, 0, 0.0);
        self.runs.clear();
        let new = std::mem::take(&mut self.next);
        let runs = place(&new)?;
        if new.is_empty() {
            return Ok(());
        }
        debug_assert_eq!(runs.len(), new.len());
        let mut held = Vec::with_capacity(new.len());
        for x in new {
            let rows = self.held.iter().find(|(h, _)| *h == x).and_then(|(_, rows)| rows.clone());
            held.push((x, rows));
        }
        (self.held, self.runs) = (held, runs);
        Ok(())
    }

    /// Has those encoded that have rows in `at` of the prompt and none yet, up to the first that takes
    /// the card or is not ready. Returns whether there was such a one: the lane's turn ends with it.
    /// `encode` is offered the ones behind them too, which it may do along with them.
    // TODO(rusty-bends-overhaul): behind a `false`, every input with a row in `at` has its rows.
    pub(super) fn encode_next<E>(&mut self, at: Range<usize>, mut encode: impl FnMut(&[Arc<T>]) -> Result<Encoded, E>) -> Result<bool, E> {
        self.from.get_or_insert(at.start);
        loop {
            // (one that the request shows twice is encoded once)
            let mut next: Vec<usize> = Vec::new();
            for (i, (&(first, n), (x, rows))) in self.runs.iter().zip(&self.held).enumerate() {
                if rows.is_none() && at.start < first + n && !next.iter().any(|&j| self.held[j].0 == *x) {
                    next.push(i);
                }
            }
            if next.first().is_none_or(|&i| self.runs[i].0 >= at.end) {
                return Ok(false);
            }
            let offered: Vec<Arc<T>> = next.iter().map(|&i| self.held[i].0.clone()).collect();
            let (made, ms, ran) = match encode(&offered)? {
                Encoded::Ran(made, ms) => (made, ms, true),
                Encoded::Came(made, ms) => (made, ms, false),
                Encoded::Later => return Ok(true),
            };
            debug_assert!((1..=offered.len()).contains(&made.len()));
            self.encode_ms += ms;
            self.encoded += made.len();
            for (x, made) in offered.iter().zip(made) {
                let rows = Arc::new(made);
                self.held.iter_mut().filter(|(h, r)| r.is_none() && h == x).for_each(|(_, r)| *r = Some(rows.clone()));
            }
            if ran {
                return Ok(true);
            }
        }
    }

    /// The request's inputs with their places in the prompt, and their rows once they have some.
    pub(super) fn placed(&self) -> impl Iterator<Item = ((usize, usize), &T, Option<&Rows>)> {
        self.runs.iter().zip(&self.held).map(|(&run, (x, rows))| (run, &**x, rows.as_ref()))
    }

    /// The rows in `at` of the prompt that inputs take the place of, each counted from the start of `at`
    /// and with its `width` values.
    // TODO(rusty-bends-overhaul): a row of the prompt gets the row of the input that covers it, at its
    // place in that input, and every input with a row in `at` has been encoded.
    pub(super) fn rows_in(&self, at: Range<usize>, width: usize) -> Result<Vec<(u32, &[u16])>, String> {
        let mut out = Vec::new();
        for ((first, n), _, rows) in self.placed() {
            let part = first.max(at.start)..(first + n).min(at.end);
            if part.is_empty() {
                continue;
            }
            let rows = rows.filter(|r| r.len() == n * width).ok_or_else(|| format!("the input at row {first} has not the {n} rows it takes there"))?;
            out.extend(part.map(|row| ((row - at.start) as u32, &rows[(row - first) * width..][..width])));
        }
        Ok(out)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// How many of the request's inputs the encoder did not run for: they kept their rows, are the same
    /// as another one, or lie in rows of the prompt that the lane took over.
    // TODO(rusty-bends-overhaul): of a prompt that was read to its end these and the encoded ones are all.
    pub(super) fn reused(&self) -> usize {
        let there = |(&(first, n), (_, rows)): &(&(usize, usize), &(Arc<T>, Option<Rows>))| rows.is_some() || self.from.is_some_and(|from| first + n <= from);
        self.runs.iter().zip(&self.held).filter(there).count() - self.encoded
    }

    /// How long the encoder ran for the request, in milliseconds.
    pub(super) fn encode_ms(&self) -> f64 {
        self.encode_ms
    }
}

impl LaneMedia<PreparedImage> {
    /// What the lane's encoder did for the request (`None`: it has no images).
    pub(super) fn report(&self) -> Option<VisionReport> {
        (!self.is_empty()).then(|| VisionReport::of(self.placed().map(|(_, im, _)| im), self.reused(), self.encode_ms))
    }
}

/// Where a load with several lanes encodes what their requests hold.
pub(super) enum LaneEncoder<T> {
    /// On the card, between two turns of the lanes, by the load's family.
    Card,
    /// On the host, beside the card.
    Host(EncoderThread<T>),
}

/// What the requests of a load's lanes hold, and where it is encoded.
pub(super) struct LaneInputs<T> {
    encoder: LaneEncoder<T>,
    lanes: Vec<LaneMedia<T>>,
}

impl<T: PartialEq + Send + Sync + 'static> LaneInputs<T> {
    pub(super) fn new(lanes: usize, encoder: LaneEncoder<T>) -> Self {
        Self { encoder, lanes: (0..lanes).map(|_| LaneMedia::default()).collect() }
    }

    pub(super) fn lane(&self, lane: usize) -> &LaneMedia<T> {
        &self.lanes[lane]
    }

    /// See [`LaneMedia::brought`].
    pub(super) fn brought(&self, lane: usize) -> &[Arc<T>] {
        self.lanes[lane].brought()
    }

    /// See [`LaneMedia::bring`].
    pub(super) fn bring(&mut self, lane: usize, next: Vec<T>) {
        if let Some(own) = self.lanes.get_mut(lane) {
            own.bring(next);
        }
    }

    /// See [`LaneMedia::begin`].
    pub(super) fn begin<E>(&mut self, lane: usize, place: impl FnOnce(&[Arc<T>]) -> Result<Vec<(usize, usize)>, E>) -> Result<(), E> {
        self.lanes[lane].begin(place)
    }

    /// Has what rows `at` of lane `lane`'s prompt need encoded ([`LaneMedia::encode_next`]). `card` runs
    /// the encoder on the card for the first ones it is given, one run of it.
    pub(super) fn prepare(&mut self, lane: usize, at: Range<usize>, mut card: impl FnMut(&[Arc<T>]) -> Result<Vec<Vec<u16>>, Fault>) -> Result<bool, Fault> {
        let Self { encoder, lanes } = self;
        lanes[lane].encode_next(at, |inputs| match encoder {
            LaneEncoder::Card => {
                let started = Instant::now();
                Ok(Encoded::Ran(card(inputs)?, started.elapsed().as_secs_f64() * 1e3))
            }
            LaneEncoder::Host(thread) => Ok(thread.rows(lane, inputs.first().ok_or_else(|| Fault::Request("no input".into()))?)?),
        })
    }

    /// Whether lane `lane` waits for an encoder beside the card ([`EncoderThread::waits`]).
    pub(super) fn waits(&mut self, lane: usize, up_to: Duration) -> bool {
        match &mut self.encoder {
            LaneEncoder::Card => false,
            LaneEncoder::Host(thread) => thread.waits(lane, up_to),
        }
    }

    /// Lane `lane`'s request ended.
    pub(super) fn forget(&mut self, lane: usize) {
        if let LaneEncoder::Host(thread) = &mut self.encoder {
            thread.forget(lane);
        }
    }

    /// Every lane's request ended.
    pub(super) fn clear(&mut self) {
        (0..self.lanes.len()).for_each(|lane| self.forget(lane));
    }
}

/// The image input of a load with several lanes, as its worker asks for it.
pub(super) struct LaneImages {
    pub(super) spec: VisionSpec,
    pub(super) limits: ImageLimits,
    pub(super) inputs: LaneInputs<PreparedImage>,
}

/// The rows of one input and how many milliseconds they took, or why it has none.
type Made = Result<(Vec<u16>, f64), String>;

/// An encoder on the host, for the lanes of a load. It has a thread of its own and takes one input at a
/// time, in the order the lanes asked, so the card goes on with the other lanes meanwhile.
pub(super) struct EncoderThread<T> {
    jobs: Option<Sender<Job<T>>>,
    made: Receiver<(u64, Made)>,
    /// What each lane asked for and has not taken yet.
    lanes: Vec<Option<Asked<T>>>,
    /// Inputs asked for so far.
    asked: u64,
    thread: Option<JoinHandle<()>>,
}

struct Job<T> {
    id: u64,
    /// (its lane holds the input: one that a lane gave up takes no memory while it is in the queue)
    input: Weak<T>,
    stop: Arc<AtomicBool>,
}

struct Asked<T> {
    id: u64,
    input: Arc<T>,
    stop: Arc<AtomicBool>,
    made: Option<Made>,
}

impl<T: Send + Sync + 'static> EncoderThread<T> {
    /// `encode` looks at its second argument while it works, and gives up when that is true.
    pub(super) fn start(
        lanes: usize,
        mut encode: impl FnMut(&T, &(dyn Fn() -> bool + Sync)) -> Result<Vec<u16>, String> + Send + 'static,
    ) -> Result<Self, String> {
        let ((jobs, todo), (done, made)) = (channel::<Job<T>>(), channel());
        let work = move || {
            for Job { id, input, stop } in todo {
                let stopped = || stop.load(Relaxed);
                let Some(input) = input.upgrade().filter(|_| !stopped()) else { continue };
                let started = Instant::now();
                let rows = encode(&input, &stopped).map(|rows| (rows, started.elapsed().as_secs_f64() * 1e3));
                drop(input);
                if done.send((id, rows)).is_err() {
                    return;
                }
            }
        };
        let thread = std::thread::Builder::new().name("host encoder".into()).spawn(work).map_err(|e| format!("host encoder thread: {e}"))?;
        Ok(Self { jobs: Some(jobs), made, lanes: (0..lanes).map(|_| None).collect(), asked: 0, thread: Some(thread) })
    }

    /// What there is of the rows of `input` for lane `lane`: the first time it is asked for, its place
    /// behind what the others asked for.
    // TODO(rusty-bends-overhaul): the rows a lane gets are those of the input it asks for.
    pub(super) fn rows(&mut self, lane: usize, input: &Arc<T>) -> Result<Encoded, String> {
        let ended = || "the image encoder on the host has ended".to_string();
        if !self.lanes[lane].as_ref().is_some_and(|a| Arc::ptr_eq(&a.input, input)) {
            self.forget(lane);
            self.asked += 1;
            let (id, stop) = (self.asked, Arc::<AtomicBool>::default());
            let job = Job { id, input: Arc::downgrade(input), stop: stop.clone() };
            self.jobs.as_ref().ok_or_else(ended)?.send(job).map_err(|_| ended())?;
            self.lanes[lane] = Some(Asked { id, input: input.clone(), stop, made: None });
        }
        if self.waits(lane, Duration::ZERO) {
            return Ok(Encoded::Later);
        }
        let (rows, ms) = self.lanes[lane].take().and_then(|a| a.made).ok_or_else(ended)??;
        Ok(Encoded::Came(vec![rows], ms))
    }

    /// Whether lane `lane` still waits for what it asked for, behind at most `up_to` or the next rows of
    /// any lane.
    pub(super) fn waits(&mut self, lane: usize, mut up_to: Duration) -> bool {
        while self.lanes[lane].as_ref().is_some_and(|a| a.made.is_none()) {
            match self.made.recv_timeout(up_to) {
                Ok((id, made)) => {
                    // (one its lane no longer wants belongs to nobody)
                    if let Some(a) = self.lanes.iter_mut().flatten().find(|a| a.id == id) {
                        a.made = Some(made);
                    }
                    up_to = Duration::ZERO;
                }
                Err(RecvTimeoutError::Timeout) => return true,
                Err(RecvTimeoutError::Disconnected) => {
                    for a in self.lanes.iter_mut().flatten().filter(|a| a.made.is_none()) {
                        a.made = Some(Err("the image encoder on the host has ended".into()));
                    }
                }
            }
        }
        false
    }

    /// Lane `lane` no longer wants what it asked for.
    pub(super) fn forget(&mut self, lane: usize) {
        if let Some(a) = self.lanes.get_mut(lane).and_then(Option::take) {
            a.stop.store(true, Relaxed);
        }
    }
}

impl<T> Drop for EncoderThread<T> {
    fn drop(&mut self) {
        self.lanes.iter().flatten().for_each(|a| a.stop.store(true, Relaxed));
        self.jobs = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn begun(m: &mut LaneMedia<u16>, inputs: &[u16], runs: &[(usize, usize)]) {
        m.bring(inputs.to_vec());
        m.begin(|x| Ok::<_, String>(runs[..x.len()].to_vec())).unwrap();
    }

    /// Encodes all that rows `at` need, and says which inputs were encoded.
    fn encoded(m: &mut LaneMedia<u16>, at: Range<usize>) -> Vec<u16> {
        let mut ran = Vec::new();
        while m.encode_next(at.clone(), |x| { ran.push(*x[0]); Ok::<_, String>(Encoded::Ran(vec![vec![*x[0]; 2]], 1.0)) }).unwrap() {}
        ran
    }

    fn rows(m: &LaneMedia<u16>) -> Vec<Option<u16>> {
        m.placed().map(|(_, _, rows)| rows.map(|r| r[0])).collect()
    }

    #[test]
    fn one_is_encoded_just_before_the_tile_that_holds_it() {
        let mut m = LaneMedia::default();
        begun(&mut m, &[5, 6, 7], &[(10, 4), (500, 600), (2000, 8)]);
        assert_eq!(encoded(&mut m, 0..512), [5, 6]);
        assert_eq!(rows(&m), [Some(5), Some(6), None]);
        assert!(encoded(&mut m, 512..1024).is_empty(), "the second one goes on in this tile");
        assert!(encoded(&mut m, 1100..2000).is_empty());
        assert_eq!(encoded(&mut m, 1536..2048), [7]);
        assert!(!m.is_empty());
    }

    #[test]
    fn a_conversations_images_are_encoded_once() {
        let mut m = LaneMedia::default();
        begun(&mut m, &[5], &[(1, 4)]);
        assert_eq!(encoded(&mut m, 0..512), [5]);
        // a turn without images, then one that shows the old image again, and a new one twice
        begun(&mut m, &[], &[]);
        assert!(m.is_empty() && encoded(&mut m, 0..512).is_empty());
        begun(&mut m, &[5, 8, 8], &[(1, 4), (9, 4), (19, 4)]);
        assert_eq!((encoded(&mut m, 0..512), m.reused()), (vec![8], 2));
        assert_eq!(rows(&m), [Some(5), Some(8), Some(8)]);
        // rows are never those of another input
        begun(&mut m, &[8, 9], &[(1, 4), (9, 4)]);
        assert_eq!(rows(&m), [Some(8), None]);
    }

    #[test]
    fn a_request_that_is_refused_leaves_none() {
        let mut m = LaneMedia::default();
        begun(&mut m, &[5], &[(1, 4)]);
        m.bring(vec![6]);
        assert!(m.begin(|_| Err("no placeholder")).is_err());
        assert!(m.is_empty());
        // an encoder that fails leaves the input without rows
        begun(&mut m, &[6], &[(1, 4)]);
        assert!(m.encode_next(0..512, |_| Err::<Encoded, _>("too large")).is_err());
        assert_eq!(rows(&m), [None]);
    }

    /// Rows that were made beside the card cost the lane no turn; the first that are not there end it.
    #[test]
    fn a_turn_goes_on_behind_rows_from_beside_the_card() {
        let mut m = LaneMedia::default();
        begun(&mut m, &[5, 6, 7], &[(10, 4), (100, 4), (200, 4)]);
        let mut next = |ready: u16| {
            let mut asked = Vec::new();
            let encode = |x: &[Arc<u16>]| { asked.push(*x[0]); Ok::<_, String>(if *x[0] <= ready { Encoded::Came(vec![vec![*x[0]]], 1.0) } else { Encoded::Later }) };
            (m.encode_next(0..512, encode).unwrap(), asked)
        };
        assert_eq!(next(4), (true, vec![5]));
        assert_eq!(next(6), (true, vec![5, 6, 7]));
        assert_eq!(next(7), (false, vec![7]));
        assert_eq!((rows(&m), m.encode_ms), (vec![Some(5), Some(6), Some(7)], 3.0));
    }

    /// The encoder is offered the later ones too, each once, and none that the tiles are past.
    #[test]
    fn a_run_takes_later_ones_along() {
        let mut m = LaneMedia::default();
        begun(&mut m, &[4, 5, 6, 5, 7, 8], &[(0, 10), (520, 9), (600, 9), (700, 9), (5000, 9), (9000, 9)]);
        let mut offers = Vec::new();
        let mut turn = |at: Range<usize>| {
            let some = |x: &[Arc<u16>]| {
                offers.push(x.iter().map(|x| **x).collect::<Vec<_>>());
                Ok::<_, String>(Encoded::Ran(x.iter().take(3).map(|x| vec![**x]).collect(), 1.0))
            };
            m.encode_next(at, some).unwrap()
        };
        assert_eq!([turn(512..1024), turn(1024..2048), turn(4608..5120), turn(8704..9216), turn(8704..9216)], [true, false, false, true, false]);
        assert_eq!(offers, [vec![5, 6, 7, 8], vec![8]]);
        // (the first lies in rows the lane took over)
        assert_eq!((rows(&m), m.reused()), (vec![None, Some(5), Some(6), Some(5), Some(7), Some(8)], 2));
    }

    /// A row of a tile that an input covers is the one at its place in that input.
    #[test]
    fn the_rows_of_a_tile_come_from_the_input_that_covers_them() {
        const WIDTH: usize = 3;
        let mut m = LaneMedia::default();
        begun(&mut m, &[1, 2], &[(5, 4), (20, 2000)]);
        assert!(m.rows_in(0..5, WIDTH).unwrap().is_empty());
        assert!(m.rows_in(0..6, WIDTH).is_err(), "it is not encoded yet");
        let runs = [4, 2000];
        // (a value says its input, its row in that and its place in the row)
        let value = |x: u16, row: usize, i: usize| x * 10_000 + (row * WIDTH + i) as u16;
        let made = |x: &u16| (0..runs[usize::from(*x) - 1] * WIDTH).map(|at| value(*x, at / WIDTH, at % WIDTH)).collect();
        assert!(!m.encode_next(0..4096, |x| Ok::<_, String>(Encoded::Came(vec![made(&x[0])], 0.0))).unwrap());
        for at in [0..512, 512..1024, 7..21, 1536..2048, 2019..2020, 2020..4096] {
            let covered = |row: usize| if (5..9).contains(&row) { Some((1, row - 5)) } else { (20..2020).contains(&row).then(|| (2, row - 20)) };
            let want: Vec<(u32, Vec<u16>)> = at.clone().filter_map(|row| {
                let (x, r) = covered(row)?;
                Some(((row - at.start) as u32, (0..WIDTH).map(|i| value(x, r, i)).collect()))
            }).collect();
            let got: Vec<(u32, Vec<u16>)> = m.rows_in(at.clone(), WIDTH).unwrap().into_iter().map(|(row, v)| (row, v.to_vec())).collect();
            assert_eq!(got, want, "{at:?}");
        }
        assert!(m.rows_in(0..512, WIDTH + 1).is_err(), "rows of another width");
    }

    /// The lanes of a load share its encoder and nothing else, on the card and beside it.
    #[test]
    fn a_lane_has_its_own_inputs_on_the_loads_encoder() {
        let host = EncoderThread::start(2, |x: &u16, _| if *x == 13 { Err("13 is broken".into()) } else { Ok(vec![*x; 2]) }).unwrap();
        for encoder in [LaneEncoder::Card, LaneEncoder::Host(host)] {
            let card = matches!(encoder, LaneEncoder::Card);
            let mut all = LaneInputs::new(2, encoder);
            let read = |all: &mut LaneInputs<u16>, lane: usize| {
                let run = |x: &[Arc<u16>]| {
                    assert!(card, "nothing runs on the card for an encoder beside it");
                    if *x[0] == 13 { Err(Fault::Request("13 is broken".into())) } else { Ok(vec![vec![*x[0]; 2]]) }
                };
                let ends = all.prepare(lane, 0..512, run)?;
                while all.waits(lane, Duration::from_secs(20)) {}
                Ok::<bool, Fault>(ends)
            };
            for (lane, inputs) in [(0, vec![3, 4]), (1, vec![4])] {
                all.bring(lane, inputs);
                all.begin(lane, |x| Ok::<_, String>((0..x.len()).map(|i| (10 * i, 2)).collect())).unwrap();
            }
            while read(&mut all, 1).unwrap() {}
            assert_eq!([rows(all.lane(0)), rows(all.lane(1))], [vec![None, None], vec![Some(4)]]);
            while read(&mut all, 0).unwrap() {}
            assert_eq!(rows(all.lane(0)), [Some(3), Some(4)]);
            // a broken one is its own request's fault
            all.bring(1, vec![13]);
            all.begin(1, |_| Ok::<_, String>(vec![(0, 2)])).unwrap();
            let fault = (0..2).find_map(|_| read(&mut all, 1).err());
            assert!(matches!(&fault, Some(Fault::Request(why)) if why.contains("broken")), "{fault:?}");
            assert!(fault.unwrap().of_lane().is::<Refused>() && !Fault::Device("it hangs".into()).of_lane().is::<Refused>());
            all.clear();
            assert!(!all.waits(0, Duration::ZERO) && !all.waits(1, Duration::ZERO));
        }
    }

    /// An encoder that ends one input for every word it gets, an odd one with an error, and what it did.
    fn slow(lanes: usize) -> (EncoderThread<u16>, Sender<()>, Receiver<String>) {
        let ((go, word), (say, log)) = (channel::<()>(), channel());
        let encode = move |x: &u16, stopped: &(dyn Fn() -> bool + Sync)| {
            let _ = say.send(format!("{x} began"));
            loop {
                if stopped() {
                    let _ = say.send(format!("{x} stopped"));
                    return Err("stopped".into());
                }
                if word.recv_timeout(Duration::from_millis(1)).is_ok() {
                    return if x % 2 == 0 { Ok(vec![*x; 2]) } else { Err(format!("{x} is broken")) };
                }
            }
        };
        (EncoderThread::start(lanes, encode).unwrap(), go, log)
    }

    #[test]
    fn a_lane_gets_the_rows_it_asked_for_and_the_others_go_on() {
        let (mut t, go, log) = slow(3);
        let long = Duration::from_secs(20);
        let [a, b, c, d] = [4, 6, 7, 8].map(Arc::new);
        let came = |x: Result<Encoded, String>| match x { Ok(Encoded::Came(rows, _)) => Some(rows.concat()), Ok(Encoded::Later) => None, _ => panic!("no rows") };
        assert!(!t.waits(0, long), "a lane that asked for nothing");
        // one after the other, in the order they were asked for
        assert!([(0, &a), (1, &b), (2, &c)].map(|(lane, x)| came(t.rows(lane, x))).iter().all(Option::is_none));
        assert!([0, 1, 2].map(|lane| t.waits(lane, Duration::ZERO)).iter().all(|&w| w));
        go.send(()).unwrap();
        while t.waits(0, long) {}
        assert!(t.waits(1, Duration::ZERO) && came(t.rows(1, &b)).is_none());
        assert_eq!(came(t.rows(0, &a)), Some(vec![4; 2]));
        // a lane that gives its request up stops it, and its next request gets none of its rows
        let did = |n: usize| log.iter().take(n).collect::<Vec<_>>();
        assert_eq!(did(2), ["4 began", "6 began"]);
        t.forget(1);
        assert_eq!(did(2), ["6 stopped", "7 began"]);
        assert!(!t.waits(1, long) && came(t.rows(1, &d)).is_none());
        // an input that is broken ends the request of its own lane
        go.send(()).unwrap();
        while t.waits(2, long) {}
        assert!(t.rows(2, &c).is_err_and(|e| e.contains("7 is broken")));
        go.send(()).unwrap();
        while t.waits(1, long) {}
        assert_eq!(came(t.rows(1, &d)), Some(vec![8; 2]));
        // the lanes end while it works
        assert!(came(t.rows(0, &b)).is_none());
        assert_eq!(did(2), ["8 began", "6 began"]);
        drop(t);
        assert_eq!(did(9), ["6 stopped"]);
    }

    // TODO(rusty-bends-overhaul): the queue keeps no input alive that its lane gave up.
    #[test]
    fn an_input_that_was_given_up_takes_no_memory_in_the_queue() {
        let (mut t, go, log) = slow(2);
        let long = Duration::from_secs(20);
        let (a, last) = (Arc::new(4), Arc::new(8));
        assert!(matches!(t.rows(0, &a), Ok(Encoded::Later)));
        assert_eq!(log.recv_timeout(long).unwrap(), "4 began");
        for x in 0..50 {
            let given_up = Arc::new(100 + x);
            assert!(matches!(t.rows(1, &given_up), Ok(Encoded::Later)));
            let left = Arc::downgrade(&given_up);
            drop(given_up);
            assert!(left.upgrade().is_some(), "the lane still wants it");
            t.forget(1);
            assert!(left.upgrade().is_none());
        }
        assert!(matches!(t.rows(1, &last), Ok(Encoded::Later)));
        for (lane, x) in [(0, &a), (1, &last)] {
            go.send(()).unwrap();
            while t.waits(lane, long) {}
            assert!(matches!(t.rows(lane, x), Ok(Encoded::Came(rows, _)) if rows == [vec![**x; 2]]));
        }
        assert_eq!(log.recv_timeout(long).unwrap(), "8 began");
    }

    #[test]
    fn a_thread_that_ended_refuses_what_it_is_asked() {
        let mut t = EncoderThread::<u16>::start(2, |_, _| panic!("a fault of the encoder")).unwrap();
        let x = Arc::new(1);
        let first = t.rows(0, &x);
        assert!(matches!(first, Ok(Encoded::Later)) || first.is_err());
        while t.waits(0, Duration::from_secs(20)) {}
        assert!(t.rows(0, &x).is_err_and(|e| e.contains("has ended")));
    }
}
