//! The images or audio clips of the requests of one lane, for every family whose lanes read them.
//!
//! Encoding takes the card for as long as many decode steps, so a lane encodes one run of them at a
//! time, just before the tile that holds rows of its first, and the other lanes have their turn between
//! two. An encoder on the host takes longer and works beside the card ([`EncoderThread`]). A
//! conversation sends its earlier ones again with every turn: behind a request they keep their rows on
//! the [`Shelf`] all lanes of the load share, which holds no more than one request may bring.
use super::direct_audio::Clip;
use super::direct_image::ImageLimits;
use super::direct_lanes::Refused;
use super::EngineConfig;
use super::qwen3::prefix_cache::{pixel_digest, ImageId};
use crate::hostmem::{trim_allocator_heap, HostMemory, MediaHeld, Stage};
use crate::synapse::recipe_cache::Sha256;
use crate::vision::{PreparedImage, VisionReport, VisionSpec};
use std::collections::{HashSet, VecDeque};
use std::ops::Range;
use std::sync::{
    atomic::{AtomicBool, Ordering::Relaxed},
    mpsc::{channel, Sender},
    Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak,
};
use crate::threads::{self, JoinHandle};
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

/// What an encoder reads: an image or a clip.
pub(super) trait Input: PartialEq {
    /// Its values in host memory.
    fn bytes(&self) -> u64;
    /// The same without its values: what a report still asks of it once its request has ended.
    fn outline(&self) -> Self;
    /// A digest of its values, as the table of kept prompts compares them.
    fn digest(&self) -> [u64; 2];
}

impl Input for PreparedImage {
    fn bytes(&self) -> u64 {
        self.pixels.len() as u64 * 2
    }

    fn outline(&self) -> Self {
        Self { pixels: Vec::new(), ..*self }
    }

    fn digest(&self) -> [u64; 2] {
        pixel_digest(&self.pixels, (self.grid_h, self.grid_w))
    }
}

impl Input for Clip {
    fn bytes(&self) -> u64 {
        self.values.len() as u64 * 2
    }

    fn outline(&self) -> Self {
        Self { values: Vec::new(), ..*self }
    }

    fn digest(&self) -> [u64; 2] {
        pixel_digest(&self.values, (self.tokens, 0))
    }
}

/// Host memory for what the lanes of a load hold beside their requests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Room {
    /// Bytes of the rows an encoder makes for one soft token.
    row: u64,
    /// The most the [`Shelf`] holds: all that the largest request may bring, and its rows.
    shelf: u64,
}

impl Room {
    /// For requests of up to `tokens` soft tokens, each of `values` input values and `row` row values.
    pub(super) fn of(tokens: u64, values: u64, row: u64) -> Self {
        Self { row: row * 2, shelf: tokens.saturating_mul((values + row) * 2) }
    }

    /// For the images of requests inside `limits`.
    pub(super) fn of_images(spec: &VisionSpec, limits: &ImageLimits) -> Self {
        Self::of(limits.tokens as u64, spec.patches_per_token() * spec.patch_row(), spec.token_row())
    }

    /// The memory a load needs for the [`Shelf`]: asked for before the card is opened.
    pub(super) fn stage(&self) -> Stage {
        Stage { what: "pictures and clips kept for the next turns", keeps: self.shelf, scratch: 0 }
    }
}

/// Everything a prompt holds in front of an input: its tokens and the inputs among them.
type Before = [u8; 32];

/// [`Before`] each of `inputs`, which lie at `runs` of `prompt`, with the inputs `beside` them that another
/// encoder reads.
// TODO(rusty-bends-overhaul): two inputs have equal ones only if their prompts are the same up to them.
fn before<P: Copy + Into<i64>, T: Input>(prompt: &[P], inputs: &[Arc<T>], runs: &[(usize, usize)], beside: &[ImageId]) -> Vec<Before> {
    let (mut hash, mut read, mut out) = (Sha256::new(), 0, Vec::with_capacity(runs.len()));
    let mut beside = beside.iter().peekable();
    for (i, &(start, _)) in runs.iter().enumerate() {
        if let Some(j) = i.checked_sub(1) {
            inputs[j].digest().iter().for_each(|&d| hash.update_u64(d));
        }
        let start = start.min(prompt.len());
        let tokens: Vec<u8> = prompt[read.min(start)..start].iter().flat_map(|&t| t.into().to_le_bytes()).collect();
        hash.update_u64(start as u64);
        hash.update(&tokens);
        while let Some(x) = beside.next_if(|x| x.start < start as u64) {
            [x.start, x.pixels[0], x.pixels[1]].iter().for_each(|&d| hash.update_u64(d));
        }
        read = start;
        out.push(hash.clone().finalize());
    }
    out
}

/// Inputs of requests that ended, with their rows, for the next turns of their chats: the last used ones,
/// inside one budget for all lanes. A request finds one only where its prompt is the same up to it, so what
/// it is told of rows that were there already says no more than its reused prompt rows do.
struct Shelf<T> {
    most: u64,
    /// The one that went unused for longest first.
    held: VecDeque<Kept<T>>,
}

/// An input on the [`Shelf`].
struct Kept<T> {
    before: Before,
    input: Arc<T>,
    rows: Rows,
    used: Instant,
}

/// Bytes of the values and rows of `held`, each allocation once: a lane and the shelf may share some.
// TODO(rusty-bends-overhaul): an allocation is counted once however many hold it.
fn distinct<'a, T: Input + 'a>(held: impl Iterator<Item = (&'a Arc<T>, Option<&'a Rows>)>) -> u64 {
    let (mut inputs, mut all_rows, mut bytes) = (HashSet::new(), HashSet::new(), 0);
    for (x, rows) in held {
        if inputs.insert(Arc::as_ptr(x)) {
            bytes += x.bytes();
        }
        if let Some(rows) = rows.filter(|r| all_rows.insert(Arc::as_ptr(r))) {
            bytes += rows.len() as u64 * 2;
        }
    }
    bytes
}

impl<T: Input> Shelf<T> {
    fn new(most: u64) -> Self {
        Self { most, held: VecDeque::new() }
    }

    fn iter(&self) -> impl Iterator<Item = (&Arc<T>, Option<&Rows>)> {
        self.held.iter().map(|k| (&k.input, Some(&k.rows)))
    }

    /// Each place is charged in full, also one that shares its values and rows with another: that bounds
    /// how many there are.
    // TODO(rusty-bends-overhaul): the shelf never holds more than `most` bytes nor more places than fit in
    // them, and an input is on it once for each beginning of a prompt.
    fn put(&mut self, before: Before, input: Arc<T>, rows: Rows) {
        self.held.retain(|k| k.before != before || k.input != input);
        self.held.push_back(Kept { before, input, rows, used: Instant::now() });
        let charged = |k: &Kept<T>| k.input.bytes() + k.rows.len() as u64 * 2;
        while self.held.iter().map(charged).sum::<u64>() > self.most {
            self.held.pop_front();
        }
    }

    /// The input equal to `input` behind the same beginning with its rows, which counts as used now.
    // TODO(rusty-bends-overhaul): the rows are those of an input with equal values in an equal grid.
    fn find(&mut self, before: &Before, input: &T) -> Option<(Arc<T>, Rows)> {
        let at = self.held.iter().position(|k| k.before == *before && *k.input == *input)?;
        let found = self.held.remove(at)?;
        let out = (found.input.clone(), found.rows.clone());
        self.held.push_back(Kept { used: Instant::now(), ..found });
        Some(out)
    }
}

pub(super) struct LaneMedia<T> {
    /// Those of the request the lane admits next.
    next: Vec<Arc<T>>,
    /// Those of the lane's request, each with its rows once they are encoded; their outlines alone once
    /// it has ended.
    held: Vec<(Arc<T>, Option<Rows>)>,
    /// Of an ended request what [`Self::reused`] was.
    ended: Option<usize>,
    /// The first row and the rows of each in the prompt; empty for a request without any.
    runs: Vec<(usize, usize)>,
    /// What the prompt holds in front of each.
    before: Vec<Before>,
    /// The row its first tile starts at (`None`: none was read yet).
    from: Option<usize>,
    /// How many the encoder ran for.
    encoded: usize,
    encode_ms: f64,
}

impl<T> Default for LaneMedia<T> {
    fn default() -> Self {
        Self { next: Vec::new(), held: Vec::new(), ended: None, runs: Vec::new(), before: Vec::new(), from: None, encoded: 0, encode_ms: 0.0 }
    }
}

impl<T: Input> LaneMedia<T> {
    /// What the request that the lane admits next holds, in prompt order.
    pub(super) fn bring(&mut self, next: Vec<T>) {
        self.next = next.into_iter().map(Arc::new).collect();
    }

    /// What [`Self::begin`] is to place.
    pub(super) fn brought(&self) -> &[Arc<T>] {
        &self.next
    }

    /// The lane admits that request: `place` finds the rows of what it holds in the prompt. A failed
    /// one leaves a request without any. What the `shelf` has rows for keeps them.
    // TODO(rusty-bends-overhaul): run i is that of input i, an input has rows only if it equals one they
    // were encoded from, and equal inputs of a request have the same rows or none.
    fn begin<E, P: Copy + Into<i64>>(&mut self, shelf: &mut Shelf<T>, (prompt, beside): (&[P], &[ImageId]), place: impl FnOnce(&[Arc<T>]) -> Result<Vec<(usize, usize)>, E>) -> Result<(), E> {
        self.end(shelf);
        self.none();
        let new = std::mem::take(&mut self.next);
        let runs = place(&new)?;
        if new.is_empty() {
            return Ok(());
        }
        debug_assert_eq!(runs.len(), new.len());
        self.before = before(prompt, &new, &runs, beside);
        self.held = new.into_iter().zip(&self.before).map(|(x, before)| shelf.find(before, &x).map_or((x, None), |(x, rows)| (x, Some(rows)))).collect();
        // (equal ones share the values and rows of the first that has some)
        for i in 0..self.held.len() {
            let equal = |x: &&(Arc<T>, Option<Rows>)| x.0 == self.held[i].0;
            let first = self.held.iter().filter(equal).find(|x| x.1.is_some()).or_else(|| self.held.iter().find(equal)).cloned();
            self.held[i] = first.unwrap_or_else(|| self.held[i].clone());
        }
        self.runs = runs;
        Ok(())
    }

    /// The lane has no request.
    fn none(&mut self) {
        *self = Self { next: std::mem::take(&mut self.next), ..Self::default() };
    }

    /// The lane's request ended, however it did: what it holds goes, and what has rows goes on the `shelf`.
    // TODO(rusty-bends-overhaul): a lane without a running request holds neither input values nor rows.
    fn end(&mut self, shelf: &mut Shelf<T>) {
        if self.ended.is_some() {
            return;
        }
        self.ended = Some(self.reused());
        for ((x, rows), before) in self.held.iter_mut().zip(&self.before) {
            let outline = Arc::new(x.outline());
            let input = std::mem::replace(x, outline);
            if let Some(rows) = rows.take() {
                shelf.put(*before, input, rows);
            }
        }
    }

    /// Soft tokens whose rows the encoder has still to make for the request, each input's once.
    fn missing(&self) -> u64 {
        let ahead = |i: usize| self.held[i].1.is_none() && self.from.is_none_or(|from| self.runs[i].0 + self.runs[i].1 > from);
        let first = |i: usize| !(0..i).any(|j| ahead(j) && self.held[j].0 == self.held[i].0);
        if self.ended.is_some() { 0 } else { (0..self.runs.len()).filter(|&i| ahead(i) && first(i)).map(|i| self.runs[i].1 as u64).sum() }
    }

    /// The values and rows the lane holds.
    fn iter(&self) -> impl Iterator<Item = (&Arc<T>, Option<&Rows>)> {
        self.next.iter().map(|x| (x, None)).chain(self.held.iter().map(|(x, rows)| (x, rows.as_ref())))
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
        if let Some(reused) = self.ended {
            return reused;
        }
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
    shelf: Shelf<T>,
    room: Room,
    told: MediaHeld,
}

impl<T: Input + Send + Sync + 'static> LaneInputs<T> {
    /// (without [`Self::within`] nothing is kept behind a request)
    pub(super) fn new(lanes: usize, encoder: LaneEncoder<T>) -> Self {
        Self { encoder, lanes: (0..lanes).map(|_| LaneMedia::default()).collect(), shelf: Shelf::new(0), room: Room::default(), told: MediaHeld::default() }
    }

    pub(super) fn within(self, room: Room) -> Self {
        Self { shelf: Shelf::new(room.shelf), room, ..self }
    }

    /// Bytes of host memory for what the lanes hold and what is kept behind their requests.
    #[cfg(test)]
    pub(super) fn bytes(&self) -> u64 {
        self.ready() + self.held()
    }

    /// Bytes of the rows that were made beside the card and that no lane has taken yet.
    fn ready(&self) -> u64 {
        match &self.encoder {
            LaneEncoder::Card => 0,
            LaneEncoder::Host(thread) => thread.desk.orders().bytes(),
        }
    }

    fn held(&self) -> u64 {
        distinct(self.lanes.iter().flat_map(LaneMedia::iter).chain(self.shelf.iter()))
    }

    /// (the encoder beside the card tells of [`Self::ready`] itself, when it is done with them)
    fn count(&mut self) {
        self.told.set(self.held());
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
        self.count();
    }

    /// See [`LaneMedia::begin`]. A request whose rows the host has no memory for is refused ([`admit`]).
    pub(super) fn begin<E: From<String>, P: Copy + Into<i64>>(
        &mut self,
        lane: usize,
        prompt: &[P],
        place: impl FnOnce(&[Arc<T>]) -> Result<Vec<(usize, usize)>, E>,
    ) -> Result<(), E> {
        self.place(lane, (prompt, &[]), place)?;
        admit(lane, &mut [self]).map_err(E::from)
    }

    /// The first half of [`Self::begin`], for a family with several encoders: the lane's request holds its
    /// inputs, and [`admit`] has to follow for all of them together. `beside`: the inputs of `prompt` that
    /// the others read.
    pub(super) fn place<E, P: Copy + Into<i64>>(
        &mut self,
        lane: usize,
        prompt: (&[P], &[ImageId]),
        place: impl FnOnce(&[Arc<T>]) -> Result<Vec<(usize, usize)>, E>,
    ) -> Result<(), E> {
        let placed = self.lanes[lane].begin(&mut self.shelf, prompt, place);
        self.count();
        placed
    }

    /// Has what rows `at` of lane `lane`'s prompt need encoded ([`LaneMedia::encode_next`]). `card` runs
    /// the encoder on the card for the first ones it is given, one run of it.
    pub(super) fn prepare(&mut self, lane: usize, at: Range<usize>, mut card: impl FnMut(&[Arc<T>]) -> Result<Vec<Vec<u16>>, Fault>) -> Result<bool, Fault> {
        let Self { encoder, lanes, .. } = self;
        let ended = lanes[lane].encode_next(at, |inputs| match encoder {
            LaneEncoder::Card => {
                let started = Instant::now();
                Ok(Encoded::Ran(card(inputs)?, started.elapsed().as_secs_f64() * 1e3))
            }
            LaneEncoder::Host(thread) => Ok(thread.rows(lane, inputs.first().ok_or_else(|| Fault::Request("no input".into()))?)?),
        });
        self.count();
        ended
    }

    /// Whether lane `lane` waits for an encoder beside the card ([`EncoderThread::waits`]).
    pub(super) fn waits(&mut self, lane: usize, up_to: Duration) -> bool {
        match &mut self.encoder {
            LaneEncoder::Card => false,
            LaneEncoder::Host(thread) => thread.waits(lane, up_to),
        }
    }

    /// Lane `lane`'s request ended ([`LaneMedia::end`]).
    pub(super) fn forget(&mut self, lane: usize) {
        if let LaneEncoder::Host(thread) = &mut self.encoder {
            thread.forget(lane);
        }
        if let Some(own) = self.lanes.get_mut(lane) {
            own.end(&mut self.shelf);
        }
        self.count();
    }

    /// Every lane's request ended.
    pub(super) fn clear(&mut self) {
        (0..self.lanes.len()).for_each(|lane| self.forget(lane));
    }
}

/// The inputs of one encoder, as [`admit`] weighs them against those of the others of a load.
pub(super) trait Waiting {
    /// Whether lane `lane`'s request holds any.
    fn holds(&self, lane: usize) -> bool;
    /// Bytes of the rows still to be made for the running requests of all lanes.
    fn need(&self) -> u64;
    /// When the one on the shelf that went unused for longest was used.
    fn oldest(&self) -> Option<Instant>;
    /// Drops that one.
    fn give_way(&mut self);
    /// Lane `lane`'s request is refused: it holds nothing, and nothing of it is kept.
    fn refuse(&mut self, lane: usize);
}

impl<T: Input + Send + Sync + 'static> Waiting for LaneInputs<T> {
    fn holds(&self, lane: usize) -> bool {
        !self.lanes[lane].is_empty()
    }

    fn need(&self) -> u64 {
        // (rows that are ready have their memory, though their lane has not taken them yet)
        self.lanes.iter().map(LaneMedia::missing).sum::<u64>().saturating_mul(self.room.row).saturating_sub(self.ready())
    }

    fn oldest(&self) -> Option<Instant> {
        self.shelf.held.front().map(|k| k.used)
    }

    fn give_way(&mut self) {
        self.shelf.held.pop_front();
        self.count();
    }

    fn refuse(&mut self, lane: usize) {
        self.lanes[lane].none();
        self.count();
    }
}

/// Admits the request that lane `lane` just placed in `all`, the inputs of every encoder of the load. Its
/// values are in the host's figures already, so a request whose rows are all there is weighed too: the
/// others still need the room of theirs. What is kept of ended requests gives way first, the one that went
/// unused for longest of all kinds; then the request is refused with the numbers.
pub(super) fn admit(lane: usize, all: &mut [&mut dyn Waiting]) -> Result<(), String> {
    admit_on(HostMemory::read, lane, all)
}

// TODO(rusty-bends-overhaul): behind an `Ok` the rows still to come of every lane and encoder fit together
// in what the host has available.
fn admit_on(host: impl Fn() -> HostMemory, lane: usize, all: &mut [&mut dyn Waiting]) -> Result<(), String> {
    if !all.iter().any(|x| x.holds(lane)) {
        return Ok(());
    }
    // (the need first, then what is free: rows that get ready in between count twice, never not at all)
    let sum = |all: &[&mut dyn Waiting]| all.iter().map(|x| x.need()).fold(0, u64::saturating_add);
    loop {
        let need = sum(all);
        if need == 0 {
            return Ok(());
        }
        let Err(why) = host().admit("what the encoder makes of the pictures and clips of the running requests", need) else { return Ok(()) };
        if sum(all) < need {
            continue;
        }
        let Some(oldest) = all.iter_mut().filter(|x| x.oldest().is_some()).min_by_key(|x| x.oldest()) else {
            all.iter_mut().for_each(|x| x.refuse(lane));
            return Err(why);
        };
        oldest.give_way();
        trim_allocator_heap();
    }
}

/// The image input of a load with several lanes, as its worker asks for it.
pub(super) struct LaneImages {
    pub(super) spec: VisionSpec,
    pub(super) limits: ImageLimits,
    pub(super) inputs: LaneInputs<PreparedImage>,
}

impl LaneImages {
    pub(super) fn new(spec: VisionSpec, limits: ImageLimits, inputs: LaneInputs<PreparedImage>) -> Self {
        let inputs = inputs.within(Room::of_images(&spec, &limits));
        Self { spec, limits, inputs }
    }

    /// The memory a load of `cfg` needs for the pictures its lanes keep.
    pub(super) fn stage(cfg: &EngineConfig, spec: &VisionSpec) -> Stage {
        Room::of_images(spec, &ImageLimits::new("", cfg, Some(spec))).stage()
    }
}

/// The rows of one input and how many milliseconds they took, or why it has none.
type Made = Result<(Vec<u16>, f64), String>;

/// An encoder on the host, for the lanes of a load. It has a thread of its own and takes one input at a
/// time, in the order the lanes asked, so the card goes on with the other lanes meanwhile.
pub(super) struct EncoderThread<T> {
    jobs: Option<Sender<Job<T>>>,
    desk: Arc<Desk>,
    /// What each lane asked for and has not taken yet.
    lanes: Vec<Option<Asked<T>>>,
    /// Inputs asked for so far.
    asked: u64,
    /// Of the rows that came ([`Orders::came`]) those a lane was told of.
    told: u64,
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
}

/// Where the thread lays the rows it made.
#[derive(Default)]
struct Desk {
    orders: Mutex<Orders>,
    bell: Condvar,
}

#[derive(Default)]
struct Orders {
    /// What lanes wait for, with its rows once they are made. Rows without an order are dropped.
    open: Vec<(u64, Option<Made>)>,
    /// Orders whose rows were made so far.
    came: u64,
    ended: bool,
    told: MediaHeld,
}

impl Orders {
    fn waits(&self, id: u64) -> bool {
        !self.ended && self.open.iter().any(|(o, made)| *o == id && made.is_none())
    }

    /// Ends the order `id`, with what was made for it.
    // TODO(rusty-bends-overhaul): rows are held only for an order that is open, so a lane that gives its
    // request up frees them, whether they are made already or later.
    fn take(&mut self, id: u64) -> Option<Made> {
        let at = self.open.iter().position(|(o, _)| *o == id)?;
        let made = self.open.swap_remove(at).1;
        self.told.set(self.bytes());
        made
    }

    /// Lays down what was made for the order `id`, if a lane still waits for it.
    fn put(&mut self, id: u64, made: Made) -> bool {
        let Some(order) = self.open.iter_mut().find(|(o, _)| *o == id) else { return false };
        order.1 = Some(made);
        self.came += 1;
        self.told.set(self.bytes());
        true
    }

    /// Bytes of the rows that are made and that no lane has taken yet.
    fn bytes(&self) -> u64 {
        self.open.iter().filter_map(|(_, made)| made.as_ref()?.as_ref().ok()).map(|(rows, _)| rows.len() as u64 * 2).sum()
    }
}

impl Desk {
    fn orders(&self) -> MutexGuard<'_, Orders> {
        self.orders.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Says that the thread ended, however it did.
struct Ends(Arc<Desk>);

impl Drop for Ends {
    fn drop(&mut self) {
        self.0.orders().ended = true;
        self.0.bell.notify_all();
    }
}

impl<T: Send + Sync + 'static> EncoderThread<T> {
    /// `encode` looks at its second argument while it works, and gives up when that is true.
    pub(super) fn start(
        lanes: usize,
        mut encode: impl FnMut(&T, &(dyn Fn() -> bool + Sync)) -> Result<Vec<u16>, String> + Send + 'static,
    ) -> Result<Self, String> {
        let ((jobs, todo), desk) = (channel::<Job<T>>(), Arc::new(Desk::default()));
        let ends = Ends(desk.clone());
        let work = move || {
            let Ends(desk) = &ends;
            for Job { id, input, stop } in todo {
                let stopped = || stop.load(Relaxed);
                let Some(input) = input.upgrade().filter(|_| !stopped()) else { continue };
                let started = Instant::now();
                let rows = encode(&input, &stopped).map(|rows| (rows, started.elapsed().as_secs_f64() * 1e3));
                drop(input);
                if desk.orders().put(id, rows) {
                    desk.bell.notify_all();
                }
            }
        };
        let builder = std::thread::Builder::new().name("host encoder".into());
        let thread = threads::spawn_on(builder, work).map_err(|e| format!("host encoder thread: {e}"))?;
        Ok(Self { jobs: Some(jobs), desk, lanes: (0..lanes).map(|_| None).collect(), asked: 0, told: 0, thread: Some(thread) })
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
            self.desk.orders().open.push((id, None));
            self.lanes[lane] = Some(Asked { id, input: input.clone(), stop });
            self.jobs.as_ref().ok_or_else(ended)?.send(job).map_err(|_| ended())?;
        }
        if self.waits(lane, Duration::ZERO) {
            return Ok(Encoded::Later);
        }
        let made = self.lanes[lane].take().and_then(|a| self.desk.orders().take(a.id));
        let (rows, ms) = made.ok_or_else(ended)??;
        Ok(Encoded::Came(vec![rows], ms))
    }

    /// Whether lane `lane` still waits for what it asked for, behind at most `up_to` or the next rows of
    /// any lane.
    pub(super) fn waits(&mut self, lane: usize, up_to: Duration) -> bool {
        let Some(id) = self.lanes[lane].as_ref().map(|a| a.id) else { return false };
        let told = self.told;
        let (orders, _) = self.desk.bell.wait_timeout_while(self.desk.orders(), up_to, |o| o.waits(id) && o.came == told).unwrap_or_else(PoisonError::into_inner);
        self.told = orders.came;
        orders.waits(id)
    }

    /// Lane `lane` no longer wants what it asked for: rows that are made already go too.
    pub(super) fn forget(&mut self, lane: usize) {
        if let Some(a) = self.lanes.get_mut(lane).and_then(Option::take) {
            a.stop.store(true, Relaxed);
            self.desk.orders().take(a.id);
        }
    }
}

impl<T> Drop for EncoderThread<T> {
    fn drop(&mut self) {
        self.lanes.iter().flatten().for_each(|a| a.stop.store(true, Relaxed));
        self.jobs = None;
        if let Some(thread) = self.thread.take() {
            let _ = threads::wait(thread);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::Receiver;

    /// (an input of 8 bytes, whose outline is 0)
    impl Input for u16 {
        fn bytes(&self) -> u64 {
            if *self == 0 { 0 } else { 8 }
        }

        fn outline(&self) -> Self {
            0
        }

        fn digest(&self) -> [u64; 2] {
            [u64::from(*self), 1]
        }
    }

    const PROMPT: [i32; 3000] = [7; 3000];

    fn shelf() -> Shelf<u16> {
        Shelf::new(1 << 20)
    }

    fn begun(m: &mut LaneMedia<u16>, shelf: &mut Shelf<u16>, inputs: &[u16], runs: &[(usize, usize)]) {
        m.bring(inputs.to_vec());
        m.begin(shelf, (&PROMPT, &[]), |x| Ok::<_, String>(runs[..x.len()].to_vec())).unwrap();
    }

    /// Lane `lane` admits a request of `inputs` with two rows each, 10 apart, behind `prompt`'s tokens.
    fn asks(all: &mut LaneInputs<u16>, host: HostMemory, lane: usize, prompt: &[i32], inputs: &[u16]) -> Result<(), String> {
        all.bring(lane, inputs.to_vec());
        all.place(lane, (prompt, &[]), |x| Ok::<_, String>((0..x.len()).map(|i| (10 * i + 1, 2)).collect()))?;
        admit_on(|| host.clone(), lane, &mut [all])
    }

    /// What the encoder makes for lane `lane`: rows of 100 values, one for each soft token.
    fn reads(all: &mut LaneInputs<u16>, lane: usize) -> Vec<u16> {
        let mut ran = Vec::new();
        while all.prepare(lane, 0..512, |x| { ran.push(*x[0]); Ok(vec![vec![*x[0]; 200]]) }).unwrap() {}
        ran
    }

    const EACH: u64 = 8 + 400;

    fn with(host_available: u64) -> HostMemory {
        HostMemory { host_available, groups: Vec::new(), unread: None }
    }

    fn roomy() -> HostMemory {
        with(1 << 39)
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
        let mut shelf = shelf();
        begun(&mut m, &mut shelf, &[5, 6, 7], &[(10, 4), (500, 600), (2000, 8)]);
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
        let mut shelf = shelf();
        begun(&mut m, &mut shelf, &[5], &[(1, 4)]);
        assert_eq!(encoded(&mut m, 0..512), [5]);
        // a turn without images, then one that shows the old image again, and a new one twice
        begun(&mut m, &mut shelf, &[], &[]);
        assert!(m.is_empty() && encoded(&mut m, 0..512).is_empty());
        begun(&mut m, &mut shelf, &[5, 8, 8], &[(1, 4), (9, 4), (19, 4)]);
        assert_eq!((encoded(&mut m, 0..512), m.reused()), (vec![8], 2));
        assert_eq!(rows(&m), [Some(5), Some(8), Some(8)]);
        // rows are never those of another input, and none come from another beginning
        begun(&mut m, &mut shelf, &[5, 9, 8], &[(1, 4), (9, 4), (19, 4)]);
        assert_eq!(rows(&m), [Some(5), None, None]);
    }

    #[test]
    fn a_request_that_is_refused_leaves_none() {
        let mut m = LaneMedia::default();
        let mut shelf = shelf();
        begun(&mut m, &mut shelf, &[5], &[(1, 4)]);
        m.bring(vec![6]);
        assert!(m.begin(&mut shelf, (&PROMPT, &[]), |_| Err("no placeholder")).is_err());
        assert!(m.is_empty());
        // an encoder that fails leaves the input without rows
        begun(&mut m, &mut shelf, &[6], &[(1, 4)]);
        assert!(m.encode_next(0..512, |_| Err::<Encoded, _>("too large")).is_err());
        assert_eq!(rows(&m), [None]);
    }

    /// Rows that were made beside the card cost the lane no turn; the first that are not there end it.
    #[test]
    fn a_turn_goes_on_behind_rows_from_beside_the_card() {
        let mut m = LaneMedia::default();
        let mut shelf = shelf();
        begun(&mut m, &mut shelf, &[5, 6, 7], &[(10, 4), (100, 4), (200, 4)]);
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
        let mut shelf = shelf();
        begun(&mut m, &mut shelf, &[4, 5, 6, 5, 7, 8], &[(0, 10), (520, 9), (600, 9), (700, 9), (5000, 9), (9000, 9)]);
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
        let mut shelf = shelf();
        begun(&mut m, &mut shelf, &[1, 2], &[(5, 4), (20, 2000)]);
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
                all.begin(lane, &PROMPT, |x| Ok::<_, String>((0..x.len()).map(|i| (10 * i, 2)).collect())).unwrap();
            }
            while read(&mut all, 1).unwrap() {}
            assert_eq!([rows(all.lane(0)), rows(all.lane(1))], [vec![None, None], vec![Some(4)]]);
            while read(&mut all, 0).unwrap() {}
            assert_eq!(rows(all.lane(0)), [Some(3), Some(4)]);
            // a broken one is its own request's fault
            all.bring(1, vec![13]);
            all.begin(1, &PROMPT, |_| Ok::<_, String>(vec![(0, 2)])).unwrap();
            let fault = (0..2).find_map(|_| read(&mut all, 1).err());
            assert!(matches!(&fault, Some(Fault::Request(why)) if why.contains("broken")), "{fault:?}");
            assert!(fault.unwrap().of_lane().is::<Refused>() && !Fault::Device("it hangs".into()).of_lane().is::<Refused>());
            all.clear();
            assert!(!all.waits(0, Duration::ZERO) && !all.waits(1, Duration::ZERO));
        }
    }

    /// One budget for all lanes: what went unused for longest goes first.
    #[test]
    fn what_is_kept_stays_inside_one_budget_for_all_lanes() {
        let mut all = LaneInputs::new(3, LaneEncoder::Card).within(Room { row: 200, shelf: 3 * EACH });
        for (lane, inputs) in [(0, vec![1]), (1, vec![2]), (2, vec![3])] {
            asks(&mut all, roomy(), lane, &PROMPT, &inputs).unwrap();
            assert_eq!(reads(&mut all, lane), inputs);
            all.forget(lane);
        }
        assert_eq!(all.bytes(), 3 * EACH);
        // 1 is used again, on another lane, so 2 goes for 4
        asks(&mut all, roomy(), 2, &PROMPT, &[1]).unwrap();
        assert!(reads(&mut all, 2).is_empty());
        all.forget(2);
        asks(&mut all, roomy(), 0, &PROMPT, &[4]).unwrap();
        reads(&mut all, 0);
        all.forget(0);
        assert_eq!(all.shelf.held.iter().map(|k| *k.input).collect::<Vec<_>>(), [3, 1, 4]);
        // more than the budget at once keeps the last of it, and one that is too large alone nothing
        asks(&mut all, roomy(), 1, &PROMPT, &[5, 6, 7, 8, 9]).unwrap();
        reads(&mut all, 1);
        all.clear();
        assert_eq!((all.bytes(), all.shelf.held.len()), (3 * EACH, 3));
        let mut none = LaneInputs::new(1, LaneEncoder::Card).within(Room { row: 200, shelf: EACH - 1 });
        asks(&mut none, roomy(), 0, &PROMPT, &[1]).unwrap();
        reads(&mut none, 0);
        none.clear();
        assert_eq!(none.bytes(), 0);
    }

    /// However a request ends, its lane holds nothing; an input that was not encoded is kept nowhere, and
    /// the reports of the ended request still read what they did.
    #[test]
    fn a_request_that_ended_leaves_its_lane_empty() {
        for clear in [false, true] {
            let mut all = LaneInputs::new(2, LaneEncoder::Card).within(Room { row: 200, shelf: 100 * EACH });
            asks(&mut all, roomy(), 0, &PROMPT, &[1, 2, 1]).unwrap();
            asks(&mut all, roomy(), 1, &PROMPT, &[3]).unwrap();
            // (cancelled behind the first of its two)
            assert!(all.prepare(0, 0..512, |x| Ok(vec![vec![*x[0]; 200]])).unwrap());
            let told = (all.lane(0).reused(), all.lane(0).runs.clone());
            if clear { all.clear() } else { all.forget(0) }
            assert_eq!((all.lane(0).reused(), all.lane(0).runs.clone()), told);
            assert_eq!(distinct(all.lane(0).iter()), 0);
            assert!(rows(all.lane(0)).iter().all(Option::is_none));
            // the picture shown twice lies behind two beginnings; 2 and 3 were never encoded
            assert_eq!(all.shelf.held.iter().map(|k| *k.input).collect::<Vec<_>>(), [1, 1]);
            assert_eq!(distinct(all.lane(1).iter()), if clear { 0 } else { 8 });
            // a request of text alone holds nothing more
            let kept = all.bytes();
            asks(&mut all, roomy(), 0, &PROMPT, &[]).unwrap();
            assert_eq!(all.bytes(), kept);
        }
    }

    /// A request finds rows only behind the beginning they were made behind, and they are what the encoder
    /// makes: another chat with the same picture is told nothing.
    #[test]
    fn rows_are_found_behind_the_same_beginning_alone() {
        let mut all = LaneInputs::new(2, LaneEncoder::Card).within(Room { row: 200, shelf: 100 * EACH });
        asks(&mut all, roomy(), 0, &PROMPT, &[1, 2]).unwrap();
        assert_eq!(reads(&mut all, 0), [1, 2]);
        let made: Vec<Vec<u16>> = all.lane(0).placed().map(|(_, _, r)| r.unwrap().to_vec()).collect();
        // (while it runs, nobody else sees them)
        asks(&mut all, roomy(), 1, &PROMPT, &[1, 2]).unwrap();
        assert_eq!((rows(all.lane(1)), all.lane(1).reused()), (vec![None, None], 0));
        all.forget(0);
        let mut longer = PROMPT.to_vec();
        longer.extend([9; 500]);
        longer[14] = 8; // (behind both)
        asks(&mut all, roomy(), 1, &longer, &[1, 2]).unwrap();
        assert_eq!(all.lane(1).placed().map(|(_, _, r)| r.unwrap().to_vec()).collect::<Vec<_>>(), made);
        assert_eq!((reads(&mut all, 1), all.lane(1).reused()), (vec![], 2));
        let (mut first, mut second) = (PROMPT, PROMPT);
        (first[0], second[5]) = (8, 8);
        for (prompt, inputs, found) in [(&first, [1, 2], [false, false]), (&second, [1, 2], [true, false]), (&PROMPT, [3, 2], [false, false]), (&PROMPT, [2, 1], [false, false])] {
            asks(&mut all, roomy(), 1, prompt, &inputs).unwrap();
            assert_eq!(rows(all.lane(1)).iter().map(Option::is_some).collect::<Vec<_>>(), found, "{inputs:?}");
        }
        // what another encoder reads in front of one counts too
        let id = |start, pixels| ImageId { start, len: 1, rows: 1, cols: 1, pixels };
        let of = |beside: &[ImageId]| before(&PROMPT, &[Arc::new(1u16), Arc::new(2)], &[(1, 2), (11, 2)], beside);
        let (none, clip, other, behind) = (of(&[]), of(&[id(5, [1, 2])]), of(&[id(5, [1, 3])]), of(&[id(20, [1, 2])]));
        assert!(none[0] == clip[0] && none[1] != clip[1] && clip[1] != other[1] && none == behind);
    }

    /// What a new request needs goes before what is kept, and one the host has no room for is refused with
    /// the numbers and holds nothing.
    #[test]
    fn a_request_is_admitted_against_the_hosts_memory() {
        let mut all = LaneInputs::new(2, LaneEncoder::Card).within(Room { row: 200, shelf: 100 * EACH });
        asks(&mut all, roomy(), 0, &PROMPT, &[1, 2]).unwrap();
        reads(&mut all, 0);
        all.forget(0);
        assert_eq!(all.bytes(), 2 * EACH);
        let full = || with(100);
        // (all it needs is there already)
        asks(&mut all, full(), 0, &PROMPT, &[1, 2]).unwrap();
        assert_eq!(all.bytes(), 2 * EACH, "the shelf and the lane hold the same");
        all.forget(0);
        asks(&mut all, roomy(), 0, &PROMPT, &[5, 6, 5]).unwrap();
        assert_eq!(all.lane(0).missing(), 4, "one that is shown twice is made once");
        let why = asks(&mut all, full(), 1, &PROMPT, &[4]).unwrap_err();
        assert!(why.contains("pictures and clips of the running requests"), "{why}");
        assert!(all.shelf.held.is_empty() && all.lane(1).is_empty() && distinct(all.lane(1).iter()) == 0);
        assert_eq!(all.lane(0).missing(), 4, "the other lane goes on");
        assert_eq!(reads(&mut all, 0), [5, 6]);
    }

    /// Rows that are kept serve every place of the picture in a request, and only those still to be made
    /// are counted, each once.
    #[test]
    fn equal_pictures_of_a_request_share_what_is_kept() {
        let mut all = LaneInputs::new(1, LaneEncoder::Card).within(Room { row: 200, shelf: 100 * EACH });
        asks(&mut all, roomy(), 0, &PROMPT, &[1]).unwrap();
        assert_eq!(reads(&mut all, 0), [1]);
        all.forget(0);
        asks(&mut all, with(0), 0, &PROMPT, &[1, 1]).unwrap();
        assert_eq!((all.need(), rows(all.lane(0)), all.bytes()), (0, vec![Some(1), Some(1)], EACH));
        assert_eq!((reads(&mut all, 0), all.lane(0).reused()), (vec![], 2));
        // behind a beginning that the lane took over, the picture's later place still needs its rows
        asks(&mut all, roomy(), 0, &PROMPT, &[5, 5]).unwrap();
        assert_eq!(all.need(), 400);
        let mut ran = 0;
        all.prepare(0, 5..11, |_| { ran += 1; Ok(vec![]) }).unwrap();
        assert_eq!((ran, all.need()), (0, 400));
        assert!(all.prepare(0, 5..512, |x| Ok(vec![vec![*x[0]; 200]])).unwrap());
        assert_eq!((all.need(), all.lane(0).encoded), (0, 1));
    }

    /// Places that share one picture are bounded like others: a chat that shows it twice, with other words
    /// between them each time, does not fill the shelf with places.
    #[test]
    fn the_shelf_has_no_more_places_than_its_budget_pays_for() {
        let mut all = LaneInputs::new(1, LaneEncoder::Card).within(Room { row: 200, shelf: 3 * EACH });
        for text in 0..20 {
            let mut prompt = PROMPT;
            prompt[5] = text;
            asks(&mut all, roomy(), 0, &prompt, &[1, 1]).unwrap();
            assert_eq!(reads(&mut all, 0).len(), usize::from(text == 0), "the first place is found every time");
            all.forget(0);
            assert!(all.shelf.held.len() <= 3 && all.bytes() == EACH, "{} places", all.shelf.held.len());
        }
    }

    /// A request whose rows are all kept brings values all the same: the lanes beside it still need the
    /// room for their rows.
    #[test]
    fn a_request_of_kept_pictures_is_weighed_with_the_others() {
        let mut all = LaneInputs::new(2, LaneEncoder::Card).within(Room { row: 200, shelf: 100 * EACH });
        asks(&mut all, roomy(), 1, &PROMPT, &[1]).unwrap();
        reads(&mut all, 1);
        all.forget(1);
        asks(&mut all, roomy(), 0, &PROMPT, &[5]).unwrap();
        assert!(asks(&mut all, with(100), 1, &PROMPT, &[1]).unwrap_err().contains("running requests"));
        assert!(all.lane(1).is_empty() && all.lane(0).missing() == 2);
        // (one of text alone brings none)
        asks(&mut all, with(100), 1, &PROMPT, &[]).unwrap();
    }

    /// Two encoders of a load share the host: what both still have to make has to fit together, and what
    /// is kept goes in one order.
    #[test]
    fn two_encoders_are_weighed_together() {
        let new = || LaneInputs::<u16>::new(2, LaneEncoder::Card).within(Room { row: 200, shelf: 100 * EACH });
        let place = |of: &mut LaneInputs<u16>, lane: usize, x: u16| {
            of.bring(lane, vec![x]);
            of.place(lane, (&PROMPT, &[]), |_| Ok::<_, String>(vec![(1, 2)])).unwrap();
        };
        let (mut images, mut clips) = (new(), new());
        // each kind needs 400 bytes: one of them would fit
        (place(&mut images, 0, 1), place(&mut clips, 0, 2));
        assert!(admit_on(|| with(600), 0, &mut [&mut images]).is_ok());
        assert!(admit_on(|| with(600), 0, &mut [&mut images, &mut clips]).is_err());
        assert!(images.lane(0).is_empty() && clips.lane(0).is_empty());
        // kept, from the one used first: clip 3, image 4, clip 5
        for (clip, x) in [(true, 3), (false, 4), (true, 5)] {
            let of = if clip { &mut clips } else { &mut images };
            place(of, 0, x);
            reads(of, 0);
            of.forget(0);
        }
        // (a picture of another lane counts for a clip; two have to go until there is room)
        place(&mut images, 1, 6);
        place(&mut clips, 0, 7);
        let asked = std::cell::Cell::new(0);
        let host = || { asked.set(asked.get() + 1); with(if asked.get() < 3 { 600 } else { 1 << 39 }) };
        admit_on(host, 0, &mut [&mut images, &mut clips]).unwrap();
        assert!(images.shelf.held.is_empty());
        assert_eq!(clips.shelf.held.iter().map(|k| *k.input).collect::<Vec<_>>(), [5]);
    }

    /// Rows that are ready have their memory: a new request is weighed with what is still to be made, also
    /// when they get ready while it is.
    #[test]
    fn rows_that_are_ready_need_no_more_room() {
        let (thread, go, _log) = slow(2);
        let mut all = LaneInputs::new(2, LaneEncoder::Host(thread)).within(Room { row: 2, shelf: 100 * EACH });
        asks(&mut all, roomy(), 0, &PROMPT, &[4]).unwrap();
        assert!(all.prepare(0, 0..512, |_| panic!("nothing runs on the card")).unwrap());
        assert_eq!(all.need(), 4);
        all.bring(1, vec![6]);
        all.place(1, (&PROMPT, &[]), |_| Ok::<_, String>(vec![(1, 2)])).unwrap();
        let desk = match &all.encoder { LaneEncoder::Host(thread) => thread.desk.clone(), LaneEncoder::Card => unreachable!() };
        // (the other lane's rows come while the host is asked for the first time)
        let host = || {
            if desk.orders().bytes() == 0 {
                go.send(()).unwrap();
                drop(desk.bell.wait_timeout_while(desk.orders(), Duration::from_secs(20), |o| o.bytes() == 0).unwrap());
            }
            with(4)
        };
        admit_on(host, 1, &mut [&mut all]).unwrap();
        assert_eq!((all.need(), all.ready()), (4, 4));
        // the record has them before any lane asks again, and once they are taken they are the lane's
        let told = || desk.orders().told.bytes();
        assert_eq!((told(), all.told.bytes()), (4, 16));
        assert!(!all.prepare(0, 0..512, |_| panic!("nothing runs on the card")).unwrap());
        assert_eq!((told(), all.told.bytes(), all.need()), (0, 20, 4));
    }

    /// Rows that the host's thread made for a request that is gone are gone too, and those that no lane
    /// has taken yet are counted.
    #[test]
    fn rows_of_a_cancelled_request_are_not_kept_beside_the_card() {
        let (thread, go, _log) = slow(2);
        let mut all = LaneInputs::new(2, LaneEncoder::Host(thread)).within(Room { row: 200, shelf: 100 * EACH });
        let none = |_: &[Arc<u16>]| -> Result<Vec<Vec<u16>>, Fault> { panic!("nothing runs on the card") };
        asks(&mut all, roomy(), 0, &PROMPT, &[4]).unwrap();
        assert!(all.prepare(0, 0..512, none).unwrap());
        assert_eq!(all.bytes(), 8);
        go.send(()).unwrap();
        // (made, and not taken: the lane has not asked again)
        let until = Instant::now() + Duration::from_secs(20);
        while all.bytes() == 8 && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(all.bytes(), 8 + 4);
        all.forget(0);
        asks(&mut all, roomy(), 0, &PROMPT, &[]).unwrap();
        assert_eq!(all.bytes(), 0);
        // made only after its request is gone
        asks(&mut all, roomy(), 0, &PROMPT, &[6]).unwrap();
        assert!(all.prepare(0, 0..512, none).unwrap());
        all.forget(0);
        go.send(()).unwrap();
        asks(&mut all, roomy(), 1, &PROMPT, &[8]).unwrap();
        while all.prepare(1, 0..512, none).unwrap() {
            let _ = go.send(());
            all.waits(1, Duration::from_millis(50));
        }
        assert_eq!((rows(all.lane(1)), all.bytes()), (vec![Some(8)], 8 + 4));
    }

    /// The load asks for the shelf's room before the card is opened, from its geometry.
    #[test]
    fn a_load_asks_for_the_room_of_what_it_keeps() {
        let room = Room::of(1000, 6144, 2048);
        assert_eq!((room.row, room.stage().keeps, room.stage().scratch), (4096, 1000 * (6144 + 2048) * 2, 0));
        assert!(roomy().admit_load(&[room.stage()]).is_ok());
        assert!(with(1 << 20).admit_load(&[room.stage()]).unwrap_err().contains("kept for the next turns"));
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
    fn completed_media_orders_survive_until_their_lanes_read_them() {
        let inputs: Vec<_> = (0..16u16).map(Arc::new).collect();
        let (mut encoder, go, _log) = slow(inputs.len());
        for (lane, input) in inputs.iter().enumerate() {
            assert!(matches!(encoder.rows(lane, input), Ok(Encoded::Later)));
        }
        for _ in &inputs {
            go.send(()).unwrap();
        }
        // The encoder works in submission order. Wait for the last result before taking any.
        let deadline = Instant::now() + Duration::from_secs(5);
        while encoder.waits(inputs.len() - 1, deadline.saturating_duration_since(Instant::now())) {
            assert!(Instant::now() < deadline, "encoder stalled behind unread results");
        }
        for (lane, input) in inputs.iter().enumerate().rev() {
            match encoder.rows(lane, input) {
                Ok(Encoded::Came(rows, _)) if lane % 2 == 0 => assert_eq!(rows, [vec![**input; 2]]),
                Err(e) if lane % 2 == 1 => assert_eq!(e, format!("{lane} is broken")),
                _ => panic!("wrong result for lane {lane}"),
            }
        }
        assert!(encoder.desk.orders().open.is_empty());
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
