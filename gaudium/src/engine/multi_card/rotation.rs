//! Prompt blocks in rotation: every card holds the whole model and reads whole blocks of the
//! prompt, card after card, all at the same time.
//!
//! A block needs two things of the rows before it, layer by layer: the recurrent state that the
//! block right before it leaves ([`Goes::Next`]) and the rows that all blocks before it appended to
//! the caches ([`Goes::All`]). So a card runs a layer or so behind the one that reads the block
//! before. Nothing inside a layer is split and no number is computed another way than on one card.
//!
//! - [`Rotation`]: which card reads which block. What follows the last block (the partial block, the
//!   reply) goes on on card 0.
//! - [`moves`]: between which launches of a block something leaves and has to arrive, found from what
//!   the launches read and write. A family says only which memory carries over ([`Carried`]).
//! - [`Board`]: host memory all cards of one group see. A card puts a thing there once, whoever
//!   needs it takes it from there, so the cost of sending does not grow with the cards.

use std::fs::{File, OpenOptions};
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The most cards of one group.
pub const MAX_CARDS: usize = 8;

/// Which card of `cards` reads which of `blocks` blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rotation {
    cards: usize,
    blocks: usize,
}

impl Rotation {
    pub fn new(cards: usize, blocks: usize) -> Result<Self, String> {
        if !(1..=MAX_CARDS).contains(&cards) {
            return Err(format!("prompt blocks go round 1 to {MAX_CARDS} cards, not {cards}"));
        }
        Ok(Self { cards, blocks })
    }

    pub fn cards(self) -> usize {
        self.cards
    }

    /// The card that reads `block`. `block == blocks` stands for what follows the last one.
    // TODO(rusty-bends-overhaul): two blocks fewer than `cards` apart have different cards, and what
    // follows the last block is card 0's.
    pub fn owner(self, block: usize) -> usize {
        // (counted from the end, so that the last card hands over to card 0)
        (block + self.cards - self.blocks % self.cards) % self.cards
    }

    /// The blocks whose rows arrive at the card of `block` just before it reads that one: all since
    /// its own last one.
    // TODO(rusty-bends-overhaul): over all blocks of a card and what follows the last, each block of
    // another card before them is named once.
    pub fn arriving(self, block: usize) -> Range<usize> {
        (block + 1).saturating_sub(self.cards)..block
    }
}

/// Who needs what a block leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Goes {
    /// The card that reads the next block: recurrent state.
    Next,
    /// Every card: rows of the append-only caches.
    All,
}

/// Memory that carries over from one block to the next: where a block leaves it and where the next
/// one finds it (the same place for rows of a cache).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Carried {
    pub goes: Goes,
    pub from: Range<u64>,
    pub to: Range<u64>,
}

/// What one launch reads and writes, as address ranges.
pub type Uses = [Vec<Range<u64>>; 2];

/// Things that leave behind launch `after` of a block and have to be there before launch `before` of the
/// next one. That is the number of launches for what no launch of a block reads, but a step behind the
/// last block does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Move {
    pub goes: Goes,
    pub after: usize,
    pub before: usize,
    /// Which of the [`Carried`] these are.
    pub what: Vec<usize>,
}

/// The moves from a block with these `launches` to one with those of `next`, which are the same where all
/// blocks are alike. Things that leave and arrive together are one move. What no launch writes is refused.
// TODO(rusty-bends-overhaul): every carried thing is in one move, no launch behind `after` writes it
// and none of `next` in front of `before` reads it.
pub fn moves(launches: &[Uses], next: &[Uses], carried: &[Carried]) -> Result<Vec<Move>, String> {
    let meets = |all: &[Range<u64>], one: &Range<u64>| all.iter().any(|r| r.start < one.end && one.start < r.end);
    let mut out: Vec<Move> = Vec::new();
    for (i, c) in carried.iter().enumerate() {
        let after = launches.iter().rposition(|[_, writes]| meets(writes, &c.from));
        let after = after.ok_or_else(|| format!("no launch of a block writes what goes on from {:#x}", c.from.start))?;
        // (a ring of which a launch writes some rows before one reads it has to be there in front of the first)
        // TODO(rusty-bends-overhaul): what arrives lands on nothing the block has written.
        let before = next.iter().position(|[reads, writes]| meets(reads, &c.to) || c.goes == Goes::Next && meets(writes, &c.to));
        let before = before.unwrap_or(next.len());
        match out.iter_mut().find(|m| (m.goes, m.after, m.before) == (c.goes, after, before)) {
            Some(m) => m.what.push(i),
            None => out.push(Move { goes: c.goes, after, before, what: vec![i] }),
        }
    }
    out.sort_by_key(|m| (m.before, m.after, m.goes));
    Ok(out)
}

const MAGIC: u64 = 0x5244_4252_4f54_0003;
const PAGE: usize = 4096;
/// Blocks of a card whose things the board holds at a time.
const KEPT: usize = 2;
/// Words at the start of the board: magic, shape, stop, the prompt that was dropped, the one in which
/// another user waits for a card, the first block the others do not read any more, then [`CARD_WORDS`] for each card.
const WORDS: usize = HEAD_WORDS + CARD_WORDS * MAX_CARDS;
const HEAD_WORDS: usize = 6;
/// Prompts whose prints a card keeps on the board at a time.
const PRINTS: usize = 4;
/// Where it is, what it is past, its process, and the prints.
const CARD_WORDS: usize = 3 + PRINTS;
/// Words in front of each place: the block it holds, and when its card began to put it there.
const PLACE_WORDS: usize = 2;

/// What every card of a group must agree on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    pub cards: usize,
    /// Bytes of each move.
    pub places: Vec<usize>,
    /// What each is, for messages.
    pub names: Vec<String>,
}

impl Shape {
    /// Where the places of one block of a card lie, and how long they are together.
    // TODO(rusty-bends-overhaul): places are page aligned and disjoint.
    fn offsets(&self) -> (Vec<usize>, usize) {
        let (mut offsets, mut at) = (Vec::with_capacity(self.places.len()), 0);
        for n in &self.places {
            offsets.push(at);
            at += n.next_multiple_of(PAGE);
        }
        (offsets, at)
    }

    /// Bytes of the words in front.
    fn head(&self) -> usize {
        (8 * (WORDS + PLACE_WORDS * self.cards * KEPT * self.places.len())).next_multiple_of(PAGE)
    }

    /// Bytes of the whole board.
    pub fn bytes(&self) -> usize {
        self.head() + self.cards * KEPT * self.offsets().1
    }

    fn mark(&self) -> u64 {
        // (FNV-1a: the same in every process, whatever it was built with)
        let words = [self.cards as u64, self.places.len() as u64].into_iter().chain(self.places.iter().map(|&n| n as u64));
        words.flat_map(u64::to_le_bytes).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
    }
}

unsafe extern "C" {
    fn mmap(addr: *mut std::ffi::c_void, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
}

struct Map {
    at: *mut u8,
    bytes: usize,
}

// SAFETY: the words are atomics, and a place is written by its card alone while its word says that no
// other one reads it ([`Board::post`], [`Board::take`]).
unsafe impl Send for Map {}
unsafe impl Sync for Map {}

impl Map {
    fn of(file: &File, bytes: usize) -> Result<Self, String> {
        const READ_WRITE: i32 = 3;
        const SHARED_AND_PRESENT: i32 = 1 | 0x8000;
        // SAFETY: `file` is at least `bytes` long, and the mapping lives as long as this value.
        let at = unsafe { mmap(std::ptr::null_mut(), bytes, READ_WRITE, SHARED_AND_PRESENT, file.as_raw_fd(), 0) };
        if at as usize == usize::MAX || at.is_null() {
            return Err(format!("map the board of {bytes} bytes: {}", std::io::Error::last_os_error()));
        }
        Ok(Self { at: at.cast(), bytes })
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: this value's own mapping.
        unsafe { munmap(self.at.cast(), self.bytes) };
    }
}

/// How long a card waited for a thing, and how long ago its card had begun to put it there once it
/// was used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Taken {
    pub waited: Duration,
    pub age: Duration,
}

/// Host memory that the cards of a group share, for what their blocks leave.
///
/// A card's things of its last [`KEPT`] blocks lie there. It writes over those of an older block only
/// when every other card is past its own next block, which needed them.
pub struct Board {
    map: Map,
    shape: Shape,
    offsets: Vec<usize>,
    stride: usize,
    card: usize,
    /// Counts the prompts, the same on every card.
    prompt: AtomicU64,
    /// The card that goes on behind the blocks of the prompt that is read now, and decides for all.
    home: AtomicUsize,
    /// The block this card is at.
    at: AtomicUsize,
    /// Things this card handed on or took in this prompt.
    count: AtomicU64,
    /// It stopped because the prompt was dropped or the card that goes on reads the rest alone.
    let_go: AtomicBool,
    /// How long it waits for one.
    patience: Duration,
}

/// The print of a card that does not read a prompt with the others.
const PASSED: u64 = 0;

impl Board {
    /// Card `card`'s view of the board in the file `path`, which card 0 makes. The others wait up to
    /// `load` for it. `patience`: for a thing of a prompt all cards read.
    pub fn open(path: &Path, shape: Shape, card: usize, load: Duration, patience: Duration) -> Result<Self, String> {
        if !(2..=MAX_CARDS).contains(&shape.cards) || card >= shape.cards || shape.places.contains(&0) || shape.names.len() != shape.places.len() {
            return Err(format!("no board for card {card} of {} with these places", shape.cards));
        }
        let bytes = shape.bytes();
        let say = |e: std::io::Error| format!("board {}: {e}", path.display());
        let file = if card == 0 {
            // (made under another name and long enough, so that nobody sees half of it)
            let part = path.with_extension("new");
            let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&part).map_err(say)?;
            file.set_len(bytes as u64).map_err(say)?;
            std::fs::rename(&part, path).map_err(say)?;
            file
        } else {
            let since = Instant::now();
            loop {
                match OpenOptions::new().read(true).write(true).open(path) {
                    Ok(file) => break file,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound && since.elapsed() < load => {
                        if crate::signals::term_requested() {
                            return Err("stop requested while waiting for the first card".into());
                        }
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    Err(e) => return Err(say(e)),
                }
            }
        };
        let there = file.metadata().map_err(say)?.len();
        if there != bytes as u64 {
            return Err(format!("the cards of a group differ: a board of {there} bytes, {bytes} expected"));
        }
        let board = Self::over(Map::of(&file, bytes)?, shape, card, patience);
        if card == 0 {
            board.word(1).store(board.shape.mark(), Ordering::Relaxed);
            board.word(0).store(MAGIC, Ordering::Release);
        }
        board.pid(card).store(u64::from(std::process::id()), Ordering::Release);
        board.wait(None, load, || "the first card".into(), || board.word(0).load(Ordering::Acquire) == MAGIC)?;
        if board.word(1).load(Ordering::Relaxed) != board.shape.mark() {
            return Err("the cards of a group exchange different things: their settings or versions differ".into());
        }
        Ok(board)
    }

    fn over(map: Map, shape: Shape, card: usize, patience: Duration) -> Self {
        let (offsets, stride) = shape.offsets();
        Self { map, shape, offsets, stride, card, prompt: AtomicU64::new(0), home: AtomicUsize::new(0), at: AtomicUsize::new(0), count: AtomicU64::new(0), let_go: AtomicBool::new(false), patience }
    }

    pub fn cards(&self) -> usize {
        self.shape.cards
    }

    pub fn card(&self) -> usize {
        self.card
    }

    /// This card's number in the [`Rotation`] of the prompt that is read now: 0 for the one that goes on.
    pub fn turn(&self) -> usize {
        (self.card + self.cards() - self.home.load(Ordering::Relaxed)) % self.cards()
    }

    /// The card with number `turn` in it.
    pub fn at_turn(&self, turn: usize) -> usize {
        (self.home.load(Ordering::Relaxed) + turn) % self.cards()
    }

    fn word(&self, i: usize) -> &AtomicU64 {
        debug_assert!(8 * i + 8 <= self.shape.head());
        // SAFETY: inside the mapping and aligned. All processes use these words as atomics only.
        unsafe { &*self.map.at.cast::<AtomicU64>().add(i) }
    }

    fn here(&self, card: usize) -> &AtomicU64 {
        self.word(HEAD_WORDS + CARD_WORDS * card)
    }

    /// What a card said `prompt` is. A card that passes some is ahead of a slow one that still compares
    /// an earlier one's, so there are several in turn.
    fn print(&self, card: usize, prompt: u64) -> &AtomicU64 {
        self.word(HEAD_WORDS + 3 + CARD_WORDS * card + (prompt % PRINTS as u64) as usize)
    }

    fn past(&self, card: usize) -> &AtomicU64 {
        self.word(HEAD_WORDS + 1 + CARD_WORDS * card)
    }

    fn pid(&self, card: usize) -> &AtomicU64 {
        self.word(HEAD_WORDS + 2 + CARD_WORDS * card)
    }

    /// Tells the others that this card gives up. They stop waiting with an error.
    pub fn stop(&self) {
        self.word(2).store(1, Ordering::Release);
    }

    /// The card that goes on alone decides that the prompt all cards read now ends here. The others learn of it before
    /// their next launch, and the group goes on with the next prompt.
    pub fn drop_prompt(&self) {
        debug_assert_eq!(self.turn(), 0);
        self.word(3).store(self.prompt.load(Ordering::Relaxed), Ordering::Release);
    }

    /// Whether that card ended the prompt that is read now.
    pub fn dropped(&self) -> bool {
        let prompt = self.prompt.load(Ordering::Relaxed);
        prompt > 0 && self.word(3).load(Ordering::Acquire) == prompt
    }

    /// Whether another user waits while the cards read the prompt that has `number` ([`Door::make_way`]).
    pub fn wanted(&self, number: u64) -> bool {
        number != 0 && self.word(4).load(Ordering::Acquire) == number
    }

    /// The card that goes on alone decides, before it hands on anything of its own `block`, that it also
    /// reads all behind that one. The others are free then.
    // TODO(rusty-bends-overhaul): every block is read by one card whose earlier blocks were all read: no
    // other card has begun one behind `block`, as that needs what `block` leaves.
    pub fn end_behind(&self, block: usize) {
        debug_assert_eq!(self.turn(), 0);
        self.word(5).store(self.mark(block + 1), Ordering::Release);
    }

    /// Whether that card reads `block` though it is another one's turn.
    fn ended(&self, block: usize) -> bool {
        let first = self.word(5).load(Ordering::Acquire);
        // (0: said in no prompt so far)
        first != 0 && first >> 32 == self.prompt.load(Ordering::Relaxed) && first <= self.mark(block)
    }

    /// This card comes to its own `block`. `false`: it is not to read it any more.
    pub fn start(&self, block: usize) -> bool {
        self.at.store(block, Ordering::Relaxed);
        let ended = self.ended(block);
        self.let_go.fetch_or(ended, Ordering::Relaxed);
        !ended
    }

    /// Whether this card stopped in this prompt because of [`Self::drop_prompt`] or [`Self::end_behind`]:
    /// that error is no failure.
    pub fn let_go(&self) -> bool {
        self.let_go.load(Ordering::Relaxed)
    }

    /// Waits until `ready`, for card `whom` if it is one's. `limit`: `Duration::MAX` for as long as that
    /// card lives.
    fn wait(&self, whom: Option<usize>, limit: Duration, what: impl Fn() -> String, ready: impl Fn() -> bool) -> Result<Duration, String> {
        let since = Instant::now();
        let mut looked = since;
        let mut turns = 0u32;
        loop {
            let ready = ready();
            // (looked at behind `ready`: the card that goes on says so before it hands on anything of its block)
            let ended = self.ended(self.at.load(Ordering::Relaxed));
            if ready && !ended {
                return Ok(since.elapsed());
            }
            let why = if ended {
                self.let_go.store(true, Ordering::Relaxed);
                Some("another card reads the rest alone".to_string())
            } else if self.word(2).load(Ordering::Acquire) != 0 {
                Some("another card of the group gave up".to_string())
            } else if self.dropped() {
                self.let_go.store(true, Ordering::Relaxed);
                Some("the prompt was cancelled".into())
            } else if crate::signals::term_requested() {
                Some("stop requested".into())
            } else if since.elapsed() > limit {
                Some(format!("nothing in {limit:?}"))
            } else if looked.elapsed() > Duration::from_millis(50) {
                looked = Instant::now();
                whom.filter(|&c| matches!(self.pid(c).load(Ordering::Acquire), pid if pid != 0 && !lives(pid))).map(|c| format!("the process of card {c} is gone"))
            } else {
                None
            };
            if let Some(why) = why {
                return Err(format!("card {} waited for {}, behind {} hand-overs of this prompt: {why}", self.card, what(), self.count.load(Ordering::Relaxed)));
            }
            turns += 1;
            if turns < 2000 { std::hint::spin_loop() } else { std::thread::sleep(Duration::from_micros(20)) }
        }
    }

    /// The word of a block of the prompt that is read now.
    fn mark(&self, block: usize) -> u64 {
        (self.prompt.load(Ordering::Relaxed) << 32) | (block as u64 + 1)
    }

    /// All cards begin to read the same prompt in the same way, which `print` stands for, and `home` goes
    /// on behind its blocks. None starts before all are here and agree. `false`: a card does not read
    /// this one ([`Self::pass`]), so no card may. `limit`: how long the others may take to come.
    // TODO(rusty-bends-overhaul): behind this no card needs a thing of an earlier prompt any more, no
    // card launches with another decision than the others, and all get the same answer.
    pub fn begin(&self, print: u64, home: usize, limit: Duration) -> Result<bool, String> {
        if home >= self.cards() {
            return Err(format!("card {home} of {} cannot go on", self.cards()));
        }
        self.home.store(home, Ordering::Relaxed);
        // (the print of a card that reads is odd or even as it falls, but never [`PASSED`])
        let own = (print ^ (home as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)).max(PASSED + 1);
        let prompt = self.arrive(own);
        let mut all = true;
        for card in 0..self.cards() {
            self.wait(Some(card), limit, || format!("card {card} to begin prompt {prompt}"), || self.here(card).load(Ordering::Acquire) >= prompt)?;
            let print = self.print(card, prompt).load(Ordering::Acquire);
            // TODO(rusty-bends-overhaul): a print that is compared is that of this prompt: its card writes
            // over it only after it was at the prompt `PRINTS - 1` behind this one.
            if self.here(card).load(Ordering::Acquire) >= prompt + PRINTS as u64 - 1 {
                self.stop();
                return Err(format!("card {card} is {} prompts ahead of card {} or more", PRINTS - 1, self.card));
            }
            match print {
                PASSED => all = false,
                other if other != own => {
                    self.stop();
                    return Err(format!("card {card} was given another prompt or another way to read it than card {}", self.card));
                }
                _ => {}
            }
        }
        Ok(all)
    }

    /// This card does not read the next prompt with the others, which learn it in [`Self::begin`] and do
    /// not wait for it. Every card calls this or `begin` once for each prompt.
    pub fn pass(&self) {
        self.arrive(PASSED);
    }

    fn arrive(&self, print: u64) -> u64 {
        let prompt = self.prompt.fetch_add(1, Ordering::Relaxed) + 1;
        self.count.store(0, Ordering::Relaxed);
        self.let_go.store(false, Ordering::Relaxed);
        self.at.store(0, Ordering::Relaxed);
        self.past(self.card).store(prompt << 32, Ordering::Relaxed);
        self.print(self.card, prompt).store(print, Ordering::Release);
        self.here(self.card).store(prompt, Ordering::Release);
        prompt
    }

    /// `(index of its first word, offset of its bytes)` of place `place` for `block` of `card`.
    // TODO(rusty-bends-overhaul): two places of different cards, moves or neighbouring blocks of one
    // card share no byte.
    fn place(&self, card: usize, block: usize, place: usize) -> (usize, usize) {
        let kept = block / self.cards() % KEPT;
        let n = card * KEPT + kept;
        (WORDS + PLACE_WORDS * (n * self.offsets.len() + place), self.shape.head() + n * self.stride + self.offsets[place])
    }

    /// Puts what `block` of this card leaves at `place`. `fill` writes all of its bytes.
    pub fn post(&self, block: usize, place: usize, fill: impl FnOnce(&mut [u8]) -> Result<(), String>) -> Result<(), String> {
        let bytes = *self.shape.places.get(place).ok_or("no such place on the board")?;
        // TODO(rusty-bends-overhaul): the block written over here is KEPT rounds old. A card that is past
        // any later block has taken what it needed of it.
        if let Some(old) = block.checked_sub(KEPT * self.cards()) {
            for card in (0..self.cards()).filter(|&c| c != self.card) {
                self.wait(Some(card), self.patience, || format!("card {card} to read past block {old}, to hand on {}", self.shape.names[place]), || self.past(card).load(Ordering::Acquire) > self.mark(old))?;
            }
        }
        let (word, at) = self.place(self.card, block, place);
        self.word(word).store(0, Ordering::Release);
        self.word(word + 1).store(now(), Ordering::Relaxed);
        // SAFETY: inside the mapping. Nobody reads the place: its word is 0, and whoever could still be
        // reading what lay there is past it.
        fill(unsafe { std::slice::from_raw_parts_mut(self.map.at.add(at), bytes) })?;
        self.word(word).store(self.mark(block), Ordering::Release);
        self.count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Waits for what `block` of `card` leaves at `place` and hands it to `use_it`.
    pub fn take(&self, card: usize, block: usize, place: usize, use_it: impl FnOnce(&[u8]) -> Result<(), String>) -> Result<Taken, String> {
        let bytes = *self.shape.places.get(place).ok_or("no such place on the board")?;
        let (word, at) = self.place(card, block, place);
        let want = self.mark(block);
        let waited = self.wait(Some(card), self.patience, || format!("{} of block {block} from card {card}", self.shape.names[place]), || self.word(word).load(Ordering::Acquire) == want)?;
        // SAFETY: inside the mapping, and its card writes there again only when this card is past `block`.
        use_it(unsafe { std::slice::from_raw_parts(self.map.at.add(at), bytes) })?;
        if self.word(word).load(Ordering::Acquire) != want {
            return Err(format!("{} of block {block} of card {card} was written over while it was read", self.shape.names[place]));
        }
        self.count.fetch_add(1, Ordering::Relaxed);
        Ok(Taken { waited, age: Duration::from_nanos(now().saturating_sub(self.word(word + 1).load(Ordering::Relaxed))) })
    }

    /// This card has read `block` and taken all it needs of the blocks before.
    pub fn done(&self, block: usize) {
        self.past(self.card).store(self.mark(block), Ordering::Release);
    }
}

/// The board of a group, for the process that hands out its requests.
pub struct Door(Map);

impl Door {
    /// `None`: the cards of the load do not read together.
    pub fn open(path: &Path) -> Result<Option<Self>, String> {
        let file = match OpenOptions::new().read(true).write(true).open(path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        if file.metadata().map_err(|e| e.to_string())?.len() < PAGE as u64 {
            return Err("the board of the cards is too short".into());
        }
        Map::of(&file, PAGE).map(|map| Some(Self(map)))
    }

    /// Another user waits for a card while they read the prompt that has `number`.
    pub fn make_way(&self, number: u64) {
        // SAFETY: a word of the first page, which all processes use as an atomic only.
        unsafe { &*self.0.at.cast::<AtomicU64>().add(4) }.store(number, Ordering::Release);
    }
}

/// Whether the process `pid` still runs (one that ended and that nobody has asked about is over).
fn lives(pid: u64) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| s.rsplit_once(") ").is_some_and(|(_, rest)| !rest.starts_with(['Z', 'X'])))
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LONG: Duration = Duration::from_secs(20);

    fn shape(cards: usize, places: &[usize]) -> Shape {
        Shape { cards, places: places.to_vec(), names: (0..places.len()).map(|i| format!("the state of layer {i}")).collect() }
    }

    #[test]
    fn every_card_has_its_turn_and_card_0_goes_on_behind_the_last_block() {
        for cards in 1..=MAX_CARDS {
            for blocks in 0..40 {
                let r = Rotation::new(cards, blocks).unwrap();
                assert_eq!(r.owner(blocks), 0);
                for b in 0..blocks {
                    assert_eq!(r.owner(b + cards), r.owner(b));
                    assert!((b + 1..b + cards).all(|c| r.owner(c) != r.owner(b)));
                }
                for card in 0..cards {
                    // what arrives at a card is every block of the others before its own last one, once
                    let own: Vec<_> = (0..=blocks).filter(|&b| r.owner(b) == card).collect();
                    let got: Vec<_> = own.iter().flat_map(|&b| r.arriving(b)).collect();
                    let want: Vec<_> = (0..own.last().copied().unwrap_or(0)).filter(|&b| r.owner(b) != card).collect();
                    assert_eq!(got, want, "{cards} cards, {blocks} blocks, card {card}");
                }
            }
        }
        assert!(Rotation::new(0, 3).is_err() && Rotation::new(MAX_CARDS + 1, 3).is_err());
    }

    #[test]
    fn a_move_lies_between_the_last_writer_and_the_first_reader() {
        let uses = |r: &[Range<u64>], w: &[Range<u64>]| [r.to_vec(), w.to_vec()];
        let launches = [
            uses(&[100..110], &[0..10]),
            uses(&[0..10], &[200..210]),
            uses(&[300..340], &[200..220, 300..340]),
            uses(&[300..340], &[]),
        ];
        let state = |from: Range<u64>, to| Carried { goes: Goes::Next, from, to };
        let all = [state(200..210, 100..110), state(210..220, 100..105), Carried { goes: Goes::All, from: 310..320, to: 310..320 }];
        let got = moves(&launches, &launches, &all).unwrap();
        assert_eq!(got, [Move { goes: Goes::Next, after: 2, before: 0, what: vec![0, 1] }, Move { goes: Goes::All, after: 2, before: 2, what: vec![2] }]);
        assert!(moves(&launches, &launches, &[state(500..510, 100..110)]).is_err());
        assert_eq!(moves(&launches, &launches, &[state(200..210, 500..510)]).unwrap()[0].before, launches.len());
        // what one launch writes a part of and a later one reads arrives in front of both
        assert_eq!(moves(&launches, &launches, &[state(0..10, 0..10)]).unwrap()[0].before, 0);
    }

    /// Threads stand for cards. Each block folds the block before and the rows of all earlier blocks
    /// into its own, layer by layer, and the card that goes on ends up with what one card computes alone.
    #[test]
    fn blocks_in_rotation_give_what_one_card_gives() {
        const LAYERS: usize = 5;
        let step = |state: u64, rows: &[u64], block: usize, layer: usize| {
            rows.iter().fold(state ^ (block as u64 * 31 + layer as u64), |h, r| h.wrapping_mul(0x100_0000_01b3) ^ r)
        };
        let alone = |blocks: usize| {
            let (mut state, mut rows) = ([7u64; LAYERS], vec![vec![]; LAYERS]);
            for b in 0..blocks {
                for l in 0..LAYERS {
                    let own = step(state[l], &rows[l], b, l);
                    rows[l].push(own);
                    state[l] = own.rotate_left(9);
                }
            }
            (state, rows)
        };
        let dir = std::env::temp_dir().join(format!("gaudium-rotation-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for cards in 2..=MAX_CARDS {
            let path = dir.join(format!("board-{cards}"));
            let shape = shape(cards, &[8; 2 * LAYERS]);
            let prompts = [1usize, 9, 2, 3, 9, 7, 0, 9, 23, 40, 9, 12];
            std::thread::scope(|scope| {
                for card in (0..cards).rev() {
                    let (path, shape) = (&path, shape.clone());
                    scope.spawn(move || {
                        let board = Board::open(path, shape, card, LONG, LONG).unwrap();
                        for (n, blocks) in prompts.into_iter().enumerate() {
                            // (now and then a card does not read along: then none does)
                            let missing = (n % 3 == 1).then_some((n + 1) % cards);
                            if missing == Some(card) {
                                board.pass();
                                continue;
                            }
                            let home = (5 * n) % cards;
                            assert_eq!(board.begin(blocks as u64, home, LONG).unwrap(), missing.is_none());
                            if missing.is_some() {
                                continue;
                            }
                            let card = board.turn();
                            let r = Rotation::new(cards, blocks).unwrap();
                            let (mut state, mut rows) = ([7u64; LAYERS], vec![vec![]; LAYERS]);
                            // (now and then another user waits: from its next own block on one card reads alone)
                            let waits = if n % 4 == 3 { blocks / 3 } else { usize::MAX };
                            let mut alone_from = None;
                            'blocks: for b in 0..=blocks {
                                if alone_from.is_none() && r.owner(b) != card {
                                    continue;
                                }
                                if alone_from.is_none() && b < blocks {
                                    if !board.start(b) {
                                        break;
                                    }
                                    if card == 0 && b >= waits {
                                        board.end_behind(b);
                                        alone_from = Some(b + 1);
                                    }
                                }
                                for l in 0..LAYERS {
                                    if alone_from.is_none_or(|from| b < from) {
                                        let get = |b: usize, place: usize| {
                                            let mut v = 0;
                                            board.take(board.at_turn(r.owner(b)), b, place, |x| { v = u64::from_le_bytes(x.try_into().unwrap()); Ok(()) }).map(|_| v)
                                        };
                                        let mut bring = || -> Result<(), String> {
                                            if b > 0 {
                                                state[l] = get(b - 1, l)?;
                                            }
                                            for b in r.arriving(b) {
                                                rows[l].push(get(b, LAYERS + l)?);
                                            }
                                            Ok(())
                                        };
                                        if let Err(e) = bring() {
                                            assert!(board.let_go() && card != 0, "{e}");
                                            break 'blocks;
                                        }
                                    }
                                    if b < blocks {
                                        let own = step(state[l], &rows[l], b, l);
                                        rows[l].push(own);
                                        state[l] = own.rotate_left(9);
                                        if alone_from.is_none_or(|from| b < from) {
                                            for (place, v) in [(l, own.rotate_left(9)), (LAYERS + l, own)] {
                                                board.post(b, place, |x| { x.copy_from_slice(&v.to_le_bytes()); Ok(()) }).unwrap();
                                            }
                                        }
                                    }
                                }
                                if alone_from.is_none_or(|from| b < from) {
                                    board.done(b);
                                }
                            }
                            if card == 0 {
                                assert_eq!((state, rows), alone(blocks), "{cards} cards, {blocks} blocks");
                            }
                        }
                    });
                }
            });
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_card_that_gives_up_or_reads_something_else_ends_the_wait_of_the_others() {
        let dir = std::env::temp_dir().join(format!("gaudium-rotation-stop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let open = |name: &str, card, patience| Board::open(&dir.join(name), shape(2, &[16]), card, LONG, patience).unwrap();
        let (a, b) = (open("stop", 0, LONG), open("stop", 1, LONG));
        a.stop();
        assert!(b.take(0, 0, 0, |_| Ok(())).unwrap_err().contains("gave up"));
        // another decision: no card starts
        let (a, b) = (open("other", 0, LONG), open("other", 1, LONG));
        std::thread::scope(|scope| {
            let a = scope.spawn(move || a.begin(1, 0, LONG).is_err());
            assert!(b.begin(2, 0, LONG).is_err() && a.join().unwrap());
        });
        // a card that passes one is ahead of the others: they still see what it said, or an error
        for (passes, fine) in [(1, true), (PRINTS - 1, false)] {
            let name = format!("ahead-{passes}");
            let (a, b) = (open(&name, 0, LONG), open(&name, 1, LONG));
            a.arrive(1);
            (0..passes).for_each(|_| a.pass());
            assert_eq!(b.begin(1, 0, LONG).is_ok(), fine);
            assert_eq!(a.word(2).load(Ordering::Relaxed) == 0, fine);
        }
        // a card that does not come: who, what and how far
        let (a, b) = (open("late", 0, LONG), open("late", 1, Duration::from_millis(100)));
        std::thread::scope(|scope| {
            let a = &a;
            scope.spawn(move || a.begin(1, 0, LONG).unwrap());
            b.begin(1, 0, LONG).unwrap();
        });
        a.post(0, 0, |_| Ok(())).unwrap();
        b.take(0, 0, 0, |_| Ok(())).unwrap();
        let why = b.take(0, 2, 0, |_| Ok(())).unwrap_err();
        assert!(why.contains("card 1 waited for the state of layer 0 of block 2 from card 0, behind 1 hand-overs"), "{why}");
        // a process that is over (no process has this number)
        a.pid(0).store(u64::from(u32::MAX), Ordering::Release);
        let b = open("late", 1, LONG);
        let why = b.take(0, 2, 0, |_| Ok(())).unwrap_err();
        assert!(why.contains("is gone"), "{why}");
        assert!(lives(u64::from(std::process::id())));
        let _a = open("shape", 0, LONG);
        assert!(Board::open(&dir.join("shape"), shape(2, &[17]), 1, Duration::from_secs(1), LONG).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn card_0_alone_drops_a_prompt_and_the_group_reads_the_next_one() {
        let dir = std::env::temp_dir().join(format!("gaudium-rotation-drop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("board");
        std::thread::scope(|scope| {
            for card in 0..3 {
                let path = &path;
                scope.spawn(move || {
                    let board = Board::open(path, shape(3, &[16]), card, LONG, LONG).unwrap();
                    board.begin(1, 0, LONG).unwrap();
                    assert!(!board.dropped() || card > 0);
                    if card == 0 {
                        board.drop_prompt();
                    } else {
                        // (its block is never read)
                        assert!(board.take(0, 0, 0, |_| Ok(())).unwrap_err().contains("cancelled"));
                    }
                    assert!(board.dropped());
                    board.begin(2, 0, LONG).unwrap();
                    assert!(!board.dropped());
                    if card == 0 {
                        board.post(0, 0, |x| { x.fill(7); Ok(()) }).unwrap();
                    } else {
                        board.take(0, 0, 0, |x| { assert_eq!(x, [7; 16]); Ok(()) }).unwrap();
                    }
                });
            }
        });
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
