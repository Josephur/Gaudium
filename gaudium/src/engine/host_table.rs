//! One table in host memory for all cards of a server. It knows no model.
//!
//! A model whose steps read rows of a large table in host memory needs it once, however many cards hold the
//! model. So the server's process keeps the table ([`Kept`]): it alone fills it, chunk after chunk, and checks
//! it. Each card's process looks at the same memory ([`Seen`]) and can only read it. A chunk that is not there
//! (yet) is read from the files, so no card ever waits for the table and no reply depends on it. A card's
//! process that dies leaves nothing to clean up, and the memory goes when the last process is gone.
use crate::hostmem::HostMemory;
use crate::shared_mem::{page, SharedMap, SharedMem, SharedView};
use gaudium_base::process::Command;
use std::sync::{atomic::Ordering, Arc};

/// Where the worker of a card finds the tables its server keeps: their places, with commas between them.
pub const PLACES: &str = "GAUDIUM_SHARED_TABLES";

const MAGIC: u64 = 0x4754_4142_4c45_0001;
/// Words in front of the state of each chunk: magic, mark, bytes, bytes of a chunk, then chunks and bytes in
/// memory, and damaged chunks.
const WORDS: usize = 8;

const THERE: u64 = 1;
const DAMAGED: u64 = 2;

/// What the cards of a group share in host memory, as told to each of their workers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Share {
    /// Places of the tables. None: the rows are read from the files.
    pub places: Vec<String>,
    /// Bytes the prompts saved by all cards together may take beside the tables. `None`: nobody shared them
    /// out.
    pub prompts: Option<u64>,
}

/// The owner of what the cards of a group share. It lives as long as their engine.
pub trait Owner: Send {
    fn share(&self) -> Arc<Share>;

    /// The cards are loaded: the disk and the host's memory are free for the tables.
    fn loaded(&mut self) -> Result<(), String>;
}

/// Tells the worker `cmd` where the tables of its server are.
pub fn tell(cmd: &mut Command, share: &Share) {
    match share.places.is_empty() {
        true => cmd.env_remove(PLACES),
        false => cmd.env(PLACES, share.places.join(",")),
    };
    share.places.iter().for_each(|p| crate::shared_mem::pass(cmd, p));
}

/// The places this process was told.
pub fn told() -> Vec<String> {
    let places = std::env::var(PLACES).unwrap_or_default();
    places.split(',').map(str::trim).filter(|p| !p.is_empty()).map(str::to_owned).collect()
}

/// A mark of what `parts` say, the same in every process.
pub fn mark<'a>(parts: impl IntoIterator<Item = &'a [u8]>) -> u64 {
    // (FNV-1a. The length of a part goes in, so that parts cannot run into each other.)
    let step = |h: u64, b: u8| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    parts.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, part| {
        (part.len() as u64).to_le_bytes().iter().chain(part).fold(h, |h, &b| step(h, b))
    })
}

/// Milliseconds of a clock all processes of the host share, never 0.
fn now_ms() -> u64 {
    #[repr(C)]
    struct Time {
        s: i64,
        ns: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clock: i32, to: *mut std::ffi::c_void) -> i32;
    }
    const MONOTONIC: i32 = 1;
    let mut t = Time { s: 0, ns: 0 };
    // SAFETY: writes one `Time`.
    unsafe { clock_gettime(MONOTONIC, (&raw mut t).cast()) };
    (t.s * 1000 + t.ns / 1_000_000) as u64 + 1
}

/// When a card last read rows, and when it last had to read them from a file: the one that fills the table
/// gives way to it.
#[derive(Debug)]
pub struct Notes(SharedMap);

impl Notes {
    fn of(mem: &SharedMem) -> Result<Self, String> {
        let mut leave = HostMemory::read().admit("the notes of a shared table", page())?;
        mem.map(0, page(), &mut leave).map(Self)
    }

    pub fn lookup(&self) {
        self.0.words()[0].store(now_ms(), Ordering::Relaxed);
    }

    pub fn miss(&self) {
        self.0.words()[1].store(now_ms(), Ordering::Relaxed);
    }

    fn within(&self, word: usize, ms: u64) -> bool {
        let last = self.0.words()[word].load(Ordering::Relaxed);
        last != 0 && now_ms().saturating_sub(last) <= ms
    }

    /// Whether a card read rows in the last `ms`.
    pub fn looked_up(&self, ms: u64) -> bool {
        self.within(0, ms)
    }

    pub fn missed(&self, ms: u64) -> bool {
        self.within(1, ms)
    }
}

/// Where the parts of a table of `bytes` in chunks of `chunk` lie: one page of notes, the words, the chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    bytes: u64,
    chunk: u64,
}

impl Layout {
    fn new(bytes: u64, chunk: u64) -> Result<Self, String> {
        let l = Self { bytes, chunk };
        let fits = bytes > 0 && chunk > 0 && chunk.checked_add(page()).is_some() && l.chunks().checked_mul(l.stride()).is_some_and(|n| n < 1 << 60);
        fits.then_some(l).ok_or_else(|| format!("no shared table of {bytes} bytes in chunks of {chunk}"))
    }

    fn chunks(self) -> u64 {
        self.bytes.div_ceil(self.chunk)
    }

    fn head(self) -> u64 {
        (8 * (WORDS as u64 + self.chunks())).next_multiple_of(page())
    }

    fn stride(self) -> u64 {
        self.chunk.next_multiple_of(page())
    }

    /// Where chunk `i` begins, and its bytes.
    // TODO(rusty-bends-overhaul): chunks begin at a page, are disjoint, lie behind the words and hold the table.
    fn at(self, i: u64) -> Option<(u64, u64)> {
        (i < self.chunks()).then(|| (page() + self.head() + i * self.stride(), self.chunk.min(self.bytes - i * self.chunk)))
    }

    fn total(self) -> u64 {
        page() + self.head() + self.chunks() * self.stride()
    }
}

/// A table that this process keeps for all cards.
#[derive(Debug)]
pub struct Kept {
    mem: SharedMem,
    head: SharedMap,
    layout: Layout,
    pub notes: Notes,
}

impl Kept {
    /// Makes room for a table of `bytes` in chunks of `chunk`. It takes memory only as chunks are written.
    /// `mark`: what it holds, see [`mark`].
    pub fn make(mark: u64, bytes: u64, chunk: u64) -> Result<Self, String> {
        let layout = Layout::new(bytes, chunk)?;
        let mem = SharedMem::make(c"gaudium-table", layout.total())?;
        let mut leave = HostMemory::read().admit("the words of a shared table", layout.head())?;
        let head = mem.map(page(), layout.head(), &mut leave)?;
        for (i, word) in [mark, bytes, chunk].into_iter().enumerate() {
            head.words()[i + 1].store(word, Ordering::Relaxed);
        }
        head.words()[0].store(MAGIC, Ordering::Release);
        Ok(Self { notes: Notes::of(&mem)?, mem, head, layout })
    }

    pub fn place(&self) -> String {
        self.mem.place()
    }

    /// Room to write chunk `i`, with leave for its pages.
    pub fn chunk(&self, i: usize, leave: &mut crate::hostmem::Admitted) -> Result<SharedMap, String> {
        let (at, bytes) = self.layout.at(i as u64).ok_or_else(|| format!("no chunk {i} in a shared table"))?;
        self.mem.map(at, bytes, leave)
    }

    /// Chunk `i` is written and checked: the cards read it from now on.
    // TODO(rusty-bends-overhaul): a card reads a chunk only behind its last byte and its checksum.
    pub fn there(&self, i: usize) {
        let words = self.head.words();
        if words[WORDS + i].swap(THERE, Ordering::AcqRel) != THERE {
            words[4].fetch_add(1, Ordering::Relaxed);
            words[5].fetch_add(self.layout.at(i as u64).map_or(0, |(_, n)| n), Ordering::Relaxed);
        }
    }

    /// Chunk `i` is damaged: the cards read its rows from the files. One that was there keeps its memory: a
    /// card may be reading it at this moment, and a bad cell of the host's memory is not handed on.
    pub fn damaged(&self, i: usize) {
        let words = self.head.words();
        let before = words[WORDS + i].swap(DAMAGED, Ordering::AcqRel);
        if before == THERE {
            words[4].fetch_sub(1, Ordering::Relaxed);
            words[5].fetch_sub(self.layout.at(i as u64).map_or(0, |(_, n)| n), Ordering::Relaxed);
        } else {
            let _ = self.forget(i);
        }
        if before != DAMAGED {
            words[6].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Gives back the memory of a chunk that no card was told of.
    pub fn forget(&self, i: usize) -> Result<(), String> {
        let (at, bytes) = self.layout.at(i as u64).ok_or("no such chunk")?;
        if self.head.words()[WORDS + i].load(Ordering::Acquire) == THERE {
            return Err("cards read this chunk".into());
        }
        self.mem.give_back(at, bytes.next_multiple_of(page()))
    }
}

/// A table another process keeps.
#[derive(Debug)]
pub struct Seen {
    head: SharedView,
    data: SharedView,
    layout: Layout,
    pub notes: Notes,
}

impl Seen {
    /// The table marked `mark` among those at `places`: `bytes` long, in chunks of `chunk`.
    // TODO(rusty-bends-overhaul): a card reads only a table of its own checkpoint, format and layout.
    pub fn find(places: &[String], mark: u64, bytes: u64, chunk: u64) -> Result<Self, String> {
        let layout = Layout::new(bytes, chunk)?;
        for place in places {
            let mem = SharedMem::at(place)?;
            if mem.bytes() != layout.total() {
                continue;
            }
            let head = mem.look(page(), layout.head())?;
            if [0, 1, 2, 3].map(|i| head.word(i)) == [MAGIC, mark, bytes, chunk] {
                let first = page() + layout.head();
                return Ok(Self { head, data: mem.look(first, layout.total() - first)?, layout, notes: Notes::of(&mem)? });
            }
        }
        Err(format!("none of the {} tables the server keeps is the one of this checkpoint", places.len()))
    }

    /// The bytes of chunk `i`, if they are in memory.
    #[inline]
    pub fn chunk(&self, i: usize) -> Option<&[u8]> {
        if i as u64 >= self.layout.chunks() || self.head.word(WORDS + i) != THERE {
            return None;
        }
        let (at, bytes) = (i * self.layout.stride() as usize, self.layout.chunk.min(self.layout.bytes - i as u64 * self.layout.chunk));
        self.data.as_slice().get(at..at + bytes as usize)
    }

    pub fn chunks(&self) -> u64 {
        self.layout.chunks()
    }

    pub fn loaded_chunks(&self) -> u64 {
        self.head.word(4)
    }

    pub fn loaded_bytes(&self) -> u64 {
        self.head.word(5)
    }

    pub fn damaged_chunks(&self) -> u64 {
        self.head.word(6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hostmem::Admitted;

    fn leave() -> Admitted {
        Admitted::ask(1 << 20, 1 << 40).unwrap()
    }

    #[test]
    fn a_card_sees_a_chunk_from_its_last_byte_until_it_is_damaged() {
        let (bytes, chunk) = (2 * 5000 + 100, 5000);
        let kept = Kept::make(7, bytes, chunk).unwrap();
        let places = [Kept::make(8, bytes, chunk).unwrap(), kept];
        let names: Vec<String> = places.iter().map(Kept::place).collect();
        let (kept, seen) = (&places[1], Seen::find(&names, 7, bytes, chunk).unwrap());
        assert_eq!((seen.chunks(), seen.loaded_chunks()), (3, 0));
        for i in 0..3 {
            let mut room = kept.chunk(i, &mut leave()).unwrap();
            room.as_mut_slice().fill(i as u8 + 1);
            assert!(seen.chunk(i).is_none());
            kept.there(i);
            assert!(seen.chunk(i).unwrap().iter().all(|&b| b == i as u8 + 1));
        }
        assert_eq!([0, 1, 2, 3].map(|i| seen.chunk(i).map(<[u8]>::len)), [Some(5000), Some(5000), Some(100), None]);
        assert_eq!((seen.loaded_chunks(), seen.loaded_bytes(), seen.damaged_chunks()), (3, bytes, 0));
        assert!(kept.forget(1).is_err());
        let before = seen.chunk(1).unwrap();
        kept.damaged(1);
        assert!(seen.chunk(1).is_none() && before.iter().all(|&b| b == 2));
        assert_eq!((seen.loaded_chunks(), seen.loaded_bytes(), seen.damaged_chunks()), (2, bytes - 5000, 1));
        assert!(kept.chunk(3, &mut leave()).is_err());
        assert!(!kept.notes.looked_up(1000) && !kept.notes.missed(1000));
        seen.notes.miss();
        assert!(!kept.notes.looked_up(1000) && kept.notes.missed(1000));
    }

    #[test]
    fn another_table_is_not_taken_for_ones_own() {
        let kept = Kept::make(7, 9000, 5000).unwrap();
        let places = [kept.place()];
        for (mark, bytes, chunk) in [(8, 9000, 5000), (7, 8999, 5000), (7, 9000, 4999), (7, 0, 5000)] {
            assert!(Seen::find(&places, mark, bytes, chunk).is_err(), "{mark} {bytes} {chunk}");
        }
        assert!(Seen::find(&[], 7, 9000, 5000).is_err());
        drop(kept);
        assert!(Seen::find(&places, 7, 9000, 5000).is_err());
        assert_ne!(mark([&b"ab"[..], b"c"]), mark([&b"a"[..], b"bc"]));
    }
}
