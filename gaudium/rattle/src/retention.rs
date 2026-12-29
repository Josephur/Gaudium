//! The load-time retention sizes of `rt/src/retention.rt`: one call for a whole load.

/// As `sizing.rt` has it: bytes, or that they do not fit 64 bits.
#[repr(C)]
#[derive(Clone, Copy)]
struct Size {
    ok: bool,
    bytes: u64,
}

const NO_SIZE: Size = Size { ok: false, bytes: 0 };

impl Size {
    fn get(self) -> Option<u64> {
        self.ok.then_some(self.bytes)
    }
}

/// As `sizing.rt` has it.
#[repr(C)]
#[derive(Clone, Copy)]
struct Places {
    code: u8,
    lanes: u64,
    all: u64,
    state: u64,
    chunks: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Plan {
    at: Places,
    packed: Size,
}

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gr_retention_plan(slots: u64, shelves: u64, rows: u64, lanes: u64, state_bytes: u64, chunk_rows: u64, chunk_bytes: *const u64, n: usize, caches: *mut Size, room: usize, plan: *mut Plan);
}

/// Why a load is not sized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// A cache chunk has no rows.
    NoRows,
    /// The positions, or their state copies together, do not fit 64 bits.
    TooLarge,
}

/// A sized load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sized {
    /// The positions of the lanes: the first shelf's position has this index.
    pub lane_places: u64,
    /// All positions.
    pub places: u64,
    /// Each cache on one shelf, in the order of the chunk sizes; `None` for one that does not fit 64 bits.
    pub caches: Vec<Option<u64>>,
    /// Every state copy and every cache of every shelf, without gaps; `None` if that does not fit 64 bits.
    pub packed: Option<u64>,
}

/// `lanes` lanes that keep `slots` positions each, beside `shelves` shelves of `rows` rows in chunks of `chunk_rows`:
/// a copy of `state_bytes` at every position, and on a shelf whole chunks of each cache, of which one has
/// `chunk_bytes[i]` bytes.
pub fn plan(slots: u64, shelves: u64, rows: u64, lanes: u64, state_bytes: u64, chunk_rows: u64, chunk_bytes: &[u64]) -> Result<Sized, Refused> {
    let mut caches = vec![NO_SIZE; chunk_bytes.len()];
    let mut plan = Plan { at: Places { code: u8::MAX, lanes: 0, all: 0, state: 0, chunks: 0 }, packed: NO_SIZE };
    // SAFETY: the library reads the chunk sizes during the call, writes at most as many sizes as there are chunk
    // sizes, and all of `plan`. It keeps nothing and never panics.
    unsafe { gr_retention_plan(slots, shelves, rows, lanes, state_bytes, chunk_rows, chunk_bytes.as_ptr(), chunk_bytes.len(), caches.as_mut_ptr(), caches.len(), &mut plan) };
    match plan.at.code {
        0 => Ok(Sized { lane_places: plan.at.lanes, places: plan.at.all, caches: caches.into_iter().map(Size::get).collect(), packed: plan.packed.get() }),
        1 => Err(Refused::NoRows),
        _ => Err(Refused::TooLarge),
    }
}
