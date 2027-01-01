//! The free blocks of host memory of `gaudium_decisions::host_preflight`, as `rt/src/hostmem/free_blocks.rt` reads and
//! judges them.

/// As `free_blocks.rt` has it: nodes `first..=last`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Range {
    first: u64,
    last: u64,
}

/// As `free_blocks.rt` has it.
#[repr(C)]
#[derive(Clone, Copy)]
struct Node {
    node: u64,
    blocks: u64,
    zone: usize,
    range: usize,
}

/// As `free_blocks.rt` has it.
#[repr(C)]
#[derive(Clone, Copy)]
struct Read {
    code: u8,
    count: usize,
}

/// What `free_blocks.rt` says of a text, `BAD` for the rest.
const KNOWN: u8 = 0;
const EVERY: u8 = 1;
const BAD: u8 = 2;
const NO_ORDER: u32 = 255;

extern "C" {
    fn gr_free_blocks_order(page: u64) -> u32;
    fn gr_free_blocks_allowed(status: *const u8, len: usize, out: *mut Range, room: usize, read: *mut Read);
    fn gr_free_blocks_nodes(
        lists: *const u8, len: usize, every: bool, ranges: *const Range, ranges_len: usize, order: u32, out: *mut Node, room: usize, read: *mut Read,
    );
    fn gr_free_blocks_total(nodes: *const Node, len: usize) -> u64;
    fn gr_free_blocks_check(known: bool, free: u64) -> u8;
    fn gr_free_blocks_overall(block: bool, warn: bool, blocks: u8) -> u8;
}

/// Why the free blocks are not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unknown {
    PageSize,
    Status,
    Lists,
    NoZone,
}

/// The order of the blocks that an open needs, for a page size.
#[inline]
pub fn order(page_bytes: u64) -> Option<u32> {
    // SAFETY: a plain number; the library never panics.
    let order = unsafe { gr_free_blocks_order(page_bytes) };
    (order != NO_ORDER).then_some(order)
}

/// Each node that a process may use, with its free blocks of that order and up, from the texts of its
/// `/proc/self/status` and of `/proc/buddyinfo`.
pub fn nodes(status: &[u8], lists: &[u8], page_bytes: u64) -> Result<(u32, Vec<(u64, u64)>), Unknown> {
    let order = order(page_bytes).ok_or(Unknown::PageSize)?;
    let room = |text: &[u8], ends: u8| text.iter().filter(|&&b| b == ends).count() + 1;
    let mut ranges = vec![Range { first: 0, last: 0 }; room(status, b',')];
    let mut read = Read { code: BAD, count: 0 };
    // SAFETY: the library reads the text during the call, and writes no more ranges than there is room, and all of
    // `read`. It keeps nothing and never panics.
    unsafe { gr_free_blocks_allowed(status.as_ptr(), status.len(), ranges.as_mut_ptr(), ranges.len(), &mut read) };
    if read.code != KNOWN && read.code != EVERY {
        return Err(Unknown::Status);
    }
    let every = read.code == EVERY;
    ranges.truncate(read.count);
    let mut found = vec![Node { node: 0, blocks: 0, zone: 0, range: 0 }; room(lists, b'\n')];
    let mut read = Read { code: BAD, count: 0 };
    // SAFETY: as above, with the ranges as a second slice that is only read.
    unsafe {
        gr_free_blocks_nodes(
            lists.as_ptr(), lists.len(), every, ranges.as_ptr(), ranges.len(), order, found.as_mut_ptr(), found.len(), &mut read,
        )
    };
    if read.code != KNOWN {
        return Err(Unknown::Lists);
    }
    found.truncate(read.count);
    if found.is_empty() {
        return Err(Unknown::NoZone);
    }
    Ok((order, found.iter().map(|n| (n.node, n.blocks)).collect()))
}

/// The free blocks of all nodes together, as many as 64 bits hold.
pub fn total(nodes: &[(u64, u64)]) -> u64 {
    let nodes: Vec<Node> = nodes.iter().map(|&(node, blocks)| Node { node, blocks, zone: 0, range: 0 }).collect();
    // SAFETY: the library reads the slice during the call, keeps nothing and never panics.
    unsafe { gr_free_blocks_total(nodes.as_ptr(), nodes.len()) }
}

/// What the blocks say, in the order of `HpBlocksVerdict`. None: they are not known.
#[inline]
pub fn check(free: Option<u64>) -> u8 {
    // SAFETY: plain values; the library never panics.
    unsafe { gr_free_blocks_check(free.is_some(), free.unwrap_or(0)) }
}

/// What the checks before an open say together, in the order of `HpOverall`, from what the others say and the answer of
/// [`check`].
#[inline]
pub fn overall(block: bool, warn: bool, blocks: u8) -> u8 {
    // SAFETY: plain values; the library never panics.
    unsafe { gr_free_blocks_overall(block, warn, blocks) }
}
