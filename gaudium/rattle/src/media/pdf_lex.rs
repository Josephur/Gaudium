//! The words of a PDF file.

/// As `PdfLeaf` in `rt/src/media/pdf_lex.rt`, whose constants name `kind`, `fail` and `number`. `n`: the bytes of a
/// name or a string, none for one that fails.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Leaf {
    pub kind: u8,
    pub fail: u8,
    pub byte: u8,
    pub number: u8,
    pub at: usize,
    pub end: usize,
    pub n: usize,
}

extern "C" {
    fn gr_pdf_leaf(d: *const u8, n: usize, pos: usize, room: u64, out: *mut u8, out_room: usize) -> Leaf;
    fn gr_pdf_leaves(d: *const u8, n: usize, pos: usize, room: u64, leaves: *mut Leaf, leaves_room: usize, out: *mut u8, out_room: usize) -> usize;
}

/// As many leaves are read in one call, at most.
pub const MOST_AHEAD: usize = 32;
/// The room for the bytes of their names and strings.
pub const AHEAD_BYTES: usize = 256;
/// As `AHEAD` in the Rattle source: as many bytes behind the first leaf are read ahead.
pub const AHEAD: usize = 512;

/// What one call reads: the first `n` of `heads`, one leaf at least. The bytes of their names and strings stand in
/// `bytes` one behind the other. Only those of the first leaf may be more than the room there: they are `long` then,
/// and that leaf is alone.
#[derive(Clone, Debug)]
pub struct Leaves {
    pub n: usize,
    pub heads: [Leaf; MOST_AHEAD],
    pub bytes: [u8; AHEAD_BYTES],
    pub long: Vec<u8>,
}

impl Leaves {
    pub const NONE: Leaves =
        Leaves { n: 0, heads: [Leaf { kind: 0, fail: 0, byte: 0, number: 0, at: 0, end: 0, n: 0 }; MOST_AHEAD], bytes: [0; AHEAD_BYTES], long: Vec::new() };

    /// The leaves that were read, and the bytes of them.
    fn read(&self) -> (&[Leaf], &[u8]) {
        let heads = &self.heads[..self.n.min(MOST_AHEAD)];
        let held = if self.long.is_empty() { heads.iter().map(|h| h.n).sum::<usize>().min(AHEAD_BYTES) } else { 0 };
        (heads, &self.bytes[..held])
    }
}

impl PartialEq for Leaves {
    fn eq(&self, other: &Leaves) -> bool {
        self.read() == other.read() && self.long == other.long
    }
}

/// The leaf at `pos` behind the white space, and the leaves behind it that the library reads ahead in the same
/// call: `want` of them at most. A name or a string may have `room` bytes.
// TODO(rusty-bends-overhaul): no more leaves are read than the library counted and had room for (`gr_pdf_leaves`
// proves `result <= length leaves` of the Rattle text), and the bytes of a long first leaf are those it counted.
pub fn leaves(d: &[u8], pos: usize, room: u64, want: usize) -> Leaves {
    let mut all = Leaves::NONE;
    let want = want.clamp(1, MOST_AHEAD);
    // SAFETY: the library reads `d` and writes no more leaves and bytes than the rooms it is given, during the call only.
    all.n = unsafe { gr_pdf_leaves(d.as_ptr(), d.len(), pos, room, all.heads.as_mut_ptr(), want, all.bytes.as_mut_ptr(), AHEAD_BYTES) };
    assert!(all.n >= 1 && all.n <= want);
    let first = &mut all.heads[0];
    if first.fail != 0 {
        // a name or a string that is refused has no bytes
        first.n = 0;
    } else if first.n > AHEAD_BYTES {
        // its bytes had no room, so no leaf was read behind it: once more by itself, with the room it needs
        all.n = 1;
        all.long.reserve_exact(first.n);
        // SAFETY: as above.
        let again = unsafe { gr_pdf_leaf(d.as_ptr(), d.len(), pos, room, all.long.as_mut_ptr(), all.long.capacity()) };
        assert!(again.fail == 0 && again.n == first.n && again.n <= all.long.capacity());
        // SAFETY: there was room for all of them, so all of them were written.
        unsafe { all.long.set_len(again.n) };
    }
    all
}
