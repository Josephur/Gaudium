//! The leaves of the PDF syntax (ISO 32000-1, 7.2 and 7.3): what stands at a cursor behind the white space and the
//! comments. A name, one of the two kinds of strings, a run of regular characters that is a number or a keyword,
//! or a delimiter that opens an array or a dictionary or closes something. What a leaf is made into, and the
//! arrays and dictionaries around it, is the lexer's ([`super::lex`]).
//!
//! The same reading exists in Rattle (`gaudium/rattle/rt/src/media/pdf_lex.rt`), proved never to read outside the
//! data. With the feature `rattle` a lexer reads its leaves there, some of them ahead in one call.

pub fn is_white(b: u8) -> bool {
    matches!(b, 0 | 9 | 10 | 12 | 13 | 32)
}

pub fn is_delim(b: u8) -> bool {
    matches!(
        b,
        b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
    )
}

pub(super) fn is_regular(b: u8) -> bool {
    !is_white(b) && !is_delim(b)
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// What stands at a cursor behind the white space and the comments: it begins at `at`, and the cursor is then at
/// `end` (with a `fail`, where reading stopped). `bytes` are those of a name or a string, `byte` is the first of the
/// others, and `number` says whether a word is written as a number is.
#[doc(hidden)]
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Leaf {
    pub(super) kind: u8,
    pub(super) fail: u8,
    pub(super) byte: u8,
    pub(super) number: u8,
    pub(super) at: usize,
    pub(super) end: usize,
    pub(super) bytes: Vec<u8>,
}

// The kinds of a leaf, as in gaudium/rattle/rt/src/media/pdf_lex.rt: the end of the data, `[`, `<<`, the two
// strings, a name, a closing delimiter (or `{`) that nothing opened, a byte that begins nothing, and a word.
pub(super) const END: u8 = 0;
pub(super) const ARRAY: u8 = 1;
pub(super) const DICT: u8 = 2;
pub(super) const HEX: u8 = 3;
pub(super) const LITERAL: u8 = 4;
pub(super) const NAME: u8 = 5;
pub(super) const CLOSER: u8 = 6;
pub(super) const STRAY: u8 = 7;
const WORD: u8 = 8;
/// A string that the data ends in, and a name or a string longer than the room.
pub(super) const OPEN: u8 = 1;
const OVER: u8 = 2;
/// A word that is a number without a point, and one with a point.
pub(super) const WHOLE: u8 = 1;
const REAL: u8 = 2;

fn peek(data: &[u8], pos: usize) -> Option<u8> {
    data.get(pos).copied()
}

/// Where the white space and the comments from `pos` on end.
pub(super) fn skip_ws(data: &[u8], mut pos: usize) -> usize {
    while let Some(b) = peek(data, pos) {
        if is_white(b) {
            pos += 1;
        } else if b == b'%' {
            while let Some(c) = peek(data, pos) {
                if c == b'\n' || c == b'\r' {
                    break;
                }
                pos += 1;
            }
        } else {
            break;
        }
    }
    pos
}

/// The run of regular characters at `pos`.
pub(super) fn word_at(data: &[u8], pos: usize) -> &[u8] {
    let start = pos.min(data.len());
    let mut end = start;
    while end < data.len() && is_regular(data[end]) {
        end += 1;
    }
    &data[start..end]
}

/// Refuses a string or name of `len` bytes about to grow by one past the room.
fn grow(len: usize, room: u64) -> Result<(), u8> {
    if gaudium_base::verified::pdf_below(len as u64, room) {
        Ok(())
    } else {
        Err(OVER)
    }
}

#[cfg(feature = "rattle")]
use gaudium_rattle::media::pdf_lex::{Leaves, AHEAD, AHEAD_BYTES, MOST_AHEAD};

/// The leaves that one call of Rattle read ahead of the cursor. A call there costs more than reading a short leaf,
/// so a lexer that is read on and on asks for more of them at a time.
#[cfg(feature = "rattle")]
struct Ahead {
    /// The first that is not taken, how many there are, where the first was read from (the end of the one before
    /// it), and where its bytes are.
    next: usize,
    n: usize,
    from: usize,
    bytes: usize,
    /// The data they were read in: where it lies and how long it is.
    data: (usize, usize),
    /// How many the last call asked for.
    asked: usize,
    /// For tests: this lexer reads in Rust alone, whatever `GAUDIUM_RATTLE` names.
    rust_alone: bool,
    read: Leaves,
}

/// What one call reads: the leaf at the cursor and those read ahead behind it.
#[cfg(feature = "rattle")]
#[doc(hidden)]
#[derive(Debug, PartialEq)]
pub struct Batch(Leaves);

#[cfg(feature = "rattle")]
gaudium_both::same_bits_by_eq!(Batch);

#[cfg(feature = "rattle")]
impl Ahead {
    const NONE: Ahead = Ahead { next: 0, n: 0, from: 0, bytes: 0, data: (0, 0), asked: 0, rust_alone: false, read: Leaves::NONE };

    /// Takes the next leaf with its bytes.
    fn take(&mut self) -> Leaf {
        let l = self.read.heads[self.next];
        let bytes = if l.n == 0 {
            Vec::new()
        } else if self.next == 0 && !self.read.long.is_empty() {
            std::mem::take(&mut self.read.long)
        } else {
            self.read.bytes[self.bytes..self.bytes + l.n].to_vec()
        };
        (self.next, self.from, self.bytes) = (self.next + 1, l.end, self.bytes + l.n);
        Leaf { kind: l.kind, fail: l.fail, byte: l.byte, number: l.number, at: l.at, end: l.end, bytes }
    }

    /// The leaf at `pos` of `data`, when it was read ahead.
    // TODO(rusty-bends-overhaul): a leaf that was read ahead is taken only where reading at the cursor gives the
    // same leaf: in the same data, from where it was read or where it begins, and with room for all its bytes.
    fn leaf_at(&mut self, data: &[u8], pos: usize, room: u64) -> Option<Leaf> {
        while self.next < self.n && self.data == (data.as_ptr() as usize, data.len()) {
            let l = &self.read.heads[self.next];
            if pos == self.from || pos == l.at {
                // read with another room: all its bytes fit in this one, or it is read again
                return ((l.n as u64) < room || !matches!(l.kind, HEX | LITERAL | NAME)).then(|| self.take());
            }
            if l.end > pos {
                return None;
            }
            // the cursor went past it in Rust: the `R` of a reference, the `>>` of a dictionary
            (self.next, self.from, self.bytes) = (self.next + 1, l.end, self.bytes + l.n);
        }
        None
    }
}

/// Reads the leaves of one lexer, in the language that `GAUDIUM_RATTLE` names.
pub(super) struct Reader {
    #[cfg(feature = "rattle")]
    ahead: Ahead,
}

impl Reader {
    pub(super) const NEW: Reader = Reader {
        #[cfg(feature = "rattle")]
        ahead: Ahead::NONE,
    };

    /// For tests: reads in Rust alone from now on, whatever `GAUDIUM_RATTLE` names.
    #[cfg(all(test, feature = "rattle"))]
    pub(super) fn rust_alone(&mut self) {
        self.ahead.rust_alone = true;
    }

    /// What stands at `pos` of `data`. A name or a string may have `room` bytes.
    // TODO(rusty-bends-overhaul): a leaf lies in `at..end` with `pos <= at <= end <= data.len()` (or nothing is
    // read), and a name or a string never holds `room` bytes or more (`leaf_at` in
    // gaudium/rattle/rt/src/media/pdf_lex.rt proves the first of the Rattle text; the second is compared with Rust).
    #[inline]
    #[cfg_attr(feature = "rattle", track_caller)]
    pub(super) fn leaf(&mut self, data: &[u8], pos: usize, room: u64) -> Leaf {
        #[cfg(feature = "rattle")]
        {
            // the common case by itself: the next leaf that was read ahead is at the cursor and has no bytes
            let ahead = &mut self.ahead;
            if let Some(l) = ahead.read.heads.get(ahead.next).filter(|_| ahead.next < ahead.n) {
                if l.n == 0 && !matches!(l.kind, HEX | LITERAL | NAME) && pos == ahead.from && ahead.data == (data.as_ptr() as usize, data.len()) {
                    let leaf = Leaf { kind: l.kind, fail: l.fail, byte: l.byte, number: l.number, at: l.at, end: l.end, bytes: Vec::new() };
                    (ahead.next, ahead.from) = (ahead.next + 1, leaf.end);
                    return leaf;
                }
            }
            ahead.leaf_by_side(data, pos, room)
        }
        #[cfg(not(feature = "rattle"))]
        leaf_in_rust(data, pos, room)
    }
}

#[cfg(feature = "rattle")]
impl Ahead {
    /// The leaf at `pos` of `data`: one that was read ahead, the first of those that Rattle reads now, or the one
    /// that Rust reads.
    #[inline(never)]
    #[track_caller]
    fn leaf_by_side(&mut self, data: &[u8], pos: usize, room: u64) -> Leaf {
        if let Some(leaf) = self.leaf_at(data, pos, room) {
            return leaf;
        }
        // a process that holds a card reads in Rust alone, leaf by leaf, without a word at the border for each
        if self.rust_alone || gaudium_both::both::side() == gaudium_both::both::Side::Rust || gaudium_both::both::closed() {
            return leaf_in_rust(data, pos, room);
        }
        // more than the last time when all of those were read, a few after a jump
        let all_read = self.next >= self.n && self.data == (data.as_ptr() as usize, data.len());
        let want = if all_read { (2 * self.asked).clamp(4, MOST_AHEAD) } else { 4 };
        let Batch(read) = gaudium_both::both::run(gaudium_both::both::Part::Media, want, || batch_in_rust(data, pos, room, want), || batch_in_rattle(data, pos, room, want));
        *self = Ahead { next: 0, n: read.n, from: pos, bytes: 0, data: (data.as_ptr() as usize, data.len()), asked: want, rust_alone: false, read };
        self.take()
    }
}

/// The leaf at `pos` and those that Rattle reads ahead behind it, `want` at most: one leaf at least.
#[cfg(feature = "rattle")]
#[doc(hidden)]
pub fn batch_in_rattle(data: &[u8], pos: usize, room: u64, want: usize) -> Batch {
    Batch(gaudium_rattle::media::pdf_lex::leaves(data, pos, room, want))
}

/// The same leaves, read in Rust: the leaf at `pos`, then those behind it that are whole within the bytes that are
/// read ahead and whose bytes have room, up to the first that fails.
#[cfg(feature = "rattle")]
#[doc(hidden)]
pub fn batch_in_rust(data: &[u8], pos: usize, room: u64, want: usize) -> Batch {
    let mut all = Leaves::NONE;
    let mut held = 0;
    let mut put = |all: &mut Leaves, l: Leaf| {
        all.heads[all.n] = gaudium_rattle::media::pdf_lex::Leaf { kind: l.kind, fail: l.fail, byte: l.byte, number: l.number, at: l.at, end: l.end, n: l.bytes.len() };
        all.n += 1;
        if l.bytes.len() > AHEAD_BYTES {
            all.long = l.bytes;
        } else {
            all.bytes[held..held + l.bytes.len()].copy_from_slice(&l.bytes);
            held += l.bytes.len();
        }
    };
    let first = leaf_in_rust(data, pos, room);
    let (mut from, mut taken) = (first.end, first.bytes.len());
    let alone = first.kind == END || first.fail != 0 || first.end > data.len();
    put(&mut all, first);
    if alone {
        return Batch(all);
    }
    // a leaf that ends where the bytes read ahead end may go on behind them: only the end of the data ends one
    let whole = data.len() - from <= AHEAD;
    let limit = if whole { data.len() } else { from + AHEAD };
    while all.n < want.clamp(1, MOST_AHEAD) {
        let leaf = leaf_in_rust(&data[..limit], from, room);
        taken += leaf.bytes.len();
        if leaf.fail != 0 || taken > AHEAD_BYTES || (!whole && (leaf.kind == END || leaf.end >= limit)) {
            break;
        }
        let last = leaf.kind == END;
        from = leaf.end;
        put(&mut all, leaf);
        if last {
            break;
        }
    }
    Batch(all)
}

/// Every leaf of `data` up to the first that fails, as one language reads them, some leaves at a time: for the
/// comparison and the race of the two in `crate::media_both`.
#[cfg(feature = "rattle")]
pub(crate) fn leaves(data: &[u8], rattle: bool, room: u64) -> Vec<Batch> {
    let (mut all, mut pos) = (Vec::<Batch>::new(), 0);
    loop {
        let want = [1, MOST_AHEAD, 2, 5][all.len() % 4];
        let batch = if rattle { batch_in_rattle(data, pos, room, want) } else { batch_in_rust(data, pos, room, want) };
        let l = batch.0.heads[batch.0.n.clamp(1, MOST_AHEAD) - 1];
        let last = l.kind == END || l.fail != 0 || l.end <= pos;
        pos = l.end;
        all.push(batch);
        if last {
            return all;
        }
    }
}

#[doc(hidden)]
pub fn leaf_in_rust(data: &[u8], pos: usize, room: u64) -> Leaf {
    let at = skip_ws(data, pos);
    let plain = |kind: u8, byte: u8, number: u8, end: usize| Leaf { kind, fail: 0, byte, number, at, end, bytes: Vec::new() };
    let Some(b) = peek(data, at) else {
        return plain(END, 0, 0, at);
    };
    let mut end = at + 1;
    let (kind, read) = match b {
        b'[' => return plain(ARRAY, b, 0, at + 1),
        b'<' if data.get(at + 1) == Some(&b'<') => return plain(DICT, b, 0, at + 2),
        b'<' => (HEX, hex_string(data, &mut end, room)),
        b'(' => (LITERAL, literal_string(data, &mut end, room)),
        b'/' => (NAME, name(data, &mut end, room)),
        b')' | b'>' | b']' | b'}' | b'{' => return plain(CLOSER, b, 0, at + 1),
        _ => {
            let w = word_at(data, at);
            if w.is_empty() {
                return plain(STRAY, b, 0, at + 1);
            }
            return plain(WORD, b, number_class(w), at + w.len());
        }
    };
    let (fail, bytes) = match read {
        Ok(bytes) => (0, bytes),
        Err(fail) => (fail, Vec::new()),
    };
    Leaf { kind, fail, byte: b, number: 0, at, end, bytes }
}

/// A name behind its `/`: regular characters, where `#` and two hexadecimal digits are one byte.
fn name(data: &[u8], pos: &mut usize, room: u64) -> Result<Vec<u8>, u8> {
    let mut out = Vec::new();
    while let Some(b) = peek(data, *pos) {
        if !is_regular(b) {
            break;
        }
        grow(out.len(), room)?;
        *pos += 1;
        if b == b'#' {
            let h = data.get(*pos).copied().and_then(hex_val);
            let l = data.get(*pos + 1).copied().and_then(hex_val);
            if let (Some(h), Some(l)) = (h, l) {
                out.push(h << 4 | l);
                *pos += 2;
                continue;
            }
        }
        out.push(b);
    }
    Ok(out)
}

/// A string in hexadecimal digits behind its `<`.
fn hex_string(data: &[u8], pos: &mut usize, room: u64) -> Result<Vec<u8>, u8> {
    let mut out = Vec::new();
    let mut hi: Option<u8> = None;
    loop {
        let Some(b) = peek(data, *pos) else {
            return Err(OPEN);
        };
        *pos += 1;
        if b == b'>' {
            break;
        }
        if let Some(v) = hex_val(b) {
            match hi.take() {
                Some(h) => {
                    grow(out.len(), room)?;
                    out.push(h << 4 | v)
                }
                None => hi = Some(v),
            }
        }
    }
    if let Some(h) = hi {
        out.push(h << 4);
    }
    Ok(out)
}

/// A string in parentheses behind its `(`.
fn literal_string(data: &[u8], pos: &mut usize, room: u64) -> Result<Vec<u8>, u8> {
    let mut out = Vec::new();
    let mut open = 1usize;
    loop {
        let Some(b) = peek(data, *pos) else {
            return Err(OPEN);
        };
        grow(out.len(), room)?;
        *pos += 1;
        match b {
            b'(' => {
                open += 1;
                out.push(b);
            }
            b')' => {
                open -= 1;
                if open == 0 {
                    break;
                }
                out.push(b);
            }
            b'\\' => {
                let Some(e) = peek(data, *pos) else {
                    return Err(OPEN);
                };
                *pos += 1;
                match e {
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'b' => out.push(8),
                    b'f' => out.push(12),
                    b'\r' => {
                        if peek(data, *pos) == Some(b'\n') {
                            *pos += 1;
                        }
                    }
                    b'\n' => {}
                    b'0'..=b'7' => {
                        let mut v = u32::from(e - b'0');
                        for _ in 0..2 {
                            match peek(data, *pos) {
                                Some(d @ b'0'..=b'7') => {
                                    v = v * 8 + u32::from(d - b'0');
                                    *pos += 1;
                                }
                                _ => break,
                            }
                        }
                        out.push(v as u8);
                    }
                    other => out.push(other),
                }
            }
            b'\r' => {
                // an end of line in a string is a line feed, whatever its bytes
                if peek(data, *pos) == Some(b'\n') {
                    *pos += 1;
                }
                out.push(b'\n');
            }
            _ => out.push(b),
        }
    }
    Ok(out)
}

/// Whether a word is written as a number is (`12`, `-3`, `.5`, `4.`, `+1.25`): [`WHOLE`] without a point,
/// [`REAL`] with one, 0 for anything else.
pub(super) fn number_class(w: &[u8]) -> u8 {
    let Some(&first) = w.first() else {
        return 0;
    };
    if !(first.is_ascii_digit() || matches!(first, b'+' | b'-' | b'.')) {
        return 0;
    }
    let body = if matches!(first, b'+' | b'-') {
        &w[1..]
    } else {
        w
    };
    if body.is_empty() || !body.iter().all(|c| c.is_ascii_digit() || *c == b'.') {
        return 0;
    }
    let dots = body.iter().filter(|c| **c == b'.').count();
    if dots > 1 || (dots == 1 && body.len() == 1) {
        return 0;
    }
    if dots == 0 {
        WHOLE
    } else {
        REAL
    }
}
