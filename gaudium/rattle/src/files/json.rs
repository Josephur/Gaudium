//! The nodes that the JSON parser in Rattle writes, read one by one.
use std::mem::MaybeUninit;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Node {
    what: u64,
    at: u64,
}

#[repr(C)]
pub(crate) struct Wrong {
    pub(crate) code: u8,
    a: u8,
    b: u8,
    pub(crate) offset: usize,
}

#[repr(C)]
pub(crate) struct Parsed {
    pub(crate) n_nodes: usize,
    pub(crate) n_text: usize,
    pub(crate) wrong: Wrong,
}

/// Where a text goes on, as in `json.rt`.
#[repr(C)]
#[derive(Default)]
struct Rest {
    pos: usize,
    n_text: usize,
    depth: usize,
    objects: [u64; 2],
    done: usize,
}

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gr_json_part(b: *const u8, n: usize, utf8: bool, nodes: *mut Node, room: usize, text: *mut u8, text_room: usize, rest: *mut Rest, parsed: *mut Parsed);
}

/// What a text is made of, in its order.
pub enum Item<'a> {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(&'a str),
    /// The values follow, up to a `None`.
    Array,
    /// Keys and values follow, up to a `None`.
    Object,
}

impl Node {
    #[inline]
    pub(crate) fn kind(self) -> u8 {
        self.what as u8
    }

    #[inline]
    pub(crate) fn at(self) -> u64 {
        self.at
    }

    /// The string that this node stands for.
    #[inline]
    pub(crate) fn string<'a>(self, input: Text<'a>, text: &'a [u8]) -> &'a str {
        let from = if self.what as u8 == 6 { Text::Bytes(text) } else { input };
        from.get(self.at as usize, (self.what >> 8) as usize)
    }
}

/// Where the strings lie: in a text that was checked as a whole, or else in bytes, each to be checked.
#[derive(Clone, Copy)]
pub enum Text<'a> {
    Checked(&'a str),
    Bytes(&'a [u8]),
}

impl<'a> Text<'a> {
    #[inline]
    fn bytes(self) -> &'a [u8] {
        match self {
            Self::Checked(s) => s.as_bytes(),
            Self::Bytes(b) => b,
        }
    }

    #[inline]
    pub fn of(b: &'a [u8]) -> Self {
        std::str::from_utf8(b).map_or(Self::Bytes(b), Self::Checked)
    }

    #[inline(always)]
    pub(crate) fn get(self, at: usize, len: usize) -> &'a str {
        match self {
            Self::Checked(s) => &s[at..][..len],
            Self::Bytes(b) => std::str::from_utf8(&b[at..][..len]).expect("the parser checked it"),
        }
    }
}

/// Nodes in a part of a text. They stay in the nearest cache and are read while they are there; the library asks for
/// room for 136.
const PART: usize = 512;
/// Texts up to this size need no memory of the heap.
const SMALL: usize = 256;

/// The nodes of a text, read one by one.
pub struct Tape<'a> {
    input: Text<'a>,
    nodes: &'a mut [MaybeUninit<Node>; PART],
    /// Of `nodes`: the next one, and how many the library has written.
    at: usize,
    n: usize,
    /// The strings that had escapes, without them: room for as many bytes as the input has.
    text: &'a mut [MaybeUninit<u8>],
    /// Bytes of `text` that the library has written.
    n_text: usize,
    rest: Rest,
    wrong: Option<Wrong>,
}

/// Parses a text and gives its nodes to `read`. An error is its offset and its message; behind the first part `read`
/// has then seen the text end there, and its answer is dropped.
#[inline]
pub fn read<T>(input: Text, read: impl FnOnce(&mut Tape) -> T) -> Result<T, (usize, String)> {
    let mut nodes = [const { MaybeUninit::uninit() }; PART];
    let n = input.bytes().len();
    // an escape is longer than what it stands for. Memory that nothing is written to costs nothing
    let (mut small, mut large);
    let text = if n <= SMALL {
        small = [const { MaybeUninit::uninit() }; SMALL];
        &mut small[..]
    } else {
        large = Vec::with_capacity(n);
        large.spare_capacity_mut()
    };
    let mut tape = Tape { input, nodes: &mut nodes, at: 0, n: 0, text, n_text: 0, rest: Rest::default(), wrong: None };
    // most texts are one part
    if tape.part() {
        let answer = read(&mut tape);
        if tape.wrong.is_none() {
            return Ok(answer);
        }
    }
    let wrong = tape.wrong.expect("a text begins with a part or with an error");
    Err((wrong.offset, message(&wrong)))
}

impl Tape<'_> {
    /// Has the next nodes written. `false`: there are none, or the text is wrong from there on.
    // TODO(rusty-bends-overhaul): no more nodes and bytes of text are read than the library counted and had room for.
    #[inline(always)]
    fn part(&mut self) -> bool {
        if self.rest.done != 0 || self.wrong.is_some() {
            return false;
        }
        let b = self.input.bytes();
        // SAFETY: the library reads `b` and writes at most `PART` nodes and `text.len()` bytes of text, during the call
        // only, and all of `parsed`. No string of an earlier part is borrowed any more: `next` lends them out of `self`.
        let mut parsed = MaybeUninit::uninit();
        let parsed: Parsed = unsafe {
            gr_json_part(b.as_ptr(), b.len(), matches!(self.input, Text::Checked(_)), self.nodes.as_mut_ptr().cast(), PART, self.text.as_mut_ptr().cast(), self.text.len(), &mut self.rest, parsed.as_mut_ptr());
            parsed.assume_init()
        };
        (self.at, self.n) = (0, 0);
        if parsed.wrong.code != 0 {
            self.wrong = Some(parsed.wrong);
            return false;
        }
        assert!((1..=PART).contains(&parsed.n_nodes) && parsed.n_text <= self.text.len(), "a part has a value and no more than there was room for");
        (self.n, self.n_text) = (parsed.n_nodes, parsed.n_text);
        true
    }

    #[cold]
    #[inline(never)]
    fn more(&mut self) -> bool {
        self.part()
    }

    /// The next item; `None` where a container ends, and from an error on.
    #[allow(clippy::should_implement_trait)]
    #[inline(always)]
    pub fn next(&mut self) -> Option<Item<'_>> {
        if self.at == self.n && !self.more() {
            return None;
        }
        // SAFETY: `at` is below `n` here, and the library has written `n` nodes. Read in halves, as they were written:
        // the processor waits when both are read at once right after.
        let node = unsafe { self.nodes[self.at].assume_init_ref() };
        self.at += 1;
        Some(match node.what as u8 {
            0 => Item::Null,
            1 => Item::Bool(false),
            2 => Item::Bool(true),
            3 => Item::Int(node.at as i64),
            4 => Item::Float(f64::from_bits(node.at)),
            5 => Item::Str(self.input.get(node.at as usize, (node.what >> 8) as usize)),
            6 => {
                let written = &self.text[..self.n_text][node.at as usize..][..(node.what >> 8) as usize];
                // SAFETY: the library has written the first `n_text` bytes.
                let written = unsafe { std::slice::from_raw_parts(written.as_ptr().cast::<u8>(), written.len()) };
                Item::Str(std::str::from_utf8(written).expect("the parser checked it"))
            }
            7 => Item::Array,
            8 => Item::Object,
            _ => return None,
        })
    }
}

pub(crate) fn message(w: &Wrong) -> String {
    let (a, b) = (w.a as char, w.b as char);
    match w.code {
        1 => "trailing characters after JSON value".into(),
        2 => "unexpected end of input".into(),
        3 => format!("expected '{a}', found '{b}'"),
        4 => "truncated \\u escape".into(),
        5 => "invalid hex digit in \\u escape".into(),
        6 => "invalid UTF-8 in string".into(),
        7 => "unterminated escape sequence".into(),
        8 => "missing low surrogate after high surrogate".into(),
        9 => "invalid low surrogate".into(),
        10 => "invalid Unicode scalar value".into(),
        11 => format!("invalid escape '\\{a}'"),
        12 => "unterminated string".into(),
        13 => "expected digit in number".into(),
        14 => "expected digit after decimal point".into(),
        15 => "expected digit in exponent".into(),
        16 => "invalid UTF-8 in number".into(),
        17 => "invalid float".into(),
        18 => "JSON nesting exceeds maximum depth".into(),
        19 => "expected ',' or '}' in object".into(),
        20 => "expected ',' or ']' in array".into(),
        _ => format!("unexpected character '{a}'"),
    }
}
