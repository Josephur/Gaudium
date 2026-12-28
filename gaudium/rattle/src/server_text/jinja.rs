//! Chat templates: the parts of one in the order in which it is built.

/// A part of a template. Values and blocks stand behind their parts: a stack of values and one of blocks build it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part<'a> {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(&'a str),
    Name(&'a str),
    /// The last so many values.
    List(usize),
    /// The last so many keys with their values.
    Dict(usize),
    Attr(&'a str),
    Index,
    /// Which of the three parts are there.
    Slice([bool; 3]),
    /// The last so many values, and so many with a name.
    Call(usize, usize),
    Filter(&'a str, usize, usize),
    /// The last says whether it is behind a `not`.
    Test(&'a str, usize, usize, bool),
    Not,
    Neg,
    Binary(&'static str),
    /// A value, its condition and, if so, another value.
    Cond(bool),
    /// The last value belongs to this name.
    Keyword(&'a str),
    /// The value before the last one goes.
    Replace,
    Text(&'a str),
    Output,
    /// The name of something that is set or looped over.
    Target(&'a str),
    If,
    Elif,
    Else,
    End,
    /// So many targets, and whether there is a condition.
    For(usize, bool),
    Set(usize),
    SetAttr,
    SetBlock,
    /// Whether it has a default.
    Parameter(&'a str, bool),
    Macro(&'a str, usize),
    Do,
    Generation,
    Break,
    Continue,
}

/// The token at which something is wrong.
#[derive(Clone, Debug, PartialEq)]
pub enum Token<'a> {
    End,
    Name(&'a str),
    Str(String),
    Int(i64),
    Float(f64),
    Op(&'static str),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Wrong<'a> {
    /// The mark that is missing.
    Unclosed(&'static str),
    String,
    Number(&'a str),
    Character(char),
    Comment,
    Expected(&'static str, Token<'a>),
    NoName(Token<'a>),
    Unexpected(Token<'a>),
    NoValue,
    Attribute(Token<'a>),
    Colons,
    Subscript,
    Statement,
    Missing(&'static str),
    NoIn,
    OneName,
    Unknown(&'a str),
    Depth,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Item {
    kind: u8,
    what: u8,
    n: u32,
    m: u32,
    at: u64,
    len: u64,
}

#[repr(C)]
struct RawToken {
    kind: u8,
    what: u8,
    at: u64,
    n: u64,
}

#[repr(C)]
struct RawWrong {
    code: u8,
    what: u8,
    token: RawToken,
}

#[repr(C)]
struct Parsed {
    n_items: usize,
    n_text: usize,
    wrong: RawWrong,
}

extern "C" {
    fn gr_jinja_parse(src: *const u8, n: usize, items: *mut Item, room: usize, text: *mut u8, text_room: usize, out: *mut Parsed);
}

/// In the order of the library's numbers.
const OPS: [&str; 29] = [
    "**", "//", "==", "!=", "<=", ">=", "(", ")", "[", "]", "{", "}", ",", ":", ".", "|", "~", "+", "-", "*", "/", "%", "<", ">", "=", "or", "and",
    "in", "notin",
];
const ENDS: [&str; 7] = ["endif", "endif", "endfor", "endfor", "endset", "endmacro", "endgeneration"];

fn part<'a>(i: &Item, src: &'a str, text: &'a str) -> Part<'a> {
    let of = |s: &'a str| &s[i.at as usize..][..i.len as usize];
    let (n, m, yes) = (i.n as usize, i.m as usize, i.what != 0);
    match i.kind {
        0 => Part::None,
        1 => Part::Bool(false),
        2 => Part::Bool(true),
        3 => Part::Int(i.at as i64),
        4 => Part::Float(f64::from_bits(i.at)),
        5 => Part::Str(of(text)),
        6 => Part::Name(of(src)),
        7 => Part::List(n),
        8 => Part::Dict(n),
        9 => Part::Attr(of(src)),
        10 => Part::Index,
        11 => Part::Slice([0, 1, 2].map(|k| i.what >> k & 1 != 0)),
        12 => Part::Call(n, m),
        13 => Part::Filter(of(src), n, m),
        14 => Part::Test(of(src), n, m, yes),
        15 => Part::Not,
        16 => Part::Neg,
        17 => Part::Binary(OPS[i.what as usize]),
        18 => Part::Cond(yes),
        19 => Part::Keyword(of(src)),
        20 => Part::Replace,
        32 => Part::Text(of(src)),
        33 => Part::Output,
        34 => Part::Target(of(src)),
        35 => Part::If,
        36 => Part::Elif,
        37 => Part::Else,
        38 => Part::End,
        39 => Part::For(n, yes),
        40 => Part::Set(n),
        41 => Part::SetAttr,
        42 => Part::SetBlock,
        43 => Part::Parameter(of(src), yes),
        44 => Part::Macro(of(src), n),
        45 => Part::Do,
        46 => Part::Generation,
        47 => Part::Break,
        48 => Part::Continue,
        kind => unreachable!("no part of a template has the number {kind}"),
    }
}

fn wrong<'a>(w: &RawWrong, src: &'a str, text: &str) -> Wrong<'a> {
    let t = &w.token;
    let (at, n) = (t.at as usize, t.n as usize);
    let token = || match t.kind {
        0 => Token::End,
        1 => Token::Name(&src[at..][..n]),
        2 => Token::Str(text[at..][..n].into()),
        3 => Token::Int(t.at as i64),
        4 => Token::Float(f64::from_bits(t.at)),
        _ => Token::Op(OPS[t.what as usize]),
    };
    match w.code {
        1 => Wrong::Unclosed(if w.what == b'}' { "}}" } else { "%}" }),
        2 => Wrong::String,
        3 => Wrong::Number(&src[at..][..n]),
        4 => Wrong::Character(src[at..].chars().next().expect("a character stands there")),
        5 => Wrong::Comment,
        6 => Wrong::Expected(OPS[w.what as usize], token()),
        7 => Wrong::NoName(token()),
        8 => Wrong::Unexpected(token()),
        9 => Wrong::NoValue,
        10 => Wrong::Attribute(token()),
        11 => Wrong::Colons,
        12 => Wrong::Subscript,
        13 => Wrong::Statement,
        14 => Wrong::Missing(ENDS[w.what as usize]),
        15 => Wrong::NoIn,
        16 => Wrong::OneName,
        17 => Wrong::Unknown(&src[at..][..n]),
        18 => Wrong::Depth,
        code => unreachable!("a template has room for its parts ({code})"),
    }
}

/// Reads a template and gives its parts to `build`.
// TODO(rusty-bends-overhaul): a template has at most two parts for each of its bytes, and its strings no more bytes
// than it. No more is read than the library has written.
pub fn read<T>(src: &str, build: impl FnOnce(&mut dyn Iterator<Item = Part>) -> T) -> Result<T, Wrong<'_>> {
    // memory that nothing is written to costs nothing
    let mut items = Vec::<Item>::with_capacity(2 * src.len() + 2);
    let mut text = Vec::<u8>::with_capacity(src.len());
    let mut out = std::mem::MaybeUninit::uninit();
    // SAFETY: the library reads `src`, writes the parts and the bytes that it counts, as far as there is room, and all
    // of `out`.
    let out: Parsed = unsafe {
        gr_jinja_parse(src.as_ptr(), src.len(), items.as_mut_ptr(), items.capacity(), text.as_mut_ptr(), text.capacity(), out.as_mut_ptr());
        let out: Parsed = out.assume_init();
        assert!(out.n_items <= items.capacity() && out.n_text <= text.capacity(), "a template has room for its parts");
        items.set_len(out.n_items);
        text.set_len(out.n_text);
        out
    };
    let text = std::str::from_utf8(&text).expect("the strings are made of characters of the template");
    if out.wrong.code != 0 {
        return Err(wrong(&out.wrong, src, text));
    }
    Ok(build(&mut items.iter().map(|i| part(i, src, text))))
}
