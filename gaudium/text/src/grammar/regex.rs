//! `pattern` and the fixed-shape string `format`s: a bounded subset of ECMA-262 regular
//! expressions compiled to one DFA over the bytes of a string's value (its UTF-8, after the JSON
//! escapes are decoded). Every pattern a string must match, and its length bounds, are folded
//! into the one DFA (a product), so the automaton follows a single state per string.
//!
//! Supported: literals, `.`, classes (`[...]`, `[^...]`, ranges, `\d \w \s \D \W \S` and the
//! escapes `\n \r \t \f \v \0 \xHH \uHHHH` and escaped punctuation), groups `( )`, `(?: )` and
//! `(?<name> )`, alternation `|`, the quantifiers `* + ? {n} {n,} {n,m}` (lazy forms too: they
//! match the same strings), and `^` / `$` at the start and end of a top-level alternative. As
//! JSON Schema requires, a pattern is not anchored unless it says so: it matches anywhere in the
//! string. Refused with the reason: backreferences, lookaround, word boundaries, anchors
//! elsewhere, ranges of more than [`MAX_CLASS_CHARS`] non-ASCII characters, and negated classes
//! that list non-ASCII characters. `\s` is the ASCII whitespace and `.` excludes only `\n` and
//! `\r`.
//!
//! A pattern is a client's input: its length, the NFA it expands to ([`MAX_NFA_STATES`], with
//! counted repetition expanded), the DFA's states ([`MAX_DFA_STATES`]) and the work of the
//! construction ([`MAX_BUILD_WORK`]) are all bounded, and a pattern past one is refused with the
//! numbers. The DFA keeps only states from which the string can still be completed, so every
//! byte it admits leaves a way to finish.

use std::collections::HashMap;

#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
#[path = "rattle/regex.rs"]
pub(super) mod rattle;

/// Bytes of one `pattern`.
pub const MAX_PATTERN_BYTES: usize = 4096;
/// NFA states the patterns of one string may expand to.
pub const MAX_NFA_STATES: usize = 20_000;
/// DFA states of one string's patterns and length bounds together.
pub const MAX_DFA_STATES: usize = 4096;
/// The largest count of a `{n,m}` quantifier.
pub const MAX_REPEAT: u32 = 1000;
/// Non-ASCII characters one class range may list.
pub const MAX_CLASS_CHARS: u32 = 256;
/// Groups inside each other: the parser and the construction follow them by recursion.
pub const MAX_GROUP_DEPTH: usize = 64;
/// Work units (NFA edges and states visited) of one DFA construction.
pub const MAX_BUILD_WORK: u64 = 200_000_000;

/// No transition.
pub const DEAD: u32 = u32::MAX;

/// A string's DFA over the decoded bytes of its value; state 0 is the start.
#[derive(Debug, Clone, PartialEq)]
pub struct Dfa {
    trans: Vec<u32>,
    accept: Vec<bool>,
}

impl Dfa {
    pub fn next(&self, s: u32, b: u8) -> u32 {
        self.trans
            .get(s as usize * 256 + b as usize)
            .copied()
            .unwrap_or(DEAD)
    }

/// The whole of `text` is a string the DFA admits.
    pub fn matches(&self, text: &[u8]) -> bool {
        let mut s = 0u32;
        for &b in text {
            s = self.next(s, b);
            if s == DEAD {
                return false;
            }
        }
        self.accepts(s)
    }

        pub fn accepts(&self, s: u32) -> bool {
        self.accept.get(s as usize).copied().unwrap_or(false)
    }

    pub fn states(&self) -> usize {
        self.accept.len()
    }

    /// The heap the DFA takes (what the grammar's budget is charged for it).
    pub fn bytes(&self) -> u64 {
        (self.trans.len() * 4 + self.accept.len()) as u64
    }
}

/// A set of characters: ASCII ones, every non-ASCII one, or listed non-ASCII ones.
#[derive(Debug, Clone, Default)]
struct Class {
    ascii: u128,
    non_ascii: bool,
    chars: Vec<char>,
}

impl Class {
    fn ascii_range(lo: u8, hi: u8) -> u128 {
        (lo..=hi).fold(0u128, |m, c| m | 1u128 << c)
    }
    fn digits() -> Self {
        Self { ascii: Self::ascii_range(b'0', b'9'), ..Self::default() }
    }
    fn word() -> Self {
        Self {
            ascii: Self::ascii_range(b'0', b'9')
                | Self::ascii_range(b'a', b'z')
                | Self::ascii_range(b'A', b'Z')
                | 1u128 << b'_',
            ..Self::default()
        }
    }
    fn space() -> Self {
        Self {
            ascii: [b' ', b'\t', b'\n', 0x0B, 0x0C, b'\r'].iter().fold(0u128, |m, &c| m | 1u128 << c),
            ..Self::default()
        }
    }
    /// The complement of an ASCII-only class.
    fn negated(self) -> Result<Self, String> {
        if !self.chars.is_empty() || self.non_ascii {
            return Err(NEGATED.into());
        }
        Ok(Self { ascii: !self.ascii, non_ascii: true, chars: Vec::new() })
    }
    fn any() -> Self {
        Self { ascii: u128::MAX, non_ascii: true, chars: Vec::new() }
    }
    fn dot() -> Self {
        Self { ascii: u128::MAX & !(1u128 << b'\n') & !(1u128 << b'\r'), non_ascii: true, chars: Vec::new() }
    }
    fn add(&mut self, o: &Class) {
        self.ascii |= o.ascii;
        self.non_ascii |= o.non_ascii;
        self.chars.extend_from_slice(&o.chars);
    }
    fn add_char(&mut self, c: char) {
        if c.is_ascii() {
            self.ascii |= 1u128 << c as u32;
        } else {
            self.chars.push(c);
        }
    }
}

// Why a pattern is refused.
const NEGATED: &str = "a negated class that lists non-ASCII characters is not supported";
const UNBALANCED: &str = "unbalanced ')'";
const DOLLAR: &str = "'$' is supported only at the end of an alternative";
const BELOW: &str = "a quantifier's {n,m} has m below n";
const TWICE: &str = "a quantifier follows a quantifier";
const EARLY: &str = "ends early";
const LOOK: &str = "lookahead and lookbehind are not supported";
const GROUP: &str = "a group is not closed";
const ANCHOR: &str = "'^' and '$' are supported only at the start and end of a top-level alternative";
const NOTHING: &str = "a quantifier has nothing to repeat";
const HEX: &str = "a hex escape needs hex digits";
const SURROGATE: &str = "a \\u escape names a surrogate, not a character";
const BACKSLASH: &str = "ends with '\\'";
const WORD: &str = "word boundaries (\\b, \\B) are not supported";
const BACK: &str = "backreferences are not supported";
const CLASS: &str = "a class is not closed";
const RANGE_SET: &str = "a class range ends in a set";
const ORDER: &str = "a class range is out of order";
const NO_STRING: &str = "admits no string a reply can write (with its length bounds and other patterns)";

fn about(pattern: &str, why: &str) -> String {
    format!("'{}': {why}", super::build::short(pattern))
}
fn counts_past() -> String {
    format!("a quantifier counts past {MAX_REPEAT}")
}
fn too_deep() -> String {
    format!("nests groups more than {MAX_GROUP_DEPTH} deep")
}
fn no_escape(c: char) -> String {
    format!("the escape '\\{c}' is not supported")
}
fn too_many_chars() -> String {
    format!("a class range lists more than {MAX_CLASS_CHARS} non-ASCII characters")
}
fn too_long() -> String {
    format!("is longer than {MAX_PATTERN_BYTES} bytes")
}
fn too_many_states() -> String {
    format!("expands to more than {MAX_NFA_STATES} NFA states")
}
fn too_many_states_together() -> String {
    format!("the string's patterns expand to more than {MAX_NFA_STATES} NFA states")
}
fn too_many_steps() -> String {
    format!("takes more than {MAX_BUILD_WORK} steps to compile")
}
fn too_many_automaton_states() -> String {
    format!("needs more than {MAX_DFA_STATES} automaton states (with its length bounds and other patterns)")
}

#[derive(Debug, Clone)]
enum Re {
    Empty,
    Char(char),
    Set(Class),
    Cat(Vec<Re>),
    Alt(Vec<Re>),
    Rep(Box<Re>, u32, Option<u32>),
}

struct Parser<'a> {
    s: Vec<char>,
    i: usize,
    src: &'a str,
    depth: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.s.get(self.i).copied()
    }
    fn peek_at(&self, k: usize) -> Option<char> {
        self.s.get(self.i + k).copied()
    }
    fn bump(&mut self) -> Option<char> {
        let c = self.peek();
        self.i += 1;
        c
    }
    fn err(&self, why: &str) -> String {
        about(self.src, why)
    }

    /// The whole pattern: top-level alternatives, each anchored where it says so.
    fn top(&mut self) -> Result<Re, String> {
        let mut alts = Vec::new();
        loop {
            let start = self.peek() == Some('^');
            if start {
                self.i += 1;
            }
            let mut body = self.cat(true)?;
            let end = self.peek() == Some('$');
            if end {
                self.i += 1;
            }
            match self.peek() {
                None | Some('|') => {}
                Some(')') => return Err(self.err(UNBALANCED)),
                Some(_) => return Err(self.err(DOLLAR)),
            }
            let any = || Re::Rep(Box::new(Re::Set(Class::any())), 0, None);
            if !start {
                body = Re::Cat(vec![any(), body]);
            }
            if !end {
                body = Re::Cat(vec![body, any()]);
            }
            alts.push(body);
            if self.bump().is_none() {
                break;
            }
        }
        Ok(if alts.len() == 1 { alts.pop().unwrap_or(Re::Empty) } else { Re::Alt(alts) })
    }

    fn alt(&mut self) -> Result<Re, String> {
        let mut alts = vec![self.cat(false)?];
        while self.peek() == Some('|') {
            self.i += 1;
            alts.push(self.cat(false)?);
        }
        Ok(if alts.len() == 1 { alts.pop().unwrap_or(Re::Empty) } else { Re::Alt(alts) })
    }

    /// A concatenation, up to `|`, `)` or (at the top level) a final `$`.
    fn cat(&mut self, top: bool) -> Result<Re, String> {
        let mut parts = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            if c == '$' && top && matches!(self.peek_at(1), None | Some('|')) {
                break;
            }
            let atom = self.atom()?;
            parts.push(self.quantified(atom)?);
        }
        Ok(Re::Cat(parts))
    }

    fn number(&mut self) -> Option<u32> {
        let start = self.i;
        let mut n: u32 = 0;
        while let Some(d) = self.peek().and_then(|c| c.to_digit(10)) {
            n = n.saturating_mul(10).saturating_add(d);
            self.i += 1;
        }
        (self.i > start).then_some(n)
    }

    fn quantified(&mut self, atom: Re) -> Result<Re, String> {
        let (min, max) = match self.peek() {
            Some('*') => {
                self.i += 1;
                (0, None)
            }
            Some('+') => {
                self.i += 1;
                (1, None)
            }
            Some('?') => {
                self.i += 1;
                (0, Some(1))
            }
            Some('{') => {
                let save = self.i;
                self.i += 1;
                let Some(lo) = self.number() else {
                    // not a quantifier: a literal brace (as ECMA-262 Annex B reads it)
                    self.i = save;
                    return Ok(atom);
                };
                let hi = if self.peek() == Some(',') {
                    self.i += 1;
                    self.number()
                } else {
                    Some(lo)
                };
                if self.peek() != Some('}') {
                    self.i = save;
                    return Ok(atom);
                }
                self.i += 1;
                if hi.is_some_and(|h| h < lo) {
                    return Err(self.err(BELOW));
                }
                if lo > MAX_REPEAT || hi.is_some_and(|h| h > MAX_REPEAT) {
                    return Err(self.err(&counts_past()));
                }
                (lo, hi)
            }
            _ => return Ok(atom),
        };
        // a lazy quantifier matches the same strings
        if self.peek() == Some('?') {
            self.i += 1;
        }
        if matches!(self.peek(), Some('*' | '+' | '?')) {
            return Err(self.err(TWICE));
        }
        Ok(Re::Rep(Box::new(atom), min, max))
    }

    fn atom(&mut self) -> Result<Re, String> {
        let Some(c) = self.bump() else {
            return Err(self.err(EARLY));
        };
        Ok(match c {
            '(' => {
                if self.peek() == Some('?') {
                    match (self.peek_at(1), self.peek_at(2)) {
                        (Some(':'), _) => self.i += 2,
                        (Some('<'), Some(n)) if n != '=' && n != '!' => {
                            // a named group: its name is skipped
                            while let Some(x) = self.bump() {
                                if x == '>' {
                                    break;
                                }
                            }
                        }
                        _ => return Err(self.err(LOOK)),
                    }
                }
                self.depth += 1;
                if self.depth > MAX_GROUP_DEPTH {
                    return Err(self.err(&too_deep()));
                }
                let inner = self.alt()?;
                self.depth -= 1;
                if self.bump() != Some(')') {
                    return Err(self.err(GROUP));
                }
                inner
            }
            ')' => return Err(self.err(UNBALANCED)),
            '[' => Re::Set(self.class()?),
            '.' => Re::Set(Class::dot()),
            '\\' => self.escape(false)?,
            '^' | '$' => return Err(self.err(ANCHOR)),
            '*' | '+' | '?' => return Err(self.err(NOTHING)),
            c => Re::Char(c),
        })
    }

    fn hex(&mut self, n: usize) -> Result<char, String> {
        let mut v = 0u32;
        for _ in 0..n {
            let d = self.bump().and_then(|c| c.to_digit(16)).ok_or_else(|| self.err(HEX))?;
            v = v * 16 + d;
        }
        char::from_u32(v).ok_or_else(|| self.err(SURROGATE))
    }

    /// The escape after a `\`; in a class, `\b` is a backspace.
    fn escape(&mut self, in_class: bool) -> Result<Re, String> {
        let Some(c) = self.bump() else {
            return Err(self.err(BACKSLASH));
        };
        Ok(match c {
            'd' => Re::Set(Class::digits()),
            'D' => Re::Set(Class::digits().negated()?),
            'w' => Re::Set(Class::word()),
            'W' => Re::Set(Class::word().negated()?),
            's' => Re::Set(Class::space()),
            'S' => Re::Set(Class::space().negated()?),
            'n' => Re::Char('\n'),
            'r' => Re::Char('\r'),
            't' => Re::Char('\t'),
            'f' => Re::Char('\x0c'),
            'v' => Re::Char('\x0b'),
            'b' if in_class => Re::Char('\x08'),
            '0' if !self.peek().is_some_and(|d| d.is_ascii_digit()) => Re::Char('\0'),
            'x' => Re::Char(self.hex(2)?),
            'u' => Re::Char(self.hex(4)?),
            'b' | 'B' => return Err(self.err(WORD)),
            '1'..='9' => return Err(self.err(BACK)),
            c if c.is_ascii_alphanumeric() => return Err(self.err(&no_escape(c))),
            c => Re::Char(c),
        })
    }

    fn class(&mut self) -> Result<Class, String> {
        let negate = self.peek() == Some('^');
        if negate {
            self.i += 1;
        }
        let mut set = Class::default();
        let mut first = true;
        loop {
            let Some(c) = self.bump() else {
                return Err(self.err(CLASS));
            };
            if c == ']' && !first {
                break;
            }
            first = false;
            let lo = match c {
                '\\' => match self.escape(true)? {
                    Re::Char(ch) => ch,
                    Re::Set(s) => {
                        set.add(&s);
                        continue;
                    }
                    _ => unreachable!("an escape is a character or a set"),
                },
                ']' => ']',
                c => c,
            };
            if self.peek() == Some('-') && !matches!(self.peek_at(1), Some(']') | None) {
                self.i += 1;
                let hi = match self.bump() {
                    Some('\\') => match self.escape(true)? {
                        Re::Char(ch) => ch,
                        _ => return Err(self.err(RANGE_SET)),
                    },
                    Some(h) => h,
                    None => return Err(self.err(CLASS)),
                };
                if hi < lo {
                    return Err(self.err(ORDER));
                }
                for ch in lo..=hi.min('\x7f') {
                    set.add_char(ch);
                }
                if hi > '\x7f' {
                    let from = (lo as u32).max(0x80);
                    if hi as u32 - from + 1 > MAX_CLASS_CHARS {
                        return Err(self.err(&too_many_chars()));
                    }
                    set.chars.extend((from..=hi as u32).filter_map(char::from_u32));
                }
            } else {
                set.add_char(lo);
            }
        }
        if negate {
            set = set.negated()?;
        }
        Ok(set)
    }
}

/// Parses one pattern (`Err`: why it is refused).
fn parse(src: &str) -> Result<Re, String> {
    if src.len() > MAX_PATTERN_BYTES {
        return Err(too_long());
    }
    let mut p = Parser { s: src.chars().collect(), i: 0, src, depth: 0 };
    let re = p.top()?;
    if p.i < p.s.len() {
        return Err(p.err(UNBALANCED));
    }
    Ok(re)
}

/// A regular expression for each fixed-shape `format` (`None`: not one).
pub fn format_pattern(format: &str) -> Option<&'static str> {
    super::in_both!(format.len(), format_pattern_in_rust(format), rattle::format_pattern(format))
}

pub(super) fn format_pattern_in_rust(format: &str) -> Option<&'static str> {
    Some(match format {
        "uuid" => "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$",
        "ipv4" => "^(25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])(\\.(25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])){3}$",
        _ => return None,
    })
}

#[derive(Default)]
struct Nfa {
    /// Per state: byte-range edges and epsilon edges.
    edges: Vec<Vec<(u8, u8, u32)>>,
    eps: Vec<Vec<u32>>,
}

impl Nfa {
    fn state(&mut self) -> Result<u32, String> {
        if self.edges.len() >= MAX_NFA_STATES {
            return Err(too_many_states());
        }
        self.edges.push(Vec::new());
        self.eps.push(Vec::new());
        Ok((self.edges.len() - 1) as u32)
    }

    fn bytes(&mut self, from: u32, to: u32, seq: &[(u8, u8)]) -> Result<(), String> {
        let mut cur = from;
        for (k, &(lo, hi)) in seq.iter().enumerate() {
            let next = if k + 1 == seq.len() { to } else { self.state()? };
            self.edges[cur as usize].push((lo, hi, next));
            cur = next;
        }
        Ok(())
    }

    fn set(&mut self, from: u32, to: u32, c: &Class) -> Result<(), String> {
        let mut b = 0u8;
        while b < 128 {
            if c.ascii & 1u128 << b != 0 {
                let lo = b;
                while b < 127 && c.ascii & 1u128 << (b + 1) != 0 {
                    b += 1;
                }
                self.edges[from as usize].push((lo, b, to));
            }
            b += 1;
        }
        if c.non_ascii {
            // every UTF-8 sequence of a non-ASCII scalar (RFC 3629, no surrogates)
            const T: (u8, u8) = (0x80, 0xBF);
            for seq in [
                &[(0xC2, 0xDF), T][..],
                &[(0xE0, 0xE0), (0xA0, 0xBF), T],
                &[(0xE1, 0xEC), T, T],
                &[(0xED, 0xED), (0x80, 0x9F), T],
                &[(0xEE, 0xEF), T, T],
                &[(0xF0, 0xF0), (0x90, 0xBF), T, T],
                &[(0xF1, 0xF3), T, T, T],
                &[(0xF4, 0xF4), (0x80, 0x8F), T, T],
            ] {
                self.bytes(from, to, seq)?;
            }
        } else {
            for &ch in &c.chars {
                let mut buf = [0u8; 4];
                let seq: Vec<(u8, u8)> = ch.encode_utf8(&mut buf).bytes().map(|x| (x, x)).collect();
                self.bytes(from, to, &seq)?;
            }
        }
        Ok(())
    }

    /// Thompson's construction of `re` between `from` and `to`.
    fn build(&mut self, re: &Re, from: u32, to: u32) -> Result<(), String> {
        match re {
            Re::Empty => self.eps[from as usize].push(to),
            Re::Char(c) => {
                let mut buf = [0u8; 4];
                let seq: Vec<(u8, u8)> = c.encode_utf8(&mut buf).bytes().map(|x| (x, x)).collect();
                self.bytes(from, to, &seq)?;
            }
            Re::Set(c) => self.set(from, to, c)?,
            Re::Cat(parts) => {
                let mut cur = from;
                for (k, p) in parts.iter().enumerate() {
                    let next = if k + 1 == parts.len() { to } else { self.state()? };
                    self.build(p, cur, next)?;
                    cur = next;
                }
                if parts.is_empty() {
                    self.eps[from as usize].push(to);
                }
            }
            Re::Alt(alts) => {
                for a in alts {
                    let (s, e) = (self.state()?, self.state()?);
                    self.eps[from as usize].push(s);
                    self.build(a, s, e)?;
                    self.eps[e as usize].push(to);
                }
            }
            Re::Rep(inner, min, max) => {
                let mut cur = from;
                for _ in 0..*min {
                    let next = self.state()?;
                    self.build(inner, cur, next)?;
                    cur = next;
                }
                match max {
                    None => {
                        let (s, e) = (self.state()?, self.state()?);
                        self.eps[cur as usize].push(s);
                        self.eps[cur as usize].push(to);
                        self.build(inner, s, e)?;
                        self.eps[e as usize].push(s);
                        self.eps[e as usize].push(to);
                    }
                    Some(max) => {
                        for _ in *min..*max {
                            let next = self.state()?;
                            self.eps[cur as usize].push(to);
                            self.build(inner, cur, next)?;
                            cur = next;
                        }
                        self.eps[cur as usize].push(to);
                    }
                }
            }
        }
        Ok(())
    }

    fn closure(&self, set: &mut Vec<u32>, work: &mut u64) {
        let mut seen: std::collections::HashSet<u32> = set.iter().copied().collect();
        let mut stack = set.clone();
        while let Some(s) = stack.pop() {
            *work += 1;
            for &t in &self.eps[s as usize] {
                if seen.insert(t) {
                    set.push(t);
                    stack.push(t);
                }
            }
        }
        set.sort_unstable();
    }
}

/// Bytes a JSON string can carry in its value: all but the control characters that have no
/// short escape (a `\u` escape is not admitted in a pattern-held string).
fn writable(b: u8) -> bool {
    b >= 0x20 || matches!(b, 0x08 | 0x09 | 0x0A | 0x0C | 0x0D)
}

/// After `matched` bytes of `pat`, the bytes of it matched once `b` follows (the longest prefix
/// of `pat` that ends the text).
fn advance(pat: &[u8], matched: usize, b: u8) -> usize {
    let mut k = matched;
    loop {
        if k < pat.len() && pat[k] == b {
            return k + 1;
        }
        if k == 0 {
            return 0;
        }
        // the longest proper prefix of pat[..k] that is also its suffix
        k = (1..k).rev().find(|&j| pat[..j] == pat[k - j..k]).unwrap_or(0);
    }
}

/// One DFA for a string that matches every pattern of `patterns`, holds `min ..= max`
/// characters (`max == u32::MAX`: no upper bound) and none of the byte strings of `avoid` (the
/// model's tool tags: the automaton never steers a reply into one). `Err((index, why))`: the
/// pattern refused (`usize::MAX`: the combination).
pub fn compile(patterns: &[&str], min: u32, max: u32, avoid: &[&[u8]]) -> Result<Dfa, (usize, String)> {
    let bytes = patterns.iter().map(|p| p.len()).sum();
    super::in_both!(bytes, compile_in_rust(patterns, min, max, avoid), rattle::compile(patterns, min, max, avoid))
}

pub(super) fn compile_in_rust(patterns: &[&str], min: u32, max: u32, avoid: &[&[u8]]) -> Result<Dfa, (usize, String)> {
    let mut nfas = Vec::with_capacity(patterns.len());
    let mut starts = Vec::with_capacity(patterns.len());
    let mut finals = Vec::with_capacity(patterns.len());
    let mut total = 0usize;
    for (k, p) in patterns.iter().enumerate() {
        let re = parse(p).map_err(|e| (k, e))?;
        let mut n = Nfa::default();
        let (s, e) = (n.state().map_err(|e| (k, e))?, n.state().map_err(|e| (k, e))?);
        n.build(&re, s, e).map_err(|e| (k, e))?;
        total += n.edges.len();
        if total > MAX_NFA_STATES {
            return Err((k, too_many_states_together()));
        }
        nfas.push(n);
        starts.push(s);
        finals.push(e);
    }
    let bounded = max != u32::MAX;
    // the length component counts characters (bytes that do not continue a UTF-8 sequence),
    // up to `max`, or saturating at `min` when there is no upper bound
    let cap_count = if bounded { max } else { min };
    let combo = |w: &str| (usize::MAX, w.to_string());
    let mut work: u64 = 0;
    // per pattern set, and per avoided string its matched bytes
    type Key = (Vec<Vec<u32>>, u32, Vec<u16>);
    let mut ids: HashMap<Key, u32> = HashMap::new();
    let mut keys: Vec<Key> = Vec::new();
    let mut start_sets = Vec::with_capacity(nfas.len());
    for (n, &s) in nfas.iter().zip(&starts) {
        let mut set = vec![s];
        n.closure(&mut set, &mut work);
        start_sets.push(set);
    }
    let unmatched = vec![0u16; avoid.len()];
    ids.insert((start_sets.clone(), 0, unmatched.clone()), 0);
    keys.push((start_sets, 0, unmatched));
    let mut trans: Vec<u32> = Vec::new();
    let mut accept: Vec<bool> = Vec::new();
    let mut i = 0usize;
    while i < keys.len() {
        let (sets, count, seen) = keys[i].clone();
        accept.push(
            count >= min
                && sets.iter().zip(&finals).all(|(set, f)| set.binary_search(f).is_ok()),
        );
        // per component, the states each byte moves to
        let mut moves: Vec<Vec<Vec<u32>>> = Vec::with_capacity(nfas.len());
        for (n, set) in nfas.iter().zip(&sets) {
            let mut by_byte: Vec<Vec<u32>> = vec![Vec::new(); 256];
            for &s in set {
                for &(lo, hi, t) in &n.edges[s as usize] {
                    work += u64::from(hi - lo) + 1;
                    for b in lo..=hi {
                        by_byte[b as usize].push(t);
                    }
                }
            }
            moves.push(by_byte);
        }
        if work > MAX_BUILD_WORK {
            return Err(combo(&too_many_steps()));
        }
        let mut closed: HashMap<(usize, Vec<u32>), Vec<u32>> = HashMap::new();
        let mut row = vec![DEAD; 256];
        for b in 0..=255u8 {
            if !writable(b) || moves.iter().any(|m| m[b as usize].is_empty()) {
                continue;
            }
            let mut next_seen = Vec::with_capacity(avoid.len());
            for (pat, &m) in avoid.iter().zip(&seen) {
                work += pat.len() as u64;
                next_seen.push(advance(pat, m as usize, b) as u16);
            }
            if next_seen.iter().zip(avoid).any(|(&m, pat)| m as usize == pat.len()) {
                continue;
            }
            let starts_char = b & 0xC0 != 0x80;
            let next_count = if !starts_char {
                count
            } else if bounded {
                if count >= max {
                    continue;
                }
                count + 1
            } else {
                (count + 1).min(cap_count)
            };
            let mut next_sets = Vec::with_capacity(nfas.len());
            for (k, n) in nfas.iter().enumerate() {
                let mut m = moves[k][b as usize].clone();
                m.sort_unstable();
                m.dedup();
                let set = match closed.get(&(k, m.clone())) {
                    Some(c) => c.clone(),
                    None => {
                        let mut c = m.clone();
                        n.closure(&mut c, &mut work);
                        closed.insert((k, m), c.clone());
                        c
                    }
                };
                next_sets.push(set);
            }
            let key = (next_sets, next_count, next_seen);
            let id = match ids.get(&key) {
                Some(&id) => id,
                None => {
                    if keys.len() >= MAX_DFA_STATES {
                        return Err(combo(&too_many_automaton_states()));
                    }
                    let id = keys.len() as u32;
                    ids.insert(key.clone(), id);
                    keys.push(key);
                    id
                }
            };
            row[b as usize] = id;
        }
        if work > MAX_BUILD_WORK {
            return Err(combo(&too_many_steps()));
        }
        trans.extend_from_slice(&row);
        i += 1;
    }
    // keep only the states from which an accepting state can be reached
    let n = accept.len();
    let mut live = accept.clone();
    let mut rev: Vec<Vec<u32>> = vec![Vec::new(); n];
    for s in 0..n {
        for b in 0..256 {
            let t = trans[s * 256 + b];
            if t != DEAD {
                rev[t as usize].push(s as u32);
            }
        }
    }
    let mut stack: Vec<u32> = (0..n as u32).filter(|&s| accept[s as usize]).collect();
    while let Some(s) = stack.pop() {
        for &p in &rev[s as usize] {
            if !live[p as usize] {
                live[p as usize] = true;
                stack.push(p);
            }
        }
    }
    if !live[0] {
        return Err(combo(NO_STRING));
    }
    for t in trans.iter_mut() {
        if *t != DEAD && !live[*t as usize] {
            *t = DEAD;
        }
    }
    Ok(Dfa { trans, accept })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matches(d: &Dfa, s: &str) -> bool {
        let mut st = 0u32;
        for b in s.bytes() {
            st = d.next(st, b);
            if st == DEAD {
                return false;
            }
        }
        d.accepts(st)
    }

    fn re(p: &str) -> Dfa {
        compile(&[p], 0, u32::MAX, &[]).unwrap()
    }

    #[test]
    fn patterns_match_as_ecma_262_searches_do() {
        let d = re("^[A-Z]{2}-\\d{3,4}$");
        for (s, want) in [("AB-123", true), ("AB-1234", true), ("AB-12", false), ("ab-123", false), ("AB-12345", false), ("xAB-123", false)] {
            assert_eq!(matches(&d, s), want, "{s}");
        }
        // unanchored: anywhere in the string
        let d = re("cat|dog");
        for (s, want) in [("a cat!", true), ("hotdog", true), ("cow", false), ("", false)] {
            assert_eq!(matches(&d, s), want, "{s}");
        }
        let d = re("^(?:ab)+c?$");
        for (s, want) in [("ab", true), ("ababc", true), ("abc c", false), ("a", false)] {
            assert_eq!(matches(&d, s), want, "{s}");
        }
        let d = re("^[^0-9]*$");
        assert!(matches(&d, "héllo wörld"));
        assert!(!matches(&d, "a1"));
        let d = re("^\\w+@example\\.(com|org)$");
        assert!(matches(&d, "me@example.com"));
        assert!(!matches(&d, "me@example.net"));
        let d = re("^.{2}$");
        assert!(matches(&d, "é!") && matches(&d, "日本") && !matches(&d, "日本語"));
        let d = re("^[α-ω]+$");
        assert!(matches(&d, "λόγος") == false && matches(&d, "λογος"));
        let d = re("^a{2,}?b$");
        assert!(matches(&d, "aaab") && !matches(&d, "ab"));
        let d = re("^\\u00e9\\x41$");
        assert!(matches(&d, "éA"));
        let d = re("^x{y}$");
        assert!(matches(&d, "x{y}"));
    }

    #[test]
    fn formats_have_their_shapes() {
        let uuid = compile(&[format_pattern("uuid").unwrap()], 0, u32::MAX, &[]).unwrap();
        assert!(matches(&uuid, "123e4567-e89b-12d3-a456-426614174000"));
        assert!(!matches(&uuid, "123e4567-e89b-12d3-a456-42661417400"));
        assert!(!matches(&uuid, "123e4567e89b12d3a456426614174000"));
        let ip = compile(&[format_pattern("ipv4").unwrap()], 0, u32::MAX, &[]).unwrap();
        for (s, want) in [("10.20.30.40", true), ("255.255.255.255", true), ("0.0.0.0", true), ("256.1.1.1", false), ("01.2.3.4", false), ("1.2.3", false)] {
            assert_eq!(matches(&ip, s), want, "{s}");
        }
        assert!(format_pattern("email").is_none());
    }

    #[test]
    fn patterns_and_lengths_fold_into_one_dfa_of_live_states() {
        let d = compile(&["^[a-z]+$", "x"], 2, 4, &[]).unwrap();
        for (s, want) in [("ax", true), ("xyzw", true), ("x", false), ("abcx", true), ("abcdx", false), ("ab", false)] {
            assert_eq!(matches(&d, s), want, "{s}");
        }
        // a dead end is never admitted: after "abcd" no byte leads to a match
        let mut st = 0;
        for b in "abcd".bytes() {
            st = d.next(st, b);
        }
        assert_eq!(st, DEAD);
        // nothing satisfies both
        let e = compile(&["^a+$", "^b+$"], 0, u32::MAX, &[]).unwrap_err();
        assert!(e.1.contains("admits no string"), "{e:?}");
        let e = compile(&["^a{3}$"], 0, 2, &[]).unwrap_err();
        assert!(e.1.contains("admits no string"), "{e:?}");
        // control characters other than the short escapes can not be written
        assert!(compile(&["^\\x01$"], 0, u32::MAX, &[]).is_err());
        assert!(matches(&re("^a\\nb$"), "a\nb"));
        // a tool tag is never written, and a pattern that needs one admits nothing
        let d = compile(&["^[<a-z/>]+$"], 0, u32::MAX, &[b"</p>"]).unwrap();
        assert!(matches(&d, "a</b>") && matches(&d, "</pp") && !matches(&d, "x</p>y"));
        assert!(compile(&["^x</p>$"], 0, u32::MAX, &[b"</p>"]).is_err());
    }

    #[test]
    fn unsupported_and_oversized_patterns_are_refused_with_the_reason() {
        for (p, why) in [
            ("(a)\\1", "backreferences"),
            ("a(?=b)", "lookahead"),
            ("\\bword", "word boundaries"),
            ("a^b", "'^'"),
            ("(ab", "not closed"),
            ("ab)", "unbalanced"),
            ("[^é]", "negated class"),
            ("a{3,2}", "below n"),
            ("a{1001}", "1000"),
            ("*a", "nothing to repeat"),
            ("\\q", "'\\q'"),
        ] {
            let e = compile(&[p], 0, u32::MAX, &[]).unwrap_err().1;
            assert!(e.contains(why), "{p}: {e}");
        }
        let e = compile(&["^[ab]*a[ab]{20}$"], 0, u32::MAX, &[]).unwrap_err();
        assert!(e.1.contains("automaton states") || e.1.contains("steps"), "{e:?}");
        let long = "a".repeat(MAX_PATTERN_BYTES + 1);
        assert!(compile(&[&long], 0, u32::MAX, &[]).unwrap_err().1.contains("longer than"));
        let big = "(((a{1000}){1000}){1000})";
        assert!(compile(&[big], 0, u32::MAX, &[]).unwrap_err().1.contains("NFA states"));
    }
}
