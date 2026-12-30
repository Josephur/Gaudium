//! PDF objects and their syntax (ISO 32000-1, section 7.2 and 7.3): the lexer and the object
//! parser shared by the file reader, content streams and CMaps.
//!
//! Every recursion is bounded through the decision crate (`pdf_below`), and the parser never
//! indexes past its slice: a truncated or corrupt file ends in an `Err`, never in a panic.
//!
//! Every lexer is given a room for the memory its objects may take (an estimate: the bytes of
//! each string, name and key, and a fixed size for each object), charged through a verified
//! [`Budget`]; a string or an array that would grow past it is refused while it is read. Objects
//! are shared (`Rc`), so a lookup or a reference followed never copies a dictionary, an array or
//! a string, and a large dictionary is indexed by key, so reading and looking up its keys stays
//! linear.

use std::collections::HashMap;
use std::mem::size_of;
use std::rc::Rc;

pub use super::leaf::{is_delim, is_white};
use super::leaf::{skip_ws, word_at, Reader, ARRAY, CLOSER, DICT, END, HEX, LITERAL, NAME, OPEN, STRAY, WHOLE};
use super::{Budget, Fail, MAX_NEST};

/// A PDF object.
#[derive(Clone, Debug, PartialEq)]
pub enum Obj {
    Null,
    Bool(bool),
    Int(i64),
    Real(f64),
    Name(Rc<[u8]>),
    Str(Rc<[u8]>),
    Array(Rc<[Obj]>),
    Dict(Rc<Dict>),
    /// An indirect reference: object number and generation.
    Ref(u32, u16),
    /// A stream: its dictionary and where its raw (still encoded) data lies in the file.
    Stream(Rc<Stream>),
}

impl Default for Obj {
    fn default() -> Self {
        Obj::Null
    }
}

/// A dictionary: its entries in order (a key given twice keeps its last value), indexed by key
/// once it has more than a few.
#[derive(Clone, Debug, Default)]
pub struct Dict {
    entries: Vec<(Vec<u8>, Obj)>,
    /// Key to entry, filled once the dictionary has more than [`Dict::INDEX_AT`] entries.
    index: HashMap<Vec<u8>, usize>,
}

impl PartialEq for Dict {
    fn eq(&self, o: &Dict) -> bool {
        self.entries == o.entries
    }
}

/// A stream: its dictionary and the span of the file that holds its raw data. The data is not
/// copied: every decode reads it from the file and charges what it produces.
#[derive(Debug, PartialEq)]
pub struct Stream {
    pub dict: Dict,
    pub start: usize,
    pub end: usize,
}

impl Dict {
    /// Entries looked up by a scan below this many.
    const INDEX_AT: usize = 8;

    pub fn get(&self, key: &[u8]) -> Option<&Obj> {
        if self.index.is_empty() {
            self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        } else {
            self.index.get(key).map(|&i| &self.entries[i].1)
        }
    }

    fn position(&self, key: &[u8]) -> Option<usize> {
        if self.index.is_empty() {
            self.entries.iter().position(|(k, _)| k == key)
        } else {
            self.index.get(key).copied()
        }
    }

    /// Sets `key` (a key already there takes the new value in its place).
    pub fn set(&mut self, key: Vec<u8>, val: Obj) {
        if let Some(i) = self.position(&key) {
            self.entries[i].1 = val;
            return;
        }
        if !self.index.is_empty() {
            self.index.insert(key.clone(), self.entries.len());
        }
        self.entries.push((key, val));
        if self.index.is_empty() && self.entries.len() > Self::INDEX_AT {
            for (i, (k, _)) in self.entries.iter().enumerate() {
                self.index.insert(k.clone(), i);
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&[u8], &Obj)> {
        self.entries.iter().map(|(k, v)| (k.as_slice(), v))
    }
}

impl FromIterator<(Vec<u8>, Obj)> for Dict {
    fn from_iter<I: IntoIterator<Item = (Vec<u8>, Obj)>>(it: I) -> Dict {
        let mut d = Dict::default();
        for (k, v) in it {
            d.set(k, v);
        }
        d
    }
}

/// The memory one parsed object is charged for, besides its bytes (the object itself and the
/// shared allocation that holds a string, a name, an array or a dictionary).
pub const OBJ_COST: u64 = (size_of::<Obj>() + 2 * size_of::<usize>()) as u64;
/// The memory one dictionary entry is charged for, besides twice its key (the entry and its
/// index slot hold one copy each).
pub const ENTRY_COST: u64 = (size_of::<(Vec<u8>, Obj)>() + 4 * size_of::<usize>()) as u64;

/// The accessors read a value as it is: one that may be an indirect reference (any member of
/// the object model the specification does not require to be direct) is first resolved through
/// `Doc::get`, `Doc::entry` or `Doc::direct`.
impl Obj {
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Obj::Int(i) => Some(*i),
            Obj::Real(r) if r.is_finite() && r.fract() == 0.0 && r.abs() < 9.0e15 => {
                Some(*r as i64)
            }
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Obj::Int(i) => Some(*i as f64),
            Obj::Real(r) if r.is_finite() => Some(*r),
            _ => None,
        }
    }

    pub fn as_name(&self) -> Option<&[u8]> {
        match self {
            Obj::Name(n) => Some(n),
            _ => None,
        }
    }

    pub fn as_dict(&self) -> Option<&Dict> {
        match self {
            Obj::Dict(d) => Some(d),
            Obj::Stream(s) => Some(&s.dict),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Obj]> {
        match self {
            Obj::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// One token of a content stream or CMap: an operand or an operator.
#[derive(Clone, Debug, PartialEq)]
pub enum Token {
    Obj(Obj),
    /// A bare keyword (an operator such as `Tj`, or `begincodespacerange`).
    Op(Vec<u8>),
}

/// A cursor over PDF bytes, with the memory its objects may take.
pub struct Lexer<'a> {
    pub data: &'a [u8],
    pub pos: usize,
    /// A copy of the document's object budget: the objects read are charged to it, and the
    /// caller charges what they took ([`Lexer::spent`]) to the document's own budget.
    mem: Budget,
    /// What the budget had spent when this lexer started.
    from: u64,
    /// Reads the leaves, in Rust or in Rattle.
    leaves: Reader,
}

impl<'a> Lexer<'a> {
    /// A lexer at `pos` whose objects are charged to (a copy of) `mem`.
    pub fn new(data: &'a [u8], pos: usize, mem: Budget) -> Self {
        Lexer {
            data,
            pos: pos.min(data.len()),
            mem,
            from: mem.used(),
            leaves: Reader::NEW,
        }
    }

    /// A lexer that reads only keywords and unsigned numbers (no object may be read with it).
    pub fn words(data: &'a [u8], pos: usize) -> Self {
        Lexer::new(
            data,
            pos,
            Budget::new(0, "its objects take", "bytes", super::INFLATE_FLAG),
        )
    }

    /// The memory the objects read so far take.
    pub fn spent(&self) -> u64 {
        gaudium_base::decisions::pdf_budget_spent(self.from, self.mem.used())
    }

    /// Starts the count again from (a copy of) `mem`, the document's budget as it is now: the
    /// objects read so far are dropped (a content stream drops its operands at each operator, a
    /// CMap at each entry), and what the document has charged since takes its room.
    pub fn restart(&mut self, mem: Budget) {
        self.mem = mem;
        self.from = mem.used();
    }

    fn charge(&mut self, n: u64) -> Result<(), Fail> {
        self.mem.take(n)
    }

    pub fn peek(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }

    /// Skips white space and comments.
    pub fn skip_ws(&mut self) {
        self.pos = skip_ws(self.data, self.pos);
    }

    /// The next run of regular characters (a keyword or a number), without consuming it.
    fn word_at(&self, pos: usize) -> &'a [u8] {
        word_at(self.data, pos)
    }

    /// Consumes `kw` if it is the next word.
    pub fn eat_keyword(&mut self, kw: &[u8]) -> bool {
        self.skip_ws();
        if self.word_at(self.pos) == kw {
            self.pos += kw.len();
            true
        } else {
            false
        }
    }

    /// An unsigned integer word at the cursor (used for `N G obj` headers and xref tables).
    pub fn read_uint(&mut self) -> Option<u64> {
        self.skip_ws();
        let w = self.word_at(self.pos);
        if w.is_empty() || w.len() > 19 || !w.iter().all(u8::is_ascii_digit) {
            return None;
        }
        let v = std::str::from_utf8(w).ok()?.parse().ok()?;
        self.pos += w.len();
        Some(v)
    }

    /// Parses one object. `depth`: the nesting it sits in.
    pub fn object(&mut self, depth: u64) -> Result<Obj, Fail> {
        match self.token(depth, false)? {
            Some(Token::Obj(o)) => Ok(o),
            Some(Token::Op(op)) => Err(Fail::damaged(format!(
                "unexpected keyword '{}'",
                String::from_utf8_lossy(&op)
            ))),
            None => Err(Fail::damaged("the file ends inside an object")),
        }
    }

    /// The next token. `ops`: bare keywords are operators (content streams, CMaps) instead of
    /// an error. `None` at the end of the data.
    pub fn token(&mut self, depth: u64, ops: bool) -> Result<Option<Token>, Fail> {
        if !gaudium_base::decisions::pdf_below(depth, MAX_NEST) {
            return Err(Fail::damaged(format!(
                "objects nested more than {MAX_NEST} deep"
            )));
        }
        // what one more charge may take once this object is charged (nothing, when that charge is refused)
        let leaf = self.leaves.leaf(self.data, self.pos, self.mem.room().saturating_sub(OBJ_COST));
        self.pos = leaf.at;
        if leaf.kind == END {
            return Ok(None);
        }
        self.charge(OBJ_COST)?;
        self.pos = leaf.end;
        let o = match leaf.kind {
            ARRAY => {
                let mut items = Vec::new();
                loop {
                    self.skip_ws();
                    match self.peek() {
                        None => return Err(Fail::damaged("an array is not closed")),
                        Some(b']') => {
                            self.pos += 1;
                            break;
                        }
                        _ => match self.token(depth + 1, ops)? {
                            Some(Token::Obj(o)) => items.push(o),
                            // content streams may hold stray keywords inside arrays
                            Some(Token::Op(_)) if ops => {}
                            Some(Token::Op(op)) => {
                                return Err(Fail::damaged(format!(
                                    "unexpected keyword '{}' in an array",
                                    String::from_utf8_lossy(&op)
                                )))
                            }
                            None => return Err(Fail::damaged("an array is not closed")),
                        },
                    }
                    self.collapse_ref(&mut items);
                }
                Obj::Array(items.into())
            }
            DICT => Obj::Dict(Rc::new(self.dict_body(depth, ops)?)),
            HEX | LITERAL | NAME => {
                match leaf.fail {
                    0 => {}
                    OPEN if leaf.kind == HEX => return Err(Fail::damaged("a hex string is not closed")),
                    OPEN => return Err(Fail::damaged("a string is not closed")),
                    _ => return Err(self.mem.over()),
                }
                self.charge(leaf.bytes.len() as u64)?;
                if leaf.kind == NAME {
                    Obj::Name(leaf.bytes.into())
                } else {
                    Obj::Str(leaf.bytes.into())
                }
            }
            CLOSER => {
                if ops {
                    // PostScript procedures in CMaps and stray delimiters: not text
                    return Ok(Some(Token::Op(vec![leaf.byte])));
                }
                return Err(Fail::damaged(format!("unexpected '{}'", leaf.byte as char)));
            }
            // a lone delimiter not handled above (cannot happen) or a stray byte
            STRAY => return Ok(Some(Token::Op(vec![leaf.byte]))),
            _ => {
                let w = self.data.get(leaf.at..leaf.end).unwrap_or_default();
                if let Some(n) = number_value(w, leaf.number) {
                    n
                } else {
                    match w {
                        b"true" => Obj::Bool(true),
                        b"false" => Obj::Bool(false),
                        b"null" => Obj::Null,
                        _ => return Ok(Some(Token::Op(w.to_vec()))),
                    }
                }
            }
        };
        Ok(Some(Token::Obj(o)))
    }

    /// `a b R` at the end of `items` becomes a reference (arrays and dictionaries).
    fn collapse_ref(&mut self, items: &mut Vec<Obj>) {
        // the `R` is seen as the next word: look ahead without consuming anything else
        let n = items.len();
        if n < 2 {
            return;
        }
        if let (Obj::Int(num), Obj::Int(gen)) = (&items[n - 2], &items[n - 1]) {
            let save = self.pos;
            self.skip_ws();
            if self.word_at(self.pos) == b"R" {
                if let (Ok(num), Ok(gen)) = (u32::try_from(*num), u16::try_from(*gen)) {
                    self.pos += 1;
                    items.truncate(n - 2);
                    items.push(Obj::Ref(num, gen));
                    return;
                }
            }
            self.pos = save;
        }
    }

    fn dict_body(&mut self, depth: u64, ops: bool) -> Result<Dict, Fail> {
        let mut entries = Dict::default();
        loop {
            self.skip_ws();
            match self.peek() {
                None => return Err(Fail::damaged("a dictionary is not closed")),
                Some(b'>') if self.data.get(self.pos + 1) == Some(&b'>') => {
                    self.pos += 2;
                    break;
                }
                Some(b'/') => {
                    // the cursor is at the `/`, so the leaf there is the name
                    let key = self.leaves.leaf(self.data, self.pos, self.mem.room());
                    self.pos = key.end;
                    if key.fail != 0 {
                        return Err(self.mem.over());
                    }
                    let key = key.bytes;
                    self.charge(ENTRY_COST + 2 * key.len() as u64)?;
                    self.skip_ws();
                    if self.peek() == Some(b'>') && self.data.get(self.pos + 1) == Some(&b'>') {
                        entries.set(key, Obj::Null);
                        continue;
                    }
                    let mut v = match self.token(depth + 1, ops)? {
                        Some(Token::Obj(o)) => vec![o],
                        Some(Token::Op(_)) => vec![Obj::Null],
                        None => return Err(Fail::damaged("a dictionary is not closed")),
                    };
                    // a value `a b R`: read the generation and check for the `R`
                    if let Obj::Int(_) = v[0] {
                        let save = self.pos;
                        self.skip_ws();
                        let w = self.word_at(self.pos);
                        if !w.is_empty() && w.iter().all(u8::is_ascii_digit) {
                            if let Some(Token::Obj(g)) = self.token(depth + 1, ops)? {
                                v.push(g);
                                self.collapse_ref(&mut v);
                            }
                        }
                        if v.len() != 1 {
                            self.pos = save;
                            v.truncate(1);
                        }
                    }
                    let value = v.pop().unwrap_or(Obj::Null);
                    entries.set(key, value);
                }
                Some(_) => {
                    if ops {
                        // a damaged dictionary in a content stream: skip a token
                        if self.token(depth + 1, ops)?.is_none() {
                            return Err(Fail::damaged("a dictionary is not closed"));
                        }
                    } else {
                        return Err(Fail::damaged("a dictionary key is not a name"));
                    }
                }
            }
        }
        Ok(entries)
    }
}

/// The number a word of the `class` that [`number_class`] gives stands for; `None` for a word that is none.
fn number_value(w: &[u8], class: u8) -> Option<Obj> {
    if class == 0 {
        return None;
    }
    let text = std::str::from_utf8(w).ok()?;
    if class == WHOLE {
        match text.parse::<i64>() {
            Ok(i) => Some(Obj::Int(i)),
            // an integer too large for 64 bits: kept as a real
            Err(_) => text.parse::<f64>().ok().map(Obj::Real),
        }
    } else {
        let t = if text.ends_with('.') {
            format!("{text}0")
        } else if let Some(rest) = text.strip_prefix("-.") {
            format!("-0.{rest}")
        } else if let Some(rest) = text.strip_prefix("+.") {
            format!("0.{rest}")
        } else if text.starts_with('.') {
            format!("0{text}")
        } else {
            text.to_string()
        };
        t.parse::<f64>().ok().map(Obj::Real)
    }
}

#[cfg(all(test, feature = "rattle"))]
mod tests {
    use super::*;
    use gaudium_both::both::Dice;

    /// What a lexer says to a fixed walk over `data`: tokens, with keywords, numbers and white space read around
    /// them as the file reader does, and jumps. `rust_alone`: without the leaves that Rattle reads ahead.
    fn walk(data: &[u8], room: u64, seed: u64, rust_alone: bool) -> Vec<(String, usize)> {
        let mut lexer = Lexer::new(data, 0, Budget::new(room, "its objects take", "bytes", super::super::INFLATE_FLAG));
        if rust_alone {
            lexer.leaves.rust_alone();
        }
        let (mut dice, mut said) = (Dice(seed), Vec::new());
        for _ in 0..400 {
            let what = match dice.below(16) {
                0 => format!("{:?}", lexer.eat_keyword(b"R")),
                1 => format!("{:?}", lexer.read_uint()),
                2 => {
                    lexer.skip_ws();
                    String::new()
                }
                3 => {
                    lexer.pos = dice.below(data.len() + 2);
                    String::new()
                }
                4 => {
                    lexer.restart(Budget::new(room, "its objects take", "bytes", super::super::INFLATE_FLAG));
                    String::new()
                }
                5 => format!("{:?}", lexer.object(0).map_err(|e| format!("{e:?}"))),
                _ => {
                    let token = lexer.token(0, dice.below(4) != 0).map_err(|e| format!("{e:?}"));
                    let end = matches!(token, Ok(None));
                    said.push((format!("{token:?}"), lexer.pos));
                    if end {
                        break;
                    }
                    continue;
                }
            };
            said.push((what, lexer.pos));
        }
        said
    }

    /// A leaf that was read ahead is the leaf that reading at the cursor gives: a lexer says the same with them
    /// and without, also where the cursor jumps, where Rust reads between the leaves, and where the room ends.
    #[test]
    fn leaves_read_ahead_are_the_leaves_at_the_cursor() {
        let mut dice = Dice(1207);
        let seeds: Vec<Vec<u8>> = (0..60).map(|seed| crate::media_both::pdf_words(&mut dice, if seed % 3 == 0 { 80 } else { 12 })).collect();
        let (mut tokens, mut refused) = (0, 0);
        for round in 0..3_000 {
            let (seed, other) = (&seeds[dice.below(seeds.len())], &seeds[dice.below(seeds.len())]);
            let data = crate::media_both::damaged(&mut dice, seed, other);
            let room = [u64::MAX, 100_000, 2_000, 300, 90, 0][dice.below(6)];
            let (ahead, rust) = (walk(&data, room, round, false), walk(&data, room, round, true));
            assert_eq!(ahead, rust, "room {room}, walk {round}, data {:?}", String::from_utf8_lossy(&data));
            tokens += rust.len();
            refused += rust.iter().filter(|said| said.0.contains("TooLarge")).count();
        }
        assert!(tokens > 100_000 && refused > 1_000, "{tokens} tokens, {refused} refused");
    }
}
