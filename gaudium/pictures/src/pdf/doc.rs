//! The file structure (ISO 32000-1, section 7.5): the cross-reference data (xref tables, xref
//! streams, hybrid files, /Prev chains), indirect objects, object streams, and the trailer.
//!
//! A file whose cross-reference data is missing or damaged is read by scanning it for
//! `N G obj` headers instead. Every offset, length, count and depth taken from the file goes
//! through the decision crate before it is used.
//!
//! Objects may overlap (an offset may point anywhere, and a stream or a string may hold other
//! object headers), so every parse is charged to the document's object budget: the bytes it
//! reads and the memory its objects take. A stream's data is not copied: it stays a span of the
//! file, and each decode of it is charged to the decode budget.
//!
//! Every object resolved (a cached one too) and every stream read (an empty one too) costs a
//! step of the work budget, as does each element of a stream's filter and parameter arrays,
//! each key of a trailer merged and each entry or row of the cross-reference data. The memory
//! the cross-reference map and the object cache keep is charged to the object budget, entry by
//! entry, as they grow.
//!
//! An object is named by its number and its generation (section 7.3.10). The cross-reference
//! data records the generation of every object in use (an object inside an object stream has
//! generation 0), the header `N G obj` at its offset must name the same pair, and the cache is
//! keyed by the pair. A reference whose generation is not the one recorded (a reference to an
//! object that was freed and whose number was reused) reads as null, the value of a reference
//! to a missing object (section 7.3.10), so it never reaches the replacement.
//!
//! Any value of the object model may be an indirect reference where the specification does not
//! say otherwise (section 7.3.10), a number or a name inside an array or a dictionary too. A
//! reader takes values through [`Doc::get`], [`Doc::entry`] or, for an array or a dictionary
//! whose members it reads, [`Doc::direct`], never straight from a dictionary it did not resolve.
//! A chain of references, or a cycle (an object that refers to itself), costs a step per link
//! and stops at [`MAX_REF_DEPTH`]. The cross-reference data is the exception: its numbers
//! (`/Prev`, `/XRefStm`, an xref stream's `/W`, `/Index` and `/Size`) must be direct (section
//! 7.5.8.2), since what would resolve a reference is what is being read, and a reference there
//! makes the cross-reference data damaged (the file is then rebuilt by a scan).

use std::collections::{HashMap, HashSet};
use std::mem::size_of;
use std::rc::Rc;

use super::lex::{Dict, Lexer, Obj, Stream};
use super::{Budget, Fail, MAX_REF_DEPTH, MAX_XREF_SECTIONS};
use gaudium_base::decisions as v;

/// Widest field of an xref stream row, in bytes (a field is assembled into a `u64`).
const MAX_XREF_FIELD: u64 = 8;
/// Fewest bytes one xref table entry takes (`O G n` without its end of line).
const MIN_XREF_ENTRY: u64 = 5;
/// Fewest bytes one object-number / offset pair of an object stream header takes.
const MIN_OBJSTM_PAIR: u64 = 2;
/// Bytes from the end of the file searched for `startxref`.
const TAIL: usize = 4096;
/// The memory one entry of the cross-reference map is charged for: a hash table holds up to
/// twice its entries with a control byte each, and holds the old table beside the new one
/// while it grows.
const XREF_ENTRY_COST: u64 = 4 * (size_of::<(u32, Loc)>() as u64 + 1);
/// An object's name: its number and its generation.
type Key = (u32, u16);
/// The memory one entry of the object cache is charged for besides the object (charged by its
/// parse), on the same terms.
const CACHE_ENTRY_COST: u64 = 4 * (size_of::<(Key, Obj)>() as u64 + 1);

#[derive(Clone, Copy, Debug)]
enum Loc {
    /// At a byte offset of the file, with the generation the cross-reference data gives it
    /// (wider than a reference's, so a generation no reference can name is kept as such).
    At(u64, u32),
    /// Entry `index` of the object stream `stream` (generation 0).
    InStream(u32, u64),
    /// A free entry: the object was deleted, and an older section's definition of it does not
    /// count (it reads as null).
    Free,
}

struct ObjStm {
    data: Rc<[u8]>,
    first: u64,
    /// The objects' offsets after `first`, in entry order.
    offsets: Vec<u64>,
}

pub struct Doc<'a> {
    data: &'a [u8],
    xref: HashMap<u32, Loc>,
    pub trailer: Dict,
    cache: HashMap<Key, Obj>,
    objstm: HashMap<u32, Rc<ObjStm>>,
    /// Offsets of every `endstream` keyword (found once, for streams whose /Length is wrong).
    endstreams: Option<Vec<usize>>,
    /// The bytes the document's streams may still decode to.
    pub budget: Budget,
    /// The bytes object parses may still read, and the memory their objects may still take.
    pub objects: Budget,
    /// The steps of work the reader may still take over the file's structure.
    pub work: Budget,
}

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from >= hay.len() {
        return None;
    }
    hay[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| p + from)
}

fn rfind(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).rposition(|w| w == needle)
}

/// A generation read from the cross-reference data or a header, saturated into a `u32` (one
/// past a reference's widest is as good as any larger value: no reference names it).
fn generation(g: u64) -> u32 {
    u32::try_from(g).unwrap_or(u32::MAX)
}

fn non_negative(o: Option<&Obj>) -> Option<u64> {
    o.and_then(Obj::as_int).and_then(|i| u64::try_from(i).ok())
}

/// A number of the cross-reference data (`what` names it), which must be direct: a reference
/// is refused as damage rather than read as absent.
fn xref_uint(o: Option<&Obj>, what: &str) -> Result<Option<u64>, Fail> {
    match o {
        Some(Obj::Ref(..)) => Err(Fail::damaged(format!(
            "the cross-reference data's /{what} is an indirect reference (it must be direct)"
        ))),
        o => Ok(non_negative(o)),
    }
}

impl<'a> Doc<'a> {
    pub fn open(
        data: &'a [u8],
        budget: Budget,
        objects: Budget,
        work: Budget,
    ) -> Result<Doc<'a>, Fail> {
        let head = &data[..data.len().min(1024)];
        if find(head, b"%PDF-", 0).is_none() {
            return Err(Fail::NotPdf);
        }
        let mut doc = Doc {
            data,
            xref: HashMap::new(),
            trailer: Dict::default(),
            cache: HashMap::new(),
            objstm: HashMap::new(),
            endstreams: None,
            budget,
            objects,
            work,
        };
        let read = doc.read_xref();
        if read.is_err() || doc.trailer.get(b"Root").is_none() {
            if let Err(e @ Fail::TooLarge(_)) = read {
                return Err(e);
            }
            doc.xref.clear();
            doc.cache.clear();
            doc.reconstruct()?;
        }
        if !matches!(doc.trailer.get(b"Encrypt"), None | Some(Obj::Null)) {
            return Err(Fail::Encrypted);
        }
        Ok(doc)
    }

    // ---------------------------------------------------------------------------------------
    // Cross-reference data
    // ---------------------------------------------------------------------------------------

    fn read_xref(&mut self) -> Result<(), Fail> {
        let len = self.data.len();
        let tail_from = len.saturating_sub(TAIL);
        let at = rfind(&self.data[tail_from..], b"startxref")
            .map(|p| p + tail_from)
            .ok_or_else(|| Fail::damaged("no startxref"))?;
        let mut lx = Lexer::words(self.data, at + b"startxref".len());
        let mut next = lx.read_uint();
        let mut seen: HashSet<u64> = HashSet::new();
        let mut sections = 0u64;
        while let Some(off) = next {
            if !seen.insert(off) {
                break;
            }
            if !v::pdf_below(sections, MAX_XREF_SECTIONS) {
                return Err(Fail::damaged(format!(
                    "more than {MAX_XREF_SECTIONS} cross-reference sections"
                )));
            }
            sections += 1;
            if !v::pdf_below(off, len as u64) {
                return Err(Fail::damaged(format!(
                    "a cross-reference offset ({off}) lies past the end of the file ({len} bytes)"
                )));
            }
            let mut lx = Lexer::new(self.data, off as usize, self.objects);
            let trailer: Obj = if lx.eat_keyword(b"xref") {
                let mut free = Vec::new();
                let t = self.xref_table(&mut lx, &mut free);
                self.charge(&lx, off as usize, 0)?;
                let t = t?;
                if let Some(stm) = xref_uint(t.get(b"XRefStm"), "XRefStm")? {
                    if v::pdf_below(stm, len as u64) {
                        // a hybrid file: the stream's entries count before the older sections
                        if let Err(e @ Fail::TooLarge(_)) = self.xref_stream_at(stm) {
                            return Err(e);
                        }
                    }
                }
                // the table's free entries hide the older sections' definitions; in a hybrid
                // file they yield to the section's own stream (which lists the objects the
                // table leaves free because they sit in object streams)
                for num in free {
                    self.insert(num, Loc::Free)?;
                }
                Obj::Dict(t)
            } else {
                Obj::Stream(self.xref_stream_at(off)?)
            };
            let Some(trailer) = trailer.as_dict() else {
                break;
            };
            next = xref_uint(trailer.get(b"Prev"), "Prev")?;
            for (k, val) in trailer.iter() {
                self.work.take(1)?;
                if self.trailer.get(k).is_none() && k != b"Prev" {
                    self.trailer.set(k.to_vec(), val.clone());
                }
            }
        }
        Ok(())
    }

    /// Records where object `num` is, unless a newer section did (newer sections are read
    /// first, and their entries win). An entry kept is charged to the object budget first.
    fn insert(&mut self, num: u32, loc: Loc) -> Result<(), Fail> {
        if let std::collections::hash_map::Entry::Vacant(e) = self.xref.entry(num) {
            self.objects.take(XREF_ENTRY_COST)?;
            e.insert(loc);
        }
        Ok(())
    }

    /// Charges a parse to the object budget: the memory its objects take, the bytes it read
    /// from `from` to the cursor, and `extra` bytes read beside it.
    fn charge(&mut self, lx: &Lexer, from: usize, extra: u64) -> Result<(), Fail> {
        let read = lx.pos.saturating_sub(from) as u64;
        self.objects.take(lx.spent())?;
        self.objects.take(read)?;
        self.objects.take(extra)
    }

    /// A classic xref table at the cursor (after `xref`), and the trailer that follows it. The
    /// numbers of its free entries are added to `free` (the caller records them).
    fn xref_table(&mut self, lx: &mut Lexer, free: &mut Vec<u32>) -> Result<Rc<Dict>, Fail> {
        loop {
            let save = lx.pos;
            let (Some(start), Some(count)) = (lx.read_uint(), lx.read_uint()) else {
                lx.pos = save;
                break;
            };
            let left = (lx.data.len() - lx.pos.min(lx.data.len())) as u64;
            if !v::pdf_count_fits(count, MIN_XREF_ENTRY, left) {
                return Err(Fail::damaged(format!(
                    "an xref subsection of {count} entries does not fit in the {left} bytes left"
                )));
            }
            for k in 0..count {
                // every entry is a step
                self.work.take(1)?;
                let (Some(off), Some(gen)) = (lx.read_uint(), lx.read_uint()) else {
                    return Err(Fail::damaged("a damaged xref entry"));
                };
                let in_use = if lx.eat_keyword(b"n") {
                    true
                } else if lx.eat_keyword(b"f") {
                    false
                } else {
                    return Err(Fail::damaged("a damaged xref entry"));
                };
                let num = start.checked_add(k).and_then(|n| u32::try_from(n).ok());
                match (in_use, num) {
                    (true, Some(num)) if off > 0 => {
                        self.insert(num, Loc::At(off, generation(gen)))?
                    }
                    (false, Some(num)) => free.push(num),
                    _ => {}
                }
            }
        }
        if !lx.eat_keyword(b"trailer") {
            return Err(Fail::damaged("no trailer after the xref table"));
        }
        match lx.object(0)? {
            Obj::Dict(d) => Ok(d),
            _ => Err(Fail::damaged("the trailer is not a dictionary")),
        }
    }

    /// The xref stream at file offset `off`; returns it (its dictionary is the trailer).
    fn xref_stream_at(&mut self, off: u64) -> Result<Rc<Stream>, Fail> {
        let Some((_, _, obj)) = self.parse_at(off, 0)? else {
            return Err(Fail::damaged("no cross-reference data at startxref"));
        };
        let Obj::Stream(s) = obj else {
            return Err(Fail::damaged("no cross-reference data at startxref"));
        };
        if s.dict.get(b"Type").and_then(Obj::as_name) != Some(b"XRef") {
            return Err(Fail::damaged("no cross-reference data at startxref"));
        }
        self.xref_stream(&s)?;
        Ok(s)
    }

    fn xref_stream(&mut self, s: &Stream) -> Result<(), Fail> {
        let data = self.decode(s, 0)?;
        let w: Vec<u64> = match s.dict.get(b"W") {
            Some(Obj::Array(a)) if a.len() == 3 => {
                let mut w = Vec::with_capacity(3);
                for x in a.iter() {
                    w.push(
                        xref_uint(Some(x), "W")?
                            .ok_or_else(|| Fail::damaged("bad /W in an xref stream"))?,
                    );
                }
                w
            }
            o => {
                xref_uint(o, "W")?;
                return Err(Fail::damaged("bad /W in an xref stream"));
            }
        };
        if !v::pdf_widths_ok(w[0], w[1], w[2], MAX_XREF_FIELD) {
            return Err(Fail::damaged("an xref stream field is wider than 8 bytes"));
        }
        let width = w[0] + w[1] + w[2];
        let size = xref_uint(s.dict.get(b"Size"), "Size")?.unwrap_or(0);
        let index: Vec<u64> = match s.dict.get(b"Index") {
            Some(Obj::Array(a)) => {
                // every element is a step, and a pair out of place is damage, not skipped
                self.work.take(a.len() as u64)?;
                let mut index = Vec::with_capacity(a.len());
                for x in a.iter() {
                    index.push(
                        xref_uint(Some(x), "Index")?
                            .ok_or_else(|| Fail::damaged("bad /Index in an xref stream"))?,
                    );
                }
                index
            }
            o => {
                xref_uint(o, "Index")?;
                vec![0, size]
            }
        };
        let mut rest: &[u8] = &data;
        for pair in index.chunks(2) {
            let [start, count] = pair else { break };
            if !v::pdf_count_fits(*count, width, rest.len() as u64) {
                return Err(Fail::damaged(format!(
                    "an xref stream subsection of {count} rows of {width} bytes does not fit in its {} bytes",
                    rest.len()
                )));
            }
            for k in 0..*count {
                // every row is a step, a row of no use too
                self.work.take(1)?;
                let at = v::pdf_row_offset(k, width) as usize;
                let row = rest
                    .get(at..at + width as usize)
                    .ok_or_else(|| Fail::damaged("an xref stream row out of range"))?;
                let field = |from: usize, n: u64| {
                    row[from..from + n as usize]
                        .iter()
                        .fold(0u64, |a, &b| a << 8 | u64::from(b))
                };
                let (a, b) = (w[0] as usize, w[1] as usize);
                let kind = if w[0] == 0 { 1 } else { field(0, w[0]) };
                let f2 = field(a, w[1]);
                let f3 = field(a + b, w[2]);
                let Some(num) = start.checked_add(k).and_then(|n| u32::try_from(n).ok()) else {
                    continue;
                };
                match kind {
                    0 => self.insert(num, Loc::Free)?,
                    // field 3 of a type-1 row is the generation (0 when the field is absent)
                    1 if f2 > 0 => self.insert(num, Loc::At(f2, generation(f3)))?,
                    2 => {
                        if let Ok(stm) = u32::try_from(f2) {
                            self.insert(num, Loc::InStream(stm, f3))?;
                        }
                    }
                    _ => {}
                }
            }
            let used = v::pdf_row_offset(*count, width) as usize;
            rest = rest.get(used..).unwrap_or(&[]);
        }
        Ok(())
    }

    /// Rebuilds the cross-reference data by scanning the file for `N G obj` headers.
    fn reconstruct(&mut self) -> Result<(), Fail> {
        let data = self.data;
        let mut i = 0usize;
        let mut trailer: Option<Dict> = None;
        while let Some(p) = find(data, b"obj", i) {
            i = p + 3;
            // `obj` as a whole word, after `N G `
            if data
                .get(p + 3)
                .is_some_and(|b| !super::lex::is_white(*b) && !super::lex::is_delim(*b))
            {
                continue;
            }
            let mut j = p;
            let digits = |j: &mut usize| {
                let end = *j;
                while *j > 0 && data[*j - 1].is_ascii_digit() {
                    *j -= 1;
                }
                *j < end
            };
            let ws = |j: &mut usize| {
                let end = *j;
                while *j > 0 && super::lex::is_white(data[*j - 1]) {
                    *j -= 1;
                }
                *j < end
            };
            if !(ws(&mut j) && digits(&mut j) && ws(&mut j) && digits(&mut j)) {
                continue;
            }
            let mut lx = Lexer::words(data, j);
            let (Some(num), Some(gen)) = (lx.read_uint(), lx.read_uint()) else {
                continue;
            };
            if let Ok(num) = u32::try_from(num) {
                // every header found is a step; a later definition of an object replaces an
                // earlier one (whatever its generation), and a new entry is charged
                self.work.take(1)?;
                if self
                    .xref
                    .insert(num, Loc::At(j as u64, generation(gen)))
                    .is_none()
                {
                    self.objects.take(XREF_ENTRY_COST)?;
                }
            }
        }
        // the trailer: the last `trailer` dictionary, else an xref stream's dictionary
        if let Some(t) = rfind(data, b"trailer") {
            let from = t + b"trailer".len();
            let mut lx = Lexer::new(data, from, self.objects);
            let got = lx.object(0);
            self.charge(&lx, from, 0)?;
            match got {
                Ok(Obj::Dict(d)) => trailer = Some((*d).clone()),
                Err(e @ Fail::TooLarge(_)) => return Err(e),
                _ => {}
            }
        }
        if trailer.as_ref().is_none_or(|t| t.get(b"Root").is_none()) {
            let mut keys: Vec<Key> = self
                .xref
                .iter()
                .filter_map(|(&num, loc)| match *loc {
                    Loc::At(_, gen) => u16::try_from(gen).ok().map(|g| (num, g)),
                    Loc::InStream(..) => Some((num, 0)),
                    Loc::Free => None,
                })
                .collect();
            keys.sort_unstable();
            for (num, gen) in keys {
                let o = match self.resolve(num, gen, 0) {
                    Ok(o) => o,
                    Err(e @ Fail::TooLarge(_)) => return Err(e),
                    Err(_) => continue,
                };
                if let Obj::Stream(s) = &o {
                    if s.dict.get(b"Type").and_then(Obj::as_name) == Some(b"XRef") {
                        // entries of objects inside object streams; scanned offsets stay
                        if let Err(e @ Fail::TooLarge(_)) = self.xref_stream(s) {
                            return Err(e);
                        }
                    }
                }
                if let Some(d) = o.as_dict() {
                    let ty = match self.entry(d, b"Type") {
                        Ok(t) => t,
                        Err(e @ Fail::TooLarge(_)) => return Err(e),
                        Err(_) => Obj::Null,
                    };
                    let ty = ty.as_name();
                    if ty == Some(b"XRef")
                        && d.get(b"Root").is_some()
                        && trailer.as_ref().is_none_or(|t| t.get(b"Root").is_none())
                    {
                        trailer = Some(d.clone());
                    }
                    if ty == Some(b"Catalog")
                        && trailer.as_ref().is_none_or(|t| t.get(b"Root").is_none())
                    {
                        trailer = Some(Dict::from_iter([(b"Root".to_vec(), Obj::Ref(num, gen))]));
                    }
                }
            }
        }
        match trailer {
            Some(t) if t.get(b"Root").is_some() => {
                self.trailer = t;
                Ok(())
            }
            _ => Err(Fail::damaged("no document catalog")),
        }
    }

    // ---------------------------------------------------------------------------------------
    // Objects
    // ---------------------------------------------------------------------------------------

    /// The indirect object at file offset `off`: its number, its generation and the object
    /// (`None` when no object header is there). The parse is charged to the object budget.
    fn parse_at(&mut self, off: u64, depth: u64) -> Result<Option<(u32, u64, Obj)>, Fail> {
        let len = self.data.len() as u64;
        if !v::pdf_below(off, len) {
            return Ok(None);
        }
        let mut lx = Lexer::new(self.data, off as usize, self.objects);
        let mut extra = 0u64;
        let mut from = off as usize;
        let got = self.parse_obj(&mut lx, depth, &mut from, &mut extra);
        self.charge(&lx, from, extra)?;
        got
    }

    /// Parses the object at the cursor. What the parse read and took from `from` on is charged
    /// by the caller; a parse that reads another object first (an indirect `/Length`) charges
    /// what it holds up to there and moves `from` past it, so the nested parse has only the room
    /// the document has left.
    fn parse_obj(
        &mut self,
        lx: &mut Lexer<'a>,
        depth: u64,
        from: &mut usize,
        extra: &mut u64,
    ) -> Result<Option<(u32, u64, Obj)>, Fail> {
        let len = self.data.len() as u64;
        let (Some(num), Some(gen)) = (lx.read_uint(), lx.read_uint()) else {
            return Ok(None);
        };
        if !lx.eat_keyword(b"obj") {
            return Ok(None);
        }
        let Ok(num) = u32::try_from(num) else {
            return Ok(None);
        };
        let obj = lx.object(0)?;
        let Obj::Dict(dict) = obj else {
            return Ok(Some((num, gen, obj)));
        };
        if !lx.eat_keyword(b"stream") {
            return Ok(Some((num, gen, Obj::Dict(dict))));
        }
        let dict = Rc::try_unwrap(dict).unwrap_or_else(|d| (*d).clone());
        // the data starts after the end of line that follows the keyword
        let mut start = lx.pos;
        if self.data.get(start) == Some(&b'\r') {
            start += 1;
        }
        if self.data.get(start) == Some(&b'\n') {
            start += 1;
        }
        let declared = match dict.get(b"Length") {
            Some(Obj::Ref(n, g)) if *n != num => {
                let (n, g) = (*n, *g);
                // the dictionary is held while the length is read: it is charged first
                self.charge(lx, *from, 0)?;
                *from = lx.pos;
                lx.restart(self.objects);
                non_negative(Some(&self.get_at(&Obj::Ref(n, g), depth + 1)?))
            }
            other => non_negative(other),
        };
        let span = declared.filter(|&l| {
            v::pdf_span_ok(start as u64, l, len) && {
                // the length is right when `endstream` follows it
                let mut after = Lexer::words(self.data, start + l as usize);
                let found = after.eat_keyword(b"endstream");
                *extra += (after.pos - (start + l as usize)) as u64;
                found
            }
        });
        let end = match span {
            Some(l) => start + l as usize,
            None => {
                let ends = self.endstreams.get_or_insert_with(|| {
                    let mut v = Vec::new();
                    let mut i = 0;
                    while let Some(p) = find(self.data, b"endstream", i) {
                        v.push(p);
                        i = p + 1;
                    }
                    v
                });
                let k = ends.partition_point(|&p| p < start);
                let mut e = ends.get(k).copied().unwrap_or(self.data.len());
                // the end of line before `endstream` is not data
                if e > start && self.data[e - 1] == b'\n' {
                    e -= 1;
                }
                if e > start && self.data[e - 1] == b'\r' {
                    e -= 1;
                }
                e
            }
        };
        let end = end.max(start).min(self.data.len());
        let start = start.min(end);
        Ok(Some((
            num,
            gen,
            Obj::Stream(Rc::new(Stream { dict, start, end })),
        )))
    }

    /// Object `num` of generation `gen` (null when the file has no such object: the number is
    /// free or missing, or the object of that number has another generation).
    pub fn resolve(&mut self, num: u32, gen: u16, depth: u64) -> Result<Obj, Fail> {
        // every object resolved costs a step, an object read before too
        self.work.take(1)?;
        if !v::pdf_below(depth, MAX_REF_DEPTH) {
            return Err(Fail::damaged(format!(
                "references nested more than {MAX_REF_DEPTH} deep"
            )));
        }
        let key = (num, gen);
        if let Some(o) = self.cache.get(&key) {
            return Ok(o.clone());
        }
        // the cache keeps an entry for every object resolved, one the file lacks too (a
        // reference of another generation is one more entry, charged the same)
        self.objects.take(CACHE_ENTRY_COST)?;
        // a cycle back to this object sees null
        self.cache.insert(key, Obj::Null);
        let want = u64::from(gen);
        let obj = match self.xref.get(&num).copied() {
            None | Some(Loc::Free) => Obj::Null,
            // the entry and the header both name this generation
            Some(Loc::At(off, g)) if u64::from(g) == want => match self.parse_at(off, depth)? {
                Some((n, hg, o)) if n == num && hg == want => o,
                _ => Obj::Null,
            },
            Some(Loc::At(..)) => Obj::Null,
            Some(Loc::InStream(stm, index)) if gen == 0 => self.from_objstm(stm, index, depth)?,
            Some(Loc::InStream(..)) => Obj::Null,
        };
        self.cache.insert(key, obj.clone());
        Ok(obj)
    }

    /// `o` with references followed.
    pub fn get(&mut self, o: &Obj) -> Result<Obj, Fail> {
        self.get_at(o, 0)
    }

    /// `o` with references followed, the first one at reference depth `depth`. Each link of a
    /// chain is a step and one level deeper, so a cycle stops at [`MAX_REF_DEPTH`].
    fn get_at(&mut self, o: &Obj, depth: u64) -> Result<Obj, Fail> {
        let mut cur = o.clone();
        let mut depth = depth;
        while let Obj::Ref(n, g) = cur {
            cur = self.resolve(n, g, depth)?;
            depth += 1;
        }
        Ok(cur)
    }

    /// `o` with references followed, and the members of its arrays and dictionaries too, down
    /// `levels` levels: a reader takes every number and name it reads from the result as it is.
    /// Each member looked at costs a step of work.
    pub fn direct(&mut self, o: &Obj, levels: u32) -> Result<Obj, Fail> {
        self.direct_at(o, 0, levels)
    }

    /// A dictionary entry as [`Doc::direct`] returns it (null when it is absent).
    pub fn entry_direct(&mut self, d: &Dict, key: &[u8], levels: u32) -> Result<Obj, Fail> {
        match d.get(key) {
            Some(o) => self.direct(o, levels),
            None => Ok(Obj::Null),
        }
    }

    fn direct_at(&mut self, o: &Obj, depth: u64, levels: u32) -> Result<Obj, Fail> {
        let val = self.get_at(o, depth)?;
        if levels == 0 {
            return Ok(val);
        }
        // a member to rebuild: a reference, or a container whose own members may be one
        let deeper = |m: &Obj| {
            matches!(m, Obj::Ref(..)) || (levels > 1 && matches!(m, Obj::Array(_) | Obj::Dict(_)))
        };
        match &val {
            Obj::Array(items) => {
                self.work.take(items.len() as u64)?;
                if !items.iter().any(deeper) {
                    return Ok(val);
                }
                let mut out = Vec::with_capacity(items.len());
                for it in items.iter() {
                    out.push(self.direct_at(it, depth, levels - 1)?);
                }
                Ok(Obj::Array(out.into()))
            }
            Obj::Dict(d) => {
                self.work.take(d.iter().count() as u64)?;
                if !d.iter().any(|(_, m)| deeper(m)) {
                    return Ok(val);
                }
                let mut out = Dict::default();
                for (k, m) in d.iter() {
                    out.set(k.to_vec(), self.direct_at(m, depth, levels - 1)?);
                }
                Ok(Obj::Dict(Rc::new(out)))
            }
            _ => Ok(val),
        }
    }

    /// A non-negative integer entry of a dictionary, references followed from `depth`.
    fn uint_at(&mut self, d: &Dict, key: &[u8], depth: u64) -> Result<Option<u64>, Fail> {
        match d.get(key) {
            Some(o) => Ok(non_negative(Some(&self.get_at(o, depth)?))),
            None => Ok(None),
        }
    }

    /// A dictionary entry with references followed.
    pub fn entry(&mut self, d: &Dict, key: &[u8]) -> Result<Obj, Fail> {
        match d.get(key) {
            Some(o) => self.get(o),
            None => Ok(Obj::Null),
        }
    }

    fn from_objstm(&mut self, stm: u32, index: u64, depth: u64) -> Result<Obj, Fail> {
        let os = match self.objstm.get(&stm) {
            Some(os) => os.clone(),
            None => {
                // an object stream is itself never inside another one
                let Some(Loc::At(..)) = self.xref.get(&stm).copied() else {
                    return Ok(Obj::Null);
                };
                // the object stream's generation is implicitly 0 (section 7.5.8.3)
                let Obj::Stream(s) = self.resolve(stm, 0, depth + 1)? else {
                    return Ok(Obj::Null);
                };
                let ty = match s.dict.get(b"Type") {
                    Some(t) => self.get_at(t, depth + 1)?,
                    None => Obj::Null,
                };
                if ty.as_name() != Some(b"ObjStm") {
                    return Ok(Obj::Null);
                }
                let data: Rc<[u8]> = Rc::from(self.decode(&s, depth + 1)?);
                let dlen = data.len() as u64;
                let n = self.uint_at(&s.dict, b"N", depth + 1)?.unwrap_or(0);
                let first = self.uint_at(&s.dict, b"First", depth + 1)?.unwrap_or(0);
                if !v::pdf_span_ok(0, first, dlen) {
                    return Err(Fail::damaged(format!(
                        "an object stream's header ({first} bytes) is longer than the stream ({dlen} bytes)"
                    )));
                }
                if !v::pdf_count_fits(n, MIN_OBJSTM_PAIR, first) {
                    return Err(Fail::damaged(format!(
                        "an object stream claims {n} objects in a header of {first} bytes"
                    )));
                }
                let mut lx = Lexer::words(&data[..first as usize], 0);
                let mut offsets = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    let (Some(_num), Some(off)) = (lx.read_uint(), lx.read_uint()) else {
                        break;
                    };
                    offsets.push(off);
                }
                let os = Rc::new(ObjStm {
                    data,
                    first,
                    offsets,
                });
                self.objstm.insert(stm, os.clone());
                os
            }
        };
        let Some(&off) = usize::try_from(index).ok().and_then(|i| os.offsets.get(i)) else {
            return Ok(Obj::Null);
        };
        if !v::pdf_objstm_ok(os.first, off, os.data.len() as u64) {
            return Err(Fail::damaged(format!(
                "an object at offset {off} lies outside its object stream"
            )));
        }
        let pos = v::pdf_objstm_pos(os.first, off) as usize;
        let mut lx = Lexer::new(&os.data, pos, self.objects);
        let got = lx.object(0);
        let (spent, read) = (lx.spent(), (lx.pos - pos) as u64);
        self.objects.take(spent)?;
        self.objects.take(read)?;
        got
    }

    /// The decoded data of a stream, charged to the decompression budget. Each read costs a
    /// step, and each filter and parameter entry another (so each stage run is paid for).
    pub fn decode(&mut self, s: &Stream, depth: u64) -> Result<Vec<u8>, Fail> {
        let dict = self.filter_dict(s, depth)?;
        let data = self.data.get(s.start..s.end).unwrap_or(&[]);
        super::filter::decode(&dict, data, &mut self.budget)
    }

    /// An image XObject's data, as [`Doc::decode`] reads it, up to the image filter that ends
    /// its list (`super::filter::decode_image`).
    pub fn decode_image(
        &mut self,
        s: &Stream,
        depth: u64,
    ) -> Result<(Vec<u8>, Option<&'static str>), Fail> {
        let dict = self.filter_dict(s, depth)?;
        let data = self.data.get(s.start..s.end).unwrap_or(&[]);
        super::filter::decode_image(&dict, data, &mut self.budget)
    }

    /// A stream's filters and their parameters, resolved.
    fn filter_dict(&mut self, s: &Stream, depth: u64) -> Result<Dict, Fail> {
        self.work.take(1)?;
        // filters and their parameters may be indirect, each name of a filter list, each
        // dictionary of a parameter list and each number of a parameter dictionary too: the
        // filters read them as they are
        let mut dict = Dict::default();
        for (key, levels) in [
            (&b"Filter"[..], 1),
            (b"DecodeParms", 2),
            (b"F", 1),
            (b"DP", 2),
        ] {
            if let Some(o) = s.dict.get(key) {
                self.work.take(1)?;
                let val = self.direct_at(o, depth + 1, levels)?;
                dict.set(key.to_vec(), val);
            }
        }
        Ok(dict)
    }
}
