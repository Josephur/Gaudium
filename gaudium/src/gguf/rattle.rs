//! [`super::parse`], read by the library in Rattle.
use super::*;
use gaudium_base::both::SameBits;
use gaudium_rattle::gguf::{head, Kv, Room, Span as At, Type, Wrong};

/// What a tensor may be, by the number of its type.
const fn by_number() -> [Type; 44] {
    let mut all = [Type { weights: 0, bytes: 0 }; 44];
    let mut i = 0;
    while i < types::TYPES.len() {
        let t = &types::TYPES[i];
        all[t.id as usize] = Type { weights: t.block_weights, bytes: t.block_bytes };
        i += 1;
    }
    all
}

static TYPES: [Type; 44] = by_number();

/// The library checked that it is UTF-8.
fn text(b: &[u8], s: At) -> &str {
    std::str::from_utf8(&b[s.at..][..s.len]).unwrap_or("")
}

fn stored(kv: &Kv) -> Option<Stored> {
    let body = Span { start: kv.body.at, len: kv.body.len };
    let t = ValueType::from_id(kv.kind)?;
    Some(match t {
        ValueType::U8 | ValueType::U16 | ValueType::U32 | ValueType::U64 => Stored::U64(kv.bits, t),
        ValueType::I8 | ValueType::I16 | ValueType::I32 | ValueType::I64 => Stored::I64(kv.bits as i64, t),
        ValueType::F32 | ValueType::F64 => Stored::F64(f64::from_bits(kv.bits), t),
        ValueType::Bool => Stored::Bool(kv.bits != 0),
        ValueType::Str => Stored::Str(body),
        ValueType::Array => Stored::Array { elem: ValueType::from_id(kv.elem)?, count: kv.count, body },
    })
}

pub(super) fn parse(b: &[u8], file: &str) -> Result<Parsed, GgufError> {
    let mut room = Room::new();
    let h = head(b, &TYPES, &mut room).map_err(|(w, kvs)| err(file, message(b, &w, kvs)))?;
    let unknown = || err(file, "a type that the reader of the head does not know");
    let kvs = h.kvs.iter().map(|kv| Ok((text(b, kv.name).to_owned(), stored(kv).ok_or_else(unknown)?))).collect::<Result<_, _>>()?;
    let tensors = h
        .tensors
        .iter()
        .map(|t| {
            let ty = GgmlType::from_id(t.kind).ok_or_else(unknown)?;
            Ok(TensorInfo { name: text(b, t.name).to_owned(), dims: t.dims[..t.rank as usize].to_vec(), ty, offset: t.offset, nbytes: t.nbytes, n_elems: t.n_elems, shard: 0, abs: t.abs })
        })
        .collect::<Result<_, _>>()?;
    Ok((h.version, h.alignment, h.data_start, kvs, tensors))
}

/// The words of [`super::parse_in_rust`] for what the library found.
fn message(b: &[u8], w: &Wrong, kvs: &[Kv]) -> String {
    let (name, a) = (text(b, w.what.name), w.a);
    let what = || match w.what.kind {
        1 => "magic".into(),
        2 => "version".into(),
        3 => "tensor count".into(),
        4 => "key count".into(),
        5 => format!("key {}", w.what.index),
        6 => format!("value of {name}"),
        7 => format!("array {name}"),
        8 => format!("name of tensor {}", w.what.index),
        _ => format!("tensor {name}"),
    };
    let ty = || GgmlType::from_id(w.b as u32).map_or("", GgmlType::name);
    match w.code {
        1 => format!("truncated: {} needs {a} bytes at offset {}, the file has {}", what(), w.b, b.len()),
        2 => format!("{} is not UTF-8", what()),
        3 => "not a GGUF file (magic)".into(),
        4 => bad_version(a as u32),
        5 => format!("{a} tensors and {} keys cannot fit in a file of {} bytes", w.b, b.len()),
        6 => format!("key {} is empty", w.what.index),
        7 => format!("key {name} appears twice"),
        8 => format!("bad value type {a} for {name}"),
        9 => format!("bad array element type {a} for {name}"),
        10 => format!("array {name}: {a} strings cannot fit in the {} bytes left", w.b),
        11 => format!("array {name}: nested too deeply"),
        12 => format!("array {name}: {a} nested arrays cannot fit in the {} bytes left", w.b),
        13 => format!("array {name}: bad nested element type {a}"),
        14 => format!("truncated: array {name} of {a} {} elements does not fit in the {} bytes left", ValueType::from_id(w.c as u32).map_or("", ValueType::name), w.b),
        15 => bad_alignment(&kvs.get(a as usize).and_then(stored).unwrap_or(Stored::Bool(false))),
        16 => format!("tensor {name}: rank {a} (1 to {MAX_RANK} allowed)"),
        17 => {
            let before: Vec<u64> = b[w.c as usize..].chunks_exact(8).take(w.b as usize).map(|d| u64::from_le_bytes(d.try_into().unwrap())).collect();
            format!("tensor {name}: dimension {a} (dims so far {before:?}) gives a zero or too large element count")
        }
        18 => "no tensor data after the index".into(),
        19 => format!("tensor {name}: unknown ggml type {a}"),
        20 => format!("tensor {name}: innermost dimension {a} is not a multiple of the {} block ({} weights)", ty(), TYPES.get(w.b as usize).map_or(0, |t| t.weights)),
        21 => format!("tensor {name}: {a} {} weights do not fit in the {}-byte data section", ty(), w.c),
        22 => format!("tensor {name}: offset {a} is not a multiple of the alignment {}", w.c),
        23 => format!("tensor {name}: data [{a}, +{}) lies outside the {}-byte data section", w.b, w.c),
        code => format!("error {code} of the reader"),
    }
}

/// The answer of one language to [`super::parse`].
pub struct Answer(pub(super) Result<Parsed, GgufError>);

impl Answer {
    pub fn is_ok(&self) -> bool {
        self.0.is_ok()
    }

    /// Of a refused file.
    pub fn message(&self) -> Option<&str> {
        self.0.as_ref().err().map(|e| &*e.msg)
    }
}

pub fn in_rust(b: &[u8], file: &str) -> Answer {
    Answer(parse_in_rust(b, file))
}

pub fn in_rattle(b: &[u8], file: &str) -> Answer {
    Answer(parse(b, file))
}

impl SameBits for Answer {
    fn same_bits(&self, other: &Self) -> bool {
        same(&self.0, &other.0)
    }
}

pub(super) fn same(one: &Result<Parsed, GgufError>, other: &Result<Parsed, GgufError>) -> bool {
    let bits = |s: Stored| match s {
        Stored::F64(f, _) => f.to_bits(),
        _ => 0,
    };
    // two NaNs with the same bits are the same
    let kv = |(x, y): (&(String, Stored), &(String, Stored))| x.0 == y.0 && bits(x.1) == bits(y.1) && (x.1 == y.1 || matches!((x.1, y.1), (Stored::F64(a, s), Stored::F64(_, t)) if a.is_nan() && s == t));
    match (one, other) {
        (Ok(a), Ok(b)) => (a.0, a.1, a.2) == (b.0, b.1, b.2) && a.3.len() == b.3.len() && a.3.iter().zip(&b.3).all(kv) && a.4 == b.4,
        (Err(a), Err(b)) => a == b,
        _ => false,
    }
}
