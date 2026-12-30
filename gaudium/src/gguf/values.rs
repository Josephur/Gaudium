//! GGUF metadata value representations (`Value`, `ArrayView`, `StrIter`, `ByteStrIter`) and
//! scalar decoders over borrowed memory-mapped slices.

use crate::decisions as v;

use super::types::ValueType;

/// Where a value lies in its file's mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Span {
    pub(super) start: usize,
    pub(super) len: usize,
}

/// A metadata value as stored: scalars decoded, strings and arrays left in the mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Stored {
    U64(u64, ValueType),
    I64(i64, ValueType),
    F64(f64, ValueType),
    Bool(bool),
    Str(Span),
    Array {
        elem: ValueType,
        count: u64,
        body: Span,
    },
}

/// A metadata value, borrowed from the file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value<'a> {
    /// Unsigned integers (`u8`, `u16`, `u32`, `u64`); the type says which.
    UInt(u64, ValueType),
    /// Signed integers (`i8` .. `i64`).
    Int(i64, ValueType),
    /// `f32` (widened exactly) or `f64`.
    Float(f64, ValueType),
    Bool(bool),
    Str(&'a str),
    Array(ArrayView<'a>),
}

impl<'a> Value<'a> {
    pub fn value_type(&self) -> ValueType {
        match self {
            Value::UInt(_, t) | Value::Int(_, t) | Value::Float(_, t) => *t,
            Value::Bool(_) => ValueType::Bool,
            Value::Str(_) => ValueType::Str,
            Value::Array(_) => ValueType::Array,
        }
    }
    /// The value as an unsigned integer (integers that are not negative, and booleans).
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::UInt(u, _) => Some(u),
            Value::Int(i, _) => u64::try_from(i).ok(),
            Value::Bool(b) => Some(b as u64),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Value::UInt(u, _) => i64::try_from(u).ok(),
            Value::Int(i, _) => Some(i),
            Value::Bool(b) => Some(b as i64),
            _ => None,
        }
    }
    /// Any number as `f64`.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::UInt(u, _) => Some(u as f64),
            Value::Int(i, _) => Some(i as f64),
            Value::Float(f, _) => Some(f),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&'a str> {
        match *self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<ArrayView<'a>> {
        match *self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// An array value left in the mapping: elements are decoded only when asked for, so a
/// 250 000-entry vocabulary costs nothing until it is read.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArrayView<'a> {
    pub(super) elem: ValueType,
    pub(super) count: u64,
    pub(super) body: &'a [u8],
}

impl<'a> ArrayView<'a> {
    pub fn elem_type(&self) -> ValueType {
        self.elem
    }
    pub fn len(&self) -> u64 {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    /// Element `k` of a numeric or boolean array.
    pub fn get(&self, k: u64) -> Option<Value<'a>> {
        let sz = self.elem.fixed_size()?;
        let len = self.body.len() as u64;
        if !v::gg_count_fits(k, sz, len) || !v::gg_span_ok(v::gg_elem_offset(k, sz), sz, len) {
            return None;
        }
        let at = v::gg_elem_offset(k, sz) as usize;
        Some(decode_scalar(self.elem, &self.body[at..at + sz as usize]))
    }
    /// Every element of a numeric array as `i64` (`None` for a float, string or nested array).
    pub fn to_i64(&self) -> Option<Vec<i64>> {
        if self.elem.is_float() || self.elem.fixed_size().is_none() {
            return None;
        }
        (0..self.count).map(|k| self.get(k)?.as_i64()).collect()
    }
    /// Every element of a numeric array as `f64`.
    pub fn to_f64(&self) -> Option<Vec<f64>> {
        self.elem.fixed_size()?;
        (0..self.count).map(|k| self.get(k)?.as_f64()).collect()
    }
    /// The elements of a string array, in order, borrowed from the mapping (lengths were checked
    /// when the file was opened; a string that is not UTF-8 is given as `None`).
    pub fn strings(&self) -> StrIter<'a> {
        StrIter {
            body: if self.elem == ValueType::Str {
                self.body
            } else {
                &[]
            },
            pos: 0,
            left: if self.elem == ValueType::Str {
                self.count
            } else {
                0
            },
        }
    }
    /// The raw bytes of each string element (tokens of a byte-level vocabulary need not be
    /// UTF-8).
    pub fn byte_strings(&self) -> ByteStrIter<'a> {
        ByteStrIter(self.strings())
    }
    /// Element `k` of a string array (walks the array: use [`Self::strings`] to read them all).
    pub fn string_at(&self, k: u64) -> Option<&'a [u8]> {
        self.byte_strings().nth(usize::try_from(k).ok()?)
    }
}

/// Iterator over a string array's elements as `&str` (`None` items for non-UTF-8 strings).
pub struct StrIter<'a> {
    body: &'a [u8],
    pos: u64,
    left: u64,
}

impl<'a> StrIter<'a> {
    fn next_bytes(&mut self) -> Option<&'a [u8]> {
        if self.left == 0 {
            return None;
        }
        let size = self.body.len() as u64;
        if !v::gg_span_ok(self.pos, 8, size) {
            self.left = 0;
            return None;
        }
        let p = self.pos as usize;
        let n = u64::from_le_bytes(self.body[p..p + 8].try_into().ok()?);
        let s = v::gg_pos_add(self.pos, 8);
        if !v::gg_span_ok(s, n, size) {
            self.left = 0;
            return None;
        }
        self.pos = v::gg_pos_add(s, n);
        self.left -= 1;
        Some(&self.body[s as usize..self.pos as usize])
    }
}

impl<'a> Iterator for StrIter<'a> {
    type Item = Option<&'a str>;
    fn next(&mut self) -> Option<Self::Item> {
        self.next_bytes().map(|b| std::str::from_utf8(b).ok())
    }
}

/// Iterator over a string array's elements as bytes.
pub struct ByteStrIter<'a>(StrIter<'a>);

impl<'a> Iterator for ByteStrIter<'a> {
    type Item = &'a [u8];
    fn next(&mut self) -> Option<&'a [u8]> {
        self.0.next_bytes()
    }
}

pub(super) fn decode_scalar(t: ValueType, b: &[u8]) -> Value<'_> {
    match t {
        ValueType::U8 => Value::UInt(b[0] as u64, t),
        ValueType::I8 => Value::Int(b[0] as i8 as i64, t),
        ValueType::U16 => Value::UInt(u16::from_le_bytes([b[0], b[1]]) as u64, t),
        ValueType::I16 => Value::Int(i16::from_le_bytes([b[0], b[1]]) as i64, t),
        ValueType::U32 => Value::UInt(u32::from_le_bytes(b[..4].try_into().unwrap()) as u64, t),
        ValueType::I32 => Value::Int(i32::from_le_bytes(b[..4].try_into().unwrap()) as i64, t),
        ValueType::F32 => Value::Float(f32::from_le_bytes(b[..4].try_into().unwrap()) as f64, t),
        ValueType::Bool => Value::Bool(b[0] != 0),
        ValueType::U64 => Value::UInt(u64::from_le_bytes(b[..8].try_into().unwrap()), t),
        ValueType::I64 => Value::Int(i64::from_le_bytes(b[..8].try_into().unwrap()), t),
        ValueType::F64 => Value::Float(f64::from_le_bytes(b[..8].try_into().unwrap()), t),
        // callers pass fixed-size types only
        ValueType::Str | ValueType::Array => Value::Bool(false),
    }
}
