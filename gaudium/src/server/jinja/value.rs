//! The values of a template, and how Python compares and prints them.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use crate::json::JsonValue;

use super::parse::MacroDef;
use super::{rt, Pairs, R};

#[derive(Clone)]
pub enum Value {
    Undefined,
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    List(Rc<Vec<Value>>),
    /// Insertion-ordered mapping with string keys.
    Dict(Rc<Pairs>),
    Namespace(Rc<RefCell<Pairs>>),
    Macro(Arc<MacroDef>),
    Global(&'static str),
}

impl Value {
    pub fn str(s: impl AsRef<str>) -> Value {
        Value::Str(Rc::from(s.as_ref()))
    }

    pub(super) fn list(v: Vec<Value>) -> Value {
        Value::List(Rc::new(v))
    }

    pub fn from_json(j: &JsonValue) -> Value {
        match j {
            JsonValue::Null => Value::None,
            JsonValue::Bool(b) => Value::Bool(*b),
            JsonValue::Int(i) => Value::Int(*i),
            JsonValue::Float(f) => Value::Float(*f),
            JsonValue::Str(s) => Value::str(s),
            JsonValue::Array(a) => Value::list(a.iter().map(Value::from_json).collect()),
            JsonValue::Object(o) => Value::Dict(Rc::new(
                o.iter()
                    .map(|(k, v)| (k.clone(), Value::from_json(v)))
                    .collect(),
            )),
        }
    }

    pub(super) fn truthy(&self) -> bool {
        match self {
            Value::Undefined | Value::None => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::List(l) => !l.is_empty(),
            Value::Dict(d) => !d.is_empty(),
            Value::Namespace(_) | Value::Macro(_) | Value::Global(_) => true,
        }
    }

    pub(super) fn type_name(&self) -> &'static str {
        match self {
            Value::Undefined => "undefined",
            Value::None => "none",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::List(_) => "list",
            Value::Dict(_) => "dict",
            Value::Namespace(_) => "namespace",
            Value::Macro(_) | Value::Global(_) => "function",
        }
    }

    pub(super) fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Bool(b) => Some(f64::from(u8::from(*b))),
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) => Some(*f),
            _ => None,
        }
    }

    pub(super) fn as_int(&self) -> Option<i64> {
        match self {
            Value::Bool(b) => Some(i64::from(*b)),
            Value::Int(i) => Some(*i),
            _ => None,
        }
    }

    /// Python `str()`; an undefined value prints as nothing.
    pub(super) fn to_text(&self) -> String {
        match self {
            Value::Undefined => String::new(),
            Value::Str(s) => s.to_string(),
            other => other.repr(),
        }
    }

    /// Python `repr()`.
    pub(super) fn repr(&self) -> String {
        match self {
            Value::Undefined => "Undefined".into(),
            Value::None => "None".into(),
            Value::Bool(true) => "True".into(),
            Value::Bool(false) => "False".into(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => python_float(*f),
            Value::Str(s) => python_str_repr(s),
            Value::List(l) => format!(
                "[{}]",
                l.iter().map(Value::repr).collect::<Vec<_>>().join(", ")
            ),
            Value::Dict(d) => format!(
                "{{{}}}",
                d.iter()
                    .map(|(k, v)| format!("{}: {}", python_str_repr(k), v.repr()))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Value::Namespace(_) => "<Namespace>".into(),
            Value::Macro(m) => format!("<macro {}>", m.name),
            Value::Global(n) => format!("<function {n}>"),
        }
    }

    pub(super) fn get_item(&self, key: &str) -> Option<Value> {
        match self {
            Value::Dict(d) => d.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone()),
            Value::Namespace(n) => n
                .borrow()
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.clone()),
            _ => None,
        }
    }

    /// The values a `for` loop (or a sequence filter) walks.
    pub(super) fn iterate(&self) -> R<Vec<Value>> {
        Ok(match self {
            Value::Undefined => Vec::new(),
            Value::List(l) => l.as_ref().clone(),
            Value::Dict(d) => d.iter().map(|(k, _)| Value::str(k)).collect(),
            Value::Str(s) => s.chars().map(|c| Value::str(c.to_string())).collect(),
            other => return rt(format!("'{}' object is not iterable", other.type_name())),
        })
    }
}

pub(super) fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Undefined, Value::Undefined) | (Value::None, Value::None) => true,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::List(x), Value::List(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| values_equal(p, q))
        }
        (Value::Dict(x), Value::Dict(y)) => {
            x.len() == y.len()
                && x.iter().all(|(k, v)| {
                    y.iter()
                        .find(|(k2, _)| k2 == k)
                        .is_some_and(|(_, v2)| values_equal(v, v2))
                })
        }
        (Value::Namespace(x), Value::Namespace(y)) => Rc::ptr_eq(x, y),
        _ => match (a.as_int(), b.as_int()) {
            (Some(x), Some(y)) => x == y,
            _ => match (a.as_f64(), b.as_f64()) {
                (Some(x), Some(y)) => x == y,
                _ => false,
            },
        },
    }
}

pub(super) fn compare(a: &Value, b: &Value) -> R<std::cmp::Ordering> {
    use std::cmp::Ordering;
    match (a, b) {
        (Value::Str(x), Value::Str(y)) => Ok(x.cmp(y)),
        (Value::List(x), Value::List(y)) => {
            for (p, q) in x.iter().zip(y.iter()) {
                let o = compare(p, q)?;
                if o != Ordering::Equal {
                    return Ok(o);
                }
            }
            Ok(x.len().cmp(&y.len()))
        }
        _ => match (a.as_int(), b.as_int()) {
            (Some(x), Some(y)) => Ok(x.cmp(&y)),
            _ => match (a.as_f64(), b.as_f64()) {
                (Some(x), Some(y)) => Ok(x.partial_cmp(&y).unwrap_or(Ordering::Equal)),
                _ => rt(format!(
                    "'<' not supported between '{}' and '{}'",
                    a.type_name(),
                    b.type_name()
                )),
            },
        },
    }
}

/// Python's `repr(float)`: the shortest text that reads back, `1e+16` style exponents.
pub fn python_float(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let s = format!("{f:?}");
    match s.split_once('e') {
        None => s,
        Some((mant, exp)) => {
            let (sign, digits) = match exp.strip_prefix('-') {
                Some(d) => ('-', d),
                None => ('+', exp),
            };
            format!("{mant}e{sign}{digits:0>2}")
        }
    }
}

pub(super) fn python_str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut o = String::with_capacity(s.len() + 2);
    o.push(quote);
    for c in s.chars() {
        match c {
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c == quote => {
                o.push('\\');
                o.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                o.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => o.push(c),
        }
    }
    o.push(quote);
    o
}

/// The arguments of Python's `json.dumps` that `tojson` passes on.
#[derive(Clone)]
pub(super) struct JsonOpts {
    pub(super) indent: Option<usize>,
    pub(super) item_sep: String,
    pub(super) key_sep: String,
    pub(super) sort_keys: bool,
    pub(super) ensure_ascii: bool,
}

impl JsonOpts {
    /// `json.dumps(v, ensure_ascii=False, indent=indent)`.
    pub(super) fn new(indent: Option<usize>) -> Self {
        Self {
            item_sep: if indent.is_some() { "," } else { ", " }.into(),
            key_sep: ": ".into(),
            indent,
            sort_keys: false,
            ensure_ascii: false,
        }
    }
}

/// A JSON string literal as Python writes it (`ensure_ascii`: every non-ASCII character as
/// `\uXXXX`, UTF-16 surrogate pairs above the BMP).
fn json_str(o: &mut String, s: &str, ensure_ascii: bool) {
    o.push('"');
    if ensure_ascii && !s.is_ascii() {
        let mut ascii = String::new();
        for c in s.chars() {
            if c.is_ascii() {
                ascii.push(c);
                continue;
            }
            crate::json::escape_json_into(o, &ascii);
            ascii.clear();
            let mut units = [0u16; 2];
            for u in c.encode_utf16(&mut units) {
                o.push_str(&format!("\\u{u:04x}"));
            }
        }
        crate::json::escape_json_into(o, &ascii);
    } else {
        crate::json::escape_json_into(o, s);
    }
    o.push('"');
}

/// Python `json.dumps(v, ...)` with the options of [`JsonOpts`].
pub(super) fn json_dumps(v: &Value, opts: &JsonOpts, level: usize, o: &mut String) -> R<()> {
    let indent = opts.indent;
    let newline = |o: &mut String, level: usize| {
        if let Some(n) = indent {
            o.push('\n');
            o.push_str(&" ".repeat(n * level));
        }
    };
    let item_sep = opts.item_sep.as_str();
    match v {
        Value::None => o.push_str("null"),
        Value::Bool(b) => o.push_str(if *b { "true" } else { "false" }),
        Value::Int(i) => o.push_str(&i.to_string()),
        Value::Float(f) => o.push_str(&match *f {
            x if x.is_nan() => "NaN".to_string(),
            x if x.is_infinite() => if x > 0.0 { "Infinity" } else { "-Infinity" }.to_string(),
            x => python_float(x),
        }),
        Value::Str(s) => json_str(o, s, opts.ensure_ascii),
        Value::List(l) => {
            if l.is_empty() {
                o.push_str("[]");
                return Ok(());
            }
            o.push('[');
            for (i, x) in l.iter().enumerate() {
                if i > 0 {
                    o.push_str(item_sep);
                }
                newline(o, level + 1);
                json_dumps(x, opts, level + 1, o)?;
            }
            newline(o, level);
            o.push(']');
        }
        Value::Dict(_) | Value::Namespace(_) => {
            let mut pairs: Pairs = match v {
                Value::Dict(d) => d.as_ref().clone(),
                Value::Namespace(n) => n.borrow().clone(),
                _ => unreachable!(),
            };
            if opts.sort_keys {
                pairs.sort_by(|a, b| a.0.cmp(&b.0));
            }
            if pairs.is_empty() {
                o.push_str("{}");
                return Ok(());
            }
            o.push('{');
            for (i, (k, x)) in pairs.iter().enumerate() {
                if i > 0 {
                    o.push_str(item_sep);
                }
                newline(o, level + 1);
                json_str(o, k, opts.ensure_ascii);
                o.push_str(&opts.key_sep);
                json_dumps(x, opts, level + 1, o)?;
            }
            newline(o, level);
            o.push('}');
        }
        Value::Undefined => return rt("an undefined value is not JSON serializable"),
        Value::Macro(_) | Value::Global(_) => return rt("a function is not JSON serializable"),
    }
    Ok(())
}
