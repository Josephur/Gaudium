//! Schemas made of other schemas: `allOf` with several schemas, `anyOf` / `oneOf` beside other
//! keywords, and the checks `oneOf` and literals need.
//!
//! A combination is expanded to a short list of plain schemas (an `anyOf` of them): each
//! `allOf` member, `$ref` and keyword set beside a combinator is a conjunct, each `anyOf` /
//! `oneOf` a choice, and the conjuncts of every choice are merged keyword by keyword into one
//! schema (types and literals intersected, bounds tightened, properties and patterns joined, a
//! property two members both describe becoming an `allOf` of the two). The list is bounded by
//! [`MAX_ALIVE`], the nesting by [`MAX_EXPAND_DEPTH`], and every merged schema is charged to the
//! compile budget.
//!
//! `oneOf` is held to "exactly one" only where that is decidable from the schemas: its branches
//! must be pairwise disjoint (different types, literal sets, number or length ranges, formats,
//! or a property both require with disjoint values). The reply then matches one branch exactly
//! when it matches any. Otherwise the schema is refused with the two branches named.

use super::build::{kw_err, type_of_value, ANNOTATIONS};
use super::range::{scaled, step_digits, Range};
use super::{regex, MAX_ALIVE};
use crate::json::{parse_json, JsonValue};
use std::collections::HashMap;

type Obj = Vec<(String, JsonValue)>;

/// Schemas inside each other (`allOf`, `anyOf`, `oneOf`, `$ref`) one expansion may follow.
pub const MAX_EXPAND_DEPTH: u32 = 32;
/// Comparisons one `oneOf` disjointness check may make before it gives up (and refuses).
const MAX_DISJOINT_STEPS: u32 = 100_000;

/// Compile bytes charged for each schema an expansion visits.
const VISIT_WEIGHT: u64 = 64;
/// Disjointness steps one check of literals against a `pattern` or `format` counts as (it
/// compiles the pattern).
const PATTERN_STEPS: u32 = 10_000;

const COMBINATORS: [&str; 4] = ["allOf", "anyOf", "oneOf", "$ref"];

/// The schema a local `$ref` points at in `root`. `Err`: why it can not be followed.
pub fn resolve<'a>(root: &'a JsonValue, r: &str) -> Result<&'a JsonValue, String> {
    let mut target = root;
    if r != "#" {
        let Some(rest) = r.strip_prefix("#/") else {
            return Err(format!("'{r}' is not a local reference ('#/$defs/...')"));
        };
        for part in rest.split('/') {
            let key = part.replace("~1", "/").replace("~0", "~");
            target = match target.get(&key) {
                Some(c) => c,
                None => return Err(format!("'{r}' points at nothing")),
            };
        }
    }
    Ok(target)
}

/// A rough size of `v` in compiled bytes, for the budget.
fn weight(v: &JsonValue) -> u64 {
    match v {
        JsonValue::Str(s) => 16 + s.len() as u64,
        JsonValue::Array(a) => a.iter().fold(16, |w, x| w.saturating_add(weight(x))),
        JsonValue::Object(o) => o
            .iter()
            .fold(16, |w, (k, x)| w.saturating_add(16 + k.len() as u64).saturating_add(weight(x))),
        _ => 16,
    }
}

/// One choice of plain schemas that must all hold, each with its weight.
type Conj = Vec<(JsonValue, u64)>;

pub struct Expand<'a> {
    pub root: &'a JsonValue,
    pub path: &'a str,
    /// Charges compile bytes; `false`: over the budget.
    pub charge: &'a mut dyn FnMut(u64) -> bool,
    pub budget_err: fn() -> String,
}

impl Expand<'_> {
    /// The plain schemas `s` is an `anyOf` of (no `allOf`, `anyOf`, `oneOf` or `$ref` at their
    /// top). Empty: no value meets `s`.
    // TODO(rusty-bends-overhaul): the expansion is at most MAX_ALIVE schemas, each charged before it is built.
    pub fn expand(&mut self, s: &JsonValue) -> Result<Vec<JsonValue>, String> {
        let mut out = Vec::new();
        for conj in self.dnf(s, 0)? {
            let members: Vec<&JsonValue> = conj.iter().map(|(v, _)| v).collect();
            if !(self.charge)(conj.iter().fold(0u64, |a, (_, w)| a.saturating_add(*w))) {
                return Err((self.budget_err)());
            }
            if let Some(m) = merge_all(&members, self.path)? {
                out.push(m);
            }
        }
        Ok(out)
    }

    fn dnf(&mut self, s: &JsonValue, depth: u32) -> Result<Vec<Conj>, String> {
        let path = self.path;
        let o = match s {
            JsonValue::Bool(true) => return Ok(vec![Vec::new()]),
            JsonValue::Bool(false) => return Ok(Vec::new()),
            JsonValue::Object(o) => o,
            _ => return Err(format!("response schema: a schema combined at {path} must be an object")),
        };
        if depth > MAX_EXPAND_DEPTH {
            return Err(format!(
                "response schema: combines schemas (allOf, anyOf, oneOf, $ref) more than {MAX_EXPAND_DEPTH} deep at {path}"
            ));
        }
        // every schema visited is paid for, an empty one too: `$ref`s can name the same schema
        // twice at each level
        if !(self.charge)(VISIT_WEIGHT) {
            return Err((self.budget_err)());
        }
        let mut parts: Vec<Vec<Conj>> = Vec::new();
        let rest: Obj = o.iter().filter(|(k, _)| !COMBINATORS.contains(&k.as_str())).cloned().collect();
        if rest.iter().any(|(k, _)| !ANNOTATIONS.contains(&k.as_str())) {
            let v = JsonValue::Object(rest);
            let w = weight(&v);
            parts.push(vec![vec![(v, w)]]);
        }
        if let Some(r) = s.get("$ref") {
            let Some(r) = r.as_str() else {
                return Err(kw_err(path, "$ref", "must be a string"));
            };
            let t = resolve(self.root, r).map_err(|why| kw_err(path, "$ref", &why))?;
            parts.push(self.dnf(t, depth + 1)?);
        }
        if let Some(all) = s.get("allOf") {
            let Some(list) = all.as_array().filter(|l| !l.is_empty()) else {
                return Err(kw_err(path, "allOf", "must be a non-empty array"));
            };
            for m in list {
                parts.push(self.dnf(m, depth + 1)?);
            }
        }
        for kw in ["anyOf", "oneOf"] {
            let Some(list) = s.get(kw) else { continue };
            let Some(list) = list.as_array().filter(|l| !l.is_empty()) else {
                return Err(kw_err(path, kw, "must be a non-empty array"));
            };
            if list.len() as u64 > MAX_ALIVE {
                return Err(too_many(path, kw));
            }
            if kw == "oneOf" {
                check_one_of(self.root, list, path)?;
            }
            let mut union = Vec::new();
            for b in list {
                union.extend(self.dnf(b, depth + 1)?);
                if union.len() as u64 > MAX_ALIVE {
                    return Err(too_many(path, kw));
                }
            }
            parts.push(union);
        }
        let mut acc: Vec<Conj> = vec![Vec::new()];
        for p in parts {
            let mut next = Vec::new();
            for a in &acc {
                for c in &p {
                    if next.len() as u64 >= MAX_ALIVE {
                        return Err(too_many(path, "allOf"));
                    }
                    let cost = a.iter().chain(c).fold(0u64, |x, (_, w)| x.saturating_add(*w));
                    if !(self.charge)(cost) {
                        return Err((self.budget_err)());
                    }
                    let mut x = a.clone();
                    x.extend(c.iter().cloned());
                    next.push(x);
                }
            }
            acc = next;
        }
        Ok(acc)
    }
}

fn too_many(path: &str, kw: &str) -> String {
    kw_err(
        path,
        kw,
        &format!("expands to more than the {MAX_ALIVE} alternatives a reply can follow at once"),
    )
}

fn get<'a>(o: &'a Obj, k: &str) -> Option<&'a JsonValue> {
    o.iter().find(|(n, _)| n == k).map(|(_, v)| v)
}

fn set(o: &mut Obj, k: &str, v: JsonValue) {
    match o.iter_mut().find(|(n, _)| n == k) {
        Some(slot) => slot.1 = v,
        None => o.push((k.to_string(), v)),
    }
}

fn remove(o: &mut Obj, k: &str) -> Option<JsonValue> {
    let i = o.iter().position(|(n, _)| n == k)?;
    Some(o.remove(i).1)
}

/// Equal JSON values, numbers compared by value (`1` and `1.0`).
pub fn json_eq(a: &JsonValue, b: &JsonValue) -> bool {
    match (a, b) {
        (JsonValue::Int(x), JsonValue::Float(y)) | (JsonValue::Float(y), JsonValue::Int(x)) => *x as f64 == *y,
        (JsonValue::Array(x), JsonValue::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| json_eq(p, q)),
        (JsonValue::Object(x), JsonValue::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.iter().any(|(k2, v2)| k == k2 && json_eq(v, v2)))
        }
        _ => a == b,
    }
}

/// Both schemas, as one (`allOf` of the two, or the one alone).
fn both(a: Option<&JsonValue>, b: Option<&JsonValue>) -> Option<JsonValue> {
    match (a, b) {
        (None, x) | (x, None) => x.cloned(),
        (Some(JsonValue::Bool(true)), Some(x)) | (Some(x), Some(JsonValue::Bool(true))) => Some(x.clone()),
        (Some(x), Some(y)) if json_eq(x, y) => Some(x.clone()),
        (Some(x), Some(y)) => Some(JsonValue::Object(vec![(
            "allOf".to_string(),
            JsonValue::Array(vec![x.clone(), y.clone()]),
        )])),
    }
}

/// The draft-4 boolean `exclusiveMinimum` / `exclusiveMaximum` as the numeric form.
fn normalize(o: &mut Obj, path: &str) -> Result<(), String> {
    for (ex, inc) in [("exclusiveMinimum", "minimum"), ("exclusiveMaximum", "maximum")] {
        match get(o, ex) {
            Some(JsonValue::Bool(false)) => {
                remove(o, ex);
            }
            Some(JsonValue::Bool(true)) => {
                let Some(v) = remove(o, inc) else {
                    return Err(kw_err(path, ex, &format!("is true without '{inc}'")));
                };
                set(o, ex, v);
            }
            _ => {}
        }
    }
    Ok(())
}

const TYPES: [&str; 7] = ["object", "array", "string", "number", "integer", "boolean", "null"];

fn type_list(v: Option<&JsonValue>) -> Option<Vec<String>> {
    match v? {
        JsonValue::Str(t) => Some(vec![t.clone()]),
        JsonValue::Array(a) => Some(a.iter().filter_map(|t| t.as_str().map(str::to_string)).collect()),
        _ => None,
    }
}

/// The type names both lists admit (`integer` is a `number`).
fn type_meet(a: &[String], b: &[String]) -> Vec<String> {
    let admits = |l: &[String], t: &str| l.iter().any(|x| x == t || (t == "integer" && x == "number"));
    let mut out: Vec<String> = Vec::new();
    for t in TYPES {
        let keep = if t == "number" {
            admits(a, "number") && admits(b, "number")
        } else {
            admits(a, t) && admits(b, t)
        };
        if keep {
            out.push(t.to_string());
        }
    }
    // `number` admits every integer: the pair is one number
    if out.iter().any(|t| t == "number") {
        out.retain(|t| t != "integer");
    }
    out
}

fn literal_list(o: &Obj) -> Option<Vec<JsonValue>> {
    if let Some(c) = get(o, "const") {
        return Some(vec![c.clone()]);
    }
    get(o, "enum").and_then(JsonValue::as_array).map(<[JsonValue]>::to_vec)
}

fn pattern_list(v: &JsonValue) -> Vec<JsonValue> {
    match v {
        JsonValue::Array(a) => a.clone(),
        x => vec![x.clone()],
    }
}

/// A decimal `d / 10^n` as a JSON number.
fn decimal(mut d: i128, mut n: u32) -> Option<JsonValue> {
    while n > 0 && d % 10 == 0 {
        d /= 10;
        n -= 1;
    }
    if n == 0 {
        return i64::try_from(d).ok().map(JsonValue::Int);
    }
    let s = d.to_string();
    let s = if s.len() <= n as usize { format!("{}{s}", "0".repeat(n as usize + 1 - s.len())) } else { s };
    let (w, f) = s.split_at(s.len() - n as usize);
    parse_json(&format!("{w}.{f}")).ok()
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The keywords of one type, dropped from a merged schema whose types exclude it.
const TYPED: [(&str, &str); 15] = [
    ("properties", "object"), ("required", "object"), ("additionalProperties", "object"),
    ("items", "array"), ("prefixItems", "array"), ("minItems", "array"), ("maxItems", "array"),
    ("minLength", "string"), ("maxLength", "string"), ("format", "string"), ("pattern", "string"),
    ("minimum", "number"), ("maximum", "number"), ("exclusiveMinimum", "number"), ("exclusiveMaximum", "number"),
];

/// The schemas of `members` as one, or `None` when no value meets them all.
fn merge_all(members: &[&JsonValue], path: &str) -> Result<Option<JsonValue>, String> {
    let mut acc: Obj = Vec::new();
    for m in members {
        let mut o: Obj = m.as_object().map(<[_]>::to_vec).unwrap_or_default();
        normalize(&mut o, path)?;
        if !merge_into(&mut acc, o, path)? {
            return Ok(None);
        }
    }
    if let Some(types) = type_list(get(&acc, "type")) {
        let admits = |t: &str| types.iter().any(|x| x == t || (t == "number" && x == "integer"));
        acc.retain(|(k, _)| {
            let kind = TYPED.iter().find(|(n, _)| n == k).map(|(_, t)| *t).or((k == "multipleOf").then_some("number"));
            kind.is_none_or(admits)
        });
    }
    Ok(Some(JsonValue::Object(acc)))
}

/// Merges `b` into `a`; `false`: no value meets both.
fn merge_into(a: &mut Obj, b: Obj, path: &str) -> Result<bool, String> {
    let objecty = ["properties", "additionalProperties"];
    let a_shape = (get(a, "properties").cloned(), get(a, "additionalProperties").cloned());
    let b_shape = (get(&b, "properties").cloned(), get(&b, "additionalProperties").cloned());
    let arrayish = ["prefixItems", "items"];
    let a_arr = (get(a, "prefixItems").cloned(), get(a, "items").cloned());
    let b_arr = (get(&b, "prefixItems").cloned(), get(&b, "items").cloned());
    for (k, bv) in b {
        if objecty.contains(&k.as_str()) || arrayish.contains(&k.as_str()) {
            continue;
        }
        let Some(av) = get(a, &k).cloned() else {
            if k == "const" || k == "enum" {
                if let Some(l) = literal_list(a) {
                    // the other side's literals, met below
                    let mine = literal_list(&vec![(k.clone(), bv.clone())]).unwrap_or_default();
                    let kept: Vec<JsonValue> = l.into_iter().filter(|v| mine.iter().any(|w| json_eq(v, w))).collect();
                    if kept.is_empty() {
                        return Ok(false);
                    }
                    remove(a, "const");
                    set(a, "enum", JsonValue::Array(kept));
                    continue;
                }
            }
            a.push((k, bv));
            continue;
        };
        let kw = k.as_str();
        if ANNOTATIONS.contains(&kw) {
            continue;
        }
        let num = |v: &JsonValue| scaled(v).ok_or_else(|| kw_err(path, kw, "must be a finite number within the supported decimal precision"));
        let count = |v: &JsonValue| match v {
            JsonValue::Int(n) if *n >= 0 => Ok(*n),
            _ => Err(kw_err(path, kw, "must be a non-negative integer")),
        };
        let merged = match kw {
            "type" => {
                let (Some(x), Some(y)) = (type_list(Some(&av)), type_list(Some(&bv))) else {
                    return Err(kw_err(path, "type", "must be a type name or a list of them"));
                };
                let m = type_meet(&x, &y);
                if m.is_empty() {
                    return Ok(false);
                }
                if m.len() == 1 {
                    JsonValue::Str(m[0].clone())
                } else {
                    JsonValue::Array(m.into_iter().map(JsonValue::Str).collect())
                }
            }
            "const" | "enum" => {
                let x = literal_list(a).unwrap_or_default();
                let y = literal_list(&vec![(k.clone(), bv.clone())]).unwrap_or_default();
                let kept: Vec<JsonValue> = x.into_iter().filter(|v| y.iter().any(|w| json_eq(v, w))).collect();
                if kept.is_empty() {
                    return Ok(false);
                }
                remove(a, "const");
                set(a, "enum", JsonValue::Array(kept));
                continue;
            }
            "required" => {
                let mut list = av.as_array().map(<[_]>::to_vec).unwrap_or_default();
                for r in bv.as_array().unwrap_or(&[]) {
                    if !list.contains(r) {
                        list.push(r.clone());
                    }
                }
                JsonValue::Array(list)
            }
            "minItems" | "minLength" => JsonValue::Int(count(&av)?.max(count(&bv)?)),
            "maxItems" | "maxLength" => JsonValue::Int(count(&av)?.min(count(&bv)?)),
            "minimum" | "exclusiveMinimum" => if num(&bv)? > num(&av)? { bv } else { av },
            "maximum" | "exclusiveMaximum" => if num(&bv)? < num(&av)? { bv } else { av },
            "multipleOf" => {
                let bad = || kw_err(path, "multipleOf", "must be a number above 0");
                let (x, nx) = step_digits(&av).ok_or_else(bad)?;
                let (y, ny) = step_digits(&bv).ok_or_else(bad)?;
                let n = nx.max(ny);
                let big = || kw_err(path, "multipleOf", "the steps' least common multiple is too large");
                let x = x.checked_mul(10_i128.pow(n - nx)).ok_or_else(big)?;
                let y = y.checked_mul(10_i128.pow(n - ny)).ok_or_else(big)?;
                let l = (x / gcd(x, y)).checked_mul(y).ok_or_else(big)?;
                decimal(l, n).ok_or_else(big)?
            }
            "format" => {
                if !json_eq(&av, &bv) {
                    return Err(kw_err(path, "format", "differs between the combined schemas"));
                }
                av
            }
            "pattern" => {
                let mut list = pattern_list(&av);
                list.extend(pattern_list(&bv));
                JsonValue::Array(list)
            }
            // a keyword outside the subset: kept, so the compiler names it
            _ => av,
        };
        set(a, kw, merged);
    }
    if a_shape.0.is_some() || a_shape.1.is_some() || b_shape.0.is_some() || b_shape.1.is_some() {
        let props = |p: &Option<JsonValue>| -> Obj { p.as_ref().and_then(JsonValue::as_object).map(<[_]>::to_vec).unwrap_or_default() };
        let (pa, pb) = (props(&a_shape.0), props(&b_shape.0));
        let closed = |x: &Option<JsonValue>| x == &Some(JsonValue::Bool(false));
        // what one side holds a property's value to: its own schema, its additionalProperties,
        // or nothing; `None` outside: the side does not admit the property
        let side = |p: &Obj, extra: &Option<JsonValue>, k: &str| -> Option<Option<JsonValue>> {
            match get(p, k) {
                Some(s) => Some(Some(s.clone())),
                None if closed(extra) => None,
                None => Some(extra.clone().filter(|e| matches!(e, JsonValue::Object(_)))),
            }
        };
        let mut merged: Obj = Vec::new();
        for (k, _) in pa.iter().chain(pb.iter()) {
            if get(&merged, k).is_some() {
                continue;
            }
            let (Some(x), Some(y)) = (side(&pa, &a_shape.1, k), side(&pb, &b_shape.1, k)) else {
                continue;
            };
            merged.push((k.clone(), both(x.as_ref(), y.as_ref()).unwrap_or(JsonValue::Bool(true))));
        }
        let extra = if closed(&a_shape.1) || closed(&b_shape.1) {
            Some(JsonValue::Bool(false))
        } else {
            let s = |x: &Option<JsonValue>| x.clone().filter(|e| matches!(e, JsonValue::Object(_)));
            both(s(&a_shape.1).as_ref(), s(&b_shape.1).as_ref())
        };
        // a required property one side does not admit leaves no object
        let required = get(a, "required").and_then(JsonValue::as_array).unwrap_or(&[]);
        let no_object = extra == Some(JsonValue::Bool(false))
            && required.iter().any(|r| r.as_str().is_some_and(|r| get(&merged, r).is_none()));
        if no_object {
            if let Some(mut types) = type_list(get(a, "type")) {
                types.retain(|t| t != "object");
                if types.is_empty() {
                    return Ok(false);
                }
                set(a, "type", JsonValue::Array(types.into_iter().map(JsonValue::Str).collect()));
            }
        }
        remove(a, "properties");
        remove(a, "additionalProperties");
        if !merged.is_empty() || a_shape.0.is_some() || b_shape.0.is_some() {
            a.push(("properties".to_string(), JsonValue::Object(merged)));
        }
        if let Some(e) = extra {
            a.push(("additionalProperties".to_string(), e));
        }
    }
    if a_arr.0.is_some() || a_arr.1.is_some() || b_arr.0.is_some() || b_arr.1.is_some() {
        let list = |p: &Option<JsonValue>| p.as_ref().and_then(JsonValue::as_array).map(<[_]>::to_vec).unwrap_or_default();
        let (la, lb) = (list(&a_arr.0), list(&b_arr.0));
        let forbidden = |x: &Option<JsonValue>| x == &Some(JsonValue::Bool(false));
        let at = |l: &[JsonValue], items: &Option<JsonValue>, i: usize| -> Option<Option<JsonValue>> {
            match l.get(i) {
                Some(s) => Some(Some(s.clone())),
                None if forbidden(items) => None,
                None => Some(items.clone()),
            }
        };
        let mut prefix = Vec::new();
        let mut closed = false;
        for i in 0..la.len().max(lb.len()) {
            match (at(&la, &a_arr.1, i), at(&lb, &b_arr.1, i)) {
                (Some(x), Some(y)) => prefix.push(both(x.as_ref(), y.as_ref()).unwrap_or(JsonValue::Bool(true))),
                _ => {
                    closed = true;
                    break;
                }
            }
        }
        let items = if closed || forbidden(&a_arr.1) || forbidden(&b_arr.1) {
            Some(JsonValue::Bool(false))
        } else {
            both(a_arr.1.as_ref(), b_arr.1.as_ref())
        };
        remove(a, "prefixItems");
        remove(a, "items");
        if !prefix.is_empty() {
            a.push(("prefixItems".to_string(), JsonValue::Array(prefix)));
        }
        if let Some(i) = items {
            a.push(("items".to_string(), i));
        }
    }
    Ok(true)
}

/// Refuses a `oneOf` whose branches can not be told apart from the schemas alone.
// TODO(rusty-bends-overhaul): a oneOf compiles only when its branches are proved pairwise disjoint.
pub fn check_one_of(root: &JsonValue, list: &[JsonValue], path: &str) -> Result<(), String> {
    let mut steps = 0u32;
    for i in 0..list.len() {
        for j in i + 1..list.len() {
            if !disjoint(root, &list[i], &list[j], &mut steps, 0) {
                let why = if steps > MAX_DISJOINT_STEPS {
                    format!("has more branches than can be checked to exclude each other ({MAX_DISJOINT_STEPS} steps); use anyOf")
                } else {
                    format!(
                        "branches {i} and {j} may both hold for one value, so a reply can not be held to exactly one; \
                         use anyOf, or tell them apart (different types or literals, ranges that do not overlap, \
                         or a property both require with different const values)"
                    )
                };
                return Err(kw_err(path, "oneOf", &why));
            }
        }
    }
    Ok(())
}

const NULL: u8 = 1;
const BOOL: u8 = 2;
const OBJECT: u8 = 4;
const ARRAY: u8 = 8;
const STRING: u8 = 16;
const INT: u8 = 32;
const FRACTION: u8 = 64;

fn mask(s: &JsonValue) -> u8 {
    let Some(types) = type_list(s.get("type")) else {
        return 127;
    };
    types.iter().fold(0, |m, t| {
        m | match t.as_str() {
            "null" => NULL,
            "boolean" => BOOL,
            "object" => OBJECT,
            "array" => ARRAY,
            "string" => STRING,
            "integer" => INT,
            "number" => INT | FRACTION,
            _ => 127,
        }
    })
}

fn deref<'a>(root: &'a JsonValue, mut s: &'a JsonValue) -> Option<&'a JsonValue> {
    for _ in 0..MAX_EXPAND_DEPTH {
        let Some(r) = s.get("$ref").and_then(JsonValue::as_str) else {
            return Some(s);
        };
        // a `$ref` with keywords beside it: only the reference is followed here
        s = resolve(root, r).ok()?;
    }
    None
}

/// No value meets both `a` and `b` (conservative: `false` when not shown).
fn disjoint(root: &JsonValue, a: &JsonValue, b: &JsonValue, steps: &mut u32, depth: u32) -> bool {
    *steps += 1;
    if *steps > MAX_DISJOINT_STEPS || depth > MAX_EXPAND_DEPTH {
        return false;
    }
    let (Some(a), Some(b)) = (deref(root, a), deref(root, b)) else {
        return false;
    };
    match (a, b) {
        (JsonValue::Bool(false), _) | (_, JsonValue::Bool(false)) => return true,
        (JsonValue::Object(_), JsonValue::Object(_)) => {}
        _ => return false,
    }
    for (x, y) in [(a, b), (b, a)] {
        for kw in ["anyOf", "oneOf"] {
            if let Some(l) = x.get(kw).and_then(JsonValue::as_array) {
                if l.iter().all(|br| disjoint(root, br, y, steps, depth + 1)) {
                    return true;
                }
            }
        }
        if let Some(l) = x.get("allOf").and_then(JsonValue::as_array) {
            if l.iter().any(|m| disjoint(root, m, y, steps, depth + 1)) {
                return true;
            }
        }
    }
    let lits = |s: &JsonValue| s.as_object().and_then(|o| literal_list(&o.to_vec()));
    let (la, lb) = (lits(a), lits(b));
    if la.is_some() != lb.is_some() && [a, b].iter().any(|s| s.get("pattern").or(s.get("format")).is_some()) {
        *steps = steps.saturating_add(PATTERN_STEPS);
        if *steps > MAX_DISJOINT_STEPS {
            return false;
        }
    }
    let mut dfas = Dfas::new();
    match (la, lb) {
        (Some(la), Some(lb)) => return !la.iter().any(|v| lb.iter().any(|w| json_eq(v, w))),
        (Some(l), None) => return l.iter().all(|v| !may_hold(v, b, &mut dfas)),
        (None, Some(l)) => return l.iter().all(|v| !may_hold(v, a, &mut dfas)),
        (None, None) => {}
    }
    let common = mask(a) & mask(b);
    [NULL, BOOL, OBJECT, ARRAY, STRING, INT, FRACTION]
        .into_iter()
        .filter(|bit| common & bit != 0)
        .all(|bit| match bit {
            OBJECT => objects_disjoint(root, a, b, steps, depth),
            ARRAY => apart(a, b, "minItems", "maxItems"),
            STRING => strings_disjoint(a, b),
            INT => numbers_disjoint(a, b, true),
            FRACTION => numbers_disjoint(a, b, false),
            _ => false,
        })
}

/// `v` might meet `s` (only its own type and scalar keywords are looked at).
fn may_hold(v: &JsonValue, s: &JsonValue, dfas: &mut Dfas) -> bool {
    if let Some(types) = type_list(s.get("type")) {
        if !types.iter().any(|t| type_of_value(t, v)) {
            return false;
        }
    }
    !matches!(literal_fits("#", "enum", v, s, dfas), Ok(false))
}

/// The two length ranges do not overlap.
fn apart(a: &JsonValue, b: &JsonValue, lower: &str, upper: &str) -> bool {
    let n = |s: &JsonValue, k: &str| s.get(k).and_then(JsonValue::as_u64);
    let below = |x: &JsonValue, y: &JsonValue| matches!((n(x, upper), n(y, lower)), (Some(h), Some(l)) if h < l);
    below(a, b) || below(b, a)
}

fn strings_disjoint(a: &JsonValue, b: &JsonValue) -> bool {
    // the supported formats have no string in common
    fn format(s: &JsonValue) -> Option<&str> {
        const FIXED: [&str; 5] = ["date", "time", "date-time", "uuid", "ipv4"];
        s.get("format").and_then(JsonValue::as_str).filter(|f| FIXED.contains(f))
    }
    matches!((format(a), format(b)), (Some(x), Some(y)) if x != y) || apart(a, b, "minLength", "maxLength")
}

fn numbers_disjoint(a: &JsonValue, b: &JsonValue, integer: bool) -> bool {
    match (Range::new(a, integer), Range::new(b, integer)) {
        (Ok(x), Ok(y)) => {
            let ((lo1, hi1), (lo2, hi2)) = (x.bounds(), y.bounds());
            hi1 < lo2 || hi2 < lo1
        }
        // a side with no number of this kind
        (Err((_, why)), _) | (_, Err((_, why))) => why.starts_with("leaves no"),
    }
}

fn objects_disjoint(root: &JsonValue, a: &JsonValue, b: &JsonValue, steps: &mut u32, depth: u32) -> bool {
    let required = |s: &JsonValue| -> Vec<String> {
        s.get("required")
            .and_then(JsonValue::as_array)
            .map(|l| l.iter().filter_map(|r| r.as_str().map(str::to_string)).collect())
            .unwrap_or_default()
    };
    let prop = |s: &JsonValue, k: &str| s.get("properties").and_then(|p| p.get(k)).cloned();
    let closed = |s: &JsonValue| s.get("additionalProperties") == Some(&JsonValue::Bool(false));
    for (x, y) in [(a, b), (b, a)] {
        if closed(y) && required(x).iter().any(|r| prop(y, r).is_none()) {
            return true;
        }
    }
    let rb = required(b);
    required(a).iter().filter(|r| rb.contains(r)).any(|r| match (prop(a, r), prop(b, r)) {
        (Some(x), Some(y)) => disjoint(root, &x, &y, steps, depth + 1),
        _ => false,
    })
}

/// The compiled `pattern` and `format` of one schema, kept over its literals (each keyword is
/// compiled once, however many literals stand beside it).
pub type Dfas = HashMap<&'static str, regex::Dfa>;

/// `t` matches every pattern of `ps`, the patterns of the keyword `kw` of one schema.
fn matches(path: &str, kw: &'static str, ps: &[&str], t: &str, dfas: &mut Dfas) -> Result<bool, String> {
    if !dfas.contains_key(kw) {
        let d = regex::compile(ps, 0, u32::MAX, &[]).map_err(|(_, why)| kw_err(path, kw, &why))?;
        dfas.insert(kw, d);
    }
    Ok(dfas.get(kw).is_some_and(|d| d.matches(t.as_bytes())))
}

/// Whether the literal `v` meets the keywords of `s` beside its `enum` / `const` (`lit`).
/// `dfas` belongs to `s`. `Err`: a keyword this check can not judge on `v` (the schema is refused rather than the
/// keyword left unenforced), or a malformed one.
// TODO(rusty-bends-overhaul): a literal is kept only when every keyword beside it is checked to hold.
pub fn literal_fits(path: &str, lit: &str, v: &JsonValue, s: &JsonValue, dfas: &mut Dfas) -> Result<bool, String> {
    let Some(o) = s.as_object() else {
        return Ok(true);
    };
    let beside = |k: &str| kw_err(path, k, &format!("can not stand beside '{lit}'"));
    let mut range_checked = false;
    for (k, kv) in o {
        let k = k.as_str();
        if ANNOTATIONS.contains(&k) || matches!(k, "enum" | "const" | "type") {
            continue;
        }
        let fits = match (k, v) {
            ("minLength" | "maxLength", JsonValue::Str(t)) => {
                let Some(n) = kv.as_u64() else {
                    return Err(kw_err(path, k, "must be a non-negative integer"));
                };
                let chars = t.chars().count() as u64;
                if k == "minLength" { chars >= n } else { chars <= n }
            }
            ("pattern", JsonValue::Str(t)) => {
                let list = pattern_list(kv);
                let mut ps = Vec::with_capacity(list.len());
                for p in &list {
                    ps.push(p.as_str().ok_or_else(|| kw_err(path, "pattern", "must be a string"))?);
                }
                matches(path, "pattern", &ps, t, dfas)?
            }
            ("format", JsonValue::Str(t)) => match kv.as_str().and_then(regex::format_pattern) {
                Some(p) => matches(path, "format", &[p], t, dfas)?,
                None => return Err(beside(k)),
            },
            ("minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" | "multipleOf", JsonValue::Int(_) | JsonValue::Float(_)) => {
                if range_checked {
                    continue;
                }
                range_checked = true;
                match Range::new(s, false) {
                    Ok(r) => r.holds(v),
                    Err((key, why)) if why.starts_with("leaves no") => {
                        let _ = key;
                        false
                    }
                    Err((key, why)) => return Err(kw_err(path, key, &why)),
                }
            }
            ("minLength" | "maxLength" | "pattern" | "format", _) => true,
            ("minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" | "multipleOf", _) => true,
            ("properties" | "required" | "additionalProperties", JsonValue::Object(_)) => return Err(beside(k)),
            ("properties" | "required" | "additionalProperties", _) => true,
            ("items" | "prefixItems" | "minItems" | "maxItems", JsonValue::Array(_)) => return Err(beside(k)),
            ("items" | "prefixItems" | "minItems" | "maxItems", _) => true,
            _ => return Err(beside(k)),
        };
        if !fits {
            return Ok(false);
        }
    }
    Ok(true)
}
