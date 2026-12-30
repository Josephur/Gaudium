//! The operators and tests of the template language on its values.

use super::eval::Args;
use super::value::{compare, values_equal, Value};
use super::{rt, Error, Pairs, R};

pub(super) fn dict_items(v: &Value) -> Value {
    let pairs: Pairs = match v {
        Value::Dict(d) => d.as_ref().clone(),
        Value::Namespace(n) => n.borrow().clone(),
        _ => Vec::new(),
    };
    Value::list(
        pairs
            .into_iter()
            .map(|(k, x)| Value::list(vec![Value::str(k), x]))
            .collect(),
    )
}

pub(super) fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + &c.as_str().to_lowercase(),
        None => String::new(),
    }
}

pub(super) fn title(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    let mut start = true;
    for c in s.chars() {
        if c.is_alphabetic() {
            if start {
                o.extend(c.to_uppercase());
            } else {
                o.extend(c.to_lowercase());
            }
            start = false;
        } else {
            o.push(c);
            start = true;
        }
    }
    o
}

fn norm_index(i: i64, len: usize) -> Option<usize> {
    let i = if i < 0 { i + len as i64 } else { i };
    (i >= 0 && (i as usize) < len).then_some(i as usize)
}

pub(super) fn index_value(o: &Value, i: &Value) -> R<Value> {
    Ok(match (o, i) {
        (Value::Dict(_) | Value::Namespace(_), Value::Str(k)) => {
            o.get_item(k).unwrap_or(Value::Undefined)
        }
        (Value::List(l), _) if i.as_int().is_some() => {
            norm_index(i.as_int().unwrap(), l.len()).map_or(Value::Undefined, |k| l[k].clone())
        }
        (Value::Str(s), _) if i.as_int().is_some() => {
            let chars: Vec<char> = s.chars().collect();
            norm_index(i.as_int().unwrap(), chars.len())
                .map_or(Value::Undefined, |k| Value::str(chars[k].to_string()))
        }
        (Value::Undefined | Value::None, _) => {
            return rt(format!("'{}' object is not subscriptable", o.type_name()))
        }
        _ => Value::Undefined,
    })
}

pub(super) fn slice_value(o: &Value, p: [Option<i64>; 3]) -> R<Value> {
    fn pick<T: Clone>(items: &[T], p: [Option<i64>; 3]) -> R<Vec<T>> {
        let n = items.len() as i64;
        let step = p[2].unwrap_or(1);
        if step == 0 {
            return rt("slice step cannot be zero");
        }
        let clamp = |v: i64, lo: i64, hi: i64| {
            let v = if v < 0 { v + n } else { v };
            v.clamp(lo, hi)
        };
        let mut out = Vec::new();
        if step > 0 {
            // forward bounds come from the verified core (never past the end)
            let bound =
                |v: i64| crate::core::tool_calls::forward_slice_bound(v, items.len()) as i64;
            let start = p[0].map_or(0, bound);
            let stop = p[1].map_or(n, bound);
            let mut i = start;
            while i < stop {
                out.push(items[i as usize].clone());
                i += step;
            }
        } else {
            let start = p[0].map_or(n - 1, |v| clamp(v, -1, n - 1));
            let stop = p[1].map_or(-1, |v| clamp(v, -1, n - 1));
            let mut i = start;
            while i > stop {
                out.push(items[i as usize].clone());
                i += step;
            }
        }
        Ok(out)
    }
    match o {
        Value::List(l) => Ok(Value::list(pick(l, p)?)),
        Value::Str(s) => {
            let chars: Vec<char> = s.chars().collect();
            Ok(Value::str(pick(&chars, p)?.into_iter().collect::<String>()))
        }
        other => rt(format!("'{}' object is not sliceable", other.type_name())),
    }
}

pub(super) fn binary(op: &str, a: &Value, b: &Value) -> R<Value> {
    let bad = || {
        rt(format!(
            "unsupported operand types for {op}: '{}' and '{}'",
            a.type_name(),
            b.type_name()
        ))
    };
    Ok(match op {
        "==" => Value::Bool(values_equal(a, b)),
        "!=" => Value::Bool(!values_equal(a, b)),
        "<" => Value::Bool(compare(a, b)?.is_lt()),
        "<=" => Value::Bool(compare(a, b)?.is_le()),
        ">" => Value::Bool(compare(a, b)?.is_gt()),
        ">=" => Value::Bool(compare(a, b)?.is_ge()),
        "in" | "notin" => {
            let found = match (a, b) {
                (Value::Str(x), Value::Str(y)) => y.contains(x.as_ref()),
                (_, Value::List(l)) => l.iter().any(|x| values_equal(x, a)),
                (Value::Str(k), Value::Dict(_) | Value::Namespace(_)) => b.get_item(k).is_some(),
                (_, Value::Dict(_) | Value::Namespace(_) | Value::Undefined) => false,
                _ => return bad(),
            };
            Value::Bool(found == (op == "in"))
        }
        "~" => Value::str(a.to_text() + &b.to_text()),
        "+" => match (a, b) {
            (Value::Str(x), Value::Str(y)) => Value::str(format!("{x}{y}")),
            (Value::List(x), Value::List(y)) => {
                Value::list(x.iter().chain(y.iter()).cloned().collect())
            }
            _ => return arith(op, a, b).or_else(|_| bad()),
        },
        "*" => match (a, b) {
            (Value::Str(s), n) | (n, Value::Str(s)) if n.as_int().is_some() => {
                Value::str(s.repeat(n.as_int().unwrap().max(0) as usize))
            }
            _ => return arith(op, a, b).or_else(|_| bad()),
        },
        _ => return arith(op, a, b).or_else(|_| bad()),
    })
}

fn arith(op: &str, a: &Value, b: &Value) -> R<Value> {
    if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
        let v = match op {
            "+" => x.checked_add(y),
            "-" => x.checked_sub(y),
            "*" => x.checked_mul(y),
            "//" if y != 0 => Some(x.div_euclid(y) - i64::from(y < 0 && x.rem_euclid(y) != 0)),
            "%" if y != 0 => {
                Some(x - y * (x.div_euclid(y) - i64::from(y < 0 && x.rem_euclid(y) != 0)))
            }
            "**" if y >= 0 => u32::try_from(y).ok().and_then(|e| x.checked_pow(e)),
            "/" if y != 0 => return Ok(Value::Float(x as f64 / y as f64)),
            "**" => return Ok(Value::Float((x as f64).powf(y as f64))),
            _ => return rt("division by zero"),
        };
        return v
            .map(Value::Int)
            .ok_or_else(|| Error::Runtime("integer overflow".into()));
    }
    let (Some(x), Some(y)) = (a.as_f64(), b.as_f64()) else {
        return rt("not numbers");
    };
    Ok(Value::Float(match op {
        "+" => x + y,
        "-" => x - y,
        "*" => x * y,
        "/" if y != 0.0 => x / y,
        "//" if y != 0.0 => (x / y).floor(),
        "%" if y != 0.0 => x - y * (x / y).floor(),
        "**" => x.powf(y),
        _ => return rt("division by zero"),
    }))
}

pub(super) fn test(name: &str, v: &Value, args: &[Value]) -> R<bool> {
    let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Undefined);
    Ok(match name {
        "defined" => !matches!(v, Value::Undefined),
        "undefined" => matches!(v, Value::Undefined),
        "none" => matches!(v, Value::None),
        "string" => matches!(v, Value::Str(_)),
        "mapping" => matches!(v, Value::Dict(_)),
        "iterable" => matches!(
            v,
            Value::Str(_) | Value::List(_) | Value::Dict(_) | Value::Undefined
        ),
        "sequence" => matches!(v, Value::Str(_) | Value::List(_) | Value::Dict(_)),
        "number" => matches!(v, Value::Int(_) | Value::Float(_) | Value::Bool(_)),
        "integer" => matches!(v, Value::Int(_)),
        "float" => matches!(v, Value::Float(_)),
        "boolean" => matches!(v, Value::Bool(_)),
        "true" => matches!(v, Value::Bool(true)),
        "false" => matches!(v, Value::Bool(false)),
        "callable" => matches!(v, Value::Macro(_) | Value::Global(_)),
        "eq" | "equalto" | "sameas" | "==" => values_equal(v, &arg(0)),
        "ne" | "!=" => !values_equal(v, &arg(0)),
        "lt" | "lessthan" | "<" => compare(v, &arg(0))?.is_lt(),
        "le" | "<=" => compare(v, &arg(0))?.is_le(),
        "gt" | "greaterthan" | ">" => compare(v, &arg(0))?.is_gt(),
        "ge" | ">=" => compare(v, &arg(0))?.is_ge(),
        "in" => matches!(binary("in", v, &arg(0))?, Value::Bool(true)),
        "even" => v.as_int().is_some_and(|i| i % 2 == 0),
        "odd" => v.as_int().is_some_and(|i| i % 2 != 0),
        "divisibleby" => match (v.as_int(), arg(0).as_int()) {
            (Some(x), Some(y)) if y != 0 => x % y == 0,
            _ => return rt("divisibleby takes non-zero integers"),
        },
        "lower" => v.to_text().chars().all(|c| !c.is_uppercase()),
        "upper" => v.to_text().chars().all(|c| !c.is_lowercase()),
        other => return rt(format!("no test named '{other}'")),
    })
}

pub(super) fn call_method(o: &Value, method: &str, a: &Args) -> R<Value> {
    if let Value::Dict(_) | Value::Namespace(_) = o {
        return Ok(match method {
            "get" => {
                let key = a.pos.first().map(Value::to_text).unwrap_or_default();
                o.get_item(&key)
                    .or_else(|| a.get(1, "default"))
                    .unwrap_or(Value::None)
            }
            "items" => dict_items(o),
            "keys" => Value::list(o.iterate().unwrap_or_default()),
            "values" => {
                let Value::List(pairs) = dict_items(o) else {
                    unreachable!()
                };
                Value::list(
                    pairs
                        .iter()
                        .map(|p| index_value(p, &Value::Int(1)).unwrap_or(Value::Undefined))
                        .collect(),
                )
            }
            _ => return rt(format!("a mapping has no method '{method}'")),
        });
    }
    let Value::Str(s) = o else {
        return rt(format!(
            "'{}' object has no method '{method}'",
            o.type_name()
        ));
    };
    let s: &str = s;
    // an argument that is one string or a tuple of strings (`startswith`)
    let any_of = |v: Option<Value>, f: &dyn Fn(&str) -> bool| match v {
        Some(Value::List(l)) => l.iter().any(|x| f(&x.to_text())),
        Some(x) => f(&x.to_text()),
        None => false,
    };
    let strip = |how: u8| -> String {
        match a.pos.first() {
            Some(Value::Str(chars)) => {
                let m = |c: char| chars.contains(c);
                match how {
                    0 => s.trim_matches(m),
                    1 => s.trim_start_matches(m),
                    _ => s.trim_end_matches(m),
                }
            }
            _ => match how {
                0 => s.trim(),
                1 => s.trim_start(),
                _ => s.trim_end(),
            },
        }
        .to_string()
    };
    Ok(match method {
        "startswith" => Value::Bool(any_of(a.pos.first().cloned(), &|p| s.starts_with(p))),
        "endswith" => Value::Bool(any_of(a.pos.first().cloned(), &|p| s.ends_with(p))),
        "strip" => Value::str(strip(0)),
        "lstrip" => Value::str(strip(1)),
        "rstrip" => Value::str(strip(2)),
        "upper" => Value::str(s.to_uppercase()),
        "lower" => Value::str(s.to_lowercase()),
        "title" => Value::str(title(s)),
        "capitalize" => Value::str(capitalize(s)),
        "split" => {
            let limit = a
                .get(1, "maxsplit")
                .and_then(|n| n.as_int())
                .filter(|n| *n >= 0);
            let parts: Vec<String> = match a.pos.first() {
                Some(Value::Str(sep)) if !sep.is_empty() => match limit {
                    Some(n) => s
                        .splitn(n as usize + 1, sep.as_ref())
                        .map(str::to_string)
                        .collect(),
                    None => s.split(sep.as_ref()).map(str::to_string).collect(),
                },
                Some(Value::Str(_)) => return rt("empty separator"),
                _ => s.split_whitespace().map(str::to_string).collect(),
            };
            Value::list(parts.into_iter().map(Value::str).collect())
        }
        "splitlines" => Value::list(s.lines().map(Value::str).collect()),
        "replace" => match (a.pos.first(), a.pos.get(1)) {
            (Some(x), Some(y)) => Value::str(s.replace(&x.to_text(), &y.to_text())),
            _ => return rt("replace takes two arguments"),
        },
        "find" => {
            let needle = a.pos.first().map(Value::to_text).unwrap_or_default();
            Value::Int(
                s.find(&needle)
                    .map_or(-1, |byte| s[..byte].chars().count() as i64),
            )
        }
        "join" => {
            let parts: Vec<String> = match a.pos.first() {
                Some(v) => v.iterate()?.iter().map(Value::to_text).collect(),
                None => Vec::new(),
            };
            Value::str(parts.join(s))
        }
        "isdigit" => Value::Bool(!s.is_empty() && s.chars().all(|c| c.is_ascii_digit())),
        "isalpha" => Value::Bool(!s.is_empty() && s.chars().all(char::is_alphabetic)),
        "isalnum" => Value::Bool(!s.is_empty() && s.chars().all(char::is_alphanumeric)),
        "isspace" => Value::Bool(!s.is_empty() && s.chars().all(char::is_whitespace)),
        _ => return rt(format!("a string has no method '{method}'")),
    })
}

pub(super) fn now_utc() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

/// The start of the day `YYYY-MM-DD` in seconds since 1970, `None` for anything else.
// TODO(rusty-bends-overhaul): `strftime_utc("%Y-%m-%d", day_start(day))` is `day` for every day it takes.
pub fn day_start(day: &str) -> Option<i64> {
    let mut parts = day.split('-');
    let mut number = |digits: usize| {
        let part = parts.next().filter(|p| p.len() == digits && p.bytes().all(|b| b.is_ascii_digit()))?;
        part.parse::<i64>().ok()
    };
    let (year, month, date) = (number(4)?, number(2)?, number(2)?);
    // the day count of a civil date (the inverse of the one below)
    let (year, month) = if month > 2 { (year, month - 3) } else { (year - 1, month + 9) };
    let (era, yoe) = (year.div_euclid(400), year.rem_euclid(400));
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + (153 * month + 2) / 5 + date - 1;
    let secs = (era * 146_097 + doe - 719_468) * 86_400;
    // (February 30 or a month 13 comes back as another day)
    (strftime_utc("%Y-%m-%d", secs) == day).then_some(secs)
}

/// `strftime` of a time in UTC for the directives chat templates use.
pub(super) fn strftime_utc(format: &str, secs: i64) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS: [&str; 7] = [
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
    ];
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    // civil date from a day count (proleptic Gregorian calendar)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let weekday = DAYS[days.rem_euclid(7) as usize];
    let mut o = String::new();
    let mut it = format.chars();
    while let Some(c) = it.next() {
        if c != '%' {
            o.push(c);
            continue;
        }
        match it.next() {
            Some('Y') => o.push_str(&year.to_string()),
            Some('y') => o.push_str(&format!("{:02}", year.rem_euclid(100))),
            Some('m') => o.push_str(&format!("{month:02}")),
            Some('d') => o.push_str(&format!("{day:02}")),
            Some('e') => o.push_str(&format!("{day:2}")),
            Some('H') => o.push_str(&format!("{:02}", tod / 3600)),
            Some('M') => o.push_str(&format!("{:02}", tod / 60 % 60)),
            Some('S') => o.push_str(&format!("{:02}", tod % 60)),
            Some('B') => o.push_str(MONTHS[month as usize - 1]),
            Some('b') => o.push_str(&MONTHS[month as usize - 1][..3]),
            Some('A') => o.push_str(weekday),
            Some('a') => o.push_str(&weekday[..3]),
            Some('%') => o.push('%'),
            Some(other) => {
                o.push('%');
                o.push(other);
            }
            None => o.push('%'),
        }
    }
    o
}
