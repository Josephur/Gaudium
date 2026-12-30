//! The filters, methods and functions a chat template can call.

use super::eval::{Args, Interp};
use super::ops::{binary, capitalize, dict_items, test, title};
use super::value::{compare, json_dumps, values_equal, JsonOpts, Value};
use super::{rt, R};

impl Interp {
    pub(super) fn filter(&mut self, name: &str, v: Value, a: &Args) -> R<Value> {
        Ok(match name {
            "tojson" => {
                // the chat-template `tojson`: json.dumps(v, ensure_ascii=False, indent=None,
                // separators=None, sort_keys=False), each settable by keyword
                let indent = a
                    .get(1, "indent")
                    .and_then(|x| x.as_int())
                    .map(|n| n.max(0) as usize);
                let mut opts = JsonOpts::new(indent);
                if let Some(e) = a.get(0, "ensure_ascii") {
                    opts.ensure_ascii = e.truthy();
                }
                match a.get(2, "separators") {
                    None | Some(Value::None) => {}
                    Some(Value::List(l)) if l.len() == 2 => {
                        opts.item_sep = l[0].to_text();
                        opts.key_sep = l[1].to_text();
                    }
                    Some(_) => return rt("tojson: separators must be an (item, key) pair"),
                }
                if let Some(k) = a.get(3, "sort_keys") {
                    opts.sort_keys = k.truthy();
                }
                let mut o = String::new();
                json_dumps(&v, &opts, 0, &mut o)?;
                Value::str(o)
            }
            "string" => Value::str(v.to_text()),
            "safe" => v,
            "trim" => match a.text(0, "chars") {
                Some(chars) => Value::str(v.to_text().trim_matches(|c| chars.contains(c))),
                None => Value::str(v.to_text().trim()),
            },
            "upper" => Value::str(v.to_text().to_uppercase()),
            "lower" => Value::str(v.to_text().to_lowercase()),
            "capitalize" => Value::str(capitalize(&v.to_text())),
            "title" => Value::str(title(&v.to_text())),
            "default" | "d" => {
                let boolean = a.get(1, "boolean").is_some_and(|b| b.truthy());
                if matches!(v, Value::Undefined) || (boolean && !v.truthy()) {
                    a.get(0, "default_value").unwrap_or_else(|| Value::str(""))
                } else {
                    v
                }
            }
            "length" | "count" => Value::Int(match &v {
                Value::Str(s) => s.chars().count(),
                Value::List(l) => l.len(),
                Value::Dict(d) => d.len(),
                Value::Undefined => 0,
                other => {
                    return rt(format!(
                        "object of type '{}' has no length",
                        other.type_name()
                    ))
                }
            } as i64),
            "list" => Value::list(v.iterate()?),
            "items" => match &v {
                Value::Undefined => Value::list(Vec::new()),
                Value::Dict(_) | Value::Namespace(_) => dict_items(&v),
                _ => return rt("the items filter takes a mapping"),
            },
            "dictsort" => {
                let Value::List(pairs) = dict_items(&v) else {
                    unreachable!()
                };
                if !matches!(v, Value::Dict(_) | Value::Namespace(_)) {
                    return rt("the dictsort filter takes a mapping");
                }
                let case = a.get(0, "case_sensitive").is_some_and(|b| b.truthy());
                let by_value = a.text(1, "by").as_deref() == Some("value");
                let mut pairs = pairs.as_ref().clone();
                let mut err = None;
                pairs.sort_by(|x, y| {
                    let (Value::List(x), Value::List(y)) = (x, y) else {
                        unreachable!()
                    };
                    let i = usize::from(by_value);
                    let key = |v: &Value| match v {
                        Value::Str(s) if !case => Value::str(s.to_lowercase()),
                        other => other.clone(),
                    };
                    compare(&key(&x[i]), &key(&y[i])).unwrap_or_else(|e| {
                        err = Some(e);
                        std::cmp::Ordering::Equal
                    })
                });
                if let Some(e) = err {
                    return Err(e);
                }
                if a.get(2, "reverse").is_some_and(|b| b.truthy()) {
                    pairs.reverse();
                }
                Value::list(pairs)
            }
            "join" => {
                let sep = a.text(0, "d").unwrap_or_default();
                let attr = a.text(1, "attribute");
                let parts: Vec<String> = v
                    .iterate()?
                    .iter()
                    .map(|x| match &attr {
                        Some(k) => x.get_item(k).unwrap_or(Value::Undefined).to_text(),
                        None => x.to_text(),
                    })
                    .collect();
                Value::str(parts.join(&sep))
            }
            "first" => v.iterate()?.into_iter().next().unwrap_or(Value::Undefined),
            "last" => v.iterate()?.pop().unwrap_or(Value::Undefined),
            "reverse" => match &v {
                Value::Str(s) => Value::str(s.chars().rev().collect::<String>()),
                other => {
                    let mut l = other.iterate()?;
                    l.reverse();
                    Value::list(l)
                }
            },
            "unique" => {
                let mut seen: Vec<Value> = Vec::new();
                for x in v.iterate()? {
                    if !seen.iter().any(|s| values_equal(s, &x)) {
                        seen.push(x);
                    }
                }
                Value::list(seen)
            }
            "sort" => {
                let mut l = v.iterate()?;
                let attr = a.text(2, "attribute");
                let mut err = None;
                l.sort_by(|x, y| {
                    let key = |v: &Value| match &attr {
                        Some(k) => v.get_item(k).unwrap_or(Value::Undefined),
                        None => v.clone(),
                    };
                    compare(&key(x), &key(y)).unwrap_or_else(|e| {
                        err = Some(e);
                        std::cmp::Ordering::Equal
                    })
                });
                if let Some(e) = err {
                    return Err(e);
                }
                if a.get(0, "reverse").is_some_and(|b| b.truthy()) {
                    l.reverse();
                }
                Value::list(l)
            }
            "replace" => {
                let (Some(from), Some(to)) = (a.text(0, "old"), a.text(1, "new")) else {
                    return rt("replace takes two arguments");
                };
                let s = v.to_text();
                Value::str(match a.get(2, "count").and_then(|c| c.as_int()) {
                    Some(n) => s.replacen(&from, &to, n.max(0) as usize),
                    None => s.replace(&from, &to),
                })
            }
            "int" => match &v {
                Value::Float(f) => Value::Int(*f as i64),
                Value::Str(s) => match s.trim().parse::<i64>() {
                    Ok(i) => Value::Int(i),
                    Err(_) => match s.trim().parse::<f64>() {
                        Ok(f) => Value::Int(f as i64),
                        Err(_) => a.get(0, "default").unwrap_or(Value::Int(0)),
                    },
                },
                other => match other.as_int() {
                    Some(i) => Value::Int(i),
                    None => a.get(0, "default").unwrap_or(Value::Int(0)),
                },
            },
            "float" => match &v {
                Value::Str(s) => match s.trim().parse::<f64>() {
                    Ok(f) => Value::Float(f),
                    Err(_) => a.get(0, "default").unwrap_or(Value::Float(0.0)),
                },
                other => match other.as_f64() {
                    Some(f) => Value::Float(f),
                    None => a.get(0, "default").unwrap_or(Value::Float(0.0)),
                },
            },
            "abs" => match &v {
                Value::Float(f) => Value::Float(f.abs()),
                other => match other.as_int() {
                    Some(i) => Value::Int(i.abs()),
                    None => return rt("abs takes a number"),
                },
            },
            "min" | "max" => {
                let mut best: Option<Value> = None;
                for x in v.iterate()? {
                    let better = match &best {
                        None => true,
                        Some(b) => {
                            let o = compare(&x, b)?;
                            if name == "min" {
                                o.is_lt()
                            } else {
                                o.is_gt()
                            }
                        }
                    };
                    if better {
                        best = Some(x);
                    }
                }
                best.unwrap_or(Value::Undefined)
            }
            "sum" => {
                let mut acc = a.get(1, "start").unwrap_or(Value::Int(0));
                let attr = a.text(0, "attribute");
                for x in v.iterate()? {
                    let x = match &attr {
                        Some(k) => x.get_item(k).unwrap_or(Value::Undefined),
                        None => x,
                    };
                    acc = binary("+", &acc, &x)?;
                }
                acc
            }
            "map" => {
                let items = v.iterate()?;
                if let Some(attr) =
                    a.kw.iter()
                        .find(|(k, _)| k == "attribute")
                        .map(|(_, v)| v.to_text())
                {
                    let default =
                        a.kw.iter()
                            .find(|(k, _)| k == "default")
                            .map(|(_, v)| v.clone());
                    Value::list(
                        items
                            .iter()
                            .map(|x| {
                                attr.split('.')
                                    .try_fold(x.clone(), |cur, part| cur.get_item(part))
                                    .or_else(|| default.clone())
                                    .unwrap_or(Value::Undefined)
                            })
                            .collect(),
                    )
                } else {
                    let Some(fname) = a.pos.first().map(Value::to_text) else {
                        return rt("map needs a filter name or attribute=");
                    };
                    let rest = Args {
                        pos: a.pos[1..].to_vec(),
                        kw: a.kw.clone(),
                    };
                    let mut out = Vec::with_capacity(items.len());
                    for x in items {
                        out.push(self.filter(&fname, x, &rest)?);
                    }
                    Value::list(out)
                }
            }
            "select" | "reject" | "selectattr" | "rejectattr" => {
                let by_attr = name.ends_with("attr");
                let keep_on = name.starts_with("select");
                let mut pos = a.pos.iter();
                let attr = if by_attr {
                    match pos.next() {
                        Some(k) => Some(k.to_text()),
                        None => return rt(format!("{name} needs an attribute name")),
                    }
                } else {
                    None
                };
                let test_name = pos.next().map(Value::to_text);
                let test_args: Vec<Value> = pos.cloned().collect();
                let mut out = Vec::new();
                for x in v.iterate()? {
                    let subject = match &attr {
                        Some(k) => k
                            .split('.')
                            .try_fold(x.clone(), |cur, part| cur.get_item(part))
                            .unwrap_or(Value::Undefined),
                        None => x.clone(),
                    };
                    let hit = match &test_name {
                        Some(t) => test(t, &subject, &test_args)?,
                        None => subject.truthy(),
                    };
                    if hit == keep_on {
                        out.push(x);
                    }
                }
                Value::list(out)
            }
            "e" | "escape" => {
                let mut o = String::new();
                for c in v.to_text().chars() {
                    match c {
                        '&' => o.push_str("&amp;"),
                        '<' => o.push_str("&lt;"),
                        '>' => o.push_str("&gt;"),
                        '"' => o.push_str("&#34;"),
                        '\'' => o.push_str("&#39;"),
                        c => o.push(c),
                    }
                }
                Value::str(o)
            }
            "indent" => {
                let width = a
                    .get(0, "width")
                    .and_then(|w| w.as_int())
                    .unwrap_or(4)
                    .max(0) as usize;
                let first = a.get(1, "first").is_some_and(|b| b.truthy());
                let blank = a.get(2, "blank").is_some_and(|b| b.truthy());
                let pad = " ".repeat(width);
                let text = v.to_text();
                let mut o = String::new();
                for (i, line) in text.split('\n').enumerate() {
                    if i > 0 {
                        o.push('\n');
                    }
                    if (i > 0 || first) && (blank || !line.is_empty()) {
                        o.push_str(&pad);
                    }
                    o.push_str(line);
                }
                Value::str(o)
            }
            "round" => {
                let Some(f) = v.as_f64() else {
                    return rt("round takes a number");
                };
                let p = a.get(0, "precision").and_then(|p| p.as_int()).unwrap_or(0);
                let m = 10f64.powi(p as i32);
                Value::Float((f * m).round() / m)
            }
            other => return rt(format!("no filter named '{other}'")),
        })
    }
}
