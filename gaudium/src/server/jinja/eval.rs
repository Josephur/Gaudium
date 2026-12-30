//! Runs a parsed chat template.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use super::ops::{binary, call_method, index_value, now_utc, slice_value, strftime_utc, test};
use super::parse::{Expr, Kwargs, Lit, MacroDef, Node};
use super::value::Value;
use super::{rt, Error, Pairs, R};

// ------------------------------------------------------------------------------- interpreter

pub(super) enum Flow {
    Normal,
    Break,
    Continue,
}

const GLOBALS: &[&str] = &[
    "namespace",
    "range",
    "raise_exception",
    "strftime_now",
    "dict",
];
const MAX_DEPTH: usize = 96;

pub(super) struct Interp {
    pub(super) scopes: Vec<Pairs>,
    pub(super) depth: usize,
    /// What `strftime_now` tells, in seconds since 1970 (`None`: the current time).
    pub(super) now: Option<i64>,
}

pub(super) struct Args {
    pub(super) pos: Vec<Value>,
    pub(super) kw: Pairs,
}

impl Args {
    /// Positional `i`, else keyword `name`.
    pub(super) fn get(&self, i: usize, name: &str) -> Option<Value> {
        self.pos.get(i).cloned().or_else(|| {
            self.kw
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
        })
    }

    pub(super) fn text(&self, i: usize, name: &str) -> Option<String> {
        self.get(i, name).map(|v| v.to_text())
    }
}

impl Interp {
    fn lookup(&self, name: &str) -> Value {
        for frame in self.scopes.iter().rev() {
            if let Some((_, v)) = frame.iter().rev().find(|(k, _)| k == name) {
                return v.clone();
            }
        }
        match GLOBALS.iter().find(|g| **g == name) {
            Some(g) => Value::Global(g),
            None => Value::Undefined,
        }
    }

    fn assign(&mut self, name: &str, v: Value) {
        let frame = self.scopes.last_mut().expect("a scope");
        match frame.iter_mut().find(|(k, _)| k == name) {
            Some(slot) => slot.1 = v,
            None => frame.push((name.to_string(), v)),
        }
    }

    fn assign_targets(&mut self, targets: &[String], v: Value) -> R<()> {
        if let [one] = targets {
            self.assign(one, v);
            return Ok(());
        }
        let items = v.iterate()?;
        if items.len() != targets.len() {
            return rt(format!(
                "cannot unpack {} values into {} names",
                items.len(),
                targets.len()
            ));
        }
        for (t, x) in targets.iter().zip(items) {
            self.assign(t, x);
        }
        Ok(())
    }

    pub(super) fn exec(&mut self, nodes: &[Node], out: &mut String) -> R<Flow> {
        for node in nodes {
            match node {
                Node::Text(t) => out.push_str(t),
                Node::Output(e) => out.push_str(&self.eval(e)?.to_text()),
                Node::If(arms, orelse) => {
                    let mut taken = false;
                    for (cond, body) in arms {
                        if self.eval(cond)?.truthy() {
                            taken = true;
                            match self.exec(body, out)? {
                                Flow::Normal => {}
                                flow => return Ok(flow),
                            }
                            break;
                        }
                    }
                    if !taken {
                        match self.exec(orelse, out)? {
                            Flow::Normal => {}
                            flow => return Ok(flow),
                        }
                    }
                }
                Node::For {
                    targets,
                    iter,
                    cond,
                    body,
                    orelse,
                } => self.exec_for(targets, iter, cond.as_ref(), body, orelse, out)?,
                Node::Set(targets, e) => {
                    let v = self.eval(e)?;
                    self.assign_targets(targets, v)?;
                }
                Node::SetAttr(ns, attr, e) => {
                    let v = self.eval(e)?;
                    match self.lookup(ns) {
                        Value::Namespace(n) => {
                            let mut n = n.borrow_mut();
                            match n.iter_mut().find(|(k, _)| k == attr) {
                                Some(slot) => slot.1 = v,
                                None => n.push((attr.clone(), v)),
                            }
                        }
                        _ => {
                            return rt(format!(
                                "cannot assign an attribute of '{ns}': not a namespace"
                            ))
                        }
                    }
                }
                Node::SetBlock(name, body) => {
                    let mut buf = String::new();
                    self.scopes.push(Vec::new());
                    let r = self.exec(body, &mut buf);
                    self.scopes.pop();
                    r?;
                    self.assign(name, Value::str(buf));
                }
                Node::Macro(m) => self.assign(&m.name, Value::Macro(Arc::clone(m))),
                Node::Do(e) => {
                    self.eval(e)?;
                }
                Node::Seq(body) => match self.exec(body, out)? {
                    Flow::Normal => {}
                    flow => return Ok(flow),
                },
                Node::Break => return Ok(Flow::Break),
                Node::Continue => return Ok(Flow::Continue),
            }
        }
        Ok(Flow::Normal)
    }

    fn exec_for(
        &mut self,
        targets: &[String],
        iter: &Expr,
        cond: Option<&Expr>,
        body: &[Node],
        orelse: &[Node],
        out: &mut String,
    ) -> R<()> {
        let seq = self.eval(iter)?;
        let mut items = match &seq {
            // a mapping walked with two names yields its pairs only through `items`; plain keys here
            Value::None => return rt("'none' object is not iterable"),
            other => other.iterate()?,
        };
        if let Some(c) = cond {
            let mut kept = Vec::with_capacity(items.len());
            for item in items {
                self.scopes.push(Vec::new());
                let ok = self
                    .assign_targets(targets, item.clone())
                    .and_then(|()| self.eval(c));
                self.scopes.pop();
                if ok?.truthy() {
                    kept.push(item);
                }
            }
            items = kept;
        }
        if items.is_empty() {
            self.exec(orelse, out)?;
            return Ok(());
        }
        let n = items.len();
        for i in 0..n {
            let int = |v: usize| Value::Int(v as i64);
            let lp: Pairs = vec![
                ("index".into(), int(i + 1)),
                ("index0".into(), int(i)),
                ("first".into(), Value::Bool(i == 0)),
                ("last".into(), Value::Bool(i + 1 == n)),
                ("length".into(), int(n)),
                ("revindex".into(), int(n - i)),
                ("revindex0".into(), int(n - i - 1)),
                (
                    "previtem".into(),
                    if i > 0 {
                        items[i - 1].clone()
                    } else {
                        Value::Undefined
                    },
                ),
                (
                    "nextitem".into(),
                    items.get(i + 1).cloned().unwrap_or(Value::Undefined),
                ),
            ];
            self.scopes
                .push(vec![("loop".into(), Value::Dict(Rc::new(lp)))]);
            let flow = self
                .assign_targets(targets, items[i].clone())
                .and_then(|()| self.exec(body, out));
            self.scopes.pop();
            if let Flow::Break = flow? {
                break;
            }
        }
        Ok(())
    }

    fn eval_args(&mut self, args: &[Expr], kwargs: &Kwargs) -> R<Args> {
        let mut a = Args {
            pos: Vec::with_capacity(args.len()),
            kw: Vec::with_capacity(kwargs.len()),
        };
        for e in args {
            a.pos.push(self.eval(e)?);
        }
        for (k, e) in kwargs {
            a.kw.push((k.clone(), self.eval(e)?));
        }
        Ok(a)
    }

    fn eval(&mut self, e: &Expr) -> R<Value> {
        Ok(match e {
            Expr::Lit(l) => match l {
                Lit::None => Value::None,
                Lit::Bool(b) => Value::Bool(*b),
                Lit::Int(i) => Value::Int(*i),
                Lit::Float(f) => Value::Float(*f),
                Lit::Str(s) => Value::str(s),
            },
            Expr::Name(n) => self.lookup(n),
            Expr::List(items) => {
                let mut v = Vec::with_capacity(items.len());
                for x in items {
                    v.push(self.eval(x)?);
                }
                Value::list(v)
            }
            Expr::Dict(items) => {
                let mut d: Pairs = Vec::with_capacity(items.len());
                for (k, x) in items {
                    let k = self.eval(k)?.to_text();
                    let x = self.eval(x)?;
                    match d.iter_mut().find(|(k2, _)| *k2 == k) {
                        Some(slot) => slot.1 = x,
                        None => d.push((k, x)),
                    }
                }
                Value::Dict(Rc::new(d))
            }
            Expr::Attr(obj, name) => self.eval(obj)?.get_item(name).unwrap_or(Value::Undefined),
            Expr::Index(obj, idx) => {
                let o = self.eval(obj)?;
                let i = self.eval(idx)?;
                index_value(&o, &i)?
            }
            Expr::Slice(obj, parts) => {
                let o = self.eval(obj)?;
                let mut p = [None, None, None];
                for (slot, part) in p.iter_mut().zip(parts.iter()) {
                    if let Some(x) = part {
                        *slot = match self.eval(x)? {
                            Value::None => None,
                            v => Some(v.as_int().ok_or_else(|| {
                                Error::Runtime("slice indices must be integers".into())
                            })?),
                        };
                    }
                }
                slice_value(&o, p)?
            }
            Expr::Call(callee, args, kwargs) => {
                if let Expr::Attr(obj, method) = callee.as_ref() {
                    let o = self.eval(obj)?;
                    // a callable stored under that name (a macro in a namespace) wins over a method
                    return match o.get_item(method) {
                        Some(f @ (Value::Macro(_) | Value::Global(_))) => {
                            let a = self.eval_args(args, kwargs)?;
                            self.call(&f, a)
                        }
                        _ => {
                            let a = self.eval_args(args, kwargs)?;
                            call_method(&o, method, &a)
                        }
                    };
                }
                let f = self.eval(callee)?;
                let a = self.eval_args(args, kwargs)?;
                self.call(&f, a)?
            }
            Expr::Filter(obj, name, args, kwargs) => {
                let v = self.eval(obj)?;
                let a = self.eval_args(args, kwargs)?;
                self.filter(name, v, &a)?
            }
            Expr::Test(obj, name, args, negated) => {
                let v = self.eval(obj)?;
                let mut a = Vec::with_capacity(args.len());
                for x in args {
                    a.push(self.eval(x)?);
                }
                Value::Bool(test(name, &v, &a)? != *negated)
            }
            Expr::Not(x) => Value::Bool(!self.eval(x)?.truthy()),
            Expr::Neg(x) => match self.eval(x)? {
                Value::Float(f) => Value::Float(-f),
                v => match v.as_int() {
                    Some(i) => Value::Int(-i),
                    None => return rt(format!("bad operand for unary -: '{}'", v.type_name())),
                },
            },
            Expr::Binary("and", l, r) => {
                let a = self.eval(l)?;
                if a.truthy() {
                    self.eval(r)?
                } else {
                    a
                }
            }
            Expr::Binary("or", l, r) => {
                let a = self.eval(l)?;
                if a.truthy() {
                    a
                } else {
                    self.eval(r)?
                }
            }
            Expr::Binary(op, l, r) => {
                let a = self.eval(l)?;
                let b = self.eval(r)?;
                binary(op, &a, &b)?
            }
            Expr::Cond(test, then, other) => {
                if self.eval(test)?.truthy() {
                    self.eval(then)?
                } else {
                    match other {
                        Some(o) => self.eval(o)?,
                        None => Value::Undefined,
                    }
                }
            }
        })
    }

    fn call(&mut self, f: &Value, a: Args) -> R<Value> {
        match f {
            Value::Macro(m) => self.call_macro(m, a),
            Value::Global("namespace") | Value::Global("dict") => {
                let mut pairs: Pairs = Vec::new();
                if let Some(Value::Dict(d)) = a.pos.first() {
                    pairs.extend(d.iter().cloned());
                }
                for (k, v) in a.kw {
                    match pairs.iter_mut().find(|(k2, _)| *k2 == k) {
                        Some(slot) => slot.1 = v,
                        None => pairs.push((k, v)),
                    }
                }
                Ok(if matches!(f, Value::Global("dict")) {
                    Value::Dict(Rc::new(pairs))
                } else {
                    Value::Namespace(Rc::new(RefCell::new(pairs)))
                })
            }
            Value::Global("range") => {
                let ints: Option<Vec<i64>> = a.pos.iter().map(Value::as_int).collect();
                let Some(ints) = ints else {
                    return rt("range() takes integers");
                };
                let (start, stop, step) = match ints.as_slice() {
                    [stop] => (0, *stop, 1),
                    [start, stop] => (*start, *stop, 1),
                    [start, stop, step] if *step != 0 => (*start, *stop, *step),
                    _ => return rt("range() takes 1 to 3 arguments and a non-zero step"),
                };
                let mut v = Vec::new();
                let mut x = start;
                while (step > 0 && x < stop) || (step < 0 && x > stop) {
                    if v.len() >= 1_000_000 {
                        return rt("range() is too long");
                    }
                    v.push(Value::Int(x));
                    x += step;
                }
                Ok(Value::list(v))
            }
            Value::Global("raise_exception") => {
                Err(Error::Raised(a.text(0, "message").unwrap_or_default()))
            }
            Value::Global("strftime_now") => Ok(Value::str(strftime_utc(
                &a.text(0, "format").unwrap_or_default(),
                self.now.unwrap_or_else(now_utc),
            ))),
            other => rt(format!("'{}' object is not callable", other.type_name())),
        }
    }

    fn call_macro(&mut self, m: &Arc<MacroDef>, a: Args) -> R<Value> {
        if self.depth >= MAX_DEPTH {
            return rt("macro recursion is too deep");
        }
        // a macro sees the template's top-level names and its own arguments
        let saved = self.scopes.split_off(1);
        self.scopes.push(Vec::new());
        self.depth += 1;
        let mut out = String::new();
        let r = (|| {
            for (i, (name, default)) in m.params.iter().enumerate() {
                let v = match a.get(i, name) {
                    Some(v) => v,
                    None => match default {
                        Some(d) => self.eval(d)?,
                        None => Value::Undefined,
                    },
                };
                self.assign(name, v);
            }
            self.exec(&m.body, &mut out)
        })();
        self.depth -= 1;
        self.scopes.truncate(1);
        self.scopes.extend(saved);
        r?;
        Ok(Value::str(out))
    }
}
