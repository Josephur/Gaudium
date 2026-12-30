//! Parses the tokens of a chat template into its tree.

use std::sync::Arc;

use super::lex::{describe, Piece, Tok};
use super::{syn, R};

// --------------------------------------------------------------------------------------- AST

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Lit {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

pub(super) type Kwargs = Vec<(String, Expr)>;

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Expr {
    Lit(Lit),
    Name(String),
    List(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    Attr(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    Slice(Box<Expr>, [Option<Box<Expr>>; 3]),
    Call(Box<Expr>, Vec<Expr>, Kwargs),
    Filter(Box<Expr>, String, Vec<Expr>, Kwargs),
    Test(Box<Expr>, String, Vec<Expr>, bool),
    Not(Box<Expr>),
    Neg(Box<Expr>),
    Binary(&'static str, Box<Expr>, Box<Expr>),
    Cond(Box<Expr>, Box<Expr>, Option<Box<Expr>>),
}

#[derive(Debug, PartialEq)]
pub(super) enum Node {
    Text(String),
    Output(Expr),
    If(Vec<(Expr, Vec<Node>)>, Vec<Node>),
    For {
        targets: Vec<String>,
        iter: Expr,
        cond: Option<Expr>,
        body: Vec<Node>,
        orelse: Vec<Node>,
    },
    Set(Vec<String>, Expr),
    SetAttr(String, String, Expr),
    SetBlock(String, Vec<Node>),
    Macro(Arc<MacroDef>),
    Do(Expr),
    /// A run of nodes rendered in place (`{% generation %}`: the reference marks the assistant's
    /// part of the text with it and renders the body unchanged).
    Seq(Vec<Node>),
    Break,
    Continue,
}

#[derive(Debug, PartialEq)]
pub struct MacroDef {
    pub(super) name: String,
    pub(super) params: Vec<(String, Option<Expr>)>,
    pub(super) body: Vec<Node>,
}

// ------------------------------------------------------------------------------------ parser

/// How deep expressions and blocks may nest. The parser calls itself for each level: more could take the stack, and
/// with it the process.
pub(super) const MAX_NEST: usize = 100;

fn too_deep<T>() -> R<T> {
    syn(format!("nests more than {MAX_NEST} levels deep"))
}

struct ExprParser<'a> {
    t: &'a [Tok],
    i: usize,
    deep: usize,
}

impl<'a> ExprParser<'a> {
    fn new(t: &'a [Tok]) -> Self {
        Self { t, i: 0, deep: 0 }
    }

    /// Runs `part` a level deeper.
    // TODO(rusty-bends-overhaul): every way in which the parser calls itself leads through here, at most MAX_NEST deep.
    fn deeper(&mut self, part: fn(&mut Self) -> R<Expr>) -> R<Expr> {
        self.deep += 1;
        if self.deep > MAX_NEST {
            return too_deep();
        }
        let e = part(self);
        self.deep -= 1;
        e
    }

    fn peek(&self) -> Option<&'a Tok> {
        self.t.get(self.i)
    }

    fn is_op(&self, op: &str) -> bool {
        matches!(self.peek(), Some(Tok::Op(o)) if *o == op)
    }

    fn is_name(&self, name: &str) -> bool {
        matches!(self.peek(), Some(Tok::Name(n)) if n == name)
    }

    fn eat_op(&mut self, op: &str) -> bool {
        let hit = self.is_op(op);
        if hit {
            self.i += 1;
        }
        hit
    }

    fn eat_name(&mut self, name: &str) -> bool {
        let hit = self.is_name(name);
        if hit {
            self.i += 1;
        }
        hit
    }

    fn expect_op(&mut self, op: &str) -> R<()> {
        if self.eat_op(op) {
            Ok(())
        } else {
            syn(format!("expected '{op}', found {}", self.describe()))
        }
    }

    fn name(&mut self) -> R<String> {
        match self.peek() {
            Some(Tok::Name(n)) => {
                self.i += 1;
                Ok(n.clone())
            }
            _ => syn(format!("expected a name, found {}", self.describe())),
        }
    }

    fn describe(&self) -> String {
        describe(self.peek())
    }

    fn done(&self) -> R<()> {
        if self.i == self.t.len() {
            Ok(())
        } else {
            syn(format!("unexpected {}", self.describe()))
        }
    }

    fn expr(&mut self) -> R<Expr> {
        self.deeper(Self::whole)
    }

    fn whole(&mut self) -> R<Expr> {
        let mut e = self.or()?;
        while self.eat_name("if") {
            let test = self.or()?;
            let other = if self.eat_name("else") {
                Some(Box::new(self.expr()?))
            } else {
                None
            };
            e = Expr::Cond(Box::new(test), Box::new(e), other);
        }
        Ok(e)
    }

    fn or(&mut self) -> R<Expr> {
        let mut e = self.and()?;
        while self.eat_name("or") {
            e = Expr::Binary("or", Box::new(e), Box::new(self.and()?));
        }
        Ok(e)
    }

    fn and(&mut self) -> R<Expr> {
        let mut e = self.not()?;
        while self.eat_name("and") {
            e = Expr::Binary("and", Box::new(e), Box::new(self.not()?));
        }
        Ok(e)
    }

    fn not(&mut self) -> R<Expr> {
        if self.eat_name("not") {
            return Ok(Expr::Not(Box::new(self.deeper(Self::not)?)));
        }
        self.compare()
    }

    fn compare(&mut self) -> R<Expr> {
        let mut e = self.math1()?;
        loop {
            let op = if let Some(op) = ["==", "!=", "<=", ">=", "<", ">"]
                .into_iter()
                .find(|op| self.is_op(op))
            {
                self.i += 1;
                op
            } else if self.eat_name("in") {
                "in"
            } else if self.is_name("not")
                && matches!(self.t.get(self.i + 1), Some(Tok::Name(n)) if n == "in")
            {
                self.i += 2;
                "notin"
            } else {
                return Ok(e);
            };
            e = Expr::Binary(op, Box::new(e), Box::new(self.math1()?));
        }
    }

    fn math1(&mut self) -> R<Expr> {
        let mut e = self.concat()?;
        while let Some(op) = ["+", "-"].into_iter().find(|op| self.is_op(op)) {
            self.i += 1;
            e = Expr::Binary(op, Box::new(e), Box::new(self.concat()?));
        }
        Ok(e)
    }

    fn concat(&mut self) -> R<Expr> {
        let mut e = self.math2()?;
        while self.eat_op("~") {
            e = Expr::Binary("~", Box::new(e), Box::new(self.math2()?));
        }
        Ok(e)
    }

    fn math2(&mut self) -> R<Expr> {
        let mut e = self.pow()?;
        while let Some(op) = ["*", "//", "/", "%"].into_iter().find(|op| self.is_op(op)) {
            self.i += 1;
            e = Expr::Binary(op, Box::new(e), Box::new(self.pow()?));
        }
        Ok(e)
    }

    fn pow(&mut self) -> R<Expr> {
        let mut e = self.unary(true)?;
        while self.eat_op("**") {
            e = Expr::Binary("**", Box::new(e), Box::new(self.unary(true)?));
        }
        Ok(e)
    }

    fn unary(&mut self, with_filter: bool) -> R<Expr> {
        let e = if self.eat_op("-") {
            Expr::Neg(Box::new(self.deeper(|p| p.unary(false))?))
        } else if self.eat_op("+") {
            self.deeper(|p| p.unary(false))?
        } else {
            self.primary()?
        };
        let e = self.postfix(e)?;
        if with_filter {
            self.filters(e)
        } else {
            Ok(e)
        }
    }

    fn primary(&mut self) -> R<Expr> {
        let Some(tok) = self.peek() else {
            return syn("unexpected end of an expression");
        };
        self.i += 1;
        Ok(match tok {
            Tok::Name(n) => match n.as_str() {
                "true" | "True" => Expr::Lit(Lit::Bool(true)),
                "false" | "False" => Expr::Lit(Lit::Bool(false)),
                "none" | "None" => Expr::Lit(Lit::None),
                _ => Expr::Name(n.clone()),
            },
            Tok::Str(s) => {
                // adjacent string literals join
                let mut s = s.clone();
                while let Some(Tok::Str(more)) = self.peek() {
                    s.push_str(more);
                    self.i += 1;
                }
                Expr::Lit(Lit::Str(s))
            }
            Tok::Int(i) => Expr::Lit(Lit::Int(*i)),
            Tok::Float(f) => Expr::Lit(Lit::Float(*f)),
            Tok::Op("(") => {
                if self.eat_op(")") {
                    return Ok(Expr::List(Vec::new()));
                }
                let first = self.expr()?;
                if self.is_op(",") {
                    let mut items = vec![first];
                    while self.eat_op(",") {
                        if self.is_op(")") {
                            break;
                        }
                        items.push(self.expr()?);
                    }
                    self.expect_op(")")?;
                    Expr::List(items)
                } else {
                    self.expect_op(")")?;
                    first
                }
            }
            Tok::Op("[") => {
                let mut items = Vec::new();
                while !self.is_op("]") {
                    items.push(self.expr()?);
                    if !self.eat_op(",") {
                        break;
                    }
                }
                self.expect_op("]")?;
                Expr::List(items)
            }
            Tok::Op("{") => {
                let mut items = Vec::new();
                while !self.is_op("}") {
                    let k = self.expr()?;
                    self.expect_op(":")?;
                    items.push((k, self.expr()?));
                    if !self.eat_op(",") {
                        break;
                    }
                }
                self.expect_op("}")?;
                Expr::Dict(items)
            }
            _ => {
                self.i -= 1;
                return syn(format!("unexpected {}", self.describe()));
            }
        })
    }

    fn call_args(&mut self) -> R<(Vec<Expr>, Kwargs)> {
        let mut args = Vec::new();
        let mut kwargs = Vec::new();
        while !self.is_op(")") {
            let is_kw = matches!(self.peek(), Some(Tok::Name(_)))
                && matches!(self.t.get(self.i + 1), Some(Tok::Op("=")));
            if is_kw {
                let k = self.name()?;
                self.i += 1;
                kwargs.push((k, self.expr()?));
            } else {
                args.push(self.expr()?);
            }
            if !self.eat_op(",") {
                break;
            }
        }
        self.expect_op(")")?;
        Ok((args, kwargs))
    }

    fn postfix(&mut self, mut e: Expr) -> R<Expr> {
        loop {
            if self.eat_op(".") {
                let attr = match self.peek() {
                    Some(Tok::Name(n)) => n.clone(),
                    Some(Tok::Int(i)) => {
                        let idx = Expr::Lit(Lit::Int(*i));
                        self.i += 1;
                        e = Expr::Index(Box::new(e), Box::new(idx));
                        continue;
                    }
                    _ => {
                        return syn(format!(
                            "expected an attribute name, found {}",
                            self.describe()
                        ))
                    }
                };
                self.i += 1;
                e = Expr::Attr(Box::new(e), attr);
            } else if self.eat_op("[") {
                let mut parts: [Option<Box<Expr>>; 3] = [None, None, None];
                let mut slice = false;
                let mut n = 0;
                loop {
                    if self.is_op("]") {
                        break;
                    }
                    if self.eat_op(":") {
                        slice = true;
                        n += 1;
                        if n > 2 {
                            return syn("too many ':' in a slice");
                        }
                        continue;
                    }
                    parts[n] = Some(Box::new(self.expr()?));
                }
                self.expect_op("]")?;
                e = if slice {
                    Expr::Slice(Box::new(e), parts)
                } else {
                    match parts[0].take() {
                        Some(idx) => Expr::Index(Box::new(e), idx),
                        None => return syn("empty subscript"),
                    }
                };
            } else if self.eat_op("(") {
                let (args, kwargs) = self.call_args()?;
                e = Expr::Call(Box::new(e), args, kwargs);
            } else {
                return Ok(e);
            }
        }
    }

    fn filters(&mut self, mut e: Expr) -> R<Expr> {
        loop {
            if self.eat_op("|") {
                let name = self.name()?;
                let (args, kwargs) = if self.eat_op("(") {
                    self.call_args()?
                } else {
                    (Vec::new(), Vec::new())
                };
                e = Expr::Filter(Box::new(e), name, args, kwargs);
            } else if self.is_name("is") {
                self.i += 1;
                let negated = self.eat_name("not");
                let name = self.name()?;
                let mut args = Vec::new();
                if self.eat_op("(") {
                    args = self.call_args()?.0;
                } else {
                    let takes_arg = match self.peek() {
                        Some(Tok::Name(n)) => !matches!(
                            n.as_str(),
                            "else" | "or" | "and" | "if" | "in" | "is" | "not" | "recursive"
                        ),
                        Some(Tok::Str(_) | Tok::Int(_) | Tok::Float(_)) => true,
                        Some(Tok::Op(o)) => matches!(*o, "[" | "{"),
                        None => false,
                    };
                    if takes_arg {
                        let a = self.primary()?;
                        args.push(self.postfix(a)?);
                    }
                }
                e = Expr::Test(Box::new(e), name, args, negated);
            } else if self.eat_op("(") {
                let (args, kwargs) = self.call_args()?;
                e = Expr::Call(Box::new(e), args, kwargs);
            } else {
                return Ok(e);
            }
        }
    }
}

/// The block tag that ended a run of nodes: its name and its remaining tokens.
type EndTag = Option<(String, Vec<Tok>)>;

pub(super) struct TemplateParser {
    pub(super) pieces: Vec<Piece>,
    pub(super) i: usize,
    /// Blocks that are open.
    pub(super) deep: usize,
}

impl TemplateParser {
    /// Parses nodes up to a block tag named in `ends` (returned with its remaining tokens) or
    /// the end of the template.
    pub(super) fn until(&mut self, ends: &[&str]) -> R<(Vec<Node>, EndTag)> {
        if self.deep > MAX_NEST {
            return too_deep();
        }
        self.deep += 1;
        let run = self.run(ends);
        self.deep -= 1;
        run
    }

    fn run(&mut self, ends: &[&str]) -> R<(Vec<Node>, EndTag)> {
        let mut nodes = Vec::new();
        while self.i < self.pieces.len() {
            let piece = std::mem::replace(&mut self.pieces[self.i], Piece::Text(String::new()));
            self.i += 1;
            match piece {
                Piece::Text(t) => nodes.push(Node::Text(t)),
                Piece::Var(toks) => {
                    let mut p = ExprParser::new(&toks);
                    let e = p.expr()?;
                    p.done()?;
                    nodes.push(Node::Output(e));
                }
                Piece::Block(toks) => {
                    let Some(Tok::Name(kw)) = toks.first() else {
                        return syn("a block tag needs a statement name");
                    };
                    if ends.contains(&kw.as_str()) {
                        return Ok((nodes, Some((kw.clone(), toks[1..].to_vec()))));
                    }
                    nodes.push(self.statement(kw, &toks[1..])?);
                }
            }
        }
        if ends.is_empty() {
            Ok((nodes, None))
        } else {
            syn(format!("missing '{}'", ends[ends.len() - 1]))
        }
    }

    fn statement(&mut self, kw: &str, toks: &[Tok]) -> R<Node> {
        let mut p = ExprParser::new(toks);
        match kw {
            "if" => {
                let mut arms = Vec::new();
                let mut cond = p.expr()?;
                p.done()?;
                loop {
                    let (body, end) = self.until(&["elif", "else", "endif"])?;
                    arms.push((cond, body));
                    let (name, rest) = end.expect("an end tag");
                    match name.as_str() {
                        "elif" => {
                            let mut q = ExprParser::new(&rest);
                            cond = q.expr()?;
                            q.done()?;
                        }
                        "else" => {
                            let (orelse, _) = self.until(&["endif"])?;
                            return Ok(Node::If(arms, orelse));
                        }
                        _ => return Ok(Node::If(arms, Vec::new())),
                    }
                }
            }
            "for" => {
                let mut targets = vec![p.name()?];
                while p.eat_op(",") {
                    targets.push(p.name()?);
                }
                if !p.eat_name("in") {
                    return syn("expected 'in' in a for statement");
                }
                let iter = p.or()?;
                let cond = if p.eat_name("if") {
                    Some(p.expr()?)
                } else {
                    None
                };
                p.eat_name("recursive");
                p.done()?;
                let (body, end) = self.until(&["else", "endfor"])?;
                let orelse = if end.is_some_and(|(n, _)| n == "else") {
                    self.until(&["endfor"])?.0
                } else {
                    Vec::new()
                };
                Ok(Node::For {
                    targets,
                    iter,
                    cond,
                    body,
                    orelse,
                })
            }
            "set" => {
                let first = p.name()?;
                if p.eat_op(".") {
                    let attr = p.name()?;
                    p.expect_op("=")?;
                    let value = p.expr()?;
                    p.done()?;
                    return Ok(Node::SetAttr(first, attr, value));
                }
                let mut targets = vec![first];
                while p.eat_op(",") {
                    targets.push(p.name()?);
                }
                if p.eat_op("=") {
                    let mut value = p.expr()?;
                    if p.is_op(",") {
                        let mut items = vec![value];
                        while p.eat_op(",") {
                            items.push(p.expr()?);
                        }
                        value = Expr::List(items);
                    }
                    p.done()?;
                    return Ok(Node::Set(targets, value));
                }
                p.done()?;
                if targets.len() != 1 {
                    return syn("a block set takes one name");
                }
                let (body, _) = self.until(&["endset"])?;
                Ok(Node::SetBlock(targets.remove(0), body))
            }
            "macro" => {
                let name = p.name()?;
                p.expect_op("(")?;
                let mut params = Vec::new();
                while !p.is_op(")") {
                    let param = p.name()?;
                    let default = if p.eat_op("=") { Some(p.expr()?) } else { None };
                    params.push((param, default));
                    if !p.eat_op(",") {
                        break;
                    }
                }
                p.expect_op(")")?;
                p.done()?;
                let (body, _) = self.until(&["endmacro"])?;
                Ok(Node::Macro(Arc::new(MacroDef { name, params, body })))
            }
            "do" => {
                let e = p.expr()?;
                p.done()?;
                Ok(Node::Do(e))
            }
            "generation" => {
                p.done()?;
                let (body, _) = self.until(&["endgeneration"])?;
                Ok(Node::Seq(body))
            }
            "break" => Ok(Node::Break),
            "continue" => Ok(Node::Continue),
            other => syn(format!("unknown statement '{other}'")),
        }
    }
}
