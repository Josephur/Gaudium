//! The parts that the parser in Rattle gives, as the interpreter's own tree.
use super::*;
use gaudium_rattle::server_text::jinja::{read, Part, Token, Wrong};

/// A block that is begun, with what stood before it.
struct Block {
    head: Head,
    before: Vec<Node>,
}

enum Head {
    /// The arms so far, and the condition of the one being read; `None`: behind `else`.
    If(Vec<(Expr, Vec<Node>)>, Option<Expr>),
    /// The body once `else` is there.
    For(Vec<String>, Expr, Option<Expr>, Option<Vec<Node>>),
    Set(String),
    Macro(String, Vec<(String, Option<Expr>)>),
    Generation,
}

#[derive(Default)]
struct Builder {
    values: Vec<Expr>,
    named: Kwargs,
    targets: Vec<String>,
    params: Vec<(String, Option<Expr>)>,
    nodes: Vec<Node>,
    open: Vec<Block>,
}

fn last<T>(list: &mut Vec<T>, n: usize) -> Vec<T> {
    list.split_off(list.len() - n)
}

impl Builder {
    fn value(&mut self) -> Expr {
        self.values.pop().expect("a value stands before what it belongs to")
    }

    fn boxed(&mut self) -> Box<Expr> {
        Box::new(self.value())
    }

    fn target(&mut self) -> String {
        self.targets.pop().expect("a name stands before what is set")
    }

    fn begin(&mut self, head: Head) {
        self.open.push(Block { head, before: std::mem::take(&mut self.nodes) });
    }

    fn innermost(&mut self) -> &mut Head {
        &mut self.open.last_mut().expect("a block is open").head
    }

    /// The next arm of an `if`, or the part of a loop without a round.
    fn branch(&mut self, cond: Option<Expr>) {
        let body = std::mem::take(&mut self.nodes);
        match self.innermost() {
            Head::If(arms, of) => arms.push((std::mem::replace(of, cond).expect("an arm has a condition"), body)),
            Head::For(_, _, _, main) => *main = Some(body),
            _ => unreachable!("only `if` and `for` have other parts"),
        }
    }

    fn end(&mut self) {
        let Block { head, before } = self.open.pop().expect("a block is open");
        let rest = std::mem::replace(&mut self.nodes, before);
        self.nodes.push(match head {
            Head::If(mut arms, Some(cond)) => {
                arms.push((cond, rest));
                Node::If(arms, Vec::new())
            }
            Head::If(arms, None) => Node::If(arms, rest),
            Head::For(targets, iter, cond, body) => {
                let (body, orelse) = match body {
                    Some(body) => (body, rest),
                    None => (rest, Vec::new()),
                };
                Node::For { targets, iter, cond, body, orelse }
            }
            Head::Set(name) => Node::SetBlock(name, rest),
            Head::Macro(name, params) => Node::Macro(Arc::new(MacroDef { name, params, body: rest })),
            Head::Generation => Node::Seq(rest),
        });
    }

    /// Adds a value, a statement or the edge of a block.
    // TODO(rusty-bends-overhaul): what a part is made of is always there, so no `expect` here fails.
    fn part(&mut self, part: Part) {
        let node = match part {
            Part::Text(s) => Node::Text(s.into()),
            Part::Output => Node::Output(self.value()),
            Part::Set(n) => Node::Set(last(&mut self.targets, n), self.value()),
            Part::SetAttr => {
                let attr = self.target();
                Node::SetAttr(self.target(), attr, self.value())
            }
            Part::Do => Node::Do(self.value()),
            Part::Break => Node::Break,
            Part::Continue => Node::Continue,
            Part::Target(s) => return self.targets.push(s.into()),
            Part::Keyword(name) => {
                let v = self.value();
                return self.named.push((name.into(), v));
            }
            Part::Parameter(s, default) => {
                let default = default.then(|| self.value());
                return self.params.push((s.into(), default));
            }
            Part::If => {
                let cond = self.value();
                return self.begin(Head::If(Vec::new(), Some(cond)));
            }
            Part::Elif => {
                let cond = self.value();
                return self.branch(Some(cond));
            }
            Part::Else => return self.branch(None),
            Part::End => return self.end(),
            Part::For(n, cond) => {
                let cond = cond.then(|| self.value());
                let iter = self.value();
                let targets = last(&mut self.targets, n);
                return self.begin(Head::For(targets, iter, cond, None));
            }
            Part::SetBlock => {
                let name = self.target();
                return self.begin(Head::Set(name));
            }
            Part::Macro(name, n) => {
                let params = last(&mut self.params, n);
                return self.begin(Head::Macro(name.into(), params));
            }
            Part::Generation => return self.begin(Head::Generation),
            value => {
                let e = self.expr(value);
                return self.values.push(e);
            }
        };
        self.nodes.push(node);
    }

    fn expr(&mut self, part: Part) -> Expr {
        match part {
            Part::None => Expr::Lit(Lit::None),
            Part::Bool(b) => Expr::Lit(Lit::Bool(b)),
            Part::Int(i) => Expr::Lit(Lit::Int(i)),
            Part::Float(f) => Expr::Lit(Lit::Float(f)),
            Part::Str(s) => Expr::Lit(Lit::Str(s.into())),
            Part::Name(s) => Expr::Name(s.into()),
            Part::List(n) => Expr::List(last(&mut self.values, n)),
            Part::Dict(n) => {
                let mut all = last(&mut self.values, 2 * n).into_iter();
                Expr::Dict(std::iter::from_fn(|| all.next().zip(all.next())).collect())
            }
            Part::Attr(s) => Expr::Attr(self.boxed(), s.into()),
            Part::Index => {
                let i = self.boxed();
                Expr::Index(self.boxed(), i)
            }
            Part::Slice([a, b, c]) => {
                let c = c.then(|| self.boxed());
                let b = b.then(|| self.boxed());
                let a = a.then(|| self.boxed());
                Expr::Slice(self.boxed(), [a, b, c])
            }
            Part::Call(n, m) => {
                let args = last(&mut self.values, n);
                Expr::Call(self.boxed(), args, last(&mut self.named, m))
            }
            Part::Filter(name, n, m) => {
                let args = last(&mut self.values, n);
                Expr::Filter(self.boxed(), name.into(), args, last(&mut self.named, m))
            }
            Part::Test(name, n, m, negated) => {
                let args = last(&mut self.values, n);
                // a test takes no arguments with a name
                last(&mut self.named, m);
                Expr::Test(self.boxed(), name.into(), args, negated)
            }
            Part::Not => Expr::Not(self.boxed()),
            Part::Neg => Expr::Neg(self.boxed()),
            Part::Binary(op) => {
                let b = self.boxed();
                Expr::Binary(op, self.boxed(), b)
            }
            Part::Cond(other) => {
                let other = other.then(|| self.boxed());
                let test = self.boxed();
                Expr::Cond(test, self.boxed(), other)
            }
            Part::Replace => {
                let v = self.value();
                self.value();
                v
            }
            part => unreachable!("{part:?} is no value"),
        }
    }
}

fn found(t: Token) -> String {
    let token = match t {
        Token::End => None,
        Token::Name(s) => Some(Tok::Name(s.into())),
        Token::Str(s) => Some(Tok::Str(s)),
        Token::Int(i) => Some(Tok::Int(i)),
        Token::Float(f) => Some(Tok::Float(f)),
        Token::Op(o) => Some(Tok::Op(o)),
    };
    describe(token.as_ref())
}

fn message(w: Wrong) -> String {
    match w {
        Wrong::Unclosed(close) => format!("unclosed tag (missing '{close}')"),
        Wrong::String => "unterminated string literal".into(),
        Wrong::Number(text) => format!("bad number '{text}'"),
        Wrong::Character(c) => format!("unexpected character '{c}'"),
        Wrong::Comment => "unclosed comment".into(),
        Wrong::Expected(op, t) => format!("expected '{op}', found {}", found(t)),
        Wrong::NoName(t) => format!("expected a name, found {}", found(t)),
        Wrong::Unexpected(t) => format!("unexpected {}", found(t)),
        Wrong::NoValue => "unexpected end of an expression".into(),
        Wrong::Attribute(t) => format!("expected an attribute name, found {}", found(t)),
        Wrong::Colons => "too many ':' in a slice".into(),
        Wrong::Subscript => "empty subscript".into(),
        Wrong::Statement => "a block tag needs a statement name".into(),
        Wrong::Missing(end) => format!("missing '{end}'"),
        Wrong::NoIn => "expected 'in' in a for statement".into(),
        Wrong::OneName => "a block set takes one name".into(),
        Wrong::Unknown(name) => format!("unknown statement '{name}'"),
        Wrong::Depth => format!("nests more than {MAX_NEST} levels deep"),
    }
}

pub fn parse(source: &str) -> Result<Template, Error> {
    let nodes = read(source, |parts| {
        let mut b = Builder::default();
        parts.for_each(|p| b.part(p));
        b.nodes
    });
    nodes.map(|nodes| Template { nodes }).map_err(|w| Error::Syntax(message(w)))
}
