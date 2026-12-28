//! A compact Jinja2 interpreter for model chat templates.
//!
//! It renders a model's own `chat_template` the way the reference tokenizer library does:
//! `trim_blocks` and `lstrip_blocks` on, loop controls, a `tojson` that writes
//! `json.dumps(..., ensure_ascii=False)`, the globals `raise_exception`, `strftime_now`,
//! `namespace`, `range` and `dict`, and Python value semantics (`str()` printing, truthiness,
//! `==`, `in`, code-point string indexing and slicing, Python float text).
//!
//! The parsed [`Template`] is plain data (shared between request threads); values exist only
//! while one render runs.


use std::fmt;
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
use std::sync::Arc;

#[cfg(test)]
use crate::json::JsonValue;

mod eval;
mod filters;
mod lex;
mod ops;
mod parse;
mod value;
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
mod rattle;

pub use ops::day_start;
#[allow(unused_imports)]
pub use parse::MacroDef;
#[allow(unused_imports)]
pub use value::{python_float, Value};

use eval::Interp;
use lex::lex;
use parse::{Node, TemplateParser};
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
use lex::{describe, Tok};
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
use parse::{Expr, Kwargs, Lit};
#[cfg(any(test, all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
use parse::MAX_NEST;
#[cfg(test)]
use ops::{now_utc, strftime_utc};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The template text is not valid (or uses a construct this interpreter does not have).
    Syntax(String),
    /// `raise_exception(...)` in the template: the message is the template author's.
    Raised(String),
    /// A render-time failure (an operation on values that do not support it).
    Runtime(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Syntax(m) => write!(f, "template syntax error: {m}"),
            Error::Raised(m) => write!(f, "{m}"),
            Error::Runtime(m) => write!(f, "template error: {m}"),
        }
    }
}

impl std::error::Error for Error {}

type R<T> = Result<T, Error>;

fn rt<T>(m: impl Into<String>) -> R<T> {
    Err(Error::Runtime(m.into()))
}

fn syn<T>(m: impl Into<String>) -> R<T> {
    Err(Error::Syntax(m.into()))
}

type Pairs = Vec<(String, Value)>;

/// A parsed chat template.
#[derive(Debug, PartialEq)]
pub struct Template {
    nodes: Vec<Node>,
}

impl Template {
    pub fn parse(source: &str) -> Result<Template, Error> {
        #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
        return {
            use gaudium_base::both::{run, Part, Same};
            run(Part::ServerText, source.len(), || Same(Self::parse_in_rust(source)), || Same(rattle::parse(source))).0
        };
        #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
        Self::parse_in_rust(source)
    }

    fn parse_in_rust(source: &str) -> Result<Template, Error> {
        let mut p = TemplateParser {
            pieces: lex(source)?,
            i: 0,
            deep: 0,
        };
        let (nodes, _) = p.until(&[])?;
        Ok(Template { nodes })
    }

    /// Renders with `context` as the template's variables.
    pub fn render(&self, context: Vec<(String, Value)>) -> Result<String, Error> {
        self.render_on(context, None)
    }

    /// [`Self::render`] for a template that is told `now` ([`day_start`]) where it asks for the time;
    /// `None`: the current time in UTC.
    pub fn render_on(&self, context: Vec<(String, Value)>, now: Option<i64>) -> Result<String, Error> {
        let mut it = Interp {
            scopes: vec![context],
            depth: 0,
            now,
        };
        let mut out = String::new();
        it.exec(&self.nodes, &mut out)?;
        Ok(out)
    }
}

/// Renders `source` with the context of each fixture case (`{"name", "context", "text" | "error"}`,
/// written by `tests/data/chat/make_template_fixtures.py`) and returns the cases whose rendering
/// (or `raise_exception` message) differs from the reference's.
#[cfg(test)]
pub(crate) fn fixture_mismatches(source: &str, cases: &JsonValue) -> Vec<String> {
    let template = Template::parse(source).expect("the template parses");
    let mut bad = Vec::new();
    for case in cases.as_array().expect("a list of cases") {
        let name = case.get("name").and_then(JsonValue::as_str).unwrap_or("?");
        let vars = case
            .get("context")
            .and_then(JsonValue::as_object)
            .expect("a context object")
            .iter()
            .map(|(k, v)| (k.clone(), Value::from_json(v)))
            .collect();
        let got = template.render(vars);
        let want_text = case.get("text").and_then(JsonValue::as_str);
        let want_err = case.get("error").and_then(JsonValue::as_str);
        let ok = match (&got, want_text, want_err) {
            (Ok(t), Some(w), _) => t == w,
            (Err(Error::Raised(m)), _, Some(w)) => m == w,
            _ => false,
        };
        if !ok {
            bad.push(format!(
                "{name}: got {got:?}, want {:?}",
                want_text.or(want_err)
            ));
        }
    }
    bad
}

#[cfg(all(test, feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
mod both_tests;

#[cfg(test)]
mod tests;
