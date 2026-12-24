//! Compiling a reply grammar: the JSON Schema subset, and the reply forms built on it.
//!
//! Supported schema keywords: `type` (a name or a list), `properties`, `required`,
//! `additionalProperties` (`false`; `true`, absent or a schema beside `properties`, which then
//! holds the reply to the listed properties; a schema for an object without `properties`),
//! `items`, `prefixItems`, `minItems`, `maxItems`, `minimum`, `maximum`, `exclusiveMinimum`,
//! `exclusiveMaximum`, `multipleOf` (`range`), `minLength`, `maxLength`, `pattern` (`regex`),
//! `format` (date, time, date-time, uuid, ipv4), `enum`, `const` (each value checked against
//! the string and number keywords beside it), `anyOf`, `oneOf` (branches proved to exclude each
//! other), `allOf` and alternatives beside other keywords (merged, `merge`), `$ref` to `#`,
//! `#/$defs/...` or `#/definitions/...` (recursion included), the boolean schema `true`, and
//! annotations (`title`, `description`, `default`, `examples`, ...). Any other keyword is refused
//! with its name and place. The reply follows the schema's property order; optional properties
//! may be left out.
//!
//! A schema is a client's input: everything it makes the compiler build is charged to one
//! budget of [`MAX_GRAMMAR_BYTES`] (the verified `gram_budget_ok`), and a schema past it, or one
//! whose alternatives could not all be followed (`gram_alive_ok`), is refused before any token.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use super::calendar::Calendar;
use super::range::Range;
use super::{merge, regex};
use super::{Grammar, Node, NodeId, ObjDef, Pat, PropDef, TrieNode, FINISH, MAX_ALIVE, NO_LEAF};
use crate::json::{quote_json, JsonValue};
use crate::verified;

/// Schema nesting levels (objects and arrays inside each other) a request may declare.
pub const MAX_SCHEMA_DEPTH: u64 = 32;
/// Schemas the compiler may be inside at once (`anyOf`, `allOf`, `$ref`, containers): bounds
/// its recursion, so a chain of references can not exhaust the thread's stack.
pub const MAX_SCHEMA_LEVELS: u64 = 128;
/// Bytes of grammar a request may compile to: nodes, trie nodes, literal bytes and the key
/// tables of objects.
pub const MAX_GRAMMAR_BYTES: u64 = 32 << 20;
/// Bytes of a schema path, and of a name from the schema, kept for an error message (a client's
/// keys may be megabytes long, and a path grows with each level).
pub const PATH_MAX: usize = 200;
/// Bytes of an error message a schema's refusal carries.
pub const MESSAGE_MAX: usize = 1000;
/// The parameter-block form's tags: a value ends at the first of them.
pub const PARAM_CLOSE: &str = "</parameter>";
pub const FUNCTION_CLOSE: &str = "</function>";
/// The ATEM form's tags (`CallForm::Atem`): a call opens at [`ATEM_INVOKE`], a string value ends
/// at the first [`ATEM_PARAM_CLOSE`], the call at the first [`ATEM_INVOKE_CLOSE`].
pub const ATEM_INVOKE: &str = "<atem:invoke";
pub const ATEM_PARAM_CLOSE: &str = "</atem:parameter>";
pub const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";
/// The channel markers of the ATEM form's model: the reply parser ends a tool message at any of
/// them (`outparse::muse_glimmer`), so no call may hold one.
pub const ATEM_MARKERS: [&str; 4] = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];
/// What every [`ATEM_MARKERS`] entry starts with; a call holds none, as the model's chat template
/// writes it (`< |`) inside the values it renders.
pub const ATEM_CHANNEL: &str = "<|";

/// Keywords that annotate and constrain nothing.
pub(super) const ANNOTATIONS: &[&str] = &[
    "title",
    "description",
    "default",
    "examples",
    "$schema",
    "$id",
    "$comment",
    "$anchor",
    "readOnly",
    "writeOnly",
    "deprecated",
    "$defs",
    "definitions",
];

/// How a model writes a tool call between its tool tags (`outparse::CallStyle`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallForm {
    /// `<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n...</function>\n`.
    Params,
    /// `{"name": NAME, "arguments": {...}}`.
    Json,
    /// `{"name": NAME, "args": {...}}` (the typed message blocks of Inkling 2).
    JsonArgs,
    /// `NAME{key:VALUE,...}` (Gemma 4, whose opening tag ends with `call:`): bare keys in the template's order (sorted without
    /// regard to case), a string between [`CallTags::quotes`] without escapes, every other value
    /// as in JSON.
    Bare,
    /// `<atem:invoke name="NAME">\n<atem:parameter name="P">VALUE</atem:parameter>\n...
    /// </atem:invoke>` (Muse Glimmer): a string's raw text is its value, any other value is
    /// JSON; names are written as attributes (`&`, `"`, `'`, `<`, `>` escaped). The call opens
    /// at every `<atem:invoke` of the reply (the tool tags around it, and the message header
    /// naming the tool, are free text).
    Atem,
}

/// `s` written as an ATEM attribute value (the model's template escapes it so).
pub fn atem_attr(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// A byte a key written bare may hold: none that ends the key or opens a value or a tag, and no
/// whitespace.
pub(super) fn bare_key_byte(b: u8) -> bool {
    b > b' ' && b != 0x7F && !b"{}[],:\"'\\<>|".contains(&b)
}

fn bare_key(k: &str) -> bool {
    !k.is_empty() && k.bytes().all(bare_key_byte)
}

/// Sorts what `key` names as the template's `dictsort` does.
fn dictsort<T>(list: &mut [T], key: impl Fn(&T) -> &str) {
    list.sort_by_key(|x| key(x).to_lowercase());
}

/// The literals of a parameter-block call form (`Params`, `Atem`).
struct ParamForm {
    /// Before a parameter's name, and after it (the value starts there).
    open: &'static str,
    name_end: &'static str,
    /// After a JSON value.
    close: &'static str,
    /// Where a string's raw text ends, what it may not hold besides, and what follows the end.
    term: &'static str,
    forbid: Vec<String>,
    after_term: &'static str,
    /// After the last parameter.
    tail: String,
    /// A call without a schema: free text to `free_term` (holding none of `free_forbid`), then
    /// `free_after`.
    free_term: &'static str,
    free_forbid: Vec<String>,
    free_after: String,
}

impl ParamForm {
    fn of(tags: &CallTags) -> ParamForm {
        match tags.form {
            CallForm::Atem => {
                ParamForm {
                    open: "<atem:parameter name=\"",
                    name_end: "\">",
                    close: "</atem:parameter>\n",
                    term: ATEM_PARAM_CLOSE,
                    forbid: vec![ATEM_INVOKE_CLOSE.to_string(), ATEM_CHANNEL.to_string()],
                    after_term: "\n",
                    tail: ATEM_INVOKE_CLOSE.to_string(),
                    free_term: ATEM_INVOKE_CLOSE,
                    free_forbid: vec![ATEM_CHANNEL.to_string()],
                    free_after: String::new(),
                }
            }
            CallForm::Params | CallForm::Json | CallForm::JsonArgs | CallForm::Bare => ParamForm {
                open: "<parameter=",
                name_end: ">\n",
                close: "\n</parameter>\n",
                term: PARAM_CLOSE,
                forbid: vec![FUNCTION_CLOSE.to_string(), tags.close.clone()],
                after_term: "\n",
                tail: format!("</function>\n{}", tags.close),
                free_term: FUNCTION_CLOSE,
                free_forbid: vec![tags.close.clone()],
                free_after: format!("\n{}", tags.close),
            },
        }
    }

    /// A parameter's name as the form writes it; `None` when the form can not write it.
    fn name(&self, form: CallForm, k: &str) -> Option<String> {
        match form {
            CallForm::Atem => (!k.contains(['\n', '\r']) && !k.contains("<|")).then(|| atem_attr(k)),
            CallForm::Params | CallForm::Json | CallForm::JsonArgs | CallForm::Bare => (!k.contains(['>', '\n'])).then(|| k.to_string()),
        }
    }
}

/// A tool the reply may call.
#[derive(Debug, Clone)]
pub struct ToolDef {
    pub name: String,
    /// `parameters` of a strict tool (the call's arguments follow it); `None`: free arguments.
    pub strict: Option<JsonValue>,
}

/// What the answer is held to.
#[derive(Debug, Clone)]
pub enum Answer {
    /// `json_object`: any JSON object.
    JsonObject,
    /// `json_schema`: a value of this schema.
    Schema(JsonValue),
}

/// The tool tags and call form of the model.
#[derive(Debug, Clone)]
pub struct CallTags {
    pub open: String,
    pub close: String,
    pub form: CallForm,
    /// What opens and closes a string of the `Bare` form (empty in the others).
    pub quotes: (String, String),
    /// The reasoning tags the reply may open with, when the prompt did not open the reasoning
    /// itself (a model that writes its opening tag): `(open, close)`. The reasoning between them
    /// is free text; the reply can not end inside it.
    pub think: Option<(String, String)>,
}

/// A reply's grammar: an answer form, the tools it may call, or both.
pub fn reply(answer: Option<&Answer>, tools: &[ToolDef], tags: &CallTags) -> Result<Grammar, String> {
    let mut b = Builder::new();
    let calls = (!tools.is_empty())
        .then(|| b.call_body(tools, tags))
        .transpose()?;
    let root = match (answer, calls) {
        (Some(a), calls) => {
            // beside tools, the reply parser splits the answer at the tool tag's opening, even
            // inside a JSON string: the answer's strings may not hold it
            b.forbid = if calls.is_some() {
                forbid_list(&[tags.open.as_str()])?
            } else {
                Vec::new()
            };
            let doc = b.answer_doc(a)?;
            b.forbid.clear();
            match calls {
                Some(body) => {
                    // the answer, or one or more calls
                    let open = b.push(Node::Lit(tags.open.as_bytes().to_vec()));
                    let block = b.push(Node::Seq(vec![open, body]));
                    let ws = b.push(Node::Ws);
                    let more = b.push(Node::Seq(vec![ws, block]));
                    let rep = b.push(Node::Rep(more));
                    let ws2 = b.push(Node::Ws);
                    let ws3 = b.push(Node::Ws);
                    let calls = b.push(Node::Seq(vec![ws2, block, rep, ws3]));
                    b.push(Node::Alt(vec![doc, calls]))
                }
                None => doc,
            }
        }
        (None, Some(body)) => b.push(Node::Text {
            open: Pat::new(tags.open.as_bytes()),
            call: body,
        }),
        (None, None) => return Err("internal: a reply grammar with nothing to hold".into()),
    };
    let root = match &tags.think {
        Some((open, close)) if !open.is_empty() && !close.is_empty() => {
            let o = b.lit(open);
            let free = b.push(Node::Raw {
                term: Pat::new(close.as_bytes()),
                forbid: Vec::new(),
            });
            let thought = b.seq(vec![o, free, root]);
            b.push(Node::Alt(vec![thought, root]))
        }
        _ => root,
    };
    b.finish(root)
}

/// The grammar of one JSON document of `schema` (tests and tools).
pub fn schema_doc(schema: &JsonValue) -> Result<Grammar, String> {
    schema_doc_within(schema, MAX_GRAMMAR_BYTES)
}

/// [`schema_doc`] with a compile budget of `cap` bytes.
pub fn schema_doc_within(schema: &JsonValue, cap: u64) -> Result<Grammar, String> {
    let mut b = Builder::new();
    b.cap = cap.min(u64::MAX - 1);
    let root = b.answer_doc(&Answer::Schema(schema.clone()))?;
    b.finish(root)
}

/// The bytes a grammar was charged to the compile budget.
pub fn grammar_bytes(schema: &JsonValue) -> Result<u64, String> {
    let mut b = Builder::new();
    let root = b.answer_doc(&Answer::Schema(schema.clone()))?;
    let used = b.used;
    b.finish(root)?;
    Ok(used)
}

/// Patterns a JSON string may not hold. Each must be non-empty, shorter than 256 bytes, and
/// hold no quote or backslash and some byte that JSON never writes outside a string: then every
/// occurrence in a JSON text lies inside one string's raw bytes, where `Node::Str` looks for it.
fn forbid_list(tags: &[&str]) -> Result<Vec<Pat>, String> {
    let outside = |c: u8| b"{}[],: \t\n\r0123456789-+.eEtrufalsn".contains(&c);
    let mut out: Vec<Pat> = Vec::new();
    for t in tags {
        let b = t.as_bytes();
        let ok = !b.is_empty()
            && b.len() < 256
            && !b.iter().any(|&c| c == b'"' || c == b'\\')
            && b.iter().any(|&c| !outside(c));
        if !ok {
            return Err(format!(
                "this model's tag '{t}' can not be kept out of the JSON strings of its replies"
            ));
        }
        if !out.iter().any(|p| p.bytes == b) {
            out.push(Pat::new(b));
        }
    }
    debug_assert!(out.len() <= 3);
    Ok(out)
}

/// The heap and inline bytes of a node, for the compile budget.
fn node_bytes(n: &Node) -> u64 {
    let heap = match n {
        Node::Lit(b) => b.len(),
        Node::Seq(c) | Node::Alt(c) => 4 * c.len(),
        Node::Raw { term, forbid } => 5 * (term.bytes.len() + forbid.iter().map(|p| p.bytes.len()).sum::<usize>()),
        Node::Str { forbid, .. } | Node::Pattern { forbid, .. } => {
            5 * forbid.iter().map(|p| p.bytes.len()).sum::<usize>()
        }
        Node::Text { open, .. } => 5 * open.bytes.len(),
        _ => 0,
    };
    (std::mem::size_of::<Node>() + heap) as u64
}

struct Builder {
    nodes: Vec<Node>,
    tries: Vec<TrieNode>,
    objs: Vec<ObjDef>,
    dfas: Vec<super::regex::Dfa>,
    /// Bytes charged to the compile budget (below `u64::MAX`), changed only through the verified
    /// `gram_budget_charge`. A refused charge leaves `used` past `cap`, where every further
    /// charge is refused (`gram_budget_refused_latches`): the builder then adds nothing more,
    /// returns node 0, and `finish` refuses the grammar.
    used: u64,
    cap: u64,
    /// Schemas the compiler is inside now.
    levels: u64,
    /// What the strings compiled now may not hold, and the string and any-value nodes compiled
    /// for each such list.
    forbid: Vec<Pat>,
    /// The values compiled now are in the `Bare` form, whose strings stand between these.
    bare: Option<(String, String)>,
    strs: HashMap<Vec<Vec<u8>>, NodeId>,
    anys: HashMap<Vec<Vec<u8>>, NodeId>,
    /// The schema `$ref`s resolve in, and the node of every pointer compiled so far.
    root_schema: Option<Rc<JsonValue>>,
    refs: HashMap<String, NodeId>,
}

pub(super) fn kw_err(path: &str, kw: &str, why: &str) -> String {
    message(&format!("response schema: '{}' at {} {why}", short(kw), short(path))).into_owned()
}

/// `s` cut to `max` bytes (on a character boundary), `...` marking the cut.
fn cut(s: &str, max: usize) -> std::borrow::Cow<'_, str> {
    if s.len() <= max {
        return s.into();
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &s[..end]).into()
}

/// A name or a path from a schema, cut to [`PATH_MAX`] bytes for a message.
pub fn short(s: &str) -> std::borrow::Cow<'_, str> {
    cut(s, PATH_MAX)
}

/// An error message cut to [`MESSAGE_MAX`] bytes (what a refusal's 400 carries).
pub fn message(s: &str) -> std::borrow::Cow<'_, str> {
    cut(s, MESSAGE_MAX)
}

/// `path` with `parts` appended, for error messages: it stops growing at [`PATH_MAX`] bytes, so
/// a deep schema with long keys does not build a long path at every level.
fn sub_path(path: &str, parts: &[&str]) -> String {
    if path.len() >= PATH_MAX {
        return path.to_string();
    }
    let mut p = String::with_capacity(2 * PATH_MAX + 8);
    p.push_str(path);
    for part in parts {
        if p.len() > PATH_MAX {
            break;
        }
        // at most PATH_MAX + 1 bytes of the part: enough for `short` to mark the cut
        let mut end = part.len().min(PATH_MAX + 1);
        while !part.is_char_boundary(end) {
            end -= 1;
        }
        p.push_str(&part[..end]);
    }
    short(&p).into_owned()
}

fn budget_err() -> String {
    format!(
        "response schema: compiles to more than the {} MiB of grammar a request may use",
        MAX_GRAMMAR_BYTES >> 20
    )
}
// (a test's smaller cap reports the same message)

impl Builder {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            tries: Vec::new(),
            objs: Vec::new(),
            dfas: Vec::new(),
            used: 0,
            cap: MAX_GRAMMAR_BYTES,
            levels: 0,
            forbid: Vec::new(),
            bare: None,
            strs: HashMap::new(),
            anys: HashMap::new(),
            root_schema: None,
            refs: HashMap::new(),
        }
    }

    /// Charges `bytes` to the compile budget; `false` (and over from then on) past it.
    fn charge(&mut self, bytes: u64) -> bool {
        let ok = verified::gram_budget_ok(self.used, bytes, self.cap);
        self.used = verified::gram_budget_charge(self.used, bytes, self.cap);
        ok
    }

    /// A charge was refused.
    fn over(&self) -> bool {
        !verified::gram_budget_ok(self.used, 0, self.cap)
    }

    fn push(&mut self, n: Node) -> NodeId {
        if !self.charge(node_bytes(&n)) {
            return 0;
        }
        self.nodes.push(n);
        (self.nodes.len() - 1) as NodeId
    }

    fn finish(mut self, root: NodeId) -> Result<Grammar, String> {
        if self.over() || self.nodes.is_empty() {
            return Err(budget_err());
        }
        self.check_alternatives()?;
        self.nodes.shrink_to_fit();
        self.tries.shrink_to_fit();
        Ok(Grammar {
            nodes: self.nodes,
            tries: self.tries,
            objs: self.objs,
            dfas: self.dfas,
            root,
        })
    }

    fn check_size(&self) -> Result<(), String> {
        if self.over() {
            return Err(budget_err());
        }
        Ok(())
    }

    /// Every set of alternatives one step enters at once (an `anyOf`, with the `anyOf`s and
    /// references its branches lead to without a byte in between) is one the automaton can
    /// follow (`gram_alive_ok` with `MAX_ALIVE`), and no reference leads back to itself without
    /// a byte in between (that loop would be entered without end).
    fn check_alternatives(&self) -> Result<(), String> {
        let n = self.nodes.len();
        // 0: not seen, 1: on the path, 2: done; width saturates past the cap
        let mut state = vec![0u8; n];
        let mut width = vec![0u64; n];
        let cap = MAX_ALIVE + 1;
        for start in 0..n {
            if state[start] != 0 || !matches!(self.nodes[start], Node::Alt(_)) {
                continue;
            }
            let mut path: Vec<(usize, usize)> = vec![(start, 0)];
            state[start] = 1;
            while let Some(&mut (id, ref mut next)) = path.last_mut() {
                let Node::Alt(bs) = &self.nodes[id] else {
                    unreachable!("only alternatives are walked")
                };
                if let Some(&b) = bs.get(*next) {
                    *next += 1;
                    let b = b as usize;
                    if matches!(self.nodes[b], Node::Alt(_)) {
                        match state[b] {
                            0 => {
                                state[b] = 1;
                                path.push((b, 0));
                            }
                            1 => {
                                return Err("response schema: a reference leads back to itself without a JSON value in between".into())
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
                let wd = bs
                    .iter()
                    .map(|&b| match self.nodes[b as usize] {
                        Node::Alt(_) => width[b as usize],
                        _ => 1,
                    })
                    .fold(0u64, |a, x| a.saturating_add(x).min(cap));
                if !verified::gram_alive_ok(wd, MAX_ALIVE) {
                    return Err(format!(
                        "response schema: an anyOf (with the anyOfs and references its branches lead to) offers more than the {MAX_ALIVE} alternatives a reply can follow at once"
                    ));
                }
                width[id] = wd;
                state[id] = 2;
                path.pop();
            }
        }
        Ok(())
    }

    /// A new trie node, charged to the budget (`None` past it).
    fn trie_node(&mut self) -> Option<u32> {
        if !self.charge(std::mem::size_of::<TrieNode>() as u64 + 8) {
            return None;
        }
        self.tries.push(TrieNode {
            children: Vec::new(),
            leaf: NO_LEAF,
        });
        Some((self.tries.len() - 1) as u32)
    }

    /// The trie node under `cur` for byte `c`, made when missing.
    fn trie_child(&mut self, cur: u32, c: u8) -> Option<u32> {
        if let Some(n) = self.tries[cur as usize].child(c) {
            return Some(n);
        }
        let n = self.trie_node()?;
        let kids = &mut self.tries[cur as usize].children;
        let at = kids.partition_point(|e| e.0 < c);
        kids.insert(at, (c, n));
        Some(n)
    }

    /// A trie over `lits`, each ending with its leaf value.
    fn trie(&mut self, lits: &[(Vec<u8>, u32)]) -> u32 {
        let Some(root) = self.trie_node() else {
            return 0;
        };
        for (bytes, leaf) in lits {
            let mut cur = root;
            for &c in bytes {
                let Some(n) = self.trie_child(cur, c) else {
                    return root;
                };
                cur = n;
            }
            // a literal listed twice keeps its first leaf
            if self.tries[cur as usize].leaf == NO_LEAF {
                self.tries[cur as usize].leaf = *leaf;
            }
        }
        root
    }

    /// `bytes` hold none of the strings' forbidden patterns.
    fn clean(&self, bytes: &[u8]) -> bool {
        !self
            .forbid
            .iter()
            .any(|p| bytes.windows(p.bytes.len()).any(|w| w == p.bytes.as_slice()))
    }

    /// What tells the string and any-value nodes compiled now from others: the forbidden
    /// patterns, and the quotes of the `Bare` form.
    fn forbid_key(&self) -> Vec<Vec<u8>> {
        let quotes = self.bare.iter().flat_map(|(a, b)| [a.clone().into_bytes(), b.clone().into_bytes(), Vec::new()]);
        self.forbid.iter().map(|p| p.bytes.clone()).chain(quotes).collect()
    }

    /// `v` as the values compiled now are written; `None` when the form can not write it.
    // TODO(rusty-bends-overhaul): the reply parser reads a written literal back as `v`.
    fn written(&self, v: &JsonValue) -> Option<String> {
        let Some((open, close)) = &self.bare else {
            return Some(v.dump());
        };
        match v {
            JsonValue::Str(s) => (!s.contains(close.as_str())).then(|| format!("{open}{s}{close}")),
            JsonValue::Array(a) => {
                let items: Option<Vec<String>> = a.iter().map(|x| self.written(x)).collect();
                Some(format!("[{}]", items?.join(",")))
            }
            JsonValue::Object(o) => {
                let mut o: Vec<_> = o.iter().collect();
                dictsort(&mut o, |e| &e.0);
                let items: Option<Vec<String>> =
                    o.iter().map(|(k, x)| Some(format!("{}:{}", bare_key(k).then_some(k)?, self.written(x)?))).collect();
                Some(format!("{{{}}}", items?.join(",")))
            }
            _ => Some(v.dump()),
        }
    }

    /// A JSON string (holding none of the forbidden patterns).
    fn str_node(&mut self) -> NodeId {
        let key = self.forbid_key();
        if let Some(&n) = self.strs.get(&key) {
            return n;
        }
        let n = match self.bare.clone() {
            None => self.push(Node::Str {
                min: 0,
                max: u32::MAX,
                forbid: self.forbid.clone(),
            }),
            Some((open, close)) => {
                let open = self.lit(&open);
                let raw = self.push(Node::Raw { term: Pat::new(close.as_bytes()), forbid: self.forbid.clone() });
                self.seq(vec![open, raw])
            }
        };
        self.strs.insert(key, n);
        n
    }

    fn lit(&mut self, s: &str) -> NodeId {
        self.push(Node::Lit(s.as_bytes().to_vec()))
    }

    fn seq(&mut self, parts: Vec<NodeId>) -> NodeId {
        self.push(Node::Seq(parts))
    }

    fn literals(&mut self, values: &[String]) -> NodeId {
        let lits: Vec<(Vec<u8>, u32)> = values
            .iter()
            .map(|v| (v.as_bytes().to_vec(), FINISH))
            .collect();
        let t = self.trie(&lits);
        self.push(Node::Switch(t))
    }

    /// An object with free keys, every value of node `value`.
    fn map(&mut self, value: NodeId) -> NodeId {
        let key = if self.bare.is_some() { self.push(Node::BareKey) } else { self.str_node() };
        self.push(Node::Map { key, value })
    }

    /// Any JSON value (JSON mode).
    fn any(&mut self) -> NodeId {
        let key = self.forbid_key();
        if let Some(&a) = self.anys.get(&key) {
            return a;
        }
        let a = self.push(Node::Alt(Vec::new()));
        self.anys.insert(key, a);
        let map = self.map(a);
        let arr = self.push(Node::Array {
            prefix: Vec::new(),
            items: a,
            min: 0,
            max: u32::MAX,
        });
        let num = self.push(Node::Num { integer: false });
        let words = self.literals(&["true".into(), "false".into(), "null".into()]);
        let s = self.str_node();
        if !self.over() {
            self.nodes[a as usize] = Node::Alt(vec![map, arr, s, num, words]);
        }
        a
    }

    /// Starts compiling the schema `s`, the root its `$ref`s resolve in.
    fn set_root(&mut self, s: &JsonValue) {
        self.root_schema = Some(Rc::new(s.clone()));
        self.refs.clear();
    }

    fn answer_doc(&mut self, a: &Answer) -> Result<NodeId, String> {
        let value = match a {
            Answer::JsonObject => {
                let any = self.any();
                self.map(any)
            }
            Answer::Schema(s) => {
                self.set_root(s);
                self.value(s, "#", 0)?
            }
        };
        let w1 = self.push(Node::Ws);
        let w2 = self.push(Node::Ws);
        Ok(self.seq(vec![w1, value, w2]))
    }

    /// The node of a JSON value of `schema` at `path`, `depth` containers deep.
    fn value(&mut self, schema: &JsonValue, path: &str, depth: u64) -> Result<NodeId, String> {
        self.check_size()?;
        if !verified::gram_push_ok(self.levels, MAX_SCHEMA_LEVELS) {
            return Err(format!(
                "response schema: passes through more than {MAX_SCHEMA_LEVELS} schemas (anyOf, allOf, $ref, objects and arrays) at {path}"
            ));
        }
        self.levels += 1;
        let r = self.value_in(schema, path, depth);
        self.levels -= 1;
        let n = r?;
        self.check_size()?;
        Ok(n)
    }

    fn value_in(&mut self, schema: &JsonValue, path: &str, depth: u64) -> Result<NodeId, String> {
        let obj = match schema {
            JsonValue::Bool(true) => return Ok(self.any()),
            JsonValue::Bool(false) => {
                return Err(format!("response schema: the schema at {path} is false and admits no value"))
            }
            JsonValue::Object(o) => o,
            _ => return Err(format!("response schema: the schema at {path} must be an object")),
        };
        let has = |k: &str| obj.iter().any(|(n, _)| n == k);
        let get = |k: &str| schema.get(k);
        for (k, _) in obj {
            let known = ANNOTATIONS.contains(&k.as_str())
                || matches!(
                    k.as_str(),
                    "type"
                        | "properties"
                        | "required"
                        | "additionalProperties"
                        | "items"
                        | "minItems"
                        | "maxItems"
                        | "prefixItems"
                        | "minimum"
                        | "maximum"
                        | "exclusiveMinimum"
                        | "exclusiveMaximum"
                        | "multipleOf"
                        | "minLength"
                        | "maxLength"
                        | "format"
                        | "pattern"
                        | "enum"
                        | "const"
                        | "anyOf"
                        | "oneOf"
                        | "allOf"
                        | "$ref"
                );
            if !known {
                return Err(kw_err(path, k, "is not supported (supported: type, properties, required, additionalProperties, items, prefixItems, minItems, maxItems, minimum, maximum, exclusiveMinimum, exclusiveMaximum, multipleOf, minLength, maxLength, pattern, format (date, time, date-time, uuid, ipv4), enum, const, anyOf, oneOf, allOf, $ref, $defs)"));
            }
        }
        let others = |allowed: &[&str]| {
            obj.iter()
                .map(|(k, _)| k.as_str())
                .find(|k| !ANNOTATIONS.contains(k) && !allowed.contains(k))
        };
        if let Some(r) = get("$ref") {
            if let Some(k) = others(&["$ref"]) {
                return Err(kw_err(path, k, "can not stand beside '$ref'"));
            }
            let Some(r) = r.as_str() else {
                return Err(kw_err(path, "$ref", "must be a string"));
            };
            return self.reference(r, path, depth);
        }
        let combined = ["anyOf", "oneOf", "allOf"].iter().filter(|k| has(k)).count();
        for kw in ["anyOf", "oneOf"] {
            let Some(list) = get(kw) else { continue };
            if combined != 1 || others(&[kw]).is_some() {
                break;
            }
            // a list of alternatives alone: each compiled once, `$ref`s kept as references
            let Some(list) = list.as_array().filter(|l| !l.is_empty()) else {
                return Err(kw_err(path, kw, "must be a non-empty array"));
            };
            if !verified::gram_alive_ok(list.len() as u64, MAX_ALIVE) {
                return Err(kw_err(
                    path,
                    kw,
                    &format!("lists more than the {MAX_ALIVE} alternatives a reply can follow at once"),
                ));
            }
            if kw == "oneOf" {
                let root = self.root_schema.clone().unwrap_or_else(|| Rc::new(schema.clone()));
                merge::check_one_of(&root, list, path)?;
            }
            let mut alts = Vec::with_capacity(list.len());
            for (i, s) in list.iter().enumerate() {
                alts.push(self.value(s, &sub_path(path, &["/", kw, "/", &i.to_string()]), depth)?);
            }
            return Ok(self.push(Node::Alt(alts)));
        }
        if combined > 0 {
            // `allOf`, or alternatives beside other keywords: merged into plain schemas
            let root = self.root_schema.clone().unwrap_or_else(|| Rc::new(schema.clone()));
            let alts = {
                let mut charge = |n: u64| self.charge(n);
                merge::Expand { root: &root, path, charge: &mut charge, budget_err }.expand(schema)?
            };
            if alts.is_empty() {
                return Err(kw_err(
                    path,
                    if has("allOf") { "allOf" } else if has("oneOf") { "oneOf" } else { "anyOf" },
                    "leaves no value that meets every combined schema",
                ));
            }
            if !verified::gram_alive_ok(alts.len() as u64, MAX_ALIVE) {
                return Err(kw_err(path, "allOf", &format!("expands to more than {MAX_ALIVE} alternatives")));
            }
            let mut nodes = Vec::with_capacity(alts.len());
            for a in &alts {
                nodes.push(self.value(a, path, depth)?);
            }
            return Ok(if nodes.len() == 1 { nodes[0] } else { self.push(Node::Alt(nodes)) });
        }
        let types: Vec<String> = match get("type") {
            None => Vec::new(),
            Some(JsonValue::Str(t)) => vec![t.clone()],
            Some(JsonValue::Array(a)) if !a.is_empty() && a.iter().all(|t| t.as_str().is_some()) => {
                a.iter().filter_map(|t| t.as_str().map(str::to_string)).collect()
            }
            Some(_) => return Err(kw_err(path, "type", "must be a type name or a list of them")),
        };
        for t in &types {
            if !matches!(
                t.as_str(),
                "object" | "array" | "string" | "number" | "integer" | "boolean" | "null"
            ) {
                return Err(kw_err(path, "type", &format!("names the unknown type '{t}'")));
            }
        }
        if has("enum") || has("const") {
            // a literal is checked against its type only: any other constraint beside it is
            // refused rather than left unchecked
            let lit = if has("enum") { "enum" } else { "const" };
            let values: Vec<JsonValue> = if let Some(c) = get("const") {
                if has("enum") {
                    return Err(kw_err(path, "const", "can not stand beside 'enum'"));
                }
                vec![c.clone()]
            } else {
                match get("enum").and_then(JsonValue::as_array) {
                    Some(l) if !l.is_empty() => l.to_vec(),
                    _ => return Err(kw_err(path, "enum", "must be a non-empty array")),
                }
            };
            let typed: Vec<&JsonValue> = values
                .iter()
                .filter(|v| types.is_empty() || types.iter().any(|t| type_of_value(t, v)))
                .collect();
            if typed.is_empty() {
                return Err(kw_err(path, lit, "has no value of the schema's type"));
            }
            // the keywords beside the literals are checked on each of them
            let mut dfas = merge::Dfas::new();
            let mut fit = Vec::with_capacity(typed.len());
            for v in typed {
                if merge::literal_fits(path, lit, v, schema, &mut dfas)? {
                    fit.push(v);
                }
            }
            if fit.is_empty() {
                let beside = others(&["enum", "const", "type"]).unwrap_or("type");
                return Err(kw_err(path, lit, &format!("has no value that meets '{beside}'")));
            }
            let typed = fit;
            let kept: Vec<String> =
                typed.into_iter().filter_map(|v| self.written(v)).filter(|v| self.clean(v.as_bytes())).collect();
            if kept.is_empty() {
                return Err(kw_err(path, lit, "has only values that hold this model's tool tags"));
            }
            for v in &kept {
                if !self.charge(v.len() as u64) {
                    return Err(budget_err());
                }
            }
            return Ok(self.literals(&kept));
        }
        let ranged = ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"]
            .iter()
            .any(|k| has(k));
        let constrained_string = has("minLength") || has("maxLength") || has("format") || has("pattern");
        let types = if types.is_empty() {
            // no type: what the other keywords describe, else any value
            if has("properties") || has("additionalProperties") || has("required") {
                vec!["object".to_string()]
            } else if has("items") || has("prefixItems") || has("minItems") || has("maxItems") {
                vec!["array".to_string()]
            } else if ranged {
                vec!["number".to_string()]
            } else if constrained_string {
                vec!["string".to_string()]
            } else {
                return Ok(self.any());
            }
        } else {
            types
        };
        for (key, target) in [
            ("prefixItems", "array"), ("minLength", "string"), ("maxLength", "string"),
            ("format", "string"), ("pattern", "string"), ("minimum", "number"), ("maximum", "number"),
            ("exclusiveMinimum", "number"), ("exclusiveMaximum", "number"), ("multipleOf", "number"),
        ] {
            if has(key) && !types.iter().any(|t| t == target || (target == "number" && t == "integer")) {
                return Err(kw_err(path, key, "does not apply to the declared type"));
            }
        }
        let mut alts = Vec::new();
        let mut numeric = false;
        for t in &types {
            let n = match t.as_str() {
                "object" => self.object(schema, path, depth)?,
                "array" => self.array(schema, path, depth)?,
                "string" if constrained_string => self.string(schema, path)?,
                "string" => self.str_node(),
                // `number` admits every integer, so the pair is one number
                "number" | "integer" if numeric => continue,
                "number" | "integer" => {
                    numeric = true;
                    let integer = !types.iter().any(|t| t == "number");
                    if ranged {
                        let range = Range::new(schema, integer).map_err(|(k, why)| kw_err(path, k, &why))?;
                        self.push(Node::Bounded(range))
                    } else {
                        self.push(Node::Num { integer })
                    }
                }
                "boolean" => self.literals(&["true".into(), "false".into()]),
                _ => self.lit("null"),
            };
            alts.push(n);
        }
        Ok(if alts.len() == 1 {
            alts[0]
        } else {
            self.push(Node::Alt(alts))
        })
    }

    fn nest(path: &str, depth: u64) -> Result<u64, String> {
        if !verified::gram_push_ok(depth, MAX_SCHEMA_DEPTH) {
            return Err(format!(
                "response schema: nests deeper than {MAX_SCHEMA_DEPTH} objects and arrays at {path}"
            ));
        }
        Ok(depth + 1)
    }

    fn object(&mut self, schema: &JsonValue, path: &str, depth: u64) -> Result<NodeId, String> {
        let depth = Self::nest(path, depth)?;
        let sorted;
        let props: &[(String, JsonValue)] = match schema.get("properties") {
            None => &[],
            Some(JsonValue::Object(p)) if self.bare.is_some() => {
                let mut p = p.clone();
                dictsort(&mut p, |e| &e.0);
                sorted = p;
                &sorted
            }
            Some(JsonValue::Object(p)) => p,
            Some(_) => return Err(kw_err(path, "properties", "must be an object")),
        };
        let required = self.required_set(schema, props, path)?;
        match schema.get("additionalProperties") {
            None | Some(JsonValue::Bool(_)) => {}
            Some(JsonValue::Object(_)) if !props.is_empty() => {
                // beside `properties`: the reply holds the listed properties only, which every
                // schema for the others admits
            }
            Some(extra @ JsonValue::Object(_)) => {
                let value = self.value(extra, &sub_path(path, &["/additionalProperties"]), depth)?;
                return Ok(self.map(value));
            }
            Some(_) => {
                return Err(kw_err(path, "additionalProperties", "must be a boolean or a schema"))
            }
        }
        let closed = schema.get("additionalProperties") == Some(&JsonValue::Bool(false));
        if props.is_empty() && !closed {
            // an object of free properties
            let any = self.any();
            return Ok(self.map(any));
        }
        let mut defs = Vec::with_capacity(props.len());
        for (k, s) in props {
            let value = self.value(s, &sub_path(path, &["/properties/", k]), depth)?;
            defs.push(PropDef {
                value,
                required: required.contains(k.as_str()),
            });
        }
        let n = defs.len();
        // per position: no required property from it on, and the last property that may come
        // next (the next required one, else the last)
        let mut close_ok = vec![true; n + 1];
        let mut last = vec![0u32; n];
        let mut next_req = None;
        for p in (0..n).rev() {
            if defs[p].required {
                next_req = Some(p as u32);
            }
            close_ok[p] = close_ok[p + 1] && !defs[p].required;
            last[p] = next_req.unwrap_or(n as u32 - 1);
        }
        let table = 4 * n as u64 + 4 * n as u64 + (n as u64 + 1) + (std::mem::size_of::<PropDef>() * n) as u64;
        if !self.charge(table) {
            return Err(budget_err());
        }
        // one trie of every key as it is written, its leaves the property indices; each node lists the
        // indices below it, in increasing order (each key adds its index once per byte)
        let Some(root) = self.trie_node() else {
            return Err(budget_err());
        };
        let mut lists: Vec<Vec<u32>> = vec![Vec::new()];
        for (i, (k, _)) in props.iter().enumerate() {
            let q = match &self.bare {
                None => quote_json(k),
                Some(_) if bare_key(k) => format!("{k}:"),
                Some(_) => {
                    return Err(kw_err(path, "properties", &format!("names '{}', which this model's call form can not write", short(k))))
                }
            };
            if !self.clean(q.as_bytes()) {
                return Err(kw_err(path, "properties", &format!("names '{k}', which holds this model's tool tags")));
            }
            if !self.charge(4 * (q.len() as u64 + 1)) {
                return Err(budget_err());
            }
            let mut cur = root;
            lists[0].push(i as u32);
            for &c in q.as_bytes() {
                let Some(next) = self.trie_child(cur, c) else {
                    return Err(budget_err());
                };
                cur = next;
                let at = (cur - root) as usize;
                if at >= lists.len() {
                    lists.resize(at + 1, Vec::new());
                }
                lists[at].push(i as u32);
            }
            if self.tries[cur as usize].leaf == NO_LEAF {
                self.tries[cur as usize].leaf = i as u32;
            }
        }
        let count = self.tries.len() - root as usize;
        lists.resize(count, Vec::new());
        let mut spans = Vec::with_capacity(count);
        let mut idx = Vec::new();
        for l in lists {
            let a = idx.len() as u32;
            idx.extend(l);
            spans.push((a, idx.len() as u32));
        }
        self.objs.push(ObjDef {
            props: defs,
            keys: root,
            spans,
            idx,
            last,
            close_ok,
        });
        Ok(self.push(Node::Object((self.objs.len() - 1) as u32)))
    }

    fn lengths(schema: &JsonValue, path: &str, lower: &str, upper: &str) -> Result<(u32, u32), String> {
        let count = |k: &str, fallback| match schema.get(k) {
            None => Ok(fallback),
            Some(JsonValue::Int(n)) if (0..u32::MAX as i64).contains(n) => Ok(*n as u32),
            Some(_) => Err(kw_err(path, k, "must be a non-negative integer below 4294967295")),
        };
        let min = count(lower, 0)?;
        // no reply reaches an upper bound this large: it is no bound
        let max = match schema.get(upper) {
            Some(JsonValue::Int(n)) if *n >= u32::MAX as i64 => u32::MAX,
            _ => count(upper, u32::MAX)?,
        };
        if min > max {
            return Err(kw_err(path, lower, &format!("is larger than '{upper}'")));
        }
        Ok((min, max))
    }

    fn string(&mut self, schema: &JsonValue, path: &str) -> Result<NodeId, String> {
        if self.bare.is_some() {
            let kw = ["minLength", "maxLength", "format", "pattern"].into_iter().find(|k| schema.get(k).is_some());
            return Err(kw_err(path, kw.unwrap_or("type"), "is not supported on a raw string tool parameter"));
        }
        let (min, max) = Self::lengths(schema, path, "minLength", "maxLength")?;
        // every pattern the string must match: `format`'s shape first, then `pattern` (a list
        // when `allOf` merged several)
        let mut patterns: Vec<(&str, &str)> = Vec::new();
        if let Some(format) = schema.get("format") {
            let kind = match format.as_str() {
                Some("date-time") => Some(Calendar::DateTime),
                Some("date") => Some(Calendar::Date),
                Some("time") => Some(Calendar::Time),
                _ => None,
            };
            match (kind, format.as_str().and_then(regex::format_pattern)) {
                // alone: the calendar's own automaton
                (Some(kind), _) if min == 0 && max == u32::MAX && schema.get("pattern").is_none() => {
                    return Ok(self.push(Node::Calendar(kind)));
                }
                // beside length bounds or `pattern`: the same shape as a pattern in their automaton
                (Some(kind), _) => patterns.push(("format", kind.pattern())),
                (None, Some(p)) => patterns.push(("format", p)),
                (None, None) => return Err(kw_err(path, "format", "must be date, time, date-time, uuid or ipv4")),
            }
        }
        match schema.get("pattern") {
            None => {}
            Some(JsonValue::Str(p)) => patterns.push(("pattern", p)),
            Some(JsonValue::Array(list)) if !list.is_empty() && list.iter().all(|p| p.as_str().is_some()) => {
                patterns.extend(list.iter().filter_map(|p| p.as_str().map(|p| ("pattern", p))));
            }
            Some(_) => return Err(kw_err(path, "pattern", "must be a string")),
        }
        if patterns.is_empty() {
            return Ok(self.push(Node::Str { forbid: self.forbid.clone(), min, max }));
        }
        let texts: Vec<&str> = patterns.iter().map(|(_, p)| *p).collect();
        let avoid: Vec<&[u8]> = self.forbid.iter().map(|p| p.bytes.as_slice()).collect();
        // TODO(rusty-bends-overhaul): charge the pattern DFA's table before keeping it.
        let dfa = regex::compile(&texts, min, max, &avoid).map_err(|(i, why)| {
            // (an error of the combination names the first keyword: the format when there is one)
            let kw = patterns.get(i).or(patterns.first()).map_or("pattern", |(k, _)| *k);
            kw_err(path, kw, &why)
        })?;
        if !self.charge(dfa.bytes()) {
            return Err(budget_err());
        }
        self.dfas.push(dfa);
        let dfa = (self.dfas.len() - 1) as u32;
        Ok(self.push(Node::Pattern { dfa, forbid: self.forbid.clone() }))
    }

    fn array(&mut self, schema: &JsonValue, path: &str, depth: u64) -> Result<NodeId, String> {
        let depth = Self::nest(path, depth)?;
        let (min, mut max) = Self::lengths(schema, path, "minItems", "maxItems")?;
        let list = match schema.get("prefixItems") {
            None => &[][..],
            Some(JsonValue::Array(a)) if !a.is_empty() => a.as_slice(),
            Some(_) => return Err(kw_err(path, "prefixItems", "must be a non-empty array of schemas")),
        };
        // TODO(rusty-bends-overhaul): charge every positional node ID before allocating the table.
        if !self.charge((list.len() * std::mem::size_of::<NodeId>()) as u64) {
            return Err(budget_err());
        }
        let mut prefix = Vec::with_capacity(list.len());
        for (i, item) in list.iter().enumerate() {
            prefix.push(self.value(item, &sub_path(path, &["/prefixItems/", &i.to_string()]), depth)?);
        }
        let items = match schema.get("items") {
            None => self.any(),
            Some(JsonValue::Bool(false)) => {
                max = max.min(prefix.len() as u32);
                if min > max {
                    return Err(kw_err(path, "minItems", "requires items beyond the closed prefix"));
                }
                self.any()
            }
            Some(s) => self.value(s, &sub_path(path, &["/items"]), depth)?,
        };
        Ok(self.push(Node::Array { prefix, items, min, max }))
    }

    fn reference(&mut self, r: &str, path: &str, depth: u64) -> Result<NodeId, String> {
        if let Some(&n) = self.refs.get(r) {
            return Ok(n);
        }
        let Some(root) = self.root_schema.clone() else {
            return Err(kw_err(path, "$ref", "has no schema to resolve in"));
        };
        let mut target: &JsonValue = &root;
        if r != "#" {
            let Some(rest) = r.strip_prefix("#/") else {
                return Err(kw_err(path, "$ref", &format!("'{r}' is not a local reference ('#/$defs/...')")));
            };
            for part in rest.split('/') {
                let key = part.replace("~1", "/").replace("~0", "~");
                target = match target.get(&key) {
                    Some(c) => c,
                    None => return Err(kw_err(path, "$ref", &format!("'{r}' points at nothing"))),
                };
            }
        }
        // a placeholder first, so a recursive reference finds itself
        let slot = self.push(Node::Alt(Vec::new()));
        self.refs.insert(r.to_string(), slot);
        let n = self.value(target, &short(r), depth)?;
        self.nodes[slot as usize] = Node::Alt(vec![n]);
        Ok(slot)
    }

    /// The names an object schema at `path` lists in `required`, each checked to be one of
    /// `props`. Both lists come from the client, so the work (one hash set of each) is charged
    /// to the compile budget before it is done, and is linear in their sizes.
    fn required_set<'s>(
        &mut self,
        schema: &'s JsonValue,
        props: &'s [(String, JsonValue)],
        path: &str,
    ) -> Result<HashSet<&'s str>, String> {
        let required: &[JsonValue] = match schema.get("required") {
            None => &[],
            Some(JsonValue::Array(r)) if r.iter().all(|x| x.as_str().is_some()) => r,
            Some(_) => return Err(kw_err(path, "required", "must be an array of property names")),
        };
        let entry = (std::mem::size_of::<&str>() + 8) as u64;
        let names = props
            .iter()
            .map(|(k, _)| k.as_str())
            .chain(required.iter().filter_map(JsonValue::as_str));
        let cost = names.fold(0u64, |a, k| a.saturating_add(entry + k.len() as u64));
        if !self.charge(cost) {
            return Err(budget_err());
        }
        let known: HashSet<&str> = props.iter().map(|(k, _)| k.as_str()).collect();
        let mut set = HashSet::with_capacity(required.len().min(known.len()));
        for r in required.iter().filter_map(JsonValue::as_str) {
            if !known.contains(r) {
                return Err(kw_err(
                    path,
                    "required",
                    &format!("names '{}', which is not in 'properties'", short(r)),
                ));
            }
            set.insert(r);
        }
        Ok(set)
    }

    /// A strict tool's parameter list: `(name, schema, required)` in the schema's order. The
    /// root is checked here as `value_in` checks a schema: a keyword it does not apply is
    /// refused, never ignored.
    fn tool_props(&mut self, schema: &JsonValue, path: &str) -> Result<Vec<(String, JsonValue, bool)>, String> {
        let Some(obj) = schema.as_object() else {
            return Err(format!("{path}: must be a JSON schema object"));
        };
        match schema.get("type") {
            None => {}
            Some(JsonValue::Str(t)) if t == "object" => {}
            Some(_) => return Err(format!("{path}: a strict tool's parameters must be an object schema")),
        }
        if schema.get("additionalProperties").is_some_and(|a| a.as_object().is_some()) {
            return Err(kw_err(path, "additionalProperties", "with a schema is not supported for a strict tool"));
        }
        for k in ["anyOf", "allOf", "$ref", "enum", "const"] {
            if schema.get(k).is_some() {
                return Err(kw_err(path, k, "is not supported at the top of a strict tool's parameters"));
            }
        }
        for (k, v) in obj {
            let applied = ANNOTATIONS.contains(&k.as_str())
                || matches!(k.as_str(), "type" | "properties" | "required")
                || (k == "additionalProperties" && matches!(v, JsonValue::Bool(_)));
            if !applied {
                return Err(kw_err(
                    path,
                    k,
                    "is not supported at the top of a strict tool's parameters (supported: type, properties, required, additionalProperties)",
                ));
            }
        }
        let props = match schema.get("properties") {
            None => &[][..],
            Some(JsonValue::Object(p)) => p.as_slice(),
            Some(_) => return Err(kw_err(path, "properties", "must be an object")),
        };
        let required = self.required_set(schema, props, path)?;
        Ok(props
            .iter()
            .map(|(k, s)| (k.clone(), s.clone(), required.contains(k.as_str())))
            .collect())
    }

    /// What follows the tool tag's opening: one call to one of `tools` in the model's form,
    /// through the tag's closing.
    fn call_body(&mut self, tools: &[ToolDef], tags: &CallTags) -> Result<NodeId, String> {
        let mut lits = Vec::with_capacity(tools.len());
        for t in tools {
            // what the reply parser ends a call's name, and the strings of its arguments, at
            self.forbid = match tags.form {
                CallForm::Params => forbid_list(&[PARAM_CLOSE, FUNCTION_CLOSE, tags.close.as_str()])?,
                CallForm::Json | CallForm::JsonArgs | CallForm::Bare => forbid_list(&[tags.close.as_str()])?,
                CallForm::Atem => forbid_list(&[ATEM_PARAM_CLOSE, ATEM_INVOKE_CLOSE, ATEM_CHANNEL])?,
            };
            let name = match tags.form {
                CallForm::Params => format!("{}>\n", t.name),
                CallForm::Json | CallForm::JsonArgs => quote_json(&t.name),
                CallForm::Bare => t.name.clone(),
                CallForm::Atem => format!("{}\">\n", atem_attr(&t.name)),
            };
            let bad_name = match tags.form {
                CallForm::Params => t.name.contains(['>', '\n']),
                CallForm::Json | CallForm::JsonArgs => false,
                // (the reply parser reads a name of these bytes)
                CallForm::Bare => t.name.is_empty() || !t.name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
                // the template writes a line break in a name as a space, and breaks `<|`
                CallForm::Atem => t.name.contains(['\n', '\r']) || t.name.contains("<|"),
            };
            if bad_name || !self.clean(name.as_bytes()) || !self.charge(name.len() as u64) {
                self.forbid.clear();
                return Err(format!(
                    "tool '{}': its name can not be written in this model's call form",
                    short(&t.name)
                ));
            }
            let cont = match tags.form {
                CallForm::Params | CallForm::Atem => self.params_call(t, tags),
                CallForm::Json => self.json_call(t, tags, "\"arguments\""),
                CallForm::JsonArgs => self.json_call(t, tags, "\"args\""),
                CallForm::Bare => self.bare_call(t, tags),
            };
            self.bare = None;
            self.forbid.clear();
            lits.push((name.into_bytes(), cont?));
        }
        let sw = self.trie(&lits);
        let names = self.push(Node::Switch(sw));
        Ok(match tags.form {
            CallForm::Params => {
                let head = self.lit("\n<function=");
                self.seq(vec![head, names])
            }
            CallForm::Atem => {
                let head = self.lit(" name=\"");
                self.seq(vec![head, names])
            }
            // the model's opening tag ends with `call:`
            CallForm::Bare => names,
            CallForm::Json | CallForm::JsonArgs => {
                let w0 = self.push(Node::Ws);
                let open = self.lit("{");
                let w1 = self.push(Node::Ws);
                let key = self.lit("\"name\"");
                let w2 = self.push(Node::Ws);
                let colon = self.lit(":");
                let w3 = self.push(Node::Ws);
                self.seq(vec![w0, open, w1, key, w2, colon, w3, names])
            }
        })
    }

    /// After the call's name (`NAME>\n`, or `NAME">\n` in the ATEM form): the parameters and
    /// the call's end (`</function>` and the closing tag, or `</atem:invoke>`).
    fn params_call(&mut self, t: &ToolDef, tags: &CallTags) -> Result<NodeId, String> {
        let pf = ParamForm::of(tags);
        let tail = self.lit(&pf.tail);
        let Some(schema) = &t.strict else {
            let raw = self.push(Node::Raw {
                term: Pat::new(pf.free_term.as_bytes()),
                forbid: pf.free_forbid.iter().map(|f| Pat::new(f.as_bytes())).collect(),
            });
            let close = self.lit(&pf.free_after);
            return Ok(self.seq(vec![raw, close]));
        };
        let path = format!("tool '{}' parameters", short(&t.name));
        let props = self.tool_props(schema, &path)?;
        // the optional parameters before the next required one (or the end) are all open at
        // once after a parameter, each one stack of the automaton, with the end beside them
        let mut run = 0u64;
        for (_, _, required) in &props {
            run = if *required { 0 } else { run + 1 };
            if !verified::gram_alive_ok(run + 1, MAX_ALIVE) {
                return Err(format!(
                    "{path}: more than {} optional parameters in a row can not be held in this model's call form (make some required, or group them in an object parameter)",
                    MAX_ALIVE - 1
                ));
            }
        }
        self.set_root(schema);
        let mut parts = Vec::with_capacity(props.len() + 1);
        for (k, s, required) in props {
            let written = pf.name(tags.form, &k).filter(|n| self.clean(n.as_bytes()));
            let Some(written) = written else {
                return Err(format!(
                    "{path}: the property name '{}' can not be written in this model's call form",
                    short(&k)
                ));
            };
            let open = self.lit(&format!("{}{written}{}", pf.open, pf.name_end));
            let value = if param_is_string(&s) {
                self.raw_param(&s, &pf, &sub_path(&path, &["/properties/", &k]))?
            } else {
                let v = self.value(&s, &sub_path(&path, &["/properties/", &k]), 1)?;
                let close = self.lit(pf.close);
                self.seq(vec![v, close])
            };
            let one = self.seq(vec![open, value]);
            parts.push(if required {
                one
            } else {
                let none = self.seq(Vec::new());
                self.push(Node::Alt(vec![one, none]))
            });
        }
        parts.push(tail);
        Ok(self.seq(parts))
    }

    /// A string parameter's raw text and its closing (`outparse` reads it to the form's `term`,
    /// or to the end of the call, whichever comes first).
    fn raw_param(&mut self, s: &JsonValue, pf: &ParamForm, path: &str) -> Result<NodeId, String> {
        let close = pf.close;
        // the schema's keywords are checked first, as anywhere else: a keyword the literals
        // below would leave unenforced (`minLength` beside a `const`, `const` beside `enum`) is
        // refused, not ignored
        self.value(s, path, 1)?;
        let values = s
            .get("const")
            .map(|c| vec![c.clone()])
            .or_else(|| s.get("enum").and_then(JsonValue::as_array).map(<[JsonValue]>::to_vec));
        if let Some(values) = values {
            let lit = if s.get("const").is_some() { "const" } else { "enum" };
            let mut dfas = merge::Dfas::new();
            let mut fit = Vec::with_capacity(values.len());
            for v in &values {
                if merge::literal_fits(path, lit, v, s, &mut dfas)? {
                    fit.push(v);
                }
            }
            let texts: Vec<String> = fit
                .into_iter()
                .filter_map(|v| v.as_str())
                .filter(|v| !v.contains("</") && self.clean(v.as_bytes()))
                .map(|v| format!("{v}{close}"))
                .collect();
            if !self.charge(texts.iter().map(|t| t.len() as u64).sum()) {
                return Err(budget_err());
            }
            if texts.is_empty() {
                return Err(format!("{path}: the enum has no string value this call form can write"));
            }
            return Ok(self.literals(&texts));
        }
        // This wire form writes a bare value. The JSON string mask cannot
        // guard it, so never promise a constraint on an unchecked raw string.
        let constraint = s
            .as_object()
            .and_then(|o| o.iter().find(|(k, _)| !ANNOTATIONS.contains(&k.as_str()) && k != "type"));
        if let Some((k, _)) = constraint {
            return Err(kw_err(path, k, "is not supported on a raw string tool parameter"));
        }
        let raw = self.push(Node::Raw {
            term: Pat::new(pf.term.as_bytes()),
            forbid: pf.forbid.iter().map(|f| Pat::new(f.as_bytes())).collect(),
        });
        let nl = self.lit(pf.after_term);
        Ok(self.seq(vec![raw, nl]))
    }

    /// After `NAME`: the arguments between braces and the closing tag. A call without a
    /// schema is free text to the tag.
    fn bare_call(&mut self, t: &ToolDef, tags: &CallTags) -> Result<NodeId, String> {
        let Some(schema) = &t.strict else {
            let open = self.lit("{");
            let raw = self.push(Node::Raw { term: Pat::new(tags.close.as_bytes()), forbid: Vec::new() });
            return Ok(self.seq(vec![open, raw]));
        };
        let path = format!("tool '{}' parameters", short(&t.name));
        self.tool_props(schema, &path)?;
        self.set_root(schema);
        self.bare = Some(tags.quotes.clone());
        let args = self.value(schema, &path, 0)?;
        let close = self.lit(&tags.close);
        Ok(self.seq(vec![args, close]))
    }

    /// After `"NAME"`: `, KEY: ARGS }` (`key`: `"arguments"` or `"args"`), whitespace and the
    /// closing tag.
    fn json_call(&mut self, t: &ToolDef, tags: &CallTags, key: &str) -> Result<NodeId, String> {
        let args = match &t.strict {
            Some(schema) => {
                let path = format!("tool '{}' parameters", short(&t.name));
                self.tool_props(schema, &path)?;
                self.set_root(schema);
                self.value(schema, &path, 0)?
            }
            None => {
                let any = self.any();
                self.map(any)
            }
        };
        let mut parts = Vec::new();
        for piece in [None, Some(","), None, Some(key), None, Some(":"), None] {
            parts.push(match piece {
                None => self.push(Node::Ws),
                Some(s) => self.lit(s),
            });
        }
        parts.push(args);
        let w = self.push(Node::Ws);
        let close_brace = self.lit("}");
        let w2 = self.push(Node::Ws);
        let close = self.lit(&tags.close);
        parts.extend([w, close_brace, w2, close]);
        Ok(self.seq(parts))
    }
}

/// The parameter is a string to `outparse` (its raw text is the value): `type` "string", or a
/// list whose first type other than "null" is "string".
pub fn param_is_string(s: &JsonValue) -> bool {
    match s.get("type") {
        Some(JsonValue::Str(t)) => t == "string",
        Some(JsonValue::Array(a)) => a.iter().filter_map(JsonValue::as_str).find(|t| *t != "null") == Some("string"),
        _ => false,
    }
}

/// `v` is a JSON value of type `t`.
pub(super) fn type_of_value(t: &str, v: &JsonValue) -> bool {
    match (t, v) {
        ("null", JsonValue::Null) => true,
        ("boolean", JsonValue::Bool(_)) => true,
        ("integer", JsonValue::Int(_)) => true,
        ("integer", JsonValue::Float(f)) => f.fract() == 0.0,
        ("number", JsonValue::Int(_) | JsonValue::Float(_)) => true,
        ("string", JsonValue::Str(_)) => true,
        ("array", JsonValue::Array(_)) => true,
        ("object", JsonValue::Object(_)) => true,
        _ => false,
    }
}
