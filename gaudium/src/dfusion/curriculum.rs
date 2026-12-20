//! Owner-supplied labelled workloads and disjoint built-in generation exercises.
//! Only explicit held-out labels participate in promotion and stopping decisions.
use super::config::{goal_label, Options, Source, MAX_GOALS};
use crate::{synapse::recipe_cache::Sha256, tokenizer::Tokenizer};
use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    io::Read,
    path::Path,
};

pub(crate) const LANGS: [&str; 11] = [
    "rust",
    "python",
    "cpp",
    "go",
    "sql",
    "javascript",
    "typescript",
    "c",
    "java",
    "bash",
    "tpc-c",
];
pub(crate) const UNCLASSIFIED: u8 = u8::MAX;
pub(crate) const CASES: usize = 3;
const LIMIT: usize = 128 * 1024;
const SEGMENT_SUFFIX: usize = 40;

#[derive(Debug, Clone)]
pub(crate) struct Prompt {
    pub group: u8,
    pub text: String,
}
#[derive(Debug)]
pub(crate) struct Curriculum {
    pub groups: Vec<(String, f64)>,
    pub exams: Vec<Prompt>,
    pub lessons: Vec<Prompt>,
    pub signature: [u8; 32],
    custom_lessons: bool,
}

// Both intent and optional language discovery use only this bounded
// suffix. The caller must have permission to learn from prompts.
pub(crate) fn prompt_tail(tok: &Tokenizer, ids: &[i32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(1024);
    for &id in ids.iter().rev().take(192).rev() {
        let b = tok.token_bytes(id);
        bytes.extend_from_slice(&b[..b.len().min(2048 - bytes.len())]);
        if bytes.len() == 2048 {
            break;
        }
    }
    bytes
}

/// Check automatic attribution against each explicitly labelled K=0 answer.
/// These counts are diagnostic and never select a model or a training target.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LabelCheck {
    pub source: Option<Source>,
    pub matched: u32,
    pub other: u32,
    pub unassigned: u32,
}
impl LabelCheck {
    pub fn record(&mut self, source: Source, labels: u32, expected: u8) {
        self.source = Some(source);
        if labels & (1 << expected) != 0 {
            self.matched += 1;
        } else if labels == 0 {
            self.unassigned += 1;
        } else {
            self.other += 1;
        }
    }
}

fn cases(path: &Path, groups: &[(String, f64)]) -> Result<Vec<Prompt>, String> {
    let mut text = String::new();
    File::open(path)
        .map_err(|e| format!("DFusion prompts: {e}"))?
        .take(LIMIT as u64 + 1)
        .read_to_string(&mut text)
        .map_err(|e| e.to_string())?;
    if text.len() > LIMIT {
        return Err("DFusion prompt list exceeds 128KiB".into());
    }
    let mut cases = vec![];
    for (i, line) in text.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, p) = line
            .split_once('\t')
            .ok_or_else(|| format!("expected category TAB prompt on DFusion line {}", i + 1))?;
        if !goal_label(key) || p.trim().is_empty() || p.len() > 1024 || cases.len() >= 512 {
            return Err(format!(
                "invalid DFusion prompt on line {} (max 512 rows of 1024 bytes)",
                i + 1
            ));
        }
        let g = groups
            .iter()
            .position(|(k, _)| k == key || k == "all")
            .ok_or_else(|| format!("define a threshold for DFusion label '{key}'"))?;
        cases.push(Prompt {
            group: g as u8,
            text: p.trim().to_owned(),
        });
    }
    if cases.is_empty() {
        return Err("empty DFusion prompt list".into());
    }
    Ok(cases)
}

fn builtin(label: &str, idx: usize, eval: bool) -> Option<String> {
    let i = idx % CASES;
    let (category, suffix) = label.split_once('.').unwrap_or((label, ""));
    let subject = if eval {
        [
            "a railway timetable",
            "a community garden",
            "a coastal weather station",
        ][i]
    } else {
        const PRACTICE: [&str; 18] = [
            "a museum archive",
            "a bakery inventory",
            "a hiking route",
            "a radio telescope",
            "a school library",
            "a ferry terminal",
            "a solar farm",
            "a film festival",
            "a cycling club",
            "a neighborhood clinic",
            "a printing workshop",
            "a research vessel",
            "a climbing gym",
            "a city council",
            "a freight depot",
            "a ceramics studio",
            "an outdoor market",
            "a wildlife refuge",
        ];
        PRACTICE[idx % PRACTICE.len()]
    };
    let task = match category {
        "all" => return builtin(["code", "prose", "json"][i], idx, eval),
        "coding" => {
            "Implement an index, explain the complexity and write a boundary test for".into()
        }
        "code" => {
            let lang = if suffix.is_empty() {
                ["Rust", "Python", "C++"][i]
            } else {
                suffix
            };
            let task = if eval {
                [
                    "sort records with duplicate keys",
                    "validate timestamps",
                    "filter missing fields",
                ][i]
            } else {
                [
                    "merge two ordered lists",
                    "parse a delimited file",
                    "group events by month",
                    "find the longest wait",
                    "deduplicate by timestamp",
                    "compute a rolling average",
                    "find overlapping date ranges",
                    "normalize names",
                    "paginate results",
                ][idx % 9]
            };
            format!("Write only {lang} code with short comments to {task} for")
        }
        "creative" => "Write a short fable with an unexpected ending set near".into(),
        "prose" => format!(
            "Write a vivid paragraph in {} about",
            if suffix.is_empty() { "English" } else { suffix }
        ),
        "json" => "Return a JSON array of five realistic records with id, name and date for".into(),
        "markup" => "Return an accessible HTML table with a caption and five rows for".into(),
        "analysis" => {
            "Compare two possible designs and recommend a practical compromise for".into()
        }
        "reasoning" => "Explain a step-by-step plan with tradeoffs for".into(),
        "math_expression" => {
            "Write LaTeX equations for computing variance and standard error for data from".into()
        }
        "math" => "Derive a weighted mean and variance using numerical examples from".into(),
        "agentic" => {
            "Plan two search queries, make a mock tool call, then summarize a result for".into()
        }
        "tool" => {
            "Write three tool calls as JSON objects with function names and arguments for querying"
                .into()
        }
        "conversation" => "Write a conversation between two friends about".into(),
        "technical" => "Draft a technical specification for a database serving".into(),
        "transformation" => {
            "Summarize in three bullet points the following situation. A team is digitizing".into()
        }
        _ => return None,
    };
    Some(format!("{task} {subject}."))
}
// Allow a few modifiers between a request verb and its object. Require
// a writing request so a passing mention of a language cannot label a task.
fn requested_format(text: &str) -> Option<&'static str> {
    let mut remaining = 0;
    let mut previous = "";
    for word in text
        .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '\'')
        .filter(|w| !w.is_empty())
    {
        if matches!(word, "write" | "generate" | "create" | "compose" | "draft") {
            remaining = if matches!(previous, "not" | "never" | "don't") {
                0
            } else {
                6
            };
        } else if remaining != 0 {
            remaining -= 1;
            match word {
                "code" | "function" | "functions" | "script" | "program" | "class" => {
                    return Some("code")
                }
                "story" | "essay" | "paragraph" | "paragraphs" | "poem" | "prose" | "fable" => {
                    return Some("prose")
                }
                "json" => return Some("json"),
                "no" | "not" | "without" | "about" | "why" => remaining = 0,
                _ => (),
            }
        }
        previous = word;
    }
    None
}

impl Curriculum {
    pub fn new(o: &Options) -> Result<Self, String> {
        let groups = o
            .goals
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect::<Vec<_>>();
        let build = |p: Option<&Path>, eval: bool| -> Result<Vec<Prompt>, String> {
            if let Some(path) = p {
                return cases(path, &groups);
            }
            let mut out = Vec::new();
            for (g, (key, _)) in groups.iter().enumerate() {
                for i in 0..CASES {
                    let Some(text) = builtin(key, i, eval) else {
                        if !eval && !o.modes.autonomous {
                            continue;
                        }
                        return Err(format!(
                            "DFusion needs a labelled {} file for '{key}'",
                            if eval { "evaluation" } else { "training" }
                        ));
                    };
                    out.push(Prompt {
                        group: g as u8,
                        text,
                    });
                }
            }
            Ok(out)
        };
        let lessons = build(o.lessons.as_deref(), false)?;
        let exams = build(o.exams.as_deref(), true)?;
        let held = exams
            .iter()
            .map(|p| p.text.as_str())
            .collect::<HashSet<_>>();
        if held.len() != exams.len() || lessons.iter().any(|l| held.contains(l.text.as_str())) {
            return Err("duplicate or overlapping DFusion evaluation prompts".into());
        }
        for (i, (name, _)) in groups.iter().enumerate() {
            if exams.iter().filter(|p| p.group as usize == i).count() < CASES {
                return Err(format!(
                    "DFusion requires at least {CASES} distinct evaluation prompts for '{name}'"
                ));
            }
        }
        let signature = Self::suite_id(&o.goals, &exams, o);
        Ok(Self {
            groups,
            lessons,
            exams,
            signature,
            custom_lessons: o.lessons.is_some(),
        })
    }
    // Labels stay in the curriculum's original sorted order during a
    // run. Editing a percentage changes the validation binding exactly
    // as passing the same targets on the next command line would.
    pub fn suite_id(goals: &BTreeMap<String, f64>, exams: &[Prompt], o: &Options) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update_u64(o.width.unwrap_or(7));
        if o.seed_can_skip {
            // A fixed-block exam cannot grade a policy that skips unknown
            // suffixes. Preserve all other backends' saved validation.
            h.update_str("seed-suffix-gate-v1");
        }
        for (name, goal) in goals {
            h.update_str(name);
            h.update_u64(goal.to_bits());
        }
        for exam in exams {
            h.update_u64(exam.group as u64);
            h.update_str(&exam.text);
        }
        h.finalize()
    }
    pub fn group(&self, name: &str) -> u8 {
        self.groups
            .iter()
            .position(|(k, _)| k == name || k == "all")
            .map_or(UNCLASSIFIED, |n| n as u8)
    }
    pub fn most_specific(&self, category: &str, lang: Option<usize>, task: u8) -> u8 {
        let mut label = self.group(category);
        if let Some(n) = lang {
            if let Some((i, _)) = self
                .groups
                .iter()
                .enumerate()
                .find(|(_, (k, _))| k.strip_prefix("code.") == Some(LANGS[n]))
            {
                label = i as u8;
            }
        }
        // A request for code can contain reasoning and tool traffic. Let
        // those channels abstain when the operator did not select them.
        if label == UNCLASSIFIED && !matches!(category, "reasoning" | "tool") {
            task
        } else {
            label
        }
    }
    pub fn prompt_intent(&self, tok: &Tokenizer, ids: &[i32]) -> (u8, u32) {
        let mut bytes = prompt_tail(tok, ids);
        bytes.make_ascii_lowercase();
        self.intent(&String::from_utf8_lossy(&bytes))
    }
    /// Use the same intent overlays and output detector as a live request,
    /// without handing either detector the expected label. Count content
    /// tokens, including unclassified text. Framing and unrequested reasoning
    /// or tool channels cannot outvote the visible answer.
    pub fn automatic_labels(
        &self,
        tok: &Tokenizer,
        prompt: &[i32],
        answer: &[i32],
        source: Source,
    ) -> u32 {
        let (task, mut labels) = if source.prompts() {
            self.prompt_intent(tok, prompt)
        } else {
            (UNCLASSIFIED, 0)
        };
        if source == Source::Prompts {
            if task != UNCLASSIFIED {
                labels |= 1 << task;
            }
            return labels;
        }
        let mut segment = Segments::default();
        // The first role opener may have been supplied by the template.
        if answer
            .iter()
            .copied()
            .find(|&id| tok.is_special(id))
            .is_some_and(|id| tok.token_bytes(id) == b"<|message|>")
        {
            segment.begin(Some("other"));
        }
        let mut votes = [0usize; MAX_GOALS];
        let mut eligible = 0;
        for &id in answer {
            let (kind, lang) = segment.feed_token(tok, id);
            if tok.is_special(id)
                || segment.recipient == Some("other")
                || (matches!(kind, "reasoning" | "tool") && self.group(kind) == UNCLASSIFIED)
            {
                continue;
            }
            eligible += 1;
            let group = self.most_specific(kind, lang, task);
            if group != UNCLASSIFIED {
                votes[group as usize] += 1;
            }
        }
        if let Some(i) = votes.iter().position(|&n| n > eligible / 2) {
            labels |= 1 << i;
        }
        labels
    }
    /// Only called on a small permitted prompt suffix. A task may have
    /// multiple labels, while routing needs one conservative primary group.
    pub fn intent(&self, text: &str) -> (u8, u32) {
        let mut primary = UNCLASSIFIED;
        let mut tasks = 0;
        let format = requested_format(text);
        for (label, words) in [
            (
                "coding",
                &[
                    "implement ",
                    "debug this",
                    "refactor ",
                    "fix the bug",
                    "unit test",
                    "source code",
                    "code review",
                ][..],
            ),
            (
                "math",
                &[
                    "solve for ",
                    "calculate ",
                    "equation",
                    "integrate ",
                    "prove that ",
                    "derivative of ",
                ][..],
            ),
            (
                "technical",
                &[
                    "technical specification",
                    "design document",
                    "explain how ",
                    "architecture of ",
                ][..],
            ),
            (
                "creative",
                &[
                    "write a story",
                    "write a poem",
                    "write a fable",
                    "story about",
                    "short story",
                ][..],
            ),
            (
                "analysis",
                &[
                    "compare ",
                    "analyze ",
                    "analyse ",
                    "trade-offs",
                    "tradeoffs",
                    "evaluate the ",
                ][..],
            ),
            (
                "transformation",
                &[
                    "rewrite ",
                    "translate ",
                    "summarize ",
                    "summarise ",
                    "extract the ",
                ][..],
            ),
            (
                "agentic",
                &[
                    "call the tool",
                    "use the tools",
                    "tool call",
                    "run the tests",
                ][..],
            ),
            (
                "conversation",
                &["let's chat", "how are you", "tell me about yourself"][..],
            ),
        ] {
            if !(label == "coding" && format == Some("code")
                || words.iter().any(|w| text.contains(w)))
            {
                continue;
            }
            let group = self.group(label);
            if group != UNCLASSIFIED {
                tasks |= 1u32 << group;
                if primary == UNCLASSIFIED {
                    primary = group
                }
            }
            if label == "coding" {
                let language = if text.contains("tpc-c") {
                    Some(10)
                } else if text.contains("c++") {
                    Some(2)
                } else {
                    LANGS.iter().position(|&lang| {
                        text.split(|c: char| !c.is_ascii_alphanumeric())
                            .any(|w| w == lang)
                    })
                };
                primary = self.most_specific("code", language, primary)
            }
        }
        // A requested output kind can coexist with a task such as a
        // creative story or an analysis. Keep the task in the overlay.
        if let Some(kind @ ("json" | "prose")) = format {
            let group = self.group(kind);
            if group != UNCLASSIFIED {
                primary = group;
            }
        }
        if primary == UNCLASSIFIED
            && ["return json", "json array", "json object", "json schema"]
                .iter()
                .any(|cue| text.contains(cue))
        {
            primary = self.group("json");
        }
        (primary, tasks)
    }
    pub fn lesson(
        &self,
        index: u64,
        priorities: &[f64],
        language: Option<usize>,
    ) -> Option<Prompt> {
        if self.lessons.is_empty() {
            return None;
        }
        // Some turns maintain already-good categories. Other turns go to the
        // largest measured shortfall, rotating equally urgent groups.
        let start = (index % self.lessons.len() as u64) as usize;
        let mut best = start;
        if !index.is_multiple_of(5) {
            for i in (0..self.lessons.len()).map(|i| (i + start) % self.lessons.len()) {
                if priorities[self.lessons[i].group as usize]
                    > priorities[self.lessons[best].group as usize]
                {
                    best = i
                }
            }
        }
        let mut p = self.lessons[best].clone();
        if self.custom_lessons {
            return Some(p);
        }
        // Keep a labelled exercise in its own domain. An automatically
        // discovered language may specialize a generic code exercise, never
        // override an explicit language or add a conflicting instruction.
        let round = index / self.lessons.len() as u64;
        let slot = best % CASES;
        let idx = (round % 18) as usize * CASES + slot;
        let label = self.groups[p.group as usize].0.as_str();
        let code = label == "code" || label == "all" && slot == 0;
        let preferred = language.filter(|_| round % 3 == 1);
        if let Some(n) = preferred.filter(|_| code) {
            p.text = builtin(&format!("code.{}", LANGS[n]), idx, false)?;
        } else {
            p.text = builtin(label, idx, false)?;
            if let Some(n) = preferred.filter(|_| label == "coding") {
                p.text
                    .push_str(&format!(" Use {} for the implementation.", LANGS[n]));
            }
        }
        // A supplied exam may match a generated variant even though its
        // initial template passed the overlap check. Try one more distinct
        // example number than there are exams, without changing the task.
        let prefix = p.text.len();
        for offset in 0..=self.exams.len() {
            p.text.truncate(prefix);
            let n = (index % 10007 + offset as u64) % 10007 + 1;
            p.text.push_str(&format!(" Use example number {n}."));
            if !self.exams.iter().any(|exam| exam.text == p.text) {
                return Some(p);
            }
        }
        None
    }
}

// Fixed vocabulary and a short byte suffix keep discovery bounded even for
// adversarial labels. The fragment is discarded with the request.
#[derive(Default)]
pub(crate) struct Segments {
    tail: Vec<u8>,
    recipient: Option<&'static str>,
    fenced: bool,
    language: Option<usize>,
    fence_kind: Option<&'static str>,
    start: bool,
    tag: Option<&'static str>,
    formula: bool,
    markup: bool,
    plain_code: bool,
    json_depth: u32,
    json_string: bool,
    json_escape: bool,
    first: bool,
    letters: u32,
    pub languages: u16,
}
impl Segments {
    // The first recipient can follow the prompt directly. Subsequent
    // messages start with a special token. Only tokenizer control IDs can
    // change channels, so a quoted delimiter in source code is harmless.
    pub fn feed_token(&mut self, tok: &Tokenizer, id: i32) -> (&'static str, Option<usize>) {
        let bytes = tok.token_bytes(id);
        if tok.is_special(id) {
            match bytes {
                b"<|start|>" => return self.begin(Some("other")),
                b"<|eom|>" | b"<|eot|>" => return self.begin(None),
                b"<|message|>" => {
                    let header = self.tail.trim_ascii();
                    let to = header
                        .strip_prefix(b"assistant")
                        .unwrap_or(header)
                        .trim_ascii();
                    let channel = match to.strip_prefix(b"to=").map(<[u8]>::trim_ascii) {
                        Some(b"self") => Some("reasoning"),
                        Some(b"user" | b"commentary") | None => None,
                        Some(_) => Some("tool"),
                    };
                    return self.begin(channel);
                }
                _ => (),
            }
        }
        if let Some(channel) = self.recipient {
            if channel == "other" {
                // Keep just the start of even a very long tool name.
                let n = bytes.len().min(SEGMENT_SUFFIX - self.tail.len());
                self.tail.extend_from_slice(&bytes[..n]);
            }
            return self.current();
        }
        self.feed(bytes)
    }
    fn begin(&mut self, recipient: Option<&'static str>) -> (&'static str, Option<usize>) {
        self.tail.clear();
        *self = Self {
            recipient,
            languages: self.languages,
            tail: std::mem::take(&mut self.tail),
            ..Self::default()
        };
        self.current()
    }
    fn set_language(&mut self) {
        self.tail.make_ascii_lowercase();
        let lang = &self.tail[..];
        self.language = LANGS
            .iter()
            .position(|l| lang == l.as_bytes())
            .or(match lang {
                b"rs" => Some(0),
                b"py" => Some(1),
                b"c++" | b"cxx" => Some(2),
                b"golang" => Some(3),
                b"js" => Some(5),
                b"ts" => Some(6),
                b"sh" | b"shell" => Some(9),
                _ => None,
            });
        if let Some(n) = self.language {
            self.languages |= 1 << n
        }
        self.fence_kind = match lang {
            b"json" | b"jsonl" => Some("json"),
            b"xml" | b"html" | b"markdown" | b"md" => Some("markup"),
            b"latex" | b"math" => Some("math_expression"),
            _ => None,
        };
        self.start = false;
    }
    fn json_byte(&mut self, b: u8) {
        if self.json_string {
            if self.json_escape {
                self.json_escape = false
            } else if b == b'\\' {
                self.json_escape = true
            } else if b == b'"' {
                self.json_string = false
            }
        } else {
            match b {
                b'"' => self.json_string = true,
                b'{' | b'[' => self.json_depth = self.json_depth.saturating_add(1),
                b'}' | b']' => self.json_depth = self.json_depth.saturating_sub(1),
                _ => (),
            }
        }
    }
    pub fn feed(&mut self, bytes: &[u8]) -> (&'static str, Option<usize>) {
        for &b in bytes {
            if self.json_depth != 0 {
                self.json_byte(b);
                continue;
            }
            if self.tail.len() == SEGMENT_SUFFIX {
                self.tail.remove(0);
            }
            if self.start && b.is_ascii_whitespace() {
                self.set_language();
            }
            self.tail.push(b);
            if let Some(tag) = self.tag {
                if (tag == "reasoning" && self.tail.ends_with(b"</think>"))
                    || (tag == "tool" && self.tail.ends_with(b"</tool_call>"))
                {
                    self.begin(None);
                }
                continue;
            }
            if self.tail.ends_with(b"```") {
                self.fenced = !self.fenced;
                self.start = self.fenced;
                self.language = None;
                self.fence_kind = None;
                self.tail.clear();
                continue;
            }
            if self.fenced {
                continue;
            }
            if self.tail.ends_with(b"<think>") {
                self.tag = Some("reasoning")
            } else if self.tail.ends_with(b"<tool_call>") {
                self.tag = Some("tool")
            } else if self.tail.ends_with(b"</think>") || self.tail.ends_with(b"</tool_call>") {
                // The opening marker may have been in the prompt.
                self.begin(None);
                continue;
            }
            if self.tag.is_some() {
                continue;
            }
            if self.tail.ends_with(b"\\(") || self.tail.ends_with(b"\\[") {
                self.formula = true
            }
            if self.tail.ends_with(b"\\)") || self.tail.ends_with(b"\\]") {
                self.formula = false
            }
            if self.tail.ends_with(b"$$") {
                self.formula = !self.formula
            }
            if self.formula {
                continue;
            }
            if !self.first && !b.is_ascii_whitespace() {
                self.first = true;
                if matches!(b, b'{' | b'[') {
                    self.json_depth = 1;
                    continue;
                }
            }
            if b.is_ascii_alphabetic() {
                self.letters = self.letters.saturating_add(1)
            }
            if self.letters < 20 {
                if [
                    b"<html".as_slice(),
                    b"<?xml",
                    b"<table",
                    b"<div",
                    b"<!DOCTYPE",
                    b"<p>",
                ]
                .iter()
                .any(|s| self.tail.ends_with(s))
                {
                    self.markup = true
                }
                if [
                    b"fn ".as_slice(),
                    b"def ",
                    b"use std::",
                    b"#include ",
                    b"pub fn ",
                    b"SELECT ",
                ]
                .iter()
                .any(|s| self.tail.trim_ascii_start().starts_with(s))
                {
                    self.plain_code = true
                }
            }
        }
        self.current()
    }
    pub fn current(&self) -> (&'static str, Option<usize>) {
        if let Some(channel) = self.recipient {
            (channel, None)
        } else if self.fenced {
            (self.fence_kind.unwrap_or("code"), self.language)
        } else if let Some(tag) = self.tag {
            (tag, None)
        } else if self.formula {
            ("math_expression", None)
        } else if self.json_depth != 0 {
            ("json", None)
        } else if self.markup {
            ("markup", None)
        } else if self.plain_code {
            ("code", None)
        } else if self.letters >= 12 {
            ("prose", None)
        } else {
            ("other", None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn framed_tokenizer() -> Tokenizer {
        crate::tokenizer::test_tokenizer(&[
            ("<|start|>", true),
            ("<|message|>", true),
            ("<|eom|>", true),
            ("<|eot|>", true),
        ])
    }
    #[test]
    fn recipient_boundaries_isolate_output_and_language_discovery() {
        let tok = framed_tokenizer();
        let mut s = Segments::default();
        let push = |s: &mut Segments, text: &str| {
            for id in tok.encode(text, true) {
                s.feed_token(&tok, id);
            }
            s.current()
        };
        assert_eq!(
            push(&mut s, " to=self<|message|>```python\nprint(1)"),
            ("reasoning", None)
        );
        assert_eq!(s.languages, 0);
        assert_eq!(
            push(&mut s, "<|eom|><|start|>assistant to=commentary").0,
            "other"
        );
        assert_eq!(push(&mut s, "<|message|>Checking the details.").0, "prose");
        let name = "x".repeat(512);
        push(&mut s, &format!("<|eom|><|start|>assistant to={name}"));
        assert!(s.tail.len() <= SEGMENT_SUFFIX);
        assert_eq!(push(&mut s, "<|message|>{\"args\":\"```cpp\n").0, "tool");
        assert_eq!(
            push(
                &mut s,
                "<|eom|><|start|>assistant to=user<|message|>\n {\"id\":1"
            )
            .0,
            "json"
        );
        assert_eq!(push(&mut s, "<|eot|>").0, "other");
        assert_eq!(push(&mut s, " to=user<|message|>\n fn main() {}").0, "code");
        assert_eq!(push(&mut s, "\n```rust\nfn f() {}"), ("code", Some(0)));
        for id in tok.encode("<|eom|> to=self<|message|>", false) {
            s.feed_token(&tok, id);
        }
        assert_eq!(s.current(), ("code", Some(0)));
        push(&mut s, "<|eot|>");
        assert_eq!(s.languages, 1);
    }
    #[test]
    fn reasoning_and_tools_do_not_inherit_a_requested_output_format() {
        let mut args = super::super::config::Arguments::default();
        args.set("--dfusion-file", "labels.dfusion".into()).unwrap();
        args.set(
            "--dfusion-threshold",
            "code=80%,prose=35%,coding=50%".into(),
        )
        .unwrap();
        let c = Curriculum::new(&args.finish().unwrap().unwrap()).unwrap();
        let tok = framed_tokenizer();
        let prompt = tok.encode("Write a function in Rust", false);
        for recipient in ["self", "ns.lookup"] {
            let reply = tok.encode(
                &format!(" to={recipient}<|message|>A long piece of text inside a separate channel.<|eom|>"),
                true,
            );
            assert_eq!(
                c.automatic_labels(&tok, &prompt, &reply, Source::Assistant),
                0
            );
            assert_eq!(
                c.automatic_labels(&tok, &prompt, &reply, Source::Both),
                1 << c.group("coding")
            );
        }
        let reply = tok.encode(" to=user<|message|>\n fn greet(who: &str) -> String { format!(\"hello {who}\") }<|eot|>", true);
        assert_eq!(
            c.automatic_labels(&tok, &[], &reply, Source::Assistant),
            1 << c.group("code")
        );
        let mut s = Segments::default();
        assert_eq!(s.feed(b"<think>```rust\nfn f() {}").0, "reasoning");
        assert_eq!(s.feed(b"</think>\n{\"v\":").0, "json");
        assert_eq!(s.languages, 0);
        assert_eq!(
            Segments::default().feed(b"</think>\n def start():").0,
            "code"
        );
    }
    #[test]
    fn a_long_unselected_channel_cannot_outvote_the_visible_reply() {
        let mut args = super::super::config::Arguments::default();
        args.set("--dfusion-file", "labels.dfusion".into()).unwrap();
        args.set("--dfusion-threshold", "code=80,json=45".into())
            .unwrap();
        let c = Curriculum::new(&args.finish().unwrap().unwrap()).unwrap();
        let tok = framed_tokenizer();
        let hidden = format!(" to=self<|message|>{}", "planning ".repeat(20));
        let visible = format!("{hidden}<|eom|><|start|>assistant to=user<|message|>");
        let prompt = tok.encode("Write a function in Rust", false);
        assert_eq!(
            c.automatic_labels(&tok, &prompt, &tok.encode(&hidden, true), Source::Both),
            0
        );
        let vote = |text: &str| {
            c.automatic_labels(
                &tok,
                &[],
                &tok.encode(&format!("{visible}{text}"), true),
                Source::Synthetic,
            )
        };
        assert_eq!(vote(""), 0);
        assert_eq!(vote("A plain sentence about trees."), 0);
        assert_eq!(vote(r#"[{"id":1,"name":"test"#), 1 << c.group("json"));
        assert_eq!(vote("fn sum() -> i32 { 42 }"), 1 << c.group("code"));
        // Unmarked prose still counts against the code majority.
        assert_eq!(
            vote("An explanation without any source code, then one line.\n```rust\nfn f() {}"),
            0
        );
    }
    #[test]
    fn selected_reasoning_and_tool_channels_are_scored_on_their_own_content() {
        let mut args = super::super::config::Arguments::default();
        args.set("--dfusion-file", "labels.dfusion".into()).unwrap();
        args.set("--dfusion-threshold", "code=80,reasoning=35,tool=60".into())
            .unwrap();
        let c = Curriculum::new(&args.finish().unwrap().unwrap()).unwrap();
        let tok = framed_tokenizer();
        for (recipient, label) in [("self", "reasoning"), ("my_long_function", "tool")] {
            let reply = format!(" to={recipient}<|message|>a<|eom|>");
            let ids = tok.encode(&reply, true);
            assert_eq!(
                c.automatic_labels(&tok, &[], &ids, Source::Assistant),
                1 << c.group(label)
            );
            let empty = reply.replace(">a<", "><");
            assert_eq!(
                c.automatic_labels(&tok, &[], &tok.encode(&empty, true), Source::Assistant),
                0
            );
            let longer =
                format!("{reply}<|start|>assistant to=user<|message|>fn sum() -> i32 {{ 42 }}");
            assert_eq!(
                c.automatic_labels(&tok, &[], &tok.encode(&longer, true), Source::Assistant),
                1 << c.group("code")
            );
        }
    }
    #[test]
    fn held_out_checks_cannot_supply_the_label_to_the_detector() {
        let mut args = super::super::config::Arguments::default();
        args.set("--dfusion-file", "labels.dfusion".into()).unwrap();
        args.set(
            "--dfusion-threshold",
            "code=80%,prose=35%,coding=45%".into(),
        )
        .unwrap();
        let c = Curriculum::new(&args.finish().unwrap().unwrap()).unwrap();
        let tok = crate::tokenizer::test_tokenizer(&[]);
        let prompt = tok.encode("Write a function in Rust", false);
        let reply = tok.encode("A short paragraph without the requested code.", false);
        let code = c.group("code");
        let prose = c.group("prose");
        let coding = c.group("coding");
        let mut check = LabelCheck::default();
        for answer in [
            "```rust\nfn longest(list: &[i32]) -> usize { 3 }\n```",
            "A long paragraph without any code.",
            "no",
        ] {
            let labels =
                c.automatic_labels(&tok, &prompt, &tok.encode(answer, false), Source::Assistant);
            check.record(Source::Assistant, labels, code);
        }
        assert_eq!((check.matched, check.other, check.unassigned), (1, 1, 1));
        // Without prompt consent neither a coding intent nor a prompt fallback
        // contributes to the held-out label check.
        assert_eq!(
            c.automatic_labels(&tok, &prompt, &reply, Source::Assistant),
            1 << prose
        );
        assert_eq!(
            c.automatic_labels(&tok, &prompt, &reply, Source::Synthetic),
            1 << prose
        );
        assert_eq!(
            c.automatic_labels(&tok, &prompt, &reply, Source::Prompts),
            (1 << coding) | (1 << code)
        );
        assert_eq!(
            c.automatic_labels(&tok, &prompt, &reply, Source::Both),
            (1 << coding) | (1 << prose)
        );
    }
    #[test]
    fn generated_variants_cannot_reuse_a_held_out_case() {
        let mut args = super::super::config::Arguments::default();
        args.set("--dfusion-file", "labels.dfusion".into()).unwrap();
        let mut c = Curriculum::new(&args.finish().unwrap().unwrap()).unwrap();
        let first = c.lesson(3, &[1.], Some(1)).unwrap();
        c.exams.push(first.clone());
        let replacement = c.lesson(3, &[1.], Some(1)).unwrap();
        assert_ne!(first.text, replacement.text);
        assert_eq!(first.group, replacement.group);
        assert!(replacement.text.contains("python"));
        assert!(c.exams.iter().all(|exam| exam.text != replacement.text));
    }
    #[test]
    fn distinguish_task_intent_and_output_kind() {
        let mut a = super::super::config::Arguments::default();
        a.set("--dfusion-file", "labels.dfusion".into()).unwrap();
        a.set(
            "--dfusion-threshold",
            "code=80%,code.cpp=60%,coding=55%,analysis=40%,prose=30%".into(),
        )
        .unwrap();
        let c = Curriculum::new(&a.finish().unwrap().unwrap()).unwrap();
        let (primary, tasks) = c.intent("implement a c++ sort and compare it to radix sort");
        assert_eq!(primary, c.group("code.cpp"));
        assert_eq!(tasks, (1 << c.group("coding")) | (1 << c.group("analysis")));
        assert_eq!(c.intent("not enough information"), (UNCLASSIFIED, 0));
        assert_eq!(
            c.intent("write a compact rust function to merge two arrays")
                .0,
            c.group("code")
        );
        assert_eq!(
            c.intent("write four vivid paragraphs about a sleeping city")
                .0,
            c.group("prose")
        );
        assert_eq!(
            c.intent("write an essay about code review without examples")
                .0,
            c.group("prose")
        );
        assert_eq!(
            c.intent("write an essay about rust code").0,
            c.group("prose")
        );
        assert_eq!(c.intent("do not write code").0, UNCLASSIFIED);
        assert_eq!(
            c.intent("this story contains a python script").0,
            UNCLASSIFIED
        );
        let mut s = Segments::default();
        assert_eq!(s.feed(b"```json\n[1,2,").0, "json");
        assert_eq!(s.feed(b"3]\n```\n").0, "other");
        assert_eq!(s.feed(b"\\(x+y").0, "math_expression");
        assert_eq!(s.feed(b"\\) ```tpc-c\n").1, Some(10));
        assert_eq!(s.languages, 1 << 10);
        assert_eq!(Segments::default().feed(b"fn main() { return; }").0, "code");
        assert_eq!(Segments::default().feed(b"<table>").0, "markup");
        assert_eq!(Segments::default().feed(b"tiny").0, "other");
        let mut s = Segments::default();
        assert_eq!(s.feed(br#"{"a":["}","#).0, "json");
        assert_ne!(s.feed(br#""b"]}"#).0, "json");
    }
    #[test]
    fn specialization_only_replaces_an_unqualified_code_language() {
        let mut args = super::super::config::Arguments::default();
        args.set("--dfusion-file", "labels.dfusion".into()).unwrap();
        let c = Curriculum::new(&args.finish().unwrap().unwrap()).unwrap();
        let cases = |i| c.lesson(i, &[1.], Some(1)).unwrap().text;
        assert!(cases(0).contains("Rust"));
        assert!(cases(3).contains("python"));
        assert!(!cases(3).contains("Rust"));
        assert!(cases(4).contains("paragraph") && !cases(4).contains("python"));
        assert!(cases(5).contains("JSON") && !cases(5).contains("python"));
        assert!(cases(6).contains("solar farm"));
    }
    #[test]
    fn case_and_chunk_boundaries_preserve_categories_and_discovery() {
        let cases: &[(&[u8], &str, Option<usize>)] = &[
            (b"Hello", "other", None),
            (b"Please read the explanation.", "prose", None),
            (b"```JSON\n[{\"answer\":", "json", None),
            (b"```C++\nclass Foo", "code", Some(2)),
            (b"```PY title=example\nprint(", "code", Some(1)),
            (b"```Rust\nfn main()", "code", Some(0)),
            (b"```shell\necho a", "code", Some(9)),
            (b"```HTML\n<section>", "markup", None),
            (b"```LaTeX\nE=", "math_expression", None),
            (b"```new-lang\nlet x =", "code", None),
            (br#"{"message":"} ] \" still text", "age":"#, "json", None),
            (b"compute \\(x^2", "math_expression", None),
            (b"<think>compare two choices", "reasoning", None),
            (b"<tool_call>{\"name\":", "tool", None),
        ];
        for &(bytes, category, lang) in cases {
            for split in 0..=bytes.len() {
                let mut seg = Segments::default();
                seg.feed(&bytes[..split]);
                assert_eq!(
                    seg.feed(&bytes[split..]),
                    (category, lang),
                    "{bytes:?} at split {split}"
                );
                assert_eq!(seg.languages, lang.map_or(0, |n| 1 << n));
            }
        }
    }
    #[test]
    fn mixed_output_and_split_delimiters() {
        let mut s = Segments::default();
        assert_eq!(s.feed(b"Before the example. ").0, "prose");
        assert_eq!(s.feed(b"\n``").0, "prose");
        assert_eq!(s.feed(b"`rust\nfn main() {").1, Some(0));
        assert_eq!(s.feed(b"}\n```\n").0, "prose");
        assert_eq!(s.feed(b"<think>why").0, "reasoning");
        assert_eq!(s.feed(b"</think><tool_call>foo").0, "tool");
        assert_eq!(s.languages, 1);
    }
}
