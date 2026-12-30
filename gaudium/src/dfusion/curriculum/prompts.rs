//! The prompts of the exercises, and which language or format an example asks for.

use super::{CASES, LIMIT};
use crate::dfusion::config::{goal_label, Source};
use crate::tokenizer::Tokenizer;
use std::{fs::File, io::Read, path::Path};

#[derive(Debug, Clone)]
pub(crate) struct Prompt {
    pub group: u8,
    pub text: String,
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


pub(super) fn cases(path: &Path, groups: &[(String, f64)]) -> Result<Vec<Prompt>, String> {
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


pub(super) fn builtin(label: &str, idx: usize, eval: bool) -> Option<String> {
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
pub(super) fn requested_format(text: &str) -> Option<&'static str> {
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
