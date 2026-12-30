//! Loads the owner's labelled examples and deals them out for training and for evaluation.

use super::prompts::{builtin, cases, prompt_tail, requested_format, Prompt};
use super::segments::Segments;
use super::{CASES, LANGS, UNCLASSIFIED};
use crate::dfusion::config::{Options, Source, MAX_GOALS};
use crate::{synapse::recipe_cache::Sha256, tokenizer::Tokenizer};
use std::{
    collections::{BTreeMap, HashSet},
    path::Path,
};

#[derive(Debug)]
pub(crate) struct Curriculum {
    pub groups: Vec<(String, f64)>,
    pub exams: Vec<Prompt>,
    pub lessons: Vec<Prompt>,
    pub signature: [u8; 32],
    custom_lessons: bool,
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
