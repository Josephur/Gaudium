//! Splits a reply into its parts (reasoning, tool calls, code by language) while it is written.

use super::{LANGS, SEGMENT_SUFFIX};
use crate::tokenizer::Tokenizer;

// Fixed vocabulary and a short byte suffix keep discovery bounded even for
// adversarial labels. The fragment is discarded with the request.
#[derive(Default)]
pub(crate) struct Segments {
    pub(super) tail: Vec<u8>,
    pub(super) recipient: Option<&'static str>,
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
    pub(super) fn begin(&mut self, recipient: Option<&'static str>) -> (&'static str, Option<usize>) {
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
