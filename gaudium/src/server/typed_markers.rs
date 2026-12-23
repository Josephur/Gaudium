//! Media markers inside message data stay text.
//!
//! A chat template writes a marker for each attachment, and the tokenizer reads that marker as the
//! attachment's place. The same characters in a message, a tool result or a tool definition are
//! text someone wrote (a source file that names the marker, say). Before the template renders,
//! each one is replaced by a private-use character the request does not hold. After the
//! attachments are written in, the characters come back and are encoded as ordinary text.
//!
//! A request without a typed marker is rendered and encoded as it came. The Qwen4 protocol needs
//! none of this: it encodes message data without special tokens already.
use super::chat::{convert_tool_call, is_media_part, ChatPrompt};
use super::RegisteredModel;
use crate::json::JsonValue;
use crate::tokenizer::Tokenizer;
use std::collections::BTreeSet;
use std::ops::Range;

/// The texts a loaded model or the server reads as the place, begin or end of an attachment.
pub(super) struct Markers<'a>(Vec<&'a str>);

impl<'a> Markers<'a> {
    pub(super) fn of(m: &'a RegisteredModel) -> Self {
        let mut all: Vec<&str> = m.tokenizer.media_tokens().collect();
        if let Some(v) = &m.vision {
            let s = &v.spec;
            let ids = [s.image_token_id, s.video_token_id, s.vision_start_id, s.vision_end_id];
            all.extend(ids.iter().filter(|&&id| m.tokenizer.is_added(id)).map(|&id| m.tokenizer.token_piece(id)));
            // what the attachments' places are looked up by
            all.extend(s.placeholders());
        }
        if m.audio.is_some() {
            all.push(crate::audio::AUDIO_TOKEN);
        }
        all.retain(|t| !t.is_empty());
        // the longest first, as the tokenizer matches
        all.sort_unstable_by(|a, b| b.len().cmp(&a.len()).then(a.cmp(b)));
        all.dedup();
        Self(all)
    }

    #[cfg(test)]
    pub(super) fn texts(&self) -> impl Iterator<Item = &str> {
        self.0.iter().copied()
    }

    /// The markers in `s`, leftmost and longest first: where each is, and which.
    // TODO(rusty-bends-overhaul): the ranges are disjoint, in order, and hold one marker each; no
    // marker lies outside them.
    fn find<'s>(&'s self, s: &'s str) -> impl Iterator<Item = (Range<usize>, usize)> + 's {
        let mut starts = [false; 256];
        self.0.iter().for_each(|t| starts[usize::from(t.as_bytes()[0])] = true);
        let mut at = 0;
        std::iter::from_fn(move || {
            while let Some(skip) = s.as_bytes()[at..].iter().position(|&b| starts[usize::from(b)]) {
                at += skip;
                let rest = &s.as_bytes()[at..];
                if let Some(k) = self.0.iter().position(|t| rest.starts_with(t.as_bytes())) {
                    let from = at;
                    at += self.0[k].len();
                    return Some((from..at, k));
                }
                at += 1;
            }
            None
        })
    }

    fn in_text(&self, s: &str) -> bool {
        self.find(s).next().is_some()
    }

    fn within(&self, v: &JsonValue) -> bool {
        match v {
            JsonValue::Str(s) => self.in_text(s),
            JsonValue::Array(a) => a.iter().any(|v| self.within(v)),
            JsonValue::Object(o) => o.iter().any(|(k, v)| self.in_text(k) || self.within(v)),
            _ => false,
        }
    }

    /// Whether the data of a request body holds a marker. A tool call's arguments come as JSON
    /// text, whose escapes can spell one.
    fn typed_in(&self, body: &JsonValue) -> bool {
        let escaped = |call: &JsonValue| {
            let f = call.get("function").unwrap_or(call);
            f.get("arguments").and_then(JsonValue::as_str).is_some_and(|a| a.contains("\\u"))
        };
        let spelled = |call: &JsonValue| escaped(call) && convert_tool_call(call).is_ok_and(|c| self.within(&c));
        let calls = |m: &JsonValue| m.get("tool_calls").and_then(JsonValue::as_array).is_some_and(|c| c.iter().any(spelled));
        data_of(body).into_iter().any(|v| self.within(v)) || messages(body).iter().any(calls)
    }

    /// A raw prompt's ids. It has no attachments, so a marker in it is text.
    pub(super) fn encode(&self, tok: &Tokenizer, text: &str) -> Vec<i32> {
        let typed: Vec<_> = self.find(text).map(|(at, _)| at).collect();
        tok.encode_around(text, &typed)
    }

    /// Renders a request body with its typed markers out of the sight of the template and of the
    /// attachments' expansion.
    pub(super) fn render(&self, body: &JsonValue, render: impl Fn(&JsonValue) -> Result<ChatPrompt, String>) -> Result<ChatPrompt, String> {
        if !self.typed_in(body) {
            return render(body);
        }
        let (hidden, stand_ins) = self.hide(body)?;
        let mut p = render(&hidden).map_err(|e| stand_ins.back(&e))?;
        let text = stand_ins.back(&p.text);
        p.forced_prefix = stand_ins.back(&p.forced_prefix);
        p.ignored.iter_mut().for_each(|s| *s = stand_ins.back(s));
        if let Some(tools) = &mut p.tools {
            each_string(tools, &mut |s| *s = stand_ins.back(s));
        }
        p.typed = Some(Typed { text: std::mem::replace(&mut p.text, text), stand_ins });
        Ok(p)
    }

    /// The body with a stand-in for each marker, and what each stands for.
    // TODO(rusty-bends-overhaul): no stand-in occurs in the request, and distinct markers get
    // distinct ones.
    fn hide(&self, body: &JsonValue) -> Result<(JsonValue, StandIns), String> {
        let mut body = body.clone();
        let mut held = BTreeSet::new();
        each_datum(&mut body, &mut |v| each_string(v, &mut |s| held.extend(s.chars().filter(|c| PRIVATE.contains(c)))));
        let free: Vec<char> = PRIVATE.filter(|c| !held.contains(c)).take(self.0.len()).collect();
        if free.len() < self.0.len() {
            return Err("the request holds every private-use character".into());
        }
        let replace = |s: &mut String| {
            let mut out = String::with_capacity(s.len());
            let mut done = 0;
            for (at, k) in self.find(s) {
                out.push_str(&s[done..at.start]);
                out.push(free[k]);
                done = at.end;
            }
            if done > 0 {
                out.push_str(&s[done..]);
                *s = out;
            }
        };
        each_datum(&mut body, &mut |v| each_string(v, &mut |s| replace(s)));
        Ok((body, StandIns(free.into_iter().zip(self.0.iter().map(|t| t.to_string())).collect())))
    }
}

/// Where the stand-ins are taken from: a private-use plane, which no tokenizer or template names.
const PRIVATE: std::ops::RangeInclusive<char> = '\u{F0000}'..='\u{FFFFD}';

/// Each stand-in and the marker it stands for.
#[derive(Debug, Clone, PartialEq)]
struct StandIns(Vec<(char, String)>);

impl StandIns {
    /// `s` with the markers back, and where they are.
    fn restore(&self, s: &str) -> (String, Vec<Range<usize>>) {
        let mut out = String::with_capacity(s.len());
        let mut at = Vec::new();
        for c in s.chars() {
            match self.0.iter().find(|(x, _)| *x == c) {
                Some((_, marker)) => {
                    let from = out.len();
                    out.push_str(marker);
                    at.push(from..out.len());
                }
                None => out.push(c),
            }
        }
        (out, at)
    }

    fn back(&self, s: &str) -> String {
        self.restore(s).0
    }
}

/// The rendered prompt of a request whose data holds media markers: its text with a stand-in for
/// each of them.
#[derive(Debug, Clone, PartialEq)]
pub struct Typed {
    text: String,
    stand_ins: StandIns,
}

impl ChatPrompt {
    /// The text the attachments are written into: every marker in it is one's place. Encode the
    /// result with [`Self::encode`].
    pub(super) fn to_expand(&self) -> &str {
        self.typed.as_ref().map_or(&self.text, |t| &t.text)
    }

    /// The ids of the text with the attachments written in.
    pub(super) fn encode(&self, tok: &Tokenizer, expanded: &str) -> Vec<i32> {
        match &self.typed {
            None => tok.encode(expanded, true),
            Some(t) => {
                let (text, typed) = t.stand_ins.restore(expanded);
                tok.encode_around(&text, &typed)
            }
        }
    }

    /// The ids in front of the first `mark` of the data, as the whole prompt has them.
    pub(super) fn encode_until(&self, tok: &Tokenizer, mark: &str) -> Option<Vec<i32>> {
        let Some(segs) = &self.segments else {
            let text = self.to_expand();
            return text.find(mark).map(|at| self.encode(tok, &text[..at]));
        };
        let k = segs.iter().position(|s| s.text.contains(mark))?;
        let mut segs = segs[..=k].to_vec();
        let at = segs[k].text.find(mark)?;
        segs[k].text.truncate(at);
        Some(crate::model_text::encode_qwen4_segments(tok, &segs))
    }
}

fn messages(body: &JsonValue) -> &[JsonValue] {
    body.get("messages").and_then(JsonValue::as_array).unwrap_or(&[])
}

/// The data of a request body: its fields, and of the messages every field, a content list part by
/// part. Attachments are left out.
fn data_of(body: &JsonValue) -> Vec<&JsonValue> {
    fn fields(v: &JsonValue) -> &[(String, JsonValue)] {
        v.as_object().unwrap_or(&[])
    }
    let mut out: Vec<&JsonValue> = fields(body).iter().filter(|(k, _)| k != "messages").map(|(_, v)| v).collect();
    for (k, v) in messages(body).iter().flat_map(fields) {
        match v {
            JsonValue::Array(parts) if k == "content" => out.extend(parts.iter().filter(|p| !is_media_part(p))),
            _ => out.push(v),
        }
    }
    out
}

/// `f` over the parts [`data_of`] names, the arguments of tool calls as objects.
fn each_datum(body: &mut JsonValue, f: &mut impl FnMut(&mut JsonValue)) {
    let JsonValue::Object(fields) = body else { return };
    for (k, v) in fields {
        match v {
            JsonValue::Array(list) if k == "messages" => {
                for (k, v) in list.iter_mut().filter_map(|m| if let JsonValue::Object(o) = m { Some(o) } else { None }).flatten() {
                    match v {
                        JsonValue::Array(parts) if k == "content" => parts.iter_mut().filter(|p| !is_media_part(p)).for_each(&mut *f),
                        JsonValue::Array(calls) if k == "tool_calls" => {
                            for call in calls {
                                // (a call that has no such form is refused by the renderer)
                                if let Ok(c) = convert_tool_call(call) {
                                    *call = c;
                                }
                                f(call);
                            }
                        }
                        _ => f(v),
                    }
                }
            }
            _ => f(v),
        }
    }
}

/// `f` over each string of a value, the keys included.
fn each_string(v: &mut JsonValue, f: &mut impl FnMut(&mut String)) {
    match v {
        JsonValue::Str(s) => f(s),
        JsonValue::Array(a) => a.iter_mut().for_each(|v| each_string(v, f)),
        JsonValue::Object(o) => o.iter_mut().for_each(|(k, v)| {
            f(k);
            each_string(v, f);
        }),
        _ => {}
    }
}
