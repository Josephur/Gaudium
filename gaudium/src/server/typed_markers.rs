//! Control markers inside message data stay text.
//!
//! A chat template writes the markers that open and end a turn, a channel, a call or an
//! attachment, and the tokenizer reads each as one control token. The same characters in a
//! message, a tool result or a tool definition are text someone wrote: a source file that names
//! the marker, or a web page that tries to end its turn and open one of its own. Before the
//! template renders, each one is replaced by a private-use character the request does not hold.
//! After the attachments are written in, the characters come back and are encoded as ordinary
//! text.
//!
//! The markers of the reasoning and the calls a model writes itself stay what they are in the
//! assistant's own text, where a client sends them back and a template may read them. A template
//! that breaks a marker in message data keeps doing so.
//!
//! A request without a typed marker is rendered and encoded as it came. The Qwen4 protocol needs
//! none of this: it encodes message data without special tokens already.
use super::chat::{convert_tool_call, is_media_part, ChatPrompt};
use super::outparse::CallStyle;
use super::RegisteredModel;
use crate::json::JsonValue;
use crate::tokenizer::Tokenizer;
use std::collections::BTreeSet;
use std::ops::Range;

/// A text that is read as a control token, or by the server as an attachment's place.
struct Marker<'a> {
    text: &'a str,
    /// The place, begin or end of an attachment.
    media: bool,
    /// Part of the reasoning or the calls the model writes.
    own: bool,
}

/// The control markers of a loaded model.
pub(super) struct Markers<'a>(Vec<Marker<'a>>);

/// Where a string of the request stands.
#[derive(Clone, Copy, Default)]
struct Place {
    /// The assistant's text or reasoning.
    own: bool,
    /// A part of a content list, whose texts the template writes one behind the other.
    joined: bool,
}

/// How every control marker begins. The first character of one that is cut off gets a stand-in
/// too, so that what the template writes behind it cannot complete it.
const OPEN: &str = "<";

impl<'a> Markers<'a> {
    pub(super) fn of(m: &'a RegisteredModel) -> Self {
        let mut media: Vec<&str> = m.tokenizer.media_tokens().collect();
        if let Some(v) = &m.vision {
            let s = &v.spec;
            let ids = [s.image_token_id, s.video_token_id, s.vision_start_id, s.vision_end_id];
            media.extend(ids.iter().filter(|&&id| m.tokenizer.is_added(id)).map(|&id| m.tokenizer.token_piece(id)));
            // what the attachments' places are looked up by
            media.extend(s.placeholders());
        }
        if m.audio.is_some() {
            media.push(crate::audio::AUDIO_TOKEN);
        }
        let f = &m.format;
        // where the model writes typed message blocks, its markers are those of the turns
        let turns = matches!(f.style, CallStyle::Blocks | CallStyle::MuseGlimmer);
        let own = [&f.think_open, &f.think_close, &f.tool_open, &f.tool_close, &f.str_open, &f.str_close];
        let writes = |t: &str| own.iter().any(|w| w.contains(t));
        // an added token that is not special and that no template names is a word of the vocabulary
        let control = |t: &str, special: bool| special || writes(t) || m.chat.as_ref().is_some_and(|c| c.names(t));
        let all = m.tokenizer.added_tokens().filter(|t| control(&t.content, t.special)).map(|t| (t.content.as_str(), false));
        let mut all: Vec<_> = all.chain(media.into_iter().map(|t| (t, true))).filter(|(t, _)| !t.is_empty()).collect();
        // the longest first, as the tokenizer matches; of equal ones the attachment's
        all.sort_unstable_by(|(a, x), (b, y)| b.len().cmp(&a.len()).then(a.cmp(b)).then(y.cmp(x)));
        all.dedup_by_key(|t| t.0);
        Self(all.into_iter().map(|(text, media)| Marker { text, media, own: !media && !turns && writes(text) }).collect())
    }

    /// The markers that stand for attachments.
    #[cfg(test)]
    pub(super) fn media(&self) -> impl Iterator<Item = &str> {
        self.0.iter().filter(|m| m.media).map(|m| m.text)
    }

    /// The other markers, and whether the assistant's own text keeps each.
    #[cfg(test)]
    pub(super) fn control(&self) -> impl Iterator<Item = (&str, bool)> {
        self.0.iter().filter(|m| !m.media).map(|m| (m.text, m.own))
    }

    /// The markers in `s`, leftmost and longest first: where each is, and which.
    // TODO(rusty-bends-overhaul): the ranges are disjoint, in order, and hold one marker each; no
    // marker lies outside them.
    fn find<'s>(&'s self, s: &'s str) -> impl Iterator<Item = (Range<usize>, usize)> + 's {
        // by the first two characters: most of what opens with `<` is markup
        let mut starts = [[false; 256]; 2];
        for t in self.0.iter().map(|m| m.text.as_bytes()) {
            starts[0][usize::from(t[0])] = true;
            match t.get(1) {
                Some(&b) => starts[1][usize::from(b)] = true,
                None => starts[1] = [true; 256],
            }
        }
        let bytes = s.as_bytes();
        let mut at = 0;
        std::iter::from_fn(move || {
            while let Some(skip) = bytes[at..].iter().position(|&b| starts[0][usize::from(b)]) {
                at += skip;
                let rest = &bytes[at..];
                let may = rest.get(1).is_none_or(|&b| starts[1][usize::from(b)]);
                if let Some(k) = self.0.iter().position(|m| may && rest.starts_with(m.text.as_bytes())) {
                    let from = at;
                    at += self.0[k].text.len();
                    return Some((from..at, k));
                }
                at += 1;
            }
            None
        })
    }

    /// What of `s` gets a stand-in: the markers but those the template breaks itself (`broken`)
    /// and, in the assistant's own text, the model's own; and the [`OPEN`] of a cut-off marker
    /// where other text may follow it.
    // TODO(rusty-bends-overhaul): with the ranges as text, no control marker of `s`, or of `s` and
    // what the template writes behind it, is left but the model's own in its own text.
    fn cuts(&self, s: &str, place: Place, broken: &BTreeSet<usize>) -> Vec<(Range<usize>, usize)> {
        let mut out = Vec::new();
        let mut from = 0;
        let open = |from: usize, to: usize| {
            let at = from + s[from..to].rfind(OPEN)?;
            let cut_off = self.0.iter().any(|m| m.text.len() > to - at && m.text.starts_with(&s[at..to]));
            cut_off.then_some((at..at + OPEN.len(), self.0.len()))
        };
        for (at, k) in self.find(s) {
            if place.own && self.0[k].own {
                // a template may cut this one out, and join what is around it
                out.extend(open(from, at.start));
                from = at.end;
            } else if !broken.contains(&k) {
                from = at.end;
                out.push((at, k));
            }
        }
        if place.joined {
            out.extend(open(from, s.len()));
        }
        out
    }

    /// Which markers the data of a request body holds. A tool call's arguments come as JSON text,
    /// whose escapes can spell one.
    fn typed_in(&self, body: &JsonValue) -> BTreeSet<usize> {
        let (mut held, none) = (BTreeSet::new(), BTreeSet::new());
        let mut add = |v: &JsonValue, place: Place| strings(v, &mut |s| held.extend(self.cuts(s, place, &none).into_iter().map(|(_, k)| k)));
        data_of(body).into_iter().for_each(|(v, place)| add(v, place));
        for call in messages(body).iter().filter_map(|m| m.get("tool_calls").and_then(JsonValue::as_array)).flatten() {
            let f = call.get("function").unwrap_or(call);
            if f.get("arguments").and_then(JsonValue::as_str).is_some_and(|a| a.contains('\\')) {
                if let Ok(c) = convert_tool_call(call) {
                    add(&c, Place::default());
                }
            }
        }
        held
    }

    /// Those of `typed` that the template breaks where they stand in a message, and only those: a
    /// template that takes the text around a marker for something else has read it.
    fn broken(&self, typed: &BTreeSet<usize>, render: impl Fn(&JsonValue) -> Result<ChatPrompt, String>) -> BTreeSet<usize> {
        const AROUND: [&str; 2] = ["xqx", "yqy"];
        let str = |s: &str| JsonValue::Str(s.into());
        let breaks = |text: &str| {
            let message = vec![("role".into(), str("user")), ("content".into(), str(&AROUND.join(text)))];
            let body = vec![("messages".into(), JsonValue::Array(vec![JsonValue::Object(message)]))];
            let shown = render(&JsonValue::Object(body)).ok()?.text;
            let (_, rest) = shown.split_once(AROUND[0])?;
            Some(rest.split_once(AROUND[1])?.0 != text)
        };
        let turns = typed.iter().filter(|&&k| self.0.get(k).is_some_and(|m| !m.media));
        turns.copied().filter(|&k| breaks(self.0[k].text) == Some(true)).collect()
    }

    /// A raw prompt's ids. Its turns are the client's to write; it has no attachments, so a marker
    /// of one is text.
    pub(super) fn encode(&self, tok: &Tokenizer, text: &str) -> Vec<i32> {
        let typed: Vec<_> = self.find(text).filter(|&(_, k)| self.0[k].media).map(|(at, _)| at).collect();
        tok.encode_around(text, &typed)
    }

    /// Renders a request body with its typed markers out of the sight of the template and of the
    /// attachments' expansion.
    pub(super) fn render(&self, body: &JsonValue, render: impl Fn(&JsonValue) -> Result<ChatPrompt, String>) -> Result<ChatPrompt, String> {
        let typed = self.typed_in(body);
        let broken = self.broken(&typed, &render);
        if typed.is_subset(&broken) {
            return render(body);
        }
        let (hidden, stand_ins) = self.hide(body, &broken)?;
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
    fn hide(&self, body: &JsonValue, broken: &BTreeSet<usize>) -> Result<(JsonValue, StandIns), String> {
        let mut body = body.clone();
        let mut held = BTreeSet::new();
        each_datum(&mut body, &mut |v, _| each_string(v, &mut |s| held.extend(s.chars().filter(|c| PRIVATE.contains(c)))));
        let free: Vec<char> = PRIVATE.filter(|c| !held.contains(c)).take(self.0.len() + 1).collect();
        if free.len() <= self.0.len() {
            return Err("the request holds every private-use character".into());
        }
        let replace = |s: &mut String, place: Place| {
            let mut out = String::with_capacity(s.len());
            let mut done = 0;
            for (at, k) in self.cuts(s, place, broken) {
                out.push_str(&s[done..at.start]);
                out.push(free[k]);
                done = at.end;
            }
            if done > 0 {
                out.push_str(&s[done..]);
                *s = out;
            }
        };
        each_datum(&mut body, &mut |v, place| each_string(v, &mut |s| replace(s, place)));
        let texts = self.0.iter().map(|m| m.text).chain([OPEN]);
        Ok((body, StandIns(free.into_iter().zip(texts.map(String::from)).collect())))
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
            // (the stand-ins are in order)
            let stand_in = PRIVATE.contains(&c).then(|| self.0.binary_search_by_key(&c, |x| x.0).ok()).flatten();
            match stand_in.map(|k| &self.0[k]) {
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

/// The rendered prompt of a request whose data holds markers: its text with a stand-in for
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

    /// The prompt in front of the first `mark` of the data: its ids are those the whole prompt has there.
    pub(super) fn cut_at(mut self, mark: &str) -> Option<Self> {
        if let Some(segs) = &mut self.segments {
            let k = segs.iter().position(|s| s.text.contains(mark))?;
            segs.truncate(k + 1);
            let at = segs[k].text.find(mark)?;
            segs[k].text.truncate(at);
        } else {
            let text = self.typed.as_mut().map_or(&mut self.text, |t| &mut t.text);
            let at = text.find(mark)?;
            text.truncate(at);
        }
        Some(self)
    }
}

fn messages(body: &JsonValue) -> &[JsonValue] {
    body.get("messages").and_then(JsonValue::as_array).unwrap_or(&[])
}

/// Where the field `key` of a message stands; `parts` of its content list.
fn place_of(role: Option<&str>, key: &str, parts: usize) -> Place {
    Place { own: role == Some("assistant") && matches!(key, "content" | "reasoning" | "reasoning_content"), joined: parts > 1 }
}

fn role_of(message: &[(String, JsonValue)]) -> Option<&str> {
    message.iter().find(|(k, _)| k == "role").and_then(|(_, v)| v.as_str())
}

/// The data of a request body: its fields, and of the messages every field, a content list part by
/// part. Attachments are left out.
fn data_of(body: &JsonValue) -> Vec<(&JsonValue, Place)> {
    fn fields(v: &JsonValue) -> &[(String, JsonValue)] {
        v.as_object().unwrap_or(&[])
    }
    let mut out: Vec<_> = fields(body).iter().filter(|(k, _)| k != "messages").map(|(_, v)| (v, Place::default())).collect();
    for m in messages(body).iter().map(fields) {
        for (k, v) in m {
            match v {
                JsonValue::Array(parts) if k == "content" => {
                    let place = place_of(role_of(m), k, parts.len());
                    out.extend(parts.iter().filter(|p| !is_media_part(p)).map(|p| (p, place)));
                }
                _ => out.push((v, place_of(role_of(m), k, 1))),
            }
        }
    }
    out
}

/// `f` over the parts [`data_of`] names, the arguments of tool calls as objects.
fn each_datum(body: &mut JsonValue, f: &mut impl FnMut(&mut JsonValue, Place)) {
    let JsonValue::Object(fields) = body else { return };
    for (k, v) in fields {
        let JsonValue::Array(list) = v else {
            f(v, Place::default());
            continue;
        };
        if k != "messages" {
            f(v, Place::default());
            continue;
        }
        for m in list {
            let JsonValue::Object(m) = m else { continue };
            let role = role_of(m).map(String::from);
            for (k, v) in m {
                match v {
                    JsonValue::Array(parts) if k == "content" => {
                        let place = place_of(role.as_deref(), k, parts.len());
                        parts.iter_mut().filter(|p| !is_media_part(p)).for_each(|p| f(p, place));
                    }
                    JsonValue::Array(calls) if k == "tool_calls" => {
                        for call in calls {
                            // (a call that has no such form is refused by the renderer)
                            if let Ok(c) = convert_tool_call(call) {
                                *call = c;
                            }
                            f(call, Place::default());
                        }
                    }
                    _ => f(v, place_of(role.as_deref(), k, 1)),
                }
            }
        }
    }
}

/// `f` over each string of a value, the keys included.
fn strings(v: &JsonValue, f: &mut impl FnMut(&str)) {
    match v {
        JsonValue::Str(s) => f(s),
        JsonValue::Array(a) => a.iter().for_each(|v| strings(v, f)),
        JsonValue::Object(o) => o.iter().for_each(|(k, v)| {
            f(k);
            strings(v, f);
        }),
        _ => {}
    }
}

/// [`strings`], to change them.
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
