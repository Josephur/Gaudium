//! Muse Glimmer channel-scoped reasoning and ATEM XML-style tool-call parser.
//!
//! Assistant turns follow `<|start|>assistant` (from `add_generation_prompt`) with one or more
//! recipient-framed messages separated by `<|eom|>` and terminated by `<|eot|>`:
//! - ` to=self<|message|>...<|eom|>` -> `reasoning`
//! - ` to=commentary<|message|>...<|eom|>` -> `content`
//! - ` to=user<|message|>...<|eot|>` -> `content`
//! - ` to=<tool><|message|><atem:function_calls>...<|eom|>` -> tool call(s)
//!
//! String parameter values preserve leading/trailing whitespace verbatim per the model's chat
//! template; non-string parameters (numbers, booleans, null, arrays, objects) are parsed as JSON
//! according to the tool schema when available.

use super::{partial_suffix, CallStyle, Delta, OutputFormat, OutputParser};
use crate::core::tool_calls::{release_len, CallEvent};
use crate::json::{parse_json, quote_json};

pub(super) const START: &str = "<|start|>";
pub(super) const MESSAGE: &str = "<|message|>";
pub(super) const EOM: &str = "<|eom|>";
pub(super) const EOT: &str = "<|eot|>";

pub(super) const STOP_MARKERS: [&str; 5] = [
    EOT,
    "<|start|>user",
    "<|start|>system",
    "<|start|>developer",
    "<|start|>tool ",
];

const MARKERS: [&str; 4] = [START, MESSAGE, EOM, EOT];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MgState {
    /// Reading the message header between `<|start|>` (or prompt end) and `<|message|>`.
    Header,
    /// Streaming `to=self` private reasoning.
    Reasoning,
    /// Streaming `to=user` or `to=commentary` content.
    Content,
    /// Buffering a `to=<tool>` ATEM function-call body until `<|eom|>`/`<|eot|>`/EOF.
    Tool,
    /// Saw `<|eot|>` or another role's `<|start|>` header; ignore trailing tokens.
    Stopped,
}

/// Detects the Muse Glimmer chat template (`<|start|>assistant`, `<|message|>`, `<atem:function_calls>`).
pub(super) fn is_muse_glimmer_template(chat_template: &str) -> bool {
    chat_template.contains("<|start|>assistant")
        && chat_template.contains(MESSAGE)
        && chat_template.contains("<atem:function_calls>")
}

pub(super) fn muse_glimmer_format() -> OutputFormat {
    OutputFormat {
        think_open: "<|start|>assistant to=self<|message|>".into(),
        think_close: EOM.into(),
        tool_open: "<atem:function_calls>".into(),
        tool_close: "</atem:function_calls>".into(),
        style: CallStyle::MuseGlimmer,
        str_open: String::new(),
        str_close: String::new(),
    }
}

/// The header of a message to the user: a reply that starts after it has no private reasoning.
pub(super) const ANSWER_OPEN: &str = " to=user<|message|>";

pub(super) fn is_marker(text: &str) -> bool {
    !text.is_empty() && MARKERS.iter().any(|m| m.contains(text))
}

pub(super) fn forced_call_prefix(name: &str) -> String {
    if name.is_empty() {
        return String::new();
    }
    let esc = escape_attr(name);
    format!(" to={name}{MESSAGE}<atem:function_calls>\n<atem:invoke name=\"{esc}\">\n")
}

fn escape_attr(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn unescape_attr(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&#39;", "'")
        .replace("&quot;", "\"")
        .replace("&amp;", "&")
}

/// Parses recipient from header text like `" to=self"`, `"assistant to=user"`, or
/// `"assistant to=ns.tool"`. Returns `None` if this header belongs to a non-assistant role.
fn parse_recipient(header: &str) -> Option<String> {
    let trimmed = header.trim();
    if let Some(rest) = trimmed.strip_prefix("to=") {
        return Some(rest.trim().to_string());
    }
    if let Some(rest) = trimmed.strip_prefix("assistant") {
        let rest = rest.trim();
        if let Some(r) = rest.strip_prefix("to=") {
            return Some(r.trim().to_string());
        }
        return Some("user".to_string());
    }
    // Non-assistant role (`user`, `system`, `developer`, `tool ...`) stops the assistant turn.
    if trimmed.is_empty() {
        Some("user".to_string())
    } else {
        None
    }
}

/// Parses one or more `<atem:invoke name="...">...</atem:invoke>` blocks from `raw`.
fn parse_atem_invokes(raw: &str) -> Vec<(String, Vec<(String, String)>)> {
    const INV_OPEN: &str = "<atem:invoke";
    const INV_CLOSE: &str = "</atem:invoke>";
    const PARAM_OPEN: &str = "<atem:parameter";
    const PARAM_CLOSE: &str = "</atem:parameter>";

    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(rel) = raw[pos..].find(INV_OPEN) {
        let start = pos + rel + INV_OPEN.len();
        let Some(gt) = raw[start..].find('>') else {
            break;
        };
        let attrs = &raw[start..start + gt];
        let body_start = start + gt + 1;
        let body_end = raw[body_start..]
            .find(INV_CLOSE)
            .map(|i| body_start + i)
            .unwrap_or(raw.len());
        let body = &raw[body_start..body_end];
        pos = (body_end + INV_CLOSE.len()).min(raw.len());

        let Some(fn_name) = extract_name_attr(attrs) else {
            continue;
        };
        let mut params = Vec::new();
        let mut ppos = 0;
        while let Some(prel) = body[ppos..].find(PARAM_OPEN) {
            let pstart = ppos + prel + PARAM_OPEN.len();
            let Some(pgt) = body[pstart..].find('>') else {
                break;
            };
            let pattrs = &body[pstart..pstart + pgt];
            let vstart = pstart + pgt + 1;
            let vend = body[vstart..]
                .find(PARAM_CLOSE)
                .map(|i| vstart + i)
                .unwrap_or(body.len());
            let val = &body[vstart..vend];
            ppos = (vend + PARAM_CLOSE.len()).min(body.len());
            if let Some(pname) = extract_name_attr(pattrs) {
                params.push((pname, val.to_string()));
            }
        }
        out.push((fn_name, params));
    }
    out
}

fn extract_name_attr(attrs: &str) -> Option<String> {
    let idx = attrs.find("name=")?;
    let rest = &attrs[idx + 5..];
    let (quote, after) = if let Some(r) = rest.strip_prefix('"') {
        ('"', r)
    } else if let Some(r) = rest.strip_prefix('\'') {
        ('\'', r)
    } else {
        return None;
    };
    let end = after.find(quote)?;
    let name = unescape_attr(&after[..end]);
    (!name.is_empty()).then_some(name)
}

impl OutputParser {
    /// The reply starts inside a message to the user: a constrained JSON answer, or the rest of
    /// the message a prompt left open (`continue_final_message`).
    /// Waiting for a recipient header here would swallow the entire answer.
    pub(in crate::server) fn begin_answer(&mut self) {
        if self.f.style == CallStyle::MuseGlimmer {
            self.mg_state = MgState::Content;
        }
    }

    pub(super) fn route_muse_glimmer(&mut self, text: &str, d: &mut Delta, last: bool) {
        self.buf.push_str(text);
        loop {
            if self.stopped || self.mg_state == MgState::Stopped {
                self.buf.clear();
                return;
            }
            let hit = MARKERS
                .iter()
                .enumerate()
                .filter_map(|(idx, m)| self.buf.find(m).map(|p| (p, m.len(), idx)))
                .min_by_key(|(p, _, _)| *p);
            let Some((p, len, idx)) = hit else {
                let hold = if last {
                    0
                } else {
                    MARKERS
                        .iter()
                        .map(|m| partial_suffix(&self.buf, m))
                        .max()
                        .unwrap_or(0)
                };
                let cut = release_len(self.buf.len(), hold);
                if cut > 0 {
                    let chunk: String = self.buf.drain(..cut).collect();
                    self.mg_words(&chunk, d);
                }
                if last && self.mg_state == MgState::Tool {
                    self.mg_flush_tool(d, false);
                }
                return;
            };
            if p > 0 {
                let chunk: String = self.buf.drain(..p).collect();
                self.mg_words(&chunk, d);
            }
            self.buf.drain(..len);
            match idx {
                0 => {
                    // `<|start|>`
                    if self.mg_state == MgState::Tool {
                        self.mg_flush_tool(d, true);
                    }
                    self.mb_name.clear();
                    self.mg_state = MgState::Header;
                }
                1 => {
                    // `<|message|>`
                    let header = std::mem::take(&mut self.mb_name);
                    match parse_recipient(&header) {
                        // (another speaker's words, where the reply goes on past its end)
                        None if self.past_end => self.mg_state = MgState::Content,
                        None => {
                            self.mg_state = MgState::Stopped;
                            self.stopped = true;
                        }
                        Some(rec) if rec == "self" => {
                            self.mg_state = if self.split {
                                MgState::Reasoning
                            } else {
                                MgState::Content
                            };
                        }
                        Some(rec) if rec == "user" || rec == "commentary" => {
                            self.mg_state = MgState::Content;
                        }
                        Some(_tool_rec) => {
                            if self.tools_on {
                                self.mb_call.clear();
                                self.stream.apply(CallEvent::CeOpen);
                                self.mg_state = MgState::Tool;
                            } else {
                                self.mg_state = MgState::Content;
                            }
                        }
                    }
                }
                2 | 3 if idx == 2 || self.past_end => {
                    // `<|eom|>`
                    if self.mg_state == MgState::Tool {
                        self.mg_flush_tool(d, true);
                    }
                    self.mb_name.clear();
                    self.mg_state = MgState::Header;
                }
                _ => {
                    // `<|eot|>`
                    if self.mg_state == MgState::Tool {
                        self.mg_flush_tool(d, true);
                    }
                    self.mg_state = MgState::Stopped;
                    self.stopped = true;
                }
            }
        }
    }

    fn mg_words(&mut self, words: &str, d: &mut Delta) {
        match self.mg_state {
            MgState::Header => self.mb_name.push_str(words),
            MgState::Reasoning => {
                d.reasoning.push_str(words);
                self.reasoning.push_str(words);
            }
            MgState::Content => {
                d.content.push_str(words);
                self.content.push_str(words);
            }
            MgState::Tool => self.mb_call.push_str(words),
            MgState::Stopped => {}
        }
    }

    fn mg_flush_tool(&mut self, d: &mut Delta, ended: bool) {
        let raw = std::mem::take(&mut self.mb_call);
        let invokes = parse_atem_invokes(&raw);
        if invokes.is_empty() {
            self.stream.apply(CallEvent::CeAbandon);
            // Do not leak raw `<atem:...>` tags into content if truncated/malformed.
            if ended && !raw.contains("<atem:") {
                d.content.push_str(&raw);
                self.content.push_str(&raw);
            }
            return;
        }
        let mut first = true;
        for (fn_name, params) in invokes {
            if !first {
                self.stream.apply(CallEvent::CeOpen);
            }
            first = false;
            let mut args = String::from("{");
            for (i, (pname, pval)) in params.into_iter().enumerate() {
                if i > 0 {
                    args.push(',');
                }
                args.push_str(&quote_json(&pname));
                args.push(':');
                let ptype = self.param_type(&fn_name, &pname);
                if ptype == "string" {
                    args.push_str(&quote_json(&pval));
                } else if let Ok(j) = parse_json(pval.trim()) {
                    args.push_str(&j.dump());
                } else {
                    args.push_str(&quote_json(&pval));
                }
            }
            args.push('}');
            self.cur.name = fn_name;
            self.send_header(d);
            self.tool_args(d, &args);
            if self.push_call(d) {
                self.stopped = true;
                break;
            }
        }
        if !ended {
            self.repaired = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constrained_json_is_content_without_a_recipient_header() {
        let mut parser = OutputParser::new(false, true, None, vec![], muse_glimmer_format());
        parser.begin_answer();
        let mut emitted = String::new();
        for piece in [" ", "{", "}", "\n"] {
            emitted.push_str(&parser.feed(piece).content);
        }
        emitted.push_str(&parser.finish().content);
        assert_eq!(emitted, " {}\n");
        assert_eq!(parser.content(), emitted);
        assert!(parser.reasoning().is_empty());
        // the rest of a message the prompt left open goes on as content, up to its end
        let mut parser = OutputParser::new(false, true, None, vec![], muse_glimmer_format());
        parser.begin_answer();
        parser.feed(" Paris.<|eot|>");
        assert_eq!((parser.content(), parser.stopped()), (" Paris.", true));
    }

    #[test]
    fn a_reply_that_ignores_its_end_reads_on_behind_it() {
        let text = " to=self<|message|>Hm.<|eom|><|start|>assistant to=user<|message|>OK<|eot|><|start|>user<|message|>More?<|eot|><|start|>assistant to=user<|message|> Yes";
        for (past, content, stopped) in [(false, "OK", true), (true, "OKMore? Yes", false)] {
            for size in [1, 5, text.len()] {
                let mut p = OutputParser::new(false, true, None, vec![], muse_glimmer_format());
                if past {
                    p.read_past_end();
                }
                text.as_bytes().chunks(size).for_each(|c| drop(p.feed(std::str::from_utf8(c).unwrap())));
                p.finish();
                assert_eq!((p.reasoning(), p.content(), p.stopped()), ("Hm.", content, stopped), "{size}");
            }
        }
        // a stop string still ends it
        let mut p = OutputParser::new(false, true, None, vec!["More".into()], muse_glimmer_format());
        p.read_past_end();
        p.feed(text);
        assert_eq!((p.content(), p.stopped()), ("OK", true));
    }

    #[test]
    fn streams_reasoning_commentary_and_parallel_atem_tools() {
        let tpl = "<|start|>assistant to=self<|message|><atem:function_calls>";
        let (fmt, warn) = OutputFormat::detect(None, tpl);
        assert!(warn.is_none());
        assert_eq!(fmt.style, CallStyle::MuseGlimmer);

        let tools = parse_json(
            r#"[
                {"type":"function","function":{"name":"read_file","parameters":{
                    "type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}}
                }}},
                {"type":"function","function":{"name":"ns.search","parameters":{
                    "type":"object","properties":{"query":{"type":"string"},"tags":{"type":"array"}}
                }}}
            ]"#,
        )
        .unwrap();

        let mut p = OutputParser::new(false, true, Some(tools), Vec::new(), fmt);
        let stream = " to=self<|message|>Plan first.<|eom|>\
<|start|>assistant to=commentary<|message|>Checking files.<|eom|>\
<|start|>assistant to=read_file<|message|><atem:function_calls>\n\
<atem:invoke name=\"read_file\">\n\
<atem:parameter name=\"path\">  keep spaces \n</atem:parameter>\n\
<atem:parameter name=\"limit\">42</atem:parameter>\n\
</atem:invoke>\n</atem:function_calls><|eom|>\
<|start|>assistant to=ns.search<|message|><atem:function_calls>\n\
<atem:invoke name=\"ns.search\">\n\
<atem:parameter name=\"query\">hello</atem:parameter>\n\
<atem:parameter name=\"tags\">[\"a\",\"b\"]</atem:parameter>\n\
</atem:invoke>\n</atem:function_calls><|eot|>";

        for chunk in stream.as_bytes().chunks(3) {
            let s = std::str::from_utf8(chunk).unwrap();
            p.feed(s);
        }
        p.finish();

        assert_eq!(p.reasoning(), "Plan first.");
        assert_eq!(p.content(), "Checking files.");
        assert_eq!(p.tool_calls().len(), 2);
        assert_eq!(p.tool_calls()[0].name, "read_file");
        assert_eq!(
            p.tool_calls()[0].arguments,
            r#"{"path":"  keep spaces \n","limit":42}"#
        );
        assert_eq!(p.tool_calls()[1].name, "ns.search");
        assert_eq!(
            p.tool_calls()[1].arguments,
            r#"{"query":"hello","tags":["a","b"]}"#
        );
        assert!(p.stopped());
    }
}
