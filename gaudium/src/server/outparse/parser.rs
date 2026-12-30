//! The reader's main loop: which part of a reply the text belongs to.

use crate::core::tool_calls::{CallEvent, CallStream};
use crate::json::{parse_json, JsonValue};
use crate::decisions::MbState;

use super::muse_glimmer;
use super::scan::Words;
use super::steps::{self, Balance};
use super::{
    jesc, jstr, random_call_id, trim_one_newline, ws_prefix_len, ws_suffix_start,
    CallStyle, Cs, Delta, OutputFormat, OutputParser, State, ToolCall, ToolDelta, Ts,
};

impl OutputParser {
    /// `reasoning_open`: the prompt ended inside the reasoning opening tag. `split_reasoning`
    /// false leaves reasoning in the content. `tools`: the request's tool list (argument types),
    /// `None` when the request has no tools (tool blocks are then plain content).
    pub fn new(
        reasoning_open: bool,
        split_reasoning: bool,
        tools: Option<JsonValue>,
        stops: Vec<String>,
        format: OutputFormat,
    ) -> Self {
        Self {
            stops: Words::new(stops),
            think_close: Words::new(vec![format.think_close.clone()]),
            tool_open: Words::new(vec![format.tool_open.clone()]),
            f: format,
            stop_buf: String::new(),
            matched_stop: String::new(),
            stopped: false,
            past_end: false,
            split: split_reasoning,
            tools_on: tools.is_some(),
            tools,
            state: if reasoning_open && split_reasoning {
                State::Reasoning
            } else {
                State::Content
            },
            buf: String::new(),
            ws_hold: String::new(),
            tool_ws: String::new(),
            at_reasoning_start: true,
            at_content_start: split_reasoning,
            content: String::new(),
            reasoning: String::new(),
            calls: Vec::new(),
            repaired: false,
            stream: CallStream::new(),
            ts: Ts::Open,
            tb: String::new(),
            raw: String::new(),
            cur: ToolCall::default(),
            nparams: 0,
            ptype: String::new(),
            vraw: String::new(),
            vemit: 0,
            cs: Cs::Name,
            cstack: Vec::new(),
            cfilled: Vec::new(),
            csep: String::new(),
            str_streamed: false,
            mb: Self::block_start(reasoning_open),
            mb_name: String::new(),
            mb_call: String::new(),
            mg_state: muse_glimmer::MgState::Header,
            json: Balance::default(),
        }
    }

    /// `ignore_eos`: an end of turn in the text does not end the reply. Stop strings do.
    pub fn read_past_end(&mut self) {
        self.past_end = true;
    }

    /// `parallel_tool_calls` false: stop after the first finished call.
    pub fn set_max_calls(&mut self, n: usize) {
        self.stream.set_limit(n as u64);
    }

    /// A stop string matched (or the call limit was reached): the caller ends generation.
    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// The last call was cut by the end of generation and closed by the parser ([`Self::finish`]),
    /// not finished by the model: its arguments may be incomplete.
    pub fn repaired(&self) -> bool {
        self.repaired
    }

    /// The stop string that matched (empty: none did).
    pub fn matched_stop(&self) -> &str {
        &self.matched_stop
    }

    pub fn content(&self) -> &str {
        &self.content
    }

    pub fn reasoning(&self) -> &str {
        &self.reasoning
    }

    pub fn tool_calls(&self) -> &[ToolCall] {
        &self.calls
    }

    /// The text routed so far leaves the reply inside its reasoning span (the thinking budget
    /// counts the tokens generated there). Text held back as a possible tag is not routed yet.
    pub fn in_reasoning(&self) -> bool {
        match self.f.style {
            CallStyle::Blocks => self.mb == MbState::MsThink,
            CallStyle::MuseGlimmer => self.mg_state == muse_glimmer::MgState::Reasoning,
            _ => self.state == State::Reasoning,
        }
    }

    pub fn feed(&mut self, text: &str) -> Delta {
        let mut d = Delta::default();
        if self.stopped {
            return d;
        }
        let pass;
        let mut hit = false;
        if self.stops.is_empty() {
            pass = text.to_string();
        } else {
            self.stop_buf.push_str(text);
            let found = self.stops.scan(&self.stop_buf);
            pass = self.stop_buf[..found.at].to_string();
            if let Some(k) = found.which {
                self.matched_stop = self.stops.word(k).to_string();
                self.stop_buf.clear();
                hit = true;
            } else {
                self.stop_buf.drain(..found.at);
            }
        }
        // a stop string ends generation, but the text before it is still routed
        self.route(&pass, &mut d, false);
        self.stopped |= hit;
        d
    }

    /// End of generation: flushes held-back text.
    pub fn finish(&mut self) -> Delta {
        let mut d = Delta::default();
        let rest = if self.stopped {
            String::new()
        } else {
            std::mem::take(&mut self.stop_buf)
        };
        self.stop_buf.clear();
        let was_stopped = std::mem::take(&mut self.stopped);
        self.route(&rest, &mut d, true);
        self.stopped |= was_stopped;
        d
    }

    fn emit_reasoning(&mut self, s: &str, d: &mut Delta) {
        let mut s = s;
        if self.at_reasoning_start {
            s = &s[ws_prefix_len(s)..];
            if s.is_empty() {
                return;
            }
            self.at_reasoning_start = false;
        }
        let joined = std::mem::take(&mut self.ws_hold) + s;
        let e = ws_suffix_start(&joined);
        self.ws_hold = joined[e..].to_string();
        d.reasoning.push_str(&joined[..e]);
        self.reasoning.push_str(&joined[..e]);
    }

    fn emit_content(&mut self, s: &str, d: &mut Delta) {
        let mut s = s;
        if self.at_content_start {
            s = &s[ws_prefix_len(s)..];
            if s.is_empty() {
                return;
            }
            self.at_content_start = false;
        }
        if self.tools_on {
            // hold trailing whitespace: it is dropped if a tool call follows
            let joined = std::mem::take(&mut self.ws_hold) + s;
            let e = ws_suffix_start(&joined);
            self.ws_hold = joined[e..].to_string();
            d.content.push_str(&joined[..e]);
            self.content.push_str(&joined[..e]);
        } else {
            d.content.push_str(s);
            self.content.push_str(s);
        }
    }

    fn route(&mut self, text: &str, d: &mut Delta, last: bool) {
        if self.f.style == CallStyle::Blocks {
            return self.route_blocks(text, d, last);
        }
        if self.f.style == CallStyle::MuseGlimmer {
            return self.route_muse_glimmer(text, d, last);
        }
        self.buf.push_str(text);
        loop {
            if self.stopped {
                // the call limit ended the generation
                self.buf.clear();
                return;
            }
            match self.state {
                State::Reasoning => {
                    let found = self.think_close.scan(&self.buf);
                    if found.which.is_some() {
                        let head = self.buf[..found.at].to_string();
                        self.emit_reasoning(&head, d);
                        self.ws_hold.clear();
                        self.buf.drain(..found.at + self.f.think_close.len());
                        self.state = State::Content;
                        self.at_content_start = true;
                        continue;
                    }
                    let cut = if last { self.buf.len() } else { found.at };
                    let head = self.buf[..cut].to_string();
                    self.emit_reasoning(&head, d);
                    self.buf.drain(..cut);
                    if last {
                        self.ws_hold.clear();
                    }
                    return;
                }
                State::Content => {
                    self.route_content(d, last);
                    if self.state == State::Content {
                        return;
                    }
                }
                State::Tool => {
                    let more = std::mem::take(&mut self.buf);
                    self.tb.push_str(&more);
                    self.raw.push_str(&more);
                    while self.state == State::Tool
                        && match self.f.style {
                            CallStyle::Call => self.call_step(d, last),
                            CallStyle::MistralArgs => self.mistral_step(d, last),
                            _ => self.tool_step(d, last),
                        }
                    {}
                    if self.state == State::Tool {
                        if !last {
                            return;
                        }
                        if !self.stream.is_streaming() {
                            // no complete name: the text is content
                            self.abandon_call(d);
                            continue;
                        }
                        // cut by the end of generation: keep the streamed call
                        self.close_call(d);
                        self.state = State::Content;
                    }
                }
            }
        }
    }

    fn route_content(&mut self, d: &mut Delta, last: bool) {
        if self.at_content_start && self.split {
            let k = ws_prefix_len(&self.buf);
            self.buf.drain(..k);
            if self.buf.is_empty() {
                return;
            }
            if self.buf.starts_with(self.f.think_open.as_str()) {
                self.buf.drain(..self.f.think_open.len());
                self.state = State::Reasoning;
                self.at_reasoning_start = true;
                return;
            }
            if !last
                && self.buf.len() < self.f.think_open.len()
                && self.f.think_open.starts_with(self.buf.as_str())
            {
                return;
            }
        }
        if !self.tools_on {
            let all = std::mem::take(&mut self.buf);
            self.emit_content(&all, d);
            return;
        }
        let found = self.tool_open.scan(&self.buf);
        if found.which.is_some() {
            let head = self.buf[..found.at].to_string();
            self.emit_content(&head, d);
            // whitespace before a call is dropped; the call form gives it back if the block is not a call
            self.tool_ws = if matches!(self.f.style, CallStyle::Call | CallStyle::MistralArgs) {
                std::mem::take(&mut self.ws_hold)
            } else {
                String::new()
            };
            self.ws_hold.clear();
            self.buf.drain(..found.at + self.f.tool_open.len());
            self.state = State::Tool;
            self.ts = Ts::Open;
            self.tb.clear();
            self.raw = self.f.tool_open.clone();
            self.cur = ToolCall::default();
            self.stream.apply(CallEvent::CeOpen);
            self.nparams = 0;
            self.cs = Cs::Name;
            self.cstack.clear();
            self.cfilled.clear();
            self.csep.clear();
            self.vraw.clear();
            self.json = Balance::default();
            return;
        }
        let cut = if last { self.buf.len() } else { found.at };
        let head = self.buf[..cut].to_string();
        self.emit_content(&head, d);
        self.buf.drain(..cut);
        if last && !self.ws_hold.is_empty() {
            let ws = std::mem::take(&mut self.ws_hold);
            d.content.push_str(&ws);
            self.content.push_str(&ws);
        }
    }

    // ------------------------------------------------------------------------- tool calls

    pub(super) fn send_header(&mut self, d: &mut Delta) {
        if !self.stream.apply(CallEvent::CeHeader) {
            return;
        }
        self.cur.id = random_call_id();
        d.push_tool_delta(ToolDelta {
            index: self.stream.index(),
            header: true,
            id: self.cur.id.clone(),
            name: self.cur.name.clone(),
            arguments: String::new(),
        });
    }

    pub(super) fn tool_args(&mut self, d: &mut Delta, s: &str) {
        // fragments go out only while the call's header is out
        if s.is_empty() || !self.stream.apply(CallEvent::CeFragment) {
            return;
        }
        self.cur.arguments.push_str(s);
        d.push_tool_delta(ToolDelta {
            index: self.stream.index(),
            arguments: s.to_string(),
            ..ToolDelta::default()
        });
    }

    /// Records the finished call; `true` when it reached the call limit.
    pub(super) fn push_call(&mut self, d: &mut Delta) -> bool {
        if self.stream.apply(CallEvent::CeFinish) {
            let call = std::mem::take(&mut self.cur);
            self.calls.push(call.clone());
            d.tool_calls.push(call);
        }
        self.stream.stopped()
    }

    pub(super) fn value_flush(&mut self, d: &mut Delta, closing: bool) {
        if self.ptype == "string" {
            if self.vraw.is_empty() {
                if closing {
                    self.tool_args(d, "\"");
                }
                return;
            }
            let start = usize::from(self.vraw.starts_with('\n'));
            let mut end = self.vraw.len();
            // closing: the template's newline; else: maybe it
            if end > start && self.vraw.ends_with('\n') {
                end -= 1;
            }
            self.vemit = self.vemit.max(start);
            if end > self.vemit {
                let piece = jesc(&self.vraw[self.vemit..end]);
                self.tool_args(d, &piece);
                self.vemit = end;
            }
            if closing {
                self.tool_args(d, "\"");
            }
            return;
        }
        if !closing {
            return;
        }
        let raw = trim_one_newline(&self.vraw).to_string();
        let ty = self.ptype.as_str();
        let text = match parse_json(&raw) {
            Ok(j)
                if matches!(
                    ty,
                    "" | "object" | "array" | "number" | "integer" | "boolean" | "null"
                ) =>
            {
                j.dump()
            }
            Ok(_) => jstr(&raw),
            Err(_) if ty == "boolean" && raw.eq_ignore_ascii_case("true") => "true".into(),
            Err(_) if ty == "boolean" && raw.eq_ignore_ascii_case("false") => "false".into(),
            Err(_) => jstr(&raw),
        };
        self.tool_args(d, &text);
    }

    /// Closes a call cut by the end of generation.
    fn close_call(&mut self, d: &mut Delta) {
        if self.f.style == CallStyle::Call {
            let tail = self.call_close_open();
            self.tool_args(d, &tail);
        } else if self.f.style == CallStyle::MistralArgs {
            let Balance { depth, in_str, esc } = std::mem::take(&mut self.json);
            if depth == 0 {
                self.tool_args(d, "{}");
            } else {
                let mut tail = String::new();
                if esc {
                    tail.push('\\');
                }
                if in_str {
                    tail.push('"');
                }
                for _ in 0..depth {
                    tail.push('}');
                }
                self.tool_args(d, &tail);
            }
        } else {
            if self.ts == Ts::Value {
                self.value_flush(d, true);
            }
            if matches!(self.ts, Ts::Body | Ts::Value | Ts::PName) {
                self.tool_args(d, if self.nparams > 0 { "}" } else { "{}" });
            }
        }
        let before = self.calls.len();
        if self.push_call(d) {
            self.stopped = true;
        }
        self.repaired = self.calls.len() > before;
        self.tb.clear();
        self.raw.clear();
        self.ts = Ts::Open;
    }

    /// The block is not a call: its text goes back to the content.
    pub(super) fn abandon_call(&mut self, d: &mut Delta) {
        let eaten = self.raw.len() - self.raw.len().min(self.tb.len());
        let consumed = std::mem::take(&mut self.tool_ws) + &self.raw[..eaten];
        d.content.push_str(&consumed);
        self.content.push_str(&consumed);
        self.buf = std::mem::take(&mut self.tb) + &self.buf;
        self.raw.clear();
        self.stream.apply(CallEvent::CeAbandon);
        self.state = State::Content;
        self.at_content_start = false;
    }

    /// The call is complete at its closing tag: back to content with the text after it.
    pub(super) fn end_block(&mut self, d: &mut Delta, rest: String) {
        let limit = self.push_call(d);
        self.raw.clear();
        self.tb.clear();
        self.ts = Ts::Open;
        self.cs = Cs::Name;
        self.state = State::Content;
        self.at_content_start = true;
        self.buf = rest;
        if limit {
            self.stopped = true;
        }
    }

    /// The text of a step, and then the step's bytes go.
    pub(super) fn take_step(&mut self, s: steps::Step) -> String {
        let text = self.tb[s.at..][..s.n].to_string();
        self.tb.drain(..s.cut);
        text
    }
}
