//! Reads the tool calls inside a reply, in each family's form.

use crate::core::tool_calls::CallEvent;
use crate::json::{parse_json, JsonValue};

use super::steps::{self, Act, Balance};
use super::{
    jesc, jstr, Cs, Delta, OutputParser, State, Ts,
};

impl OutputParser {
    /// One step of the parameter-block reader; `false`: it needs more text (or left the block).
    pub(super) fn tool_step(&mut self, d: &mut Delta, last: bool) -> bool {
        let s = steps::params(&self.tb, self.ts, last, &self.f.tool_close);
        if self.ts == Ts::Json {
            if s.act == Act::Object {
                self.json_call(d, s.n, s.cut);
            }
            return false;
        }
        let text = self.take_step(s);
        match s.act {
            Act::Abandon => {
                self.abandon_call(d);
                return false;
            }
            Act::Object => self.ts = Ts::Json,
            Act::Function => {
                if self.ts == Ts::After {
                    // a further call in the same block
                    if self.push_call(d) {
                        self.stopped = true;
                        self.tb.clear();
                        self.raw.clear();
                        self.state = State::Content;
                        return false;
                    }
                    self.stream.apply(CallEvent::CeOpen);
                    self.nparams = 0;
                }
                self.ts = Ts::Name;
            }
            Act::Name => {
                self.cur.name = text;
                self.ts = Ts::Body;
                self.send_header(d);
            }
            Act::Parameter => self.ts = Ts::PName,
            Act::ArgsEnd => {
                self.tool_args(d, if self.nparams > 0 { "}" } else { "{}" });
                self.ts = Ts::After;
            }
            Act::Key => {
                self.ptype = self.param_type(&self.cur.name, &text);
                self.vraw.clear();
                self.vemit = 0;
                let lead = format!(
                    "{}{}:{}",
                    if self.nparams > 0 { "," } else { "{" },
                    jstr(&text),
                    if self.ptype == "string" { "\"" } else { "" }
                );
                self.tool_args(d, &lead);
                self.nparams += 1;
                self.ts = Ts::Value;
            }
            Act::End => {
                self.vraw.push_str(&text);
                self.value_flush(d, true);
                self.ts = Ts::Body;
            }
            Act::Part => {
                self.vraw.push_str(&text);
                self.value_flush(d, false);
                return false;
            }
            Act::Close => {
                let rest = std::mem::take(&mut self.tb);
                self.end_block(d, rest);
                return false;
            }
            _ => return false,
        }
        true
    }

    /// Reads the call in the first `n` bytes of the block, a JSON object that ends at `cut` with its closing tag.
    fn json_call(&mut self, d: &mut Delta, n: usize, cut: usize) {
        let parsed = parse_json(self.tb[..n].trim()).ok().and_then(|j| {
            let name = j.get("name")?.as_str()?.trim().to_string();
            let args = match j.get("arguments").or_else(|| j.get("parameters")) {
                None | Some(JsonValue::Null) => "{}".to_string(),
                Some(a @ JsonValue::Object(_)) => a.dump(),
                // arguments written as a JSON string of an object
                Some(JsonValue::Str(s)) => match parse_json(s) {
                    Ok(a @ JsonValue::Object(_)) => a.dump(),
                    _ => return None,
                },
                Some(_) => return None,
            };
            (!name.is_empty()).then_some((name, args))
        });
        let Some((name, args)) = parsed else {
            return self.abandon_call(d);
        };
        self.cur.name = name;
        self.send_header(d);
        self.tool_args(d, &args);
        let rest = self.tb[cut..].to_string();
        self.end_block(d, rest);
    }

    // ---------------------------------------------------------------------- the call form
    // NAME{key:value,...}: the arguments are transcribed to JSON as they arrive. `cstack` holds
    // the open containers; a member's comma is written when the member starts (so a trailing
    // comma in the model's text leaves none in the JSON).

    fn call_begin_value(&mut self) {
        if let Some(filled) = self.cfilled.last_mut() {
            if *filled {
                self.csep = ",".into();
            }
            *filled = true;
        }
    }

    /// A bare value ended: its JSON text (JSON scalars as they are, anything else a string).
    fn call_scalar_text(&mut self) -> String {
        let v = std::mem::take(&mut self.vraw);
        let v = v.trim_matches([' ', '\n', '\r', '\t']);
        let mut json = matches!(
            parse_json(v),
            Ok(JsonValue::Int(_) | JsonValue::Float(_) | JsonValue::Bool(_) | JsonValue::Null)
        );
        // the tool's schema says string: 7 stays "7"
        if self.cstack.len() == 1 && self.ptype == "string" && !v.is_empty() {
            json = false;
        }
        if json {
            v.to_string()
        } else {
            jstr(v)
        }
    }

    /// The JSON text that closes what a cut call left open.
    pub(super) fn call_close_open(&mut self) -> String {
        let mut o = String::new();
        match self.cs {
            Cs::Str if self.str_streamed => {
                o.push_str(&jesc(&self.tb));
                o.push('"');
            }
            Cs::Str => {
                // a held (typed) string: as text
                let held = std::mem::take(&mut self.vraw) + &self.tb;
                o.push_str(&jstr(&held));
            }
            Cs::Scalar => {
                let more = self.tb.clone();
                self.vraw.push_str(&more);
                o.push_str(&self.call_scalar_text());
            }
            // a key without its value
            Cs::Value if self.cstack.last() == Some(&b'{') => o.push_str("null"),
            _ => {}
        }
        for c in self.cstack.iter().rev() {
            o.push(if *c == b'{' { '}' } else { ']' });
        }
        if self.cs == Cs::Name {
            o = "{}".into();
        }
        self.cstack.clear();
        self.cfilled.clear();
        self.csep.clear();
        self.cs = Cs::Name;
        o
    }

    fn call_pop(&mut self, d: &mut Delta) {
        let close = if self.cstack.pop() == Some(b'{') {
            "}"
        } else {
            "]"
        };
        self.tool_args(d, close);
        self.cfilled.pop();
        self.csep.clear();
        self.cs = if self.cstack.is_empty() {
            Cs::Close
        } else {
            Cs::Next
        };
    }

    /// A held string cast by the parameter's type; `None`: it does not cast and stays a string.
    fn call_cast(&self, held: &str) -> Option<String> {
        let t = held.trim_matches([' ', '\n', '\r', '\t']);
        let ty = self.ptype.as_str();
        if ty == "boolean" {
            match t.to_ascii_lowercase().as_str() {
                "true" | "1" => Some("true".to_string()),
                "false" | "0" => Some("false".to_string()),
                _ => None,
            }
        } else {
            match parse_json(t) {
                Ok(JsonValue::Int(i)) if ty == "integer" || ty == "number" => {
                    Some(i.to_string())
                }
                Ok(JsonValue::Float(f))
                    if ty == "integer" && f.fract() == 0.0 && f.abs() < 9e15 =>
                {
                    Some((f as i64).to_string())
                }
                Ok(j @ JsonValue::Float(_)) if ty == "number" => Some(j.dump()),
                Ok(j @ JsonValue::Object(_)) if ty == "object" => Some(j.dump()),
                Ok(j @ JsonValue::Array(_)) if ty == "array" => Some(j.dump()),
                Ok(JsonValue::Null) if ty == "null" => Some("null".to_string()),
                _ => None,
            }
        }
    }

    /// One step of the call-form reader; `false`: it needs more text (or left the block).
    pub(super) fn call_step(&mut self, d: &mut Delta, last: bool) -> bool {
        let in_array = self.cstack.last() == Some(&b'[');
        let s = steps::call(&self.tb, self.cs, in_array, last, (&self.f.str_open, &self.f.str_close), &self.f.tool_close);
        let text = self.take_step(s);
        let sep = if matches!(s.act, Act::Str | Act::Open | Act::Null | Act::Scalar) {
            if in_array {
                self.call_begin_value();
            }
            std::mem::take(&mut self.csep)
        } else {
            String::new()
        };
        match (s.act, self.cs) {
            (Act::Wait, _) => return false,
            (Act::Abandon, _) => {
                self.abandon_call(d);
                return false;
            }
            (Act::Skip, _) => {}
            (Act::Name, _) => {
                self.cur.name = text;
                self.send_header(d);
                self.tool_args(d, "{");
                self.cstack = vec![b'{'];
                self.cfilled = vec![false];
                self.csep.clear();
                self.cs = Cs::Key;
            }
            (Act::Key, _) => {
                self.call_begin_value();
                let lead = format!("{}{}:", std::mem::take(&mut self.csep), jstr(&text));
                self.tool_args(d, &lead);
                self.ptype = if self.cstack.len() == 1 {
                    self.param_type(&self.cur.name, &text)
                } else {
                    String::new()
                };
                self.cs = Cs::Value;
            }
            (Act::Pop, _) => self.call_pop(d),
            (Act::Str, _) => {
                self.vraw.clear();
                // a top-level string for a parameter the tool's schema types otherwise is held
                // and cast when it closes
                let hold =
                    self.cstack.len() == 1 && !self.ptype.is_empty() && self.ptype != "string";
                self.str_streamed = !hold;
                let lead = sep + if hold { "" } else { "\"" };
                self.tool_args(d, &lead);
                self.cs = Cs::Str;
            }
            (Act::Open, _) => {
                self.tool_args(d, &(sep + &text));
                self.cstack.push(text.as_bytes()[0]);
                self.cfilled.push(false);
                self.cs = if text == "{" { Cs::Key } else { Cs::Value };
            }
            (Act::Null, _) => {
                self.tool_args(d, &(sep + "null"));
                self.cs = Cs::Next;
            }
            (Act::Scalar, _) => {
                self.tool_args(d, &sep);
                self.vraw.clear();
                self.cs = Cs::Scalar;
            }
            (Act::Part | Act::End, Cs::Str) => {
                if self.str_streamed {
                    self.tool_args(d, &jesc(&text));
                } else {
                    self.vraw.push_str(&text);
                }
                if s.act == Act::Part {
                    return false;
                }
                if self.str_streamed {
                    self.tool_args(d, "\"");
                } else {
                    let held = std::mem::take(&mut self.vraw);
                    let json = self.call_cast(&held).unwrap_or_else(|| jstr(&held));
                    self.tool_args(d, &json);
                }
                self.cs = Cs::Next;
            }
            (Act::Part | Act::End, _) => {
                self.vraw.push_str(&text);
                if s.act == Act::Part {
                    return false;
                }
                let json = self.call_scalar_text();
                self.tool_args(d, &json);
                self.cs = Cs::Next;
            }
            (Act::Comma, _) => self.cs = if in_array { Cs::Value } else { Cs::Key },
            (Act::Close, _) => {
                let rest = std::mem::take(&mut self.tb);
                self.end_block(d, rest);
                return false;
            }
            _ => return false,
        }
        true
    }

    /// One step of the Mistral v15 `[TOOL_CALLS]NAME[ARGS]{...}` reader.
    pub(super) fn mistral_step(&mut self, d: &mut Delta, last: bool) -> bool {
        let (s, json) = steps::args(&self.tb, self.ts == Ts::Json, last, &self.f.tool_close, self.json);
        self.json = json;
        let text = self.take_step(s);
        match s.act {
            Act::Abandon => self.abandon_call(d),
            Act::Name => {
                self.cur.name = text;
                self.send_header(d);
                self.ts = Ts::Json;
                self.json = Balance::default();
                return true;
            }
            // (the header is out: a call without arguments)
            Act::NoArgs | Act::End => {
                self.tool_args(d, if s.act == Act::End { &text } else { "{}" });
                let rest = std::mem::take(&mut self.tb);
                self.end_block(d, rest);
            }
            Act::Part => self.tool_args(d, &text),
            _ => {}
        }
        false
    }

    /// The JSON-schema type the request's tool list gives parameter `param` of function `func`
    /// (empty: none).
    pub(super) fn param_type(&self, func: &str, param: &str) -> String {
        let Some(tools) = self.tools.as_ref().and_then(JsonValue::as_array) else {
            return String::new();
        };
        for t in tools {
            let f = t.get("function").unwrap_or(t);
            if f.get("name").and_then(JsonValue::as_str) != Some(func) {
                continue;
            }
            let ty = f
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(|p| p.get(param))
                .and_then(|p| p.get("type"));
            return match ty {
                Some(JsonValue::Str(s)) => s.clone(),
                Some(JsonValue::Array(a)) => a
                    .iter()
                    .filter_map(JsonValue::as_str)
                    .find(|s| *s != "null")
                    .unwrap_or("")
                    .to_string(),
                _ => String::new(),
            };
        }
        String::new()
    }
}
