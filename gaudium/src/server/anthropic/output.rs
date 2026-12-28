//! Messages API output [`Builder`]: accumulates parser deltas into content blocks and
//! emits matching SSE events and non-streaming message JSON.

use super::super::outparse::Delta;
use super::super::readout::jq;
use super::{obj, s, server_tool_use_id, sse, thinking_signature, tool_use_id, usage_json};
use crate::core::tool_calls::{BlockKind, BlockTrack};
use crate::json::{parse_json, JsonValue};

enum Block {
    Thinking {
        text: String,
        signature: String,
    },
    Text(String),
    Tool {
        id: String,
        name: String,
        input: String,
        /// The MCP server of a call the server runs itself (`mcp_tool_use`).
        server: Option<String>,
    },
    /// The result of a call the server ran itself (`mcp_tool_result`); `content`: its text
    /// blocks as JSON.
    ToolResult {
        id: String,
        is_error: bool,
        content: String,
    },
}

impl Block {
    fn json(&self) -> String {
        match self {
            Block::Thinking { text, signature } => format!(
                "{{\"type\":\"thinking\",\"thinking\":{},\"signature\":{}}}",
                jq(text),
                jq(signature)
            ),
            Block::Text(t) => format!("{{\"type\":\"text\",\"text\":{}}}", jq(t)),
            Block::Tool {
                id,
                name,
                input,
                server: None,
            } => format!(
                "{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{input}}}",
                jq(id),
                jq(name)
            ),
            Block::Tool {
                id,
                name,
                input,
                server: Some(server),
            } => format!(
                "{{\"type\":\"mcp_tool_use\",\"id\":{},\"name\":{},\"server_name\":{},\"input\":{input}}}",
                jq(id),
                jq(name),
                jq(server)
            ),
            Block::ToolResult {
                id,
                is_error,
                content,
            } => format!(
                "{{\"type\":\"mcp_tool_result\",\"tool_use_id\":{},\"is_error\":{is_error},\"content\":{content}}}",
                jq(id)
            ),
        }
    }
}

/// Content blocks from parser deltas, in arrival order: thinking, text, tool_use; a kind change
/// closes the open block. Each [`Builder::feed`] returns the events it produced (ignored when
/// not streaming).
pub struct Builder {
    show: bool,
    blocks: Vec<Block>,
    track: BlockTrack,
    /// The open thinking or text block's text; the open tool block's input JSON text.
    buf: String,
    /// The tools the server runs itself: `(name the model sees, server name, tool name)`.
    server_tools: Vec<(String, String, String)>,
}

impl Builder {
    pub fn new(show_thinking: bool) -> Self {
        Self {
            show: show_thinking,
            blocks: Vec::new(),
            track: BlockTrack::new(),
            buf: String::new(),
            server_tools: Vec::new(),
        }
    }

    /// A builder whose calls of these tools (`(name the model sees, server name, tool name)`)
    /// are `mcp_tool_use` blocks.
    pub fn with_server_tools(mut self, labels: Vec<(String, String, String)>) -> Self {
        self.server_tools = labels;
        self
    }

    /// The block id of a call (what a later request sends back as its `tool_use_id`).
    pub fn call_block_id(&self, call_id: &str, name: &str) -> String {
        if self.server_tools.iter().any(|l| l.0 == name) {
            server_tool_use_id(call_id)
        } else {
            tool_use_id(call_id)
        }
    }

    /// Adds the result of a call the server ran (`mcp_tool_result`, after its use block);
    /// returns its events.
    pub fn push_result(&mut self, tool_use_id: &str, is_error: bool, texts: &[String]) -> String {
        let content = JsonValue::Array(
            texts
                .iter()
                .map(|t| obj(vec![("type", s("text")), ("text", s(t))]))
                .collect(),
        )
        .dump();
        let mut out = self.open(
            BlockKind::BkTool,
            Block::ToolResult {
                id: tool_use_id.to_string(),
                is_error,
                content,
            },
        );
        out.push_str(&self.close());
        out
    }

    pub fn message_start(id: &str, model: &str, input_tokens: u64) -> String {
        sse(
            "message_start",
            &format!(
                "{{\"type\":\"message_start\",\"message\":{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\
                 \"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{}}}}}",
                jq(id),
                jq(model),
                usage_json(input_tokens, 0)
            ),
        )
    }

    fn index(&self) -> usize {
        self.blocks.len().saturating_sub(1)
    }

    fn open(&mut self, kind: BlockKind, block: Block) -> String {
        let mut out = self.close();
        let start = block.json();
        self.blocks.push(block);
        self.track.opened(kind);
        self.buf.clear();
        out.push_str(&sse(
            "content_block_start",
            &format!(
                "{{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{start}}}",
                self.index()
            ),
        ));
        out
    }

    fn delta(&self, body: &str) -> String {
        sse(
            "content_block_delta",
            &format!(
                "{{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{body}}}",
                self.index()
            ),
        )
    }

    /// Closes the open block (its final content is recorded; a stop event is owed once).
    pub fn close(&mut self) -> String {
        if !self.track.close() {
            return String::new();
        }
        let mut out = String::new();
        let idx = self.index();
        let buf = std::mem::take(&mut self.buf);
        match self.blocks.last_mut() {
            Some(Block::Thinking { text, signature }) => {
                *signature = thinking_signature(&buf);
                if self.show {
                    *text = buf;
                }
                let sig = format!(
                    "{{\"type\":\"signature_delta\",\"signature\":{}}}",
                    jq(signature)
                );
                out.push_str(&sse(
                    "content_block_delta",
                    &format!(
                        "{{\"type\":\"content_block_delta\",\"index\":{idx},\"delta\":{sig}}}"
                    ),
                ));
            }
            Some(Block::Text(text)) => *text = buf,
            Some(Block::ToolResult { .. }) => {}
            Some(Block::Tool { input, .. }) => {
                // the streamed text is the call's arguments: a JSON object, or nothing
                *input = match parse_json(&buf) {
                    Ok(v @ JsonValue::Object(_)) => v.dump(),
                    _ => "{}".into(),
                };
            }
            None => {}
        }
        out.push_str(&sse(
            "content_block_stop",
            &format!("{{\"type\":\"content_block_stop\",\"index\":{idx}}}"),
        ));
        out
    }

    pub fn feed(&mut self, d: &Delta) -> String {
        let mut out = String::new();
        if !d.reasoning.is_empty() {
            if self.track.must_open(BlockKind::BkThinking) {
                out.push_str(&self.open(
                    BlockKind::BkThinking,
                    Block::Thinking {
                        text: String::new(),
                        signature: String::new(),
                    },
                ));
            }
            self.buf.push_str(&d.reasoning);
            if self.show {
                out.push_str(&self.delta(&format!(
                    "{{\"type\":\"thinking_delta\",\"thinking\":{}}}",
                    jq(&d.reasoning)
                )));
            }
        }
        if !d.content.is_empty() {
            if self.track.must_open(BlockKind::BkText) {
                out.push_str(&self.open(BlockKind::BkText, Block::Text(String::new())));
            }
            self.buf.push_str(&d.content);
            out.push_str(&self.delta(&format!(
                "{{\"type\":\"text_delta\",\"text\":{}}}",
                jq(&d.content)
            )));
        }
        for td in &d.tool_deltas {
            // a header starts the call's own block
            if td.header && self.track.must_open(BlockKind::BkTool) {
                let label = self.server_tools.iter().find(|l| l.0 == td.name);
                let block = Block::Tool {
                    id: self.call_block_id(&td.id, &td.name),
                    name: label.map_or_else(|| td.name.clone(), |l| l.2.clone()),
                    input: "{}".into(),
                    server: label.map(|l| l.1.clone()),
                };
                out.push_str(&self.open(BlockKind::BkTool, block));
            }
            if self.track.open() != BlockKind::BkTool || td.arguments.is_empty() {
                continue;
            }
            self.buf.push_str(&td.arguments);
            out.push_str(&self.delta(&format!(
                "{{\"type\":\"input_json_delta\",\"partial_json\":{}}}",
                jq(&td.arguments)
            )));
        }
        out
    }

    /// Closes the open block, then `message_delta` (stop reason, stop sequence, usage and
    /// `extra` fields as `,"key":value` text) and `message_stop`.
    pub fn finish(
        &mut self,
        stop_reason: &str,
        stop_sequence: &str,
        usage: &str,
        extra: &str,
    ) -> String {
        let mut out = self.close();
        let seq = if stop_sequence.is_empty() {
            "null".to_string()
        } else {
            jq(stop_sequence)
        };
        out.push_str(&sse(
            "message_delta",
            &format!(
                "{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":{},\"stop_sequence\":{seq}}},\"usage\":{usage}{extra}}}",
                jq(stop_reason)
            ),
        ));
        out.push_str(&sse("message_stop", "{\"type\":\"message_stop\"}"));
        out
    }

    /// The whole message (after [`Builder::close`]).
    pub fn message(
        &self,
        id: &str,
        model: &str,
        stop_reason: &str,
        stop_sequence: &str,
        usage: &str,
        extra: &str,
    ) -> String {
        let seq = if stop_sequence.is_empty() {
            "null".to_string()
        } else {
            jq(stop_sequence)
        };
        let blocks: Vec<String> = self.blocks.iter().map(Block::json).collect();
        format!(
            "{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[{}],\
             \"stop_reason\":{},\"stop_sequence\":{seq},\"usage\":{usage}{extra}}}",
            jq(id),
            jq(model),
            blocks.join(","),
            jq(stop_reason)
        )
    }
}
