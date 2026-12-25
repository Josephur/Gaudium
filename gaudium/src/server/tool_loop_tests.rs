//! The Messages MCP connector over real sockets: a request goes through the server's HTTP
//! handler, the tool loop and the scripted engine, and its MCP calls go through the MCP proxy's
//! rules to a throwaway MCP server on a loopback port (Streamable HTTP, JSON and event-stream
//! answers, a session id). Nothing leaves the machine.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

use super::*;

const TOKEN: &str = "tok-SECRET-123";

/// One request the MCP server received: method, headers (lower-case names) and body.
#[derive(Debug, Clone)]
struct Seen {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: String,
}

impl Seen {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|h| h.0 == name)
            .map(|h| h.1.as_str())
    }
    fn rpc(&self) -> String {
        json::parse_json(&self.body)
            .ok()
            .and_then(|v| {
                v.get("method")
                    .and_then(JsonValue::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_default()
    }
}

fn read_request(s: &mut TcpStream) -> Option<Seen> {
    let mut buf = Vec::new();
    let end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        let mut b = [0u8; 4096];
        match s.read(&mut b) {
            Ok(0) | Err(_) => return None,
            Ok(n) => buf.extend_from_slice(&b[..n]),
        }
    };
    let head = String::from_utf8_lossy(&buf[..end]).into_owned();
    let mut lines = head.lines();
    let mut first = lines.next()?.split(' ');
    let method = first.next()?.to_string();
    let path = first.next().unwrap_or("").to_string();
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    let len: usize = headers
        .iter()
        .find(|h| h.0 == "content-length")
        .and_then(|h| h.1.parse().ok())
        .unwrap_or(0);
    let mut body = buf[end..].to_vec();
    while body.len() < len {
        let mut b = [0u8; 4096];
        match s.read(&mut b) {
            Ok(0) | Err(_) => break,
            Ok(n) => body.extend_from_slice(&b[..n]),
        }
    }
    Some(Seen {
        method,
        path,
        headers,
        body: String::from_utf8_lossy(&body).into_owned(),
    })
}

/// A small MCP server: `initialize` (JSON, assigns a session), `tools/list` (JSON, two pages;
/// each page takes [`SLOW_LIST_MS`] on the path `/slow-list`), `tools/call` (an event stream
/// with a notification before the answer).
struct McpServer {
    port: u16,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl McpServer {
    fn start() -> McpServer {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        thread::spawn(move || {
            for tcp in l.incoming() {
                let Ok(mut s) = tcp else { break };
                let Some(req) = read_request(&mut s) else {
                    continue;
                };
                log.lock().unwrap().push(req.clone());
                answer(&req, &mut s);
            }
        });
        McpServer { port, seen }
    }

    fn url(&self) -> String {
        format!("http://127.0.0.1:{}/mcp", self.port)
    }

    fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

/// How long one page of the tool list takes on the path `/slow-list`.
const SLOW_LIST_MS: u64 = 400;

fn answer(req: &Seen, s: &mut TcpStream) {
    let json_reply = |s: &mut TcpStream, extra: &str, body: &str| {
        let _ = write!(
            s,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
    };
    if req.method == "DELETE" {
        let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
        return;
    }
    let v = json::parse_json(&req.body).unwrap();
    let id = v.get("id").map(|i| i.dump()).unwrap_or_default();
    match req.rpc().as_str() {
        "initialize" => json_reply(
            s,
            "Mcp-Session-Id: sess-1\r\n",
            &format!(
                r#"{{"jsonrpc":"2.0","id":{id},"result":{{"protocolVersion":"2025-06-18","capabilities":{{"tools":{{}}}},"serverInfo":{{"name":"clock","version":"1"}}}}}}"#
            ),
        ),
        "notifications/initialized" => {
            let _ = write!(s, "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n");
        }
        "tools/list" => {
            if req.path == "/slow-list" {
                thread::sleep(std::time::Duration::from_millis(SLOW_LIST_MS));
            }
            let second = v.get("params").and_then(|p| p.get("cursor")).is_some();
            let body = if second {
                format!(
                    r#"{{"jsonrpc":"2.0","id":{id},"result":{{"tools":[{{"name":"hidden","description":"Not offered.","inputSchema":{{"type":"object","properties":{{}}}}}}]}}}}"#
                )
            } else {
                format!(
                    r#"{{"jsonrpc":"2.0","id":{id},"result":{{"tools":[{{"name":"get_time","description":"The time.","inputSchema":{{"type":"object","properties":{{"zone":{{"type":"string"}}}}}}}}],"nextCursor":"p2"}}}}"#
                )
            };
            json_reply(s, "", &body);
        }
        "tools/call" => {
            let zone = v
                .get("params")
                .and_then(|p| p.get("arguments"))
                .and_then(|a| a.get("zone"))
                .and_then(JsonValue::as_str)
                .unwrap_or("?")
                .to_string();
            // a slow tool: the answer comes after a while
            if zone == "SLOW" {
                thread::sleep(std::time::Duration::from_millis(200));
            }
            if zone == "VERYSLOW" {
                thread::sleep(std::time::Duration::from_millis(1500));
            }
            let body = format!(
                "event: message\ndata: {{\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{{}}}}\n\n\
                 event: message\ndata: {{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"12:00 in {zone}\"}}],\"isError\":false}}}}\n\n"
            );
            // the stream stays open after the answer: the client stops reading at the answer
            let _ = write!(
                s,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{body}\r\n",
                body.len()
            );
            let _ = s.flush();
            thread::sleep(std::time::Duration::from_millis(300));
            let _ = write!(s, "0\r\n\r\n");
        }
        _ => {
            let _ = write!(s, "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n");
        }
    }
}

/// The harness with an MCP proxy that may reach this machine's loopback address.
fn harness_with_proxy(allow_private: &str) -> Harness {
    let mut h = harness();
    let opts = ProxyOptions {
        enabled: true,
        allow_private: vec![allow_private.to_string()],
        // the harness's requests name the host `test`
        server_names: vec!["test".to_string()],
        ..ProxyOptions::default()
    };
    Arc::get_mut(&mut h.state)
        .expect("the harness's only handle")
        .proxy = proxy::McpProxy::new(&opts, false).unwrap();
    h
}

fn servers(url: &str) -> String {
    format!(
        r#""mcp_servers":[{{"type":"url","url":"{url}","name":"clock","authorization_token":"{TOKEN}"}}]"#
    )
}

const ROUND_CALL: &str = "Need the time.\n</think>\n\nChecking.\n\n<tool_call>\n<function=mcp__clock__get_time>\n<parameter=zone>\nUTC\n</parameter>\n</function>\n</tool_call>";
const ROUND_END: &str = "Got it.\n</think>\n\nIt is 12:00 in UTC.";

fn kinds(blocks: &[JsonValue]) -> Vec<String> {
    blocks.iter().map(|b| s(b, &["type"]).to_string()).collect()
}

#[test]
fn named_mcp_choice_uses_the_discovered_tool_only_in_the_first_round() {
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    let body = format!(
        r#"{{"max_tokens":256,{},"thinking":{{"type":"disabled"}},
            "tool_choice":{{"type":"tool","name":"mcp__clock__get_time"}},
            "messages":[{{"role":"user","content":"What time is it?"}}]}}"#,
        servers(&mcp.url())
    );
    let (status, text) = h.post("/v1/messages/count_tokens", &body);
    assert_eq!(status, 200, "{text}");
    assert!(tools_lists(&mcp) > 0 && tools_calls(&mcp).is_empty());

    h.script("<parameter=zone>\nUTC\n</parameter>\n</function>\n</tool_call>");
    h.script("It is 12:00 in UTC.");
    let (status, text) = h.post("/v1/messages", &body);
    assert_eq!(status, 200, "{text}");
    let reply = json::parse_json(&text).unwrap();
    let blocks = at(&reply, &["content"]).as_array().unwrap();
    assert_eq!(kinds(blocks), ["mcp_tool_use", "mcp_tool_result", "text"]);
    assert_eq!(s(&blocks[0], &["name"]), "get_time");
    assert_eq!(s(&blocks[0], &["server_name"]), "clock");
    assert_eq!(s(&blocks[2], &["text"]), "It is 12:00 in UTC.");
    assert_eq!(tools_calls(&mcp).len(), 1);
    let prompts = h.prompts.lock().unwrap();
    assert_eq!(prompts.len(), 2);
    let prefix = "<tool_call>\n<function=mcp__clock__get_time>\n";
    assert!(prompts[0].ends_with(prefix), "{}", prompts[0]);
    assert!(!prompts[1].ends_with(prefix));
}

#[test]
fn named_mcp_choice_requires_an_offered_definition() {
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    for (name, tools, listed) in [
        ("mcp__unknown__get_time", "", false),
        ("mcp__clock__", "", false),
        ("mcp__clock__get.time", "", false),
        ("mcp__clock__missing", "", true),
        (
            "mcp__clock__missing",
            r#""tools":[{"name":"client"}],"#,
            true,
        ),
        (
            "mcp__clock__get_time",
            r#""tools":[{"type":"mcp_toolset","mcp_server_name":"clock","configs":{"get_time":{"enabled":false}}}],"#,
            true,
        ),
        (
            "mcp__clock__get_time",
            r#""tools":[{"type":"mcp_toolset","mcp_server_name":"clock","configs":{"get_time":{"defer_loading":true}}}],"#,
            true,
        ),
    ] {
        let before = tools_lists(&mcp);
        let body = format!(
            r#"{{"max_tokens":128,{},{}"tool_choice":{{"type":"tool","name":"{name}"}},
                "messages":[{{"role":"user","content":"Time?"}}]}}"#,
            servers(&mcp.url()),
            tools
        );
        let (status, text) = h.post("/v1/messages", &body);
        assert_eq!(status, 400, "{name}: {text}");
        assert!(text.contains("tool_choice"), "{name}: {text}");
        assert_eq!(tools_lists(&mcp) > before, listed, "{name}: {text}");
    }
    assert!(h.prompts.lock().unwrap().is_empty());
    assert!(tools_calls(&mcp).is_empty());
}

#[test]
fn dfusion_keeps_one_admission_across_all_server_tool_rounds() {
    let mcp = McpServer::start();
    let (h, dir) = with_dfusion(harness_with_proxy("127.0.0.1"));
    let path = "/gaudium/dfusion";
    assert_eq!(h.post(path, r#"{"action":"modes","value":"paused"}"#).0, 200);
    let turn = h.state.turns.acquire(0, || Some(0), TurnLimits::default);
    h.script(ROUND_CALL);
    h.script(ROUND_END);
    let mut client = send_raw(
        &h.state,
        "/v1/messages",
        &format!(
            r#"{{"max_tokens":256,{},"gaudium_dfusion":true,"messages":[{{"role":"user","content":"Time?"}}]}}"#,
            servers(&mcp.url())
        ),
    );
    await_recipe_case("the first round should wait for the card", || {
        h.state.slot.lock().unwrap().waiting[0] != 0
    });
    assert_eq!(h.post(path, r#"{"action":"modes","value":"idle"}"#).0, 200);
    drop(turn);
    let mut raw = Vec::new();
    client.read_to_end(&mut raw).unwrap();
    let (status, _, reply) = split_response(&raw);
    assert_eq!(status, 200, "{reply}");
    let reply = json::parse_json(&reply).unwrap();
    assert_eq!(at(&reply, &["gaudium_tool_loop", "rounds"]).as_u64(), Some(2));
    let stats = json::parse_json(&h.get(path).1).unwrap();
    for field in ["buffer", "steps", "dropped"] {
        assert_eq!(at(&stats, &["state", field]).as_u64(), Some(0), "{field}");
    }
    drop(h);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn mcp_servers_run_server_side_and_the_reply_goes_on() {
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    h.script(ROUND_CALL);
    h.script(ROUND_END);
    let before = h.prompts.lock().unwrap().len();
    let (status, text) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"model":"any","max_tokens":256,{},"tools":[{{"type":"mcp_toolset","mcp_server_name":"clock","configs":{{"hidden":{{"enabled":false}}}}}}],"messages":[{{"role":"user","content":"What time is it?"}}]}}"#,
            servers(&mcp.url())
        ),
    );
    assert_eq!(status, 200, "{text}");
    assert!(!text.contains(TOKEN), "{text}");
    let r = json::parse_json(&text).unwrap();
    let blocks = at(&r, &["content"]).as_array().unwrap();
    assert_eq!(
        kinds(blocks),
        [
            "thinking",
            "text",
            "mcp_tool_use",
            "mcp_tool_result",
            "thinking",
            "text"
        ]
    );
    let use_ = &blocks[2];
    assert_eq!(
        (s(use_, &["name"]), s(use_, &["server_name"])),
        ("get_time", "clock")
    );
    assert!(s(use_, &["id"]).starts_with("mcptoolu_"));
    assert_eq!(at(use_, &["input"]).dump(), r#"{"zone":"UTC"}"#);
    let res = &blocks[3];
    assert_eq!(s(res, &["tool_use_id"]), s(use_, &["id"]));
    assert_eq!(at(res, &["is_error"]).as_bool(), Some(false));
    assert_eq!(s(res, &["content", "0", "text"]), "12:00 in UTC");
    assert_eq!(s(&blocks[5], &["text"]), "It is 12:00 in UTC.");
    assert_eq!(s(&r, &["stop_reason"]), "end_turn");
    assert_eq!(at(&r, &["gaudium_tool_loop", "rounds"]).as_u64(), Some(2));

    // two rounds on the card; the second saw the tools and the result
    let prompts = h.prompts.lock().unwrap()[before..].to_vec();
    assert_eq!(prompts.len(), 2);
    assert!(
        prompts[0].contains("mcp__clock__get_time"),
        "{}",
        prompts[0]
    );
    assert!(!prompts[0].contains("mcp__clock__hidden"), "{}", prompts[0]);
    assert!(
        prompts[1].contains("<tool_response>\n12:00 in UTC\n</tool_response>"),
        "{}",
        prompts[1]
    );

    // the server saw the handshake, the session, the protocol version and the bearer token
    let seen = mcp.seen();
    let rpcs: Vec<String> = seen.iter().map(Seen::rpc).collect();
    assert_eq!(
        &rpcs[..5],
        [
            "initialize",
            "notifications/initialized",
            "tools/list",
            "tools/list",
            "tools/call"
        ]
    );
    for x in &seen {
        assert_eq!(x.header("authorization"), Some(&*format!("Bearer {TOKEN}")));
        assert!(x
            .header("accept")
            .is_some_and(|a| a.contains("text/event-stream")));
    }
    for x in &seen[1..] {
        assert_eq!(x.header("mcp-session-id"), Some("sess-1"));
        assert_eq!(x.header("mcp-protocol-version"), Some("2025-06-18"));
    }
    // the session is ended
    assert_eq!(seen.last().unwrap().method, "DELETE");

    // usage sums both rounds
    let out = at(&r, &["usage", "output_tokens"]).as_u64().unwrap();
    assert!(out > h.state.models[0].tokenizer.encode(ROUND_END, false).len() as u64);
}

#[test]
fn a_documents_notes_reach_a_reply_with_mcp_servers() {
    // the documents are read once, before the rounds: every round's prompt holds the document's
    // text, and the fields a document carries but the server does not apply are in the reply
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    h.script(ROUND_CALL);
    h.script(ROUND_END);
    let before = h.prompts.lock().unwrap().len();
    let (status, text) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"model":"any","max_tokens":256,{},"messages":[{{"role":"user","content":[{{"type":"document","citations":{{"enabled":true}},"source":{{"type":"text","media_type":"text/plain","data":"The office is in Oslo."}}}},{{"type":"text","text":"What time is it there?"}}]}}]}}"#,
            servers(&mcp.url())
        ),
    );
    assert_eq!(status, 200, "{text}");
    let r = json::parse_json(&text).unwrap();
    assert_eq!(at(&r, &["gaudium_tool_loop", "rounds"]).as_u64(), Some(2));
    let ignored = at(&r, &["gaudium", "ignored"]).dump();
    assert!(ignored.contains("citations"), "{ignored}");
    let prompts = h.prompts.lock().unwrap()[before..].to_vec();
    assert_eq!(prompts.len(), 2);
    for p in &prompts {
        assert_eq!(p.matches("The office is in Oslo.").count(), 1, "{p}");
    }
}

#[test]
fn mcp_blocks_stream_in_order() {
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    h.script(ROUND_CALL);
    h.script(ROUND_END);
    let (status, body) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"stream":true,"max_tokens":256,{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
            servers(&mcp.url())
        ),
    );
    assert_eq!(status, 200);
    assert!(!body.contains(TOKEN));
    let events: Vec<(String, JsonValue)> = body
        .split("\n\n")
        .filter(|e| !e.is_empty())
        .map(|e| {
            let (name, data) = e.split_once('\n').unwrap();
            (
                name.strip_prefix("event: ").unwrap().to_string(),
                json::parse_json(data.strip_prefix("data: ").unwrap()).unwrap(),
            )
        })
        .collect();
    let count = |n: &str| events.iter().filter(|(e, _)| e == n).count();
    assert_eq!(
        (
            count("message_start"),
            count("message_delta"),
            count("message_stop")
        ),
        (1, 1, 1)
    );
    assert_eq!(events[0].0, "message_start");
    assert_eq!(events.last().unwrap().0, "message_stop");
    let starts: Vec<(u64, String)> = events
        .iter()
        .filter(|(e, _)| e == "content_block_start")
        .map(|(_, d)| {
            (
                at(d, &["index"]).as_u64().unwrap(),
                s(d, &["content_block", "type"]).to_string(),
            )
        })
        .collect();
    assert_eq!(
        starts,
        [
            (0, "thinking".to_string()),
            (1, "text".to_string()),
            (2, "mcp_tool_use".to_string()),
            (3, "mcp_tool_result".to_string()),
            (4, "thinking".to_string()),
            (5, "text".to_string()),
        ]
    );
    // every block stops once, in order
    let stops: Vec<u64> = events
        .iter()
        .filter(|(e, _)| e == "content_block_stop")
        .map(|(_, d)| at(d, &["index"]).as_u64().unwrap())
        .collect();
    assert_eq!(stops, [0, 1, 2, 3, 4, 5]);
    // the call's input arrives as its deltas; the result whole in its start event
    let input: String = events
        .iter()
        .filter(|(e, d)| e == "content_block_delta" && at(d, &["index"]).as_u64() == Some(2))
        .map(|(_, d)| s(d, &["delta", "partial_json"]).to_string())
        .collect();
    assert_eq!(
        json::parse_json(&input).unwrap().dump(),
        r#"{"zone":"UTC"}"#
    );
    let result = events
        .iter()
        .find(|(e, d)| e == "content_block_start" && at(d, &["index"]).as_u64() == Some(3))
        .unwrap();
    assert_eq!(
        s(&result.1, &["content_block", "content", "0", "text"]),
        "12:00 in UTC"
    );
    let (_, md) = &events[events.len() - 2];
    assert_eq!(s(md, &["delta", "stop_reason"]), "end_turn");
}

#[test]
fn the_round_bound_pauses_the_turn() {
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    let rounds = mcp_client::BOUNDS.rounds as usize;
    for _ in 0..rounds + 1 {
        h.script(ROUND_CALL);
    }
    let before = h.prompts.lock().unwrap().len();
    // the output limit holds over every round: it leaves room for all of them here
    let (status, text) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"max_tokens":4096,{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
            servers(&mcp.url())
        ),
    );
    assert_eq!(status, 200, "{text}");
    let r = json::parse_json(&text).unwrap();
    assert_eq!(s(&r, &["stop_reason"]), "pause_turn");
    assert_eq!(h.prompts.lock().unwrap().len() - before, rounds);
    let blocks = at(&r, &["content"]).as_array().unwrap();
    let k = kinds(blocks);
    // every call of the last round has its result too
    assert_eq!(k.iter().filter(|x| *x == "mcp_tool_use").count(), rounds);
    assert_eq!(k.iter().filter(|x| *x == "mcp_tool_result").count(), rounds);
    assert_eq!(k.last().map(String::as_str), Some("mcp_tool_result"));
}

#[test]
fn a_client_call_stops_the_loop_after_the_server_calls_ran() {
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    h.script("Both.\n</think>\n\n<tool_call>\n<function=mcp__clock__get_time>\n<parameter=zone>\nCET\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>");
    let (status, text) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"max_tokens":256,{},{},"messages":[{{"role":"user","content":"Time and weather?"}}]}}"#,
            servers(&mcp.url()),
            super::MESSAGES_TOOLS
        ),
    );
    assert_eq!(status, 200, "{text}");
    let r = json::parse_json(&text).unwrap();
    assert_eq!(s(&r, &["stop_reason"]), "tool_use");
    let blocks = at(&r, &["content"]).as_array().unwrap();
    assert_eq!(
        kinds(blocks),
        ["thinking", "mcp_tool_use", "tool_use", "mcp_tool_result"]
    );
    assert!(s(&blocks[2], &["id"]).starts_with("toolu_"));
    assert_eq!(s(&blocks[3], &["content", "0", "text"]), "12:00 in CET");

    // the client sends the turn back with its own result: the history renders both calls
    h.script("</think>\n\nNoon, and sunny.");
    let assistant = at(&r, &["content"]).dump();
    let tool_id = s(&blocks[2], &["id"]).to_string();
    let (status, text) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"max_tokens":256,{},{},"messages":[{{"role":"user","content":"Time and weather?"}},
                {{"role":"assistant","content":{assistant}}},
                {{"role":"user","content":[{{"type":"tool_result","tool_use_id":"{tool_id}","content":"sunny"}}]}}]}}"#,
            servers(&mcp.url()),
            super::MESSAGES_TOOLS
        ),
    );
    assert_eq!(status, 200, "{text}");
    let p = h.last_prompt();
    assert!(p.contains("<function=mcp__clock__get_time>"), "{p}");
    assert!(p.contains("<function=get_weather>"), "{p}");
    assert!(
        p.contains("<tool_response>\n12:00 in CET\n</tool_response>"),
        "{p}"
    );
    assert!(
        p.contains("<tool_response>\nsunny\n</tool_response>"),
        "{p}"
    );
}

#[test]
fn mcp_servers_are_refused_without_the_proxy_or_outside_its_list() {
    let mcp = McpServer::start();
    let body = format!(
        r#"{{"max_tokens":64,{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
        servers(&mcp.url())
    );
    // the server was started without the proxy
    let h = harness();
    let (status, text) = h.post("/v1/messages", &body);
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("--mcp-proxy"), "{text}");
    // the proxy is on, but its list does not hold the server's address
    let h = harness_with_proxy("192.0.2.7");
    let (status, text) = h.post("/v1/messages", &body);
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("mcp_servers.0 (clock)"), "{text}");
    assert!(text.contains("not in the allow-list"), "{text}");
    assert!(!text.contains(TOKEN), "{text}");
    assert!(mcp.seen().is_empty(), "the refused server was contacted");
    // too many servers
    let h = harness_with_proxy("127.0.0.1");
    let many: Vec<String> = (0..=mcp_client::BOUNDS.servers)
        .map(|i| format!(r#"{{"type":"url","url":"{}","name":"s{i}"}}"#, mcp.url()))
        .collect();
    let (status, text) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"max_tokens":64,"mcp_servers":[{}],"messages":[{{"role":"user","content":"x"}}]}}"#,
            many.join(",")
        ),
    );
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("at most"), "{text}");
    assert!(mcp.seen().is_empty());
    // a client tool of the same name as a server's tool
    let (status, text) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"max_tokens":64,{},"tools":[{{"name":"mcp__clock__get_time"}}],"messages":[{{"role":"user","content":"x"}}]}}"#,
            servers(&mcp.url())
        ),
    );
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("client tool"), "{text}");
}

#[test]
fn token_counts_include_the_servers_tools() {
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    let plain = r#"{"messages":[{"role":"user","content":"Time?"}]}"#;
    let (_, a) = h.post("/v1/messages/count_tokens", plain);
    let (status, b) = h.post(
        "/v1/messages/count_tokens",
        &format!(
            r#"{{{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
            servers(&mcp.url())
        ),
    );
    assert_eq!(status, 200, "{b}");
    let n = |t: &str| {
        json::parse_json(t)
            .unwrap()
            .get("input_tokens")
            .and_then(JsonValue::as_u64)
            .unwrap()
    };
    assert!(n(&b) > n(&a), "{a} {b}");
}

/// The headers a page of another site sends, as a browser sets them (page script cannot).
const FOREIGN: [&str; 2] = [
    "Origin: https://other.example",
    "Sec-Fetch-Site: cross-site",
];

#[test]
fn a_page_of_another_site_cannot_drive_the_mcp_servers() {
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    let ask = format!(
        r#"{{"model":"any","max_tokens":64,{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
        servers(&mcp.url())
    );
    // the route refuses such a page, and so does each Messages route that would reach a server
    let (status, text) = h.exchange_with(
        "GET",
        &format!("/cors-proxy?url={}", mcp.url()),
        &FOREIGN,
        "",
    );
    assert_eq!(status, 403, "{text}");
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let (status, text) = h.exchange_with("POST", path, &FOREIGN, &ask);
        assert_eq!(status, 403, "{path}: {text}");
        assert!(text.contains("permission_error"), "{path}: {text}");
        assert!(text.contains("another site"), "{path}: {text}");
        assert!(!text.contains(TOKEN), "{path}: {text}");
        // an origin that is not the request's own host, without the browser's statement
        let (status, text) =
            h.exchange_with("POST", path, &["Origin: https://other.example"], &ask);
        assert_eq!(status, 403, "{path}: {text}");
    }
    assert!(
        mcp.seen().is_empty(),
        "a page of another site reached the MCP server: {:?}",
        mcp.seen()
    );
    // the server's own page still runs them, and a request without servers from anywhere runs
    // as before
    let own = ["Origin: http://test", "Sec-Fetch-Site: same-origin"];
    let (status, text) = h.exchange_with("POST", "/v1/messages/count_tokens", &own, &ask);
    assert_eq!(status, 200, "{text}");
    assert!(mcp.seen().iter().any(|x| x.rpc() == "tools/list"));
    let (status, text) = h.exchange_with(
        "POST",
        "/v1/messages/count_tokens",
        &FOREIGN,
        r#"{"messages":[{"role":"user","content":"Time?"}]}"#,
    );
    assert_eq!(status, 200, "{text}");
}

/// A page of another site that points its own name at this server (DNS rebinding) is its own
/// origin to the browser, so its requests say `same-origin`; they name a host that is not one of
/// this server's names, and no MCP server is contacted for them.
#[test]
fn a_request_to_a_name_that_is_not_this_servers_cannot_drive_the_mcp_servers() {
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    let ask = format!(
        r#"{{"model":"any","max_tokens":64,{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
        servers(&mcp.url())
    );
    let rebound = [
        "X-Forwarded-Host: rebound.example",
        "Origin: http://rebound.example",
        "Sec-Fetch-Site: same-origin",
    ];
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let (status, text) = h.exchange_with("POST", path, &rebound, &ask);
        assert_eq!(status, 403, "{path}: {text}");
        assert!(text.contains("permission_error"), "{path}: {text}");
        assert!(text.contains("not one of this server's names"), "{path}: {text}");
        assert!(!text.contains(TOKEN), "{path}: {text}");
    }
    assert!(
        mcp.seen().is_empty(),
        "a request to another name reached the MCP server: {:?}",
        mcp.seen()
    );
}

#[test]
fn the_servers_own_page_runs_the_mcp_servers() {
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    h.script(ROUND_CALL);
    h.script(ROUND_END);
    let (status, text) = h.exchange_with(
        "POST",
        "/v1/messages",
        &["Origin: http://test"],
        &format!(
            r#"{{"model":"any","max_tokens":256,{},"messages":[{{"role":"user","content":"What time is it?"}}]}}"#,
            servers(&mcp.url())
        ),
    );
    assert_eq!(status, 200, "{text}");
    let r = json::parse_json(&text).unwrap();
    let blocks = at(&r, &["content"]).as_array().unwrap();
    assert!(
        kinds(blocks).contains(&"mcp_tool_result".to_string()),
        "{text}"
    );
    assert!(mcp.seen().iter().any(|x| x.rpc() == "tools/call"));
}

/// `max_tokens` with the tokens of the first round, plus `extra`.
fn first_round_plus(h: &Harness, extra: u64) -> u64 {
    h.state.models[0].tokenizer.encode(ROUND_CALL, true).len() as u64 + extra
}

#[test]
fn the_output_limit_holds_over_every_round() {
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    // the first round fits, and leaves 3 tokens for the second
    let max = first_round_plus(&h, 3);
    assert!(h.state.models[0].tokenizer.encode(ROUND_END, true).len() > 3);
    h.script(ROUND_CALL);
    h.script(ROUND_END);
    let (status, text) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"max_tokens":{max},{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
            servers(&mcp.url())
        ),
    );
    assert_eq!(status, 200, "{text}");
    let r = json::parse_json(&text).unwrap();
    assert_eq!(at(&r, &["gaudium_tool_loop", "rounds"]).as_u64(), Some(2));
    // the second round had only what was left: the reply is cut there
    assert_eq!(s(&r, &["stop_reason"]), "max_tokens", "{text}");
    let out = at(&r, &["usage", "output_tokens"]).as_u64().unwrap();
    assert!(out <= max, "{out} output tokens over a limit of {max}");

    // a first round that spends the whole limit: its calls run, and no round follows
    let h = harness_with_proxy("127.0.0.1");
    let max = first_round_plus(&h, 0);
    h.script(ROUND_CALL);
    h.script(ROUND_END);
    let before = h.prompts.lock().unwrap().len();
    let (status, text) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"max_tokens":{max},{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
            servers(&mcp.url())
        ),
    );
    assert_eq!(status, 200, "{text}");
    let r = json::parse_json(&text).unwrap();
    assert_eq!(h.prompts.lock().unwrap().len() - before, 1);
    assert_eq!(s(&r, &["stop_reason"]), "max_tokens", "{text}");
    let blocks = at(&r, &["content"]).as_array().unwrap();
    assert_eq!(kinds(blocks).last().map(String::as_str), Some("mcp_tool_result"));
    assert!(at(&r, &["usage", "output_tokens"]).as_u64().unwrap() <= max);
}

#[test]
fn no_call_is_sent_once_the_client_is_gone() {
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    let call = |zone: &str| {
        format!("<tool_call>\n<function=mcp__clock__get_time>\n<parameter=zone>\n{zone}\n</parameter>\n</function>\n</tool_call>")
    };
    h.script(&format!(
        "Three.\n</think>\n\n{}\n{}\n{}",
        call("SLOW"),
        call("UTC"),
        call("CET")
    ));
    h.script(ROUND_END);
    let body = format!(
        r#"{{"stream":true,"max_tokens":4096,{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
        servers(&mcp.url())
    );
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::clone(&h.state);
    let server = thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        handle_connection(state, s);
    });
    let mut c = TcpStream::connect(addr).unwrap();
    c.set_read_timeout(Some(std::time::Duration::from_secs(20)))
        .unwrap();
    write!(
        c,
        "POST /v1/messages HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    // the client reads the round up to its third call, and goes away while the first (slow) call
    // runs
    let mut seen = Vec::new();
    while String::from_utf8_lossy(&seen)
        .matches("\"type\":\"mcp_tool_use\"")
        .count()
        < 3
    {
        let mut b = [0u8; 4096];
        match c.read(&mut b) {
            Ok(0) | Err(_) => break,
            Ok(n) => seen.extend_from_slice(&b[..n]),
        }
    }
    thread::sleep(std::time::Duration::from_millis(50));
    drop(c);
    server.join().unwrap();
    let calls = mcp.seen().iter().filter(|x| x.rpc() == "tools/call").count();
    // the result that found the client gone is the last: the calls after it are never sent
    // (the write that finds the connection closed is the first or the second one after it)
    assert!(calls < 3, "{calls} calls sent after the client went away");
}

#[test]
fn a_tool_reference_finds_a_deferred_mcp_tool() {
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    h.script("</think>\n\nOk.");
    let (status, text) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"max_tokens":64,{},"tools":[{{"name":"search","input_schema":{{"type":"object"}}}},
                {{"type":"mcp_toolset","mcp_server_name":"clock","configs":{{"get_time":{{"defer_loading":true}}}}}}],
              "messages":[{{"role":"user","content":"Find a clock tool"}},
                {{"role":"assistant","content":[{{"type":"tool_use","id":"toolu_1","name":"search","input":{{}}}}]}},
                {{"role":"user","content":[{{"type":"tool_result","tool_use_id":"toolu_1","content":[{{"type":"tool_reference","tool_name":"mcp__clock__get_time"}}]}}]}}]}}"#,
            servers(&mcp.url())
        ),
    );
    assert_eq!(status, 200, "{text}");
    let p = h.last_prompt();
    assert!(
        p.contains("Tool mcp__clock__get_time is now available:"),
        "{p}"
    );
    assert!(p.contains("The time."), "{p}");
    assert!(!p.contains("is not available"), "{p}");
}

/// A round with one call of the clock tool for `zone`.
fn call_round(zone: &str) -> String {
    format!("Need the time.\n</think>\n\nChecking.\n\n<tool_call>\n<function=mcp__clock__get_time>\n<parameter=zone>\n{zone}\n</parameter>\n</function>\n</tool_call>")
}

fn tools_calls(mcp: &McpServer) -> Vec<Seen> {
    mcp.seen()
        .into_iter()
        .filter(|x| x.rpc() == "tools/call")
        .collect()
}

#[test]
fn a_call_cut_by_the_output_limit_never_runs() {
    // a parameter-block model with parallel calls off (a limit of one call), cut by max_tokens
    // inside the value of its first call: the parser closes the call at the end, but the model
    // never finished it, so the round ends as cut (max_tokens) and the call is never sent
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    let round = call_round("Europe/Amsterdam");
    let tok = &h.state.models[0].tokenizer;
    let ids = tok.encode(&round, true);
    let cut = (1..ids.len())
        .find(|&n| tok.decode(&ids[..n], false).contains("<parameter=zone>\nEuro"))
        .expect("a cut inside the value");
    assert!(!tok.decode(&ids[..cut], false).contains("Amsterdam"));
    h.script(&round);
    h.script(&round);
    let before = h.prompts.lock().unwrap().len();
    for stream in [false, true] {
        let (status, text) = h.post(
            "/v1/messages",
            &format!(
                r#"{{"stream":{stream},"max_tokens":{cut},{},"tool_choice":{{"type":"auto","disable_parallel_tool_use":true}},"messages":[{{"role":"user","content":"Time in Amsterdam?"}}]}}"#,
                servers(&mcp.url())
            ),
        );
        assert_eq!(status, 200, "{text}");
        assert!(!text.contains("mcp_tool_result"), "{text}");
        if stream {
            assert!(text.contains(r#""stop_reason":"max_tokens""#), "{text}");
        } else {
            let r = json::parse_json(&text).unwrap();
            assert_eq!(s(&r, &["stop_reason"]), "max_tokens", "{text}");
            assert_eq!(at(&r, &["gaudium_tool_loop", "rounds"]).as_u64(), Some(1));
            assert_eq!(at(&r, &["gaudium_tool_loop", "server_calls"]).as_u64(), Some(0));
        }
    }
    assert!(tools_calls(&mcp).is_empty(), "{:?}", tools_calls(&mcp));
    // one round each: no round followed the cut one
    assert_eq!(h.prompts.lock().unwrap().len() - before, 2);
}

#[test]
fn a_call_the_model_left_unfinished_is_answered_but_never_sent() {
    // the model ends its output inside a call (an end-of-sequence token): the round is one the
    // model ended, but its last call is one the parser closed, so that call gets an error result
    // instead of running, and the next round goes on from it
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    h.script("Need the time.\n</think>\n\n<tool_call>\n<function=mcp__clock__get_time>\n<parameter=zone>\nEuro");
    h.script(ROUND_END);
    let (status, text) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"max_tokens":512,{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
            servers(&mcp.url())
        ),
    );
    assert_eq!(status, 200, "{text}");
    assert!(tools_calls(&mcp).is_empty(), "{:?}", tools_calls(&mcp));
    let r = json::parse_json(&text).unwrap();
    let blocks = at(&r, &["content"]).as_array().unwrap();
    let res = blocks
        .iter()
        .find(|b| s(b, &["type"]) == "mcp_tool_result")
        .expect("the cut call has its result");
    assert_eq!(at(res, &["is_error"]).as_bool(), Some(true));
    assert!(s(res, &["content", "0", "text"]).contains("cut the call off"), "{text}");
    assert_eq!(at(&r, &["gaudium_tool_loop", "server_calls"]).as_u64(), Some(0));
    assert_eq!(at(&r, &["gaudium_tool_loop", "rounds"]).as_u64(), Some(2));
    assert_eq!(s(&r, &["stop_reason"]), "end_turn");
}

#[test]
fn the_reply_id_cancels_the_loop_in_a_later_round() {
    // the id in message_start stays the reply's for every round: a cancel by it while the
    // second round's call runs stops the loop there (no further call, no third round)
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    h.script(&call_round("UTC"));
    h.script(&call_round("VERYSLOW"));
    h.script(ROUND_END);
    let before = h.prompts.lock().unwrap().len();
    let mut c = send_raw(
        &h.state,
        "/v1/messages",
        &format!(
            r#"{{"stream":true,"max_tokens":4096,{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
            servers(&mcp.url())
        ),
    );
    c.set_read_timeout(Some(std::time::Duration::from_secs(20)))
        .unwrap();
    let mut raw = Vec::new();
    read_until_count(&mut c, &mut raw, "event: message_start", 1);
    let start = sse_events(&raw)
        .into_iter()
        .find(|e| s(e, &["type"]) == "message_start")
        .unwrap();
    let id = s(&start, &["message", "id"]).to_string();
    // the second round's (slow) call is out
    let t0 = std::time::Instant::now();
    while tools_calls(&mcp).len() < 2 {
        assert!(t0.elapsed().as_secs() < 10, "the second call never went out");
        thread::sleep(std::time::Duration::from_millis(5));
    }
    let (status, ok) = h.post(
        "/v1/chat/completions/control",
        &format!(r#"{{"id":"{id}"}}"#),
    );
    assert_eq!((status, ok.as_str()), (200, r#"{"ok":true}"#), "{id}");
    c.read_to_end(&mut raw).unwrap();
    let (status, _, body) = split_response(&raw);
    assert_eq!(status, 200);
    let evs = sse_events(body.as_bytes());
    assert_eq!(s(evs.last().unwrap(), &["type"]), "message_stop", "{body}");
    assert_eq!(
        evs.iter().filter(|e| s(e, &["type"]) == "message_start").count(),
        1
    );
    // no third round, no further call; the reply ends where it was cancelled
    assert_eq!(h.prompts.lock().unwrap().len() - before, 2, "{body}");
    assert_eq!(tools_calls(&mcp).len(), 2);
    assert!(body.contains(r#""stop_reason":"end_turn""#) && body.contains(r#""cut":"cancel""#), "{body}");
    // the reply's entry is gone once it ends
    let (_, ok) = h.post(
        "/v1/chat/completions/control",
        &format!(r#"{{"id":"{id}"}}"#),
    );
    assert_eq!(ok, r#"{"ok":false}"#);
}

/// Cut while the server's own calls run. Where only the client's call is left to do then, a stop of the server
/// leaves the reply whole. Else it is cut, by hand always: nobody shall run the client's call.
#[test]
fn a_stop_between_the_calls_keeps_a_reply_that_is_whole() {
    for (stop, two) in [(true, false), (false, false), (true, true), (false, true)] {
        let mcp = McpServer::start();
        let h = harness_with_proxy("127.0.0.1");
        let one = |zone: &str| call_round(zone).split_once("Checking.").unwrap().1.to_string();
        let client = "\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
        h.script(&format!("{}{}{client}", call_round("VERYSLOW"), if two { one("UTC") } else { String::new() }));
        let body = format!(r#"{{"max_tokens":4096,{},{MESSAGES_TOOLS},"messages":[{{"role":"user","content":"Time?"}}]}}"#, servers(&mcp.url()));
        let (status, text) = thread::scope(|sc| {
            let run = sc.spawn(|| h.post("/v1/messages", &body));
            await_recipe_case("the slow call is out", || tools_calls(&mcp).len() == 1);
            let entry = h.state.cancels.lock().unwrap().values().next().cloned().unwrap();
            if stop {
                assert_eq!(entry.end_by_stop(true), Some(true));
            } else {
                entry.cancel();
            }
            run.join().unwrap()
        });
        let what = format!("by a stop {stop}, two server calls {two}, {status}: {text}");
        let r = json::parse_json(&text).unwrap();
        assert_eq!(tools_calls(&mcp).len(), 1, "{what}");
        let is_cut = two || !stop;
        assert_eq!(s(&r, &["stop_reason"]), if is_cut { "max_tokens" } else { "tool_use" }, "{what}");
        let cut = at(&r, &["gaudium"]).get("cut").and_then(JsonValue::as_str);
        assert_eq!(cut, is_cut.then_some(if stop { "stop" } else { "cancel" }), "{what}");
    }
}

#[test]
fn the_stream_keeps_alive_while_a_tool_runs() {
    // a slow MCP call: the Messages stream gets keep-alive pings while the server waits for it
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    h.state.stream_heartbeat_ms.store(30, Ordering::Relaxed);
    h.script(&call_round("SLOW"));
    h.script(ROUND_END);
    let (status, body) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"stream":true,"max_tokens":512,{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
            servers(&mcp.url())
        ),
    );
    assert_eq!(status, 200, "{body}");
    let evs = sse_events(body.as_bytes());
    let kinds: Vec<String> = evs
        .iter()
        .map(|e| {
            let t = s(e, &["type"]);
            match t {
                "content_block_start" => format!("start:{}", s(e, &["content_block", "type"])),
                _ => t.to_string(),
            }
        })
        .collect();
    let use_at = kinds.iter().position(|k| k == "start:mcp_tool_use").unwrap();
    let result_at = kinds
        .iter()
        .position(|k| k == "start:mcp_tool_result")
        .unwrap();
    assert!(
        kinds[use_at..result_at].iter().any(|k| k == "ping"),
        "{kinds:?}"
    );
    assert_eq!(kinds.last().map(String::as_str), Some("message_stop"));
    assert_eq!(kinds.iter().filter(|k| *k == "message_start").count(), 1);
}

/// A reply of several rounds keeps one keep-alive for the whole reply. When a heartbeat finds the
/// client gone while a round runs (a long prefill writes nothing), the cancel reaches the engine
/// flags of the round attached then (each of its generations), not only the reply's own flag
/// (Codex on #134).
#[test]
fn a_heartbeat_that_finds_the_client_gone_cancels_the_round_that_runs() {
    use super::choices::ChoiceGroup;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let tx = TcpStream::connect(l.local_addr().unwrap()).unwrap();
    let (rx, _) = l.accept().unwrap();
    let entry = CancelEntry::rounds();
    let sink = SseSink::new(tx.into());
    // the first round began the stream and its keep-alive, which cancels through the entry
    let first = Arc::new(ChoiceGroup::new(1));
    entry.attach(&first);
    let _keep_alive = sink.keep_alive(
        ": keep-alive\n\n".into(),
        Duration::from_millis(10),
        entry.clone(),
    );
    // a later round runs now under engine flags of its own; the client leaves during its prefill
    let round = Arc::new(ChoiceGroup::new(2));
    entry.attach(&round);
    drop(rx);
    let t = Instant::now();
    while !round.cancelled() && t.elapsed() < Duration::from_secs(5) {
        thread::sleep(Duration::from_millis(5));
    }
    assert!(round.cancelled(), "the running round is cancelled");
    for r in 0..2 {
        assert!(
            round.flag(r).load(Ordering::Relaxed),
            "every engine flag of the running round is set"
        );
    }
    assert!(entry.cancelled(), "the reply is cancelled too");
    assert!(
        !first.flag(0).load(Ordering::Relaxed) && !first.cancelled(),
        "a round that no longer runs is not touched"
    );
    // a round attached after the client left starts cancelled
    let after = Arc::new(ChoiceGroup::new(1));
    entry.attach(&after);
    assert!(after.flag(0).load(Ordering::Relaxed));
}

fn tools_lists(mcp: &McpServer) -> usize {
    mcp.seen().iter().filter(|x| x.rpc() == "tools/list").count()
}

/// The `type` of each event of a stream (a block start with its block's type).
fn event_kinds(body: &str) -> Vec<String> {
    sse_events(body.as_bytes())
        .iter()
        .map(|e| match s(e, &["type"]) {
            "content_block_start" => format!("start:{}", s(e, &["content_block", "type"])),
            t => t.to_string(),
        })
        .collect()
}

#[test]
fn the_stream_begins_and_keeps_alive_while_the_mcp_servers_are_listed() {
    // the servers' handshakes and tool lists may outlast a front end's idle timeout: a streamed
    // reply begins before them, and pings go out while they run (Codex on #134)
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    h.state.stream_heartbeat_ms.store(30, Ordering::Relaxed);
    h.script(ROUND_END);
    let slow = mcp.url().replace("/mcp", "/slow-list");
    let (status, body) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"stream":true,"max_tokens":256,{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
            servers(&slow)
        ),
    );
    assert_eq!(status, 200, "{body}");
    let kinds = event_kinds(&body);
    let start_at = kinds.iter().position(|k| k == "message_start").expect("a message_start");
    assert!(
        kinds[..start_at].iter().any(|k| k == "ping"),
        "no ping while the tools were listed: {kinds:?}"
    );
    assert!(
        kinds[..start_at].iter().all(|k| k == "ping"),
        "only pings before the message begins: {kinds:?}"
    );
    assert_eq!(kinds.iter().filter(|k| *k == "message_start").count(), 1);
    assert_eq!(kinds.last().map(String::as_str), Some("message_stop"), "{kinds:?}");
    assert_eq!(tools_lists(&mcp), 2);
    // the servers' tools reached the prompt
    assert!(h.last_prompt().contains("mcp__clock__get_time"));
}

#[test]
fn a_streamed_discovery_failure_is_an_error_event() {
    // once a streamed reply began, a server that cannot be reached, or a name clash its tool
    // list shows, is an `error` event that ends the stream; no round runs
    let mcp = McpServer::start();
    let before_seen = mcp.seen().len();
    let h = harness_with_proxy("192.0.2.7");
    let before = h.prompts.lock().unwrap().len();
    let (status, body) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"stream":true,"max_tokens":64,{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
            servers(&mcp.url())
        ),
    );
    assert_eq!(status, 200, "{body}");
    let evs = sse_events(body.as_bytes());
    let last = evs.last().expect("an event");
    assert_eq!(s(last, &["type"]), "error", "{body}");
    assert_eq!(s(last, &["error", "type"]), "invalid_request_error", "{body}");
    let msg = s(last, &["error", "message"]);
    assert!(msg.contains("mcp_servers.0 (clock)") && msg.contains("not in the allow-list"), "{body}");
    assert!(!body.contains(TOKEN), "{body}");
    assert!(!body.contains("message_start"), "{body}");
    assert_eq!(mcp.seen().len(), before_seen, "the refused server was contacted");
    // a client tool of the same name as a server's tool
    let h = harness_with_proxy("127.0.0.1");
    let (status, body) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"stream":true,"max_tokens":64,{},"tools":[{{"name":"mcp__clock__get_time"}}],"messages":[{{"role":"user","content":"x"}}]}}"#,
            servers(&mcp.url())
        ),
    );
    assert_eq!(status, 200, "{body}");
    let evs = sse_events(body.as_bytes());
    assert_eq!(s(evs.last().unwrap(), &["type"]), "error", "{body}");
    assert!(s(evs.last().unwrap(), &["error", "message"]).contains("client tool"), "{body}");
    assert_eq!(h.prompts.lock().unwrap().len(), before, "no round runs");
}

#[test]
fn admission_refusals_of_a_streamed_request_stay_statuses() {
    // what is decided before any server is reached (the proxy is off, too many servers, a page
    // of another site) is the request's HTTP status, streamed or not
    let mcp = McpServer::start();
    let ask = format!(
        r#"{{"stream":true,"max_tokens":64,{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
        servers(&mcp.url())
    );
    let (status, text) = harness().post("/v1/messages", &ask);
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("--mcp-proxy") && !text.contains("event:"), "{text}");
    let h = harness_with_proxy("127.0.0.1");
    let many: Vec<String> = (0..=mcp_client::BOUNDS.servers)
        .map(|i| format!(r#"{{"type":"url","url":"{}","name":"s{i}"}}"#, mcp.url()))
        .collect();
    let (status, text) = h.post(
        "/v1/messages",
        &format!(
            r#"{{"stream":true,"max_tokens":64,"mcp_servers":[{}],"messages":[{{"role":"user","content":"x"}}]}}"#,
            many.join(",")
        ),
    );
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("at most") && !text.contains("event:"), "{text}");
    let (status, text) = h.exchange_with("POST", "/v1/messages", &FOREIGN, &ask);
    assert_eq!(status, 403, "{text}");
    assert!(text.contains("permission_error") && !text.contains("event:"), "{text}");
    assert!(mcp.seen().is_empty(), "{:?}", mcp.seen());
}

#[test]
fn a_client_gone_while_the_tools_are_listed_stops_the_discovery() {
    for stream in [true, false] {
        a_client_gone_while_listing(stream);
    }
}

/// The server stops while the first page of the tool list is slow: the client is told so, as every other
/// request that has not begun, and can try again.
#[test]
fn a_stop_while_the_tools_are_listed_is_no_fault_of_the_request() {
    for stream in [true, false] {
        let mcp = McpServer::start();
        let h = harness_with_proxy("127.0.0.1");
        let before = h.prompts.lock().unwrap().len();
        let body = format!(
            r#"{{"stream":{stream},"max_tokens":256,{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
            servers(&mcp.url().replace("/mcp", "/slow-list"))
        );
        let mut c = send_raw(&h.state, "/v1/messages", &body);
        await_recipe_case("the tools are listed", || tools_lists(&mcp) == 1);
        let mut raw = String::new();
        stops_replies(&h, 0, || c.read_to_string(&mut raw).unwrap());
        assert!(raw.contains("the server is stopping") && !raw.contains("invalid_request_error"), "{raw}");
        assert!(stream || raw.starts_with("HTTP/1.1 503") || raw.starts_with("HTTP/1.1 529"), "{raw}");
        assert_eq!(h.prompts.lock().unwrap().len(), before, "a round ran for a request that was refused");
    }
}

/// The client leaves while the first page of the tool list is slow: a heartbeat (or the watch of
/// a reply that is not streamed) finds it gone, and no further page, call or round follows.
fn a_client_gone_while_listing(stream: bool) {
    let mcp = McpServer::start();
    let h = harness_with_proxy("127.0.0.1");
    h.state.stream_heartbeat_ms.store(10, Ordering::Relaxed);
    h.script(ROUND_END);
    let before = h.prompts.lock().unwrap().len();
    let slow = mcp.url().replace("/mcp", "/slow-list");
    let body = format!(
        r#"{{"stream":{stream},"max_tokens":256,{},"messages":[{{"role":"user","content":"Time?"}}]}}"#,
        servers(&slow)
    );
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::clone(&h.state);
    let server = thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        handle_connection(state, s);
    });
    let mut c = TcpStream::connect(addr).unwrap();
    c.set_read_timeout(Some(std::time::Duration::from_secs(20)))
        .unwrap();
    write!(
        c,
        "POST /v1/messages HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    // the stream began (its head and a first ping) while the first page is still being listed
    if stream {
        let mut raw = Vec::new();
        read_until_count(&mut c, &mut raw, "event: ping", 1);
        assert!(String::from_utf8_lossy(&raw).starts_with("HTTP/1.1 200"));
    }
    let t0 = std::time::Instant::now();
    while tools_lists(&mcp) < 1 {
        assert!(t0.elapsed().as_secs() < 10, "the tool list was never asked for");
        thread::sleep(std::time::Duration::from_millis(5));
    }
    drop(c);
    server.join().unwrap();
    assert_eq!(tools_lists(&mcp), 1, "a page was asked for after the client went away");
    assert!(tools_calls(&mcp).is_empty());
    assert_eq!(h.prompts.lock().unwrap().len(), before, "a round ran for a client that left");
}
