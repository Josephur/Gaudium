//! Server-initiated proxy fetches (`fetch`, `fetch_document`) and streaming response relay
//! (`relay`, `write_page`) for [`McpProxy`].

use std::io::{self, Read, Write};
use std::time::Duration;

use super::super::conn::Conn;
use super::super::jq;
use super::exchange::{Opened, Stopped};
use super::headers::{
    header_name_ok, header_value_ok, req_header_kind, resp_header_kind, Caller,
};
use super::target::{parse_target, shown_url, Target};
use super::wire::{
    body_step, chunk, method_name, ms_since, timed_out, write_proxy_error, ChunkState, Framing,
    Head, Instant, Step, Upstream,
};
use super::{McpProxy, PAGE_WRITE_PIECE};
use crate::core::proxy::{self as rule, Gate, Method};

/// The answer to a request of the server's own ([`McpProxy::fetch`]): its status and headers
/// (names in lower case).
#[derive(Debug, Clone)]
pub(in super::super) struct Fetched {
    pub status: u16,
    pub headers: Vec<(String, String)>,
}

impl Fetched {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|h| h.0 == name)
            .map(|h| h.1.as_str())
    }
}

/// How a write to the page ended without completing.
enum PageEnd {
    /// The page closed its connection, or writing to it failed.
    Gone,
    /// The page took nothing for the idle limit, or the exchange ran out of time.
    Stalled(String),
}

impl McpProxy {
    /// A request of the server's own (the Messages MCP connector), made for `caller`, the request
    /// that asked for it. It is made under every rule a page's request through the route is made
    /// under: the same gate decides it on the caller's key and site verdicts (a page of another
    /// site cannot reach a target through it either), the proxy must be on, the target URL and
    /// each address it resolves to must pass the allow-lists, a header goes to the target only
    /// as the header rules say (one bound to the origin, such as `authorization` or
    /// `mcp-session-id`, never follows a redirect to another origin), redirects are followed
    /// alike, and the answer is read within the same size and time caps. The decisions are
    /// counted and listed with the route's (`GET /gaudium/proxy`).
    ///
    /// The body goes to `sink` as it arrives; `sink` answers `false` to stop reading (what it
    /// needed is complete). The error is the reason: `mcp proxy: ...` for a refusal, `proxy
    /// error: ...` for a target that could not be reached or did not answer properly.
    pub fn fetch(
        &self,
        caller: Caller,
        method: Method,
        url: &str,
        headers: &[(String, String)],
        body: Option<&[u8]>,
        sink: &mut dyn FnMut(&Fetched, &[u8]) -> bool,
    ) -> Result<Fetched, String> {
        let refuse = |why: String| {
            self.note(
                &self.refused,
                format!(
                    "refused {} {} (server): {why}",
                    method_name(method),
                    shown_url(url)
                ),
                format!(
                    "\"result\":\"refused\",\"method\":{},\"url\":{},\"by\":\"server\",\"reason\":{}",
                    jq(method_name(method)),
                    jq(&shown_url(url)),
                    jq(&why)
                ),
            );
            Err(format!("mcp proxy: {why}"))
        };
        // the method is one the proxy forwards: `Method` holds no other
        match rule::gate(caller.key_ok, self.enabled(), caller.site_ok, true) {
            Gate::PxGateRun => {}
            Gate::PxGateNoKey => {
                return refuse("the request that asked for it carries no valid API key".into());
            }
            Gate::PxGateDisabled => {
                return refuse("this server was started without --mcp-proxy".into());
            }
            Gate::PxGateForeign if !caller.hosts_ours => {
                return refuse(format!(
                    "the request that asked for it names a host that is not one of this server's \
                     names: it may come from a page of another site that points its own name at \
                     this server. Its names are {}, its addresses, and the names given with \
                     --server-name",
                    self.server_names.join(", ")
                ));
            }
            Gate::PxGateForeign => {
                return refuse(
                    "the request that asked for it comes from a page of another site, not from \
                     this server's own page"
                        .into(),
                );
            }
            Gate::PxGateMethod => return refuse("the method is not forwarded".into()),
        }
        let tls_state = self.tls.as_ref().map(|_| ()).map_err(String::as_str);
        let target = match parse_target(url, tls_state) {
            Ok(t) => t,
            Err(why) => return refuse(why),
        };
        let len = body.map_or(0, <[u8]>::len) as u64;
        if !rule::body_fits(len, self.limits.max_request) {
            return refuse(format!(
                "the request body of {len} bytes exceeds the limit of {} bytes",
                self.limits.max_request
            ));
        }
        let hop_headers = |same_origin: bool| {
            let mut out: Vec<(String, String)> = headers
                .iter()
                .map(|(k, v)| (k.to_ascii_lowercase(), v.clone()))
                .filter(|(k, v)| {
                    rule::req_header_goes(
                        header_name_ok(k) && header_value_ok(v),
                        req_header_kind(k),
                        same_origin,
                    )
                })
                .collect();
            out.sort();
            out
        };
        let Opened {
            up,
            buf,
            head,
            target,
            started,
        } = match self.open_exchange(target, method, body, &hop_headers, Instant::now()) {
            Ok(o) => o,
            Err(Stopped::Refused(_, why)) => return refuse(why),
            Err(Stopped::Unreachable(why)) => return Err(format!("proxy error: {why}")),
        };
        let fetched = Fetched {
            status: head.status,
            headers: head
                .headers
                .iter()
                .map(|(lower, _, v)| (lower.clone(), v.clone()))
                .collect(),
        };
        self.read_body(up, buf, &head, started, &fetched, sink)
            .map_err(|why| {
                crate::log_behind!("[mcp-proxy] {} (server): answer cut: {why}", target.shown());
                format!("proxy error: {}: {why}", target.authority())
            })?;
        Ok(fetched)
    }

    /// Reads an answer's body for the server itself (see [`McpProxy::fetch`]), within the
    /// response cap and the idle and total limits.
    fn read_body(
        &self,
        mut up: Upstream,
        mut buf: Vec<u8>,
        head: &Head,
        started: Instant,
        fetched: &Fetched,
        sink: &mut dyn FnMut(&Fetched, &[u8]) -> bool,
    ) -> Result<(), String> {
        let chunked = head
            .get("transfer-encoding")
            .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
        let mut framing = if matches!(head.status, 100..=199 | 204 | 304) {
            Framing::Empty
        } else if chunked {
            Framing::Chunked(ChunkState::Size)
        } else {
            match head.get("content-length").map(|v| v.parse::<u64>()) {
                Some(Ok(n)) => Framing::Length(n),
                Some(Err(_)) => return Err("the target sent an invalid Content-Length".into()),
                None => Framing::ToClose,
            }
        };
        let too_large = || {
            format!(
                "the response exceeds the limit of {} bytes (--mcp-proxy-max-mb)",
                self.limits.max_response
            )
        };
        if let Framing::Length(n) = framing {
            if rule::resp_cut(0, n, self.limits.max_response) {
                return Err(too_large());
            }
        }
        let mut sent: u64 = 0;
        let mut last_from_target = Instant::now();
        loop {
            match body_step(&mut framing, &mut buf) {
                Step::End => return Ok(()),
                Step::Bad(why) => return Err(why.to_string()),
                Step::Data(n) => {
                    let take = rule::resp_take(sent, n as u64, self.limits.max_response) as usize;
                    let go_on = take == 0 || sink(fetched, &buf[..take]);
                    if rule::resp_cut(sent, n as u64, self.limits.max_response) {
                        return Err(too_large());
                    }
                    if !go_on {
                        return Ok(());
                    }
                    sent += take as u64;
                    buf.drain(..n);
                    last_from_target = Instant::now();
                }
                Step::More => {
                    let idle = ms_since(last_from_target);
                    let total = ms_since(started);
                    if rule::expired(idle, self.limits.idle_ms) {
                        return Err(format!("the target was silent for {} s", idle / 1000));
                    }
                    if rule::expired(total, self.limits.total_ms) {
                        return Err(format!("the exchange lasted {} s", total / 1000));
                    }
                    up.set_read_timeout(rule::read_wait(
                        rule::time_left(idle, self.limits.idle_ms),
                        rule::time_left(total, self.limits.total_ms),
                        self.limits.idle_ms,
                    ));
                    let mut chunk = [0u8; 16 * 1024];
                    match up.read(&mut chunk) {
                        Ok(0) if framing == Framing::ToClose => return Ok(()),
                        Ok(0) => {
                            return Err(
                                "the target closed the connection in the middle of its answer"
                                    .into(),
                            )
                        }
                        Ok(n) => {
                            buf.extend_from_slice(&chunk[..n]);
                            last_from_target = Instant::now();
                        }
                        Err(e) if timed_out(&e) || e.kind() == io::ErrorKind::Interrupted => {}
                        Err(e) => return Err(format!("reading from the target failed: {e}")),
                    }
                }
            }
        }
    }

    /// Fetches a document a request names by URL (a Messages `document` block with a `url`
    /// source) for `caller`, the request that names it. It is a request of the server's own
    /// ([`McpProxy::fetch`]): the same gate decides it on the caller's key and site verdicts (a
    /// page of another site, or a request that names a host that is not one of this server's
    /// names, gets nothing fetched), the proxy must be on, the target and every address it
    /// resolves to must be allowed, redirects go through the same checks, and the decision is
    /// counted and listed with the proxy's others. The request sends no header of the caller's,
    /// and the body is capped at `max_bytes` (and at `--mcp-proxy-max-mb`). Returns the body and
    /// its content type.
    pub fn fetch_document(
        &self,
        caller: Caller,
        url: &str,
        max_bytes: u64,
    ) -> Result<(Vec<u8>, Option<String>), String> {
        let headers = [
            (
                "accept".to_string(),
                "application/pdf, text/plain;q=0.9, text/*;q=0.8".to_string(),
            ),
            (
                "user-agent".to_string(),
                "gaudium-document-fetch".to_string(),
            ),
        ];
        let cap = max_bytes.min(self.limits.max_response);
        let too_large = || {
            format!("the document is larger than the limit of {cap} bytes (--pdf-max-mb, --mcp-proxy-max-mb)")
        };
        let encoded = |f: &Fetched| {
            f.header("content-encoding")
                .is_some_and(|v| !v.trim().eq_ignore_ascii_case("identity"))
        };
        let mut body: Vec<u8> = Vec::new();
        let mut over = false;
        let fetched = self.fetch(caller, Method::PxGet, url, &headers, None, &mut |f, data| {
            // an answer that is not the document is not read further
            if !(200..300).contains(&f.status) || encoded(f) {
                return false;
            }
            let declared = f
                .header("content-length")
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0);
            if rule::resp_cut(0, declared, cap)
                || rule::resp_cut(body.len() as u64, data.len() as u64, cap)
            {
                over = true;
                return false;
            }
            body.extend_from_slice(data);
            true
        });
        let fetched = fetched.map_err(|e| {
            let why = e
                .strip_prefix("mcp proxy: ")
                .map(|w| format!("the document url was refused: {w}; send the document as base64"));
            why.unwrap_or_else(|| {
                format!(
                    "the document url could not be fetched: {}",
                    e.strip_prefix("proxy error: ").unwrap_or(&e)
                )
            })
        })?;
        if !(200..300).contains(&fetched.status) {
            return Err(format!(
                "fetching the document url {} answered HTTP {}",
                shown_url(url),
                fetched.status
            ));
        }
        if encoded(&fetched) {
            return Err(format!(
                "the document url {} answered with an encoded body",
                shown_url(url)
            ));
        }
        if over {
            return Err(too_large());
        }
        Ok((body, fetched.header("content-type").map(str::to_string)))
    }

    /// Passes a target's answer to the page as it arrives.
    pub(super) fn relay(
        &self,
        stream: &mut Conn,
        mut up: Upstream,
        mut buf: Vec<u8>,
        head: &Head,
        target: &Target,
        started: Instant,
    ) {
        let chunked = head
            .get("transfer-encoding")
            .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
        let mut framing = if matches!(head.status, 100..=199 | 204 | 304) {
            Framing::Empty
        } else if chunked {
            Framing::Chunked(ChunkState::Size)
        } else {
            match head.get("content-length").map(|v| v.parse::<u64>()) {
                Some(Ok(n)) => Framing::Length(n),
                Some(Err(_)) => {
                    write_proxy_error(
                        stream,
                        502,
                        "upstream_error",
                        "proxy error: the target sent an invalid Content-Length",
                    );
                    return;
                }
                None => Framing::ToClose,
            }
        };
        if let Framing::Length(n) = framing {
            if rule::resp_cut(0, n, self.limits.max_response) {
                crate::log_behind!(
                    "[mcp-proxy] {}: response of {n} bytes exceeds the limit of {} bytes",
                    target.shown(),
                    self.limits.max_response
                );
                write_proxy_error(
                    stream,
                    502,
                    "upstream_error",
                    &format!(
                        "proxy error: the response of {n} bytes exceeds the limit of {} bytes (--mcp-proxy-max-mb)",
                        self.limits.max_response
                    ),
                );
                return;
            }
        }
        // an encoded body is not text the proxy could add a line to
        let encoded = head
            .get("content-encoding")
            .is_some_and(|v| !v.trim().eq_ignore_ascii_case("identity"));
        let is_event_stream = !encoded
            && head.get("content-type").is_some_and(|v| {
                v.trim()
                    .to_ascii_lowercase()
                    .starts_with("text/event-stream")
            });

        // The answer's head. The page is of this server's origin, so nothing that would speak for
        // that origin passes (cookies, cross-origin grants, page policies), and a target's page
        // opened from this address runs without this origin's rights.
        let mut out = format!(
            "HTTP/1.1 {} {}\r\n",
            head.status,
            if head.reason.is_empty() {
                "-"
            } else {
                &head.reason
            }
        );
        for (lower, name, value) in &head.headers {
            if rule::resp_header_passes(resp_header_kind(lower)) {
                out.push_str(&format!("{name}: {value}\r\n"));
            }
        }
        out.push_str(
            "Cache-Control: no-store\r\n\
             X-Content-Type-Options: nosniff\r\n\
             Content-Security-Policy: sandbox\r\n\
             X-Accel-Buffering: no\r\n\
             Connection: close\r\n",
        );
        out.push_str(stream.hsts_line());
        if framing == Framing::Empty || framing == Framing::Length(0) {
            out.push_str("Content-Length: 0\r\n\r\n");
            if let Err(e) = self.write_page(stream, out.as_bytes(), started) {
                self.page_ended(stream, target, e);
            }
            return;
        }
        out.push_str("Transfer-Encoding: chunked\r\n\r\n");
        if let Err(e) = self.write_page(stream, out.as_bytes(), started) {
            return self.page_ended(stream, target, e);
        }

        let mut sent: u64 = 0;
        let mut at_line_start = true;
        // the target's silence is counted from here: its last bytes, or the end of the last write
        // of its bytes to the page (time spent waiting on the page is not the target's silence)
        let mut last_from_target = Instant::now();
        let mut last_to_page = Instant::now();
        // `Ok(true)`: the body ended as its framing says; `Ok(false)`: it was cut
        let ended: Result<bool, String> = loop {
            match body_step(&mut framing, &mut buf) {
                Step::End => break Ok(true),
                Step::Bad(why) => break Err(why.to_string()),
                Step::Data(n) => {
                    let take = rule::resp_take(sent, n as u64, self.limits.max_response) as usize;
                    if take > 0 {
                        if let Err(e) = self.write_page(stream, &chunk(&buf[..take]), started) {
                            return self.page_ended(stream, target, e);
                        }
                        at_line_start = buf[take - 1] == b'\n';
                        last_to_page = Instant::now();
                    }
                    if rule::resp_cut(sent, n as u64, self.limits.max_response) {
                        break Err(format!(
                            "the response exceeds the limit of {} bytes (--mcp-proxy-max-mb)",
                            self.limits.max_response
                        ));
                    }
                    sent += take as u64;
                    buf.drain(..n);
                    last_from_target = Instant::now();
                }
                Step::More => {
                    let idle = ms_since(last_from_target);
                    let total = ms_since(started);
                    if rule::expired(idle, self.limits.idle_ms) {
                        break Err(format!("the target was silent for {} s", idle / 1000));
                    }
                    if rule::expired(total, self.limits.total_ms) {
                        break Err(format!("the exchange lasted {} s", total / 1000));
                    }
                    if rule::keepalive_due(
                        is_event_stream,
                        at_line_start,
                        ms_since(last_to_page),
                        self.limits.keepalive_ms,
                    ) {
                        if let Err(e) = self.write_page(stream, &chunk(b": keep-alive\n"), started)
                        {
                            return self.page_ended(stream, target, e);
                        }
                        last_to_page = Instant::now();
                    }
                    let tick = rule::keepalive_wait(
                        is_event_stream,
                        at_line_start,
                        ms_since(last_to_page),
                        self.limits.keepalive_ms,
                    );
                    up.set_read_timeout(rule::read_wait(
                        rule::time_left(idle, self.limits.idle_ms),
                        rule::time_left(total, self.limits.total_ms),
                        tick,
                    ));
                    let mut chunk = [0u8; 16 * 1024];
                    match up.read(&mut chunk) {
                        Ok(0) => break Ok(framing == Framing::ToClose),
                        Ok(n) => {
                            buf.extend_from_slice(&chunk[..n]);
                            last_from_target = Instant::now();
                        }
                        Err(e) if timed_out(&e) || e.kind() == io::ErrorKind::Interrupted => {}
                        Err(e) => break Err(format!("reading from the target failed: {e}")),
                    }
                }
            }
        };
        match ended {
            Ok(true) => {
                if let Err(e) = self.write_page(stream, b"0\r\n\r\n", started) {
                    self.page_ended(stream, target, e);
                }
            }
            // A body that did not end as its framing says is not ended cleanly towards the page
            // either: the page sees a cut answer, not a short one that looks whole.
            Ok(false) => crate::log_behind!(
                "[mcp-proxy] {}: the target closed the connection in the middle of its answer",
                target.shown()
            ),
            Err(why) => crate::log_behind!("[mcp-proxy] {}: answer cut: {why}", target.shown()),
        }
    }

    /// Writes `data` to the page. One write call waits no longer than what is left of the
    /// exchange's limits: the idle limit, counted from the page's last progress, and the total
    /// limit. When nothing is left, the write is given up.
    fn write_page(&self, stream: &mut Conn, data: &[u8], started: Instant) -> Result<(), PageEnd> {
        let mut off = 0;
        let mut progress = Instant::now();
        while off < data.len() {
            let (idle, total) = (ms_since(progress), ms_since(started));
            let idle_left = rule::time_left(idle, self.limits.idle_ms);
            let total_left = rule::time_left(total, self.limits.total_ms);
            if rule::write_gives_up(idle_left, total_left) {
                return Err(PageEnd::Stalled(
                    if rule::expired(total, self.limits.total_ms) {
                        format!("the exchange lasted {} s", total / 1000)
                    } else {
                        format!("the page took nothing for {} s", idle / 1000)
                    },
                ));
            }
            let wait = rule::write_wait(idle_left, total_left);
            let _ = stream.set_write_timeout(Some(Duration::from_millis(wait.max(1))));
            // a write that timed out is tried again with the same bytes (TLS asks for that)
            let end = data.len().min(off + PAGE_WRITE_PIECE);
            match stream.write(&data[off..end]) {
                Ok(0) => return Err(PageEnd::Gone),
                Ok(n) => {
                    off += n;
                    progress = Instant::now();
                }
                Err(e) if timed_out(&e) || e.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => return Err(PageEnd::Gone),
            }
        }
        stream.flush().map_err(|_| PageEnd::Gone)
    }

    /// A write to the page did not complete. A page that stopped reading has its connection
    /// ended at once (no goodbye that could wait on it) and is counted; the connection to the
    /// target closes when the caller lets go of it.
    fn page_ended(&self, stream: &mut Conn, target: &Target, end: PageEnd) {
        let PageEnd::Stalled(why) = end else {
            return; // the page is gone
        };
        stream.abandon();
        self.note(
            &self.stalled,
            format!("stalled {}: {why}; the answer was cut", target.shown()),
            format!(
                "\"result\":\"stalled\",\"url\":{},\"reason\":{}",
                jq(&target.shown()),
                jq(&why)
            ),
        );
    }
}
