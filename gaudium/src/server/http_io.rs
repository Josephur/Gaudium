//! HTTP/1.1 request parsing, response/SSE writers, API key auth, and TLS redirect handling.

use super::*;

// ============================================================================
// Minimal Zero-Dep HTTP/1.1 Parser & Router
// ============================================================================

pub(super) struct HttpRequest {
    pub(super) method: String,
    /// The request target as sent (path and query, not decoded).
    pub(super) target: String,
    pub(super) path: String,
    pub(super) query: HashMap<String, String>,
    pub(super) headers: HashMap<String, String>,
    pub(super) body: Vec<u8>,
    /// For a request whose handler streams its body (an upload, `files::streams_body`): the body
    /// bytes already read past the head; `body` is then empty and the rest is still on the
    /// connection.
    pub(super) streamed: Option<Vec<u8>>,
}

/// Reads one request. Its head (request line and headers) is bounded by `limits`: past them the
/// error is a 431, and an obsolete folded header line is a 400.
pub(super) fn read_http_request(
    stream: &mut Conn,
    limits: HeadLimits,
) -> Result<Option<HttpRequest>, RequestError> {
    let mut reader = BufReader::new(stream);
    let mut req_line = String::new();
    let mut head_left = limits.bytes;
    let n = http_head::read_head_line(&mut reader, &mut req_line, &mut head_left, limits)?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err("malformed HTTP request line".into());
    }
    let interim = parts.get(2).is_some_and(|v| *v == "HTTP/1.1");
    reader.get_mut().accepts_interim(interim);
    let method = parts[0].to_uppercase();
    let raw_target = parts[1];
    let (raw_path, raw_query) = raw_target
        .split_once('?')
        .map_or((raw_target, ""), |(p, q)| (p, q));
    let path = percent_decode(raw_path);
    let query = parse_query(raw_query);

    let mut headers: HashMap<String, String> = HashMap::new();
    let mut header_lines = 0;
    loop {
        let mut line = String::new();
        let r = http_head::read_head_line(&mut reader, &mut line, &mut head_left, limits)?;
        if r == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        http_head::check_header_line(&line, header_lines, limits)?;
        header_lines += 1;
        if let Some((k, v)) = line.split_once(':') {
            let k = k.trim().to_ascii_lowercase();
            // RFC 9112: a request with more than one Host is refused (which one would count?)
            if k == "host" && headers.contains_key("host") {
                return Err("more than one Host header".into());
            }
            // RFC 9110 5.3 / RFC 7239: each front end of a chain may add its own line. Every
            // line is kept, joined into one list in the order received, so the hosts an outer
            // front end names are checked as well as the inner one's.
            if k == "x-forwarded-host" || k == "forwarded" {
                if let Some(prev) = headers.get_mut(&k) {
                    prev.push_str(", ");
                    prev.push_str(v.trim());
                    continue;
                }
            }
            headers.insert(k, v.trim().to_string());
        }
    }

    if files::streams_body(&method, &path) {
        let prefix = reader.buffer().to_vec();
        return Ok(Some(HttpRequest {
            method,
            target: raw_target.to_string(),
            path,
            query,
            headers,
            body: Vec::new(),
            streamed: Some(prefix),
        }));
    }

    let mut body = Vec::new();
    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    if is_chunked {
        loop {
            // The size line (with any chunk extensions) is bounded like a head line.
            let mut sz_line = String::new();
            reader
                .by_ref()
                .take(limits.bytes as u64)
                .read_line(&mut sz_line)
                .map_err(|e| format!("read chunk size: {e}"))?;
            if sz_line.len() >= limits.bytes && !sz_line.ends_with('\n') {
                return Err("chunk size line too long".into());
            }
            let hex = sz_line.trim().split(';').next().unwrap_or("0");
            let sz = usize::from_str_radix(hex, 16)
                .map_err(|_| format!("invalid chunk size '{hex}'"))?;
            if sz == 0 {
                break;
            }
            if body.len().saturating_add(sz) > MAX_REQUEST_BODY_BYTES {
                return Err("request body exceeds 32 MiB limit".into());
            }
            let start = body.len();
            body.resize(start + sz, 0);
            reader
                .read_exact(&mut body[start..])
                .map_err(|e| format!("read chunk bytes: {e}"))?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if let Some(cl_str) = headers.get("content-length") {
        let cl: usize = cl_str.parse().map_err(|_| "invalid Content-Length")?;
        if cl > MAX_REQUEST_BODY_BYTES {
            return Err("request body exceeds 32 MiB limit".into());
        }
        body.resize(cl, 0);
        if cl > 0 {
            reader
                .read_exact(&mut body)
                .map_err(|e| format!("read body: {e}"))?;
        }
    }

    let target = raw_target.to_string();
    Ok(Some(HttpRequest {
        method,
        target,
        path,
        query,
        headers,
        body,
        streamed: None,
    }))
}

pub(super) fn write_response_with_body(
    stream: &mut Conn,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    send_body: bool,
) {
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, X-Api-Key\r\n\
         {}{}\
         Connection: close\r\n\r\n",
        body.len(),
        stream.hsts_line(),
        stream.retry_line()
    );
    let _ = stream.write_all(head.as_bytes());
    if send_body && !body.is_empty() {
        let _ = stream.write_all(body);
    }
    let _ = stream.flush();
}

pub(super) fn write_response(
    stream: &mut Conn,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) {
    write_response_with_body(stream, status, reason, content_type, body, true);
}

pub(super) fn write_json(stream: &mut Conn, status: u16, json: &str) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        429 => "Too Many Requests",
        413 => "Payload Too Large",
        422 => "Unprocessable Content",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        529 => "Overloaded",
        _ => "Internal Server Error",
    };
    write_response(
        stream,
        status,
        reason,
        "application/json; charset=utf-8",
        json.as_bytes(),
    );
}

/// What `GET /health` says. A server that loads, or loads again behind a failed request, is well: only
/// one whose card stays closed until it starts again is not, and one whose worker has failed. Answered without a key,
/// so it says nothing of the fault itself. One that stops, since when, says what it waits for.
// TODO(rusty-bends-overhaul): a server is unwell exactly while it stops, its card is closed for good or its worker has failed.
pub(super) fn health(closed_for_good: bool, worker_failed: bool, stopping: Option<(Instant, fault_exit::Waits)>) -> (u16, String) {
    let unwell = |status, reason, message: &str, more: String| {
        (503, format!(r#"{{"status":"{status}","reason":"{reason}"{more},"error":{{"message":"{message}","type":"server_error","code":503}}}}"#))
    };
    if let Some((since, waits)) = stopping {
        let more = format!(r#","waited_s":{},"limit_s":{}"#, since.elapsed().as_secs(), crate::engine::direct_left::stop_limit().as_secs());
        let (reason, words) = waits.told();
        return unwell("stopping", reason, &format!("the server was asked to stop and {words}"), more);
    }
    if closed_for_good {
        return unwell("error", "card_closed", "the card is closed after a fault; restart the server", String::new());
    }
    if worker_failed {
        return unwell("error", "worker_failed", super::state::WORKER_FAILED, String::new());
    }
    (200, r#"{"status":"ok"}"#.into())
}

pub(super) fn write_error(stream: &mut Conn, status: u16, err_type: &str, msg: &str) {
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":{},\"code\":{}}}}}",
        jq(msg),
        jq(err_type),
        status
    );
    write_json(stream, status, &body);
}

/// An error about one request field, named in `param`.
pub(super) fn write_param_error(stream: &mut Conn, status: u16, err_type: &str, param: &str, msg: &str) {
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":{},\"param\":{},\"code\":{}}}}}",
        jq(msg),
        jq(err_type),
        jq(param),
        status
    );
    write_json(stream, status, &body);
}

pub(super) fn write_sse_headers(stream: &mut Conn) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream; charset=utf-8\r\n\
         Transfer-Encoding: chunked\r\n\
         Cache-Control: no-cache, no-store\r\n\
         X-Accel-Buffering: no\r\n\
         Access-Control-Allow-Origin: *\r\n\
         {}\
         Connection: close\r\n\r\n",
        stream.hsts_line()
    );
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

pub(super) fn write_sse_chunk(stream: &mut Conn, data: &[u8]) -> std::io::Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    // one write per chunk (one TLS record on an HTTPS connection)
    let mut out = Vec::with_capacity(data.len() + 16);
    out.extend_from_slice(format!("{:x}\r\n", data.len()).as_bytes());
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
    stream.write_all(&out)?;
    stream.flush()
}

pub(super) fn write_sse_end(stream: &mut Conn) {
    let _ = stream.write_all(b"0\r\n\r\n");
    let _ = stream.flush();
}

/// The credential a request authenticated with.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Credential<'a> {
    /// The server has no API key: every request is let in.
    Open,
    /// The server's configured key, which the request presented as a Bearer token or as
    /// `x-api-key` (the configured value, never the text the request sent).
    Key(&'a str),
}

/// The credential that lets `req` in, or `None` when it presents none that matches. A request may
/// carry both headers; one of them matching the configured key is enough, and the other is
/// ignored. Authentication (`check_auth`) and file ownership (`files::owner_of`) both read this,
/// so a file always belongs to the key that let its request in, never to a header that did not.
pub(super) fn credential<'a>(cfg: &'a ServerConfig, req: &HttpRequest) -> Option<Credential<'a>> {
    let Some(expected) = cfg.api_key.as_deref() else {
        return Some(Credential::Open);
    };
    let bearer = req
        .headers
        .get("authorization")
        .and_then(|a| a.strip_prefix("Bearer "))
        .is_some_and(|t| key_matches(t.trim(), expected));
    let x_key = req
        .headers
        .get("x-api-key")
        .is_some_and(|k| key_matches(k.trim(), expected));
    (bearer || x_key).then_some(Credential::Key(expected))
}

/// Whether `presented` equals the configured key `expected`, in time that depends only on the
/// length of `expected`: every byte of the key is compared whatever the first mismatch, so the
/// response time does not tell a client how much of a guess was right.
// TODO(rusty-bends-overhaul): key_matches(a, b) == (a == b) for every a and b, and its work depends only on b.len().
pub(super) fn key_matches(presented: &str, expected: &str) -> bool {
    let (p, e) = (presented.as_bytes(), expected.as_bytes());
    let mut diff = u8::from(p.len() != e.len());
    for (i, &b) in e.iter().enumerate() {
        diff = std::hint::black_box(diff | (p.get(i).copied().unwrap_or(0) ^ b));
    }
    diff == 0
}

pub(super) fn check_auth(cfg: &ServerConfig, req: &HttpRequest) -> bool {
    credential(cfg, req).is_some()
}

/// Serves one accepted socket: plain HTTP, or TLS when the client opens with a handshake and the
/// server has a certificate.
pub(super) fn handle_connection(state: Arc<AppState>, tcp: TcpStream) {
    // An address that cannot be read counts as another machine's (the request is redirected).
    let loopback = tcp
        .peer_addr()
        .is_ok_and(|a| a.ip().to_canonical().is_loopback());
    if let Some(stream) = Conn::open(tcp, state.tls.as_ref(), state.cfg.hsts_max_age) {
        handle_request(Arc::clone(&state), stream, loopback);
    }
    // The connection is closed: nothing of a response waits for what follows. After a chat
    // request the engine now gets its idle time (the host-RAM tier's save).
    if state.fault_exit.stopping().is_none() {
        state.idle_work();
    }
}

/// The `Location` that sends a plain-HTTP request to HTTPS on the same host and port: `host` is
/// the request's `Host` header, `target` its request target. `None` when either cannot be used
/// as given (nothing the client sent is reflected unchecked): `host` must be a DNS name, an IPv4
/// address or a bracketed IPv6 address, with an optional port of 1 to 65535; `target` must be a
/// path (`/...`) of visible ASCII. HTTPS answers on the port plain HTTP came in on, so the port
/// is kept, and a `Host` without one means the default HTTP port, 80.
pub(super) fn https_location(host: &str, target: &str) -> Option<String> {
    let host = host.trim();
    let (name, port) = if let Some(rest) = host.strip_prefix('[') {
        let (addr, after) = rest.split_once(']')?;
        addr.parse::<std::net::Ipv6Addr>().ok()?;
        let port = match after {
            "" => None,
            p => Some(p.strip_prefix(':')?),
        };
        (format!("[{}]", addr.to_ascii_lowercase()), port)
    } else {
        let (name, port) = match host.split_once(':') {
            Some((n, p)) => (n, Some(p)),
            None => (host, None),
        };
        let label_ok = |l: &str| {
            !l.is_empty()
                && l.len() <= 63
                && !l.starts_with('-')
                && !l.ends_with('-')
                && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        };
        let bare = name.strip_suffix('.').unwrap_or(name);
        if bare.is_empty() || name.len() > 253 || !bare.split('.').all(label_ok) {
            return None;
        }
        (name.to_ascii_lowercase(), port)
    };
    let port: u16 = match port {
        None => 80,
        Some(p) if !p.is_empty() && p.len() <= 5 && p.bytes().all(|b| b.is_ascii_digit()) => {
            p.parse().ok().filter(|&n| n != 0)?
        }
        Some(_) => return None,
    };
    let target_ok = target.starts_with('/') && target.bytes().all(|b| (0x21..=0x7e).contains(&b));
    if !target_ok {
        return None;
    }
    Some(format!("https://{name}:{port}{target}"))
}

/// Sends a plain-HTTP request to HTTPS: 308 keeps the method and the body for every request
/// (a 301 lets a client turn a POST into a GET). The answer is not cached (`no-store`, like
/// every answer of this server), so a server whose HTTPS is turned off again is reached at once.
pub(super) fn write_https_redirect(stream: &mut Conn, req: &HttpRequest) {
    let host = req.headers.get("host").map_or("", String::as_str);
    let Some(location) = https_location(host, &req.target) else {
        write_error(
            stream,
            400,
            "invalid_request_error",
            "this server answers plain HTTP with a redirect to HTTPS, and needs a valid Host \
             header and a path to build it: open the https:// address instead",
        );
        return;
    };
    let body = format!("Use HTTPS: {location}\n");
    let head = format!(
        "HTTP/1.1 308 Permanent Redirect\r\n\
         Location: {location}\r\n\
         Content-Type: text/plain; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    if req.method != "HEAD" {
        let _ = stream.write_all(body.as_bytes());
    }
    let _ = stream.flush();
}

/// After answering a request that could not be read: half-closes a plain connection, then reads
/// and drops what the client still sends, for at most 2 s and 1 MiB, so closing with its unread bytes does not reset the
/// connection before the client has read the answer.
pub(super) fn drain_refused(stream: &mut Conn) {
    stream.close_writes();
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut left = 1usize << 20;
    let mut buf = [0u8; 8192];
    while left > 0 {
        let Some(wait) = deadline.checked_duration_since(Instant::now()) else {
            return;
        };
        if wait.is_zero() || stream.set_read_timeout(Some(wait)).is_err() {
            return;
        }
        match stream.read(&mut buf) {
            Ok(0) | Err(_) => return,
            Ok(n) => left = left.saturating_sub(n),
        }
    }
}

