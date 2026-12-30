//! HTTP/1.1 upstream request/response-head exchange, redirect following (`open_exchange`), and
//! `/cors-proxy` route handler (`handle`) for [`McpProxy`].

use std::io::{self, Read, Write};
use std::time::Duration;

use super::super::conn::Conn;
use super::super::{jq, HttpRequest};
use super::headers::{forwarded_headers, request_hosts};
use super::target::{parse_target, resolve_location, shown_url, Target};
use super::wire::{
    find_head_end, method_name, ms_since, parse_head, timed_out, write_proxy_error, Head, Instant,
    Upstream,
};
use super::{Failure, McpProxy, MAX_HEAD_BYTES};
use crate::core::proxy::{self as rule, Gate, Method};
use crate::core::server_names as names;

/// An exchange with a target that has its answer's head.
pub(super) struct Opened {
    pub(super) up: Upstream,
    /// What was read past the head.
    pub(super) buf: Vec<u8>,
    pub(super) head: Head,
    /// The target that answered (after any redirects).
    pub(super) target: Target,
    pub(super) started: Instant,
}

/// Why an exchange got no answer.
pub(super) enum Stopped {
    /// The rules refused it (status, reason).
    Refused(u16, String),
    /// The target could not be reached or did not answer properly.
    Unreachable(String),
}

impl McpProxy {
    /// Sends one request and reads the head of the answer. What was read past the head is left
    /// in `buf`.
    #[allow(clippy::too_many_arguments)]
    fn exchange(
        &self,
        up: &mut Upstream,
        t: &Target,
        method: Method,
        headers: &[(String, String)],
        body: Option<&[u8]>,
        buf: &mut Vec<u8>,
        started: Instant,
    ) -> Result<Head, Failure> {
        let unreachable = |e: String| Failure::Unreachable(format!("{}: {e}", t.authority()));
        let mut out = format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\n",
            method_name(method),
            t.path,
            t.authority()
        );
        for (k, v) in headers {
            out.push_str(&format!("{k}: {v}\r\n"));
        }
        if !headers.iter().any(|h| h.0 == "user-agent") {
            out.push_str("User-Agent: gaudium-mcp-proxy\r\n");
        }
        if body.is_some() || method == Method::PxPost {
            out.push_str(&format!(
                "Content-Length: {}\r\n",
                body.map_or(0, <[u8]>::len)
            ));
        }
        out.push_str("Connection: close\r\n\r\n");
        up.write_all(out.as_bytes())
            .and_then(|()| up.write_all(body.unwrap_or(&[])))
            .and_then(|()| up.flush())
            .map_err(|e| unreachable(format!("sending the request failed: {e}")))?;

        let waited_from = Instant::now();
        loop {
            if let Some(end) = find_head_end(buf) {
                let head =
                    parse_head(&String::from_utf8_lossy(&buf[..end])).map_err(unreachable)?;
                buf.drain(..end);
                if (100..200).contains(&head.status) && head.status != 101 {
                    continue; // an interim answer: the real one follows
                }
                return Ok(head);
            }
            if buf.len() > MAX_HEAD_BYTES {
                return Err(unreachable("the response head is too long".into()));
            }
            let idle_left = rule::time_left(ms_since(waited_from), self.limits.idle_ms);
            let total_left = rule::time_left(ms_since(started), self.limits.total_ms);
            if rule::expired(ms_since(waited_from), self.limits.idle_ms)
                || rule::expired(ms_since(started), self.limits.total_ms)
            {
                return Err(unreachable(format!(
                    "no answer within {} s",
                    ms_since(waited_from) / 1000
                )));
            }
            up.set_read_timeout(rule::read_wait(idle_left, total_left, self.limits.idle_ms));
            let mut chunk = [0u8; 8192];
            match up.read(&mut chunk) {
                Ok(0) => return Err(unreachable("the connection closed before an answer".into())),
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(e) if timed_out(&e) || e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(unreachable(format!("reading the answer failed: {e}"))),
            }
        }
    }

    /// The route handler. `key_ok`: the request carries the server's API key, or there is none.
    pub fn handle(&self, req: &HttpRequest, key_ok: bool, stream: &mut Conn) {
        // No write to the page outlasts the exchange's limits, the proxy's own short answers
        // included (`write_page` bounds each write of a relayed answer more closely). The
        // connection ends with the exchange (`Connection: close`), so the bound is not undone.
        let _ = stream.set_write_timeout(Some(Duration::from_millis(
            rule::write_wait(self.limits.idle_ms, self.limits.total_ms).max(1),
        )));
        let method = match req.method.as_str() {
            "GET" => Some(Method::PxGet),
            "POST" => Some(Method::PxPost),
            "DELETE" => Some(Method::PxDelete),
            _ => None,
        };
        let caller = self.caller(req, key_ok);
        let url = req.query.get("url").map(String::as_str).unwrap_or("");
        let refuse = |stream: &mut Conn, status: u16, kind: &str, why: String| {
            self.note(
                &self.refused,
                format!("refused {} {}: {why}", req.method, shown_url(url)),
                format!(
                    "\"result\":\"refused\",\"method\":{},\"url\":{},\"status\":{status},\"reason\":{}",
                    jq(&req.method),
                    jq(&shown_url(url)),
                    jq(&why)
                ),
            );
            write_proxy_error(stream, status, kind, &format!("mcp proxy: {why}"));
        };
        let method = match (
            rule::gate(
                caller.key_ok,
                self.enabled(),
                caller.site_ok,
                method.is_some(),
            ),
            method,
        ) {
            (Gate::PxGateRun, Some(m)) => m,
            (Gate::PxGateNoKey, _) => {
                super::super::write_error(
                    stream,
                    401,
                    "authentication_error",
                    "invalid or missing API key",
                );
                return;
            }
            (Gate::PxGateDisabled, _) => {
                write_proxy_error(
                    stream,
                    403,
                    "feature_disabled",
                    "mcp proxy: this server was started without --mcp-proxy",
                );
                return;
            }
            (Gate::PxGateForeign, _) if !caller.hosts_ours => {
                let (host, forwarded) = request_hosts(req);
                let shown = |h: Option<&String>| {
                    shown_url(h.map_or("none", String::as_str))
                        .chars()
                        .take(120)
                        .collect::<String>()
                };
                let named = if !names::hosts_fit(&host, &forwarded) {
                    format!(
                        "the request names more than {} hosts in front-end headers, or more than {} bytes of names",
                        names::MAX_FORWARDED_HOSTS,
                        names::MAX_NAME_BYTES
                    )
                } else if names::request_ours(&host, &[], &self.own_names) {
                    format!(
                        "a front-end header names a host that is not one of this server's names (X-Forwarded-Host: {}, Forwarded: {})",
                        shown(req.headers.get("x-forwarded-host")),
                        shown(req.headers.get("forwarded"))
                    )
                } else {
                    format!(
                        "the request names the host {}, which is not one of this server's names",
                        shown(req.headers.get("host"))
                    )
                };
                return refuse(
                    stream,
                    403,
                    "permission_error",
                    format!(
                        "{named}: it may come from a page of another site that points its own name at this server. Its names are {}, its addresses, and the names given with --server-name",
                        self.server_names.join(", ")
                    ),
                );
            }
            (Gate::PxGateForeign, _) => {
                let origin = req
                    .headers
                    .get("origin")
                    .map_or("another site", String::as_str);
                return refuse(
                    stream,
                    403,
                    "permission_error",
                    format!(
                        "the request comes from a page of another origin ({}), not from this server's own page",
                        shown_url(origin).chars().take(120).collect::<String>()
                    ),
                );
            }
            (Gate::PxGateMethod, _) | (Gate::PxGateRun, None) => {
                return refuse(
                    stream,
                    405,
                    "invalid_request_error",
                    format!(
                        "method {} is not forwarded (GET, POST and DELETE are)",
                        req.method
                    ),
                );
            }
        };
        if url.is_empty() {
            return refuse(
                stream,
                400,
                "invalid_request_error",
                "missing 'url' parameter".into(),
            );
        }
        let tls_state = self.tls.as_ref().map(|_| ()).map_err(String::as_str);
        let target = match parse_target(url, tls_state) {
            Ok(t) => t,
            Err(why) => return refuse(stream, 400, "invalid_request_error", why),
        };
        if !rule::body_fits(req.body.len() as u64, self.limits.max_request) {
            return refuse(
                stream,
                413,
                "invalid_request_error",
                format!(
                    "the request body of {} bytes exceeds the limit of {} bytes",
                    req.body.len(),
                    self.limits.max_request
                ),
            );
        }

        let body: Option<&[u8]> = (!req.body.is_empty()).then_some(req.body.as_slice());
        let headers = |same_origin: bool| forwarded_headers(req, same_origin);
        let opened = match self.open_exchange(target, method, body, &headers, Instant::now()) {
            Ok(o) => o,
            Err(Stopped::Refused(status, why)) => {
                return refuse(stream, status, "permission_error", why);
            }
            Err(Stopped::Unreachable(why)) => {
                write_proxy_error(
                    stream,
                    502,
                    "upstream_error",
                    &format!("proxy error: {why}"),
                );
                return;
            }
        };
        let Opened {
            up,
            buf,
            head,
            target,
            started,
        } = opened;
        self.relay(stream, up, buf, &head, &target, started);
    }

    /// Opens an exchange with a target: every address it resolves to checked, the request sent,
    /// and redirects followed as far as the rules allow. `headers(same_origin)` gives the
    /// headers of a hop (once a redirect left the origin first named, `same_origin` is false and
    /// the headers bound to that origin stay behind). An answer is counted as proxied, a target
    /// that could not be reached as failed; a refusal is left to the caller to count.
    pub(super) fn open_exchange(
        &self,
        mut target: Target,
        mut method: Method,
        mut body: Option<&[u8]>,
        headers: &dyn Fn(bool) -> Vec<(String, String)>,
        started: Instant,
    ) -> Result<Opened, Stopped> {
        let tls_state = self.tls.as_ref().map(|_| ()).map_err(String::as_str);
        let named_origin = target.origin();
        let mut same_origin = true;
        let mut redirects_left = self.limits.redirects;
        let mut hop = 0u32;
        loop {
            let prefix = if hop == 0 {
                String::new()
            } else {
                format!("redirect to {}: ", target.shown())
            };
            let step = self.checked_addresses(&target).and_then(|addrs| {
                let mut up = self.connect(&target, &addrs)?;
                let mut buf = Vec::new();
                let head = self.exchange(
                    &mut up,
                    &target,
                    method,
                    &headers(same_origin),
                    body,
                    &mut buf,
                    started,
                )?;
                Ok((up, buf, head))
            });
            let (up, buf, head) = match step {
                Ok(x) => x,
                Err(Failure::Refused(status, why)) => {
                    return Err(Stopped::Refused(status, format!("{prefix}{why}")));
                }
                Err(Failure::Unreachable(why)) => {
                    self.note(
                        &self.failed,
                        format!("failed {} {}: {why}", method_name(method), target.shown()),
                        format!(
                            "\"result\":\"failed\",\"method\":{},\"url\":{},\"reason\":{}",
                            jq(method_name(method)),
                            jq(&target.shown()),
                            jq(&why)
                        ),
                    );
                    return Err(Stopped::Unreachable(why));
                }
            };

            let location = head.get("location").filter(|l| !l.trim().is_empty());
            let kind = rule::redirect_kind(head.status, location.is_some());
            if let (true, Some(location)) = (rule::redirect_follows(kind), location) {
                drop(up);
                if !rule::redirect_may(redirects_left) {
                    return Err(Stopped::Refused(
                        403,
                        format!("too many redirects (more than {})", self.limits.redirects),
                    ));
                }
                redirects_left = rule::redirect_left(redirects_left);
                let next = match parse_target(&resolve_location(&target, location), tls_state) {
                    Ok(t) => t,
                    Err(why) => {
                        return Err(Stopped::Refused(
                            403,
                            format!("redirect from {}: {why}", target.shown()),
                        ))
                    }
                };
                crate::log_behind!(
                    "[mcp-proxy] redirect {} {} -> {}",
                    head.status,
                    target.shown(),
                    next.shown()
                );
                if !rule::redirect_keeps_body(method, kind) {
                    body = None;
                }
                method = rule::redirect_method(method, kind);
                // once a redirect left the origin the page named, its headers stay behind
                same_origin = rule::hop_same_origin(same_origin, next.origin() == named_origin);
                target = next;
                hop += 1;
                continue;
            }

            self.note(
                &self.proxied,
                format!(
                    "{} {} -> {}",
                    method_name(method),
                    target.shown(),
                    head.status
                ),
                format!(
                    "\"result\":\"proxied\",\"method\":{},\"url\":{},\"status\":{}",
                    jq(method_name(method)),
                    jq(&target.shown()),
                    head.status
                ),
            );
            return Ok(Opened {
                up,
                buf,
                head,
                target,
                started,
            });
        }
    }
}
