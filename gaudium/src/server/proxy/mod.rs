//! The MCP proxy: `GET | POST | DELETE /cors-proxy?url=<target>`.
//!
//! The Web UI's MCP client runs in the browser. A browser cannot read an MCP server that sends
//! no CORS headers, cannot reach one that only the server's machine reaches, and an HTTPS page
//! cannot call a plain-HTTP one at all. Through this route the server makes the request instead
//! and passes the answer back as it arrives (Streamable HTTP: JSON or an event stream).
//!
//! A route that fetches a URL named by the request is a forwarder inside the operator's
//! network, so every decision about a request is taken by the decision crate
//! (`gaudium/decisions/src/mcp_proxy.rs`, through `core::proxy`): whether the proxy is offered, whether a
//! request runs, whether a target and each address it resolves to may be connected to,
//! redirects, headers, and the size and time caps. This module is the shell around those
//! decisions: text parsing, name lookup, sockets, TLS and the HTTP exchange with the target.
//!
//! A request must also name this server (`gaudium/decisions/src/server_names.rs`, through
//! `core::server_names`): its `Host`, and every host a front end names for it, is an address or
//! one of the server's own names (`localhost`, `--server-name`, the names of the HTTPS
//! certificate). A page of another site that points its own name at this server's address (DNS
//! rebinding) sends an origin and a `Host` that agree, but its `Host` is its own name.
//!
//! The wire contract with the page (`ui/js/lib/mcp.js`):
//! - `url` is the absolute `http://` or `https://` URL of the target;
//! - only request headers named `x-gaudium-proxy-header-<name>` go to the target, as `<name>`;
//! - the target's status, headers (see `headers::resp_header_kind`) and body come back unchanged;
//! - a request the proxy refuses is answered with a JSON error whose message starts with
//!   `mcp proxy: `; a target that could not be reached with one that starts with `proxy error: `.

use std::collections::VecDeque;
use std::io;
#[cfg(test)]
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
#[cfg(test)]
use std::time::Instant;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[cfg(test)]
use super::conn::Conn;
use super::{jq, HttpRequest};
#[cfg(test)]
use crate::core::proxy::Method;
use crate::core::proxy::{self as rule, AddrClass, AddrVerdict, ListMatch, Scheme, Start};
#[cfg(test)]
use crate::core::server_names::{self as names, NamedHost};
use crate::core::server_names::OwnNames;
use crate::tls::TlsClient;

mod exchange;
mod headers;
mod relay;
mod target;
mod wire;

#[cfg(test)]
#[path = "../proxy_tests.rs"]
mod tests;

pub(super) use headers::Caller;
pub(super) use relay::Fetched;
pub use target::ProxyOptions;

use headers::parse_server_names;
use target::{entry_text, parse_entries, Entry, Pattern, Target};
use wire::Upstream;

#[cfg(test)]
use headers::named_host;
#[cfg(test)]
use target::{parse_entry, parse_target, resolve_location, shown_url};
#[cfg(test)]
use wire::{body_step, find_head_end, ChunkState, Framing, Step};

/// Request headers with this prefix are forwarded to the target without it.
pub(super) const HEADER_PREFIX: &str = "x-gaudium-proxy-header-";

const DEFAULT_MAX_RESPONSE_MB: u64 = 64;
const DEFAULT_IDLE_TIMEOUT_S: u64 = 600;
/// Largest `--mcp-proxy-max-mb` and `--mcp-proxy-timeout` values.
const MOST_RESPONSE_MB: u64 = 65_536;
const MOST_IDLE_TIMEOUT_S: u64 = 86_400;

/// Largest request body forwarded.
const MAX_REQUEST_BYTES: u64 = 8 << 20;
const CONNECT_TIMEOUT_MS: u64 = 10_000;
/// Longest one proxied exchange may last, however lively.
const TOTAL_TIMEOUT_MS: u64 = 3_600_000;
const MAX_REDIRECTS: u64 = 3;
/// An event stream that carries nothing gets a comment line this often, so that a front end
/// between the page and this server does not cut it as idle (common idle limits are 60 to 100 s).
const KEEPALIVE_MS: u64 = 20_000;
/// Largest response head of a target.
const MAX_HEAD_BYTES: usize = 64 * 1024;
/// Largest piece of the answer handed to one write call to the page (one TLS record), so that
/// each call is bounded by the time left of the exchange.
const PAGE_WRITE_PIECE: usize = 16 * 1024;
/// Decisions kept for `GET /gaudium/proxy`.
const RECENT_KEPT: usize = 50;

// ================================================================================================
// The proxy
// ================================================================================================

/// The limits of one proxied exchange (tests shorten them).
#[derive(Debug, Clone, Copy)]
struct Limits {
    max_request: u64,
    max_response: u64,
    connect_ms: u64,
    idle_ms: u64,
    total_ms: u64,
    keepalive_ms: u64,
    redirects: u64,
}

type Resolver = Box<dyn Fn(&str, u16) -> io::Result<Vec<IpAddr>> + Send + Sync>;

fn system_resolver(host: &str, port: u16) -> io::Result<Vec<IpAddr>> {
    let mut out: Vec<IpAddr> = Vec::new();
    for a in (host, port).to_socket_addrs()? {
        if !out.contains(&a.ip()) {
            out.push(a.ip());
        }
    }
    Ok(out)
}

/// Why a request got no answer from a target.
enum Failure {
    /// The proxy did not try (status, reason): `mcp proxy: <reason>`.
    Refused(u16, String),
    /// The target could not be reached or did not answer properly: `proxy error: <reason>`.
    Unreachable(String),
}

pub(super) struct McpProxy {
    start: Start,
    allow: Vec<Entry>,
    allow_private: Vec<Entry>,
    limits: Limits,
    /// The TLS client for HTTPS targets, or what is missing on this machine.
    tls: Result<TlsClient, String>,
    resolver: Resolver,
    /// The server's own names a request's hosts are compared with (`localhost` first), as shown
    /// and as the decision crate compares them.
    server_names: Vec<String>,
    own_names: OwnNames,
    proxied: AtomicU64,
    refused: AtomicU64,
    failed: AtomicU64,
    /// Answers ended because the page stopped reading them.
    stalled: AtomicU64,
    recent: Mutex<VecDeque<String>>,
}

impl McpProxy {
    /// A proxy that is off (a server started without `--mcp-proxy`).
    #[cfg(test)]
    pub fn disabled() -> McpProxy {
        McpProxy::new(&ProxyOptions::default(), false).expect("the default options are valid")
    }

    /// Builds the proxy from its options. `keyed`: the server has an API key. The error is the
    /// reason the server does not start with these options.
    pub fn new(opts: &ProxyOptions, keyed: bool) -> Result<McpProxy, String> {
        let allow = parse_entries("--mcp-proxy-allow", &opts.allow)?;
        let allow_private = parse_entries("--mcp-proxy-allow-private", &opts.allow_private)?;
        let mut server_names = vec!["localhost".to_string()];
        for n in parse_server_names(&opts.server_names)? {
            if !server_names.contains(&n) {
                server_names.push(n);
            }
        }
        if allow_private.iter().any(Entry::is_open) {
            return Err(
                "--mcp-proxy-allow-private with '*' or a /0 range: name the private targets (hosts, addresses or ranges); every private address at once is not accepted"
                    .into(),
            );
        }
        if !rule::cap_ok(opts.max_response_mb, MOST_RESPONSE_MB) {
            return Err(format!(
                "--mcp-proxy-max-mb {}: must be between 1 and {MOST_RESPONSE_MB}",
                opts.max_response_mb
            ));
        }
        if !rule::cap_ok(opts.idle_timeout_s, MOST_IDLE_TIMEOUT_S) {
            return Err(format!(
                "--mcp-proxy-timeout {}: must be between 1 and {MOST_IDLE_TIMEOUT_S} seconds",
                opts.idle_timeout_s
            ));
        }
        let listed = !allow.is_empty() || !allow_private.is_empty();
        let open = allow.iter().chain(&allow_private).any(Entry::is_open);
        let start = rule::start(opts.enabled, listed, open, keyed);
        match start {
            Start::PxStNoList => {
                return Err(
                    "--mcp-proxy needs the targets it may reach: add --mcp-proxy-allow <hosts> (public MCP servers) or --mcp-proxy-allow-private <hosts> (MCP servers on this machine or the local network)"
                        .into(),
                )
            }
            Start::PxStNoKey => {
                return Err(
                    "--mcp-proxy with a list that allows any target ('*' or a /0 range) needs --api-key: without a key everyone who reaches the port could use the server as an open forwarder. Name the targets, or set a key"
                        .into(),
                )
            }
            Start::PxStOff | Start::PxStOn => {}
        }
        debug_assert!(!rule::start_refused(start));
        let tls = if rule::start_serves(start) {
            TlsClient::new(opts.ca_file.as_deref())
        } else {
            Err("the proxy is off".into())
        };
        if let (true, Some(ca), Err(e)) = (rule::start_serves(start), &opts.ca_file, &tls) {
            // a trust file that was asked for and cannot be used is a configuration error
            return Err(format!("--mcp-proxy-ca {}: {e}", ca.display()));
        }
        Ok(McpProxy {
            start,
            allow,
            allow_private,
            limits: Limits {
                max_request: MAX_REQUEST_BYTES,
                max_response: rule::cap_bytes(opts.max_response_mb),
                connect_ms: CONNECT_TIMEOUT_MS,
                idle_ms: opts.idle_timeout_s.saturating_mul(1000),
                total_ms: TOTAL_TIMEOUT_MS,
                keepalive_ms: KEEPALIVE_MS,
                redirects: MAX_REDIRECTS,
            },
            tls,
            resolver: Box::new(system_resolver),
            own_names: OwnNames::new(&server_names),
            server_names,
            proxied: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            stalled: AtomicU64::new(0),
            recent: Mutex::new(VecDeque::new()),
        })
    }

    /// Adds names the server is also opened by (the DNS names of its HTTPS certificate). A
    /// wildcard or malformed name is skipped: it is listed with `--server-name` if wanted.
    pub fn add_server_names(&mut self, extra: &[String]) {
        for raw in extra {
            if let Ok(crate::tls_cert::CertName::Dns(d)) = crate::tls_cert::parse_name(raw) {
                if !self.server_names.contains(&d) {
                    self.server_names.push(d);
                }
            }
        }
        self.own_names = OwnNames::new(&self.server_names);
    }

    /// The verdicts of `req` (`Caller`), its hosts compared with this server's own names.
    /// `key_ok`: it carries the server's API key, or there is none.
    pub(super) fn caller(&self, req: &HttpRequest, key_ok: bool) -> Caller {
        Caller::of(req, key_ok, &self.own_names)
    }

    /// The proxy is offered (`/props` reports this).
    pub fn enabled(&self) -> bool {
        rule::start_serves(self.start)
    }

    /// One line for the server's start-up message; `None` when the proxy is off.
    pub fn summary(&self, keyed: bool) -> Option<String> {
        self.enabled().then(|| {
            format!(
                "MCP proxy on: {} target entr{}, {} of them private; https targets: {}; requests must name this server by an address or by {} (--server-name adds names){}",
                self.allow.len() + self.allow_private.len(),
                if self.allow.len() + self.allow_private.len() == 1 {
                    "y"
                } else {
                    "ies"
                },
                self.allow_private.len(),
                match &self.tls {
                    Ok(_) => "yes".to_string(),
                    Err(e) => format!("no ({e})"),
                },
                self.server_names.join(", "),
                if keyed {
                    ""
                } else {
                    "; no API key is set, so everyone who reaches this port reaches those targets"
                }
            )
        })
    }

    fn note(&self, counter: &AtomicU64, line: String, entry: String) {
        counter.fetch_add(1, Ordering::Relaxed);
        crate::log_behind!("[mcp-proxy] {line}");
        let at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let mut recent = self.recent.lock().unwrap_or_else(|e| e.into_inner());
        recent.push_back(format!("{{\"time\":{at},{entry}}}"));
        while recent.len() > RECENT_KEPT {
            recent.pop_front();
        }
    }

    /// `GET /gaudium/proxy`: the configuration, counters and the last decisions.
    pub fn status_json(&self) -> String {
        let list = |entries: &[Entry]| {
            entries
                .iter()
                .map(|e| jq(&entry_text(e)))
                .collect::<Vec<_>>()
                .join(",")
        };
        let recent = self
            .recent
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{{\"enabled\":{},\"allow\":[{}],\"allow_private\":[{}],\"server_names\":[{}],\"https_targets\":{},\
             \"limits\":{{\"max_request_bytes\":{},\"max_response_bytes\":{},\"connect_timeout_ms\":{},\
             \"idle_timeout_ms\":{},\"total_timeout_ms\":{},\"keepalive_ms\":{},\"max_redirects\":{}}},\
             \"counts\":{{\"proxied\":{},\"refused\":{},\"failed\":{},\"stalled\":{}}},\"recent\":[{}]}}",
            self.enabled(),
            list(&self.allow),
            list(&self.allow_private),
            self.server_names
                .iter()
                .map(|n| jq(n))
                .collect::<Vec<_>>()
                .join(","),
            self.tls.is_ok(),
            self.limits.max_request,
            self.limits.max_response,
            self.limits.connect_ms,
            self.limits.idle_ms,
            self.limits.total_ms,
            self.limits.keepalive_ms,
            self.limits.redirects,
            self.proxied.load(Ordering::Relaxed),
            self.refused.load(Ordering::Relaxed),
            self.failed.load(Ordering::Relaxed),
            self.stalled.load(Ordering::Relaxed),
            recent,
        )
    }

    /// How the lists match a target as its URL gives it.
    fn list_match(&self, t: &Target) -> ListMatch {
        let mut entries = self.allow.iter().chain(&self.allow_private);
        if entries.clone().any(|e| e.names(t)) {
            ListMatch::PxMEntry
        } else if t.literal.is_none()
            && entries.any(|e| matches!(e.pat, Pattern::Net(..)) && e.port_fits(t.port))
        {
            // a name, and ranges that could admit it: decided on the addresses it resolves to
            ListMatch::PxMRange
        } else {
            ListMatch::PxMNone
        }
    }

    /// The operator listed this target, or a range holding this address, as one that may be
    /// non-public.
    fn private_listed(&self, t: &Target, ip: IpAddr) -> bool {
        self.allow_private.iter().any(|e| {
            e.holds(ip, t.port)
                || (e.port_fits(t.port)
                    && match &e.pat {
                        Pattern::Name(n) => t.literal.is_none() && t.host == *n,
                        Pattern::Suffix(s) => t.literal.is_none() && t.host.ends_with(s.as_str()),
                        _ => false,
                    })
        })
    }

    /// The addresses of a target that may be connected to: every address the name resolves to,
    /// each one checked. One refused address refuses the target.
    fn checked_addresses(&self, t: &Target) -> Result<Vec<IpAddr>, Failure> {
        let m = self.list_match(t);
        let host_port = format!("{}:{}", t.host, t.port);
        if !rule::match_resolves(m) {
            return Err(Failure::Refused(
                403,
                format!(
                    "target {host_port} is not in the allow-list (--mcp-proxy-allow, --mcp-proxy-allow-private)"
                ),
            ));
        }
        let addrs = match t.literal {
            Some(ip) => vec![ip],
            None => (self.resolver)(&t.host, t.port)
                .map_err(|e| Failure::Unreachable(format!("cannot resolve {}: {e}", t.host)))?,
        };
        let mut verdict: Option<AddrVerdict> = None;
        let mut culprit: Option<(IpAddr, AddrClass)> = None;
        for ip in &addrs {
            let class = rule::addr_class(*ip);
            let in_range = self
                .allow
                .iter()
                .chain(&self.allow_private)
                .any(|e| e.holds(*ip, t.port));
            let v = rule::addr_check(m, in_range, class, self.private_listed(t, *ip));
            if culprit.is_none() && !rule::addr_passes(v) {
                culprit = Some((*ip, class));
            }
            verdict = Some(match verdict {
                None => v,
                Some(acc) => rule::addr_join(acc, v),
            });
        }
        let Some(verdict) = verdict else {
            return Err(Failure::Unreachable(format!("{} has no address", t.host)));
        };
        if rule::addr_passes(verdict) {
            return Ok(addrs);
        }
        let (ip, class) = culprit.unwrap_or((addrs[0], AddrClass::PxAcNever));
        let what = match class {
            AddrClass::PxAcLoopback => "a loopback address",
            AddrClass::PxAcPrivate => "a private address",
            AddrClass::PxAcLinkLocal => {
                "a link-local address (where instance-metadata endpoints live)"
            }
            AddrClass::PxAcNever => "an address that is never connected to",
            AddrClass::PxAcPublic => "a public address",
        };
        let at = if t.literal.is_some() {
            format!("{ip} is {what}")
        } else {
            format!("{} resolves to {ip}, {what}", t.host)
        };
        let why = match verdict {
            AddrVerdict::PxAddrUnlisted => format!(
                "target {host_port} is not in the allow-list (--mcp-proxy-allow, --mcp-proxy-allow-private)"
            ),
            AddrVerdict::PxAddrOutside => format!(
                "{} resolves to {ip}, outside the address ranges of the allow-list (a name admitted through a range must resolve only inside the ranges)",
                t.host
            ),
            AddrVerdict::PxAddrPrivate => {
                format!("{at}: not allowed without --mcp-proxy-allow-private")
            }
            AddrVerdict::PxAddrNever | AddrVerdict::PxAddrOk => format!("{at}: not allowed"),
        };
        Err(Failure::Refused(403, why))
    }

    /// Connects to the first checked address that answers, and starts TLS for an https target
    /// (the name of the URL is sent and verified, whatever address the socket went to).
    fn connect(&self, t: &Target, addrs: &[IpAddr]) -> Result<Upstream, Failure> {
        let mut last = String::from("no address");
        for ip in addrs {
            let sa = SocketAddr::new(*ip, t.port);
            match TcpStream::connect_timeout(&sa, Duration::from_millis(self.limits.connect_ms)) {
                Ok(tcp) => {
                    let _ = tcp.set_nodelay(true);
                    let _ = tcp.set_write_timeout(Some(Duration::from_secs(60)));
                    let _ =
                        tcp.set_read_timeout(Some(Duration::from_millis(self.limits.connect_ms)));
                    if t.scheme != Scheme::PxHttps {
                        return Ok(Upstream::Plain(tcp));
                    }
                    let client = self.tls.as_ref().map_err(|e| {
                        Failure::Refused(403, format!("https targets cannot be reached: {e}"))
                    })?;
                    return client
                        .connect(tcp, &t.host)
                        .map(Upstream::Tls)
                        .map_err(|e| Failure::Unreachable(format!("{}: {e}", t.authority())));
                }
                Err(e) => last = format!("{sa}: {e}"),
            }
        }
        Err(Failure::Unreachable(format!(
            "cannot connect to {} ({last})",
            t.authority()
        )))
    }
}
