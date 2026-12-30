//! Proxy request/response header filtering, same-origin / DNS-rebinding caller checks
//! (`Caller`), and `--server-name` parsing.

use std::net::{Ipv4Addr, Ipv6Addr};

use super::super::HttpRequest;
use super::target::{host_name_ok, parse_port};
use super::HEADER_PREFIX;
use crate::core::proxy::{self as rule, ReqHeader, RespHeader, Site};
use crate::core::server_names::{self as names, NamedHost, OwnNames};

/// A header name made of token characters only.
pub(super) fn header_name_ok(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

pub(super) fn header_value_ok(value: &str) -> bool {
    value.chars().all(|c| c == '\t' || !c.is_control())
}

/// The kind of a request header the page asks to forward (its name without the prefix, in lower
/// case).
pub(super) fn req_header_kind(name: &str) -> ReqHeader {
    match name {
        "host"
        | "content-length"
        | "transfer-encoding"
        | "connection"
        | "keep-alive"
        | "te"
        | "trailer"
        | "upgrade"
        | "accept-encoding"
        | "expect"
        | "proxy-authorization"
        | "proxy-authenticate"
        | "proxy-connection" => ReqHeader::PxRhFraming,
        "accept"
        | "content-type"
        | "accept-language"
        | "mcp-protocol-version"
        | "user-agent"
        | "last-event-id" => ReqHeader::PxRhNeutral,
        _ => ReqHeader::PxRhBound,
    }
}

/// The kind of a response header of the target (name in lower case).
pub(super) fn resp_header_kind(name: &str) -> RespHeader {
    match name {
        "transfer-encoding" | "content-length" | "connection" | "keep-alive" | "trailer"
        | "upgrade" | "proxy-authenticate" | "proxy-connection" => RespHeader::PxRpFraming,
        "set-cookie" | "set-cookie2" | "clear-site-data" => RespHeader::PxRpState,
        "server"
        | "location"
        | "refresh"
        | "content-security-policy"
        | "content-security-policy-report-only"
        | "strict-transport-security"
        | "alt-svc"
        | "service-worker-allowed"
        | "x-content-type-options"
        | "cache-control"
        | "x-accel-buffering" => RespHeader::PxRpPolicy,
        n if n.starts_with("access-control-") => RespHeader::PxRpCors,
        _ => RespHeader::PxRpPlain,
    }
}

/// The headers that go to the target on this hop (names in lower case, without the prefix).
pub(super) fn forwarded_headers(req: &HttpRequest, same_origin: bool) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = req
        .headers
        .iter()
        .filter_map(|(k, v)| {
            let name = k.strip_prefix(HEADER_PREFIX);
            let prefixed = name.is_some_and(header_name_ok) && header_value_ok(v);
            let name = name.unwrap_or(k);
            rule::req_header_goes(prefixed, req_header_kind(name), same_origin)
                .then(|| (name.to_string(), v.clone()))
        })
        .collect();
    out.sort();
    out
}

/// The verdicts of the request a proxied exchange is made for: the route's own request, or the
/// Messages request whose `mcp_servers` the server reaches for the client. Every exchange,
/// through the route or of the server's own, is decided by the same verified gate on these.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) struct Caller {
    /// The request carries the server's API key, or the server has none.
    pub key_ok: bool,
    /// Every host the request names is an address or one of the server's own names
    /// (`hn_request_ours`): it was not sent to a name another site points at this server.
    pub hosts_ours: bool,
    /// The request names this server and passes the site rule (`hn_site_ok` of `hosts_ours` and
    /// `px_site_ok`): it was not sent by a page of another site.
    pub site_ok: bool,
}

impl Caller {
    /// The verdicts of `req` for a server whose own names are `own`. `key_ok`: it carries the
    /// server's API key, or there is none.
    pub(super) fn of(req: &HttpRequest, key_ok: bool, own: &OwnNames) -> Caller {
        let (site, has_origin, origin_is_host) = request_site(req);
        let (host, forwarded) = request_hosts(req);
        let hosts_ours = names::request_ours(&host, &forwarded, own);
        Caller {
            key_ok,
            hosts_ours,
            site_ok: names::site_ok(hosts_ours, rule::site_ok(site, has_origin, origin_is_host)),
        }
    }
}

/// What the request's own headers say about where it comes from.
fn request_site(req: &HttpRequest) -> (Site, bool, bool) {
    let site = match req.headers.get("sec-fetch-site").map(|s| s.trim()) {
        None => Site::PxSiteAbsent,
        Some(s) if s.eq_ignore_ascii_case("same-origin") => Site::PxSiteSameOrigin,
        Some(s) if s.eq_ignore_ascii_case("none") => Site::PxSiteNone,
        Some(_) => Site::PxSiteOther,
    };
    let origin = req.headers.get("origin").map(|s| s.trim());
    let origin_is_host = origin.is_some_and(|o| origin_is_request_host(o, req));
    (site, origin.is_some(), origin_is_host)
}

/// The origin names the host this request was sent to: the request's own `Host`, or the host a
/// front end says it received the request for (`X-Forwarded-Host`, `Forwarded: host=`). Those
/// hosts are themselves checked against the server's own names (`request_hosts`).
fn origin_is_request_host(origin: &str, req: &HttpRequest) -> bool {
    let Some((scheme, authority)) = origin.split_once("://") else {
        return false;
    };
    let default_port = match scheme.to_ascii_lowercase().as_str() {
        "http" => ":80",
        "https" => ":443",
        _ => "",
    };
    let normal = |a: &str| {
        let a = a.trim().trim_matches('"').to_ascii_lowercase();
        match a.strip_suffix(default_port) {
            Some(bare) if !default_port.is_empty() => bare.to_string(),
            _ => a,
        }
    };
    let want = normal(authority);
    if want.is_empty() {
        return false;
    }
    let mut named: Vec<String> = Vec::new();
    if let Some(h) = req.headers.get("host") {
        named.push(normal(h));
    }
    if let Some(h) = req.headers.get("x-forwarded-host") {
        named.extend(h.split(',').map(normal));
    }
    if let Some(f) = req.headers.get("forwarded") {
        for part in f.split([',', ';']) {
            if let Some((k, v)) = part.split_once('=') {
                if k.trim().eq_ignore_ascii_case("host") {
                    named.push(normal(v));
                }
            }
        }
    }
    named.iter().any(|n| *n == want)
}

/// One host as a header names it: `name`, `name:port`, an IPv4 address with or without a port,
/// or a bracketed IPv6 address with or without one. A `Forwarded` value may be quoted. The name's
/// bytes are kept as sent, without its port and root dot; the decision crate compares them.
pub(super) fn named_host(raw: &str) -> NamedHost {
    let v = raw.trim();
    let v = v
        .strip_prefix('"')
        .and_then(|r| r.strip_suffix('"'))
        .unwrap_or(v);
    let port_ok = |p: &str| parse_port(p).is_some();
    if let Some(rest) = v.strip_prefix('[') {
        let Some((inside, after)) = rest.split_once(']') else {
            return NamedHost::Bad;
        };
        let port_fits = after.is_empty() || after.strip_prefix(':').is_some_and(port_ok);
        return if inside.parse::<Ipv6Addr>().is_ok() && port_fits {
            NamedHost::Addr
        } else {
            NamedHost::Bad
        };
    }
    let host = match v.rsplit_once(':') {
        Some((h, p)) if port_ok(p) => h,
        Some(_) => return NamedHost::Bad,
        None => v,
    };
    if host.parse::<Ipv4Addr>().is_ok() {
        return NamedHost::Addr;
    }
    let name = host.strip_suffix('.').unwrap_or(host);
    if host_name_ok(name) {
        NamedHost::Name(name.as_bytes().to_vec())
    } else {
        NamedHost::Bad
    }
}

/// The hosts a request names: its `Host` header, and those a front end says it received the
/// request for (`X-Forwarded-Host`, `Forwarded: host=`). A missing `Host` is unreadable.
pub(super) fn request_hosts(req: &HttpRequest) -> (NamedHost, Vec<NamedHost>) {
    let host = req
        .headers
        .get("host")
        .map_or(NamedHost::Bad, |h| named_host(h));
    let mut forwarded = Vec::new();
    if let Some(h) = req.headers.get("x-forwarded-host") {
        forwarded.extend(h.split(',').map(named_host));
    }
    if let Some(f) = req.headers.get("forwarded") {
        for part in f.split([',', ';']) {
            if let Some((k, v)) = part.split_once('=') {
                if k.trim().eq_ignore_ascii_case("host") {
                    forwarded.push(named_host(v));
                }
            }
        }
    }
    (host, forwarded)
}

/// `--server-name` values (comma-separated lists, repeatable): the DNS names, lower case. An
/// address is accepted and needs no entry (every address passes).
pub(super) fn parse_server_names(raw: &[String]) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for list in raw {
        let parsed =
            crate::tls_cert::parse_names(list).map_err(|e| format!("--server-name {e}"))?;
        for n in parsed {
            if let crate::tls_cert::CertName::Dns(d) = n {
                if !out.contains(&d) {
                    out.push(d);
                }
            }
        }
    }
    Ok(out)
}
