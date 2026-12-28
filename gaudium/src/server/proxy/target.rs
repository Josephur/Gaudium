//! Proxy CLI configuration (`ProxyOptions`), allow-list pattern parsing/matching, and target
//! URL parsing, redirect resolution, and credential-redacted display helpers.

use std::net::IpAddr;
use std::path::PathBuf;

use crate::core::proxy::{self as rule, Scheme, UrlVerdict};

use super::{DEFAULT_IDLE_TIMEOUT_S, DEFAULT_MAX_RESPONSE_MB};

/// The proxy's settings as given on the command line.
#[derive(Debug, Clone)]
pub struct ProxyOptions {
    /// `--mcp-proxy`
    pub enabled: bool,
    /// `--mcp-proxy-allow`: targets that may be reached.
    pub allow: Vec<String>,
    /// `--mcp-proxy-allow-private`: targets that may be reached although their address is
    /// loopback, private or link-local.
    pub allow_private: Vec<String>,
    /// `--mcp-proxy-max-mb`: largest response forwarded.
    pub max_response_mb: u64,
    /// `--mcp-proxy-timeout`: longest silence of a target, in seconds.
    pub idle_timeout_s: u64,
    /// `--mcp-proxy-ca`: certificate authorities trusted for HTTPS targets besides the system's.
    pub ca_file: Option<PathBuf>,
    /// `--server-name`: names this server is opened by, besides `localhost` and addresses.
    pub server_names: Vec<String>,
}

impl Default for ProxyOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            allow: Vec::new(),
            allow_private: Vec::new(),
            max_response_mb: DEFAULT_MAX_RESPONSE_MB,
            idle_timeout_s: DEFAULT_IDLE_TIMEOUT_S,
            ca_file: None,
            server_names: Vec::new(),
        }
    }
}

// ================================================================================================
// Allow-list entries
// ================================================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Pattern {
    /// `*`: any target.
    Any,
    /// `*.example.com`: names under a domain (stored with its leading dot).
    Suffix(String),
    /// `mcp.example.com`
    Name(String),
    /// An address or an address range (`192.0.2.7`, `192.0.2.0/24`, `fd00::/8`).
    Net(IpAddr, u64),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Entry {
    pub(super) pat: Pattern,
    /// `Some`: the entry is for this port only.
    pub(super) port: Option<u16>,
}

pub(super) fn host_name_ok(h: &str) -> bool {
    !h.is_empty()
        && h.len() <= 253
        && h.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
}

/// A host as it is compared: lower case, without the root dot (`example.com.` is `example.com`,
/// so the dotted form cannot slip past an entry).
fn normal_host(h: &str) -> String {
    h.trim_end_matches('.').to_ascii_lowercase()
}

pub(super) fn parse_port(p: &str) -> Option<u16> {
    (!p.is_empty() && p.len() <= 5 && p.bytes().all(|b| b.is_ascii_digit()))
        .then(|| p.parse::<u16>().ok())
        .flatten()
        .filter(|p| *p != 0)
}

/// One entry of `--mcp-proxy-allow` / `--mcp-proxy-allow-private`: `*`, `*.domain`, `host`,
/// `host:port`, an address (`192.0.2.7`, `192.0.2.7:8931`, `[2001:db8::1]:8931`) or an address
/// range (`192.0.2.0/24`, `fd00::/8`).
pub(super) fn parse_entry(raw: &str) -> Result<Entry, String> {
    let e = raw.trim();
    let bad = |why: &str| Err(format!("'{e}': {why}"));
    if e == "*" {
        return Ok(Entry {
            pat: Pattern::Any,
            port: None,
        });
    }
    if let Some((net, bits)) = e.split_once('/') {
        let Ok(net) = net.trim_matches(['[', ']']).parse::<IpAddr>() else {
            return bad("the part before '/' is not an address");
        };
        let Some(bits) = bits
            .parse::<u64>()
            .ok()
            .filter(|b| rule::net_bits_ok(net, *b))
        else {
            return bad("the part after '/' is not a prefix length of that address family");
        };
        return Ok(Entry {
            pat: Pattern::Net(net, bits),
            port: None,
        });
    }
    let full = |ip: IpAddr| Pattern::Net(ip, if ip.is_ipv4() { 32 } else { 128 });
    if let Some(rest) = e.strip_prefix('[') {
        let Some((addr, after)) = rest.split_once(']') else {
            return bad("'[' without ']'");
        };
        let Ok(ip) = addr.parse::<IpAddr>() else {
            return bad("not an address between the brackets");
        };
        let port = match after.strip_prefix(':') {
            None if after.is_empty() => None,
            Some(p) => match parse_port(p) {
                Some(p) => Some(p),
                None => return bad("not a port after ':'"),
            },
            None => return bad("unexpected text after ']'"),
        };
        return Ok(Entry {
            pat: full(ip),
            port,
        });
    }
    if let Ok(ip) = e.parse::<IpAddr>() {
        return Ok(Entry {
            pat: full(ip),
            port: None,
        });
    }
    let (host, port) = match e.rsplit_once(':') {
        Some((h, p)) => match parse_port(p) {
            Some(p) => (h, Some(p)),
            None => return bad("not a port after ':'"),
        },
        None => (e, None),
    };
    if let Ok(ip) = host.parse::<IpAddr>() {
        return Ok(Entry {
            pat: full(ip),
            port,
        });
    }
    if let Some(domain) = host.strip_prefix("*.") {
        let domain = normal_host(domain);
        if !host_name_ok(&domain) {
            return bad("not a domain after '*.'");
        }
        return Ok(Entry {
            pat: Pattern::Suffix(format!(".{domain}")),
            port,
        });
    }
    let name = normal_host(host);
    if !host_name_ok(&name) {
        return bad("not a host name, an address or a range");
    }
    Ok(Entry {
        pat: Pattern::Name(name),
        port,
    })
}

pub(super) fn parse_entries(flag: &str, raw: &[String]) -> Result<Vec<Entry>, String> {
    raw.iter()
        .flat_map(|s| s.split(','))
        .filter(|s| !s.trim().is_empty())
        .map(|s| parse_entry(s).map_err(|e| format!("{flag} {e}")))
        .collect()
}

impl Entry {
    pub(super) fn port_fits(&self, port: u16) -> bool {
        self.port.is_none_or(|p| p == port)
    }

    /// The entry names the target as the URL gives it.
    pub(super) fn names(&self, t: &Target) -> bool {
        self.port_fits(t.port)
            && match &self.pat {
                Pattern::Any => true,
                Pattern::Suffix(s) => t.literal.is_none() && t.host.ends_with(s.as_str()),
                Pattern::Name(n) => t.literal.is_none() && t.host == *n,
                Pattern::Net(net, bits) => t
                    .literal
                    .is_some_and(|ip| rule::net_contains(*net, *bits, ip)),
            }
    }

    /// The entry is a range that holds `ip`.
    pub(super) fn holds(&self, ip: IpAddr, port: u16) -> bool {
        self.port_fits(port)
            && matches!(&self.pat, Pattern::Net(net, bits) if rule::net_contains(*net, *bits, ip))
    }

    /// The entry allows any target.
    pub(super) fn is_open(&self) -> bool {
        match &self.pat {
            Pattern::Any => true,
            Pattern::Net(_, bits) => *bits == 0,
            _ => false,
        }
    }
}

pub(super) fn entry_text(e: &Entry) -> String {
    let host = match &e.pat {
        Pattern::Any => "*".to_string(),
        Pattern::Suffix(s) => format!("*{s}"),
        Pattern::Name(n) => n.clone(),
        Pattern::Net(ip, bits) => {
            let full = if ip.is_ipv4() { 32 } else { 128 };
            match (*bits == full, ip, e.port) {
                (true, IpAddr::V6(_), Some(_)) => format!("[{ip}]"),
                (true, _, _) => ip.to_string(),
                (false, _, _) => format!("{ip}/{bits}"),
            }
        }
    };
    match e.port {
        Some(p) => format!("{host}:{p}"),
        None => host,
    }
}

// ================================================================================================
// The target URL
// ================================================================================================

#[derive(Debug, Clone)]
pub(super) struct Target {
    pub(super) scheme: Scheme,
    /// The host as compared: lower case, no brackets, no root dot.
    pub(super) host: String,
    /// The host is an address literal.
    pub(super) literal: Option<IpAddr>,
    pub(super) port: u16,
    /// Path and query, starting with `/`.
    pub(super) path: String,
}

impl Target {
    fn scheme_name(&self) -> &'static str {
        if self.scheme == Scheme::PxHttps {
            "https"
        } else {
            "http"
        }
    }

    fn default_port(&self) -> u16 {
        if self.scheme == Scheme::PxHttps {
            443
        } else {
            80
        }
    }

    /// `host` or `host:port` as the Host header carries it.
    pub(super) fn authority(&self) -> String {
        let host = match self.literal {
            Some(IpAddr::V6(_)) => format!("[{}]", self.host),
            _ => self.host.clone(),
        };
        if self.port == self.default_port() {
            host
        } else {
            format!("{host}:{}", self.port)
        }
    }

    pub(super) fn origin(&self) -> String {
        format!("{}://{}", self.scheme_name(), self.authority())
    }

    /// The URL for logs and messages: without its query, which may hold a credential.
    pub(super) fn shown(&self) -> String {
        let path = self.path.split('?').next().unwrap_or("/");
        format!("{}{path}", self.origin())
    }
}

/// Parses a target URL. `tls`: `Ok` when HTTPS targets can be reached, else what is missing.
/// The error is the reason the URL is refused.
pub(super) fn parse_target(url: &str, tls: Result<(), &str>) -> Result<Target, String> {
    // nothing that could end a line or a token of the request written to the target
    if let Some(c) = url
        .chars()
        .find(|c| c.is_control() || *c == ' ' || *c == '\u{fffd}')
    {
        return Err(format!(
            "the target URL holds a character that is not allowed (U+{:04X})",
            c as u32
        ));
    }
    let (scheme_text, rest) = url.split_once("://").unwrap_or(("", url));
    let scheme = match scheme_text.to_ascii_lowercase().as_str() {
        "http" => Scheme::PxHttp,
        "https" => Scheme::PxHttps,
        _ => Scheme::PxSchemeOther,
    };
    let rest = rest.split('#').next().unwrap_or("");
    let cut = rest.find(['/', '?']).unwrap_or(rest.len());
    let (authority, path) = rest.split_at(cut);
    let has_user = authority.contains('@');
    // `[address]` or `[address]:port`, else `host` or `host:port`
    let (host_text, port_text, bracketed) = match authority.strip_prefix('[') {
        Some(inner) => match inner.split_once(']') {
            Some((h, "")) => (h, None, true),
            Some((h, after)) if after.starts_with(':') => (h, Some(&after[1..]), true),
            _ => ("", None, true),
        },
        None => match authority.rsplit_once(':') {
            Some((h, p)) => (h, Some(p), false),
            None => (authority, None, false),
        },
    };
    let host = normal_host(host_text);
    let literal = host.parse::<IpAddr>().ok();
    // an IPv6 literal is written in brackets, and only an IPv6 literal is
    let host_ok = match (bracketed, literal) {
        (true, Some(IpAddr::V6(_))) | (false, Some(IpAddr::V4(_))) => true,
        (false, None) => host_name_ok(&host),
        _ => false,
    };
    let default_port = if scheme == Scheme::PxHttps { 443 } else { 80 };
    // out of range reads as 0, which is not a port
    let port: u64 = match port_text {
        None | Some("") => default_port,
        Some(p) if p.len() <= 5 && p.bytes().all(|b| b.is_ascii_digit()) => p.parse().unwrap_or(0),
        Some(_) => 0,
    };
    // the text before `://` is shown only when it is a scheme: it could hold a user part
    let shown_scheme = if scheme_text.is_empty() {
        "none"
    } else if scheme_ok(scheme_text) {
        scheme_text
    } else {
        "not a scheme"
    };
    match rule::url_check(scheme, has_user, host_ok, port, tls.is_ok()) {
        UrlVerdict::PxUrlOk => {}
        UrlVerdict::PxUrlScheme => {
            return Err(format!(
                "the target URL must start with http:// or https:// (scheme: {shown_scheme})"
            ))
        }
        UrlVerdict::PxUrlUser => {
            return Err("a user name or password in the target URL is not supported".into())
        }
        UrlVerdict::PxUrlHost => return Err("the target URL has no valid host".into()),
        UrlVerdict::PxUrlPort => return Err("the target URL has no valid port".into()),
        UrlVerdict::PxUrlNoTls => {
            return Err(format!(
                "https targets cannot be reached: {}",
                tls.err().unwrap_or("TLS is not available")
            ))
        }
    }
    // bytes outside ASCII travel percent-encoded
    let mut clean = String::with_capacity(path.len() + 1);
    if !path.starts_with('/') {
        clean.push('/');
    }
    for b in path.bytes() {
        if b.is_ascii() {
            clean.push(b as char);
        } else {
            clean.push_str(&format!("%{b:02X}"));
        }
    }
    Ok(Target {
        scheme,
        host,
        literal,
        port: port as u16,
        path: clean,
    })
}

/// A URI scheme name (RFC 3986, section 3.1), of a length worth showing.
fn scheme_ok(s: &str) -> bool {
    s.len() <= 32
        && s.bytes().next().is_some_and(|b| b.is_ascii_alphabetic())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

/// The URL a `Location` header points to, resolved against the whole URL of the request that
/// got it (RFC 3986, section 5.2): a reference with a scheme stands alone, `//host...` keeps the
/// scheme, `/path` the authority, a relative path is merged with the base's directory, `?query`
/// keeps the path, `#fragment` and the empty reference keep path and query; dot segments are
/// removed. The result is a URL to check like any other target (`parse_target`).
pub(super) fn resolve_location(base: &Target, location: &str) -> String {
    // the parts of the reference (RFC 3986, appendix B)
    let r = location.trim();
    let (r, fragment) = match r.split_once('#') {
        Some((r, f)) => (r, Some(f)),
        None => (r, None),
    };
    let (r, query) = match r.split_once('?') {
        Some((r, q)) => (r, Some(q)),
        None => (r, None),
    };
    let (scheme, r) = match r.find(':') {
        Some(i) if i > 0 && !r[..i].contains('/') => (Some(&r[..i]), &r[i + 1..]),
        _ => (None, r),
    };
    let (authority, path) = match r.strip_prefix("//") {
        Some(rest) => {
            let cut = rest.find('/').unwrap_or(rest.len());
            (Some(&rest[..cut]), &rest[cut..])
        }
        None => (None, r),
    };
    let (base_path, base_query) = match base.path.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (base.path.as_str(), None),
    };

    // the target (section 5.2.2); the base always has an authority and a path that starts with `/`
    let (scheme, authority, path, query) = if let Some(s) = scheme {
        (
            s.to_string(),
            authority.map(str::to_string),
            remove_dot_segments(path),
            query,
        )
    } else if let Some(a) = authority {
        (
            base.scheme_name().to_string(),
            Some(a.to_string()),
            remove_dot_segments(path),
            query,
        )
    } else {
        let (path, query) = if path.is_empty() {
            (base_path.to_string(), query.or(base_query))
        } else if path.starts_with('/') {
            (remove_dot_segments(path), query)
        } else {
            // merged with the base's directory (section 5.2.3)
            let dir = &base_path[..base_path.rfind('/').map_or(0, |i| i + 1)];
            (remove_dot_segments(&format!("{dir}{path}")), query)
        };
        (
            base.scheme_name().to_string(),
            Some(base.authority()),
            path,
            query,
        )
    };

    // recomposed (section 5.3)
    let mut out = format!("{scheme}:");
    if let Some(a) = authority {
        out.push_str("//");
        out.push_str(&a);
    }
    out.push_str(&path);
    if let Some(q) = query {
        out.push('?');
        out.push_str(q);
    }
    if let Some(f) = fragment {
        out.push('#');
        out.push_str(f);
    }
    out
}

/// A path without its `.` and `..` segments (RFC 3986, section 5.2.4).
fn remove_dot_segments(path: &str) -> String {
    let mut input = path;
    // each segment with the `/` before it
    let mut out: Vec<&str> = Vec::new();
    loop {
        if let Some(rest) = input.strip_prefix("../") {
            input = rest;
        } else if let Some(rest) = input.strip_prefix("./") {
            input = rest;
        } else if input.starts_with("/./") {
            input = &input[2..];
        } else if input == "/." {
            input = "/";
        } else if input.starts_with("/../") {
            input = &input[3..];
            out.pop();
        } else if input == "/.." {
            input = "/";
            out.pop();
        } else if input == "." || input == ".." {
            input = "";
        } else if input.is_empty() {
            break;
        } else {
            let from = usize::from(input.starts_with('/'));
            let end = input[from..].find('/').map_or(input.len(), |i| i + from);
            out.push(&input[..end]);
            input = &input[end..];
        }
    }
    out.concat()
}

/// A URL as the request gave it, for logs and messages: cut at its query and fragment (they may
/// hold a credential), without a user part, and shortened. Any text is accepted, also one that is
/// not a valid URL.
pub(super) fn shown_url(url: &str) -> String {
    without_user(url.split(['?', '#']).next().unwrap_or(""))
        .chars()
        .filter(|c| !c.is_control())
        .take(200)
        .collect()
}

/// `url` without the user part of its authority (`user:password@`): everything up to the last
/// `@` of the authority is left out. The authority starts after the scheme and the slashes that
/// follow it, or at the start of the text when there is no `scheme:/` (so a malformed URL loses
/// its user part too), and ends at the first `/`, `\`, `?` or `#`.
fn without_user(url: &str) -> String {
    let after_scheme = match url.find(':') {
        Some(i) if scheme_ok(&url[..i]) => i + 1,
        _ => 0,
    };
    let rest = &url[after_scheme..];
    let slashes = rest.len() - rest.trim_start_matches(['/', '\\']).len();
    // `scheme:` without slashes may be no scheme at all (`user:password@host`)
    let start = if slashes > 0 || after_scheme == 0 {
        after_scheme + slashes
    } else {
        0
    };
    let len = url[start..]
        .find(['/', '\\', '?', '#'])
        .unwrap_or(url.len() - start);
    match url[start..start + len].rfind('@') {
        Some(at) => format!("{}{}", &url[..start], &url[start + at + 1..]),
        None => url.to_string(),
    }
}
