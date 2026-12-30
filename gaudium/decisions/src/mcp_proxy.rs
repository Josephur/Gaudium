//! The MCP proxy: which addresses, redirects, headers and sizes pass.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PxStart {
    PxStOff,
    PxStNoList,
    PxStNoKey,
    PxStOn,
}

/// asked:  the proxy flag was given
/// listed: at least one target entry was given
/// open:   an entry allows any target
/// keyed:  the server has an API key
#[inline]
pub fn px_start(asked: bool, listed: bool, open: bool, keyed: bool) -> PxStart {
    match asked {
        false => PxStart::PxStOff,
        true => match listed {
        false => PxStart::PxStNoList,
        true => match open {
        false => PxStart::PxStOn,
        true => match keyed {
        false => PxStart::PxStNoKey,
        true => PxStart::PxStOn,
    },
    },
    },
    }
}

/// The proxy is offered.
#[inline]
pub fn px_start_serves(s: PxStart) -> bool {
    match s {
        PxStart::PxStOn => true,
        _ => false,
    }
}

/// The configuration is refused (the server does not start with it).
#[inline]
pub fn px_start_refuses(s: PxStart) -> bool {
    match s {
        PxStart::PxStNoList => true,
        PxStart::PxStNoKey => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PxSite {
    PxSiteAbsent,
    PxSiteSameOrigin,
    PxSiteNone,
    PxSiteOther,
}

/// site:           the browser's fetch-site statement (absent, same-origin, none = typed by the
///                 person, other = any other value)
/// has_origin:     the request carries an origin
/// origin_is_host: that origin names the host the request was sent to
#[inline]
pub fn px_site_ok(site: PxSite, has_origin: bool, origin_is_host: bool) -> bool {
    match site {
        PxSite::PxSiteSameOrigin => true,
        PxSite::PxSiteNone => true,
        PxSite::PxSiteOther => false,
        PxSite::PxSiteAbsent => match has_origin {
        false => true,
        true => origin_is_host,
    },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PxGate {
    PxGateNoKey,
    PxGateDisabled,
    PxGateForeign,
    PxGateMethod,
    PxGateRun,
}

/// key_ok:    the request carries the server's API key (or the server has none)
/// enabled:   the proxy is offered
/// site_ok:   px_site_ok of the request
/// method_ok: a method the proxy forwards
#[inline]
pub fn px_gate(key_ok: bool, enabled: bool, site_ok: bool, method_ok: bool) -> PxGate {
    match key_ok {
        false => PxGate::PxGateNoKey,
        true => match enabled {
        false => PxGate::PxGateDisabled,
        true => match site_ok {
        false => PxGate::PxGateForeign,
        true => match method_ok {
        false => PxGate::PxGateMethod,
        true => PxGate::PxGateRun,
    },
    },
    },
    }
}

#[inline]
pub fn px_gate_runs(g: PxGate) -> bool {
    match g {
        PxGate::PxGateRun => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PxScheme {
    PxHttp,
    PxHttps,
    PxSchemeOther,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PxUrl {
    PxUrlOk,
    PxUrlScheme,
    PxUrlUser,
    PxUrlHost,
    PxUrlPort,
    PxUrlNoTls,
}

/// A TCP port a client may connect to.
#[inline]
pub fn px_port_ok(port: u64) -> bool {
    ((((port) > (0_u64))) && (((port) <= (65535_u64))))
}

#[inline]
pub fn px_url_rest(user: bool, host_ok: bool, port_ok: bool) -> PxUrl {
    match user {
        true => PxUrl::PxUrlUser,
        false => match host_ok {
        false => PxUrl::PxUrlHost,
        true => match port_ok {
        false => PxUrl::PxUrlPort,
        true => PxUrl::PxUrlOk,
    },
    },
    }
}

/// scheme:    the URL's scheme
/// user:      the URL has a user part (name or password before the host)
/// host_ok:   the host is a well-formed name or address literal
/// port_ok:   px_port_ok of its port
/// tls_ready: the TLS library is loaded
#[inline]
pub fn px_url_check(scheme: PxScheme, user: bool, host_ok: bool, port_ok: bool, tls_ready: bool) -> PxUrl {
    match scheme {
        PxScheme::PxSchemeOther => PxUrl::PxUrlScheme,
        PxScheme::PxHttp => px_url_rest(user, host_ok, port_ok),
        PxScheme::PxHttps => match tls_ready {
        false => PxUrl::PxUrlNoTls,
        true => px_url_rest(user, host_ok, port_ok),
    },
    }
}

#[inline]
pub fn px_url_ok(u: PxUrl) -> bool {
    match u {
        PxUrl::PxUrlOk => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PxAddrClass {
    PxAcPublic,
    PxAcLoopback,
    PxAcPrivate,
    PxAcLinkLocal,
    PxAcNever,
}

#[inline]
pub fn px_ac_public(c: PxAddrClass) -> bool {
    match c {
        PxAddrClass::PxAcPublic => true,
        _ => false,
    }
}

#[inline]
pub fn px_in(x: u64, lo: u64, hi: u64) -> bool {
    ((((x) >= (lo))) && (((x) <= (hi))))
}

#[inline]
pub fn px_eq2(a: u64, x: u64, b: u64, y: u64) -> bool {
    ((((a) == (x))) && (((b) == (y))))
}

#[inline]
pub fn px_eq3(a: u64, x: u64, b: u64, y: u64, c: u64, z: u64) -> bool {
    ((((a) == (x))) && (((((b) == (y))) && (((c) == (z))))))
}

/// The class of the IPv4 address a.b.c.d (each an octet).
#[inline]
pub fn px_v4_class(a: u64, b: u64, c: u64, d: u64) -> PxAddrClass {
    if ((a) == (0_u64)) { PxAddrClass::PxAcNever } else { if ((a) == (10_u64)) { PxAddrClass::PxAcPrivate } else { if ((((a) == (100_u64))) && (px_in(b, 64_u64, 127_u64))) { PxAddrClass::PxAcPrivate } else { if ((a) == (127_u64)) { PxAddrClass::PxAcLoopback } else { if px_eq2(a, 169_u64, b, 254_u64) { PxAddrClass::PxAcLinkLocal } else { if ((((a) == (172_u64))) && (px_in(b, 16_u64, 31_u64))) { PxAddrClass::PxAcPrivate } else { if px_eq3(a, 192_u64, b, 0_u64, c, 0_u64) { PxAddrClass::PxAcPrivate } else { if px_eq3(a, 192_u64, b, 0_u64, c, 2_u64) { PxAddrClass::PxAcPrivate } else { if px_eq3(a, 192_u64, b, 88_u64, c, 99_u64) { PxAddrClass::PxAcNever } else { if px_eq2(a, 192_u64, b, 168_u64) { PxAddrClass::PxAcPrivate } else { if ((((a) == (198_u64))) && (px_in(b, 18_u64, 19_u64))) { PxAddrClass::PxAcPrivate } else { if px_eq3(a, 198_u64, b, 51_u64, c, 100_u64) { PxAddrClass::PxAcPrivate } else { if px_eq3(a, 203_u64, b, 0_u64, c, 113_u64) { PxAddrClass::PxAcPrivate } else { if ((a) >= (224_u64)) { PxAddrClass::PxAcNever } else { PxAddrClass::PxAcPublic } } } } } } } } } } } } } }
}

/// The first eight of ten bytes are zero.
#[inline]
pub fn px_zero4(a: u64, b: u64, c: u64, d: u64) -> bool {
    ((((a) == (0_u64))) && (((((b) == (0_u64))) && (((((c) == (0_u64))) && (((d) == (0_u64))))))))
}

/// Addresses 00xx:… : the IPv4-mapped form, the two translation prefixes, the loopback address.
/// mid_zero: bytes 4 to 7 are zero; tail_zero: bytes 8 and 9 are zero.
#[inline]
pub fn px_v6_low(b1: u64, b2: u64, b3: u64, mid_zero: bool, b5: u64, tail_zero: bool, b10: u64, b11: u64, b12: u64, b13: u64, b14: u64, b15: u64) -> PxAddrClass {
    if ((px_eq3(b1, 0_u64, b2, 0_u64, b3, 0_u64)) && (((mid_zero) && (tail_zero)))) { if px_eq2(b10, 255_u64, b11, 255_u64) { px_v4_class(b12, b13, b14, b15) } else { if ((px_eq2(b10, 0_u64, b11, 0_u64)) && (((px_eq3(b12, 0_u64, b13, 0_u64, b14, 0_u64)) && (((b15) == (1_u64)))))) { PxAddrClass::PxAcLoopback } else { PxAddrClass::PxAcNever } } } else { if px_eq3(b1, 100_u64, b2, 255_u64, b3, 155_u64) { if ((mid_zero) && (((tail_zero) && (px_eq2(b10, 0_u64, b11, 0_u64))))) { px_v4_class(b12, b13, b14, b15) } else { PxAddrClass::PxAcPrivate } } else { PxAddrClass::PxAcNever } }
}

/// Addresses whose first byte is not zero.
#[inline]
pub fn px_v6_high(b0: u64, b1: u64, b2: u64, b3: u64, b4: u64, b5: u64) -> PxAddrClass {
    if px_eq2(b0, 32_u64, b1, 2_u64) { px_v4_class(b2, b3, b4, b5) } else { if ((px_eq2(b0, 32_u64, b1, 1_u64)) && (((b2) <= (1_u64)))) { PxAddrClass::PxAcNever } else { if px_eq2(b0, 32_u64, b1, 1_u64) { if px_eq2(b2, 13_u64, b3, 184_u64) { PxAddrClass::PxAcPrivate } else { PxAddrClass::PxAcPublic } } else { if px_in(b0, 32_u64, 63_u64) { PxAddrClass::PxAcPublic } else { if px_in(b0, 252_u64, 253_u64) { PxAddrClass::PxAcPrivate } else { if ((((b0) == (254_u64))) && (px_in(b1, 128_u64, 191_u64))) { PxAddrClass::PxAcLinkLocal } else { if ((((b0) == (254_u64))) && (((b1) >= (192_u64)))) { PxAddrClass::PxAcPrivate } else { PxAddrClass::PxAcNever } } } } } } }
}

/// The class of an IPv6 address given as its sixteen bytes.
#[inline]
pub fn px_v6_class(b0: u64, b1: u64, b2: u64, b3: u64, b4: u64, b5: u64, b6: u64, b7: u64, b8: u64, b9: u64, b10: u64, b11: u64, b12: u64, b13: u64, b14: u64, b15: u64) -> PxAddrClass {
    if ((b0) == (0_u64)) { px_v6_low(b1, b2, b3, px_zero4(b4, b5, b6, b7), b5, px_eq2(b8, 0_u64, b9, 0_u64), b10, b11, b12, b13, b14, b15) } else { px_v6_high(b0, b1, b2, b3, b4, b5) }
}

/// class:  the address's class
/// listed: the operator listed this target (or a range holding this address) as one that may be
///         non-public
#[inline]
pub fn px_addr_ok(class: PxAddrClass, listed: bool) -> bool {
    match class {
        PxAddrClass::PxAcPublic => true,
        PxAddrClass::PxAcNever => false,
        PxAddrClass::PxAcLoopback => listed,
        PxAddrClass::PxAcPrivate => listed,
        PxAddrClass::PxAcLinkLocal => listed,
    }
}

/// How the allow-list matched the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PxMatch {
    PxMNone,
    PxMEntry,
    PxMRange,
}

/// A target no entry matches is refused before its name is looked up.
#[inline]
pub fn px_match_resolves(m: PxMatch) -> bool {
    match m {
        PxMatch::PxMNone => false,
        _ => true,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PxAddr {
    PxAddrOk,
    PxAddrUnlisted,
    PxAddrOutside,
    PxAddrPrivate,
    PxAddrNever,
}

#[inline]
pub fn px_addr_listed_check(listed: bool) -> PxAddr {
    match listed {
        true => PxAddr::PxAddrOk,
        false => PxAddr::PxAddrPrivate,
    }
}

#[inline]
pub fn px_addr_class_check(class: PxAddrClass, listed: bool) -> PxAddr {
    match class {
        PxAddrClass::PxAcPublic => PxAddr::PxAddrOk,
        PxAddrClass::PxAcNever => PxAddr::PxAddrNever,
        PxAddrClass::PxAcLoopback => px_addr_listed_check(listed),
        PxAddrClass::PxAcPrivate => px_addr_listed_check(listed),
        PxAddrClass::PxAcLinkLocal => px_addr_listed_check(listed),
    }
}

/// m:        PxMNone = no entry; PxMEntry = an entry names the target (a name, a name pattern, the
///           any-target entry, or a range holding the address the URL gives); PxMRange = the target
///           is a name and only ranges could admit it, so each address it resolves to must lie in one
/// in_range: this address lies in a range entry
/// class:    the address's class
/// listed:   as in px_addr_ok
#[inline]
pub fn px_addr_check(m: PxMatch, in_range: bool, class: PxAddrClass, listed: bool) -> PxAddr {
    match m {
        PxMatch::PxMNone => PxAddr::PxAddrUnlisted,
        PxMatch::PxMEntry => px_addr_class_check(class, listed),
        PxMatch::PxMRange => match in_range {
        false => PxAddr::PxAddrOutside,
        true => px_addr_class_check(class, listed),
    },
    }
}

#[inline]
pub fn px_addr_passes(v: PxAddr) -> bool {
    match v {
        PxAddr::PxAddrOk => true,
        _ => false,
    }
}

/// A name may resolve to several addresses: the first refusal is the name's verdict.
#[inline]
pub fn px_addr_join(acc: PxAddr, next: PxAddr) -> PxAddr {
    match acc {
        PxAddr::PxAddrOk => next,
        PxAddr::PxAddrUnlisted => PxAddr::PxAddrUnlisted,
        PxAddr::PxAddrOutside => PxAddr::PxAddrOutside,
        PxAddr::PxAddrPrivate => PxAddr::PxAddrPrivate,
        PxAddr::PxAddrNever => PxAddr::PxAddrNever,
    }
}

/// A prefix length that fits the address family (32 or 128 bits).
#[inline]
pub fn px_net_bits_ok(bits: u64, family_bits: u64) -> bool {
    ((bits) <= (family_bits))
}

/// Of a prefix of `bits` bits, how many are left to compare from byte `index` on.
#[inline]
pub fn px_net_bits_at(bits: u64, index: u64) -> u64 {
    (bits).saturating_sub((index).checked_mul(8_u64).expect("a number past 64 bits"))
}

/// The weight of the lowest compared bit of a byte: 0 when no bit is compared, 1 for all eight.
#[inline]
pub fn px_net_span(bits: u64) -> u64 {
    match bits {
        0_u64 => 0_u64,
        1_u64 => 128_u64,
        2_u64 => 64_u64,
        3_u64 => 32_u64,
        4_u64 => 16_u64,
        5_u64 => 8_u64,
        6_u64 => 4_u64,
        7_u64 => 2_u64,
        _ => 1_u64,
    }
}

#[inline]
pub fn px_net_div_eq(a: u64, b: u64, d: u64) -> bool {
    (({ let __a = a; let __b = d; if __b == 0_u64 { 0_u64 } else { __a / __b } }) == ({ let __a = b; let __b = d; if __b == 0_u64 { 0_u64 } else { __a / __b } }))
}

#[inline]
pub fn px_net_span_wide(a: u64, b: u64, below: u64) -> bool {
    match below {
        0_u64 => ((a) == (b)),
        __rb_n0 @ 1_u64..=u64::MAX => { let q = __rb_n0 - 1_u64; px_net_div_eq(a, b, ((1_u64).checked_add(1_u64).expect("a number past 64 bits")).checked_add(q).expect("a number past 64 bits")) },
    }
}

#[inline]
pub fn px_net_span_match(a: u64, b: u64, span: u64) -> bool {
    match span {
        0_u64 => true,
        __rb_n0 @ 1_u64..=u64::MAX => { let below = __rb_n0 - 1_u64; px_net_span_wide(a, b, below) },
    }
}

/// Bytes a and b agree in their leading `bits` bits (eight or more: in all of them).
#[inline]
pub fn px_net_byte_match(a: u64, b: u64, bits: u64) -> bool {
    px_net_span_match(a, b, px_net_span(bits))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PxRedirect {
    PxRdNone,
    PxRdKeep,
    PxRdMoved,
    PxRdSeeOther,
}

/// The redirect a response status asks for; none without a location to go to.
#[inline]
pub fn px_redirect_kind(status: u64, has_location: bool) -> PxRedirect {
    match has_location {
        false => PxRedirect::PxRdNone,
        true => if ((((status) == (307_u64))) || (((status) == (308_u64)))) { PxRedirect::PxRdKeep } else { if ((((status) == (301_u64))) || (((status) == (302_u64)))) { PxRedirect::PxRdMoved } else { if ((status) == (303_u64)) { PxRedirect::PxRdSeeOther } else { PxRedirect::PxRdNone } } },
    }
}

#[inline]
pub fn px_redirect_follows(k: PxRedirect) -> bool {
    match k {
        PxRedirect::PxRdNone => false,
        _ => true,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PxMethod {
    PxGet,
    PxPost,
    PxDelete,
}

#[inline]
pub fn px_method_eq(a: PxMethod, b: PxMethod) -> bool {
    match (a, b) {
        (PxMethod::PxGet, PxMethod::PxGet) => true,
        (PxMethod::PxPost, PxMethod::PxPost) => true,
        (PxMethod::PxDelete, PxMethod::PxDelete) => true,
        (_, _) => false,
    }
}

/// The method of the request that follows a redirect.
#[inline]
pub fn px_redirect_method(m: PxMethod, k: PxRedirect) -> PxMethod {
    match (m, k) {
        (PxMethod::PxPost, PxRedirect::PxRdSeeOther) => PxMethod::PxGet,
        (PxMethod::PxPost, PxRedirect::PxRdMoved) => PxMethod::PxGet,
        (PxMethod::PxPost, _) => PxMethod::PxPost,
        (PxMethod::PxDelete, PxRedirect::PxRdSeeOther) => PxMethod::PxGet,
        (PxMethod::PxDelete, _) => PxMethod::PxDelete,
        (PxMethod::PxGet, _) => PxMethod::PxGet,
    }
}

/// The request body goes along only while the method stays what the page sent.
#[inline]
pub fn px_redirect_keeps_body(m: PxMethod, k: PxRedirect) -> bool {
    px_method_eq(px_redirect_method(m, k), m)
}

/// With `left` redirects still allowed, may one more be followed, and how many are left then.
#[inline]
pub fn px_redirect_may(left: u64) -> bool {
    match left {
        0_u64 => false,
        __rb_n0 @ 1_u64..=u64::MAX => { let p = __rb_n0 - 1_u64; true },
    }
}

#[inline]
pub fn px_redirect_left(left: u64) -> u64 {
    match left {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let p = __rb_n0 - 1_u64; p },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PxReqHeader {
    PxRhFraming,
    PxRhNeutral,
    PxRhBound,
}

/// prefixed:  the header carries the forwarding prefix and a valid name after it
/// kind:      PxRhFraming = a header that frames the connection or the message, which the proxy
///            writes itself; PxRhNeutral = content negotiation; PxRhBound = any other header: it
///            may carry a credential for the origin the page named
/// same_origin: the request goes to the origin the page named (false after a redirect to another)
#[inline]
pub fn px_req_header_goes(prefixed: bool, kind: PxReqHeader, same_origin: bool) -> bool {
    match prefixed {
        false => false,
        true => match kind {
        PxReqHeader::PxRhFraming => false,
        PxReqHeader::PxRhNeutral => true,
        PxReqHeader::PxRhBound => same_origin,
    },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PxRespHeader {
    PxRpPlain,
    PxRpFraming,
    PxRpCors,
    PxRpState,
    PxRpPolicy,
}

/// kind: PxRpFraming = connection and message framing; PxRpCors = cross-origin grants of the
/// target (they speak for another origin); PxRpState = cookies (they would be set on this server's
/// origin); PxRpPolicy = redirect target, server name and page policies of the target
#[inline]
pub fn px_resp_header_passes(kind: PxRespHeader) -> bool {
    match kind {
        PxRespHeader::PxRpPlain => true,
        _ => false,
    }
}

/// A megabyte count as bytes (`None` past 64 bits).
#[inline]
pub fn px_cap_bytes(mb: u64) -> Option<u64> {
    Some(((mb).checked_mul(1024_u64)?).checked_mul(1024_u64)?)
}

/// A cap the operator may set: at least one unit, at most `most`.
#[inline]
pub fn px_cap_ok(value: u64, most: u64) -> bool {
    ((((value) > (0_u64))) && (((value) <= (most))))
}

/// A request body of `len` bytes is within `cap`.
#[inline]
pub fn px_body_fits(len: u64, cap: u64) -> bool {
    ((len) <= (cap))
}

/// Of `incoming` response bytes, with `sent` already forwarded, how many may still go out.
#[inline]
pub fn px_resp_take(sent: u64, incoming: u64, cap: u64) -> u64 {
    (incoming).min((cap).saturating_sub(sent))
}

/// The response is longer than the cap: it is cut after px_resp_take bytes.
#[inline]
pub fn px_resp_cut(sent: u64, incoming: u64, cap: u64) -> bool {
    ((incoming) > ((cap).saturating_sub(sent)))
}

/// Time left of a limit (zero once it has passed).
#[inline]
pub fn px_time_left(elapsed: u64, limit: u64) -> u64 {
    (limit).saturating_sub(elapsed)
}

#[inline]
pub fn px_expired(elapsed: u64, limit: u64) -> bool {
    ((elapsed) >= (limit))
}

/// How long one read from the target may block: no longer than what is left of the idle limit and
/// of the total limit, and no longer than `tick` (the interval at which the proxy looks up).
#[inline]
pub fn px_read_wait(idle_left: u64, total_left: u64, tick: u64) -> u64 {
    (tick).min((idle_left).min(total_left))
}

/// An event stream that has been quiet for `quiet` gets a comment line every `every` (a front end
/// between the page and this server may cut a connection that carries nothing). A comment may
/// only start where a line starts, and only an event stream has comments.
#[inline]
pub fn px_keepalive_due(is_event_stream: bool, at_line_start: bool, quiet: u64, every: u64) -> bool {
    ((is_event_stream) && (((at_line_start) && (((((every) > (0_u64))) && (((quiet) >= (every))))))))
}

/// How long the proxy may wait before it looks whether a keep-alive line is due: what is left of
/// the interval where a line could be written, the whole interval elsewhere.
#[inline]
pub fn px_keepalive_wait(is_event_stream: bool, at_line_start: bool, quiet: u64, every: u64) -> u64 {
    match (is_event_stream, at_line_start) {
        (true, true) => (every).min((every).saturating_sub(quiet)),
        (_, _) => every,
    }
}

/// was:   the flag before this hop (true for the request the page sent)
/// stays: the target of this hop is of the origin the page named
#[inline]
pub fn px_hop_same_origin(was: bool, stays: bool) -> bool {
    match was {
        false => false,
        true => stays,
    }
}

/// How long one write to the page may block.
#[inline]
pub fn px_write_wait(idle_left: u64, total_left: u64) -> u64 {
    (idle_left).min(total_left)
}

/// The page took nothing for the whole idle limit, or the exchange is out of time: the write is
/// not tried again and the exchange ends.
#[inline]
pub fn px_write_gives_up(idle_left: u64, total_left: u64) -> bool {
    ((px_write_wait(idle_left, total_left)) == (0_u64))
}
