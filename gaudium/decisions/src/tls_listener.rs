//! HTTPS: whether it starts, which protocol a connection speaks and what plain HTTP gets.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LsStart {
    LsStOff,
    LsStHalf,
    LsStNoLib,
    LsStBadFiles,
    LsStOn,
}

/// cert, key: the certificate file and the key file were given
/// lib_ok:    the TLS library was found and has what is needed
/// files_ok:  the library accepted the two files (they parse and belong together)
#[inline]
pub fn ls_start(cert: bool, key: bool, lib_ok: bool, files_ok: bool) -> LsStart {
    match (cert, key) {
        (false, false) => LsStart::LsStOff,
        (true, false) => LsStart::LsStHalf,
        (false, true) => LsStart::LsStHalf,
        (true, true) => match lib_ok {
        false => LsStart::LsStNoLib,
        true => match files_ok {
        false => LsStart::LsStBadFiles,
        true => LsStart::LsStOn,
    },
    },
    }
}

/// The server answers TLS connections.
#[inline]
pub fn ls_start_serves_tls(s: LsStart) -> bool {
    match s {
        LsStart::LsStOn => true,
        _ => false,
    }
}

/// The configuration is refused (the server does not start with it): one file without the other,
/// or files the library does not accept.
#[inline]
pub fn ls_start_refuses(s: LsStart) -> bool {
    match s {
        LsStart::LsStHalf => true,
        LsStart::LsStBadFiles => true,
        _ => false,
    }
}

/// The server starts and says that HTTPS was asked for and is not offered (no TLS library on this
/// machine).
#[inline]
pub fn ls_start_warns(s: LsStart) -> bool {
    match s {
        LsStart::LsStNoLib => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LsProto {
    LsPlain,
    LsTls,
    LsDrop,
}

/// A TLS connection opens with a handshake record, whose first byte is 22; no HTTP request line
/// starts with that byte.
#[inline]
pub fn ls_is_hello(first_byte: u64) -> bool {
    ((first_byte) == (22_u64))
}

/// hello:     ls_is_hello of the first byte the client sent
/// tls_ready: the server serves TLS
#[inline]
pub fn ls_proto(hello: bool, tls_ready: bool) -> LsProto {
    match hello {
        false => LsProto::LsPlain,
        true => match tls_ready {
        true => LsProto::LsTls,
        false => LsProto::LsDrop,
    },
    }
}

#[inline]
pub fn ls_proto_is_tls(p: LsProto) -> bool {
    match p {
        LsProto::LsTls => true,
        _ => false,
    }
}

#[inline]
pub fn ls_proto_is_plain(p: LsProto) -> bool {
    match p {
        LsProto::LsPlain => true,
        _ => false,
    }
}

/// What --tls-http asks for plain-HTTP requests while the server serves TLS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LsHttpMode {
    LsHttpRedirect,
    LsHttpAllow,
    LsHttpStrict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LsPlainAct {
    LsPlainServe,
    LsPlainRedirect,
}

/// What a request on a connection of protocol p gets. A TLS connection is always answered; the
/// rest is about plain HTTP.
/// p:         the connection's protocol (ls_proto)
/// tls_ready: the server serves TLS (ls_start_serves_tls)
/// mode:      --tls-http
/// loopback:  the client connected over this machine's loopback interface
#[inline]
pub fn ls_plain_act(p: LsProto, tls_ready: bool, mode: LsHttpMode, loopback: bool) -> LsPlainAct {
    match p {
        LsProto::LsTls => LsPlainAct::LsPlainServe,
        _ => match tls_ready {
        false => LsPlainAct::LsPlainServe,
        true => match mode {
        LsHttpMode::LsHttpAllow => LsPlainAct::LsPlainServe,
        LsHttpMode::LsHttpStrict => LsPlainAct::LsPlainRedirect,
        LsHttpMode::LsHttpRedirect => match loopback {
        true => LsPlainAct::LsPlainServe,
        false => LsPlainAct::LsPlainRedirect,
    },
    },
    },
    }
}

/// The request is answered (not redirected).
#[inline]
pub fn ls_plain_served(a: LsPlainAct) -> bool {
    match a {
        LsPlainAct::LsPlainServe => true,
        LsPlainAct::LsPlainRedirect => false,
    }
}

/// The response carries Strict-Transport-Security. Only a TLS connection may: a browser ignores the
/// header over plain HTTP, and a plain answer that set it could be forged by anyone on the path.
#[inline]
pub fn ls_sends_hsts(p: LsProto) -> bool {
    match p {
        LsProto::LsTls => true,
        _ => false,
    }
}
