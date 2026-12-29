//! Upstream socket/TLS stream wrapper, HTTP/1.1 response head parser, chunked/length body
//! framing decoder, and proxy error/chunk writers.

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

#[cfg(test)]
pub(super) use super::tests::ProxyTestInstant as Instant;
#[cfg(not(test))]
pub(super) use std::time::Instant;

use super::super::conn::Conn;
use super::super::jq;
use super::headers::{header_name_ok, header_value_ok};
use super::MAX_HEAD_BYTES;
use crate::core::proxy::Method;
use crate::tls::TlsStream;

pub(super) enum Upstream {
    Plain(TcpStream),
    Tls(TlsStream),
}

impl Upstream {
    pub(super) fn set_read_timeout(&self, ms: u64) {
        let t = Some(Duration::from_millis(ms.max(1)));
        let _ = match self {
            Upstream::Plain(s) => s.set_read_timeout(t),
            Upstream::Tls(s) => s.set_read_timeout(t),
        };
        #[cfg(test)]
        super::tests::record_read_wait(ms.max(1));
    }
}

impl Read for Upstream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        #[cfg(test)]
        super::tests::wait_for_target();
        let result = match self {
            Upstream::Plain(s) => s.read(buf),
            Upstream::Tls(s) => s.read(buf),
        };
        #[cfg(test)]
        if result.as_ref().is_err_and(timed_out) {
            super::tests::advance_proxy_clock();
        }
        result
    }
}

impl Write for Upstream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Upstream::Plain(s) => s.write(buf),
            Upstream::Tls(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match self {
            Upstream::Plain(s) => s.flush(),
            Upstream::Tls(s) => s.flush(),
        }
    }
}

pub(super) fn timed_out(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    )
}

/// The head of a target's response.
pub(super) struct Head {
    pub(super) status: u16,
    pub(super) reason: String,
    /// `(name in lower case, name as sent, value)`
    pub(super) headers: Vec<(String, String, String)>,
}

impl Head {
    pub(super) fn get(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|h| h.0 == name)
            .map(|h| h.2.as_str())
    }
}

pub(super) fn find_head_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|i| i + 4)
        .or_else(|| buf.windows(2).position(|w| w == b"\n\n").map(|i| i + 2))
}

pub(super) fn parse_head(text: &str) -> Result<Head, String> {
    let mut lines = text.lines();
    let status_line = lines.next().unwrap_or("");
    let mut parts = status_line.splitn(3, ' ');
    let version = parts.next().unwrap_or("");
    let status = parts
        .next()
        .filter(|s| s.len() == 3)
        .and_then(|s| s.parse::<u16>().ok())
        .filter(|s| (100..=599).contains(s));
    let (true, Some(status)) = (version.starts_with("HTTP/1."), status) else {
        return Err("the target did not answer with HTTP/1.1".into());
    };
    let reason: String = parts
        .next()
        .unwrap_or("")
        .chars()
        .filter(|c| c.is_ascii_graphic() || *c == ' ')
        .take(64)
        .collect();
    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let (name, value) = (name.trim(), value.trim());
        if header_name_ok(name) && header_value_ok(value) {
            headers.push((
                name.to_ascii_lowercase(),
                name.to_string(),
                value.to_string(),
            ));
        }
    }
    Ok(Head {
        status,
        reason,
        headers,
    })
}

/// How the body of a response is delimited.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Framing {
    /// No body (the status has none).
    Empty,
    /// This many bytes are left.
    Length(u64),
    Chunked(ChunkState),
    /// Until the target closes the connection.
    ToClose,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ChunkState {
    /// A chunk-size line is next.
    Size,
    /// This many bytes of the current chunk are left.
    Data(u64),
    /// The line end after a chunk's data is next.
    DataEnd,
    /// Trailer lines up to an empty line.
    Trailers,
}

/// One step of taking body bytes out of what was read so far.
pub(super) enum Step {
    /// The first `usize` bytes of the buffer are body bytes.
    Data(usize),
    /// More must be read.
    More,
    End,
    Bad(&'static str),
}

/// Takes framing bytes off the front of `buf` and says what its front now is.
pub(super) fn body_step(framing: &mut Framing, buf: &mut Vec<u8>) -> Step {
    loop {
        match framing {
            Framing::Empty => return Step::End,
            Framing::Length(0) => return Step::End,
            Framing::Length(left) => {
                if buf.is_empty() {
                    return Step::More;
                }
                let n = (*left).min(buf.len() as u64);
                *left -= n;
                return Step::Data(n as usize);
            }
            Framing::ToClose => {
                return if buf.is_empty() {
                    Step::More
                } else {
                    Step::Data(buf.len())
                };
            }
            Framing::Chunked(state) => match *state {
                ChunkState::Size => {
                    let Some(eol) = buf.iter().position(|b| *b == b'\n') else {
                        return if buf.len() > 256 {
                            Step::Bad("a chunk size line is too long")
                        } else {
                            Step::More
                        };
                    };
                    let line = String::from_utf8_lossy(&buf[..eol]).into_owned();
                    buf.drain(..=eol);
                    let hex = line.trim().split(';').next().unwrap_or("").trim();
                    let Ok(size) = u64::from_str_radix(hex, 16) else {
                        return Step::Bad("a chunk size is not a number");
                    };
                    *state = if size == 0 {
                        ChunkState::Trailers
                    } else {
                        ChunkState::Data(size)
                    };
                }
                ChunkState::Data(left) => {
                    if buf.is_empty() {
                        return Step::More;
                    }
                    let n = left.min(buf.len() as u64);
                    *state = if left == n {
                        ChunkState::DataEnd
                    } else {
                        ChunkState::Data(left - n)
                    };
                    return Step::Data(n as usize);
                }
                ChunkState::DataEnd => {
                    let Some(eol) = buf.iter().position(|b| *b == b'\n') else {
                        return if buf.len() > 2 {
                            Step::Bad("a chunk does not end where its size says")
                        } else {
                            Step::More
                        };
                    };
                    if eol > 1 {
                        return Step::Bad("a chunk does not end where its size says");
                    }
                    buf.drain(..=eol);
                    *state = ChunkState::Size;
                }
                ChunkState::Trailers => {
                    let Some(eol) = buf.iter().position(|b| *b == b'\n') else {
                        return if buf.len() > MAX_HEAD_BYTES {
                            Step::Bad("the trailers are too long")
                        } else {
                            Step::More
                        };
                    };
                    let blank = buf[..eol].iter().all(|b| *b == b'\r');
                    buf.drain(..=eol);
                    if blank {
                        return Step::End;
                    }
                }
            },
        }
    }
}

pub(super) fn ms_since(t: Instant) -> u64 {
    t.elapsed().as_millis() as u64
}

pub(super) fn method_name(m: Method) -> &'static str {
    match m {
        Method::PxGet => "GET",
        Method::PxPost => "POST",
        Method::PxDelete => "DELETE",
    }
}

/// One transfer chunk of the answer to the page.
pub(super) fn chunk(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 16);
    out.extend_from_slice(format!("{:x}\r\n", data.len()).as_bytes());
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
    out
}

/// An answer of the proxy itself. It carries no cross-origin grant: only this server's own page
/// reads the proxy.
pub(super) fn write_proxy_error(stream: &mut Conn, status: u16, kind: &str, message: &str) {
    let reason = match status {
        400 => "Bad Request",
        403 => "Forbidden",
        405 => "Method Not Allowed",
        413 => "Content Too Large",
        502 => "Bad Gateway",
        _ => "Error",
    };
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":{},\"code\":{status}}}}}",
        jq(message),
        jq(kind)
    );
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         {}\
         Connection: close\r\n\r\n",
        body.len(),
        stream.hsts_line()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}
