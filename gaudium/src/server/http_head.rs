//! Bounds on the head of a request (request line plus header lines) and the errors reading a
//! request answers with.

use std::io::{BufRead, Read};

/// Default of `--http-max-header-kb`: bytes the request line plus every header line may take.
pub const DEFAULT_HTTP_MAX_HEADER_KB: usize = 64;
/// Default of `--http-max-headers`: header lines one request may carry.
pub const DEFAULT_HTTP_MAX_HEADERS: usize = 100;

/// What the head of one request may hold. A request past either bound is answered 431 before
/// any of it is acted on (the API key is checked after the head is read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadLimits {
    /// Bytes of the request line, the header lines and the empty line that ends them.
    pub bytes: usize,
    /// Header lines (the request line and the empty line are not counted).
    pub lines: usize,
}

impl Default for HeadLimits {
    fn default() -> Self {
        Self {
            bytes: DEFAULT_HTTP_MAX_HEADER_KB * 1024,
            lines: DEFAULT_HTTP_MAX_HEADERS,
        }
    }
}

/// Why a request could not be read: the status it is answered with and the message.
#[derive(Debug, PartialEq, Eq)]
pub struct RequestError {
    pub status: u16,
    pub msg: String,
}

impl RequestError {
    pub fn too_large(msg: String) -> Self {
        Self { status: 431, msg }
    }
}

impl From<String> for RequestError {
    fn from(msg: String) -> Self {
        Self { status: 400, msg }
    }
}

impl From<&str> for RequestError {
    fn from(msg: &str) -> Self {
        msg.to_string().into()
    }
}

/// Reads one line of the head into `line`, charging its bytes to `left`. A line that would take
/// more than `left` is refused with 431 having read at most `left` bytes of it, so a client can
/// never make the server hold more than the head limit. Returns the bytes read (0 at the end of
/// the stream).
// TODO(rusty-bends-overhaul): the bytes read across one head never exceed HeadLimits::bytes, and a head that needs more is refused (431), never cut short and accepted.
pub fn read_head_line(
    reader: &mut impl BufRead,
    line: &mut String,
    left: &mut usize,
    limits: HeadLimits,
) -> Result<usize, RequestError> {
    let too_large = || {
        RequestError::too_large(format!(
            "request line and headers exceed {} bytes (--http-max-header-kb)",
            limits.bytes
        ))
    };
    if *left == 0 {
        return Err(too_large());
    }
    let n = reader
        .by_ref()
        .take(*left as u64)
        .read_line(line)
        .map_err(|e| format!("read request head: {e}"))?;
    *left -= n;
    if *left == 0 && !line.ends_with('\n') {
        return Err(too_large());
    }
    Ok(n)
}

/// Checks one header line (not the request line) of a head that already holds `count` header
/// lines before it: a line past `limits.lines` is a 431, and an obsolete folded line (RFC 9112
/// section 5.2: one starting with a space or a tab, which continues the line before it) is a
/// 400 rather than being dropped or read as a header of its own.
// TODO(rusty-bends-overhaul): an accepted head has at most HeadLimits::lines header lines and none starts with SP or HTAB.
pub fn check_header_line(line: &str, count: usize, limits: HeadLimits) -> Result<(), RequestError> {
    if line.starts_with([' ', '\t']) {
        return Err("obsolete line folding (a header line starting with a space or tab) is not \
                    accepted; send each header on one line"
            .into());
    }
    if count >= limits.lines {
        return Err(RequestError::too_large(format!(
            "more than {} header lines (--http-max-headers)",
            limits.lines
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufReader;

    fn lines(input: &[u8], limits: HeadLimits) -> Result<Vec<String>, RequestError> {
        let mut r = BufReader::new(input);
        let mut left = limits.bytes;
        let mut out = Vec::new();
        loop {
            let mut line = String::new();
            if read_head_line(&mut r, &mut line, &mut left, limits)? == 0 || line == "\r\n" {
                return Ok(out);
            }
            out.push(line);
        }
    }

    #[test]
    fn head_that_fits_exactly_is_read_and_one_byte_more_is_431() {
        let head = b"GET / HTTP/1.1\r\nHost: a\r\n\r\n";
        let fit = HeadLimits { bytes: head.len(), lines: 10 };
        assert_eq!(lines(head, fit).unwrap().len(), 2);
        let short = HeadLimits { bytes: head.len() - 1, lines: 10 };
        assert_eq!(lines(head, short).unwrap_err().status, 431);
    }

    #[test]
    fn endless_header_line_is_cut_off_at_the_limit() {
        let mut head = b"GET / HTTP/1.1\r\nX-Long: ".to_vec();
        head.extend(std::iter::repeat(b'a').take(1 << 20));
        let limits = HeadLimits { bytes: 4096, lines: 10 };
        let mut r = BufReader::new(&head[..]);
        let mut left = limits.bytes;
        let mut line = String::new();
        read_head_line(&mut r, &mut line, &mut left, limits).unwrap();
        line.clear();
        let e = read_head_line(&mut r, &mut line, &mut left, limits).unwrap_err();
        assert_eq!(e.status, 431);
        assert!(line.len() <= limits.bytes, "held {} bytes", line.len());
    }

    #[test]
    fn header_count_and_folding() {
        let limits = HeadLimits { bytes: 4096, lines: 2 };
        assert_eq!(check_header_line("A: 1\r\n", 0, limits), Ok(()));
        assert_eq!(check_header_line("B: 2\r\n", 1, limits), Ok(()));
        assert_eq!(check_header_line("C: 3\r\n", 2, limits).unwrap_err().status, 431);
        assert_eq!(check_header_line(" folded\r\n", 0, limits).unwrap_err().status, 400);
        assert_eq!(check_header_line("\tfolded\r\n", 0, limits).unwrap_err().status, 400);
    }
}
