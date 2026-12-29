//! Source tokens shared by the ownership guards.

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Tok {
    Word(String),
    Text(String),
    Sep,
    Punct(char),
}

/// The tokens of Rust source with their lines: comments dropped, string contents kept apart from the code.
pub(crate) fn tokens(src: &str) -> Vec<(Tok, usize)> {
    let (b, mut out, mut i, mut line) = (src.as_bytes(), Vec::new(), 0, 1);
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let text = |from: usize, to: usize| String::from_utf8_lossy(&b[from..to]).into_owned();
    while i < b.len() {
        let (c, rest) = (b[i], &b[i..]);
        if c == b'\n' {
            line += 1;
            i += 1;
        } else if rest.starts_with(b"//") {
            i += rest.iter().position(|&c| c == b'\n').unwrap_or(rest.len());
        } else if rest.starts_with(b"/*") {
            let mut depth = 1;
            i += 2;
            while depth > 0 && i < b.len() {
                if b[i..].starts_with(b"/*") {
                    (depth, i) = (depth + 1, i + 2);
                } else if b[i..].starts_with(b"*/") {
                    (depth, i) = (depth - 1, i + 2);
                } else {
                    line += usize::from(b[i] == b'\n');
                    i += 1;
                }
            }
        } else if c == b'"' {
            let mut j = i + 1;
            while j < b.len() && b[j] != b'"' {
                j += if b[j] == b'\\' { 2 } else { 1 };
            }
            let j = j.min(b.len());
            out.push((Tok::Text(text(i + 1, j)), line));
            line += b[i..j].iter().filter(|&&c| c == b'\n').count();
            i = j + 1;
        } else if c == b'r' && (i == 0 || !word(b[i - 1])) && rest[1..].iter().find(|&&c| c != b'#') == Some(&b'"') {
            // a raw string: r"..", r#".."#
            let hashes = rest[1..].iter().take_while(|&&c| c == b'#').count();
            let (start, close) = (i + 2 + hashes, [&b"\""[..], &b"#".repeat(hashes)].concat());
            let j = (start..b.len()).find(|&j| b[j..].starts_with(&close)).unwrap_or(b.len());
            out.push((Tok::Text(text(start, j)), line));
            line += b[i..j].iter().filter(|&&c| c == b'\n').count();
            i = j + close.len();
        } else if rest.starts_with(b"r#") && rest.get(2).is_some_and(|&c| word(c)) {
            // Raw identifiers have the same module name as an ordinary identifier.
            i += 2;
        } else if c == b'\'' {
            // a character (`'x'`, `'\n'`, `'\u{..}'`) or the tick of a lifetime
            let len = if rest.get(1) == Some(&b'\\') {
                rest[2..].iter().position(|&c| c == b'\'').map(|n| n + 2)
            } else {
                // one character of 1 to 4 bytes, then the closing tick
                (2..=5).find(|&n| rest.get(n) == Some(&b'\'') && std::str::from_utf8(&rest[1..n]).is_ok_and(|s| s.chars().count() == 1))
            };
            i += 1 + len.unwrap_or(0);
        } else if word(c) {
            let end = i + rest.iter().position(|&c| !word(c)).unwrap_or(rest.len());
            out.push((Tok::Word(text(i, end)), line));
            i = end;
        } else if rest.starts_with(b"::") {
            out.push((Tok::Sep, line));
            i += 2;
        } else {
            if c.is_ascii_punctuation() {
                out.push((Tok::Punct(c as char), line));
            }
            i += 1;
        }
    }
    out
}
