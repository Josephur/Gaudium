//! Splits a chat template into text and tags, and a tag into tokens.

use super::{syn, Error, R};

// ------------------------------------------------------------------------------------- lexer

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Tok {
    Name(String),
    Str(String),
    Int(i64),
    Float(f64),
    Op(&'static str),
}

/// A token, or the end of a tag, as a message names it.
pub(super) fn describe(token: Option<&Tok>) -> String {
    match token {
        None => "the end of the tag".into(),
        Some(Tok::Name(n)) => format!("'{n}'"),
        Some(Tok::Str(s)) => format!("string '{s}'"),
        Some(Tok::Int(i)) => i.to_string(),
        Some(Tok::Float(f)) => f.to_string(),
        Some(Tok::Op(o)) => format!("'{o}'"),
    }
}

pub(super) enum Piece {
    Text(String),
    Var(Vec<Tok>),
    Block(Vec<Tok>),
}

const OPS: &[&str] = &[
    "**", "//", "==", "!=", "<=", ">=", "(", ")", "[", "]", "{", "}", ",", ":", ".", "|", "~", "+",
    "-", "*", "/", "%", "<", ">", "=",
];

/// Lexes the inside of a `{{ }}` / `{% %}` tag starting at `pos`; returns the tokens, the
/// position after the closing delimiter and whether the close asked to strip what follows.
fn lex_tag(src: &str, mut pos: usize, close: &str) -> R<(Vec<Tok>, usize, bool)> {
    let b = src.as_bytes();
    let mut toks = Vec::new();
    let mut depth = 0usize;
    loop {
        while pos < b.len() && b[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= b.len() {
            return syn(format!("unclosed tag (missing '{close}')"));
        }
        let rest = &src[pos..];
        if depth == 0 {
            if rest.starts_with(close) {
                return Ok((toks, pos + close.len(), false));
            }
            if (rest.starts_with('-') || rest.starts_with('+')) && rest[1..].starts_with(close) {
                return Ok((toks, pos + 1 + close.len(), rest.starts_with('-')));
            }
        }
        let c = b[pos];
        if c == b'\'' || c == b'"' {
            let mut s = String::new();
            let mut it = rest[1..].char_indices();
            let mut end = None;
            while let Some((i, ch)) = it.next() {
                if ch as u32 == u32::from(c) {
                    end = Some(i);
                    break;
                }
                if ch != '\\' {
                    s.push(ch);
                    continue;
                }
                let Some((_, e)) = it.next() else { break };
                match e {
                    'n' => s.push('\n'),
                    't' => s.push('\t'),
                    'r' => s.push('\r'),
                    '0' => s.push('\0'),
                    '\\' | '\'' | '"' => s.push(e),
                    'x' | 'u' => {
                        let n = if e == 'x' { 2 } else { 4 };
                        let hex: String = it.clone().take(n).map(|(_, h)| h).collect();
                        match u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                            Some(ch) if hex.len() == n => {
                                s.push(ch);
                                for _ in 0..n {
                                    it.next();
                                }
                            }
                            _ => {
                                s.push('\\');
                                s.push(e);
                            }
                        }
                    }
                    other => {
                        s.push('\\');
                        s.push(other);
                    }
                }
            }
            let Some(end) = end else {
                return syn("unterminated string literal");
            };
            pos += 1 + end + 1;
            toks.push(Tok::Str(s));
        } else if c.is_ascii_digit() {
            let start = pos;
            while pos < b.len() && b[pos].is_ascii_digit() {
                pos += 1;
            }
            let mut float = false;
            if pos + 1 < b.len() && b[pos] == b'.' && b[pos + 1].is_ascii_digit() {
                float = true;
                pos += 1;
                while pos < b.len() && b[pos].is_ascii_digit() {
                    pos += 1;
                }
            }
            if pos < b.len() && (b[pos] == b'e' || b[pos] == b'E') {
                let mut q = pos + 1;
                if q < b.len() && (b[q] == b'+' || b[q] == b'-') {
                    q += 1;
                }
                if q < b.len() && b[q].is_ascii_digit() {
                    float = true;
                    while q < b.len() && b[q].is_ascii_digit() {
                        q += 1;
                    }
                    pos = q;
                }
            }
            let text = &src[start..pos];
            toks.push(if float {
                Tok::Float(
                    text.parse()
                        .map_err(|_| Error::Syntax(format!("bad number '{text}'")))?,
                )
            } else {
                Tok::Int(
                    text.parse()
                        .map_err(|_| Error::Syntax(format!("bad number '{text}'")))?,
                )
            });
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let start = pos;
            while pos < b.len() && (b[pos].is_ascii_alphanumeric() || b[pos] == b'_') {
                pos += 1;
            }
            toks.push(Tok::Name(src[start..pos].to_string()));
        } else {
            let Some(op) = OPS.iter().find(|op| rest.starts_with(**op)) else {
                let ch = rest.chars().next().unwrap_or(' ');
                return syn(format!("unexpected character '{ch}'"));
            };
            match *op {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => depth = depth.saturating_sub(1),
                _ => {}
            }
            pos += op.len();
            toks.push(Tok::Op(op));
        }
    }
}

/// Splits a template into text and tags, applying whitespace control (`-`, `trim_blocks`,
/// `lstrip_blocks`).
pub(super) fn lex(src: &str) -> R<Vec<Piece>> {
    let b = src.as_bytes();
    let mut pieces = Vec::new();
    let mut pos = 0usize;
    let mut text_start = 0usize;
    while pos < b.len() {
        let Some(off) = src[pos..].find('{') else {
            break;
        };
        let open = pos + off;
        let kind = match b.get(open + 1) {
            Some(b'{') => 0,
            Some(b'%') => 1,
            Some(b'#') => 2,
            _ => {
                pos = open + 1;
                continue;
            }
        };
        let mut inner = open + 2;
        let sign = b.get(inner).copied().filter(|c| *c == b'-' || *c == b'+');
        // `{{-1}}` style: a sign directly before a digit in an output tag is still a control mark,
        // as in Jinja's own lexer.
        if sign.is_some() {
            inner += 1;
        }
        let mut text = src[text_start..open].to_string();
        if sign == Some(b'-') {
            text.truncate(text.trim_end().len());
        } else if kind != 0 && sign.is_none() {
            // lstrip_blocks: spaces and tabs between a line start and a block tag or comment
            let line = text.rfind('\n').map_or(0, |i| i + 1);
            let at_line_start = line > 0 || text_start == 0 || b[text_start - 1] == b'\n';
            if at_line_start && text[line..].bytes().all(|c| c == b' ' || c == b'\t') {
                text.truncate(line);
            }
        }
        if !text.is_empty() {
            pieces.push(Piece::Text(text));
        }
        let (after, strip) = if kind == 2 {
            let Some(end) = src[inner..].find("#}") else {
                return syn("unclosed comment");
            };
            let end = inner + end;
            (end + 2, end > inner && b[end - 1] == b'-')
        } else {
            let (toks, after, strip) = lex_tag(src, inner, if kind == 0 { "}}" } else { "%}" })?;
            pieces.push(if kind == 0 {
                Piece::Var(toks)
            } else {
                Piece::Block(toks)
            });
            (after, strip)
        };
        pos = after;
        if strip {
            while pos < b.len() && b[pos].is_ascii_whitespace() {
                pos += 1;
            }
        } else if kind != 0 {
            // trim_blocks: the newline right after a block tag or comment
            if b.get(pos) == Some(&b'\n') {
                pos += 1;
            } else if b.get(pos) == Some(&b'\r') && b.get(pos + 1) == Some(&b'\n') {
                pos += 2;
            }
        }
        text_start = pos;
    }
    if text_start < b.len() {
        pieces.push(Piece::Text(src[text_start..].to_string()));
    }
    Ok(pieces)
}
