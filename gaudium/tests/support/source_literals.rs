//! Finds the string literals of Rust and C sources, and which of them stand in test code.

use std::fs;
use std::path::{Path, PathBuf};

/// One string literal of a source file.
#[derive(Debug, PartialEq)]
pub(crate) struct Lit {
    pub(crate) text: String,
    /// Inside test code.
    pub(crate) in_test: bool,
    /// The literal is the first argument of `var(`, `var_os(` or `getenv(`.
    pub(crate) env_read: bool,
}

pub(crate) fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// True when the code just before a literal reads the environment with it.
fn reads_env(tail: &[u8]) -> bool {
    for call in [&b"var("[..], b"var_os(", b"getenv("] {
        if tail.ends_with(call) {
            let before = tail.len() - call.len();
            // `set_var(` and `remove_var(` write the environment
            if before == 0 || !is_ident(tail[before - 1]) {
                return true;
            }
        }
    }
    false
}

/// The string literals of Rust or C source text, each with whether it stands in test code.
/// Comments, character literals and lifetimes are skipped; a `#[cfg(test)]` attribute puts the
/// item after it in test code.
pub(crate) fn literals(src: &str, whole_file_is_test: bool) -> Vec<Lit> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut braces = 0usize;
    // ( and [ that are open
    let mut nest = 0usize;
    // a `#[cfg(test)]` was read and its item has not opened a brace yet: the `nest` it stood at
    let mut pending: Option<usize> = None;
    // inside the braces of a test item: the brace depth to come back to
    let mut test_until: Option<usize> = None;
    // the last code bytes without white space, to see what a literal is an argument of
    let mut tail: Vec<u8> = Vec::new();
    let push_lit = |out: &mut Vec<Lit>, text: &[u8], tail: &mut Vec<u8>, in_test: bool| {
        out.push(Lit {
            text: String::from_utf8_lossy(text).into_owned(),
            in_test,
            env_read: reads_env(tail),
        });
        tail.clear();
        tail.push(b'"');
    };
    while i < b.len() {
        let c = b[i];
        let in_test = whole_file_is_test || pending.is_some() || test_until.is_some();
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'*') {
            let mut depth = 1usize;
            i += 2;
            while i < b.len() && depth > 0 {
                if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if b[i] == b'*' && b.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // raw string: r"..", r#".."#, also after a `b`
        if c == b'r'
            && (i == 0
                || !is_ident(b[i - 1])
                || (b[i - 1] == b'b' && (i < 2 || !is_ident(b[i - 2]))))
        {
            let mut j = i + 1;
            while b.get(j) == Some(&b'#') {
                j += 1;
            }
            if b.get(j) == Some(&b'"') {
                let hashes = j - (i + 1);
                let start = j + 1;
                let mut k = start;
                let end = loop {
                    if k >= b.len() {
                        break b.len();
                    }
                    if b[k] == b'"'
                        && b[k + 1..]
                            .iter()
                            .take(hashes)
                            .filter(|&&h| h == b'#')
                            .count()
                            == hashes
                    {
                        break k;
                    }
                    k += 1;
                };
                push_lit(&mut out, &b[start..end], &mut tail, in_test);
                i = (end + 1 + hashes).min(b.len());
                continue;
            }
        }
        if c == b'"' {
            let start = i + 1;
            let mut k = start;
            while k < b.len() && b[k] != b'"' {
                k += if b[k] == b'\\' { 2 } else { 1 };
            }
            let end = k.min(b.len());
            push_lit(&mut out, &b[start..end], &mut tail, in_test);
            i = end + 1;
            continue;
        }
        if c == b'\'' {
            // a character literal ('x', '\n', '\u{1F600}') or a lifetime ('a)
            if b.get(i + 1) == Some(&b'\\') {
                let mut k = i + 2;
                while k < b.len() && b[k] != b'\'' {
                    k += 1;
                }
                i = k + 1;
                continue;
            }
            let mut k = i + 2;
            while k < b.len() && (b[k] & 0xC0) == 0x80 {
                k += 1;
            }
            if b.get(k) == Some(&b'\'') {
                i = k + 1;
                continue;
            }
            i += 1;
            continue;
        }
        if c == b'#' {
            // `#[cfg(test)]`, white space allowed between its tokens
            let mut k = i;
            let mut seen: Vec<u8> = Vec::new();
            while k < b.len() && seen.len() < 12 {
                if !b[k].is_ascii_whitespace() {
                    seen.push(b[k]);
                }
                k += 1;
            }
            if seen == b"#[cfg(test)]" {
                if pending.is_none() && test_until.is_none() {
                    pending = Some(nest);
                }
                i = k;
                continue;
            }
        }
        match c {
            b'{' => {
                if pending.take().is_some() {
                    test_until = Some(braces);
                }
                braces += 1;
            }
            b'}' => {
                braces = braces.saturating_sub(1);
                if test_until == Some(braces) {
                    test_until = None;
                }
            }
            b'(' | b'[' => nest += 1,
            b')' | b']' => nest = nest.saturating_sub(1),
            // an item without a body: `#[cfg(test)] mod tests;`
            b';' if pending == Some(nest) => pending = None,
            _ => {}
        }
        if !c.is_ascii_whitespace() {
            tail.push(c);
            if tail.len() > 32 {
                tail.drain(..16);
            }
        }
        i += 1;
    }
    out
}

/// A whole environment-variable name: capitals, digits and underscores, not ending in one.
pub(crate) fn is_env_name(s: &str) -> bool {
    s.len() >= 2
        && s.starts_with(|c: char| c.is_ascii_uppercase())
        && !s.ends_with('_')
        && s.chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
}

pub(crate) fn is_project_name(s: &str) -> bool {
    s.starts_with("GAUDIUM_") || s.starts_with("GAUDI_")
}

pub(crate) fn source_files(dir: &Path, exts: &[&str], out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n != "target" && n != "data") {
                source_files(&p, exts, out);
            }
        } else if p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| exts.contains(&e))
        {
            out.push(p);
        }
    }
}

/// `p` is a path below the crate's directory.
pub(crate) fn is_test_file(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with("tests.rs"))
        || p.components().any(|c| c.as_os_str() == "tests")
}
