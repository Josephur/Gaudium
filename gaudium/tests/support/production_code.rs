//! Rust source without what only tests compile, as tokens.
use super::ownership_tokens::{tokens, Tok};

fn word<'a>(toks: &'a [Tok], i: usize) -> &'a str {
    match toks.get(i) {
        Some(Tok::Word(w)) => w,
        _ => "",
    }
}

fn is(toks: &[Tok], i: usize, c: char) -> bool {
    toks.get(i) == Some(&Tok::Punct(c))
}

/// The end of the bracket that opens at `i`, behind its closing one.
pub(crate) fn group_end(toks: &[Tok], i: usize) -> usize {
    let mut depth = 0usize;
    for (at, t) in toks.iter().enumerate().skip(i) {
        match t {
            Tok::Punct('(' | '[' | '{') => depth += 1,
            Tok::Punct(')' | ']' | '}') => {
                depth -= 1;
                if depth == 0 {
                    return at + 1;
                }
            }
            _ => {}
        }
    }
    toks.len()
}

/// Whether the attribute `toks`, `#[..]`, leaves what is behind it to tests: `test`, or a `cfg` of `test` or
/// of all of several with it.
fn test_only(toks: &[Tok]) -> bool {
    match (word(toks, 2), word(toks, 4)) {
        ("test", _) => is(toks, 3, ']'),
        ("cfg", "test") => is(toks, 5, ')'),
        ("cfg", "all") => {
            let end = group_end(toks, 5);
            let mut i = 6;
            while i + 1 < end {
                if word(toks, i) == "test" && (is(toks, i + 1, ',') || is(toks, i + 1, ')')) {
                    return true;
                }
                // to the next condition of the list
                while i + 1 < end && !is(toks, i, ',') {
                    i = if is(toks, i, '(') { group_end(toks, i) } else { i + 1 };
                }
                i += 1;
            }
            false
        }
        _ => false,
    }
}

/// How what an attribute stands on ends.
enum Kind {
    /// An item with a body: behind that, or at a `;`. A comma in its signature is a part of it.
    Body,
    /// At its `;`: braces in it are of its value.
    Statement,
    /// A field, a variant, an argument, an arm or an expression: at a comma, or behind a block.
    Part,
}

/// The kind of what begins at `i`, behind its attributes.
fn kind(toks: &[Tok], mut i: usize) -> Kind {
    if word(toks, i) == "pub" {
        i += 1;
        if is(toks, i, '(') {
            i = group_end(toks, i);
        }
    }
    match word(toks, i) {
        "const" if !matches!(word(toks, i + 1), "fn" | "unsafe" | "async" | "extern") => Kind::Statement,
        "use" | "static" | "type" | "let" => Kind::Statement,
        "unsafe" | "async" if is(toks, i + 1, '{') || word(toks, i + 1) == "move" => Kind::Part,
        "fn" | "mod" | "impl" | "struct" | "enum" | "trait" | "union" | "extern" | "macro_rules" | "const" | "unsafe" | "async" => Kind::Body,
        _ => Kind::Part,
    }
}

/// The end of what begins at `i`, where a test-only attribute stands on it.
fn part_end(toks: &[Tok], mut i: usize) -> usize {
    while is(toks, i, '#') {
        i = group_end(toks, i + 1);
    }
    let kind = kind(toks, i);
    // (the depth of `<..>`, in which a comma ends nothing)
    let mut angles = 0usize;
    while i < toks.len() {
        match &toks[i] {
            Tok::Punct(')' | ']' | '}') => return i,
            Tok::Punct('{') => {
                let end = group_end(toks, i);
                // Behind a body comes no `>` or `,`: those braces are an argument in a signature. A block
                // goes on with its other branch, or as a value that is used.
                let goes_on = match kind {
                    Kind::Body => is(toks, end, '>') || is(toks, end, ','),
                    Kind::Statement => true,
                    Kind::Part => angles > 0 || word(toks, end) == "else" || is(toks, end, '.') || is(toks, end, '?'),
                };
                if !goes_on {
                    return end + usize::from(is(toks, end, ',') && matches!(kind, Kind::Part));
                }
                i = end;
                continue;
            }
            Tok::Punct('(' | '[') => {
                i = group_end(toks, i);
                continue;
            }
            Tok::Punct(';') => return i + 1,
            Tok::Punct(',') if angles == 0 && matches!(kind, Kind::Part) => return i + 1,
            Tok::Punct('<') => {
                let opens = match &toks[i - 1] {
                    Tok::Sep => true,
                    Tok::Word(w) => w.starts_with(char::is_uppercase) && w.contains(char::is_lowercase),
                    _ => false,
                };
                angles += usize::from(angles > 0 || opens);
            }
            Tok::Punct('>') if !is(toks, i - 1, '-') && !is(toks, i - 1, '=') => angles = angles.saturating_sub(1),
            _ => {}
        }
        i += 1;
    }
    i
}

/// The tokens of `src` that a build without tests compiles: no comment, and no item, field, statement or arm
/// behind `#[cfg(test)]` or `#[test]`.
pub(crate) fn production(src: &str) -> Vec<Tok> {
    let toks: Vec<Tok> = tokens(src).into_iter().map(|(t, _)| t).collect();
    let (mut out, mut i) = (Vec::with_capacity(toks.len()), 0);
    while i < toks.len() {
        if is(&toks, i, '#') && is(&toks, i + 1, '[') {
            let end = group_end(&toks, i + 1);
            if test_only(&toks[i..end]) {
                i = part_end(&toks, end);
                continue;
            }
        }
        out.push(toks[i].clone());
        i += 1;
    }
    out
}
