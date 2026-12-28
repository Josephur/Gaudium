//! The next step of a reader of tool calls: what the text of a block says from here on. The parser keeps the state and
//! writes the JSON.
use super::scan::{in_both, scan};
use super::{ws_prefix_len, Cs, Ts, FN_CLOSE, FN_OPEN, P_CLOSE, P_OPEN};

/// What a step asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Act {
    /// More text is needed.
    Wait,
    /// The block is no call.
    Abandon,
    /// What goes means nothing.
    Skip,
    /// The name of the function.
    Name,
    /// The name of a parameter.
    Key,
    /// A piece of a value, and the last one.
    Part,
    End,
    /// The closing tag of the block.
    Close,
    /// A JSON object begins, or all of it is there.
    Object,
    Function,
    Parameter,
    /// The end of all parameters.
    ArgsEnd,
    /// The end of the innermost container.
    Pop,
    /// A string, a container or a scalar begins, or a value is missing.
    Str,
    Open,
    Null,
    Scalar,
    Comma,
    /// There is no object with arguments.
    NoArgs,
}

/// What to do with the `n` bytes from `at` on, before the first `cut` bytes go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Step {
    pub act: Act,
    pub at: usize,
    pub n: usize,
    pub cut: usize,
}

/// Where the reader is in a JSON object: how deep, in a string, and behind a backslash there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Balance {
    pub depth: usize,
    pub in_str: bool,
    pub esc: bool,
}

/// Longer than any name of a tool.
const LONG_NAME: usize = 256;

fn step(act: Act, cut: usize) -> Step {
    Step { act, at: 0, n: 0, cut }
}

/// The text before `n`, and then the first `cut` bytes go.
fn text(act: Act, n: usize, cut: usize) -> Step {
    Step { act, at: 0, n, cut }
}

fn trimmed(s: &str) -> usize {
    s.trim_end_matches([' ', '\n', '\r', '\t']).len()
}

/// Up to the closing tag nothing counts.
fn to_close(tb: &str, close: &str) -> Step {
    let f = scan(tb, [close].into_iter());
    if f.which.is_some() { step(Act::Close, f.at + close.len()) } else { step(Act::Wait, f.at) }
}

/// The parameter-block (and JSON-object) form.
pub(super) fn params(tb: &str, ts: Ts, last: bool, close: &str) -> Step {
    in_both!(tb.len(), params_in_rust(tb, ts, last, close), super::rattle::params(tb, ts, last, close))
}

pub(super) fn params_in_rust(tb: &str, ts: Ts, last: bool, close: &str) -> Step {
    match ts {
        Ts::Open => {
            let k = ws_prefix_len(tb);
            let rest = &tb[k..];
            if rest.is_empty() {
                return step(Act::Wait, k);
            }
            if rest.starts_with('{') {
                return step(Act::Object, k);
            }
            let n = rest.len().min(FN_OPEN.len());
            if rest.as_bytes()[..n] != FN_OPEN.as_bytes()[..n] {
                step(Act::Abandon, k)
            } else if n < FN_OPEN.len() {
                step(Act::Wait, k)
            } else {
                step(Act::Function, k + n)
            }
        }
        // the whole object, read when its closing tag (or the end of generation) arrives
        Ts::Json => match tb.find(close) {
            Some(p) => text(Act::Object, p, p + close.len()),
            None if last => text(Act::Object, tb.len(), tb.len()),
            None => step(Act::Wait, 0),
        },
        Ts::Name => match tb.find('>') {
            None => step(Act::Wait, 0),
            Some(p) => match trimmed(&tb[..p]) {
                0 => step(Act::Abandon, 0),
                n => text(Act::Name, n, p + 1),
            },
        },
        Ts::Body => {
            let f = scan(tb, [P_OPEN, FN_CLOSE, close].into_iter());
            match f.which {
                Some(0) => step(Act::Parameter, f.at + P_OPEN.len()),
                Some(1) => step(Act::ArgsEnd, f.at + FN_CLOSE.len()),
                // a closing tool tag without `</function>` is left for `After`
                Some(_) => step(Act::ArgsEnd, f.at),
                None => step(Act::Wait, f.at),
            }
        }
        Ts::PName => match tb.find('>') {
            None => step(Act::Wait, 0),
            Some(p) => text(Act::Key, p, p + 1),
        },
        Ts::Value => {
            // a value ends at `</parameter>` (or, missing that, at `</function>` or the tool close)
            let f = scan(tb, [P_CLOSE, FN_CLOSE, close].into_iter());
            match f.which {
                Some(0) => text(Act::End, f.at, f.at + P_CLOSE.len()),
                Some(_) => text(Act::End, f.at, f.at),
                None => text(Act::Part, f.at, f.at),
            }
        }
        Ts::After => {
            // after `</function>`: another `<function=` in the same block is a further call;
            // else everything up to the closing tag is ignored
            let f = scan(tb, [close, FN_OPEN].into_iter());
            match f.which {
                Some(0) => step(Act::Close, f.at + close.len()),
                Some(_) => step(Act::Function, f.at + FN_OPEN.len()),
                None => step(Act::Wait, f.at),
            }
        }
    }
}

/// The call form, `NAME{key:value,...}`. `in_array`: the innermost open container is an array; `strings`: the marks
/// around a string.
pub(super) fn call(tb: &str, cs: Cs, in_array: bool, last: bool, strings: (&str, &str), close: &str) -> Step {
    in_both!(tb.len(), call_in_rust(tb, cs, in_array, last, strings, close), super::rattle::call(tb, cs, in_array, last, strings, close))
}

pub(super) fn call_in_rust(tb: &str, cs: Cs, in_array: bool, last: bool, (so, sc): (&str, &str), close: &str) -> Step {
    let k = ws_prefix_len(tb);
    let rest = &tb[k..];
    let first = rest.chars().next();
    // the text may still become a string delimiter
    let maybe_delim = !last && rest.len() < so.len() && so.starts_with(rest);
    match cs {
        Cs::Name => {
            let n = tb.bytes().take_while(|c| c.is_ascii_alphanumeric() || *c == b'_').count();
            if n == tb.len() {
                step(if last || n > LONG_NAME { Act::Abandon } else { Act::Wait }, 0)
            } else if n == 0 || tb.as_bytes()[n] != b'{' {
                step(Act::Abandon, 0)
            } else {
                text(Act::Name, n, n + 1)
            }
        }
        // a key (bare, or between the string delimiters), or the end of the object
        Cs::Key => match first {
            None => step(Act::Wait, k),
            Some('}') => step(Act::Pop, k + 1),
            Some(',') => step(Act::Skip, k + 1),
            _ if rest.starts_with(so) => {
                let at = k + so.len();
                let Some(n) = tb[at..].find(sc) else {
                    return step(Act::Wait, k);
                };
                let after = at + n + sc.len();
                let colon = after + ws_prefix_len(&tb[after..]);
                match tb.as_bytes().get(colon) {
                    None => step(Act::Wait, k),
                    Some(b':') => Step { act: Act::Key, at, n, cut: colon + 1 },
                    // not a key: dropped
                    Some(_) => step(Act::Skip, after),
                }
            }
            _ if maybe_delim => step(Act::Wait, k),
            _ => match rest.find([':', '}']) {
                None => step(Act::Wait, k),
                // text without a colon before the end: dropped
                Some(p) if rest.as_bytes()[p] == b'}' => step(Act::Skip, k + p),
                Some(p) => Step { act: Act::Key, at: k, n: trimmed(&rest[..p]), cut: k + p + 1 },
            },
        },
        // a value starts: a string, an object, an array, or a bare scalar
        Cs::Value => match first {
            None => step(Act::Wait, k),
            Some(']') if in_array => step(Act::Pop, k + 1),
            Some(',') if in_array => step(Act::Skip, k + 1),
            _ if maybe_delim => step(Act::Wait, k),
            _ if rest.starts_with(so) => step(Act::Str, k + so.len()),
            Some('{' | '[') => Step { act: Act::Open, at: k, n: 1, cut: k + 1 },
            // "key:}" : no value
            Some('}') => step(Act::Null, k),
            Some(_) => step(Act::Scalar, k),
        },
        Cs::Str => {
            let f = scan(tb, [sc].into_iter());
            if f.which.is_some() { text(Act::End, f.at, f.at + sc.len()) } else { text(Act::Part, f.at, f.at) }
        }
        Cs::Scalar => match tb.find([',', '}', ']']) {
            Some(n) => text(Act::End, n, n),
            None => text(Act::Part, tb.len(), tb.len()),
        },
        // after a value: a comma, or the end of the container; anything else is dropped
        Cs::Next => match first {
            None => step(Act::Wait, k),
            Some(',') => step(Act::Comma, k + 1),
            Some('}' | ']') => step(Act::Pop, k + 1),
            Some(c) => step(Act::Skip, k + c.len_utf8()),
        },
        // the arguments are complete: up to the closing tag is ignored
        Cs::Close => to_close(tb, close),
    }
}

/// The form `NAME[ARGS]{...}`: the name up to `sep`, and then (`json`) the object up to the brace that closes it.
pub(super) fn args(tb: &str, json: bool, last: bool, sep: &str, balance: Balance) -> (Step, Balance) {
    // most pieces lie within a string and end nothing
    if json && balance.in_str && !balance.esc && !tb.contains(['"', '\\']) {
        return (text(Act::Part, tb.len(), tb.len()), balance);
    }
    in_both!(tb.len(), args_in_rust(tb, json, last, sep, balance), super::rattle::args(tb, json, last, sep, balance))
}

pub(super) fn args_in_rust(tb: &str, json: bool, last: bool, sep: &str, mut b: Balance) -> (Step, Balance) {
    if !json {
        return (args_name(tb, last, sep), b);
    }
    let k = if b.depth == 0 { ws_prefix_len(tb) } else { 0 };
    let rest = &tb[k..];
    if rest.is_empty() {
        return (step(Act::Wait, k), b);
    }
    if b.depth == 0 && !rest.starts_with('{') {
        // the header is out already: empty arguments, and the rest is text
        return (step(Act::NoArgs, k), b);
    }
    for (i, c) in rest.bytes().enumerate() {
        if b.in_str {
            if b.esc {
                b.esc = false;
            } else if c == b'\\' {
                b.esc = true;
            } else if c == b'"' {
                b.in_str = false;
            }
            continue;
        }
        match c {
            b'"' => b.in_str = true,
            b'{' => b.depth += 1,
            b'}' => {
                b.depth = b.depth.saturating_sub(1);
                if b.depth == 0 {
                    return (Step { act: Act::End, at: k, n: i + 1, cut: k + i + 1 }, b);
                }
            }
            _ => {}
        }
    }
    (Step { act: Act::Part, at: k, n: rest.len(), cut: tb.len() }, b)
}

fn args_name(tb: &str, last: bool, sep: &str) -> Step {
    let Some(p) = tb.find(sep) else {
        let gone = last || tb.len() > LONG_NAME || tb.contains(['\n', '\r']);
        return step(if gone { Act::Abandon } else { Act::Wait }, 0);
    };
    let name = tb[..p].trim();
    if name.is_empty() || name.contains(['\n', '\r']) {
        return step(Act::Abandon, 0);
    }
    let at = p - tb[..p].trim_start().len();
    Step { act: Act::Name, at, n: name.len(), cut: p + sep.len() }
}
