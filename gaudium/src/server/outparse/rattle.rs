//! What the library in Rattle says about a reply, as the parser's own types.
use super::scan::{Found, Words};
use super::steps::{Act, Balance, Step};
use super::{Cs, Ts};
use gaudium_rattle::server_text::outparse as library;

pub fn scan(text: &str, words: &Words) -> Found {
    let (at, which) = library::scan(text, &words.flat);
    Found { at, which }
}

/// In the order of the library's numbers.
const ACTS: [Act; 19] = [
    Act::Wait, Act::Abandon, Act::Skip, Act::Name, Act::Key, Act::Part, Act::End, Act::Close, Act::Object, Act::Function, Act::Parameter, Act::ArgsEnd,
    Act::Pop, Act::Str, Act::Open, Act::Null, Act::Scalar, Act::Comma, Act::NoArgs,
];

fn step(s: library::Step) -> Step {
    Step { act: ACTS[s.act as usize], at: s.at, n: s.n, cut: s.cut }
}

pub fn params(tb: &str, ts: Ts, last: bool, close: &str) -> Step {
    let state = match ts {
        Ts::Open => 0,
        Ts::Name => 1,
        Ts::Body => 2,
        Ts::PName => 3,
        Ts::Value => 4,
        Ts::After => 5,
        Ts::Json => 6,
    };
    step(library::params(tb, state, last, close))
}

pub fn call(tb: &str, cs: Cs, in_array: bool, last: bool, strings: (&str, &str), close: &str) -> Step {
    let state = match cs {
        Cs::Name => 0,
        Cs::Key => 1,
        Cs::Value => 2,
        Cs::Str => 3,
        Cs::Scalar => 4,
        Cs::Next => 5,
        Cs::Close => 6,
    };
    step(library::call(tb, state, in_array, last, strings, close))
}

pub fn args(tb: &str, json: bool, last: bool, sep: &str, b: Balance) -> (Step, Balance) {
    let (s, b) = library::args(tb, json, last, sep, library::Balance { depth: b.depth, in_str: b.in_str, esc: b.esc });
    (step(s), Balance { depth: b.depth, in_str: b.in_str, esc: b.esc })
}

/// As `muse_glimmer::parse_atem_invokes`.
pub fn invokes(raw: &str) -> Vec<(String, Vec<(String, String)>)> {
    let name = super::muse_glimmer::unescape_attr;
    let calls = library::invokes(raw).into_iter();
    calls.map(|(f, params)| (name(f), params.into_iter().map(|(p, v)| (name(p), v.to_string())).collect())).collect()
}
