//! Patterns.

/// A place in a text.
#[repr(C)]
#[derive(Clone, Copy)]
struct Span {
    at: usize,
    n: usize,
}

#[repr(C)]
#[derive(Default)]
struct Compiled {
    code: u8,
    c: u32,
    which: usize,
    states: usize,
}

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gr_grammar_regex(
        text: *const u8, n: usize, patterns: *const Span, n_patterns: usize, avoid: *const Span, n_avoid: usize, min: u32, max: u32,
        next: *mut u32, next_room: usize, accept: *mut bool, accept_room: usize, out: &mut Compiled,
    );
}

/// Why patterns are refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatternWrong {
    Long,
    Unbalanced,
    Dollar,
    Below,
    Counts,
    Twice,
    Early,
    Look,
    Depth,
    Group,
    Anchor,
    Nothing,
    Hex,
    Surrogate,
    Backslash,
    Word,
    Back,
    Escape(char),
    Class,
    RangeSet,
    Order,
    Many,
    Negated,
    States,
    AllStates,
    Steps,
    Automaton,
    NoString,
}

/// States that an automaton may have.
const MAX_STATES: usize = 4096;

/// As `regex::compile`: the 256 steps of each state, and whether the string may end there. An error is the number of
/// the pattern (`usize::MAX`: all together) and what is wrong.
// TODO(rusty-bends-overhaul): no more of the two buffers is read than the library has written.
pub fn regex(patterns: &[&str], min: u32, max: u32, avoid: &[&[u8]]) -> Result<(Vec<u32>, Vec<bool>), (usize, PatternWrong)> {
    let mut text = Vec::with_capacity(patterns.iter().map(|p| p.len()).chain(avoid.iter().map(|a| a.len())).sum());
    let mut span = |b: &[u8]| {
        let at = text.len();
        text.extend_from_slice(b);
        Span { at, n: b.len() }
    };
    let patterns: Vec<Span> = patterns.iter().map(|p| span(p.as_bytes())).collect();
    let avoid: Vec<Span> = avoid.iter().map(|a| span(a)).collect();
    // memory that nothing is written to costs nothing
    let mut next = Vec::<u32>::with_capacity(MAX_STATES * 256);
    let mut accept = Vec::<bool>::with_capacity(MAX_STATES);
    let mut out = Compiled::default();
    // SAFETY: the library reads the texts and the places in them, and writes to `next` and `accept` no more than there
    // is room for, all during the call. What it reads of the two it has written before.
    unsafe {
        gr_grammar_regex(
            text.as_ptr(), text.len(), patterns.as_ptr(), patterns.len(), avoid.as_ptr(), avoid.len(), min, max,
            next.as_mut_ptr(), MAX_STATES * 256, accept.as_mut_ptr(), MAX_STATES, &mut out,
        );
    }
    use PatternWrong::*;
    let wrong = match out.code {
        0 => {
            assert!(out.states <= MAX_STATES, "an automaton has no more states than there was room for");
            // SAFETY: the library has written the rows of this many states.
            unsafe {
                next.set_len(out.states * 256);
                accept.set_len(out.states);
            }
            next.shrink_to_fit();
            accept.shrink_to_fit();
            return Ok((next, accept));
        }
        1 => Long,
        2 => Unbalanced,
        3 => Dollar,
        4 => Below,
        5 => Counts,
        6 => Twice,
        7 => Early,
        8 => Look,
        9 => Depth,
        10 => Group,
        11 => Anchor,
        12 => Nothing,
        13 => Hex,
        14 => Surrogate,
        15 => Backslash,
        16 => Word,
        17 => Back,
        18 => Escape(char::from_u32(out.c).unwrap_or(char::REPLACEMENT_CHARACTER)),
        19 => Class,
        20 => RangeSet,
        21 => Order,
        22 => Many,
        23 => Negated,
        24 => States,
        25 => AllStates,
        26 => Steps,
        27 => Automaton,
        28 => NoString,
        code => unreachable!("the library refuses this call ({code})"),
    };
    Err((out.which, wrong))
}
