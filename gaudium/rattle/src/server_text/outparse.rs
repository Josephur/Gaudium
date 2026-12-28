//! The reader of a reply: tags and stop strings in it, and the steps through its tool calls.
use super::Span;
use std::mem::MaybeUninit;

/// Words that are looked for together.
#[derive(Clone, Debug, Default)]
pub struct Words {
    text: String,
    spans: Vec<Span>,
}

impl Words {
    pub fn new<'a>(words: impl Iterator<Item = &'a str>) -> Self {
        let mut all = Self::default();
        for w in words {
            all.spans.push(Span { at: all.text.len(), n: w.len() });
            all.text.push_str(w);
        }
        all
    }
}

#[repr(C)]
struct Found {
    at: usize,
    which: usize,
}

/// What to do next: `act` with the `n` bytes from `at` on, before the first `cut` bytes go.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub act: u8,
    pub at: usize,
    pub n: usize,
    pub cut: usize,
}

/// Where a reader is in a JSON object.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Balance {
    pub depth: usize,
    pub in_str: bool,
    pub esc: bool,
}

#[repr(C)]
struct Tag {
    parameter: bool,
    name: Span,
    value: Span,
}

extern "C" {
    fn gr_reply_scan(text: *const u8, n: usize, words: *const u8, n_words: usize, spans: *const Span, n_spans: usize, out: *mut Found);
    fn gr_reply_params(tb: *const u8, n: usize, state: u8, last: bool, close: *const u8, n_close: usize, out: *mut Step);
    #[allow(clippy::too_many_arguments)]
    fn gr_reply_call(
        tb: *const u8, n: usize, state: u8, in_array: bool, last: bool, open_str: *const u8, n_open: usize, close_str: *const u8, n_close_str: usize,
        close: *const u8, n_close: usize, out: *mut Step,
    );
    #[allow(clippy::too_many_arguments)]
    fn gr_reply_args(tb: *const u8, n: usize, json: bool, last: bool, sep: *const u8, n_sep: usize, balance: *mut Balance, out: *mut Step);
    fn gr_reply_invokes(raw: *const u8, n: usize, out: *mut Tag, room: usize) -> usize;
}

/// Where the first of `words` is and which; without one, how much of the text can not become one any more.
#[inline]
pub fn scan(text: &str, words: &Words) -> (usize, Option<usize>) {
    let mut out = MaybeUninit::uninit();
    // SAFETY: three slices that are read during the call, and `out`, which the library writes.
    let found: Found = unsafe {
        gr_reply_scan(text.as_ptr(), text.len(), words.text.as_ptr(), words.text.len(), words.spans.as_ptr(), words.spans.len(), out.as_mut_ptr());
        out.assume_init()
    };
    (found.at, (found.which != usize::MAX).then_some(found.which))
}

/// The next step in a block of parameters.
#[inline]
pub fn params(tb: &str, state: u8, last: bool, close: &str) -> Step {
    let mut out = MaybeUninit::uninit();
    // SAFETY: two slices that are read during the call, and `out`, which the library writes.
    unsafe {
        gr_reply_params(tb.as_ptr(), tb.len(), state, last, close.as_ptr(), close.len(), out.as_mut_ptr());
        out.assume_init()
    }
}

/// The next step in the call form. `strings` are the marks around a string.
#[inline]
pub fn call(tb: &str, state: u8, in_array: bool, last: bool, strings: (&str, &str), close: &str) -> Step {
    let mut out = MaybeUninit::uninit();
    let (a, b) = strings;
    // SAFETY: four slices that are read during the call, and `out`, which the library writes.
    unsafe {
        gr_reply_call(tb.as_ptr(), tb.len(), state, in_array, last, a.as_ptr(), a.len(), b.as_ptr(), b.len(), close.as_ptr(), close.len(), out.as_mut_ptr());
        out.assume_init()
    }
}

/// The next step in a name with a JSON object behind it.
#[inline]
pub fn args(tb: &str, json: bool, last: bool, sep: &str, mut balance: Balance) -> (Step, Balance) {
    let mut out = MaybeUninit::uninit();
    // SAFETY: two slices that are read during the call, `balance`, and `out`, which the library writes.
    let step = unsafe {
        gr_reply_args(tb.as_ptr(), tb.len(), json, last, sep.as_ptr(), sep.len(), &mut balance, out.as_mut_ptr());
        out.assume_init()
    };
    (step, balance)
}

/// The calls in a message to a tool: the name of each, and of its parameters the names and values. The names are as
/// they are written, with their escapes.
// TODO(rusty-bends-overhaul): there are never more tags than there was room for: the shortest has 14 bytes.
pub fn invokes(raw: &str) -> Vec<(&str, Vec<(&str, &str)>)> {
    let mut tags = Vec::<Tag>::with_capacity(raw.len() / 14 + 1);
    // SAFETY: the library reads `raw` and writes the tags it counts, as far as there is room.
    unsafe {
        let n = gr_reply_invokes(raw.as_ptr(), raw.len(), tags.as_mut_ptr(), tags.capacity());
        assert!(n <= tags.capacity());
        tags.set_len(n);
    }
    let mut calls: Vec<(&str, Vec<(&str, &str)>)> = Vec::new();
    for t in tags {
        match calls.last_mut() {
            Some(call) if t.parameter => call.1.push((t.name.of(raw), t.value.of(raw))),
            _ => calls.push((t.name.of(raw), Vec::new())),
        }
    }
    calls
}
