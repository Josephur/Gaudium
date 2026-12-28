//! Finds tags and stop strings in a reply that arrives in pieces: the first of several words, or how much of the text
//! can not become one of them any more.
use crate::core::tool_calls::{hold_back_limit, release_len};

/// Answers in the language that is asked for: `$rust`, or its twin in Rattle in a build with it. A process that holds a
/// card runs Rust and takes no lock here, since this runs for each token.
macro_rules! in_both {
    ($bytes:expr, $rust:expr, $rattle:expr) => {{
        #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
        let answer = {
            use gaudium_base::both::{closed, run, Part, Same};
            if closed() { $rust } else { run(Part::ServerText, $bytes, || Same($rust), || Same($rattle)).0 }
        };
        #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
        let answer = {
            let _: usize = $bytes;
            $rust
        };
        answer
    }};
}
pub(super) use in_both;

/// Words that are looked for together.
#[derive(Clone, Debug)]
pub(super) struct Words {
    list: Vec<String>,
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    pub(super) flat: gaudium_rattle::server_text::outparse::Words,
}

/// Where the first of the words is and which it is, or `None` and how many bytes may go: the rest is held back, as it
/// may still become one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Found {
    pub at: usize,
    pub which: Option<usize>,
}

impl Words {
    pub fn new(list: Vec<String>) -> Self {
        Self {
            #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
            flat: gaudium_rattle::server_text::outparse::Words::new(list.iter().map(String::as_str)),
            list,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    pub fn word(&self, i: usize) -> &str {
        &self.list[i]
    }

    pub fn scan(&self, text: &str) -> Found {
        in_both!(text.len(), self.scan_in_rust(text), super::rattle::scan(text, self))
    }

    pub fn scan_in_rust(&self, text: &str) -> Found {
        scan(text, self.list.iter().map(String::as_str))
    }
}

/// The first of `words` in `text`; of several at one place the first in the list.
pub(super) fn scan<'a>(text: &str, words: impl Iterator<Item = &'a str> + Clone) -> Found {
    let hit = words.clone().enumerate().filter_map(|(i, w)| text.find(w).map(|p| (p, i))).min();
    match hit {
        Some((at, which)) => Found { at, which: Some(which) },
        None => {
            let hold = words.map(|w| partial_suffix(text, w)).max().unwrap_or(0);
            Found { at: release_len(text.len(), hold), which: None }
        }
    }
}

/// Length of the longest suffix of `s` that is a proper prefix of `tag`.
fn partial_suffix(s: &str, tag: &str) -> usize {
    // the verified bound: a proper prefix of the tag, no longer than the text
    let m = hold_back_limit(s.len(), tag.len());
    (1..=m)
        .rev()
        .find(|&k| {
            s.is_char_boundary(s.len() - k)
                && tag.is_char_boundary(k)
                && s.as_bytes()[s.len() - k..] == tag.as_bytes()[..k]
        })
        .unwrap_or(0)
}
