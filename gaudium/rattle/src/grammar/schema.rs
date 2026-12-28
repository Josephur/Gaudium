//! Tries of keys and literals, and alternatives.

/// Bytes that a grammar has taken and may take, and what a node of a trie takes of them, and an entry of a key.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Budget {
    pub used: u64,
    pub cap: u64,
    pub node: u64,
    pub entry: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Word {
    at: usize,
    n: usize,
    leaf: u32,
}

/// `n` children from `first` on, and what a word that ends here means (`u32::MAX`: none does).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Branch {
    pub first: u32,
    pub n: u32,
    pub leaf: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Child {
    pub byte: u8,
    pub to: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Part {
    pub from: u32,
    pub to: u32,
}

#[repr(C)]
#[derive(Default)]
struct Grown {
    code: u8,
    nodes: usize,
    children: usize,
    entries: usize,
    used: u64,
}

/// The branches of a node.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Offer {
    pub first: u32,
    /// `u32::MAX`: it offers no alternatives.
    pub n: u32,
}

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gr_grammar_trie(
        text: *const u8, n: usize, words: *const Word, n_words: usize, base: u32, budget: &Budget, listed: bool, nodes: *mut Branch, node_room: usize,
        children: *mut Child, child_room: usize, parts: *mut Part, part_room: usize, entries: *mut u32, entry_room: usize, out: &mut Grown,
    );
    fn gr_grammar_alternatives(offers: *const Offer, n: usize, branches: *const u32, n_branches: usize, cap: u64) -> u8;
}

/// A trie: its nodes, their children, and with `listed` the numbers of the words below each node.
pub struct Trie {
    pub nodes: Vec<Branch>,
    pub children: Vec<Child>,
    pub parts: Vec<Part>,
    pub entries: Vec<u32>,
}

/// The trie over words, each with what its end means, its nodes numbered from `base` on. `None`: it takes more than the
/// budget has. The second is the budget's `used` behind it.
// TODO(rusty-bends-overhaul): the buffers have room for a trie of any words: a node and an entry for each byte, one more
// node, and one more entry for each word.
pub fn trie<'a>(words: impl Iterator<Item = (&'a [u8], u32)> + Clone, base: u32, budget: &Budget, listed: bool) -> (Option<Trie>, u64) {
    let bytes = words.clone().map(|w| w.0.len()).sum::<usize>();
    let mut text = Vec::with_capacity(bytes);
    let words: Vec<Word> = words
        .map(|(w, leaf)| {
            let at = text.len();
            text.extend_from_slice(w);
            Word { at, n: w.len(), leaf }
        })
        .collect();
    let lists = if listed { bytes + words.len() } else { 0 };
    let mut t = Trie {
        nodes: Vec::with_capacity(bytes + 1),
        children: Vec::with_capacity(bytes),
        parts: Vec::with_capacity(if listed { bytes + 1 } else { 0 }),
        entries: Vec::with_capacity(lists),
    };
    let mut out = Grown::default();
    // SAFETY: the library reads the text, the words and the budget, and writes to the four buffers no more than there is
    // room for, all during the call. What it reads of them it has written before.
    unsafe {
        gr_grammar_trie(
            text.as_ptr(), text.len(), words.as_ptr(), words.len(), base, budget, listed, t.nodes.as_mut_ptr(), t.nodes.capacity(),
            t.children.as_mut_ptr(), t.children.capacity(), t.parts.as_mut_ptr(), t.parts.capacity(), t.entries.as_mut_ptr(), t.entries.capacity(),
            &mut out,
        );
    }
    if out.code == 1 {
        return (None, out.used);
    }
    let n_parts = if listed { out.nodes } else { 0 };
    assert!(
        out.code == 0 && out.nodes <= t.nodes.capacity() && out.children <= t.children.capacity() && n_parts <= t.parts.capacity() && out.entries <= t.entries.capacity(),
        "a trie has no more nodes than its words have bytes, and one"
    );
    // SAFETY: the library has written this much of each.
    unsafe {
        t.nodes.set_len(out.nodes);
        t.children.set_len(out.children);
        t.parts.set_len(n_parts);
        t.entries.set_len(out.entries);
    }
    (Some(t), out.used)
}

/// What is wrong with alternatives that lead to alternatives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OfferWrong {
    /// One leads back to itself.
    Loop,
    /// One offers more than the cap at once.
    Wide,
}

pub fn alternatives(offers: &[Offer], branches: &[u32], cap: u64) -> Result<(), OfferWrong> {
    // SAFETY: two slices, read during the call only.
    match unsafe { gr_grammar_alternatives(offers.as_ptr(), offers.len(), branches.as_ptr(), branches.len(), cap) } {
        0 => Ok(()),
        1 => Err(OfferWrong::Loop),
        _ => Err(OfferWrong::Wide),
    }
}
