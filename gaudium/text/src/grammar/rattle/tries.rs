//! The tries that the library in Rattle grows, as the compiler's own.
use super::*;
use gaudium_rattle::grammar::schema::{self as library, Offer, OfferWrong, Trie};

fn budget(b: Budget) -> library::Budget {
    library::Budget { used: b.used, cap: b.cap, node: NODE_BYTES, entry: ENTRY_BYTES }
}

fn nodes(t: &Trie) -> Nodes {
    let children = |b: &library::Branch| t.children[b.first as usize..][..b.n as usize].iter().map(|c| (c.byte, c.to)).collect();
    t.nodes.iter().map(|b| TrieNode { children: children(b), leaf: b.leaf }).collect()
}

pub fn literals(lits: &[(Vec<u8>, u32)], base: u32, before: Budget) -> (Option<Nodes>, Budget) {
    let (t, used) = library::trie(lits.iter().map(|l| (l.0.as_slice(), l.1)), base, &budget(before), false);
    (t.map(|t| nodes(&t)), Budget { used, ..before })
}

pub fn keys(keys: &[String], base: u32, before: Budget) -> (Option<Keys>, Budget) {
    let words = keys.iter().enumerate().map(|(i, k)| (k.as_bytes(), i as u32));
    let (t, used) = library::trie(words, base, &budget(before), true);
    let keys = t.map(|t| Keys { nodes: nodes(&t), spans: t.parts.iter().map(|p| (p.from, p.to)).collect(), idx: t.entries });
    (keys, Budget { used, ..before })
}

pub fn check_alternatives(nodes: &[Node]) -> Result<(), Wrong> {
    let mut branches = Vec::with_capacity(nodes.len());
    let offers: Vec<Offer> = nodes
        .iter()
        .map(|n| match n {
            Node::Alt(b) => {
                let first = branches.len() as u32;
                branches.extend_from_slice(b);
                Offer { first, n: b.len() as u32 }
            }
            _ => Offer { first: 0, n: u32::MAX },
        })
        .collect();
    library::alternatives(&offers, &branches, MAX_ALIVE).map_err(|e| match e {
        OfferWrong::Loop => Wrong::Loop,
        OfferWrong::Wide => Wrong::Wide,
    })
}
