//! What the compiler builds from the names, the literals and the alternatives of a schema: a trie of an object's keys
//! or of literals within the compile budget, the order of an object's properties, and the check that alternatives end.

use super::{Node, NodeId, TrieNode, MAX_ALIVE, NO_LEAF};
use crate::decisions;

#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
#[path = "rattle/tries.rs"]
pub(super) mod rattle;

/// The bytes charged for one trie node.
const NODE_BYTES: u64 = std::mem::size_of::<TrieNode>() as u64 + 8;
/// The bytes charged for a key in the list of each trie node that it passes.
const ENTRY_BYTES: u64 = 4;

/// The compile budget before and after a trie: bytes used, and the cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub used: u64,
    pub cap: u64,
}

impl Budget {
    fn charge(&mut self, bytes: u64) -> bool {
        let ok = decisions::gram_budget_ok(self.used, bytes, self.cap);
        self.used = decisions::gram_budget_charge(self.used, bytes, self.cap);
        ok
    }
}

/// The nodes of a trie, numbered from the `base` that was asked for, the root first.
type Nodes = Vec<TrieNode>;

/// An object's keys: their trie, and of each of its nodes the range of `idx` with the keys below it, in order.
#[derive(Debug, Default, PartialEq)]
pub struct Keys {
    pub nodes: Nodes,
    pub spans: Vec<(u32, u32)>,
    pub idx: Vec<u32>,
}

/// The trie node under `cur` for byte `c`, made when missing (`None`: past the budget).
fn child(nodes: &mut Nodes, budget: &mut Budget, base: u32, cur: u32, c: u8) -> Option<u32> {
    if let Some(n) = nodes[(cur - base) as usize].child(c) {
        return Some(n);
    }
    let n = node(nodes, budget, base)?;
    let kids = &mut nodes[(cur - base) as usize].children;
    let at = kids.partition_point(|e| e.0 < c);
    kids.insert(at, (c, n));
    Some(n)
}

fn node(nodes: &mut Nodes, budget: &mut Budget, base: u32) -> Option<u32> {
    if !budget.charge(NODE_BYTES) {
        return None;
    }
    nodes.push(TrieNode { children: Vec::new(), leaf: NO_LEAF });
    Some(base + (nodes.len() - 1) as u32)
}

/// A trie over `lits`, each ending with its leaf value; of two equal ones the first keeps its leaf. `None`: past the
/// budget.
pub fn literals(lits: &[(Vec<u8>, u32)], base: u32, budget: Budget) -> (Option<Nodes>, Budget) {
    let bytes = lits.iter().map(|l| l.0.len()).sum();
    super::in_both!(bytes, literals_in_rust(lits, base, budget), rattle::literals(lits, base, budget))
}

pub(super) fn literals_in_rust(lits: &[(Vec<u8>, u32)], base: u32, mut budget: Budget) -> (Option<Nodes>, Budget) {
    let mut nodes = Vec::new();
    let mut grow = || {
        let root = node(&mut nodes, &mut budget, base)?;
        for (bytes, leaf) in lits {
            let mut cur = root;
            for &c in bytes {
                cur = child(&mut nodes, &mut budget, base, cur, c)?;
            }
            let end = &mut nodes[(cur - base) as usize].leaf;
            if *end == NO_LEAF {
                *end = *leaf;
            }
        }
        Some(())
    };
    let fits = grow().is_some();
    (fits.then_some(nodes), budget)
}

/// The trie of an object's keys as they are written, its leaves the property indices. `None`: past the budget.
pub fn keys(keys: &[String], base: u32, budget: Budget) -> (Option<Keys>, Budget) {
    let bytes = keys.iter().map(String::len).sum();
    super::in_both!(bytes, keys_in_rust(keys, base, budget), rattle::keys(keys, base, budget))
}

pub(super) fn keys_in_rust(keys: &[String], base: u32, mut budget: Budget) -> (Option<Keys>, Budget) {
    let mut nodes = Vec::new();
    // each node lists the indices below it, in increasing order (each key adds its index once per byte)
    let mut lists: Vec<Vec<u32>> = vec![Vec::new()];
    let mut grow = || {
        let root = node(&mut nodes, &mut budget, base)?;
        for (i, q) in keys.iter().enumerate() {
            if !budget.charge(ENTRY_BYTES * (q.len() as u64 + 1)) {
                return None;
            }
            let mut cur = root;
            lists[0].push(i as u32);
            for &c in q.as_bytes() {
                cur = child(&mut nodes, &mut budget, base, cur, c)?;
                let at = (cur - root) as usize;
                if at >= lists.len() {
                    lists.resize(at + 1, Vec::new());
                }
                lists[at].push(i as u32);
            }
            let end = &mut nodes[(cur - base) as usize].leaf;
            if *end == NO_LEAF {
                *end = i as u32;
            }
        }
        Some(())
    };
    if grow().is_none() {
        return (None, budget);
    }
    let mut spans = Vec::with_capacity(lists.len());
    let mut idx = Vec::new();
    for l in lists {
        let a = idx.len() as u32;
        idx.extend(l);
        spans.push((a, idx.len() as u32));
    }
    (Some(Keys { nodes, spans, idx }), budget)
}

/// Per position among an object's properties: the last one that may come next (the next required one, else the last),
/// and, with a position more, that no required one is left.
pub fn order(required: &[bool]) -> (Vec<u32>, Vec<bool>) {
    let n = required.len();
    let mut close_ok = vec![true; n + 1];
    let mut last = vec![0u32; n];
    let mut next_req = None;
    for p in (0..n).rev() {
        if required[p] {
            next_req = Some(p as u32);
        }
        close_ok[p] = close_ok[p + 1] && !required[p];
        last[p] = next_req.unwrap_or(n as u32 - 1);
    }
    (last, close_ok)
}

/// What is wrong with a grammar's alternatives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wrong {
    /// A reference leads back to itself without a byte in between: it would be entered without end.
    Loop,
    /// One step offers more alternatives than [`MAX_ALIVE`].
    Wide,
}

/// Every set of alternatives one step enters at once (an `anyOf`, with the `anyOf`s and references its branches lead
/// to without a byte in between) is one the automaton can follow (`gram_alive_ok` with `MAX_ALIVE`), and none leads
/// back to itself.
pub fn check_alternatives(nodes: &[Node]) -> Result<(), Wrong> {
    super::in_both!(nodes.len(), check_alternatives_in_rust(nodes), rattle::check_alternatives(nodes))
}

pub(super) fn check_alternatives_in_rust(nodes: &[Node]) -> Result<(), Wrong> {
    let branches = |id: usize| -> Option<&[NodeId]> {
        match &nodes[id] {
            Node::Alt(b) => Some(b),
            _ => None,
        }
    };
    // 0: not seen, 1: on the path, 2: done; width saturates past the cap
    let mut state = vec![0u8; nodes.len()];
    let mut width = vec![0u64; nodes.len()];
    let cap = MAX_ALIVE + 1;
    for start in 0..nodes.len() {
        if state[start] != 0 || branches(start).is_none() {
            continue;
        }
        let mut path: Vec<(usize, usize)> = vec![(start, 0)];
        state[start] = 1;
        while let Some(&mut (id, ref mut next)) = path.last_mut() {
            let bs = branches(id).unwrap_or_default();
            if let Some(&b) = bs.get(*next) {
                *next += 1;
                let b = b as usize;
                if branches(b).is_some() {
                    match state[b] {
                        0 => {
                            state[b] = 1;
                            path.push((b, 0));
                        }
                        1 => return Err(Wrong::Loop),
                        _ => {}
                    }
                }
                continue;
            }
            let all = bs
                .iter()
                .map(|&b| if branches(b as usize).is_some() { width[b as usize] } else { 1 })
                .fold(0u64, |a, x| a.saturating_add(x).min(cap));
            if !decisions::gram_alive_ok(all, MAX_ALIVE) {
                return Err(Wrong::Wide);
            }
            width[id] = all;
            state[id] = 2;
            path.pop();
        }
    }
    Ok(())
}
