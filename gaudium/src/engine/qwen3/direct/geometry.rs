//! The sizes one checkpoint of the family gives the engine, read from the graphs its
//! description built: the layout, the prompt schedule, prompt reuse and the kernels' contracts
//! all take them from here, so that no model's own numbers are written into them.
use super::{layout, Result};
use crate::synapse::graph::GraphBuilder;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Geometry {
    pub hidden: u64,
    pub vocab: u64,
    /// Decoder layers.
    pub layers: usize,
    /// The layers with attention, in order; every other one is a recurrence.
    pub attention: Vec<usize>,
    /// Channels of one attention head.
    pub head: u64,
    pub kv_heads: u64,
    /// Query heads of each K/V head.
    pub queries: u64,
    /// Channels between the two halves of a layer's MLP.
    pub inter: u64,
    /// The drafter's layers in the graphs (none without a drafter).
    pub draft_layers: usize,
}

/// The heads of a model's attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Heads {
    /// K/V heads.
    pub kv: u64,
    /// Query heads of each.
    pub queries: u64,
    /// Channels of one head.
    pub width: u64,
}

impl Geometry {
    pub(super) fn heads(&self) -> Heads {
        Heads { kv: self.kv_heads, queries: self.queries, width: self.head }
    }

    /// The sizes of the model `g` runs, any one of its programs.
    // TODO(rusty-bends-overhaul): the attention layers are layers of the model with caches of one
    // shape, and the layers' names are 0 up to `layers` without a gap.
    pub(super) fn of(g: &GraphBuilder) -> Result<Self> {
        let mut out = Self::default();
        let mut seen = std::collections::BTreeSet::new();
        // rows of a tile, and the query rows of an attention layer
        let (mut rows, mut asked) = (0, 0);
        for n in g.node_io_views() {
            if let Some(l) = layout::layer(n.name) {
                seen.insert(l);
            }
            for v in n.inputs.iter().chain(&n.outputs) {
                match (v.name, &*v.dims) {
                    ("embed_table", &[hidden, vocab]) => (out.hidden, out.vocab) = (hidden, vocab),
                    ("L0_m", &[inter, t]) => (out.inter, rows) = (inter, t),
                    (name, &[_, n, _]) if name.starts_with('L') && name.ends_with("_qb") => {
                        if asked != 0 && asked != n {
                            return Err(format!("attention layers of two query counts at {name}").into());
                        }
                        asked = n;
                    }
                    (name, &[head, _, heads]) if name.ends_with("_kcache") => {
                        if let Some(l) = layout::layer(name) {
                            if !out.attention.is_empty() && (out.head, out.kv_heads) != (head, heads) {
                                return Err(format!("attention layers of two shapes at {name}").into());
                            }
                            (out.head, out.kv_heads) = (head, heads);
                            if !out.attention.contains(&l) {
                                out.attention.push(l);
                            }
                        } else if let Some(i) = name.strip_prefix('D').and_then(|r| r.split('_').next()?.parse::<usize>().ok()) {
                            out.draft_layers = out.draft_layers.max(i + 1);
                        }
                    }
                    _ => {}
                }
            }
        }
        out.layers = seen.len();
        out.attention.sort_unstable();
        if out.hidden == 0 || out.vocab == 0 || !seen.into_iter().eq(0..out.layers) {
            return Err("programs without an embedding or with a missing layer".into());
        }
        if out.inter == 0 || !asked.is_multiple_of(rows) || (asked == 0) != out.attention.is_empty() {
            return Err("programs without an MLP or with uneven query rows".into());
        }
        out.queries = asked / rows;
        Ok(out)
    }

    /// The recurrent layers, in order.
    pub(super) fn recurrent(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.layers).filter(|l| !self.attention.contains(l))
    }

    /// Channels of a row of a K or V cache.
    pub(super) fn kv_width(&self) -> u64 {
        self.head * self.kv_heads
    }

    /// Channels of a row of every query head.
    pub(super) fn core(&self) -> u64 {
        self.kv_width() * self.queries
    }
}
