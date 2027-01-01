//! The sizes one checkpoint of the family gives the engine, read from the graphs its
//! description built: the layout, the prompt schedule, prompt reuse and the kernels' contracts
//! all take them from here, so that no model's own numbers are written into them.
use super::{layout, Result};
pub(super) use crate::engine::direct_pages::joint::Heads;
use crate::graph::GraphBuilder;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Geometry {
    pub hidden: u64,
    /// Rows of the vocabulary matrices on the card.
    pub vocab: u64,
    /// How many of them are tokens, where a program says so (0: all of them): the rows behind are
    /// never a token of a request (`engine/lm_head.rs`).
    pub tokens: u64,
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
    /// Key and value heads of a recurrent layer (none in a model of attention alone).
    pub recurrence: [u64; 2],
    /// Routed experts of each layer (none in a dense model).
    pub experts: u64,
    /// Experts selected per token in each routed layer (zero in a dense model).
    pub top_k: usize,
    /// The drafter's layers in the graphs (none without a drafter).
    pub draft_layers: usize,
    /// Rows of the drafter's block, the anchor and its proposals (0 without a drafter).
    pub draft_rows: u32,
    /// Rows of the drafter's context caches.
    pub draft_context: u64,
}

/// Channels of one head of a recurrence.
const RECURRENT_HEAD: u64 = 128;

impl Geometry {
    pub(super) fn heads(&self) -> Heads {
        Heads { kv: self.kv_heads, queries: self.queries, width: self.head }
    }

    /// The sizes of the model `g` runs, any one of its programs.
    // TODO(proof #1217): the attention layers are layers of the model with caches of one
    // shape, and the layers' names are 0 up to `layers` without a gap.
    pub(super) fn of(g: &GraphBuilder) -> Result<Self> {
        let mut out = Self::default();
        let mut seen = std::collections::BTreeSet::new();
        // rows of a tile, and the query rows of an attention layer
        let (mut rows, mut asked) = (0, 0);
        // channels of the first recurrence's convolution: queries, keys and values
        let mut convolved = 0;
        for n in g.node_io_views() {
            if let Some(l) = layout::layer(n.name) {
                seen.insert(l);
            }
            // (the pick of a model with rows behind its vocabulary says how many scores are tokens)
            if let Some(tokens) = crate::engine::lm_head::first_scores(g.node_params(n.name)).filter(|_| n.guid == "argmax_fwd_bf16") {
                out.tokens = tokens;
            }
            if n.guid == crate::engine::direct_experts::NODE {
                match n.inputs.get(4).map(|bank| &*bank.dims) {
                    Some(&[_, _, experts]) if experts > 0 && [0, experts].contains(&out.experts) => out.experts = experts,
                    bank => return Err(format!("experts of an unexpected bank {bank:?} at {}", n.name).into()),
                }
                match n.inputs.get(1).map(|rid| &*rid.dims) {
                    Some(&[routes, _]) if routes > 0 && [0, routes as usize].contains(&out.top_k) => out.top_k = routes as usize,
                    rid => return Err(format!("experts of an unexpected route shape {rid:?} at {}", n.name).into()),
                }
            }
            for v in n.inputs.iter().chain(&n.outputs) {
                match (v.name, &*v.dims) {
                    ("embed_table", &[hidden, vocab]) => (out.hidden, out.vocab) = (hidden, vocab),
                    ("L0_m" | "L0_ms", &[inter, t]) => (out.inter, rows) = (inter, t),
                    ("L0_gs" | "L0_gs_in", &[_, _, values, ..]) => out.recurrence[1] = values,
                    ("next_ids", &[n]) => out.draft_rows = u32::try_from(n)?,
                    ("L0_conv_w", &[channels, _]) => convolved = channels,
                    (name, &[_, n, _]) if name.starts_with('L') && name.ends_with("_qb") => {
                        if asked != 0 && asked != n {
                            return Err(format!("attention layers of two query counts at {name}").into());
                        }
                        asked = n;
                    }
                    (name, &[head, rows_of_cache, heads]) if name.ends_with("_kcache") => {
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
                            out.draft_context = rows_of_cache;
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
        if out.tokens >= out.vocab {
            return Err(format!("a readout of {} tokens in {} rows", out.tokens, out.vocab).into());
        }
        if out.inter == 0 || !asked.is_multiple_of(rows) || (asked == 0) != out.attention.is_empty() {
            return Err("programs without an MLP or with uneven query rows".into());
        }
        out.queries = asked / rows;
        let [keys, values] = &mut out.recurrence;
        *keys = (convolved / RECURRENT_HEAD).saturating_sub(*values) / 2;
        if convolved != RECURRENT_HEAD * (2 * *keys + *values) || (*keys == 0) != (out.attention.len() == out.layers) {
            return Err(format!("a recurrence of {keys} key and {values} value heads over {convolved} channels").into());
        }
        Ok(out)
    }

    /// The sizes of a model whose programs have these and `other`: only the wider ones hold the
    /// drafter, and only the verify steps its block.
    // TODO(proof #1217): two programs of one load differ in nothing but the drafter's parts
    // one of them lacks.
    pub(super) fn join(&mut self, other: Self) -> bool {
        self.draft_layers = self.draft_layers.max(other.draft_layers);
        self.draft_rows = self.draft_rows.max(other.draft_rows);
        self.draft_context = self.draft_context.max(other.draft_context);
        // (a prompt tile has no readout, so it does not say)
        if other.tokens != 0 && self.tokens != 0 && other.tokens != self.tokens {
            return false;
        }
        self.tokens = self.tokens.max(other.tokens);
        let Self { draft_layers, draft_rows, draft_context, tokens, .. } = *self;
        *self == Self { draft_layers, draft_rows, draft_context, tokens, ..other }
    }

    /// Whether a drafter's attention sums its values in two halves: its rings hold more rows than
    /// one product takes.
    pub(super) fn split_ring(&self) -> bool {
        self.draft_context == super::RING
    }

    /// The recurrent layers, in order.
    pub(super) fn recurrent(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.layers).filter(|l| !self.attention.contains(l))
    }

    /// Channels of the queries, keys and values of a recurrent layer, and of its gate.
    pub(super) fn recurrent_widths(&self) -> [u64; 2] {
        let [keys, values] = self.recurrence;
        [RECURRENT_HEAD * (2 * keys + values), RECURRENT_HEAD * values]
    }

    /// The model has recurrent layers, whose prompt tiles are whole chunks or up to 64 rows.
    pub(super) fn recurs(&self) -> bool {
        self.recurrence[1] > 0
    }

    /// Whether the front projection of a recurrent layer has a product of 256 rows (`product`), so
    /// that a 512-row tile may run it in halves.
    pub(super) fn halved_front(&self) -> bool {
        self.hidden == 5120 && self.recurrence == [16, 48]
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
