//! Host-only layout of one replay-form target step of 1, 2, 4, 8, 32 or 64 packed rows.
//! The graph is the engine's own speculative trunk: the
//! recurrence keeps its chunk state in place (`gaudium_gdn_grid`), PLE and the
//! convolution state resume from the checkpoint row named by `a_in`, and attention
//! writes its caches in place at `cursor + row`.
//!
//! One model layout serves the plain one-row step and every width, so a
//! width can change between steps and a plain row can hand its state to the
//! first replay step. A context of more than one 4096-token KV chunk grows
//! the caches, the rotary tables and the block scores, never a row-shaped
//! region. Nothing here submits work or owns a device buffer.
use super::{
    attention::Attention, connect, geometry, lifetimes, place, schedule, DecodePlan, Links,
    NodeIoView, Result, Shape, Span, Tile, CACHE_LINE,
};
use crate::engine::direct_experts::{self, Part, Pass};
use crate::engine::qwen4::{
    classify, classify_step, graphs, is_q4_weight_or_table, split_layer, BufKind, ModelSpec,
    Q4Plan, KV_CHUNK,
};
use crate::engine::insight::direct::Blocks;
use crate::synapse::graph::GraphBuilder;
use crate::verified::q4_pair_slot;
use g2cf_exec::arena::SRAM_BYTES;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

/// Rows of every single-lane replay ring and checkpoint pair, shared by all widths.
pub const RING: u64 = 64;
/// Packed target rows of one single-lane step. One row is the replay form of a plain token.
pub const WIDTHS: [u64; 6] = [1, 2, 4, 8, 32, 64];
/// Largest replay context: 256 KV chunks of 4096 positions.
pub const MAX_CTX: u64 = 1_048_576;
// The selection kernel ranks every four-token block of the context in one row.
const _: () = assert!(MAX_CTX / graphs::QSA_KERNEL_GROUP <= graphs::QSA_SELECT_MAX_BLOCKS);
/// MME tiles of one launched product: a single descriptor list.
pub(in super::super) const LIST_TILES: u32 = 64;
/// Most one-tile index products of a layer, for a tile that drains behind each attention layer and for
/// one that drains once or never: with its other products a section stays below 4,096 operations.
const INDEX_PRODUCTS: [u64; 2] = [1024, 64];
/// Embedding rows behind the token table and rotary rows behind the tables of the positions, which
/// the host writes in front of a step that reads rows of a picture: as many as the largest prompt
/// block has, and for the rotary ones up to three slots more in front of each of its tiles.
pub const PLACED_ROWS: u64 = 2048;
pub const PLACED_SLOTS: u64 = PLACED_ROWS + 64;
/// Bytes of a row of the token table and of a rotary table.
pub(in super::super) const TOKEN_ROW: u64 = 4096;
pub(in super::super) const ROPE_ROW: u64 = 512;
/// What the rows behind a table have behind its name: they follow it in a sorted layout.
const PLACED: &str = "~";

/// Independent lanes in the two-slot speculative replay layout.
pub const TWO_SLOT_LANES: u64 = 2;
/// Ring rows per slot in the two-slot speculative replay layout (`K = 3` -> 4 verify rows).
pub const TWO_SLOT_RING: u64 = 4;
/// Per-slot target widths sharing the two-slot replay layout: `1` (exact 1-row/slot tail or
/// prefill, 2 packed rows) and `4` (`K = 3` speculative verify, 8 packed rows).
pub const TWO_SLOT_WIDTHS: [u64; 2] = [1, 4];

/// Multi-slot speculative replay geometry recorded on [`RowsPlan`].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct SlotSpecConfig {
    /// Number of independent slots (lanes).
    pub lanes: u64,
    /// Target rows per slot in this step (`1` or `4`).
    pub slot_rows: u64,
    /// Replay/checkpoint ring rows per slot shared across the layout (`4`).
    pub ring: u64,
}

impl SlotSpecConfig {
    /// Whether the slots are lanes of a one-lane load's layout ([`RowsPlan::build_shared_ctx`]).
    pub(in super::super) fn paired(&self) -> bool {
        self.ring == RING
    }
}

/// The own parts of the lanes of a shared step: one every `stride` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Parts {
    /// From the first lane's part to the end of the last's.
    all: Span,
    stride: u64,
    bytes: u64,
}

impl Parts {
    /// The parts of `lanes` lanes in `all`, each `bytes` long.
    // TODO(rusty-bends-overhaul): the parts are disjoint, aligned and inside `all`.
    pub(in super::super) fn new(all: Span, lanes: u64, bytes: u64) -> Result<Self> {
        let stride = all.bytes().checked_sub(bytes).filter(|_| lanes > 0).map(|rest| if lanes == 1 { bytes } else { rest / (lanes - 1) });
        match stride {
            Some(stride)
                if bytes > 0
                    && stride >= bytes
                    && (lanes - 1) * stride + bytes == all.bytes()
                    && all.address().is_multiple_of(CACHE_LINE)
                    && stride.is_multiple_of(CACHE_LINE) =>
            {
                Ok(Self { all, stride, bytes })
            }
            _ => Err("invalid parts of the lanes".into()),
        }
    }

    pub(in super::super) fn len(&self) -> u64 {
        (self.all.bytes() - self.bytes) / self.stride + 1
    }

    pub(in super::super) fn get(&self, lane: usize) -> Result<Span> {
        self.all.subspan(lane as u64 * self.stride, self.bytes).map_err(|e| format!("no part of lane {lane}: {e}"))
    }
}

/// The tensor of a one-lane step that slot tensor `s{j}_<rest>` of a paired step is.
fn of_one_lane(rest: &str) -> &str {
    match rest {
        "rp_first" => "sp_rp_first",
        rest => rest,
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct Region {
    offset: u64,
    bytes: u64,
}

/// The kind of a chunk state of the recurrence: the state in front of a chunk, and with `pending` the
/// rows of a chunk that is not full.
fn chunk_kind(name: &str, pending: bool) -> Option<&'static str> {
    match split_layer(name)?.1 {
        "gs" => Some("gs"),
        "gk" if pending => Some("gk"),
        "gd" if pending => Some("gd"),
        _ => None,
    }
}

/// Model bytes common to the plain step and all widths.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Layout {
    fixed: BTreeMap<String, Region>,
    pairs: BTreeMap<String, [Region; 2]>,
    pub weights: u64,
    pub kv: u64,
    /// Both sides of every state and replay pair, then the one-row checkpoints.
    pub recurrent: u64,
    pub step_io: u64,
    /// The final fixed regions are QSA gather outputs, overwritten before use.
    pub(in super::super) gather_offset: u64,
    bytes: u64,
    /// Bytes of the weights that lie there a second time ([`Self::add_rows`]).
    rows: u64,
}

/// Words of a cursor line.
pub(in super::super) const CURSOR_WORDS: u64 = 2;
/// Whether `name` is the cursor of a step or of one of its slots.
pub(in super::super) fn is_cursor(name: &str) -> bool {
    crate::core::lanes::slot_bound(name).map_or(name, |(_, rest)| rest) == "cursor"
}

/// What the copy of a weight by rows ([`Layout::add_rows`]) has behind the weight's name.
const ROWS: &str = "_rows";

/// The weight that `name` is a copy of by rows, if it is one.
pub(in super::super) fn copied(name: &str) -> Option<&str> {
    name.strip_suffix(ROWS)
}

impl Layout {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn pairs(&self) -> usize {
        self.pairs.len()
    }

    /// Bytes of the weights without their copies by rows.
    pub(in super::super) fn own_weights(&self) -> u64 {
        self.weights - self.rows
    }

    /// Places a second copy of the weights `names` behind the others, in the checkpoint's rows, and
    /// returns the bytes this takes. All that lay behind the weights moves on by as much.
    // TODO(rusty-bends-overhaul): every region keeps its size and its distance to the others of its
    // side of the weights' end, and a copy is as long as its weight and lies in the weights.
    pub(in super::super) fn add_rows<'n>(&mut self, names: impl IntoIterator<Item = &'n str>) -> Result<u64> {
        let (start, mut end) = (self.weights, self.weights);
        let mut copies = vec![];
        for name in names {
            let of = self.fixed.get(name).filter(|r| r.offset < start).ok_or_else(|| format!("{name} is no weight"))?;
            copies.push((format!("{name}{ROWS}"), Region { offset: end, bytes: of.bytes }));
            end = end.checked_add(of.bytes).and_then(|n| n.checked_next_multiple_of(CACHE_LINE)).ok_or("model storage overflow")?;
        }
        let more = end - start;
        self.bytes.checked_add(more).ok_or("model storage overflow")?;
        for r in self.fixed.values_mut().chain(self.pairs.values_mut().flatten()).filter(|r| r.offset >= start) {
            r.offset += more;
        }
        for at in [&mut self.weights, &mut self.gather_offset, &mut self.bytes, &mut self.rows] {
            *at += more;
        }
        for (name, r) in copies {
            if self.fixed.insert(name.clone(), r).is_some() {
                return Err(format!("{name} placed twice"));
            }
        }
        Ok(more)
    }

    /// The layer whose tensor lies at `offset`.
    pub(in super::super) fn layer_at(&self, offset: u64) -> Option<usize> {
        let all = self.fixed.iter().map(|(n, r)| (n, r)).chain(self.pairs.iter().flat_map(|(n, p)| p.iter().map(move |r| (n, r))));
        let mut here = all.filter(|(_, r)| r.offset <= offset && offset < r.offset + r.bytes);
        here.find_map(|(name, _)| split_layer(name).map(|(l, _)| l))
    }

    /// Bytes behind the weights: caches, states and step I/O.
    pub(in super::super) fn own_bytes(&self) -> u64 {
        self.bytes - self.weights
    }

    /// `(offset, bytes)` of every cache whose rows are only appended: K, V and the indexer's key
    /// rows and block entries of each attention layer. Each is one piece per 4,096-row chunk of
    /// the context, in order.
    // TODO(rusty-bends-overhaul): the caches are the regions between the weights and the state
    // pairs, all of them.
    pub(in super::super) fn row_caches(&self) -> Vec<(u64, u64)> {
        let mut out: Vec<_> = self
            .fixed
            .values()
            .filter(|r| r.offset >= self.weights && r.offset < self.weights + self.kv)
            .map(|r| (r.offset, r.bytes))
            .collect();
        out.sort_unstable();
        out
    }

    /// `(offset, bytes)` of the caches of [`Self::row_caches`] whose name ends with `kind`.
    pub(in super::super) fn named_caches(&self, kind: &str) -> Vec<(u64, u64)> {
        let all = self.row_caches();
        let mut out: Vec<_> = self.fixed.iter().filter(|(n, _)| n.ends_with(kind)).map(|(_, r)| (r.offset, r.bytes)).collect();
        out.retain(|c| all.contains(c));
        out.sort_unstable();
        out
    }

    /// One region each for side 0 and side 1 of every state pair, laid out alike (`None`: this
    /// layout does not keep the sides apart).
    // TODO(rusty-bends-overhaul): both regions hold every pair at the same offset and nothing else.
    pub(in super::super) fn sides(&self) -> Option<[(u64, u64); 2]> {
        let side = |i: usize| {
            let start = self.pairs.values().map(|p| p[i].offset).min()?;
            let end = self.pairs.values().map(|p| p[i].offset + p[i].bytes).max()?;
            Some((start, end.next_multiple_of(CACHE_LINE) - start))
        };
        let [even, odd] = [side(0)?, side(1)?];
        let alike = self.pairs.values().all(|[a, b]| a.bytes == b.bytes && a.offset - even.0 == b.offset.wrapping_sub(odd.0));
        (alike && even.1 == odd.1 && even.0 + even.1 <= odd.0).then_some([even, odd])
    }

    /// Row `slot` of the two convolution states that a prompt step leaves on side 1, as copies onto
    /// row 0 of side 0 that make it the input of an even step at slot 0. `[from, to]` offsets with
    /// rows, row bytes and pitch. (The state of the
    /// recurrence goes by [`Self::chunk_commits`], behind a wide tile only.)
    // TODO(rusty-bends-overhaul): the copies read rows of side 1 only, write side 0 only, and
    // cover one row of each convolution state of every layer once.
    pub(in super::super) fn commits(&self, slot: u64) -> Result<Vec<Commit>> {
        const CONV: u64 = 8192 * 4;
        if slot >= RING || self.sides().is_none() {
            return Err("no committed state rows".into());
        }
        let mut out: Vec<Commit> = Vec::new();
        for (kind, bytes) in [("cs", 3 * CONV), ("ps", 9 * CONV)] {
            let mut last: Option<(u64, u64)> = None;
            let mut pairs: Vec<_> = self.pairs.iter().collect();
            pairs.sort_by_key(|(_, p)| p[0].offset);
            for (name, [even, odd]) in pairs {
                if split_layer(name).is_none_or(|(_, k)| k != kind) {
                    continue;
                }
                if bytes * RING != even.bytes {
                    return Err(format!("unexpected convolution state {name}"));
                }
                let from = odd.offset + bytes * slot;
                // Layers of one kind sit at one pitch: they join into one transfer.
                match (&mut last, out.last_mut()) {
                    (Some((at, pitch)), Some(c)) if even.offset > *at && (c.rows == 1 || even.offset - *at == *pitch) => {
                        *pitch = even.offset - *at;
                        *at = even.offset;
                        c.pitch = *pitch;
                        c.rows += 1;
                    }
                    _ => {
                        out.push(Commit { from, to: even.offset, rows: 1, bytes, pitch: bytes });
                        last = Some((even.offset, bytes));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Slot `side` of the chunk state `pair` (`L<l>_gs`): what a wide prompt tile reads (0) or writes (1).
    // TODO(rusty-bends-overhaul): the slots are the halves of the region, whatever the parity.
    fn chunk_slot(&self, pair: &str, side: usize) -> Option<Region> {
        let r = self.fixed.get(pair).filter(|_| split_layer(pair).is_some_and(|(_, k)| k == "gs"))?;
        Some(Region { offset: r.offset + side as u64 * (r.bytes / 2), bytes: r.bytes / 2 })
    }

    /// What a wide prompt tile leaves of the recurrence in slot 1, as copies onto slot 0, where the
    /// next chunk (an even one) reads it.
    // TODO(rusty-bends-overhaul): one copy for each recurrent layer, from slot 1 to slot 0 of it.
    pub(in super::super) fn chunk_commits(&self) -> Result<Vec<Commit>> {
        let out: Vec<_> = self
            .fixed
            .keys()
            .filter_map(|name| Some([self.chunk_slot(name, 1)?, self.chunk_slot(name, 0)?]))
            .map(|[from, to]| Commit { from: from.offset, to: to.offset, rows: 1, bytes: to.bytes, pitch: to.bytes })
            .collect();
        if out.is_empty() { Err("no chunk state".into()) } else { Ok(out) }
    }

    /// This layout of a batched step on top of `one`, that of a one-lane load: what both have under
    /// one name and size (the weights above all) lies where `one` has it, and the rest behind it. Only the
    /// first `lanes` slots of the step have a lane, and the others no place.
    // TODO(rusty-bends-overhaul): every weight of the step is one of the one-lane load's, and the
    // regions of the lanes lie behind all of that load's.
    fn beside(&self, one: &Layout, lanes: u64) -> Result<Layout> {
        let mut all = Layout { fixed: BTreeMap::new(), pairs: BTreeMap::new(), ..one.clone() };
        let ends = [self.weights, self.weights + self.kv, self.weights + self.kv + self.recurrent];
        let mut fixed: Vec<_> = self.fixed.iter().filter(|(name, _)| !of_slot_behind(name, lanes)).collect();
        fixed.sort_by_key(|(_, r)| r.offset);
        for (name, r) in fixed {
            let shared = one.fixed.get(name).filter(|o| o.bytes == r.bytes);
            let at = match shared {
                Some(&o) => o,
                None if r.offset < ends[0] => return Err(format!("the lanes' weight {name} is none of the prompt programs'")),
                None => all.reserve(r.bytes)?,
            };
            all.fixed.insert(name.clone(), at);
        }
        for (name, sides) in self.pairs.iter().filter(|(name, _)| !of_slot_behind(name, lanes)) {
            let shared = one.pairs.get(name).filter(|o| o[0].bytes == sides[0].bytes);
            let at = match shared {
                Some(&o) => o,
                None => [all.reserve(sides[0].bytes)?, all.reserve(sides[1].bytes)?],
            };
            all.pairs.insert(name.clone(), at);
        }
        let own = |bytes: &mut u64, from: u64, to: u64| {
            for (name, r) in self.fixed.iter().filter(|(_, r)| r.offset >= from && r.offset < to) {
                if all.fixed.get(name).is_some_and(|at| at.offset >= one.bytes) {
                    *bytes += r.bytes.next_multiple_of(CACHE_LINE);
                }
            }
        };
        let (mut kv, mut recurrent, mut step_io) = (0, 0, 0);
        own(&mut kv, ends[0], ends[1]);
        own(&mut recurrent, ends[1], ends[2]);
        own(&mut step_io, ends[2], u64::MAX);
        recurrent += all.pairs.values().flatten().filter(|r| r.offset >= one.bytes).map(|r| r.bytes.next_multiple_of(CACHE_LINE)).sum::<u64>();
        if one.bytes + kv + recurrent + step_io != all.bytes {
            return Err("the lanes' regions do not add up".into());
        }
        (all.kv, all.recurrent, all.step_io) = (one.kv + kv, one.recurrent + recurrent, one.step_io + step_io);
        all.gather_offset = all.bytes;
        Ok(all)
    }

    /// The append-only caches of `one` and those of lane `lane` in this layout, `(offset, offset,
    /// bytes)`, one kind after the other.
    // TODO(rusty-bends-overhaul): every cache of the one-lane load has one of the lane's, of its size.
    pub(in super::super) fn lane_caches(&self, one: &Layout, lane: usize) -> Result<Vec<(u64, u64, u64)>> {
        let caches = one.weights..one.weights + one.kv;
        let mut out = Vec::new();
        for (name, r) in one.fixed.iter().filter(|(_, r)| caches.contains(&r.offset)) {
            let to = self.fixed.get(&format!("s{lane}_{name}")).filter(|to| to.bytes == r.bytes).ok_or_else(|| format!("lane {lane} has no {name}"))?;
            let kind = split_layer(name).map_or(name.as_str(), |(_, kind)| kind);
            out.push((kind, r.offset, to.offset, r.bytes));
        }
        out.sort_unstable();
        Ok(out.into_iter().map(|(_, a, b, n)| (a, b, n)).collect())
    }

    /// [`Self::row_caches`], one kind after the other: a copy of one row range of all of them is
    /// evenly spaced within a kind.
    pub(in super::super) fn caches_by_kind(&self) -> Vec<(u64, u64)> {
        let caches = self.weights..self.weights + self.kv;
        let mut out: Vec<_> = self
            .fixed
            .iter()
            .filter(|(_, r)| caches.contains(&r.offset))
            .map(|(name, r)| (split_layer(name).map_or(name.as_str(), |(_, kind)| kind), r.offset, r.bytes))
            .collect();
        out.sort_unstable();
        out.into_iter().map(|(_, at, n)| (at, n)).collect()
    }

    /// The recurrent state a step of either parity reads at slot 0 behind a settled tile, `([offsets],
    /// bytes)`, one kind after the other: of the convolution states, which are rings of rows, the first
    /// row, and of the chunk states the slot of the next row's chunk, which is odd or even (`chunk`: 1
    /// or 0) and the same for both parities. `pending`: with the rows of that chunk; on a multiple of 64
    /// there are none ([`chunk_kind`]).
    // TODO(rusty-bends-overhaul): a step reads no other state before it has written it.
    pub(in super::super) fn committed_state(&self, pending: bool, chunk: usize) -> Vec<([u64; 2], u64)> {
        let slot = |(name, r): (&String, &Region)| Some((chunk_kind(name, pending)?, [r.offset + chunk as u64 * (r.bytes / 2); 2], r.bytes / 2));
        let mut out: Vec<_> = self
            .pairs
            .iter()
            .filter_map(|(name, [even, odd])| match split_layer(name)?.1 {
                kind @ ("cs" | "ps") => Some((kind, [even.offset, odd.offset], even.bytes / RING)),
                _ => None,
            })
            .chain(self.fixed.iter().filter_map(slot))
            .collect();
        out.sort_unstable();
        out.into_iter().map(|(_, at, n)| (at, n)).collect()
    }

    /// The state of [`Self::committed_state`] in the one-lane load `one`, and both sides of lane
    /// `lane`'s in this layout: `(offset, [offsets], bytes)`, one kind after the other. The convolution
    /// states of the one-lane load are rings of rows, those of a lane one row. A lane has one slot of
    /// each chunk state, which a step of either parity reads.
    // TODO(rusty-bends-overhaul): every state a settled tile leaves in the one-lane load has a place
    // of the lane's.
    pub(in super::super) fn lane_state(&self, one: &Layout, lane: usize, pending: bool, chunk: usize) -> Result<Vec<(u64, [u64; 2], u64)>> {
        let mut out = Vec::new();
        for (name, r) in &one.fixed {
            let Some(kind) = chunk_kind(name, pending) else { continue };
            let own = self.fixed.get(&format!("s{lane}_{name}")).filter(|own| 2 * own.bytes == r.bytes);
            let own = own.ok_or_else(|| format!("lane {lane} has no state {name}"))?;
            out.push((kind, r.offset + chunk as u64 * own.bytes, [own.offset; 2], own.bytes));
        }
        for (name, [even, _]) in &one.pairs {
            if !split_layer(name).is_some_and(|(_, kind)| matches!(kind, "cs" | "ps")) {
                continue;
            }
            let [a, b] = self.pairs.get(&format!("s{lane}_{name}")).ok_or_else(|| format!("lane {lane} has no state {name}"))?;
            if a.bytes != even.bytes && a.bytes * RING != even.bytes {
                return Err(format!("lane {lane} has another state {name}"));
            }
            let kind = split_layer(name).map_or(name.as_str(), |(_, kind)| kind);
            out.push((kind, even.offset, [a.offset, b.offset], a.bytes));
        }
        out.sort_unstable();
        Ok(out.into_iter().map(|(_, a, b, n)| (a, b, n)).collect())
    }

    // TODO(rusty-bends-overhaul): Every region is nonempty, cache-line aligned and disjoint from all earlier ones.
    fn reserve(&mut self, bytes: u64) -> Result<Region> {
        if bytes == 0 {
            return Err("empty model buffer".into());
        }
        let offset = self.bytes;
        self.bytes = offset
            .checked_add(bytes)
            .and_then(|n| n.checked_next_multiple_of(CACHE_LINE))
            .ok_or("model storage overflow")?;
        Ok(Region { offset, bytes })
    }

    /// The weights, with room for the rows of pictures behind the three tables that have them.
    fn weights(&mut self, mut tensors: BTreeMap<String, u64>) -> Result<u64> {
        for (name, bytes) in [("embed_table", PLACED_ROWS * TOKEN_ROW), ("rope_c", PLACED_SLOTS * ROPE_ROW), ("rope_s", PLACED_SLOTS * ROPE_ROW)] {
            tensors.insert(format!("{name}{PLACED}"), bytes);
        }
        self.fixed(tensors)
    }

    /// The step I/O. A cursor has two words: the slot of the first row, and how far the rotary row of
    /// a slot lies from it.
    fn step_lines(&mut self, mut tensors: BTreeMap<String, u64>) -> Result<u64> {
        for (_, bytes) in tensors.iter_mut().filter(|(name, _)| is_cursor(name)) {
            *bytes = CURSOR_WORDS * 4;
        }
        self.fixed(tensors)
    }

    fn fixed(&mut self, tensors: BTreeMap<String, u64>) -> Result<u64> {
        let start = self.bytes;
        for (name, bytes) in tensors {
            let r = self.reserve(bytes)?;
            if self.fixed.insert(name.clone(), r).is_some() {
                return Err(format!("duplicate model buffer {name}"));
            }
        }
        Ok(self.bytes - start)
    }
}

/// One row-pitched copy of [`Layout::commits`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) struct Commit {
    pub from: u64,
    pub to: u64,
    pub rows: u64,
    pub bytes: u64,
    pub pitch: u64,
}

/// A BF16 product with a fixed weight. Routed expert products are not here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dense {
    pub node: String,
    pub operands: [String; 3],
    pub shape: Shape,
    /// A projection of the recurrent, embedding or attention path.
    pub sequence: bool,
}

#[derive(Debug)]
pub struct RowsPlan {
    pub rows: u64,
    pub max_ctx: u64,
    pub(in super::super) batched: bool,
    /// Opt-in committed wide prompt-only step (`T = 128` or `256`,
    /// `cs_out`/`ps_out` written directly into slot 0 of the opposite parity,
    /// keeping `RING = 64` and `Layout` unchanged).
    pub(in super::super) prompt_only: bool,
    /// A standalone single-lane replay step whose whole indexer product would
    /// exceed one completion window. Its products bind as row panels, and its
    /// scratch is reused only across drained layer sections.
    pub(in super::super) striped_indexer: bool,
    /// A wide tile whose buffers share memory from program to program ([`packed_lifetimes`]), not
    /// only from section to section.
    pub(in super::super) packed: bool,
    /// The expert pass of a grouped step (`multi::group`).
    pub(in super::super) experts: Pass,
    pub(in super::super) slot_spec: Option<SlotSpecConfig>,
    /// The slots of a step of several lanes that a lane has, from the first on (`None`: all of them). The
    /// others have no memory, and nothing of them runs ([`Self::idle`]).
    used: Option<u64>,
    pub(in super::super) graph: GraphBuilder,
    pub(in super::super) views: BTreeSet<usize>,
    activations: BTreeMap<String, Region>,
    sizes: BTreeMap<String, u64>,
    plain: BTreeMap<String, u64>,
    pub layout: Layout,
    /// Every activation except the cache gathers, each byte assigned once per step.
    pub scratch_bytes: u64,
    /// The part of that slab the sequence nodes read or write.
    pub sequence_bytes: u64,
    /// The same activations and the gathers when storage is reused by level.
    pub peak_bytes: u64,
    /// Gathered K and V rows of all attention layers, bound in HBM.
    pub gather_bytes: u64,
    pub shapes: BTreeMap<Shape, usize>,
    pub attention: BTreeMap<String, Attention>,
    pub dense: Vec<Dense>,
    /// Products left to the routed expert path.
    pub routed: usize,
    /// Route table bytes of the step, counted once (`multi::route_bytes`).
    pub(in super::super) routes: OnceLock<u64>,
    /// Blocks of the slab with a place in the on-chip memory ([`on_chip`]), by slab offset.
    chip: Vec<Chip>,
    /// Rows below this position take their keys and values in groups of eight positions
    /// ([`Self::group`]; 0: none do).
    until: u32,
    /// Where the groups of each attention lie in the scratch, in the order of [`Self::gathering`].
    groups: Vec<u64>,
    /// Which place each of them has among the values, and where these begin ([`Self::place_values`]).
    turns: Vec<usize>,
    values: u64,
    /// Its programs serve every position ([`Self::whole`]).
    whole: bool,
    /// The blocks of a prompt-only tile's slab, for who places them anew (`multi::block`).
    pub(in super::super) placed: Vec<Placed>,
}

/// A block of a slab: tensors that share its bytes, each with its offset in it and its size.
#[derive(Debug)]
pub(in super::super) struct Placed {
    pub(in super::super) offset: u64,
    pub(in super::super) bytes: u64,
    pub(in super::super) members: Vec<(String, u64, u64)>,
}

/// A block of the slab and its offset in the on-chip memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Chip {
    block: Region,
    to: u64,
}

/// The blocks of `activations` that go to `limit` bytes of on-chip memory, the smallest first: a
/// step passes the narrow rows between its layers many times, and what `large` names once. Nothing
/// moves unless all but those fit. On the card a step with only its small rows there
/// was slower than one without (8.92 against 8.78 ms at four rows, 12.12 against 11.77 at eight).
// TODO(rusty-bends-overhaul): tensors that share bytes of the slab share them on the chip at the
// same distance, the places are aligned, disjoint and inside `limit`, and no block with a byte of
// `stay` moves.
fn on_chip(activations: &BTreeMap<String, Region>, large: impl Fn(&str) -> bool, stay: &[Region], limit: u64) -> Vec<Chip> {
    let mut regions: Vec<(Region, bool)> = activations.iter().filter(|(_, r)| r.bytes > 0).map(|(n, &r)| (r, large(n))).collect();
    regions.sort_by_key(|(r, _)| r.offset);
    let mut blocks: Vec<(Region, bool)> = vec![];
    for (r, cache) in regions {
        match blocks.last_mut() {
            Some((b, all)) if r.offset < b.offset + b.bytes => {
                b.bytes = b.bytes.max(r.offset + r.bytes - b.offset);
                *all &= cache;
            }
            _ => blocks.push((r, cache)),
        }
    }
    blocks.retain(|(b, _)| stay.iter().all(|s| s.offset + s.bytes <= b.offset || b.offset + b.bytes <= s.offset));
    blocks.sort_by_key(|&(b, cache)| (cache, b.bytes, b.offset));
    let mut end = 0;
    let mut out = vec![];
    for (block, cache) in blocks {
        let size = block.bytes.next_multiple_of(CACHE_LINE);
        if size > limit - end || !block.offset.is_multiple_of(CACHE_LINE) {
            if cache {
                break;
            }
            return vec![];
        }
        out.push(Chip { block, to: end });
        end += size;
    }
    out.sort_by_key(|c| c.block.offset);
    out
}

fn step(spec: &ModelSpec, rows: u64, ctx: u64) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("direct_q4_replay_T{rows}"));
    gb.set_chunk_slots(2);
    graphs::append_q4_spec_trunk_verify_slots(
        &mut gb,
        spec,
        ctx,
        ctx / KV_CHUNK,
        &[rows],
        RING,
        true,
        true,
        true,
    );
    gb
}

/// The steps of every one-lane width at one context, and the model's buffers as all of them
/// together size them. Every width's plan starts from these, so the plans of a load share one.
struct Steps {
    max_ctx: u64,
    graphs: Vec<GraphBuilder>,
    /// Bytes of the plain step's persistent tensors.
    plain: BTreeMap<String, u64>,
    src: Q4Plan,
}

impl Steps {
    fn new(spec: &ModelSpec, max_ctx: u64) -> Result<Self> {
        // The plain graph also checks the measured Qwen4 geometry.
        // Its tensors are whole-row prefixes of the regions the steps size.
        let plain = DecodePlan::graph(spec)?;
        let mut src = Q4Plan {
            n_experts: 256,
            ..Default::default()
        };
        src.add_model_graph(&plain);
        derived_weights(&plain, &mut src.weights)?;
        let graphs = in_parallel(&WIDTHS, |&width| step(spec, width, max_ctx));
        for g in &graphs {
            src.add_step_graph(g);
        }
        // The embedding rows of a width live in its slab, like the plain row.
        src.scratch.remove("L1_ple_emb");
        let plain = plain.persistent_tensor_specs().into_iter().map(|(name, _, _, bytes)| (name, bytes)).collect();
        Ok(Self { max_ctx, graphs, plain, src })
    }

    fn graph(&self, rows: u64, max_ctx: u64) -> Result<&GraphBuilder> {
        let at = WIDTHS.iter().position(|&w| w == rows).filter(|_| self.max_ctx == max_ctx);
        at.map(|at| &self.graphs[at]).ok_or_else(|| "missing replay graph".into())
    }

    /// The model layout with the gather planes `moved` into it.
    fn layout(&self, moved: BTreeMap<String, u64>) -> Result<Layout> {
        let src = self.src.clone();
        let mut layout = Layout::default();
        layout.weights = layout.weights(src.weights)?;
        layout.kv = layout.fixed(src.kv)?;
        let start = layout.bytes;
        layout.fixed(src.states)?;
        // Side 0 of every pair, then side 1 in the same order, layers of one kind together: a
        // prompt step's commit goes back to side 0 in a few long copies ([`Layout::commits`]).
        let mut pairs: Vec<_> = src.pairs.into_iter().collect();
        pairs.sort_by_cached_key(|(name, _)| split_layer(name).map(|(l, kind)| (kind.to_owned(), l)));
        let even = pairs.iter().map(|(_, bytes)| layout.reserve(*bytes)).collect::<Result<Vec<_>>>()?;
        for ((name, bytes), even) in pairs.into_iter().zip(even) {
            let pair = [even, layout.reserve(bytes)?];
            layout.pairs.insert(name, pair);
        }
        layout.fixed(src.ckpts)?;
        layout.recurrent = layout.bytes - start;
        layout.step_io = layout.step_lines(src.scratch)?;
        // TODO(rusty-bends-overhaul): exactly the K/V gather planes follow
        // this boundary. The pinned gather writes even the unused slots.
        layout.gather_offset = layout.bytes;
        layout.step_io += layout.fixed(moved)?;
        Ok(layout)
    }
}

/// `make` of every item, each on a thread of its own, in the order of `items`.
pub(in crate::engine::qwen4::direct) fn in_parallel<T: Sync, R: Send>(items: &[T], make: impl Fn(&T) -> R + Sync) -> Vec<R> {
    std::thread::scope(|scope| {
        let threads: Vec<_> = items.iter().map(|item| scope.spawn(|| make(item))).collect();
        threads.into_iter().map(|t| t.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    })
}

/// A one-lane width of a load: its rows, and whether a wide tile takes the smaller workspace.
pub(in crate::engine::qwen4::direct) type Form = (u64, bool);

/// The one-lane widths of one load, planned from the same [`Steps`].
pub(in crate::engine::qwen4::direct) struct Widths<'s> {
    spec: &'s ModelSpec,
    max_ctx: u64,
    steps: Steps,
    /// Plans made ahead ([`Self::ahead`]).
    made: BTreeMap<Form, Result<RowsPlan>>,
}

impl<'s> Widths<'s> {
    pub(in crate::engine::qwen4::direct) fn new(spec: &'s ModelSpec, max_ctx: u64) -> Result<Self> {
        if !(KV_CHUNK..=MAX_CTX).contains(&max_ctx) || !max_ctx.is_multiple_of(KV_CHUNK) {
            return Err(format!("unsupported Qwen4 Direct context {max_ctx} (expected {KV_CHUNK}..={MAX_CTX}, a multiple of {KV_CHUNK})"));
        }
        Ok(Self { spec, max_ctx, steps: Steps::new(spec, max_ctx)?, made: BTreeMap::new() })
    }

    pub(in crate::engine::qwen4::direct) fn max_ctx(&self) -> u64 {
        self.max_ctx
    }

    /// Plans `forms` side by side, for [`Self::plan`] to hand out, with the bytes of their routes,
    /// which take a whole lowering to count. One nobody asks for costs only its time, and its error
    /// is lost with it (that of its routes comes again when they are asked for).
    pub(in crate::engine::qwen4::direct) fn ahead(&mut self, forms: &[Form]) {
        let made = in_parallel(forms, |&form| {
            let plan = self.make(form);
            let _ = plan.as_ref().map(super::super::multi::route_bytes);
            (form, plan)
        });
        self.made.extend(made);
    }

    // TODO(rusty-bends-overhaul): a width planned here equals the one planned by itself.
    pub(in crate::engine::qwen4::direct) fn plan(&mut self, form: Form) -> Result<RowsPlan> {
        self.made.remove(&form).unwrap_or_else(|| self.make(form))
    }

    fn make(&self, (rows, packed): Form) -> Result<RowsPlan> {
        if super::super::wide_prompt::is_wide_rows(rows) {
            RowsPlan::wide_prompt(Some(&self.steps), self.spec, rows, self.max_ctx, packed)
        } else if packed {
            Err(format!("no smaller workspace for {rows} rows"))
        } else {
            RowsPlan::replay_width(Some(&self.steps), self.spec, rows, self.max_ctx, true, RING)
        }
    }
}

fn slots_step(spec: &ModelSpec, lanes: u64, slot_rows: u64, ctx: u64, ring: u64) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("direct_q4_replay_B{lanes}_W{slot_rows}"));
    gb.set_chunk_slots(2);
    graphs::append_q4_spec_trunk_verify_slots_split_head(
        &mut gb,
        spec,
        ctx,
        ctx / KV_CHUNK,
        &vec![slot_rows; lanes as usize],
        ring,
        true,
        true,
        true,
    );
    gb
}

// TODO(rusty-bends-overhaul): every FP8 cast site owns one BF16 vector of its
// scale and every scaled FP8 product one BF16 table of its output channels;
// a name shared by two nodes keeps one size.
/// The derived Direct constants of an FP8 graph, and the stream weights in the order wide tiles
/// read them ([`super::streams_first`]), added to its model weights.
fn derived_weights(g: &GraphBuilder, weights: &mut BTreeMap<String, u64>) -> Result<()> {
    let turned: Vec<_> = weights.iter().filter(|(n, _)| n.ends_with("hc_W_inj")).map(|(n, &b)| (super::streams_first(n), b)).collect();
    weights.extend(turned);
    for n in g.node_io_views() {
        if let Some((name, bytes, _)) = crate::engine::direct_fp8::Derived::of_node(&n)? {
            if *weights.entry(name.clone()).or_insert(bytes) != bytes {
                return Err(format!("inconsistent FP8 constant {name}"));
            }
        }
    }
    Ok(())
}

/// Whether a node or a tensor of a step of several slots belongs to one behind the first `lanes`.
fn of_slot_behind(name: &str, lanes: u64) -> bool {
    crate::core::lanes::slot_bound(name).is_some_and(|(slot, _)| slot as u64 >= lanes)
}

fn gather(name: &str) -> bool {
    let rest = crate::core::lanes::slot_bound(name).map_or(name, |(_, r)| r);
    split_layer(rest).is_some_and(|(_, field)| matches!(field, "kg" | "vg"))
}

/// The index scores of one lane's step, a row of all blocks for every query head, and their sums.
fn scores(name: &str) -> bool {
    split_layer(name).is_some_and(|(_, field)| matches!(field, "isc" | "iss"))
}

/// Recurrent, embedding and attention work: its kernels, its fixed-weight
/// projections and the three FP32 attention products. Hyper-connections,
/// experts and the readout belong to other parts of the step.
fn sequence(node: &NodeIoView<'_>) -> bool {
    let kernel = [
        "gaudium_gdn_",
        "gaudium_ple_",
        "gaudium_qsa_",
        "gaudium_attn_",
    ];
    let product = [
        "qkvz_gemm",
        "ba_gemm",
        "attn_gemm",
        "ple_k_gemm",
        "ple_v_gemm",
        "qg_gemm",
        "k_gemm",
        "v_gemm",
        "iqk_gemm",
        "qsa_dot",
        "qk",
        "pv",
    ];
    let rest = crate::core::lanes::slot_bound(node.name).map_or(node.name, |(_, r)| r);
    kernel.iter().any(|p| node.guid.starts_with(p))
        || super::is_product(node.guid)
            && split_layer(rest).is_some_and(|(_, field)| product.contains(&field))
}

/// The graph's name of a part of the expert pass, after `L<layer>_mw_`.
pub(in super::super) fn expert_field(pass: Pass, fp8: bool, part: Part) -> String {
    let small = pass.rows <= 8;
    let of_list = |n: u64, s: &str| if small { s.to_owned() } else { format!("w{n}_{s}") };
    match part {
        Part::Places => "pos".into(),
        Part::Counts => "scnt".into(),
        Part::Input => if fp8 { "xg8" } else { "xg2" }.into(),
        Part::InputScales => "xs2".into(),
        Part::GateUp(n) => of_list(n, "GU"),
        Part::Activation(n) => of_list(n, if fp8 { "ACT8" } else { "ACT" }),
        Part::ActivationScales => if small { "AS3" } else { "as2" }.into(),
        Part::Output => "yb2".into(),
        Part::Words => "words".into(),
    }
}

// A grouped Direct pass publishes its lists of slots (`pass`) independently of the (larger)
// graph's per-expert capacity. Only the views consumed by `direct_experts` reach the device.
// TODO(rusty-bends-overhaul): the checked spans bound every gather,
// activation and conditional output. No unused graph alias survives.
fn grouped_workspace<'a>(blocks: &mut Vec<super::Block<'a>>, pass: Pass, layers: usize, spec: &ModelSpec) -> Result<()> {
    let expert = |name: &'a str| split_layer(name).and_then(|(l, f)| Some((l, f.strip_prefix("mw_")?)));
    let views = [false, true].map(|fp8| -> BTreeMap<String, u64> {
        pass.parts(fp8).into_iter().map(|(part, bytes)| (expert_field(pass, fp8, part), bytes)).collect()
    });
    let of = |l: usize| &views[usize::from(spec.fp8_experts_at(l))];
    let mut reduced = Vec::new();
    let mut active = 0;
    for mut b in blocks.drain(..) {
        if !b.members.iter().all(|&(name, _, _)| expert(name).is_some()) {
            reduced.push(b);
            continue;
        }
        for (name, _, bytes) in b.members.drain(..) {
            let (l, field) = expert(name).ok_or("missing expert layer")?;
            let Some(&want) = of(l).get(field) else { continue };
            if want > bytes {
                return Err(format!("insufficient Direct grouped capacity for {name}"));
            }
            reduced.push(super::Block {
                first: b.first,
                last: b.last,
                bytes: want,
                members: vec![(name, 0, want)],
                offset: 0,
            });
            active += 1;
        }
    }
    if active != (0..layers).map(|l| of(l).len()).sum::<usize>() {
        return Err(format!(
            "unexpected Direct grouped tensor count {active} at T{}",
            pass.rows
        ));
    }
    *blocks = reduced;
    Ok(())
}

/// Layers of a step that run their experts. A `prompt_only` tile leaves out the last layer's:
/// their output leads only to the vocabulary product, which it does not have.
const fn expert_layers(prompt_only: bool) -> usize {
    super::LAYERS - prompt_only as usize
}

/// Sections of a step that reuses scratch between its layers, drained one after the other: every
/// wide prompt step, and a replay step past the indexer's completion window. Each holds three
/// recurrent layers and one attention layer, whose scores and gathered rows are the largest
/// buffers of a step (about 592 MiB at 64 rows and 1,048,576 positions).
// TODO(rusty-bends-overhaul): every section covers whole layers, exactly one of them attention,
// and keeps logical nodes <= 4096.
pub(in crate::engine::qwen4::direct) const DRAINED_SECTIONS: usize = 10;

/// A product of a step that takes a kernel behind it: its output, the scratch tensor its raw sums go
/// to ([`RowsPlan::fp8_raw`]), the bytes of both, and whether it is a sequence product.
type RawProduct<'a> = (&'a str, String, [u64; 2], bool);

/// Whether the BF16 product of `rows` rows with a `[k, n]` weight runs as one FP32 product for each
/// half of its inputs, added and rounded once: what the paired reduction of 16 rows computes, for all
/// rows of a prompt tile at once.
// TODO(rusty-bends-overhaul): both ways add the products of each half in order, then the halves, and
// round to BF16 once.
pub(in super::super) fn by_halves(rows: u64, k: u64, n: u64) -> bool {
    rows > 64 && rows.is_multiple_of(128) && (k, n) == (4096, 2048)
}

/// Bytes of the raw sums of a product (`None`: it writes its output itself). A product by halves
/// ([`by_halves`]) has the two FP32 sums, then the halves of its input.
fn raw_bytes(shape: &Shape) -> Option<u64> {
    match shape.operands {
        "fp8_scaled" => Some(2 * shape.m * shape.n),
        "bf16" if by_halves(shape.m, shape.k, shape.n) => Some(2 * 4 * shape.m * shape.n + 2 * shape.m * shape.k),
        _ => None,
    }
}

fn raw_products<'a>(g: &GraphBuilder, nodes: &[NodeIoView<'a>]) -> Result<Vec<RawProduct<'a>>> {
    let mut raws = vec![];
    for (i, node) in nodes.iter().enumerate() {
        if !super::is_product(node.guid) {
            continue;
        }
        let shape = geometry(g, i, node)?;
        if let Some(raw) = raw_bytes(&shape) {
            let output = node.outputs[0].name;
            raws.push((output, RowsPlan::fp8_raw(output), [2 * shape.m * shape.n, raw], sequence(node)));
        }
    }
    Ok(raws)
}

/// The sums that a wide tile keeps in more bytes than the graph's tensor has: those of the
/// hyper-connections' down projections in FP32, for the activation that rounds them, and those of the
/// value products of both heads side by side, 512 columns for 16 query heads.
// TODO(rusty-bends-overhaul): the kernel behind such a product reads these sums and never the
// graph's tensor, which nothing writes.
fn wide_sums<'a>(nodes: &[NodeIoView<'a>]) -> Vec<RawProduct<'a>> {
    let wide = |n: &&NodeIoView<'_>| {
        super::is_product(n.guid) && n.inputs.get(1).is_some_and(|w| w.name.ends_with("hc_W_dn"))
            || split_layer(n.name).is_some_and(|(_, field)| field == "pv")
    };
    nodes.iter().filter(wide).map(|n| (n.outputs[0].name, RowsPlan::fp8_raw(n.outputs[0].name), [n.outputs[0].bytes, 2 * n.outputs[0].bytes], sequence(n))).collect()
}

/// Gives the raw sums of each such product a block of their own that lives as long as the
/// product's output, so drained sections reuse it. Returns the bytes of the sequence products.
// TODO(rusty-bends-overhaul): the raw sums and the output of a product are live together and
// therefore disjoint.
fn stage_raw<'a>(blocks: &mut Vec<super::Block<'a>>, raws: &'a [RawProduct<'_>]) -> Result<u64> {
    let mut sequence_bytes = 0;
    for (output, raw, [own, bytes], sequence) in raws {
        let (first, last) = blocks
            .iter()
            .find(|b| b.members.iter().any(|(name, _, len)| name == output && len == own))
            .map(|b| (b.first, b.last))
            .ok_or_else(|| format!("product output {output} outside scratch"))?;
        blocks.push(super::Block { first, last, bytes: *bytes, members: vec![(raw, 0, *bytes)], offset: 0 });
        if *sequence {
            sequence_bytes += bytes.next_multiple_of(CACHE_LINE);
        }
    }
    Ok(sequence_bytes)
}

// TODO(rusty-bends-overhaul): reuse a block only after the last synchronous
// section accessing any of its views. Every use outside a named layer, and
// everything supplied or consumed by the host, stays live for the full step.
fn prompt_lifetimes(
    nodes: &[NodeIoView<'_>],
    blocks: &mut [super::Block<'_>],
    sections: usize,
) -> Result<()> {
    if sections == 0 || sections > super::LAYERS {
        return Err("invalid prompt section count".into());
    }
    let width = super::LAYERS.div_ceil(sections);
    let whole = (0, sections - 1);
    let mut uses = BTreeMap::new();
    for node in nodes {
        let lifetime = match split_layer(node.name) {
            Some((l, _)) if l < super::LAYERS => (l / width, l / width),
            Some(_) => return Err("unexpected layer in wide prompt step".into()),
            None => whole,
        };
        for t in node.inputs.iter().chain(&node.outputs) {
            let (lo, hi) = uses.entry(t.name).or_insert(lifetime);
            *lo = (*lo).min(lifetime.0);
            *hi = (*hi).max(lifetime.1);
        }
    }
    for block in blocks {
        let (mut first, mut last) = (sections, 0);
        for &(name, _, _) in &block.members {
            let lifetime = match split_layer(name) {
                Some((l, _)) if l < super::LAYERS && name != "L1_ple_emb" => {
                    let (lo, hi) = *uses.get(name).ok_or("missing prompt tensor access")?;
                    // Expert lowering replaces the original graph operations.
                    // Include the owning layer even for a logical graph view.
                    (lo.min(l / width), hi.max(l / width))
                }
                _ => whole,
            };
            first = first.min(lifetime.0);
            last = last.max(lifetime.1);
        }
        if first > last || last >= sections {
            return Err("invalid prompt section lifetime".into());
        }
        block.first = first;
        block.last = last;
    }
    Ok(())
}

/// Programs of one drained section of a packed tile: what comes before its attention core, the core up
/// to the choice of blocks, the rest of the core, and what comes behind it.
const PACKED_PROGRAMS: usize = 4;

/// [`prompt_lifetimes`] by program: the card runs the programs of a tile one after the other, so what
/// one leaves unread is free for the next. The index scores are the largest buffer of a deep tile, the
/// gathered rows the next, and no program needs both.
// TODO(rusty-bends-overhaul): two buffers that one program uses share no byte, a buffer keeps its
// bytes from its first program to its last, and the lowered programs are those counted here.
fn packed_lifetimes(nodes: &[NodeIoView<'_>], blocks: &mut [super::Block<'_>]) -> Result<()> {
    let width = super::LAYERS.div_ceil(DRAINED_SECTIONS);
    let whole = (0, DRAINED_SECTIONS * PACKED_PROGRAMS - 1);
    let mut uses = BTreeMap::new();
    let mut now = 0;
    for node in nodes {
        let used = match split_layer(node.name) {
            Some((l, op)) if l < super::LAYERS => {
                let step = match op {
                    "qsa_dot" => 1,
                    "qsa_gather" => 2,
                    "attn_post" => 3,
                    _ => 0,
                };
                let at = (l / width * PACKED_PROGRAMS + step).max(now);
                if at / PACKED_PROGRAMS != l / width || step > 0 && at != l / width * PACKED_PROGRAMS + step {
                    return Err(format!("{} of a packed prompt step is out of order", node.name));
                }
                now = at;
                (at, at)
            }
            Some(_) => return Err("unexpected layer in wide prompt step".into()),
            None => whole,
        };
        for t in node.inputs.iter().chain(&node.outputs) {
            let (first, last) = uses.entry(t.name).or_insert(used);
            *first = (*first).min(used.0);
            *last = (*last).max(used.1);
            // (a core that reads the cache in place reads the masks where the gather reads its list)
            if t.name.ends_with("_qsel") && used != whole {
                *last = (*last).max(used.0 / PACKED_PROGRAMS * PACKED_PROGRAMS + 2);
            }
        }
    }
    for block in blocks {
        let of = |&(name, _, _): &(&str, u64, u64)| match split_layer(name) {
            Some(_) if name != "L1_ple_emb" => uses.get(name).copied().ok_or("missing prompt tensor access"),
            _ => Ok(whole),
        };
        let all = block.members.iter().map(of).collect::<std::result::Result<Vec<_>, _>>()?;
        block.first = all.iter().map(|u| u.0).min().ok_or("an empty prompt block")?;
        block.last = all.iter().map(|u| u.1).max().ok_or("an empty prompt block")?;
    }
    Ok(())
}

fn classify_slot_step(name: &str) -> (BufKind, String) {
    if let Some((j, rest)) = crate::core::lanes::slot_bound(name) {
        let pfx = format!("s{j}_");
        // Batched decode slots run with write_ckpt = false (cs_out/ps_out are the live next state).
        match classify(rest) {
            BufKind::Pair { pair, side } => (
                BufKind::Pair {
                    pair: format!("{pfx}{pair}"),
                    side,
                },
                format!("{pfx}{rest}"),
            ),
            kind => (kind, format!("{pfx}{rest}")),
        }
    } else {
        classify_step(name)
    }
}

// TODO(rusty-bends-overhaul): in a multi-slot replay step, per-slot checkpoints
// (`cs_ckpt`, `ps_ck`) are side 1 of each slot's ping-pong pair, unused one-row
// outputs (`cs_out`, `ps_out`) map to fixed throwaway checkpoints, `rp_first` is
// fixed in `ckpts`, and slot prefixes partition all mutable regions disjointly.
fn classify_slot_replay(name: &str) -> (BufKind, String) {
    if let Some((j, rest)) = crate::core::lanes::slot_bound(name) {
        let pfx = format!("s{j}_");
        if rest == "rp_first" {
            return (BufKind::Ckpt, format!("{pfx}rp_first"));
        }
        match classify_step(rest) {
            (BufKind::Pair { pair, side }, _) => (
                BufKind::Pair {
                    pair: format!("{pfx}{pair}"),
                    side,
                },
                format!("{pfx}{rest}"),
            ),
            (kind, planned) => (kind, format!("{pfx}{planned}")),
        }
    } else {
        classify_step(name)
    }
}

impl RowsPlan {
    /// Layer sections drained one at a time because their scratch is reused
    /// across sections, or `None` when every buffer lives for the whole step.
    // TODO(rusty-bends-overhaul): a plan placed with prompt_lifetimes(n) is
    // lowered into exactly n synchronous sections of whole layers.
    pub(in crate::engine::qwen4::direct) fn drained_sections(&self) -> Option<usize> {
        (self.prompt_only || self.striped_indexer).then_some(DRAINED_SECTIONS)
    }

    /// How many planes the index scores of the first `positions` positions fill, or `None` where they
    /// are rows of all blocks: outside the steps of one lane, with a part of a plane, with fewer than
    /// two planes, which would be the same bytes, and where the products would crowd a section's
    /// operations ([`INDEX_PRODUCTS`]). In planes every tile is a product of its own, and the SDK
    /// puts many of those in one dispatch in any kind of program; a product of several tiles takes a
    /// dispatch a tile in a program with pairs.
    // TODO(rusty-bends-overhaul): the products and the score sums of a step ask the same question, so
    // both see one layout.
    pub(in crate::engine::qwen4::direct) fn score_planes(&self, positions: u64) -> Option<u32> {
        let one_lane = !self.batched && self.slot_spec.is_none();
        let (blocks, plane) = (positions.min(self.max_ctx) / 4, u64::from(super::attention::INDEX_COLUMNS));
        let fits = blocks / plane * (4 * self.rows).div_ceil(super::attention::INDEX_ROWS.into()) <= INDEX_PRODUCTS[usize::from(!self.prompt_only)];
        (one_lane && fits && blocks > plane && blocks.is_multiple_of(plane)).then(|| (blocks / plane) as u32)
    }

    /// Layers whose experts this step runs, the first ones of the model.
    pub(in crate::engine::qwen4::direct) fn expert_layers(&self) -> usize {
        expert_layers(self.prompt_only)
    }

    /// Plan the target rows of one step. The widths share every model region.
    // TODO(rusty-bends-overhaul): Each width binds the same state pairs, caches
    // and controls, and its ring outputs are prefixes of RING rows.
    pub fn build(spec: &ModelSpec, rows: u64) -> Result<Self> {
        Self::replay_layout(spec, rows, KV_CHUNK, false, RING)
    }

    // TODO(rusty-bends-overhaul): Size every ring, KV and rotary table for
    // all widths and make the largest FP32 indexer result one checked span.
    pub(in crate::engine::qwen4::direct) fn build_replay_ctx(
        spec: &ModelSpec,
        rows: u64,
        max_ctx: u64,
    ) -> Result<Self> {
        Self::replay_layout(spec, rows, max_ctx, true, RING)
    }

    /// Plan an opt-in committed wide prompt-only Direct-SCAL step (`rows` in `{128, 256}`).
    /// Shares the exact persistent `Layout` of `build_replay_ctx(spec, 1, max_ctx)`
    /// (`RING = 64` unchanged), keeps gathered K/V planes in section-reused `scratch`,
    /// commits final GDN/PLE state directly to slot 0 of the opposite parity, and
    /// does not widen `WIDTHS`, `RING`, decode, speculative, or multi-lane plans.
    // TODO(rusty-bends-overhaul): wide prompt shares the exact persistent model
    // layout of T=1 decode, binds committed states to slot 0 of each state pair,
    // and allocates disjoint scratch for all coexisting prompt views.
    pub(in crate::engine::qwen4::direct) fn build_wide_prompt_ctx(
        spec: &ModelSpec,
        rows: u64,
        max_ctx: u64,
    ) -> Result<Self> {
        Self::wide_prompt(None, spec, rows, max_ctx, false)
    }

    /// [`Self::build_wide_prompt_ctx`] in as little workspace as its programs need: the same
    /// operations on the same values, each attention core in one more program.
    pub(in crate::engine::qwen4::direct) fn build_wide_prompt_packed(spec: &ModelSpec, rows: u64, max_ctx: u64) -> Result<Self> {
        Self::wide_prompt(None, spec, rows, max_ctx, true)
    }

    fn wide_prompt(steps: Option<&Steps>, spec: &ModelSpec, rows: u64, max_ctx: u64, packed: bool) -> Result<Self> {
        if !super::super::wide_prompt::is_wide_rows(rows) {
            return Err(format!(
                "unsupported wide prompt width {rows} (supported: {:?})", super::super::wide_prompt::WIDE_ROWS
            ));
        }
        if !(KV_CHUNK..=1_048_576).contains(&max_ctx) || !max_ctx.is_multiple_of(KV_CHUNK) {
            return Err(format!("unsupported Direct wide prompt context {max_ctx}"));
        }
        if !super::super::wide_prompt::reads_wide(spec) {
            return Err(
                "wide Direct prompt panel requires routed Qwen4-35B-A3B experts".into(),
            );
        }
        // Inherit the exact T=1..64 persistent Layout (RING=64 unchanged).
        let own;
        let steps = match steps {
            Some(steps) if steps.max_ctx == max_ctx => steps,
            Some(_) => return Err("the steps of another context".into()),
            None => {
                own = Steps::new(spec, max_ctx)?;
                &own
            }
        };
        let g = graphs::build_q4_direct_prompt_step_graph(spec, max_ctx, max_ctx / KV_CHUNK, rows)?;
        let nodes = g.checked_node_io_views()?;

        let mut links = Links::new();
        let mut views = BTreeSet::new();
        for (i, node) in nodes.iter().enumerate() {
            if connect(&g, i, node, &mut links)? {
                views.insert(i);
            }
        }
        let order = schedule(&g, &nodes, &views)?;
        // TODO(rusty-bends-overhaul): each wide tile's gathered plane and indexer score
        // fits the checked HBM scratch bound throughout its live sections.
        let mut blocks = lifetimes(
            &nodes,
            &order,
            &links,
            (256 * 2176 * 2 * 2 * rows)
                .max(4 * rows * max_ctx)
                .max(SRAM_BYTES),
        )?;
        let peak_bytes = place(&mut blocks, u64::MAX / 2)?;
        let touched: BTreeSet<&str> = nodes
            .iter()
            .filter(|n| sequence(n))
            .flat_map(|n| n.inputs.iter().chain(&n.outputs).map(|t| t.name))
            .collect();
        let mut gather_bytes = 0u64;
        let mut sequence_bytes = 0u64;
        let mut kept = Vec::with_capacity(blocks.len());
        for b in blocks {
            if b.members.iter().any(|(name, _, _)| gather(name)) {
                let [(name, 0, bytes)] = b.members.as_slice() else {
                    return Err("aliased wide prompt cache gather".into());
                };
                if *bytes != b.bytes || !bytes.is_multiple_of(rows) {
                    return Err(format!("unexpected wide prompt cache gather {name}"));
                }
                gather_bytes += *bytes;
            }
            if b.members.iter().any(|(name, _, _)| touched.contains(name)) {
                sequence_bytes += b.bytes.next_multiple_of(CACHE_LINE);
            }
            kept.push(b);
        }
        grouped_workspace(&mut kept, direct_experts::pass(spec, rows), expert_layers(true), spec)?;
        let end = if packed {
            packed_lifetimes(&nodes, &mut kept)?;
            DRAINED_SECTIONS * PACKED_PROGRAMS
        } else {
            prompt_lifetimes(&nodes, &mut kept, DRAINED_SECTIONS)?;
            DRAINED_SECTIONS
        };
        let mut raws = raw_products(&g, &nodes)?;
        raws.extend(wide_sums(&nodes));
        sequence_bytes += stage_raw(&mut kept, &raws)?;
        // The drafter reads its residual taps after the whole step.
        for b in &mut kept {
            if b.members.iter().any(|(name, _, _)| graphs::Q4_DRAFT_TAPS.contains(name)) {
                b.last = end - 1;
            }
        }
        let scratch_bytes = if packed { super::place_tight(&mut kept)? } else { place(&mut kept, u64::MAX / 2)? };
        let own = |&(name, at, bytes): &(&str, u64, u64)| (name.to_owned(), at, bytes);
        let placed = kept.iter().map(|b| Placed { offset: b.offset, bytes: b.bytes, members: b.members.iter().map(own).collect() }).collect();
        let mut activations = BTreeMap::new();
        for b in &kept {
            for &(name, off, bytes) in &b.members {
                let r = Region {
                    offset: b.offset + off,
                    bytes,
                };
                if activations.insert(name.to_owned(), r).is_some() {
                    return Err(format!("ambiguous wide prompt tensor {name}"));
                }
            }
        }

        let mut plan = Self {
            rows,
            max_ctx,
            batched: false,
            prompt_only: true,
            striped_indexer: false,
            packed,
            experts: direct_experts::pass(spec, rows),
            slot_spec: None,
            views,
            activations,
            sizes: BTreeMap::new(),
            plain: steps.plain.clone(),
            // (its gathers lie in the workspace, like those of the one-lane widths)
            layout: steps.layout(BTreeMap::new())?,
            scratch_bytes,
            sequence_bytes,
            peak_bytes,
            gather_bytes,
            shapes: BTreeMap::new(),
            attention: BTreeMap::new(),
            dense: vec![],
            routed: 0,
            routes: OnceLock::new(),
            chip: vec![],
            until: 0,
            whole: false,
            groups: vec![],
            turns: vec![],
            values: 0,
            used: None,
            placed,
            graph: g.clone(),
        };
        for (name, _, _, bytes) in g.persistent_tensor_specs() {
            plan.sizes.insert(name.clone(), bytes);
            if plan.activations.contains_key(&name)
                || name == "ids"
                || crate::engine::mme_moe::is_mme_wave_ctrl_tensor(&name)
                || crate::engine::mme_moe::mme_wave_sentinel_base(&name).is_some()
            {
                continue;
            }
            let r = match classify(&name) {
                BufKind::Pair { pair, side } => plan
                    .layout
                    .pairs
                    .get(&pair)
                    .map(|slots| slots[side])
                    .or_else(|| plan.layout.chunk_slot(&pair, side))
                    .ok_or_else(|| format!("wide prompt missing state pair {pair}"))?,
                _ => *plan
                    .layout
                    .fixed
                    .get(&name)
                    .ok_or_else(|| format!("wide prompt missing model tensor {name}"))?,
            };
            if bytes == 0 || bytes > r.bytes || !r.bytes.is_multiple_of(bytes) {
                return Err(format!(
                    "wide prompt tensor {name} ({bytes} B) does not divide layout region ({} B)",
                    r.bytes
                ));
            }
        }
        for (i, node) in nodes.iter().enumerate() {
            if !super::is_product(node.guid) {
                continue;
            }
            let shape = geometry(&g, i, node)?;
            *plan.shapes.entry(shape.clone()).or_default() += 1;
            if let Some(op) = Attention::from_graph_wide_prompt(node, &shape, rows)? {
                plan.attention.insert(node.name.to_owned(), op);
                continue;
            }
            let [a, b, c] = [&node.inputs[0], &node.inputs[1], &node.outputs[0]];
            if ((shape.m, shape.batch, shape.transpose_b, shape.output) == (rows, 1, true, "bf16") || super::is_router(b.name, &shape, rows))
                && b.persistent
                && (is_q4_weight_or_table(b.name) || b.name.ends_with("_ahc_W_dn_inj"))
                && (!a.persistent || a.name == "L1_ple_emb")
                && !c.persistent
            {
                plan.dense.push(Dense {
                    node: node.name.to_owned(),
                    operands: [a, b, c].map(|t| t.name.to_owned()),
                    shape,
                    sequence: sequence(node),
                });
            } else {
                plan.routed += 1;
            }
        }
        Ok(plan)
    }

    /// Plan the target rows of one step for `max_ctx` positions: a multiple
    /// of 4096 from 4096 through [`MAX_CTX`]. Every width shares the model
    /// regions of that context. The owner keeps `cursor + rows <= max_ctx`.
    pub fn build_ctx(spec: &ModelSpec, rows: u64, max_ctx: u64) -> Result<Self> {
        Self::replay_layout(spec, rows, max_ctx, false, RING)
    }

    /// [`Self::build_ctx`] for an owner that runs no step wider than
    /// `widest`. The K and V gather planes reserve `widest` rows, not
    /// [`RING`]. Plans of different `widest` do not share a layout.
    pub fn build_ctx_capped(
        spec: &ModelSpec,
        rows: u64,
        max_ctx: u64,
        widest: u64,
    ) -> Result<Self> {
        Self::replay_layout(spec, rows, max_ctx, false, widest)
    }

    fn replay_layout(spec: &ModelSpec, rows: u64, max_ctx: u64, direct_prompt: bool, widest: u64) -> Result<Self> {
        Self::replay_width(None, spec, rows, max_ctx, direct_prompt, widest)
    }

    /// [`Self::replay_layout`] on the `steps` of its context, or on its own.
    fn replay_width(steps: Option<&Steps>, spec: &ModelSpec, rows: u64, max_ctx: u64, direct_prompt: bool, widest: u64) -> Result<Self> {
        if !WIDTHS.contains(&rows) {
            return Err(format!("unsupported replay width {rows}"));
        }
        if !WIDTHS.contains(&widest) || rows > widest {
            return Err(format!(
                "replay width {rows} exceeds the widest planned step {widest}"
            ));
        }
        if !(KV_CHUNK..=MAX_CTX).contains(&max_ctx) || !max_ctx.is_multiple_of(KV_CHUNK) {
            return Err(format!(
                "unsupported Qwen4 Direct replay context {max_ctx} \
                 (expected {KV_CHUNK}..={MAX_CTX}, a multiple of {KV_CHUNK})"
            ));
        }
        let own;
        let steps = match steps {
            Some(steps) => steps,
            None => {
                own = Steps::new(spec, max_ctx)?;
                &own
            }
        };
        let g = steps.graph(rows, max_ctx)?;
        let nodes = g.checked_node_io_views()?;

        let mut links = Links::new();
        let mut views = BTreeSet::new();
        for (i, node) in nodes.iter().enumerate() {
            if connect(g, i, node, &mut links)? {
                views.insert(i);
            }
        }
        let order = schedule(g, &nodes, &views)?;
        // TODO(rusty-bends-overhaul): each gathered plane and each indexer
        // score plane (four FP32 heads per row and block) must fit the
        // checked HBM scratch bound.
        let mut blocks = lifetimes(
            &nodes,
            &order,
            &links,
            (256 * 2176 * 2 * 2 * rows)
                .max(4 * rows * max_ctx)
                .max(SRAM_BYTES),
        )?;
        let peak_bytes = place(&mut blocks, u64::MAX / 2)?;
        // Replay buffers live for the entire step. A synchronous Direct
        // batch can use the current width's scratch for gathered keys and values.
        let touched: BTreeSet<&str> = nodes
            .iter()
            .filter(|n| sequence(n))
            .flat_map(|n| n.inputs.iter().chain(&n.outputs).map(|t| t.name))
            .collect();
        let mut moved = BTreeMap::new();
        let mut sizes = BTreeMap::new();
        let mut gather_bytes = 0u64;
        let mut sequence_bytes = 0u64;
        let mut kept = Vec::with_capacity(blocks.len());
        for mut b in blocks {
            b.first = 0;
            b.last = order.levels.len();
            if b.members.iter().any(|(name, _, _)| gather(name)) {
                let [(name, 0, bytes)] = b.members.as_slice() else {
                    return Err("aliased cache gather".into());
                };
                if *bytes != b.bytes || !bytes.is_multiple_of(rows) {
                    return Err(format!("unexpected cache gather {name}"));
                }
                gather_bytes = gather_bytes.checked_add(*bytes).ok_or("cache gather overflow")?;
                if direct_prompt {
                    // TODO(rusty-bends-overhaul): each single-lane gather is overwritten
                    // in full before use. Only the current width may use this scratch.
                    kept.push(b);
                } else {
                    // Live replay uses one fixed model across all supported widths.
                    let capacity = (*bytes / rows).checked_mul(widest).ok_or("gather capacity overflow")?;
                    if moved.insert(name.to_string(), capacity).is_some() {
                        return Err(format!("duplicate cache gather {name}"));
                    }
                    sizes.insert(name.to_string(), *bytes);
                }
            } else {
                if b.members.iter().any(|(name, _, _)| touched.contains(name)) {
                    sequence_bytes += b.bytes.next_multiple_of(CACHE_LINE);
                }
                kept.push(b);
            }
        }
        if direct_prompt && rows >= 32 {
            grouped_workspace(&mut kept, direct_experts::pass(spec, rows), expert_layers(false), spec)?;
        }
        let striped_indexer = direct_prompt && !super::indexer_fits(rows, max_ctx);
        if striped_indexer {
            prompt_lifetimes(&nodes, &mut kept, DRAINED_SECTIONS)?;
        }
        let scratch_bytes = place(&mut kept, u64::MAX / 2)?;
        let mut activations = BTreeMap::new();
        for b in &kept {
            for &(name, off, bytes) in &b.members {
                let r = Region {
                    offset: b.offset + off,
                    bytes,
                };
                if activations.insert(name.to_owned(), r).is_some() {
                    return Err(format!("ambiguous tensor {name}"));
                }
            }
        }
        let layout = steps.layout(moved)?;

        let mut plan = Self {
            rows,
            max_ctx,
            batched: false,
            prompt_only: false,
            striped_indexer,
            packed: false,
            experts: direct_experts::pass(spec, rows),
            slot_spec: None,
            views,
            activations,
            sizes,
            plain: steps.plain.clone(),
            layout,
            scratch_bytes,
            sequence_bytes,
            peak_bytes,
            gather_bytes,
            shapes: BTreeMap::new(),
            attention: BTreeMap::new(),
            dense: vec![],
            routed: 0,
            routes: OnceLock::new(),
            chip: vec![],
            until: 0,
            whole: false,
            groups: vec![],
            turns: vec![],
            values: 0,
            used: None,
            placed: vec![],
            graph: g.clone(),
        };
        for (name, _, _, bytes) in g.persistent_tensor_specs() {
            plan.sizes.insert(name, bytes);
        }
        for (i, node) in nodes.iter().enumerate() {
            if !super::is_product(node.guid) {
                continue;
            }
            let shape = geometry(g, i, node)?;
            *plan.shapes.entry(shape.clone()).or_default() += 1;
            if let Some(op) = Attention::from_graph_rows(node, &shape, rows)? {
                plan.attention.insert(node.name.to_owned(), op);
                continue;
            }
            let [a, b, c] = [&node.inputs[0], &node.inputs[1], &node.outputs[0]];
            if ((shape.m, shape.batch, shape.transpose_b, shape.output) == (rows, 1, true, "bf16") || super::is_router(b.name, &shape, rows))
                && b.persistent
                && (is_q4_weight_or_table(b.name) || b.name.ends_with("_ahc_W_dn_inj"))
                && (!a.persistent || a.name == "L1_ple_emb")
                && !c.persistent
            {
                plan.dense.push(Dense {
                    node: node.name.to_owned(),
                    operands: [a, b, c].map(|t| t.name.to_owned()),
                    shape,
                    sequence: sequence(node),
                });
            } else {
                plan.routed += 1;
            }
        }
        plan.stage_fp8()?;
        // (a striped step reuses its scratch; wider steps have not gained on the card)
        if rows <= 2 && !striped_indexer {
            // (the matrix engines take the operands of a long FP8 product from HBM alone, and the
            // expert words are published there)
            let fp8 = plan.dense.iter().filter(|d| d.shape.operands != "bf16");
            let stay: Vec<Region> = fp8
                .flat_map(|d| [d.operands[0].clone(), if d.shape.operands == "fp8_scaled" { Self::fp8_raw(&d.operands[2]) } else { d.operands[2].clone() }])
                .chain((0..super::LAYERS).filter(|&l| plan.layout.fp8_experts(l)).map(Self::fp8_words))
                .filter_map(|name| plan.activations.get(&name).copied())
                .collect();
            // (at the longest contexts the index scores of one row fill the chip alone)
            let large = |name: &str| gather(name) || rows == 1 && scores(name);
            plan.chip = on_chip(&plan.activations, large, &stay, SRAM_BYTES);
        }
        Ok(plan)
    }

    /// Plan a multi-lane K=0 batched decode step at 4096 context.
    pub fn build_batched(spec: &ModelSpec, rows: u64) -> Result<Self> {
        Self::build_batched_ctx(spec, rows, KV_CHUNK)
    }

    /// Plan a multi-lane K=0 batched decode step (`rows` in `{2, 4, 8, 16, 32, 64}`,
    /// `max_ctx` in `4096..=1_048_576` multiple of 4096, multi-chunk QSA `nch = max_ctx / 4096`).
    // TODO(rusty-bends-overhaul): only the audited multi-lane widths and 4K-aligned context lengths
    // are admitted; grouped widths shrink routed staging to the exact 8-row/slot lists used on device.
    pub fn build_batched_ctx(spec: &ModelSpec, rows: u64, max_ctx: u64) -> Result<Self> {
        if !matches!(rows, 2 | 4 | 8 | 16 | 32 | 64) {
            return Err(format!(
                "unsupported batched Qwen4 width {rows} (expected 2, 4, 8, 16, 32 or 64)"
            ));
        }
        if !(KV_CHUNK..=1_048_576).contains(&max_ctx) || !max_ctx.is_multiple_of(KV_CHUNK) {
            return Err(format!(
                "unsupported Qwen4 Direct max_ctx {max_ctx} (expected 4096..=1048576, mult 4096)"
            ));
        }
        let nch = max_ctx / KV_CHUNK;
        let plain = DecodePlan::graph(spec)?;
        let mut src = Q4Plan {
            n_experts: 256,
            ..Default::default()
        };
        src.add_model_graph(&plain);
        derived_weights(&plain, &mut src.weights)?;
        let g = graphs::build_q4_direct_batched_decode_step_graph(spec, max_ctx, nch, rows);
        // Classify every persistent tensor of the batched graph, preserving `s{j}_` lane prefixes.
        for (name, _, _, bytes) in g.persistent_tensor_specs() {
            if crate::engine::mme_moe::is_mme_wave_ctrl_tensor(&name) {
                continue;
            }
            if let Some(base) = crate::engine::mme_moe::mme_wave_sentinel_base(&name) {
                src.add(base, bytes * src.n_experts.max(1));
                continue;
            }
            match classify_slot_step(&name) {
                (BufKind::Pair { pair, .. }, _) => {
                    let e = src.pairs.entry(pair).or_insert(0);
                    *e = (*e).max(bytes);
                }
                (BufKind::Ckpt, planned) => {
                    let e = src.ckpts.entry(planned).or_insert(0);
                    *e = (*e).max(bytes);
                }
                (BufKind::Kv, planned) => {
                    let e = src.kv.entry(planned).or_insert(0);
                    *e = (*e).max(bytes);
                }
                (BufKind::State, planned) => {
                    let e = src.states.entry(planned).or_insert(0);
                    *e = (*e).max(bytes);
                }
                _ => {
                    src.add(&name, bytes);
                }
            }
        }
        let rope_bytes = 128u64 * max_ctx * 4;
        for rn in ["rope_c", "rope_s"] {
            if let Some(v) = src.weights.get_mut(rn) {
                *v = (*v).max(rope_bytes);
            }
        }
        let nodes = g.checked_node_io_views()?;
        let mut links = Links::new();
        let mut views = BTreeSet::new();
        for (i, node) in nodes.iter().enumerate() {
            if connect(&g, i, node, &mut links)? {
                views.insert(i);
            }
        }
        let order = schedule(&g, &nodes, &views)?;
        let mut blocks = lifetimes(
            &nodes,
            &order,
            &links,
            (256 * 2176 * 2 * 2 * rows)
                .max(max_ctx * 16)
                .max(SRAM_BYTES),
        )?;
        let peak_bytes = place(&mut blocks, u64::MAX / 2)?;
        let touched: BTreeSet<&str> = nodes
            .iter()
            .filter(|n| sequence(n))
            .flat_map(|n| n.inputs.iter().chain(&n.outputs).map(|t| t.name))
            .collect();
        let mut moved = BTreeMap::new();
        let mut sizes = BTreeMap::new();
        let mut gather_bytes = 0u64;
        let mut sequence_bytes = 0u64;
        let mut kept = Vec::with_capacity(blocks.len());
        for mut b in blocks {
            b.first = 0;
            b.last = order.levels.len();
            if b.members.iter().any(|(name, _, _)| {
                let rest = crate::core::lanes::slot_bound(name).map_or(*name, |(_, r)| r);
                gather(rest)
            }) {
                let [(name, 0, bytes)] = b.members.as_slice() else {
                    return Err("aliased cache gather in batched plan".into());
                };
                if *bytes != b.bytes || moved.insert((*name).to_string(), *bytes).is_some() {
                    return Err(format!("unexpected batched cache gather {name}"));
                }
                sizes.insert((*name).to_string(), *bytes);
                gather_bytes += *bytes;
            } else {
                if b.members.iter().any(|(name, _, _)| touched.contains(name)) {
                    sequence_bytes += b.bytes.next_multiple_of(CACHE_LINE);
                }
                kept.push(b);
            }
        }
        // TODO(rusty-bends-overhaul): all batched widths above eight use
        // the grouped publisher. The routed staging capacity depends on
        // the width of a list, independent of the number of KV cursors.
        if rows > 8 {
            grouped_workspace(&mut kept, direct_experts::pass(spec, rows), expert_layers(false), spec)?;
        }
        let scratch_bytes = place(&mut kept, u64::MAX / 2)?;
        let mut activations = BTreeMap::new();
        for b in &kept {
            for &(name, off, bytes) in &b.members {
                let r = Region {
                    offset: b.offset + off,
                    bytes,
                };
                if activations.insert(name.to_owned(), r).is_some() {
                    return Err(format!("ambiguous batched tensor {name}"));
                }
            }
        }
        // Keep L1_ple_emb in model layout (fixed) so host uploads per-lane PLE embeddings each step.
        let mut layout = Layout::default();
        layout.weights = layout.weights(src.weights)?;
        layout.kv = layout.fixed(src.kv)?;
        let start = layout.bytes;
        layout.fixed(src.states)?;
        for (name, bytes) in src.pairs {
            let pair = [layout.reserve(bytes)?, layout.reserve(bytes)?];
            layout.pairs.insert(name, pair);
        }
        layout.fixed(src.ckpts)?;
        layout.recurrent = layout.bytes - start;
        layout.step_io = layout.step_lines(src.scratch)?;
        layout.gather_offset = layout.bytes;
        layout.step_io += layout.fixed(moved)?;

        let mut plan = Self {
            rows,
            max_ctx,
            batched: true,
            prompt_only: false,
            striped_indexer: false,
            packed: false,
            experts: direct_experts::pass(spec, rows),
            slot_spec: None,
            views,
            activations,
            sizes,
            plain: BTreeMap::new(),
            layout,
            scratch_bytes,
            sequence_bytes,
            peak_bytes,
            gather_bytes,
            shapes: BTreeMap::new(),
            attention: BTreeMap::new(),
            dense: vec![],
            routed: 0,
            routes: OnceLock::new(),
            chip: vec![],
            until: 0,
            whole: false,
            groups: vec![],
            turns: vec![],
            values: 0,
            used: None,
            placed: vec![],
            graph: g.clone(),
        };
        for (name, _, _, bytes) in g.persistent_tensor_specs() {
            plan.sizes.insert(name, bytes);
        }
        for (name, _, _, bytes) in plain.persistent_tensor_specs() {
            plan.plain.insert(name, bytes);
        }
        for (i, node) in nodes.iter().enumerate() {
            if !super::is_product(node.guid) {
                continue;
            }
            let shape = geometry(&g, i, node)?;
            *plan.shapes.entry(shape.clone()).or_default() += 1;
            let attn_rows = if crate::core::lanes::slot_bound(node.name).is_some() {
                1
            } else {
                rows
            };
            if let Some(op) = Attention::from_graph_rows(node, &shape, attn_rows)? {
                plan.attention.insert(node.name.to_owned(), op);
                continue;
            }
            let [a, b_t, c] = [&node.inputs[0], &node.inputs[1], &node.outputs[0]];
            if ((shape.m, shape.batch, shape.transpose_b, shape.output) == (rows, 1, true, "bf16") || super::is_router(b_t.name, &shape, rows))
                && b_t.persistent
                && (is_q4_weight_or_table(b_t.name) || b_t.name.ends_with("_ahc_W_dn_inj"))
                && (!a.persistent || a.name == "L1_ple_emb")
                && (!c.persistent || c.name == "logits")
            {
                plan.dense.push(Dense {
                    node: node.name.to_owned(),
                    operands: [a, b_t, c].map(|t| t.name.to_owned()),
                    shape,
                    sequence: sequence(node),
                });
            } else {
                plan.routed += 1;
            }
        }
        plan.stage_fp8()?;
        Ok(plan)
    }

    /// This batched step for `lanes` lanes beside a one-lane load whose model is laid out as `one`:
    /// [`Layout::beside`].
    pub(in super::super) fn beside(mut self, one: &Layout, lanes: u64) -> Result<Self> {
        if !self.batched {
            return Err("only a batched step stands beside a one-lane load".into());
        }
        if !(1..=self.rows).contains(&lanes) {
            return Err(format!("no step of {} rows for {lanes} lanes", self.rows));
        }
        self.layout = self.layout.beside(one, lanes)?;
        self.leave_out(lanes);
        Ok(self)
    }

    /// Leaves out the slots behind the first `lanes`.
    // TODO(rusty-bends-overhaul): no operation of the step reads or writes a slot without a lane, and the
    // rows such a slot has among those of all lanes, zeros, reach no row of a lane: a product takes each row
    // for itself, and a row nobody reads follows the experts of one that is read
    // ([`direct_experts::routes_from`]).
    fn leave_out(&mut self, lanes: u64) {
        self.used = Some(lanes);
        let mut attention = std::mem::take(&mut self.attention);
        attention.retain(|name, _| !self.idle(name));
        self.attention = attention;
        self.routes = OnceLock::new();
    }

    /// Whether a node or a tensor belongs to a slot of the step that no lane has.
    pub(in super::super) fn idle(&self, name: &str) -> bool {
        self.used.is_some_and(|lanes| of_slot_behind(name, lanes))
    }

    /// Lanes of a step of several: of its slots, those with work.
    pub(in super::super) fn lanes(&self) -> u64 {
        self.used.unwrap_or(self.slot_spec.map_or(if self.batched { self.rows } else { 1 }, |cfg| cfg.lanes))
    }

    /// Plan a two-slot (`B = 2`) replay-form Direct BF16 Qwen4 step at 4096 context.
    /// `slot_rows == 4` packs two independent 4-row (`K = 3`) speculative verification
    /// slots (8 target rows); `slot_rows == 1` packs two independent 1-row/slot replay
    /// steps (2 target rows) sharing the exact same persistent [`Layout`] for short tails,
    /// 1-row/slot prefill, and per-slot K=0 transitions.
    pub fn build_two_slot_replay(spec: &ModelSpec, slot_rows: u64) -> Result<Self> {
        Self::build_two_slot_replay_ctx(spec, slot_rows, KV_CHUNK)
    }

    /// Guarded two-slot (`B = 2`) replay planner with explicit context check.
    /// Currently admits only `max_ctx == 4096` (`KV_CHUNK`) and `slot_rows` in `{1, 4}`,
    /// failing closed on every other context, width, or model precision.
    // TODO(rusty-bends-overhaul): prove `[1, 1]` and `[4, 4]` share an identical persistent
    // `Layout`, every slot-0 and slot-1 mutable region is cache-line aligned and disjoint,
    // and every step-width tensor cleanly divides its reserved model region.
    pub fn build_two_slot_replay_ctx(
        spec: &ModelSpec,
        slot_rows: u64,
        max_ctx: u64,
    ) -> Result<Self> {
        if max_ctx != KV_CHUNK {
            return Err(format!(
                "unsupported Direct two-slot replay context {max_ctx} (expected {KV_CHUNK})"
            ));
        }
        if !TWO_SLOT_WIDTHS.contains(&slot_rows) {
            return Err(format!(
                "unsupported Direct two-slot width {slot_rows} rows/slot (expected 1 or 4)"
            ));
        }
        Self::slots(spec, TWO_SLOT_LANES, slot_rows, max_ctx, None)
    }

    /// One verify step of `slot_rows` rows for each of `used` lanes of a load whose one-lane layout is
    /// `one`: the trunk runs once over the packed rows of `lanes` slots, a power of two, and each slot of a
    /// lane has the caches, states and step I/O of that lane, laid out as in `one` ([`Self::bind_lanes`]).
    // TODO(rusty-bends-overhaul): every slot tensor is a tensor of the one-lane step of `slot_rows`
    // rows, with its size and at its place, so a lane goes from one step to the other between tokens.
    pub(in super::super) fn build_shared_ctx(spec: &ModelSpec, [lanes, used]: [u64; 2], slot_rows: u64, max_ctx: u64, one: &Layout) -> Result<Self> {
        let packed = lanes.checked_mul(slot_rows).filter(|r| lanes > 1 && lanes.is_power_of_two() && *r <= 64);
        if packed.is_none() || !(1..=lanes).contains(&used) || !matches!(slot_rows, 1 | 2 | 4) || !(KV_CHUNK..=MAX_CTX).contains(&max_ctx) || !max_ctx.is_multiple_of(KV_CHUNK) {
            return Err(format!("no step of {lanes} lanes with {slot_rows} rows each at {max_ctx} positions"));
        }
        let mut step = Self::slots(spec, lanes, slot_rows, max_ctx, Some(one))?;
        step.layout.bytes -= (lanes - used) * one.own_bytes();
        step.leave_out(used);
        Ok(step)
    }

    /// The step of several slots, whose layout is its own or, with `one`, that of as many lanes.
    fn slots(spec: &ModelSpec, lanes: u64, slot_rows: u64, max_ctx: u64, one: Option<&Layout>) -> Result<Self> {
        let rows = lanes.checked_mul(slot_rows).ok_or("slot row count overflow")?;
        let own_widths = [slot_rows];
        let (ring, widths) = if one.is_some() { (RING, &own_widths[..]) } else { (TWO_SLOT_RING, &TWO_SLOT_WIDTHS[..]) };
        // Validate the measured routed BF16 Qwen4-35B-A3B geometry and pull the
        // full unpacked weight catalog (including separate `ahc_W_dn` / `ahc_W_inj`).
        let plain = DecodePlan::graph(spec)?;
        let mut plain_plan = Q4Plan {
            n_experts: 256,
            ..Default::default()
        };
        plain_plan.add_model_graph(&plain);
        derived_weights(&plain, &mut plain_plan.weights)?;
        // Retain only model weights from the single-lane reference graph so no
        // unused unprefixed third lane is allocated in KV, pairs, or step I/O.
        let mut src = Q4Plan {
            weights: plain_plan.weights,
            n_experts: 256,
            ..Default::default()
        };

        let mut own = None;
        for &w in widths {
            let g = slots_step(spec, lanes, w, max_ctx, ring);
            for (name, _, _, bytes) in g.persistent_tensor_specs() {
                if crate::engine::mme_moe::is_mme_wave_ctrl_tensor(&name) {
                    continue;
                }
                if let Some(base) = crate::engine::mme_moe::mme_wave_sentinel_base(&name) {
                    let e = src.weights.entry(base.to_owned()).or_insert(0);
                    *e = (*e).max(bytes * src.n_experts.max(1));
                    continue;
                }
                if name.ends_with("_ahc_W_dn_inj") {
                    continue;
                }
                match classify_slot_replay(&name) {
                    (BufKind::Weight, planned) => {
                        let e = src.weights.entry(planned).or_insert(0);
                        *e = (*e).max(bytes);
                    }
                    (BufKind::Kv, planned) => {
                        let e = src.kv.entry(planned).or_insert(0);
                        *e = (*e).max(bytes);
                    }
                    (BufKind::Pair { pair, .. }, _) => {
                        let e = src.pairs.entry(pair).or_insert(0);
                        *e = (*e).max(bytes);
                    }
                    (BufKind::Ckpt, planned) => {
                        let e = src.ckpts.entry(planned).or_insert(0);
                        *e = (*e).max(bytes);
                    }
                    (BufKind::State, planned) => {
                        let e = src.states.entry(planned).or_insert(0);
                        *e = (*e).max(bytes);
                    }
                    (BufKind::Scratch, planned) => {
                        let e = src.scratch.entry(planned).or_insert(0);
                        *e = (*e).max(bytes);
                    }
                }
            }
            if w == slot_rows {
                own = Some(g);
            }
        }
        let g = own.ok_or("missing two-slot replay graph")?;
        let nodes = g.checked_node_io_views()?;

        let mut links = Links::new();
        let mut views = BTreeSet::new();
        for (i, node) in nodes.iter().enumerate() {
            if connect(&g, i, node, &mut links)? {
                views.insert(i);
            }
        }
        let order = schedule(&g, &nodes, &views)?;
        // TODO(rusty-bends-overhaul): every scratch and gather plane fits the checked upper bound.
        let mut blocks = lifetimes(
            &nodes,
            &order,
            &links,
            (256 * 2176 * 2 * 2 * rows)
                .max(4 * rows * max_ctx)
                .max(SRAM_BYTES),
        )?;
        let peak_bytes = place(&mut blocks, u64::MAX / 2)?;
        let touched: BTreeSet<&str> = nodes
            .iter()
            .filter(|n| sequence(n))
            .flat_map(|n| n.inputs.iter().chain(&n.outputs).map(|t| t.name))
            .collect();
        let mut moved = BTreeMap::new();
        let mut sizes = BTreeMap::new();
        let mut gather_bytes = 0u64;
        let mut sequence_bytes = 0u64;
        let mut kept = Vec::with_capacity(blocks.len());
        for mut b in blocks {
            b.first = 0;
            b.last = order.levels.len();
            if b.members.iter().any(|(name, _, _)| gather(name)) {
                let [(name, 0, bytes)] = b.members.as_slice() else {
                    return Err("aliased cache gather in two-slot replay plan".into());
                };
                if one.is_some() {
                    // (as in a one-lane step, whose layout has no place for them)
                    gather_bytes += *bytes;
                    kept.push(b);
                    continue;
                }
                if *bytes != b.bytes
                    || !bytes.is_multiple_of(slot_rows)
                    || moved
                        .insert((*name).to_string(), *bytes / slot_rows * ring)
                        .is_some()
                {
                    return Err(format!("unexpected two-slot cache gather {name}"));
                }
                sizes.insert((*name).to_string(), *bytes);
                gather_bytes += *bytes;
            } else {
                if b.members.iter().any(|(name, _, _)| touched.contains(name)) {
                    sequence_bytes += b.bytes.next_multiple_of(CACHE_LINE);
                }
                kept.push(b);
            }
        }
        let mut scratch_bytes = place(&mut kept, u64::MAX / 2)?;
        let mut activations = BTreeMap::new();
        for b in &kept {
            for &(name, off, bytes) in &b.members {
                let r = Region {
                    offset: b.offset + off,
                    bytes,
                };
                if activations.insert(name.to_owned(), r).is_some() {
                    return Err(format!("ambiguous two-slot tensor {name}"));
                }
            }
        }
        if one.is_some() {
            // The tokens a lane's rows predict: an activation of a one-lane step too.
            // TODO(rusty-bends-overhaul): each lane's predictions have lines no activation has.
            for j in 0..lanes {
                let r = Region { offset: scratch_bytes.next_multiple_of(CACHE_LINE), bytes: 4 * slot_rows };
                scratch_bytes = r.offset + CACHE_LINE;
                activations.insert(format!("s{j}_tokens"), r);
            }
        }
        // Packed PLE rows (`[2048, total_rows]`) live in the width-dependent scratch slab.
        src.scratch.remove("L1_ple_emb");

        let mut layout = Layout::default();
        if let Some(one) = one {
            // (the other lanes' parts behind the first's: `bind` alone has them there)
            layout = one.clone();
            layout.bytes += (lanes - 1) * one.own_bytes();
        } else {
            layout.weights = layout.weights(src.weights)?;
            layout.kv = layout.fixed(src.kv)?;
            let start = layout.bytes;
            layout.fixed(src.states)?;
            for (name, bytes) in src.pairs {
                let pair = [layout.reserve(bytes)?, layout.reserve(bytes)?];
                layout.pairs.insert(name, pair);
            }
            layout.fixed(src.ckpts)?;
            layout.recurrent = layout.bytes - start;
            layout.step_io = layout.step_lines(src.scratch)?;
            // TODO(rusty-bends-overhaul): every per-slot QSA gather plane lies past `gather_offset`.
            layout.gather_offset = layout.bytes;
            layout.step_io += layout.fixed(moved)?;
        }

        let cfg = SlotSpecConfig {
            lanes,
            slot_rows,
            ring,
        };
        let mut plan = Self {
            rows,
            max_ctx,
            batched: true,
            prompt_only: false,
            striped_indexer: false,
            packed: false,
            experts: direct_experts::pass(spec, rows),
            slot_spec: Some(cfg),
            views,
            activations,
            sizes,
            plain: BTreeMap::new(),
            layout,
            scratch_bytes,
            sequence_bytes,
            peak_bytes,
            gather_bytes,
            shapes: BTreeMap::new(),
            attention: BTreeMap::new(),
            dense: vec![],
            routed: 0,
            routes: OnceLock::new(),
            chip: vec![],
            until: 0,
            whole: false,
            groups: vec![],
            turns: vec![],
            values: 0,
            used: None,
            placed: vec![],
            graph: g.clone(),
        };
        for (name, _, _, bytes) in g.persistent_tensor_specs() {
            plan.sizes.insert(name, bytes);
        }
        for (name, _, _, bytes) in plain.persistent_tensor_specs() {
            plan.plain.insert(name, bytes);
        }
        for (i, node) in nodes.iter().enumerate() {
            if !super::is_product(node.guid) {
                continue;
            }
            let shape = geometry(&g, i, node)?;
            *plan.shapes.entry(shape.clone()).or_default() += 1;
            let attn_rows = if crate::core::lanes::slot_bound(node.name).is_some() {
                slot_rows
            } else {
                rows
            };
            if let Some(op) = Attention::from_graph_rows(node, &shape, attn_rows)? {
                plan.attention.insert(node.name.to_owned(), op);
                continue;
            }
            let [a, b_t, c] = [&node.inputs[0], &node.inputs[1], &node.outputs[0]];
            if ((shape.m, shape.batch, shape.transpose_b, shape.output) == (rows, 1, true, "bf16") || super::is_router(b_t.name, &shape, rows))
                && b_t.persistent
                && (is_q4_weight_or_table(b_t.name) || b_t.name.ends_with("_ahc_W_dn_inj"))
                && (!a.persistent || a.name == "L1_ple_emb")
                && !c.persistent
            {
                plan.dense.push(Dense {
                    node: node.name.to_owned(),
                    operands: [a, b_t, c].map(|t| t.name.to_owned()),
                    shape,
                    sequence: sequence(node),
                });
            } else {
                plan.routed += 1;
            }
        }
        plan.stage_fp8()?;
        let expected_pairs = usize::try_from(lanes).unwrap() * (30 + 1);
        let expected_attn = usize::try_from(lanes).unwrap() * 10 * 3;
        // (eight experts a row, and never more slots than the routes have)
        let slots = (8 * rows).min(u64::from(LIST_TILES) * super::super::multi::route_batches(rows));
        let expected_routed = 40 * 2 * usize::try_from(slots).unwrap();
        if (one.is_none() && plan.layout.pairs() != expected_pairs)
            || plan.attention.len() != expected_attn
            || plan.routed != expected_routed
        {
            return Err(format!(
                "incomplete plan of a step of {lanes} slots: pairs={}/{expected_pairs}, attn={}/{expected_attn}, routed={}/{expected_routed}",
                plan.layout.pairs(),
                plan.attention.len(),
                plan.routed
            ));
        }
        // TODO(rusty-bends-overhaul): every two-slot tap L{19,23,27,31,35}_R_out lives in
        // parity-invariant non-reused scratch with exact extent and a single non-view writer.
        let probe_bytes = plan
            .layout
            .bytes
            .checked_add(plan.scratch_bytes)
            .and_then(|v| v.checked_add(2 * CACHE_LINE))
            .ok_or("two-slot tap audit HBM overflow")?;
        let mut probe = g2cf_exec::arena::Arena::hbm(0x1001_6000_0000_0000, probe_bytes)
            .map_err(|e| e.to_string())?;
        let model = probe
            .persistent(plan.layout.bytes, CACHE_LINE)
            .map_err(|e| e.to_string())?;
        let scratch = probe
            .persistent(plan.scratch_bytes, CACHE_LINE)
            .map_err(|e| e.to_string())?;
        let bindings = plan.bind(model, scratch)?;
        plan.verify_two_slot_tap_spans(&bindings)?;
        for name in plan.sizes.keys().filter(|_| one.is_some()) {
            if !crate::engine::mme_moe::is_mme_wave_ctrl_tensor(name) && crate::engine::mme_moe::mme_wave_sentinel_base(name).is_none() && !name.ends_with("_ahc_W_dn_inj") {
                bindings.tensor(name, false).map_err(|e| format!("a lane's {name}: {e}"))?;
            }
        }
        Ok(plan)
    }

    /// Verify against the real two-slot graph and concrete `bindings` that every DFlash2
    /// residual tap `L{19,23,27,31,35}_R_out` sits in parity-invariant, cache-line-aligned
    /// scratch with exact `[8192, rows]` BF16 extent, pairwise disjoint from the other taps,
    /// and has exactly one non-view writer in both parities with no overlapping other writer
    /// (including through zero-copy aliases or reused scratch), while preserving read-only
    /// view aliases and intentional output aliases (such as `logits` / `s{j}_logit_col`).
    // TODO(rusty-bends-overhaul): prove every two-slot tap L{19,23,27,31,35}_R_out has a
    // single exact non-view writer and zero overlapping other writers across both parities.
    pub(in super::super) fn verify_two_slot_tap_spans(
        &self,
        bindings: &RowsBindings<'_>,
    ) -> Result<([Span; 5], [String; 5])> {
        const TAP_LAYERS: [usize; 5] = [19, 23, 27, 31, 35];
        const RESIDUAL_ROW_BYTES: u64 = 8192 * 2;
        if self.slot_spec.is_none() {
            return Err("verify_two_slot_tap_spans requires a two-slot replay plan".into());
        }
        if !std::ptr::eq(bindings.plan, self) {
            return Err("two-slot tap audit bindings do not belong to this RowsPlan".into());
        }
        let expected_bytes = RESIDUAL_ROW_BYTES
            .checked_mul(self.rows)
            .ok_or("two-slot tap byte size overflow")?;
        let mut tap_names = Vec::with_capacity(TAP_LAYERS.len());
        let mut tap_spans = Vec::with_capacity(TAP_LAYERS.len());
        for &layer in &TAP_LAYERS {
            let name = format!("L{layer}_R_out");
            if !self.activations.contains_key(&name) {
                return Err(format!(
                    "two-slot tap {name} must reside in scratch activations"
                ));
            }
            let even = bindings.tensor(&name, false)?;
            let odd = bindings.tensor(&name, true)?;
            if even != odd {
                return Err(format!("two-slot tap {name} is parity-dependent"));
            }
            if even.bytes() != expected_bytes || !even.address().is_multiple_of(CACHE_LINE) {
                return Err(format!(
                    "two-slot tap {name} has invalid span {even:?} (expected {expected_bytes} aligned to {CACHE_LINE})"
                ));
            }
            if !bindings.scratch.contains(even) || bindings.model.overlaps(even) {
                return Err(format!(
                    "two-slot tap {name} escapes checked scratch slab"
                ));
            }
            for (prev_idx, &prev) in tap_spans.iter().enumerate() {
                if even.overlaps(prev) {
                    return Err(format!(
                        "two-slot tap {name} overlaps earlier tap {}",
                        tap_names[prev_idx]
                    ));
                }
            }
            tap_names.push(name);
            tap_spans.push(even);
        }

        let nodes = self.graph.node_io_views();
        let mut producers_both: [Option<[String; 5]>; 2] = [None, None];
        for parity in [false, true] {
            let ple_emb = bindings.tensor("L1_ple_emb", parity)?;
            for (tap_idx, &tap_span) in tap_spans.iter().enumerate() {
                if ple_emb.overlaps(tap_span) {
                    return Err(format!(
                        "two-slot tap {} overlaps host-written L1_ple_emb on parity={parity}",
                        tap_names[tap_idx]
                    ));
                }
            }
            let mut writers: [Option<String>; 5] = std::array::from_fn(|_| None);
            for (node_idx, node) in nodes.iter().enumerate() {
                // Zero-copy reshape/split/concat views carry no device writes; skipping their
                // non-tap outputs preserves intentional read-only tap/output aliases (such as
                // `logits` <-> `s{j}_logit_col` or a split/reshape of `L{l}_R_out`). Any view
                // output overlapping a tap must be a strict read-only slice/reshape derived
                // solely from that tap's span, never an unrelated concat/alias (e.g. `mw_GU`).
                if self.views.contains(&node_idx) {
                    for out in &node.outputs {
                        if crate::engine::mme_moe::is_mme_wave_ctrl_tensor(out.name) {
                            continue;
                        }
                        let out_span = bindings.tensor(out.name, parity)?;
                        for (tap_idx, &tap_span) in tap_spans.iter().enumerate() {
                            if !out_span.overlaps(tap_span) {
                                continue;
                            }
                            let derived_from_tap = node.inputs.len() == 1
                                && tap_span.contains(out_span)
                                && bindings
                                    .tensor(node.inputs[0].name, parity)
                                    .is_ok_and(|in_span| tap_span.contains(in_span));
                            if !derived_from_tap {
                                return Err(format!(
                                    "two-slot tap {} aliased by unrelated view {} output {} ({out_span:?} overlaps {tap_span:?}) on parity={parity}",
                                    tap_names[tap_idx], node.name, out.name
                                ));
                            }
                        }
                    }
                    continue;
                }
                for out in &node.outputs {
                    if crate::engine::mme_moe::is_mme_wave_ctrl_tensor(out.name) {
                        continue;
                    }
                    let span = bindings.tensor(out.name, parity)?;
                    for (tap_idx, &tap_span) in tap_spans.iter().enumerate() {
                        if !span.overlaps(tap_span) {
                            continue;
                        }
                        if out.name != tap_names[tap_idx] || span != tap_span {
                            return Err(format!(
                                "two-slot tap {} overwritten by {} output {} ({span:?} overlaps {tap_span:?}) on parity={parity}",
                                tap_names[tap_idx], node.name, out.name
                            ));
                        }
                        if let Some(prev) = &writers[tap_idx] {
                            return Err(format!(
                                "two-slot tap {} has duplicate graph writers {prev} and {} on parity={parity}",
                                tap_names[tap_idx], node.name
                            ));
                        }
                        writers[tap_idx] = Some(node.name.to_owned());
                    }
                }
            }
            let mut resolved = Vec::with_capacity(TAP_LAYERS.len());
            for (tap_idx, writer) in writers.into_iter().enumerate() {
                let prod = writer.ok_or_else(|| {
                    format!(
                        "two-slot tap {} has no graph writer on parity={parity}",
                        tap_names[tap_idx]
                    )
                })?;
                resolved.push(prod);
            }
            let resolved: [String; 5] = resolved
                .try_into()
                .map_err(|_| "unexpected two-slot tap producer count".to_string())?;
            producers_both[usize::from(parity)] = Some(resolved);
        }
        let even_producers = producers_both[0].take().unwrap();
        let odd_producers = producers_both[1].take().unwrap();
        if even_producers != odd_producers {
            return Err(format!(
                "two-slot tap producers differ across parities: even={even_producers:?} odd={odd_producers:?}"
            ));
        }
        let tap_spans: [Span; 5] = tap_spans
            .try_into()
            .map_err(|_| "unexpected two-slot tap span count".to_string())?;
        Ok((tap_spans, even_producers))
    }

    #[cfg(test)]
    pub(in super::super) fn test_overlap_activation(
        &mut self,
        writer_tensor: &str,
        tap_tensor: &str,
        rel_offset: u64,
    ) -> Result<()> {
        if self.slot_spec.is_none() {
            return Err("test_overlap_activation is B2-only".into());
        }
        let tap = *self
            .activations
            .get(tap_tensor)
            .ok_or_else(|| format!("missing tap activation {tap_tensor}"))?;
        let new_offset = tap
            .offset
            .checked_add(rel_offset)
            .ok_or("test overlap offset overflow")?;
        let dst = self
            .activations
            .get_mut(writer_tensor)
            .ok_or_else(|| format!("missing activation {writer_tensor}"))?;
        let end = new_offset
            .checked_add(dst.bytes)
            .ok_or("test overlap end overflow")?;
        if end > self.scratch_bytes {
            return Err("test overlap exceeds scratch_bytes".into());
        }
        dst.offset = new_offset;
        Ok(())
    }

    #[cfg(test)]
    pub(in super::super) fn test_insert_read_only_activation_alias(
        &mut self,
        alias_name: &str,
        target_tensor: &str,
    ) -> Result<()> {
        if self.slot_spec.is_none() {
            return Err("test_insert_read_only_activation_alias is B2-only".into());
        }
        let target = *self
            .activations
            .get(target_tensor)
            .ok_or_else(|| format!("missing activation {target_tensor}"))?;
        if self
            .activations
            .insert(alias_name.to_owned(), target)
            .is_some()
        {
            return Err(format!("duplicate activation {alias_name}"));
        }
        Ok(())
    }

    /// Multi-slot replay geometry, if this plan was built by [`Self::build_two_slot_replay`].
    pub fn slot_spec(&self) -> Option<SlotSpecConfig> {
        self.slot_spec
    }

    /// The weight format of the products this plan runs, for reports.
    pub(in super::super) fn weight_format(&self) -> &'static str {
        let mut fp8 = self.dense.iter().filter(|d| d.shape.operands != "bf16").map(|d| d.operands[1].as_str()).peekable();
        if fp8.peek().is_some() {
            // (`W_o`: the output of the attention, of every layer or of none)
            if fp8.any(|weight| weight.ends_with("_W_o")) { "FP8" } else { "FP8-WO-BF16" }
        } else if (0..super::LAYERS).any(|l| self.layout.fp8_experts(l)) {
            "HYBRID-MOE-FP8"
        } else {
            "BF16"
        }
    }

    /// Whether the whole-step slab alone fits the on-chip memory.
    pub fn fits_sram(&self) -> bool {
        self.scratch_bytes <= SRAM_BYTES
    }

    /// The scratch tensor a per-channel-scaled FP8 product or one [`by_halves`] writes. Its
    /// channel scale or sum then writes the graph output: a step writes each byte
    /// once, and the device dependency inference refuses an in-place rewrite.
    pub(in super::super) fn fp8_raw(output: &str) -> String {
        format!("{output}#raw")
    }

    /// The private slot words of one FP8 expert layer ([`Part::Words`]).
    pub(in super::super) fn fp8_words(layer: usize) -> String {
        format!("L{layer}_mw_words#raw")
    }

    // TODO(rusty-bends-overhaul): every scaled FP8 product stages into its own
    // cache-line-aligned region of its output's extent, after every other
    // activation and inside scratch_bytes, so the regions stay disjoint. The
    // slot words of each routed layer up to eight rows follow the same rule.
    fn stage_fp8(&mut self) -> Result<()> {
        let mut staged = vec![];
        for d in &self.dense {
            let Some(bytes) = raw_bytes(&d.shape) else { continue };
            let output = &d.operands[2];
            if self.activations.get(output).is_none_or(|r| r.bytes != 2 * d.shape.m * d.shape.n) {
                return Err(format!("product output {output} outside scratch"));
            }
            staged.push((Self::fp8_raw(output), bytes, d.sequence));
        }
        for l in 0..super::LAYERS {
            let words = self.experts.parts(self.layout.fp8_experts(l)).into_iter().find(|p| p.0 == Part::Words);
            staged.extend(words.map(|(_, bytes)| (Self::fp8_words(l), bytes, false)));
        }
        for (name, bytes, sequence) in staged {
            let size = bytes
                .checked_next_multiple_of(CACHE_LINE)
                .ok_or("FP8 staging alignment overflow")?;
            let r = Region {
                offset: self.scratch_bytes,
                bytes,
            };
            if !r.offset.is_multiple_of(CACHE_LINE)
                || self.activations.insert(name.clone(), r).is_some()
            {
                return Err(format!("invalid FP8 staging {name}"));
            }
            self.scratch_bytes = self
                .scratch_bytes
                .checked_add(size)
                .ok_or("FP8 staging overflow")?;
            if sequence {
                self.sequence_bytes += size;
            }
        }
        Ok(())
    }

    // TODO(rusty-bends-overhaul): The model and the slab are aligned, disjoint and large enough for every region.
    pub fn bind(&self, model: Span, scratch: Span) -> Result<RowsBindings<'_>> {
        if !model.address().is_multiple_of(CACHE_LINE)
            || !scratch.address().is_multiple_of(CACHE_LINE)
            || model.overlaps(scratch)
        {
            return Err("invalid replay storage".into());
        }
        let own = model.subspan(self.layout.weights, self.layout.own_bytes()).map_err(|e| e.to_string())?;
        let lanes = match self.slot_spec {
            Some(cfg) if cfg.paired() => Some(Parts::new(own, self.lanes(), own.bytes() / self.lanes())?),
            _ => None,
        };
        Ok(RowsBindings {
            plan: self,
            model: model
                .subspan(0, self.layout.bytes)
                .map_err(|e| e.to_string())?,
            own,
            lanes,
            scratch: scratch
                .subspan(0, self.scratch_bytes)
                .map_err(|e| e.to_string())?,
            sram: None,
            moved: None,
        })
    }

    /// The bindings of a shared step whose slots are the lanes with these own parts, each a one-lane
    /// layout's bytes behind its weights. The lanes' states are all on the side of the step's parity.
    // TODO(rusty-bends-overhaul): the parts are disjoint, and a slot's tensors lie in its lane's.
    pub(in super::super) fn bind_lanes(&self, model: Span, lanes: Parts, scratch: Span) -> Result<RowsBindings<'_>> {
        let weights = model.subspan(0, self.layout.weights).map_err(|e| e.to_string())?;
        if self.slot_spec.is_none_or(|cfg| !cfg.paired() || self.lanes() != lanes.len() || lanes.bytes != self.layout.own_bytes() / self.lanes())
            || lanes.all.overlaps(scratch)
            || lanes.all.overlaps(weights)
            || model.overlaps(scratch)
            || !scratch.address().is_multiple_of(CACHE_LINE)
        {
            return Err("invalid storage of the lanes of a step".into());
        }
        Ok(RowsBindings {
            plan: self,
            model: weights,
            own: lanes.get(0)?,
            lanes: Some(lanes),
            scratch: scratch.subspan(0, self.scratch_bytes).map_err(|e| e.to_string())?,
            sram: None,
            moved: None,
        })
    }

    /// [`Self::bind_on_chip`] for a lane that has all but the weights in `own`, laid out as behind
    /// the weights of `model`.
    // TODO(rusty-bends-overhaul): two lanes' bindings share the weights, which no step writes, and
    // the scratch, and nothing else.
    pub(in super::super) fn bind_lane(&self, model: Span, own: Span, scratch: Span, sram: Option<Span>) -> Result<RowsBindings<'_>> {
        let b = self.bind_on_chip(model, scratch, sram)?;
        if own.bytes() != b.own.bytes()
            || !own.address().is_multiple_of(CACHE_LINE)
            || (own != b.own && own.overlaps(b.model))
            || own.overlaps(scratch)
            || sram.is_some_and(|c| c.overlaps(own))
        {
            return Err("invalid storage of a lane".into());
        }
        Ok(RowsBindings { own, ..b })
    }

    #[cfg(test)]
    pub fn scratch_names(&self) -> impl Iterator<Item = &str> {
        self.activations.keys().map(String::as_str)
    }

    /// The layers whose attention gathers (one for each lane that has a slot), in the order of the step.
    pub(in super::super) fn gathering(&self) -> Vec<String> {
        self.graph.node_names().filter_map(|n| n.strip_suffix("_qsa_gather")).filter(|n| !self.idle(&format!("{n}_"))).map(str::to_owned).collect()
    }

    /// The rows of one attention: a step of several lanes has one for each, with its own caches and
    /// cursor.
    // TODO(rusty-bends-overhaul): the attentions of a layer have the rows of the step in all.
    pub(in super::super) fn attention_rows(&self) -> u64 {
        match self.slot_spec {
            Some(cfg) => cfg.slot_rows,
            None if self.batched => 1,
            None => self.rows,
        }
    }

    /// How the keys `keys` of an attention lie in every chunk of its cache, and its queries `queries`, by
    /// the tensors its programs are made from.
    pub(in super::super) fn attention_blocks(&self, keys: &str, queries: &str) -> Result<[Blocks; 2]> {
        let dims = |name: &str| match self.graph.find_tensor(name).map(|id| self.graph.tensor_dims(id)) {
            Some(&[values, rows, planes]) => Ok([2 * values, rows, planes]),
            _ => Err(format!("{name} has no planes of rows")),
        };
        let ([key, _, planes], [query, asked, heads]) = (dims(keys)?, dims(queries)?);
        let chunks = self.max_ctx.div_ceil(super::KV_CHUNK);
        Ok([Blocks { count: planes / chunks, row: key }, Blocks { count: asked * heads / self.attention_rows(), row: query }])
    }

    /// Has the step copy the values of rows below position `until` in groups (`multi::groups`), on a
    /// workspace for every attention: a program writes no byte twice. The attentions of lanes share one
    /// where no program holds two of them. The values lie behind the rest of the step, until
    /// [`Self::place_values`] puts them elsewhere.
    // TODO(rusty-bends-overhaul): called once at most, on a step that gathers, with a position up to
    // which the prompt tiles of the load read in place. The groups lie behind every activation.
    pub(in super::super) fn group(&mut self, until: u64) -> Result<()> {
        if self.until != 0 || self.prompt_only || self.slot_spec.is_some_and(|cfg| !cfg.paired()) || until > self.max_ctx || until == 0 {
            return Err(format!("no groups up to {until} for a step of {} rows", self.rows));
        }
        self.until = u32::try_from(until).map_err(|e| e.to_string())?;
        self.routes = OnceLock::new(); // (its products write other tiles)
        let (plain, first, bytes) = (self.scratch_bytes, self.scratch_bytes.next_multiple_of(CACHE_LINE), self.group_shape().bytes());
        self.turns = (0..self.gathering().len()).collect();
        if self.batched {
            // (each has its own until it is known which meet in a program)
            self.groups = (0..self.turns.len() as u64).map(|i| first + i * bytes).collect();
            self.place_values(first + self.turns.len() as u64 * bytes);
            self.turns = super::super::multi::groups::turns(self).map_err(|e| e.to_string())?;
        }
        let end;
        (self.groups, end) = self.place_groups(&self.turns, plain)?;
        self.place_values(end.next_multiple_of(CACHE_LINE));
        Ok(())
    }

    /// Puts the values of the groups at `at` in the scratch, one attention's behind the other's.
    // TODO(rusty-bends-overhaul): `at` is not before the end of anything else the step has there.
    pub(in super::super) fn place_values(&mut self, at: u64) {
        self.values = at;
        let count = self.turns.iter().max().map_or(0, |&t| t as u64 + 1);
        self.scratch_bytes = at + count * self.group_shape().values();
        self.routes = OnceLock::new(); // (its products read other tiles)
    }

    /// Where the values of the groups begin.
    pub(in super::super) fn values_at(&self) -> u64 {
        self.values
    }

    /// Where the workspaces with the numbers `turns` lie, and the end of the scratch, `plain` without
    /// them: first in the place of the copies that the groups replace, which their programs use for nothing
    /// else, then behind it. A program of a step has the copies or the groups, never both. The values
    /// never lie there: other programs leave numbers in the copies that are not finite.
    // TODO(rusty-bends-overhaul): two workspaces share no byte with each other, nor with an activation
    // the step uses.
    fn place_groups(&self, turns: &[usize], plain: u64) -> Result<(Vec<u64>, u64)> {
        let bytes = self.group_shape().bytes();
        let mut free: Vec<std::ops::Range<u64>> = Vec::new();
        let mut copies: Vec<_> = self.activations.iter().filter(|(name, _)| gather(name)).map(|(_, r)| r.offset..r.offset + r.bytes).collect();
        copies.sort_by_key(|r| r.start);
        for r in copies {
            match free.last_mut() {
                // (between two copies lies less than a line)
                Some(last) if r.start < last.end => return Err("two copies of a shared step overlap".into()),
                Some(last) if r.start == last.end.next_multiple_of(CACHE_LINE) => last.end = r.end,
                _ => free.push(r),
            }
        }
        let count = turns.iter().max().map_or(0, |&t| t + 1);
        let inside = free.into_iter().flat_map(|r| {
            let first = r.start.next_multiple_of(CACHE_LINE);
            (0..r.end.saturating_sub(first) / bytes).map(move |i| first + i * bytes)
        });
        let first = plain.next_multiple_of(CACHE_LINE);
        let at: Vec<u64> = inside.chain((0..).map(|i| first + i * bytes)).take(count).collect();
        let end = at.iter().map(|a| a + bytes).fold(plain, u64::max);
        Ok((turns.iter().map(|&t| at[t]).collect(), end))
    }

    /// Takes the groups back: the step is again as it was built, `scratch` bytes long.
    pub(in super::super) fn ungroup(&mut self, scratch: u64) {
        (self.until, self.whole, self.groups, self.turns, self.values) = (0, false, vec![], vec![], 0);
        (self.scratch_bytes, self.routes) = (scratch, OnceLock::new());
    }

    /// What the workspace of one attention's groups follows from.
    pub(in super::super) fn group_shape(&self) -> super::super::multi::groups::Shape {
        super::super::multi::groups::Shape { rows: self.attention_rows(), ctx: self.max_ctx, front: !self.batched }
    }

    /// The position below which rows take groups (0: none does).
    pub(in super::super) fn groups_until(&self) -> u64 {
        self.until.into()
    }

    /// Has the programs of the step serve every position: it gets none for fronts of the context.
    // TODO(rusty-bends-overhaul): a step that lanes share, on both sides of `until`, is one.
    pub(in super::super) fn whole(&mut self) {
        self.whole = true;
    }

    /// Whether [`Self::whole`] was asked for.
    pub(in super::super) fn is_whole(&self) -> bool {
        self.whole
    }

    /// Bytes of on-chip memory [`Self::bind_on_chip`] uses.
    pub fn chip_bytes(&self) -> u64 {
        self.chip.iter().map(|c| c.to + c.block.bytes.next_multiple_of(CACHE_LINE)).max().unwrap_or(0)
    }

    /// [`Self::bind`] with the blocks that have a place there in the on-chip memory `sram`.
    // TODO(rusty-bends-overhaul): a tensor has one place, on the chip or in the slab, the same for
    // both parities.
    pub(in super::super) fn bind_on_chip(&self, model: Span, scratch: Span, sram: Option<Span>) -> Result<RowsBindings<'_>> {
        let b = self.bind(model, scratch)?;
        let Some(sram) = sram.filter(|_| !self.chip.is_empty()) else {
            return Ok(b);
        };
        if !sram.address().is_multiple_of(CACHE_LINE) || sram.overlaps(model) || sram.overlaps(scratch) {
            return Err("invalid on-chip scratch".into());
        }
        let sram = sram.subspan(0, self.chip_bytes()).map_err(|e| e.to_string())?;
        Ok(RowsBindings { sram: Some(sram), ..b })
    }
}

#[derive(Clone, Copy)]
pub struct RowsBindings<'a> {
    pub(in super::super) plan: &'a RowsPlan,
    model: Span,
    /// Everything of the layout behind its weights: what a step writes and keeps.
    own: Span,
    /// The own part of each slot's lane in a shared step (`own` is the first's or all of them).
    lanes: Option<Parts>,
    scratch: Span,
    sram: Option<Span>,
    /// Tensors that lie elsewhere than the plan has them ([`Self::moved`]).
    moved: Option<&'a BTreeMap<String, Span>>,
}

impl<'a> RowsBindings<'a> {
    /// These bindings with every tensor of `moved` where that says.
    pub(in super::super) fn moved(self, moved: &'a BTreeMap<String, Span>) -> Self {
        Self { moved: Some(moved), ..self }
    }
}

impl RowsBindings<'_> {
    /// Whether these are of a step that lanes share.
    pub(in super::super) fn paired(&self) -> bool {
        self.lanes.is_some()
    }
    pub(in crate::engine::qwen4::direct) fn disjoint(&self, s: Span) -> bool {
        !s.overlaps(self.model) && !s.overlaps(self.own) && self.lanes.is_none_or(|l| !s.overlaps(l.all)) && !s.overlaps(self.scratch) && self.sram.is_none_or(|c| !s.overlaps(c))
    }
    /// The workspace of the groups of `layer`, that of their values and the position up to which rows
    /// take them.
    // TODO(rusty-bends-overhaul): the workspaces of two attentions of one program share no byte.
    pub(in super::super) fn group_space(&self, layer: &str) -> Result<Option<(Span, Span, u32)>> {
        if self.plan.until == 0 {
            return Ok(None);
        }
        let layers = self.plan.gathering();
        let i = layers.iter().position(|l| l == layer).ok_or("a layer that gathers nothing")?;
        let (Some(&at), Some(&turn)) = (self.plan.groups.get(i), self.plan.turns.get(i)) else {
            return Err("a step without room for its groups".into());
        };
        let shape = self.plan.group_shape();
        let space = self.scratch.subspan(at, shape.bytes()).map_err(|e| e.to_string())?;
        let values = self.scratch.subspan(self.plan.values + turn as u64 * shape.values(), shape.values()).map_err(|e| e.to_string())?;
        Ok(Some((space, values, self.plan.until)))
    }
    /// Two activations of the step that lie one behind the other, as one span.
    // TODO(rusty-bends-overhaul): the span is exactly the bytes of the two.
    pub(in super::super) fn joined(&self, first: &str, second: &str) -> Result<Span> {
        let at = |name: &str| self.plan.activations.get(name).ok_or_else(|| format!("{name} is no activation"));
        let (a, b) = (at(first)?, at(second)?);
        if a.offset + a.bytes != b.offset {
            return Err(format!("{second} does not follow {first}"));
        }
        self.scratch.subspan(a.offset, a.bytes + b.bytes).map_err(|e| e.to_string())
    }

    // TODO(rusty-bends-overhaul): A tensor shorter than its region is a whole-row prefix of that region.
    fn region(&self, r: &Region, bytes: u64) -> Result<Span> {
        if bytes == 0 || bytes > r.bytes || !r.bytes.is_multiple_of(bytes) {
            return Err("tensor does not divide its model region".into());
        }
        match r.offset.checked_sub(self.plan.layout.weights) {
            Some(at) => self.own.subspan(at, bytes),
            None => self.model.subspan(r.offset, bytes),
        }
        .map_err(|e| e.to_string())
    }

    fn pair(&self, pair: &str, side: usize, parity: bool, bytes: u64) -> Result<Span> {
        if let Some(slot) = self.plan.layout.chunk_slot(pair, side) {
            return self.region(&slot, bytes);
        }
        let slots = self
            .plan
            .layout
            .pairs
            .get(pair)
            .ok_or_else(|| format!("unknown pair {pair}"))?;
        self.region(&slots[usize::from(q4_pair_slot(side == 1, parity))], bytes)
    }

    fn fixed(&self, name: &str, bytes: u64) -> Result<Span> {
        let r = self
            .plan
            .layout
            .fixed
            .get(name)
            .ok_or_else(|| format!("unknown direct tensor {name}"))?;
        self.region(r, bytes)
    }

    /// The greedy tokens behind all rows of a step that lanes share, a line for each lane.
    // TODO(rusty-bends-overhaul): line `j` of it is where the step writes the tokens of slot `j`.
    pub(in super::super) fn lane_tokens(&self) -> Result<Span> {
        let (p, slots) = (self.plan, self.plan.slot_spec.map_or(0, |cfg| cfg.lanes));
        let at = |j: u64| p.activations.get(&format!("s{j}_tokens")).map(|r| r.offset);
        let first = at(0).ok_or("a step without tokens of lanes")?;
        if (0..slots).any(|j| at(j) != Some(first + j * CACHE_LINE)) {
            return Err("tokens of lanes that do not lie together".into());
        }
        self.scratch.subspan(first, slots * CACHE_LINE).map_err(|e| e.to_string())
    }

    /// A tensor of this replay step. The parity is the step count since the
    /// state was written, not the token position.
    // TODO(rusty-bends-overhaul): Flipping parity exchanges both sides of every state and replay pair and nothing else.
    pub fn tensor(&self, name: &str, parity: bool) -> Result<Span> {
        let p = self.plan;
        if let Some(span) = self.moved.and_then(|m| m.get(name)) {
            return Ok(*span);
        }
        if let Some(r) = p.activations.get(name) {
            if let Some(sram) = self.sram {
                let i = p.chip.partition_point(|c| c.block.offset <= r.offset);
                if let Some(c) = p.chip[..i].last().filter(|c| r.offset < c.block.offset + c.block.bytes) {
                    return sram.subspan(c.to + r.offset - c.block.offset, r.bytes).map_err(|e| e.to_string());
                }
            }
            return self
                .scratch
                .subspan(r.offset, r.bytes)
                .map_err(|e| e.to_string());
        }
        let bytes = *p
            .sizes
            .get(name)
            .ok_or_else(|| format!("unknown direct tensor {name}"))?;
        self.sized(name, parity, bytes)
    }

    /// The first `bytes` bytes of a tensor of the model layout.
    fn sized(&self, name: &str, parity: bool, bytes: u64) -> Result<Span> {
        let p = self.plan;
        if p.prompt_only {
            return match classify(name) {
                BufKind::Pair { pair, side } => self.pair(&pair, side, parity, bytes),
                _ => self.fixed(name, bytes),
            };
        }
        if let (Some(lanes), Some((j, rest))) = (self.lanes, crate::core::lanes::slot_bound(name)) {
            let lane = Self { own: lanes.get(j)?, lanes: None, ..*self };
            return match classify_step(of_one_lane(rest)) {
                (BufKind::Pair { pair, side }, _) => lane.pair(&pair, side, parity, bytes),
                (_, planned) => lane.fixed(&planned, bytes),
            }
            .map_err(|e| format!("{name} of {bytes} bytes: {e}"));
        }
        let classified = if p.slot_spec.is_some() {
            classify_slot_replay(name)
        } else {
            classify_slot_step(name)
        };
        match classified {
            (BufKind::Pair { pair, side }, _) => self.pair(&pair, side, parity, bytes),
            (_, planned) => self.fixed(&planned, bytes),
        }
    }

    /// A persistent tensor of the plain one-row step in the same model layout.
    pub fn plain(&self, name: &str, parity: bool) -> Result<Span> {
        let bytes = *self
            .plan
            .plain
            .get(name)
            .ok_or_else(|| format!("unknown plain tensor {name}"))?;
        match classify(name) {
            BufKind::Pair { pair, side } => self.pair(&pair, side, parity, bytes),
            _ => self.fixed(name, bytes),
        }
    }

    /// A persistent one-row K=0 state or KV tensor for `slot` inside a multi-slot
    /// replay layout (`L{l}_{gs,gk,gd}`, `L{l}_cs_out`, `L1_ps_out`, `L{l}_{k,v,ik,ib}cache`).
    /// Writing a plain K=0 row at `!parity` places its output at the exact row-0 prefix
    /// read by that slot's first replay step at `parity` (with `s{slot}_rp_first = cursor`
    /// and `s{slot}_a_in = 0`).
    // TODO(rusty-bends-overhaul): plain slot handoff aliases only row 0 of that slot's
    // own state pair and its own KV caches, never crossing into another slot.
    pub fn plain_slot(&self, slot: usize, name: &str, parity: bool) -> Result<Span> {
        let cfg = self
            .plan
            .slot_spec
            .ok_or("plain_slot requires a multi-slot replay plan")?;
        if slot >= usize::try_from(cfg.lanes).map_err(|_| "slot overflow")? {
            return Err(format!("slot {slot} out of range (lanes={})", cfg.lanes));
        }
        let bytes = *self
            .plan
            .plain
            .get(name)
            .ok_or_else(|| format!("unknown plain tensor {name}"))?;
        let pfx = format!("s{slot}_");
        match classify(name) {
            BufKind::Pair { pair, side } => self.pair(&format!("{pfx}{pair}"), side, parity, bytes),
            BufKind::Kv => self.fixed(&format!("{pfx}{name}"), bytes),
            BufKind::Weight => self.fixed(name, bytes),
            BufKind::State => self.fixed(&format!("{pfx}{name}"), bytes),
            _ => Err(format!("non-handoff plain tensor {name} for slot {slot}")),
        }
    }
}

impl RowsBindings<'_> {
    /// The indexer product of all rows, or one gathered plane per row and KV head.
    pub fn attention(&self, name: &str) -> Result<Vec<Fp32Gemm>> {
        self.attention_front(name, u64::MAX)
    }

    /// [`Self::attention`] with the index product of a wide prompt step over the first `positions`
    /// positions alone.
    pub(in super::super) fn attention_front(&self, name: &str, positions: u64) -> Result<Vec<Fp32Gemm>> {
        let op = self
            .plan
            .attention
            .get(name)
            .ok_or("unknown attention product")?;
        let [a, b, c] = &op.operands;
        let c = if op.beside() { &RowsPlan::fp8_raw(c) } else { c };
        let spans = [
            self.tensor(a, false)?,
            self.tensor(b, false)?,
            self.tensor(c, false)?,
        ];
        let planes = self.plan.score_planes(positions).is_some();
        let products = op.bind_front(spans, positions / 4, planes)?;
        match products.as_slice() {
            [whole] if whole.tile_count() > LIST_TILES => panels(op, spans, whole),
            _ => Ok(products),
        }
    }
}

// TODO(rusty-bends-overhaul): Row panels partition A and C by whole row
// blocks and share B. Every output row keeps its single full-K reduction,
// the panels use exactly the tiles of the whole product, and no panel
// exceeds one descriptor list.
fn panels(op: &Attention, [a, b, c]: [Span; 3], whole: &Fp32Gemm) -> Result<Vec<Fp32Gemm>> {
    let s = &op.shape;
    // (a front product has fewer columns than the planned one)
    let (m, k, n) = (s.m, s.k, u64::from(whole.dimensions()[2]));
    let b = b.subspan(0, n * k * 2).map_err(|e| e.to_string())?;
    let blocks = u64::from(whole.row_tile_count());
    let columns = u64::from(whole.tile_count()) / blocks.max(1);
    let fit = u64::from(LIST_TILES) / columns.max(1);
    if s.batch != 1
        || !s.transpose_b
        || blocks == 0
        || !m.is_multiple_of(blocks)
        || u64::from(whole.tile_count()) != blocks * columns
        || fit == 0
    {
        return Err("indexer product does not split into whole row blocks".into());
    }
    let rows = m / blocks * fit;
    let mut out = Vec::new();
    let mut tiles = 0;
    for first in (0..m).step_by(rows as usize) {
        let rows = rows.min(m - first);
        let a = a
            .subspan(first * k * 2, rows * k * 2)
            .map_err(|e| e.to_string())?;
        let c = c
            .subspan(first * n * 4, rows * n * 4)
            .map_err(|e| e.to_string())?;
        let g = Fp32Gemm::new(
            rows as u32,
            k as u32,
            n as u32,
            BLayout::Nk,
            Bf16Matrix::new(a.address(), a.bytes(), k as u32),
            Bf16Matrix::new(b.address(), b.bytes(), k as u32),
            Fp32Matrix::new(c.address(), c.bytes(), n as u32),
        )
        .map_err(|e| e.to_string())?;
        if g.tile_count() > LIST_TILES {
            return Err("indexer panel exceeds one descriptor list".into());
        }
        tiles += g.tile_count();
        out.push(g);
    }
    if tiles != whole.tile_count() {
        return Err("indexer panels change the tile count".into());
    }
    Ok(out)
}

impl Tile {
    /// The product of `rows` packed rows with one weight tile of the plain
    /// plan, in the bank that plan packed. A paired bank holds two 512-wide
    /// matrices side by side. Each keeps its own output rows here, so it is
    /// read through the bank's row stride.
    // TODO(rusty-bends-overhaul): Rows change only the A and C extents. B, K and the N tile are those of the one-row product.
    pub fn rows(
        &self,
        weight: &str,
        rows: u64,
        input: Span,
        output: Span,
        bank: Span,
    ) -> Result<Gemm> {
        let row = 2 * u64::from(self.k);
        if self.routed_slot.is_some()
            || self.f32
            || !WIDTHS.contains(&rows)
            || bank.bytes() != self.bank_bytes
            || input.bytes() != rows * row
            || !output.bytes().is_multiple_of(2 * rows)
        {
            return Err("invalid packed-row product".into());
        }
        let (b, n, stride, column) = match &self.second {
            None if weight == self.weight => {
                let b = bank
                    .subspan(self.column * row, row * u64::from(self.n))
                    .map_err(|e| e.to_string())?;
                (b, self.n, self.n, self.column)
            }
            Some((_, right)) if self.column == 0 && self.n.is_multiple_of(2) => {
                let half = self.n / 2;
                let skip = match weight {
                    w if w == self.weight => 0,
                    w if w == right => 2 * u64::from(half),
                    _ => return Err("weight is not in this bank".into()),
                };
                let b = bank
                    .subspan(skip, bank.bytes() - skip)
                    .map_err(|e| e.to_string())?;
                (b, half, self.n, 0)
            }
            _ => return Err("weight is not in this bank".into()),
        };
        let width = output.bytes() / (2 * rows);
        if column + u64::from(n) > width {
            return Err("tile outside the output rows".into());
        }
        let c = output
            .subspan(2 * column, output.bytes() - 2 * column)
            .map_err(|e| e.to_string())?;
        Gemm::bf16(
            rows as u32,
            self.k,
            n,
            Bf16Matrix::new(input.address(), input.bytes(), self.k),
            Bf16Matrix::new(b.address(), b.bytes(), stride),
            Bf16Matrix::new(c.address(), c.bytes(), width as u32),
        )
        .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests;

impl RowsPlan {
    /// What the matrices of an FP8 load multiply, by name with its features: the sites a calibration
    /// reads after a step of this width. The programs of a prompt tile above 64 rows, and of a long
    /// context, write over them on the way.
    // TODO(rusty-bends-overhaul): every site keeps the rows its products read until the step ends.
    pub(in super::super) fn calibration_sites(&self) -> Result<BTreeMap<String, u64>> {
        if self.prompt_only || self.batched || self.striped_indexer || self.slot_spec.is_some() {
            return Err(format!("a step of {} rows at context {} keeps no calibration sites", self.rows, self.max_ctx));
        }
        let read = self.dense.iter().filter(|d| crate::engine::fp8_graph::is_fp8_matrix(&d.operands[1]));
        Ok(read.map(|d| (d.operands[0].clone(), d.shape.k)).collect())
    }
}

impl Layout {
    /// Whether the routed banks of layer `l` hold FP8 codes with stacked channel scales.
    pub(in super::super) fn fp8_experts(&self, l: usize) -> bool {
        self.fixed.contains_key(&format!("L{l}_EW12_scale"))
    }
    /// The weights that come from the checkpoint: not the rows behind the tables ([`Self::weights`]), which
    /// a step's pictures bring.
    // TODO(rusty-bends-overhaul): every name listed here is one the packer makes.
    pub(in super::super) fn weights_iter(&self) -> impl Iterator<Item = (&str, u64)> + '_ {
        self.fixed
            .iter()
            .filter(|(n, r)| r.offset < self.weights && !n.ends_with(PLACED))
            .map(|(n, r)| (n.as_str(), r.bytes))
    }
}
impl RowsBindings<'_> {
    /// The copy of the weight `name` by rows, where the load has one.
    pub(in super::super) fn by_rows(&self, name: &str) -> Result<Option<Span>> {
        let copy = format!("{name}{ROWS}");
        if self.plan.layout.fixed.contains_key(&copy) { self.bank(&copy).map(Some) } else { Ok(None) }
    }

    /// The table `name` and the rows behind it that the host writes for a picture.
    // TODO(rusty-bends-overhaul): the rows follow the table without a gap, and both are weights.
    pub(in super::super) fn table(&self, name: &str) -> Result<Span> {
        let at = |name: &str| self.plan.layout.fixed.get(name).ok_or_else(|| format!("unbound table {name}"));
        let (own, more) = (at(name)?, at(&format!("{name}{PLACED}"))?);
        if own.offset + own.bytes != more.offset || more.offset + more.bytes > self.plan.layout.weights {
            return Err(format!("no rows behind the table {name}"));
        }
        self.model.subspan(own.offset, own.bytes + more.bytes).map_err(|e| e.to_string())
    }

    /// Both words of the cursor `name`: the slot of the first row, and the way from a slot to its row
    /// of the rotary tables.
    // TODO(rusty-bends-overhaul): every writer of a cursor writes both words, or a step takes the
    // positions of the one before it.
    pub(in super::super) fn cursor(&self, name: &str, parity: bool) -> Result<Span> {
        if !is_cursor(name) {
            return Err(format!("{name} is no cursor"));
        }
        if let Some(moved) = self.moved {
            return moved.get(&format!("{name}{PLACED}")).copied().ok_or_else(|| format!("{name} has one word"));
        }
        self.sized(name, parity, CURSOR_WORDS * 4)
    }

    // TODO(rusty-bends-overhaul): only a whole, aligned bank in the weight prefix is visible to the packing code.
    pub(in super::super) fn bank(&self, name: &str) -> Result<Span> {
        let r = self
            .plan
            .layout
            .fixed
            .get(name)
            .ok_or_else(|| format!("unbound bank {name}"))?;
        if r.bytes == 0
            || r.offset
                .checked_add(r.bytes)
                .is_none_or(|v| v > self.plan.layout.weights)
        {
            return Err(format!("invalid weight region {name}"));
        }
        self.region(r, r.bytes)
    }
}
