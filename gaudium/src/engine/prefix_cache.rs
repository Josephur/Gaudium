//! Prefix reuse across requests of the Qwen3.5 / Qwen3.8 engine, dense or mixture-of-experts: a
//! request whose prompt starts with rows the engine still holds state for prefills only the rest.
//! A load whose routed experts are cached, packed or kept in host slots (`--moe-cache-mb`) reuses
//! prefixes like an all-card one: those caches hold weights, never request state, and the
//! super-tile prefill writes each kept position's state as the tile loop does.
//!
//! This is a child module of `engine::qwen3` (declared there with `#[path]`).
//!
//! What a later request can take over, and why (measured on the card and in the kernel sources):
//! - **K/V rows of the attention layers** are indexed by position and stay where the prefill
//!   wrote them. Nothing has to be kept for them: with one lane the previous request's rows are
//!   still on the card when the next one arrives.
//! - **The recurrent and conv state of the Gated DeltaNet layers** is not positional: prefill and
//!   decode overwrite it as they go. To resume at a position the engine needs the state of every
//!   such layer at exactly that position. A prefill tile already writes that state when it ends;
//!   here a tile whose end is worth keeping writes it straight into a planned device slot
//!   instead of the ping-pong buffer, and the tile after it reads it from there. Keeping a
//!   position costs no copy and no launch, and resuming from it costs none either: the first
//!   tile of a resumed prefill reads the slot as its input state.
//! - **Rows written by decode are never reused.** A decode step and a prefill tile compute the
//!   same rows with different node shapes (single-row recurrence against the chunked one, f32
//!   attention scores against the tile's half-width core), so their bits differ. The reusable
//!   prefix is therefore the previous *prompt*, and only at ends of whole prefill tiles counted
//!   from position 0: the tiles a cold prefill of the new prompt would run are then the same
//!   recipes on the same rows, and the state they start from is the one the cold run would have
//!   carried there.
//! - **The drafter's context rows** are positional too. A drafter with a sliding window keeps
//!   them in a ring; a long generation overwrites the oldest rows of the next request's window,
//!   so the request tells the block attention the first position whose ring row is still that
//!   position's (`pc_ring_flo`), which the ring softmax kernel takes as its lower bound.
//!
//! Every decision is the verified core's (`verified/prefix_reuse.bend`, and `pfx_reuse_valid` in
//! `verified/kv_pool.bend`): how far two prompts are the same, what a slot is worth for a new
//! prompt, which positions a request may write, which slot takes one, how many slots fit beside
//! the rest of the device plan. This module holds the table and walks it.

use super::*;
use crate::core::kv_pool::{is_prefix_reuse_valid, PrefixReuseQuery};
use crate::verified::{
    pc_abort, pc_anchor_tiles, pc_begin_write, pc_boundary, pc_cap, pc_capture_ok, pc_class_usable,
    pc_commit_done, pc_cost, pc_image_limit, pc_image_same, pc_is_free, pc_ladder_tiles,
    pc_may_take, pc_prefill_rows, pc_readable, pc_reads_resume_slot, pc_request_may_reuse,
    pc_resume_pick, pc_retain, pc_reused_rows, pc_ring_after, pc_ring_flo, pc_slot_tiles,
    pc_table_void, pc_victim_better, pc_victim_class, PcSlot,
};

/// Positions an engine keeps when the configuration names no count.
pub const DEFAULT_SLOTS: u64 = 8;

/// One image run of a prompt: where it is, its token grid and the pixels the tower reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageId {
    pub start: u64,
    pub len: u64,
    pub rows: u64,
    pub cols: u64,
    pub pixels: [u64; 2],
}

/// 128-bit digest of a tower input (not cryptographic: it tells two pictures of one
/// conversation apart, it does not resist someone constructing a collision on purpose).
pub fn pixel_digest(pixels: &[u16], grid: (usize, usize)) -> [u64; 2] {
    const K0: u64 = 0x9E37_79B9_7F4A_7C15;
    const K1: u64 = 0xC2B2_AE3D_27D4_EB4F;
    let mut a = K0 ^ (grid.0 as u64) ^ ((pixels.len() as u64) << 20);
    let mut b = K1 ^ (grid.1 as u64) ^ ((pixels.len() as u64) << 24);
    let (words, rest) = pixels.as_chunks::<4>();
    for w in words {
        let v = u64::from(w[0])
            | (u64::from(w[1]) << 16)
            | (u64::from(w[2]) << 32)
            | (u64::from(w[3]) << 48);
        a = (a ^ v).wrapping_mul(K0).rotate_left(29);
        b = (b.rotate_left(31) ^ v).wrapping_mul(K1);
    }
    for (i, &p) in rest.iter().enumerate() {
        let v = u64::from(p) << (16 * i);
        a = (a ^ v).wrapping_mul(K0).rotate_left(29);
        b = (b.rotate_left(31) ^ v).wrapping_mul(K1);
    }
    // final avalanche
    let fin = |mut x: u64| {
        x ^= x >> 33;
        x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        x ^= x >> 33;
        x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        x ^ (x >> 33)
    };
    [fin(a ^ b.rotate_left(17)), fin(b ^ a.rotate_left(41))]
}

/// One state slot of the table.
#[derive(Debug, Clone, Copy)]
struct Slot {
    state: PcSlot,
    /// Rank on the ladder of the request that wrote it (0 = the position nearest its prompt end).
    rank: u64,
    /// Request that wrote it or last resumed from it.
    seq: u64,
}

/// What one request does with the held state.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plan {
    /// Rows taken over: the prefill starts at this position (0 = a cold prefill).
    pub resume: u64,
    /// Slot the first tile reads its state from (`None` for a cold prefill).
    pub resume_slot: Option<usize>,
    /// `(tiles, slot)`: the state after `tiles` whole tiles is written into `slot`.
    pub captures: Vec<(u64, usize)>,
    /// Common token prefix with the held prompt, and what is left of it at the first image that
    /// differs.
    pub lcp: u64,
    pub cap: u64,
    /// First position whose drafter context row is valid for this request.
    pub ring_flo: u64,
    /// A prompt block ends at every multiple of so many rows at the latest (0: wherever it may).
    pub stops: u64,
}

impl Plan {
    /// Slot the tile that ends after `tiles` whole tiles writes its state into, if any.
    pub fn capture_at(&self, tiles: u64) -> Option<usize> {
        self.captures
            .iter()
            .find(|&&(t, _)| t == tiles)
            .map(|&(_, s)| s)
    }
}

/// Counters of the prefix cache since the engine was loaded, and its last request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixStats {
    pub slots: u64,
    pub slot_bytes: u64,
    pub held_positions: u64,
    pub held_rows: u64,
    pub requests: u64,
    pub hits: u64,
    pub reused_rows: u64,
    pub last_prompt_rows: u64,
    pub last_reused_rows: u64,
    pub last_lcp: u64,
    /// Rows from one position a request can go on from to the next.
    pub tile: u64,
    /// Rows that were read ahead ([`Reuse::Ahead`]).
    pub ahead_rows: u64,
    /// The host memory behind the kept positions of an engine that holds its own store (a Direct
    /// worker; `None`: it has none).
    pub host: Option<HostStats>,
    /// The files its prompts go to (`None`: it saves none).
    pub files: Option<FileStats>,
}

/// The prompts of a Direct load that went to disk (`--prompt-save`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FileStats {
    pub saved: u64,
    pub saved_bytes: u64,
    /// Prompts that were to be saved and are not: the card had no idle moment for them, or the file
    /// could not be written.
    pub skipped: u64,
}

/// A worker's store and its tier, as the words its card owner sends to the server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostStats([u64; HostStats::WORDS]);

impl HostStats {
    const WORDS: usize = 27;

    pub fn new(c: &crate::cache_ram::CacheStats, f: &super::host_tier::TierFacts) -> Self {
        let (t, r) = (&f.last, &f.rates);
        Self([
            c.budget_bytes, c.held_bytes, c.entries, c.held_rows, c.held_states, c.saves, c.save_bytes, c.save_s.to_bits(),
            c.restores, c.restore_bytes, c.restore_s.to_bits(), c.evictions, c.refused, c.yielded,
            r.to_host, r.to_device, r.prefill_rows, f.bytes_per_row, f.bytes_per_state, f.ring_bytes,
            t.tier as u64, t.restore_ms.to_bits(), t.restore_bytes, t.restore_rows, t.save_ms.to_bits(), t.save_bytes, c.dropped_states,
        ])
    }

    /// These counters with the last request's report of `of`.
    pub fn with_last(self, of: Option<Self>) -> Self {
        let Some(of) = of else { return self };
        let (cache, facts) = self.get();
        Self::new(&cache, &super::host_tier::TierFacts { last: of.get().1.last, ..facts })
    }

    // TODO(rusty-bends-overhaul): the counters that come out are those that went in.
    pub fn get(&self) -> (crate::cache_ram::CacheStats, super::host_tier::TierFacts) {
        use super::host_tier::{Rates, Tier, TierFacts, TierReport};
        let w = &self.0;
        let real = |i: usize| f64::from_bits(w[i]);
        let cache = crate::cache_ram::CacheStats {
            budget_bytes: w[0], held_bytes: w[1], entries: w[2], held_rows: w[3], held_states: w[4],
            saves: w[5], save_bytes: w[6], save_s: real(7),
            restores: w[8], restore_bytes: w[9], restore_s: real(10), evictions: w[11], refused: w[12], yielded: w[13], dropped_states: w[26],
        };
        let tier = [Tier::Prefilled, Tier::Device, Tier::Host].into_iter().find(|&t| t as u64 == w[20]).unwrap_or_default();
        let last = TierReport { tier, restore_ms: real(21), restore_bytes: w[22], restore_rows: w[23], save_ms: real(24), save_bytes: w[25] };
        let rates = Rates { to_host: w[14], to_device: w[15], prefill_rows: w[16] };
        (cache, TierFacts { rates, bytes_per_row: w[17], bytes_per_state: w[18], ring_bytes: w[19], last })
    }
}

impl PrefixStats {
    pub const WORDS: usize = 16 + HostStats::WORDS;

    /// The counters in a fixed order, as a card owner sends them to the server.
    // TODO(rusty-bends-overhaul): `of_words(words())` is the same counters (a store that exists
    // has a budget above 0).
    pub fn words(&self) -> [u64; Self::WORDS] {
        let mut w = [0; Self::WORDS];
        w[..10].copy_from_slice(&[
            self.slots, self.slot_bytes, self.held_positions, self.held_rows, self.requests, self.hits,
            self.reused_rows, self.last_prompt_rows, self.last_reused_rows, self.last_lcp,
        ]);
        if let Some(f) = &self.files {
            w[10..14].copy_from_slice(&[1, f.saved, f.saved_bytes, f.skipped]);
        }
        w[14..16].copy_from_slice(&[self.tile, self.ahead_rows]);
        if let Some(h) = &self.host {
            w[16..].copy_from_slice(&h.0);
        }
        w
    }

    pub fn of_words(w: [u64; Self::WORDS]) -> Self {
        let [slots, slot_bytes, held_positions, held_rows, requests, hits, reused_rows, last_prompt_rows, last_reused_rows, last_lcp, saves, saved, saved_bytes, skipped, tile, ahead_rows, ref host @ ..] = w;
        let host = (host[0] > 0).then_some(HostStats(*host));
        Self { slots, slot_bytes, held_positions, held_rows, requests, hits, reused_rows, last_prompt_rows, last_reused_rows, last_lcp, tile, ahead_rows, host, files: (saves > 0).then_some(FileStats { saved, saved_bytes, skipped }) }
    }

    /// Where the last request's rows came from, when host memory is behind the kept positions.
    pub fn tier(&self) -> Option<super::host_tier::TierReport> {
        self.host.map(|h| h.get().1.last)
    }
}

/// What a request may take over from an earlier one, and what becomes of the rows it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reuse {
    /// `cache_prompt: false`: it reads its whole prompt, and no later request goes on from it.
    Not,
    /// An ordinary request.
    Keep,
    /// The server reads the start of a chat's next turn ahead (`--turn-prefill`), which may never come.
    /// The rows stay on the card for it, and nothing else is given up for them: they go to no host
    /// memory, file or parking slot before a request brings them.
    Ahead,
    /// An ordinary request that goes on from no row that was only read ahead: those were read without
    /// steering, for a chat that is steered now.
    Asked,
}

impl Reuse {
    pub fn wanted(self) -> bool {
        self != Reuse::Not
    }

    /// Of a request: later ones go on from its rows, wherever they go.
    pub fn keeps(self) -> bool {
        matches!(self, Reuse::Keep | Reuse::Asked)
    }

    /// The same where `ok`, else [`Reuse::Not`].
    pub fn only_if(self, ok: bool) -> Self {
        if ok { self } else { Reuse::Not }
    }

    /// As a card owner gets it.
    pub fn word(self) -> u8 {
        self as u8
    }

    pub fn of_word(w: u8) -> Option<Self> {
        [Reuse::Not, Reuse::Keep, Reuse::Ahead, Reuse::Asked].into_iter().find(|r| r.word() == w)
    }
}

/// Most rows of a prompt block that is read ahead, where the family has blocks that short: a request that
/// comes in the meantime waits for one of them at most.
pub const AHEAD_BLOCK: u64 = 512;

impl From<bool> for Reuse {
    fn from(wanted: bool) -> Self {
        if wanted { Reuse::Keep } else { Reuse::Not }
    }
}

/// The table of kept positions of one loaded engine, and the prompt they belong to.
#[derive(Debug)]
pub struct PrefixCache {
    tile: u64,
    /// A single-row K=0 engine uses the same graph at every input position.
    /// It can re-evaluate just the final prompt row to produce the first token.
    one_row_tail: bool,
    /// Keep the position at the end of the last image too ([`Self::keep_behind_images`]).
    behind_images: bool,
    /// Keep the last position up to this row too ([`Self::keep_at`]; 0: none).
    keep_at: u64,
    /// Table positions a wide prompt block covers ([`Self::wide_blocks`]); 1: every block ends on
    /// each of them.
    wide: u64,
    slots: Vec<Slot>,
    /// Prompt whose prefill wrote the K/V rows now on the device (and the one row behind them
    /// that a cancelled prefill did not get to: `keep_stop`).
    held: Vec<i32>,
    held_images: Vec<ImageId>,
    /// The held prompt's first tokens that some request brought which allowed their reuse.
    open: u64,
    /// Those of them a request brought: the rows behind them were only read ahead ([`Reuse::Ahead`]).
    asked: u64,
    /// The running request reads ahead.
    ahead: bool,
    /// Rows from here on were left by a request that ended before anyone had seen scores behind them
    /// ([`Self::unscored`]): a value among them may not be finite.
    scored: u64,
    /// What [`Self::scored`] is if the running request ends that way too.
    vouched: u64,
    /// A request has ended that way, or in its reply, since the load.
    doubt: bool,
    seq: u64,
    /// The engine can resume a prefill (model family, drafter, reset mode).
    supported: bool,
    /// Rows of the drafter's context caches (a ring's rows, or the context size of linear
    /// caches); 0 without a drafter that keeps context rows.
    ctx_rows: u64,
    /// First position whose drafter context row is valid.
    ring_from: u64,
    /// The running request's resume point (for the ring bound at its end).
    cur_resume: u64,
    stats: PrefixStats,
}

fn common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Slot limit of reuse from the image runs of a held prompt and of a new one: the first pair
/// that is not the same picture at the same place stops reuse before it. A prompt with more
/// runs than the other stops it before its first extra run.
pub fn image_limit(held_images: &[ImageId], images: &[ImageId]) -> u64 {
    let n = held_images.len().max(images.len());
    let mut limit = u64::MAX;
    for k in (0..n).rev() {
        let (h, w) = (held_images.get(k), images.get(k));
        let same = match (h, w) {
            (Some(h), Some(w)) => pc_image_same(
                h.start == w.start,
                h.len == w.len && h.rows == w.rows && h.cols == w.cols,
                h.pixels == w.pixels,
            ),
            _ => false,
        };
        limit = pc_image_limit(
            same,
            h.map_or(u64::MAX, |x| x.start),
            w.map_or(u64::MAX, |x| x.start),
            limit,
        );
    }
    limit
}

/// How far a new prompt is a held one: `(common token prefix, rows that count as the same)`,
/// the second cut at the first image that differs (the verified `pc_cap`). The one rule for a
/// prompt held on the device and for one kept in host memory.
pub fn shared_rows(
    prompt: &[i32],
    images: &[ImageId],
    held: &[i32],
    held_images: &[ImageId],
) -> (u64, u64) {
    let lcp = common_prefix(prompt, held) as u64;
    (lcp, pc_cap(lcp, image_limit(held_images, images)))
}

/// Where the ladder position `k` of a request with this `anchor` is kept: at `k`, or at the multiple
/// of `wide` below it when it lies half a wide block or more behind the anchor.
// TODO(rusty-bends-overhaul): the result is at most k, less than `wide` below it, k itself for the
// anchor, and never falls as k grows.
fn wide_position(k: u64, anchor: u64, wide: u64) -> u64 {
    if wide > 1 && anchor.saturating_sub(k) >= wide.div_ceil(2) { k / wide * wide } else { k }
}

/// What the device alone gives a request, without changing the table ([`PrefixCache::peek`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Peek {
    /// Rows the prompt shares with the held one.
    pub cap: u64,
    /// Position a plan would resume at (0 = a cold prefill).
    pub resume: u64,
}

impl PrefixCache {
    pub fn new(tile: u64, slots: u64, slot_bytes: u64, supported: bool, ctx_rows: u64) -> Self {
        let n = if supported && tile > 0 { slots } else { 0 };
        Self {
            tile,
            one_row_tail: false,
            behind_images: false,
            keep_at: 0,
            wide: 1,
            slots: vec![
                Slot {
                    state: PcSlot::PcEmpty,
                    rank: 0,
                    seq: 0,
                };
                n as usize
            ],
            held: Vec::new(),
            held_images: Vec::new(),
            open: 0,
            asked: u64::MAX,
            ahead: false,
            scored: u64::MAX,
            vouched: 0,
            doubt: false,
            seq: 0,
            supported: supported && n > 0,
            ctx_rows,
            ring_from: 0,
            cur_resume: 0,
            stats: PrefixStats {
                slots: n,
                slot_bytes,
                tile,
                ..PrefixStats::default()
            },
        }
    }

    /// An engine without prefix reuse.
    pub fn off() -> Self {
        Self::new(0, 0, 0, false, 0)
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn single_row(slots: u64, slot_bytes: u64) -> Self {
        Self {
            one_row_tail: true,
            ..Self::new(1, slots, slot_bytes, true, 0)
        }
    }

    /// A table that also keeps the last position up to the end of a prompt's last image: an image
    /// is the slowest part of a prompt to read again, and the ladder behind the prompt's end need
    /// not have a position near it. The text behind the image may then change from its first
    /// token; less than a tile of the image is read again.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn keep_behind_images(self) -> Self {
        Self { behind_images: true, ..self }
    }

    /// The table also keeps the last position up to `row` of every prompt that goes past it, before the
    /// ones near its end: the row its prompts are saved to disk at.
    pub(crate) fn keep_at(&mut self, row: u64) {
        self.keep_at = row;
    }

    /// A table for a prompt pass whose widest block covers `wide` positions. No block runs past a
    /// position to keep, so one between two multiples of the wide block is paid for in narrow
    /// blocks. Only the positions nearest the prompt's end are worth that: those half a wide block
    /// or more behind the last one move down to a multiple of `wide`.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn wide_blocks(self, wide: u64) -> Self {
        Self { wide: wide.max(1), ..self }
    }

    /// Keeps the first `n` slots of a table nothing is held in yet, or no reuse at all.
    // TODO(rusty-bends-overhaul): afterwards the table names no slot past `n`.
    pub(crate) fn keep_first(&mut self, n: u64) {
        self.slots.truncate(usize::try_from(n).unwrap_or(usize::MAX));
        self.stats.slots = self.slots.len() as u64;
        self.supported &= !self.slots.is_empty();
    }

    pub fn enabled(&self) -> bool {
        self.supported
    }

    /// A request came whose prompt has not begun: what the last one went on from is not its own.
    pub(crate) fn not_begun(&mut self) {
        (self.stats.last_prompt_rows, self.stats.last_reused_rows, self.stats.last_lcp) = (0, 0, 0);
    }

    pub fn stats(&self) -> PrefixStats {
        let mut s = self.stats;
        s.held_positions = self
            .slots
            .iter()
            .filter(|x| pc_readable(x.state))
            .count() as u64;
        s.held_rows = self.held.len() as u64;
        s
    }

    /// Kept positions in rows, ascending (tests and the log).
    pub fn held_boundaries(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self
            .slots
            .iter()
            .filter(|x| pc_readable(x.state))
            .map(|x| pc_boundary(pc_slot_tiles(x.state), self.tile))
            .collect();
        v.sort_unstable();
        v
    }

    /// Forgets everything (a request failed, or the K/V rows were zeroed).
    pub fn clear(&mut self) {
        for s in &mut self.slots {
            s.state = PcSlot::PcEmpty;
        }
        self.held.clear();
        self.held_images.clear();
        self.open = 0;
        self.asked = u64::MAX;
        self.ahead = false;
        self.scored = u64::MAX;
        self.vouched = 0;
        self.ring_from = 0;
        self.cur_resume = 0;
    }

    /// The kept position a request resumes from, `(position, slot)`: among `states` (the slots
    /// as the request's prompt leaves them) the one the verified choice keeps
    /// (`pc_resume_pick`: a readable slot at a position the reuse rule allows, the furthest).
    fn best_resume(
        &self,
        states: &[PcSlot],
        cap: u64,
        prompt_len: u64,
        wanted: bool,
        rows_zeroed: bool,
    ) -> (u64, Option<usize>) {
        let mut resume = 0u64;
        let mut resume_slot = None;
        if pc_request_may_reuse(wanted, rows_zeroed, self.supported) {
            for (i, &state) in states.iter().enumerate() {
                let pos = pc_boundary(pc_slot_tiles(state), self.tile);
                let valid = is_prefix_reuse_valid(PrefixReuseQuery {
                    snap_pos: pos,
                    lcp: cap,
                    prompt_len,
                    tile: self.tile,
                    need_mtp: false,
                    mtp_upto: 0,
                    need_dflash: self.ctx_rows > 0,
                    dflash_upto: self.held.len() as u64,
                });
                if pc_resume_pick(pc_readable(state), valid, pos, resume) {
                    resume = pos;
                    resume_slot = Some(i);
                }
            }
        }
        (resume, resume_slot)
    }

    /// What [`Self::plan`] would do for this prompt with the state the device holds now, without
    /// changing the table: the rows the prompt shares with the held one and the position its
    /// prefill would resume at. The host-RAM tier asks this before it decides to restore.
    pub fn peek(
        &self,
        prompt: &[i32],
        images: &[ImageId],
        wanted: bool,
        rows_zeroed: bool,
    ) -> Peek {
        if pc_table_void(rows_zeroed, self.supported) {
            return Peek::default();
        }
        let (_, cap) = shared_rows(prompt, images, &self.held, &self.held_images);
        let states: Vec<PcSlot> = self
            .slots
            .iter()
            .map(|s| pc_retain(s.state, cap, self.tile))
            .collect();
        let (resume, _) = self.best_resume(&states, cap, prompt.len() as u64, wanted, rows_zeroed);
        Peek { cap, resume }
    }

    /// Plans a request: where its prefill resumes, which slots it reads and writes. `reuse`: what
    /// the request allows; `rows_zeroed`: the K/V rows were zeroed since the held prompt
    /// was prefilled. After this call the table describes the running request; `tiles_done`,
    /// `prefill_end` and `request_end` close it.
    pub fn plan(
        &mut self,
        prompt: &[i32],
        images: &[ImageId],
        reuse: impl Into<Reuse>,
        rows_zeroed: bool,
    ) -> Plan {
        self.plan_from(prompt, images, reuse, rows_zeroed, None)
    }

    /// [`Self::plan`] for a request whose rows were just restored from a prompt kept in host
    /// memory ([`Self::adopt_restored`]): `restored` = `(common token prefix, shared rows)` of
    /// the new prompt and that whole saved prompt. The table holds only the restored part of
    /// it, so the rows the two prompts share are taken from the comparison the restore made.
    /// (Nothing is restored for a request whose table is forgotten here, `pc_table_void`: the
    /// host tier asks `pc_request_may_reuse` first. Such a request resumes nowhere whatever
    /// `restored` says.)
    pub fn plan_from(
        &mut self,
        prompt: &[i32],
        images: &[ImageId],
        reuse: impl Into<Reuse>,
        rows_zeroed: bool,
        restored: Option<(u64, u64)>,
    ) -> Plan {
        let reuse = reuse.into();
        let (wanted, ahead) = (reuse.wanted(), reuse == Reuse::Ahead);
        if reuse == Reuse::Asked {
            self.drop_ahead();
        }
        self.ahead = ahead;
        self.seq += 1;
        // (the counters are those of requests)
        self.stats.requests += u64::from(!ahead);
        let p = prompt.len() as u64;
        let tile = self.tile;
        if pc_table_void(rows_zeroed, self.supported) {
            self.clear();
        }
        if !self.supported {
            self.stats.last_prompt_rows = p;
            self.stats.last_reused_rows = 0;
            self.stats.last_lcp = 0;
            return Plan::default();
        }
        // how far the new prompt is the held one (a cold request still leaves those rows as
        // they are: it writes the same rows again)
        let (lcp, cap) = match restored {
            Some(shared) => shared,
            None => shared_rows(prompt, images, &self.held, &self.held_images),
        };
        self.open = if wanted { p } else { self.open.min(cap) };
        // TODO(rusty-bends-overhaul): no row, state or token that was only read ahead is one
        // [`Self::open`] gives, until a request brings its prompt.
        let vouched = self.scored.min(self.asked);
        match reuse {
            Reuse::Keep | Reuse::Asked => self.asked = u64::MAX,
            Reuse::Ahead => self.asked = self.asked.min(cap),
            Reuse::Not => {}
        }
        for s in &mut self.slots {
            s.state = pc_retain(s.state, cap, tile);
        }

        // the kept position to resume from: the furthest one the verified rule allows
        let states: Vec<PcSlot> = self.slots.iter().map(|s| s.state).collect();
        let (resume, resume_slot) = self.best_resume(&states, cap, p, wanted, rows_zeroed);
        let resume_tiles = resume / tile.max(1);
        // (a position counts with one token behind it, whose own row nothing copies)
        self.vouched = vouched.min(if resume == 0 { 0 } else { resume + 1 });
        self.scored = u64::MAX;

        // the positions this request keeps: the ladder behind its anchor, each into the slot
        // the verified order picks
        // TODO(rusty-bends-overhaul): A T=1 K=0 snapshot may retain through
        // row P-2. Strict prefix matching still leaves the final row to run.
        let anchor = if self.one_row_tail {
            p.saturating_sub(1)
        } else {
            pc_anchor_tiles(p, tile)
        };
        let mut keep: Vec<(u64, u64)> = (0..self.slots.len() as u64)
            .map(|rank| (pc_ladder_tiles(anchor, rank), rank))
            .take_while(|&(k, _)| pc_capture_ok(k, resume_tiles, p, tile))
            .map(|(k, rank)| (wide_position(k, anchor, self.wide), rank))
            .collect();
        // TODO(rusty-bends-overhaul): the position at an image's end is a table position no row of
        // the text behind the image lies below, and it never takes the slot of the position
        // nearest the prompt's end.
        if let Some(im) = images.last().filter(|_| self.behind_images) {
            keep.insert(keep.len().min(1), (im.start.saturating_add(im.len) / tile, 0));
        }
        // TODO(rusty-bends-overhaul): the row the user named is a table position of a prompt that goes
        // past it, and is given a slot first.
        if self.keep_at >= tile && p > self.keep_at {
            keep.insert(0, (self.keep_at / tile, 0));
        }
        let mut captures: Vec<(u64, usize)> = Vec::new();
        for (k, rank) in keep {
            if captures.iter().any(|&(t, _)| t == k) {
                continue;
            }
            // a position that is still held needs no second slot
            if let Some(s) = self
                .slots
                .iter_mut()
                .find(|s| pc_readable(s.state) && pc_slot_tiles(s.state) == k)
            {
                s.seq = self.seq;
                s.rank = s.rank.min(rank);
                continue;
            }
            // (the position at an image's end, or one moved down, may lie before the resume point
            // or be row 0)
            if !pc_capture_ok(k, resume_tiles, p, tile) {
                continue;
            }
            // the tile that writes position k is tile k - 1; the resume slot is read by tile
            // `resume_tiles`
            let same_tile = k == resume_tiles + 1;
            let Some(i) = self.begin_keep(k, rank, resume_slot, same_tile) else {
                // nothing this request keeps from here on is worth more than what is held
                break;
            };
            captures.push((k, i));
        }

        // a position that was resumed from counts as used now (after the choice above, which
        // weighs it by its age before this request)
        if let Some(s) = resume_slot.map(|i| &mut self.slots[i]) {
            if pc_readable(s.state) {
                s.seq = self.seq;
            }
        }

        // the rows before the resume point stay; the rest is this request's to write
        self.held.truncate(resume as usize);
        self.held_images = images
            .iter()
            .copied()
            .filter(|im| im.start < resume)
            .collect();
        let ring_flo = pc_ring_flo(self.ring_from, resume);
        self.cur_resume = resume;

        let reused = pc_reused_rows(p, resume);
        debug_assert_eq!(reused + pc_prefill_rows(p, resume), p);
        self.stats.last_prompt_rows = p;
        self.stats.last_reused_rows = reused;
        self.stats.last_lcp = lcp;
        if reused > 0 && !ahead {
            self.stats.hits += 1;
            self.stats.reused_rows += reused;
        }
        Plan {
            resume,
            resume_slot,
            captures,
            lcp,
            cap,
            ring_flo,
            stops: if ahead { AHEAD_BLOCK } else { 0 },
        }
    }

    /// While a prompt is read ahead: the slot of the last position in front of a row some request brought.
    /// The chat goes on from there if another one takes the card before its next turn. (With one slot it
    /// gives way, or nothing could be read ahead.)
    // TODO(rusty-bends-overhaul): reading ahead leaves the held prompt the last position it had, where
    // there is more than one slot.
    fn last_asked(&self) -> Option<usize> {
        if !self.ahead || self.slots.len() < 2 {
            return None;
        }
        self.held_slots().into_iter().filter(|s| pc_boundary(s.0, self.tile) < self.asked).max().map(|s| s.1)
    }

    /// Gives position `k` (in tiles), worth `rank`, the slot the verified order picks: an empty
    /// one, or the held one worth least if that is less than the new position. `resume_slot`:
    /// the slot the running request starts from, `same_tile`: the tile that reads it writes `k`.
    fn begin_keep(
        &mut self,
        k: u64,
        rank: u64,
        resume_slot: Option<usize>,
        same_tile: bool,
    ) -> Option<usize> {
        let mut best: Option<(usize, u64, u64)> = None;
        let needed = self.last_asked();
        for (i, s) in self.slots.iter().enumerate().filter(|s| needed != Some(s.0)) {
            let class = pc_victim_class(s.state, resume_slot == Some(i), same_tile);
            let cost = pc_cost(s.rank, self.seq, s.seq);
            let better = match best {
                None => true,
                Some((_, bc, bk)) => pc_victim_better(class, cost, bc, bk),
            };
            if better {
                best = Some((i, class, cost));
            }
        }
        let (i, class, cost) = best?;
        if !pc_class_usable(class) || !pc_may_take(pc_cost(rank, self.seq, self.seq), class, cost) {
            return None;
        }
        debug_assert!(pc_is_free(self.slots[i].state) || pc_readable(self.slots[i].state));
        self.slots[i] = Slot {
            state: pc_begin_write(self.slots[i].state, k),
            rank,
            seq: self.seq,
        };
        Some(i)
    }

    /// The slot for the state behind the last tile of a prefill that was cancelled there, so
    /// that the next request that starts like it goes on from that tile. The positions a request
    /// keeps otherwise all lie near the end of its prompt, and a long prefill cancelled before
    /// them would leave its rows on the device with no state to go on from.
    ///
    /// Call it after `prefill_end`, with nothing in flight; copy the state into the slot, wait
    /// for the copy, and report it with `tiles_done`. `None`: that position is held already, it
    /// is not the end of a whole tile, or everything held is worth more.
    ///
    /// The reuse rule asks for a shared row past the position (an MTP head reads the token
    /// behind each row), so the row the prompt goes on with is held with the others.
    // TODO(rusty-bends-overhaul): the slot is written while no request reads a slot, so
    // `pc_victim_class` is asked without a resume slot; the one row held past the written ones
    // is never resumed at, because a resume position is a slot's.
    pub fn keep_stop(&mut self, prompt: &[i32], images: &[ImageId]) -> Option<usize> {
        let rows = self.held.len() as u64;
        if !self.supported || rows == 0 || !rows.is_multiple_of(self.tile) {
            return None;
        }
        self.extend_held(prompt, images, rows + 1);
        let k = rows / self.tile;
        if self.slots.iter().any(|s| pc_readable(s.state) && pc_slot_tiles(s.state) == k) {
            return None;
        }
        self.begin_keep(k, 0, None, false)
    }

    /// The prefill has finished (synchronised on the device) every tile up to `tiles` whole
    /// tiles of `prompt`: the positions written by those tiles are held from now on, and the
    /// rows up to there are the prompt's.
    pub fn tiles_done(&mut self, prompt: &[i32], images: &[ImageId], tiles: u64) {
        if !self.supported {
            return;
        }
        // which writes are finished is the verified function's decision (`pc_commit_done`)
        for s in &mut self.slots {
            s.state = pc_commit_done(s.state, tiles);
        }
        self.extend_held(prompt, images, pc_boundary(tiles, self.tile));
    }

    fn extend_held(&mut self, prompt: &[i32], images: &[ImageId], rows: u64) {
        let rows = (rows as usize).min(prompt.len());
        if rows > self.held.len() {
            let from = self.held.len();
            self.held.extend_from_slice(&prompt[from..rows]);
            self.held_images = images
                .iter()
                .copied()
                .filter(|im| im.start < rows as u64)
                .collect();
        }
    }

    /// A position the plan keeps in `slot` that the prefill went past without writing it (an
    /// engine whose prompt parts end only on some tile boundaries): that slot alone is dropped,
    /// and the plan's other positions are still written and committed by `tiles_done`.
    // TODO(rusty-bends-overhaul): a slot whose write was begun and never ran is never readable,
    // and dropping it changes no other slot.
    pub fn skip_capture(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.state = pc_abort(s.state);
        }
    }

    /// The slots `plan` may write to: empty ones, then its own.
    pub fn may_write(&self, plan: &Plan) -> Vec<usize> {
        let empty = (0..self.slots.len()).filter(|&i| self.slots[i].state == PcSlot::PcEmpty);
        empty.chain(plan.captures.iter().map(|c| c.1)).collect()
    }

    /// Writes as few of the slots that are `needed` still as `plan` allows: a position it keeps goes to an
    /// empty slot that is not, and one that cannot is given up, unless it is the last of them, one the
    /// user named, or one of the first `more`.
    // TODO(rusty-bends-overhaul): the last position stays in the plan, no two positions share a slot, and
    // no slot that holds a position is taken.
    pub fn spare_slots(&mut self, plan: &mut Plan, needed: impl Fn(usize) -> bool, mut more: u64) {
        let mut free = self.may_write(plan);
        let slots = &mut self.slots;
        // The slots it may write: those of its own that are not needed, then empty ones. The last position
        // has the first choice, and the one the user named the second.
        let named = self.keep_at / self.tile.max(1);
        let last = plan.captures.iter().map(|c| c.0).max();
        let own: Vec<(usize, Slot)> = plan.captures.iter().map(|c| (c.1, slots[c.1])).collect();
        free.retain(|&i| !needed(i));
        let mut rest: Vec<usize> = own.iter().map(|c| c.0).filter(|&i| needed(i)).collect();
        own.iter().for_each(|c| slots[c.0].state = PcSlot::PcEmpty);
        let mut order: Vec<usize> = (0..own.len()).collect();
        order.sort_by_key(|&i| (Some(plan.captures[i].0) != last, plan.captures[i].0 != named, i));
        let mut place = vec![None; own.len()];
        for i in order {
            let k = plan.captures[i].0;
            let must = Some(k) == last || k == named;
            place[i] = free.pop().or_else(|| if must || more > 0 { more -= u64::from(!must); rest.pop() } else { None });
        }
        let mut i = 0;
        plan.captures.retain_mut(|c| {
            i += 1;
            let to = place[i - 1];
            if let Some(to) = to {
                slots[to] = own[i - 1].1;
                c.1 = to;
            }
            to.is_some()
        });
    }

    /// The prefill ended with `rows` rows of `prompt` written (all of it, or the whole tiles a
    /// cancelled prefill finished): positions whose tile did not finish are dropped.
    pub fn prefill_end(&mut self, prompt: &[i32], images: &[ImageId], rows: u64) {
        if !self.supported {
            return;
        }
        for s in &mut self.slots {
            s.state = pc_abort(s.state);
        }
        self.extend_held(prompt, images, rows);
    }

    /// The request ended. `ok`: without an error. `written_end`: one past the last row it may
    /// have written (prompt, generated tokens and the step slack). Nothing that only requests with
    /// `cache_prompt: false` read is held behind it: no later request goes on from those rows.
    // TODO(rusty-bends-overhaul): behind it every held token, image and position is one [`Self::open`]
    // gives.
    pub fn request_end(&mut self, ok: bool, written_end: u64) {
        if !self.supported {
            return;
        }
        if !ok {
            self.clear();
            return;
        }
        for s in &mut self.slots {
            s.state = pc_abort(s.state);
        }
        if self.ahead {
            self.stats.ahead_rows += (self.held.len() as u64).min(written_end).saturating_sub(self.cur_resume);
        }
        // (nothing is tracked on an engine without a ring: `pc_ring_after`)
        self.ring_from =
            pc_ring_after(self.ring_from, self.cur_resume, written_end, self.ctx_rows);
        if self.open >= self.held.len() as u64 {
            return;
        }
        if self.ctx_rows > 0 || self.open == 0 {
            // (the drafter's rings are at the end of the prompt that goes)
            return self.clear();
        }
        for s in &mut self.slots {
            s.state = pc_retain(s.state, self.open - 1, self.tile);
        }
        self.held.truncate(self.open as usize);
        self.held_images.retain(|im| im.start < self.open);
    }

    // ---- what the host-RAM tier reads and writes (`engine/host_tier.rs`) ----

    pub fn tile(&self) -> u64 {
        self.tile
    }

    /// The prompt whose prefill wrote the K/V rows now on the device, and its image runs.
    pub fn held(&self) -> (&[i32], &[ImageId]) {
        (&self.held, &self.held_images)
    }

    /// The running request has ended, or ends now, before anyone saw scores behind the rows it read (it was
    /// cancelled in its prompt). They stay on the card for the request that asks again, whose scores tell of
    /// them, and go nowhere else: a value among them that is not finite would come back with them after the
    /// model has loaded again.
    // TODO(rusty-bends-overhaul): no row leaves the card, for host memory, a file or a parking slot, before a
    // request that read it or went on from it had finite scores.
    pub(crate) fn unscored(&mut self) {
        self.cancelled();
        self.scored = self.scored.min(self.vouched);
    }

    /// A request was cancelled, in its prompt or its reply: nobody may have seen the scores of its last step.
    pub(crate) fn cancelled(&mut self) {
        self.doubt = true;
    }

    /// The running request goes on from rows of another place, where scores vouch for the first `rows` of them.
    pub(crate) fn vouch_at_most(&mut self, rows: u64) {
        self.vouched = self.vouched.min(rows);
    }

    /// First row of the held prompt that no scores vouch for (`u64::MAX`: there is none). `fresh`: the scores
    /// of the last request are still to come.
    pub(crate) fn scored_rows(&self, fresh: bool) -> u64 {
        if fresh { self.vouched } else { self.scored }
    }

    /// Whether some request since the load was cancelled: it may have left what a later one stumbles over.
    pub(crate) fn doubt(&self) -> bool {
        self.doubt
    }

    /// The part of the held prompt that may be copied off the card, to host memory or a file, and its
    /// kept positions ([`Self::held_slots`]): nothing that only requests with `cache_prompt: false` read,
    /// that was only read ahead, or behind which nobody saw scores ([`Self::unscored`]).
    // TODO(rusty-bends-overhaul): each of its tokens is one of a request that allowed reuse, at the same
    // place behind the same tokens and images, and each position lies before the last of them.
    pub fn open(&self) -> (&[i32], &[ImageId], Vec<(u64, usize)>) {
        self.up_to(self.open.min(self.asked).min(self.scored))
    }

    /// The part of the held prompt some request brought, as [`Self::open`] gives it: what was only read
    /// ahead is not worth another prompt's place off the card, and what no scores vouch for has none.
    // TODO(rusty-bends-overhaul): without a prompt read ahead or cancelled it is the whole held prompt.
    pub fn asked(&self) -> (&[i32], &[ImageId], Vec<(u64, usize)>) {
        match self.asked.min(self.scored) {
            u64::MAX => (&self.held, &self.held_images, self.held_slots()),
            rows => self.up_to(rows),
        }
    }

    fn up_to(&self, rows: u64) -> (&[i32], &[ImageId], Vec<(u64, usize)>) {
        let tokens = &self.held[..self.held.len().min(usize::try_from(rows).unwrap_or(usize::MAX))];
        let images = &self.held_images[..self.held_images.partition_point(|im| im.start < rows)];
        let slots = self.held_slots().into_iter().filter(|s| pc_boundary(s.0, self.tile) < tokens.len() as u64);
        (tokens, images, slots.collect())
    }

    /// Rows up to `rows` are ones a request brought, and those behind them were only read ahead: they came
    /// from another lane that says so.
    pub(crate) fn asked_up_to(&mut self, rows: u64) {
        self.asked = rows;
    }

    /// Forgets the rows that were only read ahead, for a request that may not go on from them
    /// ([`Reuse::Asked`]). Call it before anything is planned for that request.
    // TODO(rusty-bends-overhaul): what is left is what [`Self::asked`] gave, and nothing of it was only
    // read ahead.
    pub(crate) fn drop_ahead(&mut self) {
        let rows = std::mem::replace(&mut self.asked, u64::MAX);
        if rows == u64::MAX {
            return;
        }
        for s in &mut self.slots {
            if !pc_readable(s.state) || pc_boundary(pc_slot_tiles(s.state), self.tile) >= rows {
                s.state = PcSlot::PcEmpty;
            }
        }
        self.held.truncate(usize::try_from(rows).unwrap_or(usize::MAX));
        self.held_images.retain(|im| im.start < rows);
    }

    /// First row of the held prompt that was only read ahead (`u64::MAX`: none was).
    pub(crate) fn asked_rows(&self) -> u64 {
        self.asked
    }

    /// The request planned last reads ahead ([`Reuse::Ahead`]).
    pub fn reads_ahead(&self) -> bool {
        self.ahead
    }

    /// Kept positions as `(whole tiles, slot)`, ascending.
    pub fn held_slots(&self) -> Vec<(u64, usize)> {
        let mut v: Vec<(u64, usize)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| pc_readable(s.state))
            .map(|(i, s)| (pc_slot_tiles(s.state), i))
            .collect();
        v.sort_unstable();
        v
    }

    /// Rows up to the last kept position (0: none is kept).
    pub fn kept_rows(&self) -> u64 {
        self.held_slots()
            .last()
            .map_or(0, |&(t, _)| pc_boundary(t, self.tile))
    }

    pub fn slot_count(&self) -> u64 {
        self.slots.len() as u64
    }

    /// First position whose drafter context row is valid.
    pub fn ring_from(&self) -> u64 {
        self.ring_from
    }

    /// Rows of the drafter's context caches (0: no drafter that keeps context rows).
    pub fn ctx_rows(&self) -> u64 {
        self.ctx_rows
    }

    /// The device rows `lo..hi` now hold those of `tokens`, a prompt of which more may follow: the table
    /// describes what the device has of it from its first row on without a gap. Kept positions stay as
    /// in [`Self::adopt_restored`]. No drafter ring belongs to it.
    // (with a gap the held rows end with a tile, so that a step of several rows behind them, which
    // other lanes make, ends inside the tile in front of `lo`)
    // TODO(rusty-bends-overhaul): every held token is that of the row on the device, no position past
    // the rows both prompts share is readable, and no row of the tile behind the held ones is one of
    // `lo..hi`.
    pub fn rows_brought(&mut self, tokens: &[i32], images: &[ImageId], (lo, hi): (u64, u64)) {
        let (_, cap) = shared_rows(tokens, images, &self.held, &self.held_images);
        self.open = self.open.min(cap);
        self.asked = u64::MAX;
        // (what came is sound; the rows both prompts share may still be those that lay there)
        if self.scored >= cap {
            self.scored = u64::MAX;
        }
        for s in &mut self.slots {
            s.state = pc_retain(s.state, cap, self.tile);
        }
        let rows = if lo <= cap { hi.max(cap) } else { cap / self.tile * self.tile }.min(tokens.len() as u64);
        self.held = tokens[..rows as usize].to_vec();
        self.held_images = images.iter().copied().filter(|im| im.start < rows).collect();
        self.ring_from = rows;
        self.cur_resume = 0;
    }

    /// Rows of `prompt` are about to be written on the device from its first one on, and nobody knows yet
    /// how many: the table now describes only what is also the start of `prompt`. The kept positions of
    /// that part stay, and a request goes on from them whether those rows come or not.
    // TODO(rusty-bends-overhaul): behind it every held token is one of `prompt` at its place, and what a
    // plan for `prompt` resumes from is what it would have been without it.
    pub fn rows_of(&mut self, prompt: &[i32], images: &[ImageId]) {
        let (_, cap) = shared_rows(prompt, images, &self.held, &self.held_images);
        if cap >= self.held.len() as u64 {
            return;
        }
        self.open = self.open.min(cap);
        for s in &mut self.slots {
            s.state = pc_retain(s.state, cap, self.tile);
        }
        self.held.truncate(cap as usize);
        self.held_images.retain(|im| im.start < cap);
    }

    /// The device rows `[0, tokens.len())` are about to be replaced by a copy of the rows of
    /// `tokens` (a prompt kept in host memory): the table now describes that prompt. Kept
    /// positions stay where the old held prompt and the restored one are the same up to them
    /// (their state is the state of the same rows); every other one is dropped. Returns the
    /// slot the state after `tiles` whole tiles is to be copied into, in the middle of a write
    /// until [`Self::restore_done`] (`None`: a slot already holds that state, or the table
    /// has no slot for it).
    pub fn adopt_restored(
        &mut self,
        tokens: &[i32],
        images: &[ImageId],
        tiles: u64,
        ring_from: u64,
    ) -> Option<usize> {
        if !self.supported {
            return None;
        }
        let (_, cap) = shared_rows(tokens, images, &self.held, &self.held_images);
        self.open = self.open.min(cap);
        self.asked = u64::MAX;
        // (what came is sound; the rows both prompts share may still be those that lay there)
        if self.scored >= cap {
            self.scored = u64::MAX;
        }
        for s in &mut self.slots {
            s.state = pc_retain(s.state, cap, self.tile);
        }
        self.held = tokens.to_vec();
        self.held_images = images.to_vec();
        self.ring_from = ring_from;
        self.cur_resume = 0;
        if self
            .slots
            .iter()
            .any(|s| pc_readable(s.state) && pc_slot_tiles(s.state) == tiles)
        {
            return None;
        }
        // the slot for the restored state: the verified order of the device tier (a free slot
        // first, then the held position worth least); no slot is read by a tile now
        let mut best: Option<(usize, u64, u64)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            let class = pc_victim_class(s.state, false, false);
            let cost = pc_cost(s.rank, self.seq, s.seq);
            let better = match best {
                None => true,
                Some((_, bc, bk)) => pc_victim_better(class, cost, bc, bk),
            };
            if better {
                best = Some((i, class, cost));
            }
        }
        let (i, class, _) = best?;
        if !pc_class_usable(class) {
            return None;
        }
        self.slots[i] = Slot {
            state: pc_begin_write(self.slots[i].state, tiles),
            rank: 0,
            seq: self.seq,
        };
        Some(i)
    }

    /// The copy into the slots [`Self::adopt_restored`] began has ended. `done_tiles`: the whole
    /// tiles whose rows and state are complete on the device (0 after a copy that failed). A
    /// slot whose state is not complete holds nothing.
    pub fn restore_done(&mut self, done_tiles: u64) {
        for s in &mut self.slots {
            s.state = pc_abort(pc_commit_done(s.state, done_tiles));
        }
    }
}

/// Device addresses of one slot: `(recurrent state, conv state)` per Gated DeltaNet layer.
pub(super) type SlotAddrs = BTreeMap<usize, (u64, u64)>;

/// State buffers of one prefill tile of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct StateIo {
    pub s_in: u64,
    pub s_out: u64,
    pub cs_in: u64,
    pub cs_out: u64,
}

/// The state buffers of layer `l` for the tile that starts after `tile_idx` whole tiles, whose
/// ping-pong buffers are `st.s[parity]` (in) and `st.s[1 - parity]` (out): a tile that starts at
/// a kept position reads the slot, a tile that ends at one writes the slot.
pub(super) fn state_io(
    st: &GdnLayerState,
    slots: &[SlotAddrs],
    plan: &Plan,
    tile: u64,
    l: usize,
    tile_idx: u64,
    parity: usize,
) -> Result<StateIo, String> {
    let mut io = StateIo {
        s_in: st.s[parity],
        s_out: st.s[1 - parity],
        cs_in: st.cs[parity],
        cs_out: st.cs[1 - parity],
    };
    let of = |slot: usize| -> Result<(u64, u64), String> {
        slots
            .get(slot)
            .and_then(|m| m.get(&l))
            .copied()
            .ok_or_else(|| format!("prefix cache: slot {slot} has no state buffer for layer {l}"))
    };
    let resume_tiles = plan.resume / tile.max(1);
    // which tile reads the resume slot is the verified function's decision
    let src = if pc_reads_resume_slot(tile_idx, resume_tiles, plan.resume) {
        plan.resume_slot
    } else {
        plan.capture_at(tile_idx)
    };
    if let Some(slot) = src {
        (io.s_in, io.cs_in) = of(slot)?;
    }
    if let Some(slot) = plan.capture_at(tile_idx + 1) {
        (io.s_out, io.cs_out) = of(slot)?;
    }
    if io.s_in == io.s_out || io.cs_in == io.cs_out {
        return Err(format!(
            "prefix cache: tile {tile_idx} of layer {l} would read and write one state buffer"
        ));
    }
    Ok(io)
}

/// The image runs of a request as the table compares them.
pub(in crate::engine) fn image_ids<'a>(
    images: impl IntoIterator<Item = &'a crate::vision::PreparedImage>,
    layout: &crate::vision::PromptLayout,
) -> Vec<ImageId> {
    images
        .into_iter()
        .zip(&layout.spans)
        .map(|(img, span)| ImageId {
            start: span.start as u64,
            len: span.len as u64,
            rows: span.rows as u64,
            cols: span.cols as u64,
            pixels: pixel_digest(&img.pixels, (img.grid_h, img.grid_w)),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: u64 = 512;

    fn cache(slots: u64) -> PrefixCache {
        PrefixCache::new(T, slots, 1, true, 0)
    }

    fn prompt(n: usize, salt: i32) -> Vec<i32> {
        (0..n as i32).map(|i| i.wrapping_mul(31) ^ salt).collect()
    }

    /// Runs a whole request on the table: plan, every tile, the end.
    fn run(c: &mut PrefixCache, p: &[i32], images: &[ImageId], wanted: bool) -> Plan {
        let plan = c.plan(p, images, wanted, false);
        c.tiles_done(p, images, p.len() as u64 / T);
        c.prefill_end(p, images, p.len() as u64);
        c.request_end(true, p.len() as u64 + 600);
        plan
    }

    #[test]
    fn the_counters_of_a_workers_store_arrive_as_they_were_sent() {
        use crate::engine::qwen3::host_tier::{Rates, Tier, TierFacts, TierReport};
        let c = crate::cache_ram::CacheStats {
            budget_bytes: 1, held_bytes: 2, entries: 3, held_rows: 4, held_states: 5, saves: 6, save_bytes: 7, save_s: 8.5,
            restores: 9, restore_bytes: 10, restore_s: 11.5, evictions: 12, refused: 13, yielded: 14, dropped_states: 31,
        };
        let last = TierReport { tier: Tier::Host, restore_ms: 15.5, restore_bytes: 16, restore_rows: 17, save_ms: 18.5, save_bytes: 19 };
        let f = TierFacts { rates: Rates { to_host: 20, to_device: 21, prefill_rows: 22 }, bytes_per_row: 23, bytes_per_state: 24, ring_bytes: 25, last };
        let stats = PrefixStats { slots: 26, last_lcp: 27, tile: 32, ahead_rows: 33, host: Some(HostStats::new(&c, &f)), files: Some(FileStats { saved: 28, saved_bytes: 29, skipped: 30 }), ..Default::default() };
        let back = PrefixStats::of_words(stats.words());
        assert_eq!(back, stats);
        assert_eq!(back.host.unwrap().get(), (c, f));
        assert_eq!(back.tier(), Some(last));
        let read = HostStats::new(&c, &TierFacts { last: TierReport::default(), ..f });
        assert!(read != HostStats::new(&c, &f) && read.with_last(back.host) == HostStats::new(&c, &f) && read.with_last(None) == read);
        let none = PrefixStats { slots: 26, ..Default::default() };
        assert_eq!(PrefixStats::of_words(none.words()), none);
    }

    /// A request that may not go on from rows read ahead ([`Reuse::Asked`]) finds the held prompt as the
    /// last request left it.
    #[test]
    fn rows_read_ahead_can_be_forgotten() {
        let chat = prompt(5_000, 1);
        for (shared, slots) in [(4_990, 4), (4_990, 2), (4_608, 4), (3_000, 4)] {
            let opening = [&chat[..shared], &prompt(3_000, 2)[..]].concat();
            let next = [&opening[..], &prompt(200, 3)].concat();
            let ran = || {
                let mut c = cache(slots);
                run(&mut c, &chat, &[], true);
                let had = c.peek(&next, &[], true, false).resume;
                c.drop_ahead();
                assert_eq!(c.held().0, &chat[..], "nothing was read ahead");
                c.plan(&opening, &[], Reuse::Ahead, false);
                c.tiles_done(&opening, &[], opening.len() as u64 / T);
                c.prefill_end(&opening, &[], opening.len() as u64);
                c.request_end(true, opening.len() as u64);
                (c, had)
            };
            let (mut c, had) = ran();
            assert!(c.peek(&next, &[], true, false).resume > had);
            let asked = { let a = c.asked(); (a.0.to_vec(), a.2) };
            c.drop_ahead();
            assert_eq!((c.held().0, c.held_slots(), c.asked_rows()), (&asked.0[..], asked.1, u64::MAX));
            let plan = c.plan(&next, &[], Reuse::Asked, false);
            assert!(plan.resume <= shared as u64 && plan.stops == 0, "{shared}: {}", plan.resume);
            // (the plan drops them itself where nobody did)
            assert_eq!(ran().0.plan(&next, &[], Reuse::Asked, false), plan);
            // (with one slot more than the read needed the chat's last position is still there)
            assert!(plan.resume == had || shared == 4_608, "{shared}: {} instead of {had}", plan.resume);
        }
    }

    /// What is read ahead stays for the request it is meant for, and is nothing to copy off the card until
    /// one brings it. The counters of requests leave it out.
    #[test]
    fn rows_read_ahead_are_no_requests_before_one_brings_them() {
        let all = [Reuse::Not, Reuse::Keep, Reuse::Ahead, Reuse::Asked];
        assert_eq!(all.map(|r| Reuse::of_word(r.word())), all.map(Some));
        assert_eq!(all.map(|r| (r.wanted(), r.keeps())), [(false, false), (true, true), (true, false), (true, true)]);
        assert_eq!(Reuse::of_word(4), None);
        assert_eq!([true, false].map(|ok| Reuse::Ahead.only_if(ok)), [Reuse::Ahead, Reuse::Not]);
        let chat = prompt(5_000, 1);
        // (the template sends the end of the last prompt back in another form)
        let opening = [&chat[..4_990], &prompt(3_000, 2)[..]].concat();
        let next = [&opening[..], &prompt(200, 3)].concat();
        for (read, slots) in [(7_990u64, 4), (6_144, 4), (5_120, 4), (4_700, 4), (7_990, 2), (6_144, 2)] {
            let mut c = cache(slots);
            // (whole tiles, but at the end)
            let there = if read == 7_990 { read } else { read / T * T };
            assert_eq!(run(&mut c, &chat, &[], true).stops, 0);
            let (before, asked) = (c.stats(), [c.open(), c.asked()].map(|a| (a.0.to_vec(), a.2)));
            assert_eq!(asked[0], asked[1]);
            let plan = c.plan(&opening, &[], Reuse::Ahead, false);
            assert_eq!((plan.resume, plan.stops, c.reads_ahead()), (9 * 512, AHEAD_BLOCK, true));
            // (a request came when `read` rows were there)
            c.tiles_done(&opening, &[], read / T);
            if read == 7_990 {
                c.prefill_end(&opening, &[], read);
            }
            c.request_end(true, read);
            let now = c.stats();
            assert_eq!((now.requests, now.hits, now.reused_rows, now.ahead_rows), (before.requests, before.hits, before.reused_rows, there - 9 * 512));
            for (tokens, _, slots) in [c.open(), c.asked()] {
                assert_eq!(tokens, &chat[..4_990.min(tokens.len())], "{read}");
                assert!(tokens.len() >= 9 * 512 && slots.iter().all(|s| s.0 <= 9), "{read}: {slots:?}");
                // (the chat's last position stays)
                assert!(tokens.len() == 9 * 512 || slots.iter().any(|s| s.0 == 9), "{read}: {slots:?}");
            }
            // read again up to the end, from the last position in front of the last row there, then the request
            let last = c.held_slots().iter().map(|k| k.0 * T).filter(|&k| k < there).max().or(Some(0));
            let plan = c.plan(&opening, &[], Reuse::Ahead, false);
            assert_eq!(Some(plan.resume), last, "{read}");
            assert!(there < 7_990 || plan.resume == 15 * T);
            c.tiles_done(&opening, &[], 7_990 / T);
            c.prefill_end(&opening, &[], 7_990);
            c.request_end(true, 7_990);
            let plan = run(&mut c, &next, &[], true);
            assert_eq!((plan.resume, plan.stops, c.reads_ahead()), (15 * 512, 0, false));
            assert_eq!((c.open().0, c.asked().0), (&next[..], &next[..]));
            assert_eq!(c.stats().requests, before.requests + 1);
        }
    }

    /// A request that would write over positions still to be saved takes the free slots first, and of the
    /// others only its last position and as many as are saved quickly.
    #[test]
    fn a_plan_spares_the_slots_that_are_needed_still() {
        let (old, new) = (vec![3; 20_000], vec![4; 9_000]);
        for (needed, more, kept) in [(0..0, 0, 4), (0..4, 0, 1), (0..4, 2, 3), (0..4, 9, 4), (0..3, 0, 1), (1..3, 0, 2)] {
            let mut t = PrefixCache::new(64, 4, 1, true, 0);
            t.plan(&old, &[], true, false);
            t.tiles_done(&old, &[], old.len() as u64 / 64);
            t.request_end(true, old.len() as u64);
            let mut plan = t.plan(&new, &[], true, false);
            let whole = plan.captures.clone();
            assert_eq!(whole.len(), 4);
            t.spare_slots(&mut plan, |slot| needed.contains(&slot), more);
            assert_eq!(plan.captures.len(), kept, "{needed:?} {more}");
            assert_eq!(plan.captures.iter().map(|c| c.0).max(), whole.iter().map(|c| c.0).max());
            assert!(plan.captures.iter().all(|c| plan.captures.iter().filter(|d| d.1 == c.1).count() == 1));
            t.tiles_done(&new, &[], new.len() as u64 / 64);
            t.request_end(true, new.len() as u64);
            assert_eq!(t.held_boundaries().len(), kept, "only the ones it wrote");
        }
    }

    #[test]
    fn the_position_at_an_images_end_is_kept_and_never_costs_the_one_nearest_the_end() {
        let im = |start, len| ImageId { start, len, rows: 1, cols: len, pixels: [1, 1] };
        // an image that ends in the first tile has no position, one that ends on a tile has it there
        for (len, first) in [(53, None), (54, Some(1)), (55, Some(1)), (118, Some(2))] {
            let mut t = PrefixCache::new(64, 8, 1, true, 0).keep_behind_images();
            let plan = t.plan(&vec![3; 9_000], &[im(10, len)], true, false);
            assert_eq!(plan.captures.iter().map(|c| c.0).min().filter(|&k| k < 5), first, "{len}");
        }
        let prompt = vec![3; 20_000];
        let images = [im(100, 1_000)];
        for slots in 1..=8 {
            let tiles = |t: PrefixCache| {
                let mut t = t;
                t.plan(&prompt, &images, true, false).captures.iter().map(|c| c.0).collect::<Vec<_>>()
            };
            let plain = tiles(PrefixCache::new(64, slots, 1, true, 0));
            let mut want = plain.clone();
            want.insert(1, 17);
            want.truncate(slots as usize);
            assert!(!plain.contains(&17));
            assert_eq!(tiles(PrefixCache::new(64, slots, 1, true, 0).keep_behind_images()), want);
        }
        // later turns of the chat keep it while their own positions come and go
        let mut t = PrefixCache::new(64, 8, 1, true, 0).keep_behind_images();
        for turn in 1..30 {
            let prompt = vec![3; 20_000 + 700 * turn];
            let plan = t.plan(&prompt, &images, true, false);
            assert!(turn == 1 || plan.resume > 1_100 && plan.captures.iter().all(|c| c.0 != 17));
            t.tiles_done(&prompt, &images, prompt.len() as u64 / 64);
            t.prefill_end(&prompt, &images, prompt.len() as u64);
            t.request_end(true, prompt.len() as u64);
            assert!(t.held_boundaries().contains(&(17 * 64)), "turn {turn}");
        }
    }

    /// Positions well behind the prompt's end fall on multiples of the wide block, those nearest it
    /// stay, and a growing chat goes on from its last position as before.
    #[test]
    fn positions_far_behind_the_end_fall_on_whole_wide_blocks() {
        for wide in [1, 2, 4, 8] {
            for anchor in 0..200 {
                assert_eq!(wide_position(anchor, anchor, wide), anchor);
                for k in 0..anchor {
                    let at = wide_position(k, anchor, wide);
                    assert!(at <= k && k - at < wide && at <= wide_position(k + 1, anchor, wide));
                    assert!(if anchor - k < wide.div_ceil(2) { at == k } else { at % wide == 0 });
                }
            }
        }
        let table = |wide| PrefixCache::new(64, 8, 1, true, 0).wide_blocks(wide);
        let at = |wide, n: usize| table(wide).plan(&vec![3; n], &[], true, false).captures.iter().map(|c| c.0).collect::<Vec<_>>();
        assert_eq!(at(1, 1_280), [19, 18, 16, 12, 4]);
        // (12 moves to 8, and 4 to row 0, which is no position)
        assert_eq!(at(8, 1_280), [19, 18, 16, 8]);
        assert_eq!(at(8, 29_538), [461, 460, 458, 448, 440, 424, 392, 328]);
        let mut t = table(8);
        for turn in 1..40 {
            let prompt = vec![3; 5_000 + 330 * turn];
            let plan = t.plan(&prompt, &[], true, false);
            let last = pc_anchor_tiles(prompt.len() as u64 - 330, 64) * 64;
            assert_eq!(plan.resume, if turn == 1 { 0 } else { last }, "turn {turn}");
            t.tiles_done(&prompt, &[], prompt.len() as u64 / 64);
            t.prefill_end(&prompt, &[], prompt.len() as u64);
            t.request_end(true, prompt.len() as u64);
        }
    }

    /// A lane fork (`lanes_rt::fork_prompt`) adopts the copied rows and plans with the rows the
    /// prompt shares with the source lane's whole held prompt: the request resumes at the copied
    /// rows. Shared rows taken against the copied rows alone end where they do, and the resume
    /// rule (a shared row past the resume point) then resumes nowhere.
    #[test]
    fn a_fork_resumes_at_the_copied_rows_with_the_whole_source_prompt_shared() {
        let src = prompt(3000, 9);
        let (tiles, rows) = (5u64, 5 * T);
        let fork = |shared: (u64, u64)| {
            let mut c = cache(4);
            assert!(c.adopt_restored(&src[..rows as usize], &[], tiles, 0).is_some());
            c.restore_done(tiles);
            c.plan_from(&src, &[], true, false, Some(shared)).resume
        };
        assert_eq!(fork(shared_rows(&src, &[], &src, &[])), rows);
        assert_eq!(fork(shared_rows(&src, &[], &src[..rows as usize], &[])), 0);
    }

    /// A file broke off while its rows were written over those on the card: the request goes on from the
    /// row it would have without the file, also from one host memory brought back just before, and no
    /// position of the prompt before is left past what both share.
    #[test]
    fn a_file_that_breaks_off_costs_no_row_the_card_holds() {
        let new = prompt(6000, 9);
        for shared in [0, 700, 2 * T as usize, 2 * T as usize + 1, 2600, 3000] {
            let old = [&new[..shared], &prompt(3000 - shared, 77)].concat();
            let mut c = cache(8);
            run(&mut c, &old, &[], true);
            let own = c.peek(&new, &[], true, false).resume;
            // (positions are kept behind 2, 4 and 5 tiles)
            assert_eq!(own > 0, shared as u64 > 2 * T, "{shared}");
            c.rows_of(&new, &[]);
            assert_eq!(c.held().0, &new[..shared], "{shared}");
            assert_eq!(c.peek(&old, &[], true, false).resume, own, "{shared}");
            let plan = c.plan(&new, &[], true, false);
            assert_eq!((plan.resume, plan.lcp), (own, shared as u64), "{shared}");
        }
        let mut c = cache(4);
        assert!(c.adopt_restored(&new[..2 * T as usize], &[], 2, 0).is_some());
        c.restore_done(2);
        c.rows_of(&new, &[]);
        assert_eq!(c.plan_from(&new, &[], true, false, Some((2 * T + 1, 2 * T + 1))).resume, 2 * T);
    }

    #[test]
    fn a_first_request_is_cold_and_keeps_a_ladder_behind_its_prompt_end() {
        let mut c = cache(8);
        let p = prompt(8 * 512 + 100, 0);
        let plan = run(&mut c, &p, &[], true);
        assert_eq!(plan.resume, 0);
        assert_eq!(plan.resume_slot, None);
        // anchor: the last tile end the guard leaves (8 tiles), then 1, 3 and 7 tiles back
        assert_eq!(c.held_boundaries(), vec![512, 2560, 3584, 4096]);
        assert!(plan.captures.iter().all(|&(k, _)| k * T < p.len() as u64));
    }

    /// Cancels a request for `p` after `tiles` tiles, with the state there kept or not.
    fn cancel(c: &mut PrefixCache, p: &[i32], tiles: u64, keep: bool) -> Option<usize> {
        c.plan(p, &[], true, false);
        c.tiles_done(p, &[], tiles);
        c.prefill_end(p, &[], tiles * T);
        let slot = if keep { c.keep_stop(p, &[]) } else { None };
        if slot.is_some() {
            c.tiles_done(p, &[], tiles);
        }
        c.request_end(true, tiles * T);
        slot
    }

    #[test]
    fn a_cancelled_prefill_goes_on_from_its_last_tile() {
        let p = prompt(400 * 512 + 100, 0);
        // the ladder of a long prompt starts near its end: a cancel before it leaves nothing
        let mut c = cache(6);
        cancel(&mut c, &p, 200, false);
        assert!(c.held_boundaries().is_empty());
        assert_eq!(c.peek(&p, &[], true, false).resume, 0);
        // with the state at the last tile kept, the same prompt, and any that starts like it,
        // goes on from there
        let mut c = cache(6);
        assert!(cancel(&mut c, &p, 200, true).is_some());
        assert_eq!(c.held_boundaries(), [200 * T]);
        assert_eq!(c.peek(&p, &[], true, false).resume, 200 * T);
        let plan = run(&mut c, &p, &[], true);
        assert_eq!(plan.resume, 200 * T);
        // and the request that went on keeps its own positions near the end
        assert_eq!(*c.held_boundaries().last().unwrap(), 400 * T);
        // a prompt that leaves it before that tile cannot use it
        let mut c = cache(6);
        cancel(&mut c, &p, 200, true);
        let mut q = p.clone();
        q[199 * 512] ^= 1;
        assert_eq!(c.peek(&q, &[], true, false).resume, 0);
    }

    #[test]
    fn a_cancel_takes_the_slot_worth_least() {
        // one slot: the position of the request before gives way
        let p = prompt(20 * 512, 0);
        let mut c = cache(1);
        run(&mut c, &p, &[], true);
        assert_eq!(c.held_boundaries(), [19 * T]);
        let q = prompt(20 * 512, 5);
        assert!(cancel(&mut c, &q, 7, true).is_some());
        assert_eq!(c.held_boundaries(), [7 * T]);
        // cancelled again at the same tile: the only slot was promised to a later position of
        // this request, and is given back
        assert!(cancel(&mut c, &q, 7, true).is_some());
        assert_eq!(c.held_boundaries(), [7 * T]);
        // a full table: the furthest back of the ladder goes, the positions near the end stay
        let mut c = cache(3);
        run(&mut c, &p, &[], true);
        assert_eq!(c.held_boundaries(), [16 * T, 18 * T, 19 * T]);
        let mut longer = p.clone();
        longer.extend(prompt(300 * 512, 8));
        assert!(cancel(&mut c, &longer, 100, true).is_some());
        assert_eq!(*c.held_boundaries().last().unwrap(), 100 * T);
        assert_eq!(c.peek(&longer, &[], true, false).resume, 100 * T);
        // no whole tile, nothing in, or no reuse: nothing to keep
        let mut c = cache(3);
        assert_eq!(c.keep_stop(&p, &[]), None);
        c.plan(&p, &[], true, false);
        c.prefill_end(&p, &[], 3 * T + 8);
        assert_eq!(c.keep_stop(&p, &[]), None);
        assert_eq!(PrefixCache::off().keep_stop(&p, &[]), None);
    }

    /// The rows of a cancelled prompt stay for the next request and leave the card only behind one that had
    /// scores: the ones before them that some request had vouched for may go at any time.
    #[test]
    fn rows_nobody_saw_scores_of_do_not_leave_the_card() {
        let (p, longer) = (prompt(20 * 512, 0), prompt(400 * 512 + 100, 0));
        let gone = |c: &PrefixCache| (c.open().0.len() as u64, c.asked().0.len() as u64);
        let mut c = cache(6);
        cancel(&mut c, &longer, 200, true);
        assert!(!c.doubt() && c.open().0.len() as u64 > 199 * T);
        c.unscored();
        assert!(c.doubt() && gone(&c) == (0, 0) && c.open().2.is_empty());
        assert_eq!(c.peek(&longer, &[], true, false).resume, 200 * T);
        // cancelled again further on, and read to its end by a request that had a token
        cancel(&mut c, &longer, 300, true);
        c.unscored();
        assert_eq!(gone(&c), (0, 0));
        run(&mut c, &longer, &[], true);
        assert_eq!(gone(&c), (longer.len() as u64, longer.len() as u64));
        // behind rows a request had scores of, only those stay sound
        let mut c = cache(6);
        run(&mut c, &p, &[], true);
        cancel(&mut c, &longer, 100, true);
        c.unscored();
        assert_eq!(gone(&c), (19 * T + 1, 19 * T + 1));
        assert_eq!(c.open().2.iter().map(|s| s.0).max(), Some(19));
        // the rows of another place vouch for nothing
        let mut c = cache(6);
        run(&mut c, &p, &[], true);
        c.plan(&longer, &[], true, false);
        c.vouch_at_most(0);
        c.unscored();
        assert_eq!(gone(&c), (0, 0));
        // a saved prompt comes back sound, but for rows of the card it is not copied over
        for (unsound, left) in [(true, 0), (false, 20 * T)] {
            let mut c = cache(6);
            run(&mut c, &p, &[], true);
            if unsound {
                c.plan(&p, &[], false, false);
                c.tiles_done(&p, &[], 10);
                c.prefill_end(&p, &[], 10 * T);
                c.request_end(true, 10 * T);
                c.unscored();
                assert!(c.held().0.len() as u64 == 10 * T && gone(&c) == (0, 0));
            }
            c.adopt_restored(&p, &[], 19, 0);
            c.restore_done(19);
            assert_eq!(c.asked().0.len() as u64, left);
        }
    }

    /// A request that goes on from a kept position and is cancelled before its first tile ends
    /// leaves that position as it found it.
    #[test]
    fn a_cancel_right_after_a_resume_loses_nothing() {
        let p = prompt(400 * 512 + 100, 0);
        let mut c = cache(6);
        cancel(&mut c, &p, 200, true);
        for _ in 0..3 {
            assert_eq!(c.plan(&p, &[], true, false).resume, 200 * T);
            c.prefill_end(&p, &[], 200 * T);
            assert_eq!(c.keep_stop(&p, &[]), None);
            c.request_end(true, 200 * T);
        }
        assert_eq!(c.held_boundaries(), [200 * T]);
        // the same picture behind the position does not stop it, another one does (the rule
        // wants the row behind the position to be the same)
        let img = |px| ImageId { start: 200 * T, len: 64, rows: 8, cols: 8, pixels: [px, 0] };
        let mut c = cache(6);
        c.plan(&p, &[img(1)], true, false);
        c.tiles_done(&p, &[img(1)], 200);
        c.prefill_end(&p, &[img(1)], 200 * T);
        assert!(c.keep_stop(&p, &[img(1)]).is_some());
        c.tiles_done(&p, &[img(1)], 200);
        c.request_end(true, 200 * T);
        assert_eq!(c.peek(&p, &[img(1)], true, false).resume, 200 * T);
        assert_eq!(c.peek(&p, &[img(2)], true, false).resume, 0);
    }

    #[test]
    fn an_appended_turn_resumes_at_the_last_kept_position() {
        let mut c = cache(8);
        let p1 = prompt(3000, 0);
        run(&mut c, &p1, &[], true);
        // the next turn drops the last few rows of the old prompt and appends
        let mut p2 = p1[..2990].to_vec();
        p2.extend(prompt(700, 7));
        let plan = run(&mut c, &p2, &[], true);
        assert_eq!(plan.lcp, 2990);
        assert_eq!(plan.resume, 2560);
        assert!(plan.resume < plan.cap);
        assert_eq!(c.stats().last_reused_rows, 2560);
        assert_eq!(c.stats().hits, 1);
        // the new prompt's own anchor is kept too
        assert!(c.held_boundaries().contains(&3584));
    }

    #[test]
    fn the_same_prompt_again_still_prefills_its_last_rows() {
        let mut c = cache(4);
        let p = prompt(2048, 3);
        run(&mut c, &p, &[], true);
        let plan = run(&mut c, &p, &[], true);
        // never the prompt end, never past the guard
        assert_eq!(plan.resume, 1536);
        assert!(plan.resume < p.len() as u64);
    }

    #[test]
    fn a_prompt_that_differs_early_drops_the_positions_behind_the_difference() {
        let mut c = cache(8);
        let p1 = prompt(6000, 0);
        run(&mut c, &p1, &[], true);
        assert!(c.held_boundaries().contains(&5632));
        let mut p2 = p1[..1500].to_vec();
        p2.extend(prompt(3000, 9));
        let plan = c.plan(&p2, &[], true, false);
        assert_eq!(plan.cap, 1500);
        // 5632 - 7 * 512 = 2048 is past the difference; nothing is held below it
        assert_eq!(plan.resume, 0);
        assert!(c.held_boundaries().iter().all(|&b| b <= 1500));
    }

    #[test]
    fn a_cold_request_does_not_resume_but_keeps_what_it_shares() {
        let mut c = cache(8);
        let p = prompt(3000, 0);
        run(&mut c, &p, &[], true);
        let before = c.held_boundaries();
        let plan = run(&mut c, &p, &[], false);
        assert_eq!(plan.resume, 0);
        assert_eq!(c.held_boundaries(), before);
        assert_eq!(c.stats().hits, 0);
    }

    #[test]
    fn zeroed_rows_and_failed_requests_forget_everything() {
        let mut c = cache(8);
        let p = prompt(3000, 0);
        run(&mut c, &p, &[], true);
        let plan = c.plan(&p, &[], true, true);
        assert_eq!(plan.resume, 0);
        c.tiles_done(&p, &[], 5);
        c.prefill_end(&p, &[], 3000);
        c.request_end(false, 3600);
        assert!(c.held_boundaries().is_empty());
        assert_eq!(c.plan(&p, &[], true, false).resume, 0);
    }

    #[test]
    fn a_cancelled_prefill_keeps_only_the_positions_its_finished_tiles_wrote() {
        let mut c = cache(8);
        let p = prompt(10 * 512 + 50, 0);
        let plan = c.plan(&p, &[], true, false);
        assert!(plan.captures.len() >= 3);
        // cancelled after 4 whole tiles
        c.tiles_done(&p, &[], 4);
        c.prefill_end(&p, &[], 4 * 512);
        c.request_end(true, 4 * 512 + 600);
        assert!(c.held_boundaries().iter().all(|&b| b <= 4 * 512));
        assert_eq!(c.stats().held_rows, 4 * 512);
        // the same prompt again resumes from what was finished
        let again = c.plan(&p, &[], true, false);
        assert!(again.resume > 0 && again.resume <= 4 * 512);
    }

    #[test]
    fn another_picture_at_the_same_place_stops_reuse_before_it() {
        let mut c = cache(8);
        let p = prompt(4000, 0);
        let img = |px: u64| ImageId {
            start: 1100,
            len: 256,
            rows: 16,
            cols: 16,
            pixels: [px, 1],
        };
        run(&mut c, &p, &[img(1)], true);
        // same tokens, same picture: reuse past the image
        let same = c.plan(&p, &[img(1)], true, false);
        assert_eq!(same.cap, 4000);
        assert!(same.resume > 1100 + 256);
        c.tiles_done(&p, &[img(1)], 7);
        c.prefill_end(&p, &[img(1)], 4000);
        c.request_end(true, 4600);
        // same tokens, another picture: reuse stops before its run
        let other = c.plan(&p, &[img(2)], true, false);
        assert_eq!(other.lcp, 4000);
        assert_eq!(other.cap, 1100);
        assert!(other.resume <= 1100);
        // a prompt that lost the picture (text there instead) cannot pass its start either
        let mut c2 = cache(8);
        run(&mut c2, &p, &[img(1)], true);
        assert_eq!(c2.plan(&p, &[], true, false).cap, 1100);
    }

    #[test]
    fn slots_go_to_free_places_first_and_then_to_the_least_valuable_position() {
        let mut c = cache(2);
        let p1 = prompt(5 * 512 + 100, 0);
        run(&mut c, &p1, &[], true);
        // two slots: the anchor (5 tiles) and one tile behind it
        assert_eq!(c.held_boundaries(), vec![2048, 2560]);
        // an appended turn resumes at 2560 and keeps its own anchor in the other slot
        let mut p2 = p1.clone();
        p2.extend(prompt(1500, 5));
        let plan = run(&mut c, &p2, &[], true);
        assert_eq!(plan.resume, 2560);
        assert_eq!(c.held_boundaries(), vec![2560, 4096]);
    }

    #[test]
    fn one_slot_moves_forward_but_never_in_the_tile_that_reads_it() {
        let mut c = cache(1);
        let p1 = prompt(2 * 512 + 100, 0);
        run(&mut c, &p1, &[], true);
        assert_eq!(c.held_boundaries(), vec![1024]);
        // one tile further: the tile that would write the slot is the one that reads it
        let mut p2 = p1.clone();
        p2.extend(prompt(512, 5));
        let plan = run(&mut c, &p2, &[], true);
        assert_eq!(plan.resume, 1024);
        assert!(plan.captures.is_empty());
        assert_eq!(c.held_boundaries(), vec![1024]);
        // two tiles further: a later tile writes it
        let mut p3 = p2.clone();
        p3.extend(prompt(1024, 6));
        let plan = run(&mut c, &p3, &[], true);
        assert_eq!(plan.resume, 1024);
        assert_eq!(plan.captures.len(), 1);
        assert_eq!(c.held_boundaries(), vec![2560]);
    }

    #[test]
    fn state_buffers_follow_the_plan() {
        let st = GdnLayerState {
            s: [100, 200],
            s_bytes: 1,
            cs: [300, 400],
            cs_bytes: 1,
        };
        let slots: Vec<SlotAddrs> = (0..3u64)
            .map(|i| BTreeMap::from([(0usize, (1000 + i, 2000 + i))]))
            .collect();
        let plan = Plan {
            resume: 2 * T,
            resume_slot: Some(1),
            captures: vec![(4, 0), (5, 2)],
            ..Plan::default()
        };
        let io = |tile_idx: u64, parity: usize| state_io(&st, &slots, &plan, T, 0, tile_idx, parity).unwrap();
        // the first tile reads the resume slot and writes the ping-pong buffer
        assert_eq!(io(2, 0), StateIo { s_in: 1001, s_out: 200, cs_in: 2001, cs_out: 400 });
        // the tile that ends at a kept position writes its slot
        assert_eq!(io(3, 1), StateIo { s_in: 200, s_out: 1000, cs_in: 400, cs_out: 2000 });
        // the next one reads that slot and writes the next kept position
        assert_eq!(io(4, 0), StateIo { s_in: 1000, s_out: 1002, cs_in: 2000, cs_out: 2002 });
        // and the one after it is back on the ping-pong buffers
        assert_eq!(io(5, 1), StateIo { s_in: 1002, s_out: 100, cs_in: 2002, cs_out: 300 });
        assert_eq!(io(6, 0), StateIo { s_in: 100, s_out: 200, cs_in: 300, cs_out: 400 });
        // a cold plan binds what the loop always bound
        let cold = Plan::default();
        assert_eq!(
            state_io(&st, &slots, &cold, T, 0, 0, 0).unwrap(),
            StateIo { s_in: 100, s_out: 200, cs_in: 300, cs_out: 400 }
        );
    }

    #[test]
    fn the_ring_bound_follows_what_a_request_overwrote() {
        // a ring of 8960 rows (window 8192)
        let mut c = PrefixCache::new(T, 8, 1, true, 8960);
        let p1 = prompt(20_000, 0);
        let plan = c.plan(&p1, &[], true, false);
        assert_eq!(plan.ring_flo, 0);
        c.tiles_done(&p1, &[], 39);
        c.prefill_end(&p1, &[], 20_000);
        // 3000 generated tokens: rows up to 23_000 + slack were written
        c.request_end(true, 23_512);
        // an appended turn: everything below 23_512 - 8960 was overwritten
        let mut p2 = p1.clone();
        p2.extend(prompt(400, 4));
        let plan = c.plan(&p2, &[], true, false);
        assert!(plan.resume > 0);
        assert_eq!(plan.ring_flo, 23_512 - 8960);
        // a cold request reads from 0 again: its prefill writes every row
        let cold = c.plan(&prompt(9000, 8), &[], true, false);
        assert_eq!((cold.resume, cold.ring_flo), (0, 0));
    }

    #[test]
    fn pixel_digests_tell_pictures_and_grids_apart() {
        let a: Vec<u16> = (0..4096u32).map(|i| (i * 7) as u16).collect();
        let mut b = a.clone();
        b[4095] ^= 1;
        assert_eq!(pixel_digest(&a, (2, 2)), pixel_digest(&a, (2, 2)));
        assert_ne!(pixel_digest(&a, (2, 2)), pixel_digest(&b, (2, 2)));
        assert_ne!(pixel_digest(&a, (2, 2)), pixel_digest(&a, (1, 4)));
        assert_ne!(pixel_digest(&a[..4093], (2, 2)), pixel_digest(&a[..4094], (2, 2)));
    }

    #[test]
    fn a_table_keeps_the_slots_that_could_be_prepared() {
        let mut t = PrefixCache::new(512, 4, 100, true, 0);
        t.keep_first(2);
        assert_eq!((t.slot_count(), t.stats().slots, t.enabled()), (2, 2, true));
        let ids: Vec<i32> = (0..9000).collect();
        assert!(t.plan(&ids, &[], true, true).captures.iter().all(|&(_, slot)| slot < 2));
        t.keep_first(0);
        assert_eq!((t.slot_count(), t.stats().slots, t.enabled()), (0, 0, false));
    }

    #[test]
    fn today_s_tuning_values() {
        // pinned here, not in a law: the guard and the ladder may change with measurements
        assert_eq!(crate::verified::pc_tail_guard(), 8);
        assert_eq!(pc_anchor_tiles(8 * 512 + 100, 512), 8);
        assert_eq!(pc_anchor_tiles(8 * 512 + 9, 512), 8);
        assert_eq!(pc_anchor_tiles(8 * 512 + 8, 512), 7);
        let back: Vec<u64> = (0..5).map(crate::verified::pc_ladder_back).collect();
        assert_eq!(back, vec![0, 1, 3, 7, 15]);
        assert_eq!(DEFAULT_SLOTS, 8);
        // which kept position: a readable slot at a position the rule allows, the furthest
        assert!(pc_resume_pick(true, true, 1024, 512) && pc_resume_pick(true, true, 512, 0));
        assert!(!pc_resume_pick(true, true, 512, 512) && !pc_resume_pick(true, true, 512, 1024));
        assert!(!pc_resume_pick(false, true, 1024, 512) && !pc_resume_pick(true, false, 1024, 512));
        // the table is forgotten after zeroed rows and on an engine that cannot resume
        assert!(pc_table_void(true, true) && pc_table_void(false, false));
        assert!(!pc_table_void(false, true));
        // the tile at the resume point reads the resume slot, and no other
        assert!(pc_reads_resume_slot(3, 3, 1536));
        assert!(!pc_reads_resume_slot(4, 3, 1536) && !pc_reads_resume_slot(0, 0, 0));
        // the ring's first valid position is tracked only on an engine that has a ring
        assert_eq!(crate::verified::pc_ring_after(100, 512, 9000, 8960), 100);
        assert_eq!(crate::verified::pc_ring_after(100, 512, 9500, 8960), 540);
        assert_eq!(crate::verified::pc_ring_after(100, 512, 9500, 0), 100);
    }
}
