//! Prefix reuse across requests of the Qwen3.5 / Qwen3.8 engine, dense or mixture-of-experts: a
//! request whose prompt starts with rows the engine still holds state for prefills only the rest.
//! A load whose routed experts are cached, packed or kept in host slots (`--moe-cache-mb`) reuses
//! prefixes like an all-card one: those caches hold weights, never request state, and the
//! super-tile prefill writes each kept position's state as the tile loop does.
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

use crate::core::kv_pool::{is_prefix_reuse_valid, PrefixReuseQuery};
use crate::verified::{
    pc_abort, pc_anchor_tiles, pc_begin_write, pc_boundary, pc_cap, pc_capture_ok, pc_class_usable,
    pc_commit_done, pc_cost, pc_image_limit, pc_image_same, pc_is_free, pc_ladder_tiles,
    pc_may_take, pc_prefill_rows, pc_readable, pc_request_may_reuse,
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
    const WORDS: usize = 29;

    pub fn new(c: &crate::cache_ram::CacheStats, f: &crate::engine::shared::tier_report::TierFacts) -> Self {
        let (t, r) = (&f.last, &f.rates);
        Self([
            c.budget_bytes, c.held_bytes, c.entries, c.held_rows, c.held_states, c.saves, c.save_bytes, c.save_s.to_bits(),
            c.restores, c.restore_bytes, c.restore_s.to_bits(), c.evictions, c.refused, c.yielded,
            r.to_host, r.to_device, r.prefill_rows, f.bytes_per_row, f.bytes_per_state, f.ring_bytes,
            t.tier as u64, t.restore_ms.to_bits(), t.restore_bytes, t.restore_rows, t.save_ms.to_bits(), t.save_bytes, c.dropped_states, c.late_saves, c.late_restores,
        ])
    }

    /// These counters with the last request's report of `of`.
    pub fn with_last(self, of: Option<Self>) -> Self {
        let Some(of) = of else { return self };
        let (cache, facts) = self.get();
        Self::new(&cache, &crate::engine::shared::tier_report::TierFacts { last: of.get().1.last, ..facts })
    }

    // TODO(rusty-bends-overhaul): the counters that come out are those that went in.
    pub fn get(&self) -> (crate::cache_ram::CacheStats, crate::engine::shared::tier_report::TierFacts) {
        use crate::engine::shared::tier_report::{Rates, Tier, TierFacts, TierReport};
        let w = &self.0;
        let real = |i: usize| f64::from_bits(w[i]);
        let cache = crate::cache_ram::CacheStats {
            budget_bytes: w[0], held_bytes: w[1], entries: w[2], held_rows: w[3], held_states: w[4],
            saves: w[5], save_bytes: w[6], save_s: real(7),
            restores: w[8], restore_bytes: w[9], restore_s: real(10), evictions: w[11], refused: w[12], yielded: w[13], dropped_states: w[26], late_saves: w[27], late_restores: w[28],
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
    pub fn tier(&self) -> Option<crate::engine::shared::tier_report::TierReport> {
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
    /// It reads its whole prompt, as the cards that share it do, and later ones go on from its rows. A card
    /// owner decides that itself: no request comes with it.
    Afresh,
}

impl Reuse {
    /// Whether it goes on from rows of an earlier one.
    pub fn wanted(self) -> bool {
        !matches!(self, Reuse::Not | Reuse::Afresh)
    }

    /// The same as an ordinary request, but without a row of an earlier one. The others stay as they are.
    pub fn afresh(self) -> Self {
        if self.keeps() { Reuse::Afresh } else { self }
    }

    /// Of a request that also goes on from an earlier one: later ones go on from its rows, wherever they go.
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

/// What stopping a cancelled prefill after `rows` saved rows can keep at that boundary.
///
/// Distinguishes retaining the lookahead row of an already-held authorized slot (which
/// requires no live-state copy) from allocating and copying live state into a new stop slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopPlan {
    /// Nothing to retain or copy at this boundary.
    None,
    /// Position `rows` is already held (and authorized under `self.open` when bypassing):
    /// keep its lookahead row without copying live state.
    RetainExisting,
    /// Position `rows` is not yet held and a stop capture will copy live state into a slot.
    CopyNew,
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
    /// The running request bypassed reuse (`Reuse::Not`) and schedules no new captures.
    bypass: bool,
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
            bypass: false,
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
        self.bypass = false;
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
        let (wanted, ahead, bypass) = (reuse.wanted(), reuse == Reuse::Ahead, reuse == Reuse::Not);
        if reuse == Reuse::Asked {
            self.drop_ahead();
        }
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
        self.ahead = ahead;
        self.bypass = bypass;
        // how far the new prompt is the held one (a cold request still leaves those rows as
        // they are: it writes the same rows again)
        let (lcp, cap) = match restored {
            Some(shared) => shared,
            None => shared_rows(prompt, images, &self.held, &self.held_images),
        };
        self.open = if wanted || reuse == Reuse::Afresh { p } else { self.open.min(cap) };
        // TODO(rusty-bends-overhaul): no row, state or token that was only read ahead is one
        // [`Self::open`] gives, until a request brings its prompt.
        let vouched = self.scored.min(self.asked);
        match reuse {
            Reuse::Keep | Reuse::Asked | Reuse::Afresh => self.asked = u64::MAX,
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
        // TODO(rusty-bends-overhaul): a `Reuse::Not` (`cache_prompt: false`) request schedules no
        // new captures and writes no stop slot; existing retained slots within `self.open` stay
        // intact.
        let mut captures: Vec<(u64, usize)> = Vec::new();
        if !bypass {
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
    fn last_asked_in(&self, state_of: impl Fn(PcSlot) -> PcSlot) -> Option<usize> {
        if !self.ahead || self.slots.len() < 2 {
            return None;
        }
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                let st = state_of(s.state);
                pc_readable(st).then_some((pc_slot_tiles(st), i))
            })
            .filter(|s| pc_boundary(s.0, self.tile) < self.asked)
            .max()
            .map(|s| s.1)
    }

    /// The slot `begin_keep` would take for a position of `rank`, evaluating each slot through
    /// `state_of` without mutating the table.
    fn pick_victim_in(
        &self,
        rank: u64,
        resume_slot: Option<usize>,
        same_tile: bool,
        state_of: impl Fn(PcSlot) -> PcSlot,
    ) -> Option<usize> {
        let mut best: Option<(usize, u64, u64)> = None;
        let needed = self.last_asked_in(&state_of);
        for (i, s) in self.slots.iter().enumerate().filter(|s| needed != Some(s.0)) {
            let class = pc_victim_class(state_of(s.state), resume_slot == Some(i), same_tile);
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
        Some(i)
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
        let i = self.pick_victim_in(rank, resume_slot, same_tile, |s| s)?;
        debug_assert!(pc_is_free(self.slots[i].state) || pc_readable(self.slots[i].state));
        self.slots[i] = Slot {
            state: pc_begin_write(self.slots[i].state, k),
            rank,
            seq: self.seq,
        };
        Some(i)
    }

    /// Classifies what stopping a cancelled prefill after `rows` saved rows will do, whether
    /// queried before or after `tiles_done` and `prefill_end`.
    ///
    /// Returns [`StopPlan::RetainExisting`] when `rows` is already held (or will be committed by
    /// `tiles_done(..., rows / tile)`) and authorized (`!self.bypass || rows < self.open`), so
    /// only the lookahead row needs to stay held without copying live state.
    /// Returns [`StopPlan::CopyNew`] when `!self.bypass` and [`Self::keep_stop_with`] with
    /// `can_copy = true` will allocate a slot to copy live state into.
    // TODO(rusty-bends-overhaul): `StopPlan::CopyNew` holds iff `keep_stop_with(..., true)`
    // allocates a slot after `tiles_done` + `prefill_end`, and `StopPlan::RetainExisting` never
    // allocates a slot or authorizes rows at or past `self.open` on `Reuse::Not`.
    pub fn stop_plan(&self, rows: u64) -> StopPlan {
        if !self.supported || rows == 0 || !rows.is_multiple_of(self.tile) {
            return StopPlan::None;
        }
        let k = rows / self.tile;
        let post = |s: PcSlot| pc_abort(pc_commit_done(s, k));
        let held = self.slots.iter().any(|s| {
            let st = post(s.state);
            pc_readable(st) && pc_slot_tiles(st) == k
        });
        if held {
            return if !self.bypass || rows < self.open {
                StopPlan::RetainExisting
            } else {
                StopPlan::None
            };
        }
        if self.bypass {
            return StopPlan::None;
        }
        if self.pick_victim_in(0, None, false, post).is_some() {
            StopPlan::CopyNew
        } else {
            StopPlan::None
        }
    }

    /// Applies the stop decision for a cancelled prefill whose first `self.held.len()` rows are
    /// saved on the device.
    ///
    /// Call after `tiles_done` and `prefill_end`, with nothing in flight:
    /// - [`StopPlan::RetainExisting`]: keeps the lookahead row (`rows + 1`) for the already-held
    ///   authorized slot without copying live state or requiring `can_copy`, and returns `None`.
    /// - [`StopPlan::CopyNew`] with `can_copy = true`: allocates a slot for the caller to copy
    ///   live state into, keeps the lookahead row, and returns `Some(slot)` (commit with
    ///   `tiles_done` after the copy finishes).
    /// - [`StopPlan::CopyNew`] with `can_copy = false` or [`StopPlan::None`]: allocates nothing
    ///   and leaves `self.held` at the saved rows (`None`).
    ///
    /// The reuse rule asks for a shared row past the position (an MTP head reads the token
    /// behind each row), so the row the prompt goes on with is held with the others.
    // TODO(rusty-bends-overhaul): no slot is allocated when `can_copy` is false or on `Reuse::Not`,
    // lookahead is never extended unless the boundary slot is already held and authorized or a
    // stop slot is allocated, and the one lookahead row past the saved rows is never resumed at
    // because a resume position is strictly below the shared row cap.
    pub fn keep_stop_with(
        &mut self,
        prompt: &[i32],
        images: &[ImageId],
        can_copy: bool,
    ) -> Option<usize> {
        let rows = self.held.len() as u64;
        match self.stop_plan(rows) {
            StopPlan::None => None,
            StopPlan::RetainExisting => {
                self.extend_held(prompt, images, rows + 1);
                None
            }
            StopPlan::CopyNew if can_copy => {
                let k = rows / self.tile;
                let slot = self.begin_keep(k, 0, None, false)?;
                self.extend_held(prompt, images, rows + 1);
                Some(slot)
            }
            StopPlan::CopyNew => None,
        }
    }

    /// [`Self::keep_stop_with`] for a caller whose live state is consistent and owned (`can_copy = true`).
    pub fn keep_stop(&mut self, prompt: &[i32], images: &[ImageId]) -> Option<usize> {
        self.keep_stop_with(prompt, images, true)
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
        self.bypass = false;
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

    /// Whether the running request may capture new positions (`false` for [`Reuse::Not`]).
    pub fn may_keep(&self) -> bool {
        self.supported && !self.bypass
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
#[path = "prefix_cache_tests.rs"]
mod tests;
