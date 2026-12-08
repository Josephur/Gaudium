//! Prefix parking, engine side (`--prefix-park-gb`, off by default): a few prompts' prefill rows
//! kept in device memory beside the one served lane.
//!
//! This is a child module of `engine::qwen3` (declared there with `#[path]`).
//!
//! The device tier (`prefix_cache.rs`) resumes a prefill from state the card still holds, and
//! the host tier (`host_tier.rs`) puts that state back from host memory when the card has lost
//! it. On an engine with one lane a second conversation is all it takes to lose it, and a
//! restore from host memory moves a few hundred megabytes through the host link inside the
//! request's time to first token. Parking keeps the displaced prompt on the card: a request
//! that is about to drop a kept position of the held prompt first copies that prompt's rows,
//! the state at the position and the drafter's rings into a parking slot, device to device; a
//! later request whose prompt starts like a parked one gets them copied back and then runs as
//! a device hit: the same tiles, on the same rows, from the same state. Nothing here computes a
//! row, so the tokens of a request are the ones a cold prefill gives.
//!
//! Bytes that need not move do not: a save into the slot of the same conversation copies only
//! the tiles that slot lacks, and a restore copies only the tiles past the rows the device's
//! held prompt shares with the parked one.
//!
//! The parking arena is part of the load's device plan, planned last: it takes what the context
//! and everything else leave, up to the size asked for, and nothing when nothing is left.
//!
//! Every decision is the verified core's (`verified/prefix_park.bend`): where a piece lies in a
//! slot and a slot in the arena, which position is parked and when, which slot is taken, which
//! tiles a copy may skip, which entry a request is restored from, and the life of an entry.
//! The copies go through [`HpuDevice::hbm_copy`]: ordinary device-to-device copies, or the
//! idle network DMA engines when `--prefix-park-copy edma` is given and they may be used.

use super::prefix_cache::{shared_rows, ImageId, PrefixCache};
use super::*;
use crate::prefix_park::{Config, CopyPath};
use crate::verified::{
    hc_piece_len, hc_ring_floor, hc_save_ok, pc_boundary, pc_grant_checked, pc_request_may_reuse,
    pk_is_free, pk_kv_bytes, pk_may_plan_layout, pk_may_read, pk_must_park,
    pk_park_pick, pk_piece_off, pk_piece_ok,
    pk_restore_from,
    pk_restore_pick, pk_ring_off, pk_ring_use, pk_save_first, pk_slot_better, pk_slot_bytes,
    pk_slot_may_take,
    pk_slot_count, pk_slot_off, pk_state_off, pk_step, PkEv, PkLife,
};

/// What a load plans for parking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParkPlan {
    /// Slots the arena holds.
    pub slots: u64,
    pub slot_bytes: u64,
    /// Whole prefill tiles of a prompt one slot holds.
    pub cap_tiles: u64,
    /// Runs of a slot: one per K/V cache and head.
    pub runs: u64,
    /// Bytes of one tile's rows of one run.
    pub piece: u64,
    pub state_bytes: u64,
    pub ring_bytes: u64,
    pub tile: u64,
}

impl ParkPlan {
    /// Bytes of the arena.
    pub fn bytes(&self) -> u64 {
        self.slots * self.slot_bytes
    }

    /// Rows of a prompt one slot holds.
    pub fn slot_rows(&self) -> u64 {
        pc_boundary(self.cap_tiles, self.tile)
    }
}

/// The geometry of an engine's K/V rows, state and rings, as a load knows it before it
/// allocates.
#[derive(Debug, Clone, Copy)]
pub struct ParkGeometry {
    pub caches: u64,
    pub heads: u64,
    pub row_bytes: u64,
    pub uniform_rows: bool,
    pub tile: u64,
    pub state_bytes: u64,
    pub ring_bytes: u64,
}

/// The parking plan of a load: as many slots of `cfg.rows` rows as `cfg.bytes` holds and as fit
/// beside `base_planned` bytes in `usable` (`None`: the card is not opened, plan what is asked
/// for). `Err`: why this load parks nothing.
pub fn plan(
    cfg: &Config,
    g: &ParkGeometry,
    lanes: u64,
    kept_positions: u64,
    base_planned: u64,
    usable: Option<u64>,
) -> Result<ParkPlan, String> {
    if !pk_may_plan_layout(lanes, kept_positions, g.uniform_rows) {
        return Err(if !g.uniform_rows {
            "asymmetric K/V caches do not share a single row width".into()
        } else {
            format!(
                "an engine with {lanes} lane(s) that keeps {kept_positions} position(s): parking is for one lane with prefix reuse on"
            )
        });
    }
    if g.tile == 0 || g.caches == 0 || g.heads == 0 || g.row_bytes == 0 {
        return Err("this engine has no K/V rows to park".into());
    }
    let cap_tiles = cfg.rows / g.tile;
    if cap_tiles == 0 {
        return Err(format!(
            "a slot of {} rows holds no whole prefill tile of {} rows",
            cfg.rows, g.tile
        ));
    }
    let runs = g.caches * g.heads;
    let piece = hc_piece_len(g.tile, g.row_bytes);
    // (a slot far past any device's memory is refused before its size is built)
    let kv = runs
        .checked_mul(cap_tiles)
        .and_then(|x| x.checked_mul(piece))
        .and_then(|x| x.checked_add(g.state_bytes))
        .and_then(|x| x.checked_add(g.ring_bytes));
    if kv.is_none() {
        return Err("a slot of that many rows is larger than any device".into());
    }
    let slot_bytes = pk_slot_bytes(runs, cap_tiles, piece, g.state_bytes, g.ring_bytes);
    let wanted = pk_slot_count(cfg.bytes, slot_bytes);
    let slots = match usable {
        // the planner's rule for what is planned after the context: what fits, or nothing
        Some(usable) => pc_grant_checked(
            crate::core::hbm::grant_prefix_slots(wanted, slot_bytes, base_planned, usable),
            slot_bytes,
            base_planned,
            usable,
        ),
        None => wanted,
    };
    if slots == 0 {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        return Err(match usable {
            Some(u) if wanted > 0 => format!(
                "no slot of {:.2} GiB fits beside the rest of the plan ({:.2} of {:.2} GiB usable)",
                gib(slot_bytes),
                gib(base_planned),
                gib(u)
            ),
            _ => format!(
                "{:.2} GiB holds no slot of {:.2} GiB ({} rows)",
                gib(cfg.bytes),
                gib(slot_bytes),
                cfg.rows
            ),
        });
    }
    Ok(ParkPlan {
        slots,
        slot_bytes,
        cap_tiles,
        runs,
        piece,
        state_bytes: g.state_bytes,
        ring_bytes: g.ring_bytes,
        tile: g.tile,
    })
}

/// What parking did for one request.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ParkReport {
    /// The held prompt was copied into a slot before this request overwrote it.
    pub parked: bool,
    pub park_bytes: u64,
    pub park_ms: f64,
    /// The start of this request's prompt was copied back from a slot.
    pub restored: bool,
    pub restore_bytes: u64,
    pub restore_ms: f64,
    /// Rows the restore made resumable beyond what the device held.
    pub restore_rows: u64,
    /// Tiles of the restored prefix that were not copied (the device held them already).
    pub restore_skipped_tiles: u64,
    /// The copies of this request went to the network DMA engines.
    pub edma: bool,
    /// Of the copies: handing the commands over, and waiting for the device.
    pub submit_ms: f64,
    pub wait_ms: f64,
}

/// Counters since the engine was loaded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParkStats {
    pub slots: u64,
    pub slot_rows: u64,
    pub arena_bytes: u64,
    pub entries: u64,
    pub parks: u64,
    pub park_bytes: u64,
    pub restores: u64,
    pub restore_bytes: u64,
    pub evictions: u64,
    pub edma_copies: u64,
    pub d2d_copies: u64,
}

struct Entry {
    life: PkLife,
    /// Whole tiles of rows the slot holds; the slot's state is the state after them.
    tiles: u64,
    /// The prompt the rows belong to, whole (its rows past `tiles` are not in the slot), and
    /// its image runs.
    held: Vec<i32>,
    held_images: Vec<ImageId>,
    /// A table that describes exactly this entry, asked where it would resume a prompt.
    table: PrefixCache,
    /// First position whose drafter row is valid in the slot's ring image (`None`: no image).
    ring_from: Option<u64>,
    /// When the entry was last written or read (a counter).
    used: u64,
}

impl Entry {
    fn free() -> Self {
        Self {
            life: PkLife::PkFree,
            tiles: 0,
            held: Vec::new(),
            held_images: Vec::new(),
            table: PrefixCache::off(),
            ring_from: None,
            used: 0,
        }
    }
}

/// The parking tier of a loaded engine.
pub struct ParkTier {
    base: u64,
    plan: ParkPlan,
    entries: Vec<Entry>,
    /// Copies are asked to go to the network DMA engines.
    edma: bool,
    ctx_rows: u64,
    tick: u64,
    stats: ParkStats,
    last: ParkReport,
    verbose: bool,
}

/// Ranges that follow each other in both places go as one copy.
fn merge(mut pieces: Vec<(u64, u64, u64)>) -> Vec<(u64, u64, u64)> {
    pieces.sort_unstable();
    let mut merged: Vec<(u64, u64, u64)> = Vec::with_capacity(pieces.len());
    for p in pieces {
        match merged.last_mut() {
            Some(l) if l.0 + l.2 == p.0 && l.1 + l.2 == p.1 => l.2 += p.2,
            _ => merged.push(p),
        }
    }
    merged
}

fn images_upto(images: &[ImageId], rows: u64) -> Vec<ImageId> {
    images.iter().copied().filter(|im| im.start < rows).collect()
}

impl ParkTier {
    pub fn new(base: u64, plan: ParkPlan, edma: bool, ctx_rows: u64, verbose: bool) -> Self {
        Self {
            base,
            plan,
            entries: (0..plan.slots).map(|_| Entry::free()).collect(),
            edma,
            ctx_rows,
            tick: 0,
            stats: ParkStats {
                slots: plan.slots,
                slot_rows: plan.slot_rows(),
                arena_bytes: plan.bytes(),
                ..ParkStats::default()
            },
            last: ParkReport::default(),
            verbose,
        }
    }

    pub fn last(&self) -> ParkReport {
        self.last
    }

    pub fn stats(&self) -> ParkStats {
        let mut s = self.stats;
        s.entries = self.entries.iter().filter(|e| pk_may_read(e.life)).count() as u64;
        s
    }

    /// Device address of slot `i`. `Err`: not a slot of the arena.
    fn slot_addr(&self, i: usize) -> Result<u64, String> {
        if (i as u64) < pk_slot_count(self.plan.bytes(), self.plan.slot_bytes) {
            Ok(self.base + pk_slot_off(i as u64, self.plan.slot_bytes))
        } else {
            Err(format!("prefix park: no slot {i}"))
        }
    }

    /// The `(device, slot)` address pairs and sizes of the K/V rows of tiles `from .. to` in
    /// slot `i`: per tile, per cache and head, the tile's rows of that head.
    fn row_pieces(
        &self,
        rows: &host_tier::RowLayout,
        i: usize,
        from: u64,
        to: u64,
    ) -> Result<Vec<(u64, u64, u64)>, String> {
        let slot = self.slot_addr(i)?;
        let p = &self.plan;
        let mut out = Vec::new();
        for t in from..to {
            let dev = rows.tile_ranges(t)?;
            if dev.len() as u64 != p.runs {
                return Err(format!(
                    "prefix park: a tile has {} device ranges, a slot {} runs",
                    dev.len(),
                    p.runs
                ));
            }
            for (run, &(addr, len)) in dev.iter().enumerate() {
                if len != p.piece || !pk_piece_ok(run as u64, t, p.runs, p.cap_tiles) {
                    return Err(format!(
                        "prefix park: tile {t} of run {run} ({len} bytes) has no place in a slot of {} tiles of {} bytes",
                        p.cap_tiles, p.piece
                    ));
                }
                out.push((addr, slot + pk_piece_off(run as u64, t, p.cap_tiles, p.piece), len));
            }
        }
        Ok(out)
    }

    /// The `(device, slot)` pairs of device ranges laid one after the other from `off` in slot
    /// `i`, which holds `room` bytes for them.
    fn span_pieces(
        &self,
        i: usize,
        dev: &[(u64, u64)],
        off: u64,
        room: u64,
        what: &str,
    ) -> Result<Vec<(u64, u64, u64)>, String> {
        let slot = self.slot_addr(i)?;
        let total: u64 = dev.iter().map(|&(_, n)| n).sum();
        if total != room {
            return Err(format!(
                "prefix park: the {what} is {total} bytes on the device, {room} in a slot"
            ));
        }
        let mut at = slot + off;
        Ok(dev
            .iter()
            .map(|&(addr, n)| {
                let p = (addr, at, n);
                at += n;
                p
            })
            .collect())
    }

    fn state_off(&self) -> u64 {
        pk_state_off(self.plan.runs, self.plan.cap_tiles, self.plan.piece)
    }

    fn ring_off(&self) -> u64 {
        pk_ring_off(self.plan.runs, self.plan.cap_tiles, self.plan.piece, self.plan.state_bytes)
    }

    /// The entry's life changes only here, through the verified step. What a slot that is no
    /// longer readable after a failed copy or a drop described is forgotten (its life is the
    /// step's).
    fn step(&mut self, i: usize, ev: PkEv) {
        let life = pk_step(self.entries[i].life, ev);
        if !pk_may_read(life) && matches!(ev, PkEv::PkWriteFail | PkEv::PkReadFail | PkEv::PkDrop) {
            self.entries[i] = Entry::free();
        }
        self.entries[i].life = life;
    }

    fn note_copy(&mut self, st: &crate::synapse::device::HbmCopyStats) {
        self.last.edma |= st.edma;
        self.last.submit_ms += st.submit_s * 1e3;
        self.last.wait_ms += st.wait_s * 1e3;
        if st.edma {
            self.stats.edma_copies += 1;
        } else {
            self.stats.d2d_copies += 1;
        }
    }
}

/// The device ranges of the drafter's context rings (empty: no drafter that keeps them).
fn ring_ranges(eng: &Qwen3Engine) -> Vec<(u64, u64)> {
    match eng.specdec.as_ref() {
        Some(sd) if sd.context_rows() > 0 => sd.cache_regions(),
        _ => Vec::new(),
    }
}

/// Builds the tier of a loaded engine on the arena at `base`, and opens the network-engine
/// transport when it was asked for. `Ok(None)` with a log line: the engine's layout is not the
/// one the arena was planned for.
pub(super) fn attach(
    eng: &mut Qwen3Engine,
    plan: ParkPlan,
    base: u64,
    cfg: &Config,
) -> Result<Option<ParkTier>, String> {
    let rows = host_tier::rows_layout(eng, &eng.kv_addr)?;
    let state: u64 = eng
        .prefix_slots
        .first()
        .map(|m| host_tier::slot_ranges(m, &eng.gdn_state).iter().map(|&(_, n)| n).sum())
        .unwrap_or(0);
    let ring: u64 = ring_ranges(eng).iter().map(|&(_, n)| n).sum();
    let runs = rows.caches.len() as u64 * rows.heads;
    let piece = hc_piece_len(rows.tile, rows.row_bytes);
    if runs != plan.runs
        || piece != plan.piece
        || rows.tile != plan.tile
        || state != plan.state_bytes
        || ring != plan.ring_bytes
        || eng.prefix_slots.is_empty()
    {
        eprintln!(
            "[gaudium] prefix park: off for this engine: its layout ({runs} runs of {piece}-byte tile rows, state {state}, rings {ring} bytes, {} kept positions) is not the planned one ({} runs of {}, state {}, rings {})",
            eng.prefix_slots.len(),
            plan.runs,
            plan.piece,
            plan.state_bytes,
            plan.ring_bytes
        );
        return Ok(None);
    }
    let mut edma = false;
    if cfg.copy == CopyPath::Edma {
        // the trial copies run inside the first slot, which nothing uses yet
        let trial = crate::synapse::net_edma::TRIAL_BYTES[2] + 4096;
        let half = (plan.slot_bytes / 2) & !0xfff;
        if half < trial {
            eprintln!("[gaudium] prefix park: a slot is too small for the network engines' trial copies; copies go the ordinary way");
        } else {
            match eng.dev.enable_net_edma(base, base + half, eng.verbose) {
                Ok(n) => {
                    edma = true;
                    eprintln!(
                        "[gaudium] prefix park: copies on the idle network engines ({n} completion signals per command)"
                    );
                }
                Err(e) => {
                    if let Some(why) = eng.dev.net_edma_live_dead() {
                        return Err(format!(
                            "prefix park: a trial copy on the network engines may still be running ({why}); the card must be released"
                        ));
                    }
                    eprintln!("[gaudium] prefix park: copies go the ordinary way (network engines: {e})");
                }
            }
        }
    }
    let ctx_rows = eng.specdec.as_ref().map_or(0, |sd| sd.context_rows());
    eprintln!(
        "[gaudium] prefix park: {} slot(s) of {} rows ({:.2} GiB each: rows {:.2}, state {:.2}, rings {:.2}), copies by {}",
        plan.slots,
        plan.slot_rows(),
        plan.slot_bytes as f64 / (1u64 << 30) as f64,
        pk_kv_bytes(plan.runs, plan.cap_tiles, plan.piece) as f64 / (1u64 << 30) as f64,
        plan.state_bytes as f64 / (1u64 << 30) as f64,
        plan.ring_bytes as f64 / (1u64 << 30) as f64,
        if edma { "the network engines" } else { "ordinary device copies" },
    );
    Ok(Some(ParkTier::new(base, plan, edma, ctx_rows, eng.verbose)))
}

/// Start of a request, before the host tier. Parks the held prompt when the request is about to
/// drop a kept position of it that no slot holds, and returns the position a parked prompt
/// would resume the request from on the card (0: none would). Nothing is copied back yet: the
/// host tier runs first (it may still save what the lane holds, and restores only what lies
/// past that position), then [`restore_request`].
pub(super) fn begin_request(
    eng: &mut Qwen3Engine,
    prompt: &[i32],
    wanted: bool,
    rows_zeroed: bool,
) -> Result<u64, String> {
    let Some(mut pk) = eng.park.take() else {
        return Ok(0);
    };
    pk.last = ParkReport::default();
    let res = park(eng, &mut pk, prompt, wanted, rows_zeroed);
    eng.park = Some(pk);
    res
}

/// After the host tier, when it restored nothing: copies back the start of the request's prompt
/// from the slot that resumes it furthest, when that is further than the device does. Returns
/// what [`PrefixCache::plan_from`] takes after a restore: `(common token prefix, shared rows)`
/// of the prompt and the parked prompt, or `None` when nothing was restored.
pub(super) fn restore_request(
    eng: &mut Qwen3Engine,
    prompt: &[i32],
    wanted: bool,
    rows_zeroed: bool,
) -> Result<Option<(u64, u64)>, String> {
    let Some(mut pk) = eng.park.take() else {
        return Ok(None);
    };
    let res = (|| {
        let images = eng.prefix_images.clone();
        let Some((i, own)) = pick(eng, &pk, prompt, &images, wanted, rows_zeroed) else {
            return Ok(None);
        };
        let rows = host_tier::rows_layout(eng, &eng.kv_addr)?;
        restore(eng, &mut pk, &rows, i, prompt, &images, own).map(Some)
    })();
    eng.park = Some(pk);
    res
}

/// The entry a request is restored from and the position the device alone resumes it from:
/// the readable entry whose table resumes the prompt furthest, when that is further than the
/// device does (`pk_restore_pick`). `None` for a request that may take nothing over, and
/// after a reset that zeroed the K/V rows (those are left to the host tier and the prefill:
/// nothing is copied over them here, and no tile of them is taken for a parked prompt's).
fn pick(
    eng: &Qwen3Engine,
    pk: &ParkTier,
    prompt: &[i32],
    images: &[ImageId],
    wanted: bool,
    rows_zeroed: bool,
) -> Option<(usize, u64)> {
    if !pc_request_may_reuse(wanted, rows_zeroed, eng.prefix.enabled()) {
        return None;
    }
    let tile = eng.prefix.tile();
    let own = eng.prefix.peek(prompt, images, wanted, rows_zeroed).resume;
    let mut best = own;
    let mut found = None;
    for (i, e) in pk.entries.iter().enumerate() {
        let offer = e.table.peek(prompt, images, wanted, false).resume;
        if pk_restore_pick(pk_may_read(e.life), best, offer, pc_boundary(e.tiles, tile)) {
            best = offer;
            found = Some(i);
        }
    }
    found.map(|i| (i, own))
}

fn park(
    eng: &mut Qwen3Engine,
    pk: &mut ParkTier,
    prompt: &[i32],
    wanted: bool,
    rows_zeroed: bool,
) -> Result<u64, String> {
    if let Some(why) = eng.dev.net_edma_live_dead() {
        // device memory a copy may still write is not to be read or prefilled over
        return Err(format!(
            "prefix park: a copy on the network engines may still be running ({why}); the card must be released before the next request"
        ));
    }
    let images = eng.prefix_images.clone();
    let tile = eng.prefix.tile();
    let rows = host_tier::rows_layout(eng, &eng.kv_addr)?;

    // the held prompt is parked when the request drops a kept position of it no slot holds
    let peek = eng.prefix.peek(prompt, &images, wanted, rows_zeroed);
    let mut park_tiles = 0u64;
    let mut park_slot = None;
    for &(t, s) in &eng.prefix.held_slots() {
        if pk_park_pick(t, pk.plan.cap_tiles, park_tiles) {
            park_tiles = t;
            park_slot = Some(s);
        }
    }
    let park_rows = pc_boundary(park_tiles, tile);
    let (held, held_images) = {
        let (h, im) = eng.prefix.held();
        (h.to_vec(), im.to_vec())
    };
    let parked = pk.entries.iter().any(|e| {
        pk_may_read(e.life)
            && e.tiles == park_tiles
            && e.held.len() as u64 >= park_rows
            && held.len() as u64 >= park_rows
            && e.held[..park_rows as usize] == held[..park_rows as usize]
            && images_upto(&e.held_images, park_rows) == images_upto(&held_images, park_rows)
    });
    // the entry the request would be restored from is not the slot the held prompt is parked
    // into (asked first, so that a full arena does not evict the very prompt that is asked for)
    let keep = pick(eng, pk, prompt, &images, wanted, rows_zeroed).map(|(i, _)| i);
    if let Some(src_slot) = park_slot {
        if pk_must_park(rows_zeroed, peek.cap, park_rows, parked) {
            // only rows a prefill wrote, in tiles the caches hold (the host tier's own rule)
            if hc_save_ok(park_tiles, tile, held.len() as u64, rows.tiles()) {
                save(eng, pk, &rows, park_tiles, src_slot, &held, &held_images, keep)?;
            }
        }
    }
    // (asked again: the save may have changed an entry)
    Ok(pick(eng, pk, prompt, &images, wanted, rows_zeroed)
        .map_or(0, |(i, _)| pc_boundary(pk.entries[i].tiles, tile)))
}

/// Copies the held prompt's first `tiles` tiles, the state kept after them (device slot
/// `src_slot`) and the drafter's rings into a parking slot.
fn save(
    eng: &mut Qwen3Engine,
    pk: &mut ParkTier,
    rows: &host_tier::RowLayout,
    tiles: u64,
    src_slot: usize,
    held: &[i32],
    held_images: &[ImageId],
    keep: Option<usize>,
) -> Result<(), String> {
    let tile = rows.tile;
    let t0 = Instant::now();
    // the slot: the one whose entry the prompt continues from furthest, else a free one, else
    // the one used longest ago
    let mut best: Option<(usize, u64, bool, u64)> = None;
    for (i, e) in pk.entries.iter().enumerate() {
        if !pk_slot_may_take(keep == Some(i)) {
            continue;
        }
        let free = pk_is_free(e.life);
        let (_, shared) = shared_rows(held, held_images, &e.held, &e.held_images);
        let first = pk_save_first(pk_may_read(e.life), shared, e.tiles, tile, tiles);
        let better = match best {
            None => true,
            Some((_, bf, bfree, bused)) => pk_slot_better(first, free, e.used, bf, bfree, bused),
        };
        if better {
            best = Some((i, first, free, e.used));
        }
    }
    let Some((i, first, free, _)) = best else {
        return Ok(());
    };
    let state_dev = eng
        .prefix_slots
        .get(src_slot)
        .map(|m| host_tier::slot_ranges(m, &eng.gdn_state))
        .ok_or_else(|| format!("prefix park: kept slot {src_slot} has no state buffers"))?;
    let ring_dev = ring_ranges(eng);
    let mut pieces = pk.row_pieces(rows, i, first, tiles)?;
    pieces.extend(pk.span_pieces(i, &state_dev, pk.state_off(), pk.plan.state_bytes, "kept state")?);
    if pk.plan.ring_bytes > 0 {
        pieces.extend(pk.span_pieces(i, &ring_dev, pk.ring_off(), pk.plan.ring_bytes, "drafter rings")?);
    }
    let merged = merge(pieces);
    if !free && first == 0 {
        pk.stats.evictions += 1;
    }
    pk.step(i, PkEv::PkBeginWrite);
    match eng.dev.hbm_copy(&merged, pk.edma) {
        Err(e) => {
            pk.step(i, PkEv::PkWriteFail);
            Err(format!("prefix park: copy into slot {i}: {e}"))
        }
        Ok(st) => {
            pk.step(i, PkEv::PkWriteOk);
            pk.tick += 1;
            let ring_from = (pk.plan.ring_bytes > 0).then(|| eng.prefix.ring_from());
            // a table of one position that describes exactly this entry
            let mut table = PrefixCache::new(tile, 1, pk.plan.state_bytes, true, pk.ctx_rows);
            table.adopt_restored(held, held_images, tiles, ring_from.unwrap_or(pc_boundary(tiles, tile)));
            table.restore_done(tiles);
            let e = &mut pk.entries[i];
            e.tiles = tiles;
            e.held = held.to_vec();
            e.held_images = held_images.to_vec();
            e.table = table;
            e.ring_from = ring_from;
            e.used = pk.tick;
            pk.note_copy(&st);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            pk.last.parked = true;
            pk.last.park_bytes = st.bytes;
            pk.last.park_ms = ms;
            pk.stats.parks += 1;
            pk.stats.park_bytes += st.bytes;
            if pk.verbose {
                eprintln!(
                    "[gaudium] prefix park: parked {} rows in slot {i} (tiles {first}..{tiles} copied, {:.1} MiB in {:.2} ms, {} ranges by {}: submit {:.3} ms, wait {:.3} ms)",
                    pc_boundary(tiles, tile),
                    st.bytes as f64 / (1u64 << 20) as f64,
                    ms,
                    st.ranges,
                    if st.edma { "edma" } else { "d2d" },
                    st.submit_s * 1e3,
                    st.wait_s * 1e3,
                );
            }
            Ok(())
        }
    }
}

/// Copies the rows, the state and the rings of slot `i` back to the device, and makes the
/// engine's table describe them.
fn restore(
    eng: &mut Qwen3Engine,
    pk: &mut ParkTier,
    rows: &host_tier::RowLayout,
    i: usize,
    prompt: &[i32],
    images: &[ImageId],
    own: u64,
) -> Result<(u64, u64), String> {
    let tile = rows.tile;
    let t0 = Instant::now();
    let (tiles, e_held, e_images, image_from) = {
        let e = &pk.entries[i];
        (e.tiles, e.held.clone(), e.held_images.clone(), e.ring_from)
    };
    let pos = pc_boundary(tiles, tile);
    let tokens = e_held
        .get(..pos as usize)
        .map(<[i32]>::to_vec)
        .ok_or_else(|| format!("prefix park: slot {i} holds {} of {pos} rows' tokens", e_held.len()))?;
    let tok_images = images_upto(&e_images, pos);
    // what the prompt shares with the parked prompt, whole, as `plan_from` takes it after a
    // restore (its resume rule needs the shared rows to reach past the resume position)
    let shared = shared_rows(prompt, images, &e_held, &e_images);
    // tiles the device still holds of the same rows: the whole tiles inside what its held
    // prompt shares with the parked one
    let (_, dev_shared) = {
        let (h, im) = eng.prefix.held();
        shared_rows(&e_held, &e_images, h, im)
    };
    let from = pk_restore_from(dev_shared, tile, tiles);
    let use_ring = pk_ring_use(image_from.is_some(), image_from.unwrap_or(0), pos);
    let ring_from = hc_ring_floor(pk.plan.ring_bytes, use_ring, image_from.unwrap_or(0), pos);

    // the table describes the restored rows from here on; the state's slot is in the middle of
    // a write until the copy has ended
    let dst_slot = eng.prefix.adopt_restored(&tokens, &tok_images, tiles, ring_from);
    let pieces = (|| -> Result<Vec<(u64, u64, u64)>, String> {
        let mut pieces = pk.row_pieces(rows, i, from, tiles)?;
        if let Some(ds) = dst_slot {
            let to = eng
                .prefix_slots
                .get(ds)
                .map(|m| host_tier::slot_ranges(m, &eng.gdn_state))
                .ok_or_else(|| format!("prefix park: slot {ds} has no state buffers"))?;
            pieces.extend(pk.span_pieces(i, &to, pk.state_off(), pk.plan.state_bytes, "kept state")?);
        }
        if use_ring {
            pieces.extend(pk.span_pieces(
                i,
                &ring_ranges(eng),
                pk.ring_off(),
                pk.plan.ring_bytes,
                "drafter rings",
            )?);
        }
        // (device, slot, bytes) as laid out; the copy goes from the slot to the device
        Ok(merge(pieces.into_iter().map(|(d, s, n)| (s, d, n)).collect()))
    })();
    pk.step(i, PkEv::PkBeginRead);
    let copied = pieces.and_then(|m| {
        eng.dev
            .hbm_copy(&m, pk.edma)
            .map_err(|e| format!("prefix park: copy from slot {i}: {e}"))
    });
    match copied {
        Err(e) => {
            // nothing of a copy that failed may be read later, by the table or by the host tier
            pk.step(i, PkEv::PkReadFail);
            eng.prefix.restore_done(0);
            eng.prefix.clear();
            if let Some(h) = eng.host.as_mut() {
                h.rows_replaced(tiles);
            }
            Err(e)
        }
        Ok(st) => {
            pk.step(i, PkEv::PkReadOk);
            eng.prefix.restore_done(tiles);
            if let Some(h) = eng.host.as_mut() {
                h.rows_replaced(tiles);
            }
            pk.tick += 1;
            pk.entries[i].used = pk.tick;
            pk.note_copy(&st);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            pk.last.restored = true;
            pk.last.restore_bytes = st.bytes;
            pk.last.restore_ms = ms;
            pk.last.restore_rows = pos.saturating_sub(own);
            pk.last.restore_skipped_tiles = from;
            pk.stats.restores += 1;
            pk.stats.restore_bytes += st.bytes;
            if pk.verbose {
                eprintln!(
                    "[gaudium] prefix park: restored {pos} rows from slot {i} (tiles {from}..{tiles} copied, {:.1} MiB in {:.2} ms, {} ranges by {}: submit {:.3} ms, wait {:.3} ms; the device alone offered row {own})",
                    st.bytes as f64 / (1u64 << 20) as f64,
                    ms,
                    st.ranges,
                    if st.edma { "edma" } else { "d2d" },
                    st.submit_s * 1e3,
                    st.wait_s * 1e3,
                );
            }
            Ok(shared)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verified::pk_may_plan;

    fn geometry() -> ParkGeometry {
        // 32 caches of 4 heads, 512-byte rows, tiles of 512 rows, as the served model's trunk
        ParkGeometry {
            caches: 32,
            heads: 4,
            row_bytes: 512,
            uniform_rows: true,
            tile: 512,
            state_bytes: 156_893_184,
            ring_bytes: 183_500_800,
        }
    }

    fn cfg(gb: f64, rows: u64) -> Config {
        Config {
            bytes: (gb * (1u64 << 30) as f64) as u64,
            rows,
            copy: CopyPath::D2d,
        }
    }

    #[test]
    fn the_plan_takes_what_is_left_and_never_more_than_asked() {
        let g = geometry();
        let gib = 1u64 << 30;
        let p = plan(&cfg(2.5, 4096), &g, 1, 8, 0, None).unwrap();
        assert_eq!(p.cap_tiles, 8);
        assert_eq!(p.slot_rows(), 4096);
        assert_eq!(p.slot_bytes, 4096 * 512 * 128 + g.state_bytes + g.ring_bytes);
        assert_eq!(p.slots, (2.5 * gib as f64) as u64 / p.slot_bytes);
        assert!(p.bytes() <= (2.5 * gib as f64) as u64);
        // beside a plan that leaves room for one slot only
        let base = 90 * gib;
        let usable = base + p.slot_bytes + 1;
        let q = plan(&cfg(2.5, 4096), &g, 1, 8, base, Some(usable)).unwrap();
        assert_eq!(q.slots, 1);
        // beside a plan that leaves no room: nothing, with the numbers
        let e = plan(&cfg(2.5, 4096), &g, 1, 8, base, Some(base + p.slot_bytes - 1)).unwrap_err();
        assert!(e.contains("fits beside"), "{e}");
        // a plan already over the card
        assert!(plan(&cfg(2.5, 4096), &g, 1, 8, base, Some(base - 1)).is_err());
        // several lanes, no kept position, or non-uniform K/V row layout: nothing is planned
        assert!(plan(&cfg(2.5, 4096), &g, 2, 8, 0, None).is_err());
        assert!(plan(&cfg(2.5, 4096), &g, 1, 0, 0, None).is_err());
        assert!(plan(&cfg(2.5, 4096), &ParkGeometry { uniform_rows: false, ..g }, 1, 8, 0, None).is_err());
        // a size that holds no slot, and a slot of less than a tile
        assert!(plan(&cfg(0.1, 4096), &g, 1, 8, 0, None).is_err());
        assert!(plan(&cfg(2.5, 256), &g, 1, 8, 0, None).is_err());
    }

    #[test]
    fn slots_and_their_parts_lie_inside_the_arena_and_apart() {
        let g = geometry();
        let p = plan(&cfg(4.0, 2048), &g, 1, 8, 0, None).unwrap();
        let tier = ParkTier::new(0x1000_0000_0000, p, false, 0, false);
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for i in 0..p.slots as usize {
            let a = tier.slot_addr(i).unwrap();
            assert!(a + p.slot_bytes <= tier.base + p.bytes());
            for run in 0..p.runs {
                for t in 0..p.cap_tiles {
                    assert!(pk_piece_ok(run, t, p.runs, p.cap_tiles));
                    spans.push((a + pk_piece_off(run, t, p.cap_tiles, p.piece), p.piece));
                }
            }
            assert!(pk_piece_off(p.runs - 1, p.cap_tiles - 1, p.cap_tiles, p.piece) + p.piece <= tier.state_off());
            spans.push((a + tier.state_off(), p.state_bytes));
            spans.push((a + tier.ring_off(), p.ring_bytes));
            assert_eq!(tier.ring_off() + p.ring_bytes, p.slot_bytes);
        }
        assert!(tier.slot_addr(p.slots as usize).is_err());
        spans.sort_unstable();
        for w in spans.windows(2) {
            assert!(w[0].0 + w[0].1 <= w[1].0, "two parts of the arena overlap");
        }
        // a tile or a run past the slot has no place
        assert!(!pk_piece_ok(p.runs, 0, p.runs, p.cap_tiles));
        assert!(!pk_piece_ok(0, p.cap_tiles, p.runs, p.cap_tiles));
    }

    #[test]
    fn tiles_of_one_run_go_as_one_copy() {
        let g = geometry();
        let p = plan(&cfg(4.0, 2048), &g, 1, 8, 0, None).unwrap();
        // device rows of one head in one chunk follow each other; so do the slot's
        let dev0 = 0x2000_0000u64;
        let pieces: Vec<(u64, u64, u64)> = (0..p.cap_tiles)
            .map(|t| (dev0 + t * p.piece, 0x9000_0000 + pk_piece_off(3, t, p.cap_tiles, p.piece), p.piece))
            .collect();
        let m = merge(pieces);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].2, p.cap_tiles * p.piece);
    }

    #[test]
    fn the_rules_decide_what_is_parked_and_restored() {
        // today's choice: the furthest kept position a slot of 8 tiles holds
        let mut best = 0;
        for t in [2u64, 5, 8, 11, 3] {
            if pk_park_pick(t, 8, best) {
                best = t;
            }
        }
        assert_eq!(best, 8);
        // parked only when the request drops the position, the rows are not zeroed and no slot
        // holds it
        assert!(pk_must_park(false, 1000, 4096, false));
        assert!(!pk_must_park(false, 4096, 4096, false));
        assert!(!pk_must_park(true, 1000, 4096, false));
        assert!(!pk_must_park(false, 1000, 4096, true));
        // today's choice of slot: the one the prompt continues, then a free one, then the one
        // used longest ago
        assert!(pk_slot_better(3, false, 9, 0, true, 0));
        assert!(!pk_slot_better(0, true, 0, 3, false, 9));
        assert!(pk_slot_better(0, true, 5, 0, false, 1));
        assert!(pk_slot_better(0, false, 1, 0, false, 5));
        assert!(!pk_slot_better(0, false, 5, 0, false, 1));
        // today's savings: a whole shared entry is not copied again, on a save or a restore
        assert_eq!(pk_save_first(true, 4 * 512, 4, 512, 6), 4);
        assert_eq!(pk_restore_from(4 * 512 + 100, 512, 4), 4);
        // a ring image is put back only when it has a valid row before the resume point
        assert!(pk_ring_use(true, 100, 512));
        assert!(!pk_ring_use(true, 512, 512));
        assert!(!pk_ring_use(false, 0, 512));
        // parking is planned for one lane that keeps a position and uses uniform K/V row widths
        assert!(pk_may_plan(1, 8));
        assert!(!pk_may_plan(2, 8));
        assert!(!pk_may_plan(1, 0));
        assert!(pk_may_plan_layout(1, 8, true));
        assert!(!pk_may_plan_layout(1, 8, false));
        assert!(!pk_may_plan_layout(2, 8, true));
        // a save into the same conversation's slot copies only the new tiles
        assert_eq!(pk_save_first(true, 3 * 512 + 40, 3, 512, 5), 3);
        assert_eq!(pk_save_first(true, 3 * 512 + 40, 3, 512, 2), 0);
        assert_eq!(pk_save_first(true, 3 * 512 - 1, 3, 512, 5), 0);
        assert_eq!(pk_save_first(false, 3 * 512 + 40, 3, 512, 5), 0);
        // a restore copies only the tiles past what the device shares with the entry
        assert_eq!(pk_restore_from(1100, 512, 6), 2);
        assert_eq!(pk_restore_from(0, 512, 6), 0);
        assert_eq!(pk_restore_from(9000, 512, 6), 6);
        // restored only from a readable entry, at its position, when that is further
        assert!(pk_restore_pick(true, 512, 2048, 2048));
        assert!(!pk_restore_pick(false, 512, 2048, 2048));
        assert!(!pk_restore_pick(true, 2048, 2048, 2048));
        assert!(!pk_restore_pick(true, 512, 1024, 2048));
        // a failed copy frees the slot; only a whole copy can be read
        let w = pk_step(PkLife::PkFree, PkEv::PkBeginWrite);
        assert!(!pk_may_read(w));
        assert!(pk_may_read(pk_step(w, PkEv::PkWriteOk)));
        assert!(!pk_may_read(pk_step(w, PkEv::PkWriteFail)));
        let r = pk_step(pk_step(w, PkEv::PkWriteOk), PkEv::PkBeginRead);
        assert!(!pk_may_read(pk_step(r, PkEv::PkReadFail)));
        assert!(pk_may_read(pk_step(r, PkEv::PkReadOk)));
    }
}
