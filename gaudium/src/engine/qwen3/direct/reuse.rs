//! Prompt reuse of Qwen3.8 Direct on the shared Direct prefix code (`engine/direct_prefix.rs`):
//! the table of kept positions and prefix parking are the other Direct engines'; this file
//! describes this family's state and keeps the one entry the table has no place for.
//!
//! - **Parity banks.** The convolution rows of every Gated DeltaNet layer live in two banks, and
//!   a prompt tile reads one and writes the other. So do the states of a tile of whole chunks. A kept position is a 512-row boundary that a
//!   full pair of 256-row tiles (or any tile of a long context) reached in the odd bank: the
//!   arithmetic of every row before it is the arithmetic of a cold read, whatever comes after.
//!   At 262,144 positions with FP8 weights a prompt part is two 512-row tiles, and kept
//!   positions are 1,024 rows apart ([`kept_rows`]).
//! - **Three kept positions at 262,144** (the table's anchor and one and three pairs behind it),
//!   so that a next turn that rewrites a few rows below the last one still resumes near its end;
//!   one at 4,096, where a cold read is cheap. A planned position a part goes past is dropped
//!   alone.
//! - **K/V in place or copied.** At 262,144 positions the target's attention caches are pinned
//!   and never cleared: they stay where the prefill wrote them, and a kept position holds the
//!   rest (both banks' frames are not needed: only the odd one, the drafter rings and their
//!   blocks). At 4,096 positions every request clears all K/V, so a kept position copies it all.
//! - **The exact end.** The last prompt's state at its last row, in the bank its last tile
//!   wrote, with the hidden row the head reads (`h_final`) and what the recurrences keep of the
//!   chunk of 64 positions it is in: the same prompt again runs only the head, and a prompt that
//!   goes on from there resumes at its end at a full pair, or anywhere at 4,096 positions.
//! - **Parking.** At 262,144 positions a prompt another conversation pushes off the card goes to
//!   a parking slot (`--prefix-park-gb`), by whole 16,384-row chunks of the 32 pinned caches.
//!
//! Every copy is an eDMA program prepared at load. Nothing is allocated per request.
use super::{
    layout::{kv, Layout},
    step::stagger,
    Result, KV_CHUNK, LONG,
};
use crate::engine::{
    direct_host::SavedRows,
    direct_files::{self, Contents, Disk},
    direct_prefix::{self, park_from, Compact, LiveState, Rows, Snapshots},
    insight::direct::InPlace,
    qwen3::{park_tier::{ParkPlan, ParkReport}, prefix_cache::{image_limit, ImageId, Plan, PrefixCache, PrefixStats, Reuse as Kind}},
    rope::{positions_id, Positions},
};
use crate::engine::shared::lease::Lease;
use g2cf_exec::{
    arena::{Arena, Span},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
};

pub(super) const BACKUP: &str = "#prefix";
/// Rows of one full pair of 256-row tiles.
pub(super) const INTERVAL: usize = 2 * stagger::ROWS;

/// Rows between two kept positions: a full pair of 256-row tiles, or two 512-row tiles, whether
/// they run one layer apart (`tall_pairs`) or one after the other: every kept position is then
/// the end of a part that wrote the odd bank, and so is a resume position.
// TODO(rusty-bends-overhaul): every multiple of this below the last full pair of a prompt is
// the end of a prompt part, in the odd bank, for a pass that starts at another multiple.
pub(super) fn kept_rows(tall: bool) -> usize {
    if tall {
        2 * INTERVAL
    } else {
        INTERVAL
    }
}
/// Kept positions (besides the exact end): three at 262,144 positions (the table's anchor and
/// the ladder behind it, so that a next turn that rewrites a few rows below the last kept
/// position still resumes one or three pairs back, not from row 0), one at 4,096, where a cold
/// read is cheap.
// TODO(rusty-bends-overhaul): the reservation, the table and the command bill all use this
// count for a layout of the same context.
pub(super) const fn slots(long: bool) -> u64 {
    if long {
        3
    } else {
        1
    }
}
/// Bytes of a row of a drafter's cache.
const DRAFT_ROW: u64 = 2048;
/// Bytes of a recurrent layer's state in front of a chunk and of its convolution rows, in FP32.
fn recurrent_fields(l: &Layout) -> [(&'static str, u64); 2] {
    let [_, values] = l.geom.recurrence;
    let [qkv, _] = l.geom.recurrent_widths();
    [("gs_out", values * 128 * 128 * 4), ("cs_out", qkv * 3 * 4)]
}
/// Bytes of one bank of the recurrent state (none for a model of attention layers alone).
fn frame_bytes(l: &Layout) -> u64 {
    l.geom.recurrent().count() as u64 * recurrent_fields(l).iter().map(|f| f.1).sum::<u64>()
}
/// What the recurrences keep of a chunk of positions, a half of each field per slot: the state in
/// front of it, and the keys and the pending rows of its positions so far.
const CHUNK_FIELDS: [&str; 3] = ["gs", "gk", "gd"];

/// Which half of those holds the chunk position `at` is in.
fn chunk_slot(at: usize) -> usize {
    at / crate::engine::direct_gdn::CHUNK as usize % 2
}

/// The halves of slot `slot` of every recurrent layer, one field after another.
fn chunk_state(l: &Layout, slab: Span, slot: usize) -> Result<Vec<Span>> {
    let mut spans = Vec::new();
    for name in CHUNK_FIELDS {
        let mut part = Vec::new();
        for layer in l.geom.recurrent() {
            let f = l.fields.get(&format!("L{layer}_{name}")).ok_or("missing chunk state")?;
            if slot > 1 || f.offset < l.weight_bytes || f.offset + f.bytes > l.state_end || !f.bytes.is_multiple_of(256) {
                return Err("chunk state outside state".into());
            }
            part.push(slab.subspan(f.offset + slot as u64 * (f.bytes / 2), f.bytes / 2)?);
        }
        part.sort_by_key(|a| a.address());
        spans.extend(part);
    }
    Ok(spans)
}

/// The state the exact end keeps, when the last tile wrote bank `odd` and the next position is in a
/// chunk of `slot`, in copy order.
// TODO(rusty-bends-overhaul): the end holds every byte the next step reads: the convolution rows of
// its bank, the chunk's own slot, the copied K/V and the hidden row, each once.
fn end_state(l: &Layout, slab: Span, odd: bool, slot: usize) -> Result<Vec<Span>> {
    let layers = l.geom.recurrent().count();
    // (the first spans of a kept position are the states in front of an even chunk)
    let kept = live(l, slab, odd)?;
    let mut spans = chunk_state(l, slab, slot)?;
    spans.extend(&kept[layers..]);
    if spans.iter().enumerate().any(|(i, a)| spans[..i].iter().any(|b| a.overlaps(*b))) {
        return Err("overlapping Direct end state".into());
    }
    spans.push(h_final(l, slab)?);
    if spans.iter().map(|s| s.bytes()).sum::<u64>() != end_bytes(l)? {
        return Err("unexpected Direct end state".into());
    }
    Ok(spans)
}

/// Bytes of the exact end: a kept position, the rest of a chunk's state and the hidden row.
fn end_bytes(l: &Layout) -> Result<u64> {
    let mut rest = 0;
    for layer in l.geom.recurrent() {
        for name in &CHUNK_FIELDS[1..] {
            rest += l.fields.get(&format!("L{layer}_{name}")).ok_or("missing chunk state")?.bytes / 2;
        }
    }
    Ok(state_bytes(l)? + rest + l.hidden_row())
}

/// Rows of one parked chunk of a pinned cache: four 4,096-key pages, 32 MiB.
const PARK_CHUNK: u64 = 16_384;
/// The order kept K/V fields are copied in: one kind after another, each by address, so that
/// evenly spaced fields of one kind move as one pitched transfer.
const KINDS: [&str; 4] = ["_kcache", "_vcache", "_kblk", "_vblk"];
/// Where a layout is placed to plan its copies without a card.
const PLAN_BASE: u64 = 0x1001_6000_8000_0000;

/// The K/V fields a kept position copies, `(kind, offset, bytes)` in copy order. At 262,144
/// positions the target's caches stay in place (`pinned`); at 4,096 every one is copied.
// TODO(rusty-bends-overhaul): every attention cache of the target and of the drafter (none of
// a seed) is either pinned in place inside `pinned_kv` at the full context or copied, and each
// copied field lies inside the state, whole 128-byte lines, at the height of its ring.
pub(super) fn copied_kv(l: &Layout) -> Result<Vec<(usize, u64, u64)>> {
    let mut out = Vec::new();
    let mut caches = 0;
    for (name, f) in &l.fields {
        if !kv(name) {
            continue;
        }
        if f.offset < l.weight_bytes
            || f.offset.checked_add(f.bytes).is_none_or(|e| e > l.state_end)
            || f.bytes == 0
            || !f.bytes.is_multiple_of(128)
        {
            return Err("prefix KV range".into());
        }
        if name.ends_with("cache") {
            caches += 1;
            if l.long() && name.starts_with('L') {
                let [key, value] = l.kv_row();
                let row = if name.ends_with("_kcache") { key } else { value };
                if f.bytes != l.kv_rows() * row || f.offset + f.bytes > l.weight_bytes + l.pinned_kv {
                    return Err("invalid in-place prefix bank".into());
                }
                continue;
            }
            // (at 4,096 positions the target's caches are copied whole too, FP8 values with the rest
            // of their field)
            let (rows, row) = if name.starts_with('L') { (KV_CHUNK, l.geom.kv_width() * 2) } else { (l.geom.draft_context, DRAFT_ROW) };
            if f.bytes != rows * row {
                return Err("unexpected prefix KV height".into());
            }
        }
        let kind = KINDS.iter().position(|k| name.ends_with(k)).ok_or("unknown K/V field")?;
        out.push((kind, f.offset, f.bytes));
    }
    // TODO(rusty-bends-overhaul): a seed prefix holds every target cache and
    // no drafter cache, so a seed and a K=0 request share one saved prefix.
    let drafter = if l.seed { 0 } else { l.geom.draft_layers };
    if l.seed == (l.geom.draft_layers > 0) || caches != 2 * (l.geom.attention.len() + drafter) {
        return Err("incomplete prefix KV".into());
    }
    out.sort_unstable();
    Ok(out)
}

/// Bytes of one kept position: the odd bank's frame and the copied K/V. A model that keeps all it
/// has in pinned caches (attention layers alone, no drafter) copies its hidden row, which the next
/// tile writes again: the shared table, parking and store hold some state for every position.
pub(super) fn state_bytes(l: &Layout) -> Result<u64> {
    copied_kv(l)?
        .iter()
        .try_fold(frame_bytes(l), |n, &(_, _, b)| n.checked_add(b))
        .map(|n| if n == 0 { l.hidden_row() } else { n })
        .ok_or_else(|| "bad Direct prefix extent".into())
}

/// Bytes of the prefix reservation: [`slots`] kept positions, then the exact end.
// TODO(rusty-bends-overhaul): the reservation holds every slot and the end, whole lines.
pub(super) fn size(l: &Layout) -> Result<u64> {
    state_bytes(l)?
        .checked_mul(slots(l.long()))
        .and_then(|n| n.checked_add(end_bytes(l).ok()?))
        .filter(|n| n.is_multiple_of(128))
        .ok_or_else(|| "bad Direct prefix extent".into())
}

/// The recurrent state of one bank: every Gated DeltaNet layer's state, then its convolution
/// rows, each by layer number or in address order (the model arena places layers in tensor-name order, which may
/// differ from numeric order; evenly spaced layers move as one pitched transfer).
pub(super) fn frame(l: &Layout, slab: Span, odd: bool, by_address: bool) -> Result<Vec<Span>> {
    let view = l.bind(slab, stagger::ROWS as u32, odd)?;
    let mut spans = Vec::new();
    for (label, n) in recurrent_fields(l) {
        let mut part = Vec::new();
        for layer in l.geom.recurrent() {
            part.push(view.part(&format!("L{layer}_{label}"), n)?);
        }
        if by_address {
            part.sort_by_key(|a| a.address());
        }
        for a in &part {
            if a.address() < slab.address() + l.weight_bytes || a.address() + n > slab.address() + l.state_end {
                return Err("recurrent prefix view outside state".into());
            }
        }
        spans.extend(part);
    }
    Ok(spans)
}

/// The live state of a kept position whose last tile wrote bank `odd`, in copy order.
// TODO(rusty-bends-overhaul): the spans are disjoint, inside the state, and none is a pinned
// cache: a restore never writes a row the table says the card holds.
pub(super) fn live(l: &Layout, slab: Span, odd: bool) -> Result<Vec<Span>> {
    let mut spans = frame(l, slab, odd, true)?;
    for (_, offset, bytes) in copied_kv(l)? {
        spans.push(slab.subspan(offset, bytes)?);
    }
    if spans.is_empty() {
        spans.push(h_final(l, slab)?);
    }
    let sum: u64 = spans.iter().map(|s| s.bytes()).sum();
    if sum != state_bytes(l)? || spans.iter().enumerate().any(|(i, a)| spans[..i].iter().any(|b| a.overlaps(*b))) {
        return Err("overlapping Direct prefix state".into());
    }
    Ok(spans)
}

/// The prompt's last hidden row, in the work area below the reservation.
fn h_final(l: &Layout, slab: Span) -> Result<Span> {
    let b = l.fields.get(BACKUP).ok_or("missing prefix allocation")?;
    let h = l.fields.get("h_final").ok_or("no prompt output")?;
    let row = l.hidden_row();
    if h.bytes < row || h.offset < l.state_end || h.offset.checked_add(row).is_none_or(|n| n > b.offset) {
        return Err("prefix hidden row outside work area".into());
    }
    Ok(slab.subspan(h.offset, row)?)
}

/// The pinned caches of a long layout, as the rows prefix parking moves (`None` at 4,096
/// positions: there every kept position holds all K/V).
// TODO(rusty-bends-overhaul): the rows are every pinned cache, each whole 16,384-row chunks,
// and none of them is part of the live state a kept position copies.
pub(super) fn rows(l: &Layout, slab: Span) -> Result<Option<Rows>> {
    if !l.long() {
        return Ok(None);
    }
    let mut caches = [pinned(l, slab, "_kcache")?, pinned(l, slab, "_vcache")?].concat();
    // (caches of one size next to each other move in few commands)
    caches.sort_by_key(|a| (std::cmp::Reverse(a.bytes()), a.address()));
    if !l.kv_rows().is_multiple_of(PARK_CHUNK) {
        return Err("pinned K/V of no whole parking chunks".into());
    }
    let rows = Rows { caches, chunks: l.kv_rows() / PARK_CHUNK, chunk_rows: PARK_CHUNK, compact: Some(slab) };
    rows.chunk_each()?;
    Ok(Some(rows))
}

/// The pinned key or value caches of a long layout, in the order of its layers.
fn pinned(l: &Layout, slab: Span, kind: &str) -> Result<Vec<Span>> {
    l.geom
        .attention
        .iter()
        .map(|i| {
            let f = l.fields.get(&format!("L{i}{kind}")).ok_or("incomplete pinned K/V")?;
            Ok(slab.subspan(f.offset, f.bytes)?)
        })
        .collect()
}

/// The same rows for host memory: a row of either cache holds every head of a position, and the
/// values of FP8 lie permuted within 256 rows, those of BF16 within 128.
// TODO(rusty-bends-overhaul): the lanes of a load name the same rows in the same order; `block` is a multiple of the rows the prep kernel permutes.
pub(super) fn saved_rows(l: &Layout, slab: Span) -> Result<Option<Vec<SavedRows>>> {
    if !l.long() {
        return Ok(None);
    }
    use crate::{engine::direct_pages::joint::Numbers, verified::{kv_vperm_rows, KvDtype}};
    let [key, value] = l.kv_row();
    let values = if l.numbers() == Numbers::Bf16 { KvDtype::KvBf16 } else { KvDtype::KvFp8 };
    let saved = |kind: &str, row_bytes: u64, format: KvDtype| -> Result<SavedRows> {
        Ok(SavedRows { caches: pinned(l, slab, kind)?, chunk_rows: KV_CHUNK, heads: 1, row_bytes, block: kv_vperm_rows(format) })
    };
    Ok(Some(vec![saved("_kcache", key, KvDtype::KvBf16)?, saved("_vcache", value, values)?]))
}

/// `l` placed where its copies are planned without a card.
fn plan_slab(l: &Layout) -> Result<Span> {
    Ok(Arena::hbm(PLAN_BASE, l.bytes)?.backing())
}

/// The HBM a load of `cfg` may plan (`direct_hbm::limit_opt_for`), resolving `cfg`'s own PCI
/// placement or default card.
pub(super) fn usable_for(cfg: &crate::engine::EngineConfig) -> std::result::Result<Option<u64>, String> {
    crate::engine::direct_hbm::limit_opt_for(cfg)
}

/// The prefix parking of a load of `l` (`--prefix-park-gb`): the plan a worker was told, or
/// what was asked beside `base` bytes of the rest of the plan in the card's HBM. It parks
/// nothing, with a log line, when not even one slot fits and where it does not apply.
pub(super) fn park_for(cfg: &crate::engine::EngineConfig, l: &Layout, base: u64) -> Result<Option<ParkPlan>> {
    let ask = cfg.park.as_ref();
    if cfg.park_told.is_none() && ask.is_none() {
        return Ok(None);
    }
    if !l.fields.contains_key(BACKUP) {
        direct_prefix::note("[gaudium] Qwen3.8 Direct prefix park: off (it parks the positions prefix reuse keeps, and this load keeps none)".into());
        return Ok(None);
    }
    let Some(rows) = rows(l, plan_slab(l)?)? else {
        direct_prefix::note("[gaudium] Qwen3.8 Direct prefix park: off at 4,096 positions (a kept position holds all of a prompt's K/V there)".into());
        return Ok(None);
    };
    let usable = match cfg.park_told {
        Some(_) => None,
        None => usable_for(cfg)?,
    };
    park_from("Qwen3.8 Direct", cfg.park_told, ask, &rows, kept_rows(l.tall()) as u64, state_bytes(l)?, slots(l.long()), base, usable)
        .map_err(|e| format!("Qwen3.8 Direct prefix park: {e}").into())
}

/// The banks and the chunk slots an exact end may be in, a program out and one back for each. A
/// model without a recurrence has no chunk.
fn end_programs(l: &Layout) -> impl Iterator<Item = (bool, usize)> {
    let slots = if l.geom.recurs() { 2 } else { 1 };
    [false, true].into_iter().flat_map(move |odd| (0..slots).map(move |slot| (odd, slot)))
}

/// Command pages of the prefix copies of `l` (kept positions and the exact end of both
/// parities) and of the parking copies of `park`, both ways.
pub(super) fn pages(l: &Layout, park: Option<&ParkPlan>) -> Result<[usize; 2]> {
    let slab = plan_slab(l)?;
    let sb = state_bytes(l)?;
    let place = Arena::hbm(PLAN_BASE + l.bytes.next_multiple_of(1 << 30), end_bytes(l)?.next_multiple_of(4096))?.backing();
    let odd = live(l, slab, true)?;
    let kept = direct_prefix::pages(&direct_prefix::transfers(
        &direct_prefix::moves(&odd, place.subspan(0, sb)?)?,
        [slab, place],
    )?) * slots(l.long()) as usize;
    let mut end = 0;
    for (parity, slot) in end_programs(l) {
        let spans = end_state(l, slab, parity, slot)?;
        let to = place.subspan(0, end_bytes(l)?)?;
        end += direct_prefix::pages(&direct_prefix::transfers(&direct_prefix::moves(&spans, to)?, [slab, place])?);
    }
    let parked = match (park, rows(l, slab)?) {
        (Some(p), Some(rows)) => {
            let arena = Arena::hbm(place.address() + place.bytes().next_multiple_of(1 << 30), p.bytes())?.backing();
            direct_prefix::park_pages(&rows, &odd, *p, arena)?
        }
        _ => 0,
    };
    Ok([kept + end, parked])
}

/// What the K/V rows of a request hold besides its tokens: the form of its positions, then its
/// images. Rows below the first difference are shared, on the card and in a parking slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Marks {
    positions: Positions,
    ids: Vec<ImageId>,
}

impl Marks {
    pub(super) fn new(positions: Positions, steer: Option<ImageId>, images: &[ImageId]) -> Self {
        Self {
            positions,
            ids: positions_id(positions)
                .into_iter()
                .chain(steer)
                .chain(images.iter().copied())
                .collect(),
        }
    }

    fn pictures(&self) -> bool {
        self.ids.iter().any(|i| i.len > 0)
    }
}

/// The exact end the last prompt left: its tokens, the bank its last tile wrote, and whether
/// it ran the drafter's context (`full`: a request that runs it may take this state).
#[derive(Clone, Debug, PartialEq, Eq)]
struct End {
    ids: Vec<u32>,
    marks: Marks,
    odd: bool,
    full: bool,
    /// It was only read ahead: no request has asked for it yet.
    ahead: bool,
}

/// Where a request's prompt pass starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum From {
    Cold,
    /// A kept position (odd bank).
    Slot(usize),
    /// The exact end, in its bank.
    End(bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Start {
    /// Rows of the prompt the restored state covers.
    pub rows: usize,
    /// The bank the next prompt tile reads (the end's own when the whole prompt is restored).
    pub odd: bool,
    /// Tokens the prompt shares with what the card held.
    pub common: usize,
    pub from: From,
}

/// One request's use of the table.
struct Run {
    /// It is read ahead ([`Kind::Ahead`]).
    ahead: bool,
    prompt: Vec<i32>,
    plan: Plan,
    /// Rows drained, and whole tiles kept on the way.
    rows: u64,
    captured: Vec<u64>,
    /// Planned positions the pass went by without keeping them.
    passed: Vec<u64>,
    marks: Marks,
}

/// What Qwen3.8 Direct decides about reuse, on the shared table (`PrefixCache`), without the
/// card: which state a request starts from, which positions it keeps, and what stays valid.
pub(super) struct Book {
    long: bool,
    /// The context served: no prompt reaches past it.
    limit: usize,
    /// The model has recurrent layers (`runtime::one_tile`).
    recurs: bool,
    /// Rows between two kept positions ([`kept_rows`]).
    tile: usize,
    end: Option<End>,
    /// The table's kept positions hold the drafter's context (or the load has no drafter).
    held_full: bool,
    /// What a restore from a parking slot left for the plan.
    restored: Option<(u64, u64)>,
    run: Option<Run>,
}

impl Book {
    pub(super) fn new(long: bool, tall: bool, recurs: bool) -> Self {
        let limit = if long { LONG } else { KV_CHUNK } as usize;
        Self { long, limit, recurs, tile: kept_rows(tall), end: None, held_full: true, restored: None, run: None }
    }

    /// The same, serving a context of `limit` positions.
    fn serving(self, limit: u64) -> Self {
        Self { limit: limit as usize, ..self }
    }

    fn limit(&self) -> usize {
        self.limit
    }

    /// The held prompt may be parked: its kept state is one any later request may take.
    pub(super) fn may_park(&self) -> bool {
        self.held_full
    }

    /// A parked prompt came back (`restored`, for the plan): it was parked only whole.
    pub(super) fn unparked(&mut self, restored: Option<(u64, u64)>) {
        if restored.is_some() {
            self.held_full = true;
        }
        self.restored = restored;
    }

    // TODO(rusty-bends-overhaul): the end covers only a verified common prefix with the
    // required context; at 262,144 positions the rows it does not copy are still the ones its
    // run wrote (no request has written a row below its end since). A longer prompt goes on from
    // the end where a cold read reaches the same K/V: from a full pair, or at 4,096 positions from
    // any row. The recurrence itself is the same however its rows are cut into tiles.
    // TODO(rusty-bends-overhaul): rows written with one form of positions never resume a request
    // of the other.
    fn end_rows(&self, table: &PrefixCache, prompt: &[u32], need_full: bool, marks: &Marks) -> Option<(usize, usize, bool)> {
        let end = self.end.as_ref()?;
        if self.long {
            let (held, images) = table.held();
            if image_limit(images, &end.marks.ids) < end.ids.len() as u64 || held.len() < end.ids.len() || held.iter().zip(&end.ids).any(|(&a, &b)| a as u32 != b) {
                return None;
            }
        }
        let common = end.ids.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let common = common.min(usize::try_from(image_limit(&end.marks.ids, &marks.ids)).unwrap_or(usize::MAX));
        if common == 0 || (need_full && !end.full) || prompt.len() > self.limit() || common != end.ids.len() {
            return Some((0, common, end.odd));
        }
        let compatible = common == prompt.len()
            || (common.is_multiple_of(self.tile) && end.odd)
            || !(self.long || end.marks.pictures() || marks.pictures());
        // TODO(rusty-bends-overhaul): no tile of the rest, with its padding, passes the context.
        let (mut pos, mut last) = (common, common);
        while pos < prompt.len() {
            let (w, rows) = super::runtime::one_tile(self.recurs, pos, prompt.len() - pos);
            last = pos + w;
            pos += rows;
        }
        Some((if compatible && last <= self.limit() { common } else { 0 }, common, end.odd))
    }

    /// Plan a request (after any parking, before its state is restored). `wanted`: it may reuse
    /// (`cache_prompt`); `spine`: it runs the drafter's context; `seed`: the load
    /// has no drafter.
    // TODO(rusty-bends-overhaul): a request starts from at most one restored state, at a row
    // before its last; a request that runs the drafter's context starts only from a state that
    // holds it; a request that may not reuse leaves no kept position behind.
    pub(super) fn begin(
        &mut self,
        table: &mut PrefixCache,
        prompt: &[u32],
        kind: impl Into<Kind>,
        spine: bool,
        seed: bool,
        marks: &Marks,
    ) -> Result<Start> {
        let kind = kind.into();
        self.run = None;
        let restored = self.restored.take();
        if kind == Kind::Not {
            table.clear();
            self.held_full = true;
            if self.long {
                self.end = None;
            }
            return Ok(Start { rows: 0, odd: false, common: 0, from: From::Cold });
        }
        if kind == Kind::Asked {
            self.end_asked();
        }
        let ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        // TODO(rusty-bends-overhaul): a request that goes on from nothing does not from an end either.
        let end = self.end_rows(table, prompt, spine, marks).map(|(rows, common, odd)| (if kind.wanted() { rows } else { 0 }, common, odd));
        if spine && !self.held_full {
            // kept without the drafter's context: start over, and keep this request's
            table.clear();
            self.held_full = true;
        }
        let plan = table.plan_from(&ids, &marks.ids, kind, false, restored);
        if plan.resume >= ids.len() as u64 || (plan.resume > 0) != plan.resume_slot.is_some() || plan.resume > 0 && plan.resume >= plan.lcp {
            table.clear();
            return Err("invalid Direct prefix match".into());
        }
        let retained_full = self.held_full || table.held_slots().is_empty();
        let (e, end_common, end_odd) = end.unwrap_or((0, 0, false));
        let start = if e > plan.resume as usize {
            let odd = if e == prompt.len() { end_odd } else { !end_odd };
            Start { rows: e, odd, common: e.max(plan.lcp as usize), from: From::End(end_odd) }
        } else if let Some(i) = plan.resume_slot {
            Start { rows: plan.resume as usize, odd: false, common: (plan.lcp as usize).max(end_common), from: From::Slot(i) }
        } else {
            Start { rows: 0, odd: false, common: (plan.lcp as usize).max(end_common), from: From::Cold }
        };
        let resumed_full = match start.from {
            From::Cold => true,
            From::Slot(_) => self.held_full,
            From::End(_) => self.end.as_ref().is_some_and(|e| e.full),
        };
        self.held_full = (spine || seed) && resumed_full && retained_full;
        // the rows below a kept end at 262,144 positions are rewritten unless this one starts
        // at or past it
        if self.long && self.end.as_ref().is_some_and(|e| start.rows < e.ids.len()) {
            self.end = None;
        }
        if let (From::End(_), true, Some(e)) = (start.from, kind.keeps(), self.end.as_mut()) {
            e.ahead = false;
        }
        self.run = Some(Run { ahead: kind == Kind::Ahead, prompt: ids, plan, rows: start.rows as u64, captured: Vec::new(), passed: Vec::new(), marks: marks.clone() });
        Ok(start)
    }

    /// A prompt tile drained, ending at `end` rows in bank `odd`. `eligible`: its state is one a
    /// cold read reaches there (a full pair, or any tile of a long context) and holds the
    /// drafter context a resume reads. Returns the slot to copy the state into now; the caller
    /// reports the copy with [`Self::captured`]. A planned position the part ended past, or
    /// ended at in a state a cold read does not reach there, is dropped alone (prompt parts of
    /// 1,024 rows end on every other boundary): the plan's other positions are still kept.
    // TODO(rusty-bends-overhaul): a kept position is written only at its own boundary, from the
    // odd bank, behind a drained tile; a planned position the pass goes by unwritten is never
    // readable, and the others are still written in order.
    pub(super) fn part_done(&mut self, table: &mut PrefixCache, end: usize, odd: bool, eligible: bool) -> Option<usize> {
        let tile = self.tile as u64;
        let run = self.run.as_mut()?;
        let end = end as u64;
        run.rows = run.rows.max(end);
        loop {
            let (k, i) = run
                .plan
                .captures
                .iter()
                .filter(|&&(k, _)| !run.captured.contains(&k) && !run.passed.contains(&k))
                .min_by_key(|&&(k, _)| k)
                .copied()?;
            if end < k * tile {
                return None;
            }
            if end == k * tile && odd && eligible {
                return Some(i);
            }
            table.skip_capture(i);
            run.passed.push(k);
        }
    }

    /// The state after `end` rows is in its slot.
    pub(super) fn captured(&mut self, table: &mut PrefixCache, end: usize) {
        if let Some(run) = self.run.as_mut() {
            let k = end as u64 / self.tile as u64;
            run.captured.push(k);
            table.tiles_done(&run.prompt, &run.marks.ids, k);
        }
    }

    /// The end is about to be overwritten.
    pub(super) fn end_lost(&mut self) {
        self.end = None;
    }

    /// An end that was only read ahead goes. (The end says so itself: at 4,096 positions it outlives the
    /// table, which then speaks of another prompt.)
    // TODO(rusty-bends-overhaul): no request that may not go on from rows read ahead starts at such an end.
    fn end_asked(&mut self) {
        self.end.take_if(|e| e.ahead);
    }

    /// The whole prompt ran into bank `odd`, and its end is copied out.
    pub(super) fn end_saved(&mut self, prompt: &[u32], odd: bool) {
        if let Some(run) = &self.run {
            self.end = Some(End { ids: prompt.to_vec(), marks: run.marks.clone(), odd, full: self.held_full, ahead: run.ahead });
        }
    }

    /// The request ended (`ok`: without an error; its prompt rows up to the last drained tile
    /// are on the card). A failed request leaves nothing kept.
    // TODO(rusty-bends-overhaul): after a failure no kept state is readable; after success the
    // table holds the rows the pass drained, and never a position at the prompt's end that
    // another run wrote.
    pub(super) fn close(&mut self, table: &mut PrefixCache, ok: bool) {
        let Some(run) = self.run.take() else {
            if !ok {
                table.clear();
                self.end = None;
            }
            return;
        };
        if !ok {
            table.request_end(false, 0);
            self.end = None;
            self.held_full = true;
            return;
        }
        let rows = held_rows(&run, run.rows, self.tile as u64);
        table.prefill_end(&run.prompt, &run.marks.ids, rows);
        table.request_end(true, rows);
    }

    /// Whether a request is open (between `begin` and `close`).
    pub(super) fn running(&self) -> bool {
        self.run.is_some()
    }
}

/// Rows of `run` the table may hold after `rows` drained: all of them, but one short of a
/// boundary this run did not keep (a position held there from another run, whose rows below it
/// this one rewrote, would be taken again otherwise).
fn held_rows(run: &Run, rows: u64, tile: u64) -> u64 {
    if rows > 0 && rows.is_multiple_of(tile) && !run.captured.contains(&(rows / tile)) {
        rows - 1
    } else {
        rows
    }
}

/// Prompt reuse of a Qwen3.8 Direct load: the decisions, the shared table and parking, and the
/// copies of the exact end.
pub(super) struct Reuse {
    kept: Snapshots,
    /// Per bank and chunk slot: the end's copies out and back.
    end: [[[Vec<PreparedDag>; 2]; 2]; 2],
    /// The model has recurrent layers, whose chunk an end is in.
    recurs: bool,
    book: Book,
    counts: Counts,
}

/// The prompts on disk of this load (`--prompt-store`), keyed by all that decides the bytes of its
/// K/V rows and state but the tokens.
// TODO(rusty-bends-overhaul): two loads of one build with equal keys write the same bytes for the
// same prompt.
pub(super) fn disk(load: &super::engine::Load, l: &Layout, slab: ResidentBuffer) -> Result<Option<Disk>> {
    use crate::prompt_store::FLAG_DIR;
    // (several lanes have theirs behind host memory: `direct_files::Files`)
    let Some(cfg) = load.cfg.prompt_store.as_ref().filter(|_| load.cfg.lanes <= 1) else {
        return Ok(None);
    };
    let rows = match saved_rows(l, slab.span())? {
        Some(rows) if l.fields.contains_key(BACKUP) => rows,
        _ => {
            eprintln!("[gaudium] saved prompts: off ({FLAG_DIR} needs a context above {KV_CHUNK} positions and a kept prompt position, and this load of {} positions keeps none)", l.context());
            return Ok(None);
        }
    };
    let draft = match &load.proposals {
        super::engine::Proposals::Drafter { draft, block } => Some((draft.as_path(), if block.fp8() { "FP8" } else { "BF16" })),
        _ => None,
    };
    let drafter = copied_kv(l)?.into_iter().map(|(_, at, n)| Ok(slab.span().subspan(at, n)?)).collect::<Result<_>>()?;
    let of = Contents { rows, group: GROUP, state: frame(l, slab.span(), true, false)?, drafter };
    let drafter = of.drafter(draft.map(|d| d.0), draft.map_or("", |d| d.1))?;
    let stores = stores(load, l, cfg, &of)?.into_iter().map(|s| s.with_drafter(drafter.clone())).collect();
    Ok(Some(Disk::new(cfg, stores, vec![slab], of)?))
}

/// Rows of a group of a saved prompt: the smallest of a load's prompt tiles that keep positions.
pub(super) const GROUP: u64 = INTERVAL as u64;
/// Rows between the positions that every load goes on from ([`kept_rows`]).
pub(super) const EVERY: u64 = 2 * INTERVAL as u64;

/// The stores of a load's prompts, of one lane or of several, one for each form of positions.
pub(super) fn stores(load: &super::engine::Load, l: &Layout, cfg: &crate::prompt_store::Config, of: &Contents) -> Result<Vec<crate::prompt_store::Store>> {
    use crate::{engine::direct_pages::joint::Numbers, prompt_store::{Key, Store}, synapse::recipe_cache::Sha256};
    let weights = direct_files::weights(&load.cfg, load.model.fp8_weights);
    let kv = match l.numbers() {
        Numbers::Fp8 => format!("FP8, position gain {}", load.rope.gain(load.cfg.max_ctx)),
        n => n.name().into(),
    };
    let tiles = match (l.tall(), super::runtime::early_tiles()) {
        (false, _) => "256 rows",
        (true, true) => "512 rows",
        (true, false) => "512 rows, 256 below row 4096",
    }
    .to_string();
    let identity = direct_files::identity("Qwen3.8 Direct 3", &load.cfg.kernels_dir, &["GAUDIUM_DIRECT_"], &load.cfg.model_dir)?;
    let stores = [Positions::Native, Positions::Long].map(|p| {
        let rope = load.rope.rope(p);
        let mut h = Sha256::new();
        rope.inv.iter().for_each(|f| h.update_u64(f.to_bits()));
        let mut key = identity.clone();
        key.extend([
            ("prompt tiles", tiles.clone()),
            ("weights", weights.clone()),
            ("K/V", kv.clone()),
            ("positions", format!("{} frequencies {}, magnitude {}", rope.inv.len(), &h.finalize_hex()[..16], rope.magnitude)),
            ("layout", of.layout()),
        ]);
        Ok(Store::new(cfg, Key(key)))
    });
    stores.into_iter().collect()
}

/// Prompt reuse of the load's requests. The table counts only its kept positions: a request may
/// also start from the exact end, and one that may not reuse never reaches the table.
#[derive(Default)]
struct Counts(PrefixStats);

impl Counts {
    fn add(&mut self, prompt: usize, start: &Start) {
        let s = &mut self.0;
        s.requests += 1;
        s.hits += u64::from(start.rows > 0);
        s.reused_rows += start.rows as u64;
        (s.last_prompt_rows, s.last_reused_rows, s.last_lcp) = (prompt as u64, start.rows as u64, start.common as u64);
    }

    /// `table`: the slots and what they hold now.
    fn over(&self, table: PrefixStats) -> PrefixStats {
        let PrefixStats { slots, slot_bytes, held_positions, held_rows, tile, ahead_rows, host, files, .. } = table;
        PrefixStats { slots, slot_bytes, held_positions, held_rows, tile, ahead_rows, host, files, ..self.0 }
    }
}

fn guard(lease: &Lease) -> impl Fn() -> std::result::Result<(), String> + '_ {
    move || lease.before_program().map_err(|e| e.to_string())
}

impl Reuse {
    /// Prepares every copy of the reservation of `l` in `slab`, and of `park` (`None`: the
    /// layout reserves nothing for prompt reuse).
    pub(super) fn build(s: &mut DagSession, l: &Layout, slab: Span, park: Option<ParkPlan>, lease: &Lease) -> Result<Option<Self>> {
        let Some(b) = l.fields.get(BACKUP) else {
            return Ok(None);
        };
        if b.bytes != size(l)? || b.offset < l.state_end || slab.bytes() < l.bytes {
            return Err("prefix layout mismatch".into());
        }
        let g = guard(lease);
        let area = slab.subspan(b.offset, b.bytes)?;
        let sb = state_bytes(l)?;
        let odd = live(l, slab, true)?;
        let compact = Compact { live: &odd, within: slab };
        let n = slots(l.long());
        let table = PrefixCache::new(kept_rows(l.tall()) as u64, n, sb, true, 0);
        let mut kept = Snapshots::prepare_in(s, table, &compact, area.subspan(0, n * sb)?, &g)?;
        let place = area.subspan(n * sb, end_bytes(l)?)?;
        let mut end: [[[Vec<PreparedDag>; 2]; 2]; 2] = Default::default();
        for (bank, slot) in end_programs(l) {
            let spans = end_state(l, slab, bank, slot)?;
            end[usize::from(bank)][slot] = Compact { live: &spans, within: slab }.copies(s, place)?;
        }
        if let Some(plan) = park {
            let rows = rows(l, slab)?.ok_or("prefix parking needs the pinned K/V of the full context")?;
            kept = kept.with_parking(s, rows, &compact, plan, &g)?;
        }
        Ok(Some(Self { kept, end, recurs: l.geom.recurs(), book: Book::new(l.long(), l.tall(), l.geom.recurs()).serving(l.context()), counts: Counts::default() }))
    }

    /// Host memory behind the kept positions (`--cache-ram`), for a load whose rows are in the
    /// pinned caches.
    pub(super) fn with_host(mut self, s: &mut DagSession, l: &Layout, slab: ResidentBuffer, lease: &Lease) -> Result<Self> {
        let Some(host) = saved_rows(l, slab.span())? else {
            return Ok(self);
        };
        self.kept = self.kept.with_host(s, &host, &[slab], &guard(lease))?.saving_behind(EVERY);
        Ok(self)
    }

    /// Before a step that writes from row `row` on ([`Snapshots::before_step`]).
    pub(super) fn before_step(&mut self, s: &mut DagSession, lease: &Lease, row: usize) -> Result<()> {
        self.kept.before_step(s, row as u64, &guard(lease))
    }

    /// While no request waits: copies the held prompt to host memory and disk, until `stop` says one does.
    pub(super) fn idle(&mut self, s: &mut DagSession, lease: &Lease, stop: &mut dyn FnMut() -> bool) -> Result<()> {
        self.kept.idle(s, self.book.may_park(), stop, &guard(lease))
    }

    pub(super) fn with_disk(self, disk: Option<Disk>) -> Result<Self> {
        Ok(Self { kept: self.kept.with_disk(disk)?, ..self })
    }

    /// The row a prompt of `len` tokens is saved to disk at.
    pub(super) fn save_row(&self, len: usize, marks: &Marks) -> Option<usize> {
        self.kept.saves_at(len as u64, &marks.ids).map(|r| r as usize)
    }

    pub(super) fn verify(&self, s: &mut DagSession) -> Result<()> {
        self.kept.verify(s)?;
        for program in self.end.iter().flatten().flatten().flatten() {
            s.verify_program(program)?;
        }
        Ok(())
    }

    /// The copies of the end of a prompt of `rows` rows whose last tile wrote `bank`.
    fn run_end(&self, s: &mut DagSession, lease: &Lease, (bank, rows): (bool, usize), save: bool) -> Result<()> {
        let slot = if self.recurs { chunk_slot(rows) } else { 0 };
        for program in &self.end[usize::from(bank)][slot][usize::from(!save)] {
            lease.before_program()?;
            let r = s.run(program)?;
            if r.mme_patched != 0 || r.mme_skipped != 0 || r.mme_passthrough != 0 {
                return Err("unexpected matrix work during a Direct prefix copy".into());
            }
        }
        Ok(())
    }

    /// Before the request's reset: park the held prompt if this one drops it, and bring back a
    /// parked one it starts like. The live state is scratch here (the reset clears it next).
    pub(super) fn before_reset(&mut self, s: &mut DagSession, lease: &Lease, prompt: &[u32], kind: Kind, marks: &Marks) -> Result<()> {
        let ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let may_park = self.book.may_park();
        let images = &marks.ids;
        if kind == Kind::Asked {
            self.book.end_asked();
        }
        let restored = self.kept.unpark(s, &ids, images, kind, may_park, &guard(lease)).and_then(|parked| {
            if !kind.wanted() {
                return Ok(parked);
            }
            // what the card can start this prompt from now
            let own = if parked.is_some() {
                self.kept.table_mut().kept_rows()
            } else if self.book.may_park() {
                let end = self.book.end_rows(self.kept.table_mut(), prompt, true, marks).map_or(0, |e| e.0 as u64);
                self.kept.table_mut().peek(&ids, images, true, false).resume.max(end)
            } else {
                0
            };
            // (a prompt that is read ahead goes on from what is on the card)
            let saved = match kind {
                Kind::Keep | Kind::Asked => self.kept.restore_saved(s, &ids, images, own, &guard(lease))?,
                Kind::Ahead | Kind::Not | Kind::Afresh => None,
            };
            if saved.is_some() || self.kept.table_mut().held().0.is_empty() {
                // (the rows below the exact end may be another prompt's now)
                self.book.end_lost();
            }
            Ok(saved.or(parked))
        });
        match restored {
            Ok(r) => {
                self.book.unparked(r);
                Ok(())
            }
            Err(e) => {
                self.book.close(self.kept.table_mut(), false);
                Err(e)
            }
        }
    }

    /// After the reset: plan the request and restore the state it starts from.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn begin(
        &mut self,
        s: &mut DagSession,
        lease: &Lease,
        prompt: &[u32],
        kind: Kind,
        spine: bool,
        seed: bool,
        marks: &Marks,
    ) -> Result<Start> {
        let start = self.book.begin(self.kept.table_mut(), prompt, kind, spine, seed, marks)?;
        if let Some(run) = &mut self.book.run {
            self.kept.spare(&mut run.plan, (prompt.len() - start.rows) as u64);
        }
        let copied = match start.from {
            From::Cold => Ok(()),
            From::Slot(i) => self.kept.run(s, i, false, &guard(lease)),
            From::End(bank) => self.run_end(s, lease, (bank, start.rows), false),
        };
        if let Err(e) = copied {
            self.book.close(self.kept.table_mut(), false);
            return Err(e);
        }
        // (the counters are those of requests)
        if kind != Kind::Ahead {
            self.counts.add(prompt.len(), &start);
        }
        self.kept.host_started(start.rows as u64);
        Ok(start)
    }

    /// How many of the `rows` rows the request goes on from lay in the caches before it.
    pub(super) fn in_place(&self, rows: u64) -> InPlace {
        self.kept.in_place(rows)
    }

    /// Forget the current request's kept state after a mid-request steering dose change so
    /// mixed-dose rows are never stored on the card, in host memory or on disk.
    // TODO(rusty-bends-overhaul): after `taint`, no subsequent `part_done`, `save_end` or `close`
    // publishes mixed-dose rows into `table`, `end`, host RAM or disk.
    pub(super) fn taint(&mut self) {
        self.book.close(self.kept.table_mut(), false);
        self.kept.host_ended(false);
    }

    /// A prompt tile drained at `end` rows in bank `odd`; keep the state there if planned.
    pub(super) fn part_done(&mut self, s: &mut DagSession, lease: &Lease, end: usize, odd: bool, eligible: bool) -> Result<()> {
        let Some(i) = self.book.part_done(self.kept.table_mut(), end, odd, eligible) else {
            return Ok(());
        };
        if let Err(e) = self.kept.run(s, i, true, &guard(lease)) {
            self.book.close(self.kept.table_mut(), false);
            return Err(e);
        }
        self.book.captured(self.kept.table_mut(), end);
        Ok(())
    }

    /// The whole prompt ran into bank `odd`: keep its end.
    pub(super) fn save_end(&mut self, s: &mut DagSession, lease: &Lease, prompt: &[u32], odd: bool) -> Result<()> {
        self.kept.host_read(prompt.len() as u64);
        if !self.book.running() {
            return Ok(());
        }
        self.book.end_lost();
        if let Err(e) = self.run_end(s, lease, (odd, prompt.len()), true) {
            self.book.close(self.kept.table_mut(), false);
            return Err(e);
        }
        self.book.end_saved(prompt, odd);
        Ok(())
    }

    /// The request ended (`ok`: without an error).
    pub(super) fn close(&mut self, ok: bool) {
        self.book.close(self.kept.table_mut(), ok);
        self.kept.host_ended(ok);
    }

    /// The request that was closed ended before its first token ([`PrefixCache::unscored`]).
    pub(super) fn unscored(&mut self) {
        self.kept.table_mut().unscored();
    }

    /// Prompt reuse since the load.
    pub(super) fn stats(&self) -> Option<PrefixStats> {
        self.kept.stats().map(|table| self.counts.over(table))
    }

    /// What parking did for the last request (`None`: this load parks nothing).
    pub(super) fn park_last(&self) -> Option<ParkReport> {
        self.kept.park_last()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{graphs, plan_context, seed_graphs, tests::model};
    use super::*;

    fn native() -> Marks {
        Marks::new(Positions::Native, None, &[])
    }

    #[test]
    fn a_prompt_back_from_the_disk_resumes_at_its_row_with_the_drafters_context() {
        const ROWS: usize = 261_120;
        let prompt: Vec<u32> = (0..262_000).collect();
        let ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        for positions in [Positions::Native, Positions::Long] {
            let marks = Marks::new(positions, None, &[]);
            let mut book = Book::new(true, true, true);
            let mut table = PrefixCache::new(kept_rows(true) as u64, slots(true), 1, true, 0);
            // the load had read another prompt without the drafter
            book.begin(&mut table, &[7; 3000], true, false, false, &marks).unwrap();
            book.close(&mut table, true);
            assert!(!book.may_park());
            // what `Snapshots::restore_saved` does around its copies
            let tiles = (ROWS / kept_rows(true)) as u64;
            assert!(table.adopt_restored(&ids[..ROWS], &marks.ids, tiles, 0).is_some());
            table.restore_done(tiles);
            assert_eq!(table.kept_rows(), ROWS as u64);
            book.end_lost();
            book.unparked(Some((ROWS as u64 + 1, ROWS as u64 + 1)));
            let start = book.begin(&mut table, &prompt, true, true, false, &marks).unwrap();
            assert!(matches!(start.from, From::Slot(_)), "{start:?}");
            assert_eq!((start.rows, start.odd, start.common), (ROWS, false, ROWS + 1));
            assert!(book.may_park());
            book.close(&mut table, true);
        }
    }

    /// The same prompt again goes on from its end, and a longer one from a kept position: from neither afresh.
    #[test]
    fn a_request_that_starts_afresh_does_not_go_on_from_the_end() {
        let prompt = |n: u32| (0..n).collect::<Vec<u32>>();
        let marks = native();
        for (first, next, kind, rows, end) in [(6200, 6200, Kind::Keep, 6200, true), (6200, 6200, Kind::Afresh, 0, false), (6144, 12_000, Kind::Keep, 5120, false), (6144, 12_000, Kind::Afresh, 0, false)] {
            let (first, next) = (prompt(first), prompt(next));
            let mut book = Book::new(true, true, true);
            let mut table = PrefixCache::new(kept_rows(true) as u64, slots(true), 1, true, 0);
            book.begin(&mut table, &first, true, true, false, &marks).unwrap();
            for end in (1..=first.len() / kept_rows(true)).map(|k| k * kept_rows(true)).chain([first.len()]) {
                if book.part_done(&mut table, end, true, true).is_some() {
                    book.captured(&mut table, end);
                }
            }
            book.end_saved(&first, true);
            book.close(&mut table, true);
            let start = book.begin(&mut table, &next, kind, true, false, &marks).unwrap();
            assert_eq!((start.rows, matches!(start.from, From::End(_))), (rows, end), "{} {kind:?}: {start:?}", next.len());
        }
    }

    #[test]
    fn the_counters_cover_the_exact_end_and_cold_requests() {
        let mut c = Counts::default();
        let at = |rows, from| Start { rows, odd: false, common: rows + 1, from };
        c.add(900, &at(0, From::Cold));
        c.add(900, &at(512, From::Slot(1)));
        c.add(1000, &at(900, From::End(true)));
        let table = PrefixStats { slots: 2, slot_bytes: 7, held_positions: 1, held_rows: 1000, requests: 99, hits: 99, ..Default::default() };
        let want = PrefixStats { requests: 3, hits: 2, reused_rows: 1412, last_prompt_rows: 1000, last_reused_rows: 900, last_lcp: 901, ..table };
        assert_eq!(c.over(table), want);
    }

    /// Every Qwen3.8 Direct layout with a prefix reservation: `(fp8, context, seed, layout)`.
    fn layouts() -> Vec<(bool, u64, bool, Layout)> {
        let mut out = Vec::new();
        for fp8 in [false, true] {
            for ctx in [KV_CHUNK, LONG] {
                let (s, mut d) = model(fp8);
                plan_context(&mut d, ctx).unwrap();
                out.push((fp8, ctx, false, Layout::plan(&graphs(&s, &d), true).unwrap()));
                out.push((fp8, ctx, true, Layout::plan_seed(&seed_graphs(&s, ctx), true).unwrap()));
            }
        }
        out
    }

    /// Every live span of `l`: the two banks' frames, every K/V field, `h_final`.
    fn spans_inside(l: &Layout, slab: Span, spans: &[Span]) {
        let b = &l.fields[BACKUP];
        for (i, s) in spans.iter().enumerate() {
            assert!(s.address() >= slab.address() + l.weight_bytes, "{i}");
            assert!(s.address() + s.bytes() <= slab.address() + b.offset, "{i}");
            assert!(spans[..i].iter().all(|o| !o.overlaps(*s)), "{i}");
        }
    }

    // A kept position copies exactly what the reset clears and a resume reads: the odd frame,
    // every K/V field but the pinned caches of a long context (which it keeps in place), and the
    // end also the hidden row; all in the reservation, as few transfers, in whole lines.
    #[test]
    fn a_kept_position_is_the_state_a_reset_clears() -> Result<()> {
        for (fp8, ctx, seed, l) in layouts() {
            let at = format!("fp8 {fp8}, ctx {ctx}, seed {seed}");
            let slab = plan_slab(&l)?;
            let sb = state_bytes(&l)?;
            let b = &l.fields[BACKUP];
            assert_eq!(b.bytes, size(&l)?, "{at}");
            // (the end is a state more, with the keys and the pending rows of its chunk)
            let chunk = l.geom.recurrent().count() as u64 * 4 * 64 * (256 * 16 + 192 * l.geom.recurrence[1]);
            assert_eq!(b.bytes, (slots(l.long()) + 1) * sb + chunk + l.hidden_row(), "{at}");
            let kv: u64 = l.fields.iter().filter(|(n, _)| kv(n)).map(|(_, f)| f.bytes).sum();
            let pinned = if l.long() { l.geom.attention.len() as u64 * LONG * if fp8 { 2048 + 1024 } else { 2 * 2048 } } else { 0 };
            assert_eq!(sb, frame_bytes(&l) + kv - pinned, "{at}");
            // the BF16 and FP8 layouts with a drafter: three kept positions and the end at
            // 262,144 positions, 1,584.5 MiB (the earlier copies took 856); one and the end at
            // 4,096, 1,132 MiB (were 987)
            if !seed {
                assert_eq!(b.bytes, if l.long() { 4 * 374_472_704 + chunk + l.hidden_row() } else { 1_187_260_416 }, "{at}");
            }
            let [odd, even] = [live(&l, slab, true)?, live(&l, slab, false)?];
            let all = odd.iter().chain(&even[..2 * l.geom.recurrent().count()]).copied().chain([h_final(&l, slab)?]).collect::<Vec<_>>();
            spans_inside(&l, slab, &all);
            assert_eq!(odd[2 * l.geom.recurrent().count()..], even[2 * l.geom.recurrent().count()..], "{at}: one K/V for both banks");
            let rows = rows(&l, slab)?;
            assert_eq!(rows.is_some(), l.long(), "{at}");
            for cache in rows.iter().flat_map(|r| r.caches.iter()) {
                assert!(cache.address() + cache.bytes() <= slab.address() + l.weight_bytes + l.pinned_kv);
                assert!(all.iter().all(|s| !s.overlaps(*cache)), "{at}: a pinned cache is copied");
            }
            // every byte of every move once, inside its allocation, in few commands
            let place = Arena::hbm(PLAN_BASE + l.bytes.next_multiple_of(1 << 30), sb + l.hidden_row())?.backing();
            let moves = direct_prefix::moves(&odd, place.subspan(0, sb)?)?;
            let t = direct_prefix::transfers(&moves, [slab, place])?;
            let mut covered = Vec::new();
            for x in &t {
                assert!(x.rows * x.width <= 256 << 20, "{at}");
                for r in 0..x.rows {
                    covered.push((x.sides[0].address() + r * x.pitch[0], x.sides[1].address() + r * x.pitch[1], x.width));
                }
                assert!(x.sides[0].address() >= slab.address() && x.sides[1].address() >= place.address());
            }
            let want = moves.iter().map(|(a, b)| (a.address(), b.address(), a.bytes())).collect::<Vec<_>>();
            assert_eq!(covered, want, "{at}");
            assert_eq!(t.len(), match (l.long(), seed) {
                (true, false) => 6,
                (true, true) => 2,
                (false, false) => 8,
                (false, true) => 4,
            }, "{at}");
            let [kept, parked] = pages(&l, None)?;
            assert_eq!(parked, 0);
            assert!(kept <= super::super::commands::PREFIX_PAGES[usize::from(l.long())], "{at}");
            // per kept position two pages a transfer; at 262,144 positions three of them and
            // the end, of either bank in either slot of a chunk, are the bill itself
            if !seed {
                assert_eq!(kept, if l.long() { 3 * 12 + 4 * 18 } else { 104 }, "{at}");
            }
            if l.long() && !seed {
                assert_eq!(kept, super::super::commands::PREFIX_PAGES[1], "{at}: the bill is what the copies take");
            }
        }
        Ok(())
    }

    #[test]
    fn a_damaged_layout_is_refused() -> Result<()> {
        for (_, _, _, mut l) in layouts() {
            for name in ["D0_kcache", "L3_kcache"] {
                let Some(f) = l.fields.get_mut(name) else { continue };
                f.bytes -= 128;
                assert!(state_bytes(&l).is_err(), "{name}");
                l.fields.get_mut(name).unwrap().bytes += 128;
            }
            assert!(state_bytes(&l).is_ok());
            l.seed = !l.seed;
            assert!(state_bytes(&l).is_err(), "a seed holds no drafter cache, and a drafter layout all five");
        }
        Ok(())
    }

    // What `--prefix-park-gb` holds beside the live 262,144-position plan, and the refusals.
    #[test]
    fn what_parking_holds_at_262144_positions() -> Result<()> {
        const GIB: f64 = (1u64 << 30) as f64;
        let gib = |x: f64| (x * GIB) as u64;
        let (_, _, _, l) = layouts().into_iter().find(|x| x.1 == LONG && !x.0 && !x.2).unwrap();
        let rows = rows(&l, plan_slab(&l)?)?.unwrap();
        let sb = state_bytes(&l)?;
        assert_eq!(sb, 374_472_704);
        let ask = |bytes: f64, rows: u64| crate::prefix_park::Config { bytes: gib(bytes), rows, copy: Default::default() };
        // the live BF16 plan with the vision tower: 77.2 GiB with the earlier copies' 856 MiB,
        // 77.76 GiB with three kept positions and the end
        let (base, usable) = (gib(77.2) - (856 << 20) + size(&l)?, Some(gib(95.06)));
        let plan = |a: &crate::prefix_park::Config, base: u64| park_from("test", None, Some(a), &rows, INTERVAL as u64, sb, slots(true), base, usable);
        // one 100,000-token conversation: 7 chunks of 16,384 rows of 32 caches, 64 KiB a row,
        // and the kept state: 7.35 GiB; two fit beside the plan
        let p = plan(&ask(15.0, 100_000), base)?.unwrap();
        assert_eq!((p.slots, p.slot_rows()), (2, 114_688));
        assert_eq!(p.slot_bytes, 114_688 * 32 * 2048 + sb);
        // asking more than fits gets what fits
        assert_eq!(plan(&ask(40.0, 100_000), base)?.unwrap().slots, 2);
        // the plain command line (2.7 GiB, 2,048 rows) gets two slots of one chunk: prompts up
        // to 16,384 rows
        let p = plan(&ask(2.7, 2048), base)?.unwrap();
        assert_eq!((p.slots, p.slot_rows()), (2, 16_384));
        // nothing is parked, and the numbers say why: a size that holds no slot, and a slot that
        // does not fit
        assert_eq!(plan(&ask(5.0, 100_000), base)?, None);
        assert_eq!(plan(&ask(40.0, 262_144), gib(80.0))?, None);
        let why = |a: &crate::prefix_park::Config, base: u64| direct_prefix::park_plan(a, &rows, INTERVAL as u64, sb, slots(true), base, usable).unwrap_err().to_string();
        let e = why(&ask(5.0, 100_000), base);
        assert!(e.contains("holds no slot of 7.35 GiB") && e.contains("114688 rows in whole chunks of 16384"), "{e}");
        let p = plan(&ask(40.0, 262_144), base)?.unwrap();
        assert_eq!((p.slots, p.slot_rows()), (1, 262_144), "one whole context: 16.35 GiB");
        let e = why(&ask(40.0, 262_144), gib(80.0));
        assert!(e.contains("no slot of 16.35 GiB fits beside the rest of the plan (80.00 of 95.06 GiB usable)"), "{e}");
        // a worker plans what it was told
        let p = plan(&ask(15.0, 100_000), base)?.unwrap();
        assert_eq!(park_from("test", Some((2, 114_688)), None, &rows, INTERVAL as u64, sb, slots(true), 0, None)?, Some(p));
        assert_eq!(park_from("test", Some((0, 0)), None, &rows, INTERVAL as u64, sb, slots(true), 0, None)?, None);
        assert!(park_from("test", Some((2, 100_000)), None, &rows, INTERVAL as u64, sb, slots(true), 0, None).is_err());
        // its copies: four commands a chunk each way, and the state's six
        let [_, pages] = pages(&l, Some(&p))?;
        assert_eq!(pages, 2 * 2 * (7 * 4 + 6));
        // a BF16 load keeps every command set it prepares without them (1,180 pages to spare);
        // an FP8 one has 75 (text) and 101 (images): it trades a short decode view for them,
        // and says so at load
        for images in [false, true] {
            let bare = super::super::commands::Profile { fp8: false, kv8: false, tall: false, prefix: true, images, encoder: None, park: 0, lanes: None, wide: 0, drafter: 0, counted: None, steer: false, observatory: 0 };
            let with = super::super::commands::Profile { park: pages, ..bare };
            let [a, b] = [bare, with].map(|x| x.for_context(16).unwrap().last().unwrap().coverage);
            assert_eq!(a, b, "images {images}");
        }
        Ok(())
    }

    // ---- the end rule (unchanged from the per-family copy) ----

    fn book_with(long: bool, ids: Vec<u32>, odd: bool, full: bool) -> (Book, PrefixCache) {
        let mut b = Book::new(long, long, true);
        let mut table = PrefixCache::new(kept_rows(long) as u64, slots(long), 1, true, 0);
        if long {
            // the card holds the end's rows
            let p: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
            table.plan(&p, &[], true, false);
            table.prefill_end(&p, &[], p.len() as u64);
            table.request_end(true, p.len() as u64);
        }
        b.end = Some(End { ids, marks: native(), odd, full, ahead: false });
        (b, table)
    }

    fn rows_of(b: &Book, t: &PrefixCache, prompt: &[u32], spine: bool) -> usize {
        b.end_rows(t, prompt, spine, &native()).map_or(0, |r| r.0)
    }

    #[test]
    fn exact_prefix_and_suffix_bounds() {
        let (mut x, t) = book_with(false, vec![17; 385], true, false);
        assert_eq!(rows_of(&x, &t, &[17; 385], true), 0);
        assert_eq!(rows_of(&x, &t, &[17; 385], false), 385);
        assert_eq!(rows_of(&x, &t, &[17; 384], false), 0);
        x.end.as_mut().unwrap().full = true;
        for total in [386, 416, 640, 4095, 4096] {
            assert_eq!(rows_of(&x, &t, &vec![17; total], true), 385, "{total}");
        }
        assert_eq!(rows_of(&x, &t, &[17; 4097], true), 0, "past the context");
        x.end.as_mut().unwrap().ids[300] = 18;
        let m = x.end_rows(&t, &[17; 500], false, &native()).unwrap();
        assert_eq!((m.1, m.0), (300, 0));
    }

    // At 4,096 positions the end holds its K/V rows and the state of its last chunk, and the
    // recurrence is the same however the rest is cut: a longer prompt goes on from any row. The one
    // limit is a padded tile behind the end that would pass the context.
    #[test]
    fn a_longer_prompt_goes_on_from_the_end_at_any_row() {
        for n in [1, 63, 64, 68, 128, 161, 256, 385, 512, 897, 1024, 4090] {
            for odd in [false, true] {
                let (x, t) = book_with(false, vec![7; n], odd, true);
                for total in [n + 1, n + 31, n + 255, n + 600].into_iter().filter(|&t| t <= KV_CHUNK as usize) {
                    // (no more than one narrow tile passes 4,096: the last, behind an unaligned end)
                    let (mut pos, mut fits) = (n, true);
                    while pos < total {
                        let (w, rows) = super::super::runtime::one_tile(true, pos, total - pos);
                        fits &= pos + w <= KV_CHUNK as usize;
                        pos += rows;
                    }
                    for spine in [false, true] {
                        assert_eq!(rows_of(&x, &t, &vec![7; total], spine), if fits { n } else { 0 }, "{n} to {total}");
                        assert_eq!(rows_of(&x, &t, &vec![7; n], spine), n);
                    }
                }
            }
        }
    }

    // At 262,144 positions the end is valid only while the card holds its rows.
    #[test]
    fn a_long_end_needs_its_rows_on_the_card() {
        let (x, mut t) = book_with(true, vec![5; 3000], true, true);
        assert_eq!(rows_of(&x, &t, &[5; 3000], true), 3000);
        assert_eq!(rows_of(&x, &t, &[5; 3001], true), 0, "a long tail resumes on a full pair or the exact end only");
        let other: Vec<i32> = vec![6; 100];
        t.plan(&other, &[], true, false);
        t.prefill_end(&other, &[], 100);
        assert_eq!(rows_of(&x, &t, &[5; 3000], true), 0);
    }

    #[test]
    fn a_seed_and_a_plain_request_share_one_end() {
        let (x, t) = book_with(false, vec![3; 600], true, false);
        assert_eq!(rows_of(&x, &t, &[3; 600], false), 600);
        assert_eq!(rows_of(&x, &t, &[3; 600], true), 0);
    }

    // ---- a fake card: resumed requests equal a cold read ----

    fn mix(a: u64, b: u64) -> u64 {
        (a ^ b).wrapping_mul(0x100_0000_01b3).rotate_left(23) ^ 0x9e37_79b9_7f4a_7c15
    }

    /// The prompt parts of an `n`-row prompt from `pos`, whose state is in bank `odd`: `(from, to, pair)`.
    /// A long FP8 load runs two 512-row tiles as one part (`tall_pairs`): its parts end on every other
    /// boundary, and a lone 512-row tile left over writes the even bank. A long BF16 load runs
    /// every 512-row tile alone, into each bank in turn. The rest is read as [`Runner::next_tile`] cuts it.
    fn tiles(n: usize, mut pos: usize, mut odd: bool, fp8: bool, long: bool) -> Vec<(usize, usize, bool)> {
        let mut out = Vec::new();
        while pos < n {
            let left = n - pos;
            let (rows, pair) = if long && left >= INTERVAL && pos.is_multiple_of(INTERVAL) {
                if fp8 && !odd && left >= 2 * INTERVAL { (2 * INTERVAL, true) } else { (INTERVAL, false) }
            } else if left >= INTERVAL && !odd && pos.is_multiple_of(128) {
                (INTERVAL, true)
            } else {
                (super::super::runtime::one_tile(true, pos, left).1, false)
            };
            out.push((pos, pos + rows, pair));
            pos += rows;
            odd = !(pair || odd);
        }
        out
    }

    /// A cold read of `prompt`: the state after every row, and the drafter context after it.
    fn cold(prompt: &[u32]) -> (Vec<u64>, Vec<u64>) {
        let n = prompt.len();
        let (mut s, mut ring) = (vec![0u64], vec![0u64]);
        for p in 0..n {
            s.push(mix(s[p], u64::from(prompt[p])));
            ring.push(mix(ring[p], s[p + 1]));
        }
        (s, ring)
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    struct Copy {
        frame: u64,
        ring: u64,
        kv: Vec<u64>,
        h: u64,
    }

    /// The card as the copies of [`Reuse`] move it.
    struct Card {
        long: bool,
        /// Rows between two kept positions.
        tile: usize,
        rows: Vec<u64>,
        bank: [u64; 2],
        ring: u64,
        h: u64,
        slots: Vec<Copy>,
        end: Copy,
        park_rows: Vec<Vec<u64>>,
        park_state: Vec<Copy>,
        /// Copies that succeed before one fails.
        fail_in: Option<usize>,
        noise: u64,
        unparks: u64,
    }

    impl Card {
        fn copy(&mut self) -> std::result::Result<(), String> {
            match self.fail_in {
                Some(0) => {
                    self.fail_in = None;
                    Err("copy failed".into())
                }
                Some(n) => {
                    self.fail_in = Some(n - 1);
                    Ok(())
                }
                None => Ok(()),
            }
        }
        fn noise(&mut self) -> u64 {
            self.noise ^= self.noise << 13;
            self.noise ^= self.noise >> 7;
            self.noise ^= self.noise << 17;
            self.noise
        }
        fn live(&self) -> Copy {
            Copy { frame: self.bank[1], ring: self.ring, kv: if self.long { Vec::new() } else { self.rows.clone() }, h: 0 }
        }
        fn set_live(&mut self, c: &Copy) {
            self.bank[1] = c.frame;
            self.ring = c.ring;
            if !self.long {
                self.rows.clone_from(&c.kv);
            }
        }
        fn reset(&mut self) {
            self.bank = [0; 2];
            self.ring = 0;
            self.h = 0;
            if !self.long {
                self.rows.fill(0);
            }
        }
        fn chunks(&mut self, slot: usize, from: u64, to: u64, save: bool) -> std::result::Result<(), String> {
            self.copy()?;
            let per = (PARK_CHUNK / self.tile as u64) as usize;
            for c in from as usize / per..(to as usize).div_ceil(per) {
                let r = c * PARK_CHUNK as usize..(c + 1) * PARK_CHUNK as usize;
                let park = self.park_rows[slot].get_mut(r.clone()).ok_or("past the slot")?;
                if save {
                    park.copy_from_slice(&self.rows[r]);
                } else {
                    self.rows[r].copy_from_slice(park);
                }
            }
            Ok(())
        }
    }

    struct Site<'a> {
        card: &'a mut Card,
        table: &'a mut PrefixCache,
    }

    impl crate::engine::qwen3::park_tier::ParkSite for Site<'_> {
        fn table(&self) -> &PrefixCache {
            self.table
        }
        fn table_mut(&mut self) -> &mut PrefixCache {
            self.table
        }
        fn row_tiles(&self) -> u64 {
            LONG / self.table.tile()
        }
        fn park(&mut self, slot: usize, from: u64, to: u64, kept: usize) -> std::result::Result<crate::engine::qwen3::park_tier::HbmCopyStats, String> {
            let k = self.card.slots[kept].clone();
            self.card.set_live(&k);
            self.card.chunks(slot, from, to, true)?;
            self.card.park_state[slot] = self.card.live();
            Ok(Default::default())
        }
        fn unpark(
            &mut self,
            slot: usize,
            from: u64,
            to: u64,
            kept: Option<usize>,
            _ring: bool,
        ) -> std::result::Result<crate::engine::qwen3::park_tier::HbmCopyStats, String> {
            self.card.chunks(slot, from, to, false)?;
            if let Some(k) = kept {
                let c = self.card.park_state[slot].clone();
                self.card.set_live(&c);
                self.card.slots[k] = self.card.live();
            }
            self.card.unparks += 1;
            Ok(Default::default())
        }
    }

    struct Engine {
        fp8: bool,
        card: Card,
        book: Book,
        table: PrefixCache,
        tier: Option<crate::engine::qwen3::park_tier::ParkTier>,
        from: [u64; 3],
    }

    struct Ask {
        prompt: Vec<u32>,
        wanted: bool,
        spine: bool,
        /// Tiles the pass runs before it is cancelled.
        cancel: Option<usize>,
        gen: usize,
    }

    impl Engine {
        fn new(long: bool, fp8: bool, park_slots: u64, park_rows: u64) -> Self {
            let tier = (park_slots > 0).then(|| {
                let l = layouts().into_iter().find(|x| x.1 == LONG && !x.2).unwrap().3;
                let rows = rows(&l, plan_slab(&l).unwrap()).unwrap().unwrap();
                let one = crate::prefix_park::Config { bytes: u64::MAX, rows: park_rows, copy: Default::default() };
                let p = direct_prefix::park_plan(&one, &rows, kept_rows(true) as u64, 4096, slots(true), 0, None).unwrap();
                let ask = crate::prefix_park::Config { bytes: park_slots * p.slot_bytes, ..one };
                let plan = direct_prefix::park_plan(&ask, &rows, kept_rows(true) as u64, 4096, slots(true), 0, None).unwrap();
                assert_eq!(plan.slots, park_slots);
                crate::engine::qwen3::park_tier::ParkTier::new(1 << 40, plan, true, 0, false)
            });
            let slot_rows = tier.as_ref().map_or(0, |t| t.layout().plan.slot_rows() as usize);
            Self {
                fp8,
                card: Card {
                    long,
                    tile: kept_rows(long),
                    rows: vec![0; if long { LONG } else { KV_CHUNK } as usize],
                    bank: [0; 2],
                    ring: 0,
                    h: 0,
                    slots: vec![Copy::default(); slots(long) as usize],
                    end: Copy::default(),
                    park_rows: vec![vec![0; slot_rows]; park_slots as usize],
                    park_state: vec![Copy::default(); park_slots as usize],
                    fail_in: None,
                    noise: 0x2545_f491_4f6c_dd1d,
                    unparks: 0,
                },
                book: Book::new(long, long, true),
                table: PrefixCache::new(kept_rows(long) as u64, slots(long), 1, true, 0),
                tier,
                from: [0; 3],
            }
        }

        fn fail(&mut self) -> Option<usize> {
            self.book.close(&mut self.table, false);
            None
        }

        /// One request as the runtime runs it. Asserts that what it starts from and what it
        /// leaves are what a cold read gives. Returns the rows it took over (`None`: a copy
        /// failed and the request with it).
        fn request(&mut self, a: &Ask) -> Option<usize> {
            let n = a.prompt.len();
            let ids: Vec<i32> = a.prompt.iter().map(|&t| t as i32).collect();
            let (s, ring) = cold(&a.prompt);
            // before the reset
            if let Some(tier) = self.tier.as_mut() {
                let may_park = self.book.may_park();
                let mut site = Site { card: &mut self.card, table: &mut self.table };
                let r = if may_park {
                    tier.begin_request(&mut site, &ids, &[], a.wanted, false).map(|_| ())
                } else {
                    tier.skip_park();
                    Ok(())
                };
                match r.and_then(|_| tier.restore_request(&mut site, &ids, &[], a.wanted, false)) {
                    Ok(r) => self.book.unparked(r),
                    Err(_) => return self.fail(),
                }
            }
            self.card.reset();
            let start = self.book.begin(&mut self.table, &a.prompt, a.wanted, a.spine, false, &native()).unwrap();
            assert!(start.rows <= n);
            match start.from {
                From::Cold => assert_eq!(start.rows, 0),
                From::Slot(i) => {
                    if self.card.copy().is_err() {
                        return self.fail();
                    }
                    let c = self.card.slots[i].clone();
                    self.card.set_live(&c);
                    self.from[1] += 1;
                }
                From::End(bank) => {
                    if self.card.copy().is_err() {
                        return self.fail();
                    }
                    let c = self.card.end.clone();
                    self.card.bank[usize::from(bank)] = c.frame;
                    self.card.ring = c.ring;
                    self.card.h = c.h;
                    if !self.card.long {
                        self.card.rows.clone_from(&c.kv);
                    }
                    self.from[2] += 1;
                }
            }
            let r = start.rows;
            // what it takes over is what a cold read writes
            for p in 0..r {
                assert_eq!(self.card.rows[p], s[p + 1], "row {p} of a resume at {r} of {n} ({:?})", start.from);
            }
            if r > 0 && a.spine {
                assert_eq!(self.card.ring, ring[r], "drafter context at {r} ({:?})", start.from);
            }
            let mut odd = start.odd;
            let mut done = r;
            if r == n {
                assert!(matches!(start.from, From::End(o) if o == odd));
                assert_eq!(self.card.h, s[n], "the head reads the prompt's hidden row");
                assert_eq!(self.card.bank[usize::from(odd)], s[n]);
            } else {
                for (k, (from, to, pair)) in tiles(n, r, odd, self.fp8, self.card.long).into_iter().enumerate() {
                    if a.cancel == Some(k) {
                        break;
                    }
                    // a tile reads the bank its parity does not write; a pair runs from an even one
                    assert!(!pair || !odd, "a pair at {from} from the odd parity");
                    let mut x = self.card.bank[usize::from(!odd)];
                    for p in from..to {
                        x = mix(x, u64::from(a.prompt[p]));
                        self.card.rows[p] = x;
                        if a.spine {
                            self.card.ring = mix(self.card.ring, x);
                        }
                    }
                    let bank = pair || odd;
                    self.card.bank[usize::from(bank)] = x;
                    assert_eq!(x, s[to], "state after row {to} of {n} from {r} ({:?})", start.from);
                    done = to;
                    odd = !bank;
                    if let Some(i) = self.book.part_done(&mut self.table, to, bank, pair || self.card.long) {
                        assert!(bank && to < n, "a kept position is the odd bank, before the prompt's end");
                        if self.card.copy().is_err() {
                            return self.fail();
                        }
                        self.card.slots[i] = self.card.live();
                        self.book.captured(&mut self.table, to);
                    }
                    if to == n {
                        self.card.h = x;
                        if self.book.running() {
                            self.book.end_lost();
                            if self.card.copy().is_err() {
                                return self.fail();
                            }
                            self.card.end = Copy {
                                frame: self.card.bank[usize::from(bank)],
                                ring: self.card.ring,
                                kv: if self.card.long { Vec::new() } else { self.card.rows.clone() },
                                h: self.card.h,
                            };
                            self.book.end_saved(&a.prompt, bank);
                        }
                    }
                }
                for p in 0..done {
                    assert_eq!(self.card.rows[p], s[p + 1], "row {p} after the pass");
                }
                if a.spine && done == n {
                    assert_eq!(self.card.ring, ring[n]);
                }
            }
            if done == n {
                // generation writes rows past the prompt and every bank
                for p in n..(n + a.gen).min(self.card.rows.len()) {
                    self.card.rows[p] = self.card.noise();
                }
                self.card.bank = [self.card.noise(), self.card.noise()];
                self.card.ring = self.card.noise();
                self.card.h = self.card.noise();
            }
            self.book.close(&mut self.table, true);
            if r == 0 {
                self.from[0] += 1;
            }
            Some(r)
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
        fn tokens(&mut self, n: usize) -> Vec<u32> {
            (0..n).map(|_| self.next(1000) as u32 + 1).collect()
        }
    }

    /// Conversations that go on, retry, edit, are cancelled or fail, beside side requests,
    /// image requests and requests with and without the drafter.
    fn workload(e: &mut Engine, seed: u64, requests: usize, scale: usize) {
        let mut rng = Rng(seed);
        let mut convs: Vec<Vec<u32>> = (0..3).map(|_| { let n = scale + rng.next(scale); rng.tokens(n) }).collect();
        let limit = e.card.rows.len() - 512;
        let mut c = 0;
        for _ in 0..requests {
            if rng.next(4) == 0 {
                c = rng.next(convs.len());
            }
            let prompt = match rng.next(10) {
                // goes on: its reply and a new turn
                0..=4 => {
                    let mut p = convs[c].clone();
                    let n = 1 + rng.next(scale / 2);
                    p.extend(rng.tokens(n));
                    p
                }
                // the same again
                5 => convs[c].clone(),
                // an edit in the last turns
                6 | 7 => {
                    let mut p = convs[c].clone();
                    let at = p.len() - 1 - rng.next(p.len().min(3 * INTERVAL));
                    p.truncate(at);
                    let n = 1 + rng.next(300);
                    p.extend(rng.tokens(n));
                    p
                }
                // a short side request
                _ => {
                    let n = 1 + rng.next(scale / 4);
                    rng.tokens(n)
                }
            };
            if prompt.len() >= limit {
                convs[c] = rng.tokens(scale);
                continue;
            }
            if rng.next(10) < 6 {
                convs[c] = prompt.clone();
            }
            if rng.next(17) == 0 {
                e.card.fail_in = Some(rng.next(3));
            }
            let a = Ask {
                wanted: rng.next(12) != 0,
                spine: rng.next(15) != 0,
                cancel: (rng.next(9) == 0).then(|| rng.next(4)),
                gen: rng.next(300),
                prompt,
            };
            e.request(&a);
            e.card.fail_in = None;
        }
    }

    #[test]
    fn a_resumed_request_is_a_cold_read_at_4096_positions() {
        for fp8 in [false, true] {
            let mut e = Engine::new(false, fp8, 0, 0);
            workload(&mut e, 0x51 + u64::from(fp8), 400, 700);
            let [cold, slot, end] = e.from;
            // (an end serves most of what a kept position would: it resumes a longer prompt at any row)
            assert!(slot > 10 && end > 20 && cold > 20, "{:?}", e.from);
        }
    }

    #[test]
    fn a_resumed_request_is_a_cold_read_at_262144_positions_with_parking() {
        for (fp8, park) in [(false, 2), (true, 0)] {
            let mut e = Engine::new(true, fp8, park, 3 * PARK_CHUNK);
            workload(&mut e, 0x77 + u64::from(fp8), 300, 12_000);
            let [cold, slot, end] = e.from;
            assert!(slot > 20 && end >= 5 && cold > 20, "{:?}", e.from);
            assert_eq!(e.card.unparks > 5, park > 0, "unparks {}", e.card.unparks);
        }
    }

    // A long conversation survives a short side request, and comes back from its parking slot
    // to the position it kept, whatever the side request wrote over its rows.
    #[test]
    fn a_long_conversation_survives_a_side_request() {
        for fp8 in [false, true] {
            let mut e = Engine::new(true, fp8, 1, 7 * PARK_CHUNK);
            let tile = kept_rows(true);
            let mut rng = Rng(9);
            let talk = rng.tokens(100_000);
            let ask = |prompt: Vec<u32>| Ask { prompt, wanted: true, spine: true, cancel: None, gen: 200 };
            assert_eq!(e.request(&ask(talk.clone())), Some(0));
            assert_eq!(e.request(&ask(rng.tokens(3000))), Some(0));
            let mut more = talk.clone();
            more.extend(rng.tokens(500));
            // back from the kept position near its end (the side request overwrote its first
            // rows): the deepest of the three, the one parking copies
            let kept = (talk.len() - 9) / tile * tile;
            assert_eq!(e.request(&ask(more.clone())), Some(kept), "fp8 {fp8}");
            assert_eq!(e.card.unparks, 1);
            // on from a kept position, and the same prompt again from its exact end
            let mut next = more.clone();
            next.extend(rng.tokens(10));
            let r = e.request(&ask(next.clone())).unwrap();
            assert!(r >= kept && r.is_multiple_of(tile), "fp8 {fp8}: {r}");
            assert_eq!(e.request(&ask(next.clone())), Some(next.len()));
        }
    }

    // A chat client's next turn often rewrites the last few rows of the previous prompt (the
    // generation tail, stripped thinking). When those reach below the last kept position, the
    // next turn resumes from the position one or three pairs back, not from row 0; with FP8
    // pairs of 1,024 rows too, whose parts end on every other 512-row boundary.
    #[test]
    fn a_next_turn_that_rewrites_rows_below_the_last_kept_position_resumes_from_one_before() {
        for fp8 in [false, true] {
            let mut e = Engine::new(true, fp8, 0, 0);
            let tile = kept_rows(true);
            let mut rng = Rng(21);
            let ask = |prompt: Vec<u32>| Ask { prompt, wanted: true, spine: true, cancel: None, gen: 100 };
            // a prompt 20 rows past a boundary: that boundary is its last kept position
            let p = rng.tokens(40 * tile + 20);
            assert_eq!(e.request(&ask(p.clone())), Some(0));
            let held: Vec<u64> = e.table.held_slots().iter().map(|&(t, _)| t).collect();
            assert!(held.contains(&40) && held.contains(&39) && held.contains(&37), "fp8 {fp8}: {held:?}");
            // its next turn differs 5 rows below that boundary
            let mut q = p[..40 * tile - 5].to_vec();
            q.extend(rng.tokens(300));
            assert_eq!(e.request(&ask(q.clone())), Some(39 * tile), "fp8 {fp8}");
            // and the turn after that 30 rows below its own last kept position, past the one
            // before as well: three pairs back
            let a = (q.len() - 9) / tile;
            let mut r = q[..(a - 1) * tile - 30].to_vec();
            r.extend(rng.tokens(40));
            let got = e.request(&ask(r.clone())).unwrap();
            assert!(got > 0 && got <= (a - 2) * tile && got.is_multiple_of(tile), "fp8 {fp8}: {got} of {}", r.len());
        }
    }

    // More than one position planned in a pass, and one of them missed (a part that ends past
    // it, or a part whose drafter context is not whole there): the others are still kept, and
    // what is taken from them is a cold read.
    #[test]
    fn a_missed_position_drops_only_itself() {
        let tile = INTERVAL;
        let mut b = Book::new(true, false, false);
        let mut table = PrefixCache::new(tile as u64, slots(true), 1, true, 0);
        let p: Vec<u32> = (0..20 * tile as u32 + 100).map(|t| t % 900 + 1).collect();
        b.begin(&mut table, &p, true, true, false, &native()).unwrap();
        let mut planned: Vec<u64> = b.run.as_ref().unwrap().plan.captures.iter().map(|&(k, _)| k).collect();
        planned.sort_unstable();
        assert_eq!(planned, [17, 19, 20]);
        // parts of one pair; the part ending at 19 has no whole drafter context there
        let pass = |b: &mut Book, table: &mut PrefixCache, ends: &[usize], skip: Option<usize>| {
            let mut kept = Vec::new();
            for &to in ends {
                let eligible = Some(to) != skip;
                if b.part_done(table, to, to.is_multiple_of(tile), eligible).is_some() {
                    kept.push(to as u64 / tile as u64);
                    b.captured(table, to);
                }
            }
            b.close(table, true);
            kept
        };
        let pairs: Vec<usize> = (1..=20).map(|k| k * tile).chain([p.len()]).collect();
        assert_eq!(pass(&mut b, &mut table, &pairs, Some(19 * tile)), [17, 20]);
        let held: Vec<u64> = table.held_slots().iter().map(|&(t, _)| t).collect();
        assert!(held.contains(&17) && held.contains(&20) && !held.contains(&19), "{held:?}");
        // one pair, then parts of two pairs: the last one ends past 20, which alone is dropped
        let mut b = Book::new(true, false, false);
        let mut table = PrefixCache::new(tile as u64, slots(true), 1, true, 0);
        b.begin(&mut table, &p, true, true, false, &native()).unwrap();
        let wide: Vec<usize> = (0..10).map(|k| (2 * k + 1) * tile).chain([p.len()]).collect();
        assert_eq!(pass(&mut b, &mut table, &wide, None), [17, 19]);
        let held: Vec<u64> = table.held_slots().iter().map(|&(t, _)| t).collect();
        assert!(held.contains(&17) && held.contains(&19) && !held.contains(&20), "{held:?}");
        // and a request that goes on resumes from the deepest of them
        let mut q = p.clone();
        q.push(7);
        let start = b.begin(&mut table, &q, true, true, false, &native()).unwrap();
        assert_eq!((start.rows, start.from), (19 * tile, From::Slot(start_slot(&table, 19))));
    }

    // Rows written with one form of positions never resume a request of the other: neither a
    // kept position nor the exact end, at either size.
    #[test]
    fn rows_of_one_form_of_positions_never_resume_the_other() {
        for long in [false, true] {
            let tile = kept_rows(long);
            let n = if long { 3 * tile + 100 } else { tile + 100 };
            let p: Vec<u32> = (0..n as u32).map(|t| t % 900 + 1).collect();
            // one whole pass of `p` with positions of `form`, keeping its positions and its end
            let saved_by = |form: Positions| {
                let mut b = Book::new(long, long, false);
                let mut table = PrefixCache::new(tile as u64, slots(long), 1, true, 0);
                b.begin(&mut table, &p, true, true, false, &Marks::new(form, None, &[])).unwrap();
                let mut to = 0;
                while to < p.len() {
                    to = (to + tile).min(p.len());
                    if b.part_done(&mut table, to, to.is_multiple_of(tile), true).is_some() {
                        b.captured(&mut table, to);
                    }
                }
                b.end_saved(&p, true);
                b.close(&mut table, true);
                (b, table)
            };
            for (saved, asked) in [(Positions::Native, Positions::Long), (Positions::Long, Positions::Native)] {
                let at = format!("long {long}, {saved:?} then {asked:?}");
                let (mut b, mut table) = saved_by(saved);
                let other = b.begin(&mut table, &p, true, true, false, &Marks::new(asked, None, &[])).unwrap();
                assert_eq!((other.rows, other.from), (0, From::Cold), "{at}");
                // and the same form takes them again
                let (mut b, mut table) = saved_by(saved);
                assert_eq!(b.begin(&mut table, &p, true, true, false, &Marks::new(saved, None, &[])).unwrap().rows, p.len(), "{at}");
            }
        }
    }

    // The exact end of a prompt that was only read ahead goes to an ordinary request, and to none that may
    // not go on from such rows.
    #[test]
    fn an_end_that_was_read_ahead_is_none_for_a_steered_request() {
        for long in [false, true] {
            let tile = kept_rows(long);
            let p: Vec<u32> = (0..3 * tile as u32 + 100).map(|t| t % 900 + 1).collect();
            let opening: Vec<u32> = p.iter().copied().chain((0..tile as u32 + 50).map(|t| t % 700 + 2)).collect();
            // (the same prompt again: at the longest contexts no other goes on from an exact end)
            let next = opening.clone();
            let rows = |kind: Kind| {
                let mut b = Book::new(long, long, false);
                let mut table = PrefixCache::new(tile as u64, slots(long), 1, true, 0);
                for (prompt, kind) in [(&p, Kind::Keep), (&opening, Kind::Ahead)] {
                    let mut to = b.begin(&mut table, prompt, kind, true, false, &native()).unwrap().rows;
                    while to < prompt.len() {
                        to = ((to / tile + 1) * tile).min(prompt.len());
                        if b.part_done(&mut table, to, to.is_multiple_of(tile), true).is_some() {
                            b.captured(&mut table, to);
                        }
                    }
                    b.end_saved(prompt, true);
                    b.close(&mut table, true);
                }
                b.begin(&mut table, &next, kind, true, false, &native()).unwrap().rows
            };
            assert_eq!(rows(Kind::Keep), opening.len(), "long {long}");
            assert!(rows(Kind::Asked) <= p.len(), "long {long}: {} rows", rows(Kind::Asked));
        }
    }

    // At 4,096 positions an end outlives the table. Chat A is read ahead to its end, a request of chat B is
    // cancelled before its own: a steered request of A finds no end, an ordinary one does, and an end some
    // request brought stays for both.
    #[test]
    fn an_end_read_ahead_goes_for_a_steered_request_behind_another_chats_cancelled_one() {
        let tile = kept_rows(false);
        let a: Vec<u32> = (0..2 * tile as u32 + 100).map(|t| t % 900 + 1).collect();
        let b: Vec<u32> = (0..2 * tile as u32 + 60).map(|t| t % 800 + 7).collect();
        let rows = |first: Kind, then: &[Kind]| {
            let mut book = Book::new(false, false, false);
            let mut table = PrefixCache::new(tile as u64, slots(false), 1, true, 0);
            book.begin(&mut table, &a, first, true, false, &native()).unwrap();
            book.part_done(&mut table, a.len(), false, false);
            book.end_saved(&a, true);
            book.close(&mut table, true);
            // (cancelled behind its first tile: it saves no end)
            book.begin(&mut table, &b, Kind::Keep, true, false, &native()).unwrap();
            book.part_done(&mut table, tile / 2, false, false);
            book.close(&mut table, true);
            let mut got = vec![];
            for &kind in then {
                got.push(book.begin(&mut table, &a, kind, true, false, &native()).unwrap().rows);
                book.close(&mut table, true);
            }
            got
        };
        assert_eq!(rows(Kind::Ahead, &[Kind::Asked]), [0]);
        assert_eq!(rows(Kind::Ahead, &[Kind::Keep, Kind::Asked]), [a.len(); 2], "an ordinary request brought it");
        assert_eq!(rows(Kind::Keep, &[Kind::Asked]), [a.len()]);
    }

    // A next turn takes over the rows of a prompt with images up to the first image that differs,
    // from a kept position and from the exact end; the same words with another image share only
    // what stands before it, and a text prompt with the same tokens no more than that.
    #[test]
    fn a_prompt_with_images_resumes_only_behind_the_same_images() {
        for long in [false, true] {
            let tile = kept_rows(long);
            let n = if long { 4 * tile + 100 } else { 2 * tile + 100 };
            let p: Vec<u32> = (0..n as u32).map(|t| t % 900 + 1).collect();
            let q: Vec<u32> = p.iter().copied().chain([7; 40]).collect();
            let pic = |start: usize, pixels: u64| ImageId { start: start as u64, len: 64, rows: 8, cols: 8, pixels: [pixels, 0] };
            let form = Positions::Native;
            // the second image stands behind the first kept position of the ladder
            let at = n - 100 - tile / 2;
            let held = Marks::new(form, None, &[pic(20, 1), pic(at, 2)]);
            let saved = || {
                let mut b = Book::new(long, long, false);
                let mut table = PrefixCache::new(tile as u64, slots(long), 1, true, 0);
                b.begin(&mut table, &p, true, true, false, &held).unwrap();
                let mut to = 0;
                while to < p.len() {
                    to = (to + tile).min(p.len());
                    if b.part_done(&mut table, to, to.is_multiple_of(tile), true).is_some() {
                        b.captured(&mut table, to);
                    }
                }
                b.end_saved(&p, true);
                b.close(&mut table, true);
                (b, table)
            };
            let rows = |prompt: &[u32], marks: &Marks| {
                let (mut b, mut table) = saved();
                b.begin(&mut table, prompt, true, true, false, marks).unwrap().rows
            };
            let last = (n - 100) / tile * tile;
            assert_eq!(rows(&p, &held), n, "long {long}: the same prompt again");
            assert_eq!(rows(&q, &held), last, "long {long}: a next turn");
            let more = Marks::new(form, None, &[pic(20, 1), pic(at, 2), pic(n + 2, 3)]);
            assert_eq!(rows(&q, &more), last, "long {long}: a next turn with another image");
            // the second image differs: a position before it, where one is kept
            let second = Marks::new(form, None, &[pic(20, 1), pic(at, 9)]);
            for prompt in [&p, &q] {
                let got = rows(prompt, &second);
                assert!(got <= at && (got > 0) == long, "long {long}: {got}");
            }
            for other in [Marks::new(form, None, &[pic(20, 9), pic(at, 2)]), native(), Marks::new(Positions::Long, None, &[pic(20, 1), pic(at, 2)])] {
                assert_eq!([rows(&p, &other), rows(&q, &other)], [0, 0], "long {long}: {other:?}");
            }
        }
    }

    fn start_slot(table: &PrefixCache, k: u64) -> usize {
        table.held_slots().iter().find(|&&(t, _)| t == k).unwrap().1
    }

    // At 262,144 positions an end whose rows a later request rewrote (from a kept position
    // before it, in other tiles) is gone: the same prompt again does not take those rows.
    #[test]
    fn a_long_end_goes_when_its_rows_are_rewritten() {
        for fp8 in [false, true] {
            let mut e = Engine::new(true, fp8, 0, 0);
            let tile = kept_rows(true);
            let mut rng = Rng(11);
            let p = rng.tokens(3000);
            let ask = |prompt: Vec<u32>| Ask { prompt, wanted: true, spine: true, cancel: None, gen: 50 };
            assert_eq!(e.request(&ask(p.clone())), Some(0));
            assert_eq!(e.request(&ask(p.clone())), Some(3000), "the same prompt: its exact end");
            let mut q = p.clone();
            q.extend(rng.tokens(700));
            let kept = (p.len() - 9) / tile * tile;
            // cancelled after one part, past the first prompt's end: it saves no end of its own
            assert_eq!(e.request(&Ask { cancel: Some(1), ..ask(q) }), Some(kept));
            assert!(e.book.end.is_none());
            // the same prompt again goes on from a kept position below the rewritten rows, not
            // from the end
            assert_eq!(e.request(&ask(p.clone())), Some(kept), "not the end of a prompt whose rows were rewritten");
        }
    }

    // Parking copies one kept state: the deepest one inside the rows a parking slot holds. A
    // prompt a little longer than a slot is parked from the position the ladder keeps below
    // the slot's end, and comes back from there.
    #[test]
    fn parking_copies_the_deepest_kept_position_a_slot_holds() {
        for fp8 in [false, true] {
            let mut e = Engine::new(true, fp8, 1, PARK_CHUNK);
            let tile = kept_rows(true);
            let mut rng = Rng(5);
            let ask = |prompt: Vec<u32>| Ask { prompt, wanted: true, spine: true, cancel: None, gen: 20 };
            let p = rng.tokens(PARK_CHUNK as usize + 1100);
            assert_eq!(e.request(&ask(p.clone())), Some(0));
            let held: Vec<u64> = e.table.held_slots().iter().map(|&(t, _)| t).collect();
            let best = held.iter().copied().filter(|&t| t * tile as u64 <= PARK_CHUNK).max().unwrap();
            assert!(held.iter().any(|&t| t * tile as u64 > PARK_CHUNK), "{held:?}");
            assert_eq!(e.request(&ask(rng.tokens(2000))), Some(0));
            let mut more = p.clone();
            more.extend(rng.tokens(50));
            assert_eq!(e.request(&ask(more)), Some(best as usize * tile), "fp8 {fp8}: {held:?}");
            assert_eq!(e.card.unparks, 1);
        }
    }

    // A failed copy anywhere leaves nothing kept: the next request reads its prompt again.
    #[test]
    fn a_failed_copy_keeps_nothing() {
        for fail in 0..3 {
            let mut e = Engine::new(true, false, 1, 3 * PARK_CHUNK);
            let mut rng = Rng(3 + fail as u64);
            let a = rng.tokens(20_000);
            let ask = |prompt: Vec<u32>| Ask { prompt, wanted: true, spine: true, cancel: None, gen: 10 };
            e.request(&ask(a.clone()));
            e.request(&ask(rng.tokens(100)));
            e.card.fail_in = Some(fail);
            let mut b = a.clone();
            b.push(5);
            let got = e.request(&ask(b.clone()));
            e.card.fail_in = None;
            if got.is_none() {
                // only a parked prompt, whole, may be taken again
                assert!(e.table.held_slots().is_empty() && e.book.end.is_none() && !e.book.running());
                let again = e.request(&ask(b)).unwrap();
                assert!(again == 0 || e.tier.as_ref().unwrap().last().restored, "{again}");
            }
        }
    }

    #[test]
    fn qwen3_usable_for_resolves_per_placement_and_caps() {
        use crate::engine::direct_hbm::{limit_of, with_test_probes, TestFixture, TEST_CARD_BYTES};
        use crate::engine::multi_card::pci::PciAddr;
        const G: u64 = 1 << 30;
        let card96 = TEST_CARD_BYTES;
        let card48 = 48 * G;
        let ambiguous = "this machine has 8 cards: name the control node in GAUDIUM_CARD_CONTROL";
        let cfg_of = |cards: Option<&str>, cap: Option<u64>| {
            let mut c = crate::engine::EngineConfig::new("m".into(), "k".into());
            c.cards = cards.map(str::to_owned);
            c.hbm_limit_bytes = cap;
            c
        };

        let fixture = TestFixture::from_cards(
            &[("01:00.0", 0, Some(card96)), ("02:00.0", 1, Some(card48))],
            Err(ambiguous.into()),
        );
        with_test_probes(fixture, || {
            assert!(usable_for(&cfg_of(None, None)).unwrap_err().contains(ambiguous));
            assert_eq!(usable_for(&cfg_of(Some("01:00.0"), None)), Ok(Some(limit_of(card96))));
            assert_eq!(usable_for(&cfg_of(Some("02:00.0"), None)), Ok(Some(limit_of(card48))));
            assert_eq!(usable_for(&cfg_of(Some("01:00.0,02:00.0"), None)), Ok(Some(limit_of(card48))));
            assert_eq!(usable_for(&cfg_of(Some("01:00.0"), Some(40 * G))), Ok(Some(40 * G)));
            let miss = PciAddr::parse("09:00.0").unwrap().canonical();
            let err = usable_for(&cfg_of(Some("09:00.0"), None)).unwrap_err();
            assert!(err.contains(&miss) && err.contains("not found"), "{err}");
        });

        let single = TestFixture::from_cards(
            &[("01:00.0", 0, Some(card96))],
            Ok(Some(std::path::PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(single, || {
            assert_eq!(usable_for(&cfg_of(None, None)), Ok(Some(limit_of(card96))));
            assert_eq!(usable_for(&cfg_of(None, Some(40 * G))), Ok(Some(40 * G)));
        });
    }
}
