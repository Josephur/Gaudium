//! The prompt pass of a one-lane request: 512-row tiles, two at a time where no image row is in
//! the way, from the position an earlier prompt's kept state allows.
use super::{
    layout::ModelLayout,
    runtime::{EmbedRows, ResidentModel},
    sample::Choice,
    spec::{context_update, pf_context_update, pf_context_update_b},
    is_full_layer, Result, KV_CHUNK, PREFILL_ROWS, ROWS,
};
use crate::{
    engine::{
        direct_files::{self, Contents, Disk},
        direct_host::SavedRows,
        direct_prefix::{park_from, slot_bytes, Linear, Rows, Snapshots, MAX_SLOTS},
        qwen3::{
            park_tier::{ParkPlan, ParkReport},
            prefix_cache::{Plan, PrefixCache},
        },
        EngineConfig,
    },
    live_report::LiveReporter,
};
use crate::prompt_store::{Config, Key, Store};
use g2cf_exec::arena::Span;
use std::{path::Path, sync::atomic::{AtomicBool, Ordering}};

/// Rows between two positions a request can resume at: two prompt tiles, so a resumed prompt
/// runs the same tile pairs as a cold one.
const TILE: usize = 2 * PREFILL_ROWS as usize;

/// Prompt positions a load of `cfg` keeps, in each of its lanes.
pub(super) fn slots(cfg: &EngineConfig) -> u64 {
    // calibration writes rows of its own behind the table's back
    if !cfg.fp8_calibrate { cfg.prefix_slots.min(MAX_SLOTS) } else { 0 }
}

/// HBM of `slots` kept positions.
pub(super) fn slots_bytes(layout: &ModelLayout, slots: u64) -> u64 {
    slots * slot_bytes(&layout.rings)
}

/// The full-attention K/V of `layout`: the rows a prompt pass only appends. Every cache is
/// `kv_chunks` chunks of 16,384 rows (`LayerSpans::k_chunk`, `LayerSpans::v_chunk`).
pub(super) fn rows(layout: &ModelLayout) -> Rows {
    Rows {
        caches: layout
            .layers
            .iter()
            .enumerate()
            .filter(|&(l, _)| is_full_layer(l))
            .flat_map(|(_, s)| [s.k_cache, s.v_cache])
            .collect(),
        chunks: u64::from(layout.kv_chunks),
        chunk_rows: u64::from(KV_CHUNK),
        compact: None,
    }
}

/// The same rows by head: 16,384 keys of each of two heads of 128 channels, and pages of 4,096
/// values of both heads side by side, FP8 ones paired within 256 rows (`mg_attn_prep` `-DV8`).
// TODO(rusty-bends-overhaul): a saved row range holds the values of exactly its tokens: `block` is
// a multiple of the rows the prep kernel permutes, and `row_bytes` is the layout's.
pub(super) fn host_rows(layout: &ModelLayout) -> [SavedRows; 2] {
    let full = layout.layers.iter().enumerate().filter(|&(l, _)| is_full_layer(l));
    saved_rows(full.map(|(_, s)| (s.k_cache, s.v_cache)), layout.values8)
}

/// The same of caches `(K, V)`, one pair a full-attention layer, with FP8 values (`values8`) or BF16 ones.
pub(super) fn saved_rows(caches: impl Iterator<Item = (Span, Span)>, values8: bool) -> [SavedRows; 2] {
    let (k, v) = caches.unzip();
    let (v_row, v_block) = if values8 { (256, 256) } else { (512, 128) };
    [
        SavedRows { caches: k, chunk_rows: u64::from(KV_CHUNK), heads: 2, row_bytes: 256, block: 128 },
        SavedRows { caches: v, chunk_rows: 4096, heads: 1, row_bytes: v_row, block: v_block },
    ]
}

/// Prefix parking of a load of `layout` that keeps `slots` positions: `(parking slots, rows per
/// slot)` it was `told`, or what `ask` (`--prefix-park-gb`) gets beside `base` bytes of the rest
/// of the plan in `usable` HBM (`None`: what is asked).
pub(super) fn park(
    layout: &ModelLayout,
    slots: u64,
    told: Option<(u64, u64)>,
    ask: Option<&crate::prefix_park::Config>,
    base: u64,
    usable: Option<u64>,
) -> Result<Option<ParkPlan>> {
    Ok(park_from("Muse Glimmer Direct", told, ask, &rows(layout), TILE as u64, slot_bytes(&layout.rings), slots, base, usable)?)
}

/// The table and the copies of the sliding-window caches. Full-attention K/V is appended only:
/// its rows stay valid up to the held prompt's end. With `park`, whole prompts another
/// conversation pushes off the card are kept beside it.
pub(super) fn snapshots(
    resident: &mut ResidentModel,
    slots: u64,
    park: Option<ParkPlan>,
    guard: &dyn Fn() -> std::result::Result<(), String>,
) -> Result<Snapshots> {
    let rings = resident.layout.rings.clone();
    let table = PrefixCache::new(TILE as u64, slots, slot_bytes(&rings), true, 0);
    let mut kept = Snapshots::prepare(&mut resident.session, table, &Linear(&rings), guard)?;
    if let Some(plan) = park {
        let rows = rows(&resident.layout);
        kept = kept.with_parking(&mut resident.session, rows, &Linear(&rings), plan, guard)?;
    }
    let host = host_rows(&resident.layout);
    kept.with_host(&mut resident.session, &host, &[resident.hbm], guard)
}

/// The kept positions of a load, and its prompts on disk.
pub(super) type Reuse<'a> = (&'a mut Snapshots, Option<&'a mut Disk>);

/// How the K/V rows of a load are stored, for the key of its prompts on disk.
// TODO(rusty-bends-overhaul): loads that store K or V in different formats have different keys.
fn kv_format(values8: bool) -> &'static str {
    if values8 { "BF16 keys, FP8 values (scaled by layer, rows paired in blocks of 256)" } else { "BF16 keys, BF16 values" }
}

/// Rows between the positions that a load of one lane and one of several can both go on from.
pub(super) const EVERY: u64 = TILE as u64;

/// What a file holds of a prompt, of one lane or of several: the caches in `rows`, and the sliding
/// window's rings and the drafter's in `rings`.
pub(super) fn contents(rows: Vec<SavedRows>, rings: &[Span]) -> Contents {
    let (target, drafter) = rings.split_at(rings.len().min(1));
    Contents { rows, group: PREFILL_ROWS.into(), state: target.to_vec(), drafter: drafter.to_vec() }
}

/// The store of a load's prompts, keyed by all that decides the bytes behind a prompt tile but the
/// tokens. `weights`: the format of the target's. A pair of 512-row tiles writes what the two write
/// one after the other, so loads of any lanes share their files.
// TODO(rusty-bends-overhaul): two loads of one build with equal keys write the same bytes for the
// same prompt.
pub(super) fn store(cfg: &Config, of: &Contents, kernels: &Path, target: &Path, weights: &str, values8: bool) -> Result<Store> {
    let mut key = direct_files::identity("Muse Glimmer Direct 2", kernels, &["GAUDIUM_DIRECT_"], target)?;
    key.extend([
        ("prompt tiles", "512 rows".into()),
        ("weights", weights.into()),
        ("K/V", kv_format(values8).into()),
        ("layout", of.layout()),
    ]);
    Ok(Store::new(cfg, Key(key)))
}

/// Prompts of this load of one lane on disk (`--prompt-store`). `weights`: the formats of the
/// target's and the drafter's.
pub(super) fn disk(resident: &ResidentModel, cfg: &Config, kernels: &Path, target: &Path, draft: Option<&Path>, weights: &[String; 2]) -> Result<Disk> {
    let of = contents(host_rows(&resident.layout).into(), &resident.layout.rings);
    let store = store(cfg, &of, kernels, target, &weights[0], resident.layout.values8)?.with_drafter(of.drafter(draft, &weights[1])?);
    Disk::new(vec![store], vec![resident.hbm], of)
}

pub(super) struct Prompt<'a> {
    pub(super) ids: &'a [u32],
    pub(super) embeds: &'a EmbedRows,
    pub(super) stop: &'a AtomicBool,
    pub(super) pick: &'a Choice,
    /// Run rows a tile no longer fits behind in blocks (the block verifier's), not one by one.
    pub(super) blocks: bool,
    /// Optional synthetic prefix-cache mark for fixed non-zero steering dose.
    pub(super) steer_mark: Option<crate::engine::qwen3::prefix_cache::ImageId>,
}

/// The first `N` tokens of `ids`, padded.
fn tile<const N: usize>(ids: &[u32]) -> [u32; N] {
    let mut out = [0; N];
    let n = ids.len().min(N);
    out[..n].copy_from_slice(&ids[..n]);
    out
}

/// What [`run`] did.
pub(super) struct Ran {
    /// The target pick behind the prompt. `None` when the pass was cancelled, or when the last
    /// row ran as a single step (its logits are then on the card).
    pub(super) first: Option<u32>,
    /// Rows of the prompt that are on the card: all, or fewer when it was cancelled.
    pub(super) rows: usize,
    pub(super) plan: Plan,
    /// What prefix parking copied for it (`None`: the load parks nothing).
    pub(super) park: Option<ParkReport>,
}

/// Run the prompt, from the furthest kept position it shares with the last one, or with one on
/// `disk`, if `reuse`.
pub(super) fn run(
    resident: &mut ResidentModel,
    (kept, mut disk): Reuse,
    p: &Prompt,
    reuse: bool,
    live: &LiveReporter,
    guard: &dyn Fn() -> std::result::Result<(), String>,
) -> Result<Ran> {
    let ids: Vec<i32> = p.ids.iter().map(|&t| t as i32).collect();
    let mut images = p.embeds.images.clone();
    if let Some(m) = p.steer_mark {
        images.insert(0, m);
    }
    let images = &images;
    // (every prompt tile runs the loaded drafter's context, so its state is a whole one)
    let plan = kept.begin_with(&mut resident.session, disk.as_deref_mut(), &ids, images, reuse, true, guard)?;
    let mut save = |resident: &mut ResidentModel, rows: u64| match disk.as_mut() {
        Some(disk) => disk.save(&mut resident.session, rows, true, guard),
        None => Ok(()),
    };
    if plan.resume > 0 {
        // (the state it starts from may be the one to save)
        save(resident, plan.resume)?;
    }
    live.set_cached(plan.resume);
    let (first, rows) = pass(resident, p, plan.resume as usize, live, |resident, rows| {
        kept.capture(&mut resident.session, &plan, rows as u64, guard)?;
        save(resident, rows as u64)
    })?;
    if rows < ids.len() {
        kept.stopped(&mut resident.session, &ids, images, rows as u64, true, guard)?;
    } else {
        // Generation writes behind the prompt only, and never a slot.
        kept.finished(&ids, images, rows as u64);
    }
    Ok(Ran { first, rows, plan, park: kept.park_last() })
}

// TODO(rusty-bends-overhaul): the rows `from..` are run once each, in order, and `drained` sees
// every whole TILE; the drafter's context K/V follows each of the target's rows.
fn pass(
    resident: &mut ResidentModel,
    p: &Prompt,
    from: usize,
    live: &LiveReporter,
    mut drained: impl FnMut(&mut ResidentModel, usize) -> Result<()>,
) -> Result<(Option<u32>, usize)> {
    let (tile_rows, block) = (PREFILL_ROWS as usize, ROWS as usize);
    let (context, max_kv) = (resident.layout.context_tokens() as usize, resident.layout.max_kv_tokens() as usize);
    let len = p.ids.len();
    if len == 0 || len > context || from >= len {
        return Err(format!("a prompt pass of {from}..{len} exceeds the {context} context").into());
    }
    let drafter = resident.draft_dags.is_some();
    let mut first = None;
    let mut pos = from;
    while pos < len {
        if p.stop.load(Ordering::Relaxed) {
            break;
        }
        let rest = &p.ids[pos..];
        let embeds = |rows: usize| -> Vec<(u32, &[u16])> {
            (0..rows).filter_map(|r| Some((r as u32, p.embeds.at((pos + r) as u32)?))).collect()
        };
        let at = |e: super::Error| format!("prompt rows at {pos}: {e}");
        let rows;
        let most = crate::engine::direct_trace::prompt_rows(pos)?;
        if resident.has_prefill_pair()
            && most >= TILE
            && pos.is_multiple_of(TILE)
            && rest.len() > tile_rows
            && pos + TILE <= max_kv
            && !p.embeds.has_any_in(pos as u32, (pos + rest.len().min(TILE)) as u32)
        {
            rows = rest.len().min(TILE);
            resident.prefill_pair_512(&tile(rest), &tile(&rest[tile_rows..]), pos as u32).map_err(at)?;
            if drafter {
                pf_context_update(resident)?;
                pf_context_update_b(resident)?;
            }
            if rows == rest.len() {
                let row = rows - tile_rows - 1;
                first = Some(resident.prefill_readout_row_b(row, p.pick, (len - 1) as u32)?);
            }
        } else if most >= tile_rows && pos + tile_rows <= max_kv {
            rows = rest.len().min(tile_rows);
            resident.prefill_chunk_256(&tile(rest), pos as u32, &embeds(rows)).map_err(at)?;
            if drafter {
                pf_context_update(resident)?;
            }
            if rows == rest.len() {
                first = Some(resident.prefill_readout_row(rows - 1, p.pick, (len - 1) as u32)?);
            }
        } else if p.blocks && most >= block {
            rows = rest.len().min(block);
            let last = rows == rest.len();
            resident.block_pass_embed(&tile(rest), pos as u32, last, &embeds(rows)).map_err(at)?;
            if drafter {
                context_update(resident)?;
            }
            if last {
                first = Some(if p.pick.reads_rows() {
                    resident.pick_block_row(rows - 1, p.pick, (len - 1) as u32)?
                } else {
                    resident.block_argmax()?[rows - 1]
                });
            }
        } else {
            rows = 1;
            resident.step_token_embed(rest[0], pos as u32, rest.len() == 1, p.embeds.at(pos as u32)).map_err(at)?;
        }
        pos += rows;
        drained(resident, pos)?;
        live.prefill_progress(pos as u64);
    }
    Ok((first, pos))
}

#[cfg(test)]
mod tests {
    use super::super::layout::Drafter;
    use super::*;

    #[test]
    fn saved_values_follow_the_format_of_the_load() {
        // (the row token k of a 256-row block is stored in, as the prep kernel's -DV8 build writes it)
        let row = |k: u64| (k & !255) | ((k & 127) << 1) | ((k >> 7) & 1);
        for fp8 in [false, true] {
            let bytes = ModelLayout::required_hbm_bytes_for_ctx(Drafter::Absent, fp8, None, 65_536);
            let l = ModelLayout::build_for_ctx(0x1001_6000_8000_0000, bytes, Drafter::Absent, fp8, None, 65_536).unwrap();
            assert_eq!(l.values8, fp8);
            let [k, v] = host_rows(&l);
            for s in [&k, &v] {
                // the rows of the whole context fill each cache exactly
                let rows = u64::from(l.kv_chunks) * u64::from(KV_CHUNK);
                assert!(s.caches.len() == 13 && s.caches.iter().all(|c| c.bytes() == rows * s.heads * s.row_bytes));
                s.layout(TILE as u64).unwrap();
            }
            if fp8 {
                assert!((0..4096).all(|k| row(k) / v.block == k / v.block), "a value leaves its block");
                assert!((0..4096).any(|k| row(k) / 128 != k / 128), "blocks of 128 rows would do");
            }
        }
    }

    #[test]
    fn prompts_on_disk_name_the_format_of_their_values() {
        let [bf16, fp8] = [false, true].map(super::kv_format);
        assert_ne!(bf16, fp8);
        assert!(bf16.contains("BF16 values") && fp8.contains("FP8 values"));
    }
}
