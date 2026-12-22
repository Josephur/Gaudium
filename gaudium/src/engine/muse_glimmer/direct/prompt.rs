//! The prompt pass of a one-lane request: 512-row tiles, two at a time where no image row is in
//! the way, from the position an earlier prompt's kept state allows.
use super::{
    layout::ModelLayout,
    runtime::{EmbedRows, ResidentModel},
    sample::Choice,
    spec::{context_update, pf_context_update, pf_context_update_b},
    Result, PREFILL_ROWS, ROWS,
};
use crate::{
    engine::{
        direct_prefix::{slot_bytes, Snapshots, MAX_SLOTS},
        qwen3::prefix_cache::{Plan, PrefixCache},
        EngineConfig,
    },
    live_report::LiveReporter,
};
use std::sync::atomic::{AtomicBool, Ordering};

/// Rows between two positions a request can resume at: two prompt tiles, so a resumed prompt
/// runs the same tile pairs as a cold one.
const TILE: usize = 2 * PREFILL_ROWS as usize;

/// Prompt positions a load of `cfg` keeps.
pub(super) fn slots(cfg: &EngineConfig) -> u64 {
    // calibration writes rows of its own behind the table's back
    if cfg.lanes == 1 && !cfg.fp8_calibrate { cfg.prefix_slots.min(MAX_SLOTS) } else { 0 }
}

/// HBM of `slots` kept positions.
pub(super) fn slots_bytes(layout: &ModelLayout, slots: u64) -> u64 {
    slots * slot_bytes(&layout.rings)
}

/// The table and the copies of the sliding-window caches. Full-attention K/V is appended only:
/// its rows stay valid up to the held prompt's end.
pub(super) fn snapshots(
    resident: &mut ResidentModel,
    slots: u64,
    guard: &dyn Fn() -> std::result::Result<(), String>,
) -> Result<Snapshots> {
    let rings = resident.layout.rings.clone();
    let table = PrefixCache::new(TILE as u64, slots, slot_bytes(&rings), true, 0);
    Snapshots::prepare(&mut resident.session, table, &rings, guard)
}

pub(super) struct Prompt<'a> {
    pub(super) ids: &'a [u32],
    pub(super) embeds: &'a EmbedRows,
    pub(super) stop: &'a AtomicBool,
    pub(super) pick: &'a Choice,
    /// Run rows a tile no longer fits behind in blocks (the block verifier's), not one by one.
    pub(super) blocks: bool,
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
}

/// Run the prompt, from the furthest kept position it shares with the last one if `reuse`.
pub(super) fn run(
    resident: &mut ResidentModel,
    kept: &mut Snapshots,
    p: &Prompt,
    reuse: bool,
    live: &LiveReporter,
    guard: &dyn Fn() -> std::result::Result<(), String>,
) -> Result<Ran> {
    let ids: Vec<i32> = p.ids.iter().map(|&t| t as i32).collect();
    let images = &p.embeds.images;
    let plan = kept.begin(&mut resident.session, &ids, images, reuse, guard)?;
    live.set_cached(plan.resume);
    let (first, rows) = pass(resident, p, plan.resume as usize, live, |resident, rows| {
        kept.capture(&mut resident.session, &plan, rows as u64, guard)
    })?;
    if rows < ids.len() {
        kept.stopped(&mut resident.session, &ids, images, rows as u64, guard)?;
    } else {
        // Generation writes behind the prompt only, and never a slot.
        kept.finished(&ids, images, rows as u64);
    }
    Ok(Ran { first, rows, plan })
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
        if resident.has_prefill_pair()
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
        } else if pos + tile_rows <= max_kv {
            rows = rest.len().min(tile_rows);
            resident.prefill_chunk_256(&tile(rest), pos as u32, &embeds(rows)).map_err(at)?;
            if drafter {
                pf_context_update(resident)?;
            }
            if rows == rest.len() {
                first = Some(resident.prefill_readout_row(rows - 1, p.pick, (len - 1) as u32)?);
            }
        } else if p.blocks {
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
