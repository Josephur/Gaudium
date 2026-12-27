//! The prompt pass of a one-lane request: 512-row tiles, two at a time where no image row is in
//! the way, from the position an earlier prompt's kept state allows.
use super::{
    layout::{ModelLayout, Numbers},
    runtime::{EmbedRows, ResidentModel},
    sample::Choice,
    spec::{context_update, pf_context_update, pf_context_update_b},
    is_full_layer, Result, KV_CHUNK, PREFILL_ROWS, ROWS,
};
use crate::{
    engine::{direct_host::SavedRows, direct_prefix::{park_from, slot_bytes, Snapshots, MAX_SLOTS}, direct_state::{FileKey, PromptState}, draft_rows::Rows as BlockRows, EngineConfig},
    live_report::LiveReporter,
};
use crate::engine::direct_prompt::Plan as PromptPlan;
use crate::engine::shared::park::{ParkPlan, ParkReport};
use crate::engine::shared::prefix_cache::{Plan, Reuse};
use crate::engine::multi_card::{relay::Read, Together};
use g2cf_exec::arena::Span;
use std::{path::Path, sync::atomic::{AtomicBool, Ordering}};

/// Rows between two positions a request can resume at: two prompt tiles, so a resumed prompt
/// runs the same tile pairs as a cold one.
pub(super) const TILE: usize = 2 * PREFILL_ROWS as usize;

/// Prompt positions a load of `cfg` keeps, in each of its lanes.
pub(super) fn slots(cfg: &EngineConfig) -> u64 {
    // calibration writes rows of its own behind the table's back
    if !cfg.fp8_calibrate { cfg.prefix_slots.min(MAX_SLOTS) } else { 0 }
}

/// HBM of `slots` kept positions.
pub(super) fn slots_bytes(layout: &ModelLayout, slots: u64) -> u64 {
    slots * slot_bytes(&layout.rings)
}

/// What a prompt leaves in the caches of `layout`: the rows of its full-attention K/V, which a prompt pass
/// only appends, and the rings of the sliding window, the target's and the drafter's. Every full-attention
/// cache is `kv_chunks` chunks of 16,384 rows (`LayerSpans::k_chunk`, `LayerSpans::v_chunk`).
pub(super) fn state(layout: &ModelLayout) -> PromptState {
    let full = layout.layers.iter().enumerate().filter(|&(l, _)| is_full_layer(l));
    let (target, drafter) = layout.rings.split_at(layout.rings.len().min(1));
    PromptState {
        what: "Muse Glimmer Direct",
        rows: saved_rows(full.map(|(_, s)| (s.k_cache, s.v_cache)), layout.cache).into(),
        chunk_rows: KV_CHUNK.into(),
        state: target.to_vec(),
        drafter: drafter.to_vec(),
        every: TILE as u64,
        group: PREFILL_ROWS.into(),
        packed: None,
    }
}

/// The rows of caches `(K, V)`, one pair a full-attention layer, by head: 16,384 keys of each of two heads of
/// 128 channels, and pages of 4,096 values of both heads side by side, BF16 ones or FP8 ones (`values8`), which
/// are paired within 256 rows (`mg_attn_prep` `-DV8`).
// TODO(rusty-bends-overhaul): a saved row range holds the values of exactly its tokens: `block` is
// a multiple of the rows the prep kernel permutes, and `row_bytes` is the layout's.
fn saved_rows(caches: impl Iterator<Item = (Span, Span)>, cache: Numbers) -> [SavedRows; 2] {
    let (k, v) = caches.unzip();
    let (v_row, v_block) = if cache.values8() { (256, 256) } else { (512, 128) };
    [
        SavedRows { caches: k, chunk_rows: u64::from(KV_CHUNK), heads: 2, row_bytes: 128 * cache.key().bytes(), block: 128 },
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
    let state = state(layout);
    Ok(park_from(state.what, told, ask, &state.caches()?, state.every, state.each(), slots, base, usable)?)
}

/// How the K/V rows of a load are stored, for the key of its prompts on disk.
// TODO(rusty-bends-overhaul): loads that store K or V in different formats have different keys.
fn kv_format(cache: Numbers) -> &'static str {
    match cache {
        Numbers::Bf16 => "BF16 keys, BF16 values",
        Numbers::Values8 => "BF16 keys, FP8 values (scaled by layer, rows paired in blocks of 256)",
        Numbers::Fp8 => "FP8 keys (x16), FP8 values (scaled by layer, rows paired in blocks of 256)",
    }
}

/// The key of the files of a load: all that decides the bytes behind a prompt tile but the tokens.
/// `weights`: the formats of the target's and the drafter's. A pair of 512-row tiles writes what the two
/// write one after the other, so loads of any lanes share their files.
pub(super) fn key<'a>(kernels: &'a Path, target: &'a Path, draft: Option<&'a Path>, weights: &[String; 2], cache: Numbers) -> FileKey<'a> {
    FileKey {
        engine: "Muse Glimmer Direct 2",
        switches: &["GAUDIUM_DIRECT_"],
        kernels,
        target,
        facts: vec![("prompt tiles", "512 rows".into()), ("weights", weights[0].clone()), ("K/V", kv_format(cache).into())],
        drafter: draft.map(|dir| (dir, weights[1].clone())),
    }
}

pub(super) struct Prompt<'a> {
    pub(super) ids: &'a [u32],
    pub(super) embeds: &'a EmbedRows,
    pub(super) stop: &'a AtomicBool,
    pub(super) pick: &'a Choice,
    /// Run rows a tile no longer fits behind in blocks (the block verifier's), not one by one.
    pub(super) blocks: bool,
    /// Optional synthetic prefix-cache mark for fixed non-zero steering dose.
    pub(super) steer_mark: Option<crate::engine::shared::prefix_cache::ImageId>,
    /// Other cards read it too, and one goes on.
    pub(super) together: Option<Together>,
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
    /// Another card goes on with it.
    pub(super) elsewhere: bool,
    pub(super) plan: Plan,
    /// What prefix parking copied for it (`None`: the load parks nothing).
    pub(super) park: Option<ParkReport>,
}

/// Run the prompt, from the furthest kept position it shares with an earlier one, if `reuse`.
pub(super) fn run(
    resident: &mut ResidentModel,
    kept: &mut Snapshots,
    p: &Prompt,
    reuse: Reuse,
    live: &LiveReporter,
    guard: &dyn Fn() -> std::result::Result<(), String>,
) -> Result<Ran> {
    let (ran, _) = run_inner(resident, kept, p, reuse, false, live, guard, None, None)?;
    Ok(ran)
}

/// Run the whole prompt from row 0 without reusing or recording cached rows (used when a
/// concurrent live `STEER_DOSE` overrides an armed `Mode::Auto` probe).
pub(super) fn run_tainted(
    resident: &mut ResidentModel,
    kept: &mut Snapshots,
    p: &Prompt,
    live: &LiveReporter,
    guard: &dyn Fn() -> std::result::Result<(), String>,
) -> Result<Ran> {
    let (ran, _) = run_inner(resident, kept, p, Reuse::Not, true, live, guard, None, None)?;
    Ok(ran)
}

/// Runs Phase 1 of `Mode::Auto` unsteered (`dose = 0.0`, `steer_mark = None`), ensuring
/// `verdict_row` executes fresh so its unsteered BF16 residual can be evaluated.
/// - If unarmed (`armed == false`): finishes the prompt normally and returns `Ok((ran, Some((false, None))))`
///   with zero extra prefill tiles.
/// - If armed (`armed == true`, `dose != 0.0`): short-circuits as soon as `verdict_row` is
///   evaluated, drops unsteered kept state, and returns `Ok((ran, Some((true, mark))))` so the
///   caller immediately re-runs the prompt at `verdict.dose` with `mark`.
pub(super) fn run_auto_probe(
    resident: &mut ResidentModel,
    kept: &mut Snapshots,
    p: &Prompt,
    reuse: Reuse,
    live: &LiveReporter,
    guard: &dyn Fn() -> std::result::Result<(), String>,
    reading: Option<usize>,
    verdict_row: usize,
    steer_dose: Option<&std::sync::atomic::AtomicU64>,
) -> Result<(Ran, Option<(crate::engine::direct_steer::AutoVerdict, Option<crate::engine::shared::prefix_cache::ImageId>)>)> {
    run_inner(resident, kept, p, reuse, false, live, guard, Some((reading, verdict_row)), steer_dose)
}

#[allow(clippy::too_many_arguments)]
fn run_inner(
    resident: &mut ResidentModel,
    kept: &mut Snapshots,
    p: &Prompt,
    reuse: Reuse,
    tainted: bool,
    live: &LiveReporter,
    guard: &dyn Fn() -> std::result::Result<(), String>,
    auto_probe: Option<(Option<usize>, usize)>,
    steer_dose: Option<&std::sync::atomic::AtomicU64>,
) -> Result<(Ran, Option<(crate::engine::direct_steer::AutoVerdict, Option<crate::engine::shared::prefix_cache::ImageId>)>)> {
    let ids: Vec<i32> = p.ids.iter().map(|&t| t as i32).collect();
    let mut images = p.embeds.images.clone();
    if let Some(m) = p.steer_mark {
        images.insert(0, m);
    }
    let images = &images;
    // (cards that read together all start at the first row)
    let reuse = if p.together.is_some() { reuse.afresh() } else { reuse };
    // (every prompt tile runs the loaded drafter's context, so its state is a whole one)
    let mut plan = kept.begin(&mut resident.session, &ids, images, reuse.only_if(!tainted), guard)?;
    // Under a Phase-1 Mode::Auto probe, `verdict_row` MUST execute fresh so its unsteered
    // residual can be downloaded; start cold if reuse would skip past `verdict_row`.
    if let Some((_, vrow)) = auto_probe {
        if plan.resume as usize > vrow {
            kept.failed();
            plan = kept.begin(&mut resident.session, &ids, images, false, guard)?;
            plan.resume = 0;
        }
    }
    live.set_cached(plan.resume);
    let mut from = plan.resume as usize;
    if let Some(who) = p.together.filter(|_| from == 0 && auto_probe.is_none()) {
        match super::rotate::read(resident, &ids, who, &|| p.stop.load(Ordering::Relaxed), &|rows| live.prefill_progress(rows as u64))? {
            Read::Alone => {}
            // TODO(rusty-bends-overhaul): no later request starts from what a card holds of a prompt it read
            // only in part.
            Read::Elsewhere => {
                kept.failed();
                return Ok((Ran { first: None, rows: 0, elsewhere: true, plan, park: None }, None));
            }
            Read::Here(rows) => {
                // (the positions on the way were never copied)
                kept.drained(&mut resident.session, &plan, 0, rows as u64, true, guard)?;
                live.prefill_progress(rows as u64);
                from = rows;
            }
        }
    }
    let mut verdict_out: Option<(crate::engine::direct_steer::AutoVerdict, Option<crate::engine::shared::prefix_cache::ImageId>)> = None;
    let mut armed_restart = false;
    let mut live_tainted = tainted;
    let (first, rows) = pass(
        resident,
        p,
        from,
        reuse != Reuse::Ahead,
        live,
        auto_probe,
        &mut |resident, src, row_in_src| {
            // Finding 3: if a live STEER_DOSE arrived mid-probe (even 0.0 for Auto -> Off),
            // cancel auto arming, apply the live dose, and never overwrite the live dose cell.
            if let Some(cell) = steer_dose {
                let packed = cell.load(std::sync::atomic::Ordering::Acquire);
                if (packed & super::engine::STEER_LIVE_OVERRIDE) != 0 {
                    let live_d = f32::from_bits(packed as u32);
                    if resident.steer_update(live_d)? {
                        live_tainted = true;
                    }
                    return Ok(false);
                }
            }
            let (reading, _) = auto_probe.unwrap();
            let (v, mark) = resident.steer_eval_auto(reading, src, row_in_src)?;
            if let Some(cell) = steer_dose {
                let packed = cell.load(std::sync::atomic::Ordering::Acquire);
                if (packed & super::engine::STEER_LIVE_OVERRIDE) != 0 {
                    let live_d = f32::from_bits(packed as u32);
                    let _ = resident.steer_update(live_d)?;
                    live_tainted = true;
                    return Ok(false);
                }
            }
            let restart = v.armed && v.dose != 0.0;
            verdict_out = Some((v, mark));
            armed_restart = restart;
            Ok(restart)
        },
        |resident, rows| {
            if tainted {
                Ok(())
            } else {
                kept.capture(&mut resident.session, &plan, rows as u64, guard)
            }
        },
    )?;
    if armed_restart || live_tainted {
        kept.failed();
    } else if rows < ids.len() {
        kept.stopped(&mut resident.session, &ids, images, rows as u64, true, guard)?;
    } else {
        // Generation writes behind the prompt only, and never a slot.
        kept.finished(&ids, images, rows as u64);
    }
    Ok((Ran { first, rows, elsewhere: false, plan, park: kept.park_last() }, verdict_out))
}

/// Evaluates any `auto_probe` covering `pos..pos+rows` BEFORE running the final-row readout pick,
/// so an armed probe on the final tile never asks the host (or local sampler) to pick token 0 for
/// a discarded unsteered pass.
// TODO(rusty-bends-overhaul): when `auto_probe` covers `vrow` and arms, `pick_last` is never
// called for the discarded probe tile.
fn resolve_tile_tail<C>(
    ctx: &mut C,
    auto_probe: &mut Option<(Option<usize>, usize)>,
    pos: usize,
    rows: usize,
    pass: Pass,
    pick: Option<usize>,
    on_verdict: &mut impl FnMut(&mut C, u8, usize) -> Result<bool>,
    pick_last: impl FnOnce(&mut C, usize) -> Result<Option<u32>>,
) -> Result<(bool, Option<u32>)> {
    if let Some((_, vrow)) = *auto_probe {
        if pos <= vrow && vrow < pos + rows {
            *auto_probe = None;
            let rel = vrow - pos;
            let (src, row_in_src) = match pass {
                Pass::Pair if rel >= PREFILL_ROWS as usize => (1, rel - PREFILL_ROWS as usize),
                Pass::Pair | Pass::Tile => (0, rel),
                Pass::Block => (2, rel),
                Pass::Token => (3, rel),
            };
            if on_verdict(ctx, src, row_in_src)? {
                return Ok((true, None));
            }
        }
    }
    let first = if let Some(row) = pick { pick_last(ctx, row)? } else { None };
    Ok((false, first))
}

/// The probe observes the source selected here before any final pick. A one-row
/// step does its own readout, so it never asks for a separate pick.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Pass {
    Pair,
    Tile,
    Block,
    Token,
}

// TODO(rusty-bends-overhaul): the pair starts on its grid, contains no embedding override,
// and the final pick is in the last buffer, before any padding.
pub(super) fn select(
    plan: PromptPlan, pos: usize, len: usize, most: usize, pairs: bool, blocks: bool, embeds: &EmbedRows,
) -> (Pass, usize, Option<usize>) {
    let together = |_, b: crate::engine::direct_prompt::Tile| {
        pairs && pos.is_multiple_of(TILE) && !embeds.has_any_in(pos as u32, b.end as u32)
    };
    if let Some(tiles) = plan.next(pos, len, most, |_, end| end, together) {
        let pass = if tiles.second.is_some() { Pass::Pair } else { Pass::Tile };
        (pass, tiles.last().end - pos, tiles.readout(len).map(|(_, row)| row))
    } else if blocks && most >= ROWS as usize {
        let rows = (len - pos).min(ROWS as usize);
        (Pass::Block, rows, (pos + rows == len).then_some(rows - 1))
    } else {
        (Pass::Token, 1, None)
    }
}

// TODO(rusty-bends-overhaul): the rows `from..` are run once each, in order, and `drained` sees
// every whole TILE; the drafter's context K/V follows each of the target's rows.
pub(super) fn pass(
    resident: &mut ResidentModel,
    p: &Prompt,
    from: usize,
    pairs: bool,
    live: &LiveReporter,
    mut auto_probe: Option<(Option<usize>, usize)>,
    on_verdict: &mut impl FnMut(&mut ResidentModel, u8, usize) -> Result<bool>,
    mut drained: impl FnMut(&mut ResidentModel, usize) -> Result<()>,
) -> Result<(Option<u32>, usize)> {
    let tile_rows = PREFILL_ROWS as usize;
    let context = resident.layout.context_tokens() as usize;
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
        let most = crate::engine::direct_trace::prompt_rows(pos)?;
        let (pass, rows, pick) = select(resident.prompt_plan, pos, len, most, pairs, p.blocks, p.embeds);
        match pass {
            Pass::Pair => {
                resident.prefill_pair_512(&tile(rest), &tile(&rest[tile_rows..]), pos as u32).map_err(at)?;
                if drafter {
                    pf_context_update(resident)?;
                    pf_context_update_b(resident)?;
                }
            }
            Pass::Tile => {
                resident.prefill_chunk_256(&tile(rest), pos as u32, &embeds(rows)).map_err(at)?;
                if drafter {
                    pf_context_update(resident)?;
                }
            }
            Pass::Block => {
                resident.block_pass_embed(&BlockRows::chain(tile(rest)), pos as u32, pick.is_some(), &embeds(rows)).map_err(at)?;
                if drafter {
                    context_update(resident)?;
                }
            }
            Pass::Token => {
                resident.step_token_embed(rest[0], pos as u32, rest.len() == 1, p.embeds.at(pos as u32)).map_err(at)?;
            }
        };
        // Decide Mode::Auto verdict BEFORE any final-row pick so an armed probe on the final tile
        // never sends a duplicate P_ROW or records a discarded local pick.
        let (restarted, picked) = resolve_tile_tail(
            resident,
            &mut auto_probe,
            pos,
            rows,
            pass,
            pick,
            &mut |res, src, row_in_src| on_verdict(res, src, row_in_src),
            |res, row| match pass {
                Pass::Pair => Ok(Some(res.prefill_readout_row_b(row, p.pick, (len - 1) as u32)?)),
                Pass::Tile => Ok(Some(res.prefill_readout_row(row, p.pick, (len - 1) as u32)?)),
                Pass::Block => {
                    let lists = res.block_lists(p.pick)?;
                    Ok(Some(res.block_token(p.pick, lists.as_deref(), row, (len - 1) as u32)?))
                }
                Pass::Token => Ok(None),
            },
        )?;
        if restarted {
            return Ok((None, pos + rows));
        }
        if let Some(tok) = picked {
            first = Some(tok);
        }
        pos += rows;
        drained(resident, pos)?;
        live.prefill_progress(pos as u64);
    }
    Ok((first, pos))
}

#[cfg(test)]
mod tests {
    use super::super::layout::{Drafter, Formats, Numbers};
    use super::*;

    #[test]
    fn prompt_plan_matches_previous_pair_tile_block_and_token_choices() {
        use crate::engine::direct_prompt::Tail;
        let (width, block, cap) = (PREFILL_ROWS as usize, ROWS as usize, KV_CHUNK as usize * 2);
        for has_pair in [false, true] {
            let plan = PromptPlan::new(width, cap, has_pair, Tail::Smaller);
            for pos in [0, 1, width, TILE, cap / 2 - TILE, cap / 2, cap - TILE, cap - width - 1, cap - width, cap - width + 1, cap - 1] {
                for left in [1, block - 1, block, block + 1, width - 1, width, width + 1, TILE - 1, TILE, TILE + 1] {
                    if pos + left > cap {
                        continue;
                    }
                    for most in [1, block, width - 1, width, TILE - 1, TILE, usize::MAX] {
                        for (pairs, blocks) in [(true, true), (true, false), (false, true), (false, false)] {
                            for image in [None, Some(pos), Some(pos + width), Some(pos + left - 1), Some(pos + left)] {
                                let embeds = EmbedRows { positions: image.map(|i| i as u32).into_iter().collect(), rows: vec![], images: vec![] };
                                let (kind, size) = if pairs && has_pair && most >= TILE && pos % TILE == 0
                                    && left > width && pos + TILE <= cap && image.is_none_or(|i| i >= pos + left.min(TILE))
                                {
                                    (Pass::Pair, TILE)
                                } else if most >= width && pos + width <= cap {
                                    (Pass::Tile, width)
                                } else if blocks && most >= block {
                                    (Pass::Block, block)
                                } else {
                                    (Pass::Token, 1)
                                };
                                let pick = (left <= size && kind != Pass::Token)
                                    .then(|| if kind == Pass::Pair { left - width - 1 } else { left - 1 });
                                let now = select(plan, pos, pos + left, most, pairs, blocks, &embeds);
                                assert_eq!(now, (kind, left.min(size), pick), "pos={pos} left={left} most={most} image={image:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn prompt_plan_routes_probe_and_pick_to_the_correct_tile() {
        let w = PREFILL_ROWS as usize;
        for (pass, relative, expected) in [
            (Pass::Pair, w - 1, (0, w - 1)), (Pass::Pair, w, (1, 0)),
            (Pass::Block, 1, (2, 1)), (Pass::Token, 0, (3, 0)),
        ] {
            let mut probe = Some((None, TILE + relative));
            let pick = (pass != Pass::Token).then_some(1);
            let result = resolve_tile_tail(
                &mut (), &mut probe, TILE, if pass == Pass::Pair { w + 2 } else { relative + 1 },
                pass, pick, &mut |_, src, row| {
                    assert_eq!((src, row), expected);
                    Ok(false)
                },
                |_, row| Ok(Some(row as u32)),
            ).unwrap();
            assert_eq!(result, (false, pick.map(|r| r as u32)));
            assert!(probe.is_none());
        }
    }

    #[test]
    fn armed_auto_probe_on_final_tile_decides_before_picking_token_zero() {
        let mut probe = Some((None, 63));
        let mut picks = 0usize;
        let (restarted, tok) = resolve_tile_tail(
            &mut picks,
            &mut probe,
            0,
            64,
            Pass::Tile,
            Some(63),
            &mut |_, src, row| {
                assert_eq!((src, row), (0, 63));
                Ok(true) // armed
            },
            |p, _| {
                *p += 1;
                Ok(Some(42))
            },
        )
        .unwrap();
        assert!(restarted);
        assert_eq!(tok, None);
        assert_eq!(picks, 0, "armed probe on final tile must never invoke pick_last");

        // Unarmed probe on final tile evaluates verdict first and still invokes pick_last once.
        let mut probe2 = Some((None, 63));
        let mut order = Vec::new();
        let (restarted2, tok2) = resolve_tile_tail(
            &mut order,
            &mut probe2,
            0,
            64,
            Pass::Tile,
            Some(63),
            &mut |log, _, _| {
                log.push("verdict");
                Ok(false)
            },
            |log, row| {
                assert_eq!(row, 63);
                log.push("pick");
                Ok(Some(77))
            },
        )
        .unwrap();
        assert!(!restarted2);
        assert_eq!(tok2, Some(77));
        assert_eq!(order, vec!["verdict", "pick"]);
    }

    #[test]
    fn saved_values_follow_the_format_of_the_load() {
        // (the row token k of a 256-row block is stored in, as the prep kernel's -DV8 build writes it)
        let row = |k: u64| (k & !255) | ((k & 127) << 1) | ((k >> 7) & 1);
        for cache in [Numbers::Bf16, Numbers::Values8, Numbers::Fp8] {
            let mode = Formats { cache, ..Formats::BF16 };
            let bytes = ModelLayout::required_hbm_bytes_for_ctx(Drafter::Absent, mode, None, 65_536);
            let l = ModelLayout::build_for_ctx(0x1001_6000_8000_0000, bytes, Drafter::Absent, mode, None, 65_536).unwrap();
            assert_eq!(l.cache, cache);
            let of = state(&l).rows;
            let [k, v] = &of[..] else { panic!("{} forms of rows", of.len()) };
            for s in [k, v] {
                // the rows of the whole context fill each cache exactly
                let rows = u64::from(l.kv_chunks) * u64::from(KV_CHUNK);
                assert!(s.caches.len() == 13 && s.caches.iter().all(|c| c.bytes() == rows * s.heads * s.row_bytes));
                s.layout(TILE as u64).unwrap();
            }
            if cache.values8() {
                assert!((0..4096).all(|k| row(k) / v.block == k / v.block), "a value leaves its block");
                assert!((0..4096).any(|k| row(k) / 128 != k / 128), "blocks of 128 rows would do");
            }
        }
    }

    #[test]
    fn prompts_on_disk_name_the_format_of_their_values() {
        let [bf16, fp8, both] = [Numbers::Bf16, Numbers::Values8, Numbers::Fp8].map(super::kv_format);
        assert!(both != bf16 && both != fp8);
        assert_ne!(bf16, fp8);
        assert!(bf16.contains("BF16 values") && fp8.contains("FP8 values"));
    }
}
