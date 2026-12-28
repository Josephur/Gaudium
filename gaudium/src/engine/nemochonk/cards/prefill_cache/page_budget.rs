//! The command pages the prompt programs of a stage take, estimated before a card opens.
use super::options::PrefillOptions;
use super::tile_options::{MixerSplit, ZeroEdma};
use crate::engine::nemochonk::cards::decode_cache::ctx_bucket_for;
use crate::engine::nemochonk::experts::wide::{
    estimate_v2_moe_block_pages, v2_fp8_128_short_rows_active, V2WidePlan, V2_SRAM_BANK_MAX_BYTES,
};
use crate::engine::nemochonk::runtime::engine::{NEMOCHONK_TILE_ROWS, POOL_PIN_DECODE_RESERVE_PAGES};
use crate::engine::nemochonk::spec::{DsaSharing, MixerSpec, NemoChonkSpec};
use std::ops::Range;

/// The pages `auto` spends on direct offsets for a context length above 8K, whose programs are
/// prepared while a prompt waits. On Nano 9,440 more pages cost 1.4 s for every length and left
/// too few for the experts; on Flash the recurrent mixers alone take up to 2,680.
pub(super) const AUTO_LONG_CTX_PAGES: u64 = 3_500;

/// What a stage keeps besides the prompt programs, the experts and [`POOL_PIN_DECODE_RESERVE_PAGES`]:
/// the session, the drafter and the first decode programs, about 1,009 pages, with room to spare.
// TODO(rusty-bends-overhaul): with the decode reserve this exceeds the pages those hold on both models.
const DIRECT_OFFSET_MARGIN_PAGES: u64 = 3_584;

/// All the command pages of a card's session.
pub(crate) const POOL_PAGES: u64 = (g2cf_exec::runtime::dag::MAX_STOCK_SHARED_BYTES / 4096) as u64;

/// The command pages of a session that has `wide` more bytes of commands than the common ones
/// ([`crate::engine::direct_owner::own_wide_commands`]).
// TODO(rusty-bends-overhaul): never more pages than the session of the stage was opened with.
pub(crate) const fn pool_pages(wide: u64) -> u64 {
    POOL_PAGES + wide / 4096
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StagePages {
    /// The prompt programs of one tile width and context length.
    pub prefill: u64,
    /// The wide expert programs of one block.
    pub one_moe: u64,
    /// The wide expert programs of all blocks of the stage.
    pub all_moe: u64,
}

/// The mixers that address the pieces of a tile in place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct DirectOffsets {
    pub gdp: bool,
    pub shared_sparse: bool,
    pub full_sparse: bool,
}

#[derive(Clone, Copy, Default)]
struct Blocks {
    gdp: u64,
    full_sparse: u64,
    shared_sparse: u64,
    dense: u64,
    moe: u64,
}

impl Blocks {
    fn of(spec: &NemoChonkSpec, blocks: Range<usize>) -> Self {
        let mut n = Self::default();
        for b in &spec.blocks[blocks] {
            match &b.mixer {
                MixerSpec::Gdp(_) => n.gdp += 1,
                MixerSpec::SparseMqa(m) if matches!(m.sharing, DsaSharing::Shared) => n.shared_sparse += 1,
                MixerSpec::SparseMqa(_) => n.full_sparse += 1,
            }
            if b.kind.has_moe() {
                n.moe += 1;
            } else if b.kind.has_dense_ffn() {
                n.dense += 1;
            }
        }
        n
    }
}

/// The pages by which an index scan grows with the context.
fn scan_pages(ctx: u64) -> Result<u64, String> {
    Ok(match ctx_bucket_for(ctx, ctx as u32)? {
        0..=32_768 => 0,
        32_769..=131_072 => 120,
        131_073..=262_144 => 240,
        262_145..=524_288 => 504,
        _ => 1_008,
    })
}

/// The pages of one index scan and its attention over a context of `ctx`.
pub(crate) fn scan_site_pages(ctx: u64) -> Result<u64, String> {
    Ok(195 + scan_pages(ctx)?)
}

// (measured on the programs of both models: the recurrent mixer with 40 and with 24 heads. Its two
// halves of the heads are shorter programs with 40 heads and longer ones with 24)
const fn gdp_pages(heads: usize, halves: bool) -> u64 {
    match (heads >= 40, halves) {
        (true, false) => 217,
        (true, true) => 96,
        (false, false) => 77,
        (false, true) => 280,
    }
}

/// The pages of a stage that runs tiles of `rows` up to a context of `ctx`.
// TODO(rusty-bends-overhaul): at least the pages the planned programs take, on both models from 8K to 1M.
pub(crate) fn stage_pages(
    spec: &NemoChonkSpec,
    blocks: Range<usize>,
    rows: u32,
    ctx: u64,
    options: PrefillOptions,
) -> Result<StagePages, String> {
    let mut pages = split_pages(spec, blocks.clone(), rows, ctx, options)?;
    if let Some((_, prefill)) = plan_direct(spec, blocks, rows, ctx, options, pages)? {
        pages.prefill = prefill;
    }
    Ok(pages)
}

/// The mixers of a stage that address the pieces of a tile of `rows` in place: the recurrent ones
/// first, which save the most copies for a page, then attention over a shared index, then attention
/// with its own. A kind whose pages do not fit beside the experts and decode programs keeps its loop.
pub(crate) fn direct_offsets(
    spec: &NemoChonkSpec,
    blocks: Range<usize>,
    rows: u32,
    ctx: u64,
    options: PrefillOptions,
) -> Result<DirectOffsets, String> {
    let pages = split_pages(spec, blocks.clone(), rows, ctx, options)?;
    Ok(plan_direct(spec, blocks, rows, ctx, options, pages)?.map_or(DirectOffsets::default(), |(d, _)| d))
}

fn split_pages(
    spec: &NemoChonkSpec,
    blocks: Range<usize>,
    rows: u32,
    ctx: u64,
    options: PrefillOptions,
) -> Result<StagePages, String> {
    let n = Blocks::of(spec, blocks);
    let unit = NEMOCHONK_TILE_ROWS;
    let pieces = u64::from(rows.div_ceil(unit));
    const SPARSE: u64 = 205;
    let mixers = n.gdp + n.full_sparse + n.shared_sparse;
    let piece = n.gdp * gdp_pages(spec.gdp.n_v_heads as usize, options.head_pingpong)
        + n.dense * 4
        + n.full_sparse * (SPARSE + scan_pages(ctx)?)
        + n.shared_sparse * SPARSE;
    let prefill = 32
        + if options.tiles.split.pieces(rows).is_some() {
            // (one body, and up to three pages of copies for each piece. The steps a hoisted mixer
            // runs on the whole tile and the copies around them take up to four more)
            let hoisted = if matches!(options.tiles.split, MixerSplit::Hoisted(_)) { 4 * mixers } else { 0 };
            piece + pieces * (3 * (mixers + n.dense) + hoisted)
        } else if rows < unit {
            (piece * u64::from(rows)).div_ceil(u64::from(unit))
        } else {
            pieces * piece
        };
    let one_moe = if n.moe > 0 {
        let (d_lat, d_exp) = (spec.moe.expert_latent_dim as u32, spec.moe.expert_hidden_dim as u32);
        let plan = V2WidePlan::derive_with_budget_and_slot_h(
            d_lat,
            d_exp,
            d_exp,
            spec.moe.num_experts as u32,
            spec.moe.num_experts_per_tok as u32,
            rows,
            true,
            V2_SRAM_BANK_MAX_BYTES,
            options.tiles.slot_rows(rows),
        )?;
        let short_rows = plan.slot_rows >= 64 && v2_fp8_128_short_rows_active(d_lat, d_exp);
        estimate_v2_moe_block_pages(plan.n_waves, d_lat, d_exp, plan.slot_rows, short_rows)
    } else {
        0
    };
    Ok(StagePages { prefill, one_moe, all_moe: one_moe * n.moe })
}

// TODO(rusty-bends-overhaul): with what is admitted, the prompt programs, all experts and the decode
// reserve stay within the pages of the stage's session; `auto` above 8K adds at most AUTO_LONG_CTX_PAGES.
fn plan_direct(
    spec: &NemoChonkSpec,
    blocks: Range<usize>,
    rows: u32,
    ctx: u64,
    options: PrefillOptions,
    pages: StagePages,
) -> Result<Option<(DirectOffsets, u64)>, String> {
    let tiles = options.tiles;
    let (MixerSplit::Hoisted(mode), Some(pieces)) = (tiles.split, tiles.split.pieces(rows)) else { return Ok(None) };
    if mode == ZeroEdma::Off {
        return Ok(None);
    }
    let n = Blocks::of(spec, blocks);
    let pieces = u64::from(pieces);
    let heads = spec.gdp.n_v_heads as usize;
    let looped = gdp_pages(heads, options.head_pingpong);
    // (with 24 heads the two halves take more pages at a direct offset than in a loop)
    let gdp = if heads < 40 && options.head_pingpong { 350 } else { looped };
    let attention = if spec.n_heads >= 32 { 195 } else { 165 };
    let mut sum = pages.prefill + n.gdp * (gdp - looped);
    let free = tiles.pool_pages.saturating_sub(pages.all_moe + POOL_PIN_DECODE_RESERVE_PAGES + DIRECT_OFFSET_MARGIN_PAGES);
    // (without the pin the programs of two context lengths are resident)
    let mut room = if tiles.pool_pin { free } else { free / 2 };
    if mode == ZeroEdma::Auto && ctx_bucket_for(ctx, ctx as u32)? > 8_192 {
        room = room.min(sum + AUTO_LONG_CTX_PAGES);
    }
    let mut admit = |count: u64, body: u64, copies: u64| {
        let more = (count * (pieces - 1) * body).saturating_sub(count * pieces * copies);
        let fits = count > 0 && sum + more <= room;
        if fits {
            sum += more;
        }
        fits
    };
    let gdp = admit(n.gdp, gdp, 5);
    let sparse = mode != ZeroEdma::Gdp;
    let shared_sparse = sparse && admit(n.shared_sparse, attention, 5);
    let full_sparse = sparse && admit(n.full_sparse, attention + scan_pages(ctx)?, 6);
    let direct = DirectOffsets { gdp, shared_sparse, full_sparse };
    Ok(Some((direct, if direct == DirectOffsets::default() { pages.prefill } else { sum })))
}

#[test]
fn mixers_address_their_pieces_in_place_only_within_the_pages_of_the_session() {
    use super::tile_options::{MixerSplit, TileOptions, ZeroEdma};
    use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
    let mut some = 0;
    for spec in [nano_spec_for_tests(), flash_spec_for_tests()] {
        for ctx in [8_192u64, 32_768, 262_144] {
            let at = |pool| {
                let tiles = TileOptions { split: MixerSplit::Hoisted(ZeroEdma::All), slot_h: 64, pool_pin: true, pool_pages: pool, ..Default::default() };
                let options = PrefillOptions { tiles, ..Default::default() };
                let pages = stage_pages(&spec, 0..spec.blocks.len(), 4_096, ctx, options).unwrap();
                (direct_offsets(&spec, 0..spec.blocks.len(), 4_096, ctx, options).unwrap(), pages)
            };
            let (common, pages) = at(POOL_PAGES);
            let (wide, _) = at(pool_pages(96 << 20));
            // (a session with no page beyond its experts and reserves admits none)
            let (none, _) = at(pages.all_moe + POOL_PIN_DECODE_RESERVE_PAGES + DIRECT_OFFSET_MARGIN_PAGES);
            assert_eq!(none, DirectOffsets::default(), "{ctx}");
            // (the recurrent mixers are asked first, so more pages never take them away)
            assert!(wide.gdp || !common.gdp, "{ctx}: {common:?} {wide:?}");
            some += usize::from(wide != DirectOffsets::default());
        }
    }
    assert!(some > 0);
}
