//! The command pages the prompt programs of a stage take, estimated before a card opens.
use super::options::PrefillOptions;
use crate::engine::nemochonk::cards::decode_cache::ctx_bucket_for;
use crate::engine::nemochonk::experts::wide::{
    estimate_v2_moe_block_pages, v2_fp8_128_short_rows_active, V2WidePlan, V2_SRAM_BANK_MAX_BYTES,
};
use crate::engine::nemochonk::runtime::engine::NEMOCHONK_TILE_ROWS;
use crate::engine::nemochonk::spec::{DsaSharing, MixerSpec, NemoChonkSpec};
use std::ops::Range;

/// All the command pages of a card's session.
pub(crate) const POOL_PAGES: u64 = (g2cf_exec::runtime::dag::MAX_STOCK_SHARED_BYTES / 4096) as u64;

/// The command pages of a session that has `wide` more bytes of commands than the common ones
/// ([`crate::engine::direct_owner::own_wide_commands`]).
// TODO(proof #1217): never more pages than the session of the stage was opened with.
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

/// Planning charges for a stage running tiles of `rows` up to a context of `ctx`.
/// These estimates can fall short of actual usage (#1659). The allocator checks
/// every bind. A secondary expert group must also leave its reserve at commit.
// TODO(proof #1217): the stage sums and products fit u64 for supported plans.
pub(crate) fn stage_pages(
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
            // (one body, and up to three pages of copies for each piece)
            piece + pieces * (3 * (mixers + n.dense))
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
