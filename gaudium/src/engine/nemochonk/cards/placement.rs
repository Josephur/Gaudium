//! NemoChonk adapter onto the shared model-agnostic multi-card placement and description layer
//! (`crate::engine::multi_card::{describe, placement}`).
//!
//! Converts a [`NemoChonkSpec`] (derived from `params.json` + checkpoint index) into a family-neutral
//! [`ModelClusterDesc`] (per-block byte costs + strict bit-equal per-tensor sharding rules for
//! `1..=8` cards) and delegates placement planning 100% to `multi_card::placement::plan_placement`.

pub use crate::engine::multi_card::placement::*;

use crate::engine::multi_card::describe::{
    BlockDesc, ExchangeOp, ModelClusterDesc, TensorDesc, TensorShardSpec,
};
use crate::engine::nemochonk::block::{BlockBytes, BoundaryBytes, ResidualContract};
use crate::engine::draft_shortlist::DraftShortlistConfig;
use crate::engine::nemochonk::cards::prefill_cache::{MixerSplit, PrefillOptions, TileOptions};
use crate::engine::nemochonk::cards::fp8_linear::{fanout_scratch_bytes, linear_scratch_bytes, quant_scratch_bytes};
use crate::engine::nemochonk::cards::stage_loader::{GdpWeightsPlan, MtpWeightsPlan, SparseMqaWeightsPlan, StageBalance, StageFormats};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::{DenseFfnWeightsPlan, DensePrecision, HeadWeightsPlan, MoeWeightsPlan};
use crate::engine::nemochonk::experts::wide::{
    chained_scratch, prefill_chain_from_env, WideMoeScratchLayout, MAX_WIDE_MOE_ROWS, V2_MAX_WIDE_MOE_ROWS,
};
use crate::engine::nemochonk::sparse::{
    dsa_contig_kv_from_env, validate_dsa_contig_kv_config,
};
use crate::engine::nemochonk::spec::{
    expected_unique_routed_factor, fullfp8_block_decode_reads, fullfp8_drafter_step_reads, BlockSpec, FfnSpec, MixerSpec,
    NemoChonkSpec, StatePlanOpts, TensorDtype,
};

/// Scratch and command-pool sizing hints supplied alongside [`NemoChonkSpec`] when building a
/// [`ModelClusterDesc`] / [`PlacementRequest`] from checkpoint metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecPlacementOpts {
    pub state: StatePlanOpts,
    pub max_step_rows: u32,
    pub tile_rows: u32,
    pub prefix_slots: usize,
    pub include_vision: bool,
    pub include_mtp: bool,
    /// Per-card deduplicated TPC kernel code bytes.
    pub kernel_code_bytes_per_card: u64,
    pub border_buffers: u32,
}

/// What one decode cycle costs each part of a pipeline, in nanoseconds: the weights of the cut
/// under [`StageBalance::Decode`] and [`StageBalance::DecodeK0`].
///
/// The numbers are times of the joined decode path on four HL-225 cards with the 52-block model
/// in BF16 (card measurement, one run): a step of one row took 5.51 / 4.97 / 5.27 / 6.34 ms on the
/// stages of 14 / 13 / 13 / 12 blocks, a verifying step of four rows 8.51 / 8.09 / 8.62 / 9.12 ms,
/// and three drafts 6.10 ms on the last card. Split by blocks (an inference from those totals):
/// 0.394 ms a block at one row and 0.631 ms at four, 1.5 to 1.6 ms for the target's head, and
/// 2.03 ms a draft, of which 1.37 ms scale with the head's bytes. A head is read at about
/// 2 GB a millisecond, whichever format it has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeCycle {
    /// A block's share of the cycle's writing step.
    pub block_ns: u64,
    /// The embedding of the step's rows.
    pub embed_ns: u64,
    /// The target's final norm and head.
    pub head_ns: u64,
    /// All drafts of the cycle.
    pub drafts_ns: u64,
}

impl DecodeCycle {
    const BLOCK_NS: u64 = 315_000;
    const BLOCK_ROW_NS: u64 = 79_000;
    const EMBED_NS: u64 = 50_000;
    const DRAFT_LAYER_NS: u64 = 660_000;
    const HEAD_BYTES_PER_NS: u64 = 2_000;

    /// The cycle of a load of `spec` in `formats`, or `None` when its stages are cut by blocks.
    /// With a drafter staged, `Decode` counts the drafts of the built-in drafter's usual depth and
    /// a verifying step of one row more.
    // TODO(proof #1217): the result depends on the checkpoint, the formats and
    // `drafter_staged` only, which the parent and every card worker of a load share; nothing in it
    // moves with the rows, lanes or context of a request.
    pub fn of(spec: &NemoChonkSpec, formats: &StageFormats, drafter_staged: bool) -> Result<Option<Self>, String> {
        let depth = match formats.balance {
            StageBalance::Blocks | StageBalance::FullFp8 | StageBalance::Reads => return Ok(None),
            StageBalance::Decode if drafter_staged => crate::engine::nemochonk::runtime::drafter::DEFAULT_MTP_DEPTH as u64,
            StageBalance::Decode | StageBalance::DecodeK0 => 0,
        };
        let head = target_head_read_bytes(spec, formats)?;
        let draft_head = draft_head_read_bytes(&formats.draft_head, spec.dim, spec.vocab_size, head);
        let layers = spec.mtp.as_ref().map_or(0, |m| m.n_layers);
        Ok(Some(Self {
            block_ns: Self::BLOCK_NS + Self::BLOCK_ROW_NS * (depth + 1),
            embed_ns: Self::EMBED_NS,
            head_ns: head / Self::HEAD_BYTES_PER_NS,
            drafts_ns: depth * (Self::DRAFT_LAYER_NS * layers + draft_head / Self::HEAD_BYTES_PER_NS),
        }))
    }
}

/// What one decode cycle reads from HBM for each part of a pipeline, in KiB: the weights of the cut
/// under [`StageBalance::FullFp8`].
struct FullFp8Reads {
    blocks: Vec<u64>,
    head: u64,
    drafts: u64,
}

impl FullFp8Reads {
    /// The rows of an embedding step read next to nothing.
    const EMBED: u64 = 64;

    /// `None` when the stages are cut by another rule. With a drafter staged, a cycle is its usual
    /// number of drafts and a verifying step of one row more.
    // TODO(proof #1217): the result depends on the checkpoint, the formats and
    // `drafter_staged` only, as [`DecodeCycle::of`].
    fn of(spec: &NemoChonkSpec, formats: &StageFormats, drafter_staged: bool) -> Result<Option<Self>, String> {
        if formats.balance != StageBalance::FullFp8 {
            return Ok(None);
        }
        let kib = |bytes: u64| bytes.div_ceil(1024).max(1);
        let head = target_head_read_bytes(spec, formats)?;
        let mut cycle = Self { blocks: Vec::with_capacity(spec.blocks.len()), head: kib(head), drafts: 0 };
        let mut rows = 1;
        if drafter_staged {
            let draft_head = draft_head_read_bytes(&formats.draft_head, spec.dim, spec.vocab_size, head);
            let fp8_layers = formats.drafter_layers == DensePrecision::Fp8;
            if let Some(reads) = fullfp8_drafter_step_reads(spec, fp8_layers, draft_head).map_err(|e| e.to_string())? {
                rows += u32::try_from(reads.depth).map_err(|_| "drafter depth")?;
                cycle.drafts = kib(reads.cycle_bytes().map_err(|e| e.to_string())?);
            }
        }
        let routed = expected_unique_routed_factor(&spec.moe, rows);
        for blk in &spec.blocks {
            let reads = fullfp8_block_decode_reads(spec, blk).and_then(|r| r.step_bytes(routed));
            cycle.blocks.push(kib(reads.map_err(|e| e.to_string())?));
        }
        Ok(Some(cycle))
    }
}

/// The bytes one row reads of the target's head in the load's format.
fn target_head_read_bytes(spec: &NemoChonkSpec, formats: &StageFormats) -> Result<u64, String> {
    Ok(match formats.target_head {
        DensePrecision::Bf16 => super::lossless::head_plan(spec, formats)?.output_w.bytes,
        DensePrecision::Fp8 => mul(spec.vocab_size, add(spec.dim, 2)?)?,
    })
}

/// The bytes of its head one draft reads: the target's matrix, the FP8 rows it scores with their
/// scales, or the centres and the scored rows of the grouped head.
fn draft_head_read_bytes(head: &DraftShortlistConfig, dim: u64, vocab: u64, target_head_bytes: u64) -> u64 {
    match head.groups {
        Some(shape) => (shape.groups + shape.scored()) as u64 * dim,
        None if head.resident_fp8_vocab == 0 => target_head_bytes,
        None => (head.shortlist_vocab as u64).min(vocab) * (dim + 2),
    }
}

/// Converts any [`NemoChonkSpec`] into the shared model-agnostic [`ModelClusterDesc`], including
/// both measured HBM byte costs (for `Pipeline`) and strict bit-equal per-tensor sharding rules
/// (for `TensorSplit` across `1..=8` cards).
pub fn nemo_spec_to_cluster_desc(
    spec: &NemoChonkSpec,
    opts: SpecPlacementOpts,
    world_size: usize,
) -> Result<ModelClusterDesc, String> {
    nemo_spec_to_cluster_desc_with_formats(spec, opts, world_size, &StageFormats::from_env(spec)?)
}

/// What `formats` take off the bytes block `blk` has in its checkpoint: each of its parts that the
/// load holds in FP8, as its weight plan in BF16 less its plan in FP8, less a page of rounding.
/// Nothing in a BF16 load.
// TODO(proof #1217): the weights of a stage's arena are fewer in `formats` than in BF16 by
// at least the sum of this over its blocks.
fn format_saved_bytes(spec: &NemoChonkSpec, blk: &BlockSpec, formats: &StageFormats) -> Result<u64, String> {
    use DensePrecision::{Bf16, Fp8};
    let less = |of: &dyn Fn(DensePrecision) -> Result<u64, String>| Ok::<_, String>(of(Bf16)?.saturating_sub(of(Fp8)?));
    let mut saved = match &blk.mixer {
        MixerSpec::Gdp(_) if formats.recurrent_for(blk.block_idx) == Fp8 => {
            less(&|p| GdpWeightsPlan::from_block_with_precision(spec, blk, p).map(|g| g.total_bytes))?
        }
        MixerSpec::SparseMqa(_) if formats.attention_for(blk.block_idx) == Fp8 => {
            less(&|p| SparseMqaWeightsPlan::from_trunk_block_with_precision(spec, blk, p).map(|a| a.total_bytes))?
        }
        _ => 0,
    };
    saved += match &blk.ffn {
        Some(FfnSpec::Dense(_)) if formats.dense == Fp8 => {
            less(&|p| DenseFfnWeightsPlan::from_block_with_precision(spec, blk, p).map(|d| d.total_bytes))?
        }
        Some(FfnSpec::ShortcutMoe(_)) if formats.dense == Fp8 || formats.moe_latent == Fp8 => {
            let of = |shared, latent| MoeWeightsPlan::from_block_with_precisions(spec, blk, shared, latent).map(|m| m.total_bytes);
            of(Bf16, Bf16)?.saturating_sub(of(formats.dense, formats.moe_latent)?)
        }
        _ => 0,
    };
    Ok(saved.saturating_sub(4096))
}

/// The same for the two parts of the last card: `[the readout, the drafter's own layers]`.
// TODO(proof #1217): an arena's readout and drafter are smaller than in BF16 by at least this.
fn last_card_saved_bytes(spec: &NemoChonkSpec, formats: &StageFormats) -> Result<[u64; 2], String> {
    use DensePrecision::{Bf16, Fp8};
    let less = |of: &dyn Fn(DensePrecision) -> Result<u64, String>| {
        Ok::<_, String>(of(Bf16)?.saturating_sub(of(Fp8)?).saturating_sub(4096))
    };
    let head = |p| HeadWeightsPlan::from_spec_with_precision(spec, p).map(|h| h.total_bytes);
    let layers = |p| MtpWeightsPlan::with_formats(spec, DraftShortlistConfig::disabled(), p).map(|m| m.total_bytes);
    Ok([
        if formats.target_head == Fp8 { less(&head)? } else { 0 },
        if formats.drafter_layers == Fp8 && spec.mtp_weights.is_some() { less(&layers)? } else { 0 },
    ])
}

/// [`nemo_spec_to_cluster_desc`] of a load in `formats`. A block is placed by the bytes it has in
/// the load's formats ([`format_saved_bytes`] less than its checkpoint's), so what FP8 frees on a
/// card is room for context and users; where memory does not decide the cut, the stages are the
/// same in every format. The drafter's head is counted in the format it has. `formats.balance`
/// chooses what the cut evens out: the table of block kinds below, or the times of a
/// [`DecodeCycle`].
// TODO(proof #1217): the arena plan of each stage in `formats` fits the bytes placed here.
pub fn nemo_spec_to_cluster_desc_with_formats(
    spec: &NemoChonkSpec,
    opts: SpecPlacementOpts,
    world_size: usize,
    formats: &StageFormats,
) -> Result<ModelClusterDesc, String> {
    nemo_spec_to_cluster_desc_with_tiles(spec, opts, world_size, formats, tiles_from_env(&opts, formats)?)
}

/// The settings of this process for prompt tiles, once a load of `opts` in `formats` can have them.
fn tiles_from_env(opts: &SpecPlacementOpts, formats: &StageFormats) -> Result<TileOptions, String> {
    let tiles = PrefillOptions::from_env()?.tiles;
    tiles.check_rows(opts.tile_rows)?;
    tiles.check_formats(opts.tile_rows, formats)?;
    Ok(tiles)
}

/// Like [`nemo_spec_to_cluster_desc_with_formats`], with the settings of the prompt tiles given for
/// deterministic HBM scratch budgeting in pre-open checks and host tests.
// TODO(proof #1217): tiles.slot_h in {32, 64} sizes V2 moe_scratch identically to
// V2ScratchLayout::plan_with_budget_and_slot_h so stage arenas never under-allocate H=64 scratch.
pub(crate) fn nemo_spec_to_cluster_desc_with_tiles(
    spec: &NemoChonkSpec,
    opts: SpecPlacementOpts,
    world_size: usize,
    formats: &StageFormats,
    tiles: TileOptions,
) -> Result<ModelClusterDesc, String> {
    let chain = prefill_chain_from_env(formats.v2_experts)?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    super::dag_sched::Schedule::from_env()?.validate(formats.v2_experts, chain)?;
    describe_prefill(spec, opts, world_size, formats, tiles, chain)
}

/// Scratch bytes of the streams of `rows` rows and of what passes between the parts of a block.
fn stream_bytes(rows: u64, dim: u64, topk: u64, stream_row_bytes: u64) -> Result<u64, String> {
    // s_toks + s_emb_tmp + st_a/st_b/st_c + s_out_pos + 5 fused wres norm handoff buffers
    // (s_h_mix_a, s_h_mix_b, s_h_ffn, s_h_sc_a, s_h_sc_b) inside `exec_lane_rows` / `prefill_cache`.
    let streams = mul(rows, mul(stream_row_bytes, 3)?)?;
    let emb_and_handoff = mul(rows, mul(dim, 12)?)?; // emb + 5 x BF16 [dim, rows]
    let opos = mul(rows, mul(topk, 4)?)?;
    add(add(add(streams, emb_and_handoff)?, opos)?, 4 << 20)
}

/// Whether the stage of `arena` takes the measured order without being asked: a layout whose
/// order was measured, with tiles no wider than the widest that order was measured with there.
// TODO(proof #1217): a stage chains by itself only where the plan of its load did.
pub(crate) fn auto_order_layout(
    spec: &NemoChonkSpec,
    arena: &super::stage_loader::StageArenaPlan,
    tiles: TileOptions,
) -> bool {
    arena.border_rows
        <= tiles.auto_chain_rows_for(arena.flash_single_wide, arena.world_size, arena.lanes)
        && StageFormats::native_order_layout(spec, arena.world_size, arena.lanes as u64)
}

// TODO(proof #1217): a chained preset must fit the arena planned for this stage before opening it.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) fn check_chain_scratch(
    spec: &NemoChonkSpec,
    arena: &super::stage_loader::StageArenaPlan,
) -> Result<(), String> {
    chain_scratch_fits(spec, arena, PrefillOptions::from_env()?.tiles)
}

/// [`check_chain_scratch`] under `tiles`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn chain_scratch_fits(
    spec: &NemoChonkSpec,
    arena: &super::stage_loader::StageArenaPlan,
    tiles: TileOptions,
) -> Result<(), String> {
    let rows = arena.border_rows;
    let residual = ResidualContract::from_spec(spec, TensorDtype::Bf16)?;
    let streams = stream_bytes(u64::from(rows), spec.dim, spec.dsa.topk, residual.bytes_per_row()?)?;
    let block = arena.blocks.iter().map(|b| &spec.blocks[b.block_idx])
        .find(|b| b.kind.has_moe()).ok_or("chained scheduling requires a V2 expert block")?;
    let cfg = MoeBlockConfig::from_block_with_precisions(spec, block, arena.formats.dense, arena.formats.moe_latent)?;
    // (as `describe_prefill` sizes it: the full width and, beside a wider one, 1,024 rows with their own slots)
    let narrow = rows.min(crate::engine::nemochonk::runtime::engine::NEMOCHONK_TILE_ROWS);
    let narrow_work = if tiles.wide_commands() > 0 {
        chained_scratch(&cfg, narrow, tiles.slot_rows(narrow))?
    } else {
        0
    };
    let work = chained_scratch(&cfg, rows, tiles.slot_rows(rows))?.max(narrow_work);
    if rows < 64 || add(work, streams)? > arena.scratch.bytes {
        return Err(format!("stage {} needs a wide tile with the native prefill chain scratch reservation", arena.rank));
    }
    Ok(())
}

/// The description with every setting of the prompt programs given.
pub(super) fn describe_prefill(
    spec: &NemoChonkSpec,
    opts: SpecPlacementOpts,
    world_size: usize,
    formats: &StageFormats,
    tiles: TileOptions,
    chain: bool,
) -> Result<ModelClusterDesc, String> {
    let prefill_slot_h = tiles.slot_h;
    let residual = ResidualContract::from_spec(spec, TensorDtype::Bf16)?;
    let mut state_opts = opts.state;
    state_opts.include_mtp = opts.include_mtp && spec.mtp.is_some();
    let want_dsa_contig_kv = dsa_contig_kv_from_env()?;
    validate_dsa_contig_kv_config(want_dsa_contig_kv, state_opts.kv_format)?;
    if state_opts.include_mtp {
        validate_dsa_contig_kv_config(want_dsa_contig_kv, state_opts.mtp_kv_format)?;
    }
    let state_plan = spec.state_plan(state_opts).map_err(|e| e.to_string())?;
    formats.check_exact(opts.tile_rows)?;
    let decode = DecodeCycle::of(spec, formats, state_opts.include_mtp)?;
    let reads = FullFp8Reads::of(spec, formats, state_opts.include_mtp)?;
    // The cost of a part under the rule of the cut: its share of a cycle's time or reads.
    let cost = |time: fn(&DecodeCycle) -> u64, read: fn(&FullFp8Reads) -> u64, by_blocks: u64| {
        decode.as_ref().map(time).or(reads.as_ref().map(read)).unwrap_or(by_blocks)
    };
    let lanes = usize::try_from(state_opts.lanes).map_err(|_| "lanes exceeds usize")?;
    if state_plan.per_block.len() != spec.blocks.len() {
        return Err("spec state_plan block count mismatch".into());
    }

    let split = tiles.split.pieces(opts.tile_rows).map_or(MixerSplit::Off, |_| tiles.split);
    let max_tile = if prefill_slot_h >= 64 { V2_MAX_WIDE_MOE_ROWS } else { MAX_WIDE_MOE_ROWS };
    if opts.tile_rows == 0 || opts.tile_rows > max_tile {
        return Err(format!(
            "NemoChonk tile_rows {} outside supported range 1..={max_tile}",
            opts.tile_rows
        ));
    }
    let dim = spec.dim;
    let max_rows_step = u64::from(opts.max_step_rows);
    let max_rows_tile = u64::from(opts.tile_rows);
    let stream_row_bytes = residual.bytes_per_row()?;
    let stream_ping_pong = |rows| stream_bytes(rows, dim, spec.dsa.topk, stream_row_bytes);
    let wide_moe_bf16 = spec
        .blocks
        .iter()
        .find(|b| b.kind.has_moe())
        .and_then(|b| MoeBlockConfig::from_block(spec, b).ok());
    let wide_moe_fmt = spec
        .blocks
        .iter()
        .find(|b| b.kind.has_moe())
        .and_then(|b| {
            MoeBlockConfig::from_block_with_precisions(spec, b, formats.dense, formats.moe_latent)
                .ok()
        });
    let moe_scratch = |rows: u64, prefill: bool| -> Result<u64, String> {
        let r = rows.min(512);
        let expert_w = mul(spec.moe.expert_hidden_dim, spec.moe.expert_latent_dim)?;
        let active_experts = spec.moe.num_experts_per_tok.min(spec.moe.num_experts);
        let unpacked_buf = mul(mul(expert_w, 4)?, active_experts)?;
        let shared_act = mul(
            mul(r, spec.moe.shared_hidden_dim().map_err(|e| e.to_string())?)?,
            6,
        )?;
        let kt = mul(r, spec.moe.num_experts_per_tok)?;
        let routed_act = add(
            mul(kt, mul(spec.moe.expert_hidden_dim, 2)?)?,
            mul(kt, mul(spec.moe.expert_latent_dim, 4)?)?,
        )?;
        let legacy = add(unpacked_buf, add(shared_act, routed_act)?)?;
        // TODO(proof #1217): wide MoE scratch covers the full tile width, which only the V2
        // experts take beyond 4,096 rows (H = 64).
        let r_wide = rows.clamp(1, u64::from(max_tile)) as u32;
        let need_for = |c: &MoeBlockConfig| -> Option<u64> {
            let bf16 = WideMoeScratchLayout::max_bytes_for(c, r_wide.min(MAX_WIDE_MOE_ROWS), false).ok()?;
            if formats.checked_tiles(opts.tile_rows) && r_wide > 1024 {
                return Some(bf16);
            }
            let v2_of = |rows: u32| WideMoeScratchLayout::max_bytes_for_v2_slot_h(c, rows, true, c.expert_hidden_dim, tiles.slot_rows(rows)).ok();
            // (in the wide command area a second width of 1,024 rows runs with its own slot height)
            let narrow = if tiles.wide_commands() > 0 { v2_of(r_wide.min(crate::engine::nemochonk::runtime::engine::NEMOCHONK_TILE_ROWS))? } else { 0 };
            Some(bf16.max(v2_of(r_wide)?).max(narrow))
        };
        let wide_need = [&wide_moe_bf16, &wide_moe_fmt].into_iter().flatten().filter_map(need_for).max().unwrap_or(0);
        // One transient slab serves the whole stage. Writing steps and separate programs keep their size.
        let chained = if chain && prefill {
            let cfg = wide_moe_fmt.as_ref().ok_or("missing V2 prefill geometry")?;
            let narrow = if tiles.wide_commands() > 0 {
                let rows = r_wide.min(crate::engine::nemochonk::runtime::engine::NEMOCHONK_TILE_ROWS);
                chained_scratch(cfg, rows, tiles.slot_rows(rows))?
            } else {
                0
            };
            chained_scratch(cfg, r_wide, tiles.slot_rows(r_wide))?.max(narrow)
        } else {
            0
        };
        page_align(add(legacy.max(wide_need).max(chained), stream_ping_pong(rows)?)?)
    };
    // What mixers and dense layers that run in pieces keep besides the scratch of one piece: the
    // staging buffers of a loop.
    // TODO(proof #1217): covers `split::Staging`.
    let split_extra = |rows: u64| -> Result<u64, String> {
        match split {
            _ if rows <= 1_024 => Ok(0),
            MixerSplit::Off => Ok(0),
            MixerSplit::Loop => add(mul(1_024, add(mul(2, stream_row_bytes)?, mul(spec.dsa.topk, 4)?)?)?, 4 << 20),
        }
    };
    let dense_scratch = |rows: u64| -> Result<u64, String> {
        // Dense layers run at most 1,024 rows at a time while the streams between blocks stay at full `rows`.
        let sub = rows.min(1_024);
        let extra = split_extra(rows)?;
        let body = add(
            mul(sub, mul(spec.hidden_dim, 6)?)?,
            mul(sub, mul(dim, 4)?)?,
        )?;
        page_align(add(add(add(body, extra)?, 4 << 20)?, stream_ping_pong(rows)?)?)
    };
    let attn_scratch = |rows: u64| -> Result<u64, String> {
        // Sparse MQA sub-chunks at <= 1,024 rows while inter-block streams & s_out_pos stay at full `rows`.
        let sub = rows.min(1_024);
        let topk = spec.dsa.topk;
        let tq = sub.min(32);
        let wq = sub.min(256);
        let ping_pong_kv = mul(2, mul(mul(tq, topk)?, mul(spec.head_dim, 4)?)?)?;
        let ping_pong_p = mul(2, mul(mul(tq, spec.n_heads)?, mul(topk, 2)?)?)?;
        let ping_pong_st = mul(2, mul(mul(tq, spec.n_heads)?, 64 * 2 * 4)?)?;
        let wave_scores = mul(mul(wq, spec.n_heads)?, mul(topk, 4)?)?;
        let wave_aop = mul(mul(wq, spec.n_heads)?, mul(spec.head_dim, 4)?)?;
        let tiled_attn = add(
            add(ping_pong_kv, add(ping_pong_p, ping_pong_st)?)?,
            add(wave_scores, wave_aop)?,
        )?;
        let qkv = add(
            mul(sub, mul(dim, 4)?)?,
            mul(
                sub,
                add(
                    mul(spec.n_heads, mul(spec.head_dim, 4)?)?,
                    mul(spec.head_dim, 4)?,
                )?,
            )?,
        )?;
        let idx_keys = state_opts.context_len.next_multiple_of(128).min(65_536);
        let idx_rt = if idx_keys <= 8_192 {
            sub.min(256)
        } else if idx_keys <= 32_768 {
            sub.min(64)
        } else {
            sub.min(16)
        };
        let idx_raw = mul(mul(idx_keys, spec.dsa.n_heads)?, mul(idx_rt, 4)?)?;
        let idx_aux = mul(mul(idx_keys, idx_rt)?, 8)?;
        let idx_prep = add(
            mul(sub, mul(dim, 2)?)?,
            mul(sub, mul(add(spec.dsa.n_heads, 2)?, 128 * 4)?)?,
        )?;
        let idx_work = add(add(idx_raw, idx_aux)?, add(idx_prep, 16 << 20)?)?;
        let fp8_extra = if formats.attention_mixers == DensePrecision::Fp8 {
            let r32 = sub as u32;
            let q_dim = (spec.n_heads * spec.head_dim) as u32;
            let kv_dim = (spec.n_kv_heads * spec.head_dim) as u32;
            add(
                fanout_scratch_bytes(r32, dim as u32, &[q_dim, kv_dim, kv_dim]),
                linear_scratch_bytes(r32, q_dim, dim as u32),
            )?
        } else {
            0
        };
        let core = add(add(tiled_attn, qkv)?.max(add(idx_work, mul(sub, mul(dim, 4)?)?)?), fp8_extra)?;
        let extra = split_extra(rows)?;
        page_align(add(add(add(core, extra)?, 4 << 20)?, stream_ping_pong(rows)?)?)
    };
    let gdp_scratch = |rows: u64| -> Result<u64, String> {
        // GDP sub-chunks at <= 1,024 rows while inter-block streams stay at full `rows`.
        let sub = rows.min(1_024);
        let conv_dim = spec.gdp.conv_dim().map_err(|e| e.to_string())?;
        let h = spec.gdp.n_v_heads;
        let alloc_rows = sub.saturating_add(16);
        let chunks = sub.div_ceil(16).clamp(1, 16);
        let extra_waves = sub.div_ceil(256).saturating_sub(1);
        let per_chunk = mul(h, 4 * (64 * 64 + 64 * 48 + 64 * 64 + 128 * 64 + 64 + 3 * 64 * 64))?;
        let state_b = mul(h, 4 * 128 * 64)?;
        let extra_ab_d = mul(extra_waves, mul(chunks, mul(h, 4 * 64 * 64 * 2)?)?)?;
        let tile_work = add(add(mul(chunks, per_chunk)?, mul(2 * chunks + 2, state_b)?)?, extra_ab_d)?;
        let kq_v = mul(chunks, mul(h, 4 * 64 * (128 + 64) + 4 * 16 * 4 * 128)?)?;
        let fp8_extra = if formats.recurrent_mixers == DensePrecision::Fp8 {
            let r32 = sub as u32;
            let out_dim = (h * spec.gdp.v_head_dim) as u32;
            add(
                fanout_scratch_bytes(r32, dim as u32, &[conv_dim as u32, out_dim]),
                linear_scratch_bytes(r32, out_dim, dim as u32),
            )?
        } else {
            0
        };
        let io = add(
            mul(
                alloc_rows,
                add(
                    add(mul(conv_dim, 2)?, mul(dim, 4)?)?,
                    mul(h, 64 * 10 + 1024)?,
                )?,
            )?,
            add(add(mul(conv_dim, 16)?, fp8_extra)?, 4 << 20)?,
        )?;
        let extra = split_extra(rows)?;
        page_align(add(add(add(add(tile_work, kq_v)?, io)?, extra)?, stream_ping_pong(rows)?)?)
    };

    let mut blocks = Vec::with_capacity(spec.blocks.len());
    for (idx, (blk, bstate)) in spec.blocks.iter().zip(&state_plan.per_block).enumerate() {
        let v2_moe_meta = if blk.kind.has_moe() {
            let e = spec.moe.num_experts;
            let d_exp = spec.moe.expert_hidden_dim;
            let d_lat = spec.moe.expert_latent_dim;
            // Worst-case (0% dead rows) V2 FP8 metadata headroom (`w1_r1_scale`, `w2_r2_scale`,
            // `w2_blk_meta`, `exp_meta`, alignment padding) so compacted plans always fit.
            add(
                add(mul(mul(d_exp, e)?, 2)?, mul(mul(d_lat, e)?, 2)?)?,
                add(
                    mul(mul(3 * (d_exp / 32), e)?, 4)?,
                    add(mul(mul(4, e)?, 4)?, 64 << 10)?,
                )?,
            )?
        } else {
            0
        };
        let own = blk.weight_bytes().map_err(|e| e.to_string())?;
        let saved = format_saved_bytes(spec, blk, formats)?;
        let weights = if formats.lbf16_trunk {
            let mut cur = crate::engine::nemochonk::experts::weights::LayoutCursor::new();
            super::lossless::trunk::block(spec, blk, formats.raw_ffn, &mut cur, &mut Vec::new(), false)?;
            page_align(cur.total_bytes())?
        } else {
            page_align(add(own.checked_sub(saved).ok_or("a block saves more than it has")?, v2_moe_meta)?)?
        };
        let kv_per_lane = page_align(add(bstate.kv_bytes_per_lane, bstate.indexer_bytes_per_lane)?)?;
        let fixed_per_lane = page_align(add(bstate.recurrent_bytes_per_lane, bstate.conv_bytes_per_lane)?)?;

        let mix_step = if blk.kind.is_sparse_mqa() {
            attn_scratch(max_rows_step)?
        } else {
            gdp_scratch(max_rows_step)?
        };
        let mix_tile = if blk.kind.is_sparse_mqa() {
            attn_scratch(max_rows_tile)?
        } else {
            gdp_scratch(max_rows_tile)?
        };
        let (ffn_step, ffn_tile, route_bytes, cmd_bytes) = if blk.kind.has_moe() {
            (moe_scratch(max_rows_step, false)?, moe_scratch(max_rows_tile, true)?, 4 << 20, 768 << 10)
        } else if blk.kind.has_dense_ffn() {
            (dense_scratch(max_rows_step)?, dense_scratch(max_rows_tile)?, 0, 512 << 10)
        } else {
            (0, 0, 0, 384 << 10)
        };

        // Strict bit-equal per-tensor sharding rules (output-row / head / 128-row expert pieces + AllGather).
        let mut tensors = Vec::new();
        if blk.kind.is_sparse_mqa() {
            let n_heads = u32::try_from(spec.n_heads).map_err(|_| "n_heads exceeds u32")?;
            tensors.push(TensorDesc {
                name: format!("blk{idx}.sparse.wq"),
                total_bytes: mul(mul(spec.n_heads, spec.head_dim)?, mul(dim, 2)?)?,
                shard: TensorShardSpec::HeadShard {
                    total_heads: n_heads,
                    min_heads_per_card: 1,
                },
                post_op_exchange: ExchangeOp::AllGather,
                exchange_bytes_per_token: mul(mul(spec.n_heads, spec.head_dim)?, 2)?,
            });
            tensors.push(TensorDesc {
                name: format!("blk{idx}.sparse.wo"),
                total_bytes: mul(mul(spec.n_heads, spec.head_dim)?, mul(dim, 2)?)?,
                shard: TensorShardSpec::RowShard {
                    total_rows: dim,
                    tile_align: 128,
                },
                post_op_exchange: ExchangeOp::AllGather,
                exchange_bytes_per_token: mul(dim, 2)?,
            });
        } else {
            let n_v = u32::try_from(spec.gdp.n_v_heads).map_err(|_| "gdp.n_v_heads exceeds u32")?;
            let gdp_out_dim = mul(spec.gdp.n_v_heads, spec.gdp.v_head_dim)?;
            tensors.push(TensorDesc {
                name: format!("blk{idx}.gdp.heads"),
                total_bytes: mul(mul(spec.gdp.conv_dim().map_err(|e| e.to_string())?, dim)?, 2)?,
                shard: TensorShardSpec::HeadShard {
                    total_heads: n_v,
                    min_heads_per_card: 1,
                },
                post_op_exchange: ExchangeOp::AllGather,
                exchange_bytes_per_token: mul(gdp_out_dim, 2)?,
            });
            tensors.push(TensorDesc {
                name: format!("blk{idx}.gdp.wo"),
                total_bytes: mul(mul(gdp_out_dim, dim)?, 2)?,
                shard: TensorShardSpec::RowShard {
                    total_rows: dim,
                    tile_align: 128,
                },
                post_op_exchange: ExchangeOp::AllGather,
                exchange_bytes_per_token: mul(dim, 2)?,
            });
        }
        if blk.kind.has_moe() {
            let n_exp = u32::try_from(spec.moe.num_experts).map_err(|_| "num_experts exceeds u32")?;
            let exp_bytes = mul(
                mul(spec.moe.num_experts, spec.moe.expert_hidden_dim)?,
                spec.moe.expert_latent_dim,
            )? / 2;
            tensors.push(TensorDesc {
                name: format!("blk{idx}.moe.w1"),
                total_bytes: exp_bytes,
                shard: TensorShardSpec::ExpertSlice {
                    num_experts: n_exp,
                    hidden_dim: spec.moe.expert_hidden_dim,
                    tile_align: 128,
                },
                post_op_exchange: ExchangeOp::AllGather,
                exchange_bytes_per_token: mul(
                    mul(spec.moe.num_experts_per_tok, spec.moe.expert_hidden_dim)?,
                    2,
                )?,
            });
            tensors.push(TensorDesc {
                name: format!("blk{idx}.moe.w2"),
                total_bytes: exp_bytes,
                shard: TensorShardSpec::RowShard {
                    total_rows: spec.moe.expert_latent_dim,
                    tile_align: 128,
                },
                post_op_exchange: ExchangeOp::AllGather,
                exchange_bytes_per_token: mul(spec.moe.expert_latent_dim, 2)?,
            });
        } else if blk.kind.has_dense_ffn() {
            let d_ff = spec.hidden_dim;
            tensors.push(TensorDesc {
                name: format!("blk{idx}.dense.w1"),
                total_bytes: mul(mul(d_ff, dim)?, 2)?,
                shard: TensorShardSpec::RowShard {
                    total_rows: d_ff,
                    tile_align: 128,
                },
                post_op_exchange: ExchangeOp::AllGather,
                exchange_bytes_per_token: mul(d_ff, 2)?,
            });
            tensors.push(TensorDesc {
                name: format!("blk{idx}.dense.w2"),
                total_bytes: mul(mul(d_ff, dim)?, 2)?,
                shard: TensorShardSpec::RowShard {
                    total_rows: dim,
                    tile_align: 128,
                },
                post_op_exchange: ExchangeOp::AllGather,
                exchange_bytes_per_token: mul(dim, 2)?,
            });
        }

        let kind_label = if blk.kind.is_sparse_mqa() {
            if blk.kind.has_moe() {
                "sparse_moe"
            } else if blk.kind.has_dense_ffn() {
                "sparse_dense"
            } else {
                "sparse"
            }
        } else if blk.kind.has_moe() {
            "gdp_moe"
        } else if blk.kind.has_dense_ffn() {
            "gdp_dense"
        } else {
            "gdp"
        };

        // Relative decode compute cost in ~µs (derived from measured HL-225 per-block timings so
        // multi-card pipeline placement balances card wall time as well as HBM footprint).
        let mixer_cost = match &blk.mixer {
            crate::engine::nemochonk::spec::MixerSpec::SparseMqa(m) => match m.sharing {
                crate::engine::nemochonk::spec::DsaSharing::Shared => 350u64,
                _ => 550u64,
            },
            crate::engine::nemochonk::spec::MixerSpec::Gdp(_) => 350u64,
        };
        let ffn_cost = if blk.kind.has_moe() {
            1_100u64
        } else if blk.kind.has_dense_ffn() {
            350u64
        } else {
            0u64
        };

        let v2_moe_host_scratch = match &blk.ffn {
            Some(crate::engine::nemochonk::spec::FfnSpec::ShortcutMoe(m)) => {
                crate::engine::nemochonk::experts::weights::v2_stream_host_scratch_bytes(
                    m.experts.expert_hidden_dim,
                    m.experts.latent_dim,
                    m.experts.num_experts,
                    0,
                    crate::engine::direct_load::packing::load_threads(),
                )?
            }
            _ => 0,
        };

        blocks.push(BlockDesc {
            block_index: idx,
            kind_label,
            bytes: BlockBytes {
                weights,
                kv_cache_per_lane: kv_per_lane,
                state_per_lane: fixed_per_lane,
                prefix_state_per_slot: fixed_per_lane,
                step_scratch: mix_step.max(ffn_step),
                tile_scratch: mix_tile.max(ffn_tile),
                command_bytes: cmd_bytes,
                route_bytes,
                host_upload_scratch: (weights / 8).clamp(64 << 20, 512 << 20).max(v2_moe_host_scratch),
                shared_resident: 0,
            },
            compute_cost: match &reads {
                Some(r) => r.blocks[idx],
                None => decode.map_or(mixer_cost + ffn_cost, |c| c.block_ns),
            },
            tensors,
        });
    }

    let embed_w = page_align(spec.tok_embeddings.bytes().map_err(|e| e.to_string())?)?;
    if formats.lbf16_drafter && !state_opts.include_mtp {
        return Err("LBF16 drafter requested without MTP".into());
    }
    let [head_saved, drafter_saved] = last_card_saved_bytes(spec, formats)?;
    let less = |bytes: u64, saved: u64| bytes.checked_sub(saved).ok_or("a part of the last card saves more than it has");
    let head_w = if formats.lbf16_head || formats.lbf16_drafter {
        page_align(add(
            super::lossless::head_plan(spec, formats)?.total_bytes,
            if formats.lbf16_trunk { 0 } else { super::lossless::join_bytes(spec, formats)? },
        )?)?
    } else {
        page_align(add(
            less(spec.output.bytes().map_err(|e| e.to_string())?, head_saved)?,
            spec.final_readout.bytes().map_err(|e| e.to_string())?,
        )?)?
    };
    let head_rows = max_rows_step.max(max_rows_tile.min(64));
    let head_fp8_extra = if formats.target_head == DensePrecision::Fp8 {
        quant_scratch_bytes(head_rows.min(u64::from(u32::MAX)) as u32, dim as u32)
    } else {
        0
    };
    let head_step_scratch = page_align(add(
        add(mul(mul(head_rows, spec.vocab_size)?, 4)?, head_fp8_extra)?,
        stream_ping_pong(max_rows_tile.min(64))?,
    )?)?;

    let vision = if opts.include_vision {
        vision_boundary(spec, 0)?
    } else {
        BoundaryBytes::default()
    };

    let drafter = if state_opts.include_mtp {
        let mtp_layers = spec.mtp.as_ref().map_or(0u64, |m| m.n_layers);
        let mtp_v2_meta = if spec.mtp.as_ref().is_some_and(|m| m.is_moe) {
            let e = spec.moe.num_experts;
            let d_exp = spec.moe.expert_hidden_dim;
            let d_lat = spec.moe.expert_latent_dim;
            let per_layer = add(
                add(mul(mul(d_exp, e)?, 2)?, mul(mul(d_lat, e)?, 2)?)?,
                add(
                    mul(mul(3 * (d_exp / 32), e)?, 4)?,
                    add(mul(mul(4, e)?, 4)?, 64 << 10)?,
                )?,
            )?;
            mul(per_layer, mtp_layers)?
        } else {
            0
        };
        let mut mw = page_align(add(
            less(spec.mtp_weight_bytes().map_err(|e| e.to_string())?, drafter_saved)?,
            mtp_v2_meta,
        )?)?;
        // (the head of the load's formats, the same the last card's arena plan reserves)
        let ds_cfg = formats.draft_head;
        mw = add(mw, ds_cfg.weight_bytes(spec.dim, spec.vocab_size as usize)?)?;
        if formats.lbf16_drafter {
            mw = page_align(super::lossless::mtp_plan(spec, formats)?.total_bytes)?;
        }
        if world_size > 1 {
            mw = add(mw, embed_w)?;
        }
        let mut mtp_kv_per_lane = 0u64;
        for ms in &state_plan.mtp_per_layer {
            mtp_kv_per_lane = add(
                mtp_kv_per_lane,
                page_align(add(ms.kv_bytes_per_lane, ms.indexer_bytes_per_lane)?)?,
            )?;
        }
        let mtp_fp8_extra = if formats.drafter_layers == DensePrecision::Fp8 {
            let q_dim = (spec.n_heads * spec.head_dim) as u32;
            let kv_dim = (spec.n_kv_heads * spec.head_dim) as u32;
            add(
                linear_scratch_bytes(1, (2 * dim) as u32, dim as u32),
                add(
                    fanout_scratch_bytes(1, dim as u32, &[q_dim, kv_dim, kv_dim]),
                    linear_scratch_bytes(1, q_dim, dim as u32),
                )?,
            )?
        } else {
            0
        };
        BoundaryBytes {
            weights: mw,
            kv_cache_per_lane: mtp_kv_per_lane,
            step_scratch: page_align(add(moe_scratch(1, false)?.max(attn_scratch(1)?), mtp_fp8_extra)?)?,
            command_bytes: 2 << 20,
            route_bytes: 4 << 20,
            host_upload_scratch: 256 << 20,
            step_cost: cost(|c| c.drafts_ns, |r| r.drafts, 0),
            ..Default::default()
        }
    } else {
        BoundaryBytes::default()
    };

    let boundary_tensors = vec![TensorDesc {
        name: "lm_head".into(),
        total_bytes: head_w,
        shard: TensorShardSpec::RowShard {
            total_rows: spec.vocab_size,
            tile_align: 128,
        },
        post_op_exchange: ExchangeOp::AllGather,
        exchange_bytes_per_token: 16,
    }];

    let mut desc = ModelClusterDesc {
        label: "NemoChonk".into(),
        residual,
        max_ctx: state_opts.context_len,
        lanes,
        max_step_rows: opts.max_step_rows,
        tile_rows: opts.tile_rows,
        prefix_slots: opts.prefix_slots,
        kernel_code_bytes_per_card: opts.kernel_code_bytes_per_card,
        border_buffers: opts.border_buffers,
        blocks,
        embedding: BoundaryBytes {
            weights: embed_w,
            command_bytes: 256 << 10,
            host_upload_scratch: 256 << 20,
            step_cost: cost(|c| c.embed_ns, |_| FullFp8Reads::EMBED, 50),
            ..Default::default()
        },
        vision,
        final_head: BoundaryBytes {
            weights: head_w,
            step_scratch: head_step_scratch,
            command_bytes: 512 << 10,
            host_upload_scratch: 256 << 20,
            // Measured HL-225 T=1 FP32 LM head + final norm cost (~0.7 ms from CoreSight map).
            step_cost: cost(|c| c.head_ns, |r| r.head, 700),
            ..Default::default()
        },
        drafter,
        boundary_tensors,
    };
    // TODO(proof #1217): max over block and boundary peaks includes exactly one shared join workspace per rank.
    if formats.lbf16_trunk {
        let join = super::lossless::join_bytes(spec, formats)?;
        for block in &mut desc.blocks {
            block.bytes.tile_scratch = add(block.bytes.peak_scratch().max(16 << 20), join)?;
            // One lane shares its arena between reading and writing. The loader
            // splits off the join after placement, even when reader planes make
            // the step the larger of the two. Other lanes use a separate step arena.
            if lanes == 1 {
                block.bytes.step_scratch = add(block.bytes.step_scratch.max(16 << 20), join)?;
            }
        }
        for boundary in [&mut desc.vision, &mut desc.final_head, &mut desc.drafter] {
            if boundary.peak_scratch() > 0 {
                boundary.tile_scratch = add(boundary.peak_scratch(), join)?;
                if lanes == 1 {
                    boundary.step_scratch = add(boundary.step_scratch, join)?;
                }
            }
        }
    }
    if formats.balance == StageBalance::Reads {
        if world_size != 4 || !state_opts.include_mtp {
            return Err("read balance requires four ranks and a staged drafter".into());
        }
        for (item, b) in desc.blocks.iter_mut().zip(&spec.blocks) {
            item.compute_cost = super::lossless::trunk::reads(spec, b, formats)?;
        }
        desc.embedding.step_cost = 0;
        (desc.final_head.step_cost, desc.drafter.step_cost) = super::lossless::trunk::boundary_reads(spec, formats)?;
    }
    Ok(desc)
}

impl PlacementRequest {
    /// Builds a measured [`PlacementRequest`] directly from [`NemoChonkSpec`] via the shared
    /// [`ModelClusterDesc`] interface. Works uniformly for Nano (`N = 1`), Flash (`N = 4`), or any
    /// future NemoChonk geometry with zero hardcoded sizes.
    pub fn from_spec(
        spec: &NemoChonkSpec,
        opts: SpecPlacementOpts,
        cards: Vec<CardBudget>,
    ) -> Result<Self, String> {
        Self::from_spec_with_formats(spec, opts, cards, &StageFormats::from_env(spec)?)
    }

    /// [`Self::from_spec`] of a load in `formats`.
    pub fn from_spec_with_formats(
        spec: &NemoChonkSpec,
        opts: SpecPlacementOpts,
        cards: Vec<CardBudget>,
        formats: &StageFormats,
    ) -> Result<Self, String> {
        Self::from_spec_with_tiles(spec, opts, cards, formats, tiles_from_env(&opts, formats)?)
    }

    /// [`Self::from_spec_with_formats`] with the settings of the prompt tiles given.
    pub(crate) fn from_spec_with_tiles(
        spec: &NemoChonkSpec,
        opts: SpecPlacementOpts,
        cards: Vec<CardBudget>,
        formats: &StageFormats,
        tiles: TileOptions,
    ) -> Result<Self, String> {
        let desc = nemo_spec_to_cluster_desc_with_tiles(spec, opts, cards.len(), formats, tiles)?;
        let mut request = Self::from_desc(&desc, cards);
        super::stage_loader::compact::charge(spec, formats, opts.state, &mut request)?;
        Ok(request)
    }
}

// TODO(proof #1217): every replicated tower includes its owned work buffers and alignment.
fn vision_boundary(spec: &NemoChonkSpec, patches: u64) -> Result<BoundaryBytes, String> {
    let v = spec.vision.as_ref().ok_or("vision requested without a vision encoder")?;
    if v.patch_size == 0 || v.spatial_merge_size == 0 {
        return Err("invalid vision patch geometry".into());
    }
    let patches = if patches == 0 {
        (v.max_image_size / v.patch_size).checked_pow(2).ok_or("vision patch limit overflow")?
    } else { patches };
    if patches == 0 || !patches.is_multiple_of(mul(v.spatial_merge_size, v.spatial_merge_size)?) {
        return Err("vision patch limit must hold whole merged image tokens".into());
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let weights = super::stage_vision::StageVision::hbm_reserve(spec, patches)?;
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let weights = page_align(spec.vision_weight_bytes().map_err(|e| e.to_string())?)?;
    Ok(BoundaryBytes {
        weights, tile_scratch: 256 << 20, command_bytes: 16 << 20,
        host_upload_scratch: 256 << 20, ..Default::default()
    })
}

/// The request of a load with the tower for the patches it serves (0: the most the model takes).
#[allow(clippy::too_many_arguments)]
pub(super) fn direct_request(
    spec: &NemoChonkSpec,
    opts: SpecPlacementOpts,
    cards: Vec<CardBudget>,
    patches: u64,
    formats: &StageFormats,
    tiles: TileOptions,
    reserve_chain: bool,
) -> Result<PlacementRequest, String> {
    // A parent plans through here and each of its workers places its own stage through here,
    // so both take the wide command area out of the same cards.
    let cards = wide_budgets(cards, tiles.wide_commands());
    let mut req = if reserve_chain {
        let desc = describe_prefill(spec, opts, cards.len(), formats, tiles, true)?;
        let mut request = PlacementRequest::from_desc(&desc, cards);
        super::stage_loader::compact::charge(spec, formats, opts.state, &mut request)?;
        request
    } else {
        PlacementRequest::from_spec_with_tiles(spec, opts, cards, formats, tiles)?
    };
    if opts.include_vision && patches != 0 {
        req.vision.weights = vision_boundary(spec, patches)?.weights;
        if req.vision.step_cost != 0 {
            req.vision.step_cost = req.vision.weights;
        }
    }
    Ok(req)
}

/// The HBM a stage keeps for the image tower of a load: [`PlacementRequest`]'s own count.
pub(super) fn vision_weights(spec: &NemoChonkSpec, include: bool, patches: u64) -> Result<u64, String> {
    Ok(if include { vision_boundary(spec, patches)?.weights } else { 0 })
}

// TODO(proof #1217): adaptive trunk scratch cannot borrow memory owned by the separate tower.
pub(crate) fn arena_budget(stage: &CardStagePlan, vision_weights: u64) -> Result<CardStagePlan, String> {
    let mut stage = stage.clone();
    if stage.has_vision {
        stage.session_reserve_bytes = add(stage.session_reserve_bytes, vision_weights)?;
    }
    Ok(stage)
}

/// Check the actual worker arenas as well as the shared contiguous split. The
/// host checkpoints are outside HBM. Draft rollback and kept scores are in it.
// TODO(proof #1217): every admitted width fits its command pools and all aligned stage arenas including reserve.
#[allow(clippy::too_many_arguments)]
/// The budgets of cards whose stages open with `wide` bytes of commands beyond the common ones
/// ([`TileOptions::wide_commands`]): each session takes them out of its card's memory, so they are
/// part of every card's reserve before anything is placed.
// TODO(proof #1217): every card of a load in the wide command area has exactly `wide`
// bytes less for its stage, and a load in the common one what it had.
fn wide_budgets(mut cards: Vec<CardBudget>, wide: u64) -> Vec<CardBudget> {
    for card in &mut cards {
        card.session_reserve_bytes = card.session_reserve_bytes.saturating_add(wide);
    }
    cards
}

#[cfg(any(test, feature = "rapid-stage"))]
pub(crate) fn plan_direct(
    spec: &NemoChonkSpec,
    opts: SpecPlacementOpts,
    cards: Vec<CardBudget>,
    beside: Option<BlockWorkspace>,
    patches: u64,
    formats: &StageFormats,
    tiles: TileOptions,
) -> Result<PlacementPlan, String> {
    plan_direct_for_flash_wide(spec, opts, cards, beside, patches, formats, tiles, false)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_direct_for_flash_wide(
    spec: &NemoChonkSpec,
    opts: SpecPlacementOpts,
    cards: Vec<CardBudget>,
    beside: Option<BlockWorkspace>,
    patches: u64,
    formats: &StageFormats,
    tiles: TileOptions,
    flash_single_wide: bool,
) -> Result<PlacementPlan, String> {
    let lanes = opts.state.lanes as usize;
    if lanes == 0 {
        return Err("requested 0 lanes; NemoChonk requires at least 1 lane".into());
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let _ = flash_single_wide;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let auto_chain = formats.precision() == Some(crate::engine::fp8_graph::WeightPrecision::HybridMoeFp8)
        && StageFormats::native_order_layout(spec, cards.len(), opts.state.lanes)
        && opts.state.kv_format == crate::engine::nemochonk::spec::KvCacheFormat::Bf16
        && (64..=tiles.auto_chain_rows_for(flash_single_wide, cards.len(), lanes)).contains(&opts.tile_rows)
        && std::env::var_os(super::dag_sched::ENV).is_none()
        && std::env::var_os(super::decode_stage_join::STAGE_ORDER_ENV).is_none()
        && !std::env::var("GAUDIUM_NEMO_NO_DECODE_CACHE").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        && crate::engine::nemochonk::experts::wide::allow_auto_chain()?;
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let auto_chain = false;
    let fit = |width: usize, reserve_chain| -> Result<PlacementPlan, String> {
        let mut trial = opts;
        trial.state.lanes = width as u64;
        let req = direct_request(spec, trial, cards.clone(), patches, formats, tiles, reserve_chain)?;
        super::stage_loader::compact::place(spec, &req, trial.state, formats, beside, tiles.wide_commands())
    };
    // TODO(proof #1217): an optional chain can never remove a previously admitted context or lane.
    if auto_chain {
        if let Ok(plan) = fit(lanes, true) {
            return Ok(plan);
        }
    }
    fit(lanes, false).map_err(|why| {
        // Binary search in `1..lanes` so refusing any large requested slot count reports the exact
        // largest fitting width in O(log lanes) placement trials.
        // TODO(proof #1217): report only widths independently checked with the same context, scratch and formats.
        let mut lo = 1usize;
        let mut hi = lanes.saturating_sub(1);
        let mut limit = 0usize;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            if fit(mid, false).is_ok() {
                limit = mid;
                lo = mid + 1;
            } else {
                hi = mid.saturating_sub(1);
            }
        }
        format!("{why} (ctx={}, requested lanes={lanes}, largest fitting lower width={limit})", opts.state.context_len)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_hbm;
    use crate::engine::multi_card::describe::validate_tensor_split;
    use crate::engine::nemochonk::cards::pci::parse_pci_list;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    fn synthetic_nano_req(max_ctx: u64, lanes: usize) -> PlacementRequest {
        let residual = ResidualContract::new(3, 3072, 2).unwrap();
        let mut blocks = Vec::new();
        for idx in 0..40 {
            let is_sparse = idx % 5 == 4;
            let bytes = if is_sparse {
                BlockBytes {
                    weights: 650 * MIB,
                    kv_cache_per_lane: (max_ctx * 1_156).next_multiple_of(4096),
                    state_per_lane: 0,
                    prefix_state_per_slot: 0,
                    step_scratch: 96 * MIB,
                    tile_scratch: 384 * MIB,
                    command_bytes: 512 << 10,
                    route_bytes: 0,
                    host_upload_scratch: 128 * MIB,
                    shared_resident: 0,
                }
            } else {
                BlockBytes {
                    weights: 1_550 * MIB,
                    kv_cache_per_lane: 0,
                    state_per_lane: 2 * MIB,
                    prefix_state_per_slot: 2 * MIB,
                    step_scratch: 128 * MIB,
                    tile_scratch: 512 * MIB,
                    command_bytes: 768 << 10,
                    route_bytes: 4 * MIB,
                    host_upload_scratch: 256 * MIB,
                    shared_resident: 0,
                }
            };
            blocks.push(BlockPlacementItem {
                block_index: idx,
                kind_label: if is_sparse { "sparse" } else { "gdp_moe" },
                bytes,
                compute_cost: 0,
            });
        }
        let pci = parse_pci_list("43:00.0").unwrap();
        PlacementRequest {
            label: "NemoChonk".into(),
            residual,
            max_ctx,
            lanes,
            max_step_rows: 4,
            tile_rows: 256,
            prefix_slots: 1,
            kernel_code_bytes_per_card: 6 * MIB,
            border_buffers: 2,
            blocks,
            embedding: BoundaryBytes { weights: 768 * MIB, command_bytes: 256 << 10, ..Default::default() },
            vision: BoundaryBytes { weights: 800 * MIB, tile_scratch: 256 * MIB, command_bytes: 2 * MIB, ..Default::default() },
            final_head: BoundaryBytes { weights: 768 * MIB, step_scratch: 32 * MIB, command_bytes: 512 << 10, ..Default::default() },
            drafter: BoundaryBytes { weights: 900 * MIB, kv_cache_per_lane: (max_ctx * 1_156).next_multiple_of(4096), command_bytes: 2 * MIB, ..Default::default() },
            cards: vec![CardBudget::test_hl225(pci[0].clone())],
        }
    }

    fn synthetic_flash_req(max_ctx: u64, lanes: usize, pcis: &str) -> PlacementRequest {
        let residual = ResidualContract::new(3, 5632, 2).unwrap();
        let mut blocks = Vec::new();
        for idx in 0..52 {
            let is_sparse = idx % 4 == 3;
            let bytes = if is_sparse {
                BlockBytes {
                    weights: 1_200 * MIB,
                    kv_cache_per_lane: (max_ctx * 1_156).next_multiple_of(4096),
                    state_per_lane: 0,
                    prefix_state_per_slot: 0,
                    step_scratch: 192 * MIB,
                    tile_scratch: 640 * MIB,
                    command_bytes: 512 << 10,
                    route_bytes: 0,
                    host_upload_scratch: 256 * MIB,
                    shared_resident: 0,
                }
            } else {
                BlockBytes {
                    weights: 6_200 * MIB,
                    kv_cache_per_lane: 0,
                    state_per_lane: 6 * MIB,
                    prefix_state_per_slot: 6 * MIB,
                    step_scratch: 256 * MIB,
                    tile_scratch: 768 * MIB,
                    command_bytes: 768 << 10,
                    route_bytes: 8 * MIB,
                    host_upload_scratch: 512 * MIB,
                    shared_resident: 0,
                }
            };
            blocks.push(BlockPlacementItem {
                block_index: idx,
                kind_label: if is_sparse { "sparse" } else { "gdp_moe" },
                bytes,
                compute_cost: 0,
            });
        }
        let cards: Vec<CardBudget> = parse_pci_list(pcis)
            .unwrap()
            .into_iter()
            .map(CardBudget::test_hl225)
            .collect();
        PlacementRequest {
            label: "NemoChonk".into(),
            residual,
            max_ctx,
            lanes,
            max_step_rows: 4,
            tile_rows: 256,
            prefix_slots: 1,
            kernel_code_bytes_per_card: 6 * MIB,
            border_buffers: 2,
            blocks,
            embedding: BoundaryBytes { weights: 1_408 * MIB, command_bytes: 256 << 10, ..Default::default() },
            vision: BoundaryBytes { weights: 800 * MIB, tile_scratch: 256 * MIB, command_bytes: 2 * MIB, ..Default::default() },
            final_head: BoundaryBytes { weights: 1_408 * MIB, step_scratch: 64 * MIB, command_bytes: 512 << 10, ..Default::default() },
            drafter: BoundaryBytes { weights: 2_600 * MIB, kv_cache_per_lane: (max_ctx * 1_156).next_multiple_of(4096), command_bytes: 2 * MIB, ..Default::default() },
            cards,
        }
    }

    #[test]
    fn optional_weights_keep_context_and_upload_headroom() {
        let mut req = synthetic_nano_req(262_144, 2);
        let base = plan_placement(&req).unwrap();
        let stage = &base.stages[0];
        req.cards[0].usable_hbm_bytes = stage.total_hbm_bytes + 5 * MIB;
        let host = stage.host_upload_scratch_bytes + MIB;
        let first = WeightUpgrade {
            block: 3, extra_bytes: 2 * MIB, saved_ns: 10, host_staging: host, upload_hbm: MIB,
        };
        let second = WeightUpgrade { block: 4, extra_bytes: 2 * MIB, saved_ns: 8, upload_hbm: 0, ..first };
        let slow = WeightUpgrade { block: 5, extra_bytes: 3 * MIB, saved_ns: 4, ..first };
        let (plan, picked) = plan_weight_upgrades(&req, vec![slow, second, first], host).unwrap();
        assert_eq!(picked, [3, 4]);
        let mut expected = stage.clone();
        expected.usable_hbm_bytes = req.cards[0].usable_hbm_bytes;
        expected.weights_bytes += 4 * MIB;
        expected.total_hbm_bytes += 4 * MIB;
        expected.host_upload_scratch_bytes = host;
        assert_eq!(plan.stages, [expected]);
        assert_eq!(plan.total_hbm_bytes, stage.total_hbm_bytes + 4 * MIB);
        assert_eq!(plan.host_upload_parallel_bytes, host);
        assert_eq!(plan.host_upload_serial_bytes, host);
        assert_eq!(plan_weight_upgrades(&req, vec![second, first, slow], host).unwrap(), (plan, picked));
        req.cards[0].usable_hbm_bytes -= 1;
        assert_eq!(plan_weight_upgrades(&req, vec![second, first], host).unwrap().1, [3]);
        assert!(plan_weight_upgrades(&req, vec![first], host - 1).unwrap().1.is_empty());
        assert!(plan_weight_upgrades(&req, vec![first, first], host).is_err());
        assert!(plan_weight_upgrades(&req, vec![WeightUpgrade { extra_bytes: u64::MAX, ..first }], host).is_err());
        req.cards[0].usable_hbm_bytes = stage.total_hbm_bytes - 1;
        assert!(plan_weight_upgrades(&req, vec![first], host).is_err());
    }

    #[test]
    fn upgrades_never_pool_card_capacity_or_host_staging() {
        let req = synthetic_flash_req(262_144, 1, "43:00.0,44:00.0,19:00.0,1a:00.0");
        let base = plan_placement(&req).unwrap();
        let stage = &base.stages[0];
        let other = &base.stages[1];
        let over = WeightUpgrade {
            block: stage.block_start, extra_bytes: stage.headroom_bytes() + 4096,
            saved_ns: u64::MAX, host_staging: 0, upload_hbm: 0,
        };
        let fits = WeightUpgrade {
            block: other.block_start, extra_bytes: MIB, saved_ns: 1,
            host_staging: other.host_upload_scratch_bytes + MIB, upload_hbm: 0,
        };
        let host = base.host_upload_parallel_bytes + MIB;
        let (plan, chosen) = plan_weight_upgrades(&req, vec![over, fits], host).unwrap();
        assert_eq!(chosen, [fits.block]);
        assert_eq!(plan.stages[0], *stage);
        assert_eq!(plan.stages[1].total_hbm_bytes, other.total_hbm_bytes + MIB);
        assert_eq!(plan_weight_upgrades(&req, vec![over, fits], host - 1).unwrap(), (base, vec![]));
    }

    #[test]
    fn nano_n_equals_1_fits_at_1m_context_on_one_card() {
        let req = synthetic_nano_req(1_048_576, 1);
        let plan = plan_placement(&req).unwrap();
        assert_eq!(plan.stages.len(), 1);
        let s = &plan.stages[0];
        assert_eq!((s.block_start, s.block_end), (0, 40));
        assert!(s.has_embedding && s.has_vision && s.has_final_head && s.has_drafter);
        assert!(s.fits());
        assert_eq!(plan.border_token_bytes, 18_432);
        let stream_buf = (18_432u64 * 256).next_multiple_of(4096);
        assert_eq!(s.activation_bytes, 2 * stream_buf);
    }

    #[test]
    fn flash_places_evenly_over_four_cards_at_1m_context() {
        let req = synthetic_flash_req(1_048_576, 2, "43:00.0,44:00.0,19:00.0,1a:00.0");
        let plan = plan_placement(&req).unwrap();
        assert_eq!(plan.stages.len(), 4);
        assert_eq!(plan.border_token_bytes, 33_792);
        assert_eq!(plan.stages[0].block_start, 0);
        assert_eq!(plan.stages[3].block_end, 52);
        for w in plan.stages.windows(2) {
            assert_eq!(w[0].block_end, w[1].block_start);
        }
        for s in &plan.stages {
            assert!(s.fits(), "stage {} did not fit: {s:?}", s.rank);
            assert!(s.block_count() > 0);
        }
        let min_u = plan.stages.iter().map(|s| s.total_hbm_bytes).min().unwrap();
        let max_u = plan.stages.iter().map(|s| s.total_hbm_bytes).max().unwrap();
        assert!(max_u - min_u < 12 * GIB, "unbalanced split:\n{plan}");
    }

    #[test]
    fn real_nano_and_flash_specs_place_cleanly_at_1m_context_and_validate_tensor_split() {
        let nano = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        let nano_pci = parse_pci_list("43:00.0").unwrap();
        let nano_opts = SpecPlacementOpts {
            state: nano.default_state_opts(1_048_576, 1),
            max_step_rows: 16,
            tile_rows: 1024,
            prefix_slots: 1,
            include_vision: true,
            include_mtp: true,
            kernel_code_bytes_per_card: 16 * MIB,
            border_buffers: 2,
        };
        let nano_desc = nemo_spec_to_cluster_desc(&nano, nano_opts, 1).unwrap();
        let nano_plan = plan_placement(&PlacementRequest::from_desc(
            &nano_desc,
            vec![CardBudget::test_hl225(nano_pci[0].clone())],
        ))
        .unwrap();
        assert_eq!(nano_plan.stages.len(), 1);
        assert_eq!((nano_plan.stages[0].block_start, nano_plan.stages[0].block_end), (0, 40));
        assert!(nano_plan.stages[0].fits());

        // Real Flash on 4 HL-225s at 1M context (BF16 attention KV + FP8 indexer) for 1 and 4 users.
        let flash = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();
        for lanes in [1u64, 4u64] {
            let flash_cards: Vec<_> = parse_pci_list("43:00.0,44:00.0,19:00.0,1a:00.0")
                .unwrap()
                .into_iter()
                .map(CardBudget::test_hl225)
                .collect();
            let opts = SpecPlacementOpts {
                state: flash.default_state_opts(1_048_576, lanes),
                max_step_rows: 16,
                tile_rows: 1024,
                prefix_slots: 1,
                include_vision: true,
                include_mtp: true,
                kernel_code_bytes_per_card: 16 * MIB,
                border_buffers: 2,
            };
            let flash_plan = plan_placement(
                &PlacementRequest::from_spec(&flash, opts, flash_cards).unwrap(),
            )
            .unwrap();
            assert_eq!(flash_plan.stages.len(), 4);
            assert_eq!(flash_plan.stages[0].block_start, 0);
            assert_eq!(flash_plan.stages[3].block_end, 52);
            for s in &flash_plan.stages {
                assert!(s.fits(), "Flash 1M {lanes}-lane stage {} overflow:\n{flash_plan}", s.rank);
            }
            let min_c = flash_plan.stages.iter().map(|s| s.compute_cost).min().unwrap();
            let max_c = flash_plan.stages.iter().map(|s| s.compute_cost).max().unwrap();
            assert!(
                max_c * 100 <= min_c * 115,
                "Flash 1M {lanes}-lane stages compute-imbalanced (min={min_c} max={max_c}):\n{flash_plan}"
            );
            assert!(
                flash_plan.stages[3].block_count() >= 12,
                "Flash 1M {lanes}-lane stage 3 expected >= 12 blocks (balanced compute), got {}:\n{flash_plan}",
                flash_plan.stages[3].block_count()
            );
        }

        // Strict bit-equal TensorSplit validation via the shared ModelClusterDesc:
        // Flash splits cleanly on 1, 2, 4 cards (strict AllGather, 128-row w2 pieces),
        // and refuses 8 cards cleanly before opening any card (dim 5,632 = 44 * 128).
        let flash_desc = nemo_spec_to_cluster_desc(
            &flash,
            SpecPlacementOpts {
                state: flash.default_state_opts(131_072, 1),
                max_step_rows: 8,
                tile_rows: 1024,
                prefix_slots: 0,
                include_vision: false,
                include_mtp: true,
                kernel_code_bytes_per_card: 16 * MIB,
                border_buffers: 2,
            },
            4,
        )
        .unwrap();
        assert!(validate_tensor_split(&flash_desc, 1, true).is_ok());
        assert!(validate_tensor_split(&flash_desc, 2, true).is_ok());
        let tp4 = validate_tensor_split(&flash_desc, 4, true).unwrap();
        assert!(tp4.strict_bit_equal);
        assert!(tp4.exchanges_per_token > 0);
        let err8 = validate_tensor_split(&flash_desc, 8, true).unwrap_err();
        assert!(err8.contains("supported card counts"), "{err8}");
    }

    use crate::engine::nemochonk::cards::stage_loader::FormatVars;
    use crate::engine::nemochonk::spec::tests::flash_spec_for_tests;

    fn flash_opts(ctx: u64, lanes: u64, max_step_rows: u32, tile_rows: u32, prefix_slots: usize, drafter: bool) -> SpecPlacementOpts {
        SpecPlacementOpts {
            state: flash_spec_for_tests().default_state_opts(ctx, lanes),
            max_step_rows,
            tile_rows,
            prefix_slots,
            include_vision: false,
            include_mtp: drafter,
            kernel_code_bytes_per_card: 16 * MIB,
            border_buffers: 2,
        }
    }

    /// Flash on four cards as the served parent and its workers place it, and the stages' ends.
    fn flash_cut(formats: &StageFormats, opts: SpecPlacementOpts) -> Result<(PlacementPlan, Vec<usize>), String> {
        let cards: Vec<_> = parse_pci_list("43:00.0,44:00.0,19:00.0,1a:00.0").unwrap().into_iter().map(CardBudget::test_hl225).collect();
        let plan = plan_placement(&PlacementRequest::from_spec_with_formats(&flash_spec_for_tests(), opts, cards, formats)?)?;
        let ends = plan.stages.iter().map(|s| s.block_end).collect();
        Ok((plan, ends))
    }

    /// What the cards of the cut `ends` are busy in a decode cycle of `formats`, in microseconds.
    fn busy_us(formats: &StageFormats, drafter: bool, ends: &[usize]) -> Vec<u64> {
        let c = DecodeCycle::of(&flash_spec_for_tests(), formats, drafter).unwrap().unwrap();
        let mut start = 0;
        let last = ends.len() - 1;
        ends.iter()
            .enumerate()
            .map(|(rank, &end)| {
                let blocks = (end - start) as u64;
                start = end;
                (blocks * c.block_ns + if rank == 0 { c.embed_ns } else { 0 } + if rank == last { c.head_ns + c.drafts_ns } else { 0 }) / 1000
            })
            .collect()
    }

    const USUAL: [usize; 4] = [14, 27, 40, 52];
    const DECODE: StageFormats = StageFormats { balance: StageBalance::Decode, ..StageFormats::BF16 };

    /// The times the cut is weighted by are those of the card run they were taken from, card by
    /// card, for the cut that run had: steps of one row, verifying steps of four rows with three
    /// drafts. (The run: four HL-225, 52 blocks, BF16, joined decode.)
    #[test]
    fn the_decode_cycle_is_the_measured_one_within_a_twentieth() {
        let near = |model: &[u64], measured_us: [u64; 4]| {
            for (m, t) in model.iter().zip(measured_us) {
                assert!(m.abs_diff(t) * 20 <= t, "{model:?} against {measured_us:?}");
            }
        };
        let k0 = StageFormats { balance: StageBalance::DecodeK0, ..StageFormats::BF16 };
        near(&busy_us(&k0, true, &USUAL), [5_510, 4_970, 5_270, 6_340]);
        near(&busy_us(&DECODE, true, &USUAL), [8_510, 8_090, 8_620, 9_120 + 6_100]);
        // Without a staged drafter there is nothing to draft with: `decode` is `decode-k0`.
        assert_eq!(busy_us(&DECODE, false, &USUAL), busy_us(&k0, true, &USUAL));
        // A draft reads the head of the load's formats: the full FP8 head is half the BF16 one and
        // its scales, and it is what the last card's plan counts for a draft.
        let spec = flash_spec_for_tests();
        let fp8 = StageFormats::resolve(&spec, FormatVars { fp8: Some("1"), draft_head: Some("full-fp8"), ..FormatVars::default() }).unwrap();
        let head = spec.output.bytes().unwrap();
        assert_eq!(draft_head_read_bytes(&StageFormats::BF16.draft_head, spec.dim, spec.vocab_size, head), head);
        assert_eq!(draft_head_read_bytes(&fp8.draft_head, spec.dim, spec.vocab_size, head), head / 2 + 2 * spec.vocab_size);
        assert!(StageFormats::resolve(&spec, FormatVars { stage_balance: Some("blocks"), ..FormatVars::default() }).unwrap() == StageFormats::BF16);
        assert_eq!(DecodeCycle::of(&spec, &StageFormats::BF16, true), Ok(None));
    }

    /// Asked for, the cut takes blocks off the last card until it is no busier than the others,
    /// and every stage still fits its card for one to eight users. Not asked for, the cut is the
    /// one every load had.
    #[test]
    fn the_decode_cut_unloads_the_last_card_and_fits_for_one_to_eight_users() {
        let spec = flash_spec_for_tests();
        let fp8 = StageFormats::resolve(&spec, FormatVars { fp8: Some("1"), draft_head: Some("full-fp8"), stage_balance: Some("decode"), ..FormatVars::default() }).unwrap();
        let worst = |f: &StageFormats, ends: &[usize]| busy_us(f, true, ends).into_iter().max().unwrap();
        for ctx in [8_192u64, 32_768, 131_072, 262_144, 1_048_576] {
            for lanes in 1..=8u64 {
                let opts = flash_opts(ctx, lanes, 8, 1024, 0, true);
                let Ok((usual, usual_ends)) = flash_cut(&StageFormats::BF16, opts) else {
                    // (what fits no cut fits none: seven users at the longest context)
                    assert!(ctx == 1_048_576 && lanes >= 7, "ctx {ctx}, {lanes} lanes");
                    assert!(flash_cut(&DECODE, opts).is_err());
                    continue;
                };
                // (at the longest context with six users memory alone decides the usual cut too)
                assert!(usual_ends == USUAL || (ctx == 1_048_576 && lanes == 6), "ctx {ctx}, {lanes} lanes: {usual_ends:?}");
                for (formats, free_cut) in [(DECODE, [16, 32, 48, 52]), (fp8, [15, 30, 45, 52])] {
                    let (plan, ends) = flash_cut(&formats, opts).unwrap();
                    let what = format!("ctx {ctx}, {lanes} lanes, {}: {ends:?}", formats.describe(spec.vocab_size));
                    assert!(plan.stages.iter().all(|s| s.fits() && s.block_count() > 0), "{what}\n{plan}");
                    assert_eq!(plan.stages.iter().map(|s| s.compute_cost / 1000).collect::<Vec<_>>(), busy_us(&formats, true, &ends), "{what}");
                    assert!(worst(&formats, &ends) <= worst(&formats, &usual_ends), "{what}");
                    // Where memory leaves the choice free, the cards are within a block of each other
                    // and the busiest card is busy a fifth less than in the usual cut, or less.
                    if ctx <= 262_144 || lanes <= 3 {
                        assert_eq!(ends, free_cut, "{what}");
                        let busy = busy_us(&formats, true, &ends);
                        let (min, max) = (*busy.iter().min().unwrap(), *busy.iter().max().unwrap());
                        assert!(max - min <= DecodeCycle::of(&spec, &formats, true).unwrap().unwrap().block_ns / 1000, "{what}: {busy:?}");
                        assert!(max * 5 <= worst(&formats, &USUAL) * 4, "{what}: {busy:?}");
                    }
                    // The cut moves memory between the cards; it adds none.
                    assert!(plan.total_hbm_bytes.abs_diff(usual.total_hbm_bytes) < 4 * GIB, "{what}\n{plan}\n{usual}");
                }
            }
        }
    }

    /// The cuts of a load in FP8 at 1,048,576 tokens of context, for one to eight users. The products
    /// of a mixer keep their scaled rows in the stage's working memory, so no block brings a span of
    /// its own that the stage would hold once.
    #[test]
    fn an_fp8_load_is_placed_by_its_true_weights_at_the_longest_context() {
        use crate::engine::fp8_graph::WeightPrecision;
        use crate::engine::nemochonk::cards::stage_loader::FormatSettings;
        let spec = flash_spec_for_tests();
        const LATE: [usize; 4] = [15, 28, 41, 52];
        const EVEN: [usize; 4] = [14, 28, 42, 52];
        let cuts: [(Option<&str>, [Option<[usize; 4]>; 8]); 3] = [
            (None, [Some(USUAL), Some(USUAL), Some(USUAL), Some(USUAL), Some(USUAL), Some(USUAL), Some(LATE), None]),
            (Some("decode"), [Some([15, 30, 45, 52]), Some([15, 30, 45, 52]), Some([15, 30, 45, 52]), Some([16, 30, 45, 52]), Some([16, 30, 45, 52]), Some(EVEN), Some(LATE), None]),
            (Some("decode-k0"), [Some(EVEN), Some(EVEN), Some(EVEN), Some(EVEN), Some(EVEN), Some(EVEN), Some(LATE), None]),
        ];
        let mut wrong = Vec::new();
        for (balance, by_lanes) in cuts {
            for full in [false, true] {
                let settings = FormatSettings {
                    stage_balance: balance.map(str::to_string),
                    full_fp8: full.then(|| "1".to_string()),
                    draft_head: Some("full-fp8".to_string()),
                    ..FormatSettings::default()
                };
                let (formats, _) = StageFormats::of_load(&spec, WeightPrecision::Fp8, settings).unwrap();
                for (lanes, want) in (1u64..).zip(by_lanes) {
                    let opts = flash_opts(1_048_576, lanes, 8, 1024, 0, true);
                    let cut = flash_cut(&formats, opts).ok();
                    if (balance, full, lanes) == (None, false, 6) {
                        // The former global-only budget lost one full shared pool from a total
                        // that had already counted it. That excluded the usual partition.
                        let mut cards: Vec<_> = parse_pci_list("43:00.0,44:00.0,19:00.0,1a:00.0")
                            .unwrap().into_iter().map(CardBudget::test_hl225).collect();
                        for card in &mut cards {
                            card.usable_hbm_bytes -= 128 * MIB;
                        }
                        let req = PlacementRequest::from_spec_with_formats(&spec, opts, cards, &formats).unwrap();
                        let old = plan_placement(&req).unwrap();
                        assert!(old.stages.iter().map(|s| s.block_end).eq(LATE));
                    }
                    if let Some((plan, _)) = &cut {
                        assert!(plan.stages.iter().all(|s| s.fits() && s.shared_resident_bytes == 0), "{balance:?}, {lanes} lanes\n{plan}");
                    }
                    let ends = cut.map(|(_, ends)| ends);
                    if ends.as_deref() != want.as_ref().map(|w| &w[..]) {
                        wrong.push(format!("{balance:?}, full {full}, {lanes} lanes: {ends:?}, not {want:?}"));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// The parent and each card worker place the load on their own. With different widths of the
    /// widest step, prompt tiles and kept prompts they come to the same cut.
    #[test]
    fn every_placing_of_one_load_comes_to_the_same_decode_cut() {
        for lanes in 1..=8u64 {
            for formats in [DECODE, StageFormats { balance: StageBalance::DecodeK0, ..StageFormats::BF16 }] {
                let cut = |rows, tile, prefix| flash_cut(&formats, flash_opts(262_144, lanes, rows, tile, prefix, true)).unwrap().1;
                let served = cut(8, 1024, 0);
                assert_eq!((cut(4, 1024, 1), cut(16, 64, 0), cut(4, 1024, 0)), (served.clone(), served.clone(), served), "{lanes} lanes");
            }
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn four_stage_order_keeps_the_chosen_formats_and_checks_each_workspace() {
        use super::super::{dag_sched::Schedule, stage_loader::{FormatSettings, StageArenaPlan}};
        use crate::engine::fp8_graph::WeightPrecision;
        let spec = flash_spec_for_tests();
        let cards: Vec<_> = parse_pci_list("01:00.0,02:00.0,03:00.0,04:00.0").unwrap()
            .into_iter().map(CardBudget::test_hl225).collect();
        assert!(!StageFormats::native_order_layout(&spec, 4, 0));
        assert!(!StageFormats::native_order_layout(&spec, 2, 1));
        for lanes in [1u64, 2, 3, 5, 8] {
            let opts = flash_opts(262_144 / lanes, lanes, 4, 1024, 0, true);
            assert!(StageFormats::native_order_layout(&spec, cards.len(), opts.state.lanes), "{lanes}");
            for precision in [WeightPrecision::Bf16, WeightPrecision::HybridMoeFp8] {
                let (formats, wire) = StageFormats::of_load(&spec, precision, FormatSettings::default()).unwrap();
                let plan = plan_direct(&spec, opts, cards.clone(), None, 0, &formats, TileOptions::default()).unwrap();
                assert_eq!(formats.precision(), Some(precision));
                assert_eq!(StageFormats::resolve(&spec, wire.vars()).unwrap(), formats);
                assert_eq!(plan.stages.len(), 4);
                for stage in &plan.stages {
                    let mut arena = StageArenaPlan::plan_with_formats(
                        &spec, &plan, stage, opts.state, opts.tile_rows, 2, opts.max_step_rows, &formats,
                    ).unwrap();
                    assert_eq!(arena.formats, formats);
                    let eligible = StageFormats::native_order_layout(&spec, arena.world_size, arena.lanes as u64);
                    assert!(eligible, "{lanes}");
                    let auto = Schedule::automatic(&spec, &arena, eligible, true);
                    assert_eq!(Schedule::automatic(&spec, &arena, false, true), Schedule::Default);
                    if precision == WeightPrecision::Bf16 {
                        assert_eq!(auto, Schedule::Default);
                    } else {
                        assert_eq!(auto, Schedule::ChainPolishBurst);
                        arena.scratch.bytes = 0;
                        assert_eq!(Schedule::automatic(&spec, &arena, eligible, true), Schedule::PolishBurst);
                    }
                }
            }
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn the_chained_order_and_a_named_draft_head_fit_or_the_load_is_refused() {
        use super::super::{dag_sched::Schedule, stage_loader::{FormatSettings, StageArenaPlan}};
        use crate::engine::{fp8_graph::WeightPrecision, step_opts::DraftHead};
        use crate::engine::nemochonk::spec::tests::nano_spec_for_tests;
        let spec = nano_spec_for_tests();
        let cards: Vec<_> = parse_pci_list("01:00.0").unwrap().into_iter().map(CardBudget::test_hl225).collect();
        let opts = SpecPlacementOpts {
            state: spec.default_state_opts(1_048_576, 1),
            max_step_rows: 4, tile_rows: 1024, prefix_slots: 0, include_vision: false,
            include_mtp: true, kernel_code_bytes_per_card: 16 * MIB, border_buffers: 2,
        };
        let named = |head| StageFormats::of_load(
            &spec, WeightPrecision::HybridMoeFp8, FormatSettings::default().with_draft_head(Some(head), spec.vocab_size).unwrap(),
        ).unwrap().0;
        let fit = |cards: &[CardBudget], formats: &StageFormats| {
            plan_direct(&spec, opts, cards.to_vec(), None, 0, formats, TileOptions::default())
        };
        let [bf16, full, groups] = [DraftHead::Bf16, DraftHead::Fp8, DraftHead::Fp8Groups].map(named);
        for formats in [bf16, full, groups] {
            for stage in &fit(&cards, &formats).unwrap().stages {
                let plan = fit(&cards, &formats).unwrap();
                let mut arena = StageArenaPlan::plan_with_formats(&spec, &plan, stage, opts.state, 1024, 2, 4, &formats).unwrap();
                assert_eq!(Schedule::automatic(&spec, &arena, true, true), Schedule::ChainPolishBurst);
                assert_eq!(Schedule::automatic(&spec, &arena, true, false), Schedule::PolishBurst);
                assert_eq!(Schedule::automatic(&spec, &arena, false, true), Schedule::Default);
                arena.scratch.bytes = 0;
                assert_eq!(Schedule::automatic(&spec, &arena, true, true), Schedule::PolishBurst);
            }
        }
        // A card with room for one head and not for a larger one refuses the larger one: no other head and no
        // smaller context takes its place. (The chained order gives way first: the least a head needs is without it.)
        let least = |formats: &StageFormats| {
            let req = direct_request(&spec, opts, cards.clone(), 0, formats, TileOptions::default(), false).unwrap();
            super::super::stage_loader::compact::place(&spec, &req, opts.state, formats, None, 0).unwrap().stages[0].total_hbm_bytes
        };
        assert!(least(&bf16) < least(&full) && least(&full) < least(&groups));
        for (room, fits) in [(&groups, [true, true, true]), (&full, [true, true, false]), (&bf16, [true, false, false])] {
            let mut limited = cards.clone();
            limited[0].usable_hbm_bytes = least(room);
            assert_eq!([&bf16, &full, &groups].map(|f| fit(&limited, f).is_ok()), fits);
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn nano_admission_includes_its_open_without_losing_the_previous_fits() {
        use crate::engine::nemochonk::{cards::stage_loader::StageArenaPlan, spec::tests::nano_spec_for_tests};

        let spec = nano_spec_for_tests();
        let card = CardBudget::test_hl225(parse_pci_list("01:00.0").unwrap().remove(0));
        let tiles = TileOptions::default();
        let fp8 = StageFormats::resolve(&spec, FormatVars { moe_v2: Some("1"), ..Default::default() }).unwrap();
        let old_card = CardBudget { usable_hbm_bytes: card.usable_hbm_bytes - 128 * MIB, ..card.clone() };
        for (format, formats) in [("bf16", StageFormats::BF16), ("hybrid", fp8)] {
            for (context, lanes) in [(8192, 1), (8192, 2), (32_768, 4), (131_072, 1), (262_144, 1), (1_048_576, 1)] {
                let opts = SpecPlacementOpts {
                    state: spec.default_state_opts(context, lanes),
                    max_step_rows: 4,
                    tile_rows: 1024,
                    prefix_slots: 0,
                    include_vision: false,
                    include_mtp: true,
                    kernel_code_bytes_per_card: 16 * MIB,
                    border_buffers: 2,
                };
                for chain in [false, true] {
                    if chain && (format != "hybrid" || lanes != 1) {
                        continue;
                    }
                    let request = |budget| direct_request(&spec, opts, vec![budget], 0, &formats, tiles, chain).unwrap();
                    let old = plan_placement(&request(old_card.clone())).and_then(|old| {
                        StageArenaPlan::plan_with_formats(&spec, &old, &old.stages[0], opts.state, 1024, 2, 4, &formats)?;
                        Ok(old.stages[0].total_hbm_bytes)
                    });
                    let now = super::super::stage_loader::compact::place(
                        &spec, &request(card.clone()), opts.state, &formats, None, 0,
                    ).map(|plan| plan.stages[0].total_hbm_bytes);
                    eprintln!("{format} {context} x {lanes}, chain={chain}: {old:?} -> {now:?}");
                    if old.is_ok() {
                        assert!(now.is_ok(), "{format} {context} x {lanes}, chain={chain}: {now:?}");
                    }
                }
            }
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn direct_vision_charges_the_configured_tower_on_every_rank() {
        use crate::engine::nemochonk::cards::stage_vision::StageVision;
        use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
        for (mut spec, pcis) in [
            (nano_spec_for_tests(), "43:00.0"),
            (flash_spec_for_tests(), "43:00.0,44:00.0,19:00.0,1a:00.0"),
        ] {
            let cards: Vec<_> = parse_pci_list(pcis).unwrap().into_iter().map(CardBudget::test_hl225).collect();
            let reserve = StageVision::hbm_reserve(&spec, 64).unwrap();
            assert_eq!(vision_boundary(&spec, 64).unwrap().weights, reserve);
            assert!(vision_boundary(&spec, 0).unwrap().weights > reserve);
            for lanes in [2, 8] {
                let mut opts = SpecPlacementOpts {
                    state: spec.default_state_opts(8192, lanes),
                    max_step_rows: 16, tile_rows: 1024, prefix_slots: 0,
                    include_vision: false, include_mtp: true,
                    kernel_code_bytes_per_card: 16 * MIB, border_buffers: 2,
                };
                let text = plan_direct(&spec, opts, cards.clone(), None, 0, &StageFormats::BF16, TileOptions::default()).unwrap();
                assert!(text.stages.iter().all(|s| !s.has_vision));
                opts.include_vision = true;
                let media = plan_direct(&spec, opts, cards.clone(), None, 64, &StageFormats::BF16, TileOptions::default()).unwrap();
                assert!(media.stages.iter().all(|s| s.has_vision && s.fits()));
                let weights = |p: &PlacementPlan| p.stages.iter().map(|s| s.weights_bytes).sum::<u64>();
                assert_eq!(weights(&media) - weights(&text), cards.len() as u64 * reserve);
                if cards.len() == 1 {
                    let mut tight = cards.clone();
                    tight[0].usable_hbm_bytes = text.stages[0].total_hbm_bytes;
                    assert!(plan_direct(&spec, opts, tight, None, 64, &StageFormats::BF16, TileOptions::default()).is_err());
                }
            }
            for invalid in [1, 5, u64::MAX] {
                assert!(vision_boundary(&spec, invalid).is_err());
            }
            spec.vision = None;
            assert!(vision_boundary(&spec, 64).is_err());
            assert!(StageVision::hbm_reserve(&spec, 64).is_err());
            assert_eq!(StageVision::hbm_reserve(&spec, 0).unwrap(), 0);
        }
    }

    #[test]
    fn refuses_with_exact_numbers_when_model_or_kv_does_not_fit() {
        let req2 = synthetic_flash_req(131_072, 1, "43:00.0,44:00.0");
        let err = plan_placement(&req2).unwrap_err();
        assert!(direct_hbm::is_no_room(&err), "{err}");
        assert!(err.contains("GiB") && err.contains("tightest card"), "{err}");

        let req16 = synthetic_flash_req(1_048_576, 16, "43:00.0,44:00.0,19:00.0,1a:00.0");
        let err16 = plan_placement(&req16).unwrap_err();
        assert!(direct_hbm::is_no_room(&err16), "{err16}");
        assert!(err16.contains("kv ") && err16.contains("over"), "{err16}");
    }

    #[test]
    fn the_wide_command_area_is_taken_out_of_every_card_before_anything_is_placed() {
        use crate::engine::nemochonk::cards::prefill_cache::pool_pages;
        use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
        const WIDE: u64 = 96 * MIB;
        let wide = TileOptions { pool_pages: pool_pages(WIDE), ..Default::default() };
        assert_eq!((TileOptions::default().wide_commands(), wide.wide_commands()), (0, WIDE));
        for (spec, pcis) in [
            (nano_spec_for_tests(), "43:00.0"),
            (flash_spec_for_tests(), "43:00.0,44:00.0,19:00.0,1a:00.0"),
        ] {
            let cards: Vec<_> = parse_pci_list(pcis).unwrap().into_iter().map(CardBudget::test_hl225).collect();
            assert_eq!(wide_budgets(cards.clone(), 0), cards);
            for (plain, more) in cards.iter().zip(wide_budgets(cards.clone(), WIDE)) {
                assert_eq!(more, CardBudget { session_reserve_bytes: plain.session_reserve_bytes + WIDE, ..plain.clone() });
            }
            let opts = SpecPlacementOpts {
                state: spec.default_state_opts(8192, 2),
                max_step_rows: 16, tile_rows: 1024, prefix_slots: 0,
                include_vision: false, include_mtp: true,
                kernel_code_bytes_per_card: 16 * MIB, border_buffers: 2,
            };
            let plan = |cards: Vec<CardBudget>, tiles| plan_direct(&spec, opts, cards, None, 0, &StageFormats::BF16, tiles);
            let (common, larger) = (plan(cards.clone(), TileOptions::default()).unwrap(), plan(cards.clone(), wide).unwrap());
            assert_eq!(common.stages.len(), larger.stages.len());
            for (a, b) in common.stages.iter().zip(&larger.stages) {
                assert_eq!(b.session_reserve_bytes, a.session_reserve_bytes + WIDE, "stage {}", a.rank);
                assert!(b.fits());
            }
            // A worker places its own stage from the cards as probed, as its parent did: both
            // count the same bytes, with the wide area and without it.
            for (tiles, parent) in [(TileOptions::default(), &common), (wide, &larger)] {
                let req = direct_request(&spec, opts, cards.clone(), 0, &StageFormats::BF16, tiles, false).unwrap();
                let own = super::super::stage_loader::compact::place(&spec, &req, opts.state, &StageFormats::BF16, None, tiles.wide_commands()).unwrap();
                let bytes = |p: &PlacementPlan| p.stages.iter().map(|s| (s.total_hbm_bytes, s.session_reserve_bytes)).collect::<Vec<_>>();
                assert_eq!(bytes(&own), bytes(parent));
            }
            assert!(larger.stages.iter().zip(&common.stages).all(|(b, a)| b.total_hbm_bytes == a.total_hbm_bytes + WIDE));
            // The least memory a card needs for the load grows by the wide area: a card with room
            // for the common one alone is refused before it opens.
            if cards.len() == 1 {
                let fits = |usable: u64, tiles| {
                    let mut tight = cards.clone();
                    tight[0].usable_hbm_bytes = usable;
                    plan(tight, tiles).is_ok()
                };
                let least = |tiles: TileOptions| {
                    let (mut lo, mut hi) = (0u64, cards[0].usable_hbm_bytes / 4096);
                    while lo + 1 < hi {
                        let mid = lo + (hi - lo) / 2;
                        if fits(mid * 4096, tiles) { hi = mid } else { lo = mid }
                    }
                    hi * 4096
                };
                let (plain, more) = (least(TileOptions::default()), least(wide));
                assert!(more >= plain + WIDE && more <= plain + WIDE + MIB, "{plain} {more}");
                assert!(fits(more, wide) && !fits(more - 4096, wide) && fits(more - 4096, TileOptions::default()));
            }
        }
    }

    /// The chain a load takes without being asked reaches the widest tile the engine admits by
    /// itself: 1,024 rows, and 4,096 where two widths are resident. The plan keeps the scratch of
    /// the chain, and the check a stage makes before it opens its card finds that scratch.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn a_load_with_two_resident_widths_chains_its_wide_tiles_without_being_asked() {
        use crate::engine::nemochonk::cards::prefill_cache::{pool_pages, MixerSplit};
        use crate::engine::nemochonk::cards::stage_loader::{FormatVars, StageArenaPlan};
        use crate::engine::nemochonk::spec::tests::nano_spec_for_tests;
        if [super::super::dag_sched::ENV, super::super::decode_stage_join::STAGE_ORDER_ENV, "GAUDIUM_NEMO_NO_DECODE_CACHE", "GAUDIUM_NEMO_PREFILL_CHAIN", "GAUDIUM_NEMO_V2_OVERLAP"]
            .iter().any(|name| std::env::var_os(name).is_some())
        {
            return; // (a schedule that was asked for is not the automatic one)
        }
        let spec = nano_spec_for_tests();
        let formats = StageFormats::resolve(&spec, FormatVars { moe_v2: Some("1"), ..Default::default() }).unwrap();
        let wide = TileOptions { split: MixerSplit::Loop, slot_h: 64, pool_pin: true, pool_pages: pool_pages(96 * MIB), ..Default::default() };
        let common = TileOptions { pool_pages: TileOptions::default().pool_pages, ..wide };
        assert_eq!((wide.auto_chain_rows(1), common.auto_chain_rows(1), wide.auto_chain_rows(4)), (4_096, 1_024, 1_024));
        assert!(formats.precision() == Some(crate::engine::fp8_graph::WeightPrecision::HybridMoeFp8) && StageFormats::native_order_layout(&spec, 1, 1));
        let cards: Vec<_> = parse_pci_list("43:00.0").unwrap().into_iter().map(CardBudget::test_hl225).collect();
        for (tiles, rows, chained) in [(wide, 4_096, true), (wide, 2_048, true), (wide, 1_024, true), (common, 4_096, false), (common, 1_024, true)] {
            let opts = SpecPlacementOpts {
                state: spec.default_state_opts(262_144, 1),
                max_step_rows: 16, tile_rows: rows, prefix_slots: 0,
                include_vision: false, include_mtp: true,
                kernel_code_bytes_per_card: 16 * MIB, border_buffers: 2,
            };
            let placed = |reserve_chain| {
                let req = direct_request(&spec, opts, cards.clone(), 0, &formats, tiles, reserve_chain).unwrap();
                super::super::stage_loader::compact::place(&spec, &req, opts.state, &formats, None, tiles.wide_commands()).unwrap()
            };
            let bytes = |p: &PlacementPlan| p.stages.iter().map(|s| s.total_hbm_bytes).collect::<Vec<_>>();
            let plan = plan_direct(&spec, opts, cards.clone(), None, 0, &formats, tiles).unwrap();
            assert_eq!(bytes(&plan), bytes(&placed(chained)), "{rows} {chained}");
            let arena = |p: &PlacementPlan| {
                StageArenaPlan::plan_with_formats(&spec, p, &arena_budget(&p.stages[0], 0).unwrap(), opts.state, rows, 2, opts.max_step_rows, &formats).unwrap()
            };
            let reserved = arena(&placed(true));
            chain_scratch_fits(&spec, &reserved, tiles).unwrap();
            // (the stage takes the measured order by itself exactly where the plan chained; on four
            // cards only up to the 1,024 rows their order was measured with)
            assert_eq!(auto_order_layout(&spec, &reserved, tiles), chained, "{rows}");
            let four = StageArenaPlan { world_size: 4, ..reserved.clone() };
            assert_eq!(auto_order_layout(&spec, &four, tiles), rows <= 1_024, "{rows}");
            if chained {
                assert_eq!(super::super::dag_sched::Schedule::automatic(&spec, &reserved, true, true), super::super::dag_sched::Schedule::ChainPolishBurst, "{rows}");
            }
            let mut tight = reserved.clone();
            tight.scratch.bytes = 4096;
            assert!(chain_scratch_fits(&spec, &tight, tiles).is_err(), "{rows}");
        }
    }

    #[test]
    fn refuses_when_command_pool_is_exceeded() {
        let mut req = synthetic_nano_req(8192, 1);
        req.cards[0].command_pool_bytes = 8 * MIB;
        let err = plan_placement(&req).unwrap_err();
        assert!(direct_hbm::is_no_room(&err), "{err}");
        assert!(err.contains("command pool"), "{err}");
    }

    #[test]
    fn fullfp8_stage_balance_rebalances_flash_4hpu_and_fits_1m_bf16_and_fp8_kv_arenas() {
        use crate::engine::nemochonk::cards::stage_loader::StageArenaPlan;
        use crate::engine::nemochonk::spec::{
            fullfp8_stage_summary, IndexerCacheFormat, KvCacheFormat,
        };

        let flash = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();
        let make_cards = || -> Vec<CardBudget> {
            parse_pci_list("43:00.0,44:00.0,19:00.0,1a:00.0")
                .unwrap()
                .into_iter()
                .map(CardBudget::test_hl225)
                .collect()
        };
        let fp8_groups = StageFormats::resolve(
            &flash,
            FormatVars {
                fp8: Some("1"),
                dense: Some("fp8"),
                draft_head: Some("groups"),
                ..FormatVars::default()
            },
        )
        .unwrap();
        let fp8_full_head = StageFormats::resolve(
            &flash,
            FormatVars {
                fp8: Some("1"),
                draft_head: Some("full-fp8"),
                dense: Some("fp8"),
                ..FormatVars::default()
            },
        )
        .unwrap();
        let fp8_shortlist = StageFormats::resolve(
            &flash,
            FormatVars {
                fp8: Some("1"),
                dense: Some("fp8"),
                draft_head: Some("65536"),
                ..FormatVars::default()
            },
        )
        .unwrap();

        // 1. Default balance keeps exact baseline cut (0..14, 14..27, 27..40, 40..52).
        let opts_1m_1l = SpecPlacementOpts {
            state: flash
                .default_state_opts(1_048_576, 1)
                .with_cache_formats(Some(KvCacheFormat::Bf16), Some(IndexerCacheFormat::Fp8Group128)),
            max_step_rows: 4,
            tile_rows: 1024,
            prefix_slots: 1,
            include_vision: true,
            include_mtp: true,
            kernel_code_bytes_per_card: 16 * MIB,
            border_buffers: 2,
        };
        let default_plan = plan_placement(
            &PlacementRequest::from_spec_with_formats(
                &flash,
                opts_1m_1l,
                make_cards(),
                &StageFormats { balance: StageBalance::Blocks, ..fp8_groups },
            )
            .unwrap(),
        )
        .unwrap();
        let cuts = |p: &PlacementPlan| -> Vec<(usize, usize)> {
            p.stages.iter().map(|s| (s.block_start, s.block_end)).collect()
        };
        assert_eq!(cuts(&default_plan), vec![(0, 14), (14, 27), (27, 40), (40, 52)]);

        // 2. FullFp8 balance shifts trunk blocks off Stage 3 and strictly lowers worst-case
        //    stage decode reads across BOTH BF16 KV and FP8 KV at 1M context (1 and 4 lanes),
        //    building verified StageArenaPlans on every stage with >= 1 MoE block per stage.
        let routed_f4 = expected_unique_routed_factor(&flash.moe, 4);
        let groups_head_b =
            draft_head_read_bytes(&fp8_groups.draft_head, flash.dim, flash.vocab_size, 0);
        let default_max_reads = default_plan
            .stages
            .iter()
            .map(|s| {
                fullfp8_stage_summary(
                    &flash,
                    s.block_start,
                    s.block_end,
                    s.has_final_head,
                    s.has_drafter,
                    groups_head_b,
                )
                .unwrap()
                .total_cycle_bytes(routed_f4)
                .unwrap()
            })
            .max()
            .unwrap();

        for (kv_fmt, kv_label) in [
            (KvCacheFormat::Bf16, "bf16-kv"),
            (KvCacheFormat::Fp8Group128F32Scale, "fp8-kv"),
        ] {
            for lanes in [1u64, 4u64] {
                for (fmt_label, fmt) in [
                    ("fp8-groups", &fp8_groups),
                    ("fp8-shortlist", &fp8_shortlist),
                    ("fp8-fullhead", &fp8_full_head),
                    ("bf16-head", &StageFormats::BF16),
                ] {
                    let state = flash
                        .default_state_opts(1_048_576, lanes)
                        .with_cache_formats(Some(kv_fmt), Some(IndexerCacheFormat::Fp8Group128));
                    let opts = SpecPlacementOpts {
                        state,
                        max_step_rows: 4,
                        tile_rows: 1024,
                        prefix_slots: 1,
                        include_vision: true,
                        include_mtp: true,
                        kernel_code_bytes_per_card: 16 * MIB,
                        border_buffers: 2,
                    };
                    let plan = plan_placement(
                        &PlacementRequest::from_spec_with_formats(
                            &flash,
                            opts,
                            make_cards(),
                            &StageFormats { balance: StageBalance::FullFp8, ..*fmt },
                        )
                        .unwrap(),
                    )
                    .unwrap_or_else(|e| panic!("Flash 1M {kv_label} {lanes}L {fmt_label}: {e}"));

                    assert_eq!(plan.stages.len(), 4);
                    assert_eq!(plan.stages[0].block_start, 0);
                    assert_eq!(plan.stages[3].block_end, 52);
                    for w in plan.stages.windows(2) {
                        assert_eq!(w[0].block_end, w[1].block_start);
                    }
                    // Stage 3 strictly sheds trunk blocks relative to default (12 blocks) and
                    // keeps >= 1 MoE block so GAUDIUM_NEMO_STAGE_ORDER=time never sees 0 experts.
                    assert!(
                        plan.stages[3].block_count() < 12,
                        "expected Stage 3 to shed blocks in {kv_label} {lanes}L {fmt_label}, got {:?}",
                        cuts(&plan)
                    );
                    for s in &plan.stages {
                        assert!(s.fits(), "stage {} overflow in {kv_label} {lanes}L {fmt_label}:\n{plan}", s.rank);
                        let moe_cnt = flash.blocks[s.block_start..s.block_end]
                            .iter()
                            .filter(|b| b.kind.has_moe())
                            .count();
                        assert!(
                            moe_cnt >= 1,
                            "stage {} has 0 MoE blocks in {kv_label} {lanes}L {fmt_label}: {:?}",
                            s.rank,
                            cuts(&plan)
                        );
                        let arena = StageArenaPlan::plan_with_formats(
                            &flash, &plan, s, state, 1024, 2, 4, fmt,
                        )
                        .unwrap_or_else(|e| {
                            panic!("StageArenaPlan failed on stage {} ({kv_label} {lanes}L {fmt_label}): {e}", s.rank)
                        });
                        assert!(
                            arena.total_hbm_bytes <= s.usable_hbm_bytes - s.session_reserve_bytes,
                            "arena overflow on stage {} ({kv_label} {lanes}L {fmt_label})",
                            s.rank
                        );
                    }

                    if fmt_label == "fp8-groups" {
                        let bal_reads: Vec<u64> = plan
                            .stages
                            .iter()
                            .map(|s| {
                                fullfp8_stage_summary(
                                    &flash,
                                    s.block_start,
                                    s.block_end,
                                    s.has_final_head,
                                    s.has_drafter,
                                    groups_head_b,
                                )
                                .unwrap()
                                .total_cycle_bytes(routed_f4)
                                .unwrap()
                            })
                            .collect();
                        let max_bal = *bal_reads.iter().max().unwrap();
                        let min_bal = *bal_reads.iter().min().unwrap();
                        assert!(
                            max_bal < default_max_reads,
                            "{kv_label} {lanes}L: balanced max {max_bal} not < default {default_max_reads}"
                        );
                        if lanes == 1 || kv_fmt == KvCacheFormat::Fp8Group128F32Scale {
                            // >= 20% bottleneck reduction and <= 10% stage spread across all 4 cards.
                            assert!(
                                max_bal * 100 <= default_max_reads * 80,
                                "{kv_label} {lanes}L: expected >=20% Stage-3 reduction (got {max_bal} vs {default_max_reads})"
                            );
                            assert!(
                                max_bal * 100 <= min_bal * 110,
                                "{kv_label} {lanes}L: stages still imbalanced ({bal_reads:?}, cuts={:?})",
                                cuts(&plan)
                            );
                        }
                    }
                }
            }
        }

        // 3. K=0 (no MTP) also balances Flash-422B cleanly and fits 1M context.
        let opts_k0 = SpecPlacementOpts {
            state: flash
                .default_state_opts(1_048_576, 1)
                .with_cache_formats(Some(KvCacheFormat::Bf16), Some(IndexerCacheFormat::Fp8Group128)),
            max_step_rows: 1,
            tile_rows: 1024,
            prefix_slots: 1,
            include_vision: true,
            include_mtp: false,
            kernel_code_bytes_per_card: 16 * MIB,
            border_buffers: 2,
        };
        let k0_plan = plan_placement(
            &PlacementRequest::from_spec_with_formats(
                &flash,
                opts_k0,
                make_cards(),
                &StageFormats { balance: StageBalance::FullFp8, ..fp8_groups },
            )
            .unwrap(),
        )
        .unwrap();
        assert!(k0_plan.stages[3].block_count() < 12);
        for s in &k0_plan.stages {
            assert!(s.fits());
        }

        // 4. Single-card Nano-95B places 0..40 cleanly at 1M context under FullFp8 (BF16 & FP8 KV).
        let nano = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        let nano_pci = parse_pci_list("43:00.0").unwrap();
        for kv_fmt in [KvCacheFormat::Bf16, KvCacheFormat::Fp8Group128F32Scale] {
            let state = nano
                .default_state_opts(1_048_576, 1)
                .with_cache_formats(Some(kv_fmt), Some(IndexerCacheFormat::Fp8Group128));
            let nano_plan = plan_placement(
                &PlacementRequest::from_spec_with_formats(
                    &nano,
                    SpecPlacementOpts {
                        state,
                        max_step_rows: 4,
                        tile_rows: 1024,
                        prefix_slots: 1,
                        include_vision: true,
                        include_mtp: true,
                        kernel_code_bytes_per_card: 16 * MIB,
                        border_buffers: 2,
                    },
                    vec![CardBudget::test_hl225(nano_pci[0].clone())],
                    &StageFormats { balance: StageBalance::FullFp8, ..fp8_groups },
                )
                .unwrap(),
            )
            .unwrap();
            assert_eq!(cuts(&nano_plan), vec![(0, 40)]);
            let arena = StageArenaPlan::plan_with_formats(
                &nano,
                &nano_plan,
                &nano_plan.stages[0],
                state,
                1024,
                2,
                4,
                &fp8_groups,
            )
            .unwrap();
            assert!(
                arena.total_hbm_bytes
                    <= nano_plan.stages[0].usable_hbm_bytes
                        - nano_plan.stages[0].session_reserve_bytes
            );
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn four_card_flash_single_lane_wide_chains_4096_and_checks_real_border_rows_scratch() {
        use crate::engine::nemochonk::cards::{
            prefill_cache::pool_pages,
            stage_loader::{FormatSettings, StageArenaPlan},
        };
        use crate::engine::step_opts::DraftHead;

        let flash = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();
        let settings = FormatSettings::default()
            .with_draft_head(Some(DraftHead::Fp8), flash.vocab_size)
            .unwrap();
        let formats = StageFormats::of_load(
            &flash,
            crate::engine::fp8_graph::WeightPrecision::HybridMoeFp8,
            settings,
        )
        .unwrap()
        .0;
        let cards: Vec<CardBudget> = parse_pci_list("01:00.0,02:00.0,03:00.0,04:00.0")
            .unwrap()
            .into_iter()
            .map(CardBudget::test_hl225)
            .collect();
        let wide = TileOptions {
            split: MixerSplit::Loop,
            slot_h: 64,
            pool_pin: true,
            pool_pages: pool_pages(96 << 20),
            ..TileOptions::default()
        };
        let opts = SpecPlacementOpts {
            state: flash.default_state_opts(262_144, 1),
            max_step_rows: 8,
            tile_rows: 4_096,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: true,
            kernel_code_bytes_per_card: 16 * MIB,
            border_buffers: 1,
        };

        // 1. 4-card Flash single-lane in the admitted `#1245` wide route (`flash_single_wide = true`)
        // reserves 4,096-row chained scratch and activates `ChainPolishBurst` across all 4 stages,
        // while `flash_single_wide = false` (inherited wide patches on disabled MTP even with 8+
        // lookup verify rows, GAUDIUM_NEMO_WIDE_COMMANDS=0 opt-out, or explicit fixed width) keeps
        // unchained 4,096-row scratch and `auto_order_layout == false` across all 4 ranks.
        let plan = plan_direct_for_flash_wide(&flash, opts, cards.clone(), None, 0, &formats, wide, true).unwrap();
        let uneligible_plan =
            plan_direct_for_flash_wide(&flash, StagePlacementLookup::with_12_rows(opts), cards.clone(), None, 0, &formats, wide, false)
                .unwrap();
        assert_eq!(plan.stages.len(), 4);
        for (s, u) in plan.stages.iter().zip(&uneligible_plan.stages) {
            assert!(
                s.scratch_bytes > u.scratch_bytes,
                "rank {}: flash_single_wide=true must reserve chained 4K scratch while flash_single_wide=false (even with 12 step rows) stays unchained",
                s.rank
            );
            let arena = StageArenaPlan::plan_with_formats(
                &flash,
                &plan,
                &arena_budget(s, 0).unwrap(),
                opts.state,
                4_096,
                1,
                opts.max_step_rows,
                &formats,
            )
            .unwrap()
            .with_flash_single_wide(true);
            assert!(auto_order_layout(&flash, &arena, wide), "rank {}", s.rank);
            chain_scratch_fits(&flash, &arena, wide).unwrap();
            assert_eq!(
                super::super::dag_sched::Schedule::automatic(&flash, &arena, true, true),
                super::super::dag_sched::Schedule::ChainPolishBurst
            );

            let uneligible_arena = StageArenaPlan::plan_with_formats(
                &flash,
                &uneligible_plan,
                &arena_budget(u, 0).unwrap(),
                opts.state,
                4_096,
                2,
                12,
                &formats,
            )
            .unwrap();
            assert!(!uneligible_arena.flash_single_wide);
            assert!(!auto_order_layout(&flash, &uneligible_arena, wide), "rank {}", u.rank);
            assert!(
                chain_scratch_fits(&flash, &uneligible_arena, wide).is_err(),
                "rank {}: inherited wide profile without flash_single_wide must not reserve or pass 4K chain scratch",
                u.rank
            );
            let multi_lane = StageArenaPlan { lanes: 2, ..arena };
            assert!(!auto_order_layout(&flash, &multi_lane, wide));
        }

        struct StagePlacementLookup;
        impl StagePlacementLookup {
            fn with_12_rows(opts: SpecPlacementOpts) -> SpecPlacementOpts {
                SpecPlacementOpts { max_step_rows: 12, ..opts }
            }
        }

        // 2. Real `arena.border_rows` check: an unchained 4,096-row common-area arena must be
        // rejected by `chain_scratch_fits` instead of clamping `rows` down to `auto_chain_rows` (1,024)!
        let common = TileOptions {
            slot_h: 64,
            ..TileOptions::default()
        };
        let unchained_req = direct_request(&flash, opts, cards, 0, &formats, common, false).unwrap();
        let unchained_plan = super::super::stage_loader::compact::place(
            &flash,
            &unchained_req,
            opts.state,
            &formats,
            None,
            0,
        )
        .unwrap();
        let unchained_arena = StageArenaPlan::plan_with_formats(
            &flash,
            &unchained_plan,
            &arena_budget(&unchained_plan.stages[0], 0).unwrap(),
            opts.state,
            4_096,
            1,
            opts.max_step_rows,
            &formats,
        )
        .unwrap();
        assert!(!auto_order_layout(&flash, &unchained_arena, common));
        assert!(
            chain_scratch_fits(&flash, &unchained_arena, common).is_err(),
            "unchained 4,096-row arena must fail real border_rows chain scratch check"
        );
    }
}
