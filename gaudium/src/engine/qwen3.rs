//! Intel Gaudi 2 execution engine for Qwen3 & Qwen3.5/3.8 dense models
//! (`Qwen3-8B` BF16 full-attention AND `Qwen3.8-27B` BF16 hybrid Gated DeltaNet + full-attention).
//!
//! Architecture ("Verified Core, Rust Shell"):
//! - All HBM capacity checks & 5-category accounting go through `core::hbm` (`HbmLedgerGuard`) and
//!   `AllocGuard` (zero dynamic device allocation after sealing).
//! - All context/token admission and remaining-budget bounds go through `core::budget::SequenceBudget`.
//! - All channel lane permutations (`W_v`, `qn_w`, `kn_w`, `conv_w`, `norm_w`) use Bend-verified
//!   `verified::lane128` / `verified::lane256`.
//! - All Synapse graphs are constructed via `GraphBuilder` (100% fingerprint coverage, normalized
//!   TPC-C ELF hashing, immediate `synGraphDestroy`, pre-validated zero-alloc `PreparedLaunch`).
//!
//! Execution design:
//! - **Prefill**: generic single-layer recipes (`attn_layer` and `linear_layer`, `T <= MAX_PREFILL_TILE`)
//!   reused across all layers by binding per-layer weights, KV caches, and ping-pong GDN states,
//!   followed by a shared `T = 1` readout recipe bound directly to the last prompt token's hidden row.
//! - **Decode**: one monolithic `n_layers`-deep step recipe (`T = 1`) with fused
//!   `gaudium_fused_add_norm` and ping-pong `PreparedLaunch`es (`[parity 0, parity 1]`) —
//!   **one `synLaunch` per token** with zero per-step allocations or state copies.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use crate::engine::direct_gdn;
use crate::engine::rope;
use crate::kernels::KernelEnv;
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::safetensors::SafetensorsStore;
use crate::synapse::ffi::{SynDataType, SynapseApi};
use crate::synapse::graph::{CompiledRecipe, GraphBuilder, TensorId};
use crate::synapse::ops::u32_params;
use crate::synapse::recipe_cache::RecipeCache;
use crate::verified::{align_up, HbmCat};

pub mod prefill;
// prefix reuse across requests: kept positions, their device slots
pub use crate::engine::shared::prefix_cache;
// prefix reuse from host memory: what is copied between the device and the store, and when
#[path = "host_tier.rs"]
pub mod host_tier;
// prefix parking: displaced prompts kept in device memory beside the one lane
#[path = "park_tier.rs"]
pub mod park_tier;
// [kv8] FP8 K/V caches of the trunk's attention
#[path = "kv8.rs"]
pub mod kv8;
mod vision_hooks;

pub use crate::engine::shared::kv::KV_CHUNK;

/// The chunk count of the recipe a step takes that reaches `rows` cache rows, in a context of
/// `max_chunks` chunks: the chunks the rows need, past 64 of them rounded up to a count the
/// context has recipes for (`core::chunks`).
pub(crate) fn chunks_for(rows: u64, max_chunks: u64) -> u64 {
    crate::core::chunks::recipe_chunks(rows.div_ceil(KV_CHUNK), max_chunks)
}

pub(crate) use crate::engine::shared::direct_context::{direct_context_pages, direct_context_supported, DIRECT_COMPACT_PAGES, DIRECT_LONG_CTX, DIRECT_REACH};

/// Maximum prefill tile width pre-planned into the activation scratch arena.
pub const MAX_PREFILL_TILE: u64 = prefill::TILE_MAX;

/// The prefill tile at row `pos` with `left` prompt rows to go, as the prefill runs it: the
/// prompt rows it takes, its width and the KV chunks its attention reads, by the rule every
/// family shares (`prefill_shapes::ladder_tile`): a full tile, or the prompt's last rows padded
/// up the ladder (split into smaller ladder tiles at the context's end); `pad == false` (see
/// [`q3_tile_pads`]) runs the last rows unpadded. A prefix reuse resumes on a tile boundary, so a
/// prompt's tiles are the ones from row 0.
///
/// The padded rows are computed past the prompt's end and nothing reads them: each attention
/// layer's K / V rows there are written again by the decode step of their position before any
/// read (and a causal row never reads a later one); a DeltaNet layer's kernels stop at the
/// tile's valid rows (`pf_rows`) in both forms (plain and chunked MME), so its states take the
/// prompt's rows only; the routed experts
/// count and stage the prompt's rows only; the head reads the last prompt row.
pub(crate) fn q3_tile_at(
    pos: u64,
    left: u64,
    tile: u64,
    max_ctx: u64,
    max_chunks: u64,
    pad: bool,
) -> (u64, u64, u64) {
    let (rows, t) =
        crate::engine::prefill_shapes::ladder_tile(left, tile, max_ctx.saturating_sub(pos), pad);
    (rows, t, chunks_for(pos + t, max_chunks))
}

/// Whether a load's prefill pads its last tiles up the ladder: not under calibration, whose
/// statistics take every row of a tile. Both DeltaNet forms stop at a tile's valid rows (the
/// plain form's prep and recurrence, the chunked MME form's prep and gate), so a padded row
/// reaches no recurrent or conv state.
// TODO(rusty-bends-overhaul): pads only if no recurrent layer of the load runs a kernel that
// takes rows past the tile's valid rows into its state.
pub(crate) fn q3_tile_pads(calibrating: bool) -> bool {
    !calibrating
}

/// Every `(tile width, chunks)` a prefill of a prompt of up to `max_ctx` rows runs.
pub(crate) fn q3_tile_keys(
    max_ctx: u64,
    tile: u64,
    max_chunks: u64,
    pad: bool,
) -> std::collections::BTreeSet<(u64, u64)> {
    crate::engine::prefill_shapes::every_prompt(
        max_ctx,
        crate::engine::prefill_shapes::Starts::Zero { cap: tile },
        |pos, left| {
            let (rows, t, nch) = q3_tile_at(pos, left, tile, max_ctx, max_chunks, pad);
            (rows, (t, nch))
        },
    )
}

/// The widths below the full tile whose recipes a load takes from the cache at its first chunk
/// count (`--build-cache` compiles them): the narrower widths of `keys` with padding, every row
/// count 1 .. tile-1 without.
pub(crate) fn q3_tail_widths(
    keys: &std::collections::BTreeSet<(u64, u64)>,
    tile: u64,
    pads: bool,
) -> Vec<u64> {
    if pads {
        let w: std::collections::BTreeSet<u64> =
            keys.iter().map(|k| k.0).filter(|&t| t < tile).collect();
        w.into_iter().collect()
    } else {
        (1..tile).collect()
    }
}

/// The attention recipes of narrower tiles at later chunk counts that `--build-cache` compiles:
/// with padding every such key a prompt runs; without it the last chunk count of each width (the
/// largest workspace one can need; the ones between are compiled on first use).
// TODO(rusty-bends-overhaul): with pads, every (width, chunks) a prefill launches is the full
// tile (built at every chunk count by `settle`), a tail width at chunk 1, or in this set.
pub(crate) fn q3_later_attn_keys(
    keys: &std::collections::BTreeSet<(u64, u64)>,
    tile: u64,
    max_chunks: u64,
    pads: bool,
    tails: &[u64],
) -> Vec<(u64, u64)> {
    if max_chunks <= 1 {
        return Vec::new();
    }
    if pads {
        keys.iter()
            .copied()
            .filter(|&(t, nch)| t < tile && nch > 1)
            .collect()
    } else {
        tails.iter().map(|&t| (t, max_chunks)).collect()
    }
}

/// Minimum pre-planned shared workspace bytes so lazily compiled remainder tiles never need HBM allocs.
pub(crate) const MIN_SHARED_WORKSPACE_BYTES: u64 = 256 * 1024 * 1024;

pub use crate::engine::shared::config::Qwen3Config;
pub use crate::engine::shared::gen_params::Qwen3GenParams;
pub use crate::engine::shared::gen_report::Qwen3GenReport;
pub use crate::engine::shared::moe_cache_tier::MoeCacheTier;

pub use crate::engine::shared::fork_record::ForkRecord;

#[path = "qwen3_samp.rs"]
pub(crate) mod samp_rt;
// step taps: what the features on the NIC cores and the capture read of a decode step
#[path = "qwen3_insight.rs"]
mod ins_rt;

/// The step-tap description of a model this engine serves (`engine::insight::TapModel`): what
/// the features on the NIC cores and the capture read of its decode steps.
pub fn tap_model(spec: &ModelSpec, kv_dtype: crate::core::kv_cache::KvDtype) -> crate::engine::insight::TapModel {
    ins_rt::tap_model(spec, kv_dtype)
}
#[path = "spec.rs"]
pub mod spec;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod direct;
#[cfg(all(feature = "rapid-family", target_os = "linux", target_arch = "x86_64"))]
pub(crate) use direct::rapid;
// [moe hook] routed-form prefill: the routed-experts recipe of a tile
#[path = "moe_rt.rs"]
mod moe_rt;
/// The weight store of a load: the checkpoint directory's safetensors, or a GGUF model's tensors
/// under the checkpoint names (`gguf::qwen35::open_store`). Check an explicitly requested MTP
/// head before any device time, including when the config still declares a removed head.
pub(crate) fn open_weights(
    model: &std::path::Path,
    sc: Option<&spec::SpecConfig>,
    verbose: bool,
) -> Result<SafetensorsStore, String> {
    if !crate::gguf::looks_like_gguf(model) {
        let store = SafetensorsStore::open(model).map_err(|e| format!("open safetensors: {e}"))?;
        if sc.is_some_and(|sc| matches!(sc.method, spec::SpecMethod::Mtp { .. })) {
            spec::mtp::check_head(|name| store.find(name).is_some())?;
        }
        return Ok(store);
    }
    let g = crate::gguf::Gguf::open(model).map_err(|e| format!("open GGUF: {e}"))?;
    if crate::gguf::qwen3::is_family(&g) {
        drop(g);
        if sc.is_some_and(|sc| matches!(sc.method, spec::SpecMethod::Mtp { .. })) {
            return Err(format!(
                "--spec mtp: {} is a dense qwen3 GGUF with no MTP block",
                model.display()
            ));
        }
        return crate::gguf::qwen3::open_store(model, verbose);
    }
    drop(g);
    let (store, head) = crate::gguf::qwen35::open_store(model, verbose)?;
    if sc.is_some_and(|sc| matches!(sc.method, spec::SpecMethod::Mtp { .. }))
        && !crate::verified::qgm_has_head(head)
    {
        return Err(format!(
            "--spec mtp: {} carries no MTP block and no matching mtp*.gguf file lies beside it",
            model.display()
        ));
    }
    Ok(store)
}

/// [lanes] The lanes a load of `cfg` serves: the lanes asked for when this engine and its drafter
/// have batched steps for them (the verified choice the server makes too), else one. A
/// calibration load (of the FP8 weights' activation sites, or of the K/V caches) has one lane.
/// (The drafters with batched speculative steps: DSpine, DFlash2 and an MTP chain, with the
/// checkpoint or the replay form of the verify rows.)
/// The load and the off-card cache build both ask here, so they plan for the same streams.
pub(crate) fn served_lanes(cfg: &Qwen3Config, spec: &ModelSpec) -> u64 {
    let lane_drafter = crate::engine::lane_drafter(
        cfg.spec.as_ref().map(|sc| sc.method.lane_kind()),
        crate::engine::lane_verify(&cfg.step, cfg.lanes),
    );
    let lanes_ok = crate::verified::ln_lanes_ok(
        crate::engine::lanes_supported(
            spec,
            crate::engine::MoeLanes {
                asked: cfg.moe_lanes,
                routed: cfg.moe_routed || spec.moe_routed,
                cached: cfg.moe_cache_mb > 0,
                cache_batches: crate::engine::moe_pack::tier_batches(
                    spec,
                    cfg.moe_cache_tier,
                    cfg.moe_cache_mb,
                ),
                ..crate::engine::MoeLanes::default()
            },
            lane_drafter,
        ),
        lane_drafter,
        cfg.fp8_calibrate || cfg.kv_calibrate,
    );
    crate::verified::ln_served_lanes(cfg.lanes, crate::engine::MAX_LANES, lanes_ok)
}

/// [moe] Name of the one region that holds the gate blocks of every spilled layer.
pub(crate) const MOE_GATE_REGION: &str = "moe_gate_region";

/// [moe] How a load keeps its routed experts under `--moe-cache-mb` (`engine/moe_pack.rs`): an
/// empty plan when no cap is set or every expert fits under it. The plan depends on the flags
/// and the model alone (not on the host's free memory), so the off-card cache build makes the
/// same graphs; the host memory is admitted when the load maps the store.
fn moe_cache_plan(
    cfg: &Qwen3Config,
    spec: &ModelSpec,
    n_lanes: usize,
) -> Result<crate::engine::moe_pack::CachePlan, String> {
    if cfg.moe_cache_mb == 0 || spec.autoround.is_some() {
        return Ok(Default::default());
    }
    if !(spec.is_moe() && spec.moe_routed) {
        return Err("--moe-cache-mb caps the routed form's expert tensors: give --moe-form routed".into());
    }
    // the widest pass of a trunk layer: one row, or a verify launch of the widest draft
    let rows = cfg
        .spec
        .as_ref()
        .map_or(1, |sc| sc.draft_k.iter().copied().max().unwrap_or(0) + 1);
    crate::engine::moe_pack::CachePlan::new(cfg, spec, rows, n_lanes)
}

/// [moe] Verified mixed-precision AutoRound plan (`engine/moe_autoround.rs`) when the checkpoint
/// declares AutoRound/GPTQ sub-4-bit routed experts. Respects `--moe-cache-mb` as the HBM budget
/// cap (using leftover room for hot BF16 expert slots when `--moe-cache-tier` is `auto` or `hot`).
fn moe_autoround_plan(
    cfg: &Qwen3Config,
    spec: &ModelSpec,
    n_lanes: usize,
) -> Result<Option<crate::engine::moe_autoround::ArPlan>, String> {
    if spec.autoround.is_none() || !spec.is_moe() {
        return Ok(None);
    }
    if !spec.moe_routed {
        return Err("AutoRound mixed-precision MoE experts require routed form".into());
    }
    let rows = cfg
        .spec
        .as_ref()
        .map_or(1, |sc| sc.draft_k.iter().copied().max().unwrap_or(0) + 1);
    let pass_rows = crate::verified::mp_batched_pass(n_lanes as u64, rows)
        .ok_or_else(|| "moe autoround: batched pass rows overflow".to_string())?;
    let budget = cfg.moe_cache_mb.saturating_mul(1 << 20);
    let allow_hot = cfg.moe_cache_mb > 0
        && matches!(cfg.moe_cache_tier, MoeCacheTier::Auto | MoeCacheTier::Hot);
    crate::engine::moe_autoround::ArPlan::build(spec, budget, pass_rows, allow_hot)
}

// [moe hook] recipe pre-compilation without the card
#[path = "qwen3_build_cache.rs"]
mod build_cache_rt;
pub use build_cache_rt::build_cache;
#[path = "qwen3_halfprobe.rs"]
mod halfprobe;
// [lanes] several requests at once, batched steps (`--parallel`)
#[path = "qwen3_lanes.rs"]
pub mod lanes_rt;

/// Required kernel ELFs for plain Qwen3 (`DH=128, NKV=8, GQ=4`).
const QWEN3_G8Q4_ELFS: &[&str] = &[
    "GAUDIUM_A128PREP_G8Q4_ELF",
    "GAUDIUM_A128POST_G8Q4_ELF",
    "GAUDIUM_A128COMB_ELF",
    "GAUDIUM_ASOFTC_ELF",
    "GAUDIUM_ANORMP_ELF",
];

/// Required kernel ELFs for hybrid Qwen3.5/3.8 dense (`DH=256, NKV=4, GQ=6, HK=16, HV=48`).
const QWEN35_27B_ELFS: &[&str] = &[
    "GAUDIUM_APREP_ELF",
    "GAUDIUM_APOSTF_ELF",
    "GAUDIUM_APOSTF_FP8_ELF",
    "GAUDIUM_ACOMB_ELF",
    "GAUDIUM_ASOFTC_ELF",
    "GAUDIUM_ANORM_ELF",
    "GAUDIUM_ANORM_FP8_ELF",
    "GAUDIUM_ANORM_FP8Y_ELF",
    "GAUDIUM_PREPS_ELF",
    "GAUDIUM_PREPSD_ELF",
    "GAUDIUM_GATE_ELF",
    "GAUDIUM_GDNS_ELF",
    "GAUDIUM_POST_ELF",
    "GAUDIUM_POSTD_ELF",
    "GAUDIUM_POSTD_FP8_ELF",
];

// ============================================================================
// Pure Graph Builders (host-testable without HPU hardware)
// ============================================================================

/// Helper: plain `Qwen3RMSNorm` (`!norm_plus1`) or zero-centered (`norm_plus1`) using Synapse built-ins.
fn add_rmsnorm(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    w_name: &str,
    y_name: &str,
    t: u64,
) -> TensorId {
    let hid = spec.hidden;
    let eps = spec.rms_eps as f32;
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[hid]);
    let y_persist = !gb.fp8_weights() || spec.is_moe() || y_name == "h_final";
    let y = if y_persist {
        gb.add_persistent_tensor(y_name, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(y_name, SynDataType::Bf16, &[hid, t])
    };
    let ir = gb.add_intermediate(format!("{y_name}_ir"), SynDataType::Float, &[1, t]);
    if spec.norm_plus1 {
        gb.op_rms_norm_bf16(format!("{y_name}_norm"), x, w, y, ir, eps, true);
    } else {
        let ones = gb.get_or_add_persistent_tensor("norm_ones", SynDataType::Bf16, &[hid]);
        let yn = gb.add_intermediate(format!("{y_name}_n"), SynDataType::Bf16, &[hid, t]);
        gb.op_rms_norm_bf16(format!("{y_name}_norm"), x, ones, yn, ir, eps, false);
        let w2 = gb.add_intermediate(format!("{y_name}_w2"), SynDataType::Bf16, &[hid, 1]);
        gb.op_reshape(format!("{y_name}_wrs"), w, w2);
        gb.op_mult_bf16(format!("{y_name}_wmul"), yn, w2, y);
    }
    y
}

/// Helper: fused residual add + RMSNorm (`gaudium_fused_add_norm`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_fused_add_norm(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    a: TensorId,
    b: TensorId,
    w_name: &str,
    sum_name: &str,
    y_name: &str,
    t: u64,
) -> (TensorId, TensorId) {
    add_fused_add_norm_as(gb, spec, a, b, w_name, sum_name, y_name, t, true, true)
}

#[allow(clippy::too_many_arguments)]
fn add_fused_add_norm_as(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    a: TensorId,
    b: TensorId,
    w_name: &str,
    sum_name: &str,
    y_name: &str,
    t: u64,
    sum_persist: bool,
    y_persist: bool,
) -> (TensorId, TensorId) {
    let hid = spec.hidden;
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[hid]);
    let sum = if sum_persist {
        gb.add_persistent_tensor(sum_name, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(sum_name, SynDataType::Bf16, &[hid, t])
    };
    let y = if y_persist {
        gb.add_persistent_tensor(y_name, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(y_name, SynDataType::Bf16, &[hid, t])
    };
    let params = if spec.norm_plus1 {
        u32_params(&[t as u32])
    } else {
        u32_params(&[t as u32, 1u32])
    };
    gb.add_node(
        "gaudium_fused_add_norm",
        format!("{sum_name}_an"),
        &[a, b, w],
        &[sum, y],
        &params,
    );
    (sum, y)
}

/// Plans `gaudium_fused_add_norm_fp8` (unfused, 2-output FP8-only, or 3-output BF16+FP8).
pub(crate) fn plan_fp8_add_norm(
    gb: &GraphBuilder,
    spec: &ModelSpec,
    fused_anorm: bool,
    consumer_fp8: bool,
    needs_bf16_y: bool,
) -> crate::verified::Fp8AddNormPlan {
    crate::verified::fp8_add_norm_plan(
        gb.fp8_weights(),
        consumer_fp8,
        needs_bf16_y,
        fused_anorm && !spec.is_moe(),
        spec.norm_plus1,
        true,
        spec.hidden,
        256,
        6144,
    )
}

/// Whether the graph + model support `gaudium_gdn_post_fp8` (default 27B GDN shape, SiLU gate, FP8).
pub(crate) fn can_fuse_gdn_post_fp8(
    gb: &GraphBuilder,
    spec: &ModelSpec,
    spfx: &str,
    wpfx: &str,
) -> bool {
    let consumer_fp8 =
        spfx == wpfx && super::fp8_graph::is_fp8_matrix(&format!("{wpfx}W_o"));
    crate::verified::fp8_gdn_post_eligible(
        gb.fp8_weights(),
        consumer_fp8,
        spec.family == ModelFamily::Qwen35Dense && !spec.is_moe(),
        spec.gdn_k_heads,
        spec.gdn_v_heads,
        spec.gdn_k_dim,
        spec.gdn_v_dim,
        16,
        48,
        128,
        128,
        2,
    )
}

/// Whether the graph + model support `gaudium_attn_post_f32_fp8` (default 27B attention shape, FP8).
pub(crate) fn can_fuse_attn_post_fp8(
    gb: &GraphBuilder,
    spec: &ModelSpec,
    slot_count: usize,
    spfx: &str,
    wpfx: &str,
) -> bool {
    let consumer_fp8 = slot_count == 1
        && spfx == wpfx
        && super::fp8_graph::is_fp8_matrix(&format!("{wpfx}W_o"));
    crate::verified::fp8_attn_post_eligible(
        gb.fp8_weights(),
        consumer_fp8,
        !spec.is_moe(),
        spec.head_dim,
        spec.n_kv_heads,
        spec.n_heads,
        256,
        4,
        24,
    )
}

/// Fused residual add + RMSNorm + FP8 activation cast.
/// When `write_y` is true, writes both BF16 `y_site` (for BF16 consumers such as `W_ba`) and
/// FP8 `{y_site}_xq`, returning `(sum, y)`. When false, writes only `(sum, {y_site}_xq)` and
/// returns `(sum, y_xq)`.
#[allow(clippy::too_many_arguments)]
fn add_fused_add_norm_fp8(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    res: TensorId,
    w_name: &str,
    sum_name: &str,
    y_site: &str,
    t: u64,
    sum_persist: bool,
    write_y: bool,
) -> (TensorId, TensorId) {
    let hid = spec.hidden;
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[hid]);
    let cs = gb.get_or_add_persistent_tensor(format!("{y_site}_cs"), SynDataType::Float, &[1]);
    let sum = if sum_persist {
        gb.add_persistent_tensor(sum_name, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(sum_name, SynDataType::Bf16, &[hid, t])
    };
    let y_xq = gb.add_intermediate(format!("{y_site}_xq"), SynDataType::Fp8_143, &[hid, t]);
    let params = u32_params(&[t as u32]);
    if write_y {
        let y = gb.add_intermediate(y_site, SynDataType::Bf16, &[hid, t]);
        gb.add_node(
            "gaudium_fused_add_norm_fp8",
            format!("{sum_name}_an"),
            &[x, res, w, cs],
            &[sum, y, y_xq],
            &params,
        );
        (sum, y)
    } else {
        gb.add_node(
            "gaudium_fused_add_norm_fp8",
            format!("{sum_name}_an"),
            &[x, res, w, cs],
            &[sum, y_xq],
            &params,
        );
        (sum, y_xq)
    }
}

pub(crate) use crate::engine::shared::wave_graph::{add_linear_bf16, add_linear_bf16_interm};

/// Shared post-attention residual + norm + SwiGLU MLP + tail residual (+ optional fused next norm).
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_post_and_mlp(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    attn: TensorId,
    lpfx: &str,
    t: u64,
    fused_anorm: bool,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let keep_moe = spec.is_moe();
    let fp8 = gb.fp8_weights();
    gb.set_fp8_weights(fp8 && !spec.mlp_in_bf16(lpfx));
    let keep_cal = !gb.fp8_weights();
    let h2_consumer_fp8 = super::fp8_graph::is_fp8_matrix(&format!("{lpfx}W_gate"))
        && super::fp8_graph::is_fp8_matrix(&format!("{lpfx}W_up"));
    let h2_plan = plan_fp8_add_norm(gb, spec, fused_anorm, h2_consumer_fp8, spec.is_moe());

    let (x2, h2) = if crate::verified::fp8_anorm_is_fused(h2_plan) {
        add_fused_add_norm_fp8(
            gb,
            spec,
            x,
            attn,
            &format!("{lpfx}w_post"),
            &format!("{lpfx}x2"),
            &format!("{lpfx}h2"),
            t,
            false,
            crate::verified::fp8_anorm_writes_y(h2_plan),
        )
    } else if fused_anorm {
        add_fused_add_norm_as(
            gb,
            spec,
            x,
            attn,
            &format!("{lpfx}w_post"),
            &format!("{lpfx}x2"),
            &format!("{lpfx}h2"),
            t,
            keep_moe,
            keep_moe || keep_cal,
        )
    } else {
        let x2 = if keep_moe {
            gb.add_persistent_tensor(format!("{lpfx}x2"), SynDataType::Bf16, &[hid, t])
        } else {
            gb.add_intermediate(format!("{lpfx}x2"), SynDataType::Bf16, &[hid, t])
        };
        gb.op_add_bf16(format!("{lpfx}x2_add"), x, attn, x2);
        let h2 = add_rmsnorm(
            gb,
            spec,
            x2,
            &format!("{lpfx}w_post"),
            &format!("{lpfx}h2"),
            t,
        );
        (x2, h2)
    };
    gb.set_fp8_weights(fp8);

    append_mlp_body(gb, spec, x2, h2, lpfx, t, fused_anorm, wnext_norm)
}

/// Residual add `x + delta` fused with the next layer's (or final) RMSNorm, skipping the MLP/MoE
/// sub-block (used by `LayerSkipMode::LsAttnOnly` in layer-skip self-drafting).
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_residual_next_norm(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    delta: TensorId,
    lpfx: &str,
    t: u64,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let keep_cal = !gb.fp8_weights();
    if let Some((next_w, next_h)) = wnext_norm {
        let (next_consumer_fp8, next_needs_bf16_y) =
            match super::fp8_graph::split_layer_name(next_h) {
                Some((Some(l), "h")) => {
                    if spec.is_full_attention_layer(l) {
                        (
                            super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_qg"))
                                && super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_k"))
                                && super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_v")),
                            false,
                        )
                    } else {
                        (
                            super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_qkvz")),
                            true,
                        )
                    }
                }
                _ => (false, true),
            };
        let next_plan = plan_fp8_add_norm(gb, spec, true, next_consumer_fp8, next_needs_bf16_y);
        if crate::verified::fp8_anorm_is_fused(next_plan) {
            let (out, h_next) = add_fused_add_norm_fp8(
                gb,
                spec,
                x,
                delta,
                next_w,
                &format!("{lpfx}out"),
                next_h,
                t,
                true,
                crate::verified::fp8_anorm_writes_y(next_plan),
            );
            return (out, Some(h_next));
        }
        let (out, h_next) = add_fused_add_norm_as(
            gb,
            spec,
            x,
            delta,
            next_w,
            &format!("{lpfx}out"),
            next_h,
            t,
            true,
            keep_cal || next_h == "h_final",
        );
        return (out, Some(h_next));
    }
    let out = gb.add_persistent_tensor(format!("{lpfx}out"), SynDataType::Bf16, &[spec.hidden, t]);
    gb.op_add_bf16(format!("{lpfx}out_add"), x, delta, out);
    (out, None)
}

/// SwiGLU MLP (dense or MoE) + tail residual (+ optional fused next norm), starting from `(x2, h2)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_mlp_body(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x2: TensorId,
    h2: TensorId,
    lpfx: &str,
    t: u64,
    fused_anorm: bool,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let inter = spec.intermediate;
    // [moe hook] router + dense-masked wide MLP + layer tail replace the dense SwiGLU MLP
    if spec.is_moe() {
        return crate::engine::moe::append_moe_mlp(
            gb,
            spec,
            x2,
            h2,
            lpfx,
            t,
            fused_anorm,
            wnext_norm,
        );
    }

    // the next layer's norm below is in the precision of its own reader
    let fp8 = gb.fp8_weights();
    gb.set_fp8_weights(fp8 && !spec.mlp_in_bf16(lpfx));
    let keep_cal = !gb.fp8_weights();
    let gate = add_linear_bf16_interm(
        gb,
        h2,
        &format!("{lpfx}W_gate"),
        hid,
        inter,
        t,
        &format!("{lpfx}gate"),
    );
    let up = add_linear_bf16_interm(
        gb,
        h2,
        &format!("{lpfx}W_up"),
        hid,
        inter,
        t,
        &format!("{lpfx}up"),
    );
    let act = gb.add_intermediate(format!("{lpfx}act"), SynDataType::Bf16, &[inter, t]);
    gb.op_silu_bf16(format!("{lpfx}silu"), gate, act);
    let m = if keep_cal {
        gb.add_persistent_tensor(format!("{lpfx}m"), SynDataType::Bf16, &[inter, t])
    } else {
        gb.add_intermediate(format!("{lpfx}m"), SynDataType::Bf16, &[inter, t])
    };
    gb.op_mult_bf16(format!("{lpfx}mul"), act, up, m);

    let mo = add_linear_bf16_interm(
        gb,
        m,
        &format!("{lpfx}W_down"),
        inter,
        hid,
        t,
        &format!("{lpfx}mo"),
    );
    gb.set_fp8_weights(fp8);
    // DeepStack: the rows of an image are added to the layer's result, so they join its last addend
    let mo = match gb.take_deep_rows() {
        Some(name) => {
            let rows = gb.add_persistent_tensor(name, SynDataType::Bf16, &[hid, t]);
            let sum = gb.add_intermediate(format!("{lpfx}mo_deep"), SynDataType::Bf16, &[hid, t]);
            gb.op_add_bf16(format!("{lpfx}deep_add"), mo, rows, sum);
            sum
        }
        None => mo,
    };

    if let Some((next_w, next_h)) = wnext_norm {
        let (next_consumer_fp8, next_needs_bf16_y) =
            match super::fp8_graph::split_layer_name(next_h) {
                Some((Some(l), "h")) => {
                    if spec.is_full_attention_layer(l) {
                        (
                            super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_qg"))
                                && super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_k"))
                                && super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_v")),
                            false,
                        )
                    } else {
                        (
                            super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_qkvz")),
                            true,
                        )
                    }
                }
                _ => (false, true),
            };
        let next_plan =
            plan_fp8_add_norm(gb, spec, fused_anorm, next_consumer_fp8, next_needs_bf16_y);
        if crate::verified::fp8_anorm_is_fused(next_plan) {
            let (out, h_next) = add_fused_add_norm_fp8(
                gb,
                spec,
                x2,
                mo,
                next_w,
                &format!("{lpfx}out"),
                next_h,
                t,
                true,
                crate::verified::fp8_anorm_writes_y(next_plan),
            );
            return (out, Some(h_next));
        }
    }

    if fused_anorm {
        if let Some((next_w, next_h)) = wnext_norm {
            // `out` stays persistent for step taps (`L<l>_out`) and drafter taps; `h_final` stays
            // persistent for MTP chain consumers (`mtp::build_chain_step_graph_kd`, `head_scratch`),
            // while intermediate layers' `h_next` can be compiler-placed in FP8.
            let (out, h_next) = add_fused_add_norm_as(
                gb,
                spec,
                x2,
                mo,
                next_w,
                &format!("{lpfx}out"),
                next_h,
                t,
                true,
                keep_cal || next_h == "h_final",
            );
            return (out, Some(h_next));
        }
    }
    let out = gb.add_persistent_tensor(format!("{lpfx}out"), SynDataType::Bf16, &[hid, t]);
    gb.op_add_bf16(format!("{lpfx}out_add"), x2, mo, out);
    (out, None)
}

/// Appends one full-attention layer (`DH = 128` plain Qwen3 OR `DH = 256` gated Qwen3.5/3.8).
#[allow(clippy::too_many_arguments)]
fn append_attn_layer(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    cursor: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    lpfx: &str,
    t: u64,
    nch: u64,
    fused_anorm: bool,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let nh = spec.n_heads;
    let dh = spec.head_dim;
    gb.set_fp8_weights(spec.fp8_weights); // [fp8 hook]
    let (qg, k, v) = append_attn_proj(gb, spec, x, h_pre, lpfx, t);
    let core = append_attn_core(gb, spec, qg, k, v, cursor, rope_c, rope_s, lpfx, lpfx, t, nch);
    let attn = add_linear_bf16_interm(
        gb,
        core,
        &format!("{lpfx}W_o"),
        nh * dh,
        hid,
        t,
        &format!("{lpfx}attn"),
    );

    append_post_and_mlp(gb, spec, x, attn, lpfx, t, fused_anorm, wnext_norm)
}

/// The input norm (unless fused into the previous layer: `h_pre`) and the q / K / V projections
/// of a full-attention layer over `t` rows: `(qg {qg_dim, t}, k {kv_dim, t}, v {kv_dim, t})`.
pub(crate) fn append_attn_proj(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    lpfx: &str,
    t: u64,
) -> (TensorId, TensorId, TensorId) {
    let hid = spec.hidden;
    let qg_dim = spec.qg_dim();
    let kvd = spec.kv_dim();
    let h = match h_pre {
        Some(h_in) => h_in,
        None => add_rmsnorm(gb, spec, x, &format!("{lpfx}w_in"), &format!("{lpfx}h"), t),
    };

    let qg = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_qg"),
        hid,
        qg_dim,
        t,
        &format!("{lpfx}qg"),
    );
    let k = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_k"),
        hid,
        kvd,
        t,
        &format!("{lpfx}k"),
    );
    let v = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_v"),
        hid,
        kvd,
        t,
        &format!("{lpfx}v"),
    );
    (qg, k, v)
}

/// The attention core of a full-attention layer over `t` rows at `cursor`: q / K / V preparation
/// (K and V written into the cache), the chunked scores over `nch` chunks, softmax, PV, the
/// combine of the chunk partials and the output gate -> `core {nh * dh, t}`. `wpfx` names the
/// layer's weights; `spfx` the core's own tensors and nodes (the cache among them): the layer's
/// prefix for one stream, one prefix per lane in a batched step.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_attn_core(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    qg: TensorId,
    k: TensorId,
    v: TensorId,
    cursor: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
    nch: u64,
) -> TensorId {
    let slot = AttnSlot {
        qg,
        k,
        v,
        cursor,
        rope_c,
        rope_s,
        spfx: spfx.to_string(),
        t,
    };
    append_attn_core_slots(gb, spec, &[slot], wpfx, nch)
        .pop()
        .expect("one slot")
}

/// One slot of [`append_attn_core_slots`]: its rows' projections, its cursor, its decoder RoPE
/// tables, the prefix of its tensors (its lane's caches among them) and its row count.
pub(crate) struct AttnSlot {
    pub qg: TensorId,
    pub k: TensorId,
    pub v: TensorId,
    pub cursor: TensorId,
    pub rope_c: TensorId,
    pub rope_s: TensorId,
    pub spfx: String,
    pub t: u64,
}

/// The attention cores of several slots of one layer, each on its own rows, cursor and caches
/// (the kernels of [`append_attn_core`]), emitted stage by stage across the slots (every slot's
/// prep, then every slot's scores, softmax, PV, combine and gate) so that one slot's matrix
/// stage can run beside another's vector stage. One slot is [`append_attn_core`]'s graph.
/// Returns each slot's `core {nh * dh, t}`.
pub(crate) fn append_attn_core_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    slots: &[AttnSlot],
    wpfx: &str,
    nch: u64,
) -> Vec<TensorId> {
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = nh / nkv;
    let b = nkv * nch;

    let g_aprep = if dh == 128 {
        "gaudium_attn128_prep"
    } else {
        "gaudium_attn_prep"
    };
    let g_acomb = if dh == 128 {
        "gaudium_attn128_combine"
    } else {
        "gaudium_attn_combine"
    };
    let g_apost = if dh == 128 {
        "gaudium_attn128_post"
    } else {
        "gaudium_attn_post_f32"
    };

    let qn_w = gb.get_or_add_persistent_tensor(format!("{wpfx}qn_w"), SynDataType::Float, &[dh]);
    let kn_w = gb.get_or_add_persistent_tensor(format!("{wpfx}kn_w"), SynDataType::Float, &[dh]);
    // [kv8] the cache dtype of this layer (q block, caches and P) and its scale table (the
    // layer's, shared by every slot)
    let kv = kv8::AttnKv::of(gb, spec, wpfx);
    let g_acomb = kv.combine_guid(g_acomb);
    let mut st: Vec<(TensorId, TensorId, TensorId, Option<TensorId>)> =
        Vec::with_capacity(slots.len());
    for sl in slots {
        let (spfx, r) = (&sl.spfx, gq * sl.t);
        let qb = gb.add_persistent_tensor(format!("{spfx}qb"), kv.dt, &[dh, r, b]);
        let kcache =
            gb.add_persistent_tensor(format!("{spfx}kcache"), kv.dt, &[dh, KV_CHUNK, b]);
        let vcache = gb.add_persistent_tensor(
            format!("{spfx}vcache"),
            kv.v_dt,
            &[kv.v_dim0(dh), KV_CHUNK, b],
        );
        // The prep kernel writes the rows of this step; the earlier rows are the context. The
        // graph compiler takes the buffer of a persistent tensor a node writes as free until
        // that node runs, and would place the scores and probabilities of an earlier layer
        // there (the intermediates declared below): the caches are kept tensors, so the graph
        // compiles with that reuse off (`gc_reuse_off`).
        gb.mark_kept(kcache);
        gb.mark_kept(vcache);
        let vscale = if kv.is_k8v4() {
            let vs = gb.add_persistent_tensor(
                format!("{spfx}vscale"),
                SynDataType::Bf16,
                &[kv.v_scale_dim0(dh), KV_CHUNK, b],
            );
            gb.mark_kept(vs);
            Some(vs)
        } else {
            None
        };
        let prep_params = u32_params(&[0u32]); // coff = 0
        let mut prep_outs = vec![qb, kcache, vcache];
        if let Some(vs) = vscale {
            prep_outs.push(vs);
        }
        gb.add_node(
            g_aprep,
            format!("{spfx}attn_prep"),
            &kv.inputs(&[sl.qg, sl.k, sl.v, qn_w, kn_w, sl.rope_c, sl.rope_s, sl.cursor]),
            &prep_outs,
            &prep_params,
        );
        st.push((qb, kcache, vcache, vscale));
    }

    // Split long contexts into chunk groups so MME (qk/pv) of one group overlaps TPC (softmax)
    // of another, and run the fastexp + pipelined softmax build (bit-identical EXPD).
    // Opt-in half-width core (`GAUDIUM_VERIFY_S16=1`, BF16 caches only via `kv_half_core_taken`):
    // BF16 scores + 128-lane EXP16 with interleaved P (no vnat on vcache).
    let s16_asked = std::env::var("GAUDIUM_VERIFY_S16").is_ok_and(|v| v == "1");
    let s16 = crate::verified::kv_half_core_taken(s16_asked, kv8::cache_dtype(spec, wpfx));
    let sdt = if s16 {
        SynDataType::Bf16
    } else {
        SynDataType::Float
    };
    let mut q_src_s: Vec<TensorId> = Vec::with_capacity(slots.len());
    for (sl, &(qb, _, _, _)) in slots.iter().zip(&st) {
        if s16 {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let qs = gb.add_intermediate(format!("{spfx}qs16"), SynDataType::Bf16, &[dh, r, b]);
            gb.add_node("gaudium_attn_qs16", format!("{spfx}qs16"), &[qb], &[qs], &[]);
            q_src_s.push(qs);
        } else {
            q_src_s.push(qb);
        }
    }
    const ATTN_CORE_GROUPS: u64 = 16;
    const ATTN_CORE_MIN_SPLIT_NCH: u64 = 4;
    let max_groups = if nch < ATTN_CORE_MIN_SPLIT_NCH {
        1
    } else {
        ATTN_CORE_GROUPS
    };
    let gsz = prefill::chunk_groups(nch, max_groups);
    let mut cores = Vec::with_capacity(slots.len());
    if gsz.len() <= 1 {
        let mut scores_s = Vec::with_capacity(slots.len());
        for ((sl, &qsrc), &(_, kcache, _, _)) in slots.iter().zip(&q_src_s).zip(&st) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let scores = gb.add_intermediate(format!("{spfx}scores"), sdt, &[KV_CHUNK, r, b]);
            gb.op_batch_gemm(format!("{spfx}qk"), qsrc, kcache, scores, false, true);
            scores_s.push(scores);
        }

        let mut pm_s = Vec::with_capacity(slots.len());
        for (sl, &scores) in slots.iter().zip(&scores_s) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let pm = gb.add_intermediate(format!("{spfx}P"), kv.p_dt, &[KV_CHUNK, r, b]);
            let stats =
                gb.add_intermediate(format!("{spfx}stats"), SynDataType::Float, &[64, 2, r, b]);
            if s16 {
                let sm_params = u32_params(&[sl.t as u32, nch as u32, 0u32, 0u32, 1u32]);
                gb.add_node(
                    "gaudium_attn_softmax16",
                    format!("{spfx}softmax"),
                    &[scores, sl.cursor],
                    &[pm, stats],
                    &sm_params,
                );
            } else {
                let sm_params = u32_params(&[sl.t as u32, nch as u32, 0u32, 0u32, 1u32, 0u32]);
                gb.add_node(
                    "gaudium_attn_softmax_chunk",
                    format!("{spfx}softmax"),
                    &kv.inputs(&[scores, sl.cursor]),
                    &[pm, stats],
                    &sm_params,
                );
            }
            pm_s.push((pm, stats));
        }

        let mut part_s = Vec::with_capacity(slots.len());
        for ((sl, &(_, _, vcache, vscale)), &(pm, _)) in slots.iter().zip(&st).zip(&pm_s) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let v_for_pv = if let Some(vs) = vscale {
                let vtmp =
                    gb.add_intermediate(format!("{spfx}v4dq"), SynDataType::Bf16, &[dh, KV_CHUNK, b]);
                gb.add_node(
                    "gaudium_attn_v4dq",
                    format!("{spfx}v4dq"),
                    &[vcache, vs],
                    &[vtmp],
                    &[],
                );
                vtmp
            } else {
                vcache
            };
            let ao_part =
                gb.add_intermediate(format!("{spfx}ao_part"), SynDataType::Float, &[dh, r, b]);
            gb.op_batch_gemm(format!("{spfx}pv"), pm, v_for_pv, ao_part, false, false);
            part_s.push(ao_part);
        }

        let mut ao_s = Vec::with_capacity(slots.len());
        for ((sl, &ao_part), &(_, stats)) in slots.iter().zip(&part_s).zip(&pm_s) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let ao = gb.add_intermediate(format!("{spfx}ao"), SynDataType::Float, &[dh, r, nkv]);
            let comb_params = u32_params(&[nch as u32, 1u32]);
            gb.add_node(
                g_acomb,
                format!("{spfx}combine"),
                &[ao_part, stats],
                &[ao],
                &comb_params,
            );
            ao_s.push(ao);
        }

        for (sl, &ao) in slots.iter().zip(&ao_s) {
            let spfx = &sl.spfx;
            if can_fuse_attn_post_fp8(gb, spec, slots.len(), spfx, wpfx) {
                let cs = gb.get_or_add_persistent_tensor(
                    format!("{wpfx}core_cs"),
                    SynDataType::Float,
                    &[1],
                );
                let core_xq = gb.add_intermediate(
                    format!("{spfx}core_xq"),
                    SynDataType::Fp8_143,
                    &[nh * dh, sl.t],
                );
                gb.add_node(
                    "gaudium_attn_post_f32_fp8",
                    format!("{spfx}attn_post"),
                    &[ao, sl.qg, cs],
                    &[core_xq],
                    &[],
                );
                cores.push(core_xq);
            } else {
                let core = if gb.fp8_weights() {
                    gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, sl.t])
                } else {
                    gb.add_persistent_tensor(
                        format!("{spfx}core"),
                        SynDataType::Bf16,
                        &[nh * dh, sl.t],
                    )
                };
                gb.add_node(g_apost, format!("{spfx}attn_post"), &[ao, sl.qg], &[core], &[]);
                cores.push(core);
            }
        }
    } else {
        let mut ao_s = Vec::with_capacity(slots.len());
        for ((sl, &qsrc), &(_, kcache, vcache, vscale)) in slots.iter().zip(&q_src_s).zip(&st) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let qv = prefill::group_views(gb, qsrc, &format!("{spfx}qb"), kv.dt, dh, r, nkv, &gsz);
            let kvw = prefill::group_views(
                gb,
                kcache,
                &format!("{spfx}kc"),
                kv.dt,
                dh,
                KV_CHUNK,
                nkv,
                &gsz,
            );
            let vv = prefill::group_views(
                gb,
                vcache,
                &format!("{spfx}vc"),
                kv.v_dt,
                kv.v_dim0(dh),
                KV_CHUNK,
                nkv,
                &gsz,
            );
            let vsv = vscale.map(|vs| {
                prefill::group_views(
                    gb,
                    vs,
                    &format!("{spfx}vs"),
                    SynDataType::Bf16,
                    kv.v_scale_dim0(dh),
                    KV_CHUNK,
                    nkv,
                    &gsz,
                )
            });
            let mut aops = Vec::with_capacity(gsz.len());
            let mut sts = Vec::with_capacity(gsz.len());
            for (g, &n) in gsz.iter().enumerate() {
                let gp = format!("{spfx}g{g}_");
                let bg = nkv * n;
                let base_u64 = crate::verified::attn_group_token_base(
                    nch,
                    max_groups,
                    g as u64,
                    KV_CHUNK,
                );
                let base = u32::try_from(base_u64)
                    .expect("attn_group_token_base exceeds u32::MAX");
                let sc = gb.add_intermediate(format!("{gp}scores"), sdt, &[KV_CHUNK, r, bg]);
                gb.op_batch_gemm(format!("{gp}qk"), qv[g], kvw[g], sc, false, true);
                let pg = gb.add_intermediate(format!("{gp}P"), kv.p_dt, &[KV_CHUNK, r, bg]);
                let stg = gb.add_intermediate(
                    format!("{gp}stats"),
                    SynDataType::Float,
                    &[64, 2, r, bg],
                );
                if s16 {
                    let sm_params = u32_params(&[sl.t as u32, n as u32, 0u32, base, 1u32]);
                    gb.add_node(
                        "gaudium_attn_softmax16",
                        format!("{gp}softmax"),
                        &[sc, sl.cursor],
                        &[pg, stg],
                        &sm_params,
                    );
                } else {
                    let sm_params = u32_params(&[sl.t as u32, n as u32, 0u32, 0u32, 1u32, base]);
                    gb.add_node(
                        "gaudium_attn_softmax_chunk",
                        format!("{gp}softmax"),
                        &kv.inputs(&[sc, sl.cursor]),
                        &[pg, stg],
                        &sm_params,
                    );
                }
                let v_for_pv = if let Some(ref sv) = vsv {
                    let vtmp = gb.add_intermediate(
                        format!("{gp}v4dq"),
                        SynDataType::Bf16,
                        &[dh, KV_CHUNK, bg],
                    );
                    gb.add_node(
                        "gaudium_attn_v4dq",
                        format!("{gp}v4dq"),
                        &[vv[g], sv[g]],
                        &[vtmp],
                        &[],
                    );
                    vtmp
                } else {
                    vv[g]
                };
                let ag = gb.add_intermediate(
                    format!("{gp}ao_part"),
                    SynDataType::Float,
                    &[dh, r, bg],
                );
                gb.op_batch_gemm(format!("{gp}pv"), pg, v_for_pv, ag, false, false);
                aops.push(ag);
                sts.push(stg);
            }
            let ao_part =
                gb.add_intermediate(format!("{spfx}ao_part"), SynDataType::Float, &[dh, r, b]);
            let stats = gb.add_intermediate(
                format!("{spfx}stats"),
                SynDataType::Float,
                &[64, 2, r, b],
            );
            gb.op_concat(format!("{spfx}ao_cat"), &aops, ao_part, 2);
            gb.op_concat(format!("{spfx}st_cat"), &sts, stats, 3);
            let ao = gb.add_intermediate(format!("{spfx}ao"), SynDataType::Float, &[dh, r, nkv]);
            let comb_params = u32_params(&[nch as u32, 1u32]);
            gb.add_node(
                g_acomb,
                format!("{spfx}combine"),
                &[ao_part, stats],
                &[ao],
                &comb_params,
            );
            ao_s.push(ao);
        }
        for (sl, &ao) in slots.iter().zip(&ao_s) {
            let spfx = &sl.spfx;
            if can_fuse_attn_post_fp8(gb, spec, slots.len(), spfx, wpfx) {
                let cs = gb.get_or_add_persistent_tensor(
                    format!("{wpfx}core_cs"),
                    SynDataType::Float,
                    &[1],
                );
                let core_xq = gb.add_intermediate(
                    format!("{spfx}core_xq"),
                    SynDataType::Fp8_143,
                    &[nh * dh, sl.t],
                );
                gb.add_node(
                    "gaudium_attn_post_f32_fp8",
                    format!("{spfx}attn_post"),
                    &[ao, sl.qg, cs],
                    &[core_xq],
                    &[],
                );
                cores.push(core_xq);
            } else {
                let core = if gb.fp8_weights() {
                    gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, sl.t])
                } else {
                    gb.add_persistent_tensor(
                        format!("{spfx}core"),
                        SynDataType::Bf16,
                        &[nh * dh, sl.t],
                    )
                };
                gb.add_node(g_apost, format!("{spfx}attn_post"), &[ao, sl.qg], &[core], &[]);
                cores.push(core);
            }
        }
    }
    cores
}

/// Appends one Gated DeltaNet (`linear_attention`) layer (`Qwen3.5/3.8`).
#[allow(clippy::too_many_arguments)]
fn append_linear_layer(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    slot: TensorId,
    lpfx: &str,
    t: u64,
    fused_anorm: bool,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    gb.set_fp8_weights(spec.fp8_weights); // [fp8 hook]
    let (qkvz, ba) = append_linear_proj(gb, spec, x, h_pre, lpfx, t);
    let core = append_gdn_core(gb, spec, qkvz, ba, slot, lpfx, lpfx, t);
    let attn = add_linear_bf16_interm(
        gb,
        core,
        &format!("{lpfx}W_o"),
        hv * dl,
        hid,
        t,
        &format!("{lpfx}attn"),
    );

    append_post_and_mlp(gb, spec, x, attn, lpfx, t, fused_anorm, wnext_norm)
}

/// The input norm (unless fused into the previous layer: `h_pre`) and the input projections of a
/// Gated DeltaNet layer over `t` rows: `(qkvz {qkvz_dim, t}, ba {ba_dim, t})`.
pub(crate) fn append_linear_proj(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    lpfx: &str,
    t: u64,
) -> (TensorId, TensorId) {
    let hid = spec.hidden;
    let qkvz_dim = spec.gdn_qkvz_dim();
    let ba_dim = spec.gdn_ba_dim();
    let h = match h_pre {
        Some(h_in) => h_in,
        None => add_rmsnorm(gb, spec, x, &format!("{lpfx}w_in"), &format!("{lpfx}h"), t),
    };

    let qkvz = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_qkvz"),
        hid,
        qkvz_dim,
        t,
        &format!("{lpfx}qkvz"),
    );
    let ba = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_ba"),
        hid,
        ba_dim,
        t,
        &format!("{lpfx}ba"),
    );
    (qkvz, ba)
}

/// The plain DeltaNet state transition, before the output norm and gate. Keeping the
/// unnormalised rows lets a K=0 slot join the replay slots for their common projection.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_gdn_recurrence(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    qkvz: TensorId,
    ba: TensorId,
    slot: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
) -> TensorId {
    if spec.chunk_slots > 0 {
        return direct_gdn::graph::layer(gb, spec, [qkvz, ba, slot], None, wpfx, spfx, t);
    }
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    let qkv = spec.gdn_qkv_dim();
    let hvp = spec.gdn_hvp();

    let conv_w =
        gb.get_or_add_persistent_tensor(format!("{wpfx}conv_w"), SynDataType::Float, &[qkv, 4]);
    let conv_b =
        gb.get_or_add_persistent_tensor(format!("{wpfx}conv_b"), SynDataType::Float, &[qkv]);
    let cs_in = gb.add_persistent_tensor(format!("{spfx}cs_in"), SynDataType::Float, &[qkv, 3, 1]);
    let cs_out = gb.add_persistent_tensor(format!("{spfx}cs_out"), SynDataType::Float, &[qkv, 3]);
    let cs_ckpt =
        gb.add_persistent_tensor(format!("{spfx}cs_ckpt"), SynDataType::Float, &[qkv, 3, 1]);

    let q = gb.add_persistent_tensor(format!("{spfx}q"), SynDataType::Float, &[dl, hv, t]);
    let k = gb.add_persistent_tensor(format!("{spfx}k"), SynDataType::Float, &[dl, hv, t]);
    let v = gb.add_persistent_tensor(format!("{spfx}v"), SynDataType::Float, &[dl, hv, t]);
    let zero_flag = u32_params(&[0u32]);
    gb.add_node(
        "gaudium_gdn_prep",
        format!("{spfx}gdn_prep"),
        &[qkvz, conv_w, cs_in, conv_b, slot],
        &[q, k, v, cs_out, cs_ckpt],
        &zero_flag,
    );

    let a_log = gb.get_or_add_persistent_tensor(format!("{wpfx}A_log"), SynDataType::Float, &[hvp]);
    let dt_bias =
        gb.get_or_add_persistent_tensor(format!("{wpfx}dt_bias"), SynDataType::Float, &[hvp]);
    let eg = gb.add_persistent_tensor(format!("{spfx}eg"), SynDataType::Float, &[hvp, t]);
    let beta = gb.add_persistent_tensor(format!("{spfx}beta"), SynDataType::Float, &[hvp, t]);
    gb.add_node(
        "gaudium_gdn_gate",
        format!("{spfx}gdn_gate"),
        &[ba, a_log, dt_bias],
        &[eg, beta],
        &[],
    );

    let s_in =
        gb.add_persistent_tensor(format!("{spfx}S_in"), SynDataType::Float, &[64, 256, hv, 1]);
    let s_out =
        gb.add_persistent_tensor(format!("{spfx}S_out"), SynDataType::Float, &[64, 256, hv]);
    let s_ckpt = gb.add_persistent_tensor(
        format!("{spfx}S_ckpt"),
        SynDataType::Float,
        &[64, 256, hv, 1],
    );
    let o = gb.add_persistent_tensor(format!("{spfx}o"), SynDataType::Float, &[dl, hv, t]);
    gb.add_node(
        "gaudium_gdn_f32",
        format!("{spfx}gdn"),
        &[s_in, q, k, v, eg, beta, slot],
        &[o, s_out, s_ckpt],
        &zero_flag,
    );
    o
}

/// The recurrence of a Gated DeltaNet layer over `t` rows: the causal conv (its state `cs_in` ->
/// `cs_out`), the gates, the gated delta rule (state `S_in` -> `S_out`, both read and written at
/// checkpoint slot `slot`) and the gated norm -> `core {hv * dl, t}`. `wpfx` names the layer's
/// weights; `spfx` the core's own tensors and nodes (the states among them): the layer's prefix
/// for one stream, one prefix per lane in a batched step.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_gdn_core(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    qkvz: TensorId,
    ba: TensorId,
    slot: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
) -> TensorId {
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    if spec.chunk_slots > 0 && t == 1 {
        let cursor = gb.get_or_add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
        let core = gb.add_persistent_tensor(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t]);
        direct_gdn::graph::one(gb, spec, [qkvz, ba, slot, cursor], None, spec.chunk_slots, wpfx, spfx, None, core);
        return core;
    }
    let o = append_gdn_recurrence(gb, spec, qkvz, ba, slot, wpfx, spfx, t);
    let zero_flag = u32_params(&[0u32]);
    let norm_w =
        gb.get_or_add_persistent_tensor(format!("{wpfx}norm_w"), SynDataType::Float, &[dl]);
    if can_fuse_gdn_post_fp8(gb, spec, spfx, wpfx) {
        let cs = gb.get_or_add_persistent_tensor(
            format!("{wpfx}core_cs"),
            SynDataType::Float,
            &[1],
        );
        let core_xq =
            gb.add_intermediate(format!("{spfx}core_xq"), SynDataType::Fp8_143, &[hv * dl, t]);
        gb.add_node(
            "gaudium_gdn_post_fp8",
            format!("{spfx}gdn_post"),
            &[o, qkvz, norm_w, cs],
            &[core_xq],
            &zero_flag,
        );
        return core_xq;
    }
    let core = gb.add_persistent_tensor(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t]);
    gb.add_node(
        "gaudium_gdn_post",
        format!("{spfx}gdn_post"),
        &[o, qkvz, norm_w],
        &[core],
        &zero_flag,
    );
    core
}

/// Builds the embedding gather graph `g_qwen_embed_T{t}`: `ids {T}` -> `x0 {HID, T}`.
pub fn build_embed_graph(spec: &ModelSpec, t: u64) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_qwen_embed_T{t}"));
    let table =
        gb.add_persistent_tensor("embed_table", SynDataType::Bf16, &[spec.hidden, spec.vocab]);
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[t]);
    let x0 = gb.add_persistent_tensor("x0", SynDataType::Bf16, &[spec.hidden, t]);
    gb.op_gather_bf16("embed", table, ids, x0, 1);
    gb
}

/// Builds the shared `T = 1` readout graph `g_qwen_head_T1`.
pub fn build_head_t1_graph(spec: &ModelSpec) -> GraphBuilder {
    build_head_t1_graph_as(spec, None)
}

/// The readout of a sampled request (`g_qwen_shead_T1`): the on-card sampler in place of the
/// argmax, at the sequence index in `samp_pos0`. `elf_hashes` = the sampler kernels.
pub fn build_sampled_head_t1_graph(
    spec: &ModelSpec,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_head_t1_graph_as(spec, Some(elf_hashes))
}

fn build_head_t1_graph_as(spec: &ModelSpec, sampled: Option<&[(String, String)]>) -> GraphBuilder {
    let mut gb = GraphBuilder::new(if sampled.is_some() {
        "g_qwen_shead_T1"
    } else {
        "g_qwen_head_T1"
    });
    for (k, h) in sampled.unwrap_or(&[]) {
        gb.record_kernel_elf_hash(k, h);
    }
    let x_in = gb.add_persistent_tensor("x_in", SynDataType::Bf16, &[spec.hidden, 1]);
    let h_final = add_rmsnorm(&mut gb, spec, x_in, "w_final", "h_final", 1);
    let logits = crate::engine::lm_head::add_lm_head(&mut gb, spec, h_final, 1, "logits", true);
    if sampled.is_some() {
        let pos0 =
            gb.add_persistent_tensor(crate::engine::sampler::SAMP_POS0, SynDataType::Int32, &[1]);
        let at = crate::engine::sampler::SamplerAt {
            base: pos0,
            off: 0,
            role: 0,
        };
        crate::engine::sampler::append_sampler(&mut gb, logits, spec.vocab, 1, &at, "tokens");
        return gb;
    }
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, 1]);
    gb.op_argmax_bf16("argmax", logits, tokens, 0);
    gb
}

/// Builds the generic single-layer full-attention prefill graph `g_qwen_attn_T{t}_C{nch}`.
pub fn build_prefill_attn_layer_graph(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_qwen_attn_T{t}_C{nch}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let x_in = gb.add_persistent_tensor("x_in", SynDataType::Bf16, &[spec.hidden, t]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let rope_c = gb.add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    let _ = append_attn_layer(
        &mut gb, spec, x_in, None, cursor, rope_c, rope_s, "L_", t, nch, false, None,
    );
    gb
}

/// Builds the generic single-layer Gated DeltaNet prefill graph `g_qwen_lin_T{t}`.
pub fn build_prefill_linear_layer_graph(
    spec: &ModelSpec,
    t: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_qwen_lin_T{t}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let x_in = gb.add_persistent_tensor("x_in", SynDataType::Bf16, &[spec.hidden, t]);
    // `[state slot 0, valid rows]`: the conv prep and the recurrence stop at the valid rows, so a
    // tile padded past the prompt's end leaves the states as its prompt rows do
    let slot = gb.get_or_add_persistent_tensor("pf_rows", SynDataType::Int32, &[2]);
    let _ = append_linear_layer(&mut gb, spec, x_in, None, slot, "L_", t, false, None);
    gb
}

/// Builds the monolithic `n_layers`-deep decode step graph `g_qwen_step_C{nch}` (`T = 1`)
/// supporting both pure full-attention (`Qwen3-8B`) and hybrid GDN + attention (`Qwen3.8-27B`).
pub fn build_decode_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_decode_step_graph_as(spec, lmax, nch, elf_hashes, false)
}

/// The decode step of a sampled request (`g_qwen_sstep_C{nch}`): the same trunk, the on-card
/// sampler in place of the argmax (the row samples the token at sequence index `cursor + 1`).
/// `elf_hashes` must include the sampler kernels.
pub fn build_sampled_decode_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_decode_step_graph_as(spec, lmax, nch, elf_hashes, true)
}

fn build_decode_step_graph_as(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> GraphBuilder {
    let mut gb = GraphBuilder::new(if sampled {
        format!("g_qwen_sstep_C{nch}")
    } else {
        format!("g_qwen_step_C{nch}")
    });
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }

    let table = gb.get_or_add_persistent_tensor(
        "embed_table",
        SynDataType::Bf16,
        &[spec.hidden, spec.vocab],
    );
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[1]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    let slot = if spec.n_linear_layers() > 0 {
        Some(gb.get_or_add_persistent_tensor("zero_slot", SynDataType::Int32, &[1]))
    } else {
        None
    };

    let mut x = gb.add_persistent_tensor("x0", SynDataType::Bf16, &[spec.hidden, 1]);
    gb.op_gather_bf16("embed", table, ids, x, 1);

    let mut h_pre: Option<TensorId> = None;
    let n_layers = spec.n_layers as usize;
    for l in 0..n_layers {
        let lpfx = format!("L{l}_");
        let next_w_owned;
        let next_h_owned;
        let wnext = if l + 1 < n_layers {
            next_w_owned = format!("L{}_w_in", l + 1);
            next_h_owned = format!("L{}_h", l + 1);
            Some((next_w_owned.as_str(), next_h_owned.as_str()))
        } else {
            next_w_owned = "w_final".to_string();
            next_h_owned = "h_final".to_string();
            Some((next_w_owned.as_str(), next_h_owned.as_str()))
        };

        let (out_x, next_h) = if spec.is_full_attention_layer(l) {
            append_attn_layer(
                &mut gb, spec, x, h_pre, cursor, rope_c, rope_s, &lpfx, 1, nch, true, wnext,
            )
        } else {
            append_linear_layer(
                &mut gb,
                spec,
                x,
                h_pre,
                slot.expect("zero_slot allocated"),
                &lpfx,
                1,
                true,
                wnext,
            )
        };
        x = out_x;
        h_pre = next_h;
    }

    let h_final = h_pre.expect("fused final norm produced by last layer");
    let logits = crate::engine::lm_head::add_lm_head(&mut gb, spec, h_final, 1, "logits", true);
    if sampled {
        let at = crate::engine::sampler::SamplerAt {
            base: cursor,
            off: 1,
            role: 0,
        };
        crate::engine::sampler::append_sampler(&mut gb, logits, spec.vocab, 1, &at, "tokens");
        return gb;
    }
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, 1]);
    gb.op_argmax_bf16("argmax", logits, tokens, 0);
    gb
}

// ============================================================================
// Live Gaudi 2 Qwen3 / Qwen3.5 / Qwen3.8 Engine
// ============================================================================

/// Minimum lane count before multi-lane vision engines allocate private decoder M-RoPE tables.
pub(super) const PER_LANE_ROPE_MIN_LANES: u64 = 2;

/// Whether a load with `n_lanes` and `has_rope` allocates private per-lane RoPE tables via the
/// verified `ln_use_per_lane_rope` gate. `rows_change`: requests rewrite rows (pictures, or two
/// forms of positions side by side).
pub(super) fn use_per_lane_rope(n_lanes: usize, rows_change: bool, has_rope: bool) -> bool {
    crate::verified::ln_use_per_lane_rope(
        n_lanes as u64,
        PER_LANE_ROPE_MIN_LANES,
        rows_change,
        has_rope,
    )
}

/// Fills the recipe cache for `cfg` and prints its exact device memory plan WITHOUT opening
/// the card (graph compilation needs only an initialized SynapseAI).
pub fn build_cache_all(cfg: &Qwen3Config) -> Result<(), String> {
    let t_start = Instant::now();
    let plan_only = true;
    let model_name = cfg
        .model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("gaudium-model")
        .to_string();

    let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
    spec.validate()
        .map_err(|e| format!("verified ModelSpec validation failed: {e}"))?;
    let _store = open_weights(&cfg.model_dir, cfg.spec.as_ref(), cfg.verbose)?;
    let _fp8_act_table = crate::engine::fp8_pack::resolve_precision(cfg, &mut spec)?;
    let _kv8_cal = kv8::resolve(cfg, &mut spec)?;

    let required_elfs: &[&str] = match spec.family {
        ModelFamily::Qwen3
            if spec.n_linear_layers() == 0
                && !spec.is_moe()
                && spec.head_dim == 128
                && spec.n_kv_heads == 8
                && spec.n_heads == 32 =>
        {
            QWEN3_G8Q4_ELFS
        }
        ModelFamily::Qwen35Dense
            if !spec.is_moe()
                && spec.head_dim == 256
                && spec.n_kv_heads == 4
                && spec.n_heads == 24
                && spec.gdn_k_heads == 16
                && spec.gdn_v_heads == 48 =>
        {
            QWEN35_27B_ELFS
        }
        ModelFamily::Qwen35Moe if crate::engine::moe::supported_shape(&spec) => {
            crate::engine::moe::QWEN35_MOE_ELFS
        }
        _ => {
            return Err(format!(
                "Qwen3 build-cache supports dense Qwen3 (DH=128 NKV=8 NH=32), dense Qwen3.5/3.8 hybrid (DH=256 NKV=4 NH=24 HK=16 HV=48), and Qwen3.5 MoE; got family={:?}",
                spec.family
            ));
        }
    };

        let has_gdn = spec.n_linear_layers() > 0;
        // [lanes] several requests at once
        let n_lanes = served_lanes(cfg, &spec) as usize;
        // [lanes] the verify form of the speculative steps (several lanes: the replay form unless
        // a form was named)
        let step_opts = {
            let mut o = cfg.step.clone();
            o.gdn_verify = crate::engine::lane_verify(&cfg.step, n_lanes as u64);
            o
        };
        if (n_lanes as u64) < cfg.lanes {
            eprintln!(
                "[gaudium] lanes: {n_lanes} of the {} asked for (this engine, drafter or load has no batched steps for more)",
                cfg.lanes
            );
        }
        let max_ctx = align_up(cfg.max_ctx.max(KV_CHUNK), KV_CHUNK);
        let max_chunks = max_ctx / KV_CHUNK;
        let rope_plan = rope::RopePlan::new(&spec.rope_facts(), cfg.rope_scaling)?;
        rope_plan.check_ctx(max_ctx, KV_CHUNK)?;
        let pf_opts = prefill::PrefillOpts::from_config(cfg)?;
        // [moe] the routed-expert slot cache (`--moe-cache-mb`) or mixed-precision AutoRound plan,
        // before any graph is built
        let moe_cache = moe_cache_plan(cfg, &spec, n_lanes)?;
        let mut required_elfs: Vec<&'static str> = required_elfs.to_vec();
        moe_cache.apply(&mut spec, &mut required_elfs);
        let moe_plan = moe_cache.slots;
        if cfg.verbose || plan_only {
            if let Some(line) = moe_cache.describe(&spec) {
                eprintln!("[gaudium] {line}");
            }
        }
        for line in moe_cache.unused_asks(cfg) {
            eprintln!("[gaudium] {line}");
        }
        if let Some(ar) = moe_autoround_plan(cfg, &spec, n_lanes)? {
            for elf in ar.required_elfs() {
                if !required_elfs.contains(&elf) {
                    required_elfs.push(elf);
                }
            }
            if cfg.verbose || plan_only {
                eprintln!("[gaudium] {}", ar.describe(&spec));
            }
            spec.autoround_plan = Some(ar);
        }

        // 2. Configure TPC-C kernel ELFs & Synapse GC glue BEFORE opening SynapseAI
        let kenv = KernelEnv::configure_from_dir(&cfg.kernels_dir)?;
        let kv_dt = crate::engine::qwen3::kv8::trunk_dtype(&spec);
        if crate::verified::kv_is_fp8(kv_dt) {
            required_elfs.extend_from_slice(kv8::KV8_ELFS); // [kv8]
        } else if crate::verified::kv_is_k8v4(kv_dt) {
            required_elfs.extend_from_slice(kv8::K8V4_ELFS);
        }
        let elf_hashes = kenv.fingerprint_hashes(&required_elfs)?;
        // [prefill] the tile forms of this model; `prefill_tile` is the widest candidate until
        // the HBM plan below settles the width
        let mut pf = prefill::TileRt::new(pf_opts, &spec, max_ctx, &kenv, &elf_hashes)?;
        let prefill_tile = pf.tile();
        let super_tile = prefill_tile; // [moe hook] the tile the super-tile buffers are sized for

        // 3. Load SynapseAI & open Gaudi 2 device
        let api =
            Arc::new(SynapseApi::load_default().map_err(|e| format!("load libSynapse.so: {e}"))?);
        let driver_version = api.driver_version().unwrap_or_else(|_| "unknown".into());
        // Declared before every recipe: recipes are dropped before the session.
        let _compile_session = crate::synapse::device::CompileSession::open(Arc::clone(&api))
            .map_err(|e| format!("initialize SynapseAI (no device): {e}"))?;
        let tap_model = ins_rt::tap_model(&spec, kv8::trunk_dtype(&spec));
        let tap_want = crate::engine::insight::want(
            &tap_model,
            max_ctx,
            n_lanes as u64,
            crate::engine::insight::Cores::all(),
            cfg.probes_file.as_deref(),
            cfg.steer_file.as_ref(),
        )?;
        let prof_bytes = 0u64;

        let cache = if cfg.no_cache {
            RecipeCache::disabled()
        } else if let Some(dir) = &cfg.cache_dir {
            RecipeCache::at_dir(dir)
        } else {
            RecipeCache::from_env()
        }.for_offcard_build(plan_only);

        if cfg.verbose || plan_only {
            if plan_only {
                eprintln!("[gaudium] build-cache: SynapseAI initialized without a device; the card is not opened");
            }
            eprintln!(
                "[gaudium] device=none driver={} family={:?} layers={} (attn={}, lin={}) max_ctx={} ({} chunks)",
                driver_version,
                spec.family,
                spec.n_layers,
                spec.n_full_attention_layers(),
                spec.n_linear_layers(),
                max_ctx,
                max_chunks
            );
        }

        // 4. Build graph specs to calculate EXACT HBM layout up front
        let head_gb = build_head_t1_graph(&spec);
        // Eager plain decode-step chunks: decided by the verified core (`step_chunk_eager`),
        // which guarantees chunk 1, `max_chunks` (exact HBM layout and max workspace), and all
        // chunks when `plan_only` is set; intermediate chunks load lazily on first use.
        let chunk_counts = crate::core::chunks::recipe_chunk_counts(max_chunks);
        let step_eager: Vec<u64> = chunk_counts
            .iter()
            .copied()
            .filter(|&nch| {
                crate::verified::step_chunk_eager(nch, max_chunks, plan_only, cfg.spec.is_none())
            })
            .collect();
        let step_gbs: Vec<(u64, GraphBuilder)> = step_eager
            .iter()
            .map(|&nch| (nch, build_decode_step_graph(&spec, max_ctx, nch, &elf_hashes)))
            .collect();

        let base_specs = Qwen3BaseSpecs::collect(
            &spec,
            &head_gb,
            &step_gbs.last().unwrap().1,
            moe_plan.as_ref(),
            moe_cache.pack.as_ref(),
            super_tile,
            tap_want.as_ref(),
        )?;
        // the readout matrices this load's recipes bind: the K=0 readout and steps here, the
        // verify steps, the drafter and the lanes below; checked before the memory plan
        let mut bound_head = crate::engine::lm_head::BoundHead::default();
        bound_head.note_graph(&head_gb);
        for (_, g) in &step_gbs {
            bound_head.note_graph(g);
        }
        let Qwen3BaseSpecs {
            weight_specs,
            kv_specs,
            step_act_specs,
            head_act_specs,
        } = base_specs;

        // 5. Compile core recipes BEFORE HBM allocation so we know exact workspace requirements
        let t_comp = Instant::now();
        let head_t1 = head_gb
            .compile(Arc::clone(&api), &cache, &driver_version)
            .map_err(|e| format!("compile head_T1: {e}"))?;
        let mut step_recipes: HashMap<u64, CompiledRecipe> = HashMap::with_capacity(step_gbs.len());
        let mut max_ws = head_t1.ws_size;
        // Cached step recipes are loaded on several threads; the rest compile here in order.
        let mut step_cached = crate::synapse::graph::load_cached_parallel(
            step_gbs.len(),
            crate::synapse::graph::recipe_load_threads(),
            &api,
            &cache,
            &driver_version,
            |i| step_gbs[i].1.clone(),
        );
        for (idx, (nch, gb)) in step_gbs.iter().enumerate() {
            let nch = *nch;
            let r = match std::mem::replace(&mut step_cached[idx], Ok(None)) {
                Ok(Some(r)) => r,
                _ => gb
                    .compile(Arc::clone(&api), &cache, &driver_version)
                    .map_err(|e| format!("compile decode step (chunks={nch}): {e}"))?,
            };
            if cfg.verbose && (!r.from_cache || nch == 1 || nch == max_chunks) {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB",
                    r.name,
                    r.from_cache,
                    r.ws_size as f64 / (1024.0 * 1024.0)
                );
            }
            // The off-card pass also fills deferred chunks. Their workspaces do not
            // enlarge the resident plan or the smaller-image validation limit.
            if crate::verified::step_chunk_eager(nch, max_chunks, false, cfg.spec.is_none()) {
                max_ws = max_ws.max(r.ws_size);
                step_recipes.insert(nch, r);
            }
        }

        let mut attn_layer_recipes: HashMap<(u64, u64), CompiledRecipe> = HashMap::new();
        let mut lin_layer_recipes: HashMap<u64, CompiledRecipe> = HashMap::new();
        let mut wave_recipes: HashMap<prefill::WaveKey, CompiledRecipe> = HashMap::new();
        let mut embed_recipes: HashMap<u64, CompiledRecipe> = HashMap::new();
        // [moe hook] routed form: the routed-experts prefill recipe of a full tile
        let moe_rx = moe_rt::RoutedPrefill::prepare(
            &spec,
            prefill_tile,
            &elf_hashes,
            &api,
            &cache,
            &driver_version,
            cfg.verbose,
        )?;
        max_ws = max_ws.max(moe_rx.max_ws());
        // Sampled recipe families (separate from the greedy ones above, which stay as they are).
        // Decided by the same verified `step_chunk_eager` rule.
        let samp_eager: Vec<u64> = chunk_counts
            .iter()
            .copied()
            .filter(|&nch| {
                crate::verified::step_chunk_eager(nch, max_chunks, false, cfg.spec.is_none())
            })
            .collect();
        let samp = samp_rt::SampRt::prepare(
            &spec,
            &kenv,
            &elf_hashes,
            max_ctx,
            &samp_eager,
            &api,
            &cache,
            &driver_version,
            cfg.verbose,
        )?;
        if let Some(s) = &samp {
            max_ws = max_ws.max(s.max_ws());
            if plan_only {
                // The resident load only needs the sizing recipes in memory. Compile the
                // remaining sampled steps for disk and release each handle here.
                for &nch in chunk_counts.iter().filter(|nch| !samp_eager.contains(nch)) {
                    s.step_graph(&spec, max_ctx, nch)
                        .compile(Arc::clone(&api), &cache, &driver_version)
                        .map_err(|e| format!("compile sampled decode step (chunks={nch}): {e}"))?;
                }
            }
        }
        let mut specdec = match &cfg.spec {
            Some(sc) => Some(spec::SpecRuntime::prepare(
                // [lanes] a lane verifies at the narrowest width asked, or at the widest when its
                // rings hold the widest rows (the verified ring rule: the replay form keeps the
                // rows' updates there, the checkpoint form a state per row)
                &if n_lanes > 1 {
                    let mut lw = sc.clone();
                    let narrow =
                        crate::core::lanes::lane_width(sc.draft_k.iter().copied()).unwrap_or(1);
                    let wide =
                        crate::core::lanes::lane_width_wide(sc.draft_k.iter().copied()).unwrap_or(narrow);
                    let replay = step_opts.gdn_verify == crate::engine::step_opts::GdnVerify::Replay;
                    let ring = crate::core::lanes::lane_ring_rows(narrow + 1, wide + 1, replay);
                    // the narrow width and the widest one the rings hold (the same one when they
                    // hold the narrow rows only)
                    lw.draft_k = vec![narrow, crate::core::lanes::lane_wide_held(narrow, wide, ring)];
                    lw.draft_k.dedup();
                    lw
                } else {
                    sc.clone()
                },
                &spec,
                &kenv,
                &elf_hashes,
                max_ctx,
                max_chunks,
                prefill_tile,
                &api,
                &cache,
                &driver_version,
                cfg.verbose || plan_only,
                samp.is_some(),
                plan_only,
                &step_opts,
                n_lanes as u64,
            )?),
            None => None,
        };
        if let Some(sd) = &specdec {
            bound_head.merge(sd.bound_head());
            max_ws = max_ws.max(sd.max_ws());
            if plan_only {
                for &nch in chunk_counts.iter().filter(|&&nch| sd.needs_draft_graph(nch)) {
                    sd.draft_graph(&spec, nch).unwrap()
                        .compile(Arc::clone(&api), &cache, &driver_version)
                        .map_err(|e| format!("compile drafter first block C={nch}: {e}"))?;
                }
            }
        }
        // step taps: the verify steps' tapped tensors get their further buffers too
        if let (Some(sd), Some(w)) = (specdec.as_mut(), &tap_want) {
            sd.add_tap_buffers(w)?;
        }
        // [lanes] the batched step recipes and their buffers
        // (lookup rows are one stream's: the token history is the request's, and the launch
        // rule that keeps its last element inside the history is the single stream's loop)
        if n_lanes > 1 && specdec.as_ref().is_some_and(|sd| sd.keeps_history()) {
            return Err(
                "--draft-lookup: the lanes' steps keep no token history; use it with one stream".into(),
            );
        }
        // Vision tower (opt-in): planned before batched lane recipes so multi-lane vision engines
        // know whether per-lane decoder M-RoPE (`s{j}_rope_c` / `s{j}_rope_s`) is needed.
        let mut vision = vision_hooks::plan_vision(&spec, cfg)?;
        if let Some(v) = vision.as_mut() {
            max_ws = max_ws.max(v.precompile(&api, &cache, &driver_version, cfg.verbose)?);
        }
        let rope_table_bytes = weight_specs.get("rope_c").copied().unwrap_or(0);
        let per_lane_rope =
            use_per_lane_rope(n_lanes, vision.is_some() || rope_plan.two_forms(max_ctx), rope_table_bytes > 0);

        if n_lanes > 1 && specdec.as_ref().is_some_and(|sd| sd.rows_limited()) {
            return Err(
                "--draft-full-rows: the lanes' batched steps have no row limit by context length; use it with one stream"
                    .into(),
            );
        }
        let lane_head = std::cell::Cell::new(crate::engine::lm_head::BoundHead::default());
        let mut lane_plan = if n_lanes > 1 {
            let (family, sampler, k0) = match specdec.as_ref() {
                Some(sd) => (
                    lanes_rt::LaneFamily::Spec(sd.lane_graph(per_lane_rope)),
                    samp.is_some() && sd.handles_sampled(),
                    Some((
                        lanes_rt::LaneFamily::k0(&elf_hashes, &kenv, samp.is_some(), per_lane_rope)?,
                        samp.is_some(),
                    )),
                ),
                None => (
                    lanes_rt::LaneFamily::k0(&elf_hashes, &kenv, samp.is_some(), per_lane_rope)?,
                    samp.is_some(),
                    None,
                ),
            };
            let p = lanes_rt::LanePlan::prepare(
                n_lanes,
                &spec,
                max_ctx,
                max_chunks,
                family,
                sampler,
                k0,
                &|name| {
                    let mut b = lane_head.get();
                    b.note(name);
                    lane_head.set(b);
                    weight_specs.contains_key(name)
                        || is_weight_or_table(name)
                        || specdec.as_ref().is_some_and(|sd| sd.is_weight(name))
                },
                &api,
                &cache,
                &driver_version,
                cfg.verbose || plan_only,
                plan_only,
                !cfg.step.profile.is_empty(),
            )?;
            max_ws = max_ws.max(p.max_ws);
            Some(p)
        } else {
            None
        };
        // step taps: the batched steps' tapped tensors get their further buffers too
        let _lane_tap_lens = match (lane_plan.as_mut(), &tap_want) {
            (Some(lp), Some(w)) => lp.add_tap_buffers(w)?,
            _ => ins_rt::CoreRead::new(),
        };
        // one readout matrix per load: a recipe that binds another one than the K=0 readout
        // would not produce K=0's tokens (the verified `lm_head_set_ok`)
        bound_head.merge(lane_head.get());
        bound_head.check(&spec)?;
        if cfg.verbose || plan_only {
            eprintln!(
                "[gaudium] core recipes ready in {:.2}s (max_ws={:.2} MiB)",
                t_comp.elapsed().as_secs_f64(),
                max_ws as f64 / (1024.0 * 1024.0)
            );
        }

        if let Some(v) = vision.as_mut() {
            if plan_only && !cfg.vision_cache_sizes.is_empty() {
                let t0 = Instant::now();
                let (hit, compiled, ws) =
                    v.compile_into_cache(&api, &cache, &driver_version, &cfg.vision_cache_sizes)?;
                eprintln!(
                    "[gaudium] vision tower recipes of {} further image sizes: {hit} from the cache, {compiled} compiled ({:.2}s); largest workspace {:.2} MiB",
                    cfg.vision_cache_sizes.len(),
                    t0.elapsed().as_secs_f64(),
                    ws as f64 / (1024.0 * 1024.0)
                );
                if ws > max_ws {
                    return Err(format!(
                        "a vision tower recipe of a smaller image needs a workspace of {ws} bytes, more than the {max_ws} bytes planned from the largest image"
                    ));
                }
            }
        }
        let (vis_weights_bytes, vis_act_bytes) = vision.as_ref().map_or((0, 0), |v| {
            (v.hbm_weights_bytes(), v.hbm_act_bytes())
        });

        // 6. Compute exact arena sizes & check HBM fit via verified `core::hbm`!
        // [lanes] every lane holds what lane 0 holds (its caches and state rings), and the
        // batched steps have buffers of their own
        // (with a drafter, a lane also owns its step buffers and the drafter's context caches;
        // lane 0's are the speculative runtime's own)
        let spec_lane_bufs: Vec<(String, u64)> = if n_lanes > 1 {
            specdec
                .as_ref()
                .map(|sd| sd.lane_buffers())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        // [prefill] the wavefront's second buffer set, when this load can run two tiles in flight
        pf.set_wave_taps(match (&specdec, cfg.fp8_calibrate || spec.is_moe()) {
            (_, true) => None,
            (Some(sd), false) => sd.wave_taps(),
            (None, false) => Some(0),
        });
        let fixed_plan = Qwen3FixedPlan::new(
            &spec,
            &weight_specs,
            &kv_specs,
            &head_act_specs,
            &step_act_specs,
            prefill_tile,
            n_lanes,
            specdec.as_ref().map_or(1, |sd| sd.gdn_slots()),
            specdec.as_ref().map_or(1, |sd| sd.gdn_state_slots()),
            &spec_lane_bufs,
            lane_plan.as_ref().map_or(0, |p| p.act_bytes()),
            rope_table_bytes,
            per_lane_rope,
            vis_weights_bytes,
            vis_act_bytes,
            q3_align256(pf.wave_buf_bytes(&spec, prefill_tile)),
            specdec.as_ref().map_or([0u64; 3], |sd| sd.planned_bytes()),
            specdec.as_ref().map_or(0, |sd| sd.shared_bytes()),
        );
        let headroom = crate::core::hbm::HBM_HEADROOM_BYTES;

        // [prefill] the widest tile whose recipe scratch fits beside the rest of this plan, and
        // that width's full-tile recipes (their workspaces are part of the plan)
        let (raw_pf_scratch_bytes, pf_ws) = {
            let other = fixed_plan.other_for_settle();
            let spec_shared = fixed_plan.spec_shared;
            let _ = (other, spec_shared);
            let fits = |_scratch: u64, _ws: u64| true;
            pf.settle(
                &spec,
                max_ctx,
                max_chunks,
                &elf_hashes,
                &api,
                &cache,
                &driver_version,
                &mut attn_layer_recipes,
                &mut lin_layer_recipes,
                &mut embed_recipes,
                &mut wave_recipes,
                cfg.verbose,
                &fits,
            )?
        };
        let prefill_tile = pf.tile();
        max_ws = max_ws.max(pf_ws);

        // Last-tile recipes: a prompt whose length is not a multiple of the tile ends in a
        // narrower tile, which has its own embed / attention / DeltaNet recipes. With padding
        // (`q3_tile_pads`) its widths are the ladder's (also for the pieces of a tail at
        // the context's end), at every chunk count (`q3_tile_keys`); without it, every row count
        // 1 .. tile-1. Those of the first KV chunk (every prompt below one chunk, i.e. most chat
        // requests) are taken from the recipe cache here, on several threads, so a new prompt
        // length does not load or compile them inside a request. `build_cache` compiles every
        // tile key a prompt runs (padded), or the first and the last chunk count (unpadded).
        let pf_pads = q3_tile_pads(cfg.fp8_calibrate || cfg.kv_calibrate);
        let tile_keys = q3_tile_keys(max_ctx, prefill_tile, max_chunks, pf_pads);
        if prefill_tile > 1 {
            let t_tail = Instant::now();
            let tails = q3_tail_widths(&tile_keys, prefill_tile, pf_pads);
            let threads = crate::synapse::graph::recipe_load_threads();
            let n = tails.len();
            // jobs: [attn (T, 1)] ++ [embed T] ++ [lin T, hybrid models only]
            let kinds = if has_gdn { 3 } else { 2 };
            let describe = |pf: &prefill::TileRt, i: usize| -> GraphBuilder {
                let t = tails[i % n];
                match i / n {
                    0 => pf.attn_graph(&spec, t, max_ctx, 1, &elf_hashes),
                    1 => build_embed_graph(&spec, t),
                    _ => pf.lin_graph(&spec, t, &elf_hashes),
                }
            };
            let mut loaded = crate::synapse::graph::load_cached_parallel(
                kinds * n,
                threads,
                &api,
                &cache,
                &driver_version,
                |i| describe(&pf, i),
            );
            let (mut hits, mut built, mut tail_ws) = (0u64, 0u64, 0u64);
            for (i, slot) in loaded.iter_mut().enumerate() {
                let t = tails[i % n];
                let r = match std::mem::replace(slot, Ok(None)) {
                    Ok(Some(r)) => Some(r),
                    _ if plan_only => Some(
                        describe(&pf, i)
                            .compile(Arc::clone(&api), &cache, &driver_version)
                            .map_err(|e| format!("compile last-tile recipe T={t}: {e}"))?,
                    ),
                    _ => None,
                };
                let Some(r) = r else { continue };
                if r.from_cache {
                    hits += 1;
                } else {
                    built += 1;
                }
                tail_ws = tail_ws.max(r.ws_size);
                // a tile recipe's scratch tensors get their places in the planned region
                match i / n {
                    0 => {
                        let gb = describe(&pf, i);
                        pf.register_attn(&gb, t, 1)?;
                        attn_layer_recipes.insert((t, 1), r);
                    }
                    1 => {
                        embed_recipes.insert(t, r);
                    }
                    _ => {
                        let gb = describe(&pf, i);
                        pf.register_lin(&gb, t)?;
                        lin_layer_recipes.insert(t, r);
                    }
                }
            }
            // later chunk counts of the last tiles: compiled by `build_cache` only (every key a
            // padded prefill runs; the last chunk count of each width unpadded, to measure the
            // largest workspace one can need)
            let mut far_ws = 0u64;
            let mut far = 0u64;
            if plan_only {
                let later = q3_later_attn_keys(&tile_keys, prefill_tile, max_chunks, pf_pads, &tails);
                for (t, nch) in later {
                    let r = pf
                        .attn_graph(&spec, t, max_ctx, nch, &elf_hashes)
                        .compile(Arc::clone(&api), &cache, &driver_version)
                        .map_err(|e| format!("compile last-tile attn T={t} C={nch}: {e}"))?;
                    far_ws = far_ws.max(r.ws_size);
                    far += 1;
                }
            }
            max_ws = max_ws.max(tail_ws).max(far_ws);
            if cfg.verbose || plan_only {
                eprintln!(
                    "[gaudium] last-tile recipes ({} widths{}, first chunk): {hits} from the cache, {built} compiled, {} left for first use ({:.2}s); largest workspace {:.2} MiB{}",
                    n,
                    if pf_pads { ", padded up the ladder" } else { "" },
                    (kinds * n) as u64 - hits - built,
                    t_tail.elapsed().as_secs_f64(),
                    tail_ws as f64 / (1024.0 * 1024.0),
                    if far > 0 {
                        format!(
                            ", {far} at later chunk counts {:.2} MiB",
                            far_ws as f64 / (1024.0 * 1024.0)
                        )
                    } else {
                        String::new()
                    }
                );
            }
            if plan_only {
                // unpadded, the attention recipe of a last tile reads the chunks it ends in:
                // those between the first and the last chunk count are left to their first use
                let later = if pf_pads {
                    0
                } else {
                    tile_keys
                        .iter()
                        .filter(|&&(t, nch)| t < prefill_tile && nch > 1 && nch < max_chunks)
                        .count()
                };
                crate::engine::prefill_shapes::report(
                    "qwen3",
                    max_ctx,
                    tile_keys.len() - later,
                    &[(
                        later,
                        format!(
                            "attention recipes of last tiles of 1..{prefill_tile} rows at 2..{} chunks (a calibration load's last tiles run unpadded)",
                            max_chunks.saturating_sub(1),
                        ),
                    )],
                );
            }
        }
        // the drafter's context recipes of every tile a prompt runs (the MTP head's per width and
        // chunk count; a block drafter's at a tile narrower than the full one)
        if plan_only {
            if let Some(sd) = specdec.as_ref() {
                let image = cfg.vision_plan_patches() > 0;
                let mut all = tile_keys.clone();
                all.extend(
                    crate::core::chunks::recipe_chunk_counts(max_chunks).into_iter().map(|c| (prefill_tile, c)),
                );
                let mut n_ctx = 0u64;
                for &(t, nch) in &all {
                    for gb in sd.prefill_ctx_graphs(&spec, prefill_tile, t, nch, image) {
                        let name = gb.recipe_name().to_string();
                        gb.compile(Arc::clone(&api), &cache, &driver_version)
                            .map_err(|e| format!("compile {name}: {e}"))?;
                        n_ctx += 1;
                    }
                }
                if cfg.verbose && n_ctx > 0 {
                    eprintln!("[gaudium] drafter context recipes of the prefill tiles: {n_ctx}");
                }
            }
        }
        // [moe hook] the routed-experts recipe of every padded last-tile width
        if plan_only && pf_pads {
            let widths: std::collections::BTreeSet<u64> = tile_keys.iter().map(|k| k.0).collect();
            moe_rt::build_widths(
                &spec,
                prefill_tile,
                &widths,
                &api,
                &cache,
                &driver_version,
                cfg.verbose,
            )?;
        }
        let base_plan = fixed_plan.with_prefill_and_ws(raw_pf_scratch_bytes, max_ws, prof_bytes);
        let base_total = base_plan.base_total;
        let pfx_slot_bytes = base_plan.fixed.pfx_slot_bytes;
        let lane_bytes = base_plan.fixed.lane_bytes;
        let n_lin = base_plan.fixed.n_lin;
        let s_one_bytes = base_plan.fixed.s_one_bytes;
        let cs_one_bytes = base_plan.fixed.cs_one_bytes;
        let pfx_why_not = if !has_gdn {
            Some("this model has no recurrent layers to keep a state of")
        } else if cfg.fp8_calibrate {
            Some("a calibration load prefills every row")
        } else if specdec.as_ref().is_some_and(|sd| !sd.prefix_reuse_ok()) {
            Some("not validated for this drafter")
        } else {
            None
        };
        let pfx_wanted = if pfx_why_not.is_none() {
            cfg.prefix_slots
        } else {
            0
        };
        let _ = lane_bytes;
        let lanes_u = n_lanes as u64;
        let pfx_granted = pfx_wanted;
        if let Some(why) = pfx_why_not.filter(|_| cfg.prefix_slots > 0) {
            eprintln!("[gaudium] prefix reuse: off ({why})");
        }
        let pfx_bytes_for_park =
            crate::verified::ln_lane_pfx_bytes(pfx_granted, pfx_slot_bytes, lanes_u);
        // Prefix parking (`--prefix-park-gb`): planned after everything else, in an arena of its
        // own. It takes what the plan above leaves, up to the size asked for, down to nothing.
        let park_plan: Option<park_tier::ParkPlan> = match cfg.park {
            None => None,
            Some(_) if specdec.as_ref().is_some_and(|sd| !sd.copied_rows_ok()) => {
                eprintln!(
                    "[gaudium] prefix park: off (a copy of a prompt's rows leaves this drafter's context behind)"
                );
                None
            }
            Some(pc) => {
                let planned = park_tier::plan(
                    &pc,
                    &park_tier::ParkGeometry {
                        caches: kv_specs.len() as u64,
                        heads: spec.n_kv_heads,
                        row_bytes: crate::core::kv_cache::row_bytes(
                            1,
                            spec.head_dim,
                            kv8::trunk_dtype(&spec),
                        ),
                        uniform_rows: crate::core::kv_cache::has_uniform_row_layout(
                            kv8::trunk_dtype(&spec),
                        ),
                        tile: prefill_tile,
                        state_bytes: n_lin * (s_one_bytes + cs_one_bytes),
                        ring_bytes: match specdec.as_ref() {
                            Some(sd) if sd.context_rows() > 0 => {
                                sd.planned_maps()[1].values().sum()
                            }
                            _ => 0,
                        },
                    },
                    lanes_u,
                    pfx_granted,
                    base_total.saturating_add(pfx_bytes_for_park),
                    None,
                );
                match planned {
                    Ok(p) => Some(p),
                    Err(why) => {
                        eprintln!("[gaudium] prefix park: off ({why})");
                        None
                    }
                }
            }
        };
        let park_bytes = park_plan.as_ref().map_or(0, |p| p.bytes());
        // A compile-only run has no measurement of available HBM. These optional copies
        // follow the full device plan, including prefix reuse and parking.
        let usable = 0u64;
        let hbm_plan = base_plan.finalize(
            &spec,
            &pf,
            prefill_tile,
            max_ctx,
            max_chunks,
            &elf_hashes,
            pfx_granted,
            park_bytes,
            usable,
        )?;
        let weights_bytes = hbm_plan.base.fixed.weights_bytes;
        let gdn_slots = hbm_plan.base.fixed.gdn_slots;
        let gdn_state_bytes = hbm_plan.base.fixed.gdn_state_bytes;
        let kv_all = hbm_plan.base.fixed.kv_all;
        let pf_x_bytes = hbm_plan.base.fixed.pf_x_bytes;
        let pf_ids_bytes = hbm_plan.base.fixed.pf_ids_bytes;
        let pf_cursor_bytes = hbm_plan.base.fixed.pf_cursor_bytes;
        let pf_wave_bytes = hbm_plan.base.fixed.pf_wave_bytes;
        let spec_bytes = hbm_plan.base.fixed.spec_bytes;
        let ws_bytes = hbm_plan.base.ws_bytes;
        let pfx_bytes = hbm_plan.pfx_bytes;
        let kv_arena_bytes = hbm_plan.kv_arena_bytes;
        let vshadow_stride = hbm_plan.vshadow_stride;
        let vshadow_bytes = hbm_plan.vshadow_bytes;
        let planned_total = hbm_plan.planned_total;
        let act_bytes = hbm_plan.act_bytes;
        // [live] the same plan, buffer by buffer under named parts (the live record's
        // `hbm_detail`, and the lines below the plan total)
        let mem_report = hbm_plan.build_mem_report(
            &spec,
            &weight_specs,
            &kv_specs,
            &head_act_specs,
            &step_act_specs,
            &spec_lane_bufs,
            &pf,
            prefill_tile,
            max_ctx,
            max_chunks,
            lane_plan.as_ref(),
            park_plan.as_ref(),
            vision.as_ref(),
            specdec.as_ref(),
            plan_only,
            &model_name,
            cfg.spec.as_ref().map(|sc| sc.method_name()),
        );
        let vshadow_layers = hbm_plan.vshadow_layers;
        // every planned byte is in the report exactly once, or the report is not used
        let mem_report_ok = mem_report.matches_plan(planned_total);
        // The whole plan, before the fit check, so a refused configuration shows where it went.
        if cfg.verbose || plan_only {
            let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
            eprintln!(
                "[gaudium] HBM plan: total {:.2} GiB = trunk weights {:.2} + trunk KV {:.2} ({}) + state rings {:.2} ({} slots) + prefix reuse {:.2} ({} kept positions{}) + trunk activations {:.2} + drafter weights {:.2} + drafter caches {:.2} + drafter/verify activations {:.2} + workspace {:.2}{}{}",
                gib(planned_total),
                gib(weights_bytes),
                gib(kv_all.saturating_sub(gdn_state_bytes * lanes_u)),
                crate::core::kv_cache::kv_dtype_name(kv8::trunk_dtype(&spec)),
                gib(gdn_state_bytes * lanes_u),
                gdn_slots,
                gib(pfx_bytes),
                pfx_granted,
                if n_lanes > 1 {
                    format!(" per lane; {n_lanes} lanes")
                } else {
                    String::new()
                },
                gib(act_bytes),
                gib(spec_bytes[0]),
                gib(spec_bytes[1]),
                gib(spec_bytes[2]),
                gib(ws_bytes),
                match park_plan.as_ref() {
                    Some(pp) => format!(
                        " + prefix park {:.2} ({} slots of {} rows)",
                        gib(park_bytes),
                        pp.slots,
                        pp.slot_rows()
                    ),
                    None => String::new(),
                },
                format!(" (card not opened: free HBM unknown, headroom {:.2} GiB)", gib(headroom))
            );
            if mem_report_ok {
                mem_report.log_plan();
            }
        }
        let _ = (
            kv_arena_bytes,
            vshadow_stride,
            vshadow_bytes,
            vshadow_layers,
            pf_x_bytes,
            pf_ids_bytes,
            pf_cursor_bytes,
            pf_wave_bytes,
            pfx_slot_bytes,
            pfx_bytes_for_park,
            pfx_bytes,
        );
        if pf.opts.half_probe > 0 {
            halfprobe::compile_only(
                &spec,
                prefill_tile,
                max_ctx,
                &pf.form,
                &elf_hashes,
                pf.elf_tile(),
                &api,
                &driver_version,
            )?;
        }
        eprintln!(
            "[gaudium] build-cache done in {:.1}s: recipes for max_ctx={} are in the cache; no engine loaded",
            t_start.elapsed().as_secs_f64(),
            max_ctx
        );
        Ok(())
}

/// Host-only itemised device-memory report and verified plan total of a Qwen3 / Qwen3.5 / Qwen3.8
/// configuration (without opening the card).
pub(crate) fn q3_align256(n: u64) -> u64 {
    align_up(n.max(256), 256)
}

/// Persistent tensor specs collected from the decode step and readout graphs, plus MoE and
/// step-tap buffers. Shared between `Qwen3Engine::load_inner` and host-only plan reporting.
struct Qwen3BaseSpecs {
    weight_specs: BTreeMap<String, u64>,
    kv_specs: BTreeMap<String, u64>,
    step_act_specs: BTreeMap<String, u64>,
    head_act_specs: BTreeMap<String, u64>,
}

impl Qwen3BaseSpecs {
    fn collect(
        spec: &ModelSpec,
        head_gb: &GraphBuilder,
        step_gb: &GraphBuilder,
        moe_plan: Option<&crate::engine::moe_slots::SlotPlan>,
        moe_pack: Option<&crate::engine::moe_pack::PackPlan>,
        super_tile: u64,
        tap_want: Option<&ins_rt::Want>,
    ) -> Result<Self, String> {
        let has_gdn = spec.n_linear_layers() > 0;
        let mut weight_specs: BTreeMap<String, u64> = BTreeMap::new();
        let mut kv_specs: BTreeMap<String, u64> = BTreeMap::new();
        let mut step_act_specs: BTreeMap<String, u64> = BTreeMap::new();

        for (name, _dt, _dims, bytes) in step_gb.persistent_tensor_specs() {
            if name.ends_with("_EGATE") {
                continue; // [moe] the gate blocks live in one region (below)
            }
            if is_kv_tensor(&name) {
                kv_specs.insert(name, bytes);
            } else if is_gdn_state_tensor(&name) {
                // Allocated as ping-pong pairs in `gdn_state` below!
                continue;
            } else if is_weight_or_table(&name) {
                weight_specs.insert(name, bytes);
            } else {
                step_act_specs.insert(name, bytes);
            }
        }
        // request sampler parameters (written per sampled request; a few bytes)
        for (name, bytes) in crate::engine::sampler::sampler_param_specs() {
            step_act_specs.insert(name.to_string(), bytes);
        }
        // [step] second cursor buffer of the enqueue-ahead K=0 decode
        step_act_specs.insert("cursor_b".to_string(), 4);
        // [moe] the slot cache: every spilled layer's gate block in one region (the host reads
        // them in one copy) and the prefill's staging tensors
        if let Some(p) = moe_plan {
            let n_spilled = p.spilled_layers().len();
            weight_specs.insert(
                MOE_GATE_REGION.to_string(),
                crate::engine::moe_slots::SlotPlan::gate_region_bytes(spec, n_spilled),
            );
            let (_, x) = spec.moe_slots.spill(spec.n_experts).unwrap_or((0, 0));
            // (codes for packed slots)
            let (k12, k3) = if moe_pack.is_some() { ("EQ12", "EQ3") } else { ("EW12", "EW3") };
            weight_specs.insert(format!("{}{k12}", crate::engine::moe::STAGE_PFX), x * p.e12);
            weight_specs.insert(format!("{}{k3}", crate::engine::moe::STAGE_PFX), x * p.e3);
        }
        // [moe] the packed or AutoRound tier: one layer's experts in BF16 for the prefill, and
        // the identity table its whole-layer expansion reads
        if let Some(p) = moe_pack {
            let x = crate::engine::moe_pack::stage_count(spec);
            let (e12, e3) = crate::engine::moe_slots::expert_bytes(spec);
            weight_specs.insert(format!("{}EW12", crate::engine::moe::STAGE_PFX), x * e12);
            weight_specs.insert(format!("{}EW3", crate::engine::moe::STAGE_PFX), x * e3);
            weight_specs.insert(crate::engine::moe_pack::SRC_ALL.to_string(), spec.n_experts * 4);
            debug_assert!(p.layers() > 0);
        } else if spec.autoround_plan.is_some() {
            let (e12, e3) = crate::engine::moe_slots::expert_bytes(spec);
            let ne = spec.n_experts;
            weight_specs.insert(format!("{}EW12", crate::engine::moe::STAGE_PFX), ne * e12);
            weight_specs.insert(format!("{}EW3", crate::engine::moe::STAGE_PFX), ne * e3);
            weight_specs.insert(crate::engine::moe_pack::SRC_ALL.to_string(), ne * 4);
        }
        // [moe] the super-tile prefill's buffers (tile parts of the widest tile candidate)
        let n_spilled = moe_plan.map_or(0, |p| p.spilled_layers().len()) as u64;
        for (name, bytes) in moe_rt::super_specs(spec, super_tile, n_spilled)? {
            step_act_specs.insert(name, bytes);
        }
        // step taps: the tapped tensors' further buffers and the radar's summaries, each with
        // the room to lie in one address window of the NIC cores
        if let Some(w) = tap_want {
            crate::engine::insight::plan(w, &ins_rt::tap_model(spec, kv8::trunk_dtype(spec)), &mut step_act_specs, true)?;
        }
        if !spec.norm_plus1 {
            weight_specs
                .entry("norm_ones".to_string())
                .or_insert(spec.hidden * 2);
        }
        weight_specs
            .entry("w_final".to_string())
            .or_insert(spec.hidden * 2);
        if has_gdn {
            weight_specs.entry("zero_slot".to_string()).or_insert(4);
        }

        let mut head_act_specs: BTreeMap<String, u64> = BTreeMap::new();
        for (name, _dt, _dims, bytes) in head_gb.persistent_tensor_specs() {
            if name == "x_in" || is_weight_or_table(&name) {
                continue;
            }
            head_act_specs.insert(name, bytes);
        }

        Ok(Self {
            weight_specs,
            kv_specs,
            step_act_specs,
            head_act_specs,
        })
    }
}

/// Fixed (pre-settle) arena byte totals for one Qwen3 / Qwen3.5 / Qwen3.8 load.
struct Qwen3FixedPlan {
    weights_bytes: u64,
    s_one_bytes: u64,
    cs_one_bytes: u64,
    n_lin: u64,
    gdn_slots: u64,
    s_ring_bytes: u64,
    cs_ring_bytes: u64,
    gdn_state_bytes: u64,
    lane_bytes: u64,
    kv_all: u64,
    pf_x_bytes: u64,
    pf_ids_bytes: u64,
    pf_cursor_bytes: u64,
    pf_wave_bytes: u64,
    act_fixed_bytes: u64,
    rope_table_bytes: u64,
    lane_rope_bytes: u64,
    spec_bytes: [u64; 3],
    spec_shared: u64,
    pfx_slot_bytes: u64,
    n_lanes: usize,
}

impl Qwen3FixedPlan {
    #[allow(clippy::too_many_arguments)]
    fn new(
        spec: &ModelSpec,
        weight_specs: &BTreeMap<String, u64>,
        kv_specs: &BTreeMap<String, u64>,
        head_act_specs: &BTreeMap<String, u64>,
        step_act_specs: &BTreeMap<String, u64>,
        prefill_tile: u64,
        n_lanes: usize,
        gdn_slots: u64,
        gdn_state_slots: u64,
        spec_lane_bufs: &[(String, u64)],
        lane_act_bytes: u64,
        rope_table_bytes: u64,
        per_lane_rope: bool,
        vis_weights_bytes: u64,
        vis_act_bytes: u64,
        pf_wave_bytes: u64,
        spec_bytes: [u64; 3],
        spec_shared: u64,
    ) -> Self {
        let has_gdn = spec.n_linear_layers() > 0;
        let weights_bytes: u64 =
            weight_specs.values().map(|&b| q3_align256(b)).sum::<u64>() + vis_weights_bytes;

        let s_one_bytes = if has_gdn {
            64 * 256 * spec.gdn_v_heads * 4
        } else {
            0
        };
        let cs_one_bytes = if has_gdn {
            spec.gdn_qkv_dim() * 3 * 4
        } else {
            0
        };
        let n_lin = spec.n_linear_layers() as u64;
        // [step] the replay form of the verify rows keeps one recurrent state per buffer
        let s_ring_bytes = s_one_bytes * gdn_state_slots;
        let cs_ring_bytes = cs_one_bytes * gdn_slots;
        let gdn_state_bytes =
            n_lin * (2 * q3_align256(s_ring_bytes) + 2 * q3_align256(cs_ring_bytes));
        let kv_bytes: u64 =
            kv_specs.values().map(|&b| q3_align256(b)).sum::<u64>() + gdn_state_bytes;
        // (each buffer as the arena allocates it: the verified rule of the lanes' step buffers)
        let spec_lane_bytes: u64 = spec_lane_bufs
            .iter()
            .fold(0, |acc, (_, b)| crate::verified::ln_lane_bufs_add(acc, *b));
        let lane_bytes = kv_bytes + spec_lane_bytes;
        let kv_all =
            crate::verified::ln_lane_arena_bytes(kv_bytes, spec_lane_bytes, n_lanes as u64);

        let pf_x_bytes = q3_align256(spec.hidden * prefill_tile * 2);
        let pf_ids_bytes = q3_align256(prefill_tile * 4);
        let pf_cursor_bytes = 256u64;
        let lane_rope_bytes =
            crate::verified::ln_lane_rope_bytes(per_lane_rope, rope_table_bytes, n_lanes as u64);
        let act_fixed_bytes: u64 = pf_x_bytes * 2
            + pf_ids_bytes
            + pf_cursor_bytes
            + pf_wave_bytes
            + head_act_specs.values().map(|&b| q3_align256(b)).sum::<u64>()
            + step_act_specs.values().map(|&b| q3_align256(b)).sum::<u64>()
            + vis_act_bytes
            + lane_act_bytes
            + lane_rope_bytes;
        let pfx_slot_bytes = n_lin * (q3_align256(s_one_bytes) + q3_align256(cs_one_bytes));

        Self {
            weights_bytes,
            s_one_bytes,
            cs_one_bytes,
            n_lin,
            gdn_slots,
            s_ring_bytes,
            cs_ring_bytes,
            gdn_state_bytes,
            lane_bytes,
            kv_all,
            pf_x_bytes,
            pf_ids_bytes,
            pf_cursor_bytes,
            pf_wave_bytes,
            act_fixed_bytes,
            rope_table_bytes,
            lane_rope_bytes,
            spec_bytes,
            spec_shared,
            pfx_slot_bytes,
            n_lanes,
        }
    }

    /// Bytes outside the prefill scratch arena and shared workspace, for `pf.settle`.
    fn other_for_settle(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.kv_all)
            .saturating_add(self.act_fixed_bytes)
            .saturating_add(self.spec_bytes.iter().sum())
    }

    /// Incorporates the settled prefill scratch region, shared workspace, and profiler buffer.
    fn with_prefill_and_ws(
        self,
        raw_pf_scratch_bytes: u64,
        max_ws: u64,
        prof_bytes: u64,
    ) -> Qwen3BasePlan {
        let pf_scratch_bytes =
            q3_align256(crate::verified::ds_shared_scratch(raw_pf_scratch_bytes, self.spec_shared));
        let act_bytes_pre_vshadow = self.act_fixed_bytes + pf_scratch_bytes;
        let ws_bytes = q3_align256(max_ws.max(MIN_SHARED_WORKSPACE_BYTES));
        let base_total = self
            .weights_bytes
            .saturating_add(self.kv_all)
            .saturating_add(act_bytes_pre_vshadow)
            .saturating_add(ws_bytes)
            .saturating_add(prof_bytes)
            .saturating_add(self.spec_bytes.iter().sum());
        Qwen3BasePlan {
            fixed: self,
            pf_scratch_bytes,
            act_bytes_pre_vshadow,
            ws_bytes,
            prof_bytes,
            base_total,
        }
    }
}

/// Plan after prefill scratch and workspace are known, before prefix reuse, parking, and retained V.
struct Qwen3BasePlan {
    fixed: Qwen3FixedPlan,
    pf_scratch_bytes: u64,
    act_bytes_pre_vshadow: u64,
    ws_bytes: u64,
    prof_bytes: u64,
    base_total: u64,
}

impl Qwen3BasePlan {
    #[allow(clippy::too_many_arguments)]
    fn finalize(
        self,
        spec: &ModelSpec,
        pf: &prefill::TileRt,
        prefill_tile: u64,
        max_ctx: u64,
        max_chunks: u64,
        elf_hashes: &[(String, String)],
        pfx_granted: u64,
        park_bytes: u64,
        usable: u64,
    ) -> Result<Qwen3HbmPlan, String> {
        let lanes_u = self.fixed.n_lanes as u64;
        let pfx_bytes =
            crate::verified::ln_lane_pfx_bytes(pfx_granted, self.fixed.pfx_slot_bytes, lanes_u);
        let kv_arena_bytes = crate::verified::ln_kv_arena_total(self.fixed.kv_all, pfx_bytes);
        let committed = self
            .base_total
            .saturating_add(pfx_bytes)
            .saturating_add(park_bytes);
        // Read the real maximum-context graph: only the FP8 PV path declares a prepared V tensor.
        // Each retained allocation follows the same alignment as the regular scratch binding.
        let vshadow_layers: Vec<usize> = (0..spec.n_layers as usize)
            .filter(|&l| spec.is_full_attention_layer(l))
            .collect();
        let (vshadow_stride, vshadow_bytes) = if vshadow_layers.is_empty() {
            (0, 0)
        } else {
            let graph = pf.attn_graph(spec, prefill_tile, max_ctx, max_chunks, elf_hashes);
            prefill::retained_v_storage(&graph, vshadow_layers.len() as u64, committed, usable)
        };
        let planned_total = committed
            .checked_add(vshadow_bytes)
            .ok_or("retained V total overflows")?;
        let act_bytes = self
            .act_bytes_pre_vshadow
            .checked_add(vshadow_bytes)
            .ok_or("retained V arena overflows")?;
        Ok(Qwen3HbmPlan {
            base: self,
            pfx_granted,
            pfx_bytes,
            kv_arena_bytes,
            park_bytes,
            vshadow_layers,
            vshadow_stride,
            vshadow_bytes,
            planned_total,
            act_bytes,
        })
    }
}

/// Complete device-memory plan of one Qwen3 / Qwen3.5 / Qwen3.8 load, shared by production
/// loading and host-only report verification.
struct Qwen3HbmPlan {
    base: Qwen3BasePlan,
    pfx_granted: u64,
    pfx_bytes: u64,
    kv_arena_bytes: u64,
    park_bytes: u64,
    vshadow_layers: Vec<usize>,
    vshadow_stride: u64,
    vshadow_bytes: u64,
    planned_total: u64,
    act_bytes: u64,
}

impl Qwen3HbmPlan {
    #[allow(clippy::too_many_arguments)]
    fn build_mem_report(
        &self,
        spec: &ModelSpec,
        weight_specs: &BTreeMap<String, u64>,
        kv_specs: &BTreeMap<String, u64>,
        head_act_specs: &BTreeMap<String, u64>,
        step_act_specs: &BTreeMap<String, u64>,
        spec_lane_bufs: &[(String, u64)],
        pf: &prefill::TileRt,
        prefill_tile: u64,
        max_ctx: u64,
        max_chunks: u64,
        lane_plan: Option<&lanes_rt::LanePlan>,
        park_plan: Option<&park_tier::ParkPlan>,
        vision: Option<&crate::vision::vit::VisionTower>,
        specdec: Option<&spec::SpecRuntime>,
        plan_only: bool,
        model_name: &str,
        drafter_method: Option<&str>,
    ) -> crate::engine::mem_report::MemReport {
        use crate::engine::mem_report::{qwen3_weight_part, MemReport};
        let fixed = &self.base.fixed;
        let n_lanes = fixed.n_lanes;
        let lanes_u = n_lanes as u64;
        let pf_scratch_bytes = self.base.pf_scratch_bytes;
        let mut r = MemReport::new();
        r.add_classified_map(HbmCat::CatWeights, weight_specs, qwen3_weight_part);
        // [lanes] every lane's caches and rings (lane 0 first)
        for _ in 0..n_lanes {
            r.add_map(HbmCat::CatKv, kv_specs, |_| "kv-target");
            r.add(
                HbmCat::CatCheckpoints,
                "rings",
                "DeltaNet state rings",
                fixed.n_lin * 2 * q3_align256(fixed.s_ring_bytes),
            );
            r.add(
                HbmCat::CatCheckpoints,
                "conv-rings",
                "DeltaNet conv-state rings",
                fixed.n_lin * 2 * q3_align256(fixed.cs_ring_bytes),
            );
        }
        for _ in 1..n_lanes {
            for (name, bytes) in spec_lane_bufs {
                r.add(HbmCat::CatKv, "kv-drafter-lanes", name, q3_align256(*bytes));
            }
        }
        if let Some(lp) = lane_plan {
            r.add_map(HbmCat::CatOther, &lp.act_specs, |n| crate::engine::mem_report::tap_part(n).unwrap_or("lanes"));
            r.add(HbmCat::CatOther, "lanes", "step inputs and outputs", lp.io_bytes);
            r.set_source(
                "lanes",
                format!(
                    "{n_lanes} lanes: the batched decode step's buffers ({n_lanes} slots at {max_ctx} tokens)"
                ),
            );
        }
        if fixed.lane_rope_bytes > 0 {
            let each = crate::verified::ln_lane_buf_bytes(fixed.rope_table_bytes);
            for j in 1..n_lanes {
                for kind in ["rope_c", "rope_s"] {
                    let name = format!("s{j}_{kind}");
                    r.add_classified(
                        HbmCat::CatOther,
                        crate::engine::mem_report::qwen3_lane_rope_part(&name),
                        &name,
                        each,
                    );
                }
            }
            if lane_plan.is_none() {
                r.set_source(
                    "lanes",
                    format!("{n_lanes} lanes: per-lane decoder M-RoPE tables"),
                );
            }
        }
        for _ in 0..self.pfx_granted * lanes_u {
            r.add(
                HbmCat::CatCheckpoints,
                "prefix",
                "kept position: DeltaNet state",
                fixed.n_lin * q3_align256(fixed.s_one_bytes),
            );
            r.add(
                HbmCat::CatCheckpoints,
                "prefix",
                "kept position: DeltaNet conv state",
                fixed.n_lin * q3_align256(fixed.cs_one_bytes),
            );
        }
        if let Some(pp) = park_plan {
            r.add(
                HbmCat::CatCheckpoints,
                "park",
                "parked prompts: K/V rows, state and drafter rings",
                self.park_bytes,
            );
            r.set_source(
                "park",
                format!(
                    "prefix parking: {} slot(s) of {} rows for prompts another conversation pushed off the lane",
                    pp.slots,
                    pp.slot_rows()
                ),
            );
        }
        if self.pfx_granted > 0 {
            r.set_source(
                "prefix",
                format!(
                    "prefix reuse: the recurrent state at {} kept positions of the previous prompt{}",
                    self.pfx_granted,
                    if plan_only {
                        " (asked for; a load keeps as many as fit beside the rest)"
                    } else {
                        ""
                    }
                ),
            );
        }
        // the prefill region, as the buffers of the tile recipe that needs the most of it
        // (every tile recipe lays its scratch out in this one region)
        let arena_items = pf.plan_items(spec, prefill_tile, max_ctx, max_chunks);
        let arena_sum: u64 = arena_items.iter().map(|x| x.1).sum();
        if arena_sum > 0 && arena_sum <= pf_scratch_bytes {
            for (name, bytes) in &arena_items {
                r.add(HbmCat::CatScratch, "arena", name, *bytes);
            }
            r.add(
                HbmCat::CatScratch,
                "arena",
                "unused by the largest recipe",
                pf_scratch_bytes - arena_sum,
            );
        } else {
            r.add(HbmCat::CatScratch, "arena", "arena", pf_scratch_bytes);
        }
        r.set_source(
            "arena",
            format!(
                "prefill scratch of a {prefill_tile}-row tile at {max_ctx} tokens, shared by every tile recipe{}",
                if fixed.spec_shared > 0 {
                    " and by the speculative steps' verify scores and P"
                } else {
                    ""
                }
            ),
        );
        r.add(HbmCat::CatOther, "prefill", "tile rows x2", fixed.pf_x_bytes * 2);
        r.add(HbmCat::CatOther, "prefill", "tile ids", fixed.pf_ids_bytes);
        r.add(HbmCat::CatOther, "prefill", "tile cursor", fixed.pf_cursor_bytes);
        if self.vshadow_bytes > 0 {
            for _ in &self.vshadow_layers {
                r.add(
                    HbmCat::CatOther,
                    "prefill",
                    "prepared V retained by layer",
                    self.vshadow_stride,
                );
            }
        }
        r.add(
            HbmCat::CatOther,
            "prefill",
            "second tile set (two tiles in flight)",
            fixed.pf_wave_bytes,
        );
        r.add_map(HbmCat::CatOther, head_act_specs, |_| "activations");
        r.add_map(HbmCat::CatOther, step_act_specs, crate::engine::mem_report::step_act_part);
        r.add(
            HbmCat::CatOther,
            "workspace",
            "shared recipe workspace",
            self.base.ws_bytes,
        );
        r.add(
            HbmCat::CatOther,
            "profile",
            "profiler trace buffer",
            self.base.prof_bytes,
        );
        if let Some(v) = vision {
            r.add_vision_tower(v);
        }
        let trunk_kv = kv8::trunk_dtype(spec);
        let kv_pair_b = crate::core::kv_cache::k_row_bytes(1, spec.head_dim, trunk_kv)
            .saturating_add(crate::core::kv_cache::v_code_row_bytes(1, spec.head_dim, trunk_kv))
            .saturating_add(crate::core::kv_cache::v_scale_row_bytes(1, spec.head_dim, trunk_kv));
        r.set_source(
            "target",
            format!(
                "{model_name}, {} weights, {} K/V ({kv_pair_b} B/pos/head)",
                if spec.fp8_weights { "FP8" } else { "BF16" },
                crate::core::kv_cache::kv_dtype_name(trunk_kv).to_ascii_uppercase(),
            ),
        );
        r.set_source(
            "activations",
            format!(
                "single-row decode step and readout: scores and P of every attention layer at {max_ctx} tokens, state checkpoints"
            ),
        );
        if let Some(sd) = specdec {
            r.set_source(
                "verify",
                if fixed.spec_shared > 0 {
                    format!(
                        "verify rows of the speculative step at {max_ctx} tokens; the scores and P of every attention layer ({:.2} GiB) are in the prefill scratch region",
                        fixed.spec_shared as f64 / (1u64 << 30) as f64
                    )
                } else {
                    format!(
                        "verify rows of the speculative step: scores and P of every attention layer at {max_ctx} tokens"
                    )
                },
            );
            let [w, kv, acts] = sd.planned_maps();
            r.add_map(HbmCat::CatWeights, w, |_| "drafter");
            r.add_map(HbmCat::CatKv, kv, |_| "kv-drafter");
            r.add_map(
                HbmCat::CatOther,
                acts,
                crate::engine::mem_report::spec_act_part,
            );
            if let Some(method) = drafter_method {
                r.set_source("drafter", format!("{method} drafter"));
            }
        }
        r
    }
}

/// Host-only itemised device-memory report and verified plan total of a Qwen3 / Qwen3.5 / Qwen3.8
/// configuration, constructed through the production planning and report-building path (including
/// the prefill scratch arena, wavefront buffers, and MoE super-tile buffers).
pub fn hbm_plan_report(
    spec: &ModelSpec,
    max_ctx: u64,
    prefill_tile: u64,
) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    hbm_plan_report_with(spec, max_ctx, prefill_tile, None, 0, 0, 1)
}

/// Constructs an itemised [`MemReport`] and planned total for a multi-lane Qwen3/Qwen3.5 load
/// carrying a [`VisionTower`], including per-lane decoder M-RoPE HBM tables (`s{j}_rope_c` /
/// `s{j}_rope_s`).
pub fn hbm_plan_report_vision_lanes(
    spec: &ModelSpec,
    max_ctx: u64,
    prefill_tile: u64,
    vision: &crate::vision::vit::VisionTower,
    n_lanes: usize,
) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    hbm_plan_report_with(spec, max_ctx, prefill_tile, Some(vision), 0, 0, n_lanes)
}

fn hbm_plan_report_with(
    spec: &ModelSpec,
    max_ctx: u64,
    prefill_tile: u64,
    vision: Option<&crate::vision::vit::VisionTower>,
    pfx_granted: u64,
    usable: u64,
    n_lanes: usize,
) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    let n_lanes = n_lanes.max(1);
    let max_ctx = align_up(max_ctx.max(KV_CHUNK), KV_CHUNK);
    let max_chunks = max_ctx / KV_CHUNK;
    let mut pf_opts = prefill::PrefillOpts::default();
    if prefill_tile < prefill::TILE_MAX {
        pf_opts.tile = prefill_tile.max(1);
    }
    let mut pf = prefill::TileRt::for_plan(pf_opts, spec, max_ctx);
    let prefill_tile = pf.tile();
    pf.set_wave_taps(if spec.is_moe() { None } else { Some(0) });

    let head_gb = build_head_t1_graph(spec);
    let step_gb = build_decode_step_graph(spec, max_ctx, max_chunks, &[]);
    let base_specs =
        Qwen3BaseSpecs::collect(spec, &head_gb, &step_gb, None, None, prefill_tile, None)?;
    let (vis_weights_bytes, vis_act_bytes) = vision.map_or((0, 0), |v| {
        (v.hbm_weights_bytes(), v.hbm_act_bytes())
    });
    let rope_table_bytes = base_specs.weight_specs.get("rope_c").copied().unwrap_or(0);
    let two_forms = rope::RopePlan::new(&spec.rope_facts(), rope::RopeScaling::Auto)?.two_forms(max_ctx);
    let per_lane_rope =
        use_per_lane_rope(n_lanes, vision.is_some() || two_forms, rope_table_bytes > 0);
    let lane_plan = (n_lanes > 1).then(|| {
        lanes_rt::LanePlan::host_plan(
            n_lanes,
            spec,
            max_ctx,
            max_chunks,
            lanes_rt::LaneFamily::K0 {
                hashes: Vec::new(),
                per_lane_rope,
            },
            false,
            &|name| base_specs.weight_specs.contains_key(name) || is_weight_or_table(name),
        )
    });
    let fixed = Qwen3FixedPlan::new(
        spec,
        &base_specs.weight_specs,
        &base_specs.kv_specs,
        &base_specs.head_act_specs,
        &base_specs.step_act_specs,
        prefill_tile,
        n_lanes,
        1,
        1,
        &[],
        lane_plan.as_ref().map_or(0, |p| p.act_bytes()),
        rope_table_bytes,
        per_lane_rope,
        vis_weights_bytes,
        vis_act_bytes,
        q3_align256(pf.wave_buf_bytes(spec, prefill_tile)),
        [0; 3],
        0,
    );
    let raw_pf_scratch = pf.plan_bytes(spec, prefill_tile, max_ctx, max_chunks);
    let base_plan = fixed.with_prefill_and_ws(raw_pf_scratch, MIN_SHARED_WORKSPACE_BYTES, 0);
    let plan = base_plan.finalize(
        spec,
        &pf,
        prefill_tile,
        max_ctx,
        max_chunks,
        &[],
        pfx_granted,
        0,
        usable,
    )?;
    let report = plan.build_mem_report(
        spec,
        &base_specs.weight_specs,
        &base_specs.kv_specs,
        &base_specs.head_act_specs,
        &base_specs.step_act_specs,
        &[],
        &pf,
        prefill_tile,
        max_ctx,
        max_chunks,
        lane_plan.as_ref(),
        None,
        vision,
        None,
        usable == 0,
        &format!("{:?}", spec.family),
        None,
    );
    Ok((report, plan.planned_total))
}

pub(crate) fn is_kv_tensor(name: &str) -> bool {
    name.ends_with("_kcache") || name.ends_with("_vcache") || name.ends_with("_vscale")
}

fn is_gdn_state_tensor(name: &str) -> bool {
    name.ends_with("_S_in")
        || name.ends_with("_S_out")
        || name.ends_with("_cs_in")
        || name.ends_with("_cs_out")
}

pub(crate) use crate::engine::shared::wave_names::is_weight_or_table;

pub(crate) fn is_generic_layer_weight(name: &str) -> bool {
    // [moe/fp8 hook] the generic per-layer names of the extra layer weights
    if name
        .strip_prefix("L_")
        .is_some_and(crate::engine::moe::is_ext_layer_weight)
    {
        return true;
    }
    matches!(
        name,
        "L_w_in"
            | "L_w_post"
            | "L_W_qg"
            | "L_W_k"
            | "L_W_v"
            | "L_qn_w"
            | "L_kn_w"
            | "L_W_qkvz"
            | "L_W_ba"
            | "L_conv_w"
            | "L_conv_b"
            | "L_A_log"
            | "L_dt_bias"
            | "L_norm_w"
            | "L_W_o"
            | "L_W_gate"
            | "L_W_up"
            | "L_W_down"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The key set is every `(width, chunks)` a prefill runs, for every prompt length up to the
    /// context, from row 0 or from any tile boundary a prefix reuse resumes at, padded or not.
    #[test]
    fn q3_tile_keys_are_every_tile_a_prompt_runs() {
        for (max_ctx, tile) in [(KV_CHUNK, 512u64), (3 * KV_CHUNK, 256), (2 * KV_CHUNK, 448)] {
            let max_chunks = max_ctx / KV_CHUNK;
            for pads in [true, false] {
                let keys = q3_tile_keys(max_ctx, tile, max_chunks, pads);
                let mut run = std::collections::BTreeSet::new();
                for len in 1..=max_ctx {
                    for resume in (0..len).step_by(tile as usize).step_by(3) {
                        let mut pos = resume;
                        while pos < len {
                            let (rows, t, nch) = q3_tile_at(pos, len - pos, tile, max_ctx, max_chunks, pads);
                            assert!(keys.contains(&(t, nch)), "len {len} from {resume}: {t} {nch}");
                            assert!(rows <= t && pos + t <= max_ctx);
                            assert!(pads || rows == t);
                            run.insert((t, nch));
                            pos += rows;
                        }
                    }
                }
                assert_eq!(keys, run);
            }
        }
    }

    /// After `--build-cache` (the load's plan-only pass), a prompt of any length launches only
    /// prefill recipes the pass compiled: every tile of every prompt of up to a few tiles and of
    /// every prompt that ends near the context's end, on contexts that are and are not a whole
    /// number of tiles. Each tile ends inside the context and takes the prompt's rows; the
    /// narrower widths are a handful (not one per row count), and only padding makes that so.
    #[test]
    fn a_padded_prefill_launches_only_recipes_the_build_cache_prepared() {
        use std::collections::BTreeSet;
        for (max_ctx, tile) in [(KV_CHUNK, 512u64), (3 * KV_CHUNK, 256), (2 * KV_CHUNK, 448), (KV_CHUNK, 64)] {
            let max_chunks = max_ctx / KV_CHUNK;
            let keys = q3_tile_keys(max_ctx, tile, max_chunks, true);
            let tails = q3_tail_widths(&keys, tile, true);
            // `settle`: the full tile at every chunk count; the load: each tail at chunk 1; the
            // plan-only pass: the tails' later chunk counts; the routed experts at each width
            let mut attn: BTreeSet<(u64, u64)> =
                crate::core::chunks::recipe_chunk_counts(max_chunks).into_iter().map(|c| (tile, c)).collect();
            attn.extend(tails.iter().map(|&t| (t, 1)));
            attn.extend(q3_later_attn_keys(&keys, tile, max_chunks, true, &tails));
            let widths: BTreeSet<u64> = keys.iter().map(|k| k.0).collect();
            let mut routed: BTreeSet<u64> = widths
                .iter()
                .map(|&w| crate::engine::moe::routed_prefill_rows(w, tile))
                .collect();
            routed.insert(crate::engine::moe::routed_prefill_rows(tile, tile));
            let lens = (1..=3 * tile + 9).chain(max_ctx - 2 * tile..=max_ctx);
            for len in lens {
                let mut pos = 0u64;
                while pos < len {
                    let (rows, t, nch) = q3_tile_at(pos, len - pos, tile, max_ctx, max_chunks, true);
                    assert!(rows >= 1 && rows <= t && pos + t <= max_ctx, "len {len} at {pos}: {rows} of {t}");
                    assert!(attn.contains(&(t, nch)), "len {len} at {pos}: attention T={t} C={nch}");
                    assert!(t == tile || tails.contains(&t), "len {len} at {pos}: embed / DeltaNet T={t}");
                    assert!(
                        routed.contains(&crate::engine::moe::routed_prefill_rows(t.max(rows), tile)),
                        "len {len}: routed experts of T={t}"
                    );
                    pos += rows;
                }
                assert_eq!(pos, len);
            }
            assert!(tails.len() as u64 <= 64 - tile.leading_zeros() as u64 + 2, "{tails:?}");
            // unpadded, the load would take every row count and leave the middle chunk counts
            assert_eq!(q3_tail_widths(&q3_tile_keys(max_ctx, tile, max_chunks, false), tile, false).len() as u64, tile - 1);
        }
    }

    /// Padding stays off where a padded row would reach a statistic: a calibration load. Both
    /// DeltaNet forms stop at the tile's valid rows (see the prefill graph tests).
    #[test]
    fn padding_is_off_for_calibration_only() {
        assert!(q3_tile_pads(false));
        assert!(!q3_tile_pads(true));
    }

    fn qwen3_8b_spec() -> ModelSpec {
        let cfg = r#"{
          "model_type": "qwen3",
          "hidden_size": 4096,
          "intermediate_size": 12288,
          "num_hidden_layers": 36,
          "num_attention_heads": 32,
          "num_key_value_heads": 8,
          "head_dim": 128,
          "vocab_size": 151936,
          "rms_norm_eps": 1e-6,
          "rope_theta": 1000000.0,
          "tie_word_embeddings": false
        }"#;
        ModelSpec::from_config_json(cfg).unwrap()
    }

    fn qwen38_27b_spec() -> ModelSpec {
        let cfg = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
          }
        }"#;
        ModelSpec::from_config_json(cfg).unwrap()
    }

    #[test]
    fn qwen3_8b_graphs_build_and_fingerprint_deterministically() {
        let spec = qwen3_8b_spec();
        spec.validate().unwrap();
        let elfs = vec![("GAUDIUM_A128PREP_G8Q4_ELF".into(), "deadbeef".into())];

        let emb = build_embed_graph(&spec, 16);
        let head = build_head_t1_graph(&spec);
        let pf = build_prefill_attn_layer_graph(&spec, 16, 4096, 1, &elfs);
        let step1 = build_decode_step_graph(&spec, 4096, 1, &elfs);
        let step2 = build_decode_step_graph(&spec, 4096, 1, &elfs);

        assert_eq!(step1.fingerprint("1.24.2"), step2.fingerprint("1.24.2"));
        assert_ne!(pf.fingerprint("1.24.2"), step1.fingerprint("1.24.2"));
        assert_eq!(emb.persistent_tensor_specs().len(), 3);
        assert!(head
            .persistent_tensor_specs()
            .iter()
            .any(|t| t.0 == "tokens"));

        let kv_count = step1
            .persistent_tensor_specs()
            .iter()
            .filter(|t| is_kv_tensor(&t.0))
            .count();
        assert_eq!(kv_count, 72); // 36 layers * (kcache + vcache)
    }

    #[test]
    fn qwen38_27b_hybrid_graphs_cover_48_gdn_and_16_attn_layers() {
        let spec = qwen38_27b_spec();
        spec.validate().unwrap();
        assert_eq!(spec.n_full_attention_layers(), 16);
        assert_eq!(spec.n_linear_layers(), 48);

        let elfs = vec![("GAUDIUM_GDNS_ELF".into(), "cafebabe".into())];
        let pf_lin = build_prefill_linear_layer_graph(&spec, 32, &elfs);
        assert!(pf_lin
            .persistent_tensor_specs()
            .iter()
            .any(|t| t.0 == "L_S_in"));
        assert!(pf_lin
            .persistent_tensor_specs()
            .iter()
            .any(|t| t.0 == "L_S_out"));

        let step = build_decode_step_graph(&spec, 4096, 1, &elfs);
        let specs = step.persistent_tensor_specs();
        let kv_count = specs.iter().filter(|t| is_kv_tensor(&t.0)).count();
        let gdn_s_in = specs.iter().filter(|t| t.0.ends_with("_S_in")).count();
        let gdn_cs_in = specs.iter().filter(|t| t.0.ends_with("_cs_in")).count();
        assert_eq!(kv_count, 32); // 16 full-attention layers * 2
        assert_eq!(gdn_s_in, 48); // 48 linear-attention layers
        assert_eq!(gdn_cs_in, 48);
    }

    #[test]
    fn fp8_fused_kernel_eligibility_pins_current_shapes() {
        use crate::verified::Fp8AddNormPlan;

        let mut gb_fp8 = GraphBuilder::new("test_fp8");
        gb_fp8.set_fp8_weights(true);
        let gb_bf16 = GraphBuilder::new("test_bf16");

        let spec27 = qwen38_27b_spec();
        let spec8 = qwen3_8b_spec();

        // Fused add-norm + FP8 cast plan: 2-output vs 3-output vs unfused.
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec27, true, true, false),
            Fp8AddNormPlan::Fp8AnormOnly {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec27, true, true, true),
            Fp8AddNormPlan::Fp8AnormBoth {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec27, true, false, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec27, false, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_bf16, &spec27, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec8, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {} // norm_plus1 == false
        );

        let mut unaligned = spec27.clone();
        unaligned.hidden = 5120 + 64;
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &unaligned, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );

        let mut too_wide = spec27.clone();
        too_wide.hidden = 6400;
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &too_wide, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );

        let mut moe = spec27.clone();
        moe.n_experts = 128;
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &moe, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );

        // Fused GDN post + FP8 cast: accepts 27B dense Qwen3.5 FP8 on L<l>_, rejects M_/mismatch/BF16.
        assert!(can_fuse_gdn_post_fp8(&gb_fp8, &spec27, "L0_", "L0_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &spec27, "S0_L0_", "L0_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &spec27, "M_", "M_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_bf16, &spec27, "L0_", "L0_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &spec8, "L0_", "L0_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &moe, "L0_", "L0_"));

        let mut bad_gdn_v = spec27.clone();
        bad_gdn_v.gdn_v_heads = 32;
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &bad_gdn_v, "L0_", "L0_"));

        let mut bad_gdn_kdim = spec27.clone();
        bad_gdn_kdim.gdn_k_dim = 64;
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &bad_gdn_kdim, "L0_", "L0_"));

        let mut odd_gdn_v = spec27.clone();
        odd_gdn_v.gdn_v_heads = 47;
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &odd_gdn_v, "L0_", "L0_"));

        // Fused attention post + FP8 cast: accepts 27B single-slot L<l>_ FP8, rejects M_/multi-slot/BF16.
        assert!(can_fuse_attn_post_fp8(&gb_fp8, &spec27, 1, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec27, 1, "M_", "M_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec27, 2, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec27, 0, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec27, 1, "S0_L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_bf16, &spec27, 1, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec8, 1, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &moe, 1, "L3_", "L3_"));
    }

    #[test]
    fn mem_report_covers_prefill_arena_wavefront_vision_prefix_and_vshadow() {
        let mut spec = qwen38_27b_spec();
        spec.n_layers = 4; // 3 GDN + 1 full-attention layer
        spec.fp8_weights = true;
        let vis_cfg = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "image_token_id": 248056,
          "video_token_id": 248057,
          "vision_start_token_id": 248053,
          "vision_end_token_id": 248054,
          "text_config": {
            "rope_parameters": {
              "mrope_interleaved": true,
              "mrope_section": [11, 11, 10],
              "partial_rotary_factor": 0.25,
              "rope_theta": 10000000
            }
          },
          "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 2,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152,
            "in_channels": 3,
            "intermediate_size": 4304,
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 5120,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2
          }
        }"#;
        let vs = crate::vision::VisionSpec::from_json(vis_cfg, None).unwrap();
        let tower =
            crate::vision::vit::VisionTower::plan(vs.clone(), spec.hidden, 1024, 2048, &[1024])
                .unwrap();
        let host_tower = crate::vision::vit::VisionTower::plan_with_device(
            vs,
            spec.hidden,
            8192,
            16_384,
            &[],
            crate::verified::VisDevice::VisHost,
            0,
        )
        .unwrap();

        let (plain_r, plain_total) = hbm_plan_report(&spec, 4096, 64).unwrap();
        assert_eq!(plain_r.total_bytes(), plain_total);
        assert!(plain_r.unclassified().is_empty(), "{:?}", plain_r.unclassified());
        assert!(plain_r.part_bytes("arena") > 0);
        assert!(plain_r.part_bytes("prefill") > 0);

        let (host_r, host_total) =
            hbm_plan_report_with(&spec, 4096, 64, Some(&host_tower), 0, 0, 1).unwrap();
        assert_eq!(host_total, plain_total);
        assert_eq!(host_r.part_bytes("vision"), 0);
        assert!(host_r.matches_plan(host_total));

        let (text_lanes_r, text_lanes_total) =
            hbm_plan_report_with(&spec, 4096, 64, None, 0, 0, 4).unwrap();
        assert!(text_lanes_r.matches_plan(text_lanes_total));
        let (host_lanes_r, host_lanes_total) =
            hbm_plan_report_with(&spec, 4096, 64, Some(&host_tower), 0, 0, 4).unwrap();
        assert_eq!(host_lanes_r.part_bytes("vision"), 0);
        assert!(host_lanes_r.part_bytes("lanes") > text_lanes_r.part_bytes("lanes"));
        assert!(host_lanes_r.matches_plan(host_lanes_total));
        let expected_rope_delta = 3 * 2 * crate::verified::ln_lane_buf_bytes(128 * 4096 * 4);
        assert_eq!(
            host_lanes_r.part_bytes("lanes") - text_lanes_r.part_bytes("lanes"),
            expected_rope_delta
        );

        let (full_r, full_total) =
            hbm_plan_report_with(&spec, 4096, 64, Some(&tower), 2, 96u64 << 30, 1).unwrap();
        assert_eq!(full_r.total_bytes(), full_total);
        assert!(full_r.unclassified().is_empty(), "{:?}", full_r.unclassified());
        assert!(full_r.part_bytes("arena") > 0);
        assert!(full_r.part_bytes("vision") > 0);
        assert!(full_r.part_bytes("prefix") > 0);
        // Retained prepared V (`L_vnat8` in the FP8 s16=2 path) expands the `prefill` part when HBM has room.
        assert!(
            full_r.part_bytes("prefill") > plain_r.part_bytes("prefill"),
            "expected retained V to increase prefill bytes ({} vs {})",
            full_r.part_bytes("prefill"),
            plain_r.part_bytes("prefill")
        );
    }

    #[test]
    fn per_lane_rope_and_extra_rope_fit_estimate() {
        assert!(!use_per_lane_rope(1, true, true));
        assert!(use_per_lane_rope(2, true, true));
        assert!(use_per_lane_rope(3, true, true));
        assert!(use_per_lane_rope(4, true, true));
        assert!(crate::verified::ln_use_per_lane_rope(8, 2, true, true));
        assert!(!crate::verified::ln_use_per_lane_rope(2, 3, true, true));
        assert!(crate::verified::ln_use_per_lane_rope(3, 3, true, true));
        assert!(crate::verified::ln_use_per_lane_rope(4, 3, true, true));
        assert!(!use_per_lane_rope(4, false, true));
        assert!(!use_per_lane_rope(4, true, false));
        assert!(!crate::verified::ln_vision_shares_rope(false, false));
        assert!(!crate::verified::ln_vision_shares_rope(false, true));
        assert!(crate::verified::ln_vision_shares_rope(true, false));
        assert!(!crate::verified::ln_vision_shares_rope(true, true));

        // 1 lane fits without extra RoPE (`shared_1 + lane_bytes <= usable`), while 2 lanes need
        // `extra_per_lane` as well (`shared_1 + 2 * lane_bytes + extra_per_lane > usable`).
        let lane_bytes = 1000;
        let extra_per_lane = 512;
        let shared_1 = 5000;
        let usable = 7200;
        assert_eq!(
            crate::core::lanes::lanes_fit_with_extra(
                lane_bytes,
                extra_per_lane,
                shared_1,
                usable,
                PER_LANE_ROPE_MIN_LANES,
                true,
                true,
            ),
            1
        );
        // Naive shared-inclusive fit understates 0 when charging `extra_per_lane` inside `shared`.
        let shared_2 = shared_1 + extra_per_lane;
        assert!(shared_2 + 2 * lane_bytes > usable);
        assert_eq!(
            crate::core::lanes::lanes_fit(lane_bytes, shared_2, 6100),
            0
        );
        assert_eq!(
            crate::core::lanes::lanes_fit_with_extra(
                lane_bytes,
                extra_per_lane,
                shared_1,
                6100,
                PER_LANE_ROPE_MIN_LANES,
                true,
                true,
            ),
            1
        );
        // Threshold transition at `min_lanes = 3`:
        // 2 lanes cost 100 + 2*20 = 140 (no extra RoPE below threshold);
        // 3 lanes cost 100 + 3*20 + 2*10 = 180 (extra RoPE applies from lane 1 onward).
        assert_eq!(
            crate::core::lanes::lanes_fit_with_extra(20, 10, 100, 140, 3, true, true),
            2
        );
        assert_eq!(
            crate::core::lanes::lanes_fit_with_extra(20, 10, 100, 179, 3, true, true),
            2
        );
        assert_eq!(
            crate::core::lanes::lanes_fit_with_extra(20, 10, 100, 180, 3, true, true),
            3
        );
        // Without vision or decoder RoPE, all 3 lanes fit at 160 without extra RoPE charges.
        assert_eq!(
            crate::core::lanes::lanes_fit_with_extra(20, 10, 100, 160, 3, false, true),
            3
        );
        assert_eq!(
            crate::core::lanes::lanes_fit_with_extra(20, 10, 100, 160, 3, true, false),
            3
        );
    }
}
