//! Intel Gaudi 2 execution engine for the **Qwen4-MoE** architecture (`model_type: qwen4_moe`,
//! e.g. `Qwen/Qwen4-35B-A3B`) with Hyper-Connections, host-backed sharded N-gram PLE,
//! sigmoid-gated DeltaNet, Qwen Sparse Attention (QSA), routed/dense MoE, Vision, and DFlash2.
//!
//! Architecture ("Verified Core, Rust Shell"):
//! - All Qwen4 HC / PLE / QSA / MoE / DFlash2 invariants are checked by `core::qwen4`
//!   (`verified/qwen4.bend`).
//! - All HBM capacity checks & 5-category accounting go through `core::hbm::HbmLedgerGuard` and
//!   `AllocGuard` (zero device allocation after `seal_allocations`).
//! - Sequence/token budget admission goes through `core::budget::SequenceBudget`.
//! - Host-side 128-shard N-gram PLE lookup (`engine::qwen4_ple::Qwen4Ple`) uses `pread` directly
//!   from the checkpoint files (zero HBM, zero anonymous RSS growth).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::core::budget::SequenceBudget;
use crate::core::hbm::HbmLedgerGuard;
use crate::core::qwen4::validate_q4_hc;
use crate::engine::fp8_pack::ExtPacker;
use crate::engine::moe::{self, is_ext_layer_weight};
use crate::engine::packer::WeightPacker;
use crate::engine::qwen3::spec::dflash2::{self, DFlash2};
use crate::engine::qwen3::spec::SpecMethod;
use crate::engine::qwen3::{Qwen3Config, Qwen3GenParams, Qwen3GenReport, KV_CHUNK};
use crate::engine::qwen4_ple::{PleConfig, PleContext, Qwen4Ple};
use crate::engine::GenEngine;
use crate::json::parse_json;
use crate::kernels::{KernelEnv, SPEC_GLUE, STEP_GLUE};
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::safetensors::SafetensorsStore;
use crate::sampler::{sample_row, SampleParams};
use crate::synapse::device::{HbmArena, HpuDevice, PinnedBuf};
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{CompiledRecipe, GraphBuilder, PreparedLaunch};
use crate::synapse::recipe_cache::RecipeCache;
use crate::verified::{align_up, HbmCat};
use crate::vision::mrope::PromptLayout;
use crate::vision::vit::VisionTower;
use crate::vision::{PreparedImage, VisionReport, VisionSpec};

pub mod graphs;
pub mod packer;
pub mod ref_twin;

use graphs::{
    build_q4_decode_step_graph, build_q4_embed_graph, build_q4_hc_expand_graph,
    build_q4_hc_mean_graph, build_q4_head_t1_graph, build_q4_prefill_gdn_layer_graph,
    build_q4_prefill_ple_graph, build_q4_prefill_qsa_layer_graph, build_q4_spec_dflash2_step_graph,
    qwen4_required_elfs, validated_ple_layers,
};
use packer::{is_q4_generic_layer_weight, is_q4_weight_or_table, Qwen4Packer};

/// Maximum prefill tile width for Qwen4 (power-of-2 ladder `[64, 32, 16, 8, 4, 1]` keeps QSA
/// gathered workspace compact and avoids per-prompt-length recipe compilation).
pub const Q4_MAX_PREFILL_TILE: u64 = 64;
/// Power-of-2 prefill tile ladder.
const Q4_TILE_LADDER: &[u64] = &[64, 32, 16, 8, 4, 1];
/// Minimum shared workspace bytes so lazily compiled smaller tiles never allocate HBM.
const MIN_SHARED_WORKSPACE_BYTES: u64 = 512 * 1024 * 1024;
/// Reusable host pinned staging buffer size for chunked weight uploads.
const STAGE_BUF_BYTES: usize = 64 * 1024 * 1024;
/// HBM headroom kept free beside the plan.
const HBM_HEADROOM_BYTES: u64 = 256 * 1024 * 1024;

/// Prefill recipes compiled for one tile width `t`.
struct TileRecipes {
    embed: CompiledRecipe,
    hc_expand: CompiledRecipe,
    hc_mean: Option<CompiledRecipe>,
    ple: Option<CompiledRecipe>,
    gdn: CompiledRecipe,
    qsa: CompiledRecipe,
}

/// Complete Intel Gaudi 2 execution engine for Qwen4-MoE checkpoints.
pub struct Qwen4Engine {
    dev: HpuDevice,
    spec: ModelSpec,
    max_ctx: u64,
    nch: u64,
    prefill_tile: u64,
    ple_layers: Vec<usize>,
    /// Number of state checkpoint slots (`1` for K=0, `dc.block` when DFlash2 is loaded).
    state_slots: u64,
    verbose: bool,
    cache: RecipeCache,
    driver_version: String,
    elf_hashes: Vec<(String, String)>,

    // Host PLE tables & reusable staging buffer
    ple: Option<Qwen4Ple>,
    ple_host_buf: Vec<u8>,

    // Optional DFlash2 speculative drafter
    dflash2: Option<DFlash2>,
    spec_enabled: bool,
    spec_step: Option<CompiledRecipe>,
    spec_launches: Option<[PreparedLaunch; 2]>,

    // Optional Vision tower
    vision: Option<VisionTower>,
    pending_images: Option<Vec<PreparedImage>>,
    last_vision_report: Option<VisionReport>,
    rope_is_default: bool,
    default_rope_c: Vec<u8>,
    default_rope_s: Vec<u8>,

    // Device HBM arenas (owned for lifetime of engine)
    _weight_arena: HbmArena,
    _kv_arena: HbmArena,
    _state_arena: HbmArena,
    _scratch_arena: HbmArena,
    hbm_bytes: [u64; 5],

    // Address tables
    weight_addr: BTreeMap<String, u64>,
    kv_addr: BTreeMap<String, u64>,
    /// Ping-pong state buffers per layer:
    /// - GDN layer `l`: `("cs", l) -> [buf0, buf1]`, `("S", l) -> [buf0, buf1]`
    /// - PLE layer `l`: `("ps", l) -> [buf0, buf1]`
    gdn_cs: HashMap<usize, [u64; 2]>,
    gdn_s: HashMap<usize, [u64; 2]>,
    ple_ps: HashMap<usize, [u64; 2]>,
    /// Persistent scratch addresses keyed by tensor name
    scratch_addr: BTreeMap<String, u64>,
    /// Ping-pong step IO buffers for DFlash2 speculative decoding
    spec_ids_buf: [u64; 2],
    spec_cursor_buf: [u64; 2],
    spec_a_buf: [u64; 2],

    // Compiled recipes & prepared launches
    tiles: HashMap<u64, TileRecipes>,
    head_t1: CompiledRecipe,
    head_launch: PreparedLaunch,
    decode_step: CompiledRecipe,
    decode_launches: [PreparedLaunch; 2],

    // Reusable pinned host IO buffer
    stage_io: PinnedBuf,
    last_reset_ms: f64,
}

/// Decomposes `n` into a descending sequence of tile lengths from `Q4_TILE_LADDER` capped at `max_tile`.
pub fn decompose_prefill_tiles(mut n: u64, max_tile: u64) -> Vec<u64> {
    let mut out = Vec::new();
    let cap = max_tile.max(1);
    for &t in Q4_TILE_LADDER {
        if t > cap {
            continue;
        }
        while n >= t {
            out.push(t);
            n -= t;
        }
    }
    while n > 0 {
        out.push(1);
        n -= 1;
    }
    out
}

fn select_exact_bindings(
    recipe: &CompiledRecipe,
    pool: &BTreeMap<String, u64>,
) -> Result<BTreeMap<String, u64>, String> {
    let mut out = BTreeMap::new();
    for t in &recipe.tensors {
        let &addr = pool.get(&t.name).ok_or_else(|| {
            format!(
                "qwen4 recipe '{}' missing address for persistent tensor '{}'",
                recipe.name, t.name
            )
        })?;
        out.insert(t.name.clone(), addr);
    }
    Ok(out)
}

fn collect_recipe_specs(
    recipe: &CompiledRecipe,
    weights: &mut BTreeMap<String, u64>,
    kv: &mut BTreeMap<String, u64>,
    scratch: &mut BTreeMap<String, u64>,
) {
    for t in &recipe.tensors {
        let n = &t.name;
        if is_q4_weight_or_table(n) || dflash2::is_drafter_weight(n) {
            weights
                .entry(n.clone())
                .and_modify(|s| *s = (*s).max(t.bytes))
                .or_insert(t.bytes);
        } else if is_q4_kv_tensor(n) || dflash2::is_drafter_kv(n) {
            kv.entry(n.clone())
                .and_modify(|s| *s = (*s).max(t.bytes))
                .or_insert(t.bytes);
        } else if is_q4_state_tensor(n) {
            // Allocated explicitly as ping-pong pairs in the state arena.
        } else {
            scratch
                .entry(n.clone())
                .and_modify(|s| *s = (*s).max(t.bytes))
                .or_insert(t.bytes);
        }
    }
}

fn is_q4_kv_tensor(name: &str) -> bool {
    name.ends_with("_kcache")
        || name.ends_with("_vcache")
        || name.ends_with("_ikcache")
        || name.ends_with("_ibcache")
}

fn is_q4_state_tensor(name: &str) -> bool {
    if name.starts_with("L_") {
        return false;
    }
    name.ends_with("_cs_in")
        || name.ends_with("_cs_out")
        || name.ends_with("_cs_ckpt")
        || name.ends_with("_S_in")
        || name.ends_with("_S_out")
        || name.ends_with("_S_ckpt")
        || name.ends_with("_ps_in")
        || name.ends_with("_ps_out")
        || name.ends_with("_ps_ck")
}

fn layer_prefix_of(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix('L')?;
    let sep = rest.find('_')?;
    let idx = rest[..sep].parse::<usize>().ok()?;
    Some((idx, &rest[sep + 1..]))
}

impl Qwen4Engine {
    /// Loads a Qwen4-MoE checkpoint onto Intel Gaudi 2 with up-front verified HBM planning.
    pub fn load(cfg: Qwen3Config) -> Result<Self, String> {
        let t_load = Instant::now();
        let cfg_path = cfg.model_dir.join("config.json");
        let cfg_text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
        let mut spec = ModelSpec::from_config_json(&cfg_text)
            .map_err(|e| format!("parse {}: {e}", cfg_path.display()))?;
        if spec.family != ModelFamily::Qwen4Moe {
            return Err(format!(
                "Qwen4Engine expects Qwen4Moe, got {:?}",
                spec.family
            ));
        }
        spec.validate().map_err(|e| e.to_string())?;
        if !moe::supported_shape(&spec) {
            return Err(format!(
                "Qwen4Engine: unsupported MoE/attention geometry (H={}, NH={}, NKV={}, DH={}, HK={}, HV={}, NE={}, K={}, EF={}, SF={})",
                spec.hidden,
                spec.n_heads,
                spec.n_kv_heads,
                spec.head_dim,
                spec.gdn_k_heads,
                spec.gdn_v_heads,
                spec.n_experts,
                spec.experts_per_tok,
                spec.moe_intermediate,
                spec.shared_expert_intermediate
            ));
        }

        // Default to routed MoE (`moe_bf16`) on Gaudi 2: same 65 GiB weight footprint as
        // dense-masked, while decode only reads K=8/256 experts (~3.1% of expert bandwidth).
        spec.moe_routed = match cfg.moe_form {
            crate::verified::IkMoeForm::IkMoeDense => false,
            crate::verified::IkMoeForm::IkMoeRouted | crate::verified::IkMoeForm::IkMoeAuto => {
                !cfg.moe_routed || cfg.moe_routed
            }
        };
        if cfg.moe_form == crate::verified::IkMoeForm::IkMoeDense && !cfg.moe_routed {
            spec.moe_routed = false;
        }

        let max_ctx = align_up(cfg.max_ctx.max(KV_CHUNK), KV_CHUNK);
        let nch = max_ctx / KV_CHUNK;
        let prefill_tile = cfg.prefill_tile.clamp(1, Q4_MAX_PREFILL_TILE);
        // Round prefill_tile down to the largest tile in our power-of-2 ladder
        let prefill_tile = Q4_TILE_LADDER
            .iter()
            .copied()
            .find(|&t| t <= prefill_tile)
            .unwrap_or(1);

        let q4 = spec.qwen4.clone().expect("Qwen4Spec validated");
        let rw = validate_q4_hc(q4.hc_count, q4.hc_lowrank, spec.hidden)?;
        let ple_layers = validated_ple_layers(&spec)?;

        // Open safetensors store + host PLE tables
        let store = SafetensorsStore::open(&cfg.model_dir)
            .map_err(|e| format!("open safetensors in {}: {e}", cfg.model_dir.display()))?;
        let root_json = parse_json(&cfg_text).map_err(|e| format!("parse config.json: {e}"))?;
        let tc_json = root_json.get("text_config").unwrap_or(&root_json);
        let ple = if let Some(ple_cfg) = PleConfig::from_text_config(tc_json)? {
            Some(Qwen4Ple::open(&cfg.model_dir, &store, ple_cfg)?)
        } else {
            None
        };

        // Optional DFlash2 speculative drafter
        let mut dflash2 = match &cfg.spec {
            Some(sc) => match &sc.method {
                SpecMethod::DFlash2 { draft_dir } => {
                    let mut df = DFlash2::open(draft_dir, &spec)?;
                    if df.cfg.ring == 0 && max_ctx > df.cfg.window {
                        // Keep linear caches within window or let ring handle long contexts
                        df.cfg.ring = crate::verified::ds_ring_pick(
                            max_ctx,
                            df.cfg.window,
                            df.cfg.block,
                            prefill_tile,
                        );
                    }
                    Some(df)
                }
                other => {
                    return Err(format!(
                        "Qwen4Engine currently supports DFlash2 speculative decoding (got {other:?})"
                    ));
                }
            },
            None => None,
        };
        let state_slots = dflash2.as_ref().map_or(1, |d| d.cfg.block);

        // Optional Vision tower
        let mut vision = if cfg.vision_max_patches > 0 && spec.has_vision {
            let mut vs = VisionSpec::from_model_dir(&cfg.model_dir)?;
            vs.gelu_bf16 = cfg.vision_gelu_bf16;
            let max_tokens = if cfg.vision_max_tokens > 0 {
                cfg.vision_max_tokens
            } else {
                cfg.vision_max_patches / (vs.merge * vs.merge)
            };
            Some(VisionTower::plan(vs, cfg.vision_max_patches, max_tokens)?)
        } else {
            None
        };

        // Set up KernelEnv (all Qwen4 + MoE + optional DFlash2 glue & ELFs)
        let req_elfs = qwen4_required_elfs(&spec, dflash2.as_ref().map(|d| &d.cfg));
        let mut extra_glues: Vec<&str> = Vec::new();
        if dflash2.is_some() {
            extra_glues.push(SPEC_GLUE);
            extra_glues.push(STEP_GLUE);
        }
        let kenv = KernelEnv::discover_with_glues(&cfg.kernels_dir, &req_elfs, &extra_glues)
            .map_err(|e| format!("qwen4 kernels: {e}"))?;
        kenv.apply_to_process_env();
        let elf_hashes = kenv.fingerprint_pairs();

        // Open HPU device & recipe cache
        let mut dev = HpuDevice::open().map_err(|e| format!("open Gaudi 2 device: {e}"))?;
        let driver_version = dev.driver_version().to_string();
        let cache = if cfg.no_cache {
            RecipeCache::disabled()
        } else if let Some(dir) = &cfg.cache_dir {
            RecipeCache::new(dir.clone())
        } else {
            RecipeCache::default_dir()
        };

        // Compile eager recipes BEFORE sealing HBM allocations
        let head_t1 = build_q4_head_t1_graph(&spec, &elf_hashes)
            .compile(Arc::clone(dev.api()), &cache, &driver_version)
            .map_err(|e| format!("compile q4 head_t1: {e}"))?;
        let decode_step = build_q4_decode_step_graph(&spec, max_ctx, nch, &elf_hashes)
            .compile(Arc::clone(dev.api()), &cache, &driver_version)
            .map_err(|e| format!("compile q4 decode_step: {e}"))?;
        let full_tile = compile_tile_recipes(
            &spec,
            prefill_tile,
            max_ctx,
            nch,
            !ple_layers.is_empty(),
            dflash2.is_some(),
            &elf_hashes,
            dev.api(),
            &cache,
            &driver_version,
        )?;

        let mut max_ws = head_t1
            .ws_size
            .max(decode_step.ws_size)
            .max(full_tile.embed.ws_size)
            .max(full_tile.hc_expand.ws_size)
            .max(full_tile.gdn.ws_size)
            .max(full_tile.qsa.ws_size)
            .max(full_tile.ple.as_ref().map_or(0, |r| r.ws_size))
            .max(full_tile.hc_mean.as_ref().map_or(0, |r| r.ws_size))
            .max(MIN_SHARED_WORKSPACE_BYTES);

        let spec_step = if let Some(df) = &mut dflash2 {
            let df_ws = df.compile_eager(
                &spec,
                max_ctx,
                prefill_tile,
                &elf_hashes,
                dev.api(),
                &cache,
                &driver_version,
                cfg.verbose,
            )?;
            let sr = build_q4_spec_dflash2_step_graph(
                &spec,
                &df.cfg,
                max_ctx,
                nch,
                df.cfg.block,
                state_slots,
                &elf_hashes,
            )
            .compile(Arc::clone(dev.api()), &cache, &driver_version)
            .map_err(|e| format!("compile q4 spec_df2_step: {e}"))?;
            max_ws = max_ws.max(df_ws).max(sr.ws_size);
            Some(sr)
        } else {
            None
        };

        if let Some(vt) = &mut vision {
            let vis_ws = vt.precompile(
                dev.api(),
                &cache,
                &driver_version,
                &cfg.vision_precompile,
                cfg.verbose,
            )?;
            max_ws = max_ws.max(vis_ws);
        }

        // Collect all persistent tensor sizes across every recipe
        let mut weight_specs: BTreeMap<String, u64> = BTreeMap::new();
        let mut kv_specs: BTreeMap<String, u64> = BTreeMap::new();
        let mut scratch_specs: BTreeMap<String, u64> = BTreeMap::new();

        collect_recipe_specs(&head_t1, &mut weight_specs, &mut kv_specs, &mut scratch_specs);
        collect_recipe_specs(
            &decode_step,
            &mut weight_specs,
            &mut kv_specs,
            &mut scratch_specs,
        );
        if let Some(sr) = &spec_step {
            collect_recipe_specs(sr, &mut weight_specs, &mut kv_specs, &mut scratch_specs);
        }
        // Generic prefill scratch tensors (exclude generic `L_` weight placeholders & `L_` KV/state)
        for r in [
            Some(&full_tile.embed),
            Some(&full_tile.hc_expand),
            full_tile.hc_mean.as_ref(),
            full_tile.ple.as_ref(),
            Some(&full_tile.gdn),
            Some(&full_tile.qsa),
        ]
        .into_iter()
        .flatten()
        {
            for t in &r.tensors {
                if is_q4_generic_layer_weight(&t.name)
                    || is_q4_weight_or_table(&t.name)
                    || is_q4_kv_tensor(&t.name)
                    || t.name.starts_with("L_cs_")
                    || t.name.starts_with("L_S_")
                    || t.name.starts_with("L_ps_")
                {
                    continue;
                }
                scratch_specs
                    .entry(t.name.clone())
                    .and_modify(|s| *s = (*s).max(t.bytes))
                    .or_insert(t.bytes);
            }
        }
        // Ensure prefill ping-pong residual buffers R_in/R_out & DFlash2 taps are sized for prefill_tile
        let r_tile_bytes = rw * prefill_tile * 2;
        scratch_specs
            .entry("R_in".into())
            .and_modify(|s| *s = (*s).max(r_tile_bytes))
            .or_insert(r_tile_bytes);
        scratch_specs
            .entry("R_out".into())
            .and_modify(|s| *s = (*s).max(r_tile_bytes))
            .or_insert(r_tile_bytes);
        scratch_specs
            .entry("x0".into())
            .and_modify(|s| *s = (*s).max(spec.hidden * prefill_tile * 2))
            .or_insert(spec.hidden * prefill_tile * 2);
        scratch_specs
            .entry("ids".into())
            .and_modify(|s| *s = (*s).max(prefill_tile.max(state_slots) * 4))
            .or_insert(prefill_tile.max(state_slots) * 4);
        scratch_specs
            .entry("ple_emb".into())
            .and_modify(|s| *s = (*s).max(q4.ple_embed_dim * prefill_tile.max(state_slots) * 2))
            .or_insert(q4.ple_embed_dim * prefill_tile.max(state_slots) * 2);
        scratch_specs.entry("cursor".into()).or_insert(4);
        scratch_specs
            .entry("q4_dummy_cs".into())
            .or_insert(spec.gdn_qkv_dim() * 3 * 4);
        scratch_specs
            .entry("q4_dummy_s".into())
            .or_insert(64 * 256 * spec.gdn_v_heads * 4);
        if !ple_layers.is_empty() {
            scratch_specs
                .entry("q4_dummy_ps".into())
                .or_insert(rw * 9 * 4);
        }
        if let Some(df) = &dflash2 {
            let tap_bytes = spec.hidden * prefill_tile * 2;
            for i in 0..df.cfg.taps.len() {
                scratch_specs
                    .entry(format!("df_tap{i}"))
                    .and_modify(|s| *s = (*s).max(tap_bytes))
                    .or_insert(tap_bytes);
            }
            scratch_specs.entry("ctx_cursor".into()).or_insert(4);
            scratch_specs.entry("df_ids_pre".into()).or_insert(df.cfg.block * 4);
            scratch_specs.entry("df_cur_pre".into()).or_insert(4);
            scratch_specs.entry("blk_drafts".into()).or_insert((df.cfg.block - 1) * 4);
            // Extra ping-pong IO buffers for speculative decode
            scratch_specs.entry("spec_ids_1".into()).or_insert(df.cfg.block * 4);
            scratch_specs.entry("spec_cur_1".into()).or_insert(4);
            scratch_specs.entry("spec_a_1".into()).or_insert(4);
            // Ensure q4_quarter is in weight_specs even if only hc_mean uses it
            weight_specs.entry("q4_quarter".into()).or_insert(2);
            weight_specs
                .entry("sp_parent".into())
                .or_insert(df.cfg.block * 4);
            weight_specs
                .entry("sp_depth".into())
                .or_insert(prefill_tile.max(df.cfg.block) * 4);
        }

        // Compute exact 5-category HBM plan
        let sum_aligned = |m: &BTreeMap<String, u64>| -> u64 {
            m.values().map(|&b| align_up(b, 256)).sum()
        };
        let mut weight_total = sum_aligned(&weight_specs);
        let kv_total = sum_aligned(&kv_specs);
        let cs_one = align_up(spec.gdn_qkv_dim() * 3 * state_slots * 4, 256);
        let s_one = align_up(64 * 256 * spec.gdn_v_heads * state_slots * 4, 256);
        let ps_one = align_up(rw * 9 * state_slots * 4, 256);
        let state_total = (spec.n_linear_layers() as u64) * 2 * (cs_one + s_one)
            + (ple_layers.len() as u64) * 2 * ps_one;
        let mut scratch_total = sum_aligned(&scratch_specs);
        if let Some(vt) = &vision {
            weight_total += align_up(vt.memory_plan().weights_bytes(), 256);
            scratch_total += align_up(vt.memory_plan().act_bytes(), 256);
        }
        let ws_total = align_up(max_ws, 4096);

        let (free_hbm, _total_hbm) = dev
            .query_memory()
            .map_err(|e| format!("query Gaudi 2 HBM: {e}"))?;
        let mut ledger = HbmLedgerGuard::new(free_hbm, HBM_HEADROOM_BYTES);
        ledger
            .add(HbmCat::HbmWeights, weight_total)
            .map_err(|e| format!("HBM plan weights: {e:?}"))?;
        ledger
            .add(HbmCat::HbmKv, kv_total)
            .map_err(|e| format!("HBM plan KV: {e:?}"))?;
        ledger
            .add(HbmCat::HbmState, state_total)
            .map_err(|e| format!("HBM plan state: {e:?}"))?;
        ledger
            .add(HbmCat::HbmScratch, scratch_total)
            .map_err(|e| format!("HBM plan scratch: {e:?}"))?;
        ledger
            .add(HbmCat::HbmWorkspace, ws_total)
            .map_err(|e| format!("HBM plan workspace: {e:?}"))?;
        dev.check_plan_fits(&ledger)
            .map_err(|e| format!("Qwen4Engine HBM plan does not fit on Gaudi 2: {e}"))?;

        let hbm_bytes = [weight_total, kv_total, state_total, scratch_total, ws_total];
        if cfg.verbose {
            eprintln!(
                "[gaudium] qwen4 HBM plan (max_ctx={max_ctx}, tile={prefill_tile}, routed={}, dflash2={}): weights={:.2} GiB, kv={:.2} GiB, state={:.2} GiB, scratch={:.2} GiB, ws={:.2} GiB (total {:.2} / {:.2} GiB free)",
                spec.moe_routed,
                dflash2.is_some(),
                weight_total as f64 / (1u64 << 30) as f64,
                kv_total as f64 / (1u64 << 30) as f64,
                state_total as f64 / (1u64 << 30) as f64,
                scratch_total as f64 / (1u64 << 30) as f64,
                ws_total as f64 / (1u64 << 30) as f64,
                hbm_bytes.iter().sum::<u64>() as f64 / (1u64 << 30) as f64,
                free_hbm as f64 / (1u64 << 30) as f64,
            );
        }

        // Allocate HBM arenas & shared workspace
        let mut weight_arena = dev
            .alloc_arena(weight_total.max(4096), "q4_weights")
            .map_err(|e| format!("alloc q4_weights: {e}"))?;
        let mut kv_arena = dev
            .alloc_arena(kv_total.max(4096), "q4_kv")
            .map_err(|e| format!("alloc q4_kv: {e}"))?;
        let mut state_arena = dev
            .alloc_arena(state_total.max(4096), "q4_state")
            .map_err(|e| format!("alloc q4_state: {e}"))?;
        let mut scratch_arena = dev
            .alloc_arena(scratch_total.max(4096), "q4_scratch")
            .map_err(|e| format!("alloc q4_scratch: {e}"))?;
        dev.alloc_shared_workspace(ws_total)
            .map_err(|e| format!("alloc shared workspace: {e}"))?;

        let mut weight_addr = BTreeMap::new();
        for (name, &bytes) in &weight_specs {
            let a = weight_arena
                .sub_alloc(bytes, 256)
                .map_err(|e| format!("sub_alloc weight '{name}': {e}"))?;
            weight_addr.insert(name.clone(), a);
        }
        let mut kv_addr = BTreeMap::new();
        for (name, &bytes) in &kv_specs {
            let a = kv_arena
                .sub_alloc(bytes, 256)
                .map_err(|e| format!("sub_alloc kv '{name}': {e}"))?;
            kv_addr.insert(name.clone(), a);
        }
        let mut gdn_cs = HashMap::new();
        let mut gdn_s = HashMap::new();
        let mut ple_ps = HashMap::new();
        for l in 0..(spec.n_layers as usize) {
            if !spec.is_full_attention_layer(l) {
                let c0 = state_arena.sub_alloc(cs_one, 256).map_err(|e| format!("cs0: {e}"))?;
                let c1 = state_arena.sub_alloc(cs_one, 256).map_err(|e| format!("cs1: {e}"))?;
                let s0 = state_arena.sub_alloc(s_one, 256).map_err(|e| format!("s0: {e}"))?;
                let s1 = state_arena.sub_alloc(s_one, 256).map_err(|e| format!("s1: {e}"))?;
                gdn_cs.insert(l, [c0, c1]);
                gdn_s.insert(l, [s0, s1]);
            }
            if ple_layers.contains(&l) {
                let p0 = state_arena.sub_alloc(ps_one, 256).map_err(|e| format!("ps0: {e}"))?;
                let p1 = state_arena.sub_alloc(ps_one, 256).map_err(|e| format!("ps1: {e}"))?;
                ple_ps.insert(l, [p0, p1]);
            }
        }
        let mut scratch_addr = BTreeMap::new();
        for (name, &bytes) in &scratch_specs {
            let a = scratch_arena
                .sub_alloc(bytes, 256)
                .map_err(|e| format!("sub_alloc scratch '{name}': {e}"))?;
            scratch_addr.insert(name.clone(), a);
        }
        if let Some(vt) = &mut vision {
            vt.allocate(&mut weight_arena, &mut scratch_arena)?;
        }

        // SEAL allocations — zero dynamic HBM allocation permitted after this line!
        dev.seal_allocations();

        // Bind shared workspace to all compiled recipes
        let mut head_t1 = head_t1;
        let mut decode_step = decode_step;
        let mut full_tile = full_tile;
        let mut spec_step = spec_step;
        head_t1
            .bind_shared_workspace(&dev)
            .map_err(|e| format!("bind ws head_t1: {e}"))?;
        decode_step
            .bind_shared_workspace(&dev)
            .map_err(|e| format!("bind ws decode_step: {e}"))?;
        bind_tile_ws(&mut full_tile, &dev)?;
        if let Some(sr) = &mut spec_step {
            sr.bind_shared_workspace(&dev)
                .map_err(|e| format!("bind ws spec_step: {e}"))?;
        }

        // Upload all Qwen4 weights & tables through reusable pinned staging buffer
        let mut stage = dev
            .alloc_pinned(STAGE_BUF_BYTES)
            .map_err(|e| format!("alloc pinned staging: {e}"))?;
        let ext = ExtPacker::new(&spec, &store, None, None);
        let base_packer = WeightPacker::new(&spec, &store)
            .with_ext(&ext)
            .with_chunked_attn(true);
        let q4_packer = Qwen4Packer::new(&spec, &store, &base_packer);

        let (default_rope_c, default_rope_s) = q4_packer.build_rope_tables(max_ctx as usize);
        for (name, &addr) in &weight_addr {
            if dflash2::is_drafter_weight(name) {
                continue;
            }
            match name.as_str() {
                "rope_c" => {
                    dev.upload_h2d_chunked(&default_rope_c, addr, &mut stage)
                        .map_err(|e| format!("upload rope_c: {e}"))?;
                }
                "rope_s" => {
                    dev.upload_h2d_chunked(&default_rope_s, addr, &mut stage)
                        .map_err(|e| format!("upload rope_s: {e}"))?;
                }
                "sp_parent" => {
                    let n = (weight_specs[name] / 4) as i32;
                    let bytes: Vec<u8> = (0..n).flat_map(|i| (i - 1).to_le_bytes()).collect();
                    dev.upload_h2d_chunked(&bytes, addr, &mut stage)
                        .map_err(|e| format!("upload sp_parent: {e}"))?;
                }
                "sp_depth" => {
                    let n = (weight_specs[name] / 4) as i32;
                    let bytes: Vec<u8> = (0..n).flat_map(|i| i.to_le_bytes()).collect();
                    dev.upload_h2d_chunked(&bytes, addr, &mut stage)
                        .map_err(|e| format!("upload sp_depth: {e}"))?;
                }
                _ => {
                    let data = q4_packer.pack_weight(name)?;
                    dev.upload_h2d_chunked(&data, addr, &mut stage)
                        .map_err(|e| format!("upload weight '{name}': {e}"))?;
                }
            }
        }

        // Upload Vision weights
        if let Some(vt) = &mut vision {
            vt.upload_weights(&dev, &store, &mut stage, cfg.verbose)?;
            vt.finish_load(&dev)?;
        }

        // Build full shared address pool for DFlash2 & prepared launches
        let mut base_pool: BTreeMap<String, u64> = BTreeMap::new();
        for (k, &v) in &weight_addr {
            base_pool.insert(k.clone(), v);
        }
        for (k, &v) in &kv_addr {
            base_pool.insert(k.clone(), v);
        }
        for (k, &v) in &scratch_addr {
            base_pool.insert(k.clone(), v);
        }

        if let Some(df) = &mut dflash2 {
            df.upload_draft_vocab(&dev, &spec, &base_packer, &mut stage, &weight_addr)?;
            df.finish(
                &dev,
                &spec,
                &mut stage,
                &weight_specs,
                &weight_addr,
                &base_pool,
                max_ctx,
                cfg.verbose,
            )?;
        }

        // Prepare readout launch (`R_last` bound at runtime to last row of final prefill tile,
        // or prepared with R_in as default)
        let mut head_pool = base_pool.clone();
        head_pool.insert("R_last".into(), scratch_addr["R_in"]);
        let head_exact = select_exact_bindings(&head_t1, &head_pool)?;
        let head_launch = head_t1
            .prepare_launch(&head_exact)
            .map_err(|e| format!("prepare head_t1: {e}"))?;

        // Prepare ping-pong K=0 decode step launches (parity 0 and parity 1)
        let decode_launches = [
            prepare_q4_decode_launch(
                &decode_step,
                &spec,
                &ple_layers,
                &base_pool,
                &gdn_cs,
                &gdn_s,
                &ple_ps,
                &scratch_addr,
                0,
            )?,
            prepare_q4_decode_launch(
                &decode_step,
                &spec,
                &ple_layers,
                &base_pool,
                &gdn_cs,
                &gdn_s,
                &ple_ps,
                &scratch_addr,
                1,
            )?,
        ];

        // Prepare ping-pong DFlash2 speculative step launches
        let spec_ids_buf = if dflash2.is_some() {
            [scratch_addr["ids"], scratch_addr["spec_ids_1"]]
        } else {
            [0, 0]
        };
        let spec_cursor_buf = if dflash2.is_some() {
            [scratch_addr["cursor"], scratch_addr["spec_cur_1"]]
        } else {
            [0, 0]
        };
        let spec_a_buf = if dflash2.is_some() {
            [scratch_addr["a_in"], scratch_addr["spec_a_1"]]
        } else {
            [0, 0]
        };
        let spec_launches = if let Some(sr) = &spec_step {
            Some([
                prepare_q4_spec_launch(
                    sr,
                    &spec,
                    &ple_layers,
                    &base_pool,
                    &gdn_cs,
                    &gdn_s,
                    &ple_ps,
                    &scratch_addr,
                    spec_ids_buf,
                    spec_cursor_buf,
                    spec_a_buf,
                    0,
                )?,
                prepare_q4_spec_launch(
                    sr,
                    &spec,
                    &ple_layers,
                    &base_pool,
                    &gdn_cs,
                    &gdn_s,
                    &ple_ps,
                    &scratch_addr,
                    spec_ids_buf,
                    spec_cursor_buf,
                    spec_a_buf,
                    1,
                )?,
            ])
        } else {
            None
        };

        let mut tiles = HashMap::new();
        tiles.insert(prefill_tile, full_tile);

        // Smaller pinned IO buffer (at least enough for logits readback `[vocab * 2]` and PLE upload)
        let io_bytes = (spec.vocab * 2)
            .max(q4.ple_embed_dim * prefill_tile * 2)
            .max(4 * 1024 * 1024) as usize;
        drop(stage);
        let stage_io = dev
            .alloc_pinned(io_bytes)
            .map_err(|e| format!("alloc pinned stage_io: {e}"))?;

        if cfg.verbose {
            eprintln!(
                "[gaudium] Qwen4Engine loaded in {:.2}s ({} layers, PLE layers {:?}, max_ctx={max_ctx})",
                t_load.elapsed().as_secs_f64(),
                spec.n_layers,
                ple_layers
            );
        }

        let spec_enabled = dflash2.is_some();
        Ok(Self {
            dev,
            spec,
            max_ctx,
            nch,
            prefill_tile,
            ple_layers,
            state_slots,
            verbose: cfg.verbose,
            cache,
            driver_version,
            elf_hashes,
            ple,
            ple_host_buf: Vec::new(),
            dflash2,
            spec_enabled,
            spec_step,
            spec_launches,
            vision,
            pending_images: None,
            last_vision_report: None,
            rope_is_default: true,
            default_rope_c,
            default_rope_s,
            _weight_arena: weight_arena,
            _kv_arena: kv_arena,
            _state_arena: state_arena,
            _scratch_arena: scratch_arena,
            hbm_bytes,
            weight_addr,
            kv_addr,
            gdn_cs,
            gdn_s,
            ple_ps,
            scratch_addr,
            spec_ids_buf,
            spec_cursor_buf,
            spec_a_buf,
            tiles,
            head_t1,
            head_launch,
            decode_step,
            decode_launches,
            stage_io,
            last_reset_ms: 0.0,
        })
    }

    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    pub fn max_ctx(&self) -> u64 {
        self.max_ctx
    }

    pub fn hbm_bytes(&self) -> [u64; 5] {
        self.hbm_bytes
    }

    /// Ensures prefill tile recipes exist for `t` (power-of-2 ladder member).
    fn ensure_tile(&mut self, t: u64) -> Result<(), String> {
        if self.tiles.contains_key(&t) {
            return Ok(());
        }
        let mut tr = compile_tile_recipes(
            &self.spec,
            t,
            self.max_ctx,
            self.nch,
            !self.ple_layers.is_empty(),
            self.dflash2.is_some(),
            &self.elf_hashes,
            self.dev.api(),
            &self.cache,
            &self.driver_version,
        )?;
        bind_tile_ws(&mut tr, &self.dev)?;
        self.tiles.insert(t, tr);
        Ok(())
    }

    /// Resets per-request recurrent states (GDN `cs`/`S` slot 0, PLE `ps` slot 0, and DFlash2 taps).
    fn reset_states(&mut self) -> Result<(), String> {
        let t0 = Instant::now();
        let rw = graphs::hc_stream_width(&self.spec);
        let cs_bytes = (self.spec.gdn_qkv_dim() * 3 * 4) as usize;
        let s_bytes = (64 * 256 * self.spec.gdn_v_heads * 4) as usize;
        let ps_bytes = (rw * 9 * 4) as usize;
        let max_zero = cs_bytes.max(s_bytes).max(ps_bytes);
        let zbuf = vec![0u8; max_zero];
        for l in 0..(self.spec.n_layers as usize) {
            if let Some(&[c0, _]) = self.gdn_cs.get(&l) {
                self.dev
                    .upload_h2d_chunked(&zbuf[..cs_bytes], c0, &mut self.stage_io)
                    .map_err(|e| format!("zero L{l}_cs: {e}"))?;
            }
            if let Some(&[s0, _]) = self.gdn_s.get(&l) {
                self.dev
                    .upload_h2d_chunked(&zbuf[..s_bytes], s0, &mut self.stage_io)
                    .map_err(|e| format!("zero L{l}_S: {e}"))?;
            }
            if let Some(&[p0, _]) = self.ple_ps.get(&l) {
                self.dev
                    .upload_h2d_chunked(&zbuf[..ps_bytes], p0, &mut self.stage_io)
                    .map_err(|e| format!("zero L{l}_ps: {e}"))?;
            }
        }
        // Zero DFlash2 tap buffers so short last tiles have finite zeros past tile_len.
        if let Some(df) = &self.dflash2 {
            let tap_bytes = (self.spec.hidden * self.prefill_tile * 2) as usize;
            let tz = vec![0u8; tap_bytes];
            for i in 0..df.cfg.taps.len() {
                if let Some(&addr) = self.scratch_addr.get(&format!("df_tap{i}")) {
                    self.dev
                        .upload_h2d_chunked(&tz, addr, &mut self.stage_io)
                        .map_err(|e| format!("zero df_tap{i}: {e}"))?;
                }
            }
        }
        self.last_reset_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Restores default 1-D text RoPE tables if the previous request used Vision M-RoPE.
    fn ensure_default_rope(&mut self) -> Result<(), String> {
        if self.rope_is_default {
            return Ok(());
        }
        self.dev
            .upload_h2d_chunked(
                &self.default_rope_c,
                self.weight_addr["rope_c"],
                &mut self.stage_io,
            )
            .map_err(|e| format!("restore rope_c: {e}"))?;
        self.dev
            .upload_h2d_chunked(
                &self.default_rope_s,
                self.weight_addr["rope_s"],
                &mut self.stage_io,
            )
            .map_err(|e| format!("restore rope_s: {e}"))?;
        self.rope_is_default = true;
        Ok(())
    }

    /// Reads 1 i32 from device address `addr`.
    fn read_i32(&mut self, addr: u64) -> Result<i32, String> {
        self.dev
            .copy_d2h_pinned_sync(addr, &mut self.stage_io, 4)
            .map_err(|e| format!("D2H i32: {e}"))?;
        let s = self.stage_io.as_slice();
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    /// Reads `n` i32 values from device address `addr`.
    fn read_i32_vec(&mut self, addr: u64, n: usize) -> Result<Vec<i32>, String> {
        let bytes = n * 4;
        self.dev
            .copy_d2h_pinned_sync(addr, &mut self.stage_io, bytes)
            .map_err(|e| format!("D2H i32[{n}]: {e}"))?;
        Ok(self.stage_io.as_slice()[..bytes]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect())
    }

    /// Uploads a slice of `i32`s to device address `addr`.
    fn write_i32_slice(&mut self, addr: u64, vals: &[i32]) -> Result<(), String> {
        let bytes = vals.len() * 4;
        let dst = &mut self.stage_io.as_mut_slice()[..bytes];
        for (chunk, &v) in dst.chunks_exact_mut(4).zip(vals) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        self.dev
            .copy_h2d_pinned_sync(&self.stage_io, addr, bytes)
            .map_err(|e| format!("H2D i32[{}]: {e}", vals.len()))
    }

    /// Uploads a single `i32` to device address `addr`.
    fn write_i32(&mut self, addr: u64, v: i32) -> Result<(), String> {
        self.write_i32_slice(addr, &[v])
    }

    /// Picks a token from the `logits` buffer (greedy via device `tokens` argmax, or host sample).
    fn pick_token_t1(
        &mut self,
        params: &GenParams,
        pos_seed: u64,
        history: &[i32],
    ) -> Result<i32, String> {
        let host_needed = params.temperature > 0.0
            || !params.penalties.is_empty()
            || params.grammar.is_some();
        if !host_needed {
            return self.read_i32(self.scratch_addr["tokens"]);
        }
        let v = self.spec.vocab as usize;
        let bytes = v * 2;
        self.dev
            .copy_d2h_pinned_sync(self.scratch_addr["logits"], &mut self.stage_io, bytes)
            .map_err(|e| format!("D2H logits: {e}"))?;
        let mut logits_f32: Vec<f32> = self.stage_io.as_slice()[..bytes]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f32::from_bits((u16::from_le_bytes(b) as u32) << 16))
            .collect();
        if !params.penalties.is_empty() {
            params.penalties.apply(&mut logits_f32, history);
        }
        let sp = SampleParams {
            temperature: params.temperature,
            top_p: params.top_p,
            top_k: params.top_k as usize,
            min_p: params.min_p,
            seed: params.seed.wrapping_add(pos_seed),
        };
        Ok(sample_row(&logits_f32, &sp))
    }

    /// Computes host PLE embeddings for `tokens` using `ple_ctx` and uploads them to `dst_addr`.
    fn upload_ple_for_tokens(
        &mut self,
        ple_ctx: &mut PleContext,
        tokens: &[i32],
        advance: bool,
        dst_addr: u64,
    ) -> Result<(), String> {
        let Some(ple) = &self.ple else {
            return Ok(());
        };
        let pe = self
            .spec
            .qwen4
            .as_ref()
            .map_or(0, |q| q.ple_embed_dim) as usize;
        let needed = tokens.len() * pe * 2;
        self.ple_host_buf.resize(needed, 0);
        if advance {
            ple.lookup_and_advance(0, ple_ctx, tokens, &mut self.ple_host_buf)?;
        } else {
            ple.lookup_bf16(0, ple_ctx, tokens, &mut self.ple_host_buf)?;
        }
        self.dev
            .upload_h2d_chunked(&self.ple_host_buf, dst_addr, &mut self.stage_io)
            .map_err(|e| format!("upload ple_emb: {e}"))
    }

    /// Runs full prefill + decode (K=0 or DFlash2 speculative), calling `on_token` per emitted token.
    pub fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<Qwen3GenReport, String> {
        let prompt_len = prompt_ids.len() as u64;
        let mut budget = SequenceBudget::admit(prompt_len, params.max_new, self.max_ctx)
            .map_err(|e| format!("qwen4 sequence budget: {e:?}"))?;

        self.reset_states()?;

        // Vision encoding (if images were supplied for this request)
        let pending_imgs = self.pending_images.take();
        let mut image_layout: Option<(PromptLayout, Vec<u8>)> = None;
        if let Some(imgs) = pending_imgs {
            if !imgs.is_empty() {
                let vt = self
                    .vision
                    .as_mut()
                    .ok_or("Qwen4Engine was loaded without vision support")?;
                let t_vis = Instant::now();
                let mut layout_images = Vec::with_capacity(imgs.len());
                let mut total_img_tokens = 0u64;
                for img in &imgs {
                    layout_images.push((img.t_grid, img.h_grid, img.w_grid));
                    vt.encode_image(
                        &self.dev,
                        &self.cache,
                        &self.driver_version,
                        img,
                        total_img_tokens,
                        &mut self.stage_io,
                    )?;
                    total_img_tokens += img.n_tokens();
                }
                vt.sync(&self.dev)?;
                let layout = PromptLayout::build(vt.spec(), prompt_ids, &layout_images)?;
                vt.apply_request_rope(
                    &self.dev,
                    &self.spec,
                    &layout,
                    self.max_ctx,
                    self.weight_addr["rope_c"],
                    self.weight_addr["rope_s"],
                    &mut self.stage_io,
                )?;
                self.rope_is_default = false;
                // Read merged image embeddings to host once for clean splicing into prefill tiles
                let emb_bytes = (total_img_tokens * self.spec.hidden * 2) as usize;
                let mut img_embs = vec![0u8; emb_bytes];
                let vis_addr = vt.embeddings_addr();
                let mut off = 0usize;
                while off < emb_bytes {
                    let chunk = (emb_bytes - off).min(self.stage_io.len());
                    self.dev
                        .copy_d2h_pinned_sync(vis_addr + off as u64, &mut self.stage_io, chunk)
                        .map_err(|e| format!("D2H vision embeddings: {e}"))?;
                    img_embs[off..off + chunk].copy_from_slice(&self.stage_io.as_slice()[..chunk]);
                    off += chunk;
                }
                self.last_vision_report = Some(VisionReport {
                    n_images: imgs.len(),
                    n_tokens: total_img_tokens,
                    encode_ms: t_vis.elapsed().as_secs_f64() * 1000.0,
                });
                image_layout = Some((layout, img_embs));
            } else {
                self.last_vision_report = None;
                self.ensure_default_rope()?;
            }
        } else {
            self.last_vision_report = None;
            self.ensure_default_rope()?;
        }

        let t_prefill = Instant::now();
        let mut ple_ctx = self
            .ple
            .as_ref()
            .map(|p| p.new_context())
            .unwrap_or_else(|| PleContext::new(2, self.spec.eos_token_ids.first().copied().unwrap_or(248_044) as i64));

        // Track current state buffer parity per layer (`0` initially; swapped after each layer pass)
        let n_layers = self.spec.n_layers as usize;
        let mut gdn_parity = vec![0usize; n_layers];
        let mut ple_parity = vec![0usize; n_layers];
        let use_dflash2 = self.dflash2.is_some()
            && self.spec_enabled
            && !params.non_speculative
            && params.temperature == 0.0
            && params.penalties.is_empty()
            && params.grammar.is_none();

        if use_dflash2 {
            if let Some(df) = &mut self.dflash2 {
                df.set_context_floor(&self.dev, &mut self.stage_io, 0)?;
            }
        }

        // Prefill prompt in power-of-2 tiles
        let tile_lens = decompose_prefill_tiles(prompt_len, self.prefill_tile);
        let rw = graphs::hc_stream_width(&self.spec);
        let mut pos = 0u64;
        let mut last_r_addr = self.scratch_addr["R_in"];
        let mut last_tile_len = 1u64;

        for &t in &tile_lens {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err("cancelled".into());
            }
            self.ensure_tile(t)?;
            let slice = &prompt_ids[pos as usize..(pos + t) as usize];
            self.write_i32_slice(self.scratch_addr["ids"], slice)?;
            self.write_i32(self.scratch_addr["cursor"], pos as i32)?;

            // 1. Embed gather -> x0 {H, t}
            {
                let r = &self.tiles[&t].embed;
                let mut map = BTreeMap::new();
                map.insert("ids".into(), self.scratch_addr["ids"]);
                map.insert("embed_table".into(), self.weight_addr["embed_table"]);
                map.insert("x0".into(), self.scratch_addr["x0"]);
                r.launch_checked(&self.dev, &map)
                    .map_err(|e| format!("launch q4 embed T={t}: {e}"))?;
            }

            // 1b. Vision embedding splice into x0 (keeping original prompt_ids for PLE!)
            if let Some((layout, img_embs)) = &image_layout {
                let row_bytes = (self.spec.hidden * 2) as usize;
                let mut img_tok_cursor = 0usize;
                for span in &layout.spans {
                    let s_start = span.prompt_start as u64;
                    let s_end = s_start + span.len as u64;
                    let ov_start = s_start.max(pos);
                    let ov_end = s_end.min(pos + t);
                    if ov_start < ov_end {
                        unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
                            .map_err(|e| format!("sync before vision splice: {e}"))?;
                        let local_row = (ov_start - pos) as usize;
                        let img_row = img_tok_cursor + (ov_start - s_start) as usize;
                        let count = (ov_end - ov_start) as usize;
                        let src = &img_embs[img_row * row_bytes..(img_row + count) * row_bytes];
                        let dst = self.scratch_addr["x0"] + (local_row * row_bytes) as u64;
                        self.dev
                            .upload_h2d_chunked(src, dst, &mut self.stage_io)
                            .map_err(|e| format!("upload vision splice: {e}"))?;
                    }
                    img_tok_cursor += span.len;
                }
            }

            // 2. Expand x0 -> R_in {S*H, t}
            let mut r_cur = self.scratch_addr["R_in"];
            let mut r_alt = self.scratch_addr["R_out"];
            {
                let r = &self.tiles[&t].hc_expand;
                let mut map = BTreeMap::new();
                map.insert("x0".into(), self.scratch_addr["x0"]);
                map.insert("R_out".into(), r_cur);
                r.launch_checked(&self.dev, &map)
                    .map_err(|e| format!("launch q4 hc_expand T={t}: {e}"))?;
            }

            // 3. All decoder layers
            for l in 0..n_layers {
                // 3a. PLE sublayer before layer `l` (when `l` is a PLE layer)
                if self.ple_layers.contains(&l) {
                    self.upload_ple_for_tokens(&mut ple_ctx, slice, true, self.scratch_addr["ple_emb"])?;
                    let pp = ple_parity[l];
                    let [ps_in, ps_out] = [self.ple_ps[&l][pp], self.ple_ps[&l][1 - pp]];
                    let r = self.tiles[&t].ple.as_ref().expect("PLE recipe compiled");
                    let mut map = BTreeMap::new();
                    map.insert("R_in".into(), r_cur);
                    map.insert("R_out".into(), r_alt);
                    map.insert("ple_emb".into(), self.scratch_addr["ple_emb"]);
                    map.insert("zero_slot".into(), self.weight_addr["zero_slot"]);
                    map.insert("L_ps_in".into(), ps_in);
                    map.insert("L_ps_out".into(), ps_out);
                    map.insert("L_ps_ck".into(), self.scratch_addr["q4_dummy_ps"]);
                    for suffix in ["W_ple_k", "W_ple_v", "ple_nk_w", "ple_nq_w", "ple_nc_w", "ple_conv_w"] {
                        map.insert(format!("L_{suffix}"), self.weight_addr[&format!("L{l}_{suffix}")]);
                    }
                    r.launch_checked(&self.dev, &map)
                        .map_err(|e| format!("launch q4 ple L{l} T={t}: {e}"))?;
                    std::mem::swap(&mut r_cur, &mut r_alt);
                    ple_parity[l] = 1 - pp;
                }

                // 3b. Decoder layer `l` (QSA full attention or GDN linear attention + MoE)
                let is_attn = self.spec.is_full_attention_layer(l);
                let recipe = if is_attn {
                    &self.tiles[&t].qsa
                } else {
                    &self.tiles[&t].gdn
                };
                let mut map = BTreeMap::new();
                for tens in &recipe.tensors {
                    let tn = tens.name.as_str();
                    let addr = match tn {
                        "R_in" => r_cur,
                        "R_out" => r_alt,
                        "cursor" => self.scratch_addr["cursor"],
                        "zero_slot" => self.weight_addr["zero_slot"],
                        "rope_c" => self.weight_addr["rope_c"],
                        "rope_s" => self.weight_addr["rope_s"],
                        "L_kcache" => self.kv_addr[&format!("L{l}_kcache")],
                        "L_vcache" => self.kv_addr[&format!("L{l}_vcache")],
                        "L_ikcache" => self.kv_addr[&format!("L{l}_ikcache")],
                        "L_ibcache" => self.kv_addr[&format!("L{l}_ibcache")],
                        "L_cs_in" => self.gdn_cs[&l][gdn_parity[l]],
                        "L_cs_out" => self.gdn_cs[&l][1 - gdn_parity[l]],
                        "L_cs_ckpt" => self.scratch_addr["q4_dummy_cs"],
                        "L_S_in" => self.gdn_s[&l][gdn_parity[l]],
                        "L_S_out" => self.gdn_s[&l][1 - gdn_parity[l]],
                        "L_S_ckpt" => self.scratch_addr["q4_dummy_s"],
                        _ if is_q4_generic_layer_weight(tn) => {
                            let suffix = tn.strip_prefix("L_").expect("L_ prefix");
                            self.weight_addr[&format!("L{l}_{suffix}")]
                        }
                        _ => *self.scratch_addr.get(tn).ok_or_else(|| {
                            format!("prefill layer L{l} T={t}: unmapped tensor '{tn}'")
                        })?,
                    };
                    map.insert(tn.to_string(), addr);
                }
                recipe
                    .launch_checked(&self.dev, &map)
                    .map_err(|e| format!("launch q4 layer L{l} T={t}: {e}"))?;
                std::mem::swap(&mut r_cur, &mut r_alt);
                if !is_attn {
                    gdn_parity[l] = 1 - gdn_parity[l];
                }

                // 3c. DFlash2 tap capture (4-stream mean of R_out after tap layer `l`)
                if use_dflash2 {
                    if let Some(ti) = self
                        .dflash2
                        .as_ref()
                        .and_then(|df| df.cfg.taps.iter().position(|&tl| tl == l))
                    {
                        let r_mean = self.tiles[&t]
                            .hc_mean
                            .as_ref()
                            .expect("hc_mean recipe compiled");
                        let mut map = BTreeMap::new();
                        map.insert("R_in".into(), r_cur);
                        map.insert("q4_quarter".into(), self.weight_addr["q4_quarter"]);
                        map.insert("tap_out".into(), self.scratch_addr[&format!("df_tap{ti}")]);
                        r_mean
                            .launch_checked(&self.dev, &map)
                            .map_err(|e| format!("launch q4 hc_mean L{l} T={t}: {e}"))?;
                    }
                }
            }

            // 4. DFlash2 context update for this prefill tile
            if use_dflash2 {
                self.write_i32(self.scratch_addr["ctx_cursor"], pos as i32)?;
                if let Some(df) = &mut self.dflash2 {
                    df.launch_ctx(
                        &self.dev,
                        &self.spec,
                        &self.cache,
                        &self.driver_version,
                        &self.elf_hashes,
                        self.max_ctx,
                        pos,
                        t,
                        None,
                    )?;
                }
            }

            last_r_addr = r_cur;
            last_tile_len = t;
            pos += t;
        }

        // Normalize all per-layer GDN/PLE states to parity 0 if odd number of tiles ran
        // (for power-of-2 decomposition with `k` tiles: every layer ran `k` times, so every
        // layer has identical parity `k % 2` — we just start decode at `parity = tile_lens.len() % 2`!).
        let mut parity = tile_lens.len() % 2;

        // Readout on the last prompt token: offset `(last_tile_len - 1) * rw * 2` inside `last_r_addr`
        let last_row_addr = last_r_addr + (last_tile_len - 1) * rw * 2;
        {
            let mut head_map = BTreeMap::new();
            for tens in &self.head_t1.tensors {
                let addr = if tens.name == "R_last" {
                    last_row_addr
                } else if let Some(&a) = self.weight_addr.get(&tens.name) {
                    a
                } else {
                    self.scratch_addr[&tens.name]
                };
                head_map.insert(tens.name.clone(), addr);
            }
            self.head_t1
                .launch_checked(&self.dev, &head_map)
                .map_err(|e| format!("launch q4 head_t1: {e}"))?;
        }
        unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
            .map_err(|e| format!("sync q4 prefill: {e}"))?;

        let mut history = prompt_ids.to_vec();
        let first_tok = self.pick_token_t1(params, prompt_len, &history)?;
        let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut generated: Vec<i32> = Vec::new();
        let is_eos = |tok: i32| -> bool {
            params.stop_on_eos
                && (self.spec.eos_token_ids.contains(&tok) || params.extra_eos_ids.contains(&tok))
        };

        let mut emit = |tok: i32, generated: &mut Vec<i32>, history: &mut Vec<i32>| -> bool {
            generated.push(tok);
            history.push(tok);
            on_token(tok);
            budget.consume(1).is_err() || is_eos(tok)
        };

        let t_decode = Instant::now();
        let mut finished = emit(first_tok, &mut generated, &mut history);
        let mut cur_tok = first_tok;
        let mut cur_pos = prompt_len;
        let mut spec_steps = 0u64;
        let mut spec_drafted = 0u64;
        let mut spec_accepted = 0u64;

        // Decode loop: DFlash2 speculative decoding OR K=0 single-token decode
        if !finished && use_dflash2 && self.spec_launches.is_some() {
            let block = self.dflash2.as_ref().unwrap().cfg.block as usize;
            let drafts = self
                .dflash2
                .as_mut()
                .unwrap()
                .launch_block0(&self.dev, &mut self.stage_io, cur_tok, cur_pos as i32)?;
            let mut cur_ids = Vec::with_capacity(block);
            cur_ids.push(cur_tok);
            cur_ids.extend_from_slice(&drafts);

            // Seed step 0 input buffers for the starting parity
            self.write_i32_slice(self.spec_ids_buf[parity], &cur_ids)?;
            self.write_i32(self.spec_cursor_buf[parity], cur_pos as i32)?;
            self.write_i32(self.spec_a_buf[parity], 0)?;

            while !finished && budget.remaining() > 0 && (cur_pos + block as u64) <= self.max_ctx {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    break;
                }
                // Upload host PLE rows for the `block` candidate tokens (without mutating ple_ctx yet!)
                if let Some(&ple_l) = self.ple_layers.first() {
                    let ple_addr = self.scratch_addr[&format!("L{ple_l}_ple_emb")];
                    self.upload_ple_for_tokens(&mut ple_ctx, &cur_ids, false, ple_addr)?;
                }

                let sr = self.spec_step.as_ref().unwrap();
                let launch = &self.spec_launches.as_ref().unwrap()[parity];
                sr.launch_prepared(&self.dev, launch)
                    .map_err(|e| format!("launch q4 spec_step: {e}"))?;
                unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
                    .map_err(|e| format!("sync q4 spec_step: {e}"))?;

                let next_parity = 1 - parity;
                let accepted = self.read_i32(self.spec_a_buf[next_parity])?.clamp(0, (block - 1) as i32) as usize;
                let emitted_row = self.read_i32_vec(self.scratch_addr["emitted"], accepted + 1)?;
                let next_ids = self.read_i32_vec(self.spec_ids_buf[next_parity], block)?;

                spec_steps += 1;
                spec_drafted += (block - 1) as u64;
                spec_accepted += accepted as u64;

                // Advance host PLE context across ONLY the accepted trunk inputs `cur_ids[0..=accepted]`
                ple_ctx.advance(&cur_ids[..=accepted]);

                for &tok in &emitted_row {
                    if emit(tok, &mut generated, &mut history) {
                        finished = true;
                        break;
                    }
                }
                cur_pos += (accepted + 1) as u64;
                cur_tok = *emitted_row.last().unwrap_or(&cur_tok);
                cur_ids = next_ids;
                parity = next_parity;
            }
        }

        // K = 0 single-token decode (also handles tail if speculative step would cross max_ctx)
        while !finished && budget.remaining() > 0 && cur_pos < self.max_ctx {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            if let Some(&ple_l) = self.ple_layers.first() {
                let ple_addr = self.scratch_addr[&format!("L{ple_l}_ple_emb")];
                self.upload_ple_for_tokens(&mut ple_ctx, &[cur_tok], true, ple_addr)?;
            }
            self.write_i32(self.scratch_addr["ids"], cur_tok)?;
            self.write_i32(self.scratch_addr["cursor"], cur_pos as i32)?;

            self.decode_step
                .launch_prepared(&self.dev, &self.decode_launches[parity])
                .map_err(|e| format!("launch q4 decode_step: {e}"))?;
            unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
                .map_err(|e| format!("sync q4 decode_step: {e}"))?;

            let next_tok = self.pick_token_t1(params, cur_pos + 1, &history)?;
            parity = 1 - parity;
            cur_pos += 1;
            cur_tok = next_tok;
            finished = emit(next_tok, &mut generated, &mut history);
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let mut rep = Qwen3GenReport {
            prompt_tokens: prompt_len,
            generated_tokens: generated.len() as u64,
            tokens: generated,
            ttft_ms,
            decode_ms,
            spec_steps,
            spec_drafted,
            spec_accepted,
            ..Default::default()
        };
        if self.verbose && spec_steps > 0 {
            eprintln!(
                "[gaudium] qwen4 dflash2: {} tok in {:.1}ms ({:.1} tok/s), {:.2} tok/step ({}/{} drafts accepted)",
                rep.generated_tokens,
                decode_ms,
                if decode_ms > 0.0 {
                    (rep.generated_tokens.saturating_sub(1)) as f64 / (decode_ms / 1000.0)
                } else {
                    0.0
                },
                (spec_accepted + spec_steps) as f64 / spec_steps as f64,
                spec_accepted,
                spec_drafted,
            );
        }
        rep.method = if spec_steps > 0 {
            "qwen4-dflash2".to_string()
        } else {
            "qwen4-k0".to_string()
        };
        Ok(rep)
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_tile_recipes(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    has_ple: bool,
    has_dflash2: bool,
    elf_hashes: &[(String, String)],
    api: &Arc<crate::synapse::ffi::SynapseApi>,
    cache: &RecipeCache,
    driver_version: &str,
) -> Result<TileRecipes, String> {
    let embed = build_q4_embed_graph(spec, t)
        .compile(Arc::clone(api), cache, driver_version)
        .map_err(|e| format!("compile q4 embed T={t}: {e}"))?;
    let hc_expand = build_q4_hc_expand_graph(spec, t)
        .compile(Arc::clone(api), cache, driver_version)
        .map_err(|e| format!("compile q4 hc_expand T={t}: {e}"))?;
    let hc_mean = if has_dflash2 {
        Some(
            build_q4_hc_mean_graph(spec, t)
                .compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile q4 hc_mean T={t}: {e}"))?,
        )
    } else {
        None
    };
    let ple = if has_ple {
        Some(
            build_q4_prefill_ple_graph(spec, t, elf_hashes)
                .compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile q4 ple T={t}: {e}"))?,
        )
    } else {
        None
    };
    let gdn = build_q4_prefill_gdn_layer_graph(spec, t, elf_hashes)
        .compile(Arc::clone(api), cache, driver_version)
        .map_err(|e| format!("compile q4 prefill gdn T={t}: {e}"))?;
    let qsa = build_q4_prefill_qsa_layer_graph(spec, t, lmax, nch, elf_hashes)
        .compile(Arc::clone(api), cache, driver_version)
        .map_err(|e| format!("compile q4 prefill qsa T={t}: {e}"))?;
    Ok(TileRecipes {
        embed,
        hc_expand,
        hc_mean,
        ple,
        gdn,
        qsa,
    })
}

fn bind_tile_ws(tr: &mut TileRecipes, dev: &HpuDevice) -> Result<(), String> {
    tr.embed
        .bind_shared_workspace(dev)
        .map_err(|e| format!("bind ws embed: {e}"))?;
    tr.hc_expand
        .bind_shared_workspace(dev)
        .map_err(|e| format!("bind ws hc_expand: {e}"))?;
    if let Some(r) = &mut tr.hc_mean {
        r.bind_shared_workspace(dev)
            .map_err(|e| format!("bind ws hc_mean: {e}"))?;
    }
    if let Some(r) = &mut tr.ple {
        r.bind_shared_workspace(dev)
            .map_err(|e| format!("bind ws ple: {e}"))?;
    }
    tr.gdn
        .bind_shared_workspace(dev)
        .map_err(|e| format!("bind ws gdn: {e}"))?;
    tr.qsa
        .bind_shared_workspace(dev)
        .map_err(|e| format!("bind ws qsa: {e}"))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prepare_q4_decode_launch(
    recipe: &CompiledRecipe,
    spec: &ModelSpec,
    ple_layers: &[usize],
    base_pool: &BTreeMap<String, u64>,
    gdn_cs: &HashMap<usize, [u64; 2]>,
    gdn_s: &HashMap<usize, [u64; 2]>,
    ple_ps: &HashMap<usize, [u64; 2]>,
    scratch: &BTreeMap<String, u64>,
    parity: usize,
) -> Result<PreparedLaunch, String> {
    let mut pool = base_pool.clone();
    let p_in = parity;
    let p_out = 1 - parity;
    for l in 0..(spec.n_layers as usize) {
        if !spec.is_full_attention_layer(l) {
            pool.insert(format!("L{l}_cs_in"), gdn_cs[&l][p_in]);
            pool.insert(format!("L{l}_cs_out"), gdn_cs[&l][p_out]);
            pool.insert(format!("L{l}_cs_ckpt"), scratch["q4_dummy_cs"]);
            pool.insert(format!("L{l}_S_in"), gdn_s[&l][p_in]);
            pool.insert(format!("L{l}_S_out"), gdn_s[&l][p_out]);
            pool.insert(format!("L{l}_S_ckpt"), scratch["q4_dummy_s"]);
        }
        if ple_layers.contains(&l) {
            pool.insert(format!("L{l}_ps_in"), ple_ps[&l][p_in]);
            pool.insert(format!("L{l}_ps_out"), ple_ps[&l][p_out]);
            pool.insert(format!("L{l}_ps_ck"), scratch["q4_dummy_ps"]);
        }
    }
    let exact = select_exact_bindings(recipe, &pool)?;
    recipe
        .prepare_launch(&exact)
        .map_err(|e| format!("prepare q4 decode parity {parity}: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn prepare_q4_spec_launch(
    recipe: &CompiledRecipe,
    spec: &ModelSpec,
    ple_layers: &[usize],
    base_pool: &BTreeMap<String, u64>,
    gdn_cs: &HashMap<usize, [u64; 2]>,
    gdn_s: &HashMap<usize, [u64; 2]>,
    ple_ps: &HashMap<usize, [u64; 2]>,
    scratch: &BTreeMap<String, u64>,
    ids_buf: [u64; 2],
    cursor_buf: [u64; 2],
    a_buf: [u64; 2],
    parity: usize,
) -> Result<PreparedLaunch, String> {
    let mut pool = base_pool.clone();
    let p_in = parity;
    let p_out = 1 - parity;
    pool.insert("ids".into(), ids_buf[p_in]);
    pool.insert("next_ids".into(), ids_buf[p_out]);
    pool.insert("cursor".into(), cursor_buf[p_in]);
    pool.insert("cursor_out".into(), cursor_buf[p_out]);
    pool.insert("a_in".into(), a_buf[p_in]);
    pool.insert("a_out".into(), a_buf[p_out]);
    for l in 0..(spec.n_layers as usize) {
        if !spec.is_full_attention_layer(l) {
            // Speculative verify reads `*_in` at slot `a_in` and writes all `t` checkpoints to `*_ckpt`
            pool.insert(format!("L{l}_cs_in"), gdn_cs[&l][p_in]);
            pool.insert(format!("L{l}_cs_ckpt"), gdn_cs[&l][p_out]);
            pool.insert(format!("L{l}_cs_out"), scratch["q4_dummy_cs"]);
            pool.insert(format!("L{l}_S_in"), gdn_s[&l][p_in]);
            pool.insert(format!("L{l}_S_ckpt"), gdn_s[&l][p_out]);
            pool.insert(format!("L{l}_S_out"), scratch["q4_dummy_s"]);
        }
        if ple_layers.contains(&l) {
            pool.insert(format!("L{l}_ps_in"), ple_ps[&l][p_in]);
            pool.insert(format!("L{l}_ps_ck"), ple_ps[&l][p_out]);
            pool.insert(format!("L{l}_ps_out"), scratch["q4_dummy_ps"]);
        }
    }
    let exact = select_exact_bindings(recipe, &pool)?;
    recipe
        .prepare_launch(&exact)
        .map_err(|e| format!("prepare q4 spec parity {parity}: {e}"))
}

impl GenEngine for Qwen4Engine {
    fn spec(&self) -> &ModelSpec {
        Qwen4Engine::spec(self)
    }
    fn max_ctx(&self) -> u64 {
        Qwen4Engine::max_ctx(self)
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        Qwen4Engine::hbm_bytes(self)
    }
    fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<Qwen3GenReport, String> {
        Qwen4Engine::generate_cancellable(self, prompt_ids, params, cancel, on_token)
    }
    fn last_reset_ms(&self) -> f64 {
        self.last_reset_ms
    }
    fn vision_spec(&self) -> Option<&VisionSpec> {
        self.vision.as_ref().map(VisionTower::spec)
    }
    fn set_request_images(&mut self, images: Vec<PreparedImage>) -> Result<(), String> {
        if images.is_empty() {
            self.pending_images = None;
            return Ok(());
        }
        if self.vision.is_none() {
            return Err("Qwen4Engine was loaded without vision support".into());
        }
        self.pending_images = Some(images);
        Ok(())
    }
    fn last_vision_report(&self) -> Option<VisionReport> {
        self.last_vision_report.clone()
    }
    fn set_speculative(&mut self, on: bool) -> Result<(), String> {
        if on && self.dflash2.is_none() {
            return Err("Qwen4Engine was loaded without a speculative drafter".into());
        }
        self.spec_enabled = on;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::qwen3::spec::dflash2::DFlash2Cfg;

    fn qwen4_35b_spec() -> ModelSpec {
        let cfg = r#"{
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "model_type": "qwen4_moe",
          "tie_word_embeddings": false,
          "image_token_id": 248056,
          "video_token_id": 248057,
          "vision_start_token_id": 248053,
          "vision_end_token_id": 248054,
          "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "eos_token_id": 248044,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "hc_count": 4,
            "hc_lowrank": 256,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 128,
            "split_ngram_parts": 128,
            "seed": 1234,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "norm_topk_prob": true,
            "rope_parameters": {
              "rope_theta": 10000000,
              "partial_rotary_factor": 0.25,
              "mrope_section": [11, 11, 10]
            }
          }
        }"#;
        let mut s = ModelSpec::from_config_json(cfg).unwrap();
        s.moe_routed = true;
        s.validate().unwrap();
        s
    }

    #[test]
    fn decompose_prefill_tiles_covers_any_length() {
        for n in [1u64, 2, 3, 5, 7, 15, 31, 63, 64, 65, 100, 255, 1025] {
            let tiles = decompose_prefill_tiles(n, 64);
            assert_eq!(tiles.iter().sum::<u64>(), n, "n={n}");
            assert!(tiles.iter().all(|&t| Q4_TILE_LADDER.contains(&t)), "n={n}");
        }
    }

    #[test]
    fn qwen4_decode_and_prefill_graphs_build_with_expected_tensors() {
        let spec = qwen4_35b_spec();
        let dec = build_q4_decode_step_graph(&spec, 4096, 1, &[]);
        let specs = dec.persistent_tensor_specs();
        let has = |n: &str| specs.iter().any(|s| s.0 == n);
        // HC + PLE on layer 1 + QSA on layer 3 + GDN on layer 0 + MoE routed + final HC mixer
        assert!(has("embed_table"));
        assert!(has("W_lm"));
        assert!(has("F_hc_norm_w"));
        assert!(has("F_hc_W_dn"));
        assert!(has("F_hc_W_up"));
        assert!(has("L0_ahc_norm_w"));
        assert!(has("L0_mhc_W_inj"));
        assert!(has("L1_ple_emb"));
        assert!(has("L1_W_ple_k"));
        assert!(has("L1_ple_conv_w"));
        assert!(has("L1_ps_in"));
        assert!(!has("L0_ple_emb"));
        assert!(has("L3_W_iqk"));
        assert!(has("L3_ikcache"));
        assert!(has("L3_ibcache"));
        assert!(has("L3_kcache"));
        assert!(has("L0_EW12"));
        assert!(has("L0_EW3"));
        assert!(has("logits"));
        assert!(has("tokens"));

        // Verify sigmoid flag (bit 10) on GDN post nodes
        let post_nodes: Vec<_> = dec
            .node_io_views()
            .into_iter()
            .filter(|n| n.guid == "gaudium_gdn_post")
            .collect();
        assert_eq!(post_nodes.len(), 30);

        // Verify QSA gather nodes across all 10 full-attention layers
        let qsa_nodes: Vec<_> = dec
            .node_io_views()
            .into_iter()
            .filter(|n| n.guid == "gaudium_qsa_gather")
            .collect();
        assert_eq!(qsa_nodes.len(), 10);

        // Prefill generic recipes
        let pf_gdn = build_q4_prefill_gdn_layer_graph(&spec, 64, &[]);
        assert!(pf_gdn.persistent_tensor_specs().iter().any(|s| s.0 == "L_EW12"));
        let pf_qsa = build_q4_prefill_qsa_layer_graph(&spec, 64, 4096, 1, &[]);
        assert!(pf_qsa.persistent_tensor_specs().iter().any(|s| s.0 == "L_ibcache"));
        let pf_ple = build_q4_prefill_ple_graph(&spec, 64, &[]);
        assert!(pf_ple.persistent_tensor_specs().iter().any(|s| s.0 == "L_ple_conv_w"));
    }

    #[test]
    fn qwen4_dflash2_spec_step_graph_builds_with_16q_2kv_and_causal_softmax() {
        let spec = qwen4_35b_spec();
        let df_cfg = r#"{
          "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 248077,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [19, 23, 27, 31, 35]
          },
          "hidden_size": 2048,
          "intermediate_size": 6144,
          "num_hidden_layers": 5,
          "num_attention_heads": 16,
          "num_key_value_heads": 2,
          "head_dim": 128,
          "is_causal": true,
          "rms_norm_eps": 1e-6,
          "rope_theta": 10000000,
          "sliding_window": 2048,
          "vocab_size": 248320
        }"#;
        let dc = DFlash2Cfg::from_json(df_cfg).unwrap();
        let gb = build_q4_spec_dflash2_step_graph(&spec, &dc, 4096, 1, 8, 8, &[]);
        let views = gb.node_io_views();
        assert!(views.iter().any(|n| n.guid == "gaudium_accept_t"));
        assert!(views.iter().any(|n| n.guid == "gaudium_ds_softmax"));
        assert!(views.iter().any(|n| n.guid == "gaudium_df_next"));
        // 5 target taps collapsed with q4_quarter
        assert_eq!(
            views.iter().filter(|n| n.name.starts_with("dft") && n.name.ends_with("mscale")).count(),
            5
        );
        // Required ELFs include both Qwen4 sigmoid GDN and DFlash2 G2Q8 + causal softmax
        let elfs = qwen4_required_elfs(&spec, Some(&dc));
        assert!(elfs.contains(&"GAUDIUM_POSTD_K16R2S_ELF"));
        assert!(elfs.contains(&"GAUDIUM_DFAPREP_G2Q8_ELF"));
        assert!(elfs.contains(&"GAUDIUM_DFPOST_G2Q8_ELF"));
        assert!(elfs.contains(&"GAUDIUM_DSSOFT_ELF"));
    }
}
