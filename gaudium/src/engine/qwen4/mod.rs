//! Intel Gaudi 2 execution engine for the Qwen4-MoE architecture (`model_type: qwen4_moe`).
//!
//! The model: a four-stream hyper-connection residual `{S*H, T}`, gated DeltaNet linear-attention
//! layers with a sigmoid output gate, sparse full-attention layers (an indexer picks the KV
//! groups each query reads), an n-gram embedding (PLE) whose table stays in the checkpoint files
//! on the host, and a routed (or dense-masked) mixture of experts in every layer.
//!
//! Execution:
//! - **Prefill** runs the prompt in tiles of the power-of-two ladder ([`decompose_prefill_tiles`]).
//!   A tile is one embed launch, one stream-expand launch, then one launch per decoder layer of a
//!   generic per-layer recipe (`L_` names bound to layer `l`'s weights, caches and state), with a
//!   PLE launch before every PLE layer. The last prompt row goes through a one-row readout.
//! - **Decode** is one monolithic launch per token (every layer, the final mixer, the LM head and
//!   the argmax), prepared once for each of the two state parities.
//! - **Recurrent state** (the DeltaNet conv and recurrent state, the PLE conv state) lives in
//!   ping-pong pairs: a pass reads side `p` and writes side `1 - p`, and every layer flips once
//!   per pass, so one parity describes the whole model.
//! - **Device memory** is planned from the persistent tensors of every recipe before anything is
//!   allocated, checked against the card in the verified ledger, allocated in four arenas and
//!   sealed with the shared workspace.
//! - **PLE** computes checkpoint row IDs on the host. Each step supplies host rows or gathers
//!   HBM slots on the compute stream according to the configured placement.
//! - **Speculative decoding** (`--draft-model` with a DFlash2 drafter): each prefill tile also
//!   averages the four residual streams of every tapped layer into the drafter's tap rows and runs
//!   the drafter's context pass. Decode is the drafter's first block, then one launch per step
//!   that verifies the block (every layer with a state checkpoint per row), accepts the longest
//!   matching prefix on the card and drafts the next block. The next step reads the state
//!   checkpoint of the accepted row, so a rejected draft never reaches the state.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::core::budget::SequenceBudget;
use crate::core::hbm::HbmLedgerGuard;
use crate::engine::fp8_graph::{ActCalibrator, WeightPrecision};
use crate::engine::shared::drafts::dflash2;
use crate::engine::shared::drafts::dflash2::DFlash2;
use crate::engine::fp8_pack::{
    act_path_of, cache_dir_of, load_act_table_kept, load_hybrid_moe_act_table, require_expert_sites, ExtPacker,
};
use crate::engine::packer::WeightPacker;
use crate::engine::shared::kv::KV_CHUNK;
use crate::engine::qwen4_ple::{find_ple_embedding_prefixes, PleConfig, PleContext, Qwen4Ple};
use crate::engine::shared::spec::{SpecMethod, WidthPolicy};
use crate::engine::{EngineConfig, GenEngine, GenParams, GenReport};
use crate::json::parse_json;
use crate::kernels::KernelEnv;
use crate::live_report::LiveReporter;
use crate::tree::TreeCost;
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::safetensors::SafetensorsStore;

use crate::synapse::device::{CompileSession, HbmArena, HpuDevice, PinnedBuf};
use crate::synapse::ffi::SynapseApi;
use crate::synapse::graph::{CompiledRecipe, GraphBuilder, PreparedLaunch};
use crate::synapse::recipe_cache::RecipeCache;
use crate::verified::HbmCat;

pub mod graphs;
pub mod insight;
pub mod lanes;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod direct;
#[cfg(all(feature = "rapid-family", target_os = "linux", target_arch = "x86_64"))]
pub(crate) use direct::rapid;
pub(crate) mod ple_storage;
pub mod mtp;
pub mod packer;
use super::host_pick as pick;
use crate::engine::qwen4_ple_cache::Batch as PleBatch;
mod readout;
pub mod ref_twin;
mod vision;

pub(crate) use mtp::Q4_MTP_DEFAULT_WIDTHS;

use graphs::{
    build_q4_decode_step_graph_mode, build_q4_embed_graph, build_q4_hc_expand_graph,
    build_q4_hc_mean_graph, build_q4_head_t1_graph, build_q4_prefill_gdn_layer_graph_mode,
    build_q4_prefill_ple_graph, build_q4_prefill_qsa_layer_graph_mode, hc_stream_width,
    q4_active_ctx, qwen4_required_elfs_for_mode, validated_ple_layers, HC_NORM_EPS,
    PLE_CONV_DILATION, PLE_CONV_TAPS, Q4_QSA_CHUNKED_MAX_CHUNKS, QSA_KERNEL_GROUP,
    QSA_SELECT_MAX_BLOCKS,
};
#[cfg(test)]
use graphs::build_q4_decode_step_graph_with;
use crate::engine::mme_moe;
use crate::engine::shared::wave_names as spec_replay;
use crate::engine::step_opts::GdnVerify;
use packer::{is_q4_weight_or_table, Qwen4Packer};

/// Default widest prefill tile (measured on Gaudi 2 to amortize 60 GiB MoE expert reads while
/// keeping workspace and activation buffers within the 253,952-ctx + drafter + vision HBM plan).
pub const Q4_MAX_PREFILL_TILE: u64 = 2048;
/// Absolute widest tile supported by the verified ladder (`--prefill tile=2048`).
pub(super) const Q4_LADDER_MAX: u64 = 2048;
/// Prefill tile widths a prompt runs with (`verified::q4_tile_take`), widest first.
const Q4_TILE_LADDER: &[u64] = &[2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 1];
/// Floor of the shared recipe workspace, so tiles compiled after the seal fit in it.
const MIN_SHARED_WORKSPACE_BYTES: u64 = 512 * 1024 * 1024;
/// Pinned host buffer of the weight upload.
const STAGE_BUF_BYTES: usize = 64 * 1024 * 1024;
/// Part of the pinned per-step IO buffer kept for its other uses (logits and token read-backs);
/// the step inputs are sized on top of it by `verified::q4_stage_io_bytes`.
pub(super) const STAGE_IO_FLOOR_BYTES: u64 = 8 * 1024 * 1024;
/// 4-byte-per-row pieces one step stages besides the PLE rows: step IDs, cursor, drafter
/// context cursor, MTP context IDs.
const STAGE_IO_SMALL_PIECES: u64 = 4;
use crate::core::hbm::HBM_HEADROOM_BYTES;
/// Offset alignment of the pieces of one batched host-to-device copy.
pub(super) const IO_ALIGN: usize = 256;

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

pub(super) fn mib(b: u64) -> f64 {
    b as f64 / (1u64 << 20) as f64
}

/// Splits `n` prompt rows into prefill tiles via `verified::q4_prefill_step`: up to `max_tile`
/// rows below the chunked-QSA boundary (`Q4_QSA_CHUNKED_MAX_CHUNKS * KV_CHUNK`), and up to
/// `max_tile` rows past it as well — outer tiles stay wide so MoE, GDN, PLE, and dense
/// projections keep full-tile amortization while gathered-QSA layers subdivide only their
/// sparse-attention core internally via `verified::q4_qsa_gather_subtile`.
pub fn decompose_prefill_tiles(n: u64, max_tile: u64) -> Result<Vec<u64>, String> {
    let mut out = Vec::new();
    let mut pos = 0u64;
    let mut left = n;
    while left > 0 {
        let t = q4_tile_at(pos, left, max_tile);
        if t == 0 {
            return Err(format!("qwen4: a prefill tile of {max_tile} rows takes no row"));
        }
        out.push(t);
        pos += t;
        left -= t;
    }
    Ok(out)
}

/// The rows of the prefill tile at row `pos` with `left` prompt rows to go (see
/// [`decompose_prefill_tiles`]). It sees `left` only through `left.min(max_tile)`.
fn q4_tile_at(pos: u64, left: u64, max_tile: u64) -> u64 {
    // The `gather_tile` argument is `max_tile`, so `q4_prefill_step_gather_bounded` only says
    // a tile past the chunked limit is at most the planned tile. What keeps gathered-QSA
    // workspace within the plan is the sub-tile cap (`core::qwen4::qsa_gather_subtile` from
    // the planned row bytes, `graphs::QsaPlan::Planned`), which holds for any width up to it.
    // TODO(rusty-bends-overhaul): reword the promise of q4_prefill_step_gather_bounded to
    // "past chunked_limit every prefill tile is at most gather_tile (the planned tile)", and
    // prove qsa_gather_subtile(t, max(rb, prb)) <= qsa_gather_subtile(planned, prb) for t <= planned.
    let chunked_limit = Q4_QSA_CHUNKED_MAX_CHUNKS * KV_CHUNK;
    crate::verified::q4_prefill_step(pos, left, max_tile, chunked_limit, max_tile)
}

/// The recipe key of a prefill tile of `t` rows at row `pos` with `nch` cache chunks: its width
/// and the active-chunk bucket its full-attention layers read (`ensure_tile`).
fn q4_tile_key(pos: u64, t: u64, nch: u64) -> (u64, u64) {
    (t, crate::verified::q4_qsa_active_chunks(pos + t, KV_CHUNK, nch))
}

/// Every prefill recipe key a prompt of up to `max_prompt` rows asks for, with tiles of up to
/// `max_tile` rows and `nch` cache chunks: what `--build-cache` compiles.
fn q4_prefill_keys(max_prompt: u64, max_tile: u64, nch: u64) -> BTreeSet<(u64, u64)> {
    crate::engine::prefill_shapes::every_prompt(
        max_prompt,
        crate::engine::prefill_shapes::Starts::Zero { cap: max_tile },
        |pos, left| {
            let t = q4_tile_at(pos, left, max_tile);
            (t, q4_tile_key(pos, t, nch))
        },
    )
}

/// Cache rows of a context of `max_ctx` prompt rows (whole KV chunks) with `slack` rows of
/// drafter positions past it, rounded up to whole KV chunks.
fn q4_kv_rows(max_ctx: u64, slack: u64) -> u64 {
    crate::verified::align_up(crate::verified::q4_spec_rows(max_ctx, slack), KV_CHUNK)
}

/// The planned prefill tile for a requested width (`0`: the default widest).
fn ladder_tile(requested: u64) -> u64 {
    let want = if requested == 0 {
        Q4_MAX_PREFILL_TILE
    } else {
        requested
    };
    crate::verified::q4_tile_take(want, Q4_LADDER_MAX)
}

/// Resolves the Qwen4 prefill tile width from `EngineConfig` (`--prefill tile=N` /
/// `GAUDIUM_PREFILL`, else `Q4_MAX_PREFILL_TILE` unless `cfg.prefill_tile` was explicitly narrowed).
fn resolve_q4_prefill_tile(cfg: &EngineConfig) -> Result<u64, String> {
    let opt_tile = match &cfg.prefill {
        Some(s) => crate::engine::shared::prefill_opts::PrefillOpts::parse(s)?.tile,
        None => match std::env::var("GAUDIUM_PREFILL") {
            Ok(s) => crate::engine::shared::prefill_opts::PrefillOpts::parse(&s)
                .map_err(|e| format!("GAUDIUM_PREFILL: {e}"))?
                .tile,
            Err(_) => 0,
        },
    };
    if opt_tile > 0 {
        let tile = ladder_tile(opt_tile);
        if tile != opt_tile {
            // (never rounded silently)
            eprintln!("[gaudium] qwen4: --prefill tile={opt_tile} runs as {tile} rows (this engine's tile ladder)");
        }
        return Ok(tile);
    }
    if cfg.prefill_tile == 0 || cfg.prefill_tile == crate::engine::shared::kv::TILE_MAX {
        Ok(Q4_MAX_PREFILL_TILE)
    } else {
        Ok(ladder_tile(cfg.prefill_tile))
    }
}

// ------------------------------------------------------------------------------------------------
// Buffer naming
// ------------------------------------------------------------------------------------------------

/// The other of the two buffer parities: the lanes' verified rule (`ln_lane_parity_next`) on
/// this engine's boolean parity.
fn next_parity(p: bool) -> bool {
    crate::verified::ln_lane_parity_next(u64::from(p)) != 0
}

/// `(layer, suffix)` of a per-layer name `L<layer>_<suffix>`.
fn split_layer(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix('L')?;
    let sep = rest.find('_')?;
    let digits = &rest[..sep];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((digits.parse().ok()?, &rest[sep + 1..]))
}

fn sample_settings(vocab: u64, params: &GenParams) -> crate::sampler::DevSampleParams {
    crate::engine::shared::sampling::dev_params(params, vocab)
}

/// A decode step is a token-producing launch after the prefill readout. The HTTP
/// step count and throughput must use the same denominator as the live step feed.
fn record_decode(report: &mut GenReport, steps: u64, tokens: u64, ms: f64) {
    report.launches = steps;
    report.decode_ms = ms;
    if steps > 0 {
        report.decode_tok_s = tokens as f64 / (ms / 1000.0).max(1e-9);
        report.ms_per_step = ms / steps as f64;
        report.tokens_per_launch = tokens as f64 / steps as f64;
    }
}

/// Rank the unmodified vocabulary, resolving equal logits in token order.
/// The raw card row must be finite before host penalties or grammar masks.
fn sample_check_top(row: &[u16]) -> Result<(Vec<f32>, Vec<usize>), String> {
    let logits: Vec<_> = row.iter().map(|&v| crate::fp8::bf16_to_f32(v)).collect();
    if logits.is_empty() || logits.iter().any(|v| !v.is_finite()) {
        return Err("qwen4 sample check needs a nonempty finite logits row".into());
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    let by_score = |&a: &usize, &b: &usize| {
        // Signed zeros tie under the Direct host check's strict comparison.
        logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b))
    };
    if order.len() > 20 {
        order.select_nth_unstable_by(19, by_score);
        order.truncate(20);
    }
    order.sort_unstable_by(by_score);
    Ok((logits, order))
}

/// Both BF16 backends record teacher-forced forks and log probabilities
/// from the same vocabulary row before handing the token to the caller.
pub(in crate::engine) fn record_pick(
    params: &GenParams,
    vocab: u64,
    gen_pos: usize,
    engine_tok: i32,
    row: Option<&[u16]>,
    forks: &mut Vec<crate::engine::shared::fork_record::ForkRecord>,
    trace: bool,
) -> i32 {
    let forced = params
        .force_tokens
        .as_ref()
        .and_then(|f| f.get(gen_pos).copied());
    let token = forced.unwrap_or(engine_tok);
    if let (true, Some(r)) = (trace, row) {
        let logits: Vec<f32> = r.iter().map(|&b| crate::fp8::bf16_to_f32(b)).collect();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        let k = 20.min(order.len());
        order.select_nth_unstable_by(k.saturating_sub(1), |&a, &b| {
            logits[b].total_cmp(&logits[a]).then(a.cmp(&b))
        });
        order.truncate(k);
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let top: Vec<String> = order
            .iter()
            .map(|&i| format!("{i}:{}", logits[i]))
            .collect();
        eprintln!("[gaudium] qwen4 top20 @{gen_pos}: {}", top.join(" "));
        // A forced ID or a matching top-20 can hide differences elsewhere
        // in the vocabulary. Hash only on an explicit, untimed sample check.
        if params.sample_check {
            let bytes: Vec<_> = r.iter().flat_map(|v| v.to_le_bytes()).collect();
            let digest = crate::synapse::recipe_cache::sha256_hex(&bytes);
            eprintln!("[gaudium] qwen4 row sha256 @{gen_pos}: {digest}");
        }
    }
    if let (Some(f), Some(r)) = (forced, row) {
        if f != engine_tok {
            let logit_of = |t: i32| -> f32 {
                r.get(t as usize)
                    .filter(|_| t >= 0)
                    .map_or(f32::NAN, |&b| crate::fp8::bf16_to_f32(b))
            };
            forks.push(crate::engine::shared::fork_record::ForkRecord {
                pos: gen_pos,
                engine_token: engine_tok,
                forced_token: f,
                engine_logit: logit_of(engine_tok),
                forced_logit: logit_of(f),
            });
        }
    }
    if let (Some(tap), Some(r)) = (params.logprobs.as_ref(), row) {
        let dev_sp = sample_settings(vocab, params);
        tap.push(tap.read_row(r, &dev_sp, token));
    }
    token
}

/// Ping-pong state suffixes: `(input suffix, output suffix, pair suffix)`.
const STATE_PAIRS: [(&str, &str, &str); 3] = [
    ("cs_in", "cs_out", "cs"),
    ("S_in", "S_out", "S"),
    ("ps_in", "ps_out", "ps"),
];
/// Replay-form state pairs (`gaudium_gdn_f32r`): `(input suffix, output suffix, pair suffix)`.
const REPLAY_PAIRS: [(&str, &str, &str); 3] = [
    ("rpk_in", "rpk_out", "rpk"),
    ("rpd_in", "rpd_out", "rpd"),
    ("rpg_in", "rpg_out", "rpg"),
];
/// The state of the recurrence in front of a wide prompt tile and behind it (`gaudium_gdn_chunks`):
/// slots 0 and 1 of the chunk state `gs`, whatever the parity of the step.
const CHUNK_PAIR: (&str, &str, &str) = ("gs_in", "gs_out", "gs");
/// Checkpoint outputs of the state kernels (written only by a speculative verify; a K = 0 pass
/// still binds one buffer per layer).
const STATE_CKPTS: [&str; 3] = ["cs_ckpt", "S_ckpt", "ps_ck"];
/// The chunk state of a recurrent layer (`gaudium_gdn_grid`): the states before the current and the
/// last chunk of 64 positions, and the keys and the rows of both. Every step updates it in place.
const CHUNK_STATE: [&str; 3] = ["gs", "gk", "gd"];
const KV_SUFFIXES: [&str; 4] = ["kcache", "vcache", "ikcache", "ibcache"];

/// Where a per-model buffer lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum BufKind {
    /// Packed from the checkpoint (or a built table) at load.
    Weight,
    /// A KV cache of one attention layer.
    Kv,
    /// One side of a layer's state pair `L<l>_<pair>`: side 0 is the pass input, side 1 its output.
    Pair { pair: String, side: usize },
    /// A layer's state checkpoint output.
    Ckpt,
    /// A part of a layer's chunk state ([`CHUNK_STATE`]): one buffer, updated in place.
    State,
    /// Activations and step inputs and outputs.
    Scratch,
}

pub(super) fn classify(name: &str) -> BufKind {
    if name.ends_with("_ahc_W_dn_inj")
        || is_q4_weight_or_table(name)
        || is_drafter_table(name)
        || mtp::is_q4_mtp_weight(name)
    {
        return BufKind::Weight;
    }
    if dflash2::is_drafter_kv(name) || mtp::is_q4_mtp_kv(name) {
        return BufKind::Kv;
    }
    if name == "sp_rp_first" {
        return BufKind::Ckpt;
    }
    if let Some((l, sfx)) = split_layer(name) {
        if KV_SUFFIXES.contains(&sfx) {
            return BufKind::Kv;
        }
        for (i, o, p) in STATE_PAIRS {
            if sfx == i || sfx == o {
                return BufKind::Pair {
                    pair: format!("L{l}_{p}"),
                    side: usize::from(sfx == o),
                };
            }
        }
        for (i, o, p) in REPLAY_PAIRS.into_iter().chain([CHUNK_PAIR]) {
            if sfx == i || sfx == o {
                return BufKind::Pair {
                    pair: format!("L{l}_{p}"),
                    side: usize::from(sfx == o),
                };
            }
        }
        if sfx == "S_base" {
            return BufKind::Pair {
                pair: format!("L{l}_S"),
                side: 1,
            };
        }
        if STATE_CKPTS.contains(&sfx) {
            return BufKind::Ckpt;
        }
        if CHUNK_STATE.contains(&sfx) {
            return BufKind::State;
        }
    }
    BufKind::Scratch
}

/// The drafter's weights and tables and the speculative step's chain tables: planned as weights,
/// uploaded by the drafter (`DFlash2::finish` / `upload_draft_vocab_from`) and [`chain_table`],
/// not by the packer.
fn is_drafter_table(name: &str) -> bool {
    dflash2::is_drafter_weight(name)
        || is_chain_table(name)
        || name == dflash2::DV_HEAD
        || name == dflash2::DV_IDS
}

/// The chain tables of the verify (`sp_parent[i] = i - 1`, `sp_depth[i] = i`).
fn is_chain_table(name: &str) -> bool {
    matches!(name, "sp_parent" | "sp_depth")
}

/// The bytes of a chain table of `bytes` bytes (`i32` rows; `sp_depth[i] = i`,
/// `sp_parent[i] = i - 1`).
fn chain_table(name: &str, bytes: u64) -> Vec<u8> {
    let parent = name == "sp_parent";
    (0..(bytes / 4) as i32)
        .flat_map(|i| (if parent { i - 1 } else { i }).to_le_bytes())
        .collect()
}

/// Where a speculative step's tensor lives. Its per-row state checkpoints (`S_ckpt`, `cs_ckpt`,
/// `ps_ck`) are the output side of the layer's state pair: the next step reads them at the row
/// the verify accepted, as its input side. Its final-row state outputs (`S_out`, `cs_out`,
/// `ps_out`), which nothing reads, go to the one-row checkpoint buffer the `K = 0` passes bind.
/// Every other tensor lives where [`classify`] puts it. Returns the kind and the planned name.
pub(super) fn classify_step(name: &str) -> (BufKind, String) {
    if let Some((l, sfx)) = split_layer(name) {
        for ((_, o, p), ck) in STATE_PAIRS.iter().zip(STATE_CKPTS) {
            if sfx == ck {
                let pair = format!("L{l}_{p}");
                return (BufKind::Pair { pair, side: 1 }, name.to_owned());
            }
            if sfx == *o {
                return (BufKind::Ckpt, format!("L{l}_{ck}"));
            }
        }
    }
    (classify(name), name.to_owned())
}

/// Which layers a generic per-layer prefill recipe serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerSet {
    Linear,
    Full,
    Ple,
}

fn layers_of(spec: &ModelSpec, ple_layers: &[usize], set: LayerSet) -> Vec<usize> {
    (0..spec.n_layers as usize)
        .filter(|&l| match set {
            LayerSet::Linear => !spec.is_full_attention_layer(l),
            LayerSet::Full => spec.is_full_attention_layer(l),
            LayerSet::Ple => ple_layers.contains(&l),
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------
// Memory plan
// ------------------------------------------------------------------------------------------------

/// Every persistent buffer of the model, by name, with its byte size.
#[derive(Debug, Default, Clone)]
pub(super) struct Q4Plan {
    pub weights: BTreeMap<String, u64>,
    pub kv: BTreeMap<String, u64>,
    /// State pairs `L<l>_<pair>`: two buffers each.
    pub pairs: BTreeMap<String, u64>,
    pub ckpts: BTreeMap<String, u64>,
    /// The chunk states of the recurrent layers ([`BufKind::State`]).
    pub states: BTreeMap<String, u64>,
    pub scratch: BTreeMap<String, u64>,
    /// Number of routed experts (used to scale Wave MME 2-D weight sentinels back to full 3-D).
    n_experts: u64,
    /// The step taps' buffers among `scratch` (`engine::insight::plan`): none without taps.
    pub taps: BTreeSet<String>,
}

fn grow(m: &mut BTreeMap<String, u64>, name: &str, bytes: u64) {
    let e = m.entry(name.to_owned()).or_insert(0);
    *e = (*e).max(bytes);
}

/// Names the prefill and readout recipes bind to something else at launch.
const LAUNCH_BOUND: [&str; 5] = ["R_last", "R_in", "R_out", "ple_emb", "tap_out"];

impl Q4Plan {
    fn add(&mut self, name: &str, bytes: u64) {
        // The packed attention projection is a view of two checkpoint weights.
        if name.ends_with("_ahc_W_dn_inj") {
            return;
        }
        match classify(name) {
            BufKind::Weight => grow(&mut self.weights, name, bytes),
            BufKind::Kv => grow(&mut self.kv, name, bytes),
            BufKind::Pair { pair, .. } => grow(&mut self.pairs, &pair, bytes),
            BufKind::Ckpt => grow(&mut self.ckpts, name, bytes),
            BufKind::State => grow(&mut self.states, name, bytes),
            BufKind::Scratch => grow(&mut self.scratch, name, bytes),
        }
    }

    fn has(&self, name: &str) -> bool {
        match classify(name) {
            BufKind::Weight => self.weights.contains_key(name),
            BufKind::Kv => self.kv.contains_key(name),
            BufKind::Pair { pair, .. } => self.pairs.contains_key(&pair),
            BufKind::Ckpt => self.ckpts.contains_key(name),
            BufKind::State => self.states.contains_key(name),
            BufKind::Scratch => self.scratch.contains_key(name),
        }
    }

    /// Every persistent tensor of a whole-model recipe (per-layer names `L<l>_...`).
    fn add_model_graph(&mut self, gb: &GraphBuilder) {
        for (name, _, _, bytes) in gb.persistent_tensor_specs() {
            if name == "R_last" || mme_moe::is_mme_wave_ctrl_tensor(&name) {
                continue;
            }
            if let Some(base) = mme_moe::mme_wave_sentinel_base(&name) {
                self.add(base, bytes * self.n_experts.max(1));
                continue;
            }
            self.add(&name, bytes);
        }
    }

    /// Every persistent tensor of the speculative step ([`classify_step`]).
    fn add_step_graph(&mut self, gb: &GraphBuilder) {
        for (name, _, _, bytes) in gb.persistent_tensor_specs() {
            if mme_moe::is_mme_wave_ctrl_tensor(&name) {
                continue;
            }
            if let Some(base) = mme_moe::mme_wave_sentinel_base(&name) {
                self.add(base, bytes * self.n_experts.max(1));
                continue;
            }
            match classify_step(&name) {
                (BufKind::Pair { pair, .. }, _) => grow(&mut self.pairs, &pair, bytes),
                (BufKind::Ckpt, planned) => grow(&mut self.ckpts, &planned, bytes),
                _ => self.add(&name, bytes),
            }
        }
    }

    /// Every persistent tensor of a generic per-layer prefill recipe: an `L_<x>` name is the
    /// buffer `L<l>_<x>` of each layer `l` it serves when that is a weight, a cache or state, or
    /// when a whole-model recipe already has it; otherwise one shared `L_<x>` activation.
    fn add_layer_graph(&mut self, gb: &GraphBuilder, layers: &[usize]) {
        for (name, _, _, bytes) in gb.persistent_tensor_specs() {
            if LAUNCH_BOUND.contains(&name.as_str()) || mme_moe::is_mme_wave_ctrl_tensor(&name) {
                continue;
            }
            if let Some(base) = mme_moe::mme_wave_sentinel_base(&name) {
                let full_bytes = bytes * self.n_experts.max(1);
                if let Some(sfx) = base.strip_prefix("L_") {
                    for &l in layers {
                        self.add(&format!("L{l}_{sfx}"), full_bytes);
                    }
                } else {
                    self.add(base, full_bytes);
                }
                continue;
            }
            let Some(sfx) = name.strip_prefix("L_") else {
                self.add(&name, bytes);
                continue;
            };
            let mut shared = false;
            for &l in layers {
                let per = format!("L{l}_{sfx}");
                if classify(&per) != BufKind::Scratch || self.has(&per) {
                    self.add(&per, bytes);
                } else {
                    shared = true;
                }
            }
            if shared {
                grow(&mut self.scratch, &name, bytes);
            }
        }
    }

    /// Reserves the single 256 MiB-window-aligned Wave MME control block (`table + rtr + meta`).
    fn reserve_mme_wave_ctrl(&mut self, spec: &ModelSpec) -> Result<(), String> {
        let ctrl = mme_moe::ctrl_window_plan(spec.n_layers, spec.n_experts)?;
        grow(&mut self.scratch, mme_moe::MME_WAVE_CTRL_BUF, ctrl.alloc_bytes);
        Ok(())
    }

    /// The plan of a model: its whole-model recipes `model` (decode step, readout), the prefill
    /// tile graphs `tile`, the prefill residual pair, and one row block of `prefill_tile` rows per
    /// PLE layer in `ple` (`(layers, row width)`): a tile's rows of every PLE layer are copied in
    /// together, before the tile's launches.
    fn build(
        spec: &ModelSpec,
        ple_layers: &[usize],
        ple: Option<(&[usize], u64)>,
        prefill_tile: u64,
        model: [&GraphBuilder; 2],
        tile: &TileGraphs,
    ) -> Self {
        let mut plan = Self {
            n_experts: spec.n_experts,
            ..Self::default()
        };
        for gb in model {
            plan.add_model_graph(gb);
        }
        plan.add_model_graph(&tile.embed);
        plan.add_model_graph(&tile.hc_expand);
        plan.add_layer_graph(&tile.gdn, &layers_of(spec, ple_layers, LayerSet::Linear));
        plan.add_layer_graph(&tile.qsa, &layers_of(spec, ple_layers, LayerSet::Full));
        if let Some(g) = &tile.ple {
            plan.add_layer_graph(g, &layers_of(spec, ple_layers, LayerSet::Ple));
        }
        if let Some(g) = &tile.tap {
            plan.add_layer_graph(g, &[]);
        }
        if let Some(g) = &tile.mtp_ctx {
            plan.add_layer_graph(g, &[]);
        }
        if let Some(g) = &tile.mtp_ctxi {
            plan.add_layer_graph(g, &[]);
        }
        // BF16 rows: the verified `q4_rows_bytes` (a tile's sizes are far below u64::MAX)
        let rows_bytes = |width: u64| {
            crate::verified::q4_rows_bytes(width, prefill_tile, 2)
                .expect("prefill tile buffer size overflows u64")
        };
        let r_tile = rows_bytes(hc_stream_width(spec));
        grow(&mut plan.scratch, "R_in", r_tile);
        grow(&mut plan.scratch, "R_out", r_tile);
        if let Some((layers, dim)) = ple {
            for &l in layers {
                grow(&mut plan.scratch, &format!("L{l}_ple_emb"), rows_bytes(dim));
            }
        }
        plan
    }

    pub(super) fn weights_bytes(&self) -> Result<u64, String> {
        sum_planned(self.weights.values().copied())
    }

    pub(super) fn kv_bytes(&self) -> Result<u64, String> {
        sum_planned(self.kv.values().copied())
    }

    pub(super) fn kv_split_bytes(&self) -> Result<(u64, u64), String> {
        let target = sum_planned(
            self.kv
                .iter()
                .filter(|(n, _)| !(dflash2::is_drafter_kv(n) || mtp::is_q4_mtp_kv(n)))
                .map(|(_, &b)| b),
        )?;
        let drafter = sum_planned(
            self.kv
                .iter()
                .filter(|(n, _)| dflash2::is_drafter_kv(n) || mtp::is_q4_mtp_kv(n))
                .map(|(_, &b)| b),
        )?;
        Ok((target, drafter))
    }

    pub(super) fn state_bytes(&self) -> Result<u64, String> {
        let pairs = sum_planned(self.pairs.values().flat_map(|&b| [b, b]))?;
        let ckpts = sum_planned(self.ckpts.values().chain(self.states.values()).copied())?;
        crate::verified::ikh_bytes_add(pairs, ckpts)
            .ok_or_else(|| "state plan overflows u64".to_owned())
    }

    pub(super) fn scratch_bytes(&self) -> Result<u64, String> {
        sum_planned(self.scratch.values().copied())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn mem_report(
        &self,
        ws_bytes: u64,
        has_spec: bool,
        model_name: &str,
        spec: &ModelSpec,
        max_ctx: u64,
        prefill_tile: u64,
        drafter_label: Option<&str>,
        mtp_label: Option<&str>,
        vision: Option<&crate::vision::vit::VisionTower>,
    ) -> Result<crate::engine::mem_report::MemReport, String> {
        self.mem_report_with_lanes(
            ws_bytes,
            has_spec,
            model_name,
            spec,
            max_ctx,
            prefill_tile,
            drafter_label,
            mtp_label,
            vision,
            1,
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn mem_report_with_lanes(
        &self,
        ws_bytes: u64,
        has_spec: bool,
        model_name: &str,
        spec: &ModelSpec,
        max_ctx: u64,
        prefill_tile: u64,
        drafter_label: Option<&str>,
        mtp_label: Option<&str>,
        vision: Option<&crate::vision::vit::VisionTower>,
        n_lanes: usize,
        lane_plan: Option<&lanes::Q4LanePlan>,
        replay: bool,
    ) -> Result<crate::engine::mem_report::MemReport, String> {
        use crate::engine::mem_report::{
            qwen4_ckpt_part, qwen4_kv_part, qwen4_pair_part, qwen4_scratch_cat_part,
            qwen4_weight_part, MemReport,
        };
        let mut r = MemReport::new();
        r.add_classified_map(HbmCat::CatWeights, &self.weights, qwen4_weight_part);
        for lane_idx in 0..n_lanes {
            for (name, &b) in &self.kv {
                let part = if lane_idx > 0
                    && (dflash2::is_drafter_kv(name) || mtp::is_q4_mtp_kv(name))
                {
                    Some("kv-drafter-lanes")
                } else {
                    qwen4_kv_part(name)
                };
                r.add_classified(HbmCat::CatKv, part, name, planned_bytes(b)?);
            }
            if lane_idx > 0 && lane_plan.is_some_and(|lp| lp.df_nofix_extra_bytes > 0) {
                r.add(
                    HbmCat::CatKv,
                    "kv-drafter-lanes",
                    "df_nofix",
                    lanes::IO_SCALAR,
                );
            }
            for (name, &bytes) in &self.pairs {
                let b = planned_bytes(bytes)?;
                let part = qwen4_pair_part(name);
                r.add_classified(HbmCat::CatCheckpoints, part, name, b);
                r.add_classified(HbmCat::CatCheckpoints, part, name, b);
            }
            for (name, &bytes) in &self.ckpts {
                r.add_classified(
                    HbmCat::CatCheckpoints,
                    qwen4_ckpt_part(name),
                    name,
                    planned_bytes(bytes)?,
                );
            }
        }
        for (name, &bytes) in &self.scratch {
            let b = planned_bytes(bytes)?;
            if self.taps.contains(name) {
                r.add(HbmCat::CatScratch, "step-taps", name, b);
                continue;
            }
            match qwen4_scratch_cat_part(name, has_spec) {
                Some((cat, part)) => r.add(cat, part, name, b),
                None => r.add_classified(HbmCat::CatOther, None, name, b),
            }
        }
        if let Some(v) = vision {
            r.add_vision_tower(v);
        }
        if let Some(lp) = lane_plan {
            for (name, &b) in &lp.act_specs {
                let part = if lp.tap_lens.contains_key(name) { "step-taps" } else { "lanes" };
                r.add(HbmCat::CatOther, part, name, b);
            }
            r.add(
                HbmCat::CatOther,
                "lanes",
                "step inputs and outputs",
                lp.io_layout.fixed_io_bytes,
            );
            if lp.io_layout.spec_step_io_bytes > 0 {
                r.add(
                    HbmCat::CatOther,
                    "lanes",
                    "speculative step inputs and outputs",
                    lp.io_layout.spec_step_io_bytes,
                );
            }
            r.set_source(
                "lanes",
                format!("{n_lanes} lanes: batched decode step buffers and IO at {max_ctx} tokens"),
            );
        }
        r.add(
            HbmCat::CatOther,
            "workspace",
            "shared recipe workspace",
            ws_bytes,
        );
        if r.part_bytes("step-taps") > 0 {
            r.set_source(
                "step-taps",
                "the step taps' tensors and their further buffers, the radar's summaries and the probes' weights (NIC-core features)",
            );
        }
        let prec_desc = if spec.fp8_weights {
            "FP8"
        } else if spec.fp8_moe_experts {
            "BF16 dense + FP8 routed MoE"
        } else {
            "BF16"
        };
        let head_desc = if spec.lm_head.is_fp8() {
            format!(", FP8 readout (--lm-head {})", spec.lm_head.name())
        } else {
            String::new()
        };
        r.set_source(
            "target",
            format!(
                "{model_name}, {prec_desc} weights ({}){head_desc}, BF16 K/V",
                if spec.moe_routed { "routed MoE" } else { "dense MoE" },
            ),
        );
        if n_lanes > 1 {
            r.set_source(
                "kv-target",
                format!("target K/V and indexer caches across {n_lanes} lane(s)"),
            );
            r.set_source(
                "rings",
                format!(
                    "DeltaNet recurrent state across {n_lanes} lane(s) ({})",
                    if replay { "replay form" } else { "checkpointed form" }
                ),
            );
        }
        if r.part_bytes("prefill-scratch") > 0 {
            r.set_source(
                "prefill-scratch",
                format!("prefill layer scratch of a {prefill_tile}-row tile at {max_ctx} tokens"),
            );
        }
        if r.part_bytes("mme-wave") > 0 {
            r.set_source(
                "mme-wave",
                "Wave MME ARC indirection table, dynamic router, and per-layer metadata (256 MiB window)",
            );
        }
        if has_spec {
            r.set_source(
                "verify",
                format!("verify rows of the speculative step at {max_ctx} tokens"),
            );
            if let Some(d) = drafter_label {
                r.set_source("drafter", d);
            }
            if let Some(m) = mtp_label {
                r.set_source("mtp", m);
            }
        } else {
            r.set_source(
                "activations",
                format!("single-row decode step and readout at {max_ctx} tokens"),
            );
        }
        Ok(r)
    }

    /// Computes the verified HBM ledger and arena totals for this plan with optional vision tower
    /// and shared workspace. Shared between `Qwen4Engine::load_inner` and host-only report checks.
    fn load_ledger(
        &self,
        ws_bytes: u64,
        vision: Option<&crate::vision::vit::VisionTower>,
    ) -> Result<Q4LoadLedger, String> {
        let (vis_weights_bytes, vis_act_bytes) = vision.map_or((0, 0), |v| {
            (v.hbm_weights_bytes(), v.hbm_act_bytes())
        });
        let weights_bytes =
            crate::verified::ikh_bytes_add(self.weights_bytes()?, vis_weights_bytes)
                .ok_or_else(|| "weights plan overflows u64".to_owned())?;
        let kv_bytes = self.kv_bytes()?;
        let state_bytes = self.state_bytes()?;
        let scratch_bytes = crate::verified::ikh_bytes_add(self.scratch_bytes()?, vis_act_bytes)
            .ok_or_else(|| "activation plan overflows u64".to_owned())?;
        let mut ledger = HbmLedgerGuard::new();
        ledger.record(HbmCat::CatWeights, weights_bytes);
        ledger.record(HbmCat::CatKv, kv_bytes);
        ledger.record(HbmCat::CatCheckpoints, state_bytes);
        ledger.record(HbmCat::CatScratch, scratch_bytes);
        ledger.record(HbmCat::CatScratch, ws_bytes);
        Ok(Q4LoadLedger { ledger })
    }

    /// Refuses a plan that files a weight-named buffer as scratch: scratch is zero-filled, not
    /// uploaded, so a weight name the packer does not know would run as zeros instead of failing.
    /// Checks that every layer's planned FP8 routed expert tensors (`EW12`+`EW3`) and scale
    /// tensors (`EW12_scale`+`EW3_scale`+`EW_int_sa`) match the verified byte extents
    /// (`verified::q4_fp8_expert_bytes`, `verified::q4_fp8_expert_scale_bytes`).
    #[cfg(test)]
    fn validate_fp8_experts(&self, spec: &ModelSpec, keep_cal: bool) -> Result<(), String> {
        self.validate_fp8_experts_with(spec, keep_cal, true)
    }

    fn validate_fp8_experts_with(
        &self,
        spec: &ModelSpec,
        keep_cal: bool,
        expect_int_sa: bool,
    ) -> Result<(), String> {
        // TODO(rusty-bends-overhaul): separate dense vs routed-expert FP8 in q4_routed_moe_mode
        let mode = crate::verified::q4_routed_moe_mode(
            spec.moe_routed,
            spec.has_fp8_moe(),
            keep_cal,
            true,
        );
        if !crate::verified::q4_moe_is_hf8(mode) {
            return Ok(());
        }
        let want_w = crate::verified::q4_fp8_expert_bytes(
            spec.hidden,
            spec.moe_intermediate,
            spec.n_experts,
        )
        .ok_or_else(|| "qwen4: FP8 routed expert byte extent overflows u64".to_owned())?;
        let want_s = crate::verified::mw_fp8_expert_scale_bytes(
            spec.hidden,
            spec.moe_intermediate,
            spec.n_experts,
            expect_int_sa,
        )
        .ok_or_else(|| "qwen4: FP8 routed expert scale extent overflows u64".to_owned())?;
        for l in 0..spec.n_layers as usize {
            let w12 = self.weights.get(&format!("L{l}_EW12")).copied().unwrap_or(0);
            let w3 = self.weights.get(&format!("L{l}_EW3")).copied().unwrap_or(0);
            if w12.saturating_add(w3) != want_w {
                return Err(format!(
                    "qwen4: layer {l} FP8 routed expert weights {w12}+{w3} != verified extent {want_w}"
                ));
            }
            let s12 = self
                .weights
                .get(&format!("L{l}_EW12_scale"))
                .copied()
                .unwrap_or(0);
            let s3 = self
                .weights
                .get(&format!("L{l}_EW3_scale"))
                .copied()
                .unwrap_or(0);
            let si = self
                .weights
                .get(&format!("L{l}_EW_int_sa"))
                .copied()
                .unwrap_or(0);
            if expect_int_sa {
                if s12.saturating_add(s3).saturating_add(si) != want_s {
                    return Err(format!(
                        "qwen4: layer {l} FP8 routed expert scales {s12}+{s3}+{si} != verified extent {want_s}"
                    ));
                }
            } else if si != 0 || s12.saturating_add(s3) != want_s {
                return Err(format!(
                    "qwen4: layer {l} FP8 Wave MME expert scales {s12}+{s3} (si={si}) != verified extent {want_s}"
                ));
            }
        }
        Ok(())
    }

    fn check_scratch_names(&self) -> Result<(), String> {
        let bad: Vec<&str> = self
            .scratch
            .keys()
            .map(String::as_str)
            .filter(|n| weight_named(n))
            .collect();
        if bad.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "qwen4: the graphs bind weight-named buffers the packer does not know (they would \
                 run as zeros): {}",
                bad.join(", ")
            ))
        }
    }
}

/// A buffer name in the weight convention: a `W_` matrix (`L3_ahc_W_dn`, `F_hc_W_up`) or a
/// `_w` vector (`F_hc_norm_w`).
fn weight_named(name: &str) -> bool {
    let mut parts = name.split('_');
    parts.clone().any(|p| p == "W") || parts.next_back() == Some("w")
}

/// The arena bytes of buffers of `sizes` bytes, each as the arena hands it out
/// (`verified::ikh_plan_add`).
fn sum_planned(sizes: impl Iterator<Item = u64>) -> Result<u64, String> {
    let mut total = 0u64;
    for b in sizes {
        total = crate::verified::ikh_plan_add(total, b)
            .ok_or_else(|| "memory plan overflows u64".to_owned())?;
    }
    Ok(total)
}

/// One buffer's share of its arena (`verified::ikh_buf_bytes`, in units of `ikh_buf_unit`).
pub(super) fn planned_bytes(bytes: u64) -> Result<u64, String> {
    crate::verified::ikh_buf_bytes(bytes)
        .ok_or_else(|| format!("buffer of {bytes} bytes overflows u64 when rounded"))
}

pub(super) fn suballoc(arena: &mut HbmArena, bytes: u64) -> Result<u64, String> {
    let (addr, _off) = arena
        .suballoc(planned_bytes(bytes)?, crate::verified::ikh_buf_unit())
        .map_err(|e| format!("arena suballoc: {e}"))?;
    Ok(addr)
}

/// Verified arena ledger for one Qwen4-MoE load.
struct Q4LoadLedger {
    ledger: HbmLedgerGuard,
}

/// Validated speculative mode for [`Q4LoadGraphs::build`].
#[derive(Clone, Copy)]
enum Q4LoadMode<'a> {
    Plain,
    Mtp(&'a mtp::Q4MtpCfg),
    DFlash2 {
        dc: &'a dflash2::DFlash2Cfg,
        ks: &'a [u64],
        mtp_gate: bool,
    },
}

/// All load-time graphs and the resulting [`Q4Plan`], built through one shared production path.
struct Q4LoadGraphs {
    head_g: GraphBuilder,
    step_g: GraphBuilder,
    tile_g: TileGraphs,
    spec_g: Vec<(u64, GraphBuilder)>,
    mtp_first_g: Option<GraphBuilder>,
    bound_head: crate::engine::lm_head::BoundHead,
    plan: Q4Plan,
}

impl Q4LoadGraphs {
    #[allow(clippy::too_many_arguments)]
    fn build(
        spec: &ModelSpec,
        ple_layers: &[usize],
        ple_rows: Option<(&[usize], u64)>,
        tile: u64,
        lmax: u64,
        nch: u64,
        gdn_fast: bool,
        replay: bool,
        has_vision: bool,
        keep_cal: bool,
        mme_wave: bool,
        mode: Q4LoadMode<'_>,
        elf_hashes: &[(String, String)],
        tapped: &[String],
    ) -> Result<Self, String> {
        let (has_df2, has_mtp_ctx) = match mode {
            Q4LoadMode::Plain => (false, false),
            Q4LoadMode::Mtp(_) => (false, true),
            Q4LoadMode::DFlash2 { mtp_gate, .. } => (true, mtp_gate),
        };
        let head_g = build_q4_head_t1_graph(spec, elf_hashes);
        let mut step_g =
            build_q4_decode_step_graph_mode(spec, lmax, nch, gdn_fast, mme_wave, elf_hashes);
        // the step taps' tensors, persistent for a load that taps them (none otherwise)
        step_g.expose(tapped);
        let qsa_nch_init = nch.min(Q4_QSA_CHUNKED_MAX_CHUNKS);
        let tile_g = TileGraphs::build_mode(
            spec,
            tile,
            lmax,
            nch,
            qsa_nch_init,
            !ple_layers.is_empty(),
            has_df2,
            has_mtp_ctx,
            has_vision,
            keep_cal,
            mme_wave,
            elf_hashes,
        );
        let mut spec_g: Vec<(u64, GraphBuilder)> = match mode {
            Q4LoadMode::Plain => Vec::new(),
            Q4LoadMode::Mtp(m) => m
                .widths
                .iter()
                .map(|&k| {
                    let g = mtp::build_q4_spec_mtp_step_graph_slots_mode(
                        spec,
                        lmax,
                        nch,
                        &[k + 1],
                        m.kd,
                        m.ckpt_slots(),
                        m.nvd,
                        gdn_fast,
                        replay,
                        mme_wave,
                        elf_hashes,
                    );
                    (k, g)
                })
                .collect(),
            Q4LoadMode::DFlash2 { dc, ks, mtp_gate } => ks
                .iter()
                .map(|&k| {
                    let g = if mtp_gate {
                        graphs::build_q4_spec_dflash2_mtp_gate_step_graph_slots_mode(
                            spec,
                            dc,
                            lmax,
                            nch,
                            &[k + 1],
                            dc.block,
                            gdn_fast,
                            replay,
                            mme_wave,
                            elf_hashes,
                        )
                    } else {
                        graphs::build_q4_spec_dflash2_step_graph_slots_mode(
                            spec,
                            dc,
                            lmax,
                            nch,
                            &[k + 1],
                            dc.block,
                            gdn_fast,
                            replay,
                            mme_wave,
                            elf_hashes,
                        )
                    };
                    (k, g)
                })
                .collect(),
        };
        for (_, g) in &mut spec_g {
            g.expose(tapped);
        }
        let mtp_first_g = match mode {
            Q4LoadMode::Plain => None,
            Q4LoadMode::Mtp(m) => Some(mtp::build_q4_mtp_first_graph(
                spec, lmax, nch, m.kd, m.nvd, elf_hashes,
            )),
            Q4LoadMode::DFlash2 {
                dc,
                mtp_gate: true,
                ..
            } => Some(mtp::build_q4_mtp_first_graph_with_head(
                spec,
                lmax,
                nch,
                1,
                dc.nvd,
                dflash2::DV_HEAD,
                dflash2::DV_IDS,
                elf_hashes,
            )),
            Q4LoadMode::DFlash2 {
                mtp_gate: false, ..
            } => None,
        };
        let mut plan = Q4Plan::build(spec, ple_layers, ple_rows, tile, [&step_g, &head_g], &tile_g);
        let mut bound_head = crate::engine::lm_head::BoundHead::default();
        bound_head.note_graph(&head_g);
        bound_head.note_graph(&step_g);
        if mme_wave {
            plan.reserve_mme_wave_ctrl(spec)?;
        }
        for (_, g) in &spec_g {
            plan.add_step_graph(g);
            bound_head.note_graph(g);
        }
        if let Q4LoadMode::DFlash2 { dc, .. } = mode {
            let blk0 = dflash2::build_block0_graph(spec, dc, lmax, elf_hashes);
            bound_head.note_graph(&blk0);
            plan.add_model_graph(&blk0);
            plan.add_model_graph(&dflash2::build_ctx_graph(spec, dc, tile, lmax, elf_hashes));
        }
        if let Some(fg) = &mtp_first_g {
            bound_head.note_graph(fg);
            plan.add_model_graph(fg);
        }
        bound_head.check(spec)?;
        plan.check_scratch_names()?;
        let expect_int_sa = !mme_wave || !tile_g.gdn.mme_wave();
        plan.validate_fp8_experts_with(spec, keep_cal, expect_int_sa)?;
        Ok(Self {
            head_g,
            step_g,
            tile_g,
            spec_g,
            mtp_first_g,
            bound_head,
            plan,
        })
    }
}

/// Speculative mode for [`hbm_plan_report_with`].
pub enum Q4PlanReportMode<'a> {
    Plain,
    Mtp {
        widths: &'a [u64],
        nvd: u64,
    },
    DFlash2 {
        dc: &'a dflash2::DFlash2Cfg,
        widths: &'a [u64],
        mtp_gate: bool,
    },
}

/// Host-only itemised device-memory report and verified plan total of a Qwen4-MoE configuration.
pub fn hbm_plan_report(
    spec: &ModelSpec,
    max_ctx: u64,
    prefill_tile: u64,
) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    hbm_plan_report_with(spec, max_ctx, prefill_tile, Q4PlanReportMode::Plain, None)
}

/// Host-only itemised device-memory report and verified plan total of a Qwen4-MoE configuration
/// with an optional speculative mode (native MTP, DFlash2, or DFlash2 + MTP gate) and vision tower.
pub fn hbm_plan_report_with(
    spec: &ModelSpec,
    max_ctx: u64,
    prefill_tile: u64,
    mode: Q4PlanReportMode<'_>,
    vision: Option<&crate::vision::vit::VisionTower>,
) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    hbm_plan_report_mode(spec, max_ctx, prefill_tile, mode, vision, false)
}

/// [`hbm_plan_report_with`] with Wave MME BF16/FP8 routed-MoE lowering active (`--mme-firmware`).
pub fn hbm_plan_report_mme_wave(
    spec: &ModelSpec,
    max_ctx: u64,
    prefill_tile: u64,
    mode: Q4PlanReportMode<'_>,
    vision: Option<&crate::vision::vit::VisionTower>,
) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    hbm_plan_report_mode(spec, max_ctx, prefill_tile, mode, vision, true)
}

fn hbm_plan_report_mode(
    spec: &ModelSpec,
    max_ctx: u64,
    prefill_tile: u64,
    mode: Q4PlanReportMode<'_>,
    vision: Option<&crate::vision::vit::VisionTower>,
    mme_wave: bool,
) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    let ple_layers = validated_ple_layers(spec)?;
    let max_ctx = crate::verified::align_up(max_ctx.max(KV_CHUNK), KV_CHUNK);
    let tile = ladder_tile(prefill_tile);
    let ple_dim = spec.qwen4.as_ref().map_or(0, |q| q.ple_embed_dim);
    let ple_arg = (!ple_layers.is_empty()).then_some((&ple_layers[..], ple_dim));
    let (slack, has_spec, mtp_cfg, df2_ks, drafter_label, mtp_label) = match &mode {
        Q4PlanReportMode::Plain => (0, false, None, Vec::new(), None, None),
        Q4PlanReportMode::Mtp { widths, nvd } => {
            let m = mtp::Q4MtpCfg::validate(spec, widths, *nvd)?;
            let lbl = if m.nvd > 0 {
                format!("native MTP head (K={}, draft vocab {})", m.kd, m.nvd)
            } else {
                format!("native MTP head (K={})", m.kd)
            };
            (m.slack_rows, true, Some(m), Vec::new(), None, Some(lbl))
        }
        Q4PlanReportMode::DFlash2 {
            dc,
            widths,
            mtp_gate,
        } => {
            dc.check_target(spec)?;
            if *mtp_gate {
                let _ = mtp::Q4MtpCfg::validate(spec, &[1], 0)?;
            }
            let ks = spec_widths(widths, dc.block)?;
            let mtp_lbl = mtp_gate.then(|| {
                "DFlash2 MTP gate (1-row catch-up, shares DFlash2 draft vocab)".to_string()
            });
            (dc.block, true, None, ks, Some("dflash2 drafter"), mtp_lbl)
        }
    };
    let lmax = q4_kv_rows(max_ctx, slack);
    let nch = lmax / KV_CHUNK;
    let load_mode = match (&mode, &mtp_cfg) {
        (Q4PlanReportMode::Plain, _) => Q4LoadMode::Plain,
        (Q4PlanReportMode::Mtp { .. }, Some(m)) => Q4LoadMode::Mtp(m),
        (Q4PlanReportMode::DFlash2 { dc, mtp_gate, .. }, _) => Q4LoadMode::DFlash2 {
            dc,
            ks: &df2_ks,
            mtp_gate: *mtp_gate,
        },
        _ => unreachable!(),
    };
    let max_decode_t = match &load_mode {
        Q4LoadMode::Plain => 1,
        Q4LoadMode::Mtp(m) => m.widths.last().map_or(1, |&k| k + 1),
        Q4LoadMode::DFlash2 { ks, .. } => ks.last().map_or(1, |&k| k + 1),
    };
    let built = Q4LoadGraphs::build(
        spec,
        &ple_layers,
        ple_arg,
        tile,
        lmax,
        nch,
        true,
        false,
        vision.is_some(),
        false,
        mme_wave && mme_moe::mme_wave_model_eligible(spec, true, false, max_decode_t),
        load_mode,
        &[],
        &[],
    )?;
    let ws = planned_bytes(MIN_SHARED_WORKSPACE_BYTES)?;
    let ll = built.plan.load_ledger(ws, vision)?;
    let report = built.plan.mem_report(
        ws,
        has_spec,
        "qwen4",
        spec,
        max_ctx,
        tile,
        drafter_label,
        mtp_label.as_deref(),
        vision,
    )?;
    Ok((report, ll.ledger.total_bytes()))
}

// ------------------------------------------------------------------------------------------------
// Recipes
// ------------------------------------------------------------------------------------------------

/// The graphs of one prefill tile width.
pub(super) struct TileGraphs {
    embed: GraphBuilder,
    hc_expand: GraphBuilder,
    pub(super) ple: Option<GraphBuilder>,
    pub(super) gdn: GraphBuilder,
    qsa_nch: u64,
    pub(super) qsa: GraphBuilder,
    /// With DFlash2: the stream mean of a tapped layer's output into a drafter tap.
    tap: Option<GraphBuilder>,
    /// With native MTP: writes the MTP layer's K/V and QSA indexer caches for the tile.
    mtp_ctx: Option<GraphBuilder>,
    /// Image form of `mtp_ctx` (when loaded with a vision tower): reads pre-spliced `x0`
    /// embeddings instead of gathering `mtp_ctx_ids` inside the graph.
    mtp_ctxi: Option<GraphBuilder>,
}

impl TileGraphs {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        spec: &ModelSpec,
        t: u64,
        lmax: u64,
        nch: u64,
        qsa_nch: u64,
        has_ple: bool,
        taps: bool,
        mtp_ctx: bool,
        with_vision: bool,
        keep_cal: bool,
        elf_hashes: &[(String, String)],
    ) -> Self {
        Self::build_mode(
            spec,
            t,
            lmax,
            nch,
            qsa_nch,
            has_ple,
            taps,
            mtp_ctx,
            with_vision,
            keep_cal,
            false,
            elf_hashes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_mode(
        spec: &ModelSpec,
        t: u64,
        lmax: u64,
        nch: u64,
        qsa_nch: u64,
        has_ple: bool,
        taps: bool,
        mtp_ctx: bool,
        with_vision: bool,
        keep_cal: bool,
        mme_wave: bool,
        elf_hashes: &[(String, String)],
    ) -> Self {
        let qsa_lmax = qsa_nch * KV_CHUNK;
        Self {
            embed: build_q4_embed_graph(spec, t),
            hc_expand: build_q4_hc_expand_graph(spec, t),
            ple: has_ple.then(|| build_q4_prefill_ple_graph(spec, t, elf_hashes)),
            gdn: build_q4_prefill_gdn_layer_graph_mode(spec, t, keep_cal, mme_wave, elf_hashes),
            qsa_nch,
            qsa: build_q4_prefill_qsa_layer_graph_mode(
                spec,
                t,
                qsa_lmax,
                qsa_nch,
                q4_active_ctx(nch, lmax),
                keep_cal,
                mme_wave,
                elf_hashes,
            ),
            tap: taps.then(|| build_q4_hc_mean_graph(spec, t)),
            mtp_ctx: mtp_ctx.then(|| mtp::build_q4_mtp_ctx_graph(spec, t, lmax, nch, elf_hashes)),
            mtp_ctxi: (mtp_ctx && with_vision)
                .then(|| mtp::build_q4_mtp_ctx_graph_image(spec, t, lmax, nch, elf_hashes)),
        }
    }

    /// Every graph of the tile (the recipes `compile` produces).
    fn graphs(&self) -> impl Iterator<Item = &GraphBuilder> {
        [&self.embed, &self.hc_expand, &self.gdn, &self.qsa]
            .into_iter()
            .chain(self.ple.as_ref())
            .chain(self.tap.as_ref())
            .chain(self.mtp_ctx.as_ref())
            .chain(self.mtp_ctxi.as_ref())
    }

    fn compile(
        &self,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        log_ws: bool,
    ) -> Result<TileRecipes, String> {
        let c = |gb: &GraphBuilder, what: &str| -> Result<CompiledRecipe, String> {
            let r = gb
                .compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile qwen4 {what} recipe: {e}"))?;
            if log_ws {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB",
                    r.name,
                    r.from_cache,
                    mib(r.ws_size)
                );
            }
            Ok(r)
        };
        let mut qsa = HashMap::new();
        qsa.insert(self.qsa_nch, c(&self.qsa, "full-attention layer")?);
        Ok(TileRecipes {
            embed: c(&self.embed, "embed")?,
            hc_expand: c(&self.hc_expand, "stream expand")?,
            ple: self.ple.as_ref().map(|g| c(g, "PLE")).transpose()?,
            gdn: c(&self.gdn, "linear-attention layer")?,
            qsa,
            tap: self.tap.as_ref().map(|g| c(g, "drafter tap")).transpose()?,
            mtp_ctx: self
                .mtp_ctx
                .as_ref()
                .map(|g| c(g, "MTP context"))
                .transpose()?,
            mtp_ctxi: self
                .mtp_ctxi
                .as_ref()
                .map(|g| c(g, "MTP image context"))
                .transpose()?,
            prep: HashMap::new(),
        })
    }
}

/// Pre-bound `PreparedLaunch` tables for a prefill tile width (zero `BTreeMap` allocation per layer).
pub(super) struct TilePrepared {
    embed: [PreparedLaunch; 2],
    hc_expand: [PreparedLaunch; 2],
    /// Keyed by `(layer, parity, cur)` for PLE layers.
    ple: HashMap<(usize, usize, usize), PreparedLaunch>,
    /// Keyed by `(layer, parity, cur)` for GDN layers.
    gdn: HashMap<(usize, usize, usize), PreparedLaunch>,
    /// Keyed by `(nch_run, layer, parity, cur)` for QSA layers.
    qsa: HashMap<(u64, usize, usize, usize), PreparedLaunch>,
    /// QSA active-chunk buckets already prepared for this lane.
    prepared_qsa_buckets: BTreeSet<u64>,
}

/// The compiled recipes of one prefill tile width.
pub(super) struct TileRecipes {
    embed: CompiledRecipe,
    hc_expand: CompiledRecipe,
    ple: Option<CompiledRecipe>,
    gdn: CompiledRecipe,
    /// QSA prefill layer recipes keyed by active KV chunk bucket `nch_run`.
    qsa: HashMap<u64, CompiledRecipe>,
    tap: Option<CompiledRecipe>,
    mtp_ctx: Option<CompiledRecipe>,
    mtp_ctxi: Option<CompiledRecipe>,
    /// Per-lane pre-bound launch descriptors (keyed by active lane index so lane switches never
    /// alias another lane's `kv`/`pairs`/`ckpts` addresses).
    prep: HashMap<usize, TilePrepared>,
}

impl TileRecipes {
    fn all(&self) -> impl Iterator<Item = &CompiledRecipe> {
        [&self.embed, &self.hc_expand, &self.gdn]
            .into_iter()
            .chain(self.qsa.values())
            .chain(self.ple.as_ref())
            .chain(self.tap.as_ref())
            .chain(self.mtp_ctx.as_ref())
            .chain(self.mtp_ctxi.as_ref())
    }

    fn all_mut(&mut self) -> impl Iterator<Item = &mut CompiledRecipe> {
        [&mut self.embed, &mut self.hc_expand, &mut self.gdn]
            .into_iter()
            .chain(self.qsa.values_mut())
            .chain(self.ple.as_mut())
            .chain(self.tap.as_mut())
            .chain(self.mtp_ctx.as_mut())
            .chain(self.mtp_ctxi.as_mut())
    }

    fn max_ws(&self) -> u64 {
        self.all().map(|r| r.ws_size).max().unwrap_or(0)
    }

    fn bind_ws(&mut self, dev: &HpuDevice) -> Result<(), String> {
        for r in self.all_mut() {
            r.bind_shared_workspace(dev)
                .map_err(|e| format!("bind workspace of {}: {e}", r.name))?;
        }
        Ok(())
    }

    pub(super) fn ensure_prepared_for(
        &mut self,
        lane: usize,
        nch_run: u64,
        spec: &ModelSpec,
        ple_layers: &[usize],
        addrs: &Addrs,
    ) -> Result<(), String> {
        let r_bufs = [addrs.scratch("R_in")?, addrs.scratch("R_out")?];
        if let Some(prep) = self.prep.get_mut(&lane) {
            if !prep.prepared_qsa_buckets.contains(&nch_run) {
                let r = self
                    .qsa
                    .get(&nch_run)
                    .ok_or_else(|| format!("qwen4: missing QSA bucket {nch_run} to prepare"))?;
                Self::prepare_qsa_bucket(spec, addrs, r_bufs, nch_run, r, &mut prep.qsa)?;
                prep.prepared_qsa_buckets.insert(nch_run);
            }
            return Ok(());
        }
        let embed = [
            self.embed
                .prepare_launch(&addrs.model_bindings(&self.embed, false)?)
                .map_err(|e| format!("prepare {}: {e}", self.embed.name))?,
            self.embed
                .prepare_launch(&addrs.model_bindings(&self.embed, true)?)
                .map_err(|e| format!("prepare {}: {e}", self.embed.name))?,
        ];
        let hc_expand = [
            self.hc_expand
                .prepare_launch(&addrs.layer_bindings(
                    &self.hc_expand,
                    0,
                    false,
                    &[("R_out", r_bufs[0])],
                )?)
                .map_err(|e| format!("prepare {}: {e}", self.hc_expand.name))?,
            self.hc_expand
                .prepare_launch(&addrs.layer_bindings(
                    &self.hc_expand,
                    0,
                    true,
                    &[("R_out", r_bufs[0])],
                )?)
                .map_err(|e| format!("prepare {}: {e}", self.hc_expand.name))?,
        ];
        let mut ple = HashMap::new();
        if let Some(r) = &self.ple {
            for &l in ple_layers {
                let emb = addrs.scratch(&format!("L{l}_ple_emb"))?;
                for parity in [false, true] {
                    for cur in 0..2 {
                        let m = addrs.layer_bindings(
                            r,
                            l,
                            parity,
                            &[("R_in", r_bufs[cur]), ("R_out", r_bufs[1 - cur]), ("ple_emb", emb)],
                        )?;
                        ple.insert(
                            (l, usize::from(parity), cur),
                            r.prepare_launch(&m)
                                .map_err(|e| format!("prepare {} L{l}: {e}", r.name))?,
                        );
                    }
                }
            }
        }
        let mut gdn = HashMap::new();
        for l in 0..spec.n_layers as usize {
            if spec.is_full_attention_layer(l) {
                continue;
            }
            for parity in [false, true] {
                for cur in 0..2 {
                    let m = addrs.layer_bindings(
                        &self.gdn,
                        l,
                        parity,
                        &[("R_in", r_bufs[cur]), ("R_out", r_bufs[1 - cur])],
                    )?;
                    gdn.insert(
                        (l, usize::from(parity), cur),
                        self.gdn
                            .prepare_launch(&m)
                            .map_err(|e| format!("prepare {} L{l}: {e}", self.gdn.name))?,
                    );
                }
            }
        }
        let mut qsa = HashMap::new();
        let mut prepared_qsa_buckets = BTreeSet::new();
        for (&bkt, r) in &self.qsa {
            Self::prepare_qsa_bucket(spec, addrs, r_bufs, bkt, r, &mut qsa)?;
            prepared_qsa_buckets.insert(bkt);
        }
        if !prepared_qsa_buckets.contains(&nch_run) {
            return Err(format!("qwen4: missing QSA bucket {nch_run} to prepare"));
        }
        self.prep.insert(
            lane,
            TilePrepared {
                embed,
                hc_expand,
                ple,
                gdn,
                qsa,
                prepared_qsa_buckets,
            },
        );
        Ok(())
    }

    fn prepare_qsa_bucket(
        spec: &ModelSpec,
        addrs: &Addrs,
        r_bufs: [u64; 2],
        nch_run: u64,
        r: &CompiledRecipe,
        out: &mut HashMap<(u64, usize, usize, usize), PreparedLaunch>,
    ) -> Result<(), String> {
        for l in 0..spec.n_layers as usize {
            if !spec.is_full_attention_layer(l) {
                continue;
            }
            for parity in [false, true] {
                for cur in 0..2 {
                    let m = addrs.layer_bindings(
                        r,
                        l,
                        parity,
                        &[("R_in", r_bufs[cur]), ("R_out", r_bufs[1 - cur])],
                    )?;
                    out.insert(
                        (nch_run, l, usize::from(parity), cur),
                        r.prepare_launch(&m)
                            .map_err(|e| format!("prepare {} L{l}: {e}", r.name))?,
                    );
                }
            }
        }
        Ok(())
    }
}

/// The host side of the n-gram embedding: one table per PLE layer.
pub(super) struct HostPle {
    tiers: Vec<ple_storage::Tier>,
    verbose: bool,
    pub cfg: PleConfig,
    /// `(decoder layer, table)`, in layer order.
    pub tables: Vec<(usize, Qwen4Ple)>,
    pub dim: usize,
}

impl HostPle {
    fn open(
        dir: &Path,
        store: &SafetensorsStore,
        text_cfg: &crate::json::JsonValue,
        ple_layers: &[usize],
        n_layers: u64,
    ) -> Result<Option<Self>, String> {
        let Some(cfg) = PleConfig::from_text_config(text_cfg)? else {
            if ple_layers.is_empty() {
                return Ok(None);
            }
            return Err("the model names PLE layers but its config has no PLE settings".into());
        };
        let prefixes = find_ple_embedding_prefixes(store);
        let mut tables = Vec::with_capacity(ple_layers.len());
        for &l in ple_layers {
            let idx = cfg
                .ple_layer_index(l as u64, n_layers)
                .ok_or_else(|| format!("layer {l} is not in ple_layer_ids"))?;
            let tag = format!("layers.{l}.");
            let prefix = prefixes
                .iter()
                .find(|p| p.contains(&tag))
                .ok_or_else(|| format!("no n-gram table for PLE layer {l} in the checkpoint"))?;
            tables.push((l, Qwen4Ple::open(dir, store, prefix, &cfg, idx)?));
        }
        // (refused here, before a card is opened)
        let places = crate::engine::host_table::told();
        if !places.is_empty() {
            for (l, table) in &tables {
                table.join_group(&places).map_err(|e| format!("PLE L{l}: {e}"))?;
            }
        }
        let dim = cfg.ple_embed_dim as usize;
        Ok(Some(Self {
            cfg,
            tables,
            dim,
            tiers: Vec::new(),
            verbose: false,
        }))
    }

    /// The tables that this process keeps for several cards already, if it has them all.
    pub(super) fn kept_for_cards(&self) -> Option<Vec<std::sync::Arc<crate::engine::qwen4_ple_ram::ResidentTable>>> {
        self.tables.iter().map(|(_, t)| t.kept_for_cards()).collect()
    }

    /// Makes one copy of each table for several cards.
    pub(super) fn keep_for_cards(
        &self,
        tier: crate::engine::qwen4_ple_tier::PleTier,
        reserve: Option<u64>,
    ) -> Result<Vec<std::sync::Arc<crate::engine::qwen4_ple_ram::ResidentTable>>, String> {
        let kept = self.tables.iter().map(|(l, t)| t.keep_for_cards(*l, tier, reserve, crate::hostmem::HostMemory::read()));
        Ok(kept.collect::<Result<Vec<_>, _>>()?.into_iter().flatten().collect())
    }

    /// Starts background host-RAM loading for each Direct PLE table (called right after "ready").
    pub(super) fn start_direct_ram(
        &self,
        tier: crate::engine::qwen4_ple_tier::PleTier,
        prefix_reserve: Option<u64>,
    ) -> Result<(), String> {
        for (layer, table) in &self.tables {
            table.start_background_ram(*layer, tier, prefix_reserve)?;
        }
        Ok(())
    }

    pub(super) fn direct_stats(&self) -> Vec<(usize, crate::engine::qwen4_ple::PleLookupStats)> {
        self.tables
            .iter()
            .map(|(l, t)| (*l, t.stats()))
            .collect()
    }

    pub(super) fn log_direct_stats(&self, tag: &str) {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        for (layer, table) in &self.tables {
            let st = table.stats();
            if st.ram_rows == 0 && st.disk_rows == 0 {
                continue;
            }
            eprintln!(
                "[gaudium] PLE L{layer} {tag}: ram_rows={} disk_rows={} disk_wait={:.2}ms (ram={:.2}/{:.2} GiB chunks={}/{} corrupt={})",
                st.ram_rows,
                st.disk_rows,
                st.disk_wait_ms(),
                gib(st.loaded_bytes),
                gib(st.total_bytes),
                st.loaded_chunks,
                st.total_chunks,
                st.corrupt_chunks,
            );
        }
    }

    pub(super) fn log_direct_request_delta(
        &self,
        before: &[(usize, crate::engine::qwen4_ple::PleLookupStats)],
    ) {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        for ((layer, table), (_, prev)) in self.tables.iter().zip(before) {
            let d = table.stats().delta_since(*prev);
            if d.ram_rows == 0 && d.disk_rows == 0 {
                continue;
            }
            eprintln!(
                "[gaudium] PLE L{layer} req: ram_rows={} disk_rows={} disk_wait={:.2}ms (ram={:.2}/{:.2} GiB chunks={}/{})",
                d.ram_rows,
                d.disk_rows,
                d.disk_wait_ms(),
                gib(d.loaded_bytes),
                gib(d.total_bytes),
                d.loaded_chunks,
                d.total_chunks,
            );
        }
    }
}

// ------------------------------------------------------------------------------------------------
// The engine
// ------------------------------------------------------------------------------------------------

/// Device addresses of the plan's buffers.
#[derive(Debug, Default)]
pub(super) struct Addrs {
    pub weights: BTreeMap<String, u64>,
    pub kv: BTreeMap<String, u64>,
    pub pairs: BTreeMap<String, [u64; 2]>,
    /// Bytes of each buffer of a pair.
    pub pair_bytes: BTreeMap<String, u64>,
    pub ckpts: BTreeMap<String, u64>,
    pub scratch: BTreeMap<String, u64>,
    /// 256 MiB-window-placed HBM address of the Wave MME dynamic router (`L<l>_mme_rtr`).
    pub mme_wave_rtr: Option<u64>,
    /// 256 MiB-window-placed HBM base address of prefill metadata slot `0` (`L_mme_meta` only;
    /// monolithic recipes bind their own disjoint slot via `MmeWaveRuntime::register_monolithic`).
    pub mme_wave_meta: Option<u64>,
}

impl Addrs {
    /// Addresses for every buffer of `plan`; `alloc(arena, bytes)` places one buffer in arena
    /// 0 (weights), 1 (caches), 2 (state) or 3 (activations).
    fn assign(
        plan: &Q4Plan,
        alloc: &mut dyn FnMut(usize, u64) -> Result<u64, String>,
    ) -> Result<Self, String> {
        let mut a = Self::default();
        for (name, &b) in &plan.weights {
            if a.weights.contains_key(name) {
                continue;
            }
            if let Some(layer) = name.strip_suffix("_ahc_W_dn") {
                let inj = format!("{layer}_ahc_W_inj");
                if let Some(&tail) = plan.weights.get(&inj) {
                    if b.is_multiple_of(crate::verified::ikh_buf_unit()) {
                        // TODO(rusty-bends-overhaul): the two aligned weights exactly partition the packed view.
                        let bytes = b.checked_add(tail).ok_or("packed HC weight size overflow")?;
                        let base = alloc(0, bytes)?;
                        let tail_addr = base.checked_add(b).ok_or("packed HC weight address overflow")?;
                        a.weights.insert(name.clone(), base);
                        a.weights.insert(inj, tail_addr);
                        a.weights.insert(format!("{layer}_ahc_W_dn_inj"), base);
                        continue;
                    }
                }
            }
            a.weights.insert(name.clone(), alloc(0, b)?);
        }
        for (name, &b) in &plan.kv {
            a.kv.insert(name.clone(), alloc(1, b)?);
        }
        for (name, &b) in &plan.pairs {
            let a0 = alloc(2, b)?;
            let a1 = alloc(2, b)?;
            a.pairs.insert(name.clone(), [a0, a1]);
            a.pair_bytes.insert(name.clone(), b);
        }
        for (name, &b) in &plan.ckpts {
            a.ckpts.insert(name.clone(), alloc(2, b)?);
        }
        for (name, &b) in &plan.scratch {
            a.scratch.insert(name.clone(), alloc(3, b)?);
        }
        Ok(a)
    }

    /// The address of `name` in a pass at state parity `parity`
    /// (`verified::q4_pair_slot` picks the buffer of a state pair).
    fn get(&self, name: &str, parity: bool) -> Option<u64> {
        if let Some(base) = mme_moe::mme_wave_sentinel_base(name) {
            return self.weights.get(base).copied();
        }
        if mme_moe::is_mme_wave_rtr_tensor(name) {
            return self.mme_wave_rtr;
        }
        match classify(name) {
            BufKind::Weight => self.weights.get(name).copied(),
            BufKind::Kv => self.kv.get(name).copied(),
            BufKind::Pair { pair, side } => self
                .pairs
                .get(&pair)
                .map(|p| p[usize::from(crate::verified::q4_pair_slot(side == 1, parity))]),
            BufKind::Ckpt => self.ckpts.get(name).copied(),
            // (only graphs that Direct lowers have one)
            BufKind::State => None,
            BufKind::Scratch => self.scratch.get(name).copied(),
        }
    }

    /// The address of a speculative step's tensor `name` at state parity `parity`
    /// ([`classify_step`]; `verified::q4_pair_slot` picks the buffer of a state pair).
    fn step_get(&self, name: &str, parity: bool) -> Option<u64> {
        match classify_step(name) {
            (BufKind::Pair { pair, side }, _) => self
                .pairs
                .get(&pair)
                .map(|p| p[usize::from(crate::verified::q4_pair_slot(side == 1, parity))]),
            (BufKind::Ckpt, planned) => self.ckpts.get(&planned).copied(),
            _ => self.get(name, parity),
        }
    }

    /// Bindings of the speculative step's tensors `names` at state parity `parity`, binding
    /// per-layer `L<l>_mme_meta` tensors to the recipe's disjoint `meta_base` slice when present.
    fn step_names_with_meta<'a>(
        &self,
        label: &str,
        names: impl Iterator<Item = &'a str>,
        parity: bool,
        meta_base: Option<u64>,
    ) -> Result<BTreeMap<String, u64>, String> {
        let mut out = BTreeMap::new();
        for n in names {
            let a = if let Some(l) = mme_moe::parse_mme_wave_meta_layer(n) {
                meta_base.map(|base| base + (l as u64) * mme_moe::WAVE_META_STRIDE_BYTES)
            } else {
                self.step_get(n, parity)
            };
            let a = a.ok_or_else(|| format!("recipe {label}: no buffer for tensor '{n}'"))?;
            out.insert(n.to_owned(), a);
        }
        Ok(out)
    }

    #[cfg(test)]
    fn step_names<'a>(
        &self,
        label: &str,
        names: impl Iterator<Item = &'a str>,
        parity: bool,
    ) -> Result<BTreeMap<String, u64>, String> {
        self.step_names_with_meta(label, names, parity, None)
    }

    fn step_bindings_with_meta(
        &self,
        recipe: &CompiledRecipe,
        parity: bool,
        meta_base: Option<u64>,
    ) -> Result<BTreeMap<String, u64>, String> {
        self.step_names_with_meta(
            &recipe.name,
            recipe.tensors().iter().map(|t| t.name.as_str()),
            parity,
            meta_base,
        )
    }

    /// Every single buffer by name (the drafter's recipes bind from it; they bind no state pair).
    fn pool(&self) -> BTreeMap<String, u64> {
        let mut out = BTreeMap::new();
        for m in [&self.weights, &self.kv, &self.ckpts, &self.scratch] {
            out.extend(m.iter().map(|(k, &v)| (k.clone(), v)));
        }
        out
    }

    pub(super) fn scratch(&self, name: &str) -> Result<u64, String> {
        self.scratch
            .get(name)
            .copied()
            .ok_or_else(|| format!("qwen4: no buffer '{name}' in the plan"))
    }

    /// Bindings of a whole-model recipe's tensors `names` at state parity `parity`, binding
    /// per-layer `L<l>_mme_meta` tensors to the recipe's disjoint `meta_base` slice when present.
    fn model_names_with_meta<'a>(
        &self,
        label: &str,
        names: impl Iterator<Item = &'a str>,
        parity: bool,
        meta_base: Option<u64>,
    ) -> Result<BTreeMap<String, u64>, String> {
        let mut out = BTreeMap::new();
        for n in names {
            let a = if let Some(l) = mme_moe::parse_mme_wave_meta_layer(n) {
                meta_base.map(|base| base + (l as u64) * mme_moe::WAVE_META_STRIDE_BYTES)
            } else {
                self.get(n, parity)
            };
            let a = a.ok_or_else(|| format!("recipe {label}: no buffer for tensor '{n}'"))?;
            out.insert(n.to_owned(), a);
        }
        Ok(out)
    }

    fn model_names<'a>(
        &self,
        label: &str,
        names: impl Iterator<Item = &'a str>,
        parity: bool,
    ) -> Result<BTreeMap<String, u64>, String> {
        self.model_names_with_meta(label, names, parity, None)
    }

    /// Bindings of a generic per-layer prefill recipe's tensors `names` for layer `l` at state
    /// parity `parity`; `fixed` binds the launch-bound names.
    pub(super) fn layer_names<'a>(
        &self,
        label: &str,
        names: impl Iterator<Item = &'a str>,
        l: usize,
        parity: bool,
        fixed: &[(&str, u64)],
    ) -> Result<BTreeMap<String, u64>, String> {
        let mut out = BTreeMap::new();
        for n in names {
            let a = if let Some(&(_, a)) = fixed.iter().find(|(f, _)| *f == n) {
                Some(a)
            } else if n == "L_mme_meta" {
                self.mme_wave_meta
                    .map(|base| base + (l as u64) * mme_moe::WAVE_META_STRIDE_BYTES)
            } else if let Some(sfx) = n.strip_prefix("L_") {
                self.get(&format!("L{l}_{sfx}"), parity)
                    .or_else(|| self.scratch.get(n).copied())
            } else {
                self.get(n, parity)
            };
            let a = a.ok_or_else(|| {
                format!("recipe {label} (layer {l}): no buffer for tensor '{n}'")
            })?;
            out.insert(n.to_owned(), a);
        }
        Ok(out)
    }

    fn model_bindings(
        &self,
        recipe: &CompiledRecipe,
        parity: bool,
    ) -> Result<BTreeMap<String, u64>, String> {
        self.model_names(&recipe.name, recipe.tensors().iter().map(|t| t.name.as_str()), parity)
    }

    fn model_bindings_with_meta(
        &self,
        recipe: &CompiledRecipe,
        parity: bool,
        meta_base: Option<u64>,
    ) -> Result<BTreeMap<String, u64>, String> {
        self.model_names_with_meta(
            &recipe.name,
            recipe.tensors().iter().map(|t| t.name.as_str()),
            parity,
            meta_base,
        )
    }

    pub(super) fn layer_bindings(
        &self,
        recipe: &CompiledRecipe,
        l: usize,
        parity: bool,
        fixed: &[(&str, u64)],
    ) -> Result<BTreeMap<String, u64>, String> {
        self.layer_names(
            &recipe.name,
            recipe.tensors().iter().map(|t| t.name.as_str()),
            l,
            parity,
            fixed,
        )
    }
}

/// One verify width of the speculative step: `k` drafts after the anchor (`k + 1` rows).
struct Q4Width {
    k: u64,
    /// The step prepared at state parity 0 and 1.
    launches: [PreparedLaunch; 2],
    step: CompiledRecipe,
}

/// The active speculative drafter of a loaded Qwen4-MoE engine.
pub(super) enum Q4Drafter {
    DFlash2 {
        dflash2: DFlash2,
        /// Experimental `GAUDIUM_MTP_GATE=1`: 1-row MTP first-block recipe for gating verify width.
        mtp_gate: Option<CompiledRecipe>,
    },
    Mtp {
        cfg: mtp::Q4MtpCfg,
        first: CompiledRecipe,
    },
}

/// The speculative drafter (DFlash2 or native MTP) and the speculative steps it runs in.
pub(super) struct Q4Spec {
    /// The verify widths, narrowest first.
    widths: Vec<Q4Width>,
    pub drafter: Q4Drafter,
    /// Rows of the drafter's block: the anchor and its drafts (`next_ids` length).
    pub block: u64,
    /// The widths' launch times, kept from one request to the next (`WidthPolicy::with_cost`).
    pub cost: TreeCost,
    /// Requests take the step only while on (`set_speculative`).
    pub on: bool,
    /// Replay-form GDN verify steps (`gaudium_gdn_f32r`).
    pub(super) replay: bool,
}

impl Q4Spec {
    pub fn ks(&self) -> Vec<u64> {
        self.widths.iter().map(|w| w.k).collect()
    }

    fn method_name(&self) -> &'static str {
        match &self.drafter {
            Q4Drafter::DFlash2 { mtp_gate: Some(_), .. } => "dflash2+mtpgate",
            Q4Drafter::DFlash2 { .. } => "dflash2",
            Q4Drafter::Mtp { .. } => "mtp",
        }
    }

    fn is_dflash2(&self) -> bool {
        matches!(self.drafter, Q4Drafter::DFlash2 { .. })
    }

    fn has_mtp_ctx(&self) -> bool {
        matches!(
            self.drafter,
            Q4Drafter::Mtp { .. } | Q4Drafter::DFlash2 { mtp_gate: Some(_), .. }
        )
    }

    fn has_mtp_gate(&self) -> bool {
        matches!(self.drafter, Q4Drafter::DFlash2 { mtp_gate: Some(_), .. })
    }

    /// Abandons compiled verify step and drafter recipe handles on unconfirmed device teardown.
    pub(super) fn leak_recipes_for_device_teardown(&mut self) {
        for w in &mut self.widths {
            w.step.leak_for_device_teardown();
        }
        match &mut self.drafter {
            Q4Drafter::DFlash2 { dflash2, mtp_gate } => {
                dflash2.leak_recipes_for_device_teardown();
                if let Some(gate) = mtp_gate.as_mut() {
                    gate.leak_for_device_teardown();
                }
            }
            Q4Drafter::Mtp { first, .. } => {
                first.leak_for_device_teardown();
            }
        }
    }
}

/// The verify widths of `--draft-k` for a drafter of `block` rows, narrowest first: a listed
/// width is refused unless `verified::q4_spec_width_ok`; none listed means the default set less
/// the widths that do not fit the block.
fn spec_widths(draft_k: &[u64], block: u64) -> Result<Vec<u64>, String> {
    let mut ks: Vec<u64> = if draft_k.is_empty() {
        Q4_DEFAULT_WIDTHS
            .iter()
            .copied()
            .filter(|&k| crate::verified::q4_spec_width_ok(k, block))
            .collect()
    } else {
        draft_k.to_vec()
    };
    for &k in &ks {
        if !crate::verified::q4_spec_width_ok(k, block) {
            return Err(format!(
                "--draft-k {k}: a Qwen4-MoE DFlash2 step verifies 1..{} drafts (blocks of {block})",
                block.saturating_sub(1)
            ));
        }
    }
    ks.sort_unstable();
    ks.dedup();
    if ks.is_empty() {
        return Err(format!("qwen4: no verify width fits a DFlash2 block of {block}"));
    }
    Ok(ks)
}

/// Verify widths a drafter runs when `--draft-k` names none: the step picks one per launch from
/// the acceptance so far and each width's measured time (`WidthPolicy`). Rows cost more here than
/// on a dense model (each row routes to its own experts), so a narrow width is in the set.
pub(crate) const Q4_DEFAULT_WIDTHS: [u64; 3] = [1, 3, 7];

fn wave_row_limit(fp8_moe: bool) -> u64 {
    if fp8_moe {
        mme_moe::WAVE_FP8_MAX_T
    } else {
        mme_moe::WAVE_BF16_MAX_T
    }
}

/// A batched DFlash2 verifier also consumes one target row per active
/// lane. Plan for every lane choosing the widest step at the same time.
/// Only the automatic ladder may shrink. An explicit width still has to
/// pass the normal full-model Wave eligibility check.
pub(crate) fn fit_wave_defaults(
    widths: &mut Vec<u64>,
    lanes: usize,
    fp8_moe: bool,
    buckets_requested: bool,
) {
    if !buckets_requested {
        return;
    }
    // TODO(rusty-bends-overhaul): every mixed batch has sum(k + 1) <= the Wave row cap.
    let rows_per_lane = wave_row_limit(fp8_moe).checked_div(lanes as u64).unwrap_or(0);
    widths.retain(|&k| k < rows_per_lane);
}

/// What a speculative decode did.
#[derive(Debug, Default)]
struct SpecRun {
    steps: u64,
    drafted: u64,
    accepted: u64,
    /// `hist[a]`: steps that accepted exactly `a` drafts.
    hist: Vec<u64>,
    /// `tested[i]`: steps that verified draft `i` (their width was more than `i`).
    tested: Vec<u64>,
    /// Steps per loaded width (`Q4Spec::widths` order).
    width_steps: Vec<u64>,
    stopped_by_eos: bool,
    stopped_by_cancel: bool,
}

/// Intel Gaudi 2 engine for Qwen4-MoE checkpoints.
///
/// Field order is drop order: the recipes and pinned buffers go before the device.
pub struct Qwen4Engine {
    pub(super) spec_rt: Option<Q4Spec>,
    pub(super) vision: Option<crate::vision::vit::VisionTower>,
    vision_req: vision::VisionRequestState,
    rope: crate::engine::rope::RopeTables,
    tiles: HashMap<u64, TileRecipes>,
    head_t1: CompiledRecipe,
    decode_step: CompiledRecipe,
    decode_launches: [PreparedLaunch; 2],
    pub(super) stage_io: PinnedBuf,

    pub(super) spec: ModelSpec,
    /// The served context: what admission allows.
    pub(super) max_ctx: u64,
    /// Positions the caches, RoPE tables and graphs are planned for (`verified::q4_spec_rows`:
    /// the served context and the rows a speculative step may write past it).
    pub(super) lmax: u64,
    pub(super) nch: u64,
    pub(super) prefill_tile: u64,
    pub(super) ple_layers: Vec<usize>,
    pub(super) ple: Option<HostPle>,
    pub(super) verbose: bool,
    pub(super) cache: RecipeCache,
    pub(super) driver_version: String,
    pub(super) elf_hashes: Vec<(String, String)>,
    pub(super) addrs: Addrs,
    hbm_bytes: [u64; 5],
    pub(super) vocab: u64,
    last_reset_ms: f64,
    /// `--sample-check` of the current request: rows checked, rows where card and host differ.
    check: (u64, u64),
    /// Active FP8 activation-scale calibrator (`EngineConfig::fp8_calibrate`).
    calib: Option<ActCalibrator>,
    /// Device-trace windows (`--profile-steps`).
    prof: Option<crate::engine::prof_rt::ProfRt>,
    /// The live record the dashboard reads (load phases, HBM ledger, request and launch stats).
    pub(super) live: Arc<LiveReporter>,
    pub(super) drain_failed: bool,
    lanes: Option<lanes::Q4LaneRt>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    direct_capture: Option<direct::capture::Capture>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    prefill_comparison: Option<direct::prefix::WavePrefill>,
    mme_wave_enabled: bool,
    pub(super) mme_wave: Option<mme_moe::MmeWaveRuntime>,
    /// The step taps of the NIC-core features and the capture (`engine/insight/`), when a feature
    /// asked for them reads this model.
    pub(super) insight: Option<crate::engine::insight::Taps>,
    /// The circuit breaker of the request now running (`--circuit-breaker`).
    pub(super) breaker: Option<Arc<crate::circuit_breaker::Breaker>>,
    /// Bytes of each key cache (`L<l>_kcache`): the capture reads the active lane's.
    pub(super) tap_kv_bytes: BTreeMap<String, u64>,

    _arenas: Vec<HbmArena>,
    pub(super) dev: HpuDevice,
    pub(super) api: Arc<SynapseApi>,
}

impl Drop for Qwen4Engine {
    fn drop(&mut self) {
        if let Some(p) = self.ple.as_ref() {
            p.log_stats();
        }
        let drain_ok = self.dev.sync_all().is_ok() && !self.dev.is_undrained();
        self.drain_failed = crate::core::qwen4::drain_poison_next(self.drain_failed, drain_ok);
        if !self.drain_failed {
            let _ = self.disarm_mme_wave();
        }
        if self.drain_failed {
            self.preserve_resources_for_teardown();
        }
    }
}

/// Opens the checkpoint's spec and checks it is a Qwen4-MoE model this engine runs.
fn load_spec(cfg: &EngineConfig) -> Result<(ModelSpec, String), String> {
    let path = cfg.model_dir.join("config.json");
    let text =
        std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut spec =
        ModelSpec::from_config_json(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
    if spec.family != ModelFamily::Qwen4Moe {
        return Err(format!("Qwen4Engine: expected a Qwen4-MoE model, got {:?}", spec.family));
    }
    spec.validate()
        .map_err(|e| format!("verified ModelSpec validation failed: {e}"))?;
    if !crate::engine::moe::supported_shape(&spec) {
        return Err(format!(
            "Qwen4Engine: no kernels for this geometry (hidden={} heads={}q/{}kv head_dim={} \
             linear heads={}k/{}v experts={} (top {}) x {} shared={})",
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
    check_kernels(&spec)?;
    // routed experts by default; `--moe-form dense` runs the dense-masked reference
    spec.moe_routed = match crate::verified::ikr_decide_moe(true, cfg.moe_form, true) {
        crate::verified::IkMoeDecision::IkDecRouted => true,
        crate::verified::IkMoeDecision::IkDecDense => false,
        crate::verified::IkMoeDecision::IkDecRefused => {
            return Err("Qwen4Engine: routed MoE refused for this geometry".into())
        }
    };
    Ok((spec, text))
}

/// What load refuses of a checkpoint the kernels compute differently: routing weights left
/// unnormalised (`gaudium_moe_route` renormalises the selected experts' weights), index
/// blocks of another size than the QSA kernels group, and a PLE conv of another tap count or
/// dilation than `gaudium_ple_conv` runs.
fn check_kernels(spec: &ModelSpec) -> Result<(), String> {
    if !spec.norm_topk_prob {
        return Err(
            "Qwen4Engine: the checkpoint routes with unnormalised top-K weights (norm_topk_prob: false); the routing kernel renormalises the selected experts' weights"
                .into(),
        );
    }
    if (spec.rms_eps - HC_NORM_EPS).abs() > 1e-12 {
        return Err(format!(
            "Qwen4Engine: the hyper-connection norm kernels use rms_norm_eps {HC_NORM_EPS:e}, the checkpoint asks for {:e}",
            spec.rms_eps
        ));
    }
    let ratio = spec.qwen4.as_ref().map_or(0, |q| q.indexer_compress_ratio);
    if ratio != QSA_KERNEL_GROUP {
        return Err(format!(
            "Qwen4Engine: the sparse-attention kernels group {QSA_KERNEL_GROUP} tokens per index block, the checkpoint asks for {ratio}"
        ));
    }
    if let Some(q) = spec.qwen4.as_ref().filter(|q| !q.ple_layer_ids.is_empty()) {
        let (k, d) = (q.ple_conv_kernel_size, q.ngram_size);
        if (k, d) != (PLE_CONV_TAPS, PLE_CONV_DILATION) {
            return Err(format!(
                "Qwen4Engine: the PLE conv kernel runs {PLE_CONV_TAPS} taps at dilation {PLE_CONV_DILATION}, the checkpoint asks for {k} taps at dilation {d} (ple_conv_kernel_size, ngram_size)"
            ));
        }
    }
    Ok(())
}

/// Shared Qwen4-MoE parallel-lane eligibility decision used by both [`served_lanes`] and
/// [`check_options`].
fn lanes_policy_ok(cfg: &EngineConfig) -> bool {
    let cal = cfg.fp8_calibrate || cfg.kv_calibrate;
    let verify = crate::engine::lane_verify(&cfg.step, cfg.lanes);
    let ld = crate::engine::lane_drafter(cfg.spec.as_ref().map(|sc| sc.method.lane_kind()), verify);
    crate::core::qwen4::lanes_policy_ok(cfg.moe_lanes, cfg.moe_cache_mb > 0, false, ld, cal)
}

/// Lanes `Qwen4Engine` serves for `cfg` (`1` when parallel lanes are disabled or refused).
pub(super) fn served_lanes(cfg: &EngineConfig) -> usize {
    crate::verified::ln_served_lanes(cfg.lanes, crate::engine::MAX_LANES, lanes_policy_ok(cfg))
        as usize
}

/// What load refuses before touching the card: options this engine does not run yet.
fn check_options(cfg: &EngineConfig) -> Result<(), String> {
    if let Some(sc) = &cfg.spec {
        match &sc.method {
            SpecMethod::DFlash2 { .. } => {}
            SpecMethod::Mtp { tree: None, .. } => {}
            SpecMethod::Mtp { tree: Some(_), .. } => {
                return Err(
                    "Qwen4Engine: draft trees (--tree) are not wired up for Qwen4-MoE MTP yet; use chain MTP (--spec mtp)"
                        .into(),
                );
            }
            _ => {
                return Err(
                    "Qwen4Engine: only DFlash2 (--spec dflash2 --draft-model <dir>) and native MTP (--spec mtp) are wired up for Qwen4-MoE"
                        .into(),
                );
            }
        }
    }
    if cfg.step.mtp_gate
        && !matches!(
            cfg.spec.as_ref().map(|sc| &sc.method),
            Some(SpecMethod::DFlash2 { .. })
        )
    {
        return Err(
            "Qwen4Engine: --mtp-gate requires --spec dflash2 --draft-model <dir>".into(),
        );
    }
    if cfg.moe_cache_mb > 0 {
        return Err(
            "Qwen4Engine: a capped expert cache (--moe-cache-mb) is not wired up for Qwen4-MoE yet; every expert is resident in HBM"
                .into(),
        );
    }
    if cfg.step.gdn_verify_asked && cfg.step.gdn_verify == GdnVerify::Mme {
        return Err(
            "Qwen4Engine: --gdn-verify mme is not wired up for Qwen4-MoE yet; use checkpoint or replay"
                .into(),
        );
    }
    if cfg.lanes > 1 && !lanes_policy_ok(cfg) {
        if !cfg.moe_lanes {
            return Err(
                "Qwen4Engine: parallel lanes disabled by --moe-lanes=off (moe_lanes=false)".into(),
            );
        }
        if cfg.fp8_calibrate || cfg.kv_calibrate {
            return Err(
                "Qwen4Engine: calibration runs one request at a time (--parallel 1)".into(),
            );
        }
        return Err(
            "Qwen4Engine: the requested drafter or verify form is not supported for parallel lanes"
                .into(),
        );
    }
    Ok(())
}

/// Resolves Qwen4-MoE trunk weight precision through the verified `q4_decide_fp8` policy (or the
/// hybrid BF16-dense + FP8-routed-MoE policy for `WeightPrecision::HybridMoeFp8`) and
/// loads/validates the activation-scale table when needed. Runs before the card is opened.
pub(in crate::engine::qwen4) fn resolve_q4_precision(
    cfg: &EngineConfig,
    spec: &mut ModelSpec,
) -> Result<BTreeMap<String, crate::fp8::ActScale>, String> {
    resolve_q4_formats(cfg, spec, false)
}

/// [`resolve_q4_precision`], also for an engine whose routed experts scale their rows as they run
/// (`dynamic`): it needs none of their sites in the table.
pub(in crate::engine::qwen4) fn resolve_q4_formats(
    cfg: &EngineConfig,
    spec: &mut ModelSpec,
    dynamic: bool,
) -> Result<BTreeMap<String, crate::fp8::ActScale>, String> {
    resolve_q4_formats_as(cfg, spec, dynamic, crate::engine::first_scales::Scales::Read)
}

/// [`resolve_q4_formats`] for a load whose table of all-FP8 scales is measured before it
/// (`Scales::Pending`): the formats are decided as with the table, whose entries are not read.
// TODO(rusty-bends-overhaul): the formats decided without the table are those decided with it.
pub(in crate::engine::qwen4) fn resolve_q4_formats_as(
    cfg: &EngineConfig,
    spec: &mut ModelSpec,
    dynamic: bool,
    scales: crate::engine::first_scales::Scales,
) -> Result<BTreeMap<String, crate::fp8::ActScale>, String> {
    use crate::verified::{
        q4_decide_fp8, q4_is_fp8_refuse, q4_is_fp8_run, Q4Fp8Decision, Q4PrecReq,
    };
    let precision = cfg.precision.form(spec.family);
    if precision == WeightPrecision::HybridMoeFp8 {
        // TODO(rusty-bends-overhaul): extend Q4PrecReq / q4_decide_fp8 with HybridMoeFp8
        if cfg.fp8_calibrate {
            return Err(
                "Qwen4Engine: an FP8 calibration pass measures the BF16 graphs: run it with --precision bf16 or auto"
                    .into(),
            );
        }
        if !spec.moe_routed {
            return Err(
                "Qwen4Engine: --precision hybrid-moe-fp8 requires routed MoE (--moe-form auto or routed), not --moe-form dense"
                    .into(),
            );
        }
        spec.fp8_weights = false;
        spec.fp8_moe_experts = true;
        crate::engine::lm_head::resolve(cfg.lm_head, spec, cfg.verbose)?;
        let path = act_path_of(cfg);
        let env_set = std::env::var_os("GAUDIUM_FP8_ACT").is_some_and(|v| !v.is_empty());
        let (act, kept) = if cfg.fp8_act.is_some() || env_set || path.is_file() {
            let table = load_hybrid_moe_act_table(&path, spec)?;
            if !dynamic {
                require_expert_sites(&table.0, spec, &path)?;
            }
            table
        } else {
            // Decode Wave MME / TPC-indexed FP8 and `--prefill tile<=2048` with Wave MME need no
            // activation-scale table; wider `moe_hf8` prefill tiles (or runs without `--mme-firmware`)
            // fail closed right after graph planning when `act` is empty.
            Default::default()
        };
        spec.bf16_sites = kept;
        if cfg.verbose {
            if act.is_empty() {
                eprintln!(
                    "[gaudium] qwen4 precision: HYBRID-MOE-FP8 (BF16 dense + FP8 routed MoE experts, no activation-scale table loaded)"
                );
            } else {
                eprintln!(
                    "[gaudium] qwen4 precision: HYBRID-MOE-FP8 (BF16 dense + FP8 routed MoE experts), {} calibration entries from {}",
                    act.len(),
                    path.display()
                );
            }
        }
        return Ok(act);
    }
    let req = match precision {
        WeightPrecision::Auto => Q4PrecReq::Q4PrecAuto,
        WeightPrecision::Bf16 => Q4PrecReq::Q4PrecBf16,
        WeightPrecision::Fp8All => Q4PrecReq::Q4PrecFp8,
        WeightPrecision::Fp8 | WeightPrecision::HybridMoeFp8 => unreachable!("handled above"),
        WeightPrecision::Lbf16 => {
            return Err(
                "--precision lbf16 is currently only wired for Direct Muse Glimmer (not Qwen4-MoE); use auto, bf16, fp8 or fp8-all"
                    .into(),
            );
        }
    };
    let path = act_path_of(cfg);
    let need_probe = matches!(req, Q4PrecReq::Q4PrecFp8)
        || (matches!(req, Q4PrecReq::Q4PrecAuto) && spec.fp8_quantized);
    let pending = scales == crate::engine::first_scales::Scales::Pending;
    let table_res = if need_probe && !cfg.fp8_calibrate && pending {
        Some(Ok(Default::default()))
    } else if need_probe && !cfg.fp8_calibrate {
        Some(load_act_table_kept(&path, spec).and_then(|table| {
            if !dynamic && spec.moe_routed {
                require_expert_sites(&table.0, spec, &path)?;
            }
            Ok(table)
        }))
    } else {
        None
    };
    let has_table = table_res.as_ref().is_some_and(Result::is_ok);
    let decision = q4_decide_fp8(req, cfg.fp8_calibrate, spec.fp8_quantized, has_table);
    if q4_is_fp8_refuse(decision) {
        return match decision {
            Q4Fp8Decision::Q4RefuseCalFp8 => Err(
                "Qwen4Engine: an FP8 calibration pass measures the BF16 graphs: run it with --precision bf16 or auto"
                    .into(),
            ),
            Q4Fp8Decision::Q4RefuseNoTable => match table_res {
                Some(Err(e)) => Err(e),
                _ => Err(format!(
                    "Qwen4Engine: FP8 weights need this model's activation-scale table at {}. \
                     Create it with `gaudium --fp8-calibrate`.",
                    path.display()
                )),
            },
            _ => unreachable!("q4_is_fp8_refuse holds only for refuse decisions"),
        };
    }
    let fp8 = q4_is_fp8_run(decision);
    spec.fp8_weights = fp8;
    spec.fp8_moe_experts = fp8;
    crate::engine::lm_head::resolve(cfg.lm_head, spec, cfg.verbose)?;
    if !fp8 {
        if cfg.verbose {
            eprintln!(
                "[gaudium] qwen4 precision: BF16 weights{}",
                if cfg.fp8_calibrate {
                    ", FP8 CALIBRATION pass (recording site activations + per-expert MOE_FLAGS_CALC_AMAX)"
                } else {
                    ""
                }
            );
        }
        return Ok(BTreeMap::new());
    }
    let (act, kept) = table_res
        .expect("q4_fp8_never_without_table guarantees table_res is Some(Ok)")
        .expect("q4_fp8_never_without_table guarantees table_res is Ok");
    spec.bf16_sites = kept;
    if cfg.verbose {
        eprintln!(
            "[gaudium] qwen4 precision: FP8 weights per output channel (native moe_hf8 routed experts + static per-expert scales), {} calibration entries from {}",
            act.len(),
            path.display()
        );
    }
    Ok(act)
}

/// What one pass through the load's steps is for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Q4Run {
    /// Opens the card and loads the model.
    Load,
    /// Compiles the recipes and prints the memory plan, without the card.
    Plan,
    /// The server's check before it starts: no card, nothing compiled.
    Launch { card_hbm_bytes: Option<u64> },
}

/// What a pass through the load's steps ends with.
enum Q4Done {
    Engine(Box<Qwen4Engine>),
    Planned,
    Launch(crate::engine::LaunchCheck),
}

/// The recipe cache a load of `cfg` reads and writes.
fn recipe_cache_of(cfg: &EngineConfig) -> RecipeCache {
    if cfg.no_cache {
        RecipeCache::disabled()
    } else if let Some(dir) = &cfg.cache_dir {
        RecipeCache::at_dir(dir)
    } else {
        RecipeCache::from_env()
    }
}

/// The largest workspace among those of `graphs` whose recipe is in the recipe cache already,
/// read without the card and without compiling anything. 0 when none is cached, when the load
/// runs without a cache, or when the SynapseAI library cannot be used here. A load takes these
/// same recipes from the cache, so its shared workspace is at least this large.
fn cached_workspace_bytes<'a>(
    cfg: &EngineConfig,
    graphs: impl Iterator<Item = &'a GraphBuilder>,
) -> u64 {
    let cache = recipe_cache_of(cfg);
    if !cache.is_enabled() {
        return 0;
    }
    let Ok(api) = SynapseApi::load_default() else {
        return 0;
    };
    let api = Arc::new(api);
    let driver_version = api.driver_version().unwrap_or_else(|_| "unknown".into());
    // declared before every recipe: recipes drop before the session
    let Ok(_session) = CompileSession::open(Arc::clone(&api)) else {
        return 0;
    };
    graphs
        .filter_map(|g| {
            g.load_cached_with_hold(&api, &cache, &driver_version, false)
                .ok()
                .flatten()
        })
        .map(|r| r.ws_size)
        .max()
        .unwrap_or(0)
}

/// The start check's memory verdict (`verified::q4_launch_plan_fits`): the smallest plan a load
/// can come to (the load's own weights, caches, state and activations, no lane buffers, and a
/// shared workspace of `ws_cached` bytes: the largest among the load's recipes found in the
/// recipe cache, or the smallest a load plans when that is larger) against the card's whole
/// user HBM less the headroom a load keeps. The largest context named in a refusal is an
/// estimate from the plan's bytes per position.
#[allow(clippy::too_many_arguments)]
fn launch_verdict(
    plan: &Q4Plan,
    vision: Option<&crate::vision::vit::VisionTower>,
    n_lanes: u64,
    max_ctx: u64,
    lmax: u64,
    slack: u64,
    card_bytes: u64,
    ws_cached: u64,
    ple_required: u64,
    park_bytes: u64,
) -> Result<crate::engine::LaunchCheck, String> {
    use crate::engine::LaunchCheck;
    let over = || "qwen4 minimum HBM plan overflows u64".to_owned();
    let (vis_weights, vis_act) = vision.map_or((0, 0), |v| (v.hbm_weights_bytes(), v.hbm_act_bytes()));
    let weights = crate::verified::ikh_bytes_add(plan.weights_bytes()?, vis_weights).ok_or_else(over)?;
    let (target_kv, drafter_kv) = plan.kv_split_bytes()?;
    let state = plan.state_bytes()?;
    let scratch = crate::verified::ikh_bytes_add(plan.scratch_bytes()?, vis_act).ok_or_else(over)?;
    let ws_min = planned_bytes(ws_cached.max(MIN_SHARED_WORKSPACE_BYTES))?;
    let ws_note = if ws_cached >= MIN_SHARED_WORKSPACE_BYTES {
        " (cached recipes)"
    } else {
        " or more"
    };
    let per_lane =
        crate::core::qwen4::lane_per_lane_bytes(target_kv, state, drafter_kv).ok_or_else(over)?;
    let shared_min =
        crate::core::qwen4::lane_shared_bytes(weights, scratch, ple_required, ws_min).ok_or_else(over)?;
    // a load with PLE fills the spare HBM with PLE rows, less the parking slots
    let reserve = if ple_required > 0 {
        HBM_HEADROOM_BYTES.saturating_add(park_bytes)
    } else {
        HBM_HEADROOM_BYTES
    };
    let card_usable = card_bytes.saturating_sub(reserve);
    let ple_note = if ple_required > 0 { format!(" + PLE {:.3}", gib(ple_required)) } else { String::new() };
    let lanes_bytes = n_lanes.checked_mul(per_lane).ok_or_else(over)?;
    let total_min = crate::core::qwen4::lane_plan_total(n_lanes, per_lane, shared_min).ok_or_else(over)?;
    let plan_line = format!(
        "at least {:.2} GiB = weights {:.2} + {n_lanes} x {:.2} per lane (kv {:.2}, state {:.2}) + activations {:.2} + workspace {:.2}{ws_note}{ple_note}",
        gib(total_min),
        gib(weights),
        gib(per_lane),
        gib(target_kv.saturating_add(drafter_kv)),
        gib(state),
        gib(scratch),
        gib(ws_min),
    );
    if crate::core::qwen4::launch_plan_fits(n_lanes, per_lane, shared_min, card_usable) {
        return Ok(LaunchCheck::Passed(format!(
            "context {max_ctx} x {n_lanes} lanes plans {plan_line}, within the card's {:.2} GiB usable HBM ({:.2} GiB to spare before the runtime's own share of the card, which is known when the card is opened); the exact plan is checked at load",
            gib(card_usable),
            gib(card_usable.saturating_sub(total_min)),
        )));
    }
    let shortfall = crate::core::qwen4::lane_plan_shortfall(n_lanes, per_lane, shared_min, card_usable)
        .unwrap_or(u64::MAX);
    // (the message only) the positions the lanes' share of the card holds, at this plan's bytes
    // per position, in whole KV chunks and less the drafter's rows
    let hint = match (card_usable.checked_sub(shared_min), lanes_bytes / lmax.max(1)) {
        (Some(room), per_pos) if per_pos > 0 => {
            let pos = room / per_pos / KV_CHUNK * KV_CHUNK;
            let ctx = pos.saturating_sub(slack) / KV_CHUNK * KV_CHUNK;
            if ctx >= KV_CHUNK {
                format!("a context of about {ctx} or less fits {n_lanes} lanes (--build-cache prints the exact plan)")
            } else {
                format!("no context fits {n_lanes} lanes of this model")
            }
        }
        _ => "the weights alone do not fit: use a smaller precision or model".to_owned(),
    };
    Ok(LaunchCheck::Refused(format!(
        "Qwen4Engine: context {max_ctx} ({lmax} positions) x {n_lanes} lanes plans {plan_line}, and the card has {:.2} GiB usable HBM ({:.2} GiB in all - {:.2} GiB headroom): short by at least {:.2} GiB ({shortfall} bytes); {hint}",
        gib(card_usable),
        gib(card_bytes),
        gib(reserve),
        gib(shortfall),
    )))
}

/// A prompt's prefill between two tiles: the tiles it runs, and what a tile hands the next one
/// (rows done, state parity, the buffer holding the last tile's output rows).
pub(super) struct PrefillRun {
    prompt_len: usize,
    /// The tiles of the prompt, widest first.
    tiles: Vec<u64>,
    /// Tiles launched so far.
    next: usize,
    drafter: bool,
    is_mtp: bool,
    is_dflash2: bool,
    taps: Vec<(usize, u64)>,
    r_bufs: [u64; 2],
    rw: u64,
    parity: bool,
    pos: usize,
    compile_ms: f64,
    launches: u64,
    ple_ms: f64,
    h2d_ms: f64,
    launch_ms: f64,
    sync_ms: f64,
    last: (u64, u64),
    tiles_done: Vec<(u64, u64)>,
    ple_bufs: Vec<PleBatch>,
}

impl PrefillRun {
    /// Tiles launched so far.
    pub(super) fn tiles_run(&self) -> u64 {
        self.next as u64
    }

    /// Tiles of the whole prompt.
    pub(super) fn tiles_total(&self) -> u64 {
        self.tiles.len() as u64
    }

    /// Tiles not launched yet.
    pub(super) fn tiles_left(&self) -> u64 {
        self.tiles_total() - self.tiles_run()
    }

    /// The recurrent-state parity after the tiles launched so far.
    pub(super) fn parity(&self) -> bool {
        self.parity
    }

    /// Lazy recipe compile time inside the tiles launched so far, in ms.
    pub(super) fn compile_ms(&self) -> f64 {
        self.compile_ms
    }
}

impl Qwen4Engine {
    /// Loads a Qwen4-MoE checkpoint onto the card.
    pub fn load(cfg: &EngineConfig) -> Result<Self, String> {
        match Self::load_or_plan(cfg, Q4Run::Load)? {
            Q4Done::Engine(e) => Ok(*e),
            _ => Err("qwen4: load returned no engine".into()),
        }
    }

    /// Compiles every recipe a load needs into the recipe cache and prints the memory plan,
    /// without opening the card (it can run beside a process that holds the card).
    pub fn build_cache(cfg: &EngineConfig) -> Result<(), String> {
        Self::load_or_plan(cfg, Q4Run::Plan).map(|_| ())
    }

    /// What a server checks before it starts, without the card and without compiling: the
    /// context is one the block selection can rank, and the smallest device-memory plan a load
    /// of `cfg` can come to fits `card_hbm_bytes`, the card's whole user HBM (`None`: no card
    /// is visible, so only the context is checked). It takes the steps of a load up to its
    /// memory plan, so it plans what the load plans, and counts the shared workspace of the
    /// load's recipes that are in the recipe cache already (after a load or a `--build-cache`
    /// of the same configuration that is the load's own workspace). `Err` is a configuration
    /// it could not plan; the load reports that.
    pub fn launch_check(
        cfg: &EngineConfig,
        card_hbm_bytes: Option<u64>,
    ) -> Result<crate::engine::LaunchCheck, String> {
        match Self::load_or_plan(cfg, Q4Run::Launch { card_hbm_bytes })? {
            Q4Done::Launch(c) => Ok(c),
            _ => Err("qwen4: the launch check returned no verdict".into()),
        }
    }

    fn load_or_plan(cfg: &EngineConfig, run: Q4Run) -> Result<Q4Done, String> {
        let t_start = Instant::now();
        let plan_only = matches!(run, Q4Run::Plan);
        let launch = match run {
            Q4Run::Launch { card_hbm_bytes } => Some(card_hbm_bytes),
            _ => None,
        };
        check_options(cfg)?;
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        if cfg.q4_step_prefill || cfg.q4_save_prefill.is_some() || cfg.q4_resume_prefill.is_some() {
            return Err("Qwen4 prefill comparisons require Linux x86-64".into());
        }
        let (mut spec, cfg_text) = load_spec(cfg)?;
        let fp8_act_table = resolve_q4_precision(cfg, &mut spec)?;
        // TODO(rusty-bends-overhaul): only an engine whose graphs keep the same sites in BF16 loads such a table.
        if let Some(site) = spec.bf16_sites.first() {
            return Err(format!("the activation table keeps {} sites in BF16 ({site} first), which this engine cannot do", spec.bf16_sites.len()));
        }
        let keep_cal = cfg.fp8_calibrate;
        let ple_layers = validated_ple_layers(&spec)?;
        let max_ctx = crate::verified::align_up(cfg.max_ctx.max(KV_CHUNK), KV_CHUNK);
        let prefill_tile = resolve_q4_prefill_tile(cfg)?;
        // Declared before every host-pinned buffer, arena, drafter, vision tower, or compiled
        // recipe so clean-drain error paths drop device resources before `HpuDevice::drop`
        // calls `synDestroy`.
        let mut dev_slot: Option<HpuDevice> = None;
        // the drafter (its checkpoint or native MTP head is checked against the model before the card is touched)
        let mut df2 = match cfg.spec.as_ref().map(|sc| &sc.method) {
            Some(SpecMethod::DFlash2 { draft_model }) => Some(DFlash2::open(draft_model, &spec)?),
            _ => None,
        };
        let mtp_cfg = match cfg.spec.as_ref() {
            Some(sc) => match &sc.method {
                SpecMethod::Mtp { draft_vocab, .. } => {
                    let nvd = if *draft_vocab > 0 {
                        *draft_vocab
                    } else {
                        cfg.step
                            .draft_rows(spec.vocab, crate::engine::shared::drafts::draft_vocab::DV_TAIL)?
                    };
                    Some(mtp::Q4MtpCfg::validate(&spec, &sc.draft_k, nvd)?)
                }
                _ => None,
            },
            None => None,
        };
        let slack = df2
            .as_ref()
            .map_or(0, |d| d.cfg.block)
            .max(mtp_cfg.as_ref().map_or(0, |m| m.slack_rows));
        let block = df2
            .as_ref()
            .map_or(0, |d| d.cfg.block)
            .max(mtp_cfg.as_ref().map_or(0, |m| m.ckpt_slots()));
        let lmax = q4_kv_rows(max_ctx, slack);
        let nch = lmax / KV_CHUNK;
        if !crate::verified::q4_qsa_blocks_fit(lmax, QSA_KERNEL_GROUP, QSA_SELECT_MAX_BLOCKS) {
            // (the message only: --max-ctx is rounded up to whole KV chunks, the drafter's rows
            // are added and the sum is rounded up again)
            let top = (QSA_SELECT_MAX_BLOCKS * QSA_KERNEL_GROUP) / KV_CHUNK * KV_CHUNK;
            let largest = (top - slack) / KV_CHUNK * KV_CHUNK;
            let refusal = format!(
                "Qwen4Engine: --max-ctx {max_ctx} plans {lmax} positions{}, {} index blocks of {QSA_KERNEL_GROUP} tokens; the sparse-attention block selection ranks at most {QSA_SELECT_MAX_BLOCKS} ({} positions): use --max-ctx {} or less",
                if slack > 0 { format!(" (with {slack} rows of drafter slack)") } else { String::new() },
                lmax.div_ceil(QSA_KERNEL_GROUP),
                QSA_SELECT_MAX_BLOCKS * QSA_KERNEL_GROUP,
                largest
            );
            return match launch {
                Some(_) => Ok(Q4Done::Launch(crate::engine::LaunchCheck::Refused(refusal))),
                None => Err(refusal),
            };
        }
        if launch == Some(None) {
            // no card to size the plan against
            return Ok(Q4Done::Launch(crate::engine::LaunchCheck::Passed(format!(
                "context {max_ctx} ({lmax} positions) is within the block selection's {} positions; no card is visible, so its memory plan is checked at load",
                QSA_SELECT_MAX_BLOCKS * QSA_KERNEL_GROUP
            ))));
        }
        let mut vision = vision::plan_vision(&spec, cfg)?;

        // the host n-gram tables (checked against the config before anything else is spent)
        let store = SafetensorsStore::open(&cfg.model_dir)
            .map_err(|e| format!("open safetensors in {}: {e}", cfg.model_dir.display()))?;
        let root = parse_json(&cfg_text).map_err(|e| format!("parse config.json: {e}"))?;
        let text_cfg = root.get("text_config").unwrap_or(&root);
        let mut ple = HostPle::open(&cfg.model_dir, &store, text_cfg, &ple_layers, spec.n_layers)?;

        // kernels and their fingerprints, before SynapseAI is loaded
        let kenv = KernelEnv::configure_from_dir(&cfg.kernels_dir)?;
        if let Some(d) = df2.as_mut() {
            d.cfg.nvd = cfg
                .step
                .draft_rows(spec.vocab, crate::engine::shared::drafts::draft_vocab::DV_TAIL)?;
            if cfg.verbose && d.cfg.nvd > 0 {
                eprintln!(
                    "[gaudium] qwen4 dflash2: draft vocabulary {} of {} rows",
                    d.cfg.nvd, spec.vocab
                );
            }
            let have_ring = dflash2::DFLASH2_RING_ELFS
                .iter()
                .all(|e| kenv.present_elfs.contains_key(*e))
                && (!d.cfg.is_causal || kenv.present_elfs.contains_key("GAUDIUM_DSSOFTR_ELF"))
                && kenv.step_glue_hash().is_some()
                && kenv.kernels_dir.join(crate::kernels::SPEC_GLUE).is_file();
            if cfg.step.draft_ring == Some(true) && !have_ring {
                return Err(format!(
                    "--draft-ring 1: the ring kernels ({}) or glue libraries {} / {} are missing from {}",
                    dflash2::DFLASH2_RING_ELFS.join(", "),
                    crate::kernels::STEP_GLUE,
                    crate::kernels::SPEC_GLUE,
                    kenv.kernels_dir.display()
                ));
            }
            d.cfg.plan_context(
                lmax,
                prefill_tile.max(block),
                cfg.step.draft_ring.unwrap_or(have_ring),
            );
            if cfg.verbose && d.cfg.ring > 0 {
                eprintln!(
                    "[gaudium] qwen4 dflash2: context rings of {} rows (window {}) instead of {} rows per cache",
                    d.cfg.ring, d.cfg.window, lmax
                );
            }
        }
        let have_fast_gdn = kenv.present_elfs.contains_key("GAUDIUM_GDNV_ELF")
            && kenv.step_glue_hash().is_some();
        if cfg.step.gdn_fast_rows == Some(true) && !have_fast_gdn {
            return Err(format!(
                "--gdn-fast-rows 1: GAUDIUM_GDNV_ELF or {} is missing from {}",
                crate::kernels::STEP_GLUE,
                kenv.kernels_dir.display()
            ));
        }
        let gdn_fast = cfg.step.gdn_fast_rows.unwrap_or(have_fast_gdn);
        if cfg.verbose && gdn_fast {
            eprintln!("[gaudium] qwen4: using vector-loaded GDN row kernel (gaudium_gdn_f32v)");
        }
        let mtp_gate = df2.is_some() && cfg.step.mtp_gate;
        if mtp_gate {
            let _ = mtp::Q4MtpCfg::validate(&spec, &[1], 0)?;
        }
        let n_lanes = served_lanes(cfg);
        let step_verify = crate::engine::lane_verify(&cfg.step, n_lanes as u64);
        let has_drafter = df2.is_some() || mtp_cfg.is_some();
        let have_replay = spec.n_linear_layers() > 0
            && has_drafter
            && kenv.present_elfs.contains_key(spec_replay::GDNR_ELF)
            && kenv.step_glue_hash().is_some();
        if cfg.step.gdn_verify_asked
            && step_verify == GdnVerify::Replay
            && spec.n_linear_layers() > 0
            && has_drafter
            && !have_replay
        {
            return Err(format!(
                "--gdn-verify replay: {} or {} is missing from {}",
                spec_replay::GDNR_ELF,
                crate::kernels::STEP_GLUE,
                kenv.kernels_dir.display()
            ));
        }
        let replay = step_verify == GdnVerify::Replay
            && spec.n_linear_layers() > 0
            && has_drafter
            && have_replay;
        if cfg.verbose && has_drafter && spec.n_linear_layers() > 0 {
            eprintln!(
                "[gaudium] qwen4: speculative GDN verify form = {}",
                if replay { "replay (gaudium_gdn_f32r)" } else { "checkpoint" }
            );
        }
        let have_samp = crate::engine::sampler::vocab_supported(spec.vocab)
            && crate::engine::sampler::SAMPLER_ELFS
                .iter()
                .all(|e| kenv.present_elfs.contains_key(*e))
            && kenv.step_glue_hash().is_some();
        let batched_sampled = n_lanes > 1 && have_samp;
        let buckets_requested = crate::mme::start::started().is_some_and(|s| s.buckets_requested);
        let ks = match (&df2, &mtp_cfg) {
            (Some(_), _) => {
                let requested = cfg.spec.as_ref().map_or(&[][..], |s| &s.draft_k);
                let mut widths = spec_widths(requested, block)?;
                if requested.is_empty() {
                    let before = widths.len();
                    fit_wave_defaults(&mut widths, n_lanes, spec.has_fp8_moe(), buckets_requested);
                    if widths.is_empty() {
                        return Err(format!("no Qwen4 DFlash2 verify width fits {n_lanes} Wave lanes"));
                    }
                    if widths.len() != before {
                        eprintln!(
                            "[gaudium] qwen4: Wave row budget for {n_lanes} lanes selects DFlash2 widths {widths:?}"
                        );
                    }
                }
                widths
            }
            (_, Some(m)) => m.widths.clone(),
            (None, None) => Vec::new(),
        };
        let have_mme_wave_kernels = kenv.kernels_dir.join(crate::kernels::MME_GLUE).is_file()
            && mme_moe::mme_wave_required_elfs(&spec)
                .iter()
                .all(|e| kenv.present_elfs.contains_key(*e));
        let max_verify_rows = ks.last().map_or(1, |&k| k + 1);
        let max_decode_t = (n_lanes as u64).saturating_mul(max_verify_rows);
        let mme_wave = crate::mme::start::started().is_some()
            && have_mme_wave_kernels
            && mme_moe::mme_wave_model_eligible(&spec, true, keep_cal, max_decode_t);
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let direct_capture = direct::capture::Capture::request(cfg, &spec, mme_wave, run)?;
        if buckets_requested && (!mme_wave || !mme_moe::v2_model(&spec)) {
            let cap = wave_row_limit(spec.has_fp8_moe());
            if max_decode_t > cap {
                return Err(format!(
                    "--mme-buckets-v2 needs {max_decode_t} verify rows for {n_lanes} lanes with \
                     {max_verify_rows} rows each, above the Wave limit of {cap}. Reduce --parallel or --draft-k."
                ));
            }
            return Err("--mme-buckets-v2 requires Qwen4-35B-A3B with eligible Wave MME kernels".into());
        }
        if crate::mme::start::started().is_some() && !mme_wave {
            if !have_mme_wave_kernels {
                eprintln!(
                    "[gaudium] qwen4: --mme-firmware is active but {} or Wave MME ELFs are missing in {}; using standard MoE path",
                    crate::kernels::MME_GLUE,
                    kenv.kernels_dir.display()
                );
            } else if cfg.verbose {
                eprintln!(
                    "[gaudium] qwen4: --mme-firmware is active (Wave MME not enabled for this model configuration; fp8_dense={}, fp8_moe={}, cal={}, max_decode_t={})",
                    spec.fp8_weights, spec.has_fp8_moe(), keep_cal, max_decode_t
                );
            }
        } else if mme_wave && (cfg.verbose || plan_only) {
            eprintln!(
                "[gaudium] qwen4: Wave MME {} routed-MoE enabled (--mme-firmware)",
                if spec.has_fp8_moe() { "FP8" } else { "BF16" }
            );
        }
        let mut req_elfs = qwen4_required_elfs_for_mode(
            &spec,
            df2.as_ref().map(|d| &d.cfg),
            gdn_fast,
            replay,
            n_lanes > 1,
            mme_wave,
        );
        if n_lanes > 1 && !batched_sampled {
            req_elfs.retain(|e| !crate::engine::sampler::SAMPLER_ELFS.contains(e));
        }
        if let Some(m) = &mtp_cfg {
            for elf in mtp::q4_mtp_required_elfs(&spec, m.has_rec()) {
                if !req_elfs.contains(&elf) {
                    req_elfs.push(elf);
                }
            }
            if cfg.verbose && m.nvd > 0 {
                eprintln!(
                    "[gaudium] qwen4 mtp: draft vocabulary {} of {} rows",
                    m.nvd, spec.vocab
                );
            }
        } else if mtp_gate {
            for elf in mtp::q4_mtp_required_elfs(&spec, false) {
                if !req_elfs.contains(&elf) {
                    req_elfs.push(elf);
                }
            }
            if cfg.verbose {
                eprintln!("[gaudium] qwen4 dflash2: MTP verify-width gate enabled (--mtp-gate)");
            }
        }
        let mut elf_hashes = kenv.fingerprint_hashes(&req_elfs)?;
        if mme_wave {
            elf_hashes.push(kenv.glue_hash(crate::kernels::MME_GLUE)?);
        }

        // ---- graphs and the memory plan ----
        // one speculative step per verify width, every one with the block's checkpoint slots
        let ple_rows = ple
            .as_ref()
            .map(|p| (p.tables.iter().map(|(l, _)| *l).collect::<Vec<_>>(), p.dim as u64));
        let load_mode = if let Some(d) = df2.as_ref() {
            Q4LoadMode::DFlash2 {
                dc: &d.cfg,
                ks: &ks,
                mtp_gate,
            }
        } else if let Some(m) = mtp_cfg.as_ref() {
            Q4LoadMode::Mtp(m)
        } else {
            Q4LoadMode::Plain
        };
        // step taps: what the NIC-core features and the capture ask of this load, decided first
        // as if every core answered (a plan without the card plans their buffers so); the
        // device's own answer below may turn a feature off, and the graphs are then built again
        // without its tensors
        let tap_model = insight::tap_model(&spec);
        let want_with = |cores: crate::engine::insight::Cores| {
            crate::engine::insight::want(
                &tap_model,
                max_ctx,
                n_lanes as u64,
                cores,
                cfg.probes_file.as_deref(),
                cfg.steer_file.as_ref(),
            )
        };
        let mut tap_want = want_with(crate::engine::insight::Cores::all())?;
        let build_graphs = |w: Option<&crate::engine::insight::Want>| -> Result<(Q4LoadGraphs, crate::engine::insight::CoreRead), String> {
            let tapped = insight::exposed(w, &[]);
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            let tapped = match &direct_capture {
                Some(capture) => capture.expose(tapped),
                None => tapped,
            };
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            let tapped = if cfg.q4_step_prefill {
                let mut names = tapped;
                names.push(direct::prefix::RESIDUAL.to_owned());
                names
            } else {
                tapped
            };
            let mut g = Q4LoadGraphs::build(
                &spec,
                &ple_layers,
                ple_rows.as_ref().map(|(l, d)| (&l[..], *d)),
                prefill_tile,
                lmax,
                nch,
                gdn_fast,
                replay,
                vision.is_some(),
                keep_cal,
                mme_wave,
                load_mode,
                &elf_hashes,
                &tapped,
            )?;
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            if let Some(capture) = &direct_capture {
                capture.validate(&g)?;
            }
            let lens = match w {
                Some(w) => crate::engine::insight::plan(w, &tap_model, &mut g.plan.scratch, true)?,
                None => crate::engine::insight::CoreRead::new(),
            };
            g.plan.taps = lens.keys().cloned().collect();
            Ok((g, lens))
        };
        let (mut built, mut tap_lens) = build_graphs(tap_want.as_ref())?;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let prefill_comparison = if cfg.q4_step_prefill
            || cfg.q4_save_prefill.is_some()
            || cfg.q4_resume_prefill.is_some()
        {
            if !direct::capture::Capture::supported(cfg, &spec, mme_wave, run)
                || cfg.max_ctx != KV_CHUNK
                || spec.fp8_weights
                || !cfg.live_patches.is_empty()
                || direct_capture.is_some()
                || cfg.fp8_calibrate
                || tap_want.is_some()
            {
                return Err("prefill comparisons need one unmodified BF16 Qwen4-35B-A3B Wave MME lane, K=0, context 4096 and no other captures".into());
            }
            Some(direct::prefix::WavePrefill::open(cfg, &built.step_g, &built.plan)
                .map_err(|e| format!("prepare Wave prefill comparison: {e}"))?)
        } else {
            None
        };
        // TODO(rusty-bends-overhaul): prove hybrid-moe-fp8 never compiles or uploads moe_hf8 without L*_h2 / L*_me scales
        if spec.has_fp8_moe()
            && fp8_act_table.is_empty()
            && built.plan.weights.contains_key("L0_EW_int_sa")
        {
            let path = act_path_of(cfg);
            let wave_cap = mme_moe::WAVE_FP8_MAX_T;
            let why = match (mme_wave, prefill_tile > wave_cap) {
                (false, true) => format!(
                    "without Wave MME active (`--mme-firmware` omitted or ineligible) and with prefill tile {prefill_tile} (> Wave MME cap {wave_cap})"
                ),
                (false, false) => {
                    "without Wave MME active (`--mme-firmware` omitted or ineligible)".to_string()
                }
                (true, true) => {
                    format!("with prefill tile {prefill_tile} (> Wave MME cap {wave_cap})")
                }
                (true, false) => "on graphs that lower routed MoE via moe_hf8".to_string(),
            };
            return Err(format!(
                "Qwen4Engine: --precision hybrid-moe-fp8 {why} uses moe_hf8 and needs activation scales (L*_h2, L*_me) at {}. Create the table with `gaudium --fp8-calibrate`, pass `--fp8-act <file>`, or enable FP8 Wave MME with `--mme-firmware` and `--prefill tile={wave_cap}`.",
                path.display()
            ));
        }
        let gather_max = prefill_tile.max(max_decode_t);
        let required_ple = ple.as_ref().map_or(Ok(0), |p| p.minimum_device_bytes(cfg, gather_max))?;
        if let Some(Some(card_bytes)) = launch {
            let Q4LoadGraphs {
                head_g,
                step_g,
                tile_g,
                plan,
                ..
            } = &built;
            let g_qsa_max = (nch > Q4_QSA_CHUNKED_MAX_CHUNKS).then(|| {
                build_q4_prefill_qsa_layer_graph_mode(
                    &spec,
                    prefill_tile,
                    lmax,
                    nch,
                    q4_active_ctx(nch, lmax),
                    keep_cal,
                    mme_wave,
                    &elf_hashes,
                )
            });
            let ws_cached = cached_workspace_bytes(
                cfg,
                [head_g, step_g]
                    .into_iter()
                    .chain(tile_g.graphs())
                    .chain(g_qsa_max.as_ref()),
            );
            return launch_verdict(
                plan,
                vision.as_ref(),
                served_lanes(cfg) as u64,
                max_ctx,
                lmax,
                slack,
                card_bytes,
                ws_cached,
                required_ple,
                cfg.park.map_or(0, |c| c.bytes),
            )
            .map(Q4Done::Launch);
        }

        let api =
            Arc::new(SynapseApi::load_default().map_err(|e| format!("load libSynapse.so: {e}"))?);
        let driver_version = api.driver_version().unwrap_or_else(|_| "unknown".into());
        // declared before every recipe: recipes drop before the session
        let _session = if plan_only {
            Some(
                CompileSession::open(Arc::clone(&api))
                    .map_err(|e| format!("initialize SynapseAI (no device): {e}"))?,
            )
        } else {
            None
        };
        if !plan_only {
            dev_slot = Some(
                HpuDevice::open_gaudi2_with_teardown(Arc::clone(&api), cfg.teardown_err.clone())
                    .map_err(|e| format!("open Gaudi 2 device: {e}"))?,
            );
            if mme_wave {
                let ok = dev_slot
                    .as_ref()
                    .and_then(|d| d.mme_cores())
                    .is_some_and(|m| m.supports_wait_virt_tpc_sob());
                if !ok {
                    return Err(
                        "Qwen4Engine: --mme-firmware image lacks CAP_WAIT_VIRT_TPC_SOB (bit 6) required for Wave MME; update the firmware image or omit --mme-firmware"
                            .into(),
                    );
                }
            }
        }
        let live = LiveReporter::for_device(dev_slot.as_ref(), &cfg.model_dir);
        if let Some(dev) = dev_slot.as_ref() {
            // the cores this device answers with: a feature whose core does not answer is off
            // for this model beside others (or fails the load, `decide_tapped`)
            let real = want_with(crate::engine::insight::Cores::of(dev))?;
            let shape = |w: &Option<crate::engine::insight::Want>| {
                w.as_ref().map(|w| (w.tensors.clone(), w.radar, w.probes.is_some()))
            };
            if shape(&real) != shape(&tap_want) {
                drop(built);
                (built, tap_lens) = build_graphs(real.as_ref())?;
            }
            tap_want = real;
        }
        let Q4LoadGraphs {
            head_g,
            step_g,
            tile_g,
            spec_g,
            mtp_first_g,
            mut bound_head,
            mut plan,
        } = built;
        let prof_obj = match &dev_slot {
            Some(d) if !cfg.step.profile.is_empty() => Some(
                crate::synapse::profiler::Profiler::new(d.device_id(), cfg.step.profile.clone())
                    .map_err(|e| format!("profiler: {e}"))?,
            ),
            _ => None,
        };
        let prof_bytes = match &prof_obj {
            Some(p) => {
                let raw = p
                    .required_bytes()
                    .map_err(|e| format!("profiler memory query: {e}"))?;
                if raw > 0 { planned_bytes(raw)? } else { 0 }
            }
            None => 0,
        };
        let cache = recipe_cache_of(cfg);

        if prof_bytes > 0 {
            grow(&mut plan.scratch, "profiler_trace_buffer", prof_bytes);
        }

        // ---- compile ----
        let t_comp = Instant::now();
        let compile = |gb: &GraphBuilder, what: &str| -> Result<CompiledRecipe, String> {
            let r = gb
                .compile(Arc::clone(&api), &cache, &driver_version)
                .map_err(|e| format!("compile qwen4 {what} recipe: {e}"))?;
            if cfg.verbose || plan_only {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB",
                    r.name,
                    r.from_cache,
                    mib(r.ws_size)
                );
            }
            Ok(r)
        };
        let mut head_t1 = compile(&head_g, "readout")?;
        let mut decode_step = compile(&step_g, "decode step")?;
        drop((head_g, step_g));
        let mut full_tile = tile_g.compile(&api, &cache, &driver_version, cfg.verbose || plan_only)?;
        drop(tile_g);
        if !full_tile.qsa.contains_key(&1) {
            let g_c1 = build_q4_prefill_qsa_layer_graph_mode(
                &spec,
                prefill_tile,
                KV_CHUNK,
                1,
                q4_active_ctx(nch, lmax),
                keep_cal,
                mme_wave,
                &elf_hashes,
            );
            let r_c1 = compile(&g_c1, "full-attention layer C1")?;
            full_tile.qsa.insert(1, r_c1);
        }
        if !full_tile.qsa.contains_key(&nch) {
            // Compile the widest gathered-QSA bucket eagerly so `max_ws` sizes the sealed shared
            // workspace for long prompts (> Q4_QSA_CHUNKED_MAX_CHUNKS * KV_CHUNK) up front.
            let g_cmax = build_q4_prefill_qsa_layer_graph_mode(
                &spec,
                prefill_tile,
                lmax,
                nch,
                q4_active_ctx(nch, lmax),
                keep_cal,
                mme_wave,
                &elf_hashes,
            );
            let r_cmax = compile(&g_cmax, &format!("full-attention layer C{nch}"))?;
            full_tile.qsa.insert(nch, r_cmax);
        }
        let mut max_ws = head_t1
            .ws_size
            .max(decode_step.ws_size)
            .max(full_tile.max_ws());
        // (each graph is dropped as soon as its recipe is compiled)
        let mut spec_steps: Vec<(u64, CompiledRecipe)> = Vec::with_capacity(spec_g.len());
        for (k, g) in spec_g {
            let r = compile(&g, "speculative step")?;
            drop(g);
            max_ws = max_ws.max(r.ws_size);
            spec_steps.push((k, r));
        }
        let mut mtp_first = match mtp_first_g {
            Some(fg) => {
                let r = compile(&fg, "MTP first block")?;
                drop(fg);
                max_ws = max_ws.max(r.ws_size);
                Some(r)
            }
            None => None,
        };
        if let Some(d) = df2.as_mut() {
            let ws = d.compile_eager(
                &spec,
                lmax,
                prefill_tile,
                &elf_hashes,
                &api,
                &cache,
                &driver_version,
                cfg.verbose || plan_only,
            )?;
            max_ws = max_ws.max(ws);
        }
        if let Some(v) = vision.as_mut() {
            max_ws =
                max_ws.max(v.precompile(&api, &cache, &driver_version, cfg.verbose || plan_only)?);
            if plan_only && !cfg.vision_cache_sizes.is_empty() {
                let t0 = Instant::now();
                let (hit, compiled, ws) =
                    v.compile_into_cache(&api, &cache, &driver_version, &cfg.vision_cache_sizes)?;
                eprintln!(
                    "[gaudium] vision tower recipes of {} further image sizes: {hit} from the cache, {compiled} compiled ({:.2}s); largest workspace {:.2} MiB",
                    cfg.vision_cache_sizes.len(),
                    t0.elapsed().as_secs_f64(),
                    mib(ws)
                );
                if ws > max_ws {
                    return Err(format!(
                        "a vision tower recipe of a smaller image needs a workspace of {ws} bytes, more than the {max_ws} bytes planned from the largest image"
                    ));
                }
            }
        }
        if plan_only {
            let compile_qsa = |t, bkt| {
                // Size sub-tiles from the planned C = nch graph, as in `ensure_qsa_bucket`.
                let gb = build_q4_prefill_qsa_layer_graph_mode(
                    &spec,
                    t,
                    bkt * KV_CHUNK,
                    bkt,
                    q4_active_ctx(nch, lmax),
                    keep_cal,
                    mme_wave,
                    &elf_hashes,
                );
                compile(&gb, &format!("full-attention layer T={t} C{bkt}"))
            };
            // Every (tile width, active-chunk bucket) a prompt of up to `max_ctx` rows asks for,
            // walked with the prefill's own tile picker (`q4_tile_at`, `q4_tile_key`).
            let keys = q4_prefill_keys(max_ctx, prefill_tile, nch);
            let mut widths: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
            for &(t, bkt) in &keys {
                widths.entry(t).or_default().push(bkt);
            }
            for (&t, buckets) in &widths {
                let mut have: BTreeSet<u64> = BTreeSet::new();
                if t == prefill_tile {
                    have.extend(full_tile.qsa.keys().copied());
                } else {
                    // `ensure_tile` builds a width's graphs with the bucket of its first launch;
                    // only the full-attention layer depends on it, and every bucket is compiled.
                    let r = TileGraphs::build_mode(
                        &spec,
                        t,
                        lmax,
                        nch,
                        buckets[0],
                        !ple_layers.is_empty(),
                        df2.is_some(),
                        mtp_cfg.is_some() || mtp_gate,
                        vision.is_some(),
                        keep_cal,
                        mme_wave,
                        &elf_hashes,
                    )
                    .compile(&api, &cache, &driver_version, cfg.verbose || plan_only)?;
                    max_ws = max_ws.max(r.max_ws());
                    have.extend(r.qsa.keys().copied());
                    if let Some(d) = df2.as_ref() {
                        let ctx = dflash2::build_ctx_graph(&spec, &d.cfg, t, lmax, &elf_hashes)
                            .compile(Arc::clone(&api), &cache, &driver_version)
                            .map_err(|e| format!("compile dflash2 ctx T={t}: {e}"))?;
                        max_ws = max_ws.max(ctx.ws_size);
                    }
                }
                for &bkt in buckets.iter().filter(|b| !have.contains(b)) {
                    max_ws = max_ws.max(compile_qsa(t, bkt)?.ws_size);
                }
            }
            crate::engine::prefill_shapes::report("qwen4", max_ctx, keys.len(), &[]);
        }
        let lane_head = std::cell::Cell::new(crate::engine::lm_head::BoundHead::default());
        let lane_plan = if n_lanes > 1 {
            let lane_draft = if let Some(d) = df2.as_ref() {
                Some(lanes::Q4LaneDraftCfg::DFlash2 {
                    cfg: d.cfg.clone(),
                    mtp_gate,
                })
            } else {
                mtp_cfg
                    .as_ref()
                    .map(|m| lanes::Q4LaneDraftCfg::Mtp { cfg: m.clone() })
            };
            let family = lanes::Q4LaneFamily {
                fp8: spec.fp8_weights,
                fp8_moe: spec.fp8_moe_experts,
                lm_head: spec.lm_head,
                gdn_fast,
                replay,
                mme_wave,
                ks: ks.clone(),
                draft: lane_draft,
                tapped: insight::exposed(tap_want.as_ref(), &lanes::tap_prefixes(n_lanes)),
            };
            let lp = lanes::Q4LanePlan::prepare(
                n_lanes,
                &spec,
                lmax,
                nch,
                family,
                batched_sampled,
                &|name| {
                    let mut b = lane_head.get();
                    b.note(name);
                    lane_head.set(b);
                    matches!(classify(name), BufKind::Weight)
                },
                &elf_hashes,
                &api,
                &cache,
                &driver_version,
                cfg.verbose,
                plan_only,
                !cfg.step.profile.is_empty(),
                tap_want.as_ref().map_or(&[][..], |w| &w.tensors[..]),
            )?;
            max_ws = max_ws.max(lp.max_ws);
            Some(lp)
        } else {
            None
        };
        bound_head.merge(lane_head.get());
        bound_head.check(&spec)?;
        let ws_bytes = planned_bytes(max_ws.max(MIN_SHARED_WORKSPACE_BYTES))?;
        if cfg.verbose || plan_only {
            eprintln!(
                "[gaudium] qwen4 recipes ready in {:.2}s (max ws {:.2} MiB)",
                t_comp.elapsed().as_secs_f64(),
                mib(max_ws)
            );
        }

        // ---- the ledger and the fit check ----
        let (vis_weights_bytes, vis_act_bytes) = vision.as_ref().map_or((0, 0), |v| {
            (v.hbm_weights_bytes(), v.hbm_act_bytes())
        });
        let weights_bytes =
            crate::verified::ikh_bytes_add(plan.weights_bytes()?, vis_weights_bytes)
                .ok_or_else(|| "weights plan overflows u64".to_owned())?;
        let (per_lane_target_kv, per_lane_drafter_kv) = plan.kv_split_bytes()?;
        let per_lane_state = plan.state_bytes()?;
        let df_nofix_extra = lane_plan.as_ref().map_or(0, |lp| lp.df_nofix_extra_bytes);
        let n_lanes_u64 = n_lanes as u64;
        let kv_bytes = crate::core::qwen4::lane_kv_arena(
            n_lanes_u64,
            per_lane_target_kv,
            per_lane_drafter_kv,
            df_nofix_extra,
        )
        .ok_or_else(|| "KV cache plan overflows u64".to_owned())?;
        let state_bytes = crate::core::qwen4::lane_state_arena(n_lanes_u64, per_lane_state)
            .ok_or_else(|| "state plan overflows u64".to_owned())?;
        let scratch_bytes = crate::verified::ikh_bytes_add(plan.scratch_bytes()?, vis_act_bytes)
            .ok_or_else(|| "activation plan overflows u64".to_owned())?;
        let lane_other_bytes = lane_plan
            .as_ref()
            .map_or(Ok(0), lanes::Q4LanePlan::other_bytes)?;
        let other_bytes = crate::verified::ikh_bytes_add(lane_other_bytes, ws_bytes)
            .ok_or_else(|| "other/workspace plan overflows u64".to_owned())?;
        let mut ledger = HbmLedgerGuard::new();
        ledger.record(HbmCat::CatWeights, weights_bytes);
        ledger.record(HbmCat::CatKv, kv_bytes);
        ledger.record(HbmCat::CatCheckpoints, state_bytes);
        ledger.record(HbmCat::CatScratch, scratch_bytes);
        ledger.record(HbmCat::CatOther, other_bytes);
        let per_lane = crate::core::qwen4::lane_per_lane_bytes(
            per_lane_target_kv,
            per_lane_state,
            per_lane_drafter_kv,
        )
        .ok_or_else(|| "per-lane HBM bytes overflow u64".to_owned())?;
        let shared_total = crate::core::qwen4::lane_shared_bytes(
            weights_bytes,
            scratch_bytes,
            df_nofix_extra,
            other_bytes,
        )
        .ok_or_else(|| "shared HBM bytes overflow u64".to_owned())?;
        let total = crate::core::qwen4::lane_plan_total(n_lanes_u64, per_lane, shared_total)
            .ok_or_else(|| "multi-lane HBM plan overflows u64".to_owned())?;
        let ledger_total = ledger.total_bytes();
        if ledger_total != total {
            return Err(format!(
                "qwen4 internal: verified per-lane HBM plan ({total}) disagrees with ledger ({ledger_total})"
            ));
        }
        let vis_note = match vision.as_ref() {
            Some(v) if v.is_host() => format!(
                "host <= {}p/{}t (0.00 GiB HBM)",
                v.max_patches(),
                v.max_tokens(),
            ),
            Some(v) => format!(
                "{}p/{}t (w {:.2} + act {:.2})",
                v.max_patches(),
                v.max_tokens(),
                gib(vis_weights_bytes),
                gib(vis_act_bytes),
            ),
            None => "none".to_string(),
        };
        let model_name = cfg
            .model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("gaudium-model");
        let mtp_label = if let Some(m) = mtp_cfg.as_ref() {
            Some(if m.nvd > 0 {
                format!("native MTP head (K={}, draft vocab {})", m.kd, m.nvd)
            } else {
                format!("native MTP head (K={})", m.kd)
            })
        } else if mtp_gate {
            Some("DFlash2 MTP gate (1-row catch-up, shares DFlash2 draft vocab)".to_string())
        } else {
            None
        };
        let mut mem_report = plan.mem_report_with_lanes(
            ws_bytes,
            df2.is_some() || mtp_cfg.is_some(),
            model_name,
            &spec,
            max_ctx,
            prefill_tile,
            df2.as_ref().map(|_| "dflash2 drafter"),
            mtp_label.as_deref(),
            vision.as_ref(),
            n_lanes,
            lane_plan.as_ref(),
            replay,
        )?;
        let mem_report_ok = mem_report.matches_plan(total);
        let plan_line = format!(
            "qwen4 HBM plan (lanes={n_lanes}, max_ctx={max_ctx}, positions={lmax}, tile={prefill_tile}, moe={}, drafter={}{}, vision={vis_note}): {:.2} GiB = weights {:.2} + kv {:.2} + state {:.2} + activations {:.2} + lanes {:.2} + workspace {:.2}",
            if spec.moe_routed { "routed" } else { "dense" },
            if df2.is_some() {
                if mtp_gate { "dflash2+mtpgate" } else { "dflash2" }
            } else if mtp_cfg.is_some() {
                "mtp"
            } else {
                "none"
            },
            if has_drafter && spec.n_linear_layers() > 0 {
                if replay { "+replay" } else { "+ckpt" }
            } else {
                ""
            },
            gib(total),
            gib(weights_bytes),
            gib(kv_bytes),
            gib(state_bytes),
            gib(scratch_bytes),
            gib(lane_other_bytes),
            gib(ws_bytes),
        );
        let Some(dev_ref) = dev_slot.as_ref() else {
            eprintln!("[gaudium] {plan_line}");
            if ple.is_some() {
                eprintln!("[gaudium] PLE requires at least {:.3} GiB HBM; placement resolves against free HBM and host memory at load", gib(required_ple));
                if required_ple > 0 {
                    mem_report.add(HbmCat::CatOther, "PLE", "required table and gather inputs", required_ple);
                }
            }
            if mem_report_ok {
                mem_report.log_plan();
            }
            eprintln!(
                "[gaudium] qwen4 recipe cache built in {:.2}s",
                t_start.elapsed().as_secs_f64()
            );
            return Ok(Q4Done::Planned);
        };
        let (free_hbm, _) = dev_ref
            .memory_info()
            .map_err(|e| format!("query HBM info: {e}"))?;
        let usable_hbm = free_hbm.saturating_sub(HBM_HEADROOM_BYTES);
        if !crate::core::qwen4::lane_plan_fits(n_lanes_u64, per_lane, shared_total, usable_hbm) {
            let shortfall = crate::core::qwen4::lane_plan_shortfall(
                n_lanes_u64,
                per_lane,
                shared_total,
                usable_hbm,
            )
            .unwrap_or(u64::MAX);
            // (the message only) the checkpoint form keeps one state checkpoint per verify row
            let replay_hint = if has_drafter && have_replay && !replay {
                " (the verify rows keep one state checkpoint each: --gdn-verify replay, or GAUDIUM_GDN_VERIFY=replay, needs less device memory)"
            } else {
                ""
            };
            return Err(format!(
                "{plan_line} does not fit in {:.2} GiB usable HBM ({:.2} GiB free - {:.2} GiB headroom): short by {:.2} GiB ({shortfall} bytes){replay_hint}",
                gib(usable_hbm),
                gib(free_hbm),
                gib(HBM_HEADROOM_BYTES),
                gib(shortfall),
            ));
        }
        let park = cfg.park.map_or(0, |c| c.bytes);
        let spare = free_hbm
            .saturating_sub(total)
            .saturating_sub(HBM_HEADROOM_BYTES)
            .saturating_sub(park);
        let ple_device_bytes = match ple.as_mut() {
            Some(p) => p.resolve_tiers(cfg, spare, gather_max)?,
            None => 0,
        };
        // ---- allocate, seal ----
        let dev = dev_slot.as_mut().expect("device opened");
        let mut arenas = vec![
            dev.alloc_arena(weights_bytes.max(256), HbmCat::CatWeights, "q4_weights")
                .map_err(|e| format!("alloc weights arena: {e}"))?,
            dev.alloc_arena(kv_bytes.max(256), HbmCat::CatKv, "q4_kv")
                .map_err(|e| format!("alloc KV arena: {e}"))?,
            dev.alloc_arena(state_bytes.max(256), HbmCat::CatCheckpoints, "q4_state")
                .map_err(|e| format!("alloc state arena: {e}"))?,
            dev.alloc_arena(scratch_bytes.max(256), HbmCat::CatScratch, "q4_scratch")
                .map_err(|e| format!("alloc activation arena: {e}"))?,
        ];
        if lane_other_bytes > 0 {
            arenas.push(
                dev.alloc_arena(lane_other_bytes.max(256), HbmCat::CatOther, "q4_lanes")
                    .map_err(|e| format!("alloc batched lanes arena: {e}"))?,
            );
        }
        let zero_arena_end = arenas.len();
        if let Some(p) = ple.as_mut() {
            if ple_device_bytes > 0 {
                let mut arena = dev
                    .alloc_arena(ple_device_bytes, HbmCat::CatOther, "q4_ple")
                    .map_err(|e| format!("allocate PLE table and gather inputs: {e}"))?;
                let mut widths: BTreeSet<_> = Q4_TILE_LADDER
                    .iter()
                    .copied()
                    .filter(|&t| t <= prefill_tile)
                    .collect();
                widths.extend(1..=max_decode_t);
                p.bind_tiers(
                    suballoc(&mut arena, ple_device_bytes)?,
                    &widths,
                    &kenv,
                    &compile,
                )?;
                mem_report.add(
                    HbmCat::CatOther,
                    "PLE",
                    "row table and gather inputs",
                    ple_device_bytes,
                );
                ledger.record(HbmCat::CatOther, ple_device_bytes);
                arenas.push(arena);
            }
        }
        if cfg.verbose {
            eprintln!("[gaudium] {plan_line}; PLE table and gather inputs {:.3} GiB; total {:.3} GiB ({:.2} GiB free)",
                gib(ple_device_bytes), gib(total + ple_device_bytes), gib(free_hbm));
            if mem_report_ok {
                mem_report.log_plan();
            }
        }
        let mut addrs =
            Addrs::assign(&plan, &mut |arena, bytes| suballoc(&mut arenas[arena], bytes))?;
        // the step taps' buffers, each where one address window of the NIC cores holds it
        crate::engine::insight::place(&tap_lens, &mut addrs.scratch)?;
        let tap_names: Vec<String> =
            tap_want.as_ref().map_or_else(Vec::new, |w| w.tensors.clone());
        // (a copy, so the Wave MME runtime can still record its addresses in `addrs` below)
        let tap_scratch: BTreeMap<String, u64> =
            if tap_names.is_empty() { BTreeMap::new() } else { addrs.scratch.clone() };
        // a launch of state parity `parity` writes buffer `nc_tap_slot` of each tapped tensor
        let tap_bound = |mut m: BTreeMap<String, u64>, parity: bool| {
            crate::engine::insight::rebind(
                &mut m,
                &tap_names,
                &tap_scratch,
                crate::verified::nc_tap_slot(parity, false),
            );
            m
        };
        if let Some(p) = &prof_obj {
            if prof_bytes > 0 {
                let paddr = addrs.scratch("profiler_trace_buffer")?;
                p.set_user_buffer(paddr)
                    .map_err(|e| format!("profiler set buffer: {e}"))?;
            }
        }
        if let Some(v) = vision.as_mut() {
            let (w_slice, rest) = arenas.split_at_mut(1);
            v.allocate(&mut w_slice[0], &mut rest[2])?;
        }
        dev.seal_with_shared_workspace(ws_bytes)
            .map_err(|e| format!("seal HBM allocations: {e}"))?;
        if mem_report_ok {
            mem_report.publish_live(&live);
        } else {
            let (w, kv, ck, sc, o) = ledger.breakdown();
            live.set_hbm_bytes(w, kv, ck, sc, o);
        }
        live.set_phase("loading", "uploading weights to HBM");
        head_t1
            .bind_shared_workspace(dev)
            .map_err(|e| format!("bind workspace of {}: {e}", head_t1.name))?;
        decode_step
            .bind_shared_workspace(dev)
            .map_err(|e| format!("bind workspace of {}: {e}", decode_step.name))?;
        full_tile.bind_ws(dev)?;
        for (_, r) in spec_steps.iter_mut() {
            r.bind_shared_workspace(dev)
                .map_err(|e| format!("bind workspace of {}: {e}", r.name))?;
        }
        if let Some(r) = mtp_first.as_mut() {
            r.bind_shared_workspace(dev)
                .map_err(|e| format!("bind workspace of {}: {e}", r.name))?;
        }

        // ---- upload the weights and tables ----
        let t_up = Instant::now();
        let mut lane_plan = lane_plan;
        let mut stage: Option<PinnedBuf> = None;
        let mut spec_rt: Option<Q4Spec> = None;
        let mut lanes: Option<lanes::Q4LaneRt> = None;
        let mut mme_wave_rt: Option<mme_moe::MmeWaveRuntime> = None;
        let init_res: Result<([PreparedLaunch; 2], PinnedBuf), String> = (|| {
            stage = Some(
                dev.alloc_pinned(STAGE_BUF_BYTES)
                    .map_err(|e| format!("alloc pinned staging buffer: {e}"))?,
            );
            let ext = ExtPacker::new(&store, &spec, fp8_act_table, cache_dir_of(cfg));
            let mut base = WeightPacker::new(&store, &spec);
            base.ext = Some(&ext);
            let q4p = Qwen4Packer::with_base(base, &spec);
            let mtp_packer = if let Some(m) = mtp_cfg.as_ref() {
                Some(mtp::Q4MtpPacker::new(&store, &spec, m.nvd))
            } else if mtp_gate {
                Some(mtp::Q4MtpPacker::new(&store, &spec, 0))
            } else {
                None
            };
            let (rope_c, rope_s) = q4p.build_rope_tables(lmax as usize);
            let mut uploaded = 0u64;
            for (name, &want) in &plan.weights {
                let addr = addrs.weights[name];
                let data: std::borrow::Cow<'_, [u8]> = match name.as_str() {
                    "rope_c" => std::borrow::Cow::Borrowed(&rope_c[..]),
                    "rope_s" => std::borrow::Cow::Borrowed(&rope_s[..]),
                    n if is_chain_table(n) => std::borrow::Cow::Owned(chain_table(n, want)),
                    // the DFlash2 drafter uploads its own (`DFlash2::finish`, after the zero fill)
                    n if is_drafter_table(n) => continue,
                    n if mtp::is_q4_mtp_weight(n) => mtp_packer
                        .as_ref()
                        .ok_or_else(|| format!("MTP weight '{n}' planned without MTP config"))?
                        .pack_weight(n, &q4p)?,
                    _ => q4p.pack_weight(name)?,
                };
                if data.len() as u64 != want {
                    return Err(format!(
                        "weight '{name}': packed {} bytes, the recipe tensor holds {want}",
                        data.len()
                    ));
                }
                dev.upload_h2d_chunked(&data, addr, stage.as_mut().expect("staging buffer"))
                    .map_err(|e| format!("upload weight '{name}': {e}"))?;
                uploaded += want;
            }
            if let Some(d) = df2.as_ref().filter(|d| d.cfg.nvd > 0) {
                let lm_name = if spec.tie_word_embeddings {
                    "embed_table"
                } else {
                    "W_lm"
                };
                let full_lm = q4p.pack_weight(lm_name)?;
                d.upload_draft_vocab_from(
                    dev,
                    &spec,
                    &full_lm,
                    stage.as_mut().expect("staging buffer"),
                    &addrs.weights,
                )?;
                uploaded += plan.weights.get(dflash2::DV_HEAD).copied().unwrap_or(0)
                    + plan.weights.get(dflash2::DV_IDS).copied().unwrap_or(0);
            }
            ext.log_summary(cfg.verbose);
            drop(mtp_packer);
            drop(q4p);
            drop(ext);
            if let Some(v) = vision.as_mut() {
                v.finish_load(dev)?;
                uploaded +=
                    v.upload_weights(dev, &store, stage.as_mut().expect("staging buffer"))?;
            }
            // caches, state and activations start as zeros (no stale NaN is ever read)
            // Every valid PLE slot and gather input is initialized before its first read.
            for arena in &arenas[1..zero_arena_end] {
                dev.zero_hbm_compute(arena.base(), arena.used() & !3)
                    .map_err(|e| format!("zero HBM arena: {e}"))?;
            }
            // SAFETY: the compute stream belongs to `dev`.
            unsafe { dev.sync_stream(dev.compute_stream()) }
                .map_err(|e| format!("sync after zero fill: {e}"))?;
            if mme_wave {
                let raw_ctrl = addrs.scratch(mme_moe::MME_WAVE_CTRL_BUF)?;
                let mut ew12 = Vec::with_capacity(spec.n_layers as usize);
                let mut ew3 = Vec::with_capacity(spec.n_layers as usize);
                for l in 0..spec.n_layers as usize {
                    let bank = |suffix: &str, k, n| -> Result<u64, String> {
                        let name = format!("L{l}_{suffix}");
                        let base = *addrs.weights.get(&name)
                            .ok_or_else(|| format!("Wave MME: missing weight {name}"))?;
                        let bytes = plan.weights.get(&name).copied().unwrap_or(0);
                        mme_moe::expert_bank(base, bytes, k, n, spec.n_experts, spec.has_fp8_moe())
                            .map_err(|e| format!("Wave MME {name}: {e}"))
                    };
                    ew12.push(bank("EW12", spec.hidden, 2 * spec.moe_intermediate)?);
                    ew3.push(bank("EW3", spec.moe_intermediate, spec.hidden)?);
                }
                let wave_kernels = if spec.has_fp8_moe() {
                    crate::mme::recipe_map::WaveKernelDigests {
                        layout: crate::mme::recipe_map::WaveTpcLayout::Fp8,
                        plan: kenv.elf_text_hash("GAUDIUM_MWPLAN8_ELF")?,
                        gather: kenv.elf_text_hash("GAUDIUM_MWGATHER8_ELF")?,
                        swiglu: kenv.elf_text_hash("GAUDIUM_MWSWIGLU8_ELF")?,
                        comb: kenv.elf_text_hash("GAUDIUM_MWCOMB8_ELF")?,
                    }
                } else {
                    crate::mme::recipe_map::WaveKernelDigests {
                        layout: crate::mme::recipe_map::WaveTpcLayout::Bf16,
                        plan: kenv.elf_text_hash("GAUDIUM_MWPLAN_ELF")?,
                        gather: kenv.elf_text_hash("GAUDIUM_MGATHER_ELF")?,
                        swiglu: kenv.elf_text_hash("GAUDIUM_MWSWIGLU_ELF")?,
                        comb: kenv.elf_text_hash("GAUDIUM_MCOMB_ELF")?,
                    }
                };
                let rt = mme_moe::MmeWaveRuntime::init(
                    dev,
                    raw_ctrl,
                    &spec,
                    &ew12,
                    &ew3,
                    wave_kernels,
                )?;
                addrs.mme_wave_rtr = Some(rt.rtr_addr);
                addrs.mme_wave_meta = Some(rt.meta_addr);
                mme_wave_rt = Some(rt);
            }
            let prepare_step_launches = |steps: &[(u64, CompiledRecipe)],
                                         mut mme_rt: Option<&mut mme_moe::MmeWaveRuntime>|
             -> Result<Vec<[PreparedLaunch; 2]>, String> {
                let mut all = Vec::with_capacity(steps.len());
                for (k, step) in steps {
                    let meta_base = match mme_rt.as_deref_mut() {
                        Some(rt) => {
                            Some(rt.register_monolithic(dev, step, *k + 1, spec.experts_per_tok)?)
                        }
                        None => None,
                    };
                    let prepare = |parity: bool| -> Result<PreparedLaunch, String> {
                        let mut bindings = tap_bound(
                            addrs.step_bindings_with_meta(step, parity, meta_base)?,
                            parity,
                        );
                        if let Some(rt) = mme_rt.as_deref() {
                            rt.bind_wave_router(&step.fingerprint, &mut bindings)?;
                        }
                        step.prepare_launch(&bindings)
                        .map_err(|e| {
                            format!(
                                "prepare speculative step K={k} (parity {}): {e}",
                                u8::from(parity)
                            )
                        })
                    };
                    all.push([prepare(false)?, prepare(true)?]);
                }
                Ok(all)
            };
            if let Some(d) = df2.as_mut() {
                let pool = addrs.pool();
                d.finish(
                    dev,
                    &spec,
                    stage.as_mut().expect("staging buffer"),
                    &plan.weights,
                    &pool,
                    &pool,
                    lmax,
                    cfg.verbose,
                )?;
            }
            spec_rt = match (df2.is_some(), mtp_cfg, mtp_first.is_some()) {
                (true, _, _) => {
                    let launches = prepare_step_launches(&spec_steps, mme_wave_rt.as_mut())?;
                    let d = df2.take().expect("dflash2 initialized");
                    let gate_first = mtp_first.take();
                    let widths = spec_steps
                        .drain(..)
                        .zip(launches)
                        .map(|((k, step), launches)| Q4Width { k, launches, step })
                        .collect();
                    Some(Q4Spec {
                        widths,
                        drafter: Q4Drafter::DFlash2 {
                            dflash2: d,
                            mtp_gate: gate_first,
                        },
                        block,
                        cost: TreeCost::default(),
                        on: true,
                        replay,
                    })
                }
                (false, Some(m), true) => {
                    let launches = prepare_step_launches(&spec_steps, mme_wave_rt.as_mut())?;
                    let first = mtp_first.take().expect("mtp_first initialized");
                    let widths = spec_steps
                        .drain(..)
                        .zip(launches)
                        .map(|((k, step), launches)| Q4Width { k, launches, step })
                        .collect();
                    Some(Q4Spec {
                        widths,
                        drafter: Q4Drafter::Mtp { cfg: m, first },
                        block,
                        cost: TreeCost::default(),
                        on: true,
                        replay,
                    })
                }
                _ => None,
            };
            if let Some(lp) = lane_plan.take() {
                let df2_ref = spec_rt.as_ref().and_then(|s| match &s.drafter {
                    Q4Drafter::DFlash2 { dflash2, .. } => Some(dflash2),
                    Q4Drafter::Mtp { .. } => None,
                });
                let (a_head, a_other) = arenas.split_at_mut(4);
                let (a_kv_slice, a_state_slice) = a_head[1..3].split_at_mut(1);
                let (kv_arena, state_arena, other_arena) =
                    (&mut a_kv_slice[0], &mut a_state_slice[0], &mut a_other[0]);
                lanes = Some(lanes::allocate_and_init(
                    dev,
                    stage.as_mut().expect("staging buffer"),
                    lp,
                    &addrs,
                    &plan,
                    df2_ref,
                    kv_arena,
                    state_arena,
                    other_arena,
                )?);
            }
            drop(stage.take());
            crate::hostmem::trim_allocator_heap();
            if cfg.verbose {
                eprintln!(
                    "[gaudium] qwen4 weights uploaded: {:.2} GiB in {:.1}s",
                    gib(uploaded),
                    t_up.elapsed().as_secs_f64()
                );
            }

            let decode_meta_base = match mme_wave_rt.as_mut() {
                Some(rt) => {
                    Some(rt.register_monolithic(dev, &decode_step, 1, spec.experts_per_tok)?)
                }
                None => None,
            };
            let decode_launches = [
                decode_step
                    .prepare_launch(&tap_bound(
                        addrs.model_bindings_with_meta(&decode_step, false, decode_meta_base)?,
                        false,
                    ))
                    .map_err(|e| format!("prepare decode step (parity 0): {e}"))?,
                decode_step
                    .prepare_launch(&tap_bound(
                        addrs.model_bindings_with_meta(&decode_step, true, decode_meta_base)?,
                        true,
                    ))
                    .map_err(|e| format!("prepare decode step (parity 1): {e}"))?,
            ];
            let max_ple_slots = (n_lanes as u64)
                .checked_mul(block.max(1))
                .ok_or_else(|| "qwen4 lanes: max PLE slot count overflow".to_string())?;
            // Every step's inputs fit: the widest ladder tile, every PLE layer, one alignment a
            // piece, AND batched multi-lane PLE step uploads.
            let prefill_stage_io = crate::verified::q4_stage_io_bytes(
                Q4_LADDER_MAX,
                ple.as_ref().map_or(0, |p| p.tables.len() as u64),
                ple.as_ref().map_or(0, |p| p.dim as u64 * 2),
                STAGE_IO_SMALL_PIECES,
                IO_ALIGN as u64,
                STAGE_IO_FLOOR_BYTES,
            );
            let stage_bytes = lanes::min_stage_io_bytes(
                &spec,
                ple_layers.len(),
                max_ple_slots,
                prefill_stage_io,
            )?;
            let extra = if ple_device_bytes == 0 {
                0
            } else {
                ple.as_ref().map_or(0, |p| {
                    p.tables.len()
                        * (gather_max as usize * p.cfg.ngram_heads() as usize * 4 + IO_ALIGN)
                })
            };
            let stage_io = dev
                .alloc_pinned(
                    stage_bytes
                        .checked_add(extra)
                        .ok_or("PLE staging size overflow")?,
                )
                .map_err(|e| format!("alloc pinned IO buffer: {e}"))?;
            Ok((decode_launches, stage_io))
        })();
        let (decode_launches, mut stage_io) = match init_res {
            Ok(v) => v,
            Err(e) => {
                if dev.is_undrained() || dev.sync_all().is_err() {
                    dev.mark_undrained();
                    if let Some(st) = stage.as_mut() {
                        st.leak_for_device_teardown();
                    }
                    if let Some(d) = df2.as_mut() {
                        d.leak_recipes_for_device_teardown();
                    }
                    if let Some(r) = mtp_first.as_mut() {
                        r.leak_for_device_teardown();
                    }
                    if let Some(lp) = lane_plan.as_mut() {
                        lp.preserve_for_teardown();
                    }
                    if let Some(sr) = spec_rt.as_mut() {
                        sr.leak_recipes_for_device_teardown();
                    }
                    if let Some(rt) = lanes.as_mut() {
                        rt.preserve_for_teardown();
                    }
                    if let Some(v) = vision.as_mut() {
                        v.preserve_for_teardown();
                    }
                    for r in full_tile.all_mut() {
                        r.leak_for_device_teardown();
                    }
                    for (_, r) in spec_steps.iter_mut() {
                        r.leak_for_device_teardown();
                    }
                    head_t1.leak_for_device_teardown();
                    decode_step.leak_for_device_teardown();
                }
                return Err(e);
            }
        };

        drop(store);
        if let Some(p) = ple.as_mut() {
            live.set_phase("loading", "loading PLE storage");
            p.start_tiers(cfg, dev, &mut stage_io)?;
        }
        full_tile.ensure_prepared_for(
            0,
            nch.min(Q4_QSA_CHUNKED_MAX_CHUNKS),
            &spec,
            &ple_layers,
            &addrs,
        )?;
        let mut tiles = HashMap::new();
        tiles.insert(prefill_tile, full_tile);
        let hbm_bytes = mem_report.totals();
        // the dashboard's byte models of every decode launch and prefill tile, built now rather
        // than inside the first request's timed launches, where they would also inflate the
        // first timings of each verify width (nothing when the live record is off)
        let t_models = Instant::now();
        live.prime_launch(readout::step_key(1, false), || readout::step(&spec, lmax, nch));
        if let Some(sr) = &spec_rt {
            for w in &sr.widths {
                let rows = w.k + 1;
                live.prime_launch(readout::step_key(rows, true), || match &sr.drafter {
                    Q4Drafter::DFlash2 { dflash2: d, .. } => {
                        readout::spec_step(&spec, &d.cfg, rows, lmax, nch)
                    }
                    Q4Drafter::Mtp { cfg, .. } => {
                        readout::spec_mtp_step(&spec, rows, cfg.kd, cfg.nvd, lmax, nch)
                    }
                });
            }
        }
        for &t in Q4_TILE_LADDER.iter().filter(|&&t| t <= prefill_tile) {
            for drafter in [false, true] {
                let Some((dc, is_mtp)) = (match (&spec_rt, drafter) {
                    (_, false) => Some((None, false)),
                    (Some(sr), true) => match &sr.drafter {
                        Q4Drafter::DFlash2 { dflash2: d, mtp_gate } => {
                            Some((Some(&d.cfg), mtp_gate.is_some()))
                        }
                        Q4Drafter::Mtp { .. } => Some((None, true)),
                    },
                    (None, true) => None,
                }) else {
                    continue;
                };
                // a prompt's first tile of `t` rows reads the chunks it fills
                let (_, nch_first) = q4_tile_key(0, t, nch);
                live.prime_prefill_tile(readout::tile_key(t, nch_first, drafter), || {
                    readout::prefill_tile(&spec, &ple_layers, t, lmax, nch_first, dc, is_mtp)
                });
            }
        }
        if cfg.verbose && live.is_enabled() {
            eprintln!(
                "[gaudium] qwen4 dashboard byte models built in {:.2}s",
                t_models.elapsed().as_secs_f64()
            );
        }
        // the step taps: the features' threads, the capture file, the paths' buffers
        let tap_kv_bytes: BTreeMap<String, u64> = plan
            .kv
            .iter()
            .filter(|(n, _)| n.ends_with("_kcache"))
            .map(|(n, &b)| (n.clone(), b))
            .collect();
        let insight_rt = match &tap_want {
            Some(w) => {
                // the radar reads each lane's key cache of its layer: lane 0's are the engine's
                // own (the active lane at load), the others' are the lane buffers'
                let kcaches = match w.radar {
                    Some(r) => {
                        let name = (tap_model.kcache_name)(r.unit);
                        let bytes = *tap_kv_bytes
                            .get(&name)
                            .ok_or_else(|| format!("the radar's key cache {name} is not planned"))?;
                        (0..r.lanes as usize)
                            .map(|lane| {
                                let kv = match (lane, lanes.as_ref()) {
                                    (0, _) | (_, None) => Some(&addrs.kv),
                                    (l, Some(rt)) => rt.lane_kv(l),
                                };
                                kv.and_then(|kv| kv.get(&name))
                                    .map(|&a| (a, bytes))
                                    .ok_or_else(|| format!("no key cache {name} of lane {lane}"))
                            })
                            .collect::<Result<Vec<_>, String>>()?
                    }
                    None => Vec::new(),
                };
                let dev = dev_slot.as_ref().expect("device opened");
                let mut t = crate::engine::insight::Taps::build(
                    w,
                    &tap_model,
                    &addrs.scratch,
                    kcaches,
                    dev,
                    cfg.verbose,
                )?;
                if spec_rt.is_some() {
                    // the verify steps write the same buffers as the K=0 step (one at a time)
                    t.add_path(crate::engine::insight::Path::Verify, &addrs.scratch, &[String::new()]);
                }
                if let Some(rt) = lanes.as_ref() {
                    t.add_path(crate::engine::insight::Path::Batched, rt.act_addr(), &rt.tap_prefixes());
                }
                Some(t)
            }
            None => None,
        };
        let vocab = spec.vocab;
        let rope = crate::engine::rope::RopeTables::new(
            dev_slot.as_ref().expect("device opened"),
            crate::engine::rope::RopePlan::plain(spec.rope_theta, spec.rotary_dim as usize),
            lmax,
            vision.is_some(),
        )?;
        let mut engine = Box::new(Self {
            insight: insight_rt,
            breaker: None,
            tap_kv_bytes,
            spec_rt,
            vision,
            vision_req: vision::VisionRequestState::default(),
            rope,
            tiles,
            head_t1,
            decode_step,
            decode_launches,
            stage_io,
            spec,
            max_ctx,
            lmax,
            nch,
            prefill_tile,
            ple_layers,
            ple,
            verbose: cfg.verbose,
            cache,
            driver_version,
            elf_hashes,
            addrs,
            hbm_bytes,
            vocab,
            last_reset_ms: 0.0,
            check: (0, 0),
            calib: cfg.fp8_calibrate.then(ActCalibrator::new),
            prof: prof_obj.map(|p| crate::engine::prof_rt::ProfRt::new(p, "qwen4")),
            live,
            drain_failed: false,
            lanes,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            direct_capture,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            prefill_comparison,
            mme_wave_enabled: mme_wave,
            mme_wave: mme_wave_rt,
            _arenas: arenas,
            dev: dev_slot.take().expect("device opened"),
            api,
        });
        lanes::prepare_pairs(&mut engine)?;
        if cfg.verbose {
            let prec_desc = if engine.spec.fp8_weights {
                "FP8"
            } else if engine.spec.fp8_moe_experts {
                "HYBRID-MOE-FP8"
            } else {
                "BF16"
            };
            eprintln!(
                "[gaudium] Qwen4Engine ready in {:.1}s: {prec_desc} ({}) {} layers ({} full attention), PLE layers {:?}, max_ctx={max_ctx}, prefill tile {prefill_tile}",
                t_start.elapsed().as_secs_f64(),
                if engine.spec.moe_routed { "routed MoE" } else { "dense MoE" },
                engine.spec.n_layers,
                layers_of(&engine.spec, &engine.ple_layers, LayerSet::Full).len(),
                engine.ple_layers
            );
        }
        engine.live.set_phase("idle", "ready");
        Ok(Q4Done::Engine(engine))
    }

    pub(super) fn is_poisoned(&self) -> bool {
        crate::core::qwen4::drain_poison_next(self.drain_failed, !self.dev.is_undrained())
    }

    pub(super) fn check_unpoisoned(&self) -> Result<(), String> {
        if self.is_poisoned() {
            return Err("Qwen4 engine is poisoned after a failed stream drain".into());
        }
        Ok(())
    }

    pub(super) fn preserve_resources_for_teardown(&mut self) {
        self.dev.mark_undrained();
        self.stage_io.leak_for_device_teardown();
        if let Some(p) = self.ple.as_mut() {
            p.preserve_gathers();
        }
        if let Some(v) = self.vision.as_mut() {
            v.preserve_for_teardown();
        }
        self.rope.preserve_for_teardown();
        if let Some(sr) = self.spec_rt.as_mut() {
            sr.leak_recipes_for_device_teardown();
        }
        for tile in self.tiles.values_mut() {
            for r in tile.all_mut() {
                r.leak_for_device_teardown();
            }
        }
        self.head_t1.leak_for_device_teardown();
        self.decode_step.leak_for_device_teardown();
        if let Some(rt) = self.lanes.as_mut() {
            rt.preserve_for_teardown();
        }
    }

    fn record_drain(
        &mut self,
        context: &str,
        sync_res: Result<(), crate::synapse::ffi::SynapseError>,
    ) -> Result<(), String> {
        if let Some(p) = self.ple.as_mut() {
            p.invalidate();
        }
        let drain_ok = sync_res.is_ok() && !self.dev.is_undrained();
        self.drain_failed = crate::core::qwen4::drain_poison_next(self.drain_failed, drain_ok);
        if self.drain_failed {
            self.dev.mark_undrained();
        }
        if let Err(se) = sync_res {
            return Err(format!("stream drain failed after error ({context}): {se}"));
        }
        self.check_unpoisoned()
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

    /// Optional shared teardown status populated if [`Drop`] cannot confirm clean device release.
    pub fn teardown_status(&self) -> Option<Arc<std::sync::Mutex<Option<String>>>> {
        Some(self.dev.teardown_status_handle())
    }

    /// Activation-scale table gathered by an FP8 calibration load (`EngineConfig::fp8_calibrate`).
    pub fn fp8_calibration(&self) -> Option<crate::engine::fp8_graph::ActCalibrator> {
        self.calib.clone()
    }

    pub fn lanes(&self) -> usize {
        self.lanes.as_ref().map_or(1, |rt| rt.n)
    }

    pub fn serve_lanes(&mut self, feed: &mut dyn crate::engine::LaneFeed) -> Result<(), String> {
        if self.lanes.is_some() {
            lanes::serve(self, feed)
        } else {
            crate::engine::serve_lanes_serially(self, feed)
        }
    }

    pub(super) fn decode_recipes(&self) -> Vec<crate::engine::DecodeRecipe> {
        self.lanes
            .as_ref()
            .map_or_else(Vec::new, |rt| rt.deferred_steps(self.nch))
    }

    pub(super) fn prepare_decode_recipe(
        &self,
        job: &crate::engine::DecodeRecipe,
    ) -> Result<crate::engine::PreparedDecodeRecipe, String> {
        let rt = self
            .lanes
            .as_ref()
            .ok_or("qwen4: no deferred batched decode recipes")?;
        let (rows, nch, sampled) = match job {
            crate::engine::DecodeRecipe::Lane(rows, nch, sampled) => (rows, *nch, *sampled),
            _ => return Err("qwen4: unexpected decode recipe kind".into()),
        };
        crate::engine::recipe_prepare::prepare(
            || {
                rt.describe_deferred(
                    &self.spec,
                    self.lmax,
                    rows,
                    nch,
                    sampled,
                    &self.elf_hashes,
                )
            },
            &self.dev,
            &self.cache,
            &self.driver_version,
        )
    }

    /// Compiles the recipes of tile width `t` (with initial QSA bucket `qsa_nch`) on first use
    /// (into the sealed shared workspace) and prepares per-lane launch descriptors for the
    /// active lane.
    fn ensure_tile(&mut self, t: u64, qsa_nch: u64) -> Result<f64, String> {
        if self.tiles.contains_key(&t) {
            return self.ensure_qsa_bucket(t, qsa_nch);
        }
        let t0 = Instant::now();
        let mut r = TileGraphs::build_mode(
            &self.spec,
            t,
            self.lmax,
            self.nch,
            qsa_nch,
            !self.ple_layers.is_empty(),
            self.spec_rt.as_ref().is_some_and(Q4Spec::is_dflash2),
            self.spec_rt.as_ref().is_some_and(Q4Spec::has_mtp_ctx),
            self.vision.is_some(),
            self.calib.is_some(),
            self.mme_wave_enabled,
            &self.elf_hashes,
        )
        .compile(&self.api, &self.cache, &self.driver_version, self.verbose)?;
        r.bind_ws(&self.dev)?;
        let active_lane = self.lanes.as_ref().map_or(0, |rt| rt.active);
        r.ensure_prepared_for(active_lane, qsa_nch, &self.spec, &self.ple_layers, &self.addrs)?;
        self.tiles.insert(t, r);
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Compiles the QSA prefill recipe of tile width `t` for active chunk bucket `nch_run` on
    /// first use and ensures per-lane launch descriptors exist for the active lane.
    fn ensure_qsa_bucket(&mut self, t: u64, nch_run: u64) -> Result<f64, String> {
        let have = self
            .tiles
            .get(&t)
            .is_some_and(|tr| tr.qsa.contains_key(&nch_run));
        let mut compile_ms = 0.0;
        if !have {
            let t0 = Instant::now();
            let qsa_lmax = nch_run * KV_CHUNK;
            // Gathered-QSA sub-tiles are sized from the C = nch graph the sealed workspace was
            // planned with, so this lazily compiled bucket never needs wider sub-tiles.
            let gb = build_q4_prefill_qsa_layer_graph_mode(
                &self.spec,
                t,
                qsa_lmax,
                nch_run,
                q4_active_ctx(self.nch, self.lmax),
                self.calib.is_some(),
                self.mme_wave_enabled,
                &self.elf_hashes,
            );
            let mut r = gb
                .compile(Arc::clone(&self.api), &self.cache, &self.driver_version)
                .map_err(|e| format!("compile qwen4 full-attention layer T={t} C={nch_run}: {e}"))?;
            if self.verbose {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB",
                    r.name,
                    r.from_cache,
                    mib(r.ws_size)
                );
            }
            r.bind_shared_workspace(&self.dev)
                .map_err(|e| format!("bind workspace of {}: {e}", r.name))?;
            let tr = self
                .tiles
                .get_mut(&t)
                .ok_or_else(|| format!("qwen4: missing tile {t} for QSA bucket {nch_run}"))?;
            tr.qsa.insert(nch_run, r);
            compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
        }
        let active_lane = self.lanes.as_ref().map_or(0, |rt| rt.active);
        let tr = self
            .tiles
            .get_mut(&t)
            .ok_or_else(|| format!("qwen4: missing tile {t} for QSA bucket {nch_run}"))?;
        tr.ensure_prepared_for(active_lane, nch_run, &self.spec, &self.ple_layers, &self.addrs)?;
        Ok(compile_ms)
    }

    pub(super) fn sync(&self) -> Result<(), String> {
        // SAFETY: the compute stream belongs to `self.dev`.
        unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
            .map_err(|e| format!("qwen4: sync compute stream: {e}"))
    }

    pub(super) fn disarm_mme_wave(&mut self) -> Result<(), String> {
        if let Some(mme_rt) = self.mme_wave.as_mut() {
            mme_rt.disarm(&self.dev)?;
        }
        Ok(())
    }

    /// Zeroes the buffer of every state pair that a request's first pass (parity `false`) reads.
    pub(super) fn reset_state(&mut self) -> Result<(), String> {
        let t0 = Instant::now();
        let first = usize::from(crate::verified::q4_pair_slot(false, false));
        for (name, a) in &self.addrs.pairs {
            let bytes = self.addrs.pair_bytes.get(name).copied().unwrap_or(0);
            self.dev
                .zero_hbm_compute(a[first], bytes & !3)
                .map_err(|e| format!("zero state {name}: {e}"))?;
        }
        self.last_reset_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Enqueue scalar inputs and the prefetched PLE rows, then gather any HBM slots.
    fn upload_step_inputs_prefetched(
        &mut self,
        tokens: &[i32],
        pos: u64,
        extra: &[(&[i32], u64)],
        prefetched_ple: &[PleBatch],
    ) -> Result<f64, String> {
        let ids_addr = self.addrs.scratch("ids")?;
        let cur_addr = self.addrs.scratch("cursor")?;
        let ple_addrs: Vec<u64> = match &self.ple {
            Some(p) => p
                .tables
                .iter()
                .map(|(l, _)| self.addrs.scratch(&format!("L{l}_ple_emb")))
                .collect::<Result<_, _>>()?,
            None => Vec::new(),
        };
        let buf = self.stage_io.as_mut_slice();
        let mut off = 0usize;
        let mut xfers = Vec::with_capacity(2 + extra.len() + ple_addrs.len());
        let mut push_i32s = |vals: &[i32], addr: u64| -> Result<(), String> {
            let n = vals.len() * 4;
            let end = off + n;
            if end > buf.len() {
                return Err(format!(
                    "qwen4: step inputs need {end} bytes, the IO buffer holds {}",
                    buf.len()
                ));
            }
            for (dst, &v) in buf[off..end].chunks_exact_mut(4).zip(vals) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            xfers.push((off, n, addr));
            off = end.div_ceil(IO_ALIGN) * IO_ALIGN;
            Ok(())
        };
        push_i32s(tokens, ids_addr)?;
        push_i32s(&[pos as i32], cur_addr)?;
        for &(vals, addr) in extra {
            push_i32s(vals, addr)?;
        }
        let t_h2d = Instant::now();
        if let Some(p) = self.ple.as_ref() {
            p.upload_rows(
                &self.dev,
                &mut self.stage_io,
                off,
                xfers,
                prefetched_ple,
                &ple_addrs,
                tokens.len() as u64,
            )?;
        } else {
            self.dev
                .copy_h2d_pinned_batch_sync(&self.stage_io, &xfers)
                .map_err(|e| format!("qwen4: copy step inputs: {e}"))?;
        }
        Ok(t_h2d.elapsed().as_secs_f64() * 1000.0)
    }

    /// The verify kernel reads these inputs on the compute stream. Its D2H results reuse
    /// the same staging memory later on that stream. The decode loop drains it before
    /// inspecting results or writing the next batch, including on a request error.
    // TODO(rusty-bends-overhaul): reuse the pinned bytes only after compute drains or poisons them.
    fn enqueue_verify_inputs(
        &mut self,
        tokens: &[i32],
        pos: u64,
        accepted_row: i32,
        ctx: Option<&PleContext>,
    ) -> Result<(), String> {
        let ids_addr = self.addrs.scratch("ids")?;
        let cur_addr = self.addrs.scratch("cursor")?;
        let ple_addrs: Vec<u64> = match &self.ple {
            Some(p) => p
                .tables
                .iter()
                .map(|(l, _)| self.addrs.scratch(&format!("L{l}_ple_emb")))
                .collect::<Result<_, _>>()?,
            None => Vec::new(),
        };
        let accepted_addr = self.addrs.scratch("a_in")?;
        let buf = self.stage_io.as_mut_slice();
        let mut off = 0usize;
        let mut xfers = Vec::with_capacity(3 + ple_addrs.len());
        let mut push_i32s = |vals: &[i32], addr: u64| -> Result<(), String> {
            let n = vals.len() * 4;
            let end = off + n;
            if end > buf.len() {
                return Err(format!(
                    "qwen4: step inputs need {end} bytes, the IO buffer holds {}",
                    buf.len()
                ));
            }
            for (dst, &v) in buf[off..end].chunks_exact_mut(4).zip(vals) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            xfers.push((off, n, addr));
            off = end.div_ceil(IO_ALIGN) * IO_ALIGN;
            Ok(())
        };
        push_i32s(tokens, ids_addr)?;
        push_i32s(&[pos as i32], cur_addr)?;
        push_i32s(&[accepted_row], accepted_addr)?;
        if let (Some(p), Some(c)) = (&mut self.ple, ctx) {
            let rows = p.prepare_rows(&[(tokens, c)])?;
            return p.upload_rows(
                &self.dev,
                &mut self.stage_io,
                off,
                xfers,
                &rows,
                &ple_addrs,
                tokens.len() as u64,
            );
        }
        self.dev
            .enqueue_h2d_compute_batch(&self.stage_io, &xfers)
            .map_err(|e| format!("qwen4: enqueue verify inputs: {e}"))
    }

    fn launch(&self, r: &CompiledRecipe, map: &BTreeMap<String, u64>) -> Result<(), String> {
        r.launch_checked(&self.dev, map)
            .map_err(|e| format!("launch {}: {e}", r.name))
    }

    /// The BF16 logits row the last launch wrote, read back to the host.
    fn logits_row(&mut self) -> Result<Vec<u16>, String> {
        let vocab = self.vocab as usize;
        let a = self.addrs.scratch("logits")?;
        self.dev
            .copy_d2h_pinned_sync(a, &mut self.stage_io, vocab * 2)
            .map_err(|e| format!("read logits D2H: {e}"))?;
        Ok(self.stage_io.as_slice()[..vocab * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect())
    }

    /// The request's sampler parameters in the device layout (`row_logprobs` and `sample_row`).
    pub(super) fn dev_params(&self, params: &GenParams) -> crate::sampler::DevSampleParams {
        sample_settings(self.vocab, params)
    }

    fn card_argmax(&mut self) -> Result<i32, String> {
        let a = self.addrs.scratch("tokens")?;
        self.dev
            .copy_d2h_pinned_sync(a, &mut self.stage_io, 4)
            .map_err(|e| format!("read token D2H: {e}"))?;
        let s = self.stage_io.as_slice();
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    /// Select from the last completed row using device argmax or the request's host
    /// sampler. Return the adjusted row when the host reads it.
    fn pick(
        &mut self,
        params: &GenParams,
        seq_pos: u64,
        picker: &mut pick::Picker,
    ) -> Result<(i32, Option<Vec<u16>>), String> {
        if params.temperature <= 0.0 && !params.host_picked() {
            return Ok((self.card_argmax()?, None));
        }
        let mut bf16 = self.logits_row()?;
        // `--circuit-breaker`: every logits row the host reads is checked
        crate::circuit_breaker::check_row(self.breaker.as_deref(), &bf16, seq_pos)?;
        if params.sample_check {
            let card = self.card_argmax()?;
            self.check_row(&bf16, card, params.temperature)?;
        }
        let token = picker.pick(params, &mut bf16, seq_pos)?;
        Ok((token, Some(bf16)))
    }

    /// The token generated position `gen_pos` emits, from the engine's own `picked` token and
    /// its logits row (`row`, when `pick` read it): under teacher forcing the forced token
    /// (a disagreement is recorded in `forks` with both logits), and with a log-probability tap
    /// the emitted token's entry pushed before it is handed over.
    pub(super) fn emit(
        &mut self,
        params: &GenParams,
        gen_pos: usize,
        picked: (i32, Option<Vec<u16>>),
        forks: &mut Vec<crate::engine::shared::fork_record::ForkRecord>,
    ) -> Result<i32, String> {
        let (engine_tok, mut row) = picked;
        let forced = params
            .force_tokens
            .as_ref()
            .and_then(|f| f.get(gen_pos).copied());
        // `--verbose` under teacher forcing prints every position's top logits, for comparing a
        // forced run with a reference position by position
        let trace = self.verbose && forced.is_some();
        let need_row = params.sample_check
            || trace
            || params.logprobs.is_some()
            || forced.is_some_and(|f| f != engine_tok);
        if need_row && row.is_none() {
            let r = self.logits_row()?;
            crate::circuit_breaker::check_row(self.breaker.as_deref(), &r, gen_pos as u64)?;
            // Greedy K=0 normally transfers just the device prediction.
            // Verify that ID before teacher forcing can replace it. A host
            // pick already checked the original row before modifying it.
            if params.sample_check {
                self.check_row(&r, engine_tok, params.temperature)?;
            }
            row = Some(r);
        }
        Ok(record_pick(
            params,
            self.vocab,
            gen_pos,
            engine_tok,
            row.as_deref(),
            forks,
            trace,
        ))
    }

    /// Check the device argmax against the unmodified row, before sampling
    /// or teacher forcing. Verbose runs also show the first distributions.
    fn check_row(&mut self, bf16: &[u16], card: i32, temperature: f32) -> Result<(), String> {
        let (logits, order) = sample_check_top(bf16)?;
        self.check.0 += 1;
        if order.first().map(|&i| i as i32) != Some(card) {
            self.check.1 += 1;
        }
        if self.verbose && self.check.0 <= 8 {
            let t = temperature.max(1e-6) as f64;
            let m = logits[order[0]] as f64;
            let z: f64 = logits.iter().map(|&x| ((x as f64 - m) / t).exp()).sum();
            let top: f64 = order.iter().map(|&i| ((logits[i] as f64 - m) / t).exp()).sum::<f64>() / z;
            eprintln!(
                "[gaudium] qwen4 sample check row {}: card argmax {card}, host top {:?} logits {:?}, p(top1)={:.3} p(top20)={:.3} at T={temperature}",
                self.check.0,
                &order[..3.min(order.len())],
                order[..3.min(order.len())].iter().map(|&i| logits[i]).collect::<Vec<_>>(),
                1.0 / z,
                top
            );
        }
        Ok(())
    }

    /// Runs the prompt through every layer in ladder tiles and the last row through the readout;
    /// with `drafter`, also the drafter's taps and context pass of every tile.
    /// Drains streams before returning an error so shared prefill buffers are never overwritten.
    /// Returns `(parity, compile_ms, launches, cancelled, r_last)`.
    pub(super) fn prefill(
        &mut self,
        prompt: &[i32],
        ctx: &mut Option<PleContext>,
        cancel: Option<&AtomicBool>,
        drafter: bool,
        vis_layout: Option<&crate::vision::PromptLayout>,
    ) -> Result<(bool, f64, u64, bool, u64), String> {
        let res = self.prefill_inner(prompt, ctx, cancel, drafter, vis_layout);
        if let Err(ref e) = res {
            self.clear_vision_request();
            if let Err(drain_err) = self.record_drain(e, self.dev.sync_all()) {
                return Err(drain_err);
            }
        }
        res
    }

    /// Starts a prefill of `prompt_len` rows (with the drafter's passes when `drafter`): the
    /// tiles it will run and what a tile hands the next. Nothing is launched.
    pub(super) fn prefill_begin(&self, prompt_len: usize, drafter: bool) -> Result<PrefillRun, String> {
        let tiles = decompose_prefill_tiles(prompt_len as u64, self.prefill_tile)?;
        let rw = hc_stream_width(&self.spec);
        let r_bufs = [self.addrs.scratch("R_in")?, self.addrs.scratch("R_out")?];
        let is_mtp = drafter && self.spec_rt.as_ref().is_some_and(Q4Spec::has_mtp_ctx);
        let is_dflash2 = drafter && self.spec_rt.as_ref().is_some_and(Q4Spec::is_dflash2);
        // `(tapped layer, tap buffer)` of the DFlash2 drafter's context
        let mut taps = Vec::new();
        if is_dflash2 {
            let sr = self.spec_rt.as_ref().ok_or("qwen4: no drafter loaded")?;
            if let Q4Drafter::DFlash2 { dflash2: d, .. } = &sr.drafter {
                for (i, &l) in d.cfg.taps.iter().enumerate() {
                    taps.push((l, self.addrs.scratch(&format!("df_tap{i}"))?));
                }
            }
        }
        let ple_bufs = Vec::new();
        Ok(PrefillRun {
            prompt_len,
            next: 0,
            drafter,
            is_mtp,
            is_dflash2,
            taps,
            r_bufs,
            rw,
            parity: false,
            pos: 0,
            compile_ms: 0.0,
            launches: 0,
            ple_ms: 0.0,
            h2d_ms: 0.0,
            launch_ms: 0.0,
            sync_ms: 0.0,
            last: (r_bufs[0], 1),
            // `(rows, active cache chunks)` of every tile launched so far
            tiles_done: Vec::with_capacity(tiles.len()),
            ple_bufs,
            tiles,
        })
    }

    /// Launches the next tile of `st` (the caller checked that one is left): its host inputs are
    /// read while the tile before it runs, then that tile is drained and this one launched. The
    /// tile is left in flight: nothing else may use the card before `sync` or the next call.
    pub(super) fn prefill_tile(
        &mut self,
        st: &mut PrefillRun,
        prompt: &[i32],
        ctx: &mut Option<PleContext>,
        vis_layout: Option<&crate::vision::PromptLayout>,
    ) -> Result<(), String> {
        let t = st.tiles[st.next];
        let n_layers = self.spec.n_layers as usize;
        let (_, nch_run) = q4_tile_key(st.pos as u64, t, self.nch);
        let need_compile = !self
            .tiles
            .get(&t)
            .is_some_and(|tr| tr.qsa.contains_key(&nch_run));
        if need_compile && !st.tiles_done.is_empty() {
            // Drain in-flight work before a lazy compile so device execution is never hidden
            // inside compile_ms.
            let t_sync = Instant::now();
            self.sync()?;
            st.sync_ms += t_sync.elapsed().as_secs_f64() * 1000.0;
        }
        st.compile_ms += self.ensure_tile(t, nch_run)?;
        let slice = &prompt[st.pos..st.pos + t as usize];
        // Prefetch this tile's host PLE embeddings BEFORE syncing the previous tile so the
        // parallel NVMe/page-cache reads overlap with the card executing the previous tile.
        let t_ple = Instant::now();
        if let (Some(p), Some(c)) = (&mut self.ple, ctx.as_mut()) {
            st.ple_bufs = p.prepare_rows(&[(slice, c)])?;
            c.advance(slice);
        }
        st.ple_ms += t_ple.elapsed().as_secs_f64() * 1000.0;
        // the previous tile's launches read these buffers
        let t_sync = Instant::now();
        self.sync()?;
        st.sync_ms += t_sync.elapsed().as_secs_f64() * 1000.0;
        if let Some(&(pt, pn)) = st.tiles_done.last() {
            self.report_tile(st.pos as u64, pt, pn, st.drafter);
        }
        st.tiles_done.push((t, nch_run));
        let ctx_cur = [st.pos as i32];
        let mtp_ids: Vec<i32> = if st.is_mtp {
            (0..t as usize)
                .map(|i| prompt.get(st.pos + i + 1).copied().unwrap_or(0))
                .collect()
        } else {
            Vec::new()
        };
        let mut extra: Vec<(&[i32], u64)> = Vec::new();
        if st.drafter {
            extra.push((&ctx_cur[..], self.addrs.scratch("ctx_cursor")?));
        }
        if st.is_mtp {
            extra.push((&mtp_ids[..], self.addrs.scratch("mtp_ctx_ids")?));
        }
        st.h2d_ms += self.upload_step_inputs_prefetched(slice, st.pos as u64, &extra, &st.ple_bufs)?;
        let t_l = Instant::now();

        if let Some(mme_rt) = self.mme_wave.as_mut() {
            if mme_moe::mme_wave_eligible(&self.spec, true, self.calib.is_some(), t) {
                let tr = &self.tiles[&t];
                let mut aux_zero: Vec<&CompiledRecipe> = vec![&tr.embed, &tr.hc_expand];
                if let Some(tap) = tr.tap.as_ref() {
                    aux_zero.push(tap);
                }
                let is_full: Vec<bool> = (0..n_layers)
                    .map(|l| self.spec.is_full_attention_layer(l))
                    .collect();
                let reset_bindings = self.addrs.layer_bindings(
                    &self.head_t1,
                    0,
                    st.parity,
                    &[("R_last", st.last.0)],
                )?;
                let head_t1 = &self.head_t1;
                mme_rt.arm_prefill_tile(
                    &self.dev,
                    &self.ple_layers,
                    tr.ple.as_ref(),
                    &tr.gdn,
                    &tr.qsa[&nch_run],
                    &aux_zero,
                    &is_full,
                    t,
                    self.spec.experts_per_tok,
                    |dev| {
                        head_t1
                            .launch_checked(dev, &reset_bindings)
                            .map_err(|e| format!("launch {} for wd_seq reset: {e}", head_t1.name))
                    },
                )?;
            } else {
                mme_rt.disarm(&self.dev)?;
            }
        }

        let pi = usize::from(st.parity);
        let active_lane = self.lanes.as_ref().map_or(0, |rt| rt.active);
        let mut cur = 0usize;
        if let Some(p) = self.prof.as_mut() {
            p.before_launch(&self.dev, st.launches, true)?;
        }
        {
            let tr = &self.tiles[&t];
            let prep = tr
                .prep
                .get(&active_lane)
                .expect("tile prepared for active lane");
            tr.embed
                .launch_prepared(&self.dev, &prep.embed[pi])
                .map_err(|e| format!("launch {}: {e}", tr.embed.name))?;
        }
        st.launches += 1;
        if let Some(layout) = vis_layout {
            let x0_addr = self.addrs.scratch("x0")?;
            self.vision_splice_tile(layout, st.pos, t as usize, x0_addr)?;
        }
        if let Some(p) = self.prof.as_mut() {
            p.before_launch(&self.dev, st.launches, true)?;
        }
        {
            let tr = &self.tiles[&t];
            let prep = tr
                .prep
                .get(&active_lane)
                .expect("tile prepared for active lane");
            tr.hc_expand
                .launch_prepared(&self.dev, &prep.hc_expand[pi])
                .map_err(|e| format!("launch {}: {e}", tr.hc_expand.name))?;
        }
        st.launches += 1;
        for l in 0..n_layers {
            if self.ple_layers.contains(&l) {
                if let Some(p) = self.prof.as_mut() {
                    p.before_launch(&self.dev, st.launches, true)?;
                }
                let tr = &self.tiles[&t];
                let r = tr.ple.as_ref().ok_or("qwen4: PLE recipe missing")?;
                let pl = &tr
                    .prep
                    .get(&active_lane)
                    .expect("tile prepared for active lane")
                    .ple[&(l, pi, cur)];
                r.launch_prepared(&self.dev, pl)
                    .map_err(|e| format!("launch {}: {e}", r.name))?;
                cur = 1 - cur;
                st.launches += 1;
            }
            if let Some(p) = self.prof.as_mut() {
                p.before_launch(&self.dev, st.launches, true)?;
            }
            let tr = &self.tiles[&t];
            let prep = tr
                .prep
                .get(&active_lane)
                .expect("tile prepared for active lane");
            if self.spec.is_full_attention_layer(l) {
                let r = &tr.qsa[&nch_run];
                let pl = &prep.qsa[&(nch_run, l, pi, cur)];
                r.launch_prepared(&self.dev, pl)
                    .map_err(|e| format!("launch {}: {e}", r.name))?;
            } else {
                let pl = &prep.gdn[&(l, pi, cur)];
                tr.gdn
                    .launch_prepared(&self.dev, pl)
                    .map_err(|e| format!("launch {}: {e}", tr.gdn.name))?;
            }
            cur = 1 - cur;
            st.launches += 1;
            if self.calib.is_some() {
                self.sync()?;
                let cal = self.calib.as_mut().expect("checked above");
                let core = if self.spec.is_full_attention_layer(l) {
                    self.spec.n_heads * self.spec.head_dim
                } else {
                    self.spec.gdn_v_heads * self.spec.gdn_v_dim
                };
                let down_site = crate::engine::moe::down_site(&self.spec);
                let down_dim = crate::engine::moe::device_inter(&self.spec);
                for (buf, site, feat) in [
                    ("L_h", "h", self.spec.hidden),
                    ("L_core", "core", core),
                    ("L_h2", "h2", self.spec.hidden),
                    (if down_site == "ms" { "L_ms" } else { "L_m" }, down_site, down_dim),
                ] {
                    let addr = self.addrs.scratch(buf)?;
                    cal.observe(&self.dev, &format!("L{l}_{site}"), addr, feat, t)?;
                }
                if crate::verified::q4_moe_is_amax(crate::verified::q4_routed_moe_mode(
                    self.spec.moe_routed,
                    self.spec.has_fp8_moe(),
                    true,
                    true,
                )) {
                    let amax_addr = self.addrs.scratch("L_eamax")?;
                    cal.observe_expert_amax(
                        &self.dev,
                        l,
                        self.spec.n_experts as usize,
                        amax_addr,
                    )?;
                }
            }
            if let Some(&(_, tap)) = st.taps.iter().find(|(tl, _)| *tl == l) {
                if let Some(p) = self.prof.as_mut() {
                    p.before_launch(&self.dev, st.launches, true)?;
                }
                let tr = &self.tiles[&t];
                let r = tr.tap.as_ref().ok_or("qwen4: drafter tap recipe missing")?;
                let m = self.addrs.layer_bindings(
                    r,
                    l,
                    st.parity,
                    &[("R_in", st.r_bufs[cur]), ("tap_out", tap)],
                )?;
                self.launch(r, &m)?;
                st.launches += 1;
            }
        }
        if st.is_dflash2 {
            if let Some(p) = self.prof.as_mut() {
                p.before_launch(&self.dev, st.launches, true)?;
            }
            let sr = self.spec_rt.as_mut().ok_or("qwen4: no drafter loaded")?;
            if let Q4Drafter::DFlash2 { dflash2: d, .. } = &mut sr.drafter {
                d.launch_ctx(
                    &self.dev,
                    &self.spec,
                    &self.cache,
                    &self.driver_version,
                    &self.elf_hashes,
                    self.lmax,
                    st.pos as u64,
                    t,
                    None,
                )?;
                st.launches += 1;
            }
        }
        if st.is_mtp {
            let has_img = vis_layout.is_some_and(|layout| {
                layout
                    .overlaps_shifted(st.pos, st.pos + t as usize, 1)
                    .next()
                    .is_some()
            });
            if has_img {
                let layout = vis_layout.expect("checked above");
                let x0_addr = self.addrs.scratch("x0")?;
                let mtp_ids_addr = self.addrs.scratch("mtp_ctx_ids")?;
                if let Some(p) = self.prof.as_mut() {
                    p.before_launch(&self.dev, st.launches, true)?;
                }
                {
                    let tr = &self.tiles[&t];
                    let em = self.addrs.layer_bindings(
                        &tr.embed,
                        0,
                        st.parity,
                        &[("ids", mtp_ids_addr)],
                    )?;
                    self.launch(&tr.embed, &em)?;
                }
                st.launches += 1;
                let rows =
                    self.vision_splice_tile_shifted(layout, st.pos, t as usize, 1, x0_addr)?;
                if self.verbose {
                    eprintln!(
                        "[gaudium] qwen4 mtp: prefill tile at row {} ({t} rows): {rows} rows embed image tokens (image form of the context pass)",
                            st.pos
                    );
                }
                if let Some(p) = self.prof.as_mut() {
                    p.before_launch(&self.dev, st.launches, true)?;
                }
                let tr = &self.tiles[&t];
                let r = tr
                    .mtp_ctxi
                    .as_ref()
                    .ok_or("qwen4: image MTP context recipe missing")?;
                let m = self
                    .addrs
                    .layer_bindings(r, 0, st.parity, &[("R_in", st.r_bufs[cur])])?;
                self.launch(r, &m)?;
                st.launches += 1;
            } else {
                if let Some(p) = self.prof.as_mut() {
                    p.before_launch(&self.dev, st.launches, true)?;
                }
                let tr = &self.tiles[&t];
                let r = tr.mtp_ctx.as_ref().ok_or("qwen4: MTP context recipe missing")?;
                let m = self
                    .addrs
                    .layer_bindings(r, 0, st.parity, &[("R_in", st.r_bufs[cur])])?;
                self.launch(r, &m)?;
                st.launches += 1;
            }
        }
        st.launch_ms += t_l.elapsed().as_secs_f64() * 1000.0;
        st.last = (st.r_bufs[cur], t);
        if let Some(cal) = self.calib.as_mut() {
            cal.add_rows(t);
        }
        st.parity = next_parity(st.parity);
        st.pos += t as usize;
        st.next += 1;
        Ok(())
    }

    /// After the last tile of `st`: the readout of the last prompt row, drained. Returns the
    /// address of that row's hidden state (`R_last`).
    pub(super) fn prefill_readout(&mut self, st: &mut PrefillRun) -> Result<u64, String> {
        // the readout of the last prompt row
        if let Some(p) = self.prof.as_mut() {
            p.before_launch(&self.dev, st.launches, true)?;
        }
        let r_last = st.last.0 + crate::verified::q4_last_row_off(st.last.1, st.rw * 2);
        let m = self
            .addrs
            .layer_bindings(&self.head_t1, 0, st.parity, &[("R_last", r_last)])?;
        self.launch(&self.head_t1, &m)?;
        let t_sync_end = Instant::now();
        self.sync()?;
        st.sync_ms += t_sync_end.elapsed().as_secs_f64() * 1000.0;
        self.disarm_mme_wave()?;
        st.launches += 1;
        if self.verbose {
            eprintln!(
                "[gaudium] qwen4 prefill breakdown ({} tok, {} tiles, {} launches): ple={:.1} ms h2d={:.1} ms launch={:.1} ms sync={:.1} ms compile={:.1} ms",
                st.prompt_len,
                st.tiles.len(),
                st.launches,
                st.ple_ms,
                st.h2d_ms,
                st.launch_ms,
                st.sync_ms,
                st.compile_ms,
            );
        }
        if let Some(p) = self.prof.as_mut() {
            p.end_phase(&self.dev, st.launches, true)?;
        }
        if let Some(&(pt, pn)) = st.tiles_done.last() {
            self.report_tile(st.pos as u64, pt, pn, st.drafter);
        }
        Ok(r_last)
    }

    /// One slice of a resumable prefill: the next tile of `st`, and with `last` (the tile is the
    /// prompt's last) the readout of its last row, whose `R_last` address is returned.
    /// Drains streams before returning an error so shared prefill buffers are never overwritten.
    pub(super) fn prefill_slice(
        &mut self,
        st: &mut PrefillRun,
        prompt: &[i32],
        ctx: &mut Option<PleContext>,
        vis_layout: Option<&crate::vision::PromptLayout>,
        last: bool,
    ) -> Result<Option<u64>, String> {
        let res = self.prefill_tile(st, prompt, ctx, vis_layout).and_then(|()| {
            if last {
                self.prefill_readout(st).map(Some)
            } else {
                Ok(None)
            }
        });
        if let Err(ref e) = res {
            self.clear_vision_request();
            if let Err(drain_err) = self.record_drain(e, self.dev.sync_all()) {
                return Err(drain_err);
            }
        }
        res
    }

    /// Drains the prefill tile in flight (before another lane's work, or when the request was
    /// cancelled between two tiles). An error is recorded as `prefill_slice` records one.
    pub(super) fn prefill_drain(&mut self) -> Result<(), String> {
        let res = self.sync();
        if let Err(ref e) = res {
            self.clear_vision_request();
            if let Err(drain_err) = self.record_drain(e, self.dev.sync_all()) {
                return Err(drain_err);
            }
        }
        res
    }

    /// A diagnostic reference with the same one-token graph at every prompt
    /// position as at decode. The last launch already produced the prediction.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn prefill_steps(
        &mut self,
        prompt: &[i32],
        ctx: &mut Option<PleContext>,
        cancel: Option<&AtomicBool>,
    ) -> Result<(bool, f64, u64, bool, u64), String> {
        if prompt.is_empty() || prompt.len() as u64 > self.max_ctx || self.mme_wave.is_none() {
            return Err("invalid Wave step prefill request".into());
        }
        let residual = self.addrs.scratch(direct::prefix::RESIDUAL)?;
        self.sync()?;
        let mut parity = false;
        let mut done = 0;
        // TODO(rusty-bends-overhaul): Each completed prompt row advances
        // PLE and state parity once. Drain before reusing staging or exiting.
        for token in prompt.chunks_exact(1) {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            let rows = match (&mut self.ple, ctx.as_mut()) {
                (Some(p), Some(history)) => {
                    let rows = p.prepare_rows(&[(token, history)])?;
                    history.advance(token);
                    rows
                }
                (None, None) => Vec::new(),
                _ => return Err("inconsistent Wave step prefill history".into()),
            };
            self.upload_step_inputs_prefetched(token, done, &[], &rows)?;
            if let Some(p) = self.prof.as_mut() {
                p.before_launch(&self.dev, done, true)?;
            }
            self.launch_k0(parity)?;
            self.sync()?;
            parity = next_parity(parity);
            done += 1;
            self.live.prefill_tile(done, 1, readout::step_key(1, false), || {
                readout::step(&self.spec, self.lmax, self.nch)
            });
        }
        self.disarm_mme_wave()?;
        if let Some(p) = self.prof.as_mut() {
            p.end_phase(&self.dev, done, true)?;
        }
        if self.verbose {
            eprintln!("[gaudium] qwen4 step prefill: {done} prompt rows, {done} K=0 launches");
        }
        Ok((parity, 0., done, done != prompt.len() as u64, residual))
    }

    fn launch_k0(&mut self, parity: bool) -> Result<(), String> {
        if let Some(mme_rt) = self.mme_wave.as_mut() {
            mme_rt.arm_monolithic(
                &self.dev,
                &self.decode_step,
                1,
                self.spec.experts_per_tok,
            )?;
        }
        self.decode_step
            .launch_prepared(&self.dev, &self.decode_launches[usize::from(parity)])
            .map_err(|e| format!("launch {}: {e}", self.decode_step.name))
    }

    fn prefill_inner(
        &mut self,
        prompt: &[i32],
        ctx: &mut Option<PleContext>,
        cancel: Option<&AtomicBool>,
        drafter: bool,
        vis_layout: Option<&crate::vision::PromptLayout>,
    ) -> Result<(bool, f64, u64, bool, u64), String> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if matches!(&self.prefill_comparison, Some(direct::prefix::WavePrefill::Steps(_))) {
            if drafter || vis_layout.is_some() {
                return Err("Wave step prefill requires K=0 text".into());
            }
            return self.prefill_steps(prompt, ctx, cancel);
        }
        let mut st = self.prefill_begin(prompt.len(), drafter)?;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(direct::prefix::WavePrefill::Resume(archive)) = &self.prefill_comparison {
            if drafter || vis_layout.is_some() {
                return Err("cannot restore non-text or speculative prompt state".into());
            }
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                self.sync()?;
                return Ok((false, 0., 0, true, 0));
            }
            // TODO(rusty-bends-overhaul): The archived state is logical.
            // Bind every input on the same side used by the next decode.
            st.parity = prompt.len() % 2 == 1;
            st.tiles.clear();
            st.pos = prompt.len();
            let last = archive
                .restore_wave(self, prompt, st.parity)
                .map_err(|e| format!("restore Wave prefill: {e}"))?;
            st.last = (last, 1);
            if let Some(history) = ctx {
                history.advance(prompt);
            }
            self.live.set_cached(prompt.len() as u64);
        }
        while st.tiles_left() > 0 {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                self.sync()?;
                return Ok((st.parity, st.compile_ms, st.launches, true, 0));
            }
            self.prefill_tile(&mut st, prompt, ctx, vis_layout)?;
        }
        let r_last = self.prefill_readout(&mut st)?;
        Ok((st.parity, st.compile_ms, st.launches, false, r_last))
    }

    /// The live record's prefill progress: `done` prompt rows are in, the last of them by a tile
    /// of `t` rows whose attention ran over `nch` cache chunks (with the drafter's passes when
    /// `drafter`).
    fn report_tile(&self, done: u64, t: u64, nch: u64, drafter: bool) {
        let (dc, is_mtp) = match self.spec_rt.as_ref().filter(|_| drafter).map(|s| &s.drafter) {
            Some(Q4Drafter::DFlash2 { dflash2: d, mtp_gate }) => (Some(&d.cfg), mtp_gate.is_some()),
            Some(Q4Drafter::Mtp { .. }) => (None, true),
            None => (None, false),
        };
        self.live.prefill_tile(
            done,
            readout::tile_launches(&self.spec, &self.ple_layers, dc, is_mtp),
            readout::tile_key(t, nch, drafter),
            || readout::prefill_tile(&self.spec, &self.ple_layers, t, self.lmax, nch, dc, is_mtp),
        );
    }

    /// Speculative decode after the prefill's token `first`, at state parity `parity`: the
    /// drafter's first block, then one launch per step that verifies the anchor and the first `k`
    /// drafts of the block, accepts on the card and drafts the next block, until the budget, an
    /// end token or `cancel`. `k` is one of the loaded widths, picked per step by `WidthPolicy`
    /// (or pinned by the request). Every emitted token is counted in `budget` and handed to
    /// `emit_tok`.
    #[allow(clippy::too_many_arguments)]
    fn decode_spec(
        &mut self,
        prompt_len: u64,
        first: i32,
        mut parity: bool,
        r_last: u64,
        ctx: &mut Option<PleContext>,
        budget: &mut SequenceBudget,
        eos_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        emit_tok: &mut dyn FnMut(i32),
    ) -> Result<SpecRun, String> {
        let (block, ks, cost, method_name, has_gate) = {
            let sr = self.spec_rt.as_mut().ok_or("qwen4: no drafter loaded")?;
            (
                sr.block as usize,
                sr.ks(),
                std::mem::take(&mut sr.cost),
                sr.method_name(),
                sr.has_mtp_gate(),
            )
        };
        // a request may pin one of the loaded widths (width measurements)
        let pinned = params.spec_k.or(params.force_draft_k).filter(|k| ks.contains(k));
        let mut policy = WidthPolicy::with_cost(&ks, cost);
        let wide_ks: Vec<u64> = if ks.len() >= 2 { ks[1..].to_vec() } else { ks.clone() };
        let mut policy_wide = WidthPolicy::new(&wide_ks);
        let mut agree = false;
        let mut ids = match &mut self.spec_rt.as_mut().expect("drafter").drafter {
            Q4Drafter::DFlash2 { dflash2: d, mtp_gate } => {
                let drafts =
                    d.launch_block0(&self.dev, &mut self.stage_io, first, prompt_len as i32)?;
                let mut v = vec![first];
                v.extend_from_slice(&drafts);
                v.resize(block, *v.last().expect("the anchor"));
                if let Some(first_r) = mtp_gate.as_ref() {
                    let tok0_addr = self.addrs.scratch("mtp_tok0")?;
                    let cur0_addr = self.addrs.scratch("mtp_cur0")?;
                    let first_ids_addr = self.addrs.scratch("mtp_first_ids")?;
                    let buf = self.stage_io.as_mut_slice();
                    buf[0..4].copy_from_slice(&first.to_le_bytes());
                    buf[IO_ALIGN..IO_ALIGN + 4]
                        .copy_from_slice(&((prompt_len - 1) as i32).to_le_bytes());
                    let xfers = [(0, 4, tok0_addr), (IO_ALIGN, 4, cur0_addr)];
                    self.dev
                        .copy_h2d_pinned_batch_sync(&self.stage_io, &xfers)
                        .map_err(|e| format!("qwen4 mtp-gate: copy first inputs: {e}"))?;
                    let m = self
                        .addrs
                        .layer_bindings(first_r, 0, parity, &[("R_last", r_last)])?;
                    first_r
                        .launch_checked(&self.dev, &m)
                        .map_err(|e| format!("launch {}: {e}", first_r.name))?;
                    self.dev
                        .enqueue_d2h_compute(first_ids_addr, 8, &mut self.stage_io, 0)
                        .map_err(|e| format!("qwen4 mtp-gate: enqueue first D2H: {e}"))?;
                    // SAFETY: the compute stream belongs to `self.dev`.
                    unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
                        .map_err(|e| format!("qwen4 mtp-gate: sync first: {e}"))?;
                    let s = self.stage_io.as_slice();
                    let mtp_d1 = i32::from_le_bytes([s[4], s[5], s[6], s[7]]);
                    agree = v.get(1).copied() == Some(mtp_d1);
                }
                v
            }
            Q4Drafter::Mtp { cfg, first: first_r } => {
                let tok0_addr = self.addrs.scratch("mtp_tok0")?;
                let cur0_addr = self.addrs.scratch("mtp_cur0")?;
                let cur_big_addr = if cfg.has_rec() {
                    Some(self.addrs.scratch("mtp_cur_big")?)
                } else {
                    None
                };
                let first_ids_addr = self.addrs.scratch("mtp_first_ids")?;
                let buf = self.stage_io.as_mut_slice();
                let mut xfers = Vec::with_capacity(3);
                buf[0..4].copy_from_slice(&first.to_le_bytes());
                xfers.push((0, 4, tok0_addr));
                buf[IO_ALIGN..IO_ALIGN + 4]
                    .copy_from_slice(&((prompt_len - 1) as i32).to_le_bytes());
                xfers.push((IO_ALIGN, 4, cur0_addr));
                if let Some(addr) = cur_big_addr {
                    buf[2 * IO_ALIGN..2 * IO_ALIGN + 4]
                        .copy_from_slice(&(prompt_len as i32).to_le_bytes());
                    xfers.push((2 * IO_ALIGN, 4, addr));
                }
                self.dev
                    .copy_h2d_pinned_batch_sync(&self.stage_io, &xfers)
                    .map_err(|e| format!("qwen4 mtp: copy first-block inputs: {e}"))?;
                let m = self
                    .addrs
                    .layer_bindings(first_r, 0, parity, &[("R_last", r_last)])?;
                first_r
                    .launch_checked(&self.dev, &m)
                    .map_err(|e| format!("launch {}: {e}", first_r.name))?;
                self.dev
                    .enqueue_d2h_compute(first_ids_addr, block * 4, &mut self.stage_io, 0)
                    .map_err(|e| format!("qwen4 mtp: enqueue first-block D2H: {e}"))?;
                // SAFETY: the compute stream belongs to `self.dev`.
                unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
                    .map_err(|e| format!("qwen4 mtp: sync first-block: {e}"))?;
                self.stage_io.as_slice()[..block * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| i32::from_le_bytes(c))
                    .collect()
            }
        };
        let a_bufs = (
            self.addrs.scratch("a_out")?,
            self.addrs.scratch("emitted")?,
            self.addrs.scratch("next_ids")?,
        );
        let gate_buf = if has_gate {
            Some(self.addrs.scratch("mtp_gate_id")?)
        } else {
            None
        };
        let (mut g_ag_n, mut g_ag_hit, mut g_ag_acc) = (0u64, 0u64, 0u64);
        let (mut g_dis_n, mut g_dis_hit, mut g_dis_acc) = (0u64, 0u64, 0u64);
        let mut run = SpecRun {
            hist: vec![0; block],
            tested: vec![0; block],
            width_steps: vec![0; ks.len()],
            ..SpecRun::default()
        };
        let (mut cursor, mut a_in) = (prompt_len, 0i32);
        if let Some(&rp_first_addr) = self.addrs.ckpts.get("sp_rp_first") {
            self.stage_io.as_mut_slice()[..4].copy_from_slice(&(prompt_len as i32).to_le_bytes());
            self.dev
                .copy_h2d_pinned_batch_sync(&self.stage_io, &[(0, 4, rp_first_addr)])
                .map_err(|e| format!("qwen4: write sp_rp_first: {e}"))?;
        }
        // `--verbose`: tokens per step over windows of the reply, to see acceptance move with it
        const WINDOW: u64 = 32;
        let mut window = (cursor, 0u64);
        while budget.remaining() > 0 {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                || self.breaker.as_ref().is_some_and(|b| b.ended())
            {
                run.stopped_by_cancel = true;
                break;
            }
            // the width of this step: `rows` = the anchor and `k` drafts
            let k = pinned.unwrap_or_else(|| {
                if has_gate {
                    let wide = if ks.len() >= 2 {
                        policy_wide.choose(block as u64)
                    } else {
                        ks[0]
                    };
                    crate::core::qwen4::q4_mtp_gate_width_checked(agree, ks[0], wide)
                } else {
                    policy.choose(block as u64)
                }
            });
            let w = ks.iter().position(|&x| x == k).unwrap_or(0);
            let (k, rows) = (ks[w], ks[w] as usize + 1);
            // the step's inputs: ids, cursor, the checkpoint row to resume from, PLE rows (the
            // n-gram context moves only past the rows the verify keeps)
            let inputs = &ids[..rows];
            if let Some(tap) = &params.ghost {
                // The preceding step has drained and reported. Give the writer a copy
                // before queueing any work, so a disconnect here can end the request.
                tap.preview_inputs(inputs, budget.remaining());
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    run.stopped_by_cancel = true;
                    break;
                }
            }
            self.enqueue_verify_inputs(inputs, cursor, a_in, ctx.as_ref())?;
            if let Some(p) = self.prof.as_mut() {
                p.before_launch(&self.dev, run.steps, false)?;
            }
            let sr = self.spec_rt.as_ref().expect("drafter");
            self.live.launch_begin_with(readout::step_key(rows as u64, true), || match &sr.drafter {
                Q4Drafter::DFlash2 { dflash2: d, .. } => {
                    readout::spec_step(&self.spec, &d.cfg, rows as u64, self.lmax, self.nch)
                }
                Q4Drafter::Mtp { cfg, .. } => {
                    readout::spec_mtp_step(&self.spec, rows as u64, cfg.kd, cfg.nvd, self.lmax, self.nch)
                }
            });
            let off_emitted = IO_ALIGN;
            let off_next = off_emitted + (rows * 4).div_ceil(IO_ALIGN) * IO_ALIGN;
            let off_gate = off_next + (block * 4).div_ceil(IO_ALIGN) * IO_ALIGN;
            let t_step = Instant::now();
            // [taps] counted before it is submitted (the borrow of the width ends first)
            let tap_launch = crate::engine::insight::launch_of(
                self.insight.as_mut(),
                false,
                usize::from(parity),
            );
            let sr = self.spec_rt.as_ref().expect("drafter");
            let width = &sr.widths[w];
            if let Some(mme_rt) = self.mme_wave.as_mut() {
                mme_rt.arm_monolithic(
                    &self.dev,
                    &width.step,
                    rows as u64,
                    self.spec.experts_per_tok,
                )?;
            }
            width
                .step
                .launch_prepared(&self.dev, &width.launches[usize::from(parity)])
                .map_err(|e| format!("launch {}: {e}", width.step.name))?;
            // Queue all tiny step outputs on the compute stream before a single sync.
            self.dev
                .enqueue_d2h_compute(a_bufs.0, 4, &mut self.stage_io, 0)
                .and_then(|()| {
                    self.dev
                        .enqueue_d2h_compute(a_bufs.1, rows * 4, &mut self.stage_io, off_emitted)
                })
                .and_then(|()| {
                    self.dev
                        .enqueue_d2h_compute(a_bufs.2, block * 4, &mut self.stage_io, off_next)
                })
                .and_then(|()| {
                    if let Some(gb_addr) = gate_buf {
                        self.dev
                            .enqueue_d2h_compute(gb_addr, 4, &mut self.stage_io, off_gate)
                    } else {
                        Ok(())
                    }
                })
                .map_err(|e| format!("qwen4: enqueue step outputs D2H: {e}"))?;
            self.live.launch_submitted();
            self.sync()?;
            if let Some(rt) = &mut self.mme_wave {
                rt.check_step(&self.dev)?;
            }
            let step_ms = t_step.elapsed().as_secs_f64() * 1e3;
            run.steps += 1;

            let io = self.stage_io.as_slice();
            let a = i32::from_le_bytes(io[0..4].try_into().unwrap());
            let ok = u64::try_from(a).is_ok_and(|a| crate::verified::q4_slot_ok(a, rows as u64));
            if !ok {
                return Err(format!(
                    "qwen4: the verify accepted row {a} of a {rows}-row step"
                ));
            }
            let a = a as usize;
            let emitted: Vec<i32> = io[off_emitted..off_emitted + rows * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect();
            let next: Vec<i32> = io[off_next..off_next + block * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect();
            let next_agree = if gate_buf.is_some() {
                let mtp_d1 = i32::from_le_bytes(io[off_gate..off_gate + 4].try_into().unwrap());
                next.get(1).copied() == Some(mtp_d1)
            } else {
                false
            };
            if has_gate {
                if agree {
                    g_ag_n += 1;
                    g_ag_hit += u64::from(a > 0);
                    g_ag_acc += a as u64;
                    if wide_ks.contains(&k) {
                        policy_wide.observe(k, a, step_ms);
                    }
                } else {
                    g_dis_n += 1;
                    g_dis_hit += u64::from(a > 0);
                    g_dis_acc += a as u64;
                }
            }
            if let Some(c) = ctx.as_mut() {
                c.advance(&ids[..=a]);
            }
            policy.observe(k, a, step_ms);
            agree = next_agree;
            run.drafted += k;
            run.accepted += a as u64;
            run.hist[a] += 1;
            for t in &mut run.tested[..k as usize] {
                *t += 1;
            }
            run.width_steps[w] += 1;
            let mut n_out = 0u64;
            for &tok in &emitted[..=a] {
                if budget.remaining() == 0 {
                    break;
                }
                budget.record_emitted(1);
                emit_tok(tok);
                n_out += 1;
                if params.stop_on_eos && eos_ids.contains(&tok) {
                    run.stopped_by_eos = true;
                    break;
                }
            }
            // step taps: the rows whose tokens the loop handed over (the budget or an end-of-text
            // token can end the reply inside this step): row 0 read `ids[0]`, row `i` the draft
            // the step accepted as its token `i - 1` (no work with every feature off)
            if self.insight.is_some() {
                insight::step(
                    self,
                    crate::engine::insight::Path::Verify,
                    tap_launch,
                    rows as u64,
                    cursor,
                    ids[0],
                    &emitted[..=a],
                    n_out as usize,
                )?;
            }
            self.live.step(n_out, k, a as u64);
            if self.verbose && run.steps.is_multiple_of(WINDOW) {
                let toks = cursor + a as u64 + 1 - window.0;
                eprintln!(
                    "[gaudium] qwen4 {method_name} positions {}..{}: {:.2} tok/step, P(first draft) {:.2}",
                    window.0,
                    window.0 + toks,
                    toks as f64 / WINDOW as f64,
                    (run.hist.iter().skip(1).sum::<u64>() - window.1) as f64 / WINDOW as f64
                );
                window = (window.0 + toks, run.hist.iter().skip(1).sum());
            }
            if run.stopped_by_eos {
                break;
            }
            parity = next_parity(parity);
            a_in = a as i32;
            cursor += a as u64 + 1;
            ids = next;
        }
        if self.verbose && has_gate {
            eprintln!("[gaudium] qwen4 decode_spec finished (replay={})", self.spec_rt.as_ref().is_some_and(|s| s.replay));
        }
        if has_gate && self.verbose {
            eprintln!(
                "[gaudium] qwen4 mtp-gate: agree {g_ag_n} steps (P(d1)={:.2}, {:.2} acc/step) | disagree {g_dis_n} steps (P(d1)={:.2}, {:.2} acc/step)",
                g_ag_hit as f64 / g_ag_n.max(1) as f64,
                g_ag_acc as f64 / g_ag_n.max(1) as f64,
                g_dis_hit as f64 / g_dis_n.max(1) as f64,
                g_dis_acc as f64 / g_dis_n.max(1) as f64,
            );
        }
        if let Some(p) = self.prof.as_mut() {
            p.end_phase(&self.dev, run.steps, false)?;
        }
        if let Some(sr) = self.spec_rt.as_mut() {
            sr.cost = policy.into_cost();
        }
        Ok(run)
    }

    /// The method label of a request (live record and report): `<method> K=<drafts> <precision>
    /// <sampling>`, the form the other engines use.
    pub(super) fn method_label(&self, use_spec: bool, params: &GenParams) -> String {
        let sampling = if params.temperature > 0.0 {
            format!("T={:.2}", params.temperature)
        } else {
            "greedy".to_string()
        };
        let prec = if self.spec.fp8_weights {
            "FP8"
        } else if self.spec.fp8_moe_experts {
            "HYBRID-MOE-FP8"
        } else {
            "BF16"
        };
        match self.spec_rt.as_ref().filter(|_| use_spec) {
            Some(s) => {
                let ks: Vec<String> = s.ks().iter().map(u64::to_string).collect();
                format!("{} K={} {prec} {sampling}", s.method_name(), ks.join(","))
            }
            None => format!("K=0 {prec} {sampling}"),
        }
    }

    /// Prefill, then decode until the budget, an end token or `cancel`: with the drafter, one
    /// speculative step per launch for the requests `verified::q4_spec_path` lets take it, else
    /// one launch per token. The live record follows the request from begin to end.
    pub fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        self.check_unpoisoned()?;
        lanes::activate(self, 0);
        // `--circuit-breaker`: the request's watcher; a request it ends stops as a cancelled one
        // does (after its last synced launch), and its tokens go through the loop detector
        self.breaker = crate::circuit_breaker::Breaker::begin();
        let breaker = self.breaker.clone();
        let lane = insight::stream_lane(self);
        if let Err(e) = insight::begin_request(
            self,
            lane,
            prompt_ids,
            params.insight.clone(),
            params.steer_ask(),
            breaker.clone(),
        ) {
            self.breaker = None;
            return Err(e);
        }
        let mut watched = |tok: i32| {
            if crate::circuit_breaker::passes(breaker.as_deref(), tok) {
                on_token(tok);
            }
        };
        // the speculative step for this request (`verified::q4_spec_path`)
        let use_spec = crate::verified::q4_spec_path(
            crate::verified::spec_request_runs_drafter(
                self.spec_rt.as_ref().is_some_and(|s| s.on),
                params.non_speculative || params.host_picked(),
            ) && crate::circuit_breaker::fast_paths_kept(),
            params.temperature <= 0.0,
            params.logprobs.is_some(),
            params.force_tokens.is_some(),
        );
        let label = self.method_label(use_spec, params);
        self.live.begin_request(prompt_ids.len() as u64, &label, "");
        self.live.prefill_progress(0);
        let gen_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.generate_inner(prompt_ids, params, cancel, &mut watched, use_spec, label)
        }));
        let mut res = match gen_res {
            Ok(r) => r,
            Err(panic) => {
                let _ = self.record_drain("panic", self.dev.sync_all());
                if self.drain_failed {
                    self.preserve_resources_for_teardown();
                }
                // the taps end the request too (its watcher and tap), as every other exit does
                let _ = crate::circuit_breaker::settle(self.breaker.as_deref(), Err::<(), _>("panic".to_string()));
                let _ = insight::end_request(self, lane);
                self.breaker = None;
                self.live.end_request_with("error");
                std::panic::resume_unwind(panic);
            }
        };
        // a request its breaker ended fails with the breaker's reason; a failure it did not
        // cause is its fault event
        res = crate::circuit_breaker::settle(self.breaker.as_deref(), res);
        if let Err(te) = insight::end_request(self, lane) {
            res = res.and(Err(te));
        }
        self.breaker = None;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if res.is_ok() && self.direct_capture.is_some() {
            res = Err("Qwen4 capture requires a completed K=0 decode step after prefill".into());
        }
        if let Err(e) = res {
            // never leave a launch queued behind an error
            let drain_res = self.record_drain(&e, self.dev.sync_all());
            if self.drain_failed {
                self.preserve_resources_for_teardown();
            }
            res = Err(drain_res.err().unwrap_or(e));
        }
        if let Some(p) = &self.ple {
            p.log_stats();
        }
        self.live.end_request_with(match &res {
            Ok(r) if r.stopped_by_cancel => "cancelled",
            Ok(_) => "done",
            Err(_) => "error",
        });
        res
    }

    fn generate_inner(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
        use_spec: bool,
        label: String,
    ) -> Result<GenReport, String> {
        let pending_images = self.take_pending_images();
        if prompt_ids.is_empty() {
            return Err("prompt must contain at least 1 token".into());
        }
        if let Some(&bad) = prompt_ids
            .iter()
            .find(|&&id| id < 0 || (id as u64) >= self.vocab)
        {
            return Err(format!(
                "prompt token id {bad} is outside the vocabulary (0..{})",
                self.vocab
            ));
        }
        if let Some(&bad) = params
            .force_tokens
            .iter()
            .flatten()
            .find(|&&id| id < 0 || (id as u64) >= self.vocab)
        {
            return Err(format!(
                "forced token id {bad} is outside the vocabulary (0..{})",
                self.vocab
            ));
        }
        let mut budget =
            SequenceBudget::admit(prompt_ids.len() as u64, Some(params.max_new), self.max_ctx)
                .map_err(|e| format!("SequenceBudget rejected prompt/max_new: {e:?}"))?;
        let vis_prepared = self.vision_prepare(pending_images, prompt_ids)?;
        let mut eos_ids = self.spec.eos_token_ids.clone();
        for &id in &params.extra_eos_ids {
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }
        let breaker = self.breaker.clone();
        let is_cancelled = || {
            cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                || breaker.as_ref().is_some_and(|b| b.ended())
        };

        if let Some(p) = self.prof.as_mut() {
            p.begin_request();
        }
        self.reset_state()?;
        self.check = (0, 0);
        let mut ctx = self.ple.as_ref().map(|p| PleContext::new(&p.cfg));
        let t_prefill = Instant::now();
        let (vis_layout, vis_compile_ms, vis_cancelled) = self.vision_begin_request(
            vis_prepared,
            prompt_ids.len(),
            budget.max_new(),
            &is_cancelled,
        )?;
        if vis_cancelled {
            return Ok(GenReport {
                prompt_tokens: prompt_ids.len(),
                method: label,
                ttft_ms: t_prefill.elapsed().as_secs_f64() * 1000.0,
                ttft_recipe_ms: vis_compile_ms,
                stopped_by_cancel: true,
                ..GenReport::default()
            });
        }
        let (mut parity, tile_compile_ms, _prefill_launches, cancelled, r_last) =
            self.prefill(prompt_ids, &mut ctx, cancel, use_spec, vis_layout.as_ref())?;
        let compile_ms = vis_compile_ms + tile_compile_ms;
        let mut report = GenReport {
            prompt_tokens: prompt_ids.len(),
            method: label,
            ttft_recipe_ms: compile_ms,
            ..GenReport::default()
        };
        if cancelled {
            report.stopped_by_cancel = true;
            return Ok(report);
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(archive) = self.prefill_comparison.as_ref().and_then(|p| p.writer()) {
            if vis_layout.is_some() || use_spec {
                return Err("cannot export non-text or speculative prompt state".into());
            }
            archive
                .save(self, prompt_ids, parity, r_last)
                .map_err(|e| format!("save local prefill: {e}"))?;
        }
        let prompt_len = prompt_ids.len() as u64;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if matches!(&self.prefill_comparison, Some(direct::prefix::WavePrefill::Resume(_))) {
            report.method.push_str(" (restored prefill)");
            report.prefix_common = prompt_len;
            report.reused_tokens = prompt_len;
        }
        // the prompt's keys are in: the radar may summarise them
        insight::prefill_rows(self, insight::stream_lane(self), prompt_len);
        let mut forks = Vec::new();
        let mut picker = pick::Picker::begin(params, prompt_ids.len());
        // a request with no tokens to emit (max_new 0) stops after the prefill
        let first = match budget.remaining() {
            0 => None,
            _ => {
                let picked = self.pick(params, prompt_len - 1, &mut picker)?;
                Some(self.emit(params, 0, picked, &mut forks)?)
            }
        };
        let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let pf_ms = (ttft_ms - compile_ms).max(1e-9);
        report.ttft_ms = ttft_ms;
        report.prefill_tok_s = (prompt_len - report.reused_tokens) as f64 / (pf_ms / 1000.0);

        let mut generated = Vec::with_capacity(budget.max_new() as usize);
        let mut stopped_by_eos = false;
        if let Some(first) = first {
            budget.record_emitted(1);
            generated.push(first);
            self.live.first_token(Some(ttft_ms), 1);
            on_token(first);
            stopped_by_eos = params.stop_on_eos && eos_ids.contains(&first);
        }
        let mut stopped_by_cancel = false;

        let t_decode = Instant::now();
        // the K=0 loop below runs only after a first token (the budget is spent otherwise)
        let mut cur = first.unwrap_or_default();
        let mut steps = 0u64;
        let mut emitted_tokens = 0u64;
        if let Some(first) =
            first.filter(|_| use_spec && !stopped_by_eos && budget.remaining() > 0)
        {
            let run = self.decode_spec(
                prompt_len,
                first,
                parity,
                r_last,
                &mut ctx,
                &mut budget,
                &eos_ids,
                params,
                cancel,
                &mut |tok| {
                    generated.push(tok);
                    on_token(tok);
                },
            )?;
            steps = run.steps;
            emitted_tokens = generated.len() as u64 - 1;
            stopped_by_eos = run.stopped_by_eos;
            stopped_by_cancel = run.stopped_by_cancel;
            report.drafted = run.drafted;
            report.draft_accepted = run.accepted;
            // draft `i` is accepted in the steps that accepted more than `i` drafts, out of the
            // steps wide enough to verify it
            for i in 0..run.hist.len().saturating_sub(1) {
                let hits: u64 = run.hist.iter().skip(i + 1).sum();
                report.accept_per_pos.push(hits as f64 / run.tested[i].max(1) as f64);
            }
            if self.verbose {
                let method = self
                    .spec_rt
                    .as_ref()
                    .map_or("spec", Q4Spec::method_name);
                let ks = self.spec_rt.as_ref().map(Q4Spec::ks).unwrap_or_default();
                let used: Vec<String> = ks
                    .iter()
                    .zip(&run.width_steps)
                    .map(|(k, n)| format!("K={k} x{n}"))
                    .collect();
                eprintln!("[gaudium] qwen4 {method} widths: {}", used.join(", "));
            }
        }
        let fast_greedy_tok =
            (params.temperature <= 0.0 && params.logprobs.is_none() && !params.host_picked())
                .then(|| self.addrs.scratch("tokens"))
                .transpose()?;
        let dec_ids_addr = self.addrs.scratch("ids")?;
        let dec_cur_addr = self.addrs.scratch("cursor")?;
        let dec_ple_addrs: Vec<u64> = match &self.ple {
            Some(p) => p
                .tables
                .iter()
                .map(|(l, _)| self.addrs.scratch(&format!("L{l}_ple_emb")))
                .collect::<Result<_, _>>()?,
            None => Vec::new(),
        };
        let mut dec_xfers: Vec<(usize, usize, u64)> = Vec::with_capacity(2 + dec_ple_addrs.len());
        let decode_input = |gen: &Vec<i32>| prompt_len + gen.len() as u64 - 1;
        while !use_spec && !stopped_by_eos && budget.remaining() > 0 {
            if is_cancelled() {
                stopped_by_cancel = true;
                break;
            }
            let cursor = decode_input(&generated);
            // Stage H2D inputs at offset IO_ALIGN (leaving [0..4) reserved for enqueue_d2h_compute)
            // and enqueue them directly on the compute stream so no host DMA sync sits before launch.
            dec_xfers.clear();
            {
                let buf = self.stage_io.as_mut_slice();
                let mut off = IO_ALIGN;
                let id_dst = buf
                    .get_mut(off..off + 4)
                    .ok_or_else(|| "qwen4: step IO staging buffer too small for id".to_string())?;
                id_dst.copy_from_slice(&cur.to_le_bytes());
                dec_xfers.push((off, 4, dec_ids_addr));
                off += IO_ALIGN;
                let cur_dst = buf
                    .get_mut(off..off + 4)
                    .ok_or_else(|| "qwen4: step IO staging buffer too small for cursor".to_string())?;
                cur_dst.copy_from_slice(&(cursor as i32).to_le_bytes());
                dec_xfers.push((off, 4, dec_cur_addr));
                off += IO_ALIGN;
                if let (Some(p), Some(c)) = (&mut self.ple, ctx.as_mut()) {
                    let rows = p.prepare_rows(&[(&[cur], c)])?;
                    p.upload_rows(
                        &self.dev,
                        &mut self.stage_io,
                        off,
                        std::mem::take(&mut dec_xfers),
                        &rows,
                        &dec_ple_addrs,
                        1,
                    )?;
                    c.advance(&[cur]);
                } else {
                    self.dev
                        .enqueue_h2d_compute_batch(&self.stage_io, &dec_xfers)
                        .map_err(|e| format!("qwen4: enqueue decode inputs: {e}"))?;
                }
            }
            if let Some(p) = self.prof.as_mut() {
                p.before_launch(&self.dev, steps, false)?;
            }
            self.live.launch_begin_with(readout::step_key(1, false), || {
                readout::step(&self.spec, self.lmax, self.nch)
            });
            // [taps] counted before it is submitted
            let tap_launch = insight::launch(self, parity);
            self.launch_k0(parity)?;
            if let Some(tok_addr) = fast_greedy_tok {
                self.dev
                    .enqueue_d2h_compute(tok_addr, 4, &mut self.stage_io, 0)
                    .map_err(|e| format!("qwen4: enqueue token D2H: {e}"))?;
            }
            self.live.launch_submitted();
            self.sync()?;
            parity = next_parity(parity);
            steps += 1;
            // after a circuit breaker's nudge the host samples the row, hotter
            let nudges = self.breaker.as_ref().map_or(0, |b| b.nudges());
            let picked = if nudges > 0 {
                let mut p = params.clone();
                p.temperature = crate::circuit_breaker::nudged(p.temperature, 1.0, nudges).0;
                self.pick(&p, cursor, &mut picker)?
            } else if fast_greedy_tok.is_some() {
                let s = self.stage_io.as_slice();
                (i32::from_le_bytes([s[0], s[1], s[2], s[3]]), None)
            } else {
                self.pick(params, cursor, &mut picker)?
            };
            let next = self.emit(params, generated.len(), picked, &mut forks)?;
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            if let Some(capture) = self.direct_capture.take() {
                capture.save(self)?;
            }
            // step taps: this step's row
            insight::step(
                self,
                crate::engine::insight::Path::K0,
                tap_launch,
                1,
                cursor,
                cur,
                &[next],
                1,
            )?;
            budget.record_emitted(1);
            generated.push(next);
            self.live.step(1, 0, 0);
            on_token(next);
            emitted_tokens += 1;
            cur = next;
            if params.stop_on_eos && eos_ids.contains(&next) {
                stopped_by_eos = true;
            }
        }
        if let Some(p) = self.prof.as_mut() {
            p.end_phase(&self.dev, steps, false)?;
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        record_decode(&mut report, steps, emitted_tokens, decode_ms);
        report.stopped_by_eos = stopped_by_eos;
        report.stopped_by_cancel = stopped_by_cancel;
        report.generated_tokens = generated;
        report.forks = forks;
        (report.sample_check_rows, report.sample_check_mismatches) = self.check;
        if self.verbose {
            eprintln!(
                "[gaudium] qwen4 ({}): prompt {} tok, TTFT {:.1} ms ({:.1} tok/s, {:.1} ms compiling), decode {} tok in {} steps at {:.2} ms/step ({:.2} tok/step, {:.1} tok/s)",
                report.method,
                report.prompt_tokens,
                report.ttft_ms,
                report.prefill_tok_s,
                compile_ms,
                emitted_tokens,
                steps,
                report.ms_per_step,
                report.tokens_per_launch,
                report.decode_tok_s
            );
            if report.drafted > 0 {
                let method = self
                    .spec_rt
                    .as_ref()
                    .map_or("spec", Q4Spec::method_name);
                eprintln!(
                    "[gaudium] qwen4 {method}: accepted {}/{} drafts ({:.2} per step), P(accept | position) {:?}",
                    report.draft_accepted,
                    report.drafted,
                    report.draft_accepted as f64 / steps.max(1) as f64,
                    report
                        .accept_per_pos
                        .iter()
                        .map(|p| (p * 1000.0).round() / 1000.0)
                        .collect::<Vec<_>>()
                );
            }
        }
        Ok(report)
    }
}

impl GenEngine for Qwen4Engine {
    fn media_device_id(&self) -> Option<u32> {
        Some(self.dev.device_id())
    }

    fn decode_recipes(&self) -> Vec<super::DecodeRecipe> {
        Qwen4Engine::decode_recipes(self)
    }
    fn prepare_decode_recipe(
        &self,
        job: &super::DecodeRecipe,
    ) -> Result<super::PreparedDecodeRecipe, String> {
        Qwen4Engine::prepare_decode_recipe(self, job)
    }
    fn lanes(&self) -> usize {
        Qwen4Engine::lanes(self)
    }
    fn serve_lanes(&mut self, feed: &mut dyn super::LaneFeed) -> Result<(), String> {
        Qwen4Engine::serve_lanes(self, feed)
    }
    fn spec(&self) -> &ModelSpec {
        Qwen4Engine::spec(self)
    }
    fn max_ctx(&self) -> u64 {
        Qwen4Engine::max_ctx(self)
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        Qwen4Engine::hbm_bytes(self)
    }
    fn is_poisoned(&self) -> bool {
        Qwen4Engine::is_poisoned(self)
    }
    fn teardown_status(&self) -> Option<std::sync::Arc<std::sync::Mutex<Option<String>>>> {
        Qwen4Engine::teardown_status(self)
    }
    fn fp8_calibration(&self) -> Option<crate::engine::fp8_graph::ActCalibrator> {
        Qwen4Engine::fp8_calibration(self)
    }
    fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        Qwen4Engine::generate_cancellable(self, prompt_ids, params, cancel, on_token)
    }
    fn last_reset_ms(&self) -> f64 {
        self.last_reset_ms
    }
    fn live_profile(&self) -> Option<crate::live_report::ProfileHandle> {
        Some(self.live.profile_handle())
    }
    fn spec_info(&self) -> Option<crate::engine::shared::spec::SpecInfo> {
        let s = self.spec_rt.as_ref()?;
        Some(crate::engine::shared::spec::SpecInfo {
            method: s.method_name(),
            draft_k: s.ks(),
            // sampled requests decode at K = 0 (`verified::q4_spec_path`)
            samples: false,
            tree: None,
            drafter_matrix: Some(crate::synapse::ffi::SynDataType::Bf16),
        })
    }
    fn vision_spec(&self) -> Option<&crate::vision::VisionSpec> {
        Qwen4Engine::vision_spec(self)
    }
    fn set_request_images(
        &mut self,
        images: Vec<crate::vision::PreparedImage>,
    ) -> Result<(), String> {
        Qwen4Engine::set_request_images(self, images)
    }
    fn last_vision_report(&self) -> Option<crate::vision::VisionReport> {
        Qwen4Engine::last_vision_report(self).cloned()
    }
    fn read_vision_embeddings(&self) -> Result<Vec<u8>, String> {
        Qwen4Engine::read_vision_embeddings(self)
    }
    fn release_vision_embeddings(&mut self) {
        Qwen4Engine::release_vision_embeddings(self);
    }
    fn set_speculative(&mut self, on: bool) -> Result<(), String> {
        match self.spec_rt.as_mut() {
            Some(s) => {
                s.on = on;
                Ok(())
            }
            None => Err("Qwen4Engine was loaded without a drafter".into()),
        }
    }
}

// SAFETY: the engine exclusively owns its device, recipes and pinned buffers; it is moved to
// the serving thread as a whole and used from one thread at a time.
unsafe impl Send for Qwen4Engine {}

#[cfg(test)]
pub(in crate::engine) mod tests {
    #[test]
    fn next_parity_alternates() {
        assert!(super::next_parity(false));
        assert!(!super::next_parity(true));
    }

    use super::graphs::{
        build_q4_decode_step_graph, build_q4_spec_dflash2_step_graph,
        build_q4_spec_dflash2_step_graph_with, qwen4_required_elfs_with,
    };
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn sample_check_uses_the_first_maximum_and_rejects_bad_rows() {
        assert_eq!(sample_check_top(&[0x8000, 0]).unwrap().1, [0, 1]);
        let mut row = [0x3f80; 25];
        row[23] = 0x4000;
        row[24] = 0x4000;
        let (_, order) = sample_check_top(&row).unwrap();
        assert_eq!(order, [23, 24].into_iter().chain(0..18).collect::<Vec<_>>());
        for invalid in [0x7f80, 0xff80, 0x7fc1] {
            assert!(sample_check_top(&[0, invalid]).is_err());
        }
        assert!(sample_check_top(&[]).is_err());
    }

    #[test]
    fn decode_report_counts_only_steps_after_the_first_token() {
        for (steps, tokens) in [(0, 0), (95, 95), (32, 95)] {
            let mut report = GenReport {
                prompt_tokens: 1519,
                ..GenReport::default()
            };
            record_decode(&mut report, steps, tokens, 500.0);
            assert_eq!(report.launches, steps);
            assert_eq!(report.decode_tok_s, tokens as f64 * 2.0);
            assert_eq!(report.tokens_per_launch, tokens as f64 / steps.max(1) as f64);
            if steps == 0 {
                assert_eq!(report.ms_per_step, 0.0);
            } else {
                assert_eq!(report.ms_per_step, 500.0 / steps as f64);
            }
        }
    }

    #[test]
    fn forced_pick_keeps_the_engine_prediction_and_scores_the_emitted_id() {
        let tap = crate::logprobs::LogprobTap::new(2);
        let p = GenParams {
            force_tokens: Some(vec![1, 0]),
            logprobs: Some(tap.clone()),
            ..GenParams::default()
        };
        let row = [0x4000, 0x3f80, 0x0000];
        let mut forks = Vec::new();
        for i in 0..3 {
            let id = record_pick(&p, 3, i, 0, Some(&row), &mut forks, false);
            assert_eq!(id, i32::from(i == 0));
            let entry = tap.pop().unwrap();
            assert_eq!(entry.token, id);
            assert_eq!(entry.top[0].0, 0);
            assert_eq!(entry.logprob, entry.top[id as usize].1);
        }
        assert!(tap.pop().is_none());
        assert_eq!(forks.len(), 1);
        let f = &forks[0];
        assert_eq!((f.pos, f.engine_token, f.forced_token), (0, 0, 1));
        assert_eq!((f.engine_logit, f.forced_logit), (2., 1.));
    }

    /// `config.json` of the released 35B-A3B text geometry.
    pub(super) const SPEC_35B_JSON: &str = r#"{
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "model_type": "qwen4_moe",
          "tie_word_embeddings": false,
          "image_token_id": 248056,
          "video_token_id": 248057,
          "vision_start_token_id": 248053,
          "vision_end_token_id": 248054,
          "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048, "num_hidden_layers": 40,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "vocab_size": 248320, "rms_norm_eps": 1e-6, "eos_token_id": 248044,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "output_gate_type": "sigmoid",
            "hc_count": 4, "hc_lowrank": 256,
            "ple_layer_ids": [2], "ple_embed_dim": 2048, "ple_conv_kernel_size": 4,
            "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128,
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25,
                                "mrope_section": [11, 11, 10]}
          }
        }"#;

    /// The released 35B-A3B text geometry.
    pub(in crate::engine) fn spec_35b() -> ModelSpec {
        let cfg = SPEC_35B_JSON;
        let mut s = ModelSpec::from_config_json(cfg).unwrap();
        s.moe_routed = true;
        s.validate().unwrap();
        s
    }

    fn names(gb: &GraphBuilder) -> Vec<String> {
        gb.persistent_tensor_specs().into_iter().map(|s| s.0).collect()
    }

    /// The plan at a small context, with addresses `1, 2, 3, ...` in place of an arena.
    fn planned(tile: u64) -> (ModelSpec, Vec<usize>, Q4Plan, Addrs, GraphBuilder, TileGraphs) {
        let spec = spec_35b();
        let ple_layers = validated_ple_layers(&spec).unwrap();
        let (lmax, nch) = (KV_CHUNK, 1);
        let step = build_q4_decode_step_graph(&spec, lmax, nch, &[]);
        let head = build_q4_head_t1_graph(&spec, &[]);
        let tg = TileGraphs::build(
            &spec,
            tile,
            lmax,
            nch,
            nch.min(Q4_QSA_CHUNKED_MAX_CHUNKS),
            true,
            false,
            false,
            false,
            false,
            &[],
        );
        let plan = Q4Plan::build(&spec, &ple_layers, Some((&ple_layers, 2048)), tile, [&step, &head], &tg);
        let mut next = 0u64;
        let addrs = Addrs::assign(&plan, &mut |_, _| {
            next += 1;
            Ok(next)
        })
        .unwrap();
        (spec, ple_layers, plan, addrs, step, tg)
    }

    fn distinct(m: &BTreeMap<String, u64>) -> bool {
        m.values().collect::<BTreeSet<_>>().len() == m.len()
    }

    #[test]
    fn prefill_tiles_cover_every_length_widest_first() {
        for max in [1u64, 4, 16, 64] {
            for n in [1u64, 2, 3, 5, 7, 15, 31, 63, 64, 65, 100, 255, 1025] {
                let t = decompose_prefill_tiles(n, max).unwrap();
                assert_eq!(t.iter().sum::<u64>(), n, "n={n} max={max}");
                assert!(t.iter().all(|&w| Q4_TILE_LADDER.contains(&w) && w <= max));
                assert!(t.windows(2).all(|w| w[0] >= w[1]), "n={n}: {t:?}");
            }
        }
        assert_eq!(decompose_prefill_tiles(0, 64).unwrap(), Vec::<u64>::new());
        assert!(decompose_prefill_tiles(5, 0).is_err());
        // today's ladder: 100 rows run as 64 + 32 + 4
        assert_eq!(decompose_prefill_tiles(100, 64).unwrap(), vec![64, 32, 4]);
        assert_eq!(decompose_prefill_tiles(7, 64).unwrap(), vec![4, 1, 1, 1]);
    }

    /// The build's key set holds every `(tile width, active-chunk bucket)` the prefill launches,
    /// for every prompt length up to the context, with no drafter, the MTP head and a DFlash2
    /// block of position slack, and for each planned tile. Lanes run the same `prefill_begin` /
    /// `prefill_tile` of the one engine, so a lane count changes nothing here. And it holds
    /// nothing a prompt does not launch.
    #[test]
    fn build_cache_keys_are_every_key_a_prompt_launches() {
        let mtp = crate::core::qwen4::q4_mtp_slack_rows_checked(3).unwrap();
        for (max_ctx, tile) in [
            (KV_CHUNK, 2048u64),
            (KV_CHUNK, 64),
            (3 * KV_CHUNK, 512),
            (5 * KV_CHUNK, 2048),
            (12 * KV_CHUNK, 2048),
        ] {
            for slack in [0, mtp, 16] {
                let nch = q4_kv_rows(max_ctx, slack) / KV_CHUNK;
                let keys = q4_prefill_keys(max_ctx, tile, nch);
                let mut launched = BTreeSet::new();
                for n in 1..=max_ctx {
                    let mut pos = 0u64;
                    for t in decompose_prefill_tiles(n, tile).unwrap() {
                        let k = q4_tile_key(pos, t, nch);
                        assert!(keys.contains(&k), "ctx {max_ctx} tile {tile} slack {slack} n {n}: {k:?}");
                        launched.insert(k);
                        pos += t;
                    }
                }
                assert_eq!(keys, launched, "ctx {max_ctx} tile {tile} slack {slack}");
            }
        }
    }

    /// What the build used to miss: the full tile and the narrow tiles in the buckets between
    /// the first and the widest chunked one, and narrow tiles in each gathered bucket.
    #[test]
    fn build_cache_keys_reach_every_bucket_a_long_prompt_runs_in() {
        let max_ctx = 64 * KV_CHUNK;
        let nch = q4_kv_rows(max_ctx, 16) / KV_CHUNK;
        assert_eq!(nch, 65);
        let keys = q4_prefill_keys(max_ctx, 2048, nch);
        for bkt in [1, 2, 4, 8, nch] {
            assert!(keys.contains(&(2048, bkt)), "full tile C{bkt}");
            assert!(keys.contains(&(1, bkt)), "T1 C{bkt}");
        }
        assert!(keys.iter().all(|&(t, b)| t <= 2048 && [1, 2, 4, 8, nch].contains(&b)));
    }

    /// What protects the gathered-QSA workspace of a long prompt: every tile past the chunked
    /// limit is at most the planned tile, and its gathered sub-tile in the bucket it runs in is no
    /// wider than the planned graph's (the review of #329, item 5).
    #[test]
    fn every_long_prompt_tile_takes_sub_tiles_within_the_planned_graph() {
        let spec = spec_35b();
        let lmax = 524_288u64;
        let nch = lmax / KV_CHUNK;
        let plan_ctx = graphs::q4_active_ctx(nch, lmax);
        let chunked_limit = Q4_QSA_CHUNKED_MAX_CHUNKS * KV_CHUNK;
        for max_tile in [512u64, 1024, 2048] {
            let sub_plan = graphs::qsa_gather_subtile_rows(&spec, max_tile, plan_ctx, plan_ctx);
            for n in [chunked_limit + 1, 20_000, 65_536, 100_003, 253_952, 524_288] {
                let mut pos = 0u64;
                for t in decompose_prefill_tiles(n, max_tile).unwrap() {
                    assert!(t <= max_tile);
                    let end = pos + t;
                    let bkt = crate::verified::q4_qsa_active_chunks(end, KV_CHUNK, nch);
                    if bkt > Q4_QSA_CHUNKED_MAX_CHUNKS {
                        let act = graphs::q4_active_ctx(bkt, bkt * KV_CHUNK);
                        let sub = graphs::qsa_gather_subtile_rows(&spec, t, act, plan_ctx);
                        assert!(sub <= sub_plan, "n {n} tile {t} at {pos}: {sub} > {sub_plan}");
                    }
                    pos = end;
                }
                assert_eq!(pos, n);
            }
        }
    }

    /// A one-chunk prompt with MTP has two chunks of positions. Its cache
    /// entries must match the graphs that `ensure_tile` builds on demand.
    #[test]
    fn offcard_narrow_tiles_match_the_recipe_a_first_chunk_tail_launches() {
        let spec = spec_35b();
        let (max_ctx, lmax, nch) = (KV_CHUNK, 2 * KV_CHUNK, 2u64);
        let init = nch.min(Q4_QSA_CHUNKED_MAX_CHUNKS);
        let keys = q4_prefill_keys(max_ctx, Q4_MAX_PREFILL_TILE, nch);
        let first = 1;
        // every narrow tile of a one-chunk prompt runs in bucket 1 only
        assert!(keys.iter().filter(|k| k.0 < Q4_MAX_PREFILL_TILE).all(|k| k.1 == first));
        let tile = |t: u64, qsa_nch: u64| {
            TileGraphs::build_mode(
                &spec,
                t,
                lmax,
                nch,
                qsa_nch,
                true,
                false,
                true,
                false,
                false,
                true,
                &[],
            )
        };
        for &t in Q4_TILE_LADDER.iter().filter(|&&t| t < Q4_MAX_PREFILL_TILE) {
            let built = tile(t, first);
            for end in [t, KV_CHUNK] {
                let run = tile(t, crate::verified::q4_qsa_active_chunks(end, KV_CHUNK, nch));
                assert_eq!(
                    built.qsa.recipe_name(),
                    run.qsa.recipe_name(),
                    "T={t} end={end}"
                );
                assert_eq!(
                    built.qsa.fingerprint("1.24.2"),
                    run.qsa.fingerprint("1.24.2"),
                    "T={t} end={end}"
                );
            }
            // the load's initial bucket, which no prompt of this context runs a narrower tile at
            assert_ne!(
                built.qsa.recipe_name(),
                tile(t, init).qsa.recipe_name(),
                "T={t}"
            );
        }
        let name = |t: u64| tile(t, first).qsa.recipe_name().to_owned();
        assert_eq!(name(1), "g_q4_pf_qsa_qchk_T1_C1_mmew");
        assert_eq!(name(32), "g_q4_pf_qsa_qchk_T32_C1_mmew");
        assert_eq!(name(128), "g_q4_pf_qsa_qchk_T128_C1");
    }

    /// End of the step-input layout `upload_step_inputs_*` writes: each piece starts on an
    /// `IO_ALIGN` boundary after the previous one.
    fn stage_layout_end(pieces: &[usize]) -> usize {
        let mut off = 0usize;
        let mut end = 0usize;
        for &n in pieces {
            end = off + n;
            off = end.div_ceil(IO_ALIGN) * IO_ALIGN;
        }
        end
    }

    #[test]
    fn stage_io_holds_a_full_tile_for_every_ple_layer() {
        let rows = Q4_LADDER_MAX as usize;
        for layers in 0..=4usize {
            for dim in [0usize, 7, 256, 2048, 4097] {
                let bytes = crate::verified::q4_stage_io_bytes(
                    Q4_LADDER_MAX,
                    layers as u64,
                    dim as u64 * 2,
                    STAGE_IO_SMALL_PIECES,
                    IO_ALIGN as u64,
                    STAGE_IO_FLOOR_BYTES,
                );
                // the widest prefill step: IDs, cursor, drafter cursor, MTP IDs, then PLE rows
                let mut pieces = vec![rows * 4, 4, 4, rows * 4];
                pieces.extend(std::iter::repeat(rows * dim * 2).take(layers));
                let end = stage_layout_end(&pieces);
                assert!(end as u64 <= bytes, "layers={layers} dim={dim}: {end} > {bytes}");
                assert!(STAGE_IO_FLOOR_BYTES <= bytes);
            }
        }
        // today's sizing for the released 35B-A3B (one PLE layer of 2048 BF16 values)
        assert_eq!(
            crate::verified::q4_stage_io_bytes(2048, 1, 4096, 4, 256, STAGE_IO_FLOOR_BYTES),
            8 * 1024 * 1024 + 4 * (2048 * 4 + 256) + (2048 * 4096 + 256)
        );
    }

    #[test]
    fn ladder_tile_rounds_down_into_the_ladder() {
        assert_eq!(ladder_tile(0), Q4_MAX_PREFILL_TILE);
        assert_eq!(ladder_tile(3), 1);
        assert_eq!(ladder_tile(48), 32);
        assert_eq!(ladder_tile(512), 512);
        assert_eq!(ladder_tile(4096), Q4_LADDER_MAX);
    }

    #[test]
    fn buffer_names_classify() {
        assert_eq!(classify("L3_kcache"), BufKind::Kv);
        assert_eq!(classify("L3_ibcache"), BufKind::Kv);
        assert_eq!(classify("L0_W_qkvz"), BufKind::Weight);
        assert_eq!(classify("L0_EW12"), BufKind::Weight);
        assert_eq!(classify("rope_c"), BufKind::Weight);
        assert_eq!(classify("L0_cs_in"), BufKind::Pair { pair: "L0_cs".into(), side: 0 });
        assert_eq!(classify("L0_S_out"), BufKind::Pair { pair: "L0_S".into(), side: 1 });
        assert_eq!(classify("L1_ps_out"), BufKind::Pair { pair: "L1_ps".into(), side: 1 });
        assert_eq!(classify("L0_cs_ckpt"), BufKind::Ckpt);
        assert_eq!(classify("L1_ps_ck"), BufKind::Ckpt);
        assert_eq!(classify("L1_ple_emb"), BufKind::Scratch);
        assert_eq!(classify("logits"), BufKind::Scratch);
    }

    /// Every decode-step tensor has a buffer at both parities, no launch binds one buffer twice,
    /// and the two parities swap each state pair.
    #[test]
    fn decode_step_binds_both_parities() {
        let (spec, _, _, addrs, step, _) = planned(64);
        let n = names(&step);
        let m0 = addrs.model_names("step", n.iter().map(String::as_str), false).unwrap();
        let m1 = addrs.model_names("step", n.iter().map(String::as_str), true).unwrap();
        assert!(distinct(&m0) && distinct(&m1));
        for l in (0..spec.n_layers as usize).filter(|&l| !spec.is_full_attention_layer(l)) {
            for (i, o) in [("cs_in", "cs_out"), ("S_in", "S_out")] {
                let (i, o) = (format!("L{l}_{i}"), format!("L{l}_{o}"));
                assert_eq!(m0[&i], m1[&o]);
                assert_eq!(m0[&o], m1[&i]);
                assert_ne!(m0[&i], m0[&o]);
            }
        }
        assert_eq!(m0["L1_ps_in"], m1["L1_ps_out"]);
    }

    /// A prefill layer launch binds layer `l`'s own weights, caches and state: the buffers the
    /// decode step binds under `L<l>_` at the same parity.
    #[test]
    fn prefill_layer_launches_bind_the_decode_buffers() {
        let (spec, ple_layers, _, addrs, step, tg) = planned(64);
        let sn = names(&step);
        let fixed = [("R_in", 9_000_001u64), ("R_out", 9_000_002u64), ("ple_emb", 9_000_003u64)];
        for parity in [false, true] {
            let dec = addrs.model_names("step", sn.iter().map(String::as_str), parity).unwrap();
            for l in 0..spec.n_layers as usize {
                let mut recipes = vec![if spec.is_full_attention_layer(l) { &tg.qsa } else { &tg.gdn }];
                if ple_layers.contains(&l) {
                    recipes.push(tg.ple.as_ref().unwrap());
                }
                for gb in recipes {
                    let n = names(gb);
                    let m = addrs
                        .layer_names("pf", n.iter().map(String::as_str), l, parity, &fixed)
                        .unwrap();
                    assert!(distinct(&m), "layer {l}: a buffer bound twice");
                    for (name, a) in &m {
                        if let Some(sfx) = name.strip_prefix("L_") {
                            let per = format!("L{l}_{sfx}");
                            if let Some(&d) = dec.get(&per) {
                                assert_eq!(*a, d, "layer {l} parity {parity}: {name}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// Every weight the graphs bind is one the packer uploads: none is left in zero-filled
    /// scratch (the final mixer's projections once were, which halved every logit).
    #[test]
    fn no_weight_is_planned_as_scratch() {
        for tile in [1, 64] {
            let (_, _, plan, ..) = planned(tile);
            plan.check_scratch_names().unwrap();
            for n in ["F_hc_norm_w", "F_hc_W_dn", "F_hc_W_up", "W_lm"] {
                assert!(plan.weights.contains_key(n), "{n} is not planned as a weight");
            }
        }
        assert!(weight_named("F_hc_W_dn") && weight_named("L3_ahc_W_inj"));
        assert!(weight_named("F_hc_norm_w") && weight_named("L0_ple_nk_w"));
        for n in ["R_in", "L1_ple_emb", "logits", "L3_rw", "L3_mlp_r", "x0"] {
            assert!(!weight_named(n), "{n}");
        }
        let mut p = Q4Plan::default();
        p.scratch.insert("F_hc_W_bogus".into(), 2);
        assert!(p.check_scratch_names().is_err());
    }

    /// The released DFlash2 drafter's config (its geometry; no weights are read).
    pub(super) fn drafter_cfg() -> dflash2::DFlash2Cfg {
        dflash2::DFlash2Cfg::from_json(
            r#"{
          "architectures": ["DFlash2DraftModel"], "is_causal": true,
          "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5,
          "intermediate_size": 6144, "num_attention_heads": 16, "num_key_value_heads": 2,
          "head_dim": 128, "rms_norm_eps": 1e-06, "sliding_window": 2048,
          "use_sliding_window": true,
          "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                          "sliding_attention", "sliding_attention"],
          "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
          "dflash_config": {
            "block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35], "mask_token_id": 248077,
            "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256,
            "selector_top_k": 16
          }
        }"#,
        )
        .unwrap()
    }

    /// The plan with the drafter: the tile, the K = 0 recipes, the speculative step and the
    /// drafter's own recipes, with addresses `1, 2, 3, ...`.
    fn planned_spec() -> (ModelSpec, dflash2::DFlash2Cfg, Q4Plan, Addrs, [GraphBuilder; 4], TileGraphs) {
        let spec = spec_35b();
        let dc = drafter_cfg();
        dc.check_target(&spec).unwrap();
        let ple_layers = validated_ple_layers(&spec).unwrap();
        let tile = 64;
        let lmax = crate::verified::align_up(crate::verified::q4_spec_rows(KV_CHUNK, dc.block), KV_CHUNK);
        let nch = lmax / KV_CHUNK;
        let step = build_q4_decode_step_graph(&spec, lmax, nch, &[]);
        let head = build_q4_head_t1_graph(&spec, &[]);
        let tg = TileGraphs::build(
            &spec,
            tile,
            lmax,
            nch,
            nch.min(Q4_QSA_CHUNKED_MAX_CHUNKS),
            true,
            true,
            false,
            false,
            false,
            &[],
        );
        let mut plan =
            Q4Plan::build(&spec, &ple_layers, Some((&ple_layers, 2048)), tile, [&step, &head], &tg);
        let sg = build_q4_spec_dflash2_step_graph(&spec, &dc, lmax, nch, dc.block, dc.block, &[]);
        let b0 = dflash2::build_block0_graph(&spec, &dc, lmax, &[]);
        let ctx = dflash2::build_ctx_graph(&spec, &dc, tile, lmax, &[]);
        plan.add_step_graph(&sg);
        plan.add_model_graph(&b0);
        plan.add_model_graph(&ctx);
        let mut next = 0u64;
        let addrs = Addrs::assign(&plan, &mut |_, _| {
            next += 1;
            Ok(next)
        })
        .unwrap();
        (spec, dc, plan, addrs, [sg, b0, ctx, step], tg)
    }

    /// The speculative step binds every tensor at both parities, no buffer twice. It reads the
    /// state side the other parity writes its checkpoints to (the next step resumes from them),
    /// and its unread final-row state goes to the one-row buffer, not into a state pair.
    #[test]
    fn spec_step_binds_both_parities() {
        let (spec, _, plan, addrs, [sg, ..], _) = planned_spec();
        let n = names(&sg);
        let m0 = addrs.step_names("spec", n.iter().map(String::as_str), false).unwrap();
        let m1 = addrs.step_names("spec", n.iter().map(String::as_str), true).unwrap();
        assert!(distinct(&m0) && distinct(&m1));
        let pair_bufs: BTreeSet<u64> = addrs.pairs.values().flatten().copied().collect();
        for l in (0..spec.n_layers as usize).filter(|&l| !spec.is_full_attention_layer(l)) {
            for (i, ck, o) in [("S_in", "S_ckpt", "S_out"), ("cs_in", "cs_ckpt", "cs_out")] {
                let (i, ck, o) = (format!("L{l}_{i}"), format!("L{l}_{ck}"), format!("L{l}_{o}"));
                assert_eq!(m0[&ck], m1[&i], "layer {l}: {ck}");
                assert_eq!(m1[&ck], m0[&i], "layer {l}: {ck}");
                assert_eq!(m0[&o], addrs.ckpts[&ck]);
                assert!(!pair_bufs.contains(&m0[&o]));
            }
        }
        assert_eq!(m0["L1_ps_ck"], m1["L1_ps_in"]);
        assert_eq!(m0["L1_ps_out"], addrs.ckpts["L1_ps_ck"]);
        // the pair buffers hold one checkpoint per step row
        let s_row = 64 * 256 * spec.gdn_v_heads * 4;
        assert!(plan.pairs["L0_S"] >= s_row * 8);
        assert!(plan.ckpts["L0_S_ckpt"] >= s_row);
    }

    /// The `K = 0` step and the prefill still bind state at slot 0 of the same pairs.
    #[test]
    fn spec_plan_keeps_the_k0_bindings() {
        let (_, _, _, addrs, [sg, _, _, step], _) = planned_spec();
        let sn = names(&step);
        let gn = names(&sg);
        for parity in [false, true] {
            let k0 = addrs.model_names("step", sn.iter().map(String::as_str), parity).unwrap();
            let sp = addrs.step_names("spec", gn.iter().map(String::as_str), parity).unwrap();
            assert!(distinct(&k0));
            assert_eq!(k0["L0_S_in"], sp["L0_S_in"]);
            assert_eq!(k0["L0_S_out"], sp["L0_S_ckpt"]);
            assert_eq!(k0["L0_S_ckpt"], sp["L0_S_out"]);
        }
    }

    /// Every tensor of the drafter's recipes and of the tap recipe has a buffer; the drafter's
    /// weights and the chain tables are planned as weights (uploaded beside the packer), its
    /// context caches as caches.
    #[test]
    fn drafter_recipes_bind_from_the_pool() {
        let (_, dc, plan, addrs, [_, b0, ctx, _], tg) = planned_spec();
        let pool = addrs.pool();
        for gb in [&b0, &ctx] {
            for n in names(gb) {
                assert!(pool.contains_key(&n), "{}: no buffer for {n}", gb.recipe_name());
            }
        }
        let tap = tg.tap.as_ref().unwrap();
        let fixed = [("R_in", 9_000_001u64), ("tap_out", 9_000_002u64)];
        let n = names(tap);
        addrs.layer_names("tap", n.iter().map(String::as_str), 0, false, &fixed).unwrap();
        for i in 0..dc.taps.len() {
            assert!(plan.scratch[&format!("df_tap{i}")] >= 2048 * 64 * 2);
        }
        assert!(plan.weights.contains_key("df_W_fc") && plan.weights.contains_key("D0_W_q"));
        assert!(plan.weights.contains_key("sp_depth") && plan.weights.contains_key("sp_parent"));
        assert!(plan.kv.contains_key("D0_kcache"));
        assert!(plan.weights.keys().filter(|n| !is_drafter_table(n)).all(|n| is_q4_weight_or_table(n)));
        plan.check_scratch_names().unwrap();
        // the depth table covers the context pass's tile
        assert!(plan.weights["sp_depth"] >= 64 * 4);
    }

    #[test]
    fn chain_tables_count_rows() {
        let d: Vec<i32> = chain_table("sp_depth", 16).as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect();
        let p: Vec<i32> = chain_table("sp_parent", 16).as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect();
        assert_eq!(d, vec![0, 1, 2, 3]);
        assert_eq!(p, vec![-1, 0, 1, 2]);
        assert_eq!(classify("D3_kcache"), BufKind::Kv);
        assert_eq!(classify("rope128_c"), BufKind::Weight);
        assert_eq!(classify("df_tap0"), BufKind::Scratch);
        assert_eq!(classify_step("L0_S_ckpt"), (BufKind::Pair { pair: "L0_S".into(), side: 1 }, "L0_S_ckpt".into()));
        assert_eq!(classify_step("L1_ps_out"), (BufKind::Ckpt, "L1_ps_ck".into()));
        assert_eq!(classify_step("L0_S_in"), (classify("L0_S_in"), "L0_S_in".into()));
    }

    /// The planned positions hold the rows the last step writes past the served context.
    #[test]
    fn spec_positions_cover_the_last_step() {
        for m in [KV_CHUNK, 4 * KV_CHUNK, 131_072] {
            let lmax = crate::verified::align_up(crate::verified::q4_spec_rows(m, 8), KV_CHUNK);
            assert!(lmax >= m - 1 + 8 && lmax.is_multiple_of(KV_CHUNK));
            assert_eq!(crate::verified::q4_spec_rows(m, 0), m);
        }
        assert!(crate::verified::q4_spec_path(true, true, false, false));
        assert!(!crate::verified::q4_spec_path(true, false, false, false));
        assert!(!crate::verified::q4_spec_path(false, true, false, false));
        assert!(crate::verified::q4_slot_ok(7, 8) && !crate::verified::q4_slot_ok(8, 8));
    }

    /// The block selection ranks the index blocks its tie bitmap has a bit for: the model's
    /// native 1,048,576 positions fit with and without the drafter's rows, the limit itself is
    /// exact, and a partial last block counts.
    #[test]
    fn qsa_block_limit_covers_the_native_context() {
        let fit = |p| crate::verified::q4_qsa_blocks_fit(p, QSA_KERNEL_GROUP, QSA_SELECT_MAX_BLOCKS);
        assert!(fit(QSA_SELECT_MAX_BLOCKS * QSA_KERNEL_GROUP));
        assert!(!fit(QSA_SELECT_MAX_BLOCKS * QSA_KERNEL_GROUP + 1));
        // the load's order: --max-ctx rounded up to chunks, the drafter's rows added, rounded up
        let positions = |max_ctx: u64, block: u64| {
            let m = crate::verified::align_up(max_ctx, KV_CHUNK);
            crate::verified::align_up(crate::verified::q4_spec_rows(m, block), KV_CHUNK)
        };
        for ctx in [262_144, 524_288, 1_048_576] {
            assert!(fit(positions(ctx, 0)) && fit(positions(ctx, 8)));
        }
        assert_eq!(positions(1_048_576, 8), 1_052_672);
        // past the kernel's limit a plan is refused, with or without the drafter's rows
        let top = QSA_SELECT_MAX_BLOCKS * QSA_KERNEL_GROUP;
        assert!(fit(positions(top, 0)) && !fit(positions(top, 8)));
        assert!(!fit(positions(top + 1, 0)));
    }

    /// The start check holds the smallest plan against the card's usable HBM: it passes at the
    /// plan's own size, refuses one byte below with the figures, counts every lane, and passes
    /// whatever the load's own fit check accepts.
    #[test]
    fn launch_verdict_refuses_only_what_no_load_fits() {
        use crate::engine::LaunchCheck;
        let (_spec, dc, plan, _addrs, _gbs, _tg) = planned_spec();
        let lmax = crate::verified::align_up(crate::verified::q4_spec_rows(KV_CHUNK, dc.block), KV_CHUNK);
        let ws = planned_bytes(MIN_SHARED_WORKSPACE_BYTES).unwrap();
        // one lane: the minimum is the ledger of a load with the smallest workspace
        let total1 = plan.load_ledger(ws, None).unwrap().ledger.total_bytes();
        let (tkv, dkv) = plan.kv_split_bytes().unwrap();
        let per_lane = tkv + dkv + plan.state_bytes().unwrap();
        let shared = total1 - per_lane;
        let run = |n: u64, usable: u64| {
            launch_verdict(&plan, None, n, KV_CHUNK, lmax, dc.block, usable + HBM_HEADROOM_BYTES, 0, 0, 0).unwrap()
        };
        // a workspace read from cached recipes replaces the smallest one when it is larger
        let run_ws = |usable: u64, ws_cached: u64| {
            launch_verdict(&plan, None, 1, KV_CHUNK, lmax, dc.block, usable + HBM_HEADROOM_BYTES, ws_cached, 0, 0)
                .unwrap()
        };
        let big = 2 * MIN_SHARED_WORKSPACE_BYTES;
        let total_big = plan.load_ledger(planned_bytes(big).unwrap(), None).unwrap().ledger.total_bytes();
        assert!(total_big > total1);
        assert!(matches!(run_ws(total_big, big), LaunchCheck::Passed(_)));
        let LaunchCheck::Refused(why) = run_ws(total_big - 1, big) else {
            panic!("a card one byte short of the cached workspace's plan passed")
        };
        assert!(why.contains("(cached recipes)") && why.contains("(1 bytes)"), "{why}");
        assert!(matches!(run_ws(total1, MIN_SHARED_WORKSPACE_BYTES / 2), LaunchCheck::Passed(_)));
        assert!(matches!(run(1, total1), LaunchCheck::Passed(_)));
        let LaunchCheck::Refused(why) = run(1, total1 - 1) else {
            panic!("a card one byte short passed")
        };
        assert!(why.contains("short by at least") && why.contains("(1 bytes)"), "{why}");
        let refusal = launch_verdict(&plan, None, 1, KV_CHUNK, lmax, dc.block, total1 + (1 << 30) - 1, 0, 1 << 30, 0).unwrap();
        assert!(matches!(refusal, LaunchCheck::Refused(ref why) if why.contains("PLE 1.000")));
        // nothing is kept beside a PLE plan but the parking slots (none here): it fits to the byte
        assert!(matches!(
            launch_verdict(&plan, None, 1, KV_CHUNK, lmax, dc.block, total1 + (1 << 30), 0, 1 << 30, 0).unwrap(),
            LaunchCheck::Passed(_)
        ));
        // every lane is counted
        assert!(matches!(run(2, total1 + per_lane), LaunchCheck::Passed(_)));
        assert!(matches!(run(2, total1 + per_lane - 1), LaunchCheck::Refused(_)));
        // a load adds lane buffers and a larger workspace and is given less than the whole card:
        // whenever its check passes, the start check passed
        for (n, extra, free) in [(1, 0, total1), (2, 5 << 20, total1 + per_lane + (5 << 20)), (3, 1 << 30, u64::MAX / 2)] {
            assert!(crate::core::qwen4::lane_plan_fits(n, per_lane, shared + extra, free));
            assert!(matches!(run(n, free), LaunchCheck::Passed(_)));
        }
        // a card smaller than the shared part names no context
        let LaunchCheck::Refused(why) = run(1, shared - 1) else { panic!("passed") };
        assert!(why.contains("the weights alone do not fit"), "{why}");
        // a refusal names a context in whole chunks that the lanes' share of the card holds
        let LaunchCheck::Refused(why) = run(4, shared + 2 * per_lane) else { panic!("passed") };
        assert!(why.contains("no context fits 4 lanes"), "{why}");
    }

    /// The start check refuses a context past the block selection's limit before it reads
    /// anything but the model's description, and passes the native context with and without
    /// the drafter's rows.
    #[test]
    fn launch_check_refuses_a_context_past_the_block_limit() {
        use crate::engine::LaunchCheck;
        let dir = std::env::temp_dir().join(format!("gaudium-q4-launch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), SPEC_35B_JSON).unwrap();
        let mut cfg = EngineConfig::new(dir.clone(), std::path::PathBuf::from("/kernels"));
        cfg.max_ctx = 1_048_576;
        let LaunchCheck::Passed(line) = Qwen4Engine::launch_check(&cfg, None).unwrap() else {
            panic!("the native context was refused")
        };
        assert!(line.contains("1048576"), "{line}");
        let top = QSA_SELECT_MAX_BLOCKS * QSA_KERNEL_GROUP;
        cfg.max_ctx = top;
        assert!(matches!(Qwen4Engine::launch_check(&cfg, None).unwrap(), LaunchCheck::Passed(_)));
        cfg.max_ctx = top + 1;
        let LaunchCheck::Refused(why) = Qwen4Engine::launch_check(&cfg, None).unwrap() else {
            panic!("a context past the block limit passed")
        };
        assert!(why.contains(&format!("ranks at most {QSA_SELECT_MAX_BLOCKS}")), "{why}");
        assert!(why.contains(&format!("use --max-ctx {top} or less")), "{why}");
        // the load refuses the same plan with the same words
        assert_eq!(Qwen4Engine::build_cache(&cfg).unwrap_err(), why);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The engine's block limit is the one the kernel and its glue are built with.
    #[test]
    fn qsa_block_limit_matches_the_kernel_sources() {
        use graphs::{QSA_SELECT_BLOCKS_PER_VECTOR as PER, QSA_SELECT_VLM_VECTORS as NVV};
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../kernels");
        let kernel = std::fs::read_to_string(root.join("tpc/qsa_select_gaudi2.c")).unwrap();
        assert!(kernel.contains(&format!("#define NVV {NVV}\n")));
        assert!(kernel.contains(&format!("NVV * {PER} = {QSA_SELECT_MAX_BLOCKS} blocks")));
        let glue = std::fs::read_to_string(root.join("glue/gdn_glue.cpp")).unwrap();
        assert!(glue.contains(&format!("QSA_SELECT_MAX_BLOCKS = {NVV} * {PER};")));
    }

    /// The dashboard's byte models: a `K = 0` step reads the active experts, not the whole
    /// checkpoint, a speculative step reads more of them the more rows it verifies, and a
    /// prefill tile counts every launch it makes.
    #[test]
    fn byte_models_charge_the_selected_experts() {
        use crate::live_profile::Kind;
        let spec = spec_35b();
        let dc = drafter_cfg();
        let (lmax, nch) = (2 * KV_CHUNK, 2);
        let k0 = readout::step(&spec, lmax, nch).by_kind(Kind::Weight as usize);
        let sp2 = readout::spec_step(&spec, &dc, 2, lmax, nch).by_kind(Kind::Weight as usize);
        let sp = readout::spec_step(&spec, &dc, dc.block, lmax, nch).by_kind(Kind::Weight as usize);
        // 35B parameters in BF16 are ~70 GB; the active ones and the head a few GB
        assert!(k0 > 2e9 && k0 < 15e9, "K=0 step weights {k0}");
        assert!(sp2 > k0 && sp > sp2, "spec step weights {sp} / {sp2} vs {k0}");
        let ple = validated_ple_layers(&spec).unwrap();
        let tile = readout::prefill_tile(&spec, &ple, 64, lmax, nch, Some(&dc), false);
        assert!(tile.total() > k0);
        assert_eq!(
            readout::tile_launches(&spec, &ple, Some(&dc), false),
            2 + spec.n_layers + ple.len() as u64 + dc.taps.len() as u64 + 1
        );
        assert_ne!(readout::tile_key(64, 2, true), readout::tile_key(64, 2, false));
        assert_ne!(readout::tile_key(64, 2, false), readout::tile_key(64, 3, false));
        assert_ne!(readout::tile_key(2048, 1, false), readout::tile_key(1024, 2, false));
        let keys = [(1, false), (2, true), (4, true), (8, true)].map(|(r, s)| readout::step_key(r, s));
        assert!(keys.iter().enumerate().all(|(i, k)| !keys[..i].contains(k)));
    }

    /// The prefill tile byte model: the generic `L_` tensors of the per-layer recipes are classed
    /// by kind (weights dominate), and past the chunked attention limit the block gather reads
    /// the selected cache rows, not the whole cache, so a 4x longer context adds little.
    #[test]
    fn prefill_tile_byte_model_splits_kinds_and_reads_the_gathered_rows() {
        use crate::live_profile::Kind;
        let spec = spec_35b();
        let ple = validated_ple_layers(&spec).unwrap();
        let lmax = 256 * KV_CHUNK;
        let tile = |t, nch| readout::prefill_tile(&spec, &ple, t, lmax, nch, None, false);
        let kind = |tr: &crate::live_profile::Traffic, k: Kind| tr.by_kind(k as usize);
        let a = tile(64, 32);
        let w = kind(&a, Kind::Weight);
        // 64 rows x 8 of 256 experts read most of the ~66 GB of experts, never more
        assert!(w > 0.9 * a.total() && w > 50e9 && w < 72e9, "weights {w} of {}", a.total());
        assert!(kind(&a, Kind::Kv) > 0.0 && kind(&a, Kind::State) > 0.0);
        let b = tile(64, 128);
        assert!(kind(&b, Kind::Kv) < 1.25 * kind(&a, Kind::Kv), "{} vs {}", kind(&b, Kind::Kv), kind(&a, Kind::Kv));
        // ten layers of a 128-chunk cache would be ~21 GB
        assert!(kind(&b, Kind::Kv) < 5e9);
        // a 2048-row tile reads every expert once
        let wide = tile(2048, 4);
        assert!(kind(&wide, Kind::Weight) > w);
    }

    /// A checkpoint the kernels compute differently, and options the engine does not run yet,
    /// are refused before the card is touched.
    #[test]
    fn unsupported_checkpoints_and_options_are_refused() {
        let spec = spec_35b();
        assert!(check_kernels(&spec).is_ok());
        let mut unnormalised = spec.clone();
        unnormalised.norm_topk_prob = false;
        assert!(check_kernels(&unnormalised).unwrap_err().contains("norm_topk_prob"));
        let mut eps5 = spec.clone();
        eps5.rms_eps = 1e-5;
        assert!(check_kernels(&eps5).unwrap_err().contains("rms_norm_eps"));
        let mut ratio8 = spec.clone();
        ratio8.qwen4.as_mut().unwrap().indexer_compress_ratio = 8;
        assert!(check_kernels(&ratio8).is_err());
        let mut dil2 = spec.clone();
        dil2.qwen4.as_mut().unwrap().ngram_size = 2;
        assert!(check_kernels(&dil2).unwrap_err().contains("dilation 2"));
        let mut taps5 = spec.clone();
        taps5.qwen4.as_mut().unwrap().ple_conv_kernel_size = 5;
        assert!(check_kernels(&taps5).unwrap_err().contains("5 taps"));
        let mut no_ple = dil2.clone();
        no_ple.qwen4.as_mut().unwrap().ple_layer_ids.clear();
        assert!(check_kernels(&no_ple).is_ok());
        assert_eq!(graphs::ple_state_rows(), 9);

        let base = || EngineConfig::new("model".into(), "kernels".into());
        assert!(check_options(&base()).is_ok());
        let capped = EngineConfig {
            moe_cache_mb: 4096,
            ..base()
        };
        assert!(check_options(&capped).unwrap_err().contains("--moe-cache-mb"));
        let lanes = EngineConfig { lanes: 2, ..base() };
        assert!(check_options(&lanes).is_ok());
        let mut cal_lanes = lanes.clone();
        cal_lanes.fp8_calibrate = true;
        assert!(check_options(&cal_lanes).is_err());
        assert_eq!(served_lanes(&cal_lanes), 1);

        let mut optout_lanes = lanes;
        optout_lanes.moe_lanes = false;
        assert!(check_options(&optout_lanes).is_err());
        assert_eq!(served_lanes(&optout_lanes), 1);
        let optout_single = EngineConfig {
            moe_lanes: false,
            ..base()
        };
        assert!(check_options(&optout_single).is_ok());
        assert_eq!(served_lanes(&optout_single), 1);
    }

    /// Today's gather width: `4 * nblk + 4` slots rounded up to 128. The laws bound it from below
    /// and keep it 128-aligned; how much padding it adds is tuning, so it is pinned here.
    #[test]
    fn qsa_gather_slots_pad_to_128() {
        let slots = crate::core::qwen4::qsa_gather_slots_checked;
        assert_eq!(slots(0), Some(128));
        assert_eq!(slots(31), Some(128));
        assert_eq!(slots(32), Some(256));
        assert_eq!(slots(511), Some(2048));
        assert_eq!(slots(512), Some(2176));
    }

    /// The verify widths: the default set within the block, `--draft-k` sorted and deduplicated,
    /// and a width with no draft or past the block refused.
    #[test]
    fn spec_widths_stay_within_the_block() {
        assert_eq!(spec_widths(&[], 8).unwrap(), vec![1, 3, 7]);
        assert_eq!(spec_widths(&[], 4).unwrap(), vec![1, 3]);
        assert_eq!(spec_widths(&[], 2).unwrap(), vec![1]);
        assert_eq!(spec_widths(&[7], 8).unwrap(), vec![7]);
        assert_eq!(spec_widths(&[3, 1, 3], 8).unwrap(), vec![1, 3]);
        assert!(spec_widths(&[8], 8).is_err());
        assert!(spec_widths(&[0, 3], 8).is_err());
        assert!(spec_widths(&[], 1).is_err());
    }

    #[test]
    fn wave_dflash_defaults_fit_every_active_lane_and_the_block() {
        for lanes in 1..=crate::engine::MAX_LANES as usize {
            for block in [2, 4, 8, 16] {
                for (fp8, buckets) in [(false, false), (true, true), (false, true)] {
                    let mut ks = spec_widths(&[], block).unwrap();
                    fit_wave_defaults(&mut ks, lanes, fp8, buckets);
                    let mut expected = spec_widths(&[], block).unwrap();
                    if buckets && !fp8 && lanes > 8 {
                        expected.retain(|&k| k != 7);
                    }
                    assert_eq!(ks, expected, "block {block}, lanes {lanes}, FP8 {fp8}");
                    if buckets {
                        let mut spec = spec_35b();
                        spec.fp8_weights = fp8;
                        let rows = lanes as u64 * (*ks.last().unwrap() + 1);
                        assert!(rows <= wave_row_limit(fp8));
                        assert!(mme_moe::mme_wave_model_eligible(&spec, true, false, rows));
                        assert!(mme_moe::wave_geometry(spec.experts_per_tok, rows, spec.n_experts).is_some());
                    }
                }
            }
        }
        for invalid in [0, usize::MAX] {
            let mut ks = Q4_DEFAULT_WIDTHS.to_vec();
            fit_wave_defaults(&mut ks, invalid, false, true);
            assert!(ks.is_empty());
        }
    }

    #[test]
    fn ple_residency_leaves_host_cache_room_and_requires_known_limits() {
        let g = 1u64 << 30;
        let mut memory = crate::hostmem::HostMemory::of_host(16 * g);
        assert_eq!(ple_storage::ram_available(&memory, None), 10 * g);
        assert_eq!(ple_storage::ram_available(&memory, Some(3 * g)), 11 * g);
        assert_eq!(ple_storage::ram_available(&memory, Some(20 * g)), 0);
        memory.unread = Some("unknown limit".into());
        assert_eq!(ple_storage::ram_available(&memory, Some(0)), 0);
    }

    #[test]
    fn attention_projection_splits_down_then_injection_columns() {
        use crate::synapse::ffi::SynDataType;

        let spec = spec_35b();
        let hc = spec.qwen4.as_ref().unwrap();
        let rows = 8;
        let mut gb = GraphBuilder::new("test_hc");
        gb.set_mme_wave(true);
        let rw = hc.hc_count * spec.hidden;
        let r = gb.add_persistent_tensor("R", SynDataType::Bf16, &[rw, rows]);
        let (_, inj) = graphs::append_hc_read(
            &mut gb, r, "L0_ahc_", "ahc_", spec.hidden, hc.hc_count, hc.hc_lowrank, true, rows,
        );
        let nodes = gb.node_io_views();
        let joint = nodes.iter().find(|n| n.name == "ahc_dn_inj_gemm").unwrap();
        assert_eq!(joint.inputs[1].name, "L0_ahc_W_dn_inj");
        assert_eq!(joint.inputs[1].dims, [rw, hc.hc_lowrank + hc.hc_count]);
        let split = nodes.iter().find(|n| n.name == "ahc_joint_split").unwrap();
        assert_eq!(split.inputs[0].id, joint.outputs[0].id);
        assert_eq!(split.outputs[0].dims, [hc.hc_lowrank, rows]);
        assert_eq!(split.outputs[1].dims, [hc.hc_count, rows]);
        assert_eq!(split.outputs[1].name, gb.tensor_name(inj.unwrap()));
        let silu = nodes.iter().find(|n| n.name == "ahc_silu").unwrap();
        assert_eq!(silu.inputs[0].id, split.outputs[0].id);
    }

    #[test]
    fn attention_down_and_injection_share_an_aligned_weight_view() {
        let unit = crate::verified::ikh_buf_unit();
        let mut plan = Q4Plan::default();
        for (layer, down) in [(0, 2 * unit), (1, unit - 2)] {
            plan.add(&format!("L{layer}_ahc_W_dn"), down);
            plan.add(&format!("L{layer}_ahc_W_inj"), unit / 2);
        }
        plan.add("L0_ahc_W_dn_inj", 2 * unit + unit / 2);
        let mut cursor = unit;
        let mut allocations = Vec::new();
        let addrs = Addrs::assign(&plan, &mut |arena, bytes| {
            assert_eq!(arena, 0);
            allocations.push(bytes);
            let base = cursor;
            cursor += planned_bytes(bytes)?;
            Ok(base)
        })
        .unwrap();
        assert_eq!(allocations, [2 * unit + unit / 2, unit - 2, unit / 2]);
        assert_eq!(plan.weights_bytes().unwrap(), cursor - unit);
        assert_eq!(addrs.get("L0_ahc_W_dn_inj", false), Some(unit));
        assert_eq!(addrs.get("L0_ahc_W_dn", false), Some(unit));
        assert_eq!(addrs.get("L0_ahc_W_inj", false), Some(3 * unit));
        assert_eq!(addrs.get("L1_ahc_W_dn_inj", false), None);
        assert_eq!(addrs.get("L1_ahc_W_inj", false), Some(5 * unit));
    }

    #[test]
    fn plan_counts_two_buffers_per_state_pair() {
        let (spec, ple_layers, plan, _, _, _) = planned(64);
        let linear = layers_of(&spec, &ple_layers, LayerSet::Linear).len();
        assert_eq!(plan.pairs.len(), 2 * linear + ple_layers.len());
        let unit = crate::verified::ikh_buf_unit();
        let fits_unit = plan.pairs.values().chain(plan.ckpts.values()).all(|&b| b <= unit);
        if fits_unit {
            assert_eq!(plan.state_bytes().unwrap(), unit * (2 * plan.pairs.len() + plan.ckpts.len()) as u64);
        }
        let pairs: u64 = plan.pairs.values().map(|&b| planned_bytes(b).unwrap()).sum();
        let ckpts: u64 = plan.ckpts.values().map(|&b| planned_bytes(b).unwrap()).sum();
        assert_eq!(plan.state_bytes().unwrap(), 2 * pairs + ckpts);
        // the prefill residual pair holds a full tile, the readout's row is bound into it
        assert_eq!(plan.scratch["R_in"], hc_stream_width(&spec) * 64 * 2);
        assert!(!plan.scratch.contains_key("R_last"));
    }

    #[test]
    fn spec_draft_vocab_ring_and_fast_gdn_plan_and_fingerprint() {
        let spec = spec_35b();
        let mut dc = drafter_cfg();
        let lmax = 12288;
        let nch = lmax / KV_CHUNK;
        dc.nvd = 98_304;
        dc.plan_context(lmax, 64, true);
        assert!(dc.ring > 0 && dc.ring < lmax);
        let elfs = qwen4_required_elfs_with(&spec, Some(&dc), true);
        assert!(elfs.contains(&"GAUDIUM_GDNV_ELF"));
        assert!(elfs.contains(&"GAUDIUM_DSCTXR_ELF"));
        assert!(elfs.contains(&"GAUDIUM_DSSOFTR_ELF"));

        let g_plain = build_q4_decode_step_graph_with(&spec, lmax, nch, false, &[]);
        let g_fast = build_q4_decode_step_graph_with(&spec, lmax, nch, true, &[]);
        assert_ne!(g_plain.fingerprint("1.24.2"), g_fast.fingerprint("1.24.2"));

        let sg = build_q4_spec_dflash2_step_graph_with(&spec, &dc, lmax, nch, dc.block, dc.block, true, &[]);
        let mut plan = Q4Plan::default();
        plan.add_step_graph(&sg);
        assert!(plan.weights.contains_key(dflash2::DV_HEAD));
        assert!(plan.weights.contains_key(dflash2::DV_IDS));
        assert!(is_drafter_table(dflash2::DV_HEAD));
        assert!(is_drafter_table(dflash2::DV_IDS));
        assert_eq!(plan.kv["D0_kcache"], 128 * dc.ring * dc.n_kv_heads * 2);
    }

    #[test]
    fn hc_comb_norm_fuses_combine_and_next_norm() {
        use graphs::hc_comb_norm_ok;
        assert!(hc_comb_norm_ok(256, 1));
        assert!(hc_comb_norm_ok(2048, 4));
        assert!(hc_comb_norm_ok(6144, 4));
        assert!(!hc_comb_norm_ok(0, 4));
        assert!(!hc_comb_norm_ok(128, 4));
        assert!(!hc_comb_norm_ok(6400, 4));
        assert!(!hc_comb_norm_ok(2048, 0));
        assert!(!hc_comb_norm_ok(2048, 5));

        let spec = spec_35b();
        let dc = drafter_cfg();
        let lmax = 12288;
        let nch = lmax / KV_CHUNK;
        assert!(qwen4_required_elfs_with(&spec, Some(&dc), true).contains(&"GAUDIUM_HCCOMBNORM_ELF"));

        let g_step = build_q4_decode_step_graph_with(&spec, lmax, nch, true, &[]);
        let views = g_step.node_io_views();
        let fused = views.iter().filter(|n| n.guid == "gaudium_hc_comb_norm").count();
        let un_comb = views.iter().filter(|n| n.guid == "gaudium_hc_combine").count();
        let un_norm = views.iter().filter(|n| n.guid == "gaudium_hc_norm").count();
        // 40 layers x 2 HC writes = 80 fused combine+norm nodes, 0 standalone combine nodes.
        assert_eq!(fused, (spec.n_layers as usize) * 2);
        assert_eq!(un_comb, 0);
        // Standalone hc_norm remains only for layer 0 ahc_norm + PLE (ple_nk, ple_nc, and post-PLE ahc_norm).
        assert_eq!(un_norm, 4);

        let g_spec = build_q4_spec_dflash2_step_graph_with(&spec, &dc, lmax, nch, dc.block, dc.block, true, &[]);
        let sviews = g_spec.node_io_views();
        assert_eq!(sviews.iter().filter(|n| n.guid == "gaudium_hc_comb_norm").count(), (spec.n_layers as usize) * 2);
        assert_eq!(sviews.iter().filter(|n| n.guid == "gaudium_hc_combine").count(), 0);
    }

    pub(super) fn spec_35b_mtp() -> ModelSpec {
        let mut s = spec_35b();
        let q = s.qwen4.as_mut().unwrap();
        q.mtp_num_hidden_layers = 1;
        q.mtp_rope_theta = s.rope_theta;
        s
    }

    #[test]
    fn mtp_cfg_validation_and_bounds() {
        let spec = spec_35b_mtp();
        let def = mtp::Q4MtpCfg::validate(&spec, &[], 0).unwrap();
        assert_eq!(def.widths, Q4_MTP_DEFAULT_WIDTHS.to_vec());
        assert_eq!(def.kd, 2);
        assert_eq!(def.ckpt_slots(), 3);
        assert_eq!(def.slack_rows, 4);
        assert!(def.has_rec());

        let k1 = mtp::Q4MtpCfg::validate(&spec, &[1], 98_304).unwrap();
        assert_eq!(k1.widths, vec![1]);
        assert_eq!(k1.kd, 1);
        assert_eq!(k1.slack_rows, 2);
        assert!(!k1.has_rec());
        assert_eq!(k1.nvd, 98_304);

        // Full vocab normalizes to 0 (reuses trunk W_lm)
        let full = mtp::Q4MtpCfg::validate(&spec, &[2], spec.vocab).unwrap();
        assert_eq!(full.nvd, 0);

        // Refusals: bad widths, bad draft vocab, missing or excess MTP layers
        assert!(mtp::Q4MtpCfg::validate(&spec, &[0], 0).is_err());
        assert!(mtp::Q4MtpCfg::validate(&spec, &[mtp::Q4_MTP_MAX_DRAFTS + 1], 0).is_err());
        assert!(mtp::Q4MtpCfg::validate(&spec, &[1], 1000).is_err());
        assert!(mtp::Q4MtpCfg::validate(&spec, &[1], spec.vocab + 128).is_err());

        let mut no_mtp = spec.clone();
        no_mtp.qwen4.as_mut().unwrap().mtp_num_hidden_layers = 0;
        assert!(mtp::Q4MtpCfg::validate(&no_mtp, &[], 0).is_err());
        let mut two_mtp = spec.clone();
        two_mtp.qwen4.as_mut().unwrap().mtp_num_hidden_layers = 2;
        assert!(mtp::Q4MtpCfg::validate(&two_mtp, &[], 0).is_err());
    }

    #[test]
    fn mtp_plan_and_bindings_at_both_parities() {
        let spec = spec_35b_mtp();
        let mcfg = mtp::Q4MtpCfg::validate(&spec, &[1, 3], 98_304).unwrap();
        let ple_layers = validated_ple_layers(&spec).unwrap();
        let tile = 64u64;
        let lmax = crate::verified::align_up(
            crate::verified::q4_spec_rows(KV_CHUNK, mcfg.slack_rows),
            KV_CHUNK,
        );
        let nch = lmax / KV_CHUNK;
        let step = build_q4_decode_step_graph(&spec, lmax, nch, &[]);
        let head = build_q4_head_t1_graph(&spec, &[]);
        let tg = TileGraphs::build(
            &spec,
            tile,
            lmax,
            nch,
            nch.min(Q4_QSA_CHUNKED_MAX_CHUNKS),
            true,
            false,
            true,
            true,
            false,
            &[],
        );
        let s1 = mtp::build_q4_spec_mtp_step_graph_with(
            &spec,
            lmax,
            nch,
            2,
            mcfg.kd,
            mcfg.ckpt_slots(),
            mcfg.nvd,
            true,
            &[],
        );
        let s3 = mtp::build_q4_spec_mtp_step_graph_with(
            &spec,
            lmax,
            nch,
            4,
            mcfg.kd,
            mcfg.ckpt_slots(),
            mcfg.nvd,
            true,
            &[],
        );
        let fg = mtp::build_q4_mtp_first_graph(&spec, lmax, nch, mcfg.kd, mcfg.nvd, &[]);

        let mut plan =
            Q4Plan::build(&spec, &ple_layers, Some((&ple_layers, 2048)), tile, [&step, &head], &tg);
        plan.add_step_graph(&s1);
        plan.add_step_graph(&s3);
        plan.add_model_graph(&fg);
        plan.check_scratch_names().unwrap();

        for w in [
            "mtp_w_e",
            "mtp_w_h",
            "mtp_W_fc_e",
            "mtp_W_fc_h",
            "mtp_F_hc_norm_w",
            "mtp_F_hc_W_dn",
            "mtp_F_hc_W_up",
            "mtp_W_lmd",
            "mtp_dv_ids",
            "mtp_fpos",
            "mtp_fz_k",
            "mtp_fz_v",
            "mtp_fz_ik",
            "mtp_zero",
            "M_W_qg",
            "M_EW12",
        ] {
            assert!(plan.weights.contains_key(w), "missing MTP weight {w}");
            assert!(mtp::is_q4_mtp_weight(w), "is_q4_mtp_weight({w})");
        }
        for kv in ["M_kcache", "M_vcache", "M_ikcache", "M_ibcache"] {
            assert!(plan.kv.contains_key(kv), "missing MTP KV cache {kv}");
            assert!(mtp::is_q4_mtp_kv(kv), "is_q4_mtp_kv({kv})");
        }

        let mut next = 0u64;
        let addrs = Addrs::assign(&plan, &mut |_, _| {
            next += 1;
            Ok(next)
        })
        .unwrap();
        for g in [&s1, &s3] {
            let n = names(g);
            let m0 = addrs.step_names("mtp", n.iter().map(String::as_str), false).unwrap();
            let m1 = addrs.step_names("mtp", n.iter().map(String::as_str), true).unwrap();
            assert!(distinct(&m0) && distinct(&m1));
            assert_eq!(m0["L0_S_ckpt"], m1["L0_S_in"]);
            assert_eq!(m1["L0_S_ckpt"], m0["L0_S_in"]);
            assert_eq!(m0["L1_ps_ck"], m1["L1_ps_in"]);
        }
        let fn_names = names(&fg);
        let fm = addrs
            .layer_names("mtp_first", fn_names.iter().map(String::as_str), 0, false, &[("R_last", 9_000_001)])
            .unwrap();
        assert!(distinct(&fm));
        let cn = names(tg.mtp_ctx.as_ref().unwrap());
        let cm = addrs
            .layer_names("mtp_ctx", cn.iter().map(String::as_str), 0, false, &[("R_in", 9_000_002)])
            .unwrap();
        assert!(distinct(&cm));
        let cni = names(tg.mtp_ctxi.as_ref().unwrap());
        assert!(cni.iter().any(|n| n == "x0"));
        assert!(!cni.iter().any(|n| n == "mtp_ctx_ids" || n == "embed_table"));
        let cmi = addrs
            .layer_names("mtp_ctxi", cni.iter().map(String::as_str), 0, false, &[("R_in", 9_000_003)])
            .unwrap();
        assert!(distinct(&cmi));
        let emb_n = names(&tg.embed);
        let emb_m = addrs
            .layer_names(
                "mtp_emb",
                emb_n.iter().map(String::as_str),
                0,
                false,
                &[("ids", addrs.scratch("mtp_ctx_ids").unwrap())],
            )
            .unwrap();
        assert!(distinct(&emb_m));
        assert_eq!(emb_m["x0"], cmi["x0"]);

        // Byte model & tile launches
        let m2 = readout::spec_mtp_step(&spec, 2, mcfg.kd, mcfg.nvd, lmax, nch);
        let m4 = readout::spec_mtp_step(&spec, 4, mcfg.kd, mcfg.nvd, lmax, nch);
        assert!(m4.total() > m2.total());
        assert_eq!(
            readout::tile_launches(&spec, &ple_layers, None, true),
            2 + spec.n_layers + ple_layers.len() as u64 + 1
        );
        // DFlash2's `zero_slot` must never be claimed as an MTP weight.
        assert!(!mtp::is_q4_mtp_weight("zero_slot"));
        let (_, _, df_plan, ..) = planned_spec();
        assert!(df_plan.weights.keys().all(|k| !mtp::is_q4_mtp_weight(k)));
    }

    #[test]
    fn mtp_options_refuse_tree_and_allow_chain() {
        let base = EngineConfig::new("model".into(), "kernels".into());
        let mut chain = base.clone();
        chain.spec = Some(crate::engine::shared::spec::SpecConfig {
            method: SpecMethod::Mtp {
                reference: Vec::new(),
                tree: None,
                draft_vocab: 0,
            },
            draft_k: vec![1, 2, 3],
        });
        assert!(check_options(&chain).is_ok());

        let mut tree = base.clone();
        tree.spec = Some(crate::engine::shared::spec::SpecConfig {
            method: SpecMethod::Mtp {
                reference: Vec::new(),
                tree: Some(crate::tree::parse_tree_spec("4:1-2@2").unwrap()),
                draft_vocab: 0,
            },
            draft_k: vec![6],
        });
        assert!(check_options(&tree).unwrap_err().contains("--tree"));

        let mut gate_no_df = base.clone();
        gate_no_df.step.mtp_gate = true;
        assert!(check_options(&gate_no_df).unwrap_err().contains("--mtp-gate"));

        let mut gate_df = base;
        gate_df.step.mtp_gate = true;
        gate_df.spec = Some(crate::engine::shared::spec::SpecConfig {
            method: SpecMethod::DFlash2 {
                draft_model: "df".into(),
            },
            draft_k: vec![1, 3, 7],
        });
        assert!(check_options(&gate_df).is_ok());
        assert_eq!(crate::core::qwen4::q4_mtp_gate_width_checked(false, 1, 7), 1);
        assert_eq!(crate::core::qwen4::q4_mtp_gate_width_checked(true, 1, 7), 7);
    }

    #[test]
    fn mtp_gate_plan_and_bindings_at_both_parities() {
        let spec = spec_35b_mtp();
        let mut dc = drafter_cfg();
        dc.check_target(&spec).unwrap();
        dc.nvd = 98_304;
        let ple_layers = validated_ple_layers(&spec).unwrap();
        let tile = 64u64;
        let lmax = crate::verified::align_up(crate::verified::q4_spec_rows(KV_CHUNK, dc.block), KV_CHUNK);
        let nch = lmax / KV_CHUNK;
        let step = build_q4_decode_step_graph(&spec, lmax, nch, &[]);
        let head = build_q4_head_t1_graph(&spec, &[]);
        let tg = TileGraphs::build(
            &spec,
            tile,
            lmax,
            nch,
            nch.min(Q4_QSA_CHUNKED_MAX_CHUNKS),
            true,
            true,
            true,
            true,
            false,
            &[],
        );
        let sg = graphs::build_q4_spec_dflash2_mtp_gate_step_graph_with(
            &spec, &dc, lmax, nch, 4, dc.block, true, &[],
        );
        let fg = mtp::build_q4_mtp_first_graph_with_head(
            &spec,
            lmax,
            nch,
            1,
            dc.nvd,
            dflash2::DV_HEAD,
            dflash2::DV_IDS,
            &[],
        );
        let b0 = dflash2::build_block0_graph(&spec, &dc, lmax, &[]);
        let ctx = dflash2::build_ctx_graph(&spec, &dc, tile, lmax, &[]);
        let mut plan =
            Q4Plan::build(&spec, &ple_layers, Some((&ple_layers, 2048)), tile, [&step, &head], &tg);
        plan.add_step_graph(&sg);
        plan.add_model_graph(&fg);
        plan.add_model_graph(&b0);
        plan.add_model_graph(&ctx);
        plan.check_scratch_names().unwrap();
        // Shares DFlash2's draft-vocab head (`df_W_lmd`) without duplicating `mtp_W_lmd`.
        assert!(plan.weights.contains_key(dflash2::DV_HEAD));
        assert!(!plan.weights.contains_key("mtp_W_lmd"));
        assert!(plan.scratch.contains_key("mtp_gate_id"));
        let mut next = 0u64;
        let addrs = Addrs::assign(&plan, &mut |_, _| {
            next += 1;
            Ok(next)
        })
        .unwrap();
        let n = names(&sg);
        let m0 = addrs.step_names("df_mtpg", n.iter().map(String::as_str), false).unwrap();
        let m1 = addrs.step_names("df_mtpg", n.iter().map(String::as_str), true).unwrap();
        assert!(distinct(&m0) && distinct(&m1));
    }

    #[test]
    fn qwen4_vision_rope_hi_and_tower_plan_bounds() {
        use crate::core::qwen4::q4_vision_rope_hi_checked;
        use crate::vision::vit::{VisionMemoryPlan, VisionTower};
        use crate::vision::VisionSpec;

        assert_eq!(q4_vision_rope_hi_checked(100, 48, 64, 4096), Some(212));
        assert_eq!(q4_vision_rope_hi_checked(4000, 96, 64, 4096), Some(4096));
        assert_eq!(q4_vision_rope_hi_checked(u64::MAX, 1, 0, 4096), None);

        let cfg = r#"{
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "model_type": "qwen4_moe",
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
            "depth": 27,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152,
            "in_channels": 3,
            "intermediate_size": 4304,
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2
          }
        }"#;
        let vs = VisionSpec::from_json(cfg, None).unwrap();
        let spec = spec_35b();
        let tower = VisionTower::plan(vs.clone(), spec.hidden, 8192, 16_384, &[8192]).unwrap();
        assert_eq!(tower.max_patches(), 8192);
        assert_eq!(tower.max_tokens(), 16_384);
        let mp = VisionMemoryPlan::new(&vs, 8192, 16_384);
        assert_eq!(mp.weights["V_m_fc2_W"], 4608 * 2048 * 2);
        assert_eq!(mp.emb_bytes, 2048 * 16_384 * 2);
        // Combined arena bytes via verified ikh_bytes_add match tower plan
        let mut q4p = Q4Plan::default();
        q4p.add("W_lm", spec.hidden * spec.vocab * 2);
        let w_total = crate::verified::ikh_bytes_add(q4p.weights_bytes().unwrap(), mp.weights_bytes());
        assert_eq!(w_total, Some(q4p.weights_bytes().unwrap() + mp.weights_bytes()));

        // Host-vision mode reserves ZERO HBM (matches text-only plan byte for byte).
        let host_tower = VisionTower::plan_with_device(
            vs,
            spec.hidden,
            65_536,
            16_384,
            &[8192],
            crate::verified::VisDevice::VisHost,
            0,
        )
        .unwrap();
        assert!(host_tower.is_host());
        assert_eq!(host_tower.hbm_weights_bytes(), 0);
        assert_eq!(host_tower.hbm_act_bytes(), 0);
        assert_eq!(host_tower.embeddings_addr(), None);
        let (_rep_none, tot_none) =
            hbm_plan_report_with(&spec, 253_952, 64, Q4PlanReportMode::Plain, None).unwrap();
        let (rep_host, tot_host) = hbm_plan_report_with(
            &spec,
            253_952,
            64,
            Q4PlanReportMode::Plain,
            Some(&host_tower),
        )
        .unwrap();
        let (rep_card, tot_card) =
            hbm_plan_report_with(&spec, 253_952, 64, Q4PlanReportMode::Plain, Some(&tower))
                .unwrap();
        assert_eq!(tot_host, tot_none);
        assert_eq!(rep_host.part_bytes("vision"), 0);
        assert!(rep_host.matches_plan(tot_host));
        assert!(rep_card.matches_plan(tot_card));
        assert!(tot_card > tot_host + (12u64 << 30));
    }

    #[test]
    fn mem_report_covers_spec_dflash2_and_ple() {
        let (spec, _dc, plan, _addrs, _gbs, _tg) = planned_spec();
        let ws = planned_bytes(MIN_SHARED_WORKSPACE_BYTES).unwrap();
        let ll = plan.load_ledger(ws, None).unwrap();
        let r = plan
            .mem_report(
                ws,
                true,
                "Qwen4-MoE",
                &spec,
                4096,
                64,
                Some("dflash2 drafter"),
                None,
                None,
            )
            .unwrap();
        assert_eq!(r.total_bytes(), ll.ledger.total_bytes());
        assert!(r.unclassified().is_empty(), "{:?}", r.unclassified());
        assert!(r.part_bytes("drafter") > 0);
        assert!(r.part_bytes("kv-drafter") > 0);
        assert!(r.part_bytes("verify") > 0);
        assert!(r.part_bytes("target-hc") > 0);
        assert!(r.part_bytes("target-ple") > 0);
        assert!(r.part_bytes("target-qsa") > 0);
        assert!(r.part_bytes("target-moe") > 0);
        assert!(r.part_bytes("kv-indexer") > 0);
        assert!(r.part_bytes("checkpoints") > 0);
    }

    #[test]
    fn fp8_qwen4_graphs_mem_report_and_hbm_savings() {
        let mut bf16_spec = spec_35b();
        bf16_spec.fp8_weights = false;
        let mut fp8_spec = spec_35b();
        fp8_spec.fp8_weights = true;

        let (_rep_bf16, tot_bf16) = hbm_plan_report(&bf16_spec, 253_952, 64).unwrap();
        let (rep_fp8, tot_fp8) = hbm_plan_report(&fp8_spec, 253_952, 64).unwrap();
        assert!(rep_fp8.unclassified().is_empty(), "{:?}", rep_fp8.unclassified());
        assert_eq!(rep_fp8.total_bytes(), tot_fp8);
        assert!(rep_fp8.part_bytes("target-scales") > 0);
        // FP8 cuts ~31.2 GiB of weights vs BF16 on Qwen4-35B-A3B
        let saved = tot_bf16.saturating_sub(tot_fp8);
        assert!(
            saved > 30 * (1u64 << 30) && saved < 33 * (1u64 << 30),
            "expected ~31 GiB saved, got {:.2} GiB (bf16={:.2}, fp8={:.2})",
            saved as f64 / (1u64 << 30) as f64,
            tot_bf16 as f64 / (1u64 << 30) as f64,
            tot_fp8 as f64 / (1u64 << 30) as f64,
        );

        // Verify decode step uses direct TPC indexed FP8 MoE on trunk (zero moe_bf16 / moe_hf8),
        // while prefill T=64 uses moe_hf8 with static EW_int_sa.
        let step_fp8 = build_q4_decode_step_graph(&fp8_spec, 4096, 1, &[]);
        let specs = step_fp8.persistent_tensor_specs();
        let find = |n: &str| specs.iter().find(|s| s.0 == n).cloned();
        assert_eq!(find("L0_EW12").unwrap().1, crate::synapse::ffi::SynDataType::Fp8_143);
        assert_eq!(find("L0_EW3").unwrap().1, crate::synapse::ffi::SynDataType::Fp8_143);
        assert_eq!(find("L0_EW12_scale").unwrap().1, crate::synapse::ffi::SynDataType::Float);
        assert_eq!(find("L0_EW3_scale").unwrap().1, crate::synapse::ffi::SynDataType::Float);
        assert_eq!(find("L0_W_qkvz").unwrap().1, crate::synapse::ffi::SynDataType::Fp8_143);
        assert_eq!(find("L0_h_cs").unwrap().1, crate::synapse::ffi::SynDataType::Float);
        assert_eq!(find("L0_h2_cs").unwrap().1, crate::synapse::ffi::SynDataType::Float);
        assert_eq!(find("L0_W_gate_eff").unwrap().1, crate::synapse::ffi::SynDataType::Float);
        assert_eq!(find("L0_W_up_eff").unwrap().1, crate::synapse::ffi::SynDataType::Float);
        assert_eq!(find("L0_W_o_eff").unwrap().1, crate::synapse::ffi::SynDataType::Float);
        assert_eq!(find("L0_ms_cs").unwrap().1, crate::synapse::ffi::SynDataType::Float);
        assert_eq!(find("L0_ms_sa").unwrap().1, crate::synapse::ffi::SynDataType::Float);
        assert_eq!(find("L0_W_router").unwrap().1, crate::synapse::ffi::SynDataType::Bf16);
        assert_eq!(find("L0_ahc_W_dn").unwrap().1, crate::synapse::ffi::SynDataType::Bf16);
        assert_eq!(find("W_lm").unwrap().1, crate::synapse::ffi::SynDataType::Bf16);
        assert_eq!(
            step_fp8.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_idx_gu_fp8").count(),
            fp8_spec.n_layers as usize
        );
        assert_eq!(
            step_fp8.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_idx_dn_fp8").count(),
            fp8_spec.n_layers as usize
        );
        assert_eq!(
            step_fp8.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_idx_sum").count(),
            fp8_spec.n_layers as usize
        );
        assert_eq!(
            step_fp8.node_io_views().iter().filter(|n| n.guid == "moe_hf8").count(),
            0
        );
        assert_eq!(
            step_fp8.node_io_views().iter().filter(|n| n.guid == "moe_bf16").count(),
            0
        );
        let pf_fp8 = graphs::build_q4_prefill_gdn_layer_graph(&fp8_spec, 64, &[]);
        assert_eq!(
            pf_fp8.node_io_views().iter().filter(|n| n.guid == "moe_hf8").count(),
            1
        );
        assert!(pf_fp8.persistent_tensor_specs().iter().any(|s| s.0 == "L_EW_int_sa"));

        // Native MTP FP8 report: zero unclassified, MTP layer stays BF16
        fp8_spec.qwen4.as_mut().unwrap().mtp_num_hidden_layers = 1;
        let (rep_mtp, tot_mtp) = hbm_plan_report_with(
            &fp8_spec,
            4096,
            64,
            Q4PlanReportMode::Mtp {
                widths: &[1, 3],
                nvd: 16_384,
            },
            None,
        )
        .unwrap();
        assert!(rep_mtp.unclassified().is_empty(), "{:?}", rep_mtp.unclassified());
        assert_eq!(rep_mtp.total_bytes(), tot_mtp);
        let mtp_g = mtp::build_q4_spec_mtp_step_graph_with(&fp8_spec, 4096, 1, 2, 1, 2, 16_384, false, &[]);
        let mtp_specs = mtp_g.persistent_tensor_specs();
        assert_eq!(
            mtp_specs.iter().find(|s| s.0 == "M_EW12").unwrap().1,
            crate::synapse::ffi::SynDataType::Bf16
        );
        assert_eq!(
            mtp_g.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_idx_gu_fp8").count(),
            fp8_spec.n_layers as usize
        );
        assert_eq!(
            mtp_g.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_idx_gu").count(),
            1
        );

        // Calibration prefill layer graphs keep L_h, L_core, L_h2, L_ms, L_eamax persistent
        let gdn_cal = graphs::build_q4_prefill_gdn_layer_graph_with(&bf16_spec, 64, true, &[]);
        for name in ["L_h", "L_core", "L_h2", "L_ms", "L_eamax"] {
            assert!(
                gdn_cal.persistent_tensor_specs().iter().any(|s| s.0 == name),
                "missing calibration buffer {name}"
            );
        }
        let qsa_cal = graphs::build_q4_prefill_qsa_layer_graph_with(&bf16_spec, 64, 4096, 1, true, &[]);
        for name in ["L_h", "L_core", "L_h2", "L_ms", "L_eamax"] {
            assert!(
                qsa_cal.persistent_tensor_specs().iter().any(|s| s.0 == name),
                "missing QSA calibration buffer {name}"
            );
        }
    }

    #[test]
    fn fp8_qwen4_wave_mme_graphs_and_hbm_plan() {
        let mut fp8_spec = spec_35b();
        fp8_spec.fp8_weights = true;
        let ple_layers = validated_ple_layers(&fp8_spec).unwrap();
        let ple_dim = fp8_spec.qwen4.as_ref().unwrap().ple_embed_dim;

        // Full FP8 prefill ladder (T=64..2048) lowers through FP8 Wave MME with zero `moe_hf8`,
        // zero `EW_int_sa` (`expect_int_sa == false`), and verified HBM plan conservation.
        for tile in [64u64, 128, 256, 512, 1024, 2048] {
            let built = Q4LoadGraphs::build(
                &fp8_spec,
                &ple_layers,
                Some((&ple_layers, ple_dim)),
                tile,
                4096,
                1,
                true,
                false,
                false,
                false,
                true,
                Q4LoadMode::Plain,
                &[],
                &[],
            )
            .unwrap();
            assert!(built.tile_g.gdn.mme_wave(), "tile={tile}: gdn must use Wave MME");
            assert!(built.tile_g.qsa.mme_wave(), "tile={tile}: qsa must use Wave MME");
            assert_eq!(
                built.tile_g.gdn.node_io_views().iter().filter(|n| n.guid == "moe_hf8").count(),
                0,
                "tile={tile}: gdn must emit zero moe_hf8"
            );
            assert_eq!(
                built.tile_g.qsa.node_io_views().iter().filter(|n| n.guid == "moe_hf8").count(),
                0,
                "tile={tile}: qsa must emit zero moe_hf8"
            );
            assert!(
                !built.plan.weights.keys().any(|k| k.ends_with("_EW_int_sa")),
                "tile={tile}: FP8 Wave MME plan must omit EW_int_sa (expect_int_sa == false)"
            );
            let (rep, tot) = hbm_plan_report_mme_wave(
                &fp8_spec,
                253_952,
                tile,
                Q4PlanReportMode::Plain,
                None,
            )
            .unwrap();
            assert!(rep.unclassified().is_empty(), "tile={tile}: {:?}", rep.unclassified());
            assert_eq!(rep.total_bytes(), tot);
            assert!(rep.part_bytes("mme-wave") > 0, "tile={tile}: missing mme-wave ctrl");
        }

        // Calibration (`keep_cal = true`) on BF16 weights with `mme_wave = true` requested must
        // refuse Wave MME and keep `L_eamax` + calibration sites persistent.
        let bf16_spec = spec_35b();
        let gdn_cal = graphs::build_q4_prefill_gdn_layer_graph_mode(&bf16_spec, 2048, true, true, &[]);
        assert!(!gdn_cal.mme_wave(), "keep_cal must never enable Wave MME");
        for name in ["L_h", "L_core", "L_h2", "L_ms", "L_eamax"] {
            assert!(
                gdn_cal.persistent_tensor_specs().iter().any(|s| s.0 == name),
                "missing calibration buffer {name} under mme_wave=true"
            );
        }

        let step = build_q4_decode_step_graph_mode(&fp8_spec, 4096, 1, false, true, &[]);
        assert!(step.recipe_name().ends_with("_mmew"));
        let specs = step.persistent_tensor_specs();
        let find = |n: &str| specs.iter().find(|s| s.0 == n).cloned();
        assert_eq!(find("L0_EW12_s0").unwrap().1, crate::synapse::ffi::SynDataType::Fp8_143);
        assert_eq!(find("L0_EW3_s0").unwrap().1, crate::synapse::ffi::SynDataType::Fp8_143);
        assert_eq!(find("L0_EW12_scale").unwrap().1, crate::synapse::ffi::SynDataType::Float);
        assert_eq!(find("L0_EW3_scale").unwrap().1, crate::synapse::ffi::SynDataType::Float);
        let nl = fp8_spec.n_layers as usize;
        assert_eq!(step.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_wave_plan_fp8").count(), nl);
        assert_eq!(step.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_wave_gather_fp8").count(), nl);
        assert_eq!(step.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_wave_swiglu_fp8").count(), nl);
        assert_eq!(step.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_wave_comb_fp8").count(), nl);
        assert_eq!(step.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_idx_gu_fp8").count(), 0);
        assert_eq!(step.node_io_views().iter().filter(|n| n.guid == "moe_hf8").count(), 0);
    }

    #[test]
    fn fp8_qwen4_dense_fusion_drops_cast_and_fp8_gemm_counts_and_keeps_bf16_cal_intact() {
        let bf16_spec = spec_35b();
        let mut fp8_spec = spec_35b();
        fp8_spec.fp8_weights = true;
        let nl = fp8_spec.n_layers as usize; // 40 (30 GDN + 10 QSA)
        let n_gdn = fp8_spec.n_linear_layers() as usize;
        let n_qsa = fp8_spec.n_full_attention_layers() as usize;

        let count = |g: &GraphBuilder, guid: &str| {
            g.node_io_views().iter().filter(|n| n.guid == guid).count()
        };

        // 1. Qwen4-FP8 decode T=1 (Wave MME, !keep_cal):
        //    - convert_to_fp8_bf16 drops from 160 (4*40) to 80 (only L_h + L_h2; 40 L_core + 40 L_ms fused).
        //    - fp8_gemm_bf16 drops from 220 (30*5 + 10*7) to 100 (W_o, W_gate, W_up -> pure 2-input gemm).
        let g_fp8 = build_q4_decode_step_graph_mode(&fp8_spec, 4096, 1, true, true, &[]);
        assert_eq!(count(&g_fp8, "convert_to_fp8_bf16"), 2 * nl);
        assert_eq!(count(&g_fp8, "fp8_gemm_bf16"), n_gdn + 3 * n_qsa + nl);
        assert_eq!(count(&g_fp8, "gaudium_gdn_post_fp8"), n_gdn);
        assert_eq!(count(&g_fp8, "gaudium_gdn_post"), 0);
        assert_eq!(count(&g_fp8, "gaudium_attn_post_f32_fp8"), n_qsa);
        assert_eq!(count(&g_fp8, "gaudium_attn_post_f32"), 0);
        assert_eq!(count(&g_fp8, "gaudium_moe_act_fp8"), nl);
        assert_eq!(count(&g_fp8, "gaudium_moe_act"), 0);
        assert_eq!(count(&g_fp8, "gaudium_hc_comb_norm_fp8"), nl);
        assert_eq!(count(&g_fp8, "gaudium_hc_comb_norm"), nl); // mhc stays unscaled
        assert_eq!(count(&g_fp8, "gaudium_hc_combine_fp8"), 0);
        assert_eq!(count(&g_fp8, "gaudium_hc_combine"), 0);
        // No unused W_gate_scale / W_up_scale / W_o_scale / h2_sa / core_sa bindings in FP8 Wave decode.
        let pnames: std::collections::BTreeSet<String> = g_fp8
            .persistent_tensor_specs()
            .into_iter()
            .map(|s| s.0)
            .collect();
        assert!(pnames.contains("L0_W_gate_eff"));
        assert!(pnames.contains("L0_W_up_eff"));
        assert!(pnames.contains("L0_W_o_eff"));
        assert!(pnames.contains("L0_W_down_scale"));
        assert!(!pnames.contains("L0_W_gate_scale"));
        assert!(!pnames.contains("L0_W_up_scale"));
        assert!(!pnames.contains("L0_W_o_scale"));
        assert!(!pnames.contains("L0_h2_sa"));
        assert!(!pnames.contains("L0_core_sa"));

        // 2. Batched decode B=2 (multi-slot QSA + GDN) gets the exact same cast/GEMM reductions.
        let g_b2 =
            graphs::build_q4_batched_decode_step_graph_mode(&fp8_spec, 4096, 1, 2, true, false, true, &[]);
        assert_eq!(count(&g_b2, "convert_to_fp8_bf16"), 2 * nl);
        assert_eq!(count(&g_b2, "fp8_gemm_bf16"), n_gdn + 3 * n_qsa + nl);
        assert_eq!(count(&g_b2, "gaudium_gdn_post_fp8"), n_gdn);
        assert_eq!(count(&g_b2, "gaudium_attn_post_f32_fp8"), 2 * n_qsa);
        assert_eq!(count(&g_b2, "gaudium_moe_act_fp8"), nl);
        assert_eq!(count(&g_b2, "gaudium_hc_comb_norm_fp8"), nl);

        // 3. Wide prefill T=2048 (> 64): ahc uses gaudium_hc_combine_fp8 (mhc stays unscaled),
        //    QSA uses gaudium_attn_post_f32_fp8, moe_act uses gaudium_moe_act_fp8.
        let pf_qsa =
            graphs::build_q4_prefill_qsa_layer_graph_mode(&fp8_spec, 2048, 4096, 1, 4096, false, true, &[]);
        assert_eq!(count(&pf_qsa, "gaudium_hc_combine_fp8"), 1);
        assert_eq!(count(&pf_qsa, "gaudium_hc_combine"), 1);
        assert_eq!(count(&pf_qsa, "gaudium_attn_post_f32_fp8"), 1);
        assert_eq!(count(&pf_qsa, "gaudium_moe_act_fp8"), 1);
        assert_eq!(count(&pf_qsa, "convert_to_fp8_bf16"), 2); // L_h + L_h2 only
        assert_eq!(count(&pf_qsa, "fp8_gemm_bf16"), 4); // W_qg, W_k, W_v, W_down

        // 4. Calibration (keep_cal=true), hybrid-moe-fp8 (BF16 dense + FP8 MoE), and BF16 paths
        //    keep dense projections completely untouched (zero dense-FP8 fused kernels or `_eff`).
        let g_bf16 = build_q4_decode_step_graph_mode(&bf16_spec, 4096, 1, true, true, &[]);
        assert_eq!(count(&g_bf16, "convert_to_fp8_bf16"), 0);
        assert_eq!(count(&g_bf16, "fp8_gemm_bf16"), 0);
        assert_eq!(count(&g_bf16, "gaudium_gdn_post_fp8"), 0);
        assert_eq!(count(&g_bf16, "gaudium_attn_post_f32_fp8"), 0);
        assert_eq!(count(&g_bf16, "gaudium_moe_act_fp8"), 0);
        assert_eq!(count(&g_bf16, "gaudium_hc_comb_norm_fp8"), 0);
        assert_eq!(count(&g_bf16, "gaudium_hc_combine_fp8"), 0);
        assert_eq!(count(&g_bf16, "gaudium_hc_comb_norm"), 2 * nl);

        let mut hybrid_spec = spec_35b();
        hybrid_spec.fp8_weights = false;
        hybrid_spec.fp8_moe_experts = true;
        let g_hyb = build_q4_decode_step_graph_mode(&hybrid_spec, 4096, 1, true, true, &[]);
        assert_eq!(count(&g_hyb, "convert_to_fp8_bf16"), 0);
        assert_eq!(count(&g_hyb, "fp8_gemm_bf16"), 0);
        assert_eq!(count(&g_hyb, "gaudium_gdn_post_fp8"), 0);
        assert_eq!(count(&g_hyb, "gaudium_attn_post_f32_fp8"), 0);
        assert_eq!(count(&g_hyb, "gaudium_moe_act_fp8"), 0);
        assert_eq!(count(&g_hyb, "gaudium_hc_comb_norm_fp8"), 0);
        assert_eq!(count(&g_hyb, "gaudium_hc_combine_fp8"), 0);
        assert_eq!(count(&g_hyb, "gaudium_moe_wave_plan_fp8"), nl);
        assert!(!g_hyb.persistent_tensor_specs().iter().any(|s| s.0.ends_with("_eff")));
        assert!(!qwen4_required_elfs_for_mode(&hybrid_spec, None, true, false, false, true)
            .contains(&"GAUDIUM_MOEACT_FP8_ELF"));

        let pf_cal_gdn =
            graphs::build_q4_prefill_gdn_layer_graph_with(&fp8_spec, 8, true, &[]);
        assert_eq!(count(&pf_cal_gdn, "gaudium_gdn_post_fp8"), 0);
        assert_eq!(count(&pf_cal_gdn, "gaudium_moe_act_fp8"), 0);
        assert_eq!(count(&pf_cal_gdn, "gaudium_hc_comb_norm_fp8"), 0);
        assert_eq!(count(&pf_cal_gdn, "gaudium_hc_combine_fp8"), 0);
        assert!(pf_cal_gdn.persistent_tensor_specs().iter().any(|s| s.0 == "L_core"));
        assert!(pf_cal_gdn.persistent_tensor_specs().iter().any(|s| s.0 == "L_ms"));
    }

    #[test]
    fn wave_mme_defers_w_down_only_for_full_fp8_and_preserves_bf16_hybrid_order() {
        // Full FP8 (`fp8_weights = true`) defers `fp8_gemm_bf16` W_down after `last_w3` with a
        // `last_w3 -> W_down` control edge across T=1, 16, 2048; BF16 and hybrid-moe-fp8 keep
        // BF16 W_down before Wave 0 W12 (matching origin/main).
        for (label, fp8_w, fp8_e, expect_defer, widths) in [
            ("bf16", false, false, false, &[1u64, 16u64][..]),
            ("hybrid", false, true, false, &[1u64, 16u64, 2048u64][..]),
            ("fp8", true, true, true, &[1u64, 16u64, 2048u64][..]),
        ] {
            let mut spec = spec_35b();
            spec.fp8_weights = fp8_w;
            spec.fp8_moe_experts = fp8_e;
            for &t in widths {
                let g = graphs::build_q4_prefill_gdn_layer_graph_mode(&spec, t, false, true, &[]);
                let views = g.node_io_views();
                let deps = g.dep_groups();

                let idx_of = |name: &str| {
                    views
                        .iter()
                        .position(|n| n.name == name)
                        .unwrap_or_else(|| panic!("missing node {name} ({label}, T={t})"))
                };
                let w_down = crate::synapse::graph::NodeId(idx_of("L_mo_gemm"));
                let mw_comb = idx_of("L_mw_comb");
                let geom = mme_moe::wave_geometry(spec.experts_per_tok, t, spec.n_experts).unwrap();
                let w0_prefix = if geom.n_waves == 1 {
                    "L_mw_w12_".to_string()
                } else {
                    "L_mw_w0_w12_".to_string()
                };
                let last_w3_prefix = if geom.n_waves == 1 {
                    "L_mw_w3_".to_string()
                } else {
                    format!("L_mw_w{}_w3_", geom.n_waves - 1)
                };

                let wave0_w12: Vec<crate::synapse::graph::NodeId> = views
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| n.name.starts_with(&w0_prefix))
                    .map(|(i, _)| crate::synapse::graph::NodeId(i))
                    .collect();
                let last_w3: Vec<crate::synapse::graph::NodeId> = views
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| n.name.starts_with(&last_w3_prefix))
                    .map(|(i, _)| crate::synapse::graph::NodeId(i))
                    .collect();
                assert!(!wave0_w12.is_empty(), "{label} T={t}: empty wave0_w12");
                assert!(!last_w3.is_empty(), "{label} T={t}: empty last_w3");

                let w0_min = wave0_w12.iter().map(|n| n.0).min().unwrap();
                let last_w3_max = last_w3.iter().map(|n| n.0).max().unwrap();
                let w_down_blocks_wave0 = deps.iter().any(|(blk, bld)| {
                    blk.contains(&w_down) && wave0_w12.iter().any(|w| bld.contains(w))
                });
                let last_w3_blocks_w_down = deps
                    .iter()
                    .any(|(blk, bld)| blk == &last_w3 && bld == &[w_down]);

                if expect_defer {
                    assert!(
                        w_down.0 > last_w3_max && w_down.0 < mw_comb,
                        "{label} T={t}: expected last_w3 ({last_w3_max}) < W_down ({}) < mw_comb ({mw_comb})",
                        w_down.0
                    );
                    assert!(
                        !w_down_blocks_wave0,
                        "{label} T={t}: deferred W_down must not block Wave 0 W12"
                    );
                    assert!(
                        last_w3_blocks_w_down,
                        "{label} T={t}: missing last_w3 -> W_down control edge"
                    );
                } else {
                    assert!(
                        w_down.0 < w0_min,
                        "{label} T={t}: expected non-deferred W_down ({}) < wave0_w12 ({w0_min})",
                        w_down.0
                    );
                    assert!(
                        w_down_blocks_wave0,
                        "{label} T={t}: non-deferred W_down must be in dense_mme_before"
                    );
                    assert!(
                        !last_w3_blocks_w_down,
                        "{label} T={t}: non-deferred W_down must not have last_w3 -> W_down edge"
                    );
                }
            }
        }
    }

    /// The masked prefill softmax skips the mask for the very rows the block selection writes
    /// none for: a row just past the budget (the budget's blocks and a tail) is dense for both.
    /// With the softmax's limit at the budget those rows read mask words nobody wrote.
    #[test]
    fn chunked_prefill_softmax_is_dense_where_the_selection_writes_no_mask() {
        let spec = spec_35b();
        let q4 = spec.qwen4.as_ref().unwrap();
        let (budget, ratio) = (q4.indexer_budget, q4.indexer_compress_ratio);
        let word = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        for nch in [1u64, 2, 4] {
            let lmax = nch * KV_CHUNK;
        let g = graphs::build_q4_prefill_qsa_layer_graph_with(&spec, 2048, lmax, nch, false, &[]);
            let sel = g.node_params("L_qsa_select").expect("the block selection node");
            let nblk = u64::from(word(sel, 2));
            assert_eq!(nblk, crate::core::qwen4::qsa_partition(budget, ratio).0);
            for c in 0..nch {
                let soft = g
                    .node_params(&format!("L_c{c}_qsa_soft"))
                    .unwrap_or_else(|| panic!("the softmax node of chunk {c}"));
                let qfull = u64::from(word(soft, 6));
                // every visible length up to past the budget: no mask read where none is written
                for n in 0..=budget + 4 * ratio {
                    let mask_written = crate::core::qwen4::qsa_partition(n, ratio).0 > nblk;
                    assert_eq!(n > qfull, mask_written, "C={nch} chunk {c}: a row that sees {n} positions");
                }
            }
        }
    }

    #[test]
    fn resolve_q4_precision_enforces_verified_policy() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("gaudium_q4_fp8_act_{nanos}.txt"));
        let mut txt = String::new();
        for l in 0..40 {
            for s in ["h", "core", "h2", "ms", "me"] {
                txt.push_str(&format!("L{l}_{s} 2 30.0 1.0\n"));
            }
        }
        std::fs::write(&path, &txt).unwrap();

        let mut cfg = EngineConfig::new(std::path::PathBuf::new(), std::path::PathBuf::new());
        cfg.fp8_act = Some(path.clone());

        // Explicit FP8 with complete table -> FP8
        let mut spec = spec_35b();
        cfg.precision = WeightPrecision::Fp8All;
        cfg.fp8_calibrate = false;
        let act = resolve_q4_precision(&cfg, &mut spec).unwrap();
        assert!(spec.fp8_weights);
        assert_eq!(act.len(), 200);

        // Explicit FP8 + calibrate -> refused
        let mut spec = spec_35b();
        cfg.precision = WeightPrecision::Fp8All;
        cfg.fp8_calibrate = true;
        assert!(resolve_q4_precision(&cfg, &mut spec).is_err());

        // Auto + calibrate -> BF16
        let mut spec = spec_35b();
        cfg.precision = WeightPrecision::Auto;
        cfg.fp8_calibrate = true;
        let act = resolve_q4_precision(&cfg, &mut spec).unwrap();
        assert!(!spec.fp8_weights && act.is_empty());

        // Explicit FP8 without L0_me -> refused
        std::fs::write(&path, txt.replace("L0_me 2 30.0 1.0\n", "")).unwrap();
        let mut spec = spec_35b();
        cfg.precision = WeightPrecision::Fp8All;
        cfg.fp8_calibrate = false;
        let err = resolve_q4_precision(&cfg, &mut spec).unwrap_err();
        assert!(err.contains("L0_me"), "{err}");

        // Explicit FP8 with missing file -> refused
        std::fs::remove_file(&path).unwrap();
        let mut spec = spec_35b();
        assert!(resolve_q4_precision(&cfg, &mut spec).is_err());
    }

    #[test]
    fn mtp_packer_clears_fp8_weights_for_bf16_mtp_layer() {
        let dir = std::env::temp_dir().join(format!(
            "gaudium_mtp_bf16_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut buf = 2u64.to_le_bytes().to_vec();
        buf.extend_from_slice(b"{}");
        std::fs::write(dir.join("model.safetensors"), &buf).unwrap();
        let store = crate::safetensors::SafetensorsStore::open(&dir).unwrap();
        let mut spec = spec_35b();
        spec.fp8_weights = true;
        spec.fp8_moe_experts = true;
        let packer = mtp::Q4MtpPacker::new(&store, &spec, 16_384);
        assert!(!packer.mtp_spec.fp8_weights);
        assert!(!packer.mtp_spec.fp8_moe_experts);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_q4_precision_hybrid_moe_fp8_and_lm_head_policy() {
        use crate::engine::lm_head::LmHeadPrecision;
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("gaudium_q4_hybrid_act_{nanos}.txt"));
        // Minimal hybrid table: only L*_h2 and L*_me
        let mut txt = String::new();
        for l in 0..40 {
            for s in ["h2", "me"] {
                txt.push_str(&format!("L{l}_{s} 2 30.0 1.0\n"));
            }
        }
        std::fs::write(&path, &txt).unwrap();

        let mut cfg = EngineConfig::new(std::path::PathBuf::new(), std::path::PathBuf::new());
        cfg.precision = WeightPrecision::HybridMoeFp8;
        cfg.fp8_act = Some(path.clone());
        cfg.lm_head = LmHeadPrecision::Fp8;

        // Hybrid + valid table + --lm-head fp8 -> fp8_weights=false, fp8_moe_experts=true, lm_head=Fp8
        let mut spec = spec_35b();
        let act = resolve_q4_precision(&cfg, &mut spec).unwrap();
        assert!(!spec.fp8_weights && spec.fp8_moe_experts && spec.has_fp8_moe());
        assert_eq!(spec.lm_head, LmHeadPrecision::Fp8);
        assert_eq!(act.len(), 80);

        // Hybrid + --lm-head fp8-amax -> accepted
        cfg.lm_head = LmHeadPrecision::Fp8Amax;
        let mut spec = spec_35b();
        resolve_q4_precision(&cfg, &mut spec).unwrap();
        assert_eq!(spec.lm_head, LmHeadPrecision::Fp8Amax);

        // Hybrid + --fp8-calibrate -> refused
        cfg.fp8_calibrate = true;
        let mut spec = spec_35b();
        assert!(resolve_q4_precision(&cfg, &mut spec).is_err());
        cfg.fp8_calibrate = false;

        // Hybrid + dense MoE (`--moe-form dense`) -> refused
        let mut spec = spec_35b();
        spec.moe_routed = false;
        let err = resolve_q4_precision(&cfg, &mut spec).unwrap_err();
        assert!(err.contains("routed MoE"), "{err}");

        // Hybrid with no --fp8-act and absent default path -> succeeds with empty act (for Wave MME tile<=2048)
        let mut cfg_no_act = EngineConfig::new(
            std::env::temp_dir().join(format!("gaudium_absent_model_{nanos}")),
            std::path::PathBuf::new(),
        );
        cfg_no_act.precision = WeightPrecision::HybridMoeFp8;
        cfg_no_act.lm_head = LmHeadPrecision::Fp8;
        let mut spec = spec_35b();
        let act = resolve_q4_precision(&cfg_no_act, &mut spec).unwrap();
        assert!(!spec.fp8_weights && spec.fp8_moe_experts && act.is_empty());
        assert_eq!(spec.lm_head, LmHeadPrecision::Fp8);

        // Hybrid with explicitly missing --fp8-act -> refused immediately
        std::fs::remove_file(&path).unwrap();
        let mut spec = spec_35b();
        assert!(resolve_q4_precision(&cfg, &mut spec).is_err());

        // Plain BF16 + --lm-head fp8 -> refused
        let mut cfg_bf16 = EngineConfig::new(std::path::PathBuf::new(), std::path::PathBuf::new());
        cfg_bf16.precision = WeightPrecision::Bf16;
        cfg_bf16.lm_head = LmHeadPrecision::Fp8;
        let mut spec = spec_35b();
        let err = resolve_q4_precision(&cfg_bf16, &mut spec).unwrap_err();
        assert!(err.contains("trunk runs BF16"), "{err}");
    }

    #[test]
    fn hybrid_moe_fp8_and_lm_head_fp8_qwen4_graphs_cache_keys_and_hbm_plan() {
        use crate::engine::lm_head::{BoundHead, LmHeadPrecision, BF16_NAME, CAST_CS, CAST_SA, FP8_NAME, FP8_SCALE};
        use crate::synapse::ffi::SynDataType;

        let bf16_spec = spec_35b();
        let mut fp8_spec = spec_35b();
        fp8_spec.fp8_weights = true;
        fp8_spec.fp8_moe_experts = true;

        let mut hybrid_spec = spec_35b();
        hybrid_spec.fp8_weights = false;
        hybrid_spec.fp8_moe_experts = true;

        let mut hybrid_lm8 = hybrid_spec.clone();
        hybrid_lm8.lm_head = LmHeadPrecision::Fp8;

        let mut hybrid_lm8a = hybrid_spec.clone();
        hybrid_lm8a.lm_head = LmHeadPrecision::Fp8Amax;

        let mut fp8_lm8 = fp8_spec.clone();
        fp8_lm8.lm_head = LmHeadPrecision::Fp8;

        let dc = drafter_cfg();
        let mut dc_dv = dc.clone();
        dc_dv.nvd = 16_384;

        // 1. Recipe names must never collide across BF16, Hybrid, Hybrid+lm8, Hybrid+lm8a, FP8, FP8+lm8
        let mut step_names = BTreeSet::new();
        let mut bstep_names = BTreeSet::new();
        let mut df2_names = BTreeSet::new();
        let mut mtp_names = BTreeSet::new();
        for s in [&bf16_spec, &hybrid_spec, &hybrid_lm8, &hybrid_lm8a, &fp8_spec, &fp8_lm8] {
            let mut sm = s.clone();
            sm.qwen4.as_mut().unwrap().mtp_num_hidden_layers = 1;
            assert!(step_names.insert(build_q4_decode_step_graph_mode(s, 4096, 1, false, true, &[]).recipe_name().to_string()));
            assert!(bstep_names.insert(graphs::build_q4_batched_decode_step_graph_mode(s, 4096, 1, 2, false, false, true, &[]).recipe_name().to_string()));
            assert!(df2_names.insert(graphs::build_q4_spec_dflash2_step_graph_slots_mode(s, &dc, 4096, 1, &[8], 8, false, false, true, &[]).recipe_name().to_string()));
            assert!(mtp_names.insert(mtp::build_q4_spec_mtp_step_graph_slots_mode(&sm, 4096, 1, &[2], 1, 2, 0, false, false, true, &[]).recipe_name().to_string()));
        }
        // Prefill GDN/QSA names distinct across BF16 / Hybrid / FP8
        let pf_bf16 = graphs::build_q4_prefill_gdn_layer_graph_mode(&bf16_spec, 64, false, true, &[]);
        let pf_hyb = graphs::build_q4_prefill_gdn_layer_graph_mode(&hybrid_spec, 64, false, true, &[]);
        let pf_fp8 = graphs::build_q4_prefill_gdn_layer_graph_mode(&fp8_spec, 64, false, true, &[]);
        assert_ne!(pf_bf16.recipe_name(), pf_hyb.recipe_name());
        assert_ne!(pf_hyb.recipe_name(), pf_fp8.recipe_name());
        assert!(pf_hyb.recipe_name().contains("_hfp8"), "{}", pf_hyb.recipe_name());
        // Head T1 names distinct across BF16 / lm8 / lm8a
        let h_bf16 = build_q4_head_t1_graph(&hybrid_spec, &[]);
        let h_lm8 = build_q4_head_t1_graph(&hybrid_lm8, &[]);
        let h_lm8a = build_q4_head_t1_graph(&hybrid_lm8a, &[]);
        assert_eq!(h_bf16.recipe_name(), "g_q4_head_T1");
        assert_eq!(h_lm8.recipe_name(), "g_q4_head_T1_lm8");
        assert_eq!(h_lm8a.recipe_name(), "g_q4_head_T1_lm8a");

        // 2. Hybrid Wave MME decode step: dense BF16, FP8 Wave MME routed experts, FP8 lm_head
        let step_h = build_q4_decode_step_graph_mode(&hybrid_lm8, 4096, 1, false, true, &[]);
        assert!(step_h.recipe_name().contains("_hfp8_lm8_mmew"), "{}", step_h.recipe_name());
        let specs = step_h.persistent_tensor_specs();
        let find = |n: &str| specs.iter().find(|s| s.0 == n).map(|s| s.1);
        // Dense projections & shared expert stay BF16, zero dense cast scales
        assert_eq!(find("L0_W_qkvz"), Some(SynDataType::Bf16));
        assert_eq!(find("L0_W_o"), Some(SynDataType::Bf16));
        assert_eq!(find("L0_W_gate"), Some(SynDataType::Bf16));
        assert_eq!(find("L0_W_up"), Some(SynDataType::Bf16));
        assert_eq!(find("L0_W_down"), Some(SynDataType::Bf16));
        assert_eq!(find("L3_W_qg"), Some(SynDataType::Bf16));
        assert_eq!(find("L0_h_cs"), None);
        assert_eq!(find("L0_core_cs"), None);
        assert_eq!(find("L0_ms_cs"), None);
        // Routed experts use FP8 Wave MME
        assert_eq!(find("L0_EW12_s0"), Some(SynDataType::Fp8_143));
        assert_eq!(find("L0_EW3_s0"), Some(SynDataType::Fp8_143));
        assert_eq!(find("L0_EW12_scale"), Some(SynDataType::Float));
        assert_eq!(find("L0_EW3_scale"), Some(SynDataType::Float));
        assert_eq!(
            step_h.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_wave_plan_fp8").count(),
            hybrid_lm8.n_layers as usize
        );
        // Readout binds W_lm8, W_lm8_scale, lm_head_cs, lm_head_sa and NOT W_lm
        assert_eq!(find(BF16_NAME), None);
        assert_eq!(find(FP8_NAME), Some(SynDataType::Fp8_143));
        assert_eq!(find(FP8_SCALE), Some(SynDataType::Float));
        assert_eq!(find(CAST_CS), Some(SynDataType::Float));
        assert_eq!(find(CAST_SA), Some(SynDataType::Float));

        // 3. BoundHead consistency across EVERY Qwen4 recipe family (head, K=0, batched, DFlash2 nvd=0/nvd>0, MTP nvd=0/nvd>0)
        let mut hybrid_lm8_mtp = hybrid_lm8.clone();
        hybrid_lm8_mtp.qwen4.as_mut().unwrap().mtp_num_hidden_layers = 1;
        let all_lm8_graphs = [
            build_q4_head_t1_graph(&hybrid_lm8, &[]),
            build_q4_decode_step_graph_mode(&hybrid_lm8, 4096, 1, false, true, &[]),
            graphs::build_q4_batched_decode_step_graph_mode(&hybrid_lm8, 4096, 1, 2, false, false, true, &[]),
            graphs::build_q4_spec_dflash2_step_graph_slots_mode(&hybrid_lm8, &dc, 4096, 1, &[8], 8, false, false, true, &[]),
            graphs::build_q4_spec_dflash2_step_graph_slots_mode(&hybrid_lm8, &dc_dv, 4096, 1, &[8], 8, false, false, true, &[]),
            dflash2::build_block0_graph(&hybrid_lm8, &dc, 4096, &[]),
            mtp::build_q4_spec_mtp_step_graph_slots_mode(&hybrid_lm8_mtp, 4096, 1, &[2], 1, 2, 0, false, false, true, &[]),
            mtp::build_q4_spec_mtp_step_graph_slots_mode(&hybrid_lm8_mtp, 4096, 1, &[2], 1, 2, 16_384, false, false, true, &[]),
            mtp::build_q4_mtp_first_graph(&hybrid_lm8_mtp, 4096, 1, 1, 0, &[]),
        ];
        let mut bh = BoundHead::default();
        for g in &all_lm8_graphs {
            let mut one = BoundHead::default();
            one.note_graph(g);
            one.check(&hybrid_lm8)
                .unwrap_or_else(|e| panic!("{}: {e}", g.recipe_name()));
            bh.merge(one);
        }
        bh.check(&hybrid_lm8).unwrap();

        // 4. HBM plan & MemReport conservation in Hybrid + --lm-head fp8 across tile=64..2048, DFlash2, MTP.
        //    With WAVE_FP8_MAX_T = 2048, every hybrid prefill tile up to 2048 lowers via FP8 Wave MME
        //    with zero moe_hf8 and zero L*_EW_int_sa (so no --fp8-act table is required).
        let ple_layers = validated_ple_layers(&hybrid_lm8).unwrap();
        let ple_dim = hybrid_lm8.qwen4.as_ref().unwrap().ple_embed_dim;
        let (rep_bf16, tot_bf16) = hbm_plan_report_mme_wave(&bf16_spec, 253_952, 64, Q4PlanReportMode::Plain, None).unwrap();
        for tile in [64u64, 128, 256, 512, 1024, 2048] {
            let built_hyb = Q4LoadGraphs::build(
                &hybrid_lm8,
                &ple_layers,
                Some((&ple_layers, ple_dim)),
                tile,
                4096,
                1,
                true,
                false,
                false,
                false,
                true,
                Q4LoadMode::Plain,
                &[],
                &[],
            )
            .unwrap();
            assert!(built_hyb.tile_g.gdn.mme_wave(), "hybrid tile={tile}: gdn must use Wave MME");
            assert!(built_hyb.tile_g.qsa.mme_wave(), "hybrid tile={tile}: qsa must use Wave MME");
            assert_eq!(
                built_hyb.tile_g.gdn.node_io_views().iter().filter(|n| n.guid == "moe_hf8").count(),
                0,
                "hybrid tile={tile}: gdn must emit zero moe_hf8"
            );
            assert_eq!(
                built_hyb.tile_g.qsa.node_io_views().iter().filter(|n| n.guid == "moe_hf8").count(),
                0,
                "hybrid tile={tile}: qsa must emit zero moe_hf8"
            );
            assert!(
                !built_hyb.plan.weights.keys().any(|k| k.ends_with("_EW_int_sa")),
                "hybrid tile={tile}: Wave MME plan must omit EW_int_sa (zero --fp8-act needed)"
            );
            let (rep, tot) = hbm_plan_report_mme_wave(
                &hybrid_lm8,
                253_952,
                tile,
                Q4PlanReportMode::Plain,
                None,
            )
            .unwrap();
            assert!(rep.unclassified().is_empty(), "tile={tile}: {:?}", rep.unclassified());
            assert_eq!(rep.total_bytes(), tot);
            assert!(rep.part_bytes("mme-wave") > 0);
            // Hybrid + FP8 lm_head saves ~29.5 GiB vs BF16 (~30 GiB experts + ~0.5 GiB lm_head - ~0.3 GiB scales)
            let saved = tot_bf16.saturating_sub(tot);
            assert!(
                saved > 28 * (1u64 << 30) && saved < 32 * (1u64 << 30),
                "tile={tile}: expected ~29.5 GiB saved, got {:.2} GiB",
                saved as f64 / (1u64 << 30) as f64
            );
            // lm-head part is roughly half BF16's (~509 MiB codes + ~1 MiB scales vs ~1017 MiB)
            assert!(
                rep.part_bytes("lm-head") < rep_bf16.part_bytes("lm-head") * 55 / 100,
                "lm-head did not shrink: {} vs {}",
                rep.part_bytes("lm-head"),
                rep_bf16.part_bytes("lm-head")
            );
        }
        // DFlash2 (nvd=0 and nvd>0) and MTP (nvd=0) under Hybrid + --lm-head fp8
        let (rep_df, tot_df) = hbm_plan_report_mme_wave(
            &hybrid_lm8,
            4096,
            64,
            Q4PlanReportMode::DFlash2 { dc: &dc, widths: &[1, 3, 7], mtp_gate: false },
            None,
        )
        .unwrap();
        assert!(rep_df.unclassified().is_empty(), "{:?}", rep_df.unclassified());
        assert_eq!(rep_df.total_bytes(), tot_df);

        let (rep_df_dv, tot_df_dv) = hbm_plan_report_mme_wave(
            &hybrid_lm8,
            4096,
            64,
            Q4PlanReportMode::DFlash2 { dc: &dc_dv, widths: &[1, 3, 7], mtp_gate: false },
            None,
        )
        .unwrap();
        assert!(rep_df_dv.unclassified().is_empty(), "{:?}", rep_df_dv.unclassified());
        assert_eq!(rep_df_dv.total_bytes(), tot_df_dv);

        let (rep_mtp, tot_mtp) = hbm_plan_report_mme_wave(
            &hybrid_lm8_mtp,
            4096,
            64,
            Q4PlanReportMode::Mtp { widths: &[1, 3], nvd: 0 },
            None,
        )
        .unwrap();
        assert!(rep_mtp.unclassified().is_empty(), "{:?}", rep_mtp.unclassified());
        assert_eq!(rep_mtp.total_bytes(), tot_mtp);
    }

    /// Pins today's gathered-QSA per-row byte sizing and sub-tile tuning (`Q4_QSA_GATHER_WS_BUDGET`
    /// = 1.5 GiB) for Qwen4-35B-A3B across active context buckets, and checks that outer prefill
    /// tiles past 16,384 stay at `max_tile` (no 64-row cliff) while never straddling the
    /// chunked-QSA boundary.
    #[test]
    fn qsa_gather_subtile_pins_current_tuning_and_keeps_wide_outer_tiles() {
        let spec = spec_35b();
        let q4 = spec.qwen4.as_ref().unwrap();
        let gq = crate::core::qwen4::attn_group(spec.n_heads, spec.n_kv_heads);
        let nblk = crate::core::qwen4::qsa_partition(q4.indexer_budget, q4.indexer_compress_ratio).0;
        let g_slots = crate::core::qwen4::qsa_gather_slots_checked(nblk).unwrap();
        assert_eq!(g_slots, 2176);

        let rb_at = |nch: u64| {
            let act_ctx = nch * KV_CHUNK;
            let nb = crate::core::qwen4::qsa_partition(act_ctx, q4.indexer_compress_ratio).0;
            crate::core::qwen4::qsa_gather_row_bytes_checked(
                spec.head_dim,
                g_slots,
                gq,
                spec.n_kv_heads,
                nb,
                q4.indexer_n_heads,
                act_ctx.div_ceil(2048),
                nb.div_ceil(2048),
            )
            .unwrap()
        };

        let rb_c8 = rb_at(8);
        let rb_c62 = rb_at(62);
        let rb_c128 = rb_at(128);
        assert_eq!(rb_c8, 4_883_456);
        assert_eq!(rb_c62, 6_023_936);
        assert_eq!(rb_c128, 7_417_856);

        // Today's 1.5 GiB sub-tile budget: 256-row sub-tiles up through 253,952 ctx (8 sub-tiles
        // per T=2048 outer tile), stepping down to 128 at 512K ctx, and unsplit for decode/narrow.
        let budget = graphs::Q4_QSA_GATHER_WS_BUDGET;
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(2048, rb_c8, budget), 256);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(2048, rb_c62, budget), 256);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(1024, rb_c62, budget), 256);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(512, rb_c62, budget), 256);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(256, rb_c62, budget), 256);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(64, rb_c62, budget), 64);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(1, rb_c62, budget), 1);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(2048, rb_c128, budget), 128);

        // Long prompts stay on 2048-row outer tiles past the 16,384 chunked-QSA boundary.
        let chunked_limit = Q4_QSA_CHUNKED_MAX_CHUNKS * KV_CHUNK;
        for (n, want_tiles) in [(8_151u64, 13usize), (64_954, 39), (128_777, 67), (247_579, 128)] {
            let tiles = decompose_prefill_tiles(n, Q4_MAX_PREFILL_TILE).unwrap();
            assert_eq!(tiles.iter().sum::<u64>(), n);
            assert_eq!(tiles.len(), want_tiles, "n={n}: {tiles:?}");
            let mut pos = 0u64;
            for &t in &tiles {
                assert!(Q4_TILE_LADDER.contains(&t) && t <= Q4_MAX_PREFILL_TILE);
                if pos < chunked_limit {
                    assert!(pos + t <= chunked_limit, "tile straddled chunked_limit at pos={pos}, t={t}");
                }
                pos += t;
            }
            if n >= chunked_limit + Q4_MAX_PREFILL_TILE {
                assert!(
                    tiles.iter().skip(8).any(|&t| t == Q4_MAX_PREFILL_TILE),
                    "past 16K must stay on full 2048-row tiles: {tiles:?}"
                );
            }
        }
    }

    /// A wide gathered-QSA prefill layer (`T = 2048, C = 62`) subdivides only its gathered-QSA
    /// core into serialized 256-row sub-tiles with matching `coff` offsets, keeps outer
    /// projections / prep / MoE at full `T = 2048`, adds zero persistent buffers, and leaves
    /// narrow/decode graphs unsplit.
    #[test]
    fn gathered_qsa_prefill_graph_subdivides_and_serializes_subtiles() {
        let spec = spec_35b();
        let nch = 62u64;
        let lmax = nch * KV_CHUNK;
        let word = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());

        for keep_cal in [false, true] {
            let g = graphs::build_q4_prefill_qsa_layer_graph_with(
                &spec, 2048, lmax, nch, keep_cal, &[],
            );
            let deps = g.dep_pairs();
            for s in 0..8usize {
                let want_coff = (s * 256) as u32;
                let sc = g
                    .node_params(&format!("L_gs{s}_qsa_score"))
                    .unwrap_or_else(|| panic!("missing L_gs{s}_qsa_score"));
                let sel = g
                    .node_params(&format!("L_gs{s}_qsa_select"))
                    .unwrap_or_else(|| panic!("missing L_gs{s}_qsa_select"));
                let gath = g
                    .node_params(&format!("L_gs{s}_qsa_gather"))
                    .unwrap_or_else(|| panic!("missing L_gs{s}_qsa_gather"));
                let soft = g
                    .node_params(&format!("L_gs{s}_qsa_soft"))
                    .unwrap_or_else(|| panic!("missing L_gs{s}_qsa_soft"));
                let out = g
                    .node_params(&format!("L_gs{s}_qsa_out"))
                    .unwrap_or_else(|| panic!("missing L_gs{s}_qsa_out"));
                assert_eq!(word(sc, 0), want_coff);
                assert_eq!(word(sel, 0), want_coff);
                assert_eq!(word(gath, 0), want_coff);
                assert_eq!(word(soft, 0), 256);
                assert_eq!(word(soft, 1), want_coff);
                assert_eq!(word(out, 0), 256);
                assert_eq!(word(out, 1), want_coff);
                if s > 0 {
                    let prev = format!("L_gs{}_attn_post", s - 1);
                    let cur = format!("L_gs{s}_qsa_dot");
                    assert!(
                        deps.contains(&(prev.as_str(), cur.as_str())),
                        "missing serialization edge {prev} -> {cur}"
                    );
                }
            }
            assert!(g.node_params("L_gs8_qsa_dot").is_none());
            // Outer prep and concat exist once over full T = 2048; `L_core` stays persistent iff keep_cal.
            assert!(g.node_params("L_attn_prep").is_some());
            assert!(g.node_params("L_qsa_prep").is_some());
            assert!(g.node_params("L_gs_core_cat").is_some());
            assert_eq!(g.find_persistent_tensor("L_core").is_some(), keep_cal);
            // Persistent tensors of the gathered-QSA T=2048 C=62 graph match the C=4 chunked graph
            // (same names; only kcache/vcache/ikcache/ibcache/rope sizes scale with C, already
            // planned by decode_step at full `nch`).
            let g_c4 = graphs::build_q4_prefill_qsa_layer_graph_with(
                &spec,
                2048,
                4 * KV_CHUNK,
                4,
                keep_cal,
                &[],
            );
            let p_c62: BTreeSet<String> = g.persistent_tensor_specs().into_iter().map(|s| s.0).collect();
            let p_c4: BTreeSet<String> = g_c4.persistent_tensor_specs().into_iter().map(|s| s.0).collect();
            assert_eq!(p_c62, p_c4, "subdivided gathered QSA must not add persistent tensors");
        }

        // Narrow tiles (T <= 256) and decode (T = 1) remain unsplit (zero gs0_ nodes).
        for t in [1u64, 64, 256] {
            let g = graphs::build_q4_prefill_qsa_layer_graph_with(&spec, t, lmax, nch, false, &[]);
            assert!(g.node_params("L_qsa_gather").is_some(), "T={t} should stay unsplit");
            assert!(g.node_params("L_gs0_qsa_gather").is_none(), "T={t} must not split");
            assert!(g.dep_pairs().is_empty(), "unsplit T={t} should have no sub-tile deps");
        }
    }

    /// The verified gathered-QSA sub-tile query layouts (`q4_qsa_qb_row`, `q4_qsa_qb_rows`,
    /// `q4_qsa_span_cols`) over the real spans (`graphs::qsa_gather_spans`): every head and row
    /// of every span maps to its own parent `qb` row, so the parent rows are enumerated exactly
    /// once, each span's rows fill its part exactly once, the row-outer `qi` / `qg` spans tile
    /// their parents' columns, and the built graph's parts carry those extents.
    #[test]
    fn qsa_gather_subtile_query_layout_enumerates_each_parent_row_once() {
        use crate::core::qwen4::{qsa_qb_row, qsa_qb_rows, qsa_span_cols};
        let cases: [(u64, u64, u64, u64); 5] =
            [(4, 4, 2048, 256), (8, 4, 2048, 128), (3, 2, 37, 8), (2, 4, 9, 9), (5, 1, 64, 1)];
        for (gq, inh, t, sub_t) in cases {
            let spans = graphs::qsa_gather_spans(t, sub_t);
            assert_eq!(spans.iter().map(|s| s.1).sum::<u64>(), t);
            let mut parent_seen = vec![0u32; qsa_qb_rows(gq, t) as usize];
            let mut col = 0u64;
            let mut gcol = 0u64;
            let mut row = 0u64;
            for &(off, w) in &spans {
                assert_eq!(off, row, "spans must be contiguous");
                assert!(w >= 1 && w <= sub_t);
                let mut sub_seen = vec![0u32; qsa_qb_rows(gq, w) as usize];
                for h in 0..gq {
                    for r in 0..w {
                        let sub = qsa_qb_row(w, 0, h, r);
                        let parent = qsa_qb_row(t, off, h, r);
                        assert_eq!((sub / w, sub % w), (h, r));
                        assert_eq!((parent / t, parent % t), (h, off + r));
                        sub_seen[sub as usize] += 1;
                        parent_seen[parent as usize] += 1;
                    }
                }
                assert!(sub_seen.iter().all(|&c| c == 1), "gq={gq} t={t} off={off} w={w}");
                // Row-outer `qi` (column `inh*r + i`) and `qg` (column `r`): the span is the
                // contiguous range starting where the previous one ended.
                assert_eq!(qsa_span_cols(inh, off), col);
                assert_eq!(qsa_span_cols(1, off), gcol);
                for r in 0..w {
                    for i in 0..inh {
                        let c = inh * (off + r) + i;
                        assert!(c >= col && c < col + qsa_span_cols(inh, w));
                        assert_eq!(c - col, inh * r + i);
                    }
                }
                col += qsa_span_cols(inh, w);
                gcol += qsa_span_cols(1, w);
                row += w;
            }
            assert!(parent_seen.iter().all(|&c| c == 1), "gq={gq} t={t} sub_t={sub_t}");
            assert_eq!(col, qsa_span_cols(inh, t));
            assert_eq!(gcol, t);
        }

        // The built T = 2048, C = 62 graph splits its queries with exactly these part extents.
        let spec = spec_35b();
        let q4 = spec.qwen4.as_ref().unwrap();
        let gq = crate::core::qwen4::attn_group(spec.n_heads, spec.n_kv_heads);
        let nch = 62u64;
        let g = graphs::build_q4_prefill_qsa_layer_graph_with(&spec, 2048, nch * KV_CHUNK, nch, false, &[]);
        let mut dims: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for node in g.node_io_views() {
            for t in node.inputs.iter().chain(&node.outputs) {
                dims.insert(t.name.to_string(), t.dims.to_vec());
            }
        }
        let (dh, nkv, id, inh) =
            (spec.head_dim, spec.n_kv_heads, q4.indexer_head_dim, q4.indexer_n_heads);
        assert_eq!(dims["L_qb"], vec![dh, qsa_qb_rows(gq, 2048), nkv]);
        assert_eq!(dims["L_qi"], vec![id, qsa_span_cols(inh, 2048)]);
        let spans = graphs::qsa_gather_spans(2048, 256);
        assert_eq!(spans.len(), 8);
        for (s, &(_, w)) in spans.iter().enumerate() {
            assert_eq!(dims[&format!("L_gs{s}_qb")], vec![dh, qsa_qb_rows(gq, w), nkv]);
            assert_eq!(dims[&format!("L_gs{s}_qb4")], vec![dh, w, gq, nkv]);
            assert_eq!(dims[&format!("L_gs{s}_qi")], vec![id, qsa_span_cols(inh, w)]);
            assert_eq!(dims[&format!("L_gs{s}_qg")], vec![spec.qg_dim(), qsa_span_cols(1, w)]);
        }
    }

    /// Bytes of the twelve gathered-QSA kernel intermediates that one sub-tile (tensor prefix
    /// `pfx`) writes, read from the built graph's tensors.
    fn qsa_subtile_intermediate_bytes(g: &GraphBuilder, pfx: &str) -> u64 {
        const NAMES: [&str; 12] = [
            "isc", "iss", "qsel", "qbm", "q2", "kg", "vg", "scores", "P", "stats", "ao_part", "ao",
        ];
        let want: BTreeSet<String> = NAMES.iter().map(|n| format!("{pfx}{n}")).collect();
        let mut seen: BTreeMap<String, u64> = BTreeMap::new();
        for node in g.node_io_views() {
            for t in node.inputs.iter().chain(&node.outputs) {
                if want.contains(t.name) {
                    assert!(!t.persistent, "{} must be an intermediate", t.name);
                    seen.insert(t.name.to_string(), t.bytes);
                }
            }
        }
        assert_eq!(seen.len(), NAMES.len(), "{pfx}: found {:?}", seen.keys());
        seen.values().sum()
    }

    /// Rows of each gathered-QSA sub-tile of a built prefill graph (from `L_gs{s}_q2`), in order.
    fn qsa_subtile_rows(g: &GraphBuilder, nkv: u64) -> Vec<u64> {
        let mut rows = Vec::new();
        for node in g.node_io_views() {
            for t in &node.outputs {
                if let Some(rest) = t.name.strip_prefix("L_gs") {
                    if rest.ends_with("_q2") && rest[..rest.len() - 3].parse::<usize>().is_ok() {
                        rows.push(t.dims[2] / nkv);
                    }
                }
            }
        }
        rows
    }

    /// The verified per-row footprint (`q4_qsa_gather_row_bytes`) covers the twelve intermediates
    /// a sub-tile of the real built graph writes, split or unsplit, at several contexts.
    #[test]
    fn qsa_gather_row_bytes_cover_the_built_subtile_tensors() {
        let spec = spec_35b();
        for (t, nch) in [(2048u64, 62u64), (2048, 128), (2048, 8), (64, 62), (8, 62), (1, 128)] {
            let lmax = nch * KV_CHUNK;
            let act = graphs::q4_active_ctx(nch, lmax);
            let rb = graphs::qsa_gather_row_bytes_at(&spec, act);
            let g = graphs::build_q4_prefill_qsa_layer_graph_with(&spec, t, lmax, nch, false, &[]);
            let rows = qsa_subtile_rows(&g, spec.n_kv_heads);
            if rows.is_empty() {
                let bytes = qsa_subtile_intermediate_bytes(&g, "L_");
                assert!(bytes <= rb * t, "T={t} C={nch}: {bytes} > {rb} * {t}");
            } else {
                assert_eq!(rows.iter().sum::<u64>(), t);
                for (s, &w) in rows.iter().enumerate() {
                    let bytes = qsa_subtile_intermediate_bytes(&g, &format!("L_gs{s}_"));
                    assert!(bytes <= rb * w, "T={t} C={nch} s={s}: {bytes} > {rb} * {w}");
                }
            }
        }
    }

    /// At 524,288 context (`nch = 128`), every gathered-QSA bucket a long prompt passes through
    /// sizes its sub-tiles from the planned `C = nch` graph: no bucket's sub-tile is wider, and no
    /// bucket's sub-tile intermediates take more bytes, than the planned graph's, so a bucket
    /// compiled lazily after the shared workspace is sealed fits it.
    #[test]
    fn qsa_gather_buckets_never_outgrow_the_planned_subtile_at_512k() {
        let spec = spec_35b();
        let lmax = 524_288u64;
        let nch = lmax / KV_CHUNK;
        assert_eq!(nch, 128);
        let plan_ctx = graphs::q4_active_ctx(nch, lmax);
        let budget = graphs::Q4_QSA_GATHER_WS_BUDGET;

        // Today's numbers: the planned graph takes 128-row sub-tiles; a C = 8 bucket sized from
        // its own lighter rows would take 256-row ones (the case this guards against).
        let rb_plan = graphs::qsa_gather_row_bytes_at(&spec, plan_ctx);
        let rb_c8 = graphs::qsa_gather_row_bytes_at(&spec, 8 * KV_CHUNK);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(2048, rb_c8, budget), 256);
        let sub_plan = graphs::qsa_gather_subtile_rows(&spec, 2048, plan_ctx, plan_ctx);
        assert_eq!(sub_plan, 128);

        let g_plan = graphs::build_q4_prefill_qsa_layer_graph_with(&spec, 2048, lmax, nch, false, &[]);
        let plan_rows = qsa_subtile_rows(&g_plan, spec.n_kv_heads);
        assert_eq!(plan_rows, vec![128; 16]);
        let plan_bytes = qsa_subtile_intermediate_bytes(&g_plan, "L_gs0_");

        // Every gathered bucket width (the `q4_qsa_bucket` rungs past the chunked limit are 8 and
        // nch; the rest are checked through the verified sizing alone).
        for c in (Q4_QSA_CHUNKED_MAX_CHUNKS + 1)..=nch {
            let act = graphs::q4_active_ctx(c, c * KV_CHUNK);
            assert!(graphs::qsa_gather_row_bytes_at(&spec, act) <= rb_plan, "C={c}");
            for &t in Q4_TILE_LADDER {
                let sub_c = graphs::qsa_gather_subtile_rows(&spec, t, act, plan_ctx);
                let sub_p = graphs::qsa_gather_subtile_rows(&spec, t, plan_ctx, plan_ctx);
                assert!(sub_c <= sub_p, "T={t} C={c}: sub-tile {sub_c} > planned {sub_p}");
            }
            // Any width up to the planned 2048-row tile, ladder or not, stays within the planned
            // graph's sub-tile (#330: the cap held only at ladder widths before).
            for t in 1..=2048u64 {
                let sub_c = graphs::qsa_gather_subtile_rows(&spec, t, act, plan_ctx);
                assert!(sub_c <= sub_plan, "T={t} C={c}: sub-tile {sub_c} > planned {sub_plan}");
            }
        }
        for c in [8u64, 16, 64, nch] {
            let g = graphs::build_q4_prefill_qsa_layer_graph_planned(
                &spec,
                2048,
                c * KV_CHUNK,
                c,
                plan_ctx,
                false,
                &[],
            );
            let rows = qsa_subtile_rows(&g, spec.n_kv_heads);
            assert_eq!(rows.iter().sum::<u64>(), 2048, "C={c}");
            assert!(rows.iter().all(|&w| w <= sub_plan), "C={c}: {rows:?}");
            for s in 0..rows.len() {
                let bytes = qsa_subtile_intermediate_bytes(&g, &format!("L_gs{s}_"));
                assert!(bytes <= plan_bytes, "C={c} s={s}: {bytes} > planned {plan_bytes}");
            }
        }
    }

    /// The precondition behind the planned sub-tile cap: a running bucket's per-row bytes never
    /// exceed the planned graph's. That needs `q4_qsa_gather_row_bytes` monotone in each of its
    /// counts and a bucket's active context no larger than the planned one.
    // TODO(rusty-bends-overhaul): q4_qsa_gather_row_bytes is monotone in each argument, and
    // q4_active_ctx(c, c * KV_CHUNK) <= q4_active_ctx(nch, lmax) for every bucket c <= nch.
    #[test]
    fn qsa_gather_row_bytes_grow_with_every_count_and_buckets_stay_below_the_plan() {
        let rb = |a: [u64; 8]| {
            crate::core::qwen4::qsa_gather_row_bytes_checked(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7])
                .unwrap()
        };
        let base = [128u64, 288, 8, 2, 1984, 16, 125, 1];
        for arg in 0..8 {
            let mut prev = 0;
            for v in [0u64, 1, 2, 3, 7, 64, 255, 1024, 4096, 65_536] {
                let mut a = base;
                a[arg] = v;
                let r = rb(a);
                assert!(r >= prev, "argument {arg} = {v}: {r} < {prev}");
                prev = r;
            }
        }
        let spec = spec_35b();
        for lmax in [65_536u64, 253_952, 524_288] {
            let nch = lmax / KV_CHUNK;
            let plan_ctx = graphs::q4_active_ctx(nch, lmax);
            let rb_plan = graphs::qsa_gather_row_bytes_at(&spec, plan_ctx);
            let mut prev = 0;
            for c in 1..=nch {
                let act = graphs::q4_active_ctx(c, c * KV_CHUNK);
                assert!(act <= plan_ctx, "lmax {lmax} C={c}");
                let r = graphs::qsa_gather_row_bytes_at(&spec, act);
                assert!(r >= prev && r <= rb_plan, "lmax {lmax} C={c}: {r}");
                prev = r;
            }
        }
    }

    /// Sub-tile spans partition the tile (`verified::q4_qsa_gather_span`), and the shifted cursor
    /// offset is refused rather than wrapped past the kernel's `i32` range.
    #[test]
    fn qsa_gather_spans_partition_and_coff_never_wraps() {
        for (t, sub) in [(2048u64, 256u64), (2048, 128), (1000, 256), (7, 3), (1, 1), (5, 8)] {
            let mut off = 0u64;
            let mut n = 0u64;
            while off < t {
                let w = crate::core::qwen4::qsa_gather_span(t, sub, off);
                assert!(w >= 1 && w <= sub && off + w <= t, "t={t} sub={sub} off={off} w={w}");
                off += w;
                n += 1;
            }
            assert_eq!(off, t);
            assert_eq!(n, t.div_ceil(sub));
        }
        assert_eq!(graphs::qsa_shift_coff(0, 256), Ok(256));
        // `-1` (the accepted row of an MTP catch-up) moved 256 rows later is row 255.
        assert_eq!(graphs::qsa_shift_coff(u32::MAX, 256), Ok(255));
        assert!(graphs::qsa_shift_coff(i32::MAX as u32, 1).is_err());
        assert!(graphs::qsa_shift_coff(0, u64::from(u32::MAX)).is_err());
        // The range edges of the verified shift: i32::MAX is reachable, one past it is refused,
        // and i32::MIN moves up without wrapping.
        assert_eq!(graphs::qsa_shift_coff(i32::MAX as u32 - 5, 5), Ok(i32::MAX as u32));
        assert!(graphs::qsa_shift_coff(i32::MAX as u32 - 5, 6).is_err());
        assert_eq!(graphs::qsa_shift_coff(i32::MIN as u32, 1), Ok((i32::MIN + 1) as u32));
        assert_eq!(graphs::qsa_shift_coff(i32::MIN as u32, u64::from(u32::MAX)), Ok(i32::MAX as u32));
        assert!(graphs::qsa_shift_coff(i32::MIN as u32, 1 << 32).is_err());
        assert!(graphs::qsa_shift_coff(0, u64::MAX).is_err());
    }

    #[test]
    fn addrs_isolates_prefill_and_monolithic_mme_wave_meta_slots() {
        let mut addrs = Addrs::default();
        addrs.mme_wave_rtr = Some(0x1001_6000_0020_0000);
        addrs.mme_wave_meta = Some(0x1001_6000_0030_0000); // slot 0 (prefill)
        let slot1 = 0x1001_6000_0030_2000u64;

        // Prefill `L_mme_meta` resolves to slot 0 + l * WAVE_META_STRIDE_BYTES.
        let pf = addrs
            .layer_names("gdn", ["mme_rtr_in", "L_mme_meta"].into_iter(), 5, false, &[])
            .expect("prefill layer meta");
        assert_eq!(pf["mme_rtr_in"], 0x1001_6000_0020_0000);
        assert_eq!(pf["L_mme_meta"], 0x1001_6000_0030_0000 + 5 * mme_moe::WAVE_META_STRIDE_BYTES);

        // Monolithic `model_names` / `step_names` refuse to silently bind `L<l>_mme_meta` to slot 0.
        assert!(addrs
            .model_names_with_meta("dec", ["L0_mme_meta"].into_iter(), false, None)
            .is_err());
        assert!(addrs
            .step_names_with_meta("spec", ["L3_mme_meta"].into_iter(), false, None)
            .is_err());

        // Passing the registered disjoint `meta_base` binds every layer into that slice.
        let dec = addrs
            .model_names_with_meta("dec", ["L0_mme_meta", "L7_mme_meta"].into_iter(), false, Some(slot1))
            .expect("monolithic model meta");
        assert_eq!(dec["L0_mme_meta"], slot1);
        assert_eq!(dec["L7_mme_meta"], slot1 + 7 * mme_moe::WAVE_META_STRIDE_BYTES);

        let sp = addrs
            .step_names_with_meta("spec", ["L0_mme_meta", "L39_mme_meta"].into_iter(), true, Some(slot1))
            .expect("monolithic spec meta");
        assert_eq!(sp["L0_mme_meta"], slot1);
        assert_eq!(sp["L39_mme_meta"], slot1 + 39 * mme_moe::WAVE_META_STRIDE_BYTES);
    }
}
