//! The Qwen4-MoE architecture on Intel Gaudi 2 (`model_type: qwen4_moe`).
//!
//! The model: a four-stream hyper-connection residual `{S*H, T}`, gated DeltaNet linear-attention
//! layers with a sigmoid output gate, sparse full-attention layers (an indexer picks the KV
//! groups each query reads), an n-gram embedding (PLE) whose table stays in the checkpoint files
//! on the host, and a routed (or dense-masked) mixture of experts in every layer.
//!
//! The engine that runs it is [`direct`]. This module holds what that engine builds on:
//! - [`graphs`]: the descriptions of the decode, verify and prompt steps, which Direct lowers.
//! - [`packer`], [`resolve_q4_formats`]: the weights in the layout of the kernels, and the formats
//!   that a checkpoint and the options ask for.
//! - `Q4Plan`, [`hbm_plan_report`]: the persistent buffers of a step, and the memory of a load.
//! - `HostPle`: the n-gram tables. The host computes the checkpoint rows of every token and hands
//!   them to the step.
//! - [`mtp`]: the graphs of the checkpoint's own draft head, which no engine runs yet.

use std::collections::{BTreeMap};
use std::path::Path;

use crate::engine::fp8_graph::WeightPrecision;
use crate::engine::fp8_pack::{act_path_of, load_act_table_kept, load_hybrid_moe_act_table, ExtPacker};
use crate::engine::mme_moe;
use crate::engine::packer::WeightPacker;
use crate::engine::qwen4_ple::{find_ple_embedding_prefixes, PleConfig, Qwen4Ple};
use crate::engine::shared::drafts::dflash2::{self, DFlash2};
use crate::engine::shared::kv::KV_CHUNK;
use crate::engine::shared::spec::SpecMethod;
use crate::engine::step_opts::GdnVerify;
use crate::engine::{EngineConfig, GenParams};
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::safetensors::SafetensorsStore;
#[cfg(test)]
use crate::synapse::graph::GraphBuilder;

pub mod graphs;
pub mod insight;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod direct;
#[cfg(all(feature = "rapid-family", target_os = "linux", target_arch = "x86_64"))]
pub(crate) use direct::rapid;
pub(crate) mod ple_storage;
mod readout;
pub mod mtp;
pub mod packer;
#[cfg(test)]
pub mod ref_twin;
use super::host_pick as pick;

pub(crate) use mtp::Q4_MTP_DEFAULT_WIDTHS;

use graphs::{
    validated_ple_layers, HC_NORM_EPS, PLE_CONV_DILATION, PLE_CONV_TAPS, QSA_KERNEL_GROUP, QSA_SELECT_MAX_BLOCKS,
};
use packer::{is_q4_weight_or_table, Qwen4Packer};

/// Cache rows of a context of `max_ctx` prompt rows (whole KV chunks) with `slack` rows of
/// drafter positions past it, rounded up to whole KV chunks.
fn q4_kv_rows(max_ctx: u64, slack: u64) -> u64 {
    crate::verified::align_up(crate::verified::q4_spec_rows(max_ctx, slack), KV_CHUNK)
}

// ------------------------------------------------------------------------------------------------
// Buffer naming
// ------------------------------------------------------------------------------------------------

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
}

fn grow(m: &mut BTreeMap<String, u64>, name: &str, bytes: u64) {
    let e = m.entry(name.to_owned()).or_insert(0);
    *e = (*e).max(bytes);
}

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

    /// Every persistent tensor of a whole-model recipe (per-layer names `L<l>_...`).
    fn add_model_graph(&mut self, gb: &crate::graph::GraphBuilder) {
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
    fn add_step_graph(&mut self, gb: &crate::graph::GraphBuilder) {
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
}

// ------------------------------------------------------------------------------------------------
// Recipes
// ------------------------------------------------------------------------------------------------

/// The host side of the n-gram embedding: one table per PLE layer.
pub(super) struct HostPle {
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

/// Verify widths a drafter runs when `--draft-k` names none: the step picks one per launch from
/// the acceptance so far and each width's measured time (`WidthPolicy`). Rows cost more here than
/// on a dense model (each row routes to its own experts), so a narrow width is in the set.
pub(crate) const Q4_DEFAULT_WIDTHS: [u64; 3] = [1, 3, 7];

/// Opens the checkpoint's spec and checks it is a Qwen4-MoE model this engine runs.
fn load_spec(cfg: &EngineConfig) -> Result<(ModelSpec, String), String> {
    let path = cfg.model_dir.join("config.json");
    let text =
        std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut spec =
        ModelSpec::from_config_json(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
    if spec.family != ModelFamily::Qwen4Moe {
        return Err(format!("Qwen4-MoE: expected a Qwen4-MoE model, got {:?}", spec.family));
    }
    spec.validate()
        .map_err(|e| format!("verified ModelSpec validation failed: {e}"))?;
    if !crate::engine::moe::supported_shape(&spec) {
        return Err(format!(
            "Qwen4-MoE: no kernels for this geometry (hidden={} heads={}q/{}kv head_dim={} \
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
            return Err("Qwen4-MoE: routed MoE refused for this geometry".into())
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
            "Qwen4-MoE: the checkpoint routes with unnormalised top-K weights (norm_topk_prob: false); the routing kernel renormalises the selected experts' weights"
                .into(),
        );
    }
    if (spec.rms_eps - HC_NORM_EPS).abs() > 1e-12 {
        return Err(format!(
            "Qwen4-MoE: the hyper-connection norm kernels use rms_norm_eps {HC_NORM_EPS:e}, the checkpoint asks for {:e}",
            spec.rms_eps
        ));
    }
    let ratio = spec.qwen4.as_ref().map_or(0, |q| q.indexer_compress_ratio);
    if ratio != QSA_KERNEL_GROUP {
        return Err(format!(
            "Qwen4-MoE: the sparse-attention kernels group {QSA_KERNEL_GROUP} tokens per index block, the checkpoint asks for {ratio}"
        ));
    }
    if let Some(q) = spec.qwen4.as_ref().filter(|q| !q.ple_layer_ids.is_empty()) {
        let (k, d) = (q.ple_conv_kernel_size, q.ngram_size);
        if (k, d) != (PLE_CONV_TAPS, PLE_CONV_DILATION) {
            return Err(format!(
                "Qwen4-MoE: the PLE conv kernel runs {PLE_CONV_TAPS} taps at dilation {PLE_CONV_DILATION}, the checkpoint asks for {k} taps at dilation {d} (ple_conv_kernel_size, ngram_size)"
            ));
        }
    }
    Ok(())
}

/// Whether `cfg` may have parallel lanes, for [`check_options`].
fn lanes_policy_ok(cfg: &EngineConfig) -> bool {
    let cal = cfg.fp8_calibrate || cfg.kv_calibrate;
    let verify = crate::engine::lane_verify(&cfg.step, cfg.lanes);
    let ld = crate::engine::lane_drafter(cfg.spec.as_ref().map(|sc| sc.method.lane_kind()), verify);
    crate::core::qwen4::lanes_policy_ok(cfg.moe_lanes, cfg.moe_cache_mb > 0, false, ld, cal)
}

/// What load refuses before touching the card: options this engine does not run yet.
fn check_options(cfg: &EngineConfig) -> Result<(), String> {
    if let Some(sc) = &cfg.spec {
        match &sc.method {
            SpecMethod::DFlash2 { .. } => {}
            SpecMethod::Mtp { tree: None, .. } => {}
            SpecMethod::Mtp { tree: Some(_), .. } => {
                return Err(
                    "Qwen4-MoE: draft trees (--tree) are not wired up for Qwen4-MoE MTP yet; use chain MTP (--spec mtp)"
                        .into(),
                );
            }
            _ => {
                return Err(
                    "Qwen4-MoE: only DFlash2 (--spec dflash2 --draft-model <dir>) and native MTP (--spec mtp) are wired up for Qwen4-MoE"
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
            "Qwen4-MoE: --mtp-gate requires --spec dflash2 --draft-model <dir>".into(),
        );
    }
    if cfg.moe_cache_mb > 0 {
        return Err(
            "Qwen4-MoE: a capped expert cache (--moe-cache-mb) is not wired up for Qwen4-MoE yet; every expert is resident in HBM"
                .into(),
        );
    }
    if cfg.step.gdn_verify_asked && cfg.step.gdn_verify == GdnVerify::Mme {
        return Err(
            "Qwen4-MoE: --gdn-verify mme is not wired up for Qwen4-MoE yet; use checkpoint or replay"
                .into(),
        );
    }
    if cfg.lanes > 1 && !lanes_policy_ok(cfg) {
        if !cfg.moe_lanes {
            return Err(
                "Qwen4-MoE: parallel lanes disabled by --moe-lanes=off (moe_lanes=false)".into(),
            );
        }
        if cfg.fp8_calibrate || cfg.kv_calibrate {
            return Err(
                "Qwen4-MoE: calibration runs one request at a time (--parallel 1)".into(),
            );
        }
        return Err(
            "Qwen4-MoE: the requested drafter or verify form is not supported for parallel lanes"
                .into(),
        );
    }
    Ok(())
}

/// The formats `cfg` asks for, set in `spec`, with the activation scales they need from the table.
/// The routed experts scale their rows as they run, so none of their sites has to be in it.
pub(in crate::engine::qwen4) fn resolve_q4_formats(
    cfg: &EngineConfig,
    spec: &mut ModelSpec,
) -> Result<BTreeMap<String, crate::fp8::ActScale>, String> {
    use crate::verified::{
        q4_decide_fp8, q4_is_fp8_refuse, q4_is_fp8_run, Q4Fp8Decision, Q4PrecReq,
    };
    let precision = cfg.precision.form(spec.family);
    if precision == WeightPrecision::HybridMoeFp8 {
        // TODO(rusty-bends-overhaul): extend Q4PrecReq / q4_decide_fp8 with HybridMoeFp8
        if cfg.fp8_calibrate {
            return Err(
                "Qwen4-MoE: an FP8 calibration pass measures the BF16 graphs: run it with --precision bf16 or auto"
                    .into(),
            );
        }
        if !spec.moe_routed {
            return Err(
                "Qwen4-MoE: --precision hybrid-moe-fp8 requires routed MoE (--moe-form auto or routed), not --moe-form dense"
                    .into(),
            );
        }
        spec.fp8_weights = false;
        spec.fp8_moe_experts = true;
        crate::engine::lm_head::resolve(cfg.lm_head, spec, cfg.verbose)?;
        let path = act_path_of(cfg);
        let env_set = std::env::var_os("GAUDIUM_FP8_ACT").is_some_and(|v| !v.is_empty());
        let (act, kept) = if cfg.fp8_act.is_some() || env_set || path.is_file() {
            load_hybrid_moe_act_table(&path, spec)?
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
    let table_res = if need_probe && !cfg.fp8_calibrate {
        Some(load_act_table_kept(&path, spec))
    } else {
        None
    };
    let has_table = table_res.as_ref().is_some_and(Result::is_ok);
    let decision = q4_decide_fp8(req, cfg.fp8_calibrate, spec.fp8_quantized, has_table);
    if q4_is_fp8_refuse(decision) {
        return match decision {
            Q4Fp8Decision::Q4RefuseCalFp8 => Err(
                "Qwen4-MoE: an FP8 calibration pass measures the BF16 graphs: run it with --precision bf16 or auto"
                    .into(),
            ),
            Q4Fp8Decision::Q4RefuseNoTable => match table_res {
                Some(Err(e)) => Err(e),
                _ => Err(format!(
                    "Qwen4-MoE: FP8 weights need this model's activation-scale table at {}. \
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

/// The drafter `cfg` asks for (DFlash2, or the checkpoint's MTP head), checked against the model, and
/// the rows it may write past the served context.
type Drafters = (Option<DFlash2>, Option<mtp::Q4MtpCfg>, u64);

fn open_drafters(cfg: &EngineConfig, spec: &ModelSpec) -> Result<Drafters, String> {
    let method = cfg.spec.as_ref().map(|sc| (&sc.method, &sc.draft_k));
    let df2 = match method {
        Some((SpecMethod::DFlash2 { draft_model }, _)) => Some(DFlash2::open(draft_model, spec)?),
        _ => None,
    };
    let mtp_cfg = match method {
        Some((SpecMethod::Mtp { draft_vocab, .. }, draft_k)) => {
            let nvd = if *draft_vocab > 0 {
                *draft_vocab
            } else {
                cfg.step
                    .draft_rows(spec.vocab, crate::engine::shared::drafts::draft_vocab::DV_TAIL)?
            };
            Some(mtp::Q4MtpCfg::validate(spec, draft_k, nvd)?)
        }
        _ => None,
    };
    let slack = df2
        .as_ref()
        .map_or(0, |d| d.cfg.block)
        .max(mtp_cfg.as_ref().map_or(0, |m| m.slack_rows));
    Ok((df2, mtp_cfg, slack))
}

/// Why a context of `max_ctx`, planned as `lmax` positions with `slack` rows of a drafter, is past
/// what the block selection ranks; `None` when it is not.
// TODO(rusty-bends-overhaul): `None` exactly when `q4_qsa_blocks_fit` holds for `lmax`.
fn context_refusal(max_ctx: u64, lmax: u64, slack: u64) -> Option<String> {
    if crate::verified::q4_qsa_blocks_fit(lmax, QSA_KERNEL_GROUP, QSA_SELECT_MAX_BLOCKS) {
        return None;
    }
    // (the message only: --max-ctx is rounded up to whole KV chunks, the drafter's rows
    // are added and the sum is rounded up again)
    let top = (QSA_SELECT_MAX_BLOCKS * QSA_KERNEL_GROUP) / KV_CHUNK * KV_CHUNK;
    let largest = (top - slack) / KV_CHUNK * KV_CHUNK;
    Some(format!(
        "Qwen4-MoE: --max-ctx {max_ctx} plans {lmax} positions{}, {} index blocks of {QSA_KERNEL_GROUP} tokens; the sparse-attention block selection ranks at most {QSA_SELECT_MAX_BLOCKS} ({} positions): use --max-ctx {} or less",
        if slack > 0 { format!(" (with {slack} rows of drafter slack)") } else { String::new() },
        lmax.div_ceil(QSA_KERNEL_GROUP),
        QSA_SELECT_MAX_BLOCKS * QSA_KERNEL_GROUP,
        largest
    ))
}

/// What the checkpoint and the options say of a load before any engine plans it: the model is
/// one the kernels compute, the drafter fits it, and the block selection ranks the context.
/// It reads no kernel, recipe or card. The Direct owner of the alias plans the memory
/// (`Route::check_memory`). `Err` is a configuration it could not read; the load reports that.
pub(in crate::engine) fn launch_check(cfg: &EngineConfig) -> Result<crate::engine::LaunchCheck, String> {
    use crate::engine::LaunchCheck;
    check_options(cfg)?;
    let (mut spec, _) = load_spec(cfg)?;
    validated_ple_layers(&spec)?;
    let (_, _, slack) = open_drafters(cfg, &spec)?;
    let max_ctx = crate::verified::align_up(cfg.max_ctx.max(KV_CHUNK), KV_CHUNK);
    let lmax = q4_kv_rows(max_ctx, slack);
    if let Some(why) = context_refusal(max_ctx, lmax, slack) {
        return Ok(LaunchCheck::Refused(why));
    }
    // (as Direct resolves them: its routed experts scale their rows as they run)
    resolve_q4_formats(cfg, &mut spec)?;
    Ok(LaunchCheck::Passed(format!(
        "context {max_ctx} ({lmax} positions) is within the block selection's {} positions; its Direct owner plans its memory",
        QSA_SELECT_MAX_BLOCKS * QSA_KERNEL_GROUP
    )))
}

/// The itemised device memory of the one-row plan of a [`KV_CHUNK`] context without a drafter, and its
/// total.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn hbm_plan_report(spec: &ModelSpec) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    direct::Options::TOKEN.plan_report(spec)
}

#[cfg(test)]
pub(in crate::engine) mod tests {
    use super::*;
    use std::collections::BTreeSet;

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
        assert_eq!(classify(dflash2::DV_HEAD), BufKind::Weight);
        assert_eq!(classify(dflash2::DV_IDS), BufKind::Weight);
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

    /// The start check refuses a context past the block selection's limit, with the drafter's rows
    /// counted, and passes the native one. It takes a folder with nothing but the model's
    /// description, and no kernels: it opens no weights, graph or recipe cache, whatever the card.
    #[test]
    fn launch_check_refuses_a_context_past_the_block_limit() {
        use crate::engine::{launch_check, LaunchCheck};
        let dir = std::env::temp_dir().join(format!("gaudium-q4-launch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), SPEC_35B_JSON).unwrap();
        let recipes = dir.join("recipes");
        let mut cfg = EngineConfig::new(dir.clone(), dir.join("no-kernels"));
        (cfg.no_cache, cfg.cache_dir) = (false, Some(recipes.clone()));
        // (the Direct owner sizes the load, so the card's memory changes no answer here)
        let check = |cfg: &EngineConfig| {
            let of = |card| launch_check(cfg, card).map(Option::unwrap);
            let answer = of(None);
            assert_eq!(answer, of(Some(1)));
            assert_eq!(answer, of(Some(crate::engine::direct_hbm::TEST_CARD_BYTES)));
            assert!(!recipes.exists());
            answer
        };
        cfg.max_ctx = 1_048_576;
        let LaunchCheck::Passed(line) = check(&cfg).unwrap() else {
            panic!("the native context was refused")
        };
        assert!(line.contains("1048576") && line.contains("Direct owner"), "{line}");
        let top = QSA_SELECT_MAX_BLOCKS * QSA_KERNEL_GROUP;
        cfg.max_ctx = top;
        assert!(matches!(check(&cfg), Ok(LaunchCheck::Passed(_))));
        cfg.max_ctx = top + 1;
        let Ok(LaunchCheck::Refused(why)) = check(&cfg) else {
            panic!("a context past the block limit passed")
        };
        assert!(why.contains(&format!("ranks at most {QSA_SELECT_MAX_BLOCKS}")), "{why}");
        assert!(why.contains(&format!("use --max-ctx {top} or less")), "{why}");

        // the drafter's rows count, and it and its settings are checked against the checkpoint
        let mtp = |k| crate::engine::shared::spec::SpecConfig {
            method: SpecMethod::Mtp { tree: None, reference: Vec::new(), draft_vocab: 0 },
            draft_k: vec![k],
        };
        (cfg.max_ctx, cfg.spec) = (top, Some(mtp(3)));
        assert!(check(&cfg).is_err(), "the checkpoint has no head to draft with");
        let config = SPEC_35B_JSON.replacen("\"rms_norm_eps\"", "\"mtp_num_hidden_layers\": 1, \"rms_norm_eps\"", 1);
        std::fs::write(dir.join("config.json"), config).unwrap();
        let Ok(LaunchCheck::Refused(why)) = check(&cfg) else { panic!("the drafter's rows were not counted") };
        assert!(why.contains("rows of drafter slack"), "{why}");
        cfg.max_ctx = KV_CHUNK;
        assert!(matches!(check(&cfg), Ok(LaunchCheck::Passed(_))));
        cfg.spec = Some(mtp(mtp::Q4_MTP_MAX_DRAFTS + 1));
        assert!(check(&cfg).is_err());

        // a table is asked for only where Direct needs one: its experts scale their rows as they run
        cfg.spec = None;
        cfg.precision = WeightPrecision::HybridMoeFp8;
        assert!(matches!(check(&cfg), Ok(LaunchCheck::Passed(_))));
        cfg.precision = WeightPrecision::Fp8All;
        assert!(check(&cfg).unwrap_err().contains("activation-scale table"));

        // a checkpoint the kernels compute differently
        cfg.precision = WeightPrecision::Bf16;
        let other = SPEC_35B_JSON.replacen("\"rms_norm_eps\"", "\"norm_topk_prob\": false, \"rms_norm_eps\"", 1);
        assert_ne!(other, SPEC_35B_JSON);
        std::fs::write(dir.join("config.json"), other).unwrap();
        assert!(check(&cfg).unwrap_err().contains("norm_topk_prob"));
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

        let mut optout_lanes = lanes;
        optout_lanes.moe_lanes = false;
        assert!(check_options(&optout_lanes).is_err());
        let optout_single = EngineConfig {
            moe_lanes: false,
            ..base()
        };
        assert!(check_options(&optout_single).is_ok());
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
        let (lmax, nch) = (3 * KV_CHUNK, 3);
        let g_step = graphs::build_q4_direct_decode_step_graph(&spec, lmax, nch);
        let views = g_step.node_io_views();
        let fused = views.iter().filter(|n| n.guid == "gaudium_hc_comb_norm").count();
        let un_comb = views.iter().filter(|n| n.guid == "gaudium_hc_combine").count();
        let un_norm = views.iter().filter(|n| n.guid == "gaudium_hc_norm").count();
        // 40 layers x 2 HC writes = 80 fused combine+norm nodes, 0 standalone combine nodes.
        assert_eq!(fused, (spec.n_layers as usize) * 2);
        assert_eq!(un_comb, 0);
        // Standalone hc_norm remains only for layer 0 ahc_norm + PLE (ple_nk, ple_nc, and post-PLE ahc_norm).
        assert_eq!(un_norm, 4);

        let mut g_spec = GraphBuilder::new("verify");
        graphs::append_q4_spec_trunk_verify_slots(&mut g_spec, &spec, lmax, nch, &[8], 8, true, true, true);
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

    /// The graphs of the native MTP head build, and the names of their weights and caches are its own.
    #[test]
    fn mtp_graphs_name_their_weights_and_caches() {
        let spec = spec_35b_mtp();
        let mcfg = mtp::Q4MtpCfg::validate(&spec, &[1, 3], 98_304).unwrap();
        let lmax = q4_kv_rows(KV_CHUNK, mcfg.slack_rows);
        let nch = lmax / KV_CHUNK;
        let names = |g: &GraphBuilder| -> BTreeSet<String> {
            g.checked_node_io_views().unwrap();
            g.persistent_tensor_specs().into_iter().map(|s| s.0).collect()
        };
        let step = |t| mtp::build_q4_spec_mtp_step_graph_with(&spec, lmax, nch, t, mcfg.kd, mcfg.ckpt_slots(), mcfg.nvd, true, &[]);
        let image = names(&mtp::build_q4_mtp_ctx_graph_image(&spec, 64, lmax, nch, &[]));
        assert!(image.contains("x0") && !image.contains("mtp_ctx_ids") && !image.contains("embed_table"));
        let mut all = image;
        all.extend(names(&mtp::build_q4_mtp_ctx_graph(&spec, 64, lmax, nch, &[])));
        all.extend(names(&mtp::build_q4_mtp_first_graph(&spec, lmax, nch, mcfg.kd, mcfg.nvd, &[])));
        all.extend([2, 4].into_iter().flat_map(|t| names(&step(t))));
        for w in [
            "mtp_w_e", "mtp_w_h", "mtp_W_fc_e", "mtp_W_fc_h", "mtp_F_hc_norm_w", "mtp_F_hc_W_dn", "mtp_F_hc_W_up", "mtp_W_lmd",
            "mtp_dv_ids", "mtp_fpos", "mtp_fz_k", "mtp_fz_v", "mtp_fz_ik", "mtp_zero", "M_W_qg", "M_EW12",
        ] {
            assert!(all.contains(w) && mtp::is_q4_mtp_weight(w) && classify(w) == BufKind::Weight, "{w}");
        }
        for kv in ["M_kcache", "M_vcache", "M_ikcache", "M_ibcache"] {
            assert!(all.contains(kv) && mtp::is_q4_mtp_kv(kv) && classify(kv) == BufKind::Kv, "{kv}");
        }
        // DFlash2's `zero_slot` must never be claimed as an MTP weight.
        assert!(!mtp::is_q4_mtp_weight("zero_slot"));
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
    }

    #[test]
    fn fp8_dense_fusion_drops_cast_and_fp8_gemm_counts_and_keeps_bf16_intact() {
        let bf16_spec = spec_35b();
        let mut fp8_spec = spec_35b();
        fp8_spec.fp8_weights = true;
        let nl = fp8_spec.n_layers as usize; // 40 (30 GDN + 10 QSA)
        let n_gdn = fp8_spec.n_linear_layers() as usize;
        let n_qsa = fp8_spec.n_full_attention_layers() as usize;

        let count = |g: &crate::graph::GraphBuilder, guid: &str| {
            g.node_io_views().iter().filter(|n| n.guid == guid).count()
        };

        // 1. FP8 decode of one row:
        //    - convert_to_fp8_bf16 drops from 160 (4*40) to 80 (only L_h + L_h2; 40 L_core + 40 L_ms fused).
        //    - fp8_gemm_bf16 drops from 220 (30*5 + 10*7) to 100 (W_o, W_gate, W_up -> pure 2-input gemm).
        let g_fp8 = graphs::build_q4_direct_decode_step_graph(&fp8_spec, 4096, 1);
        assert_eq!(count(&g_fp8, "convert_to_fp8_bf16"), 2 * nl);
        assert_eq!(count(&g_fp8, "fp8_gemm_bf16"), n_gdn + 3 * n_qsa + nl);
        assert_eq!(count(&g_fp8, "gaudium_gdn_one_fp8"), n_gdn);
        assert_eq!(count(&g_fp8, "gaudium_gdn_one"), 0);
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
        let g_b2 = graphs::build_q4_direct_batched_decode_step_graph(&fp8_spec, 4096, 1, 2);
        assert_eq!(count(&g_b2, "convert_to_fp8_bf16"), 2 * nl);
        assert_eq!(count(&g_b2, "fp8_gemm_bf16"), n_gdn + 3 * n_qsa + nl);
        assert_eq!(count(&g_b2, "gaudium_gdn_one_fp8"), 2 * n_gdn);
        assert_eq!(count(&g_b2, "gaudium_attn_post_f32_fp8"), 2 * n_qsa);
        assert_eq!(count(&g_b2, "gaudium_moe_act_fp8"), nl);
        assert_eq!(count(&g_b2, "gaudium_hc_comb_norm_fp8"), nl);

        // 3. Hybrid-moe-fp8 (BF16 dense + FP8 MoE) and BF16 keep dense projections completely
        //    untouched (zero dense-FP8 fused kernels or `_eff`).
        let g_bf16 = graphs::build_q4_direct_decode_step_graph(&bf16_spec, 4096, 1);
        assert_eq!(count(&g_bf16, "convert_to_fp8_bf16"), 0);
        assert_eq!(count(&g_bf16, "fp8_gemm_bf16"), 0);
        assert_eq!(count(&g_bf16, "gaudium_gdn_one_fp8"), 0);
        assert_eq!(count(&g_bf16, "gaudium_attn_post_f32_fp8"), 0);
        assert_eq!(count(&g_bf16, "gaudium_moe_act_fp8"), 0);
        assert_eq!(count(&g_bf16, "gaudium_hc_comb_norm_fp8"), 0);
        assert_eq!(count(&g_bf16, "gaudium_hc_combine_fp8"), 0);
        assert_eq!(count(&g_bf16, "gaudium_hc_comb_norm"), 2 * nl);

        let mut hybrid_spec = spec_35b();
        hybrid_spec.fp8_weights = false;
        hybrid_spec.fp8_moe_experts = true;
        let g_hyb = graphs::build_q4_direct_decode_step_graph(&hybrid_spec, 4096, 1);
        assert_eq!(count(&g_hyb, "convert_to_fp8_bf16"), 0);
        assert_eq!(count(&g_hyb, "fp8_gemm_bf16"), 0);
        assert_eq!(count(&g_hyb, "gaudium_gdn_one_fp8"), 0);
        assert_eq!(count(&g_hyb, "gaudium_attn_post_f32_fp8"), 0);
        assert_eq!(count(&g_hyb, "gaudium_moe_act_fp8"), 0);
        assert_eq!(count(&g_hyb, "gaudium_hc_comb_norm_fp8"), 0);
        assert_eq!(count(&g_hyb, "gaudium_hc_combine_fp8"), 0);
        assert_eq!(count(&g_hyb, "gaudium_moe_wave_plan_fp8"), nl);
        assert!(!g_hyb.persistent_tensor_specs().iter().any(|s| s.0.ends_with("_eff")));
    }

    #[test]
    fn wave_mme_defers_w_down_only_for_full_fp8_and_preserves_bf16_hybrid_order() {
        use crate::graph::NodeId;
        // Full FP8 (`fp8_weights = true`) defers `fp8_gemm_bf16` W_down after `last_w3` with a
        // `last_w3 -> W_down` control edge; BF16 and hybrid-moe-fp8 keep BF16 W_down before Wave 0
        // W12.
        for (label, fp8_w, fp8_e, expect_defer) in [
            ("bf16", false, false, false),
            ("hybrid", false, true, false),
            ("fp8", true, true, true),
        ] {
            let mut spec = spec_35b();
            spec.fp8_weights = fp8_w;
            spec.fp8_moe_experts = fp8_e;
            let g = graphs::build_q4_direct_decode_step_graph(&spec, 4096, 1);
            let views = g.node_io_views();
            let deps = g.dep_groups();

            let idx_of = |name: &str| {
                views
                    .iter()
                    .position(|n| n.name == name)
                    .unwrap_or_else(|| panic!("missing node {name} ({label})"))
            };
            let w_down = NodeId(idx_of("L0_mo_gemm"));
            let mw_comb = idx_of("L0_mw_comb");
            let geom = mme_moe::wave_geometry(spec.experts_per_tok, 1, spec.n_experts).unwrap();
            let w0_prefix = if geom.n_waves == 1 {
                "L0_mw_w12_".to_string()
            } else {
                "L0_mw_w0_w12_".to_string()
            };
            let last_w3_prefix = if geom.n_waves == 1 {
                "L0_mw_w3_".to_string()
            } else {
                format!("L0_mw_w{}_w3_", geom.n_waves - 1)
            };

            let wave0_w12: Vec<NodeId> = views
                .iter()
                .enumerate()
                .filter(|(_, n)| n.name.starts_with(&w0_prefix))
                .map(|(i, _)| NodeId(i))
                .collect();
            let last_w3: Vec<NodeId> = views
                .iter()
                .enumerate()
                .filter(|(_, n)| n.name.starts_with(&last_w3_prefix))
                .map(|(i, _)| NodeId(i))
                .collect();
            assert!(!wave0_w12.is_empty(), "{label}: empty wave0_w12");
            assert!(!last_w3.is_empty(), "{label}: empty last_w3");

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
                    "{label}: expected last_w3 ({last_w3_max}) < W_down ({}) < mw_comb ({mw_comb})",
                    w_down.0
                );
                assert!(
                    !w_down_blocks_wave0,
                    "{label}: deferred W_down must not block Wave 0 W12"
                );
                assert!(
                    last_w3_blocks_w_down,
                    "{label}: missing last_w3 -> W_down control edge"
                );
            } else {
                assert!(
                    w_down.0 < w0_min,
                    "{label}: expected non-deferred W_down ({}) < wave0_w12 ({w0_min})",
                    w_down.0
                );
                assert!(
                    w_down_blocks_wave0,
                    "{label}: non-deferred W_down must be in dense_mme_before"
                );
                assert!(
                    !last_w3_blocks_w_down,
                    "{label}: non-deferred W_down must not have last_w3 -> W_down edge"
                );
            }
        }
    }

    #[test]
    fn resolve_q4_formats_enforces_verified_policy() {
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
        let act = resolve_q4_formats(&cfg, &mut spec).unwrap();
        assert!(spec.fp8_weights);
        assert_eq!(act.len(), 200);

        // Explicit FP8 + calibrate -> refused
        let mut spec = spec_35b();
        cfg.precision = WeightPrecision::Fp8All;
        cfg.fp8_calibrate = true;
        assert!(resolve_q4_formats(&cfg, &mut spec).is_err());

        // Auto + calibrate -> BF16
        let mut spec = spec_35b();
        cfg.precision = WeightPrecision::Auto;
        cfg.fp8_calibrate = true;
        let act = resolve_q4_formats(&cfg, &mut spec).unwrap();
        assert!(!spec.fp8_weights && act.is_empty());

        // Explicit FP8 without L0_me -> the expert scales its rows as it runs
        std::fs::write(&path, txt.replace("L0_me 2 30.0 1.0\n", "")).unwrap();
        let mut spec = spec_35b();
        cfg.precision = WeightPrecision::Fp8All;
        cfg.fp8_calibrate = false;
        assert_eq!(resolve_q4_formats(&cfg, &mut spec).unwrap().len(), 199);
        assert!(spec.fp8_weights);

        // Explicit FP8 with missing file -> refused
        std::fs::remove_file(&path).unwrap();
        let mut spec = spec_35b();
        assert!(resolve_q4_formats(&cfg, &mut spec).is_err());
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
    fn resolve_q4_formats_hybrid_moe_fp8_and_lm_head_policy() {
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
        let act = resolve_q4_formats(&cfg, &mut spec).unwrap();
        assert!(!spec.fp8_weights && spec.fp8_moe_experts && spec.has_fp8_moe());
        assert_eq!(spec.lm_head, LmHeadPrecision::Fp8);
        assert_eq!(act.len(), 80);

        // Hybrid + --lm-head fp8-amax -> accepted
        cfg.lm_head = LmHeadPrecision::Fp8Amax;
        let mut spec = spec_35b();
        resolve_q4_formats(&cfg, &mut spec).unwrap();
        assert_eq!(spec.lm_head, LmHeadPrecision::Fp8Amax);

        // Hybrid + --fp8-calibrate -> refused
        cfg.fp8_calibrate = true;
        let mut spec = spec_35b();
        assert!(resolve_q4_formats(&cfg, &mut spec).is_err());
        cfg.fp8_calibrate = false;

        // Hybrid + dense MoE (`--moe-form dense`) -> refused
        let mut spec = spec_35b();
        spec.moe_routed = false;
        let err = resolve_q4_formats(&cfg, &mut spec).unwrap_err();
        assert!(err.contains("routed MoE"), "{err}");

        // Hybrid with no --fp8-act and absent default path -> succeeds with empty act (for Wave MME tile<=2048)
        let mut cfg_no_act = EngineConfig::new(
            std::env::temp_dir().join(format!("gaudium_absent_model_{nanos}")),
            std::path::PathBuf::new(),
        );
        cfg_no_act.precision = WeightPrecision::HybridMoeFp8;
        cfg_no_act.lm_head = LmHeadPrecision::Fp8;
        let mut spec = spec_35b();
        let act = resolve_q4_formats(&cfg_no_act, &mut spec).unwrap();
        assert!(!spec.fp8_weights && spec.fp8_moe_experts && act.is_empty());
        assert_eq!(spec.lm_head, LmHeadPrecision::Fp8);

        // Hybrid with explicitly missing --fp8-act -> refused immediately
        std::fs::remove_file(&path).unwrap();
        let mut spec = spec_35b();
        assert!(resolve_q4_formats(&cfg, &mut spec).is_err());

        // Plain BF16 + --lm-head fp8 -> refused
        let mut cfg_bf16 = EngineConfig::new(std::path::PathBuf::new(), std::path::PathBuf::new());
        cfg_bf16.precision = WeightPrecision::Bf16;
        cfg_bf16.lm_head = LmHeadPrecision::Fp8;
        let mut spec = spec_35b();
        let err = resolve_q4_formats(&cfg_bf16, &mut spec).unwrap_err();
        assert!(err.contains("trunk runs BF16"), "{err}");
    }

    /// Pins the per-row bytes of a gathered-QSA core for Qwen4-35B-A3B at three contexts, and how many
    /// of its rows `Q4_QSA_GATHER_WS_BUDGET` (1.5 GiB) holds.
    #[test]
    fn qsa_gather_budget_holds_the_rows_of_every_step() {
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

        // 256 rows up to 253,952 positions, 128 at 512K: a step has at most a few dozen.
        let budget = graphs::Q4_QSA_GATHER_WS_BUDGET;
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(2048, rb_c8, budget), 256);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(2048, rb_c62, budget), 256);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(1024, rb_c62, budget), 256);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(512, rb_c62, budget), 256);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(256, rb_c62, budget), 256);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(64, rb_c62, budget), 64);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(1, rb_c62, budget), 1);
        assert_eq!(crate::core::qwen4::qsa_gather_subtile(2048, rb_c128, budget), 128);
    }
}
