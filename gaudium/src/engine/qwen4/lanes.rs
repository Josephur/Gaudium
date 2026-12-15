//! Batched multi-lane serving and memory planning for [`super::Qwen4Engine`].
//!
//! Each lane `0..n` owns private KV caches (`L*_` and drafter/MTP `M_*`/`D*_`), ping-pong recurrent
//! state pairs (`L*_S`, `L*_cs`, `L*_ps`), state checkpoints (`L*_cs_ckpt`, `L*_S_ckpt`,
//! `L*_ps_ck`, `sp_rp_first`), GDN replay rings (`L*_rpk`, `L*_rpd`, `L*_rpg`), sampler parameter
//! buffers (`samp_f`, `samp_i`), and parity-indexed speculative step IO (`sp_ids`, `sp_cur`,
//! `sp_a`, `sp_emit`, `sp_gate`).
//!
//! Shared engine weights (`W_*`, `embed_table`, `W_lm`, `rope_c`, `rope_s`, `sp_parent`, `sp_depth`,
//! `zero_slot`, drafter weights, MTP weights) stay shared read-only. Multi-slot steps run linear
//! projections, routed MoE, norms, and LM head once over packed batch rows, while QSA sparse
//! attention and GDN/PLE recurrence execute per slot against each lane's own buffers and active
//! `q4_active_ctx(nch, lmax)` block count.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::core::budget::SequenceBudget;
use crate::core::lanes::{
    batch_chunks, slot_fits, step_chunk_counts, step_chunks, LaneSched, LaneTable,
};
use crate::verified::LaneTurn;
use crate::engine::qwen3::lanes_rt::slot_pfx;
use crate::engine::qwen3::spec::dflash2::{self, DFlash2Cfg};
use crate::engine::qwen3::spec::dspine::DSpineLane;
use crate::engine::qwen3::spec::WidthPolicy;
use crate::engine::qwen3::KV_CHUNK;
use crate::engine::insight::{Handing, SlotOut, SlotStep};
use crate::engine::qwen4_ple::PleContext;
use crate::engine::{FeedHead, GenParams, GenReport, LaneDone, LaneFeed, LaneJob, LaneOut, LaneView};
use crate::model_spec::ModelSpec;
use crate::synapse::device::{DeviceEvent, HbmArena, HpuDevice, PinnedBuf};
use crate::synapse::ffi::SynapseApi;
use crate::synapse::graph::{CompiledRecipe, GraphBuilder, PreparedLaunch};
use crate::synapse::recipe_cache::RecipeCache;

use super::graphs::{
    build_q4_batched_decode_step_graph_mode, build_q4_spec_dflash2_mtp_gate_step_graph_slots_mode,
    build_q4_spec_dflash2_step_graph_slots_mode, q4_batched_step_name_prec,
    q4_spec_df2_step_name_prec,
};
#[cfg(test)]
use super::graphs::{
    build_q4_batched_decode_step_graph_with, build_q4_spec_dflash2_mtp_gate_step_graph_slots,
    build_q4_spec_dflash2_step_graph_slots,
};
use super::mtp::{self, build_q4_spec_mtp_step_graph_slots_mode, q4_spec_mtp_step_name_prec};
#[cfg(test)]
use super::mtp::build_q4_spec_mtp_step_graph_slots;
use super::{classify_step, mib, planned_bytes, BufKind, Q4Drafter, Qwen4Engine};

/// Maximum prepared batched launches kept per engine before clearing.
const LAUNCH_CACHE: usize = 128;

/// Alignment unit for scalar IO buffers in device memory.
pub(super) const IO_SCALAR: u64 = 256;

pub use crate::core::lanes::slot_bound;

fn is_q4_slot_bound_rest(rest: &str) -> bool {
    matches!(
        classify_step(rest).0,
        BufKind::Kv | BufKind::Pair { .. } | BufKind::Ckpt
    ) || dflash2::is_drafter_kv(rest)
        || rest == "df_nofix"
        || matches!(
            rest,
            "cursor"
                | "cursor_out"
                | "ids"
                | "next_ids"
                | "a_in"
                | "a_out"
                | "emitted"
                | "mtp_gate_id"
                | "rp_first"
                | "samp_f"
                | "samp_i"
        )
}

fn is_q4_slot_bound(name: &str) -> bool {
    let rest = slot_bound(name).map_or(name, |(_, rest)| rest);
    is_q4_slot_bound_rest(rest)
}

fn is_batched_io_global(name: &str) -> bool {
    matches!(
        name,
        "ids" | "tokens" | crate::engine::sampler::SAMP_RSEL
    )
}

/// Which step family a [`Q4StepKey`] runs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum Q4StepKind {
    K0 { b: u64, sampled: bool },
    Spec { widths: Vec<u64>, replay: bool },
    /// Greedy DFlash2 verification at slot 0, one device-sampled row at slot 1.
    DFlashPlain { width: u64 },
}

/// Key identifying a compiled batched step recipe.
pub(super) type Q4StepKey = (Q4StepKind, u64);

/// Key identifying a prepared launch binding (`recipe_key`, `slot_lanes`, `slot_parities`).
/// A prepared batched launch: its step, its lanes and their parities, and the buffer of each
/// tapped tensor it writes (`insight::launch_lanes`; always 0 without taps).
type LaunchKey = (Q4StepKey, Vec<u8>, Vec<u8>, u8);

/// Speculative drafter parameters needed by [`Q4LanePlan`] and graph builders (device-free).
#[derive(Debug, Clone)]
pub(super) enum Q4LaneDraftCfg {
    DFlash2 {
        cfg: DFlash2Cfg,
        mtp_gate: bool,
    },
    Mtp {
        cfg: mtp::Q4MtpCfg,
    },
}

impl Q4LaneDraftCfg {
    pub fn block(&self) -> u64 {
        match self {
            Self::DFlash2 { cfg, .. } => cfg.block,
            Self::Mtp { cfg } => cfg.ckpt_slots(),
        }
    }

    pub fn has_gate(&self) -> bool {
        matches!(self, Self::DFlash2 { mtp_gate: true, .. })
    }
}

/// Complete specification needed to describe any batched Qwen4 step graph.
#[derive(Debug, Clone)]
pub(super) struct Q4LaneFamily {
    pub fp8: bool,
    pub fp8_moe: bool,
    pub lm_head: crate::engine::lm_head::LmHeadPrecision,
    pub gdn_fast: bool,
    pub replay: bool,
    pub mme_wave: bool,
    pub ks: Vec<u64>,
    pub draft: Option<Q4LaneDraftCfg>,
    /// The step taps' tensors the batched step graphs make persistent (`insight::exposed`, with
    /// every slot's prefix): none without taps.
    pub tapped: Vec<String>,
}

impl Q4LaneFamily {
    // TODO(rusty-bends-overhaul): only a planned BF16 replay width can share a launch
    // with a plain row. Context radar reads each slot's separate query tensor.
    fn pairs_plain(&self, n: usize, sampled: bool) -> bool {
        n == 2
            && sampled
            && self.mme_wave
            && self.replay
            && !self.fp8
            && !self.fp8_moe
            && self.lm_head == crate::engine::lm_head::LmHeadPrecision::Bf16
            && self.tapped.iter().all(|name| name.ends_with("_qb"))
            && matches!(&self.draft, Some(Q4LaneDraftCfg::DFlash2 { cfg, mtp_gate: false })
                if cfg.block == 8)
    }

    fn pair_keys(&self, spec: &ModelSpec, n: usize, sampled: bool) -> Vec<Q4StepKey> {
        if !self.pairs_plain(n, sampled) {
            return Vec::new();
        }
        let Some(Q4LaneDraftCfg::DFlash2 { cfg, .. }) = &self.draft else {
            return Vec::new();
        };
        self.ks.iter()
            .filter_map(|k| k.checked_add(1))
            .filter(|&w| super::graphs::q4_df2_plain_ok(spec, cfg, w))
            .map(|width| (Q4StepKind::DFlashPlain { width }, 1))
            .collect()
    }

    pub fn rows(&self) -> (u64, u64) {
        if self.ks.is_empty() {
            (1, 1)
        } else {
            (self.ks[0] + 1, self.ks[self.ks.len() - 1] + 1)
        }
    }

    pub fn narrow_k(&self) -> u64 {
        self.ks.first().copied().unwrap_or(0)
    }

    pub fn wide_k(&self) -> u64 {
        self.ks.last().copied().unwrap_or(0)
    }

    /// Generates all sorted `widths` tuples (widest first) for `b` active speculative slots.
    pub fn slot_rows(&self, b: u64) -> Vec<Vec<u64>> {
        let (narrow, wide) = self.rows();
        let mut out = Vec::new();
        let b_usz = b as usize;
        for n_wide in (0..=b_usz).rev() {
            let mut v = vec![wide; n_wide];
            v.extend(std::iter::repeat_n(narrow, b_usz - n_wide));
            if !out.contains(&v) {
                out.push(v);
            }
        }
        // When `b == 1` and `--draft-k` has a middle width (`[1, 3, 7]`), include it so pinned widths work.
        if b == 1 {
            for &k in &self.ks {
                let v = vec![k + 1];
                if !out.contains(&v) {
                    out.push(v);
                }
            }
        }
        out
    }

    /// Distinct verify row widths present in the compiled recipes for `b` active speculative slots.
    pub fn slot_widths_for(&self, b: u64) -> Vec<u64> {
        let mut widths = Vec::new();
        for tuple in self.slot_rows(b) {
            for w in tuple {
                if !widths.contains(&w) {
                    widths.push(w);
                }
            }
        }
        widths.sort_unstable();
        widths
    }

    pub fn name(&self, key: &Q4StepKey) -> String {
        match &key.0 {
            Q4StepKind::DFlashPlain { width } => super::graphs::q4_df2_plain_step_name(*width),
            Q4StepKind::K0 { b, sampled } => q4_batched_step_name_prec(
                *b,
                key.1,
                *sampled,
                self.fp8,
                self.fp8_moe,
                self.lm_head,
                self.mme_wave,
            ),
            Q4StepKind::Spec { widths, replay } => match &self.draft {
                Some(Q4LaneDraftCfg::DFlash2 { cfg, mtp_gate }) => q4_spec_df2_step_name_prec(
                    widths,
                    key.1,
                    *mtp_gate,
                    cfg.nvd,
                    *replay,
                    self.fp8,
                    self.fp8_moe,
                    self.lm_head,
                    self.mme_wave,
                ),
                Some(Q4LaneDraftCfg::Mtp { cfg }) => q4_spec_mtp_step_name_prec(
                    widths,
                    key.1,
                    cfg.kd,
                    cfg.nvd,
                    *replay,
                    self.fp8,
                    self.fp8_moe,
                    self.lm_head,
                    self.mme_wave,
                ),
                None => unreachable!("spec key requires drafter"),
            },
        }
    }

    pub fn graph(
        &self,
        spec: &ModelSpec,
        lmax: u64,
        key: &Q4StepKey,
        elf_hashes: &[(String, String)],
    ) -> GraphBuilder {
        let mut gb = self.graph_untapped(spec, lmax, key, elf_hashes);
        gb.expose(&self.tapped);
        gb
    }

    fn graph_untapped(
        &self,
        spec: &ModelSpec,
        lmax: u64,
        key: &Q4StepKey,
        elf_hashes: &[(String, String)],
    ) -> GraphBuilder {
        let nch = key.1;
        match &key.0 {
            Q4StepKind::DFlashPlain { width } => {
                let Some(Q4LaneDraftCfg::DFlash2 { cfg, mtp_gate: false }) = &self.draft else {
                    unreachable!("a paired step requires DFlash2 without the MTP gate")
                };
                super::graphs::build_q4_df2_plain_step(
                    spec, cfg, lmax, *width, self.gdn_fast, self.mme_wave, elf_hashes,
                )
            }
            Q4StepKind::K0 { b, sampled } => build_q4_batched_decode_step_graph_mode(
                spec,
                lmax,
                nch,
                *b,
                self.gdn_fast,
                *sampled,
                self.mme_wave,
                elf_hashes,
            ),
            Q4StepKind::Spec { widths, replay } => match &self.draft {
                Some(Q4LaneDraftCfg::DFlash2 { cfg, mtp_gate }) => {
                    if *mtp_gate {
                        build_q4_spec_dflash2_mtp_gate_step_graph_slots_mode(
                            spec,
                            cfg,
                            lmax,
                            nch,
                            widths,
                            cfg.block,
                            self.gdn_fast,
                            *replay,
                            self.mme_wave,
                            elf_hashes,
                        )
                    } else {
                        build_q4_spec_dflash2_step_graph_slots_mode(
                            spec,
                            cfg,
                            lmax,
                            nch,
                            widths,
                            cfg.block,
                            self.gdn_fast,
                            *replay,
                            self.mme_wave,
                            elf_hashes,
                        )
                    }
                }
                Some(Q4LaneDraftCfg::Mtp { cfg }) => build_q4_spec_mtp_step_graph_slots_mode(
                    spec,
                    lmax,
                    nch,
                    widths,
                    cfg.kd,
                    cfg.ckpt_slots(),
                    cfg.nvd,
                    self.gdn_fast,
                    *replay,
                    self.mme_wave,
                    elf_hashes,
                ),
                None => unreachable!("spec key requires drafter"),
            },
        }
    }
}

/// Verified single-source batched IO layout used by both [`Q4LanePlan`] HBM planning and
/// [`allocate_and_init`] `CatOther` suballocation.
#[derive(Debug, Clone)]
pub(super) struct Q4BatchedIoLayout {
    pub n_lanes: usize,
    pub fixed_shared_specs: Vec<(&'static str, u64)>,
    pub fixed_lane_specs: Vec<(&'static str, u64)>,
    pub fixed_io_bytes: u64,
    pub spec_step_io_specs: Vec<(String, u64)>,
    pub spec_step_io_bytes: u64,
}

pub(super) struct Q4FixedIoAddrs {
    pub io_ids: u64,
    pub io_tokens: u64,
    pub io_samp_rsel: u64,
    pub io_cursor: Vec<u64>,
    pub samp_bufs: Vec<(u64, u64)>,
}

fn checked_sum_specs<'a>(
    items: impl IntoIterator<Item = (&'a str, u64)>,
    label: &str,
) -> Result<u64, String> {
    let mut sum = 0u64;
    for (_, b) in items {
        sum = crate::verified::ikh_bytes_add(sum, b)
            .ok_or_else(|| format!("qwen4 lanes: {label} overflow u64"))?;
    }
    Ok(sum)
}

impl Q4BatchedIoLayout {
    pub fn plan(
        n: usize,
        sampled: bool,
        draft: Option<&Q4LaneDraftCfg>,
    ) -> Result<Self, String> {
        let n_u64 = n as u64;
        let vec_bytes = planned_bytes(
            n_u64
                .checked_mul(4)
                .ok_or("qwen4 lanes: batched IO vector elements overflow u64")?,
        )?;
        let fixed_shared_specs = vec![
            ("ids", vec_bytes),
            ("tokens", vec_bytes),
            ("samp_rsel", IO_SCALAR),
        ];
        let mut fixed_lane_specs = vec![("cursor", IO_SCALAR)];
        if sampled {
            fixed_lane_specs.push(("samp_f", IO_SCALAR));
            fixed_lane_specs.push(("samp_i", IO_SCALAR));
        }
        let fixed_shared_bytes = checked_sum_specs(
            fixed_shared_specs.iter().copied(),
            "batched fixed shared IO bytes",
        )?;
        let fixed_per_lane_bytes = checked_sum_specs(
            fixed_lane_specs.iter().copied(),
            "batched fixed per-lane IO bytes",
        )?;
        let fixed_io_bytes = crate::core::qwen4::lane_fixed_io_bytes(
            n_u64,
            fixed_shared_bytes,
            fixed_per_lane_bytes,
        )
        .ok_or("qwen4 lanes: batched fixed IO bytes overflow u64")?;

        let (has_draft, spec_step_io_specs) = if let Some(d) = draft {
            let blk = planned_bytes(
                d.block()
                    .checked_mul(4)
                    .ok_or("qwen4 lanes: batched spec block elements overflow u64")?,
            )?;
            let hg = d.has_gate();
            let mut sp = vec![
                ("sp_ids0".to_string(), blk),
                ("sp_ids1".to_string(), blk),
                ("sp_cur0".to_string(), IO_SCALAR),
                ("sp_cur1".to_string(), IO_SCALAR),
                ("sp_a0".to_string(), IO_SCALAR),
                ("sp_a1".to_string(), IO_SCALAR),
                ("sp_emit0".to_string(), blk),
                ("sp_emit1".to_string(), blk),
            ];
            if hg {
                sp.push(("sp_gate0".to_string(), IO_SCALAR));
                sp.push(("sp_gate1".to_string(), IO_SCALAR));
            }
            (true, sp)
        } else {
            (false, Vec::new())
        };
        let spec_per_lane_bytes = checked_sum_specs(
            spec_step_io_specs.iter().map(|(s, b)| (s.as_str(), *b)),
            "per-lane spec step IO bytes",
        )?;
        let spec_step_io_bytes =
            crate::core::qwen4::lane_spec_io_bytes(n_u64, has_draft, spec_per_lane_bytes)
                .ok_or("qwen4 lanes: batched spec step IO bytes overflow u64")?;

        Ok(Self {
            n_lanes: n,
            fixed_shared_specs,
            fixed_lane_specs,
            fixed_io_bytes,
            spec_step_io_specs,
            spec_step_io_bytes,
        })
    }

    pub fn suballoc_fixed(&self, other_arena: &mut HbmArena) -> Result<Q4FixedIoAddrs, String> {
        let start = other_arena.used();
        let (mut io_ids, mut io_tokens, mut io_samp_rsel) = (0, 0, 0);
        for &(name, bytes) in &self.fixed_shared_specs {
            let addr = super::suballoc(other_arena, bytes)?;
            match name {
                "ids" => io_ids = addr,
                "tokens" => io_tokens = addr,
                "samp_rsel" => io_samp_rsel = addr,
                _ => unreachable!("unexpected fixed shared IO spec '{name}'"),
            }
        }
        let mut io_cursor = Vec::with_capacity(self.n_lanes);
        let mut samp_bufs = Vec::with_capacity(self.n_lanes);
        for _ in 0..self.n_lanes {
            let (mut cursor_addr, mut samp_f, mut samp_i) = (0, 0, 0);
            for &(name, bytes) in &self.fixed_lane_specs {
                let addr = super::suballoc(other_arena, bytes)?;
                match name {
                    "cursor" => cursor_addr = addr,
                    "samp_f" => samp_f = addr,
                    "samp_i" => samp_i = addr,
                    _ => unreachable!("unexpected fixed lane IO spec '{name}'"),
                }
            }
            io_cursor.push(cursor_addr);
            samp_bufs.push((samp_f, samp_i));
        }
        let used = other_arena.used().saturating_sub(start);
        if used != self.fixed_io_bytes {
            return Err(format!(
                "qwen4 lanes: suballocated fixed IO {used} != planned {}",
                self.fixed_io_bytes
            ));
        }
        Ok(Q4FixedIoAddrs {
            io_ids,
            io_tokens,
            io_samp_rsel,
            io_cursor,
            samp_bufs,
        })
    }

    pub fn suballoc_spec_lane(
        &self,
        other_arena: &mut HbmArena,
    ) -> Result<BTreeMap<String, u64>, String> {
        let mut m = BTreeMap::new();
        for (name, bytes) in &self.spec_step_io_specs {
            m.insert(name.clone(), super::suballoc(other_arena, *bytes)?);
        }
        Ok(m)
    }
}

/// Pre-allocation plan for `n` parallel lanes beside the single-stream Qwen4 engine.
pub(super) struct Q4LanePlan {
    pub n: usize,
    pub family: Q4LaneFamily,
    pub sampled: bool,
    pub fresh: bool,
    /// Shared batched step activations (e.g. packed `L{l}_ple_emb`, multi-slot step scratch).
    pub act_specs: BTreeMap<String, u64>,
    /// Verified fixed + per-lane speculative IO layout (`CatOther`).
    pub io_layout: Q4BatchedIoLayout,
    /// Extra lanes' `df_nofix` bytes (all lanes `1..n`), in `CatKv` `"kv-drafter-lanes"`.
    pub df_nofix_extra_bytes: u64,
    pub eager: Vec<(Q4StepKey, CompiledRecipe)>,
    pub max_ws: u64,
    /// The step taps' buffers among `act_specs` (`insight::plan_alternates`) and the tapped
    /// tensors of the batched steps (every slot's): none without taps.
    pub tap_lens: crate::engine::insight::CoreRead,
    pub tap_names: Vec<String>,
}

fn recipe_keys(
    family: &Q4LaneFamily,
    n: usize,
    max_chunks: u64,
    sampled: bool,
    all_chunks: bool,
) -> Vec<Q4StepKey> {
    let mut keys = Vec::new();
    let chunks = if all_chunks {
        step_chunk_counts(max_chunks)
    } else {
        vec![1]
    };
    let samp_modes: &[bool] = if sampled { &[false, true] } else { &[false] };
    for &nch in &chunks {
        for &s in samp_modes {
            for b in 1..=n as u64 {
                keys.push((Q4StepKind::K0 { b, sampled: s }, nch));
            }
        }
        if family.draft.is_some() {
            for b in 1..=n as u64 {
                for widths in family.slot_rows(b) {
                    keys.push((
                        Q4StepKind::Spec {
                            widths,
                            replay: family.replay,
                        },
                        nch,
                    ));
                }
            }
        }
    }
    if !all_chunks && max_chunks > 1 {
        for &s in samp_modes {
            let k = (Q4StepKind::K0 { b: n as u64, sampled: s }, max_chunks);
            if !keys.contains(&k) {
                keys.push(k);
            }
        }
        if family.draft.is_some() {
            let wide = family.rows().1;
            let k = (
                Q4StepKind::Spec {
                    widths: vec![wide; n],
                    replay: family.replay,
                },
                max_chunks,
            );
            if !keys.contains(&k) {
                keys.push(k);
            }
        }
    }
    keys
}

fn should_keep_recipe_resident(
    compile_all: bool,
    backed_by_cache: bool,
    in_resident_set: bool,
) -> bool {
    (!compile_all && !backed_by_cache) || in_resident_set
}

fn select_exact_bindings(
    recipe: &CompiledRecipe,
    pool: &BTreeMap<String, u64>,
) -> Result<BTreeMap<String, u64>, String> {
    let mut out = BTreeMap::new();
    for t in recipe.tensors() {
        let addr = pool.get(&t.name).copied().ok_or_else(|| {
            format!("recipe {}: no buffer for tensor '{}'", recipe.name, t.name)
        })?;
        out.insert(t.name.clone(), addr);
    }
    Ok(out)
}

impl Q4LanePlan {
    /// Scans the widest batched step graphs (`K0` and, if present, `Spec`), prepares shared
    /// batched scratch specs, and compiles the eager batched step recipes (`C1` and `C{max_chunks}`).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        n: usize,
        spec: &ModelSpec,
        lmax: u64,
        max_chunks: u64,
        family: Q4LaneFamily,
        sampled: bool,
        weights: &dyn Fn(&str) -> bool,
        elf_hashes: &[(String, String)],
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        verbose: bool,
        compile_all: bool,
        fresh: bool,
        tap_tensors: &[String],
    ) -> Result<Self, String> {
        let off = RecipeCache::disabled();
        let eff_cache = if fresh { &off } else { cache };

        let act_specs = collect_step_act_specs(
            &family,
            spec,
            lmax,
            max_chunks,
            n,
            sampled,
            weights,
            elf_hashes,
            &planned_bytes,
        )?;
        let mut act_specs = act_specs;
        // the step taps' tensors of every slot (exposed in the graphs) and their further buffers
        let tap_names =
            crate::engine::insight::path_tensors(tap_tensors, &tap_prefixes(n), &act_specs);
        let tap_lens = crate::engine::insight::plan_alternates(&tap_names, &mut act_specs)
            .map_err(|e| format!("lanes: {e}"))?;

        let io_layout = Q4BatchedIoLayout::plan(n, sampled, family.draft.as_ref())?;

        let df_nofix_extra_bytes = crate::core::qwen4::df_nofix_extra_bytes(
            matches!(family.draft, Some(Q4LaneDraftCfg::DFlash2 { .. })),
            n as u64,
            IO_SCALAR,
        )
        .ok_or("qwen4 lanes: df_nofix extra bytes overflow u64")?;

        // Shared steps are first-bucket recipes. Plan their workspace up front and
        // keep them resident so a new neighbour cannot trigger a compile in decode.
        let keys_for = |all| {
            let mut keys = recipe_keys(&family, n, max_chunks, sampled, all);
            keys.extend(family.pair_keys(spec, n, sampled));
            keys
        };
        let resident_keys = keys_for(false);
        // Inspect every cached `.recipe` when cache is enabled so `max_ws` covers non-resident
        // buckets/mixed-width steps already on disk, while only compiling missing non-resident keys
        // during `--build-cache` (`compile_all`) and leaving other uncached buckets lazy.
        let scan_all = compile_all || eff_cache.is_enabled();
        let all_keys = scan_all.then(|| keys_for(true));
        let keys = all_keys.as_deref().unwrap_or(&resident_keys);

        let t0 = Instant::now();
        let describe = |i: usize| -> GraphBuilder { family.graph(spec, lmax, &keys[i], elf_hashes) };
        let mut cached = crate::synapse::graph::load_cached_parallel_held(
            keys.len(),
            crate::synapse::graph::recipe_load_threads(),
            api,
            eff_cache,
            driver_version,
            describe,
            |i| !compile_all && resident_keys.contains(&keys[i]),
        );
        let (mut hits, mut built, mut max_ws) = (0u64, 0u64, 0u64);
        let mut eager = Vec::with_capacity(resident_keys.len());
        for (i, key) in keys.iter().enumerate() {
            let in_resident = resident_keys.contains(key);
            let t_one = Instant::now();
            let (r, backed_by_cache) = match std::mem::replace(&mut cached[i], Ok(None)) {
                Ok(Some(r)) => {
                    hits += 1;
                    (r, true)
                }
                _ if compile_all || in_resident => {
                    let r = describe(i)
                        .compile(Arc::clone(api), eff_cache, driver_version)
                        .map_err(|e| format!("compile batched step {}: {e}", family.name(key)))?;
                    built += 1;
                    if verbose || compile_all {
                        eprintln!(
                            "[gaudium] recipe {} cache_hit=false ws={:.2} MiB ({:.1}s)",
                            r.name,
                            mib(r.ws_size),
                            t_one.elapsed().as_secs_f64()
                        );
                    }
                    let backed = eff_cache.is_enabled()
                        && eff_cache.contains_verified(&r.name, &r.fingerprint);
                    if backed && should_keep_recipe_resident(compile_all, backed, in_resident) {
                        eff_cache.mark_in_use(&r.name, &r.fingerprint);
                    }
                    (r, backed)
                }
                _ => continue,
            };
            max_ws = max_ws.max(r.ws_size);
            if should_keep_recipe_resident(compile_all, backed_by_cache, in_resident) {
                eager.push((key.clone(), r));
            }
        }
        let other_total = checked_lane_other_bytes(
            &act_specs,
            io_layout.fixed_io_bytes,
            io_layout.spec_step_io_bytes,
        )?;
        if verbose || compile_all {
            eprintln!(
                "[gaudium] qwen4 lanes: {n} lanes, batched step recipes {hits} cached, {built} compiled ({:.1}s); max ws {:.2} MiB; lane scratch {:.2} MiB",
                t0.elapsed().as_secs_f64(),
                mib(max_ws),
                other_total as f64 / (1024.0 * 1024.0)
            );
        }

        Ok(Self {
            n,
            family,
            sampled,
            fresh,
            act_specs,
            io_layout,
            df_nofix_extra_bytes,
            eager,
            max_ws,
            tap_lens,
            tap_names,
        })
    }

    pub fn other_bytes(&self) -> Result<u64, String> {
        checked_lane_other_bytes(
            &self.act_specs,
            self.io_layout.fixed_io_bytes,
            self.io_layout.spec_step_io_bytes,
        )
    }

    /// Abandons compiled eager recipe handles on unconfirmed device teardown.
    pub fn preserve_for_teardown(&mut self) {
        for (_, r) in &mut self.eager {
            r.leak_for_device_teardown();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_step_act_specs(
    family: &Q4LaneFamily,
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    n: usize,
    sampled: bool,
    weights: &dyn Fn(&str) -> bool,
    elf_hashes: &[(String, String)],
    planned_bytes: &dyn Fn(u64) -> Result<u64, String>,
) -> Result<BTreeMap<String, u64>, String> {
    let mut act_specs: BTreeMap<String, u64> = BTreeMap::new();
    let mut inspect = |key: Q4StepKey| -> Result<(), String> {
        let gb = family.graph(spec, lmax, &key, elf_hashes);
        for (name, _dt, _dims, bytes) in gb.persistent_tensor_specs() {
            if (weights(&name) && name != "df_nofix")
                || crate::engine::mme_moe::mme_wave_sentinel_base(&name).is_some()
                || crate::engine::mme_moe::is_mme_wave_ctrl_tensor(&name)
                || crate::engine::sampler::is_sampler_param(&name)
                || is_q4_slot_bound(&name)
                || (matches!(key.0, Q4StepKind::DFlashPlain { .. }) && name == "s1_tokens")
                || is_batched_io_global(&name)
            {
                continue;
            }
            let unit = planned_bytes(bytes)?;
            let e = act_specs.entry(name).or_insert(0);
            *e = (*e).max(unit);
        }
        Ok(())
    };

    inspect((
        Q4StepKind::K0 {
            b: n as u64,
            sampled,
        },
        nch,
    ))?;
    if family.draft.is_some() {
        let wide = family.rows().1;
        inspect((
            Q4StepKind::Spec {
                widths: vec![wide; n],
                replay: family.replay,
            },
            nch,
        ))?;
        // Single-slot Spec graphs omit the `s{j}_` tensor prefix, so inspect `B=1` alongside `B=n`
        // to reserve unprefixed shared drafter scratch (e.g. `D{i}_kblk`, `D{i}_vblk`, `blk_drafts`).
        if n > 1 {
            inspect((
                Q4StepKind::Spec {
                    widths: vec![wide],
                    replay: family.replay,
                },
                nch,
            ))?;
        }
    }
    for key in family.pair_keys(spec, n, sampled) {
        inspect(key)?;
    }
    Ok(act_specs)
}

fn checked_lane_other_bytes(
    act_specs: &BTreeMap<String, u64>,
    io_bytes: u64,
    spec_step_io_bytes: u64,
) -> Result<u64, String> {
    let mut acts = 0u64;
    for &b in act_specs.values() {
        acts = crate::verified::ikh_bytes_add(acts, b)
            .ok_or_else(|| "batched lane scratch overflows u64".to_owned())?;
    }
    let io_total = crate::verified::ikh_bytes_add(io_bytes, spec_step_io_bytes)
        .ok_or_else(|| "batched lane scratch overflows u64".to_owned())?;
    crate::verified::ikh_bytes_add(acts, io_total)
        .ok_or_else(|| "batched lane scratch overflows u64".to_owned())
}

/// Per-lane device buffers (swapped into `eng.addrs` / `dflash2.pool` on [`activate`]).
pub(super) struct Q4LaneBufs {
    kv: BTreeMap<String, u64>,
    pairs: BTreeMap<String, [u64; 2]>,
    ckpts: BTreeMap<String, u64>,
    df_lane: Option<DSpineLane>,
    /// Per-lane speculative step IO buffers (`sp_ids{0,1}`, `sp_cur{0,1}`, ...), never swapped.
    spec_step_bufs: BTreeMap<String, u64>,
}

/// Runtime state of `n` parallel lanes attached to `Qwen4Engine`.
pub(super) struct Q4LaneRt {
    pub n: usize,
    pub(super) active: usize,
    bufs: Vec<Q4LaneBufs>,
    samp_bufs: Vec<(u64, u64)>,
    io_ids: u64,
    io_tokens: u64,
    io_cursor: Vec<u64>,
    /// Shared batched activations (`L{l}_ple_emb`, etc.).
    act_addr: BTreeMap<String, u64>,
    /// Shared weights (excluding `df_nofix`) + batched IO (`ids`, `tokens`, `samp_rsel`) + `act_addr`.
    base: BTreeMap<String, u64>,
    pub family: Q4LaneFamily,
    pub sampled: bool,
    pub fresh: bool,
    recipes: HashMap<Q4StepKey, CompiledRecipe>,
    launches: HashMap<LaunchKey, PreparedLaunch>,
    pub table: LaneTable,
    timing: StepTiming,
    widths: WidthCosts,
    events: Vec<(DeviceEvent, DeviceEvent)>,
    next_event: usize,
    /// The step taps' tensors of the batched steps (`Q4LanePlan::tap_names`).
    tap_names: Vec<String>,
}

// The name prefixes of the batched steps' own tensors: none (a one-slot speculative step, and
// the rows every slot shares) and each slot's (the Qwen3 lanes' names, which these steps use).
pub(super) use crate::engine::qwen3::lanes_rt::tap_prefixes;

impl Q4LaneRt {
    /// Lane `lane`'s own caches, while it is not the active lane.
    pub(super) fn lane_kv(&self, lane: usize) -> Option<&BTreeMap<String, u64>> {
        self.bufs.get(lane).filter(|_| lane != self.active).map(|b| &b.kv)
    }

    /// The batched steps' shared activations (the step taps' buffers among them).
    pub(super) fn act_addr(&self) -> &BTreeMap<String, u64> {
        &self.act_addr
    }

    /// [`tap_prefixes`] of this runtime's lanes.
    pub(super) fn tap_prefixes(&self) -> Vec<String> {
        tap_prefixes(self.n)
    }

    /// Abandons compiled lane recipe and event handles on unconfirmed device teardown.
    pub(super) fn preserve_for_teardown(&mut self) {
        for r in self.recipes.values_mut() {
            r.leak_for_device_teardown();
        }
        for (a, b) in &mut self.events {
            a.leak_for_device_teardown();
            b.leak_for_device_teardown();
        }
    }

    pub fn deferred_steps(&self, max_chunks: u64) -> Vec<crate::engine::DecodeRecipe> {
        if self.fresh {
            return Vec::new();
        }
        recipe_keys(&self.family, self.n, max_chunks, self.sampled, true)
            .into_iter()
            .filter(|k| !self.recipes.contains_key(k))
            .map(|(kind, nch)| match kind {
                Q4StepKind::K0 { b, sampled } => {
                    crate::engine::DecodeRecipe::Lane(vec![1; b as usize], nch, sampled)
                }
                Q4StepKind::Spec { widths, .. } => {
                    crate::engine::DecodeRecipe::Lane(widths, nch, false)
                }
                Q4StepKind::DFlashPlain { .. } => unreachable!("resident pair"),
            })
            .collect()
    }

    pub fn describe_deferred(
        &self,
        spec: &ModelSpec,
        lmax: u64,
        rows: &[u64],
        nch: u64,
        sampled: bool,
        elf_hashes: &[(String, String)],
    ) -> Result<GraphBuilder, String> {
        let kind = if rows.iter().all(|&r| r == 1) {
            Q4StepKind::K0 {
                b: rows.len() as u64,
                sampled,
            }
        } else {
            if self.family.draft.is_none() {
                return Err("qwen4: no drafter loaded for batched speculative recipe".into());
            }
            Q4StepKind::Spec {
                widths: rows.to_vec(),
                replay: self.family.replay,
            }
        };
        Ok(self.family.graph(spec, lmax, &(kind, nch), elf_hashes))
    }
}

/// Allocates lane buffers for lanes `1..n` and batched IO/scratch for all `0..n` lanes.
#[allow(clippy::too_many_arguments)]
pub(super) fn allocate_and_init(
    dev: &HpuDevice,
    stage: &mut PinnedBuf,
    mut lp: Q4LanePlan,
    addrs: &super::Addrs,
    plan: &super::Q4Plan,
    dflash2: Option<&crate::engine::qwen3::spec::dflash2::DFlash2>,
    kv_arena: &mut HbmArena,
    state_arena: &mut HbmArena,
    other_arena: &mut HbmArena,
) -> Result<Q4LaneRt, String> {
    let n = lp.n;
    let has_df2 = dflash2.is_some();
    let kv_start = kv_arena.used();
    let state_start = state_arena.used();
    let other_start = other_arena.used();

    // 1. Batched shared activations and global IO buffers (`CatOther`)
    let mut act_addr = BTreeMap::new();
    for (name, &bytes) in &lp.act_specs {
        act_addr.insert(name.clone(), super::suballoc(other_arena, bytes)?);
    }
    // the step taps' buffers, each where one address window of the NIC cores holds it
    crate::engine::insight::place(&lp.tap_lens, &mut act_addr).map_err(|e| format!("lanes: {e}"))?;
    let Q4FixedIoAddrs {
        io_ids,
        io_tokens,
        io_samp_rsel,
        io_cursor,
        samp_bufs,
    } = lp.io_layout.suballoc_fixed(other_arena)?;

    // 2. Lane 0 placeholder + lanes 1..n private KV / state pairs / ckpts / DFlash2 df_nofix
    let mut bufs = Vec::with_capacity(n);
    bufs.push(Q4LaneBufs {
        kv: BTreeMap::new(),
        pairs: BTreeMap::new(),
        ckpts: BTreeMap::new(),
        df_lane: has_df2.then(|| DSpineLane {
            pool: BTreeMap::new(),
            ctx_floor: -1,
        }),
        spec_step_bufs: lp.io_layout.suballoc_spec_lane(other_arena)?,
    });

    let mut nofix_addrs_to_init = Vec::new();
    for _ in 1..n {
        let mut kv = BTreeMap::new();
        for (name, &bytes) in &plan.kv {
            kv.insert(name.clone(), super::suballoc(kv_arena, bytes)?);
        }
        let mut pairs = BTreeMap::new();
        for (name, &bytes) in &plan.pairs {
            pairs.insert(
                name.clone(),
                [
                    super::suballoc(state_arena, bytes)?,
                    super::suballoc(state_arena, bytes)?,
                ],
            );
        }
        let mut ckpts = BTreeMap::new();
        for (name, &bytes) in &plan.ckpts {
            ckpts.insert(name.clone(), super::suballoc(state_arena, bytes)?);
        }
        let df_lane = if has_df2 {
            let mut pool = BTreeMap::new();
            for (name, &addr) in &kv {
                if dflash2::is_drafter_kv(name) {
                    pool.insert(name.clone(), addr);
                }
            }
            let nofix = super::suballoc(kv_arena, IO_SCALAR)?;
            nofix_addrs_to_init.push(nofix);
            pool.insert("df_nofix".to_string(), nofix);
            Some(DSpineLane {
                pool,
                ctx_floor: -1,
            })
        } else {
            None
        };
        bufs.push(Q4LaneBufs {
            kv,
            pairs,
            ckpts,
            df_lane,
            spec_step_bufs: lp.io_layout.suballoc_spec_lane(other_arena)?,
        });
    }
    let other_used = other_arena
        .used()
        .checked_sub(other_start)
        .ok_or("qwen4 lanes: other_arena cursor underflow")?;
    let planned_other = lp.other_bytes()?;
    if other_used != planned_other {
        return Err(format!(
            "qwen4 lanes: suballocated CatOther {other_used} bytes != planned {planned_other}"
        ));
    }

    let mut eager = std::mem::take(&mut lp.eager);
    let mut recipes = HashMap::with_capacity(eager.len());
    let preserve_init_err = |dev: &HpuDevice,
                             stage: &mut PinnedBuf,
                             eager: &mut [(Q4StepKey, CompiledRecipe)],
                             recipes: &mut HashMap<Q4StepKey, CompiledRecipe>,
                             cur: Option<&mut CompiledRecipe>,
                             err: String|
     -> String {
        if dev.is_undrained() || dev.sync_all().is_err() {
            dev.mark_undrained();
            stage.leak_for_device_teardown();
            for (_, r) in eager.iter_mut() {
                r.leak_for_device_teardown();
            }
            for r in recipes.values_mut() {
                r.leak_for_device_teardown();
            }
            if let Some(r) = cur {
                r.leak_for_device_teardown();
            }
        }
        err
    };

    // Zero-fill newly suballocated lane KV, state, and IO/scratch arena tails (including `io_samp_rsel`).
    let mut zeroed_any = false;
    for (arena, start) in [
        (&*kv_arena, kv_start),
        (&*state_arena, state_start),
        (&*other_arena, other_start),
    ] {
        let len = arena.used().saturating_sub(start) & !3;
        if len > 0 {
            if let Err(e) = dev.zero_hbm_compute(arena.base() + start, len) {
                return Err(preserve_init_err(
                    dev,
                    stage,
                    &mut eager,
                    &mut recipes,
                    None,
                    format!("qwen4 lanes: zero HBM arena tail: {e}"),
                ));
            }
            zeroed_any = true;
        }
    }
    if zeroed_any {
        // SAFETY: the compute stream belongs to `dev`.
        if let Err(e) = unsafe { dev.sync_stream(dev.compute_stream()) } {
            return Err(preserve_init_err(
                dev,
                stage,
                &mut eager,
                &mut recipes,
                None,
                format!("qwen4 lanes: sync after zero fill: {e}"),
            ));
        }
    }

    // 3. Explicitly initialize batched `samp_rsel = 0` and extra lanes' `df_nofix = [-1, -1]`
    // (matching `qwen3` `samp_rsel` init and `DFlash2::finish` for lane 0).
    if let Err(e) = dev.upload_h2d_chunked(&[0u8; 4], io_samp_rsel, stage) {
        return Err(preserve_init_err(
            dev,
            stage,
            &mut eager,
            &mut recipes,
            None,
            format!("qwen4 lanes: init samp_rsel: {e}"),
        ));
    }
    if !nofix_addrs_to_init.is_empty() {
        let neg = [-1i32, -1i32];
        let buf = stage.as_mut_slice();
        buf[0..4].copy_from_slice(&neg[0].to_le_bytes());
        buf[4..8].copy_from_slice(&neg[1].to_le_bytes());
        let xfers: Vec<(usize, usize, u64)> =
            nofix_addrs_to_init.into_iter().map(|a| (0, 8, a)).collect();
        if let Err(e) = dev.copy_h2d_pinned_batch_sync(stage, &xfers) {
            return Err(preserve_init_err(
                dev,
                stage,
                &mut eager,
                &mut recipes,
                None,
                format!("qwen4 lanes: init df_nofix: {e}"),
            ));
        }
    }

    // 4. Shared base pool (immutable weights except `df_nofix`, plus batched globals and act_addr)
    let mut base = BTreeMap::new();
    for (name, &addr) in &addrs.weights {
        if name != "df_nofix" {
            base.insert(name.clone(), addr);
        }
    }
    if let Some(rtr) = addrs.mme_wave_rtr {
        base.insert("mme_rtr_in".to_string(), rtr);
        let mut l = 0usize;
        while let (Some(&w12), Some(&w3)) = (
            addrs.weights.get(&format!("L{l}_EW12")),
            addrs.weights.get(&format!("L{l}_EW3")),
        ) {
            base.insert(format!("L{l}_EW12_s0"), w12);
            base.insert(format!("L{l}_EW3_s0"), w3);
            base.insert(format!("L{l}_mme_rtr"), rtr);
            // `L{l}_mme_meta` is intentionally omitted from `base`: each monolithic batched step
            // registers its own disjoint metadata slot in `prepare()` so switching recipes needs
            // zero `compute_stream` drains or metadata H2D re-uploads.
            l += 1;
        }
    }
    base.insert("ids".to_string(), io_ids);
    base.insert("tokens".to_string(), io_tokens);
    base.insert(crate::engine::sampler::SAMP_RSEL.to_string(), io_samp_rsel);
    for (j, &addr) in io_cursor.iter().enumerate() {
        base.insert(format!("{}cursor", slot_pfx(j as u64)), addr);
    }
    for (name, &addr) in &act_addr {
        base.insert(name.clone(), addr);
    }

    // 5. Bind shared workspace on eager recipes
    while let Some((key, mut r)) = eager.pop() {
        if let Err(e) = r.bind_shared_workspace(dev) {
            let msg = format!("bind workspace of {}: {e}", r.name);
            return Err(preserve_init_err(
                dev,
                stage,
                &mut eager,
                &mut recipes,
                Some(&mut r),
                msg,
            ));
        }
        recipes.insert(key, r);
    }

    // Events for speculative timing (2 pairs enable async queue-ahead measurement)
    let mut events = Vec::with_capacity(2);
    for _ in 0..2 {
        if let (Ok(a), Ok(b)) = (dev.create_event(true), dev.create_event(true)) {
            events.push((a, b));
        }
    }

    Ok(Q4LaneRt {
        n,
        active: 0,
        bufs,
        samp_bufs,
        io_ids,
        io_tokens,
        io_cursor,
        act_addr,
        base,
        family: lp.family,
        sampled: lp.sampled,
        fresh: lp.fresh,
        recipes,
        launches: HashMap::with_capacity(LAUNCH_CACHE),
        table: LaneTable::new(n),
        timing: StepTiming::default(),
        widths: WidthCosts::default(),
        events,
        next_event: 0,
        tap_names: std::mem::take(&mut lp.tap_names),
    })
}

fn swap_target_fields(eng: &mut Qwen4Engine, b: &mut Q4LaneBufs) {
    std::mem::swap(&mut eng.addrs.kv, &mut b.kv);
    std::mem::swap(&mut eng.addrs.pairs, &mut b.pairs);
    std::mem::swap(&mut eng.addrs.ckpts, &mut b.ckpts);
}

/// Makes `lane` the active lane on `eng.addrs` and `eng.spec_rt`'s drafter pool.
pub(super) fn activate(eng: &mut Qwen4Engine, lane: usize) {
    let Some(mut rt) = eng.lanes.take() else {
        return;
    };
    if rt.active != lane {
        let cur = rt.active;
        swap_target_fields(eng, &mut rt.bufs[cur]);
        swap_target_fields(eng, &mut rt.bufs[lane]);
        if let Some(Q4Drafter::DFlash2 { dflash2, .. }) =
            eng.spec_rt.as_mut().map(|s| &mut s.drafter)
        {
            let (cur_ref, next_ref) = if cur < lane {
                let (left, right) = rt.bufs.split_at_mut(lane);
                (&mut left[cur], &mut right[0])
            } else {
                let (left, right) = rt.bufs.split_at_mut(cur);
                (&mut right[0], &mut left[lane])
            };
            if let (Some(cur_df), Some(next_df)) =
                (cur_ref.df_lane.as_mut(), next_ref.df_lane.as_mut())
            {
                dflash2.switch_lane(cur_df, next_df);
            }
            // Keep `eng.addrs.weights["df_nofix"]` synchronized so single-stream/exclusive vision
            // runs reading via `Addrs::step_bindings` use the active lane's `df_nofix`.
            if let Some(nofix) = dflash2.pool_addr("df_nofix") {
                eng.addrs.weights.insert("df_nofix".to_string(), nofix);
            }
        }
        rt.active = lane;
    }
    eng.lanes = Some(rt);
}

// ------------------------------------------------------------------------------------------------
// Per-launch width adaptation & timing
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Default)]
struct StepTiming {
    launches: u64,
    shared: [u64; 3],
    before_ms: f64,
    device_ms: f64,
    after_ms: f64,
}

impl StepTiming {
    fn begin(&self) -> Instant {
        Instant::now()
    }

    fn end(&mut self, t0: Instant, launched: Instant, synced: Instant) {
        let now = Instant::now();
        self.launches += 1;
        self.before_ms += (launched - t0).as_secs_f64() * 1e3;
        self.device_ms += (synced - launched).as_secs_f64() * 1e3;
        self.after_ms += (now - synced).as_secs_f64() * 1e3;
    }

    fn report(&mut self) -> Option<String> {
        let n = self.launches;
        let line = (n > 0).then(|| {
            let per = |ms: f64| ms / n as f64;
            let mut line = format!(
                "[gaudium] qwen4 lanes: {n} batched launches: {:.2} ms before, {:.2} ms device, {:.2} ms after",
                per(self.before_ms),
                per(self.device_ms),
                per(self.after_ms),
            );
            let [a, b, c] = self.shared;
            if a + b + c > 0 {
                line.push_str(&format!(", shared DFlash2 and K=0 launches at 2/4/8 rows: {a}/{b}/{c}"));
            }
            line
        });
        *self = Self::default();
        line
    }
}

#[derive(Debug, Default)]
struct WidthCosts {
    narrow_ms: HashMap<(u64, u64), f64>,
    extra_ms: HashMap<u64, (f64, u64)>,
}

impl WidthCosts {
    const ALPHA: f64 = 0.25;

    fn observe(&mut self, b: u64, nch: u64, wide: u64, ms: f64) {
        if wide == 0 {
            let e = self.narrow_ms.entry((b, nch)).or_insert(ms);
            *e += Self::ALPHA * (ms - *e);
            return;
        }
        if let Some(&t0) = self.narrow_ms.get(&(b, nch)) {
            let delta = ((ms - t0) / wide as f64).max(0.0);
            let e = self.extra_ms.entry(b).or_insert((delta, 0));
            e.0 += Self::ALPHA * (delta - e.0);
            e.1 += 1;
        }
    }

    fn narrow(&self, b: u64, nch: u64) -> Option<f64> {
        self.narrow_ms.get(&(b, nch)).copied()
    }

    fn estimate(&self, b: u64, nch: u64) -> Option<(f64, f64)> {
        let t0 = self.narrow(b, nch)?;
        let extra = self
            .extra_ms
            .get(&b)
            .or_else(|| self.extra_ms.values().next())
            .map_or(0.0, |v| v.0);
        Some((t0, extra))
    }
}

// ------------------------------------------------------------------------------------------------
// Active run state & lifecycle
// ------------------------------------------------------------------------------------------------

struct Run {
    id: u64,
    params: GenParams,
    picker: super::pick::Picker,
    pick_error: Option<String>,
    cancel: Arc<AtomicBool>,
    out: Box<dyn FnMut(LaneOut) + Send>,
    exclusive: bool,
    prompt_len: u64,
    budget: SequenceBudget,
    eos: Vec<i32>,
    cursor: u64,
    cur_tok: i32,
    parity: usize,
    sampled: bool,
    use_spec: bool,
    ple_ctx: Option<PleContext>,
    /// Current draft block `[anchor, d1, ..., d_{block-1}]` on host (used by PLE lookup).
    spec_ids: Vec<i32>,
    /// Whether MTP gate agreed with DFlash2 on the next draft token.
    agree: bool,
    generated: Vec<i32>,
    stopped_by_eos: bool,
    stopped_by_cancel: bool,
    ttft_ms: f64,
    prefill_tok_s: f64,
    ttft_recipe_ms: f64,
    t_decode: Option<Instant>,
    steps: u64,
    drafted: u64,
    accepted: u64,
    policy: Option<WidthPolicy>,
    policy_wide: Option<WidthPolicy>,
    /// The decode launches reported to the request so far (`LaneOut::Step`).
    lane_steps: crate::engine::LaneSteps,
    /// `--circuit-breaker`: the request's watcher (its loop detector, the host's logits rows and
    /// the NIC core's scan of its hidden rows).
    breaker: Option<Arc<crate::circuit_breaker::Breaker>>,
}

impl Run {
    fn done(&self) -> bool {
        self.pick_error.is_some()
            || crate::core::lanes::run_done(
                self.stopped_by_eos,
                self.stopped_by_cancel,
                self.budget.remaining(),
            )
    }

    /// A logits-only tap preserves the device's own token. Masked requests
    /// select and score the token from the adjusted row at this lane's cursor.
    fn pick_row(&mut self, row: &mut [u16], device_token: i32) -> Result<i32, String> {
        crate::circuit_breaker::check_row(self.breaker.as_deref(), row, self.cursor)?;
        let token = if self.params.host_picked() {
            self.picker.pick(&self.params, row, self.cursor)?
        } else {
            device_token
        };
        if let Some(tap) = &self.params.logprobs {
            let settings = super::sample_settings(row.len() as u64, &self.params);
            tap.push(crate::logprobs::row_logprobs_u16(
                row, &settings, token, tap.top,
            ));
        }
        Ok(token)
    }

    fn advance(&mut self, emitted: u64, rows: u64) {
        // the launch before this one is reported first (one `Step` per launch)
        self.report_steps();
        self.cursor = crate::verified::ln_lane_cursor_next(self.cursor, emitted, rows);
        self.steps += 1;
    }

    /// Reports the decode launches whose tokens were handed over since the last call.
    fn report_steps(&mut self) {
        self.lane_steps.report(
            self.generated.len() as u64,
            self.drafted,
            self.accepted,
            &mut self.out,
        );
    }

    /// Notes a cancellation of the request (or its circuit breaker's end).
    fn observe_cancel(&mut self) {
        self.stopped_by_cancel |= self.cancel.load(Ordering::Relaxed) || self.broken();
    }

    /// Has the request's circuit breaker ended it?
    fn broken(&self) -> bool {
        self.breaker.as_ref().is_some_and(|b| b.ended())
    }

    /// Takes one generated token, through the circuit breaker's loop detector first: a token it
    /// ends the request at is not handed over.
    fn emit(&mut self, tok: i32) {
        if !crate::circuit_breaker::passes(self.breaker.as_deref(), tok) {
            self.stopped_by_cancel = true;
            return;
        }
        self.budget.record_emitted(1);
        self.generated.push(tok);
        (self.out)(LaneOut::Token(tok));
        self.cur_tok = tok;
        if self.params.stop_on_eos && self.eos.contains(&tok) {
            self.stopped_by_eos = true;
        }
    }
}

struct LaneLaunch {
    /// What the launch is to the step taps (`insight::launch_lanes`).
    tap: crate::engine::insight::Launch,
    lanes: Vec<(usize, u64)>,
    parities: Vec<usize>,
    nch: u64,
    /// The batched step recipe it runs.
    key: Q4StepKey,
    event: usize,
    t0: Instant,
    launched: Instant,
}

/// The live record's traffic-cache key of batched step `key`.
fn lane_traffic_key(key: &Q4StepKey) -> u64 {
    crate::live_report::lane_key(&("qwen4", key))
}

/// The byte model of one launch of batched step `key`, from the graph description its recipe is
/// compiled from (`ensure_recipe`; no compile, no device). Report-only: it feeds the live
/// record's HBM flow and step split, and is built once per key.
fn lane_traffic(eng: &Qwen4Engine, key: &Q4StepKey) -> crate::live_profile::Traffic {
    let Some(rt) = eng.lanes.as_ref() else {
        return crate::live_profile::Traffic::default();
    };
    // Build the report-only traffic graph in stacked-expert form (`mme_wave = false`, matching
    // single-stream `readout::spec_step`) so `Traffic::from_batched_graph` scales routed experts
    // by `expected_expert_share` instead of charging 100% of 64-padded Wave MME sentinel slots.
    let mut fam = rt.family.clone();
    fam.mme_wave = false;
    let gb = fam.graph(&eng.spec, eng.lmax, key, &eng.elf_hashes);
    let rows: Vec<u64> = match &key.0 {
        Q4StepKind::K0 { b, .. } => vec![1; *b as usize],
        Q4StepKind::Spec { widths, .. } => widths.clone(),
        Q4StepKind::DFlashPlain { width } => vec![*width, 1],
    };
    super::readout::lane_step(&eng.spec, &gb, &rows, key.1)
}

/// Every lane's decode launches handed over since the last report (`Run::report_steps`).
fn report_steps(runs: &mut [Option<Run>]) {
    for run in runs.iter_mut().flatten() {
        run.report_steps();
    }
}

fn view(rt: &Q4LaneRt, runs: &[Option<Run>], pre: &[Option<Prefilling>]) -> Vec<LaneView> {
    (0..rt.n)
        .map(|i| match (&runs[i], &pre[i]) {
            (Some(r), _) => LaneView {
                state: rt.table.state_name(i),
                job: Some(r.id),
                prompt_tokens: r.prompt_len,
                generated: r.generated.len() as u64,
                reused: 0,
                busy: rt.table.is_busy(i),
            },
            // a lane whose prompt is being prefilled
            (None, Some(p)) => LaneView {
                state: rt.table.state_name(i),
                job: Some(p.id),
                prompt_tokens: p.prompt.len() as u64,
                busy: rt.table.is_busy(i),
                ..LaneView::default()
            },
            (None, None) => LaneView {
                state: rt.table.state_name(i),
                busy: rt.table.is_busy(i),
                ..LaneView::default()
            },
        })
        .collect()
}

fn live_alone(eng: &Qwen4Engine) -> bool {
    eng.lanes.as_ref().is_none_or(|rt| rt.table.busy() <= 1)
}

fn done_event(report: Result<GenReport, String>, eng: &Qwen4Engine, exclusive: bool) -> LaneOut {
    LaneOut::Done(Box::new(LaneDone {
        report,
        vision: exclusive.then(|| eng.last_vision_report().cloned()).flatten(),
        prefix: None,
        host_tier: None,
    }))
}

fn write_lane_i32s(eng: &mut Qwen4Engine, writes: &[(u64, &[i32])]) -> Result<(), String> {
    let buf = eng.stage_io.as_mut_slice();
    let mut off = 0usize;
    let mut xfers = Vec::with_capacity(writes.len());
    for &(addr, vals) in writes {
        let bytes = vals.len() * 4;
        if off + bytes > buf.len() {
            return Err("qwen4 lanes: staging buffer too small for lane H2D write".into());
        }
        for (dst, &v) in buf[off..off + bytes].chunks_exact_mut(4).zip(vals) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        xfers.push((off, bytes, addr));
        off = (off + bytes).div_ceil(super::IO_ALIGN) * super::IO_ALIGN;
    }
    eng.dev
        .copy_h2d_pinned_batch_sync(&eng.stage_io, &xfers)
        .map_err(|e| format!("qwen4 lanes: write lane i32s H2D: {e}"))
}

fn read_lane_i32s(eng: &mut Qwen4Engine, addr: u64, count: usize) -> Result<Vec<i32>, String> {
    eng.dev
        .copy_d2h_pinned_sync(addr, &mut eng.stage_io, count * 4)
        .map_err(|e| format!("qwen4 lanes: read lane i32s D2H: {e}"))?;
    Ok(eng.stage_io.as_slice()[..count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect())
}

fn validate_pinned_k(batch_widths: &[u64], pin: u64) -> Result<(), String> {
    if !crate::core::qwen4::pin_k_admitted(pin, batch_widths) {
        let supported: Vec<String> = batch_widths
            .iter()
            .filter_map(|&w| w.checked_sub(1))
            .map(|k| k.to_string())
            .collect();
        return Err(format!(
            "--draft-k / spec_k={pin} is not compiled for multi-lane batches (supported: {}); serve with --parallel 1 to pin other widths",
            supported.join(", ")
        ));
    }
    Ok(())
}

fn check_unpoisoned(drain_failed: bool) -> Result<(), String> {
    if drain_failed {
        return Err("Qwen4 engine is poisoned after a failed stream drain".into());
    }
    Ok(())
}

fn fail_start_with_drain<T>(
    drain_failed: &mut bool,
    err: &str,
    sync_res: Result<(), String>,
) -> Result<Option<T>, String> {
    *drain_failed = crate::core::qwen4::drain_poison_next(*drain_failed, sync_res.is_ok());
    if let Err(se) = sync_res {
        return Err(format!("qwen4 lanes: stream drain failed after error ({err}): {se}"));
    }
    check_unpoisoned(*drain_failed)?;
    Ok(None)
}

/// A lane's request that fails before it decodes: a failure its circuit breaker did not cause is
/// recorded as the breaker's fault event, and the step taps end the request (as `end_lane` and
/// the single stream's `settle` do), so no exit path leaves the lane's tap or watcher behind.
fn end_failed_start(
    eng: &mut Qwen4Engine,
    lane: usize,
    breaker: Option<&Arc<crate::circuit_breaker::Breaker>>,
    err: &str,
) {
    let _ = crate::circuit_breaker::settle(breaker.map(|b| &**b), Err::<(), _>(err.to_string()));
    // the request fails with `err` whatever the taps report on their way out
    let _ = super::insight::end_request(eng, lane);
}

fn fail_host_start<T>(
    eng: &mut Qwen4Engine,
    lane: usize,
    breaker: Option<&Arc<crate::circuit_breaker::Breaker>>,
    exclusive: bool,
    out: &mut dyn FnMut(LaneOut),
    err: String,
) -> Result<Option<T>, String> {
    end_failed_start(eng, lane, breaker, &err);
    if live_alone(eng) {
        eng.live.end_request_with("error");
    }
    out(done_event(Err(err), eng, exclusive));
    Ok(None)
}

fn fail_device_start<T>(
    eng: &mut Qwen4Engine,
    lane: usize,
    breaker: Option<&Arc<crate::circuit_breaker::Breaker>>,
    exclusive: bool,
    out: &mut dyn FnMut(LaneOut),
    err: String,
) -> Result<Option<T>, String> {
    if let Some(p) = eng.ple.as_mut() {
        p.invalidate();
    }
    let sync_res = eng.dev.sync_all().map_err(|se| se.to_string());
    // Record drain/poison state before invoking caller callbacks so an unwinding callback cannot
    // observe an unpoisoned engine.
    eng.drain_failed = eng.is_poisoned();
    let res = fail_start_with_drain(&mut eng.drain_failed, &err, sync_res);
    if eng.drain_failed {
        eng.preserve_resources_for_teardown();
    }
    end_failed_start(eng, lane, breaker, &err);
    eng.clear_vision_request();
    if live_alone(eng) {
        eng.live.end_request_with("error");
    }
    out(done_event(Err(err), eng, exclusive));
    res
}

/// A lane's request while its prompt is prefilled, tile by tile (the lane is in its prefill
/// state): what `begin_lane` checked and set up, and where the prefill stands.
struct Prefilling {
    id: u64,
    prompt: Vec<i32>,
    params: GenParams,
    cancel: Arc<AtomicBool>,
    out: Box<dyn FnMut(LaneOut) + Send>,
    exclusive: bool,
    budget: SequenceBudget,
    sampled: bool,
    use_spec: bool,
    ple_ctx: Option<PleContext>,
    t_start: Instant,
    vis_layout: Option<crate::vision::PromptLayout>,
    vis_compile_ms: f64,
    /// The tiles of the prompt (`None`: the request was cancelled while its images were
    /// encoded, no tile runs).
    st: Option<super::PrefillRun>,
    breaker: Option<Arc<crate::circuit_breaker::Breaker>>,
}

/// How a prefill slice left its lane.
enum Slice {
    /// Tiles are left; the one just launched is in flight.
    More,
    /// The prompt is in and its last row read out (`r_last`), or the request was `cancelled`
    /// before that. Nothing is in flight.
    Ready { cancelled: bool, r_last: u64 },
}

/// Admits `job` into the free lane `lane`: checks it, writes its sampler parameters, resets the
/// lane's state and encodes its images. No prompt tile runs yet. `Ok(None)`: the request already
/// ended (its `Done` is sent).
fn begin_lane(
    eng: &mut Qwen4Engine,
    lane: usize,
    job: LaneJob,
) -> Result<Option<Prefilling>, String> {
    let exclusive = job.exclusive(true);
    let LaneJob {
        id,
        prompt,
        params,
        images,
        audio,
        cancel,
        mut out,
    } = job;
    activate(eng, lane);
    eng.vision_req.last_report = None;
    eng.vision_req.last_layout = None;
    out(LaneOut::Started { lane, steps: true });

    // `--circuit-breaker`: the request's watcher; the step taps follow the lane's request. Both
    // begin before the request is checked, as in the single stream, so a refused request is
    // recorded and ended like any other failure.
    let breaker = crate::circuit_breaker::Breaker::begin();
    if let Err(e) =
        super::insight::begin_request(eng, lane, &prompt, params.insight.clone(), params.steer_ask(), breaker.clone())
    {
        return fail_host_start(eng, lane, breaker.as_ref(), exclusive, &mut out, e);
    }

    if prompt.is_empty() {
        return fail_host_start(eng, lane, breaker.as_ref(), exclusive, &mut out, "prompt must contain at least 1 token".into());
    }
    if let Some(&bad) = prompt
        .iter()
        .find(|&&tok| tok < 0 || (tok as u64) >= eng.vocab)
    {
        return fail_host_start(
            eng,
            lane,
            breaker.as_ref(),
            exclusive,
            &mut out,
            format!("prompt token id {bad} is outside the vocabulary (0..{})", eng.vocab),
        );
    }
    if audio.is_some_and(|clips| !clips.is_empty()) {
        return fail_host_start(eng, lane, breaker.as_ref(), exclusive, &mut out, "this model has no audio input".into());
    }
    if params.force_tokens.is_some() || params.sample_check {
        return fail_host_start(
            eng,
            lane,
            breaker.as_ref(),
            exclusive,
            &mut out,
            "force_tokens and sample_check are not supported in parallel lanes (--parallel above 1)".into(),
        );
    }
    let sampled = params.temperature > 0.0 && !params.host_picked();
    let can_sample = eng.lanes.as_ref().is_some_and(|rt| rt.sampled);
    if !crate::verified::sampling_request_admitted(can_sample, sampled) {
        return fail_host_start(
            eng,
            lane,
            breaker.as_ref(),
            exclusive,
            &mut out,
            "a sampled request in a lane needs the on-card sampler".into(),
        );
    }
    let budget =
        match SequenceBudget::admit(prompt.len() as u64, Some(params.max_new), eng.max_ctx) {
            Ok(b) => b,
            Err(e) => {
                return fail_host_start(
                    eng,
                    lane,
                    breaker.as_ref(),
                    exclusive,
                    &mut out,
                    format!("SequenceBudget rejected prompt/max_new: {e:?}"),
                );
            }
        };

    let use_spec = eng.spec_rt.as_ref().is_some_and(|sr| {
        crate::verified::q4_spec_path(
            crate::verified::spec_request_runs_drafter(
                sr.on,
                params.non_speculative || params.host_picked(),
            ) && crate::circuit_breaker::fast_paths_kept(),
            !sampled,
            params.logprobs.is_some(),
            params.force_tokens.is_some(),
        )
    });
    if use_spec {
        if let Some(pin) = params.spec_k.or(params.force_draft_k) {
            let batch_widths = {
                let rt = eng.lanes.as_ref().expect("lanes");
                rt.family.slot_widths_for(rt.n as u64)
            };
            if let Err(e) = validate_pinned_k(&batch_widths, pin) {
                return fail_host_start(eng, lane, breaker.as_ref(), exclusive, &mut out, e);
            }
        }
    }

    let vis_prepared = match images.filter(|v| !v.is_empty()) {
        Some(im) => match eng.vision_prepare(im, &prompt) {
            Ok(vp) => vp,
            Err(e) => return fail_device_start(eng, lane, breaker.as_ref(), exclusive, &mut out, e),
        },
        None => None,
    };

    // A K=0 request can share a launch with sampled neighbours. Overwrite the lane's
    // previous seed and flags even for an argmax request. Host picks replace this token.
    if can_sample && !use_spec {
        let d = if params.host_picked() {
            crate::sampler::SampleParams::default().to_dev(eng.vocab)
        } else {
            eng.dev_params(&params)
        };
        let (af, ai) = eng.lanes.as_ref().expect("lanes").samp_bufs[lane];
        let buf = eng.stage_io.as_mut_slice();
        if buf.len() < super::IO_ALIGN + 32 {
            return fail_device_start(
                eng,
                lane,
                breaker.as_ref(),
                exclusive,
                &mut out,
                "qwen4 lanes: staging buffer unavailable for sampler params".into(),
            );
        }
        for (i, v) in d.f.iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in d.i.iter().enumerate() {
            buf[super::IO_ALIGN + i * 4..super::IO_ALIGN + i * 4 + 4]
                .copy_from_slice(&v.to_le_bytes());
        }
        if let Err(e) = eng
            .dev
            .copy_h2d_pinned_batch_sync(&eng.stage_io, &[(0, 32, af), (super::IO_ALIGN, 32, ai)])
            .map_err(|e| format!("qwen4 lanes: write sampler params H2D: {e}"))
        {
            return fail_device_start(eng, lane, breaker.as_ref(), exclusive, &mut out, e);
        }
    }

    let label = eng.method_label(use_spec, &params);
    // the live record follows the lane session: the request that enters an idle engine begins
    // it, and reports its own first token even when another lane was admitted meanwhile
    eng.live.begin_lane(lane, prompt.len() as u64, &label, live_alone(eng));

    if let Err(e) = eng.reset_state() {
        return fail_device_start(eng, lane, breaker.as_ref(), exclusive, &mut out, e);
    }
    let ple_ctx = eng.ple.as_ref().map(|p| PleContext::new(&p.cfg));
    let t_start = Instant::now();
    let is_cancelled = || cancel.load(Ordering::Relaxed);
    let (vis_layout, vis_compile_ms, vis_cancelled) = match eng.vision_begin_request(
        vis_prepared,
        prompt.len(),
        budget.max_new(),
        &is_cancelled,
    ) {
        Ok(v) => v,
        Err(e) => return fail_device_start(eng, lane, breaker.as_ref(), exclusive, &mut out, e),
    };
    let st = if vis_cancelled {
        eng.clear_vision_request();
        None
    } else {
        match eng.prefill_begin(prompt.len(), use_spec) {
            Ok(st) => Some(st),
            Err(e) => return fail_device_start(eng, lane, breaker.as_ref(), exclusive, &mut out, e),
        }
    };
    Ok(Some(Prefilling {
        id,
        prompt,
        params,
        cancel,
        out,
        exclusive,
        budget,
        sampled,
        use_spec,
        ple_ctx,
        t_start,
        vis_layout,
        vis_compile_ms,
        st,
        breaker,
    }))
}

/// Runs lane `lane`'s next prefill slice: one tile, and after the prompt's last tile the readout
/// of its last row in the same slice (they share scratch buffers no other lane may touch in
/// between). A request cancelled since the slice before runs no tile.
fn prefill_slice(eng: &mut Qwen4Engine, lane: usize, p: &mut Prefilling) -> Result<Slice, String> {
    activate(eng, lane);
    let Some(st) = p.st.as_mut() else {
        return Ok(Slice::Ready {
            cancelled: true,
            r_last: 0,
        });
    };
    if p.cancel.load(Ordering::Relaxed) {
        eng.prefill_drain()?;
        return Ok(Slice::Ready {
            cancelled: true,
            r_last: 0,
        });
    }
    let last = crate::core::lanes::slice_last(st.tiles_run(), st.tiles_total());
    eng.live.select_prefill_lane(lane);
    match eng.prefill_slice(st, &p.prompt, &mut p.ple_ctx, p.vis_layout.as_ref(), last)? {
        Some(r_last) => Ok(Slice::Ready {
            cancelled: false,
            r_last,
        }),
        None => Ok(Slice::More),
    }
}

/// After lane `lane`'s last prefill slice: its first token and, for a speculative lane, its first
/// block of drafts. The lane is the active one, and nothing ran on the card since the readout.
/// `Ok(None)`: the request already ended (its `Done` is sent).
fn finish_prefill(
    eng: &mut Qwen4Engine,
    lane: usize,
    p: Prefilling,
    cancelled: bool,
    r_last: u64,
) -> Result<Option<Run>, String> {
    let Prefilling {
        id,
        prompt,
        params,
        cancel,
        out,
        exclusive,
        budget,
        sampled,
        use_spec,
        ple_ctx,
        t_start,
        vis_layout: _,
        vis_compile_ms,
        st,
        breaker,
    } = p;
    eng.release_vision_embeddings();
    let (parity_bool, tile_compile_ms) = st
        .as_ref()
        .map_or((false, 0.0), |st| (st.parity(), st.compile_ms()));

    let mut eos = eng.spec.eos_token_ids.clone();
    for &t in &params.extra_eos_ids {
        if !eos.contains(&t) {
            eos.push(t);
        }
    }
    let (policy, policy_wide) = if use_spec {
        if let Some(sr) = eng.spec_rt.as_ref() {
            let ks = sr.ks();
            let wide_ks = if ks.len() >= 2 { ks[1..].to_vec() } else { ks.clone() };
            (
                Some(WidthPolicy::with_cost(&ks, sr.cost.clone())),
                Some(WidthPolicy::new(&wide_ks)),
            )
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let mut run = Run {
        id,
        picker: super::pick::Picker::begin(&params, prompt.len()),
        pick_error: None,
        params,
        cancel: Arc::clone(&cancel),
        out,
        exclusive,
        prompt_len: prompt.len() as u64,
        budget,
        eos,
        cursor: prompt.len() as u64,
        cur_tok: prompt[0],
        parity: usize::from(parity_bool),
        sampled,
        use_spec,
        ple_ctx,
        spec_ids: Vec::new(),
        agree: false,
        generated: Vec::new(),
        stopped_by_eos: false,
        stopped_by_cancel: cancelled,
        ttft_ms: 0.0,
        prefill_tok_s: 0.0,
        ttft_recipe_ms: vis_compile_ms + tile_compile_ms,
        t_decode: None,
        steps: 0,
        drafted: 0,
        accepted: 0,
        policy,
        policy_wide,
        lane_steps: crate::engine::LaneSteps::default(),
        breaker,
    };

    if cancelled {
        run.ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        return Ok(Some(run));
    }
    // the prompt's keys are in: the radar may summarise them
    super::insight::prefill_rows(eng, lane, run.prompt_len);
    let init_res: Result<(), String> = (|| {
        if run.budget.remaining() > 0 {
            let mut forks = Vec::new();
            // (the host's logits row of a sampled first token goes through the lane's breaker)
            eng.breaker = run.breaker.clone();
            let picked = eng
                .pick(&run.params, run.prompt_len - 1, &mut run.picker)
                .and_then(|picked| eng.emit(&run.params, 0, picked, &mut forks));
            eng.breaker = None;
            let first = picked?;
            let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            let pf_ms = (ttft_ms - run.ttft_recipe_ms).max(1e-9);
            run.ttft_ms = ttft_ms;
            run.prefill_tok_s = run.prompt_len as f64 / (pf_ms / 1000.0);
            run.t_decode = Some(Instant::now());
            eng.live.lane_first(ttft_ms);
            run.emit(first);
        } else {
            run.ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        }
        run.observe_cancel();

        if !run.done() && run.use_spec {
            eng.disarm_mme_wave()?;
            let first = run.cur_tok;
            let prompt_len = run.prompt_len;
            let mut sr = eng.spec_rt.take().expect("drafter");
            let block = sr.block as usize;
            let mut agree = false;
            let ids_res: Result<Vec<i32>, String> = (|| match &mut sr.drafter {
                Q4Drafter::DFlash2 { dflash2, mtp_gate } => {
                    let drafts = dflash2.launch_block0(
                        &eng.dev,
                        &mut eng.stage_io,
                        first,
                        prompt_len as i32,
                    )?;
                    let mut v = vec![first];
                    v.extend_from_slice(&drafts);
                    v.resize(block, *v.last().expect("anchor"));
                    if let Some(first_r) = mtp_gate.as_ref() {
                        let tok0 = eng.addrs.scratch("mtp_tok0")?;
                        let cur0 = eng.addrs.scratch("mtp_cur0")?;
                        let first_ids = eng.addrs.scratch("mtp_first_ids")?;
                        write_lane_i32s(
                            eng,
                            &[(tok0, &[first]), (cur0, &[(prompt_len - 1) as i32])],
                        )?;
                        let m = eng.addrs.layer_bindings(
                            first_r,
                            0,
                            parity_bool,
                            &[("R_last", r_last)],
                        )?;
                        first_r
                            .launch_checked(&eng.dev, &m)
                            .map_err(|e| format!("launch {}: {e}", first_r.name))?;
                        eng.sync()?;
                        let gate_out = read_lane_i32s(eng, first_ids, 2)?;
                        agree = v.get(1).copied() == gate_out.get(1).copied();
                    }
                    Ok(v)
                }
                Q4Drafter::Mtp { cfg, first: first_r } => {
                    let tok0 = eng.addrs.scratch("mtp_tok0")?;
                    let cur0 = eng.addrs.scratch("mtp_cur0")?;
                    let first_ids = eng.addrs.scratch("mtp_first_ids")?;
                    let cur0_val = [(prompt_len - 1) as i32];
                    let cur_big_val = [prompt_len as i32];
                    let cur_big_addr = if cfg.has_rec() {
                        Some(eng.addrs.scratch("mtp_cur_big")?)
                    } else {
                        None
                    };
                    let tok_arr = [first];
                    let mut w: Vec<(u64, &[i32])> = vec![(tok0, &tok_arr), (cur0, &cur0_val)];
                    if let Some(cb) = cur_big_addr {
                        w.push((cb, &cur_big_val));
                    }
                    write_lane_i32s(eng, &w)?;
                    let m = eng.addrs.layer_bindings(
                        first_r,
                        0,
                        parity_bool,
                        &[("R_last", r_last)],
                    )?;
                    first_r
                        .launch_checked(&eng.dev, &m)
                        .map_err(|e| format!("launch {}: {e}", first_r.name))?;
                    eng.sync()?;
                    read_lane_i32s(eng, first_ids, block)
                }
            })();
            eng.spec_rt = Some(sr);
            let ids = ids_res?;

            let p = run.parity;
            let cur0 = [prompt_len as i32];
            let replay = eng.lanes.as_ref().expect("lanes").family.replay;
            let (a_addr, cur_addr, ids_addr) = {
                let sb = &eng.lanes.as_ref().expect("lanes").bufs[lane].spec_step_bufs;
                (
                    sb[&format!("sp_a{p}")],
                    sb[&format!("sp_cur{p}")],
                    sb[&format!("sp_ids{p}")],
                )
            };
            let rp_first_addr = if replay {
                Some(eng.addrs.ckpts["sp_rp_first"])
            } else {
                None
            };
            let zero = [0i32];
            let mut writes: Vec<(u64, &[i32])> =
                vec![(a_addr, &zero), (cur_addr, &cur0), (ids_addr, &ids)];
            if let Some(rp) = rp_first_addr {
                writes.push((rp, &cur0));
            }
            write_lane_i32s(eng, &writes)?;
            run.spec_ids = ids;
            run.agree = agree;
        }
        Ok(())
    })();
    if let Err(e) = init_res {
        return fail_device_start(eng, lane, run.breaker.clone().as_ref(), run.exclusive, &mut run.out, e);
    }

    Ok(Some(run))
}

fn end_lane(eng: &mut Qwen4Engine, lane: usize, mut run: Run) {
    activate(eng, lane);
    // a request its circuit breaker ended fails with the breaker's reason
    let tap_res = super::insight::end_request(eng, lane);
    if run.broken() || run.pick_error.is_some() || tap_res.is_err() {
        let why = if run.broken() {
            run.breaker.as_ref().and_then(|b| b.why()).unwrap_or_else(|| "circuit breaker".into())
        } else if let Some(reason) = run.pick_error.take() {
            reason
        } else {
            tap_res.err().unwrap_or_default()
        };
        if live_alone(eng) {
            eng.live.end_request_with("error");
        }
        run.report_steps();
        let ev = done_event(Err(why), eng, run.exclusive);
        (run.out)(ev);
        return;
    }
    let decode_ms = run
        .t_decode
        .map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
    let n_dec = run.generated.len().saturating_sub(1) as u64;
    let method = if run.use_spec {
        eng.method_label(true, &run.params)
    } else {
        eng.method_label(false, &run.params)
    };
    let report = GenReport {
        prompt_tokens: run.prompt_len as usize,
        generated_tokens: std::mem::take(&mut run.generated),
        ttft_ms: run.ttft_ms,
        prefill_tok_s: run.prefill_tok_s,
        decode_ms,
        decode_tok_s: if run.steps > 0 {
            n_dec as f64 / (decode_ms / 1000.0).max(1e-9)
        } else {
            0.0
        },
        ms_per_step: if run.steps > 0 {
            decode_ms / run.steps as f64
        } else {
            0.0
        },
        stopped_by_eos: run.stopped_by_eos,
        stopped_by_cancel: run.stopped_by_cancel,
        launches: run.steps,
        tokens_per_launch: if run.steps > 0 {
            n_dec as f64 / run.steps as f64
        } else {
            0.0
        },
        drafted: run.drafted,
        draft_accepted: run.accepted,
        method,
        ttft_recipe_ms: run.ttft_recipe_ms,
        ..GenReport::default()
    };
    if let (Some(sr), Some(pol)) = (eng.spec_rt.as_mut(), run.policy.take()) {
        sr.cost = pol.into_cost();
    }
    if live_alone(eng) {
        eng.live.end_request_with(if report.stopped_by_cancel {
            "cancelled"
        } else {
            "done"
        });
    }
    if let Some(p) = &eng.ple {
        p.log_stats();
    }
    run.report_steps();
    let ev = done_event(Ok(report), eng, run.exclusive);
    (run.out)(ev);
}

// ------------------------------------------------------------------------------------------------
// Recipe resolution, launch binding, and K=0 / Spec batched step execution
// ------------------------------------------------------------------------------------------------

fn ensure_recipe(eng: &mut Qwen4Engine, key: &Q4StepKey) -> Result<f64, String> {
    let contains = eng
        .lanes
        .as_ref()
        .expect("lanes")
        .recipes
        .contains_key(key);
    if contains {
        return Ok(0.0);
    }
    let t0 = Instant::now();
    let rt = eng.lanes.as_ref().expect("lanes");
    let gb = rt.family.graph(&eng.spec, eng.lmax, key, &eng.elf_hashes);
    let off = RecipeCache::disabled();
    let cache = if rt.fresh { &off } else { &eng.cache };
    let mut r = gb
        .compile(Arc::clone(&eng.api), cache, &eng.driver_version)
        .map_err(|e| format!("compile batched step {}: {e}", rt.family.name(key)))?;
    r.bind_shared_workspace(&eng.dev)
        .map_err(|e| format!("bind batched step {} ws: {e}", r.name))?;
    if eng.verbose {
        eprintln!(
            "[gaudium] qwen4 lanes: compiled {} in {:.1} ms",
            r.name,
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }
    eng.lanes
        .as_mut()
        .expect("lanes")
        .recipes
        .insert(key.clone(), r);
    Ok(t0.elapsed().as_secs_f64() * 1000.0)
}

fn launch_key(key: &Q4StepKey, lanes: &[usize], parities: &[usize], tap_slot: u64) -> LaunchKey {
    (
        key.clone(),
        lanes.iter().map(|&l| l as u8).collect(),
        parities.iter().map(|&p| p as u8).collect(),
        tap_slot as u8,
    )
}

fn split_pair_name(name: &str) -> Option<(&str, &str)> {
    let sep = name.find('_')?;
    Some((&name[..sep], &name[sep + 1..]))
}

fn step_key_rows(key: &Q4StepKey) -> u64 {
    match &key.0 {
        Q4StepKind::K0 { b, .. } => *b,
        Q4StepKind::Spec { widths, .. } => widths.iter().copied().sum(),
        Q4StepKind::DFlashPlain { width } => *width + 1,
    }
}

fn prepare(
    eng: &mut Qwen4Engine,
    key: &Q4StepKey,
    lanes: &[usize],
    parities: &[usize],
    tap_slot: u64,
) -> Result<(), String> {
    // TODO(rusty-bends-overhaul): a plain slot uses a distinct lane's recurrent
    // state and cursor, and only the K=0 IO reserved for this launch.
    let paired = matches!(key.0, Q4StepKind::DFlashPlain { .. });
    if paired && (key.1 != 1 || lanes.len() != 2 || lanes[0] == lanes[1] || parities.len() != 2) {
        return Err("qwen4 lanes: invalid DFlash2 and plain slot bindings".into());
    }
    let lk = launch_key(key, lanes, parities, tap_slot);
    if eng
        .lanes
        .as_ref()
        .is_some_and(|rt| rt.launches.contains_key(&lk))
    {
        return Ok(());
    }
    let mme_meta_base = if let Some(mme_rt) = eng.mme_wave.as_mut() {
        let rt = eng.lanes.as_ref().expect("lanes");
        let recipe = &rt.recipes[key];
        Some(mme_rt.register_monolithic(
            &eng.dev,
            recipe,
            step_key_rows(key),
            eng.spec.experts_per_tok,
        )?)
    } else {
        None
    };
    let rt = eng.lanes.as_ref().expect("lanes");
    let mut pool = rt.base.clone();
    if let Some(meta_base) = mme_meta_base {
        for l in 0..eng.spec.n_layers as usize {
            pool.insert(
                format!("L{l}_mme_meta"),
                meta_base + (l as u64) * crate::engine::mme_moe::WAVE_META_STRIDE_BYTES,
            );
        }
    }
    let multi_prefix = match &key.0 {
        Q4StepKind::K0 { .. } | Q4StepKind::DFlashPlain { .. } => true,
        Q4StepKind::Spec { widths, .. } => widths.len() > 1,
    };

    for (j, (&lane, &p)) in lanes.iter().zip(parities).enumerate() {
        let is_spec = matches!(key.0, Q4StepKind::Spec { .. }) || (paired && j == 0);
        let is_replay = matches!(key.0, Q4StepKind::Spec { replay: true, .. }) || (paired && j == 0);
        let sp = if multi_prefix {
            slot_pfx(j as u64)
        } else {
            String::new()
        };
        let q = crate::core::qwen4::lane_parity_step(true, p as u64) as usize;
        let (kv, pairs, ckpts) = if rt.active == lane {
            (&eng.addrs.kv, &eng.addrs.pairs, &eng.addrs.ckpts)
        } else {
            (
                &rt.bufs[lane].kv,
                &rt.bufs[lane].pairs,
                &rt.bufs[lane].ckpts,
            )
        };
        for (name, &addr) in kv {
            pool.insert(format!("{sp}{name}"), addr);
        }
        if let Some(Q4Drafter::DFlash2 { dflash2, .. }) =
            eng.spec_rt.as_ref().map(|s| &s.drafter)
        {
            let nofix = if rt.active == lane {
                dflash2.pool_addr("df_nofix")
            } else {
                rt.bufs[lane]
                    .df_lane
                    .as_ref()
                    .and_then(|d| d.pool.get("df_nofix").copied())
            };
            if let Some(addr) = nofix {
                pool.insert(format!("{sp}df_nofix"), addr);
            }
        }
        let r_slot = usize::from(crate::verified::q4_pair_slot(false, p != 0));
        let w_slot = usize::from(crate::verified::q4_pair_slot(true, p != 0));
        for (pair_name, &[a0, a1]) in pairs {
            let addrs_arr = [a0, a1];
            let r = addrs_arr[r_slot];
            let w = addrs_arr[w_slot];
            let Some((l_pfx, kind)) = split_pair_name(pair_name) else {
                continue;
            };
            match kind {
                "cs" => {
                    pool.insert(format!("{sp}{l_pfx}_cs_in"), r);
                    let ck = ckpts[&format!("{l_pfx}_cs_ckpt")];
                    if is_spec {
                        pool.insert(format!("{sp}{l_pfx}_cs_ckpt"), w);
                        pool.insert(format!("{sp}{l_pfx}_cs_out"), ck);
                    } else {
                        pool.insert(format!("{sp}{l_pfx}_cs_out"), w);
                        pool.insert(format!("{sp}{l_pfx}_cs_ckpt"), ck);
                    }
                }
                "ps" => {
                    pool.insert(format!("{sp}{l_pfx}_ps_in"), r);
                    let ck = ckpts[&format!("{l_pfx}_ps_ck")];
                    if is_spec {
                        pool.insert(format!("{sp}{l_pfx}_ps_ck"), w);
                        pool.insert(format!("{sp}{l_pfx}_ps_out"), ck);
                    } else {
                        pool.insert(format!("{sp}{l_pfx}_ps_out"), w);
                        pool.insert(format!("{sp}{l_pfx}_ps_ck"), ck);
                    }
                }
                "S" => {
                    pool.insert(format!("{sp}{l_pfx}_S_in"), r);
                    if is_replay {
                        pool.insert(format!("{sp}{l_pfx}_S_base"), w);
                    } else if is_spec {
                        pool.insert(format!("{sp}{l_pfx}_S_ckpt"), w);
                        pool.insert(format!("{sp}{l_pfx}_S_out"), ckpts[&format!("{l_pfx}_S_ckpt")]);
                    } else {
                        pool.insert(format!("{sp}{l_pfx}_S_out"), w);
                        pool.insert(format!("{sp}{l_pfx}_S_ckpt"), ckpts[&format!("{l_pfx}_S_ckpt")]);
                    }
                }
                "rpk" | "rpd" | "rpg" => {
                    pool.insert(format!("{sp}{l_pfx}_{kind}_in"), r);
                    pool.insert(format!("{sp}{l_pfx}_{kind}_out"), w);
                }
                _ => {}
            }
        }
        if is_spec {
            let sb = &rt.bufs[lane].spec_step_bufs;
            pool.insert(format!("{sp}ids"), sb[&format!("sp_ids{p}")]);
            pool.insert(format!("{sp}next_ids"), sb[&format!("sp_ids{q}")]);
            pool.insert(format!("{sp}cursor"), sb[&format!("sp_cur{p}")]);
            pool.insert(format!("{sp}cursor_out"), sb[&format!("sp_cur{q}")]);
            pool.insert(format!("{sp}a_in"), sb[&format!("sp_a{p}")]);
            pool.insert(format!("{sp}a_out"), sb[&format!("sp_a{q}")]);
            pool.insert(format!("{sp}emitted"), sb[&format!("sp_emit{p}")]);
            if let Some(&g) = sb.get(&format!("sp_gate{p}")) {
                pool.insert(format!("{sp}mtp_gate_id"), g);
            }
            if is_replay {
                let rp_name = if sp.is_empty() {
                    "sp_rp_first".to_string()
                } else {
                    format!("{sp}rp_first")
                };
                pool.insert(rp_name, ckpts["sp_rp_first"]);
            }
        } else {
            if paired {
                pool.insert(format!("{sp}ids"), rt.io_ids);
                pool.insert(format!("{sp}tokens"), rt.io_tokens);
            }
            pool.insert(format!("{sp}samp_f"), rt.samp_bufs[lane].0);
            pool.insert(format!("{sp}samp_i"), rt.samp_bufs[lane].1);
        }
    }

    let recipe = &rt.recipes[key];
    let mut exact = select_exact_bindings(recipe, &pool)?;
    crate::engine::insight::rebind(&mut exact, &rt.tap_names, &rt.act_addr, tap_slot);
    if let Some(mme_rt) = &eng.mme_wave {
        mme_rt.bind_wave_router(&recipe.fingerprint, &mut exact)?;
    }
    let prepared = recipe
        .prepare_launch(&exact)
        .map_err(|e| format!("prepare {}: {e}", recipe.name))?;
    let rt = eng.lanes.as_mut().expect("lanes");
    if rt.launches.len() >= LAUNCH_CACHE {
        rt.launches.clear();
    }
    rt.launches.insert(lk, prepared);
    Ok(())
}

/// Check the optional joint recipes before reporting readiness. This registers
/// each Wave template after the ordinary verify steps and prepares bindings
/// without a token launch or a turn of the tap ring. An upload or audit failure
/// must fail the load while the engine still owns its normal drain path.
pub(super) fn prepare_pairs(eng: &mut Qwen4Engine) -> Result<(), String> {
    let Some(rt) = eng.lanes.as_ref() else { return Ok(()) };
    let keys = rt.family.pair_keys(&eng.spec, rt.n, rt.sampled);
    if keys.is_empty() {
        if eng.verbose && matches!(rt.family.draft, Some(Q4LaneDraftCfg::DFlash2 { .. })) {
            eprintln!("[gaudium] qwen4 lanes: DFlash2 and plain steps run separately for this configuration");
        }
        return Ok(());
    }
    // TODO(rusty-bends-overhaul): for each resident width, both orientations
    // cover both lanes' verify/plain bindings at both recurrent parities.
    for key in &keys {
        if !eng.lanes.as_ref().expect("lanes").recipes.contains_key(key) {
            return Err(format!("qwen4: missing resident shared recipe {key:?}"));
        }
        for order in [[0, 1], [1, 0]] {
            for p in [0, 1] {
                prepare(eng, key, &order, &[p, p], 0)
                    .map_err(|e| format!("qwen4: prepare shared recipe {key:?}: {e}"))?;
            }
        }
    }
    if eng.verbose {
        eprintln!("[gaudium] qwen4 lanes: prepared {} shared DFlash2 and K=0 recipes", keys.len());
    }
    Ok(())
}

/// Uploads batched step scalars in `xfers` together with packed PLE rows for all slots.
fn upload_batched_inputs(
    dev: &HpuDevice,
    stage_io: &mut PinnedBuf,
    ple: Option<&mut super::HostPle>,
    act_addr: &BTreeMap<String, u64>,
    slot_inputs: &[(&[i32], Option<&PleContext>)],
    extra_xfers: Vec<(usize, usize, u64)>,
    off: usize,
) -> Result<(), String> {
    if let Some(p) = ple {
        let inputs = slot_inputs
            .iter()
            .map(|&(ids, c)| Ok((ids, c.ok_or("missing PLE context on batched lane")?)))
            .collect::<Result<Vec<_>, String>>()?;
        let t = inputs.iter().map(|(ids, _)| ids.len() as u64).sum();
        let outputs = p
            .tables
            .iter()
            .map(|(l, _)| act_addr[&format!("L{l}_ple_emb")])
            .collect::<Vec<_>>();
        let rows = p.prepare_rows(&inputs)?;
        return p.upload_rows(dev, stage_io, off, extra_xfers, &rows, &outputs, t);
    }
    dev.enqueue_h2d_compute_batch(stage_io, &extra_xfers)
        .map_err(|e| format!("qwen4 lanes: enqueue batched step inputs H2D: {e}"))
}

/// Stage K=0 tokens and cursors ahead of any PLE rows. For a shared launch
/// the cursor slice starts at graph slot 1, independently of the lane order.
fn stage_plain_rows(
    stage_io: &mut PinnedBuf,
    lanes: &[usize],
    runs: &[Option<Run>],
    io_ids: u64,
    io_cursor: &[u64],
) -> Result<(Vec<(usize, usize, u64)>, usize), String> {
    if lanes.is_empty() || lanes.len() > io_cursor.len() {
        return Err("qwen4 lanes: missing plain cursor storage".into());
    }
    let mut xfers = Vec::with_capacity(lanes.len() + 1);
    let align_u64 = u64::try_from(super::IO_ALIGN)
        .map_err(|_| "qwen4 lanes: IO_ALIGN overflow".to_string())?;
    let off = {
        let buf = stage_io.as_mut_slice();
        let buf_len_u64 = u64::try_from(buf.len())
            .map_err(|_| "qwen4 lanes: staging buffer length exceeds u64".to_string())?;
        let ids_bytes = lanes.len() * 4;
        let ids_bytes_u64 = u64::try_from(ids_bytes)
            .map_err(|_| "qwen4 lanes: batched token id byte size overflow".to_string())?;
        // Reserve `[0..off)` for `enqueue_d2h_compute` output tokens via the verified staging
        // helpers so H2D and D2H ranges remain disjoint on the compute stream.
        if !crate::core::qwen4::ple_stage_fits(0, ids_bytes_u64, align_u64, buf_len_u64) {
            return Err("qwen4 lanes: staging buffer too small for K=0 D2H output span".into());
        }
        let mut off_u64 = crate::core::qwen4::ple_stage_next_off(0, ids_bytes_u64, align_u64)
            .ok_or("qwen4 lanes: K=0 D2H reservation offset overflow")?;
        if !crate::core::qwen4::ple_stage_fits(off_u64, ids_bytes_u64, align_u64, buf_len_u64) {
            return Err("qwen4 lanes: staging buffer too small for batched K=0 ids".into());
        }
        let ids_off = usize::try_from(off_u64)
            .map_err(|_| "qwen4 lanes: K=0 ids offset exceeds host usize".to_string())?;
        for (j, &lane) in lanes.iter().enumerate() {
            let tok = runs[lane].as_ref().expect("decoding lane").cur_tok;
            let s = ids_off + j * 4;
            buf[s..s + 4].copy_from_slice(&tok.to_le_bytes());
        }
        xfers.push((ids_off, ids_bytes, io_ids));
        off_u64 = crate::core::qwen4::ple_stage_next_off(off_u64, ids_bytes_u64, align_u64)
            .ok_or("qwen4 lanes: K=0 ids next offset overflow")?;
        for (j, &lane) in lanes.iter().enumerate() {
            if !crate::core::qwen4::ple_stage_fits(off_u64, 4, align_u64, buf_len_u64) {
                return Err("qwen4 lanes: staging buffer too small for K=0 cursor".into());
            }
            let cur_off = usize::try_from(off_u64)
                .map_err(|_| "qwen4 lanes: K=0 cursor offset exceeds host usize".to_string())?;
            let cur = runs[lane].as_ref().expect("decoding lane").cursor as i32;
            buf[cur_off..cur_off + 4].copy_from_slice(&cur.to_le_bytes());
            xfers.push((cur_off, 4, io_cursor[j]));
            off_u64 = crate::core::qwen4::ple_stage_next_off(off_u64, 4, align_u64)
                .ok_or("qwen4 lanes: K=0 cursor next offset overflow")?;
        }
        usize::try_from(off_u64)
            .map_err(|_| "qwen4 lanes: K=0 staging offset exceeds host usize".to_string())?
    };
    Ok((xfers, off))
}

fn step_k0(
    eng: &mut Qwen4Engine,
    lanes: &[usize],
    runs: &mut [Option<Run>],
    sampled: bool,
) -> Result<(Vec<i32>, crate::engine::insight::Launch), String> {
    let t0 = eng.lanes.as_ref().expect("lanes").timing.begin();
    let b = lanes.len() as u64;
    let slots: Vec<(u64, u64)> = lanes
        .iter()
        .map(|&l| (runs[l].as_ref().expect("decoding lane").cursor, 1))
        .collect();
    let nch = step_chunks(batch_chunks(&slots, KV_CHUNK), eng.nch);
    for (j, &(c, r)) in slots.iter().enumerate() {
        if !slot_fits(c, r, nch, KV_CHUNK, eng.nch) {
            return Err(format!(
                "qwen4 batched K=0: slot {j} (lane {}, rows to {}) does not fit {nch} chunks of {}",
                lanes[j],
                c + r,
                eng.nch
            ));
        }
    }
    let key: Q4StepKey = (Q4StepKind::K0 { b, sampled }, nch);
    ensure_recipe(eng, &key)?;
    let parities: Vec<usize> = lanes
        .iter()
        .map(|&l| runs[l].as_ref().expect("decoding lane").parity)
        .collect();
    // [taps] counted before it is submitted
    let tl = super::insight::launch_lanes(eng);
    prepare(eng, &key, lanes, &parities, tl.slot)?;

    let (io_ids, io_tokens, io_cursor, act_addr) = {
        let rt = eng.lanes.as_ref().expect("lanes");
        (
            rt.io_ids,
            rt.io_tokens,
            rt.io_cursor.clone(),
            rt.act_addr.clone(),
        )
    };
    let (xfers, off) = stage_plain_rows(
        &mut eng.stage_io, lanes, runs, io_ids, &io_cursor,
    )?;
    let tok_vecs: Vec<[i32; 1]> = lanes
        .iter()
        .map(|&l| [runs[l].as_ref().expect("decoding lane").cur_tok])
        .collect();
    let ple_slots: Vec<(&[i32], Option<&PleContext>)> = lanes
        .iter()
        .zip(&tok_vecs)
        .map(|(&l, t)| (&t[..], runs[l].as_ref().expect("decoding lane").ple_ctx.as_ref()))
        .collect();
    upload_batched_inputs(
        &eng.dev,
        &mut eng.stage_io,
        eng.ple.as_mut(),
        &act_addr,
        &ple_slots,
        xfers,
        off,
    )?;

    // Advance per-slot PleContext past `cur_tok` (`ple_advance(0, 1) == 1`).
    for (&lane, tok) in lanes.iter().zip(&tok_vecs) {
        let adv = crate::core::qwen4::ple_advance(0, 1).unwrap_or(1) as usize;
        if let Some(ctx) = runs[lane].as_mut().and_then(|r| r.ple_ctx.as_mut()) {
            ctx.advance(&tok[..adv]);
        }
    }

    let lk = launch_key(&key, lanes, &parities, tl.slot);
    if let Some(p) = eng.prof.as_mut() {
        p.before_lane(&eng.dev)?;
    }
    // the live record's mark of this launch, with its byte model (report-only)
    eng.live
        .launch_begin_with(lane_traffic_key(&key), || lane_traffic(eng, &key));
    let launched = Instant::now();
    {
        let rt = eng.lanes.as_ref().expect("lanes");
        if let Some(mme_rt) = eng.mme_wave.as_mut() {
            mme_rt.arm_monolithic(
                &eng.dev,
                &rt.recipes[&key],
                b,
                eng.spec.experts_per_tok,
            )?;
        }
        rt.recipes[&key]
            .launch_prepared(&eng.dev, &rt.launches[&lk])
            .map_err(|e| format!("launch {}: {e}", rt.family.name(&key)))?;
    }
    eng.live.launch_submitted();
    eng.dev
        .enqueue_d2h_compute(io_tokens, lanes.len() * 4, &mut eng.stage_io, 0)
        .map_err(|e| format!("qwen4 batched K=0: enqueue tokens D2H: {e}"))?;
    eng.sync()?;
    if let Some(rt) = &mut eng.mme_wave {
        rt.check_step(&eng.dev)?;
    }
    let synced = Instant::now();
    let toks: Vec<i32> = eng.stage_io.as_slice()[..lanes.len() * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    eng.lanes.as_mut().expect("lanes").timing.end(t0, launched, synced);
    Ok((toks, tl))
}

/// Step taps: what lane `lane` had before the lanes take a launch's tokens (`Handing`); `None`
/// without taps or for a lane whose request has ended.
fn tap_before(eng: &Qwen4Engine, runs: &[Option<Run>], lane: usize) -> Option<Handing> {
    runs[lane].as_ref().filter(|_| eng.insight.is_some()).and_then(handing)
}

/// What a running request had before a step's tokens are taken; `None` once it has ended.
fn handing(r: &Run) -> Option<Handing> {
    (!r.done()).then(|| Handing { cursor: r.cursor, tok: r.cur_tok, had: r.generated.len() })
}

/// What lane `lane` handed over of a step that emitted `em`, after the lanes took its tokens.
fn tap_after(runs: &[Option<Run>], lane: usize, before: Option<Handing>, em: &[i32]) -> Option<SlotOut> {
    before.and_then(|h| h.out(runs[lane].as_ref().map_or(h.had, |r| r.generated.len()), em))
}

// TODO(rusty-bends-overhaul): a K=0 slot reads one contiguous BF16 column in
// the planned [vocab, batch] tensor, within both address and staging bounds.
fn logits_read(
    base: u64,
    j: usize,
    b: usize,
    vocab: u64,
    staging: usize,
) -> Result<(u64, usize), String> {
    let (off, bytes) = crate::core::lanes::logits_col_span(j as u64, b as u64, vocab)
        .ok_or_else(|| format!("Qwen4 logits column {j}/{b} outside batch or size overflow"))?;
    let addr = base.checked_add(off).ok_or("Qwen4 logits address overflow")?;
    if addr.checked_add(bytes as u64).is_none() || bytes > staging {
        return Err("Qwen4 logits row exceeds address space or staging buffer".into());
    }
    Ok((addr, bytes))
}

fn read_logits(eng: &mut Qwen4Engine, j: usize, b: usize) -> Result<Vec<u16>, String> {
    let base = *eng
        .lanes
        .as_ref()
        .expect("lanes")
        .act_addr
        .get("logits")
        .ok_or("Qwen4 K=0 missing persistent logits")?;
    let (addr, bytes) = logits_read(base, j, b, eng.vocab, eng.stage_io.len())?;
    eng.dev
        .copy_d2h_pinned_sync(addr, &mut eng.stage_io, bytes)
        .map_err(|e| format!("read Qwen4 logits column {j}/{b}: {e}"))?;
    Ok(eng.stage_io.as_slice()[..bytes]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect())
}

/// Takes the tokens of a collected batched `K = 0` launch `tl` (`toks[j]`: lane `lanes[j]`'s)
/// and reports each slot's row to the step taps, once the lanes have handed them over.
fn land_k0(
    eng: &mut Qwen4Engine,
    runs: &mut [Option<Run>],
    lanes: &[usize],
    mut toks: Vec<i32>,
    tl: crate::engine::insight::Launch,
) -> Result<(), String> {
    let before: Vec<Option<Handing>> = lanes.iter().map(|&l| tap_before(eng, runs, l)).collect();
    for (j, (&lane, tok)) in lanes.iter().zip(&mut toks).enumerate() {
        let run = runs[lane].as_mut().expect("decoding lane");
        run.observe_cancel();
        if !run.done()
            && crate::core::lanes::slot_needs_host_pick(
                run.params.host_picked(),
                run.params.logprobs.is_some(),
            )
        {
            // Transport failure is a batch error. An empty grammar or a banned
            // pick ends only this request, without exposing the device fallback.
            let mut row = read_logits(eng, j, lanes.len())?;
            match run.pick_row(&mut row, *tok) {
                Ok(id) => *tok = id,
                Err(e) => run.pick_error = Some(e),
            }
        }
        run.advance(1, 1);
        if !run.done() {
            run.emit(*tok);
        }
        if run.done() {
            eng.lanes
                .as_mut()
                .expect("lanes")
                .table
                .finish(lane)
                .map_err(|e| format!("lanes: {e}"))?;
        }
    }
    eng.live.step(lanes.len() as u64, 0, 0);
    step_parities(runs, lanes);
    if eng.insight.is_some() {
        // step taps: each slot's one row (slot `j` is lane `lanes[j]`, its row `j`)
        let slots: Vec<SlotStep> = lanes
            .iter()
            .zip(&toks)
            .zip(before)
            .map(|((&lane, &tok), b)| SlotStep { lane, trows: 1, out: tap_after(runs, lane, b, &[tok]) })
            .collect();
        super::insight::step_slots(eng, tl, &slots, &slot_pfx)?;
    }
    Ok(())
}

/// Collects batched speculative launch `l`, has its lanes take their tokens (only the lanes
/// whose requests are still running when `only_live`: a launch queued ahead of a lane's end),
/// then reports to the step taps what each slot handed over. A slot whose lane handed nothing
/// over gives no readout; its rows still come before the next slot's.
fn land_spec(eng: &mut Qwen4Engine, runs: &mut [Option<Run>], l: &LaneLaunch, only_live: bool) -> Result<(), String> {
    let (em, em_ms) = spec_collect(eng, l)?;
    let before: Vec<Option<Handing>> = em.iter().map(|s| tap_before(eng, runs, s.lane)).collect();
    let taps: Vec<(usize, u64, Vec<i32>)> = if eng.insight.is_some() {
        em.iter().map(|s| (s.lane, s.rows, s.emitted.clone())).collect()
    } else {
        Vec::new()
    };
    let landing: Vec<CollectedSlot> = if only_live {
        em.into_iter().filter(|s| runs[s.lane].as_ref().is_some_and(|r| !r.done())).collect()
    } else {
        em
    };
    apply_spec(eng, runs, landing, l, em_ms)?;
    if taps.is_empty() {
        return Ok(());
    }
    let multi = l.lanes.len() > 1;
    let slots: Vec<SlotStep> = taps
        .iter()
        .zip(before)
        .map(|((lane, rows, e), b)| SlotStep { lane: *lane, trows: *rows, out: tap_after(runs, *lane, b, e) })
        .collect();
    let pfx = |j: u64| if multi { slot_pfx(j) } else { String::new() };
    super::insight::step_slots(eng, l.tap, &slots, &pfx)
}

fn lane_rows_of(
    eng: &Qwen4Engine,
    stepping: &[usize],
    runs: &[Option<Run>],
    cursor_of: &dyn Fn(usize) -> u64,
    pending_k: Option<u64>,
) -> Vec<(usize, u64)> {
    let rt = eng.lanes.as_ref().expect("lanes");
    let (narrow, wide) = rt.family.rows();
    let (narrow_k, wide_k) = (rt.family.narrow_k(), rt.family.wide_k());
    let has_gate = rt
        .family
        .draft
        .as_ref()
        .is_some_and(Q4LaneDraftCfg::has_gate);
    let planned_widths = rt.family.slot_widths_for(stepping.len() as u64);
    let run = |l: usize| runs[l].as_ref().expect("decoding lane");
    let pending_slice = pending_k.map(|k| [k]);
    let pending: &[u64] = pending_slice.as_ref().map_or(&[], |p| &p[..]);
    let select_rows = |r: &Run, cursor: u64, unpinned_agree: bool| -> u64 {
        let (go_wide, nk, wk) = if let Some(pin) = r.params.spec_k.or(r.params.force_draft_k) {
            (false, pin, pin)
        } else {
            (unpinned_agree, narrow_k, wide_k)
        };
        crate::core::qwen4::gate_slot_rows(
            go_wide,
            nk,
            wk,
            &planned_widths,
            wide,
            cursor,
            eng.lmax,
        )
    };

    if has_gate {
        let mut out: Vec<(usize, u64)> = stepping
            .iter()
            .map(|&l| {
                let r = run(l);
                let cursor = cursor_of(l);
                let rows = if stepping.len() == 1
                    && r.params.spec_k.or(r.params.force_draft_k).is_none()
                    && planned_widths.len() > 2
                {
                    let room = eng.lmax.saturating_sub(cursor).min(wide);
                    let wk = r
                        .policy_wide
                        .as_ref()
                        .map_or(wide_k, |pw| pw.choose_with_pending(room, pending))
                        .max(narrow_k);
                    crate::core::qwen4::gate_slot_rows(
                        r.agree,
                        narrow_k,
                        wk,
                        &planned_widths,
                        wide,
                        cursor,
                        eng.lmax,
                    )
                } else {
                    select_rows(r, cursor, r.agree)
                };
                (l, rows)
            })
            .collect();
        out.sort_by(|a, b| b.1.cmp(&a.1));
        return out;
    }

    // Solo decoding lane (`b == 1`): use the full per-width `WidthPolicy` across every compiled
    // width (`K = 1, 3, 7`), matching the solo engine instead of collapsing to binary narrow/wide.
    if stepping.len() == 1 {
        let l = stepping[0];
        let r = run(l);
        let cursor = cursor_of(l);
        if let Some(pin) = r.params.spec_k.or(r.params.force_draft_k) {
            let rows = crate::core::qwen4::gate_slot_rows(
                false,
                pin,
                pin,
                &planned_widths,
                wide,
                cursor,
                eng.lmax,
            );
            return vec![(l, rows)];
        }
        if let Some(p) = r.policy.as_ref() {
            let room = eng.lmax.saturating_sub(cursor).min(wide);
            let chosen_k = p.choose_with_pending(room, pending);
            let rows = if chosen_k > 0 {
                crate::core::qwen4::gate_slot_rows(
                    false,
                    chosen_k,
                    chosen_k,
                    &planned_widths,
                    wide,
                    cursor,
                    eng.lmax,
                )
            } else {
                crate::core::qwen4::gate_slot_rows(
                    false,
                    narrow_k,
                    wide_k,
                    &planned_widths,
                    wide,
                    cursor,
                    eng.lmax,
                )
            };
            return vec![(l, rows)];
        }
    }

    let b = stepping.len() as u64;
    let narrow_slots: Vec<(u64, u64)> = stepping.iter().map(|&l| (cursor_of(l), narrow)).collect();
    let need = batch_chunks(&narrow_slots, KV_CHUNK);
    let nch = step_chunks(need, eng.nch);
    let est = (wide > narrow).then(|| rt.widths.estimate(b, nch)).flatten();
    let milli = |x: f64| (x.max(0.0) * 1000.0).round() as u64;
    let expect = |l: usize, rows: u64| {
        run(l)
            .policy
            .as_ref()
            .map_or(0.0, |p| p.expected_tokens(rows - 1))
    };
    let total: u64 = stepping.iter().map(|&l| milli(expect(l, narrow))).sum();

    let mut out: Vec<(usize, u64)> = stepping
        .iter()
        .map(|&l| {
            let r = run(l);
            let unpinned_agree = r.params.spec_k.or(r.params.force_draft_k).is_none()
                && est.is_some_and(|(t0, extra)| {
                    let gain = milli(expect(l, wide)).saturating_sub(milli(expect(l, narrow)));
                    let nch_wide = step_chunks(
                        crate::verified::ln_batch_chunks(need, cursor_of(l), wide, KV_CHUNK),
                        eng.nch,
                    );
                    let chunk = rt.widths.narrow(b, nch_wide).map(|t| milli(t - t0));
                    let cost = crate::core::lanes::wide_cost(milli(extra), nch, nch_wide, chunk);
                    crate::core::lanes::lane_goes_wide(gain, cost, total, milli(t0))
                });
            (l, select_rows(r, cursor_of(l), unpinned_agree))
        })
        .collect();
    out.sort_by(|a, b| b.1.cmp(&a.1));
    out
}

/// A shared step is chosen only by the caller that checked both lanes.
/// Widths alone cannot select it because a
/// speculative slot may be planned with a single row near the context end.
// TODO(rusty-bends-overhaul): a launch is a shared step if and only if
// `paired_step` asked for one, and then it has a 2/4/8 verify slot and one row.
fn launch_kind(lanes: &[(usize, u64)], replay: bool, paired: bool) -> Result<Q4StepKind, String> {
    if !paired {
        return Ok(Q4StepKind::Spec {
            widths: lanes.iter().map(|&(_, t)| t).collect(),
            replay,
        });
    }
    match lanes {
        &[(s, width @ (2 | 4 | 8)), (k, 1)] if replay && s != k => {
            Ok(Q4StepKind::DFlashPlain { width })
        }
        _ => Err(format!(
            "qwen4 shared step: needs one verify slot of 2, 4 or 8 rows and one plain row, got {lanes:?}"
        )),
    }
}

fn spec_launch(
    eng: &mut Qwen4Engine,
    lanes: &[(usize, u64)],
    runs: &[Option<Run>],
    cursors: &[u64],
    parities: &[usize],
    paired: bool,
) -> Result<LaneLaunch, String> {
    let t0 = eng.lanes.as_ref().expect("lanes").timing.begin();
    let slots: Vec<(u64, u64)> = lanes.iter().zip(cursors).map(|(&(_, t), &c)| (c, t)).collect();
    let nch = step_chunks(batch_chunks(&slots, KV_CHUNK), eng.nch);
    for (j, &(c, r)) in slots.iter().enumerate() {
        if !slot_fits(c, r, nch, KV_CHUNK, eng.nch) {
            return Err(format!(
                "qwen4 batched spec: slot {j} (lane {}, rows to {}) does not fit {nch} chunks of {}",
                lanes[j].0,
                c + r,
                eng.nch
            ));
        }
    }
    let replay = eng.lanes.as_ref().expect("lanes").family.replay;
    let kind = launch_kind(lanes, replay, paired)?;
    let key: Q4StepKey = (kind, nch);
    ensure_recipe(eng, &key)?;
    let ids: Vec<usize> = lanes.iter().map(|&(l, _)| l).collect();
    // [taps] counted before it is submitted
    let tl = super::insight::launch_lanes(eng);
    prepare(eng, &key, &ids, parities, tl.slot)?;

    if eng.ple.is_some() || paired {
        let rt = eng.lanes.as_ref().expect("lanes");
        let (xfers, off) = if paired {
            stage_plain_rows(&mut eng.stage_io, &ids[1..], runs, rt.io_ids, &rt.io_cursor[1..])?
        } else {
            (Vec::new(), 0)
        };
        let act_addr = rt.act_addr.clone();
        let ple_slots: Vec<(&[i32], Option<&PleContext>)> = lanes
            .iter()
            .map(|&(l, w)| {
                let r = runs[l].as_ref().expect("decoding lane");
                let tokens = if paired && w == 1 {
                    std::slice::from_ref(&r.cur_tok)
                } else {
                    &r.spec_ids[..w as usize]
                };
                (tokens, r.ple_ctx.as_ref())
            })
            .collect();
        upload_batched_inputs(
            &eng.dev,
            &mut eng.stage_io,
            eng.ple.as_mut(),
            &act_addr,
            &ple_slots,
            xfers,
            off,
        )?;
    }

    let lk = launch_key(&key, &ids, parities, tl.slot);
    let total_rows: u64 = lanes.iter().map(|&(_, w)| w).sum();
    if let Some(p) = eng.prof.as_mut() {
        p.before_lane(&eng.dev)?;
    }
    let rt = eng.lanes.as_mut().expect("lanes");
    if let Some(mme_rt) = eng.mme_wave.as_mut() {
        mme_rt.arm_monolithic(
            &eng.dev,
            &rt.recipes[&key],
            total_rows,
            eng.spec.experts_per_tok,
        )?;
    }
    let event = rt.next_event;
    if let Some((ev, _)) = rt.events.get(event) {
        ev.record_compute(&eng.dev)
            .map_err(|e| format!("record qwen4 lane event: {e}"))?;
    }
    rt.recipes[&key]
        .launch_prepared(&eng.dev, &rt.launches[&lk])
        .map_err(|e| format!("launch {}: {e}", rt.family.name(&key)))?;
    if let Some((_, ev)) = rt.events.get(event) {
        ev.record_compute(&eng.dev)
            .map_err(|e| format!("record qwen4 lane event: {e}"))?;
    }
    rt.next_event = (event + 1) % rt.events.len().max(1);
    Ok(LaneLaunch {
        tap: tl,
        lanes: lanes.to_vec(),
        parities: parities.to_vec(),
        nch,
        key,
        event,
        t0,
        launched: Instant::now(),
    })
}

struct CollectedSlot {
    lane: usize,
    rows: u64,
    emitted: Vec<i32>,
    a_out: Option<u64>,
    next_ids: Option<Vec<i32>>,
    agree: Option<bool>,
}

fn spec_collect(
    eng: &mut Qwen4Engine,
    l: &LaneLaunch,
) -> Result<(Vec<CollectedSlot>, Option<f64>), String> {
    {
        let rt = eng.lanes.as_ref().expect("lanes");
        match rt.events.get(l.event) {
            Some((_, ev)) => ev
                .synchronize()
                .map_err(|e| format!("wait for qwen4 batched spec step: {e}"))?,
            None => eng.sync()?,
        }
    }
    if let Some(rt) = &mut eng.mme_wave {
        rt.check_step(&eng.dev)?;
    }
    let synced = Instant::now();
    let has_ple = eng.ple.is_some();
    let (has_gate, block) = {
        let rt = eng.lanes.as_ref().expect("lanes");
        (
            rt.family.draft.as_ref().is_some_and(Q4LaneDraftCfg::has_gate),
            rt.family.draft.as_ref().map_or(0, Q4LaneDraftCfg::block) as usize,
        )
    };
    let mut out = Vec::with_capacity(l.lanes.len());
    for (&(lane, t), &p) in l.lanes.iter().zip(&l.parities) {
        if t == 1 && matches!(l.key.0, Q4StepKind::DFlashPlain { .. }) {
            let src = eng.lanes.as_ref().expect("lanes").io_tokens;
            let emitted = read_lane_i32s(eng, src, 1)?;
            if !u64::try_from(emitted[0]).is_ok_and(|tok| tok < eng.vocab) {
                return Err("qwen4: sampled ID outside the vocabulary".into());
            }
            out.push(CollectedSlot { lane, rows: 1, emitted, a_out: None, next_ids: None, agree: None });
            continue;
        }
        let q = crate::core::qwen4::lane_parity_step(true, p as u64) as usize;
        let (emit_addr, a_addr, ids_addr, gate_addr) = {
            let sb = &eng.lanes.as_ref().expect("lanes").bufs[lane].spec_step_bufs;
            (
                sb[&format!("sp_emit{p}")],
                has_ple.then(|| sb[&format!("sp_a{q}")]),
                (has_ple || has_gate).then(|| sb[&format!("sp_ids{q}")]),
                has_gate.then(|| sb[&format!("sp_gate{p}")]),
            )
        };
        let emitted = read_lane_i32s(eng, emit_addr, t as usize)?;
        let a_out = match a_addr {
            Some(addr) => {
                let raw = read_lane_i32s(eng, addr, 1)?[0];
                let ok = u64::try_from(raw)
                    .is_ok_and(|a| crate::verified::q4_slot_ok(a, t));
                if !ok {
                    return Err(format!("qwen4 lanes: invalid accepted row {raw} of {t}"));
                }
                Some(raw as u64)
            }
            None => None,
        };
        let next_ids = match ids_addr {
            Some(addr) => Some(read_lane_i32s(eng, addr, block)?),
            None => None,
        };
        let agree = match (gate_addr, next_ids.as_ref()) {
            (Some(addr), Some(next)) => {
                let g = read_lane_i32s(eng, addr, 1)?[0];
                Some(next.get(1).copied() == Some(g))
            }
            _ => None,
        };
        out.push(CollectedSlot {
            lane,
            rows: t,
            emitted,
            a_out,
            next_ids,
            agree,
        });
    }

    let rt = eng.lanes.as_mut().expect("lanes");
    rt.timing.end(l.t0, l.launched, synced);
    if let Q4StepKind::DFlashPlain { width } = l.key.0 {
        let index = match width {
            2 => 0,
            4 => 1,
            8 => 2,
            _ => return Err("qwen4: unplanned DFlash2 width".into()),
        };
        rt.timing.shared[index] += 1;
    }
    let mut step_ms = None;
    if let Some((a, b)) = rt.events.get(l.event) {
        if let Ok(ns) = DeviceEvent::elapsed_ns(a, b) {
            let ms = ns as f64 / 1e6;
            step_ms = Some(ms);
            let (narrow, wide_rows) = rt.family.rows();
            if l.lanes.iter().all(|&(_, t)| t == narrow || t == wide_rows) {
                let wide = l.lanes.iter().filter(|&&(_, t)| t == wide_rows).count() as u64;
                rt.widths.observe(l.lanes.len() as u64, l.nch, wide, ms);
            }
        }
    }
    if step_ms.is_none() {
        let wall_ms = (synced - l.launched).as_secs_f64() * 1e3;
        if wall_ms > 0.0 {
            step_ms = Some(wall_ms);
        }
    }
    Ok((out, step_ms))
}

fn step_parities(runs: &mut [Option<Run>], stepped: &[usize]) {
    for (lane, slot) in runs.iter_mut().enumerate() {
        if let Some(run) = slot.as_mut() {
            run.parity =
                crate::core::qwen4::lane_parity_step(stepped.contains(&lane), run.parity as u64)
                    as usize;
        }
    }
}

/// A batched speculative launch's results (`launched`: its step recipe), applied to its lanes
/// and reported to the live record.
fn apply_spec(
    eng: &mut Qwen4Engine,
    runs: &mut [Option<Run>],
    collected: Vec<CollectedSlot>,
    launched: &LaneLaunch,
    step_ms: Option<f64>,
) -> Result<(), String> {
    let solo_ms = matches!(&launched.key.0, Q4StepKind::Spec { widths, .. } if widths.len() == 1)
        .then_some(step_ms)
        .flatten()
        .filter(|&m| m > 0.0);
    let stepped: Vec<usize> = collected.iter().map(|s| s.lane).collect();
    // the launch's totals over its lanes, for the live record (report-only)
    let (mut live_emitted, mut live_drafted, mut live_kept) = (0u64, 0u64, 0u64);
    let landed = !collected.is_empty();
    for slot in collected {
        let lane = slot.lane;
        let rows = slot.rows;
        let run = runs[lane].as_mut().expect("decoding lane");
        let n_emit = slot.emitted.iter().take_while(|&&v| v >= 0).count();
        if n_emit == 0 {
            return Err(format!(
                "qwen4 lane {lane}: accept emitted 0 tokens at cursor {} ({:?})",
                run.cursor, slot.emitted
            ));
        }
        if let Some(ctx) = run.ple_ctx.as_mut() {
            let a = slot.a_out.unwrap_or((n_emit as u64).saturating_sub(1));
            let adv = crate::core::qwen4::ple_advance(a, rows)
                .ok_or("qwen4 lanes: ple_advance on zero-row slot")? as usize;
            if rows == 1 && matches!(launched.key.0, Q4StepKind::DFlashPlain { .. }) {
                // A plain slot consumes its input token. It owns no draft block.
                ctx.advance(std::slice::from_ref(&run.cur_tok));
            } else {
                ctx.advance(&run.spec_ids[..adv]);
            }
        }
        if let Some(next) = slot.next_ids {
            run.spec_ids = next;
        }
        if let Some(ag) = slot.agree {
            run.agree = ag;
        }
        run.advance(n_emit as u64, rows);
        let drafted = crate::verified::ln_step_drafted(rows);
        let kept = crate::verified::ln_step_kept(rows, n_emit as u64);
        run.drafted += drafted;
        run.accepted += kept;
        live_drafted += drafted;
        live_kept += kept;
        if drafted > 0 {
            if let Some(p) = run.policy.as_mut() {
                if let Some(ms) = solo_ms {
                    p.observe(drafted, kept as usize, ms);
                } else {
                    p.observe_acceptance(drafted, kept as usize);
                }
            }
            if let Some(pw) = run.policy_wide.as_mut() {
                if rows > eng.lanes.as_ref().expect("lanes").family.rows().0 {
                    if let Some(ms) = solo_ms {
                        pw.observe(drafted, kept as usize, ms);
                    } else {
                        pw.observe_acceptance(drafted, kept as usize);
                    }
                }
            }
        }
        run.observe_cancel();
        for &tok in &slot.emitted[..n_emit] {
            if run.done() {
                break;
            }
            run.emit(tok);
            live_emitted += 1;
        }
        if run.done() {
            eng.lanes
                .as_mut()
                .expect("lanes")
                .table
                .finish(lane)
                .map_err(|e| format!("lanes: {e}"))?;
        }
    }
    step_parities(runs, &stepped);
    if landed {
        eng.live.step_timed_with(
            live_emitted,
            live_drafted,
            live_kept,
            launched.t0,
            launched.launched,
            lane_traffic_key(&launched.key),
            || lane_traffic(eng, &launched.key),
        );
    }
    Ok(())
}

fn group_has_live_gate(has_gate: bool, lanes: &[usize], runs: &[Option<Run>]) -> bool {
    has_gate
        && lanes.iter().any(|&l| {
            runs[l]
                .as_ref()
                .is_some_and(|r| r.params.spec_k.or(r.params.force_draft_k).is_none())
        })
}

/// TODO(rusty-bends-overhaul): the whole verify block and the sampled row
/// must fit the same resident first bucket, including at exact chunk ends.
fn pair_fits(verify: u64, width: u64, plain: u64, lmax: u64, chunks: u64) -> bool {
    matches!(width, 2 | 4 | 8)
        && verify.checked_add(width).is_some_and(|end| end <= lmax.min(KV_CHUNK))
        && plain < lmax.min(KV_CHUNK)
        && slot_fits(verify, width, 1, KV_CHUNK, chunks)
        && slot_fits(plain, 1, 1, KV_CHUNK, chunks)
}

/// Try one synchronous share. Every refusal precedes staging or updating a lane;
/// the plain lane keeps its own sampler and never reads slot zero's draft state.
fn paired_step(
    eng: &mut Qwen4Engine,
    runs: &mut [Option<Run>],
    batch: &[usize],
) -> Result<bool, String> {
    let &[a, b] = batch else {
        return Ok(false);
    };
    let rt = eng.lanes.as_ref().expect("lanes");
    if !rt.family.pairs_plain(rt.n, rt.sampled) || a == b {
        return Ok(false);
    }
    let (s, k) = if runs[a].as_ref().is_some_and(|r| r.use_spec) { (a, b) } else { (b, a) };
    let verify = runs[s].as_ref().expect("decoding speculative lane");
    let plain = runs[k].as_ref().expect("decoding plain lane");
    if !verify.use_spec || verify.sampled || plain.use_spec || !plain.sampled
        || plain.params.host_picked() || plain.params.logprobs.is_some()
        || verify.done() || plain.done()
    {
        return Ok(false);
    }
    let planned = lane_rows_of(eng, &[s], runs, &|_| verify.cursor, None);
    let &[(_, width)] = planned.as_slice() else {
        return Ok(false);
    };
    if !pair_fits(verify.cursor, width, plain.cursor, eng.lmax, eng.nch)
        || !rt.recipes.contains_key(&(Q4StepKind::DFlashPlain { width }, 1))
    {
        return Ok(false);
    }
    let cursors = [verify.cursor, plain.cursor];
    let parities = [verify.parity, plain.parity];
    let launch = spec_launch(eng, &[(s, width), (k, 1)], runs, &cursors, &parities, true)?;
    land_spec(eng, runs, &launch, false)?;
    Ok(true)
}

fn spec_group_step(
    eng: &mut Qwen4Engine,
    runs: &mut [Option<Run>],
    group: &[usize],
    waiting: bool,
    one_group: bool,
    ahead: &mut Option<LaneLaunch>,
) -> Result<(), String> {
    let has_ple = eng.ple.is_some();
    // V2 reuses a mutable slot window and checks a counter delta for one dispatch at a time.
    let needs_step_fence = eng.mme_wave.as_ref().is_some_and(|rt| rt.needs_step_fence());
    let (narrow_k, wide_k, wide, has_gate) = {
        let rt = eng.lanes.as_ref().expect("lanes");
        (
            rt.family.narrow_k(),
            rt.family.wide_k(),
            rt.family.rows().1,
            rt.family
                .draft
                .as_ref()
                .is_some_and(Q4LaneDraftCfg::has_gate),
        )
    };
    let lmax = eng.lmax;
    let parity = |runs: &[Option<Run>], l: usize| runs[l].as_ref().expect("decoding lane").parity;

    if let Some(a) = ahead.take() {
        let mut lanes_a: Vec<usize> = a.lanes.iter().map(|&(l, _)| l).collect();
        lanes_a.sort_unstable();
        let mut lanes_g = group.to_vec();
        lanes_g.sort_unstable();
        let bound: BTreeMap<usize, u64> = a
            .lanes
            .iter()
            .map(|&(l, t)| (l, runs[l].as_ref().expect("decoding lane").cursor + t))
            .collect();
        let has_live_gate = group_has_live_gate(has_gate, &lanes_a, runs);
        let queue_widths = eng
            .lanes
            .as_ref()
            .expect("lanes")
            .family
            .slot_widths_for(lanes_a.len() as u64);
        let can_queue = !needs_step_fence
            && crate::core::qwen4::queue_ahead_ok(has_ple, has_live_gate)
            && crate::core::lanes::queue_ahead(
                waiting,
                one_group && lanes_a == lanes_g,
                bound.iter().all(|(&l, &c)| {
                    let r = runs[l].as_ref().expect("decoding lane");
                    let (nk, wk) = r
                        .params
                        .spec_k
                        .or(r.params.force_draft_k)
                        .map_or((narrow_k, wide_k), |pin| (pin, pin));
                    crate::core::qwen4::gate_slot_rows(
                        false,
                        nk,
                        wk,
                        &queue_widths,
                        wide,
                        c,
                        lmax,
                    ) > 1
                }),
            );
        let next = if can_queue {
            let lanes: Vec<usize> = a.lanes.iter().map(|&(l, _)| l).collect();
            let pending_k = (a.lanes.len() == 1).then(|| a.lanes[0].1.saturating_sub(1));
            let with_rows: Vec<(usize, u64)> =
                lane_rows_of(eng, &lanes, runs, &|l| bound[&l], pending_k)
                .into_iter()
                .filter(|&(_, w)| w > 1)
                .collect();
            if with_rows.len() == lanes.len() {
                let cursors: Vec<u64> = with_rows.iter().map(|&(l, _)| bound[&l]).collect();
                let parities: Vec<usize> = with_rows
                    .iter()
                    .map(|&(l, _)| {
                        let p = a.parities[a.lanes.iter().position(|&(x, _)| x == l).expect("lane")];
                        crate::core::qwen4::lane_parity_step(true, p as u64) as usize
                    })
                    .collect();
                Some(spec_launch(eng, &with_rows, runs, &cursors, &parities, false)?)
            } else {
                None
            }
        } else {
            None
        };
        land_spec(eng, runs, &a, false)?;
        if let Some(b) = next {
            let ended = b
                .lanes
                .iter()
                .any(|&(l, _)| runs[l].as_ref().is_none_or(|r| r.done()));
            if crate::core::lanes::ahead_lands(ended) {
                land_spec(eng, runs, &b, true)?;
            } else {
                *ahead = Some(b);
            }
        }
        return Ok(());
    }

    let planned = lane_rows_of(
        eng,
        group,
        runs,
        &|l| runs[l].as_ref().expect("decoding lane").cursor,
        None,
    );
    let with_rows: Vec<(usize, u64)> = planned.iter().copied().filter(|&(_, w)| w > 1).collect();
    let tail: Vec<usize> = planned
        .into_iter()
        .filter_map(|(l, w)| (w <= 1).then_some(l))
        .collect();
    if !with_rows.is_empty() {
        let launched_lanes: Vec<usize> = with_rows.iter().map(|&(l, _)| l).collect();
        let cursors: Vec<u64> = with_rows
            .iter()
            .map(|&(l, _)| runs[l].as_ref().expect("decoding lane").cursor)
            .collect();
        let parities: Vec<usize> = with_rows.iter().map(|&(l, _)| parity(runs, l)).collect();
        let a = spec_launch(eng, &with_rows, runs, &cursors, &parities, false)?;
        let has_live_gate = group_has_live_gate(has_gate, &launched_lanes, runs);
        if !needs_step_fence
            && crate::core::qwen4::queue_ahead_ok(has_ple, has_live_gate)
            && crate::core::lanes::queue_ahead(waiting, one_group && tail.is_empty(), true)
        {
            *ahead = Some(a);
            return Ok(());
        }
        land_spec(eng, runs, &a, false)?;
    }
    if !tail.is_empty() {
        // Fallback single-row step via batched K=0 for any lane within `narrow - 1` of `lmax`.
        let (toks, tl) = step_k0(eng, &tail, runs, false)?;
        // (its launch, marked by `step_k0`, reported to the live record by `land_k0`)
            land_k0(eng, runs, &tail, toks, tl)?;
    }
    Ok(())
}

fn publish(
    eng: &Qwen4Engine,
    feed: &mut dyn LaneFeed,
    runs: &[Option<Run>],
    pre: &[Option<Prefilling>],
) {
    let v = view(eng.lanes.as_ref().expect("lanes"), runs, pre);
    eng.live.lane_view(&v);
    feed.lanes(&v);
}

/// Microseconds since `t0` (the lane schedule's time unit).
fn micros_since(t0: Instant) -> u64 {
    u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX)
}

/// Drains the prefill tile in flight unless the next piece of work is the next tile of its own
/// lane (`next`), and charges the slice's time to the schedule (`slice_t0`: when it began).
fn settle(
    eng: &mut Qwen4Engine,
    sched: &mut LaneSched,
    slice_t0: &mut Option<Instant>,
    next: Option<usize>,
    pre: &[Option<Prefilling>],
) -> Result<(), String> {
    if !sched.must_drain(next) {
        return Ok(());
    }
    eng.prefill_drain()?;
    let us = slice_t0.take().map_or(0, micros_since);
    let decoding = eng.lanes.as_ref().expect("lanes").table.batch().len() as u64;
    let prefilling = pre.iter().flatten().count() as u64;
    sched.slice_drained(us, decoding, prefilling);
    Ok(())
}

/// One prefill slice of lane `lane`: its next tile, and after the prompt's last tile its first
/// token (the lane decodes from then on).
fn prefill_turn(
    eng: &mut Qwen4Engine,
    feed: &mut dyn LaneFeed,
    runs: &mut [Option<Run>],
    pre: &mut [Option<Prefilling>],
    sched: &mut LaneSched,
    slice_t0: &mut Option<Instant>,
    lane: usize,
) -> Result<(), String> {
    let mut p = pre[lane]
        .take()
        .ok_or("internal: a prefill turn for a lane that does not prefill")?;
    let t0 = Instant::now();
    // (this lane was taken out of `pre` above: it counts as prefilling for its own slice, as
    // it does for a middle slice settled in `settle`)
    let counts = |eng: &Qwen4Engine, pre: &[Option<Prefilling>]| {
        (
            eng.lanes.as_ref().expect("lanes").table.batch().len() as u64,
            pre.iter().flatten().count() as u64 + 1,
        )
    };
    let started = match prefill_slice(eng, lane, &mut p) {
        Ok(Slice::More) => {
            pre[lane] = Some(p);
            *slice_t0 = Some(t0);
            sched.slice_launched(lane);
            return Ok(());
        }
        Ok(Slice::Ready { cancelled, r_last }) => {
            let (decoding, prefilling) = counts(eng, pre);
            let started = finish_prefill(eng, lane, p, cancelled, r_last);
            // (the readout and the first token were read back: nothing is in flight)
            *slice_t0 = None;
            sched.slice_ended(lane, micros_since(t0), decoding, prefilling);
            started?
        }
        Err(e) => {
            // (the engine drained the streams and recorded the failure)
            let (decoding, prefilling) = counts(eng, pre);
            *slice_t0 = None;
            sched.slice_ended(lane, micros_since(t0), decoding, prefilling);
            let breaker = p.breaker.clone();
            fail_device_start(eng, lane, breaker.as_ref(), p.exclusive, &mut p.out, e)?
        }
    };
    let t = &mut eng.lanes.as_mut().expect("lanes").table;
    match started {
        None => {
            t.fail(lane).map_err(|e| format!("lanes: {e}"))?;
            t.release(lane).map_err(|e| format!("lanes: {e}"))?;
        }
        Some(run) => {
            if run.done() {
                t.finish(lane).map_err(|e| format!("lanes: {e}"))?;
            } else {
                t.prefilled(lane).map_err(|e| format!("lanes: {e}"))?;
            }
            runs[lane] = Some(run);
        }
    }
    publish(eng, feed, runs, pre);
    Ok(())
}

/// The lane loop. A request enters a free lane without running its prompt; from then on every
/// pass gives the card to one piece of work, as `LaneSched` (the verified `lt_turn`) says: one
/// prefill slice of one lane, or one decode step of every decoding lane. A decoding lane so keeps
/// stepping while another lane's long prompt is prefilled, and two prompts share the card slice
/// by slice.
fn serve_loop(
    eng: &mut Qwen4Engine,
    feed: &mut dyn LaneFeed,
    runs: &mut [Option<Run>],
    pre: &mut [Option<Prefilling>],
) -> Result<(), String> {
    let mut ahead: Option<LaneLaunch> = None;
    let mut sched = LaneSched::new(runs.len());
    // when the prefill slice whose tile is in flight began
    let mut slice_t0: Option<Instant> = None;
    loop {
        eng.check_unpoisoned()?;
        let mut waiting = false;
        loop {
            eng.check_unpoisoned()?;
            let idle = eng.lanes.as_ref().expect("lanes").table.busy() == 0;
            let exclusive = match feed.head(idle) {
                FeedHead::End => {
                    eng.check_unpoisoned()?;
                    if let Some(a) = ahead.take() {
                        spec_collect(eng, &a)?;
                    }
                    return Ok(());
                }
                FeedHead::Empty => break,
                FeedHead::Job { exclusive } => exclusive,
            };
            waiting = true;
            if !eng
                .lanes
                .as_ref()
                .expect("lanes")
                .table
                .can_admit(exclusive)
            {
                break;
            }
            eng.check_unpoisoned()?;
            let Some(job) = feed.take() else { break };
            // a tile in flight is drained before a new request touches the card
            settle(eng, &mut sched, &mut slice_t0, None, pre)?;
            let lane = eng
                .lanes
                .as_ref()
                .expect("lanes")
                .table
                .route(|_| crate::core::lanes::Offer::default())
                .ok_or("internal: Qwen4 lane gate admitted a request with no free lane")?;
            eng.lanes
                .as_mut()
                .expect("lanes")
                .table
                .admit(lane, exclusive)
                .map_err(|e| format!("lanes: {e}"))?;
            publish(eng, feed, runs, pre);
            match begin_lane(eng, lane, job)? {
                None => {
                    let t = &mut eng.lanes.as_mut().expect("lanes").table;
                    t.fail(lane).map_err(|e| format!("lanes: {e}"))?;
                    t.release(lane).map_err(|e| format!("lanes: {e}"))?;
                }
                // (its prompt runs slice by slice from the next pass on)
                Some(p) => {
                    pre[lane] = Some(p);
                    sched.admitted(lane);
                }
            }
            publish(eng, feed, runs, pre);
        }

        eng.check_unpoisoned()?;

        if let Some(a) = ahead.take() {
            let mut queued: Vec<usize> = a.lanes.iter().map(|&(l, _)| l).collect();
            queued.sort_unstable();
            let mut now = eng.lanes.as_ref().expect("lanes").table.batch();
            now.sort_unstable();
            if queued == now {
                ahead = Some(a);
            } else {
                land_spec(eng, runs, &a, true)?;
            }
        }

        let batch = eng.lanes.as_ref().expect("lanes").table.batch();
        let prefilling: Vec<usize> = (0..pre.len()).filter(|&l| pre[l].is_some()).collect();
        let next_prefill = sched.next_prefill(prefilling.iter().map(|&l| {
            let left = pre[l].as_ref().and_then(|p| p.st.as_ref()).map_or(0, |st| st.tiles_left());
            (l, left)
        }));
        let turn = sched.turn(!prefilling.is_empty(), !batch.is_empty(), ahead.is_some());
        // A tile in flight is drained now unless this turn is the next tile of its own lane.
        // (Draining only raises the decode time owed from its floor, so the turn stands.)
        let own_tile = match turn {
            LaneTurn::LtPrefill => next_prefill,
            LaneTurn::LtDecode | LaneTurn::LtIdle => None,
        };
        settle(eng, &mut sched, &mut slice_t0, own_tile, pre)?;

        match turn {
            LaneTurn::LtIdle => {}
            LaneTurn::LtPrefill => {
                let lane = next_prefill
                    .ok_or("internal: a prefill turn with no prefilling lane")?;
                prefill_turn(eng, feed, runs, pre, &mut sched, &mut slice_t0, lane)?;
            }
            LaneTurn::LtDecode => {
                let t_step = Instant::now();
                // no step is queued ahead while a lane prefills: its next tile waits for it
                let hold = crate::core::lanes::ahead_held(waiting, !prefilling.is_empty());
                // Speculation is greedy here. All K=0 lanes can share the trunk because
                // the sampled readout honours each lane's own F_GREEDY flag.
                if ahead.is_none() && paired_step(eng, runs, &batch)? {
                    report_steps(runs);
                } else {
                    for use_spec in [true, false] {
                        let group: Vec<usize> = batch
                            .iter()
                            .copied()
                            .filter(|&l| runs[l].as_ref().is_some_and(|r| r.use_spec == use_spec && !r.done()))
                            .collect();
                        if group.is_empty() {
                            continue;
                        }
                        if use_spec {
                            let one_group = batch.len() == group.len();
                            // (each launch that lands reports its own tokens to the live record:
                            // `apply_spec`)
                            spec_group_step(eng, runs, &group, hold, one_group, &mut ahead)?;
                            report_steps(runs);
                        } else {
                            let sampled = group.iter().any(|&l| runs[l].as_ref().is_some_and(|r| r.sampled));
                            let (toks, tl) = step_k0(eng, &group, runs, sampled)?;
                            land_k0(eng, runs, &group, toks, tl)?;
                            report_steps(runs);
                        }
                    }
                }
                sched.step_ended(micros_since(t_step));
            }
        }

        let drained = eng.lanes.as_ref().expect("lanes").table.drained();
        for lane in drained.iter().copied() {
            if let Some(run) = runs[lane].take() {
                end_lane(eng, lane, run);
            }
            eng.lanes
                .as_mut()
                .expect("lanes")
                .table
                .release(lane)
                .map_err(|e| format!("lanes: {e}"))?;
        }
        if !drained.is_empty() || (!batch.is_empty() && matches!(turn, LaneTurn::LtDecode)) {
            publish(eng, feed, runs, pre);
        }
    }
}

/// Serves requests in `feed` across `Qwen4Engine`'s parallel lanes until `feed` ends.
pub(super) fn serve(eng: &mut Qwen4Engine, feed: &mut dyn LaneFeed) -> Result<(), String> {
    eng.check_unpoisoned()?;
    let n = eng.lanes.as_ref().expect("lanes").n;
    let mut runs: Vec<Option<Run>> = (0..n).map(|_| None).collect();
    let mut pre: Vec<Option<Prefilling>> = (0..n).map(|_| None).collect();
    let clear_table = |eng: &mut Qwen4Engine| {
        let rt = eng.lanes.as_mut().expect("lanes");
        if let Err(le) = rt.table.fail_all() {
            eprintln!("[gaudium] internal: qwen4 lanes: {le}; resetting lane table");
            rt.table = LaneTable::new(n);
        }
    };
    let loop_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        serve_loop(eng, feed, &mut runs, &mut pre)
    }));
    let mut res = match loop_res {
        Ok(r) => r,
        Err(panic) => {
            if let Some(p) = eng.ple.as_mut() {
                p.invalidate();
            }
            let drain_ok = eng.dev.sync_all().is_ok() && !eng.dev.is_undrained();
            eng.drain_failed = crate::core::qwen4::drain_poison_next(eng.is_poisoned(), drain_ok);
            if eng.drain_failed {
                eng.preserve_resources_for_teardown();
            }
            runs.iter_mut().for_each(|slot| {
                let _ = slot.take();
            });
            pre.iter_mut().for_each(|slot| {
                let _ = slot.take();
            });
            clear_table(eng);
            activate(eng, 0);
            std::panic::resume_unwind(panic);
        }
    };
    if let Some(line) = eng.lanes.as_mut().expect("lanes").timing.report() {
        if eng.verbose {
            eprintln!("{line}");
        }
    }
    if !eng.is_poisoned() {
        if let Some(p) = eng.prof.as_mut() {
            res = res.and(p.end_lanes(&eng.dev));
        }
    }
    if let Err(e) = &res {
        if let Some(p) = eng.ple.as_mut() {
            p.invalidate();
        }
        let sync_res = eng.dev.sync_all().map_err(|se| se.to_string());
        // Record drain/poison state before invoking caller callbacks so an unwinding callback cannot
        // observe an unpoisoned engine.
        eng.drain_failed = eng.is_poisoned();
        let drain_err =
            fail_start_with_drain::<Run>(&mut eng.drain_failed, e, sync_res).err();
        if eng.drain_failed {
            eng.preserve_resources_for_teardown();
        }
        clear_table(eng);
        let err_msg = e.clone();
        if let Some(de) = drain_err {
            res = Err(de);
        }
        for (lane, slot) in runs.iter_mut().enumerate() {
            if let Some(mut run) = slot.take() {
                activate(eng, lane);
                // a failure the circuit breaker did not cause is recorded as its fault event
                if let Some(b) = run.breaker.as_ref().filter(|b| !b.ended()) {
                    b.fault(&err_msg);
                }
                let _ = super::insight::end_request(eng, lane);
                let ev = done_event(Err(err_msg.clone()), eng, run.exclusive);
                (run.out)(ev);
            }
        }
        // the requests whose prompts were still being prefilled end with the same error
        for (lane, slot) in pre.iter_mut().enumerate() {
            if let Some(mut p) = slot.take() {
                activate(eng, lane);
                end_failed_start(eng, lane, p.breaker.as_ref(), &err_msg);
                let ev = done_event(Err(err_msg.clone()), eng, p.exclusive);
                (p.out)(ev);
            }
        }
        let v = view(eng.lanes.as_ref().expect("lanes"), &runs, &pre);
        eng.live.lane_view(&v);
        feed.lanes(&v);
    }
    activate(eng, 0);
    res
}

/// Minimum staging buffer size needed for batched PLE uploads across `n` widest slots,
/// honoring at least `floor_bytes` (which carries single-stream `q4_stage_io_bytes`).
pub(super) fn min_stage_io_bytes(
    spec: &ModelSpec,
    ple_layers: usize,
    max_slots: u64,
    floor_bytes: u64,
) -> Result<usize, String> {
    let base_off = 32u64
        .checked_mul(super::IO_ALIGN as u64)
        .ok_or_else(|| "qwen4 lanes: PLE header staging size overflow".to_string())?;
    let needed_u64 = if ple_layers > 0 {
        if let Some(q) = spec.qwen4.as_ref() {
            let batch_bytes = crate::core::qwen4::ple_batch_bytes(max_slots, q.ple_embed_dim)
                .ok_or_else(|| "qwen4 lanes: min_stage_io_bytes batch byte size overflow".to_string())?;
            let align_u64 = u64::try_from(super::IO_ALIGN)
                .map_err(|_| "qwen4 lanes: IO_ALIGN overflow".to_string())?;
            let mut off = base_off;
            for _ in 0..ple_layers {
                off = crate::core::qwen4::ple_stage_next_off(off, batch_bytes, align_u64)
                    .ok_or_else(|| "qwen4 lanes: min_stage_io_bytes staging offset overflow".to_string())?;
            }
            off
        } else {
            base_off
        }
    } else {
        base_off
    };
    usize::try_from(floor_bytes.max(needed_u64))
        .map_err(|_| "qwen4 lanes: min_stage_io_bytes exceeds host usize".to_string())
}

#[cfg(test)]
mod tests {
    use super::super::graphs::{
        build_q4_decode_step_graph, build_q4_head_t1_graph, q4_active_ctx, qwen4_required_elfs_for,
    };
    use super::super::tests::{drafter_cfg, spec_35b, spec_35b_mtp};
    use super::super::{
        check_options, classify, gib, planned_bytes, served_lanes, validated_ple_layers, Q4Plan,
        TileGraphs, HBM_HEADROOM_BYTES,
    };
    use super::*;
    use crate::core::hbm::HbmLedgerGuard;
    use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
    use crate::engine::qwen4::ref_twin::{
        test_ckpt::{Dims, Synth},
        Qwen4RefTwin, RefOptions,
    };
    use crate::engine::sampler::SAMPLER_ELFS;
    use crate::engine::step_opts::GdnVerify;
    use crate::engine::EngineConfig;
    use crate::verified::HbmCat;
    use crate::vision::vit::VisionTower;
    use crate::vision::VisionSpec;
    use std::collections::BTreeSet;

    fn test_family(
        fp8: bool,
        draft: Option<Q4LaneDraftCfg>,
        ks: Vec<u64>,
        replay: bool,
    ) -> Q4LaneFamily {
        Q4LaneFamily {
            fp8,
            fp8_moe: fp8,
            lm_head: crate::engine::lm_head::LmHeadPrecision::Bf16,
            gdn_fast: true,
            replay,
            mme_wave: false,
            ks,
            draft,
            tapped: Vec::new(),
        }
    }

    #[test]
    fn shared_q4_step_is_first_bucket_only_and_obeys_the_active_widths() {
        let mut family = test_family(false, Some(Q4LaneDraftCfg::DFlash2 {
            cfg: drafter_cfg(),
            mtp_gate: false,
        }), vec![1, 3, 7], true);
        assert!(!family.pairs_plain(2, true));
        family.mme_wave = true;
        assert!(family.pairs_plain(2, true));
        assert!(!family.pairs_plain(2, false));
        assert!(!family.pairs_plain(1, true));
        assert!(!family.pairs_plain(3, true));
        family.tapped = vec!["L31_qb".into(), "s0_L31_qb".into(), "s1_L31_qb".into()];
        assert!(family.pairs_plain(2, true));
        {
            let keys = family.pair_keys(&spec_35b(), 2, true);
            for width in [2, 4, 8] {
                let kind = Q4StepKind::DFlashPlain { width };
                assert!(keys.contains(&(kind.clone(), 1)));
                assert!(!keys.contains(&(kind.clone(), 2)));
                assert_eq!(step_key_rows(&(kind, 1)), width + 1);
                let last = KV_CHUNK - width;
                assert!(pair_fits(last, width, KV_CHUNK - 1, KV_CHUNK * 2, 2));
                assert!(!pair_fits(last + 1, width, 0, KV_CHUNK * 2, 2));
                assert!(!pair_fits(0, width, KV_CHUNK, KV_CHUNK * 2, 2));
                assert!(!pair_fits(last, width, 1, KV_CHUNK - 1, 2));
                assert!(!pair_fits(u64::MAX, width, 0, KV_CHUNK, 1));
            }
        }
        assert!(!pair_fits(0, 1, 0, KV_CHUNK, 1));
        // The launch kind follows the caller, never the widths: two speculative
        // slots of which the second has one row stay a speculative step.
        for replay in [false, true] {
            assert_eq!(
                launch_kind(&[(0, 4), (1, 1)], replay, false),
                Ok(Q4StepKind::Spec { widths: vec![4, 1], replay })
            );
        }
        for width in [2, 4, 8] {
            assert_eq!(
                launch_kind(&[(1, width), (0, 1)], true, true),
                Ok(Q4StepKind::DFlashPlain { width })
            );
        }
        assert!(launch_kind(&[(0, 4), (1, 1)], false, true).is_err());
        for lanes in [
            &[(0, 4)][..],
            &[(1, 4), (1, 1)],
            &[(0, 4), (1, 2)],
            &[(0, 1), (1, 1)],
            &[(0, 3), (1, 1)],
            &[(0, 4), (1, 1), (2, 1)],
        ] {
            assert!(launch_kind(lanes, true, true).is_err());
        }
        family.tapped.push("L31_R_out".into());
        assert!(!family.pairs_plain(2, true));
        family.tapped.clear();
        family.fp8_moe = true;
        assert!(!family.pairs_plain(2, true));
        family.fp8_moe = false;
        family.replay = false;
        assert!(!family.pairs_plain(2, true));
        family.replay = true;
        family.draft = Some(Q4LaneDraftCfg::DFlash2 { cfg: drafter_cfg(), mtp_gate: true });
        assert!(!family.pairs_plain(2, true));
        family.draft = None;
        assert!(!family.pairs_plain(2, true));
    }

    fn plan_family_specs(
        spec: &ModelSpec,
        lmax: u64,
        nch: u64,
        n: usize,
        family: &Q4LaneFamily,
        sampled: bool,
    ) -> (Q4Plan, BTreeMap<String, u64>, Option<Q4BatchedIoLayout>, u64) {
        let ple_layers = validated_ple_layers(spec).unwrap();
        let tile = 64u64;
        let head = build_q4_head_t1_graph(spec, &[]);
        let step = build_q4_decode_step_graph(spec, lmax, nch, &[]);
        let has_df2 = matches!(family.draft, Some(Q4LaneDraftCfg::DFlash2 { .. }));
        let has_mtp = matches!(
            family.draft,
            Some(Q4LaneDraftCfg::Mtp { .. }) | Some(Q4LaneDraftCfg::DFlash2 { mtp_gate: true, .. })
        );
        let tg = TileGraphs::build(
            spec,
            tile,
            lmax,
            nch,
            nch.min(super::super::graphs::Q4_QSA_CHUNKED_MAX_CHUNKS),
            !ple_layers.is_empty(),
            has_df2,
            has_mtp,
            false,
            false,
            &[],
        );
        let ple_dim = spec.qwen4.as_ref().map_or(0, |q| q.ple_embed_dim);
        let mut plan = Q4Plan::build(
            spec,
            &ple_layers,
            (!ple_layers.is_empty()).then_some((&ple_layers[..], ple_dim)),
            tile,
            [&step, &head],
            &tg,
        );
        for &k in &family.ks {
            let sg = family.graph(
                spec,
                lmax,
                &(
                    Q4StepKind::Spec {
                        widths: vec![k + 1],
                        replay: family.replay,
                    },
                    nch,
                ),
                &[],
            );
            plan.add_step_graph(&sg);
        }
        match &family.draft {
            Some(Q4LaneDraftCfg::DFlash2 { cfg, mtp_gate }) => {
                plan.add_model_graph(&dflash2::build_block0_graph(spec, cfg, lmax, &[]));
                plan.add_model_graph(&dflash2::build_ctx_graph(spec, cfg, tile, lmax, &[]));
                if *mtp_gate {
                    plan.add_model_graph(&mtp::build_q4_mtp_first_graph_with_head(
                        spec,
                        lmax,
                        nch,
                        1,
                        cfg.nvd,
                        dflash2::DV_HEAD,
                        dflash2::DV_IDS,
                        &[],
                    ));
                }
            }
            Some(Q4LaneDraftCfg::Mtp { cfg }) => {
                plan.add_model_graph(&mtp::build_q4_mtp_first_graph(
                    spec, lmax, nch, cfg.kd, cfg.nvd, &[],
                ));
            }
            None => {}
        }

        let act_specs = if n > 1 {
            let weights = |name: &str| matches!(classify(name), BufKind::Weight);
            collect_step_act_specs(
                &family,
                spec,
                lmax,
                nch,
                n,
                sampled,
                &weights,
                &[],
                &planned_bytes,
            )
            .unwrap()
        } else {
            BTreeMap::new()
        };
        let (io_layout, df_nofix_extra) = if n > 1 {
            let layout = Q4BatchedIoLayout::plan(n, sampled, family.draft.as_ref()).unwrap();
            let df_ex = if has_df2 { (n as u64 - 1) * IO_SCALAR } else { 0 };
            (Some(layout), df_ex)
        } else {
            (None, 0)
        };
        (plan, act_specs, io_layout, df_nofix_extra)
    }

    #[test]
    fn q4_lane_plan_mem_report_and_gdn_replay_savings() {
        let mut dc = drafter_cfg();
        let spec_mtp = spec_35b_mtp();
        dc.check_target(&spec_mtp).unwrap();
        dc.nvd = 98_304;
        let mcfg = mtp::Q4MtpCfg::validate(&spec_mtp, &[1, 3], 98_304).unwrap();
        let vis_json = r#"{
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "model_type": "qwen4_moe",
          "image_token_id": 248056,
          "video_token_id": 248057,
          "vision_start_token_id": 248053,
          "vision_end_token_id": 248054,
          "text_config": {
            "rope_parameters": {
              "mrope_interleaved": true, "mrope_section": [11, 11, 10],
              "partial_rotary_factor": 0.25, "rope_theta": 10000000
            }
          },
          "vision_config": {
            "deepstack_visual_indexes": [], "depth": 27, "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152, "in_channels": 3, "intermediate_size": 4304,
            "num_heads": 16, "num_position_embeddings": 2304, "out_hidden_size": 2048,
            "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2
          }
        }"#;
        let vs = VisionSpec::from_json(vis_json, None).unwrap();
        let lmax = 4 * KV_CHUNK;
        let nch = lmax / KV_CHUNK;
        let ws_bytes = planned_bytes(512 * 1024 * 1024).unwrap();

        let modes: [(&str, Option<Q4LaneDraftCfg>, Vec<u64>); 4] = [
            ("k0", None, vec![]),
            (
                "dflash2",
                Some(Q4LaneDraftCfg::DFlash2 { cfg: dc.clone(), mtp_gate: false }),
                vec![1, 3, 7],
            ),
            (
                "mtp",
                Some(Q4LaneDraftCfg::Mtp { cfg: mcfg.clone() }),
                vec![1, 3],
            ),
            (
                "dflash2+mtpgate",
                Some(Q4LaneDraftCfg::DFlash2 { cfg: dc.clone(), mtp_gate: true }),
                vec![1, 3, 7],
            ),
        ];

        for (tag, draft, ks) in &modes {
            let has_draft = draft.is_some();
            let replays: &[bool] = if has_draft { &[false, true] } else { &[false] };
            let mut prev_ckpt_b2 = None;
            let mut prev_ckpt_b4 = None;
            for &replay in replays {
                let family = test_family(false, draft.clone(), ks.clone(), replay);
                for &b in &[1usize, 2, 4] {
                    let vis = match b {
                        1 => Some(VisionTower::plan(vs.clone(), spec_mtp.hidden, 4096, 8192, &[4096]).unwrap()),
                        2 => Some(VisionTower::plan(vs.clone(), spec_mtp.hidden, 8192, 16_384, &[8192]).unwrap()),
                        _ => None,
                    };
                    let (plan, act_specs, io_layout, df_nofix_extra) =
                        plan_family_specs(&spec_mtp, lmax, nch, b, &family, true);
                    let lp_dummy = io_layout.map(|io_layout| Q4LanePlan {
                        tap_lens: Default::default(),
                        tap_names: Vec::new(),
                        n: b,
                        family: family.clone(),
                        sampled: true,
                        fresh: false,
                        act_specs: act_specs.clone(),
                        io_layout,
                        df_nofix_extra_bytes: df_nofix_extra,
                        eager: Vec::new(),
                        max_ws: ws_bytes,
                    });
                    let (vw, va) = vis.as_ref().map_or((0, 0), |v| {
                        (v.memory_plan().weights_bytes(), v.memory_plan().act_bytes())
                    });
                    let w = crate::verified::ikh_bytes_add(plan.weights_bytes().unwrap(), vw).unwrap();
                    let p_kv = plan.kv_bytes().unwrap();
                    let p_st = plan.state_bytes().unwrap();
                    let kv = (b as u64) * p_kv + df_nofix_extra;
                    let st = (b as u64) * p_st;
                    let sc = crate::verified::ikh_bytes_add(plan.scratch_bytes().unwrap(), va).unwrap();
                    let l_other = lp_dummy.as_ref().map_or(0, |lp| lp.other_bytes().unwrap());
                    let ot = l_other + ws_bytes;
                    let mut ledger = HbmLedgerGuard::new();
                    ledger.record(HbmCat::CatWeights, w);
                    ledger.record(HbmCat::CatKv, kv);
                    ledger.record(HbmCat::CatCheckpoints, st);
                    ledger.record(HbmCat::CatScratch, sc);
                    ledger.record(HbmCat::CatOther, ot);
                    let total = ledger.total_bytes();
                    let drafter_label = match draft {
                        Some(Q4LaneDraftCfg::DFlash2 { .. }) => Some("dflash2 drafter"),
                        _ => None,
                    };
                    let mtp_label = match draft {
                        Some(Q4LaneDraftCfg::Mtp { .. }) => Some("native MTP head"),
                        Some(Q4LaneDraftCfg::DFlash2 { mtp_gate: true, .. }) => {
                            Some("DFlash2 MTP gate (1-row catch-up, shares DFlash2 draft vocab)")
                        }
                        _ => None,
                    };
                    let mr = plan
                        .mem_report_with_lanes(
                            ws_bytes,
                            has_draft,
                            "Qwen4-MoE",
                            &spec_mtp,
                            lmax,
                            64,
                            drafter_label,
                            mtp_label,
                            vis.as_ref(),
                            b,
                            lp_dummy.as_ref(),
                            replay,
                        )
                        .unwrap();
                    assert!(mr.matches_plan(total), "tag={tag} B={b} replay={replay}");
                    assert!(
                        mr.unclassified().is_empty(),
                        "tag={tag} B={b} replay={replay} unclassified={:?}",
                        mr.unclassified()
                    );
                    assert_eq!(mr.totals()[1], kv, "tag={tag} B={b} replay={replay} kv");
                    assert_eq!(mr.totals()[2], st, "tag={tag} B={b} replay={replay} st");
                    if has_draft && b > 1 {
                        assert!(
                            mr.part_bytes("kv-drafter-lanes") > 0,
                            "tag={tag} B={b} replay={replay}"
                        );
                    }
                    let (p_target_kv, p_drafter_kv) = plan.kv_split_bytes().unwrap();
                    let per_lane =
                        crate::core::qwen4::lane_per_lane_bytes(p_target_kv, p_st, p_drafter_kv)
                            .unwrap();
                    assert_eq!(per_lane, p_kv + p_st);
                    let shared = w + sc + df_nofix_extra + ot;
                    assert_eq!(
                        crate::core::qwen4::lane_plan_total(b as u64, per_lane, shared),
                        Some(total)
                    );
                    let usable_32g = 32 * (1u64 << 30) - HBM_HEADROOM_BYTES;
                    if total > usable_32g {
                        assert!(!crate::core::qwen4::lane_plan_fits(b as u64, per_lane, shared, usable_32g));
                        assert_eq!(
                            crate::core::qwen4::lane_plan_shortfall(b as u64, per_lane, shared, usable_32g),
                            Some(total - usable_32g)
                        );
                    }
                    if b == 2 && !replay {
                        prev_ckpt_b2 = Some(st);
                    }
                    if b == 4 && !replay {
                        prev_ckpt_b4 = Some(st);
                    }
                    if b == 2 && replay {
                        let saved = prev_ckpt_b2.unwrap().saturating_sub(st);
                        let min_expected = if draft.as_ref().is_some_and(|d| d.block() >= 8) {
                            12u64 << 27 // >= 1.50 GiB saved on ns=8, 30-layer GDN at B=2 (1.57 GiB)
                        } else {
                            5u64 << 27 // >= 0.625 GiB saved on ns=4, 30-layer GDN at B=2 (0.67 GiB)
                        };
                        assert!(
                            saved >= min_expected,
                            "expected substantial replay HBM savings at B=2 for {tag}, got {:.2} GiB",
                            gib(saved)
                        );
                    }
                    if b == 4 && replay {
                        let saved = prev_ckpt_b4.unwrap().saturating_sub(st);
                        let min_expected = if draft.as_ref().is_some_and(|d| d.block() >= 8) {
                            24u64 << 27 // >= 3.00 GiB saved on ns=8, 30-layer GDN at B=4 (3.15 GiB)
                        } else {
                            10u64 << 27 // >= 1.25 GiB saved on ns=4, 30-layer GDN at B=4 (1.34 GiB)
                        };
                        assert!(
                            saved >= min_expected,
                            "expected substantial replay HBM savings at B=4 for {tag}, got {:.2} GiB",
                            gib(saved)
                        );
                    }
                }
            }
        }
    }

    fn assert_unique_names(gb: &crate::synapse::graph::GraphBuilder) {
        let mut seen = BTreeSet::new();
        for (name, _, _, _) in gb.all_tensor_specs() {
            assert!(
                seen.insert(name.clone()),
                "duplicate tensor name '{name}' in graph {}",
                gb.recipe_name()
            );
        }
        let mut seen_nodes = BTreeSet::new();
        for node in gb.node_io_views() {
            assert!(
                seen_nodes.insert(node.name.to_string()),
                "duplicate node name '{}' in graph {}",
                node.name,
                gb.recipe_name()
            );
        }
    }

    #[test]
    fn q4_batched_step_graphs_and_chunk_laddering() {
        let spec = spec_35b_mtp();
        spec.validate().unwrap();
        let mut dc = drafter_cfg();
        dc.check_target(&spec).unwrap();
        dc.nvd = 98_304;
        let mcfg = mtp::Q4MtpCfg::validate(&spec, &[1, 7], 98_304).unwrap();
        let lmax = 4 * KV_CHUNK;

        // K=0 greedy & sampled B=2,4 + ibcache C1 vs C2 chunk-laddering
        for &b in &[2u64, 4] {
            let g_c1 = build_q4_batched_decode_step_graph_with(&spec, lmax, 1, b, true, false, &[]);
            assert_unique_names(&g_c1);
            let g_c2 = build_q4_batched_decode_step_graph_with(&spec, lmax, 2, b, true, false, &[]);
            assert_unique_names(&g_c2);
            assert_eq!(g_c1.recipe_name(), format!("g_q4_bstep_B{b}_C1"));
            assert_eq!(g_c2.recipe_name(), format!("g_q4_bstep_B{b}_C2"));
            let g_samp = build_q4_batched_decode_step_graph_with(&spec, lmax, 1, b, true, true, &[]);
            assert_unique_names(&g_samp);
            assert_eq!(g_samp.recipe_name(), format!("g_q4_sbstep_B{b}_C1"));
            for graph in [&g_c1, &g_c2, &g_samp] {
                let logits = graph.persistent_tensor_specs().into_iter()
                    .find(|s| s.0 == "logits").expect("K=0 readout");
                assert_eq!(logits.2, [spec.vocab, b]);
                assert_eq!(logits.3, spec.vocab * b * 2);
            }
            let specs_s: BTreeSet<String> = g_samp
                .persistent_tensor_specs()
                .into_iter()
                .map(|s| s.0)
                .collect();
            assert!(specs_s.contains("ids") && specs_s.contains("tokens") && specs_s.contains("samp_rsel"));
            for j in 0..b {
                assert!(specs_s.contains(&format!("s{j}_samp_f")));
                assert!(specs_s.contains(&format!("s{j}_samp_i")));
                assert!(specs_s.contains(&format!("s{j}_cursor")));
            }
            // Verify C1 QSA blocks < C2 QSA blocks (ibcache chunk-laddering active)
            assert!(q4_active_ctx(1, lmax) < q4_active_ctx(2, lmax));
        }

        // DFlash2 + Replay (and Checkpoint) + MTP gate (uniform and mixed [8, 2] widths)
        for &replay in &[true, false] {
            for widths in [vec![8u64, 8], vec![8, 2], vec![8, 8, 2, 2]] {
                let g_df = build_q4_spec_dflash2_step_graph_slots(
                    &spec, &dc, lmax, 1, &widths, dc.block, true, replay, &[],
                );
                assert_unique_names(&g_df);
                let g_mg = build_q4_spec_dflash2_mtp_gate_step_graph_slots(
                    &spec, &dc, lmax, 1, &widths, dc.block, true, replay, &[],
                );
                assert_unique_names(&g_mg);
                let g_mtp = build_q4_spec_mtp_step_graph_slots(
                    &spec,
                    lmax,
                    1,
                    &widths,
                    mcfg.kd,
                    mcfg.ckpt_slots(),
                    mcfg.nvd,
                    true,
                    replay,
                    &[],
                );
                assert_unique_names(&g_mtp);
            }
        }
        // Replay assertions on DFlash2 / MTP-gate / MTP multi-slot graphs
        for widths in [vec![8u64, 8], vec![8, 2], vec![8, 8, 2, 2]] {
            let g_df = build_q4_spec_dflash2_step_graph_slots(
                &spec, &dc, lmax, 1, &widths, dc.block, true, true, &[],
            );
            assert_unique_names(&g_df);
            let specs_df: BTreeMap<String, Vec<u64>> = g_df
                .persistent_tensor_specs()
                .into_iter()
                .map(|(n, _, d, _)| (n, d))
                .collect();
            let ple_layers = validated_ple_layers(&spec).unwrap();
            let tot: u64 = widths.iter().sum();
            assert_eq!(
                specs_df.get(&format!("L{}_ple_emb", ple_layers[0])),
                Some(&vec![2048, tot])
            );
            for (j, &w) in widths.iter().enumerate() {
                assert_eq!(specs_df.get(&format!("s{j}_ids")), Some(&vec![w]));
                assert!(specs_df.contains_key(&format!("s{j}_rp_first")));
                assert!(specs_df.contains_key(&format!("s{j}_cursor_out")));
                assert!(specs_df.contains_key(&format!("s{j}_L0_S_base")));
                assert!(specs_df.contains_key(&format!("s{j}_L0_rpk_in")));
                assert!(specs_df.contains_key(&format!("s{j}_df_nofix")));
                assert!(!specs_df.contains_key(&format!("s{j}_L0_S_ckpt")));
            }

            let g_mg = build_q4_spec_dflash2_mtp_gate_step_graph_slots(
                &spec, &dc, lmax, 1, &widths, dc.block, true, true, &[],
            );
            assert_unique_names(&g_mg);
            let specs_mg: BTreeSet<String> = g_mg
                .persistent_tensor_specs()
                .into_iter()
                .map(|s| s.0)
                .collect();
            for j in 0..widths.len() {
                assert!(specs_mg.contains(&format!("s{j}_mtp_gate_id")));
            }

            let g_mtp = build_q4_spec_mtp_step_graph_slots(
                &spec,
                lmax,
                1,
                &widths,
                mcfg.kd,
                mcfg.ckpt_slots(),
                mcfg.nvd,
                true,
                true,
                &[],
            );
            assert_unique_names(&g_mtp);
            let specs_mtp: BTreeMap<String, Vec<u64>> = g_mtp
                .persistent_tensor_specs()
                .into_iter()
                .map(|(n, _, d, _)| (n, d))
                .collect();
            for j in 0..widths.len() {
                assert_eq!(
                    specs_mtp.get(&format!("s{j}_next_ids")),
                    Some(&vec![mcfg.kd + 1])
                );
            }
        }

        // ELFs include GDNR, SAMPLER_ELFS, DFLASH2_LANE_ELFS
        let elfs = qwen4_required_elfs_for(&spec, Some(&dc), true, true, true);
        assert!(elfs.contains(&crate::engine::qwen3::spec::replay::GDNR_ELF));
        assert!(SAMPLER_ELFS.iter().all(|e| elfs.contains(e)));
        assert!(dflash2::DFLASH2_LANE_ELFS.iter().all(|e| elfs.contains(e)));
    }

    #[test]
    fn q4_ref_twin_gdn_replay_and_batched_ple_parity() {
        let d = Dims::tiny();
        let syn = Synth::write("q4-lanes-parity", d.clone(), false);
        let tw = Qwen4RefTwin::new(&syn.spec, &syn.store, &syn.ples, RefOptions::default()).unwrap();

        let prompt0 = vec![1i32, 7, 13, 19, 23];
        let prompt1 = vec![2i32, 11, 17, 29];
        let mut st0 = tw.new_state();
        let mut st1 = tw.new_state();
        tw.forward(&mut st0, &prompt0).unwrap();
        tw.forward(&mut st1, &prompt1).unwrap();

        // Draft blocks for mixed slots [4, 2] where lane 0 accepts 3 (a=2) and lane 1 accepts 1 (a=0).
        let drafts0 = vec![5i32, 9, 15, 21];
        let drafts1 = vec![3i32, 12];
        let (a0, w0) = (2u64, 4u64);
        let (a1, w1) = (0u64, 2u64);

        // Solo sequential decode reference over accepted rows
        let mut st0_seq = st0.clone();
        let mut out0_seq = Vec::new();
        for &tok in &drafts0[..=a0 as usize] {
            out0_seq.extend(tw.forward(&mut st0_seq, &[tok]).unwrap());
        }
        let mut st1_seq = st1.clone();
        let mut out1_seq = Vec::new();
        for &tok in &drafts1[..=a1 as usize] {
            out1_seq.extend(tw.forward(&mut st1_seq, &[tok]).unwrap());
        }

        // Speculative GDN replay from saved base state on accepted prefix matches solo K=0 bit-for-bit
        let mut st0_replay = st0.clone();
        let out0_replay = tw.forward(&mut st0_replay, &drafts0[..=a0 as usize]).unwrap();
        let mut st1_replay = st1.clone();
        let out1_replay = tw.forward(&mut st1_replay, &drafts1[..=a1 as usize]).unwrap();
        assert_eq!(st0_replay, st0_seq);
        assert_eq!(st1_replay, st1_seq);
        assert_eq!(
            out0_replay.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>(),
            out0_seq.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            out1_replay.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>(),
            out1_seq.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>()
        );

        // Batched packed PLE lookup at verified offsets + `ple_advance` parity
        let ple = &syn.ples[0];
        let ple_dim = d.pe;
        let mut ctx0_batched = PleContext::new(ple.config());
        ctx0_batched.advance(&prompt0);
        let mut ctx1_batched = PleContext::new(ple.config());
        ctx1_batched.advance(&prompt1);

        let batch_bytes = crate::core::qwen4::ple_batch_bytes(w0 + w1, ple_dim).unwrap() as usize;
        let off0 = crate::core::qwen4::ple_slot_off(0, ple_dim).unwrap() as usize;
        let off1 = crate::core::qwen4::ple_slot_off(w0, ple_dim).unwrap() as usize;
        let bytes0 = crate::core::qwen4::ple_batch_bytes(w0, ple_dim).unwrap() as usize;
        let bytes1 = crate::core::qwen4::ple_batch_bytes(w1, ple_dim).unwrap() as usize;
        let mut packed = vec![0u8; batch_bytes];
        ple.lookup_bf16_bytes(&ctx0_batched, &drafts0, &mut packed[off0..off0 + bytes0]).unwrap();
        ple.lookup_bf16_bytes(&ctx1_batched, &drafts1, &mut packed[off1..off1 + bytes1]).unwrap();

        let mut solo0 = vec![0u8; bytes0];
        let mut solo1 = vec![0u8; bytes1];
        ple.lookup_bf16_bytes(&ctx0_batched, &drafts0, &mut solo0).unwrap();
        ple.lookup_bf16_bytes(&ctx1_batched, &drafts1, &mut solo1).unwrap();
        assert_eq!(&packed[off0..off0 + bytes0], &solo0[..]);
        assert_eq!(&packed[off1..off1 + bytes1], &solo1[..]);

        let adv0 = crate::core::qwen4::ple_advance(a0, w0).unwrap() as usize;
        let adv1 = crate::core::qwen4::ple_advance(a1, w1).unwrap() as usize;
        ctx0_batched.advance(&drafts0[..adv0]);
        ctx1_batched.advance(&drafts1[..adv1]);

        let mut ctx0_solo = PleContext::new(ple.config());
        ctx0_solo.advance(&prompt0);
        for &tok in &drafts0[..=a0 as usize] {
            ctx0_solo.advance(&[tok]);
        }
        let mut ctx1_solo = PleContext::new(ple.config());
        ctx1_solo.advance(&prompt1);
        for &tok in &drafts1[..=a1 as usize] {
            ctx1_solo.advance(&[tok]);
        }
        assert_eq!(ctx0_batched.tokens(), ctx0_solo.tokens());
        assert_eq!(ctx1_batched.tokens(), ctx1_solo.tokens());
        syn.cleanup();
    }

    #[test]
    fn q4_lanes_verified_policies_and_options() {
        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        cfg.lanes = 4;
        assert!(check_options(&cfg).is_ok());
        assert_eq!(served_lanes(&cfg), 4);

        cfg.spec = Some(SpecConfig {
            method: SpecMethod::DFlash2 { draft_model: "df".into() },
            draft_k: vec![1, 3, 7],
        });
        assert!(check_options(&cfg).is_ok());
        assert_eq!(served_lanes(&cfg), 4);

        cfg.step.mtp_gate = true;
        assert!(check_options(&cfg).is_ok());

        cfg.step.mtp_gate = false;
        cfg.spec = Some(SpecConfig {
            method: SpecMethod::Mtp {
                reference: Vec::new(),
                tree: None,
                draft_vocab: 0,
            },
            draft_k: vec![1, 3],
        });
        assert!(check_options(&cfg).is_ok());
        assert_eq!(served_lanes(&cfg), 4);

        // Calibration and capped MoE cache refused cleanly.
        cfg.fp8_calibrate = true;
        assert!(check_options(&cfg).is_err());
        assert_eq!(served_lanes(&cfg), 1);
        cfg.fp8_calibrate = false;
        cfg.moe_cache_mb = 256;
        assert!(check_options(&cfg).is_err());
        assert_eq!(served_lanes(&cfg), 1);
        cfg.moe_cache_mb = 0;

        // MME verify and unbatched drafters (e.g. DSpine) refused for Qwen4-MoE lanes: today only
        // no drafter and batched drafters run lanes (verified: `q4_lanes_policy_ok`).
        {
            use crate::verified::LaneDrafter as Ld;
            let pol = |d| crate::core::qwen4::lanes_policy_ok(true, false, false, d, false);
            assert!(pol(Ld::LdNone));
            assert!(pol(Ld::LdBatched));
            assert!(!pol(Ld::LdDSpine));
            assert!(!pol(Ld::LdOther));
            assert!(!crate::core::qwen4::lanes_policy_ok(true, true, false, Ld::LdNone, false));
            assert!(!crate::core::qwen4::lanes_policy_ok(true, false, false, Ld::LdBatched, true));
            assert!(!crate::core::qwen4::lanes_policy_ok(false, false, false, Ld::LdNone, false));
        }
        cfg.step.gdn_verify_asked = true;
        cfg.step.gdn_verify = GdnVerify::Mme;
        assert!(check_options(&cfg).is_err());

        // Verified helpers
        assert!(crate::core::qwen4::queue_ahead_ok(false, false));
        assert!(!crate::core::qwen4::queue_ahead_ok(true, false));
        assert!(!crate::core::qwen4::queue_ahead_ok(false, true));
        assert!(!crate::core::qwen4::queue_ahead_ok(true, true));
        let w_pair = [2, 8];
        let w_mid = [2, 4, 8];
        assert_eq!(crate::core::qwen4::gate_slot_rows(false, 1, 7, &w_pair, 8, 100, 4096), 2);
        assert_eq!(crate::core::qwen4::gate_slot_rows(true, 1, 7, &w_pair, 8, 100, 4096), 8);
        assert_eq!(crate::core::qwen4::gate_slot_rows(true, 1, 7, &w_mid, 8, 100, 4096), 8);
        assert_eq!(crate::core::qwen4::gate_slot_rows(true, 1, 3, &w_mid, 8, 100, 4096), 4);
        assert_eq!(crate::core::qwen4::gate_slot_rows(true, 1, 3, &w_pair, 8, 100, 4096), 1);
        assert_eq!(crate::core::qwen4::gate_slot_rows(true, 1, 7, &w_pair, 2, 100, 4096), 2);
        assert_eq!(crate::core::qwen4::gate_slot_rows(true, 1, 7, &w_pair, 8, 4095, 4096), 1);
        assert_eq!(crate::core::qwen4::gate_slot_rows(true, 2, 7, &w_pair, 8, 4094, 4096), 1);
        assert_eq!(crate::core::qwen4::gate_slot_rows(true, 1, 7, &w_pair, 8, 4096, 4096), 0);

        let fam_mid = test_family(
            true,
            Some(Q4LaneDraftCfg::DFlash2 {
                cfg: drafter_cfg(),
                mtp_gate: false,
            }),
            vec![1, 3, 7],
            false,
        );
        assert_eq!(fam_mid.slot_widths_for(1), vec![2, 4, 8]);
        assert_eq!(fam_mid.slot_widths_for(2), vec![2, 8]);
        let all_keys = recipe_keys(&fam_mid, 2, 4, true, true);
        let chunks = step_chunk_counts(4);
        for &c in &chunks {
            for b in 1..=2 {
                for widths in fam_mid.slot_rows(b) {
                    assert!(all_keys.contains(&(
                        Q4StepKind::Spec {
                            widths,
                            replay: fam_mid.replay,
                        },
                        c,
                    )));
                }
            }
        }
        for (draft, has_gate) in [
            (None, false),
            (
                Some(Q4LaneDraftCfg::DFlash2 {
                    cfg: drafter_cfg(),
                    mtp_gate: false,
                }),
                false,
            ),
            (
                Some(Q4LaneDraftCfg::DFlash2 {
                    cfg: drafter_cfg(),
                    mtp_gate: true,
                }),
                true,
            ),
        ] {
            for sampled in [false, true] {
                let lay = Q4BatchedIoLayout::plan(2, sampled, draft.as_ref()).unwrap();
                let mut arena = HbmArena::new(0x10_0000, lay.fixed_io_bytes + lay.spec_step_io_bytes);
                let _fixed = lay.suballoc_fixed(&mut arena).unwrap();
                for _ in 0..2 {
                    let sp = lay.suballoc_spec_lane(&mut arena).unwrap();
                    assert_eq!(sp.contains_key("sp_gate0"), has_gate);
                }
                assert_eq!(arena.used(), lay.fixed_io_bytes + lay.spec_step_io_bytes);
            }
        }
    }

    #[test]
    fn fp8_k0_lanes_bind_calibration_from_the_solo_weight_pool() {
        let mut spec = spec_35b_mtp();
        spec.fp8_weights = true;
        spec.fp8_moe_experts = true;
        let mut family = test_family(true, None, vec![], false);
        for wave in [false, true] {
            family.mme_wave = wave;
            let (plan, _, _, _) = plan_family_specs(&spec, KV_CHUNK, 1, 2, &family, true);
            for b in [1, 2] {
                for sampled in [false, true] {
                    let graph = family.graph(&spec, KV_CHUNK, &(Q4StepKind::K0 { b, sampled }, 1), &[]);
                    let bound: BTreeSet<_> = graph.persistent_tensor_specs().into_iter()
                        .map(|(name, _, _, _)| name)
                        .filter(|name| crate::engine::fp8_graph::site_of_cast_scale(name).is_some())
                        .collect();
                    assert!(bound.contains("L3_core_cs"), "B={b}, sampled={sampled}, wave={wave}");
                    for name in bound {
                        assert!(
                            plan.weights.contains_key(&name),
                            "missing shared FP8 binding {name}, B={b}, sampled={sampled}, wave={wave}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fp8_batched_steps_use_moe_hf8_calibrated_core_site_and_bf16_head_drafter() {
        let mut spec = spec_35b_mtp();
        spec.fp8_weights = true;
        let mut dc = drafter_cfg();
        dc.check_target(&spec).unwrap();
        dc.nvd = 98_304;
        let mcfg = mtp::Q4MtpCfg::validate(&spec, &[1, 3], 98_304).unwrap();
        let lmax = 4 * KV_CHUNK;
        let nch = lmax / KV_CHUNK;
        let ws_bytes = planned_bytes(512 * 1024 * 1024).unwrap();

        for sampled in [false, true] {
            let fam = test_family(true, None, vec![], false);
            let k = (Q4StepKind::K0 { b: 2, sampled }, nch);
            let g = fam.graph(&spec, lmax, &k, &[]);
            assert_eq!(g.recipe_name(), fam.name(&k));
            assert!(g.recipe_name().ends_with("_fp8"), "{}", g.recipe_name());
            assert_unique_names(&g);
            assert_eq!(
                g.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_idx_gu_fp8").count(),
                spec.n_layers as usize
            );
            assert_eq!(
                g.node_io_views().iter().filter(|n| n.guid == "moe_hf8").count(),
                0
            );
            assert_eq!(
                g.node_io_views().iter().filter(|n| n.guid == "moe_bf16").count(),
                0
            );
            let specs: BTreeMap<String, _> = g
                .persistent_tensor_specs()
                .into_iter()
                .map(|(n, dt, _, _)| (n, dt))
                .collect();
            assert_eq!(specs.get("L0_core_cs"), Some(&crate::synapse::ffi::SynDataType::Float));
            assert_eq!(specs.get("L0_W_o_eff"), Some(&crate::synapse::ffi::SynDataType::Float));
            assert!(!specs.contains_key("L0_core_sa"));
            assert!(!specs.contains_key("L0_W_o_scale"));
            assert!(!specs.contains_key("L0_core_cat_cs"));
            assert!(!specs.contains_key("L0_core_cat_sa"));
            assert_eq!(specs.get("W_lm"), Some(&crate::synapse::ffi::SynDataType::Bf16));
        }

        // Batched DFlash2 + MTP gate in FP8 with replay=true: within row cap (`t=10`), trunk uses
        // `gaudium_moe_idx_gu_fp8` + 1 BF16 MTP gate (`gaudium_moe_idx_gu`). Over the row cap (`t=40`),
        // trunk uses `moe_hf8`.
        let df_fam = test_family(
            true,
            Some(Q4LaneDraftCfg::DFlash2 {
                cfg: dc.clone(),
                mtp_gate: true,
            }),
            vec![1, 7],
            true,
        );
        let df_key = (
            Q4StepKind::Spec {
                widths: vec![8, 2],
                replay: true,
            },
            nch,
        );
        let g_df = df_fam.graph(&spec, lmax, &df_key, &[]);
        assert_eq!(g_df.recipe_name(), df_fam.name(&df_key));
        assert!(g_df.recipe_name().ends_with("_fp8"), "{}", g_df.recipe_name());
        assert_eq!(
            g_df.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_idx_gu_fp8").count(),
            spec.n_layers as usize
        );
        assert_eq!(
            g_df.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_idx_gu").count(),
            1
        );
        assert_eq!(
            g_df.node_io_views().iter().filter(|n| n.guid == "moe_hf8").count(),
            0
        );
        assert_eq!(
            g_df.node_io_views().iter().filter(|n| n.guid == "moe_bf16").count(),
            0
        );
        let over_key = (
            Q4StepKind::Spec {
                widths: vec![8, 8, 8, 8, 8],
                replay: true,
            },
            nch,
        );
        let g_df_over = df_fam.graph(&spec, lmax, &over_key, &[]);
        assert_eq!(
            g_df_over.node_io_views().iter().filter(|n| n.guid == "moe_hf8").count(),
            spec.n_layers as usize * 40usize.div_ceil(crate::engine::moe::MOE_GROUP_ROWS as usize)
        );
        assert_eq!(
            g_df_over.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_idx_gu").count(),
            1
        );
        let df_nogate_fam = test_family(
            true,
            Some(Q4LaneDraftCfg::DFlash2 {
                cfg: dc.clone(),
                mtp_gate: false,
            }),
            vec![1, 7],
            true,
        );
        let g_df_nogate = df_nogate_fam.graph(&spec, lmax, &df_key, &[]);
        assert_eq!(
            g_df_nogate.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_idx_gu").count(),
            0
        );
        assert_eq!(
            g_df_nogate.node_io_views().iter().filter(|n| n.guid == "moe_bf16").count(),
            0
        );
        let df_specs: BTreeMap<String, _> = g_df
            .persistent_tensor_specs()
            .into_iter()
            .map(|(n, dt, _, _)| (n, dt))
            .collect();
        assert!(df_specs.contains_key("L3_core_cs"));
        assert!(!df_specs.contains_key("L3_core_cat_cs"));
        assert_eq!(df_specs.get("W_lm"), Some(&crate::synapse::ffi::SynDataType::Bf16));

        // Batched native MTP in FP8: trunk gaudium_moe_idx_gu_fp8 + BF16 MTP M_EW12 (gaudium_moe_idx_gu)
        let mtp_fam = test_family(
            true,
            Some(Q4LaneDraftCfg::Mtp { cfg: mcfg.clone() }),
            vec![1, 3],
            true,
        );
        let mtp_key = (
            Q4StepKind::Spec {
                widths: vec![4, 2],
                replay: true,
            },
            nch,
        );
        let g_mtp = mtp_fam.graph(&spec, lmax, &mtp_key, &[]);
        assert_eq!(g_mtp.recipe_name(), mtp_fam.name(&mtp_key));
        assert!(g_mtp.recipe_name().ends_with("_fp8"), "{}", g_mtp.recipe_name());
        assert_eq!(
            g_mtp.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_idx_gu_fp8").count(),
            spec.n_layers as usize
        );
        assert_eq!(
            g_mtp.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_idx_gu").count(),
            mcfg.kd as usize
        );
        assert_eq!(
            g_mtp.node_io_views().iter().filter(|n| n.guid == "moe_hf8").count(),
            0
        );
        assert_eq!(
            g_mtp.node_io_views().iter().filter(|n| n.guid == "moe_bf16").count(),
            0
        );
        let mtp_specs: BTreeMap<String, _> = g_mtp
            .persistent_tensor_specs()
            .into_iter()
            .map(|(n, dt, _, _)| (n, dt))
            .collect();
        assert_eq!(mtp_specs.get("M_EW12"), Some(&crate::synapse::ffi::SynDataType::Bf16));

        // FP8 Q4Plan validation + MemReport reconciliation at B=2
        let (plan, act_specs, io_layout, df_nofix_extra) =
            plan_family_specs(&spec, lmax, nch, 2, &df_fam, true);
        plan.validate_fp8_experts(&spec, false).unwrap();
        let lp_dummy = Q4LanePlan {
            tap_lens: Default::default(),
            tap_names: Vec::new(),
            n: 2,
            family: df_fam,
            sampled: true,
            fresh: false,
            act_specs,
            io_layout: io_layout.expect("n=2 layout"),
            df_nofix_extra_bytes: df_nofix_extra,
            eager: Vec::new(),
            max_ws: ws_bytes,
        };
        let w = plan.weights_bytes().unwrap();
        let (p_t_kv, p_d_kv) = plan.kv_split_bytes().unwrap();
        let p_st = plan.state_bytes().unwrap();
        let kv = 2 * (p_t_kv + p_d_kv) + df_nofix_extra;
        let st = 2 * p_st;
        let sc = plan.scratch_bytes().unwrap();
        let ot = lp_dummy.other_bytes().unwrap() + ws_bytes;
        let mut ledger = HbmLedgerGuard::new();
        ledger.record(HbmCat::CatWeights, w);
        ledger.record(HbmCat::CatKv, kv);
        ledger.record(HbmCat::CatCheckpoints, st);
        ledger.record(HbmCat::CatScratch, sc);
        ledger.record(HbmCat::CatOther, ot);
        let total = ledger.total_bytes();
        let per_lane = crate::core::qwen4::lane_per_lane_bytes(p_t_kv, p_st, p_d_kv).unwrap();
        let shared = crate::core::qwen4::lane_shared_bytes(w, sc, df_nofix_extra, ot).unwrap();
        assert_eq!(crate::core::qwen4::lane_plan_total(2, per_lane, shared), Some(total));
        let mr = plan
            .mem_report_with_lanes(
                ws_bytes,
                true,
                "Qwen4-MoE-FP8",
                &spec,
                lmax,
                64,
                Some("dflash2 drafter"),
                Some("DFlash2 MTP gate (1-row catch-up, shares DFlash2 draft vocab)"),
                None,
                2,
                Some(&lp_dummy),
                true,
            )
            .unwrap();
        assert!(mr.matches_plan(total));
        assert!(mr.unclassified().is_empty(), "{:?}", mr.unclassified());
        assert!(mr.part_bytes("target-scales") > 0);
    }

    #[test]
    fn dflash2_switch_lane_preserves_lane0_and_restore_to_lane0() {
        let make_pool = |base: u64| -> BTreeMap<String, u64> {
            BTreeMap::from([
                ("D0_kcache".to_string(), base + 0x10),
                ("D0_vcache".to_string(), base + 0x20),
                ("df_nofix".to_string(), base + 0x30),
            ])
        };
        let cfg = drafter_cfg();
        let mut df = dflash2::DFlash2::for_test_pool(cfg, make_pool(0x1000), 17);
        let mut bufs = vec![
            crate::engine::qwen3::spec::dspine::DSpineLane {
                pool: BTreeMap::new(),
                ctx_floor: -1,
            },
            crate::engine::qwen3::spec::dspine::DSpineLane {
                pool: make_pool(0x2000),
                ctx_floor: -1,
            },
            crate::engine::qwen3::spec::dspine::DSpineLane {
                pool: make_pool(0x3000),
                ctx_floor: -1,
            },
        ];
        let mut active_idx = 0usize;
        let expected_nofix = [0x1030u64, 0x2030, 0x3030];
        let expected_kv = [0x1010u64, 0x2010, 0x3010];
        let lookup = |df: &dflash2::DFlash2,
                      bufs: &[crate::engine::qwen3::spec::dspine::DSpineLane],
                      active: usize,
                      slot: usize,
                      key: &str| {
            if slot == active {
                df.pool_addr(key)
            } else {
                bufs[slot].pool.get(key).copied()
            }
        };

        for next in [1usize, 2, 0, 1] {
            if active_idx != next {
                let (cur_ref, next_ref) = if active_idx < next {
                    let (l, r) = bufs.split_at_mut(next);
                    (&mut l[active_idx], &mut r[0])
                } else {
                    let (l, r) = bufs.split_at_mut(active_idx);
                    (&mut r[0], &mut l[next])
                };
                df.switch_lane(cur_ref, next_ref);
                active_idx = next;
            }
            assert!(bufs[active_idx].pool.is_empty());
            assert_eq!(df.pool_addr("df_nofix"), Some(expected_nofix[active_idx]));
            for slot in [0usize, 1, 2] {
                assert_eq!(
                    lookup(&df, &bufs, active_idx, slot, "df_nofix"),
                    Some(expected_nofix[slot]),
                    "active={active_idx} slot={slot}"
                );
                assert_eq!(
                    lookup(&df, &bufs, active_idx, slot, "D0_kcache"),
                    Some(expected_kv[slot]),
                    "active={active_idx} slot={slot}"
                );
            }
        }
        // Batch lookup of [0, 1] while lane 1 is active finds both distinct df_nofix addrs.
        assert_eq!(active_idx, 1);
        assert_eq!(lookup(&df, &bufs, active_idx, 0, "df_nofix"), Some(expected_nofix[0]));
        assert_eq!(lookup(&df, &bufs, active_idx, 1, "df_nofix"), Some(expected_nofix[1]));

        // Restoring lane 0 recovers lane 0's pool + ctx_floor (for serial generation).
        let (l, r) = bufs.split_at_mut(active_idx);
        df.switch_lane(&mut r[0], &mut l[0]);
        assert_eq!(df.pool_addr("df_nofix"), Some(expected_nofix[0]));
        assert!(!crate::core::qwen4::lanes_policy_ok(
            true,
            false,
            false,
            crate::verified::LaneDrafter::LdDSpine,
            false
        ));
        assert!(validate_pinned_k(&[2, 8], 1).is_ok());
        assert!(validate_pinned_k(&[2, 8], 7).is_ok());
        assert!(validate_pinned_k(&[2, 8], 4).is_err());
    }

    #[test]
    fn readout_only_admits_a_complete_staged_column() {
        assert_eq!(logits_read(1024, 2, 3, 8, 16).unwrap(), (1056, 16));
        assert!(logits_read(1024, 3, 3, 8, 16).is_err());
        assert!(logits_read(1024, 2, 3, 8, 15).is_err());
        assert!(logits_read(1024, 0, 3, 0, 16).is_err());
        assert!(logits_read(u64::MAX - 31, 2, 3, 8, 16).is_err());
        assert!(logits_read(u64::MAX - 47, 2, 3, 8, 16).is_err());
    }

    #[test]
    fn readout_errors_and_logprob_taps_are_request_local() {
        use crate::sampler_penalty::{Bias, Penalties, TokenMask};

        let mut masked = dummy_run(0);
        let mut plain = dummy_run(1);
        let first = crate::logprobs::LogprobTap::new(2);
        let second = crate::logprobs::LogprobTap::new(2);
        masked.params.logprobs = Some(first.clone());
        plain.params.logprobs = Some(second.clone());
        masked.params.penalties = Penalties {
            bias: TokenMask::new(vec![(0, Bias::Ban)]),
            ..Penalties::for_vocab(2)
        };
        masked.cursor = masked.prompt_len - 1;
        let row = [0x4000, 0x3f80];
        assert_eq!(masked.pick_row(&mut row.clone(), 0).unwrap(), 1);
        assert_eq!(first.pop().unwrap().token, 1);
        assert!(second.pop().is_none());
        masked.cursor += 1;
        masked.params.penalties.bias = TokenMask::new(vec![(0, Bias::Ban), (1, Bias::Ban)]);
        masked.pick_error = masked.pick_row(&mut row.clone(), 0).err();
        assert!(masked.done());
        assert!(first.pop().is_none());
        assert_eq!(plain.pick_row(&mut row.clone(), 1).unwrap(), 1);
        assert_eq!(second.pop().unwrap().token, 1);
        assert!(!plain.done());
    }

    fn dummy_run(parity: usize) -> Run {
        Run {
            id: 0,
            picker: crate::engine::qwen4::pick::Picker::begin(&GenParams::default(), 4),
            pick_error: None,
            params: GenParams::default(),
            cancel: Arc::new(AtomicBool::new(false)),
            out: Box::new(|_| {}),
            exclusive: false,
            prompt_len: 4,
            budget: SequenceBudget::admit(4, Some(8), 4096).unwrap(),
            eos: vec![],
            cursor: 4,
            cur_tok: 1,
            parity,
            sampled: false,
            use_spec: false,
            ple_ctx: None,
            spec_ids: Vec::new(),
            agree: false,
            generated: Vec::new(),
            stopped_by_eos: false,
            stopped_by_cancel: false,
            ttft_ms: 0.0,
            prefill_tok_s: 0.0,
            ttft_recipe_ms: 0.0,
            t_decode: None,
            steps: 0,
            drafted: 0,
            accepted: 0,
            policy: None,
            policy_wide: None,
            lane_steps: crate::engine::LaneSteps::default(),
            breaker: None,
        }
    }

    // the taps' report of a speculative slot is the tokens the lane handed over: inputs from the
    // run's token and the emitted ones, never from a drafted block that was not read back (a
    // model without PLE layers or the MTP gate keeps its first block in `spec_ids`)
    #[test]
    fn a_lane_reports_the_tokens_it_handed_over() {
        let mut r = dummy_run(0);
        r.cursor = 40;
        r.cur_tok = 5;
        r.spec_ids = vec![1, 2, 3, 4];
        let before = handing(&r);
        let em = [6, 7, 8, -1];
        // the lane took all three tokens
        r.generated.extend_from_slice(&em[..3]);
        let runs = vec![Some(r)];
        let out = tap_after(&runs, 0, before, &em).expect("a running lane reports");
        assert_eq!(out.rows, vec![0, 1, 2]);
        assert_eq!(out.cursor, 40);
        assert_eq!(out.valid, 43);
        assert_eq!(out.toks_in, vec![5, 6, 7]);
        assert_eq!(out.toks_out, vec![6, 7, 8]);
        // its request ended after two of them (an end-of-text token, its budget): two readouts
        let mut runs = runs;
        runs[0].as_mut().unwrap().generated.truncate(2);
        let out = tap_after(&runs, 0, before, &em).unwrap();
        assert_eq!((out.toks_in, out.toks_out), (vec![5, 6], vec![6, 7]));
        // a lane that handed nothing over, or whose request had ended, gives none
        runs[0].as_mut().unwrap().generated.clear();
        assert!(tap_after(&runs, 0, before, &em).is_none());
        let r = runs[0].as_mut().unwrap();
        r.stopped_by_eos = true;
        assert!(handing(r).is_none());
    }

    #[test]
    fn step_parities_flips_active_and_keeps_idle() {
        let make_dummy = dummy_run;
        let mut runs = vec![Some(make_dummy(0)), Some(make_dummy(1)), Some(make_dummy(1))];
        step_parities(&mut runs, &[0, 2]);
        assert_eq!(runs[0].as_ref().unwrap().parity, 1);
        assert_eq!(runs[1].as_ref().unwrap().parity, 1);
        assert_eq!(runs[2].as_ref().unwrap().parity, 0);
        // Immediate-collect speculative path flips each lane once in apply_spec (never double-flipped),
        // while idle lane 1 remains unchanged across immediate collection, queue-ahead collect, and K=0 tail.
        let mut imm = vec![Some(make_dummy(0)), Some(make_dummy(1)), Some(make_dummy(0))];
        step_parities(&mut imm, &[0]); // apply_spec immediate collect of PLE / non-queued lane 0
        assert_eq!(imm[0].as_ref().unwrap().parity, 1);
        assert_eq!(imm[1].as_ref().unwrap().parity, 1);
        assert_eq!(imm[2].as_ref().unwrap().parity, 0);
        // Queue-ahead: launch reads parity p and next launch reads step(p); collecting once flips to step(p).
        let launched_p = imm[0].as_ref().unwrap().parity as u64;
        let next_p = crate::core::qwen4::lane_parity_step(true, launched_p) as usize;
        assert_eq!(next_p, 0);
        step_parities(&mut imm, &[0]); // apply_spec on collected launch
        assert_eq!(imm[0].as_ref().unwrap().parity, next_p);
        assert_eq!(imm[1].as_ref().unwrap().parity, 1);
        assert_eq!(
            crate::core::qwen4::df_nofix_extra_bytes(false, 4, super::IO_SCALAR as u64),
            Some(0)
        );
        assert_eq!(
            crate::core::qwen4::df_nofix_extra_bytes(true, 4, super::IO_SCALAR as u64),
            Some(3 * super::IO_SCALAR as u64)
        );
        assert_eq!(
            crate::core::qwen4::ple_stage_next_off(0, 256, super::super::IO_ALIGN as u64),
            Some(256)
        );
        assert_eq!(
            crate::core::qwen4::ple_stage_next_off(0, 260, super::super::IO_ALIGN as u64),
            Some(512)
        );
        let spec = spec_35b_mtp();
        let floor = super::super::STAGE_IO_FLOOR_BYTES;
        let no_ple = min_stage_io_bytes(&spec, 0, 8, floor).unwrap();
        assert_eq!(no_ple, floor as usize);
        let mut ple_spec = spec_35b_mtp();
        if let Some(q) = ple_spec.qwen4.as_mut() {
            q.ple_embed_dim = 2048;
        }
        let ok_ple = min_stage_io_bytes(&ple_spec, 40, 16, floor).unwrap();
        assert!(ok_ple >= floor as usize);
        let mut large_ple = ple_spec.clone();
        if let Some(q) = large_ple.qwen4.as_mut() {
            q.ple_embed_dim = 65_536;
        }
        assert!(min_stage_io_bytes(&large_ple, 32, 32, floor).unwrap() > floor as usize);
        let prefill_floor = crate::verified::q4_stage_io_bytes(
            super::super::Q4_LADDER_MAX,
            1,
            2048 * 2,
            4,
            super::super::IO_ALIGN as u64,
            floor,
        );
        let combined = min_stage_io_bytes(&ple_spec, 1, 32, prefill_floor).unwrap();
        assert!(combined as u64 >= prefill_floor);
        assert!(min_stage_io_bytes(&ple_spec, 1, u64::MAX, floor).is_err());
    }

    #[test]
    fn q4_owner_2x253952_fp8_dflash2_gate_host_vision_fits_hbm() {
        let mut spec = spec_35b_mtp();
        spec.fp8_weights = true;
        let mut dc = drafter_cfg();
        dc.check_target(&spec).unwrap();
        let lmax = crate::verified::align_up(
            crate::verified::q4_spec_rows(253_952, dc.block),
            KV_CHUNK,
        );
        dc.plan_context(lmax, 64, true);
        let nch = lmax / KV_CHUNK;
        let vis_json = r#"{
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "model_type": "qwen4_moe",
          "image_token_id": 248056,
          "video_token_id": 248057,
          "vision_start_token_id": 248053,
          "vision_end_token_id": 248054,
          "text_config": {
            "rope_parameters": {
              "mrope_interleaved": true, "mrope_section": [11, 11, 10],
              "partial_rotary_factor": 0.25, "rope_theta": 10000000
            }
          },
          "vision_config": {
            "deepstack_visual_indexes": [], "depth": 27, "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152, "in_channels": 3, "intermediate_size": 4304,
            "num_heads": 16, "num_position_embeddings": 2304, "out_hidden_size": 2048,
            "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2
          }
        }"#;
        let vs = VisionSpec::from_json(vis_json, None).unwrap();
        let host_vision = VisionTower::plan_with_device(
            vs,
            spec.hidden,
            4096,
            8192,
            &[4096],
            crate::verified::VisDevice::VisHost,
            0,
        )
        .unwrap();
        assert!(host_vision.is_host());
        assert_eq!(host_vision.hbm_weights_bytes(), 0);
        assert_eq!(host_vision.hbm_act_bytes(), 0);

        let family = test_family(
            true,
            Some(Q4LaneDraftCfg::DFlash2 {
                cfg: dc,
                mtp_gate: true,
            }),
            vec![1, 3, 7],
            true,
        );
        let ws_bytes = planned_bytes(512 * 1024 * 1024).unwrap();
        let (plan, act_specs, io_layout, df_nofix_extra) =
            plan_family_specs(&spec, lmax, nch, 2, &family, true);
        plan.validate_fp8_experts(&spec, false).unwrap();
        let lp = Q4LanePlan {
            tap_lens: Default::default(),
            tap_names: Vec::new(),
            n: 2,
            family,
            sampled: true,
            fresh: false,
            act_specs,
            io_layout: io_layout.expect("n=2 layout"),
            df_nofix_extra_bytes: df_nofix_extra,
            eager: Vec::new(),
            max_ws: ws_bytes,
        };
        let ll = plan.load_ledger(ws_bytes, Some(&host_vision)).unwrap();
        let w = plan.weights_bytes().unwrap() + host_vision.hbm_weights_bytes();
        let (p_t_kv, p_d_kv) = plan.kv_split_bytes().unwrap();
        let p_st = plan.state_bytes().unwrap();
        let sc = plan.scratch_bytes().unwrap() + host_vision.hbm_act_bytes();
        let ot = lp.other_bytes().unwrap() + ws_bytes;
        let per_lane = crate::core::qwen4::lane_per_lane_bytes(p_t_kv, p_st, p_d_kv).unwrap();
        let shared = crate::core::qwen4::lane_shared_bytes(w, sc, df_nofix_extra, ot).unwrap();
        let total = crate::core::qwen4::lane_plan_total(2, per_lane, shared).unwrap();
        // 1-lane load_ledger vs 2-lane total: check full 2-lane breakdown + MemReport match
        assert!(ll.ledger.total_bytes() < total);
        let mr = plan
            .mem_report_with_lanes(
                ws_bytes,
                true,
                "Qwen4-35B-A3B",
                &spec,
                lmax,
                64,
                Some("dflash2 drafter"),
                Some("DFlash2 MTP gate (1-row catch-up, shares DFlash2 draft vocab)"),
                Some(&host_vision),
                2,
                Some(&lp),
                true,
            )
            .unwrap();
        assert!(mr.matches_plan(total));
        assert_eq!(mr.part_bytes("vision"), 0);
        // Usable Gaudi 2 HBM (~94.5 GiB) cleanly fits 2 x 253,952 + DFlash2 + gate + host vision.
        let usable_g2 = (94u64 << 30) + (512 << 20);
        assert!(
            crate::core::qwen4::lane_plan_fits(2, per_lane, shared, usable_g2),
            "2x253952 owner config total={} > usable={usable_g2}",
            total
        );
    }

    #[test]
    fn live_mtp_gate_blocks_queue_ahead_and_other_bytes_catches_overflow() {
        let make_run = |spec_k: Option<u64>| Run {
            id: 0,
            picker: crate::engine::qwen4::pick::Picker::begin(&GenParams::default(), 4),
            pick_error: None,
            params: GenParams {
                spec_k,
                ..GenParams::default()
            },
            cancel: Arc::new(AtomicBool::new(false)),
            out: Box::new(|_| {}),
            exclusive: false,
            prompt_len: 4,
            budget: SequenceBudget::admit(4, Some(8), 4096).unwrap(),
            eos: vec![],
            cursor: 4,
            cur_tok: 1,
            sampled: false,
            use_spec: true,
            ple_ctx: None,
            spec_ids: vec![],
            agree: false,
            generated: vec![],
            stopped_by_eos: false,
            stopped_by_cancel: false,
            ttft_ms: 0.0,
            prefill_tok_s: 0.0,
            ttft_recipe_ms: 0.0,
            t_decode: None,
            steps: 0,
            drafted: 0,
            accepted: 0,
            policy: None,
            policy_wide: None,
            lane_steps: crate::engine::LaneSteps::default(),
            breaker: None,
            parity: 0,
        };

        let runs = vec![Some(make_run(None)), Some(make_run(Some(7)))];
        assert!(group_has_live_gate(true, &[0], &runs));
        assert!(group_has_live_gate(true, &[0, 1], &runs));
        assert!(!group_has_live_gate(true, &[1], &runs));
        assert!(!group_has_live_gate(false, &[0, 1], &runs));

        assert!(!crate::core::qwen4::queue_ahead_ok(
            false,
            group_has_live_gate(true, &[0], &runs)
        ));
        assert!(crate::core::qwen4::queue_ahead_ok(
            false,
            group_has_live_gate(true, &[1], &runs)
        ));
        assert!(crate::core::qwen4::queue_ahead_ok(
            false,
            group_has_live_gate(false, &[0, 1], &runs)
        ));

        let mut acts_overflow = BTreeMap::new();
        acts_overflow.insert("a".into(), u64::MAX - 10);
        acts_overflow.insert("b".into(), 20);
        assert!(checked_lane_other_bytes(&acts_overflow, 0, 0).is_err());

        let acts_small = BTreeMap::from([("a".into(), 16u64)]);
        assert!(checked_lane_other_bytes(&acts_small, u64::MAX, 1).is_err());
        assert_eq!(checked_lane_other_bytes(&acts_small, 32, 64).unwrap(), 112);
    }

    #[test]
    fn drain_poison_residency_and_io_layout_pin_contracts() {
        // P1: sticky stream-drain poison refuses subsequent starts and lane admission.
        let mut drain_failed = false;
        assert!(check_unpoisoned(drain_failed).is_ok());
        assert!(fail_start_with_drain::<Run>(&mut drain_failed, "prefill error", Ok(()))
            .unwrap()
            .is_none());
        assert!(!drain_failed);
        let Err(err) = fail_start_with_drain::<Run>(
            &mut drain_failed,
            "sampler H2D error",
            Err("synStreamSynchronize failed".into()),
        ) else {
            panic!("expected stream drain failure error");
        };
        assert!(err.contains("stream drain failed after error (sampler H2D error)"), "{err}");
        assert!(drain_failed);
        assert!(check_unpoisoned(drain_failed).is_err());
        // Sticky: even if a retry drain succeeds later, fail_start_with_drain keeps poison set
        // AND surfaces an error rather than returning Ok(None) into serve_loop.
        assert!(fail_start_with_drain::<Run>(&mut drain_failed, "another error", Ok(())).is_err());
        assert!(drain_failed);

        // Sticky `dev.is_undrained()` (e.g. a failed sampler H2D sync on `stage_io`) also forces
        // poison even when a retry `sync_all()` later returns `Ok(())`.
        let mut dev_carried = crate::core::qwen4::drain_poison_next(false, !true);
        assert!(dev_carried);
        assert!(fail_start_with_drain::<Run>(&mut dev_carried, "sampler H2D sync failed", Ok(())).is_err());
        assert!(dev_carried);

        // P2: `--no-cache` or unverified cache entry retains nonresident recipe in `eager`,
        // whereas verified cached entries and `--build-cache` scans defer nonresident buckets.
        assert!(should_keep_recipe_resident(false, false, false));
        assert!(should_keep_recipe_resident(false, false, true));
        assert!(should_keep_recipe_resident(false, true, true));
        assert!(!should_keep_recipe_resident(false, true, false));
        assert!(!should_keep_recipe_resident(true, false, false));
        assert!(should_keep_recipe_resident(true, false, true));

        // P2: `validate_pinned_k` delegates directly to `pin_k_admitted` over `slot_widths_for`.
        let fam_mid = Q4LaneFamily {
            fp8: false,
            fp8_moe: false,
            lm_head: crate::engine::lm_head::LmHeadPrecision::Bf16,
            gdn_fast: true,
            replay: false,
            mme_wave: false,
            ks: vec![1, 3, 7],
            draft: None,
            tapped: Vec::new(),
        };
        let b1_widths = fam_mid.slot_widths_for(1);
        let b2_widths = fam_mid.slot_widths_for(2);
        assert!(validate_pinned_k(&b1_widths, 1).is_ok());
        assert!(validate_pinned_k(&b1_widths, 3).is_ok());
        assert!(validate_pinned_k(&b1_widths, 7).is_ok());
        assert!(validate_pinned_k(&b1_widths, 5).is_err());
        assert!(validate_pinned_k(&b2_widths, 1).is_ok());
        assert!(validate_pinned_k(&b2_widths, 3).is_err());
        assert!(validate_pinned_k(&b2_widths, 7).is_ok());

        // Single-width singleton plan admits narrow/wide equality via `q4_gate_slot_rows`.
        assert_eq!(crate::core::qwen4::gate_slot_rows(false, 1, 1, &[2], 8, 10, 64), 2);
        assert_eq!(crate::core::qwen4::gate_slot_rows(true, 1, 1, &[2], 8, 10, 64), 2);
        assert_eq!(crate::core::qwen4::gate_slot_rows(false, 1, 3, &[4], 8, 10, 64), 1);

        // Pin current Q4BatchedIoLayout concrete buffer counts alongside layout-agnostic laws.
        let unsamp = Q4BatchedIoLayout::plan(4, false, None).unwrap();
        assert_eq!(unsamp.fixed_shared_specs.len(), 3);
        assert_eq!(unsamp.fixed_lane_specs.len(), 1);
        assert_eq!(unsamp.spec_step_io_bytes, 0);

        let samp = Q4BatchedIoLayout::plan(4, true, None).unwrap();
        assert_eq!(samp.fixed_shared_specs.len(), 3);
        assert_eq!(samp.fixed_lane_specs.len(), 3);

        let ungated = Q4BatchedIoLayout::plan(
            4,
            false,
            Some(&Q4LaneDraftCfg::DFlash2 {
                cfg: drafter_cfg(),
                mtp_gate: false,
            }),
        )
        .unwrap();
        assert_eq!(ungated.spec_step_io_specs.len(), 8);

        let gated = Q4BatchedIoLayout::plan(
            4,
            true,
            Some(&Q4LaneDraftCfg::DFlash2 {
                cfg: drafter_cfg(),
                mtp_gate: true,
            }),
        )
        .unwrap();
        assert_eq!(gated.spec_step_io_specs.len(), 10);

        // `validate_pinned_k` must refuse `u64::MAX` cleanly without overflow in `q4_pin_k_admitted`.
        assert!(validate_pinned_k(&[2, 8], u64::MAX).is_err());
    }

    #[test]
    fn q4_spec_b1_and_b2_act_specs_and_bindings_cover_unprefixed_drafter_scratch() {
        let dc = drafter_cfg();
        let spec = spec_35b_mtp();
        dc.check_target(&spec).unwrap();
        let draft = Q4LaneDraftCfg::DFlash2 {
            cfg: dc.clone(),
            mtp_gate: true,
        };
        let n = 2usize;
        let lmax = 4096u64;
        let nch = 1u64;
        for replay in [true, false] {
            let family = Q4LaneFamily {
                fp8: true,
                fp8_moe: true,
                lm_head: crate::engine::lm_head::LmHeadPrecision::Bf16,
                gdn_fast: true,
                replay,
                mme_wave: false,
                ks: vec![7],
                draft: Some(draft.clone()),
                tapped: Vec::new(),
            };
            let weights = |name: &str| matches!(classify(name), BufKind::Weight);
            let act_specs = collect_step_act_specs(
                &family,
                &spec,
                lmax,
                nch,
                n,
                false,
                &weights,
                &[],
                &planned_bytes,
            )
            .unwrap();
            assert!(act_specs.contains_key("D0_kblk"));
            assert!(act_specs.contains_key("D0_vblk"));
            assert!(act_specs.contains_key("blk_drafts"));
            assert!(act_specs.contains_key("s0_D0_kblk"));
            assert!(act_specs.contains_key("s1_D0_kblk"));
            assert!(act_specs.contains_key("s0_blk_drafts"));
            assert!(act_specs.contains_key("s1_blk_drafts"));
            for name in act_specs.keys() {
                assert!(
                    !is_q4_slot_bound(name) && !is_batched_io_global(name),
                    "slot-bound or batched-IO tensor {name} leaked into act_specs"
                );
            }

            let io_layout = Q4BatchedIoLayout::plan(n, false, Some(&draft)).unwrap();
            let mut next_addr = 0x10_0000u64;
            let mut alloc = |bytes: u64| {
                let a = next_addr;
                next_addr += bytes.max(crate::engine::qwen4::IO_ALIGN as u64);
                a
            };

            let mut pool: BTreeMap<String, u64> = BTreeMap::new();
            for name in act_specs.keys() {
                pool.insert(name.clone(), alloc(4096));
            }
            for &g in &["ids", "tokens", crate::engine::sampler::SAMP_RSEL] {
                pool.insert(g.to_string(), alloc(64));
            }
            let wide = family.rows().1;
            for widths in [vec![wide], vec![wide; n]] {
                let key = (
                    Q4StepKind::Spec {
                        widths: widths.clone(),
                        replay,
                    },
                    nch,
                );
                let gb = family.graph(&spec, lmax, &key, &[]);
                let multi = widths.len() > 1;
                let mut call_pool = pool.clone();
                // Global weights (`embed_table`, `rope_c`, `rope128_c`, etc., excluding `df_nofix`)
                // and sampler params live unprefixed in `rt.base`.
                for (name, _, _, _) in gb.persistent_tensor_specs() {
                    if (weights(&name) && name != "df_nofix")
                        || crate::engine::sampler::is_sampler_param(&name)
                    {
                        call_pool.entry(name).or_insert_with(|| alloc(4096));
                    }
                }
                // Per-slot KV/pairs/ckpts/df_nofix/spec-step-IO buffers inserted in `bind_lane`.
                for j in 0..widths.len() {
                    for (name, _, _, _) in gb.persistent_tensor_specs() {
                        let rest = if multi {
                            let Some((slot, r)) = slot_bound(&name) else {
                                continue;
                            };
                            if slot != j {
                                continue;
                            }
                            r
                        } else {
                            if slot_bound(&name).is_some() {
                                continue;
                            }
                            name.as_str()
                        };
                        if is_q4_slot_bound_rest(rest) {
                            call_pool.entry(name.clone()).or_insert_with(|| alloc(64));
                        }
                    }
                }
                let _ = &io_layout;
                for (name, _, _, _) in gb.persistent_tensor_specs() {
                    assert!(
                        call_pool.contains_key(&name),
                        "widths={widths:?} replay={replay}: missing pool entry for {name}"
                    );
                }
            }
        }
    }

    #[test]
    fn fail_device_start_records_poison_before_invoking_callback() {
        let mut drain_failed = false;
        let seen_poison = std::cell::Cell::new(false);
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let drain_res = fail_start_with_drain::<Run>(&mut drain_failed, "prefill error", Err("sync fail".into()));
            seen_poison.set(drain_failed);
            assert!(drain_res.is_err());
            panic!("caller callback unwind");
        }));
        assert!(unwind.is_err());
        assert!(seen_poison.get());
        assert!(drain_failed);
    }

    #[test]
    fn batched_lanes_use_tpc_indexed_moe_within_row_cap() {
        let mut spec_bf16 = spec_35b_mtp();
        spec_bf16.fp8_weights = false;
        let mut spec_fp8 = spec_35b_mtp();
        spec_fp8.fp8_weights = true;
        let mut dc = drafter_cfg();
        dc.check_target(&spec_bf16).unwrap();
        dc.nvd = 98_304;
        let lmax = 4 * KV_CHUNK;
        let nch = 4;

        for (spec, idx_gu, vendor, gate_extra) in [
            (&spec_bf16, "gaudium_moe_idx_gu", "moe_bf16", 1usize),
            (&spec_fp8, "gaudium_moe_idx_gu_fp8", "moe_hf8", 0usize),
        ] {
            for b in [1u64, 4] {
                let g = build_q4_batched_decode_step_graph_with(spec, lmax, nch, b, true, false, &[]);
                assert_eq!(
                    g.node_io_views().iter().filter(|n| n.guid == idx_gu).count(),
                    spec.n_layers as usize
                );
                assert_eq!(g.node_io_views().iter().filter(|n| n.guid == vendor).count(), 0);
            }
            for widths in [vec![8u64, 8], vec![8, 8, 8, 8]] {
                let g = build_q4_spec_dflash2_mtp_gate_step_graph_slots(
                    spec, &dc, lmax, nch, &widths, dc.block, true, true, &[],
                );
                // Trunk (`t <= 32`) + BF16 MTP gate (`b <= 32`) both use TPC indexed MoE; when
                // trunk is FP8 (`idx_gu = gaudium_moe_idx_gu_fp8`), the BF16 MTP gate emits one
                // `gaudium_moe_idx_gu` separately.
                assert_eq!(
                    g.node_io_views().iter().filter(|n| n.guid == idx_gu).count(),
                    spec.n_layers as usize + gate_extra,
                    "widths={widths:?}"
                );
                assert_eq!(
                    g.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_idx_gu").count(),
                    if spec.fp8_weights { 1 } else { spec.n_layers as usize + 1 },
                    "widths={widths:?}"
                );
                assert_eq!(
                    g.node_io_views().iter().filter(|n| n.guid == vendor).count(),
                    0,
                    "widths={widths:?}"
                );
            }
            let over = build_q4_spec_dflash2_mtp_gate_step_graph_slots(
                spec,
                &dc,
                lmax,
                nch,
                &[8, 8, 8, 8, 8],
                dc.block,
                true,
                true,
                &[],
            );
            assert_eq!(
                over.node_io_views().iter().filter(|n| n.guid == idx_gu).count(),
                gate_extra
            );
            assert_eq!(
                over.node_io_views().iter().filter(|n| n.guid == vendor).count(),
                spec.n_layers as usize * 40usize.div_ceil(crate::engine::moe::MOE_GROUP_ROWS as usize)
            );
        }
    }

    #[test]
    fn lane_swap_isolates_prefill_layer_bindings() {
        let spec = spec_35b_mtp();
        let ple_layers = validated_ple_layers(&spec).unwrap();
        let (lmax, nch) = (KV_CHUNK, 1);
        let tile = 64u64;
        let head = build_q4_head_t1_graph(&spec, &[]);
        let step = build_q4_decode_step_graph(&spec, lmax, nch, &[]);
        let tg = TileGraphs::build(
            &spec,
            tile,
            lmax,
            nch,
            nch.min(super::super::graphs::Q4_QSA_CHUNKED_MAX_CHUNKS),
            !ple_layers.is_empty(),
            false,
            false,
            false,
            false,
            &[],
        );
        let plan = Q4Plan::build(&spec, &ple_layers, Some((&ple_layers, 2048)), tile, [&step, &head], &tg);
        let mut next = 1000u64;
        let mut addrs = super::super::Addrs::assign(&plan, &mut |_, bytes| {
            let a = next;
            next += bytes.max(256);
            Ok(a)
        })
        .unwrap();
        let mut lane1_bufs = Q4LaneBufs {
            kv: addrs.kv.iter().map(|(k, &v)| (k.clone(), v + 100_000_000)).collect(),
            pairs: addrs
                .pairs
                .iter()
                .map(|(k, &[a, b])| (k.clone(), [a + 100_000_000, b + 100_000_000]))
                .collect(),
            ckpts: addrs.ckpts.iter().map(|(k, &v)| (k.clone(), v + 100_000_000)).collect(),
            df_lane: None,
            spec_step_bufs: BTreeMap::new(),
        };
        let fixed = [("R_in", 9_000_001u64), ("R_out", 9_000_002u64), ("ple_emb", 9_000_003u64)];
        let layer_names = |gb: &GraphBuilder| -> Vec<String> {
            gb.persistent_tensor_specs().into_iter().map(|s| s.0).collect()
        };
        let gdn_l0_0 = addrs
            .layer_names("gdn", layer_names(&tg.gdn).iter().map(String::as_str), 0, false, &fixed)
            .unwrap();
        let qsa_l3_0 = addrs
            .layer_names("qsa", layer_names(&tg.qsa).iter().map(String::as_str), 3, false, &fixed)
            .unwrap();
        let ple_l = ple_layers[0];
        let ple_0 = addrs
            .layer_names(
                "ple",
                layer_names(tg.ple.as_ref().unwrap()).iter().map(String::as_str),
                ple_l,
                false,
                &fixed,
            )
            .unwrap();

        std::mem::swap(&mut addrs.kv, &mut lane1_bufs.kv);
        std::mem::swap(&mut addrs.pairs, &mut lane1_bufs.pairs);
        std::mem::swap(&mut addrs.ckpts, &mut lane1_bufs.ckpts);

        let gdn_l0_1 = addrs
            .layer_names("gdn", layer_names(&tg.gdn).iter().map(String::as_str), 0, false, &fixed)
            .unwrap();
        let qsa_l3_1 = addrs
            .layer_names("qsa", layer_names(&tg.qsa).iter().map(String::as_str), 3, false, &fixed)
            .unwrap();
        let ple_1 = addrs
            .layer_names(
                "ple",
                layer_names(tg.ple.as_ref().unwrap()).iter().map(String::as_str),
                ple_l,
                false,
                &fixed,
            )
            .unwrap();

        assert_ne!(gdn_l0_0["L_S_in"], gdn_l0_1["L_S_in"]);
        assert_ne!(gdn_l0_0["L_cs_in"], gdn_l0_1["L_cs_in"]);
        assert_ne!(qsa_l3_0["L_kcache"], qsa_l3_1["L_kcache"]);
        assert_ne!(qsa_l3_0["L_ibcache"], qsa_l3_1["L_ibcache"]);
        assert_ne!(ple_0["L_ps_in"], ple_1["L_ps_in"]);

        std::mem::swap(&mut addrs.kv, &mut lane1_bufs.kv);
        std::mem::swap(&mut addrs.pairs, &mut lane1_bufs.pairs);
        std::mem::swap(&mut addrs.ckpts, &mut lane1_bufs.ckpts);
        let gdn_l0_back = addrs
            .layer_names("gdn", layer_names(&tg.gdn).iter().map(String::as_str), 0, false, &fixed)
            .unwrap();
        assert_eq!(gdn_l0_0, gdn_l0_back);
    }

    #[test]
    fn q4_resident_keys_subset_of_all_keys_and_covers_widest() {
        let mut spec = spec_35b_mtp();
        spec.fp8_weights = true;
        let dc = drafter_cfg();
        dc.check_target(&spec).unwrap();
        let max_chunks = 9u64;
        for (draft, ks) in [
            (None, vec![]),
            (
                Some(Q4LaneDraftCfg::DFlash2 {
                    cfg: dc,
                    mtp_gate: true,
                }),
                vec![1, 7],
            ),
        ] {
            let fam = test_family(true, draft, ks, true);
            for sampled in [false, true] {
                let n = 4usize;
                let res = recipe_keys(&fam, n, max_chunks, sampled, false);
                let all = recipe_keys(&fam, n, max_chunks, sampled, true);
                assert!(res.len() < all.len());
                for k in &res {
                    assert!(all.contains(k), "resident key {k:?} missing from all_keys");
                }
                assert!(res.contains(&(Q4StepKind::K0 { b: n as u64, sampled }, max_chunks)));
                if fam.draft.is_some() {
                    let wide = fam.rows().1;
                    assert!(res.contains(&(
                        Q4StepKind::Spec {
                            widths: vec![wide; n],
                            replay: fam.replay,
                        },
                        max_chunks
                    )));
                }
            }
        }
    }
}
