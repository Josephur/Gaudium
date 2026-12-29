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

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use crate::core::lanes::step_chunk_counts;
use crate::engine::shared::drafts::dflash2;
use crate::engine::shared::drafts::dflash2::DFlash2Cfg;
#[cfg(test)]
use crate::engine::shared::kv::KV_CHUNK;
use crate::model_spec::ModelSpec;
use crate::synapse::ffi::SynapseApi;
use crate::synapse::graph::GraphBuilder;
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
use super::{classify_step, mib, planned_bytes, BufKind};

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
    #[cfg(test)]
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

/// Verified single-source batched IO layout used by [`Q4LanePlan`] HBM planning.
#[derive(Debug, Clone)]
pub(super) struct Q4BatchedIoLayout {
    #[cfg(test)]
    pub fixed_shared_specs: Vec<(&'static str, u64)>,
    #[cfg(test)]
    pub fixed_lane_specs: Vec<(&'static str, u64)>,
    pub fixed_io_bytes: u64,
    #[cfg(test)]
    pub spec_step_io_specs: Vec<(String, u64)>,
    pub spec_step_io_bytes: u64,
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
            #[cfg(test)]
            fixed_shared_specs,
            #[cfg(test)]
            fixed_lane_specs,
            fixed_io_bytes,
            #[cfg(test)]
            spec_step_io_specs,
            spec_step_io_bytes,
        })
    }

}

/// Pre-allocation plan for `n` parallel lanes beside the single-stream Qwen4 engine.
pub(super) struct Q4LanePlan {
    /// Shared batched step activations (e.g. packed `L{l}_ple_emb`, multi-slot step scratch).
    pub act_specs: BTreeMap<String, u64>,
    /// Verified fixed + per-lane speculative IO layout (`CatOther`).
    pub io_layout: Q4BatchedIoLayout,
    /// Extra lanes' `df_nofix` bytes (all lanes `1..n`), in `CatKv` `"kv-drafter-lanes"`.
    pub df_nofix_extra_bytes: u64,
    pub max_ws: u64,
    /// The step taps' buffers among `act_specs` (`insight::plan_alternates`).
    pub tap_lens: crate::engine::insight::CoreRead,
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
            let _ = (backed_by_cache, r);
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
            act_specs,
            io_layout,
            df_nofix_extra_bytes,
            max_ws,
            tap_lens,
        })
    }

    pub fn other_bytes(&self) -> Result<u64, String> {
        checked_lane_other_bytes(
            &self.act_specs,
            self.io_layout.fixed_io_bytes,
            self.io_layout.spec_step_io_bytes,
        )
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

pub(super) use crate::engine::shared::wave_names::tap_prefixes;

#[cfg(test)]
mod tests {
    use crate::engine::qwen4_ple::PleContext;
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
    use crate::engine::shared::spec::{SpecConfig, SpecMethod};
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
            }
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
                        act_specs: act_specs.clone(),
                        io_layout,
                        df_nofix_extra_bytes: df_nofix_extra,
                        max_ws: ws_bytes,
                        tap_lens: Default::default(),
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
        assert!(elfs.contains(&crate::engine::shared::wave_names::GDNR_ELF));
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
                assert_eq!(
                    lay.spec_step_io_specs.iter().any(|(k, _)| k == "sp_gate0"),
                    has_gate
                );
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
            act_specs,
            io_layout: io_layout.expect("n=2 layout"),
            df_nofix_extra_bytes: df_nofix_extra,
            max_ws: ws_bytes,
            tap_lens: Default::default(),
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
    fn lane_parity_and_ple_staging_math_laws() {
        assert_eq!(crate::core::qwen4::lane_parity_step(true, 0), 1);
        assert_eq!(crate::core::qwen4::lane_parity_step(true, 1), 0);
        assert_eq!(
            crate::core::qwen4::df_nofix_extra_bytes(false, 4, super::IO_SCALAR),
            Some(0)
        );
        assert_eq!(
            crate::core::qwen4::df_nofix_extra_bytes(true, 4, super::IO_SCALAR),
            Some(3 * super::IO_SCALAR)
        );
        assert_eq!(
            crate::core::qwen4::ple_stage_next_off(0, 256, super::super::IO_ALIGN as u64),
            Some(256)
        );
        assert_eq!(
            crate::core::qwen4::ple_stage_next_off(0, 260, super::super::IO_ALIGN as u64),
            Some(512)
        );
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
            act_specs,
            io_layout: io_layout.expect("n=2 layout"),
            df_nofix_extra_bytes: df_nofix_extra,
            max_ws: ws_bytes,
            tap_lens: Default::default(),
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
    fn lane_other_bytes_residency_and_io_layout_pin_contracts() {
        let mut acts_overflow = BTreeMap::new();
        acts_overflow.insert("a".into(), u64::MAX - 10);
        acts_overflow.insert("b".into(), 20);
        assert!(checked_lane_other_bytes(&acts_overflow, 0, 0).is_err());

        let acts_small = BTreeMap::from([("a".into(), 16u64)]);
        assert!(checked_lane_other_bytes(&acts_small, u64::MAX, 1).is_err());
        assert_eq!(checked_lane_other_bytes(&acts_small, 32, 64).unwrap(), 112);

        assert!(should_keep_recipe_resident(false, false, false));
        assert!(should_keep_recipe_resident(false, false, true));
        assert!(should_keep_recipe_resident(false, true, true));
        assert!(!should_keep_recipe_resident(false, true, false));
        assert!(!should_keep_recipe_resident(true, false, false));
        assert!(should_keep_recipe_resident(true, false, true));

        assert_eq!(crate::core::qwen4::gate_slot_rows(false, 1, 1, &[2], 8, 10, 64), 2);
        assert_eq!(crate::core::qwen4::gate_slot_rows(true, 1, 1, &[2], 8, 10, 64), 2);
        assert_eq!(crate::core::qwen4::gate_slot_rows(false, 1, 3, &[4], 8, 10, 64), 1);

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
