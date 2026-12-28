//! Parallel lanes (`--parallel N`) for [`Gemma4Engine`]: multiple independent requests at
//! once, each with its own unshared K/V caches, sliding rings, optional DFlash state, and
//! speculative step buffers, decoded together in batched K=0, Assistant, or DFlash steps.
//!
//! This is a child module of `engine::gemma4` (declared there with `#[path]`), so it shares
//! `Gemma4Engine`'s graph builders and device state without widening public visibility.
//! Prompts are prefilled slice by slice through the shared driver (`engine::lane_slices`), so
//! decoding lanes keep stepping while another lane's prompt is in.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use super::*;
use crate::core::budget::SequenceBudget;
use crate::core::lanes::{
    batch_chunks, plan_check, run_done, slot_fits, stage_cursor, step_chunk_counts, step_chunks,
    LaneTable,
};
use crate::engine::sampler as sg;
use crate::engine::{FeedHead, LaneDone, LaneFeed, LaneJob, LaneOut, LaneView};
use crate::sampler::{DevSampleParams, SampleParams};
use crate::synapse::device::DeviceEvent;
use crate::verified::g4v_add_part;
use crate::engine::graph_shared;
use crate::engine::lane_slices::{any_prefilling, Slice, SliceDriver, SlicedLanes, Turn};

const IO_SCALAR: u64 = 256;
const LAUNCH_CACHE: usize = 64;

/// Name prefix of slot `j`'s tensors in a batched Gemma 4 step.
pub fn slot_pfx(j: u64) -> String {
    format!("s{j}_")
}

/// Step taps: the name prefixes of the batched steps' tensors (the rows every slot shares, then
/// each slot's own query block).
pub(super) fn tap_prefixes(n: usize) -> Vec<String> {
    std::iter::once(String::new()).chain((0..n as u64).map(slot_pfx)).collect()
}

/// Name of a batched K=0 Gemma 4 decode step recipe.
pub fn batched_step_name(b: u64, nch: u64, sampled: bool) -> String {
    format!(
        "g_g4_{}bstep_B{b}_C{nch}",
        if sampled { "s" } else { "" }
    )
}

fn slot_tensor(name: &str) -> Option<(usize, &str)> {
    let (slot, own) = name.strip_prefix('s')?.split_once('_')?;
    Some((slot.parse().ok()?, own))
}

fn is_slot_block_cache(name: &str) -> bool {
    slot_tensor(name).is_some_and(|(_, own)| spec::dflash::is_block_cache(own))
}

/// Whether `name` is a slot-owned tensor bound per active lane (`(slot, bare_name)`).
pub fn slot_bound(name: &str) -> Option<(usize, &str)> {
    let (j, own) = slot_tensor(name)?;
    let lane_owned = matches!(
        own,
        "ids" | "next_ids" | "cursor" | "cursor_out" | "emitted" | "samp_f" | "samp_i"
    ) || own == steer_rt::STEER_DOSE
        || is_kv_name(own)
        || spec::is_spec_state(own);
    lane_owned.then_some((j, own))
}

/// Step-level host I/O tensors shared across all slots in a K=0 batched launch.
fn is_step_io(name: &str) -> bool {
    matches!(name, "ids" | "tokens")
}

/// Pure batched K=0 decode step `g_g4_[s]bstep_B{b}_C{nch}` for `b` active lanes.
///
/// Shared across `b` columns: token/PLE embeddings, layer norms, projections, MLPs, PLE
/// gates/projections, layer scalar, final norm, tied `embed_table` lm_head, softcap, and
/// argmax (when greedy). Per slot `j`: attention over the slot's kept K/V or sliding ring (using
/// `kv_source(l)` for shared layers) and, when `sampled`, the on-card TPC sampler after softcap
/// with `SamplerAt { base: s{j}_cursor, off: 0, role: 0 }`.
pub fn build_batched_step_graph(
    d: &G4Dims,
    lmax: u64,
    nch: u64,
    b: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> GraphBuilder {
    let i32t = SynDataType::Int32;
    let mut gb = g4_graph(d, batched_step_name(b, nch, sampled), elf_hashes);
    gb.set_noreuse(true);

    let ids = gb.add_persistent_tensor("ids", i32t, &[b]);
    let cursors: Vec<TensorId> = (0..b)
        .map(|j| gb.add_persistent_tensor(format!("{}cursor", slot_pfx(j)), i32t, &[1]))
        .collect();
    let ts = vec![1; b as usize];
    let (h_final, _) = append_g4_trunk_batched(&mut gb, d, ids, &cursors, &ts, lmax, nch);
    // (kept: a slot that asks for logprobs reads its row, `lane_logprob`)
    let logits = append_g4_logits_kept(&mut gb, d, h_final, b);
    let tokens = gb.add_persistent_tensor("tokens", i32t, &[1, b]);

    if sampled {
        let cols = split_cols(&mut gb, logits, SynDataType::Bf16, d.vocab, b, "logits");
        let toks: Vec<TensorId> = (0..b as usize)
            .map(|j| {
                let sp = slot_pfx(j as u64);
                let tok = gb.add_intermediate(format!("{sp}tokens"), i32t, &[1, 1]);
                let at = sg::SamplerAt {
                    base: cursors[j],
                    off: 0,
                    role: 0,
                };
                sg::append_sampler_as(
                    &mut gb,
                    cols[j],
                    d.vocab,
                    1,
                    &at,
                    &format!("{sp}tokens"),
                    &format!("{sp}samp_f"),
                    &format!("{sp}samp_i"),
                    Some(tok),
                );
                tok
            })
            .collect();
        gb.op_concat("tokens_cat", &toks, tokens, 1);
    } else {
        gb.add_node("gaudium_ga_argmax", "argmax", &[logits], &[tokens], &[]);
    }
    gb
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct G4StepKey {
    pub b: u64,
    pub t: u64,
    pub kd: u64,
    pub nch: u64,
    pub sampled: bool,
}

#[derive(Debug, Clone)]
pub(super) enum G4LaneFamily {
    K0 {
        hashes: Vec<(String, String)>,
        samp_hashes: Vec<(String, String)>,
    },
    Spec {
        hashes: Vec<(String, String)>,
        samp_hashes: Vec<(String, String)>,
        lane_kd: u64,
        drafter_label: &'static str,
    },
}

fn with_sampler_elfs(
    base: &[(String, String)],
    kenv: &KernelEnv,
    can_sample: bool,
) -> Result<Vec<(String, String)>, String> {
    let mut out = base.to_vec();
    if can_sample {
        for (k, h) in kenv.fingerprint_hashes(sg::SAMPLER_ELFS)? {
            if !out.iter().any(|(n, _)| *n == k) {
                out.push((k, h));
            }
        }
    }
    Ok(out)
}

impl G4LaneFamily {
    pub fn from_config(
        base_hashes: &[(String, String)],
        sc: Option<&spec::G4SpecCfg>,
        kenv: &KernelEnv,
        can_sample: bool,
    ) -> Result<Self, String> {
        let samp_hashes = with_sampler_elfs(base_hashes, kenv, can_sample)?;
        match sc {
            None => Ok(Self::K0 {
                hashes: base_hashes.to_vec(),
                samp_hashes,
            }),
            Some(c) => {
                let spec_samp = with_sampler_elfs(&c.elf_hashes, kenv, can_sample)?;
                Ok(Self::Spec {
                    hashes: c.elf_hashes.clone(),
                    samp_hashes: spec_samp,
                    lane_kd: c.lane_width(),
                    drafter_label: c.method_name(),
                })
            }
        }
    }

    pub fn graph(
        &self,
        d: &G4Dims,
        sc: Option<&spec::G4SpecCfg>,
        max_ctx: u64,
        key: &G4StepKey,
    ) -> Result<GraphBuilder, String> {
        if key.t == 1 && key.kd == 0 {
            let elfs = self.k0_elfs(key.sampled);
            return Ok(build_batched_step_graph(
                d,
                max_ctx,
                key.nch,
                key.b,
                elfs,
                key.sampled,
            ));
        }
        let c = sc.ok_or("batched speculative recipe requested without a drafter")?;
        let elfs = match self {
            Self::Spec {
                hashes,
                samp_hashes,
                ..
            } => {
                if key.sampled {
                    samp_hashes
                } else {
                    hashes
                }
            }
            Self::K0 { .. } => return Err("speculative lane recipe on a K=0 engine".into()),
        };
        Ok(spec::build_batched_spec_step_graph(
            d,
            c,
            max_ctx,
            key.nch,
            key.b,
            key.t,
            key.kd,
            key.sampled,
            elfs,
        ))
    }

    fn k0_elfs(&self, sampled: bool) -> &[(String, String)] {
        match self {
            Self::K0 {
                hashes,
                samp_hashes,
            } => {
                if sampled {
                    samp_hashes
                } else {
                    hashes
                }
            }
            // Note: `Spec` always holds `c.elf_hashes` which includes `base` hashes too; use it.
            Self::Spec {
                hashes,
                samp_hashes,
                ..
            } => {
                if sampled {
                    samp_hashes
                } else {
                    hashes
                }
            }
        }
    }

    pub fn name(&self, sc: Option<&spec::G4SpecCfg>, key: &G4StepKey) -> String {
        if key.t == 1 && key.kd == 0 {
            batched_step_name(key.b, key.nch, key.sampled)
        } else if let Some(c) = sc {
            spec::batched_spec_step_name(c, key.b, key.t, key.kd, key.nch, key.sampled)
        } else {
            batched_step_name(key.b, key.nch, key.sampled)
        }
    }

    pub fn spec_rows(&self) -> (u64, u64) {
        match self {
            Self::K0 { .. } => (1, 0),
            Self::Spec { lane_kd, .. } => (*lane_kd + 1, *lane_kd),
        }
    }
}

/// Per-lane device buffers parked when another lane is active.
pub(super) struct G4LaneBufs {
    pub kv_addr: BTreeMap<String, (u64, u64)>,
    pub pf_prepared: Vec<Option<(u64, u64, PreparedLaunch)>>,
    pub sp_addr: BTreeMap<String, u64>,
}

impl G4LaneBufs {
    fn active_placeholder(n_layers: usize) -> Self {
        Self {
            kv_addr: BTreeMap::new(),
            pf_prepared: (0..n_layers).map(|_| None).collect(),
            sp_addr: BTreeMap::new(),
        }
    }
}

/// Device-memory specifications for `n` parallel Gemma 4 lanes beside the single-stream base
/// plan (CPU-only `GraphBuilder` inspection, zero recipe compilation).
#[derive(Clone)]
pub(super) struct G4LaneSpecs {
    pub n: usize,
    pub sampled: bool,
    pub family: G4LaneFamily,
    pub act_specs: BTreeMap<String, u64>,
    pub io_specs: Vec<(String, u64)>,
    pub sp_lane_specs: Vec<(String, u64)>,
    /// Step taps: the batched steps' tapped tensors, and the buffers a NIC core reads with
    /// their room in `act_specs` (`add_tap_buffers`; empty without taps).
    pub tap_tensors: Vec<String>,
    pub tap_lens: crate::engine::insight::CoreRead,
}

/// Device-memory plan and compiled eager recipes for `n` parallel Gemma 4 lanes.
pub(super) struct G4LanePlan {
    pub specs: G4LaneSpecs,
    pub eager: Vec<(G4StepKey, CompiledRecipe)>,
    pub max_ws: u64,
    pub fresh: bool,
}

/// Verified byte breakdown returned by [`plan_multilane_bytes`] / [`check_multilane_fit`] and
/// used directly for arena allocation and `MemReport` reconciliation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct G4MultiLanePlan {
    pub kv_bytes: u64,
    pub ring_bytes: u64,
    pub act_bytes: u64,
    pub lane_bytes: u64,
    pub shared_bytes: u64,
    pub total: u64,
}

/// The lanes' I/O buffers. `steer`: each lane also has a steering dose cell (`io_steer<j>`, the
/// `f32 {64, 1}` a batched step binds as its slot's `s<j>_steer_dose`).
pub(super) fn io_specs(n: usize, sampled: bool, steer: bool) -> Vec<(String, u64)> {
    let mut v = vec![
        ("io_ids".to_string(), (4 * n as u64).max(4)),
        ("io_tokens".to_string(), (4 * n as u64).max(4)),
    ];
    for j in 0..n {
        v.push((format!("io_cursor{j}"), IO_SCALAR));
        v.push((format!("io_samp_f{j}"), IO_SCALAR));
        v.push((format!("io_samp_i{j}"), IO_SCALAR));
        if steer {
            v.push((format!("io_steer{j}"), IO_SCALAR));
        }
    }
    if sampled {
        v.push((sg::SAMP_RSEL.to_string(), IO_SCALAR));
    }
    v
}

fn lane_recipe_keys(
    family: &G4LaneFamily,
    n: usize,
    max_chunks: u64,
    sampled: bool,
    all_chunks: bool,
) -> Vec<G4StepKey> {
    let mut keys = Vec::new();
    let modes: &[bool] = if sampled { &[false, true] } else { &[false] };
    let chunks = if all_chunks {
        step_chunk_counts(max_chunks)
    } else {
        vec![1]
    };
    let (t, kd) = family.spec_rows();
    for &samp in modes {
        for &nch in &chunks {
            for b in 1..=n as u64 {
                keys.push(G4StepKey {
                    b,
                    t,
                    kd,
                    nch,
                    sampled: samp,
                });
                if all_chunks && kd > 0 {
                    // `--build-cache` / background warmup also precompiles K=0 batched tail steps.
                    keys.push(G4StepKey {
                        b,
                        t: 1,
                        kd: 0,
                        nch,
                        sampled: samp,
                    });
                }
            }
        }
        if !all_chunks && max_chunks > 1 {
            keys.push(G4StepKey {
                b: n as u64,
                t,
                kd,
                nch: max_chunks,
                sampled: samp,
            });
        }
    }
    keys
}

fn is_per_lane_io(name: &str) -> bool {
    name.starts_with("io_cursor")
        || name.starts_with("io_samp_f")
        || name.starts_with("io_samp_i")
        || name.starts_with("io_steer")
}

fn is_lane0_io(name: &str) -> bool {
    name == "io_cursor0" || name == "io_samp_f0" || name == "io_samp_i0" || name == "io_steer0"
}

/// The kept logits rows of a batched `K = 0` step graph (`append_g4_logits_kept`), with their
/// bytes.
fn k0_kept_rows(gb: &GraphBuilder) -> Vec<(String, u64)> {
    gb.persistent_tensor_specs()
        .into_iter()
        .filter(|(name, ..)| name == "logits")
        .map(|(name, _, _, bytes)| (name, bytes))
        .collect()
}

impl G4LaneSpecs {
    pub fn build(
        n: usize,
        dims: &G4Dims,
        sc: Option<&spec::G4SpecCfg>,
        kenv: &KernelEnv,
        base_elfs: &[(String, String)],
        max_ctx: u64,
        max_chunks: u64,
    ) -> Result<Self, String> {
        let missing: Vec<&str> = sg::SAMPLER_ELFS
            .iter()
            .copied()
            .filter(|e| !kenv.present_elfs.contains_key(*e))
            .collect();
        let can_sample = sg::vocab_supported(dims.vocab) && missing.is_empty();
        let family = G4LaneFamily::from_config(base_elfs, sc, kenv, can_sample)?;
        let (t, kd) = family.spec_rows();
        let widest_key = G4StepKey {
            b: n as u64,
            t,
            kd,
            nch: max_chunks,
            sampled: can_sample,
        };
        let widest = family.graph(dims, sc, max_ctx, &widest_key)?;
        let mut act_specs = BTreeMap::new();
        for (name, _dt, _dims, bytes) in widest.persistent_tensor_specs() {
            if is_weight_name(&name)
                || sg::is_sampler_param(&name)
                || slot_bound(&name).is_some()
                || is_step_io(&name)
                || spec::is_bound_or_spec_state(&name)
            {
                continue;
            }
            act_specs.insert(name, bytes);
        }
        // A speculative engine's slots that run batched `K = 0` steps (the context's tail, a
        // request asking for logprobs) bind the `K = 0` step's kept logits rows too, which the
        // widest (speculative) step does not have.
        if kd > 0 {
            let k0 = G4StepKey { t: 1, kd: 0, ..widest_key };
            for (name, bytes) in k0_kept_rows(&family.graph(dims, sc, max_ctx, &k0)?) {
                let e = act_specs.entry(name).or_insert(0);
                *e = (*e).max(bytes);
            }
        }
        let io_specs = io_specs(n, can_sample, dims.steer.is_some());
        let sp_lane_specs = if sc.is_some() {
            spec::lane_state_specs()
        } else {
            Vec::new()
        };
        Ok(Self {
            n,
            sampled: can_sample,
            family,
            act_specs,
            io_specs,
            sp_lane_specs,
            tap_tensors: Vec::new(),
            tap_lens: crate::engine::insight::CoreRead::new(),
        })
    }

    /// Step taps: adds the further buffers of the batched steps' tapped tensors (`w.tensors` as
    /// the steps name them: the rows every slot shares, and each slot's query block) to the step
    /// buffers. The steps expose them only when `G4Dims::tap_keep` names them; a tapped tensor no
    /// batched step has is refused.
    pub fn add_tap_buffers(&mut self, w: &crate::engine::insight::Want) -> Result<(), String> {
        let names = crate::engine::insight::path_tensors(&w.tensors, &tap_prefixes(self.n), &self.act_specs);
        for t in &w.tensors {
            if !names.iter().any(|n| n.ends_with(t.as_str())) {
                return Err(format!("the batched steps of the lanes have no tensor {t} to tap"));
            }
        }
        self.tap_lens = crate::engine::insight::plan_alternates(&names, &mut self.act_specs)
            .map_err(|e| format!("lanes: {e}"))?;
        self.tap_tensors = names;
        Ok(())
    }

    /// Number of extra per-lane speculative state buffer copies owned by `G4LaneRt` (`lanes - 1`).
    pub fn extra_sp_copies(&self) -> usize {
        self.n.saturating_sub(1)
    }

    fn sum_named_parts<'a>(items: impl Iterator<Item = &'a u64>) -> u64 {
        items.fold(0u64, |acc, &b| g4v_add_part(acc, b))
    }

    /// Shared I/O bytes across all lanes (`io_ids`, `io_tokens`, and optional `samp_rsel`).
    pub fn shared_io_bytes(&self) -> u64 {
        Self::sum_named_parts(
            self.io_specs
                .iter()
                .filter(|(name, _)| !is_per_lane_io(name))
                .map(|(_, b)| b),
        )
    }

    /// Per-lane I/O scalar bytes (`cursor`, `samp_f`, `samp_i`).
    pub fn per_lane_io_bytes(&self) -> u64 {
        Self::sum_named_parts(
            self.io_specs
                .iter()
                .filter(|(name, _)| is_lane0_io(name))
                .map(|(_, b)| b),
        )
    }

    /// Shared batched step intermediate scratch bytes.
    pub fn step_act_bytes(&self) -> u64 {
        Self::sum_named_parts(self.act_specs.values())
    }

    /// Single-lane speculative state bytes (`sp_ids0..sp_emit1`).
    pub fn sp_one_bytes(&self) -> u64 {
        Self::sum_named_parts(self.sp_lane_specs.iter().map(|(_, b)| b))
    }

    /// Arena bytes for `io_specs` + `act_specs` + `extra_sp_copies` copies of `sp_lane_specs`,
    /// computed by verified `g4l_lane_act_bytes`.
    pub fn act_bytes(&self) -> Result<u64, String> {
        let io = Self::sum_named_parts(self.io_specs.iter().map(|(_, b)| b));
        let acts = self.step_act_bytes();
        let sp_one = self.sp_one_bytes();
        crate::verified::g4l_lane_act_bytes(io, acts, sp_one, self.extra_sp_copies() as u64)
            .ok_or_else(|| "multi-lane Gemma 4 lane activation arena overflows u64".to_string())
    }
}

impl G4LanePlan {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        specs: G4LaneSpecs,
        dims: &G4Dims,
        sc: Option<&spec::G4SpecCfg>,
        max_ctx: u64,
        max_chunks: u64,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        verbose: bool,
        compile_all: bool,
        fresh: bool,
    ) -> Result<Self, String> {
        if !specs.sampled && verbose {
            eprintln!(
                "[gaudium] gemma4 lanes: on-card sampler unavailable (vocab {} / missing sampler kernels): sampled requests refused in lane mode",
                dims.vocab
            );
        }
        let n = specs.n;
        let kd = specs.family.spec_rows().1;
        let off = RecipeCache::disabled();
        let cache = if fresh { &off } else { cache };

        let resident_keys = lane_recipe_keys(&specs.family, n, max_chunks, specs.sampled, false);
        let cache_keys =
            compile_all.then(|| lane_recipe_keys(&specs.family, n, max_chunks, specs.sampled, true));
        let keys = cache_keys.as_deref().unwrap_or(&resident_keys);

        let t0 = Instant::now();
        let mut gbs = Vec::with_capacity(keys.len());
        for k in keys {
            gbs.push(specs.family.graph(dims, sc, max_ctx, k)?);
        }
        let mut cached = crate::synapse::graph::load_cached_parallel(
            keys.len(),
            crate::synapse::graph::recipe_load_threads(),
            api,
            cache,
            driver_version,
            |i| gbs[i].clone(),
        );
        let (mut hits, mut built, mut max_ws) = (0u64, 0u64, 0u64);
        let mut eager = Vec::with_capacity(resident_keys.len());
        for (i, key) in keys.iter().enumerate() {
            let r = match std::mem::replace(&mut cached[i], Ok(None)) {
                Ok(Some(r)) => r,
                _ => gbs[i]
                    .clone()
                    .compile(Arc::clone(api), cache, driver_version)
                    .map_err(|e| {
                        format!("compile batched step {}: {e}", specs.family.name(sc, key))
                    })?,
            };
            if r.from_cache {
                hits += 1;
            } else {
                built += 1;
            }
            max_ws = max_ws.max(r.ws_size);
            if cache_keys.is_none() || resident_keys.contains(key) {
                eager.push((*key, r));
            }
        }
        if verbose {
            eprintln!(
                "[gaudium] gemma4 lanes: {n} lanes (kd={kd}), batched step recipes {hits} cached, {built} compiled ({:.1}s), max_ws={:.2} MiB",
                t0.elapsed().as_secs_f64(),
                mib(max_ws)
            );
        }
        Ok(Self {
            specs,
            eager,
            max_ws,
            fresh,
        })
    }
}

fn lane_kv_accounting(
    d: &G4Dims,
    kv_per_lane: &BTreeMap<String, u64>,
    rings_per_lane: &BTreeMap<String, u64>,
) -> (u64, u64, u64, u64) {
    let mut unshared_target_kv = 0u64;
    let mut unshared_target_rings = 0u64;
    for l in 0..d.n_layers {
        let src = d.kv_source(l);
        if d.is_global(l) {
            let kb = kv_per_lane.get(&format!("L{src}_kcache")).copied().unwrap_or(0);
            let vb = kv_per_lane.get(&format!("L{src}_vcache")).copied().unwrap_or(0);
            let layer_bytes = g4v_part_bytes(kb).saturating_add(g4v_part_bytes(vb));
            unshared_target_kv = unshared_target_kv.saturating_add(
                crate::verified::g4l_layer_kv_bytes(l as u64, d.first_shared as u64, layer_bytes),
            );
        } else {
            let kb = rings_per_lane.get(&format!("L{src}_kring")).copied().unwrap_or(0);
            let vb = rings_per_lane.get(&format!("L{src}_vring")).copied().unwrap_or(0);
            let layer_bytes = g4v_part_bytes(kb).saturating_add(g4v_part_bytes(vb));
            unshared_target_rings = unshared_target_rings.saturating_add(
                crate::verified::g4l_layer_kv_bytes(l as u64, d.first_shared as u64, layer_bytes),
            );
        }
    }
    let dflash_kv: u64 = kv_per_lane
        .iter()
        .filter(|(name, _)| spec::is_spec_state(name))
        .map(|(_, &b)| g4v_part_bytes(b))
        .fold(0u64, u64::saturating_add);
    let dflash_rings: u64 = rings_per_lane
        .iter()
        .filter(|(name, _)| spec::is_spec_state(name))
        .map(|(_, &b)| g4v_part_bytes(b))
        .fold(0u64, u64::saturating_add);
    (unshared_target_kv, unshared_target_rings, dflash_kv, dflash_rings)
}

/// Computes the verified multi-lane Gemma 4 arena sizes (`g4l_layer_kv_bytes`,
/// `g4l_per_lane_act_bytes`, `g4l_shared_plan_bytes`, `g4l_total_act_arena_bytes`,
/// `g4l_lane_act_bytes`, `g4l_arena_cache_bytes`, `g4l_lane_bytes`, `g4l_total_plan_bytes`).
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_multilane_bytes(
    d: &G4Dims,
    n_lanes: usize,
    kv_per_lane: &BTreeMap<String, u64>,
    rings_per_lane: &BTreeMap<String, u64>,
    lane_specs: Option<&G4LaneSpecs>,
    weights_bytes: u64,
    single_act_base: u64,
    ws_bytes: u64,
) -> Result<G4MultiLanePlan, String> {
    let (unshared_target_kv, unshared_target_rings, dflash_kv, dflash_rings) =
        lane_kv_accounting(d, kv_per_lane, rings_per_lane);
    let dflash_state = dflash_kv
        .checked_add(dflash_rings)
        .ok_or("multi-lane Gemma 4 drafter state plan overflows u64")?;
    let (shared_io, per_lane_io, step_act, sp_one) = lane_specs.map_or((0, 0, 0, 0), |specs| {
        (
            specs.shared_io_bytes(),
            specs.per_lane_io_bytes(),
            specs.step_act_bytes(),
            specs.sp_one_bytes(),
        )
    });
    let per_lane_act = crate::verified::g4l_per_lane_act_bytes(sp_one, per_lane_io)
        .ok_or("multi-lane Gemma 4 per-lane activation plan overflows u64")?;
    let lane_bytes = crate::verified::g4l_lane_bytes(
        unshared_target_kv,
        unshared_target_rings,
        dflash_state,
        per_lane_act,
    )
    .ok_or("multi-lane Gemma 4 memory plan overflows u64")?;

    let n = n_lanes.max(1) as u64;
    let shared_bytes = crate::verified::g4l_shared_plan_bytes(
        weights_bytes,
        single_act_base,
        shared_io,
        step_act,
        ws_bytes,
    )
    .ok_or("multi-lane Gemma 4 shared HBM plan overflows u64")?;
    let act_bytes = crate::verified::g4l_total_act_arena_bytes(
        single_act_base,
        shared_io,
        step_act,
        per_lane_io,
        sp_one,
        n,
    )
    .ok_or("multi-lane Gemma 4 activation arena overflows u64")?;
    if let Some(specs) = lane_specs {
        let lane_act = specs.act_bytes()?;
        if single_act_base
            .checked_add(sp_one)
            .and_then(|v| v.checked_add(lane_act))
            != Some(act_bytes)
        {
            return Err(format!(
                "multi-lane Gemma 4 internal: lane activation arena ({act_bytes}) disagrees with single_act_base ({single_act_base}) + sp_one ({sp_one}) + g4l_lane_act_bytes ({lane_act})"
            ));
        }
    }
    let total = crate::verified::g4l_total_plan_bytes(n, lane_bytes, shared_bytes)
        .ok_or("multi-lane Gemma 4 total memory plan overflows u64")?;
    let kv_bytes = crate::verified::g4l_arena_cache_bytes(unshared_target_kv, dflash_kv, n)
        .ok_or("multi-lane Gemma 4 KV arena plan overflows u64")?;
    let ring_bytes =
        crate::verified::g4l_arena_cache_bytes(unshared_target_rings, dflash_rings, n)
            .ok_or("multi-lane Gemma 4 ring arena plan overflows u64")?;
    let arena_sum = weights_bytes
        .checked_add(kv_bytes)
        .and_then(|v| v.checked_add(ring_bytes))
        .and_then(|v| v.checked_add(act_bytes))
        .and_then(|v| v.checked_add(ws_bytes))
        .ok_or("multi-lane Gemma 4 arena breakdown overflows u64")?;
    if arena_sum != total {
        return Err(format!(
            "multi-lane Gemma 4 internal: arena sum ({arena_sum}) disagrees with verified plan total ({total})"
        ));
    }
    Ok(G4MultiLanePlan {
        kv_bytes,
        ring_bytes,
        act_bytes,
        lane_bytes,
        shared_bytes,
        total,
    })
}

/// Verifies that the multi-lane Gemma 4 memory plan fits within `usable_hbm` (`free - headroom`)
/// using the verified `g4l_*` and `ln_plan_*` arithmetic. Returns the verified allocation plan
/// on success, or a comprehensive breakdown on refusal.
#[allow(clippy::too_many_arguments)]
pub(super) fn check_multilane_fit(
    d: &G4Dims,
    n_lanes: usize,
    kv_per_lane: &BTreeMap<String, u64>,
    rings_per_lane: &BTreeMap<String, u64>,
    lane_specs: Option<&G4LaneSpecs>,
    weights_bytes: u64,
    single_act_base: u64,
    ws_bytes: u64,
    free_hbm: u64,
    headroom: u64,
) -> Result<G4MultiLanePlan, String> {
    let ml = plan_multilane_bytes(
        d,
        n_lanes,
        kv_per_lane,
        rings_per_lane,
        lane_specs,
        weights_bytes,
        single_act_base,
        ws_bytes,
    )?;
    let (unshared_target_kv, unshared_target_rings, dflash_kv, dflash_rings) =
        lane_kv_accounting(d, kv_per_lane, rings_per_lane);
    let dflash_state = dflash_kv.saturating_add(dflash_rings);
    let n = n_lanes.max(1) as u64;
    let usable = free_hbm.saturating_sub(headroom);
    if let Err(shortfall) = plan_check(n, ml.lane_bytes, ml.shared_bytes, usable) {
        return Err(format!(
            "HBM plan for {n} Gemma 4 lane(s) does not fit: total {:.2} GiB (weights {:.2} GiB, target KV {:.2} GiB, rings {:.2} GiB, drafter state {:.2} GiB, activations & lanes {:.2} GiB, workspace {:.2} GiB; per lane {:.2} GiB, shared {:.2} GiB) exceeds {:.2} GiB usable ({:.2} GiB free - {:.2} GiB headroom) by {:.2} GiB shortfall",
            gib(ml.total),
            gib(weights_bytes),
            gib(unshared_target_kv * n),
            gib(unshared_target_rings * n),
            gib(dflash_state * n),
            gib(ml.act_bytes),
            gib(ws_bytes),
            gib(ml.lane_bytes),
            gib(ml.shared_bytes),
            gib(usable),
            gib(free_hbm),
            gib(headroom),
            gib(shortfall),
        ));
    }
    Ok(ml)
}

/// A batched launch: its recipe, its lanes and their parities, and the buffer of the tapped
/// tensors it writes (step taps; 0 without).
type G4LaunchKey = (G4StepKey, Vec<usize>, Vec<usize>, u64);

pub(super) struct G4LaneRt {
    pub n: usize,
    pub active: usize,
    pub bufs: Vec<G4LaneBufs>,
    pub samp_bufs: Vec<(u64, u64)>,
    pub io_ids: u64,
    pub io_tokens: u64,
    pub io_cursor: Vec<u64>,
    /// Steering: each lane's dose cell (`io_steer<j>`; empty without steering). Lane 0's is not
    /// read: lane 0 keeps the one-lane graphs' cell (`steer_rt::lane_cells`).
    pub steer_cells: Vec<u64>,
    pub samp_rsel: Option<u64>,
    pub base: BTreeMap<String, u64>,
    /// Address and size of each block buffer to zero at load, including slot zero.
    block_caches: Vec<(u64, u64)>,
    pub family: G4LaneFamily,
    pub sampled: bool,
    pub recipes: HashMap<G4StepKey, CompiledRecipe>,
    pub launches: HashMap<G4LaunchKey, PreparedLaunch>,
    pub table: LaneTable,
    pub events: Vec<(DeviceEvent, DeviceEvent)>,
    pub next_event: usize,
    pub launched: u64,
    pub fresh: bool,
    /// Step taps: the batched steps' tapped tensors, whose buffer a launch picks by its turn.
    pub tap_tensors: Vec<String>,
}

impl G4LaneRt {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        plan: G4LanePlan,
        kv_per_lane: &BTreeMap<String, u64>,
        rings_per_lane: &BTreeMap<String, u64>,
        n_layers: usize,
        suballoc_kv: &mut dyn FnMut(u64) -> Result<u64, String>,
        suballoc_ring: &mut dyn FnMut(u64) -> Result<u64, String>,
        suballoc_act: &mut dyn FnMut(u64) -> Result<u64, String>,
    ) -> Result<Self, String> {
        let specs = plan.specs;
        let n = specs.n;
        let extra_sp_copies = specs.extra_sp_copies();
        assert_eq!(n.saturating_sub(1), extra_sp_copies);
        let mut bufs = Vec::with_capacity(n);
        bufs.push(G4LaneBufs::active_placeholder(n_layers));
        for _ in 0..extra_sp_copies {
            let mut kv_addr = BTreeMap::new();
            for (name, &bytes) in kv_per_lane {
                kv_addr.insert(name.clone(), (suballoc_kv(bytes)?, bytes));
            }
            for (name, &bytes) in rings_per_lane {
                kv_addr.insert(name.clone(), (suballoc_ring(bytes)?, bytes));
            }
            let mut sp_addr = BTreeMap::new();
            for (name, bytes) in &specs.sp_lane_specs {
                sp_addr.insert(name.clone(), suballoc_act(*bytes)?);
            }
            bufs.push(G4LaneBufs {
                kv_addr,
                pf_prepared: (0..n_layers).map(|_| None).collect(),
                sp_addr,
            });
        }

        let mut io_addrs = HashMap::new();
        for (name, bytes) in &specs.io_specs {
            io_addrs.insert(name.clone(), suballoc_act(*bytes)?);
        }

        let io_ids = io_addrs["io_ids"];
        let io_tokens = io_addrs["io_tokens"];
        let io_cursor: Vec<u64> = (0..n).map(|j| io_addrs[&format!("io_cursor{j}")]).collect();
        let samp_bufs: Vec<(u64, u64)> = (0..n)
            .map(|j| {
                (
                    io_addrs[&format!("io_samp_f{j}")],
                    io_addrs[&format!("io_samp_i{j}")],
                )
            })
            .collect();
        let samp_rsel = io_addrs.get(sg::SAMP_RSEL).copied();
        let steer_cells: Vec<u64> = (0..n).map_while(|j| io_addrs.get(&format!("io_steer{j}")).copied()).collect();

        let mut base = BTreeMap::new();
        for (name, &bytes) in &specs.act_specs {
            base.insert(name.clone(), suballoc_act(bytes)?);
        }
        // step taps: each buffer a core reads is placed in its room, in one window
        crate::engine::insight::place(&specs.tap_lens, &mut base).map_err(|e| format!("lanes: {e}"))?;
        // TODO(rusty-bends-overhaul): zero exactly the planned range of each batched block.
        let block_caches = specs
            .act_specs
            .iter()
            .filter(|(name, _)| is_slot_block_cache(name))
            .map(|(name, &bytes)| (base[name], bytes))
            .collect();
        if let Some(rsel) = samp_rsel {
            base.insert(sg::SAMP_RSEL.to_string(), rsel);
        }

        Ok(Self {
            n,
            active: 0,
            bufs,
            samp_bufs,
            io_ids,
            io_tokens,
            io_cursor,
            steer_cells,
            samp_rsel,
            base,
            block_caches,
            family: specs.family,
            sampled: specs.sampled,
            recipes: plan.eager.into_iter().collect(),
            launches: HashMap::new(),
            table: LaneTable::new(n),
            events: Vec::new(),
            next_event: 0,
            launched: 0,
            fresh: plan.fresh,
            tap_tensors: specs.tap_tensors,
        })
    }

    pub fn finish(
        &mut self,
        dev: &HpuDevice,
        weights_addr: &BTreeMap<String, u64>,
        step_act_addr: &BTreeMap<String, u64>,
    ) -> Result<(), String> {
        for r in self.recipes.values_mut() {
            r.bind_shared_workspace(dev)
                .map_err(|e| format!("bind {} ws: {e}", r.name))?;
        }
        for (k, &v) in weights_addr {
            self.base.entry(k.clone()).or_insert(v);
        }
        // Speculative constant tables (`sp_parent`, `sp_depth`, `df_masks`, `df_one`, `df_nofix`)
        // reside in `weights_addr` or `step_act_addr`.
        for name in ["sp_parent", "sp_depth", "df_masks", "df_one", "df_nofix"] {
            if let Some(&addr) = step_act_addr.get(name) {
                self.base.entry(name.to_string()).or_insert(addr);
            }
        }
        if matches!(self.family, G4LaneFamily::Spec { .. }) {
            let ev = || {
                dev.create_event(true)
                    .map_err(|e| format!("gemma4 lanes: create step event: {e}"))
            };
            for _ in 0..2 {
                self.events.push((ev()?, ev()?));
            }
        }
        Ok(())
    }

    pub fn zero_inactive(&self, dev: &HpuDevice, stage: &PinnedBuf) -> Result<(), String> {
        for b in self.bufs.iter().skip(1) {
            for &(addr, bytes) in b.kv_addr.values() {
                dev.zero_hbm_chunked(addr, bytes, stage)
                    .map_err(|e| format!("zero inactive lane KV/ring: {e}"))?;
            }
        }
        if let Some(rsel) = self.samp_rsel {
            dev.zero_hbm_chunked(rsel, IO_SCALAR, stage)
                .map_err(|e| format!("zero samp_rsel: {e}"))?;
        }
        for &(addr, bytes) in &self.block_caches {
            dev.zero_hbm_chunked(addr, bytes, stage)
                .map_err(|e| format!("zero drafter block cache: {e}"))?;
        }
        Ok(())
    }

    pub fn build_cache_recipes(
        plan: &G4LanePlan,
        dims: &G4Dims,
        sc: Option<&spec::G4SpecCfg>,
        max_ctx: u64,
        max_chunks: u64,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        note: &mut impl FnMut(&CompiledRecipe),
    ) -> Result<(), String> {
        for key in lane_recipe_keys(
            &plan.specs.family,
            plan.specs.n,
            max_chunks,
            plan.specs.sampled,
            true,
        ) {
            let what = plan.specs.family.name(sc, &key);
            let r = plan
                .specs
                .family
                .graph(dims, sc, max_ctx, &key)?
                .compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile batched step {what}: {e}"))?;
            note(&r);
        }
        Ok(())
    }

    pub fn deferred_steps(&self, max_chunks: u64) -> Vec<crate::engine::DecodeRecipe> {
        if self.fresh {
            return Vec::new();
        }
        lane_recipe_keys(&self.family, self.n, max_chunks, self.sampled, true)
            .into_iter()
            .filter(|key| !self.recipes.contains_key(key))
            .map(|k| {
                if k.t == 1 && k.kd == 0 {
                    crate::engine::DecodeRecipe::Lane(vec![1; k.b as usize], k.nch, k.sampled)
                } else {
                    crate::engine::DecodeRecipe::GemmaLane {
                        b: k.b,
                        t: k.t,
                        kd: k.kd,
                        nch: k.nch,
                        sampled: k.sampled,
                    }
                }
            })
            .collect()
    }
}

fn swap_sp_addrs(
    active_step_act: &mut BTreeMap<String, u64>,
    next_sp: BTreeMap<String, u64>,
) -> BTreeMap<String, u64> {
    let mut parked = BTreeMap::new();
    for (name, next_addr) in next_sp {
        if let Some(eng_addr) = active_step_act.get_mut(&name) {
            parked.insert(name, *eng_addr);
            *eng_addr = next_addr;
        }
    }
    parked
}

/// Swaps `lane`'s KV caches, sliding rings, prefill launch cache, and speculative step buffers
/// into `eng`.
pub(super) fn activate(eng: &mut Gemma4Engine, lane: usize) {
    let Some(mut rt) = eng.lanes.take() else {
        return;
    };
    if rt.active != lane {
        let cur = rt.active;
        std::mem::swap(&mut eng.kv_addr, &mut rt.bufs[cur].kv_addr);
        std::mem::swap(&mut eng.kv_addr, &mut rt.bufs[lane].kv_addr);
        std::mem::swap(&mut eng.pf_prepared, &mut rt.bufs[cur].pf_prepared);
        std::mem::swap(&mut eng.pf_prepared, &mut rt.bufs[lane].pf_prepared);
        // The active lane's `bufs[cur].sp_addr` is an empty placeholder while its addresses live
        // in `eng.step_act_addr`; swap directly into `parked` instead of iterating an empty map.
        debug_assert!(rt.bufs[cur].sp_addr.is_empty());
        let next_sp = std::mem::take(&mut rt.bufs[lane].sp_addr);
        rt.bufs[cur].sp_addr = swap_sp_addrs(&mut eng.step_act_addr, next_sp);
        rt.active = lane;
    }
    eng.lanes = Some(rt);
}

pub(crate) struct Run {
    id: u64,
    params: GenParams,
    cancel: Arc<AtomicBool>,
    out: Box<dyn FnMut(LaneOut) + Send>,
    has_images: bool,
    prompt_len: u64,
    budget: SequenceBudget,
    eos: Vec<i32>,
    cursor: u64,
    cur_tok: i32,
    parity: usize,
    sampled: bool,
    generated: Vec<i32>,
    stopped_by_eos: bool,
    stopped_by_cancel: bool,
    ttft_ms: f64,
    prefill_tok_s: f64,
    t_decode: Option<Instant>,
    steps: u64,
    drafted: u64,
    accepted: u64,
    /// The decode launches reported to the request so far (`LaneOut::Step`).
    lane_steps: crate::engine::LaneSteps,
    /// `--circuit-breaker`: the request's watcher (its loop detector, the host's logits rows of
    /// its prefill and the NIC watchdog's scans of the lane's rows). A request it ends stops as
    /// a cancelled one does and fails with its reason.
    breaker: Option<Arc<crate::circuit_breaker::Breaker>>,
    /// Penalties, `logit_bias`, a grammar: the request's own pick from its kept rows (it runs
    /// batched `K = 0` steps).
    pick: Option<graph_shared::LanePick>,
}

impl Run {
    graph_shared::lane_run_common!(emit);

    fn done(&self) -> bool {
        run_done(
            self.stopped_by_eos,
            self.stopped_by_cancel,
            self.budget.remaining(),
        )
    }

    fn advance(&mut self, emitted: u64, rows: u64) {
        // the launch before this one is reported first (one `Step` per launch)
        self.report_steps();
        self.cursor = crate::verified::ln_lane_cursor_next(self.cursor, emitted, rows);
        self.parity = crate::verified::ln_lane_parity_next(self.parity as u64) as usize;
        self.steps += 1;
    }

}

/// Every lane's decode launches handed over since the last report (`Run::report_steps`).
fn report_steps(runs: &mut [Option<Run>]) {
    for run in runs.iter_mut().flatten() {
        run.report_steps();
    }
}

fn view(rt: &G4LaneRt, runs: &[Option<Run>], pre: &[Option<Prefilling>]) -> Vec<LaneView> {
    graph_shared::lane_views(&rt.table, rt.n, |i| {
        // (a lane whose prompt is being prefilled holds its run in `pre`)
        let r = runs[i]
            .as_ref()
            .or_else(|| pre.get(i).and_then(Option::as_ref).map(|p| &p.run));
        r.map(|r| graph_shared::LaneJobView {
            id: r.id,
            prompt_tokens: r.prompt_len,
            generated: r.generated.len() as u64,
            reused: 0,
        })
    })
}

fn publish(eng: &Gemma4Engine, feed: &mut dyn LaneFeed, runs: &[Option<Run>], pre: &[Option<Prefilling>]) {
    let v = view(eng.lanes.as_ref().expect("lanes"), runs, pre);
    eng.live.lane_view(&v);
    feed.lanes(&v);
}

fn live_alone(eng: &Gemma4Engine) -> bool {
    eng.lanes.as_ref().is_none_or(|rt| rt.table.busy() <= 1)
}

fn done_event(report: Result<GenReport, String>, eng: &Gemma4Engine, has_images: bool) -> LaneOut {
    LaneOut::Done(Box::new(LaneDone {
        report,
        vision: if has_images {
            eng.last_vision_report()
        } else {
            None
        },
        prefix: None,
        host_tier: None,
    }))
}

fn dev_sample_params(params: &GenParams, vocab: u64) -> DevSampleParams {
    SampleParams {
        temperature: params.temperature,
        top_k: params.top_k,
        top_p: params.top_p,
        min_p: params.min_p,
        seed: params.seed,
        coupled: true,
        draft_trunc: true,
    }
    .to_dev(vocab)
}

/// A lane's request while its prompt is prefilled, tile by tile (the lane is in its prefill
/// state): its run as `begin_lane` set it up, its media, and where the prefill stands.
pub(crate) struct Prefilling {
    run: Run,
    prompt: Vec<i32>,
    /// The request's images and audio clips (an exclusive request), encoded in its first slice.
    media: Vec<(MediaItem, u64)>,
    st: G4Prefill,
}

/// Admits `job` into the free lane `lane`: checks it, writes its sampler parameters and begins
/// its taps and steering. No prompt tile runs yet. `Ok(None)`: the request already ended (its
/// `Done` is sent).
fn begin_lane(eng: &mut Gemma4Engine, lane: usize, job: LaneJob) -> Result<Option<Prefilling>, String> {
    let has_images = job.images.as_ref().is_some_and(|v| !v.is_empty());
    let has_media = has_images || job.audio.as_ref().is_some_and(|v| !v.is_empty());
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
    out(LaneOut::Started { lane, steps: true });
    if prompt.is_empty() {
        out(done_event(
            Err("prompt must contain at least 1 token".into()),
            eng,
            false,
        ));
        return Ok(None);
    }
    let budget = match SequenceBudget::admit(prompt.len() as u64, Some(params.max_new), eng.max_ctx) {
        Ok(b) => b,
        Err(e) => {
            out(done_event(
                Err(format!("SequenceBudget rejected prompt/max_new: {e:?}")),
                eng,
                false,
            ));
            return Ok(None);
        }
    };
    let sampled = params.temperature > 0.0;
    let can_sample = eng.lanes.as_ref().is_some_and(|rt| rt.sampled);
    if !crate::verified::sampling_request_admitted(can_sample, sampled) {
        out(done_event(
            Err("a sampled request in a lane needs the on-card sampler, which this model or kernel directory lacks".into()),
            eng,
            false,
        ));
        return Ok(None);
    }
    if let Some(why) = crate::engine::option_support::lane_refusal(&params) {
        out(done_event(Err(why.into()), eng, false));
        return Ok(None);
    }
    // A batched step runs every slot with the engine's drafter or none (no per-request opt-out),
    // so a request that opted out of speculation (`gaudium_method: "0"`) can not be served in a
    // lane of a speculative engine (the server refuses it first: `engine::spec_off_per_request`).
    if !crate::verified::spec_off_admitted(
        eng.specrt.is_some() && eng.spec_on,
        false,
        params.non_speculative,
    ) {
        out(done_event(
            Err("a request without speculation can not run in a lane of a Gemma 4 engine loaded with a drafter: serve the model without --parallel to use it".into()),
            eng,
            false,
        ));
        return Ok(None);
    }
    if let Some(&bad) = prompt.iter().find(|&&id| id < 0 || (id as u64) >= eng.spec.vocab) {
        out(done_event(
            Err(format!("prompt token id {bad} is outside the vocabulary (0..{})", eng.spec.vocab)),
            eng,
            false,
        ));
        return Ok(None);
    }
    if let Err(e) = eng.set_request_images(images.unwrap_or_default()) {
        out(done_event(Err(e), eng, false));
        return Ok(None);
    }
    if let Err(e) = eng.set_request_audio(audio.unwrap_or_default()) {
        let _ = eng.set_request_images(Vec::new());
        out(done_event(Err(e), eng, false));
        return Ok(None);
    }
    // `--circuit-breaker`: the request's watcher (from here on, a failure is its fault event:
    // `fail_start`), also the engine's during its prefill (the host's read of its first logits
    // row). A request refused above never had one.
    let breaker = crate::circuit_breaker::Breaker::begin();
    // Neighbouring requests can switch the batch to the sampled graph at any step.
    // TODO(rusty-bends-overhaul): every slot has its own request's parameters before
    // the first launch, including F_GREEDY when reusing a previously sampled slot.
    if can_sample {
        let d = dev_sample_params(&params, eng.spec.vocab);
        let (af, ai) = eng.lanes.as_ref().expect("lanes").samp_bufs[lane];
        let buf = eng.stage_io.as_mut_slice();
        for (i, v) in d.f.iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in d.i.iter().enumerate() {
            buf[64 + i * 4..64 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        if let Err(e) = eng
            .dev
            .copy_h2d_pinned_batch_sync(&eng.stage_io, &[(0, 32, af), (64, 32, ai)])
        {
            let _ = eng.set_request_images(Vec::new());
            let _ = eng.set_request_audio(Vec::new());
            let msg = format!("write lane sampler parameters H2D: {e}");
            fail_start(eng, lane, breaker.as_deref(), &msg);
            out(done_event(Err(msg.clone()), eng, false));
            return Err(msg);
        }
    }

    let mut eos = eng.eos_ids.clone();
    for &tok in &params.extra_eos_ids {
        if !eos.contains(&tok) {
            eos.push(tok);
        }
    }
    let wprec = eng.precision_label();
    let label = if let Some(rt) = eng.specrt.as_ref().filter(|_| eng.spec_on) {
        rt.method_label(eng.dims.fp8, params.temperature)
    } else if sampled {
        format!("K=0 {wprec} T={:.2}", params.temperature)
    } else {
        format!("K=0 {wprec} greedy")
    };
    let running = eng.lanes.as_ref().map_or(1, |rt| rt.table.busy() as usize);
    eng.live.begin_lane(lane, prompt.len() as u64, &label, running);

    eng.breaker = breaker.clone();
    // step taps: every request tells them its lane's prompt before the prefill writes the lane's
    // caches, also one that asks for no readout
    if let Err(e) = ins_rt::begin_request_on(eng, lane, &prompt, params.insight.clone(), params.steer_ask(), breaker.clone()) {
        fail_start(eng, lane, breaker.as_deref(), &e);
        let _ = eng.set_request_images(Vec::new());
        let _ = eng.set_request_audio(Vec::new());
        if live_alone(eng) {
            eng.live.end_request();
        }
        out(done_event(Err(e), eng, false));
        return Ok(None);
    }
    // steering: the lane's control and the dose its prefill starts with (no launch is queued:
    // the lanes' queued step was landed before this request was taken)
    if let Err(e) = eng.steer_begin(&prompt, has_media, params.steer.clone()) {
        fail_start(eng, lane, breaker.as_deref(), &e);
        let _ = eng.set_request_images(Vec::new());
        let _ = eng.set_request_audio(Vec::new());
        if live_alone(eng) {
            eng.live.end_request();
        }
        out(done_event(Err(e), eng, false));
        return Ok(None);
    }
    let media = match eng.begin_media(&prompt) {
        Ok(m) => m,
        Err(e) => {
            fail_start(eng, lane, breaker.as_deref(), &e);
            if live_alone(eng) {
                eng.live.end_request();
            }
            out(done_event(Err(e), eng, false));
            return Ok(None);
        }
    };
    // (each prefill slice gives the engine the lane's breaker again)
    eng.breaker = None;
    let st = eng.prefill_begin(Instant::now());
    let pick = graph_shared::LanePick::new(&params, prompt.len());
    let run = Run {
        id,
        params,
        cancel,
        out,
        has_images,
        prompt_len: prompt.len() as u64,
        budget,
        eos,
        cursor: prompt.len() as u64,
        cur_tok: 0,
        parity: 0,
        sampled,
        generated: Vec::new(),
        stopped_by_eos: false,
        stopped_by_cancel: false,
        ttft_ms: 0.0,
        prefill_tok_s: 0.0,
        t_decode: None,
        steps: 0,
        drafted: 0,
        accepted: 0,
        lane_steps: crate::engine::LaneSteps::default(),
        breaker,
        pick,
    };
    Ok(Some(Prefilling {
        run,
        prompt,
        media,
        st,
    }))
}

/// Lane `lane`'s next prefill slice: one tile (a request with media: its media and its whole
/// prompt), and after the prompt's last tile the readout of its last row. A request cancelled
/// since the slice before runs no tile. Each tile is synchronised: nothing is in flight after a
/// slice; a failed one drains the streams.
fn prefill_slice(eng: &mut Gemma4Engine, lane: usize, p: &mut Prefilling) -> Result<Slice<G4PrefillOut>, String> {
    activate(eng, lane);
    let is_cancelled =
        || p.run.cancel.load(Ordering::Relaxed) || p.run.breaker.as_ref().is_some_and(|b| b.ended());
    let cancelled = || G4PrefillOut::Cancelled {
        ttft_ms: p.st.t_prefill.elapsed().as_secs_f64() * 1000.0,
    };
    if is_cancelled() {
        return Ok(Slice::Ready(cancelled()));
    }
    eng.live.select_prefill_lane(lane);
    // (the engine's breaker during the prefill: the host's read of its first logits row)
    eng.breaker = p.run.breaker.clone();
    let res = (|| {
        if !p.media.is_empty() {
            let media = std::mem::take(&mut p.media);
            if !eng.prefill_media(&mut p.st, &p.prompt, &media, &is_cancelled)? {
                return Ok(Slice::Ready(G4PrefillOut::Cancelled {
                    ttft_ms: p.st.t_prefill.elapsed().as_secs_f64() * 1000.0,
                }));
            }
        } else if p.st.tiles_left(p.prompt.len()) > 0 {
            eng.prefill_run_tile(&mut p.st, &p.prompt)?;
        }
        if p.st.tiles_left(p.prompt.len()) > 0 {
            return Ok(Slice::More);
        }
        eng.prefill_readout(&mut p.st, &p.prompt, &p.run.params).map(Slice::Ready)
    })();
    eng.breaker = None;
    if res.is_err() {
        let _ = eng.dev.sync_all();
    }
    res
}

/// After lane `lane`'s last prefill slice: its first token and, for a speculative lane, its
/// first block staged. `Ok(None)`: the request already ended (its `Done` is sent).
fn finish_prefill(eng: &mut Gemma4Engine, lane: usize, p: Prefilling, out: G4PrefillOut) -> Result<Option<Run>, String> {
    activate(eng, lane);
    if let Some(v) = eng.vision.as_mut() {
        v.req = None;
    }
    let mut run = p.run;
    match out {
        G4PrefillOut::Cancelled { ttft_ms } => {
            run.stopped_by_cancel = true;
            run.ttft_ms = ttft_ms;
            Ok(Some(run))
        }
        G4PrefillOut::Done {
            mut first_tok,
            h_addr,
            ttft_ms,
            prefill_tok_s,
        } => {
            run.ttft_ms = ttft_ms;
            run.prefill_tok_s = prefill_tok_s;
            run.t_decode = Some(Instant::now());
            run.observe_cancel();
            if run.budget.remaining() > 0 && !run.stopped_by_cancel {
                eng.live.lane_first(ttft_ms);
                let logits = eng.pf_scratch["logits"];
                let taken = match run.pick.as_mut() {
                    Some(pick) => {
                        let (vocab, sp) = (eng.spec.vocab, dev_sample_params(&run.params, eng.spec.vocab));
                        pick.take(&eng.dev, &mut eng.stage_io, &run.params, logits, vocab, 0.0, &sp, run.prompt_len - 1)
                    }
                    None => eng.push_logprob(logits, &run.params, first_tok).map(|()| Some(first_tok)),
                };
                match taken {
                    Err(e) => {
                        let _ = eng.dev.sync_all();
                        fail_start(eng, lane, run.breaker.as_deref(), &e);
                        if live_alone(eng) {
                            eng.live.end_request();
                        }
                        (run.out)(done_event(Err(e.clone()), eng, false));
                        return Err(e);
                    }
                    Ok(Some(tok)) => {
                        first_tok = tok;
                        run.emit(tok);
                    }
                    // the request's pick failed: it ends with the reason (`end_lane`)
                    Ok(None) => run.stopped_by_cancel = true,
                }
            }
            let spec_active = eng.specrt.is_some() && eng.spec_on;
            let lane_kd = eng.lanes.as_ref().expect("lanes").family.spec_rows().1;
            if !run.done()
                && spec_active
                && lane_kd > 0
                && draft_rope_len(eng, lane_kd).is_some_and(|rope_len| {
                    crate::verified::g4l_spec_step_fits(
                        run.cursor,
                        lane_kd + 1,
                        eng.max_ctx,
                        rope_len,
                    )
                })
            {
                let bucket = step_bucket((run.cursor + lane_kd + 1).div_ceil(G4_CHUNK), eng.max_chunks);
                if let Err(e) =
                    spec::stage_block_for_lane(eng, first_tok, run.cursor, lane_kd, bucket, h_addr)
                {
                    let _ = eng.dev.sync_all();
                    fail_start(eng, lane, run.breaker.as_deref(), &e);
                    if live_alone(eng) {
                        eng.live.end_request();
                    }
                    (run.out)(done_event(Err(e.clone()), eng, false));
                    return Err(e);
                }
            }
            Ok(Some(run))
        }
    }
}

impl SlicedLanes for Gemma4Engine {
    type Pre = Prefilling;
    type Ready = G4PrefillOut;
    type Run = Run;

    fn lane_table(&self) -> &LaneTable {
        &self.lanes.as_ref().expect("lanes").table
    }

    fn lane_table_mut(&mut self) -> &mut LaneTable {
        &mut self.lanes.as_mut().expect("lanes").table
    }

    fn tiles_left(p: &Prefilling) -> u64 {
        // (the media path runs a whole prompt in one slice)
        if !p.media.is_empty() {
            return 1;
        }
        p.st.tiles_left(p.prompt.len())
    }

    fn prefill_slice(&mut self, lane: usize, p: &mut Prefilling) -> Result<Slice<G4PrefillOut>, String> {
        prefill_slice(self, lane, p)
    }

    fn finish_prefill(&mut self, lane: usize, p: Prefilling, out: G4PrefillOut) -> Result<Option<Run>, String> {
        finish_prefill(self, lane, p, out)
    }

    fn fail_prefill(&mut self, lane: usize, p: Prefilling, e: String) -> Result<Option<Run>, String> {
        activate(self, lane);
        if let Some(v) = self.vision.as_mut() {
            v.req = None;
        }
        let mut run = p.run;
        let _ = self.dev.sync_all();
        fail_start(self, lane, run.breaker.as_deref(), &e);
        if live_alone(self) {
            self.live.end_request();
        }
        (run.out)(done_event(Err(e), self, false));
        Ok(None)
    }

    fn drain_prefill(&mut self) -> Result<(), String> {
        // (every tile is synchronised: nothing is in flight)
        Ok(())
    }

    fn run_done(run: &Run) -> bool {
        run.done()
    }
}

/// A lane request that fails after its breaker began and before it decodes: the failure is the
/// breaker's fault event (as a failure during its decode is, in `end_lane`), the engine forgets
/// the breaker, and the taps' request on `lane` ends (also when it never began).
fn fail_start(eng: &mut Gemma4Engine, lane: usize, breaker: Option<&crate::circuit_breaker::Breaker>, e: &str) {
    if let Some(b) = breaker {
        b.fault(e);
    }
    eng.breaker = None;
    let _ = ins_rt::end_request_on(eng, lane);
}

fn end_lane(eng: &mut Gemma4Engine, lane: usize, mut run: Run) {
    activate(eng, lane);
    // a request its circuit breaker ended fails with the breaker's reason, one whose step taps
    // fail at its end (a `--tap-capture` write) with theirs
    let taps = ins_rt::end_request_on(eng, lane);
    let failed = if run.broken() {
        Some(run.breaker.as_ref().and_then(|b| b.why()).unwrap_or_else(|| "circuit breaker".into()))
    } else if let Some(e) = run.pick.as_ref().and_then(|p| p.failed()) {
        Some(e.to_string())
    } else {
        taps.err()
    };
    if let Some(e) = failed {
        if let Some(b) = run.breaker.as_ref().filter(|b| !b.ended()) {
            b.fault(&e);
        }
        if live_alone(eng) {
            eng.live.end_request();
        }
        run.report_steps();
        let ev = done_event(Err(e), eng, run.has_images);
        (run.out)(ev);
        return;
    }
    let decode_ms = run
        .t_decode
        .map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
    let wprec = eng.precision_label();
    let n_dec = run.generated.len().saturating_sub(1) as u64;
    let rates = graph_shared::step_rates(n_dec, run.steps, decode_ms);
    let method = match (eng.lanes.as_ref().map(|rt| &rt.family), run.sampled) {
        (Some(G4LaneFamily::Spec { drafter_label, lane_kd, .. }), true) if eng.spec_on => format!(
            "{drafter_label} K={lane_kd} {wprec} T={:.2}",
            run.params.temperature
        ),
        (Some(G4LaneFamily::Spec { drafter_label, lane_kd, .. }), false) if eng.spec_on => {
            format!("{drafter_label} K={lane_kd} {wprec} greedy")
        }
        (_, true) => format!("K=0 {wprec} T={:.2}", run.params.temperature),
        (_, false) => format!("K=0 {wprec} greedy"),
    };
    let report = GenReport {
        prompt_tokens: run.prompt_len as usize,
        generated_tokens: std::mem::take(&mut run.generated),
        ttft_ms: run.ttft_ms,
        prefill_tok_s: run.prefill_tok_s,
        decode_ms,
        decode_tok_s: rates.decode_tok_s,
        ms_per_step: rates.ms_per_step,
        stopped_by_eos: run.stopped_by_eos,
        stopped_by_cancel: run.stopped_by_cancel,
        launches: run.steps,
        tokens_per_launch: rates.tokens_per_launch,
        drafted: run.drafted,
        draft_accepted: run.accepted,
        method,
        ..GenReport::default()
    };
    if live_alone(eng) {
        eng.live.end_request();
    }
    run.report_steps();
    let ev = done_event(Ok(report), eng, run.has_images);
    (run.out)(ev);
}

fn ensure_recipe(eng: &mut Gemma4Engine, key: &G4StepKey) -> Result<(), String> {
    if eng
        .lanes
        .as_ref()
        .is_some_and(|rt| rt.recipes.contains_key(key))
    {
        return Ok(());
    }
    let sc_opt = eng.specrt.as_ref().map(|rt| rt.cfg());
    let gb = eng
        .lanes
        .as_ref()
        .expect("lanes")
        .family
        .graph(&eng.dims, sc_opt, eng.max_ctx, key)?;
    let what = eng.lanes.as_ref().expect("lanes").family.name(sc_opt, key);
    let mut recipe = gb
        .compile(Arc::clone(eng.dev.api()), &eng.cache, &eng.driver_version)
        .map_err(|e| format!("compile {what}: {e}"))?;
    recipe
        .bind_shared_workspace(&eng.dev)
        .map_err(|e| format!("bind {what} ws: {e}"))?;
    eng.lanes
        .as_mut()
        .expect("lanes")
        .recipes
        .insert(*key, recipe);
    Ok(())
}

fn prepare_launch(
    eng: &mut Gemma4Engine,
    key: &G4StepKey,
    lanes: &[usize],
    parities: &[usize],
    tap_slot: u64,
) -> Result<(), String> {
    let lk: G4LaunchKey = (*key, lanes.to_vec(), parities.to_vec(), tap_slot);
    let rt = eng.lanes.as_ref().expect("lanes");
    if rt.launches.contains_key(&lk) {
        return Ok(());
    }
    let is_spec = !(key.t == 1 && key.kd == 0);
    let mut pool = rt.base.clone();
    if !is_spec {
        pool.insert("ids".into(), rt.io_ids);
        pool.insert("tokens".into(), rt.io_tokens);
    }
    for (j, (&lane, &p)) in lanes.iter().zip(parities).enumerate() {
        let sp = slot_pfx(j as u64);
        let q = crate::verified::ln_lane_parity_next(p as u64) as usize;
        pool.insert(format!("{sp}samp_f"), rt.samp_bufs[lane].0);
        pool.insert(format!("{sp}samp_i"), rt.samp_bufs[lane].1);
        // steering: the slot's rows are projected with its lane's dose
        if let Some(cell) = eng.steer.as_ref().and_then(|s| s.cell(lane)) {
            pool.insert(format!("{sp}{}", steer_rt::STEER_DOSE), cell);
        }
        let kv = if rt.active == lane {
            &eng.kv_addr
        } else {
            &rt.bufs[lane].kv_addr
        };
        for (name, &(addr, _)) in kv {
            pool.insert(format!("{sp}{name}"), addr);
        }
        if is_spec {
            let own = |name: &str| -> u64 {
                if rt.active == lane {
                    eng.step_act_addr[name]
                } else {
                    rt.bufs[lane].sp_addr[name]
                }
            };
            pool.insert(format!("{sp}ids"), own(&format!("sp_ids{p}")));
            pool.insert(format!("{sp}next_ids"), own(&format!("sp_ids{q}")));
            pool.insert(format!("{sp}cursor"), own(&format!("sp_cur{p}")));
            pool.insert(format!("{sp}cursor_out"), own(&format!("sp_cur{q}")));
            pool.insert(format!("{sp}emitted"), own(&format!("sp_emit{p}")));
        } else {
            pool.insert(format!("{sp}cursor"), rt.io_cursor[lane]);
        }
    }
    // step taps: the launch writes buffer `tap_slot` of the tapped tensors
    crate::engine::insight::bind_slot(&rt.tap_tensors, &rt.base, tap_slot, &mut pool);
    let recipe = &rt.recipes[key];
    let exact = select_exact_bindings(recipe, &pool)?;
    let prepared = recipe
        .prepare_launch(&exact)
        .map_err(|e| format!("prepare {}: {e}", recipe.name))?;
    let rt = eng.lanes.as_mut().expect("lanes");
    // (with taps every launch exists once per buffer of the tapped tensors)
    let cap = LAUNCH_CACHE * if rt.tap_tensors.is_empty() { 1 } else { crate::engine::insight::tap_slots() as usize };
    if rt.launches.len() >= cap {
        rt.launches.clear();
    }
    rt.launches.insert(lk, prepared);
    Ok(())
}

/// Logprobs: slot `slot` of the `b`-slot batched `K = 0` step just synchronised gave `tok` to
/// `run` (nothing is read when the request does not ask).
fn k0_logprob(eng: &mut Gemma4Engine, run: &Run, slot: usize, b: usize, tok: i32) -> Result<(), String> {
    let Some(tap) = run.params.logprobs.as_ref() else {
        return Ok(());
    };
    let base = eng.lanes.as_ref().expect("lanes").base.get("logits").copied();
    let base = base.ok_or("batched step: the lanes have no kept logits rows")?;
    let sp = dev_sample_params(&run.params, eng.spec.vocab);
    let vocab = eng.spec.vocab;
    // (the head graph soft-capped the rows)
    graph_shared::push_lane_logprob(&eng.dev, &mut eng.stage_io, Some(tap), base, (slot as u64, b as u64), (vocab, vocab), 0.0, &sp, tok)
}

/// Slot `slot` of the `b`-slot batched `K = 0` step just synchronised (input position `pos`)
/// gave `tok` to `run`: the token the request takes. A request with its own pick takes that, from
/// the slot's kept row (`None`: the pick failed, and the request stops); another takes `tok`,
/// with its logprobs when it asks.
fn k0_take(eng: &mut Gemma4Engine, run: &mut Run, slot: usize, b: usize, pos: u64, tok: i32) -> Result<Option<i32>, String> {
    let Some(pick) = run.pick.as_mut() else {
        k0_logprob(eng, run, slot, b, tok)?;
        return Ok(Some(tok));
    };
    let base = eng.lanes.as_ref().expect("lanes").base.get("logits").copied();
    let base = base.ok_or("batched step: the lanes have no kept logits rows")?;
    let vocab = eng.spec.vocab;
    let addr = graph_shared::lane_row_addr(base, slot as u64, b as u64, vocab, vocab)?;
    let sp = dev_sample_params(&run.params, vocab);
    // (the head graph soft-capped the rows)
    let got = pick.take(&eng.dev, &mut eng.stage_io, &run.params, addr, vocab, 0.0, &sp, pos)?;
    if got.is_none() {
        run.stopped_by_cancel = true;
    }
    Ok(got)
}

fn k0_step(
    eng: &mut Gemma4Engine,
    lanes: &[usize],
    runs: &[Option<Run>],
    sampled: bool,
) -> Result<(Vec<i32>, ins_rt::Launch), String> {
    let b = lanes.len() as u64;
    let slots: Vec<(u64, u64)> = lanes
        .iter()
        .map(|&l| (runs[l].as_ref().expect("decoding lane").cursor, 1))
        .collect();
    let nch = step_chunks(batch_chunks(&slots, G4_CHUNK), eng.max_chunks);
    for (j, &(c, r)) in slots.iter().enumerate() {
        if !slot_fits(c, r, nch, G4_CHUNK, eng.max_chunks) {
            return Err(format!(
                "gemma4 batched K=0 step: slot {j} (lane {}, rows to {}) does not fit {nch} chunks of {} max chunks",
                lanes[j],
                c + r,
                eng.max_chunks
            ));
        }
    }
    let key = G4StepKey {
        b,
        t: 1,
        kd: 0,
        nch,
        sampled,
    };
    ensure_recipe(eng, &key)?;
    let parities: Vec<usize> = lanes
        .iter()
        .map(|&l| runs[l].as_ref().expect("decoding lane").parity)
        .collect();
    let tl = ins_rt::launch_lanes(eng);
    prepare_launch(eng, &key, lanes, &parities, tl.slot)?;

    let (io_ids, io_tokens, io_cursor) = {
        let rt = eng.lanes.as_ref().expect("lanes");
        (rt.io_ids, rt.io_tokens, rt.io_cursor.clone())
    };
    let mut copies = vec![(0usize, 4 * lanes.len(), io_ids)];
    {
        let last = stage_cursor(b, b.saturating_sub(1)) as usize + 4;
        if last > eng.stage_io.len() {
            return Err(format!(
                "gemma4 batched step: {b} slots need {last} staging bytes, stage_io has {}",
                eng.stage_io.len()
            ));
        }
        let buf = eng.stage_io.as_mut_slice();
        for (j, &l) in lanes.iter().enumerate() {
            let r = runs[l].as_ref().expect("decoding lane");
            buf[4 * j..4 * j + 4].copy_from_slice(&r.cur_tok.to_le_bytes());
            let off = stage_cursor(b, j as u64) as usize;
            buf[off..off + 4].copy_from_slice(&(r.cursor as i32).to_le_bytes());
            copies.push((off, 4, io_cursor[l]));
        }
    }
    eng.dev
        .copy_h2d_pinned_batch_sync(&eng.stage_io, &copies)
        .map_err(|e| format!("write batched step inputs H2D: {e}"))?;

    let lk = (key, lanes.to_vec(), parities, tl.slot);
    // the live record's mark of this launch, with its byte model (report-only)
    eng.live
        .launch_begin_with(lane_traffic_key(&key), || lane_traffic(eng, &key));
    {
        let rt = eng.lanes.as_mut().expect("lanes");
        rt.launched += 1;
        rt.recipes[&key]
            .launch_prepared(&eng.dev, &rt.launches[&lk])
            .map_err(|e| format!("launch {}: {e}", batched_step_name(b, nch, sampled)))?;
    }
    eng.live.launch_submitted();
    eng.sync_compute("gemma4 batched K=0 step")?;
    eng.dev
        .copy_d2h_pinned_sync(io_tokens, &mut eng.stage_io, 4 * lanes.len())
        .map_err(|e| format!("read batched step tokens D2H: {e}"))?;
    let raw = &eng.stage_io.as_slice()[..4 * lanes.len()];
    let toks: Vec<i32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    // (step taps: reported once the lanes have taken the tokens, `taps_after`)
    Ok((toks, tl))
}

/// Step taps: what each lane of a launch had before the lanes take the launch's tokens
/// (`ins_rt::Handing`), for the report after (`taps_after`); `None` for a lane whose request has
/// ended or that reads nothing.
type TapsBefore = Vec<Option<ins_rt::Handing>>;

fn taps_before(eng: &Gemma4Engine, runs: &[Option<Run>], lanes: &[usize]) -> TapsBefore {
    if eng.insight.is_none() {
        return Vec::new();
    }
    lanes
        .iter()
        .map(|&lane| {
            runs[lane]
                .as_ref()
                .filter(|r| !r.done() && ins_rt::reads(eng, lane))
                .map(|r| ins_rt::Handing { cursor: r.cursor, tok: r.cur_tok, had: r.generated.len() })
        })
        .collect()
}

/// Step taps: reports launch `tl` of `lanes` (slots of `trows` rows; slot `j` emitted `em[j]`)
/// once the lanes have taken its tokens. A lane's readouts are those of the tokens it handed
/// over (`chain_out` with the lane's own count): none past its budget, after its end-of-text
/// token, or where its circuit breaker stopped it.
fn taps_after(
    eng: &mut Gemma4Engine,
    runs: &[Option<Run>],
    lanes: &[usize],
    trows: u64,
    tl: ins_rt::Launch,
    before: &TapsBefore,
    em: &[Vec<i32>],
) -> Result<(), String> {
    if eng.insight.is_none() {
        return Ok(());
    }
    let slots: Vec<ins_rt::SlotStep> = lanes
        .iter()
        .zip(before)
        .zip(em)
        .map(|((&lane, b), e)| {
            let out = b.and_then(|h| h.out(runs[lane].as_ref().map_or(h.had, |r| r.generated.len()), e));
            ins_rt::SlotStep { lane, trows, out }
        })
        .collect();
    ins_rt::step_slots(eng, ins_rt::Path::Batched, tl, &slots)
}

fn draft_rope_len_for(
    drafter: crate::verified::G4LaneDrafter,
    max_ctx: u64,
    kd: u64,
) -> Option<u64> {
    crate::verified::g4l_draft_rope_limit(drafter, max_ctx, spec::dflash::ROPE_PAD, kd)
}

fn draft_rope_len(eng: &Gemma4Engine, kd: u64) -> Option<u64> {
    let drafter = match eng.specrt.as_ref() {
        Some(rt) if rt.cfg().reads_prompt_rows() => crate::verified::G4LaneDrafter::G4LdDFlash,
        Some(_) => crate::verified::G4LaneDrafter::G4LdAssist,
        None => crate::verified::G4LaneDrafter::G4LdNone,
    };
    draft_rope_len_for(drafter, eng.max_ctx, kd)
}

struct G4LaneLaunch {
    lanes: Vec<usize>,
    parities: Vec<usize>,
    /// Step taps: the launch's buffer of the tapped tensors.
    tl: ins_rt::Launch,
    t: u64,
    /// The batched step recipe it runs.
    key: G4StepKey,
    event: usize,
}

/// The live record's traffic-cache key of batched step `key`.
fn lane_traffic_key(key: &G4StepKey) -> u64 {
    crate::live_report::lane_key(&("gemma4", key.b, key.t, key.kd, key.nch, key.sampled))
}

/// The byte model of one launch of batched step `key`, from the graph description its recipe is
/// compiled from (`ensure_recipe`; no compile, no device). Report-only: it feeds the live
/// record's HBM flow and step split, and is built once per key.
fn lane_traffic(eng: &Gemma4Engine, key: &G4StepKey) -> crate::live_profile::Traffic {
    let sc_opt = eng.specrt.as_ref().map(|rt| rt.cfg());
    eng.lanes
        .as_ref()
        .and_then(|rt| rt.family.graph(&eng.dims, sc_opt, eng.max_ctx, key).ok())
        .map(|gb| super::readout::lane_step(&gb, &vec![key.t; key.b as usize], key.nch))
        .unwrap_or_default()
}

fn spec_launch(
    eng: &mut Gemma4Engine,
    lanes: &[usize],
    cursors: &[u64],
    parities: &[usize],
    t: u64,
    kd: u64,
    sampled: bool,
) -> Result<G4LaneLaunch, String> {
    let Some(rope_len) = draft_rope_len(eng, kd) else {
        return Err(format!(
            "gemma4 batched speculative step: draft RoPE limit overflows u64 for max_ctx={} draft_k={kd}",
            eng.max_ctx
        ));
    };
    let slots: Vec<(u64, u64)> = cursors.iter().map(|&c| (c, t)).collect();
    for (j, &(c, r)) in slots.iter().enumerate() {
        if !crate::verified::g4l_spec_step_fits(c, r, eng.max_ctx, rope_len) {
            return Err(format!(
                "gemma4 batched speculative step: slot {j} (lane {}, cursor={c}, verify_rows={r}, draft_k={kd}) violates context/RoPE bound max_ctx={} draft_rope_len={rope_len}",
                lanes[j], eng.max_ctx
            ));
        }
    }
    let nch = step_chunks(batch_chunks(&slots, G4_CHUNK), eng.max_chunks);
    for (j, &(c, r)) in slots.iter().enumerate() {
        if !slot_fits(c, r, nch, G4_CHUNK, eng.max_chunks) {
            return Err(format!(
                "gemma4 batched speculative step: slot {j} (lane {}, rows to {}) does not fit {nch} chunks of {}",
                lanes[j],
                c + r,
                eng.max_chunks
            ));
        }
    }
    let key = G4StepKey {
        b: lanes.len() as u64,
        t,
        kd,
        nch,
        sampled,
    };
    ensure_recipe(eng, &key)?;
    let tl = ins_rt::launch_lanes(eng);
    prepare_launch(eng, &key, lanes, parities, tl.slot)?;
    let lk = (key, lanes.to_vec(), parities.to_vec(), tl.slot);
    let rt = eng.lanes.as_mut().expect("lanes");
    rt.launched += 1;
    let event = rt.next_event;
    if let Some((ev, _)) = rt.events.get(event) {
        ev.record_compute(&eng.dev)
            .map_err(|e| format!("record lane step start event: {e}"))?;
    }
    rt.recipes[&key]
        .launch_prepared(&eng.dev, &rt.launches[&lk])
        .map_err(|e| format!("launch batched spec step: {e}"))?;
    if let Some((_, ev)) = rt.events.get(event) {
        ev.record_compute(&eng.dev)
            .map_err(|e| format!("record lane step end event: {e}"))?;
    }
    rt.next_event = (event + 1) % rt.events.len().max(1);
    Ok(G4LaneLaunch {
        lanes: lanes.to_vec(),
        parities: parities.to_vec(),
        tl,
        t,
        key,
        event,
    })
}

fn spec_collect(eng: &mut Gemma4Engine, l: &G4LaneLaunch) -> Result<Vec<Vec<i32>>, String> {
    {
        let rt = eng.lanes.as_ref().expect("lanes");
        match rt.events.get(l.event) {
            Some((_, ev)) => ev
                .synchronize()
                .map_err(|e| format!("wait gemma4 batched spec step: {e}"))?,
            None => eng.sync_compute("gemma4 batched spec step")?,
        }
    }
    let mut out = Vec::with_capacity(l.lanes.len());
    for (&lane, &p) in l.lanes.iter().zip(&l.parities) {
        let name = format!("sp_emit{p}");
        let addr = {
            let rt = eng.lanes.as_ref().expect("lanes");
            if rt.active == lane {
                eng.step_act_addr[&name]
            } else {
                rt.bufs[lane].sp_addr[&name]
            }
        };
        out.push(spec::read_lane_i32s(eng, addr, l.t as usize)?);
    }
    Ok(out)
}

/// Waits for launch `l`, reads every slot's emitted tokens (`spec_collect`), applies them to its
/// lanes (`apply_spec`; with `live_only`, only to the lanes whose requests go on) and then reports
/// to the step taps what each lane handed over (`taps_after`). A slot's accepted rows are its
/// first `n` (the chain's): row 0 read the lane's token at its cursor, row `i` the draft the step
/// accepted as its token `i - 1`.
fn land_spec(eng: &mut Gemma4Engine, runs: &mut [Option<Run>], l: &G4LaneLaunch, live_only: bool) -> Result<(), String> {
    let em = spec_collect(eng, l)?;
    let before = taps_before(eng, runs, &l.lanes);
    let landing = l
        .lanes
        .iter()
        .zip(&em)
        .filter(|(&lane, _)| !live_only || runs[lane].as_ref().is_some_and(|r| !r.done()))
        .map(|(&lane, e)| (lane, l.t, e.clone()))
        .collect();
    apply_spec(eng, runs, landing, &l.key)?;
    taps_after(eng, runs, &l.lanes, l.t, l.tl, &before, &em)
}

/// A batched speculative launch's results (`launched`: its step recipe), applied to its lanes
/// and reported to the live record.
fn apply_spec(
    eng: &mut Gemma4Engine,
    runs: &mut [Option<Run>],
    emitted: Vec<(usize, u64, Vec<i32>)>,
    launched: &G4StepKey,
) -> Result<(), String> {
    // the launch's totals over its lanes, for the live record (report-only)
    let (mut live_emitted, mut live_drafted, mut live_kept) = (0u64, 0u64, 0u64);
    let landed = !emitted.is_empty();
    for (lane, rows, em) in emitted {
        let run = runs[lane].as_mut().expect("decoding lane");
        let n_emit = em.iter().take_while(|&&v| v >= 0).count();
        if n_emit == 0 {
            return Err(format!(
                "lane {lane}: accept kernel emitted no token at cursor {} ({em:?})",
                run.cursor
            ));
        }
        run.advance(n_emit as u64, rows);
        let n_out = n_emit as u64;
        let (drafted, kept) = (
            crate::verified::ln_step_drafted(rows),
            crate::verified::ln_step_kept(rows, n_out),
        );
        run.drafted += drafted;
        run.accepted += kept;
        live_drafted += drafted;
        live_kept += kept;
        run.observe_cancel();
        for &tok in &em[..n_emit] {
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
    if landed {
        eng.live.step_with(
            live_emitted,
            live_drafted,
            live_kept,
            lane_traffic_key(launched),
            || lane_traffic(eng, launched),
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn spec_group_step(
    eng: &mut Gemma4Engine,
    runs: &mut [Option<Run>],
    group: &[usize],
    sampled: bool,
    waiting: bool,
    one_group: bool,
    ahead: &mut Option<G4LaneLaunch>,
) -> Result<(), String> {
    let (t, kd) = eng.lanes.as_ref().expect("lanes").family.spec_rows();
    let max_ctx = eng.max_ctx;
    let rope_len_opt = draft_rope_len(eng, kd);
    let parity = |runs: &[Option<Run>], l: usize| runs[l].as_ref().expect("decoding lane").parity;

    if let Some(a) = ahead.take() {
        let mut lanes_a = a.lanes.clone();
        lanes_a.sort_unstable();
        let mut lanes_g = group.to_vec();
        lanes_g.sort_unstable();
        let cursors_next: Vec<u64> = a
            .lanes
            .iter()
            .map(|&l| runs[l].as_ref().expect("decoding lane").cursor + a.t)
            .collect();
        let same_buckets = a.lanes.iter().zip(&cursors_next).all(|(&l, &c_hi)| {
            let c_lo = runs[l].as_ref().expect("decoding lane").cursor + 1;
            step_bucket((c_lo + t).div_ceil(G4_CHUNK), eng.max_chunks)
                == step_bucket((c_hi + t).div_ceil(G4_CHUNK), eng.max_chunks)
        });
        let next = if crate::core::lanes::queue_ahead(
            waiting,
            one_group && lanes_a == lanes_g && same_buckets,
            rope_len_opt.is_some_and(|rope_len| {
                cursors_next
                    .iter()
                    .all(|&c| crate::verified::g4l_spec_step_fits(c, t, max_ctx, rope_len))
            }),
        ) {
            let parities: Vec<usize> = a
                .parities
                .iter()
                .map(|&p| crate::verified::ln_lane_parity_next(p as u64) as usize)
                .collect();
            Some(spec_launch(
                eng,
                &a.lanes,
                &cursors_next,
                &parities,
                t,
                kd,
                sampled,
            )?)
        } else {
            None
        };
        land_spec(eng, runs, &a, false)?;
        if let Some(b) = next {
            let ended = b
                .lanes
                .iter()
                .any(|&l| runs[l].as_ref().is_none_or(|r| r.done()));
            if crate::core::lanes::ahead_lands(ended) {
                land_spec(eng, runs, &b, true)?;
            } else {
                *ahead = Some(b);
            }
        }
        return Ok(());
    }

    // a slot asking for logprobs or picking its own tokens runs batched `K = 0` steps, whose
    // logits rows are kept
    let (stepping, single): (Vec<usize>, Vec<usize>) = group.iter().copied().partition(|&l| {
        let run = runs[l].as_ref().expect("decoding lane");
        run.params.logprobs.is_none()
            && run.pick.is_none()
            && rope_len_opt.is_some_and(|rope_len| {
                crate::verified::g4l_spec_step_fits(run.cursor, t, max_ctx, rope_len)
            })
    });

    if !stepping.is_empty() {
        let cursors: Vec<u64> = stepping
            .iter()
            .map(|&l| runs[l].as_ref().expect("decoding lane").cursor)
            .collect();
        let parities: Vec<usize> = stepping.iter().map(|&l| parity(runs, l)).collect();
        let same_buckets = cursors.iter().all(|&c| {
            let c_lo = c + 1;
            let c_hi = c + t;
            step_bucket((c_lo + t).div_ceil(G4_CHUNK), eng.max_chunks)
                == step_bucket((c_hi + t).div_ceil(G4_CHUNK), eng.max_chunks)
        });
        let launch = spec_launch(eng, &stepping, &cursors, &parities, t, kd, sampled)?;
        if crate::core::lanes::queue_ahead(waiting, one_group && single.is_empty() && same_buckets, true) {
            *ahead = Some(launch);
            return Ok(());
        }
        land_spec(eng, runs, &launch, false)?;
    }
    if !single.is_empty() {
        let (mut toks, tl) = k0_step(eng, &single, runs, sampled)?;
        let before = taps_before(eng, runs, &single);
        // (its launch, marked by `k0_step`, reported to the live record)
        eng.live.step(single.len() as u64, 0, 0);
        for (j, &lane) in single.iter().enumerate() {
            let run = runs[lane].as_mut().expect("decoding lane");
            let pos = run.cursor;
            run.advance(1, 1);
            run.observe_cancel();
            if !run.done() {
                if let Some(tok) = k0_take(eng, run, j, single.len(), pos, toks[j])? {
                    toks[j] = tok;
                    run.emit(tok);
                }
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
        let em: Vec<Vec<i32>> = toks.iter().map(|&t| vec![t]).collect();
        taps_after(eng, runs, &single, 1, tl, &before, &em)?;
    }
    Ok(())
}

/// Serves concurrent Gemma 4 lane requests from `feed`.
pub(super) fn serve(eng: &mut Gemma4Engine, feed: &mut dyn LaneFeed) -> Result<(), String> {
    let n = eng.lanes.as_ref().expect("lanes").n;
    let mut runs: Vec<Option<Run>> = (0..n).map(|_| None).collect();
    let mut pre: Vec<Option<Prefilling>> = (0..n).map(|_| None).collect();
    let res = serve_loop(eng, feed, &mut runs, &mut pre);
    if let Err(e) = &res {
        let _ = eng.dev.sync_all();
        // (the requests whose prompts were still being prefilled end with the same error)
        let prefilling = pre.iter_mut().map(|p| p.take().map(|p| p.run));
        for (lane, slot) in runs.iter_mut().map(Option::take).zip(prefilling).enumerate() {
            if let Some(mut run) = slot.0.or(slot.1) {
                activate(eng, lane);
                let _ = ins_rt::end_request_on(eng, lane);
                if let Some(b) = run.breaker.as_ref().filter(|b| !b.ended()) {
                    b.fault(e);
                }
                let ev = done_event(Err(e.clone()), eng, run.has_images);
                (run.out)(ev);
            }
        }
        let rt = eng.lanes.as_mut().expect("lanes");
        if let Err(le) = rt.table.fail_all() {
            eprintln!("[gaudium] internal: gemma4 lanes: {le}; resetting lane table");
            rt.table = LaneTable::new(n);
        }
        let v = view(rt, &runs, &pre);
        eng.live.lane_view(&v);
        feed.lanes(&v);
    }
    res
}

fn serve_loop(
    eng: &mut Gemma4Engine,
    feed: &mut dyn LaneFeed,
    runs: &mut [Option<Run>],
    pre: &mut [Option<Prefilling>],
) -> Result<(), String> {
    let mut ahead: Option<G4LaneLaunch> = None;
    let mut drv = SliceDriver::new(runs.len());
    loop {
        let spec_active = eng.specrt.is_some() && eng.spec_on;
        let mut waiting = false;
        loop {
            let idle = eng.lanes.as_ref().expect("lanes").table.busy() == 0;
            let exclusive = match feed.head(idle) {
                FeedHead::End => {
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
            if let Some(a) = ahead.take() {
                land_spec(eng, runs, &a, true)?;
                if !eng
                    .lanes
                    .as_ref()
                    .expect("lanes")
                    .table
                    .can_admit(exclusive)
                {
                    break;
                }
            }
            let Some(job) = feed.take() else { break };
            // (every tile is synchronised, so this only charges the last slice to the schedule)
            drv.settle(eng, None, pre)?;
            let lane = match eng
                .lanes
                .as_ref()
                .expect("lanes")
                .table
                .route(|_| crate::core::lanes::Offer::default())
            {
                Some(l) => l,
                None => {
                    let msg = "internal: lane gate admitted a request with no free lane".to_string();
                    let mut out = job.out;
                    out(done_event(Err(msg.clone()), eng, false));
                    return Err(msg);
                }
            };
            if let Err(e) = eng
                .lanes
                .as_mut()
                .expect("lanes")
                .table
                .admit(lane, exclusive)
            {
                let msg = format!("lanes: {e}");
                let mut out = job.out;
                out(done_event(Err(msg.clone()), eng, false));
                return Err(msg);
            }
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
                    drv.admitted(lane);
                }
            }
            publish(eng, feed, runs, pre);
        }

        if let Some(a) = ahead.take() {
            let mut queued = a.lanes.clone();
            queued.sort_unstable();
            let mut now = eng.lanes.as_ref().expect("lanes").table.batch();
            now.sort_unstable();
            if queued == now {
                ahead = Some(a);
            } else {
                land_spec(eng, runs, &a, true)?;
            }
        }

        // steering: a lane whose dose the live control changed gets it between two launches,
        // once the launch queued ahead (which reads the lanes' cells) has landed
        if eng.steer.is_some() {
            let due: Vec<usize> = eng
                .lanes
                .as_ref()
                .expect("lanes")
                .table
                .batch()
                .into_iter()
                .filter(|&l| runs[l].as_ref().is_some_and(|r| !r.done()))
                .filter(|&l| eng.steer_lane_changed(l))
                .collect();
            if !due.is_empty() {
                if let Some(a) = ahead.take() {
                    land_spec(eng, runs, &a, true)?;
                }
                for l in due {
                    eng.steer_lane_apply(l)?;
                }
            }
        }

        // the card's turn: one prefill slice of one lane, or one step of all decoding lanes
        let batch = eng.lanes.as_ref().expect("lanes").table.batch();
        let turn = drv.turn(eng, pre, !batch.is_empty(), ahead.is_some())?;
        if let Turn::Prefill(lane) = turn {
            if drv.prefill(eng, runs, pre, lane)? {
                publish(eng, feed, runs, pre);
            }
        }
        let t_step = Instant::now();
        let group: Vec<usize> = batch
            .iter()
            .copied()
            .filter(|_| turn == Turn::Decode)
            .filter(|&l| runs[l].as_ref().is_some_and(|r| !r.done()))
            .collect();
        let sampled = group.iter().any(|&l| runs[l].as_ref().is_some_and(|r| r.sampled));
        if !group.is_empty() && spec_active {
            let one_group = batch.len() == group.len();
            // no step is queued ahead while a lane prefills: its next tile waits for it
            let hold = crate::core::lanes::ahead_held(waiting, any_prefilling(pre));
            spec_group_step(eng, runs, &group, sampled, hold, one_group, &mut ahead)?;
            report_steps(runs);
        } else if !group.is_empty() {
            let (mut toks, tl) = k0_step(eng, &group, runs, sampled)?;
            let before = taps_before(eng, runs, &group);
            for (j, &lane) in group.iter().enumerate() {
                let run = runs[lane].as_mut().expect("decoding lane");
                let pos = run.cursor;
                run.advance(1, 1);
                run.observe_cancel();
                if !run.done() {
                    if let Some(tok) = k0_take(eng, run, j, group.len(), pos, toks[j])? {
                        toks[j] = tok;
                        run.emit(tok);
                    }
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
            let em: Vec<Vec<i32>> = toks.iter().map(|&t| vec![t]).collect();
            taps_after(eng, runs, &group, 1, tl, &before, &em)?;
            eng.live.step(group.len() as u64, 0, 0);
            report_steps(runs);
        }
        if turn == Turn::Decode {
            drv.step_ended(t_step);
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
        if !drained.is_empty() || (!batch.is_empty() && turn == Turn::Decode) {
            publish(eng, feed, runs, pre);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn a_reused_greedy_slot_clears_sampling_cuts_and_draft_noise() {
        use crate::sampler::{F_COUPLED, F_DTRUNC, F_GREEDY, F_MINP, F_TOPP};
        let vocab = e2b().vocab;
        let mut request = GenParams {
            temperature: 0.75,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.02,
            seed: 0x1234_5678_9abc_def0,
            ..GenParams::default()
        };
        let first = dev_sample_params(&request, vocab);
        assert_eq!(first.i[3], F_COUPLED | F_DTRUNC | F_MINP | F_TOPP);
        assert_eq!(first.i[0], 40);
        request.temperature = 0.0;
        request.seed = 17;
        let greedy = dev_sample_params(&request, vocab);
        assert_eq!(&greedy.i[..4], &[0, 17, 0, F_GREEDY]);
        assert_eq!(&greedy.f[2..4], &[1.0, 0.0]);
        request.temperature = 0.75;
        let next = dev_sample_params(&request, vocab);
        assert_eq!(next.i[3], first.i[3]);
        assert_eq!(&next.i[1..3], &[17, 0]);
        assert_eq!(next.f, first.f);
    }

    fn e2b() -> ModelSpec {
        crate::engine::gemma4::tests::e2b()
    }

    fn b31(fp8: bool) -> ModelSpec {
        let mut s = crate::engine::gemma4::tests::b31();
        s.fp8_weights = fp8;
        s
    }

    fn b12() -> ModelSpec {
        let types: Vec<&str> = (0..48)
            .map(|l| if (l + 1) % 6 == 0 { "\"full_attention\"" } else { "\"sliding_attention\"" })
            .collect();
        let json = format!(
            r#"{{
              "architectures": ["Gemma4ForConditionalGeneration"],
              "model_type": "gemma4", "tie_word_embeddings": true, "eos_token_id": [1, 106],
              "text_config": {{
                "model_type": "gemma4_text", "vocab_size": 262144, "num_hidden_layers": 48,
                "head_dim": 256, "global_head_dim": 512, "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-06, "layer_types": [{}],
                "rope_parameters": {{
                    "sliding_attention": {{"rope_theta": 10000.0, "rope_type": "default"}},
                    "full_attention": {{"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}}
                }},
                "hidden_size": 3840, "intermediate_size": 15360, "num_attention_heads": 16,
                "num_key_value_heads": 8, "num_global_key_value_heads": 1, "sliding_window": 1024,
                "attention_k_eq_v": true, "hidden_size_per_layer_input": 0,
                "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 0,
                "use_double_wide_mlp": false
              }}
            }}"#,
            types.join(", ")
        );
        ModelSpec::from_config_json(&json).unwrap()
    }

    fn assist_cfg(d: &G4Dims, ordered: bool, ks: &[u64]) -> spec::G4SpecCfg {
        let g_nkv = if d.g_nkv == 0 { "null".to_string() } else { d.g_nkv.to_string() };
        let hid = if ordered { 512 } else { 1536 };
        let nh = d.nh.max(d.s_nkv.max(d.g_nkv));
        let json = format!(
            r#"{{
              "architectures": ["Gemma4AssistantForCausalLM"],
              "backbone_hidden_size": {},
              "centroid_intermediate_top_k": 32,
              "model_type": "gemma4_assistant",
              "num_centroids": 2048,
              "text_config": {{
                "final_logit_softcapping": null,
                "global_head_dim": {}, "head_dim": {},
                "hidden_activation": "gelu_pytorch_tanh",
                "hidden_size": {hid}, "hidden_size_per_layer_input": 0,
                "intermediate_size": {},
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "num_attention_heads": {nh},
                "num_global_key_value_heads": {g_nkv},
                "num_hidden_layers": 4,
                "num_key_value_heads": {},
                "num_kv_shared_layers": 4,
                "sliding_window": {},
                "vocab_size": {}
              }},
              "use_ordered_embeddings": {ordered}
            }}"#,
            d.hid, d.g_dh, d.s_dh, hid * 8, d.s_nkv, d.window, d.vocab
        );
        let a = spec::G4Assist::from_config_json(Path::new("/tmp/assist"), &json).unwrap();
        a.check_target(d, 8).unwrap();
        spec::G4SpecCfg::new(spec::G4Drafter::Assist(a), ks).unwrap()
    }

    fn dflash_cfg_12b(d: &G4Dims) -> spec::G4SpecCfg {
        let json = r#"{
            "architectures": ["DFlashDraftModel"],
            "block_size": 16,
            "dflash_config": {"mask_token_id": 4, "target_layer_ids": [1, 10, 19, 27, 36, 45]},
            "head_dim": 128, "hidden_act": "silu", "hidden_size": 3840, "intermediate_size": 7680,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                            "sliding_attention", "full_attention"],
            "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
            "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
            "sliding_window": 2048, "vocab_size": 262144
        }"#;
        let c = spec::dflash::G4DFlash::from_config_json(Path::new("/tmp/dflash"), json).unwrap();
        c.check_target(d, 8).unwrap();
        spec::G4SpecCfg::new(spec::G4Drafter::DFlash(c), &[7]).unwrap()
    }

    fn unexpected_persistent(gb: &GraphBuilder) -> Vec<String> {
        gb.persistent_tensor_specs()
            .into_iter()
            .map(|(n, _, _, _)| n)
            .filter(|n| {
                !is_weight_name(n)
                    && !sg::is_sampler_param(n)
                    && slot_bound(n).is_none()
                    && !is_step_io(n)
                    && !spec::is_bound_or_spec_state(n)
                    // the batched `K = 0` step's kept rows, read for logprobs
                    && n != "logits"
            })
            .collect()
    }

    #[test]
    fn norm_mode_admission_checks_lanes_and_fp8() {
        assert!(!crate::verified::g4l_norm_allowed(2, false, false, true));
        assert!(crate::verified::g4l_norm_allowed(2, false, true, true));
        assert!(!crate::verified::g4l_norm_allowed(1, true, true, false));
        assert!(crate::verified::g4l_norm_allowed(4, true, true, true));
        assert!(crate::verified::g4l_norm_allowed(1, false, false, false));
    }

    #[test]
    fn kv_source_and_tight_ring_pinning_on_real_models() {
        for (label, s) in [("e2b", e2b()), ("12b", b12()), ("31b", b31(false))] {
            let d = G4Dims::from_spec(&s, 256, G4NormMode::Row).unwrap();
            for l in 0..d.n_layers {
                let src = d.kv_source(l);
                assert!(crate::verified::g4l_kv_source_valid(
                    l as u64,
                    d.first_shared as u64,
                    src as u64,
                    d.is_global(l) == d.is_global(src),
                ), "{label} layer {l}");
                if d.is_shared(l) {
                    assert!(src < d.first_shared, "{label} shared layer {l} -> {src}");
                } else {
                    assert_eq!(src, l);
                }
            }
            // Mismatched attention kind must be refused by g4l_kv_source_valid.
            assert!(!crate::verified::g4l_kv_source_valid(
                d.first_shared as u64,
                d.first_shared as u64,
                0,
                false,
            ));
        }
        // Tight boundary rings remain pinned in Rust tests for plain/DFlash and Assistant
        // (`ring >= window + max(max_rows, 1) - 1` vs `ring >= window + max_rows + 1`).
        assert!(crate::verified::g4l_ring_ok(512, 512, 1, false, G4_MAX_RING));
        assert!(!crate::verified::g4l_ring_ok(511, 512, 1, false, G4_MAX_RING));
        assert!(crate::verified::g4l_ring_ok(768, 512, 256, false, G4_MAX_RING));
        assert!(crate::verified::g4l_ring_ok(514, 512, 1, true, G4_MAX_RING));
        assert!(!crate::verified::g4l_ring_ok(513, 512, 1, true, G4_MAX_RING));
        assert!(!crate::verified::g4l_ring_ok(512, 512, 1, true, G4_MAX_RING));
        assert!(crate::verified::g4l_ring_ok(257, 252, 4, true, G4_MAX_RING));
        assert!(!crate::verified::g4l_ring_ok(256, 252, 4, true, G4_MAX_RING));
        assert!(crate::verified::g4l_ring_ok(513, 512, 0, true, G4_MAX_RING));
        assert!(!crate::verified::g4l_ring_ok(512, 512, 0, true, G4_MAX_RING));
        assert!(crate::verified::g4l_ring_ok(1024, 512, 5, true, G4_MAX_RING));
        assert!(crate::verified::g4l_ring_ok(2048, 1024, 5, true, G4_MAX_RING));
        assert!(crate::verified::g4l_lanes_allowed(
            false,
            crate::verified::G4LaneDrafter::G4LdNone
        ));
        assert!(!crate::verified::g4l_lanes_allowed(
            true,
            crate::verified::G4LaneDrafter::G4LdNone
        ));
    }

    #[test]
    fn the_batched_steps_keep_the_tapped_tensors_only_when_a_feature_asks() {
        let mut d = G4Dims::from_spec(&e2b(), 256, G4NormMode::Row).unwrap();
        let m = super::super::ins_rt::tap_model(&d);
        let u = m.default_radar_unit.expect("a global layer");
        let wanted = vec![(m.hidden_name)(u), (m.query_name)(u), (m.hidden_name)(m.watchdog_unit)];
        let acts = |d: &G4Dims, spec: bool| -> BTreeMap<String, u64> {
            let gb = if spec {
                let sc = assist_cfg(d, true, &[3]);
                spec::build_batched_spec_step_graph(d, &sc, 4096, 1, 2, 4, 3, false, &[])
            } else {
                build_batched_step_graph(d, 4096, 1, 2, &[], false)
            };
            gb.persistent_tensor_specs().into_iter().map(|(n, _, _, b)| (n, b)).collect()
        };
        for spec in [false, true] {
            // without a feature: the graphs of an engine without taps
            assert!(crate::engine::insight::path_tensors(&wanted, &tap_prefixes(2), &acts(&d, spec)).is_empty());
        }
        d.tap_keep = wanted.clone();
        for spec in [false, true] {
            // the rows every slot shares, and each slot's own query block
            let t = crate::engine::insight::path_tensors(&wanted, &tap_prefixes(2), &acts(&d, spec));
            assert_eq!(
                t,
                vec![format!("L{u}_out"), format!("s0_L{u}_qb"), format!("s1_L{u}_qb"), format!("L{}_out", m.watchdog_unit)],
                "spec={spec}"
            );
        }
    }

    #[test]
    fn batched_k0_e2b_and_31b_bf16_and_fp8_have_zero_persistent_acts_and_keep_kv() {
        for (label, spec) in [
            ("e2b-bf16", e2b()),
            ("31b-bf16", b31(false)),
            ("31b-fp8", b31(true)),
        ] {
            let d = G4Dims::from_spec(&spec, 256, G4NormMode::Row).unwrap();
            for sampled in [false, true] {
                let gb = build_batched_step_graph(&d, 4096, 1, 4, &[], sampled);
                assert!(
                    gb.persistent_reuse_off(),
                    "{label} sampled={sampled}: set_noreuse(true) must hold in BF16 and FP8"
                );
                let bad = unexpected_persistent(&gb);
                assert!(
                    bad.is_empty(),
                    "{label} sampled={sampled}: unexpected persistent step acts: {bad:?}"
                );
                // the rows a slot asking for logprobs reads: one capped row per slot, the GEMM's
                // uncapped rows staying in the workspace
                assert_eq!(k0_kept_rows(&gb), vec![("logits".to_string(), d.vocab * 4 * 2)], "{label}");
                assert!(!gb.persistent_tensor_specs().iter().any(|t| t.0 == "logits_raw"), "{label}");
                let kept = gb.kept_names();
                let mut unshared_kv = 0usize;
                for l in 0..d.n_layers {
                    if !d.is_shared(l) {
                        unshared_kv += 2;
                        let (kk, vk) = if d.is_global(l) {
                            ("kcache", "vcache")
                        } else {
                            ("kring", "vring")
                        };
                        for j in 0..4 {
                            assert!(kept.contains(&format!("s{j}_L{l}_{kk}")), "{label}: s{j}_L{l}_{kk}");
                            assert!(kept.contains(&format!("s{j}_L{l}_{vk}")), "{label}: s{j}_L{l}_{vk}");
                        }
                    } else {
                        for j in 0..4 {
                            assert!(!kept.iter().any(|n| n.starts_with(&format!("s{j}_L{l}_"))));
                        }
                    }
                }
                assert_eq!(kept.len(), 4 * unshared_kv, "{label}: kept count");
                if sampled {
                    let nodes = gb.node_io_views();
                    let sc = nodes.iter().position(|n| n.guid == "gaudium_ga_softcap").unwrap();
                    let bm = nodes.iter().position(|n| n.guid == "gaudium_samp_bmax").unwrap();
                    let gm = nodes.iter().position(|n| n.guid == "gaudium_samp_gumbel").unwrap();
                    assert!(sc < bm && bm < gm, "{label}: softcap must precede sampler");
                    assert!(gb.find_persistent_tensor("samp_rsel").is_some());
                    for j in 0..4 {
                        assert!(gb.find_persistent_tensor(&format!("s{j}_samp_f")).is_some());
                        assert!(gb.find_persistent_tensor(&format!("s{j}_samp_i")).is_some());
                    }
                }
            }
        }
    }

    #[test]
    fn batched_assistant_ordered_and_full_table_step_graphs_keep_kv_and_stay_interm() {
        let mut e2b_spec = e2b();
        e2b_spec.gemma4.as_mut().unwrap().sliding_window = 512;
        let d_e2b = G4Dims::from_spec(&e2b_spec, 256, G4NormMode::Row).unwrap();
        let sc_e2b = assist_cfg(&d_e2b, true, &[7, 3]);
        assert_eq!(sc_e2b.lane_width(), 3);

        for (kd, sampled) in [(3, false), (3, true), (0, false), (0, true)] {
            let t = sc_e2b.lane_width() + 1;
            let gb = spec::build_batched_spec_step_graph(&d_e2b, &sc_e2b, 4096, 1, 2, t, kd, sampled, &[]);
            assert!(gb.persistent_reuse_off());
            assert_eq!(unexpected_persistent(&gb), Vec::<String>::new());
            if kd > 0 {
                let guids: Vec<&str> = gb.node_io_views().iter().map(|n| n.guid).collect();
                assert!(guids.contains(&"topk"), "ordered embeddings need batched topk");
                assert!(guids.contains(&"gather_fwd_i32"));
            }
        }

        let d_31 = G4Dims::from_spec(&b31(true), 256, G4NormMode::Row).unwrap();
        let sc_31 = assist_cfg(&d_31, false, &[7]);
        for sampled in [false, true] {
            let gb = spec::build_batched_spec_step_graph(&d_31, &sc_31, 8192, 2, 4, 8, 7, sampled, &[]);
            assert!(gb.persistent_reuse_off());
            assert_eq!(unexpected_persistent(&gb), Vec::<String>::new());
            assert_eq!(gb.kept_names().len(), 4 * 60 * 2);
        }
    }

    #[test]
    fn block_cache_slots_are_distinct_from_lane_state() {
        for n in ["s0_D0_kblk", "s15_D4_vblk"] {
            assert!(is_slot_block_cache(n));
            assert!(slot_bound(n).is_none());
        }
        for n in [
            "s1_D2_kring", "s0_D0_kcache", "D3_vblk", "s_D0_kblk",
            "s0_D_vblk", "s3_D0_kblk_tmp", "s0_L0_vblk",
        ] {
            assert!(!is_slot_block_cache(n), "{n}");
        }
    }

    #[test]
    fn batched_dflash_12b_keeps_target_and_drafter_state_and_block_caches() {
        let spec_12 = b12();
        let d = G4Dims::from_spec(&spec_12, 256, G4NormMode::Row).unwrap();
        let sc = dflash_cfg_12b(&d);
        assert_eq!(sc.lane_width(), 7);
        for sampled in [false, true] {
            let gb = spec::build_batched_spec_step_graph(&d, &sc, 8192, 2, 3, 8, 7, sampled, &[]);
            assert!(gb.persistent_reuse_off());
            let kept = gb.kept_names();
            // The only persistent activations are the block caches of each slot's drafter layers
            // (5 layers * 2), kept: the prep writes 8 of their 128 rows and the GEMM reads all.
            let blk = unexpected_persistent(&gb);
            assert_eq!(blk.len(), 3 * 5 * 2);
            assert!(blk.iter().all(|n| is_slot_block_cache(n) && kept.contains(n)), "{blk:?}");
            // 48 target layers * 2 + 5 dflash layers * (2 state + 2 block) = 116 kept per slot.
            assert_eq!(kept.len(), 3 * (48 * 2 + 5 * 2 + 5 * 2));
            for j in 0..3 {
                assert!(kept.contains(&format!("s{j}_D0_kring")));
                assert!(kept.contains(&format!("s{j}_D4_kcache")));
                assert!(kept.contains(&format!("s{j}_D0_kblk")));
                assert!(kept.contains(&format!("s{j}_D4_vblk")));
            }
            let caches = crate::engine::shared::drafts::dspine::tests::assert_partial_caches_kept(&gb);
            assert!(caches >= blk.len());
            let mut bytes_per_slot = [0; 3];
            for (name, _, dims, bytes) in gb.persistent_tensor_specs() {
                if is_slot_block_cache(&name) {
                    assert_eq!(dims, [128, 128, 8]);
                    assert_eq!(bytes, 256 * 1024);
                    bytes_per_slot[slot_tensor(&name).unwrap().0] += bytes;
                }
            }
            assert_eq!(bytes_per_slot, [5 * 2 * 256 * 1024; 3]);
            let guids: Vec<&str> = gb.node_io_views().iter().map(|n| n.guid).collect();
            assert!(guids.contains(&"gaudium_ga_dfctxr"));
            assert!(guids.contains(&"gaudium_df_ctx"));
            assert!(guids.contains(&"gaudium_ga_dfsoftr"));
            assert!(guids.contains(&"gaudium_df_softmax"));
        }
    }

    #[test]
    fn steered_batched_steps_bind_one_cell_per_slot_and_keep_only_block_caches() {
        let mut d = G4Dims::from_spec(&b12(), 256, G4NormMode::Row).unwrap();
        d.steer = Some(steer_rt::G4SteerAt { layer: 30, elf: Vec::new() });
        let sc = dflash_cfg_12b(&d);
        let cells = |gb: &GraphBuilder| -> Vec<String> {
            gb.persistent_tensor_specs().into_iter().map(|s| s.0).filter(|n| n.ends_with(steer_rt::STEER_DOSE)).collect()
        };
        for b in [1u64, 2, 4, 8] {
            let k0 = build_batched_step_graph(&d, 8192, 2, b, &[], false);
            assert_eq!(unexpected_persistent(&k0), Vec::<String>::new());
            assert_eq!(cells(&k0).len(), b as usize);
            let gb = spec::build_batched_spec_step_graph(&d, &sc, 8192, 2, b, 8, 7, false, &[]);
            assert!(unexpected_persistent(&gb).iter().all(|n| is_slot_block_cache(n)));
            // a verify's rows stay in the workspace
            assert!(k0_kept_rows(&gb).is_empty());
            let mut got = cells(&gb);
            got.sort();
            let mut want: Vec<String> = (0..b).map(|j| format!("s{j}_{}", steer_rt::STEER_DOSE)).collect();
            want.sort();
            assert_eq!(got, want);
            // one projection node, after the steered layer, over every slot's verify rows
            let views = gb.node_io_views();
            let steer: Vec<_> = views.iter().filter(|n| n.guid == "gaudium_steer").collect();
            assert_eq!(steer.len(), 1);
            // the per-lane dose of every slot is the slot-bound cell (an I/O the lanes bind)
            assert!(slot_bound(&format!("s0_{}", steer_rt::STEER_DOSE)).is_some());
        }
        // a step of the lanes without steering is the step it was
        d.steer = None;
        let plain = build_batched_step_graph(&d, 8192, 2, 4, &[], false);
        assert!(cells(&plain).is_empty());
        assert!(!plain.node_io_views().iter().any(|n| n.guid == "gaudium_steer"));
    }

    #[test]
    fn plan_shortfall_and_mem_report_conserve_exact_totals() {
        let e2b_spec = e2b();
        let d_e2b = G4Dims::from_spec(&e2b_spec, 256, G4NormMode::Row).unwrap();
        let sc_e2b = assist_cfg(&d_e2b, true, &[7]);
        let p_e2b = G4Plan::build(&d_e2b, 8192, 2, 256, Some(&sc_e2b), None, None);
        let lp_e2b = G4LanePlan {
            specs: G4LaneSpecs {
                n: 4,
                sampled: true,
                family: G4LaneFamily::Spec {
                    hashes: vec![],
                    samp_hashes: vec![],
                    lane_kd: 7,
                    drafter_label: "mtp",
                },
                act_specs: BTreeMap::new(),
                io_specs: io_specs(4, true, false),
                sp_lane_specs: spec::lane_state_specs(),
                tap_tensors: Vec::new(),
                tap_lens: BTreeMap::new(),
            },
            eager: vec![],
            max_ws: MIN_SHARED_WORKSPACE_BYTES,
            fresh: false,
        };
        let ws = MIN_SHARED_WORKSPACE_BYTES;
        let ml = plan_multilane_bytes(
            &d_e2b,
            4,
            &p_e2b.kv,
            &p_e2b.rings,
            Some(&lp_e2b.specs),
            p_e2b.weights_bytes(),
            p_e2b.act_bytes_without_sp(&lp_e2b.specs.sp_lane_specs),
            ws,
        )
        .unwrap();
        let total = ml.total;
        assert_eq!(
            p_e2b.weights_bytes() + ml.kv_bytes + ml.ring_bytes + ml.act_bytes + ws,
            total
        );
        let expected_kv_per_lane: u64 = p_e2b.kv.values().map(|&b| g4v_part_bytes(b)).sum();
        let expected_ring_per_lane: u64 = p_e2b.rings.values().map(|&b| g4v_part_bytes(b)).sum();
        assert_eq!(
            ml.kv_bytes,
            crate::verified::g4l_arena_cache_bytes(expected_kv_per_lane, 0, 4).unwrap()
        );
        assert_eq!(
            ml.ring_bytes,
            crate::verified::g4l_arena_cache_bytes(expected_ring_per_lane, 0, 4).unwrap()
        );
        let mr = p_e2b.mem_report_with_lanes(
            ws,
            true,
            "gemma-4-E2B",
            &d_e2b,
            8192,
            64,
            Some("mtp"),
            None,
            None,
            4,
            Some(&lp_e2b),
        );
        assert!(mr.matches_plan(total));
        assert!(mr.unclassified().is_empty(), "{:?}", mr.unclassified());
        assert!(mr.part_bytes("kv-target") > 0);
        assert!(mr.part_bytes("rings") > 0);
        assert!(mr.part_bytes("lanes") > 0);
        assert!(mr.part_bytes("drafter") > 0);
        assert!(mr.part_bytes("workspace") == ws);
        assert!(mr.part_bytes("prefill-scratch") > 0);

        check_multilane_fit(
            &d_e2b,
            4,
            &p_e2b.kv,
            &p_e2b.rings,
            Some(&lp_e2b.specs),
            p_e2b.weights_bytes(),
            p_e2b.act_bytes_without_sp(&lp_e2b.specs.sp_lane_specs),
            ws,
            96 << 30,
            HBM_HEADROOM_BYTES,
        )
        .unwrap();

        let err = check_multilane_fit(
            &d_e2b,
            4,
            &p_e2b.kv,
            &p_e2b.rings,
            Some(&lp_e2b.specs),
            p_e2b.weights_bytes(),
            p_e2b.act_bytes_without_sp(&lp_e2b.specs.sp_lane_specs),
            ws,
            4 << 30,
            HBM_HEADROOM_BYTES,
        )
        .unwrap_err();
        assert!(err.contains("shortfall") && err.contains("GiB"), "{err}");

        // 12B + DFlash verifies `kv-drafter-lanes` accounting in `MemReport`
        let spec_12 = b12();
        let d_12 = G4Dims::from_spec(&spec_12, 256, G4NormMode::Row).unwrap();
        let sc_12 = dflash_cfg_12b(&d_12);
        let p_12 = G4Plan::build(&d_12, 8192, 2, 256, Some(&sc_12), None, None);
        let mr_12 = p_12.mem_report_with_lanes(
            ws,
            true,
            "gemma-4-12B",
            &d_12,
            8192,
            256,
            Some("dflash2"),
            None,
            None,
            4,
            Some(&lp_e2b),
        );
        let expected_12 = plan_multilane_bytes(
            &d_12,
            4,
            &p_12.kv,
            &p_12.rings,
            Some(&lp_e2b.specs),
            p_12.weights_bytes(),
            p_12.act_bytes_without_sp(&lp_e2b.specs.sp_lane_specs),
            ws,
        )
        .unwrap()
        .total;
        assert!(mr_12.matches_plan(expected_12));
        assert!(mr_12.unclassified().is_empty(), "{:?}", mr_12.unclassified());
        assert!(mr_12.part_bytes("kv-drafter") > 0);
        assert!(mr_12.part_bytes("kv-drafter-lanes") > 0);
        assert!(mr_12.part_bytes("rings-drafter") > 0);
        assert!(mr_12.part_bytes("rings-drafter-lanes") > 0);
        assert!(mr_12.detail_json().contains("kv-drafter-lanes"));
        assert!(mr_12.detail_json().contains("kv-target"));
        assert!(mr_12.detail_json().contains("lanes"));
    }

    #[test]
    fn spec_step_fits_enforces_assistant_rope_headroom_and_dflash_pad() {
        let assist_rope = draft_rope_len_for(crate::verified::G4LaneDrafter::G4LdAssist, 8192, 3)
            .expect("assist limit");
        assert_eq!(assist_rope, 8192);
        // Assistant (draft_rope_len == max_ctx = 8192): cursor = 8188 + t = 4 reaches 8192 -> refused.
        assert!(!crate::verified::g4l_spec_step_fits(8188, 4, 8192, assist_rope));
        // cursor = 8187 keeps cursor_out <= 8191 < 8192 -> admitted.
        assert!(crate::verified::g4l_spec_step_fits(8187, 4, 8192, assist_rope));

        // DFlash (draft_rope_len == max_ctx + ROPE_PAD - kd > max_ctx): cursor = 8188 + t = 4 fits.
        let df_table = crate::verified::g4l_draft_rope_table_len(
            crate::verified::G4LaneDrafter::G4LdDFlash,
            8192,
            spec::dflash::ROPE_PAD,
        )
        .expect("dflash table");
        assert_eq!(df_table, 8192 + spec::dflash::ROPE_PAD);
        let df_rope = draft_rope_len_for(crate::verified::G4LaneDrafter::G4LdDFlash, 8192, 3)
            .expect("dflash limit");
        assert_eq!(df_rope, df_table - 3);
        assert!(crate::verified::g4l_spec_step_fits(8188, 4, 8192, df_rope));
        assert!(!crate::verified::g4l_spec_step_fits(8189, 4, 8192, df_rope));
        assert!(!crate::verified::g4l_spec_step_fits(8187, 0, 8192, df_rope));

        // When draft_k exceeds ROPE_PAD, the verified DFlash limit shrinks below max_ctx so
        // `cursor + verify_rows + draft_k` remains strictly within `df_table`.
        let large_kd = spec::dflash::ROPE_PAD + 10;
        let shrunk_rope =
            draft_rope_len_for(crate::verified::G4LaneDrafter::G4LdDFlash, 8192, large_kd)
                .expect("shrunk dflash limit");
        assert_eq!(shrunk_rope, df_table - large_kd);
        assert!(shrunk_rope < 8192);
        assert!(crate::verified::g4l_spec_step_fits(8177, 4, 8192, shrunk_rope));
        assert!(!crate::verified::g4l_spec_step_fits(8178, 4, 8192, shrunk_rope));

        // Overflow on `max_ctx + ROPE_PAD` refuses safely (`None`).
        assert_eq!(
            draft_rope_len_for(crate::verified::G4LaneDrafter::G4LdDFlash, u64::MAX, 3),
            None
        );
    }

    #[test]
    fn lane_specs_act_bytes_and_tile_fallback_with_lane_overhead() {
        let mut e2b_spec = e2b();
        e2b_spec.gemma4.as_mut().unwrap().sliding_window = 512;
        let mut specs_act = BTreeMap::new();
        specs_act.insert("dummy".to_string(), 1024);
        let lane_specs = G4LaneSpecs {
            n: 4,
            sampled: true,
            family: G4LaneFamily::Spec {
                hashes: vec![],
                samp_hashes: vec![],
                lane_kd: 3,
                drafter_label: "mtp",
            },
            act_specs: specs_act,
            io_specs: io_specs(4, true, false),
            sp_lane_specs: spec::lane_state_specs(),
            tap_tensors: Vec::new(),
            tap_lens: BTreeMap::new(),
        };
        let io_b: u64 = lane_specs.io_specs.iter().map(|(_, b)| g4v_part_bytes(*b)).sum();
        let act_b: u64 = lane_specs.act_specs.values().map(|&b| g4v_part_bytes(b)).sum();
        let sp_b: u64 = lane_specs
            .sp_lane_specs
            .iter()
            .map(|(_, b)| g4v_part_bytes(*b))
            .sum();
        let expected_act = crate::verified::g4l_lane_act_bytes(
            io_b,
            act_b,
            sp_b,
            lane_specs.extra_sp_copies() as u64,
        )
        .unwrap();
        assert_eq!(lane_specs.extra_sp_copies(), 3);
        assert_eq!(lane_specs.act_bytes().unwrap(), expected_act);
        assert_eq!(
            crate::verified::g4l_lane_act_bytes(io_b, act_b, sp_b, 0).unwrap(),
            io_b + act_b
        );
        assert_eq!(
            crate::verified::g4l_lane_act_bytes(io_b, act_b, sp_b, 4).unwrap(),
            io_b + act_b + sp_b * 4
        );

        // Place usable HBM strictly between the narrower tile (128) and wider tile (256) plans
        // when lane overhead is included, proving prefill-tile selection observes lane overhead.
        let d_wide = G4Dims::from_spec(&e2b_spec, 256, G4NormMode::Row).unwrap();
        let sc_wide = assist_cfg(&d_wide, true, &[3]);
        let p_wide = G4Plan::build(&d_wide, 8192, 2, 256, Some(&sc_wide), None, None);
        let ml_wide = plan_multilane_bytes(
            &d_wide,
            4,
            &p_wide.kv,
            &p_wide.rings,
            Some(&lane_specs),
            p_wide.weights_bytes(),
            p_wide.act_bytes_without_sp(&lane_specs.sp_lane_specs),
            MIN_SHARED_WORKSPACE_BYTES,
        )
        .unwrap();

        let d_narrow = G4Dims::from_spec(&e2b_spec, 128, G4NormMode::Row).unwrap();
        let sc_narrow = assist_cfg(&d_narrow, true, &[3]);
        let p_narrow = G4Plan::build(&d_narrow, 8192, 2, 128, Some(&sc_narrow), None, None);
        let ml_narrow = plan_multilane_bytes(
            &d_narrow,
            4,
            &p_narrow.kv,
            &p_narrow.rings,
            Some(&lane_specs),
            p_narrow.weights_bytes(),
            p_narrow.act_bytes_without_sp(&lane_specs.sp_lane_specs),
            MIN_SHARED_WORKSPACE_BYTES,
        )
        .unwrap();
        assert!(ml_narrow.total < ml_wide.total);
        let usable = ml_narrow.total;
        let free = usable + HBM_HEADROOM_BYTES;
        assert!(
            check_multilane_fit(
                &d_wide,
                4,
                &p_wide.kv,
                &p_wide.rings,
                Some(&lane_specs),
                p_wide.weights_bytes(),
                p_wide.act_bytes_without_sp(&lane_specs.sp_lane_specs),
                MIN_SHARED_WORKSPACE_BYTES,
                free,
                HBM_HEADROOM_BYTES,
            )
            .is_err()
        );
        assert!(
            check_multilane_fit(
                &d_narrow,
                4,
                &p_narrow.kv,
                &p_narrow.rings,
                Some(&lane_specs),
                p_narrow.weights_bytes(),
                p_narrow.act_bytes_without_sp(&lane_specs.sp_lane_specs),
                MIN_SHARED_WORKSPACE_BYTES,
                free,
                HBM_HEADROOM_BYTES,
            )
            .is_ok()
        );
    }

    #[test]
    fn served_lanes_gate_enforces_calibrating_and_drafter_rules() {
        use crate::verified::G4LaneDrafter;
        let mut cfg = EngineConfig::new(std::path::PathBuf::new(), std::path::PathBuf::new());
        cfg.lanes = 4;
        assert_eq!(served_lanes_count(&cfg, G4LaneDrafter::G4LdNone), 4);
        assert_eq!(served_lanes_count(&cfg, G4LaneDrafter::G4LdAssist), 4);
        assert_eq!(served_lanes_count(&cfg, G4LaneDrafter::G4LdDFlash), 4);
        assert_eq!(served_lanes_count(&cfg, G4LaneDrafter::G4LdOther), 1);
        // Calibration stays single-lane.
        cfg.fp8_calibrate = true;
        assert_eq!(served_lanes_count(&cfg, G4LaneDrafter::G4LdNone), 1);
        assert_eq!(served_lanes_count(&cfg, G4LaneDrafter::G4LdAssist), 1);
    }

    #[test]
    fn slot_bound_recognizes_slot_kv_io_and_dflash_tensors() {
        assert_eq!(slot_bound("s2_L4_kcache"), Some((2, "L4_kcache")));
        assert_eq!(slot_bound("s0_D1_kring"), Some((0, "D1_kring")));
        assert_eq!(slot_bound("s3_cursor"), Some((3, "cursor")));
        assert_eq!(slot_bound("s1_samp_f"), Some((1, "samp_f")));
        assert_eq!(slot_bound("L0_W_qg"), None);
        assert_eq!(slot_bound("samp_rsel"), None);
    }

    #[test]
    fn swap_sp_addrs_preserves_lane_zero_and_all_inactive_lanes() {
        let specs = spec::lane_state_specs();
        let make_lane_map = |base: u64| -> BTreeMap<String, u64> {
            specs
                .iter()
                .enumerate()
                .map(|(i, (name, _))| (name.clone(), base + (i as u64 + 1) * 0x100))
                .collect()
        };
        let mut active_step_act = make_lane_map(0x10_000);
        active_step_act.insert("sp_parent".into(), 0x99_0000);
        let mut sp_bufs = vec![BTreeMap::new(), make_lane_map(0x20_000), make_lane_map(0x30_000)];
        let expected = [make_lane_map(0x10_000), make_lane_map(0x20_000), make_lane_map(0x30_000)];
        let mut active = 0usize;

        for next in [1usize, 2, 0, 1, 2, 0] {
            if active != next {
                let next_sp = std::mem::take(&mut sp_bufs[next]);
                sp_bufs[active] = swap_sp_addrs(&mut active_step_act, next_sp);
                active = next;
            }
            assert!(sp_bufs[active].is_empty(), "active lane {active} buffer should be placeholder");
            assert_eq!(active_step_act.get("sp_parent"), Some(&0x99_0000));
            for (k, &v) in &expected[active] {
                assert_eq!(active_step_act.get(k), Some(&v), "active={active} key={k}");
            }
            for lane in 0..3 {
                if lane != active {
                    assert_eq!(sp_bufs[lane], expected[lane], "inactive lane={lane} while active={active}");
                }
            }
        }
    }

    #[test]
    fn verified_ring_and_norm_edge_cases_match_contracts() {
        assert!(crate::verified::g4l_ring_ok(512, 512, 1, false, 512));
        assert!(!crate::verified::g4l_ring_ok(513, 512, 1, false, 512));
        assert!(crate::verified::g4l_ring_ok(514, 512, 1, true, 514));
        assert!(!crate::verified::g4l_ring_ok(514, 512, 1, true, 513));
        assert!(!crate::verified::g4l_ring_ok(512, 512, 1, true, 512));
        for bi in [false, true] {
            assert!(crate::verified::g4l_norm_allowed(1, true, bi, true));
            for fs in [false, true] {
                assert!(crate::verified::g4l_norm_allowed(1, false, bi, fs));
            }
        }
        assert!(crate::verified::g4l_norm_allowed(2, false, true, false));
        assert!(crate::verified::g4l_job_exclusive(true, false));
        assert!(crate::verified::g4l_job_exclusive(false, true));
        assert!(crate::verified::g4l_job_exclusive(true, true));
        assert!(!crate::verified::g4l_job_exclusive(false, false));
        assert!(crate::verified::g4l_lanes_allowed(
            false,
            crate::verified::G4LaneDrafter::G4LdAssist
        ));
        assert!(crate::verified::g4l_lanes_allowed(
            false,
            crate::verified::G4LaneDrafter::G4LdDFlash
        ));
    }
}
