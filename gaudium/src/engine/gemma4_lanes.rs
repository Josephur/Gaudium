//! Parallel-lane graph builders, memory planning, and `--build-cache` support for Gemma 4
//! (`--parallel N`).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use super::*;
use crate::core::lanes::step_chunk_counts;
use crate::engine::sampler as sg;
use crate::verified::g4v_add_part;

const IO_SCALAR: u64 = 256;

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

#[cfg(test)]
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
}

/// Device-memory plan and workspace summary for `n` parallel Gemma 4 lanes (`--build-cache`).
pub(super) struct G4LanePlan {
    pub specs: G4LaneSpecs,
    pub max_ws: u64,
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
        let _ = crate::engine::insight::plan_alternates(&names, &mut self.act_specs)
            .map_err(|e| format!("lanes: {e}"))?;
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
    ) -> Result<Self, String> {
        if !specs.sampled && verbose {
            eprintln!(
                "[gaudium] gemma4 lanes: on-card sampler unavailable (vocab {} / missing sampler kernels): sampled requests refused in lane mode",
                dims.vocab
            );
        }
        let n = specs.n;
        let kd = specs.family.spec_rows().1;
        let keys = lane_recipe_keys(&specs.family, n, max_chunks, specs.sampled, true);

        let t0 = Instant::now();
        let mut gbs = Vec::with_capacity(keys.len());
        for k in &keys {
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
        }
        if verbose {
            eprintln!(
                "[gaudium] gemma4 lanes: {n} lanes (kd={kd}), batched step recipes {hits} cached, {built} compiled ({:.1}s), max_ws={:.2} MiB",
                t0.elapsed().as_secs_f64(),
                mib(max_ws)
            );
        }
        Ok(Self { specs, max_ws })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_cache_recipes(
        &self,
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
            &self.specs.family,
            self.specs.n,
            max_chunks,
            self.specs.sampled,
            true,
        ) {
            let what = self.specs.family.name(sc, &key);
            let r = self
                .specs
                .family
                .graph(dims, sc, max_ctx, &key)?
                .compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile batched step {what}: {e}"))?;
            note(&r);
        }
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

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
                },
                act_specs: BTreeMap::new(),
                io_specs: io_specs(4, true, false),
                sp_lane_specs: spec::lane_state_specs(),
            },
            max_ws: MIN_SHARED_WORKSPACE_BYTES,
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

        use crate::core::hbm::HBM_HEADROOM_BYTES;
        use crate::core::lanes::plan_check;
        plan_check(4, ml.lane_bytes, ml.shared_bytes, (96u64 << 30) - HBM_HEADROOM_BYTES).unwrap();
        let shortfall = plan_check(4, ml.lane_bytes, ml.shared_bytes, (4u64 << 30) - HBM_HEADROOM_BYTES)
            .unwrap_err();
        assert!(shortfall > 0);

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
        let draft_rope_len_for = |drafter, max_ctx, kd| {
            crate::verified::g4l_draft_rope_limit(drafter, max_ctx, spec::dflash::ROPE_PAD, kd)
        };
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
            },
            act_specs: specs_act,
            io_specs: io_specs(4, true, false),
            sp_lane_specs: spec::lane_state_specs(),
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
        assert!(crate::core::lanes::plan_check(4, ml_wide.lane_bytes, ml_wide.shared_bytes, usable).is_err());
        assert!(crate::core::lanes::plan_check(4, ml_narrow.lane_bytes, ml_narrow.shared_bytes, usable).is_ok());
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
