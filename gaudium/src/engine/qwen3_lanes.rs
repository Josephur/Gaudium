//! Lanes of the dense Qwen3 / Qwen3.5 / Qwen3.8 engine (`--parallel N`): several requests at
//! once, each in a lane of its own, the decoding lanes stepped together in one launch.
//!
//! This is a child module of `engine::qwen3` (declared there with `#[path]`), so it reuses that
//! module's private graph helpers and engine fields without widening their visibility.
//!
//! What a lane owns: the K/V caches of every attention layer, the two ping-pong buffers of every
//! DeltaNet layer's recurrent and conv state, the prefix table with its kept positions, and the
//! per-request reset bookkeeping. They are planned up front for every lane (`load_or_plan`), so a
//! configuration of N lanes at the requested context either fits or is refused at load.
//!
//! The engine's own fields (`kv_addr`, `gdn_state`, `prefix`, ...) always hold one lane, the
//! active one; `activate` swaps another lane in. A lane's prefill is therefore the single-stream
//! prefill, unchanged, run with that lane active. It runs as one slice of the shared slice driver
//! (`engine::lane_slices`): decoding lanes get their owed steps between two prompts, not inside
//! one (the prefill keeps request state on the engine and runs tiles two in flight).
//!
//! One batched step `g_qwen_bstep_B{b}_C{nch}` decodes `b` lanes (slots `0..b`, any lanes in any
//! order) by one token each:
//! - the trunk (norms, every projection, the MLPs, the readout GEMM) runs once over `b` columns,
//!   so each weight is read from HBM once for all lanes (decode is bound by that read);
//! - per slot, on its own column: the attention core over the slot's lane cache at the slot's own
//!   cursor (`s{j}_cursor`), and the DeltaNet recurrence from the slot's lane state. Every slot
//!   covers `nch` chunks, the most any slot needs: a slot's chunks past its cursor are fully
//!   masked, which the softmax writes as `m = -1e30, s = 0, P = 0` and the combine adds as exact
//!   zeros, so a slot computes the bits it computes alone. The slot table is checked by the
//!   verified `ln_slot_fits` before every launch;
//! - the readout: the argmax per column, or (`g_qwen_sbstep_*`) per slot the on-card sampler
//!   with that lane's own parameters (`s{j}_samp_f` / `s{j}_samp_i`) at the slot's sequence index.
//!   One sampled slot selects the sampler graph for the batch. A greedy neighbour uses
//!   `F_GREEDY` there, with no cuts or noise and the same lowest-id tie break as argmax.
//!
//! Exactness: a slot's column goes through the same nodes as the single-stream step's one column;
//! what has to hold is that a GEMM's result for a column does not depend on how many columns the
//! launch has. That is measured on the card (each lane against the same request run alone).

use super::*;
use crate::core::lanes::step_chunk_counts;
#[cfg(test)]
use crate::core::lanes::{logits_col_span, slot_needs_host_pick, slot_uses_spec_req};

pub use crate::engine::shared::wave_names::{slot_pfx, tap_prefixes};

/// Name of a batched step recipe.
pub fn batched_step_name(b: u64, nch: u64, sampled: bool) -> String {
    format!("g_qwen_{}bstep_B{b}_C{nch}", if sampled { "s" } else { "" })
}

/// `b` columns of `x {d, b}` as `b` tensors `{d, 1}` (intermediates).
fn split_cols(
    gb: &mut GraphBuilder,
    x: TensorId,
    dt: SynDataType,
    d: u64,
    b: u64,
    name: &str,
) -> Vec<TensorId> {
    let parts: Vec<TensorId> = (0..b)
        .map(|j| gb.add_intermediate(format!("{name}_c{j}"), dt, &[d, 1]))
        .collect();
    gb.op_split(format!("{name}_split"), x, &parts, 1);
    parts
}

/// The batched decode step of `b` slots over `nch` KV chunks (see the module text).
pub fn build_batched_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    b: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> GraphBuilder {
    build_batched_step_graph_with_rope(spec, lmax, nch, b, elf_hashes, sampled, false)
}

/// Like [`build_batched_step_graph`], optionally giving each slot its own decoder RoPE tables
/// (`s{j}_rope_c` / `s{j}_rope_s`) when `per_lane_rope` is true so concurrent vision lanes keep
/// distinct M-RoPE rows.
pub fn build_batched_step_graph_with_rope(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    b: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
    per_lane_rope: bool,
) -> GraphBuilder {
    let mut gb = GraphBuilder::new(batched_step_name(b, nch, sampled));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let hid = spec.hidden;
    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[b]);
    let cursors: Vec<TensorId> = (0..b)
        .map(|j| {
            gb.add_persistent_tensor(format!("{}cursor", slot_pfx(j)), SynDataType::Int32, &[1])
        })
        .collect();
    let shared_rope = (!per_lane_rope).then(|| {
        (
            gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]),
            gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]),
        )
    });
    let slot_rope: Vec<(TensorId, TensorId)> = (0..b as usize)
        .map(|j| {
            let pfx = slot_pfx(j as u64);
            shared_rope.unwrap_or_else(|| {
                (
                    gb.get_or_add_persistent_tensor(
                        format!("{pfx}rope_c"),
                        SynDataType::Float,
                        &[128, lmax],
                    ),
                    gb.get_or_add_persistent_tensor(
                        format!("{pfx}rope_s"),
                        SynDataType::Float,
                        &[128, lmax],
                    ),
                )
            })
        })
        .collect();
    let slot = (spec.n_linear_layers() > 0)
        .then(|| gb.get_or_add_persistent_tensor("zero_slot", SynDataType::Int32, &[1]));

    let mut x = gb.add_persistent_tensor("x0", SynDataType::Bf16, &[hid, b]);
    gb.op_gather_bf16("embed", table, ids, x, 1);

    let mut h_pre: Option<TensorId> = None;
    let n_layers = spec.n_layers as usize;
    for l in 0..n_layers {
        let lpfx = format!("L{l}_");
        let (next_w, next_h) = if l + 1 < n_layers {
            (format!("L{}_w_in", l + 1), format!("L{}_h", l + 1))
        } else {
            ("w_final".to_string(), "h_final".to_string())
        };
        gb.set_fp8_weights(spec.fp8_weights); // [fp8 hook]
        let attn = if spec.is_full_attention_layer(l) {
            let (nh, dh) = (spec.n_heads, spec.head_dim);
            let (qg, k, v) = append_attn_proj(&mut gb, spec, x, h_pre, &lpfx, b);
            let qgs = split_cols(
                &mut gb,
                qg,
                SynDataType::Bf16,
                spec.qg_dim(),
                b,
                &format!("{lpfx}qg"),
            );
            let ks = split_cols(
                &mut gb,
                k,
                SynDataType::Bf16,
                spec.kv_dim(),
                b,
                &format!("{lpfx}k"),
            );
            let vs = split_cols(
                &mut gb,
                v,
                SynDataType::Bf16,
                spec.kv_dim(),
                b,
                &format!("{lpfx}v"),
            );
            // every slot on its own rows, cursor and caches, stage by stage across the slots
            let slots: Vec<AttnSlot> = (0..b as usize)
                .map(|j| AttnSlot {
                    qg: qgs[j],
                    k: ks[j],
                    v: vs[j],
                    cursor: cursors[j],
                    rope_c: slot_rope[j].0,
                    rope_s: slot_rope[j].1,
                    spfx: format!("{}{lpfx}", slot_pfx(j as u64)),
                    t: 1,
                })
                .collect();
            let cores = append_attn_core_slots(&mut gb, spec, &slots, &lpfx, nch);
            let core = gb.add_intermediate(format!("{lpfx}core"), SynDataType::Bf16, &[nh * dh, b]);
            gb.op_concat(format!("{lpfx}core_cat"), &cores, core, 1);
            add_linear_bf16(
                &mut gb,
                core,
                &format!("{lpfx}W_o"),
                nh * dh,
                hid,
                b,
                &format!("{lpfx}attn"),
            )
        } else {
            let (hv, dl) = (spec.gdn_v_heads, spec.gdn_v_dim);
            let (qkvz, ba) = append_linear_proj(&mut gb, spec, x, h_pre, &lpfx, b);
            let qs = split_cols(
                &mut gb,
                qkvz,
                SynDataType::Bf16,
                spec.gdn_qkvz_dim(),
                b,
                &format!("{lpfx}qkvz"),
            );
            let bs = split_cols(
                &mut gb,
                ba,
                SynDataType::Bf16,
                spec.gdn_ba_dim(),
                b,
                &format!("{lpfx}ba"),
            );
            let cores: Vec<TensorId> = (0..b as usize)
                .map(|j| {
                    let spfx = format!("{}{lpfx}", slot_pfx(j as u64));
                    append_gdn_core(
                        &mut gb,
                        spec,
                        qs[j],
                        bs[j],
                        slot.expect("zero_slot declared for hybrid models"),
                        &lpfx,
                        &spfx,
                        1,
                    )
                })
                .collect();
            let core = gb.add_intermediate(format!("{lpfx}core"), SynDataType::Bf16, &[hv * dl, b]);
            gb.op_concat(format!("{lpfx}core_cat"), &cores, core, 1);
            add_linear_bf16(
                &mut gb,
                core,
                &format!("{lpfx}W_o"),
                hv * dl,
                hid,
                b,
                &format!("{lpfx}attn"),
            )
        };
        let (out_x, next) = append_post_and_mlp(
            &mut gb,
            spec,
            x,
            attn,
            &lpfx,
            b,
            true,
            Some((next_w.as_str(), next_h.as_str())),
        );
        x = out_x;
        h_pre = next;
    }
    let h_final = h_pre.expect("fused final norm produced by last layer");
    let logits = crate::engine::lm_head::add_lm_head(&mut gb, spec, h_final, b, "logits", true);
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, b]);
    if sampled {
        let cols = split_cols(&mut gb, logits, SynDataType::Bf16, spec.vocab, b, "logits");
        let toks: Vec<TensorId> = (0..b as usize)
            .map(|j| {
                let sp = slot_pfx(j as u64);
                let tok = gb.add_intermediate(format!("{sp}tokens"), SynDataType::Int32, &[1, 1]);
                let at = crate::engine::sampler::SamplerAt {
                    base: cursors[j],
                    off: 1,
                    role: 0,
                };
                crate::engine::sampler::append_sampler_as(
                    &mut gb,
                    cols[j],
                    spec.vocab,
                    1,
                    &at,
                    &format!("{sp}tokens"),
                    &format!("{sp}samp_f"),
                    &format!("{sp}samp_i"),
                    Some(tok),
                )
            })
            .collect();
        gb.op_concat("tokens_cat", &toks, tokens, 1);
    } else {
        gb.op_argmax_bf16("argmax", logits, tokens, 0);
    }
    gb
}

/// A tensor of a batched step bound to the lane in one of its slots: `(slot, the lane's own
/// name of the buffer)`: its caches and states (by their single-stream names), its cursor and
/// its sampler parameters.
pub fn slot_bound(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix('s')?;
    let sep = rest.find('_')?;
    let j: usize = rest[..sep].parse().ok()?;
    let own = &rest[sep + 1..];
    let lane_owned = matches!(own, "cursor" | "samp_f" | "samp_i" | "rope_c" | "rope_s")
        || is_kv_tensor(own)
        || is_gdn_state_tensor(own);
    lane_owned.then_some((j, own))
}

/// The step's inputs and outputs written and read by the host every step.
fn is_step_io(name: &str) -> bool {
    matches!(name, "ids" | "tokens")
}

/// Which batched step a loaded engine's lanes take.
#[derive(Debug, Clone)]
pub(super) enum LaneFamily {
    /// Plain decode, one row per slot ([`build_batched_step_graph`]; the kernels' hashes).
    K0 {
        hashes: Vec<(String, String)>,
        per_lane_rope: bool,
    },
    /// Speculative: verify rows, accept and the drafter's next block per slot (`spec::lanes`).
    Spec(spec::lanes::SpecLaneGraph),
}

impl LaneFamily {
    /// The plain family's kernel hashes: the trunk's, and the sampler's when it is there.
    pub fn k0(
        trunk: &[(String, String)],
        kenv: &KernelEnv,
        sampler: bool,
        per_lane_rope: bool,
    ) -> Result<Self, String> {
        let mut hashes = trunk.to_vec();
        if sampler {
            for (k, h) in kenv.fingerprint_hashes(crate::engine::sampler::SAMPLER_ELFS)? {
                if !hashes.iter().any(|(e, _)| *e == k) {
                    hashes.push((k, h));
                }
            }
        }
        Ok(Self::K0 {
            hashes,
            per_lane_rope,
        })
    }

    pub(super) fn graph(&self, spec: &ModelSpec, lmax: u64, key: &StepKey) -> GraphBuilder {
        let (ts, nch, sampled) = (&key.0, key.1, key.2);
        match self {
            Self::K0 {
                hashes,
                per_lane_rope,
            } => build_batched_step_graph_with_rope(
                spec,
                lmax,
                nch,
                ts.len() as u64,
                hashes,
                sampled,
                *per_lane_rope,
            ),
            Self::Spec(g) => g.build(spec, ts, nch, sampled),
        }
    }

    fn name(&self, key: &StepKey) -> String {
        let (ts, nch, sampled) = (&key.0, key.1, key.2);
        match self {
            Self::K0 { .. } => batched_step_name(ts.len() as u64, nch, sampled),
            Self::Spec(g) => {
                spec::lanes::batched_spec_name(
                    g.draft.tag(),
                    ts,
                    nch,
                    sampled,
                    spec::replay::enabled(&g.hashes),
                )
            }
        }
    }

    /// Rows a slot writes per step at its narrow and at its wide width (the same without a
    /// width of its own per lane).
    fn rows(&self) -> (u64, u64) {
        match self {
            Self::K0 { .. } => (1, 1),
            Self::Spec(g) => (g.narrow, g.wide),
        }
    }

    /// The slot rows of every step of `b` slots (widest first).
    fn slot_rows(&self, b: u64) -> Vec<Vec<u64>> {
        match self {
            Self::K0 { .. } => vec![vec![1; b as usize]],
            Self::Spec(g) => g.slot_rows(b),
        }
    }

    /// Keep the pair in the first bucket of a two-lane DSpine deployment. Other
    /// shapes use the independent launches, including during a chunk transition.
    fn pairs_plain(&self, n: usize) -> bool {
        n == 2 && matches!(self, Self::Spec(g)
            if matches!(g.draft, spec::lanes::LaneDraft::DSpine(_))
                && matches!(g.narrow, 8 | 16) && matches!(g.wide, 8 | 16)
                && spec::replay::enabled(&g.hashes))
    }

    fn planned_rows(&self, n: usize, b: u64, nch: u64) -> Vec<Vec<u64>> {
        let mut rows = self.slot_rows(b);
        if b == 2 && nch == 1 && self.pairs_plain(n) {
            for mut shape in self.slot_rows(1) {
                shape.push(1);
                rows.push(shape);
            }
        }
        rows
    }

    /// Is this tensor bound to a slot's lane?
    fn bound(&self, name: &str) -> bool {
        match self {
            Self::K0 { .. } => slot_bound(name).is_some(),
            Self::Spec(_) => spec::lanes::spec_slot_bound(name).is_some(),
        }
    }
}

/// The plan of the lanes beside the single-stream engine, before anything is allocated.
pub(super) struct LanePlan {
    pub n: usize,
    /// Buffers of the batched steps (scratch shared by every lane), by name.
    pub act_specs: BTreeMap<String, u64>,
    /// Step inputs / outputs and per-lane sampler parameters, in bytes (`io_names`, one
    /// buffer each).
    pub io_bytes: u64,
    /// Recipes compiled at load (their workspaces are part of the plan).
    pub eager: Vec<(StepKey, CompiledRecipe)>,
    /// Fallback batched `K = 0` recipes compiled at load when `family` is speculative.
    pub k0_eager: Vec<(StepKey, CompiledRecipe)>,
    pub max_ws: u64,
    pub sampled: bool,
    pub k0_sampled: bool,
    pub family: LaneFamily,
    pub k0_family: Option<LaneFamily>,
    /// Step taps: the batched steps' tapped tensors (`add_tap_buffers`).
    pub tap_tensors: Vec<String>,
}

/// Bytes of one scalar buffer of the step io (each one its own 256-aligned buffer).
pub const IO_SCALAR: u64 = 256;

/// The step io buffers of `n` lanes: the ids and tokens of a step, one cursor per slot, and two
/// sampler parameter buffers per lane.
pub fn io_names(n: usize) -> Vec<String> {
    let mut v = vec!["io_ids".to_string(), "io_tokens".to_string()];
    v.extend((0..n).map(|j| format!("io_cursor{j}")));
    for l in 0..n {
        v.push(format!("io_samp_f{l}"));
        v.push(format!("io_samp_i{l}"));
    }
    v
}

fn collect_act_specs(
    act_specs: &mut BTreeMap<String, u64>,
    widest: &GraphBuilder,
    family: &LaneFamily,
    weights: &dyn Fn(&str) -> bool,
) {
    for (name, _dt, _dims, bytes) in widest.persistent_tensor_specs() {
        if weights(&name)
            || crate::engine::sampler::is_sampler_param(&name)
            || family.bound(&name)
            || is_step_io(&name)
        {
            continue;
        }
        act_specs
            .entry(name)
            .and_modify(|prev| *prev = crate::core::lanes::shared_buf_bytes(*prev, bytes))
            .or_insert(bytes);
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_family_recipes(
    family: &LaneFamily,
    n: usize,
    spec: &ModelSpec,
    lmax: u64,
    max_chunks: u64,
    sampler: bool,
    api: &Arc<SynapseApi>,
    cache: &RecipeCache,
    driver_version: &str,
    compile_all: bool,
) -> Result<(Vec<(StepKey, CompiledRecipe)>, u64, u64, u64), String> {
    let resident_keys = recipe_keys(family, n, max_chunks, sampler, false);
    let cache_keys = compile_all.then(|| recipe_keys(family, n, max_chunks, sampler, true));
    let keys = cache_keys.as_deref().unwrap_or(&resident_keys);
    let describe = |i: usize| -> GraphBuilder { family.graph(spec, lmax, &keys[i]) };
    let mut cached = crate::synapse::graph::load_cached_parallel(
        keys.len(),
        crate::synapse::graph::recipe_load_threads(),
        api,
        cache,
        driver_version,
        describe,
    );
    let (mut hits, mut built, mut max_ws) = (0u64, 0u64, 0u64);
    let mut eager = Vec::with_capacity(keys.len());
    for (i, key) in keys.iter().enumerate() {
        let r = match std::mem::replace(&mut cached[i], Ok(None)) {
            Ok(Some(r)) => r,
            _ => describe(i)
                .compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile batched step {}: {e}", family.name(key)))?,
        };
        if r.from_cache {
            hits += 1;
        } else {
            built += 1;
        }
        if cache_keys.is_none() || resident_keys.contains(key) {
            max_ws = crate::core::lanes::shared_buf_bytes(max_ws, r.ws_size);
            eager.push((key.clone(), r));
        }
    }
    Ok((eager, max_ws, hits, built))
}

#[allow(clippy::too_many_arguments)]
fn compile_family_chunks(
    family: &LaneFamily,
    n: usize,
    spec: &ModelSpec,
    lmax: u64,
    buckets: &[u64],
    sampled: bool,
    eager: &[(StepKey, CompiledRecipe)],
    api: &Arc<SynapseApi>,
    cache: &RecipeCache,
    driver_version: &str,
    label: &str,
    verbose: bool,
) -> Result<(), String> {
    let families: &[bool] = if sampled { &[false, true] } else { &[false] };
    let mut keys = Vec::new();
    for &samp in families {
        for &nch in buckets {
            for b in 1..=n as u64 {
                for ts in family.planned_rows(n, b, nch) {
                    let key = (ts, nch, samp);
                    if !eager.iter().any(|(k, _)| k == &key) {
                        keys.push(key);
                    }
                }
            }
        }
    }
    if keys.is_empty() {
        return Ok(());
    }
    let t0 = Instant::now();
    let describe = |i: usize| -> GraphBuilder { family.graph(spec, lmax, &keys[i]) };
    let mut cached = crate::synapse::graph::load_cached_parallel(
        keys.len(),
        crate::synapse::graph::recipe_load_threads(),
        api,
        cache,
        driver_version,
        describe,
    );
    let (mut hits, mut built) = (0u64, 0u64);
    for (i, key) in keys.iter().enumerate() {
        let r = match std::mem::replace(&mut cached[i], Ok(None)) {
            Ok(Some(r)) => r,
            _ => describe(i)
                .compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile batched step {}: {e}", family.name(key)))?,
        };
        if r.from_cache {
            hits += 1;
        } else {
            built += 1;
        }
    }
    if verbose {
        eprintln!(
            "[gaudium] lanes{label}: {} chunk bucket(s), batched step recipes {hits} from the cache, {built} compiled ({:.1}s)",
            buckets.len(),
            t0.elapsed().as_secs_f64(),
        );
    }
    Ok(())
}

impl LanePlan {
    fn collect_buffers(
        n: usize,
        spec: &ModelSpec,
        lmax: u64,
        max_chunks: u64,
        family: &LaneFamily,
        sampler: bool,
        k0: Option<(&LaneFamily, bool)>,
        weights: &dyn Fn(&str) -> bool,
    ) -> (BTreeMap<String, u64>, u64) {
        let widest = family.graph(spec, lmax, &(vec![family.rows().1; n], max_chunks, sampler));
        let mut act_specs = BTreeMap::new();
        collect_act_specs(&mut act_specs, &widest, family, weights);
        if let Some((k0_fam, k0_samp)) = k0 {
            let k0_widest = k0_fam.graph(spec, lmax, &(vec![1; n], max_chunks, k0_samp));
            collect_act_specs(&mut act_specs, &k0_widest, k0_fam, weights);
        }
        let io_bytes = crate::verified::ln_lane_io_bytes(io_names(n).len() as u64, IO_SCALAR);
        (act_specs, io_bytes)
    }

    /// Builds the activation and I/O buffer layout for `n` lanes without compiling Synapse
    /// recipes, for host-side HBM planning and memory reporting.
    pub fn host_plan(
        n: usize,
        spec: &ModelSpec,
        lmax: u64,
        max_chunks: u64,
        family: LaneFamily,
        sampler: bool,
        weights: &dyn Fn(&str) -> bool,
    ) -> Self {
        let (act_specs, io_bytes) =
            Self::collect_buffers(n, spec, lmax, max_chunks, &family, sampler, None, weights);
        Self {
            n,
            act_specs,
            io_bytes,
            eager: Vec::new(),
            k0_eager: Vec::new(),
            max_ws: 0,
            sampled: sampler,
            k0_sampled: sampler,
            family,
            k0_family: None,
            tap_tensors: Vec::new(),
        }
    }

    /// Plans `n` lanes: the buffers of the widest batched step (`n` slots, every chunk), and the
    /// recipes a load compiles (every width at one chunk, and the widest at every chunk, which
    /// sizes the shared workspace). `weights`: names the single-stream engine binds as weights.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        n: usize,
        spec: &ModelSpec,
        lmax: u64,
        max_chunks: u64,
        family: LaneFamily,
        sampler: bool,
        k0: Option<(LaneFamily, bool)>,
        weights: &dyn Fn(&str) -> bool,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        verbose: bool,
        compile_all: bool,
        fresh: bool,
    ) -> Result<Self, String> {
        // a profiled load compiles its batched recipes here (node names reach a trace only from
        // recipes compiled in the process); the engine's other recipes still load from the cache
        let off = RecipeCache::disabled();
        let cache = if fresh { &off } else { cache };
        let (act_specs, io_bytes) = Self::collect_buffers(
            n,
            spec,
            lmax,
            max_chunks,
            &family,
            sampler,
            k0.as_ref().map(|(f, s)| (f, *s)),
            weights,
        );
        // All slot shapes at one chunk (all buckets with `compile_all`), and the widest
        // step at the largest chunk count to size the workspace.
        let t0 = Instant::now();
        let (eager, mut max_ws, mut hits, mut built) = compile_family_recipes(
            &family,
            n,
            spec,
            lmax,
            max_chunks,
            sampler,
            api,
            cache,
            driver_version,
            compile_all,
        )?;
        let mut k0_eager = Vec::new();
        let mut k0_family = None;
        let mut k0_sampled = sampler;
        if let Some((k0_fam, k0_samp)) = k0 {
            let (ke, kws, kh, kb) = compile_family_recipes(
                &k0_fam,
                n,
                spec,
                lmax,
                max_chunks,
                k0_samp,
                api,
                cache,
                driver_version,
                compile_all,
            )?;
            max_ws = crate::core::lanes::shared_buf_bytes(max_ws, kws);
            hits += kh;
            built += kb;
            k0_eager = ke;
            k0_family = Some(k0_fam);
            k0_sampled = k0_samp;
        }
        if verbose {
            eprintln!(
                "[gaudium] lanes: {n} lanes, batched step recipes {hits} from the cache, {built} compiled ({:.1}s); largest workspace {:.2} MiB; step buffers {:.2} GiB",
                t0.elapsed().as_secs_f64(),
                max_ws as f64 / (1024.0 * 1024.0),
                act_specs
                    .values()
                    .fold(0, |acc, &b| crate::verified::ln_lane_bufs_add(acc, b)) as f64
                    / (1024.0 * 1024.0 * 1024.0)
            );
        }
        Ok(Self {
            n,
            act_specs,
            io_bytes,
            eager,
            k0_eager,
            max_ws,
            sampled: sampler,
            k0_sampled,
            family,
            k0_family,
            tap_tensors: Vec::new(),
        })
    }

    /// Step taps: adds the further buffers of the batched steps' tapped tensors (`w.tensors` as
    /// the steps name them: the rows every slot shares, and each slot's query block) to the step
    /// buffers. A tapped tensor no batched step has is refused.
    pub(super) fn add_tap_buffers(&mut self, w: &crate::engine::insight::Want) -> Result<ins_rt::CoreRead, String> {
        let names = crate::engine::insight::path_tensors(&w.tensors, &tap_prefixes(self.n), &self.act_specs);
        for t in &w.tensors {
            if !names.iter().any(|n| n.ends_with(t.as_str())) {
                return Err(format!("the batched steps of the lanes have no tensor {t} to tap"));
            }
        }
        let lens = crate::engine::insight::plan_alternates(&names, &mut self.act_specs)
            .map_err(|e| format!("lanes: {e}"))?;
        self.tap_tensors = names;
        Ok(lens)
    }

    /// Bytes of the step buffers and the io, as the act arena allocates them.
    pub fn act_bytes(&self) -> u64 {
        // (the io first, then every step buffer as the arena allocates it)
        self.act_specs
            .values()
            .fold(self.io_bytes, |acc, &b| crate::verified::ln_lane_bufs_add(acc, b))
    }

    /// Precompiles the batched step recipes for each KV chunk bucket touched by `chunks`
    /// (`--build-cache-chunks`) that was not already compiled in `self.eager`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compile_chunks(
        &self,
        spec: &ModelSpec,
        lmax: u64,
        max_chunks: u64,
        chunks: &[u64],
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        verbose: bool,
    ) -> Result<(), String> {
        let mut buckets: Vec<u64> = chunks
            .iter()
            .map(|&nch| crate::core::lanes::step_chunks(nch, max_chunks))
            .collect();
        buckets.sort_unstable();
        buckets.dedup();
        compile_family_chunks(
            &self.family,
            self.n,
            spec,
            lmax,
            &buckets,
            self.sampled,
            &self.eager,
            api,
            cache,
            driver_version,
            "",
            verbose,
        )?;
        if let Some(k0_fam) = &self.k0_family {
            compile_family_chunks(
                k0_fam,
                self.n,
                spec,
                lmax,
                &buckets,
                self.k0_sampled,
                &self.k0_eager,
                api,
                cache,
                driver_version,
                " (K=0)",
                verbose,
            )?;
        }
        Ok(())
    }
}

/// Key of a batched step recipe: every slot's rows (widest first), the chunk count, sampled.
pub(super) type StepKey = (Vec<u64>, u64, bool);

fn recipe_keys(
    family: &LaneFamily,
    n: usize,
    max_chunks: u64,
    sampled: bool,
    all_chunks: bool,
) -> Vec<StepKey> {
    let mut keys = Vec::new();
    let families: &[bool] = if sampled { &[false, true] } else { &[false] };
    let chunks = if all_chunks {
        step_chunk_counts(max_chunks)
    } else {
        vec![1]
    };
    for &samp in families {
        for &nch in &chunks {
            for b in 1..=n as u64 {
                for ts in family.planned_rows(n, b, nch) {
                    keys.push((ts, nch, samp));
                }
            }
        }
        if !all_chunks && max_chunks > 1 {
            keys.push((vec![family.rows().1; n], max_chunks, samp));
        }
    }
    keys
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_slots_in_a_sampled_batch_take_the_first_tie_and_keep_the_greedy_walk() {
        use crate::fp8::f32_to_bf16_rne;
        use crate::sampler::{ds_cwalk, sample_row, SampleParams};
        let mut row = vec![f32_to_bf16_rne(-3.0); 4096];
        for id in [3073, 1024, 127] {
            row[id] = f32_to_bf16_rne(-0.5);
        }
        let scores: Vec<f32> = (0..5 * 16 * 16).map(|i| (i % 5) as f32).collect();
        let ids: Vec<i32> = (1000..1000 + 6 * 16).collect();
        let plain = SampleParams::default().to_dev(4096);
        let walk = ds_cwalk(&scores, &ids, &[1.0; 5], 5, &plain, 0);
        for seed in [0, 111, u64::MAX] {
            let p = Qwen3GenParams {
                seed, coupled: true, temperature: 0.0, draft_trunc: true, top_k: 20,
                top_p: 0.8, min_p: 0.05, ..Default::default()
            };
            let greedy = samp_rt::dev_params(&p, 4096);
            for pos in [0, 1, 262_000] {
                for search in [false, true] {
                    assert_eq!(sample_row(&row, &greedy, 0, pos, search).token, 127);
                }
                assert_eq!(ds_cwalk(&scores, &ids, &[1.0; 5], 5, &greedy, pos), walk);
            }
        }
    }

    #[test]
    fn sampled_dspine_reads_only_the_assigned_slots_sampler_parameters() {
        use spec::dspine::{tests::CFG_27B, DSpineCfg};
        let draft = spec::lanes::LaneDraft::DSpine(DSpineCfg::from_json(CFG_27B).unwrap());
        let hashes = [(spec::replay::GDNR_ELF.to_owned(), "test".to_owned())];
        for ts in [[16, 8], [8, 1]] {
            let step = spec::lanes::build_batched_spec_step_graph(
                &qwen38_27b_spec(), 8192, 1, &ts, 16, &draft, &hashes, true,
            );
            let views = step.node_io_views();
            for guid in ["gaudium_samp_gumbel", "gaudium_ds_cwalk"] {
                let mut used = [0, 0];
                for node in views.iter().filter(|v| v.guid == guid) {
                    let mut params = node.inputs.iter().filter(|x| {
                        x.name.ends_with("samp_f") || x.name.ends_with("samp_i")
                    }).map(|x| slot_bound(x.name).unwrap().0);
                    let slot = params.next().expect("per-slot sampler parameters");
                    assert!(params.all(|s| s == slot));
                    used[slot] += 1;
                }
                let plain = ts[1] == 1 && guid == "gaudium_ds_cwalk";
                assert_eq!(used, [1, usize::from(!plain)], "{ts:?}, {guid}");
            }
        }
    }

    fn qwen38_27b_spec() -> ModelSpec {
        ModelSpec::from_config_json(
            r#"{"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
              "text_config": {"model_type": "qwen3_5_text", "hidden_size": 5120,
                "intermediate_size": 17408, "num_hidden_layers": 64, "num_attention_heads": 24,
                "num_key_value_heads": 4, "head_dim": 256, "vocab_size": 248320,
                "rms_norm_eps": 1e-6, "full_attention_interval": 4, "linear_num_key_heads": 16,
                "linear_num_value_heads": 48, "linear_key_head_dim": 128,
                "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
                "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}}}"#,
        )
        .unwrap()
    }

    #[test]
    fn batched_step_with_fp8_kv_gives_each_slot_its_caches_and_shares_each_layers_scale_table() {
        let mut spec = qwen38_27b_spec();
        spec.kv_dtype = crate::verified::KvDtype::KvFp8;
        let elfs = vec![("GAUDIUM_GDNS_ELF".to_string(), "aa".to_string())];
        let g = build_batched_step_graph(&spec, 16384, 2, 3, &elfs, false);
        let specs = g.persistent_tensor_specs();
        let find = |n: &str| specs.iter().find(|s| s.0 == n);
        // one scale table per attention layer, a layer table bound like the weights
        let table = find("L3_kv8").expect("layer 3's scale table");
        assert!(is_weight_or_table("L3_kv8"));
        assert!(slot_bound("L3_kv8").is_none());
        for j in 0..3 {
            assert!(find(&format!("s{j}_L3_kv8")).is_none(), "no per-slot table");
            let k = find(&format!("s{j}_L3_kcache")).expect("the slot's cache");
            assert_eq!(k.1, SynDataType::Fp8_143, "FP8 caches per slot");
            assert_eq!(slot_bound(&format!("s{j}_L3_kcache")).map(|b| b.0), Some(j));
        }
        // the same table as the single-stream step's
        let solo = build_decode_step_graph(&spec, 16384, 2, &elfs);
        let s = solo.persistent_tensor_specs();
        let solo_table = s.iter().find(|x| x.0 == "L3_kv8").expect("solo table");
        assert_eq!((table.1, &table.2, table.3), (solo_table.1, &solo_table.2, solo_table.3));
    }

    #[test]
    fn batched_step_shares_the_trunk_and_gives_each_slot_its_own_lane_buffers() {
        let spec = qwen38_27b_spec();
        let elfs = vec![("GAUDIUM_GDNS_ELF".to_string(), "aa".to_string())];
        let g = build_batched_step_graph(&spec, 16384, 2, 3, &elfs, false);
        assert_eq!(g.recipe_name(), "g_qwen_bstep_B3_C2");
        let specs = g.persistent_tensor_specs();
        let all = g.all_tensor_specs();
        let dims = |n: &str| specs.iter().find(|s| s.0 == n).map(|s| s.2.clone());
        let all_dims = |n: &str| all.iter().find(|s| s.0 == n).map(|s| s.2.clone());
        // one weight set, read by the trunk over 3 columns
        assert_eq!(dims("L0_W_qkvz").map(|d| d.len()), Some(2));
        assert_eq!(all_dims("L3_qg"), Some(vec![spec.qg_dim(), 3]));
        assert_eq!(dims("ids"), Some(vec![3]));
        assert_eq!(dims("tokens"), Some(vec![1, 3]));
        // per slot: its own cursor, caches (two chunks) and states
        for j in 0..3 {
            assert_eq!(dims(&format!("s{j}_cursor")), Some(vec![1]));
            assert_eq!(dims(&format!("s{j}_L3_kcache")), Some(vec![256, 4096, 8]));
            assert!(dims(&format!("s{j}_L0_S_in")).is_some());
        }
        assert!(dims("s3_cursor").is_none());
        // the solo step's weight names, no new weight
        let solo = build_decode_step_graph(&spec, 16384, 2, &elfs);
        for (name, ..) in solo.persistent_tensor_specs() {
            if is_weight_or_table(&name) {
                assert!(dims(&name).is_some(), "{name}");
            }
        }
        for (name, ..) in &specs {
            if is_weight_or_table(name) {
                assert!(solo.find_persistent_tensor(name).is_some(), "{name}");
            }
        }
        // what binds to a lane, by the lane's own buffer names
        assert_eq!(slot_bound("s2_L3_kcache"), Some((2, "L3_kcache")));
        assert_eq!(slot_bound("s0_L0_S_in"), Some((0, "L0_S_in")));
        assert_eq!(slot_bound("s1_cursor"), Some((1, "cursor")));
        assert_eq!(slot_bound("s1_L3_scores"), None);
        assert_eq!(slot_bound("samp_rsel"), None);
        let nodes = g.node_io_views();
        let count = |guid: &str| nodes.iter().filter(|n| n.guid == guid).count();
        assert_eq!(count("gaudium_attn_prep"), 16 * 3);
        assert_eq!(count("gaudium_gdn_f32"), 48 * 3);
        assert_eq!(count("argmax_fwd_bf16"), 1);
    }

    #[test]
    fn sampled_batched_step_reads_each_lanes_parameters_at_its_cursor() {
        let spec = qwen38_27b_spec();
        let g = build_batched_step_graph(&spec, 16384, 1, 2, &[], true);
        assert_eq!(g.recipe_name(), "g_qwen_sbstep_B2_C1");
        let views = g.node_io_views();
        let gum: Vec<_> = views
            .iter()
            .filter(|n| n.guid == "gaudium_samp_gumbel")
            .collect();
        assert_eq!(gum.len(), 2);
        for (j, n) in gum.iter().enumerate() {
            assert_eq!(n.inputs[2].name, format!("s{j}_cursor"));
            assert_eq!(n.inputs[3].name, format!("s{j}_samp_f"));
            assert_eq!(n.inputs[4].name, format!("s{j}_samp_i"));
        }
        assert!(!views.iter().any(|n| n.guid == "argmax_fwd_bf16"));
    }

    #[test]
    fn moe_k0_batched_steps_cover_dense_routed_greedy_sampled_packed_and_hot() {
        use crate::model_spec::MoeSlots;
        use crate::verified::MpPlan;

        let mut base = crate::engine::moe::tests::qwen36_moe_spec();
        base.fp8_weights = true;
        let elfs = vec![
            ("GAUDIUM_MOEACT_ELF".into(), "a".into()),
            ("GAUDIUM_MOEEXPAND_ELF".into(), "b".into()),
            ("GAUDIUM_MOEEXPAND2_ELF".into(), "c".into()),
            ("GAUDIUM_MOEPACKIDS_ELF".into(), "d".into()),
            ("GAUDIUM_MOEHOTSTAGE_ELF".into(), "e".into()),
            ("GAUDIUM_MOEHOTKEEP_ELF".into(), "f".into()),
        ];

        let configs = [
            ("dense", false, MpPlan::MpPlain, 0u64, 0u64, 4usize),
            ("routed", true, MpPlan::MpPlain, 0, 0, 4),
            ("routed-multi-group", true, MpPlan::MpPlain, 0, 0, 12),
            ("routed-packed", true, MpPlan::MpPacked(base.n_layers), 0, 0, 4),
            ("routed-hot", true, MpPlan::MpPacked(base.n_layers), 64, 16, 4),
        ];

        for (label, routed, pack, hot, hot_rows, b) in configs {
            let mut spec = base.clone();
            spec.moe_routed = routed;
            spec.moe_slots = MoeSlots {
                pack,
                hot,
                hot_rows,
                ..Default::default()
            };
            for sampled in [false, true] {
                let g = build_batched_step_graph(&spec, 8192, 2, b as u64, &elfs, sampled);
                let solo = build_decode_step_graph(&spec, 8192, 2, &elfs);
                let mut written = std::collections::BTreeSet::new();
                for n in g.node_io_views() {
                    for o in &n.outputs {
                        let kept = is_kv_tensor(&o.name) || o.name.ends_with("_HSTATE");
                        assert!(
                            written.insert(o.name.to_string()) || kept,
                            "{label} sampled={sampled}: duplicate write {}",
                            o.name
                        );
                    }
                }
                let specs = g.persistent_tensor_specs();
                let dims = |n: &str| specs.iter().find(|s| s.0 == n).map(|s| s.2.clone());
                assert_eq!(dims("ids"), Some(vec![b as u64]), "{label}");
                let readers = |gb: &GraphBuilder, w: &str| {
                    gb.node_io_views()
                        .iter()
                        .filter(|n| n.inputs.iter().any(|t| t.name == w))
                        .count()
                };
                // Every solo trunk weight/table (including EQ*, ES*, HW*, HSTATE, W_router, W_sgate)
                // is recognized by is_weight_or_table and read at most as expected cleanly.
                let mut saw_eq = false;
                let mut saw_hw = false;
                for (name, ..) in solo.persistent_tensor_specs() {
                    if is_weight_or_table(&name) {
                        assert!(dims(&name).is_some(), "{label}: missing weight {name}");
                        if name.starts_with("L39_EQ") || name.starts_with("L39_ES") {
                            saw_eq = true;
                        }
                        if name.starts_with("L39_HW") || name == "L39_HSTATE" {
                            saw_hw = true;
                        }
                    }
                    if name.starts_with("L3_W_") {
                        assert_eq!(readers(&g, &name), readers(&solo, &name), "{label} {name}");
                    }
                }
                assert_eq!(saw_eq, matches!(pack, MpPlan::MpPacked(_)), "{label}");
                assert_eq!(saw_hw, hot > 0, "{label}");
                for (name, ..) in &specs {
                    if name.contains("_EQ")
                        || name.contains("_ES")
                        || name.contains("_HW")
                        || name.ends_with("_HSTATE")
                        || name.contains("_EW")
                    {
                        assert!(
                            is_weight_or_table(name),
                            "{label}: tensor {name} must classify as weight/table"
                        );
                    }
                }
                if sampled {
                    let gum: Vec<_> = g
                        .node_io_views()
                        .into_iter()
                        .filter(|n| n.guid == "gaudium_samp_gumbel")
                        .collect();
                    assert_eq!(gum.len(), b, "{label}");
                    for (j, n) in gum.iter().enumerate() {
                        assert_eq!(n.inputs[2].name, format!("s{j}_cursor"));
                        assert_eq!(n.inputs[3].name, format!("s{j}_samp_f"));
                        assert_eq!(n.inputs[4].name, format!("s{j}_samp_i"));
                    }
                }
            }
        }
    }

    #[test]
    fn moe_lanes_mem_report_accounts_for_all_categories() {
        use crate::engine::mem_report::{trunk_weight_part, MemReport};
        use crate::model_spec::MoeSlots;
        use crate::verified::{ln_lane_arena_bytes, ln_lane_bufs_add, ln_lane_io_bytes, HbmCat, MpPlan};

        let align256 = |b: u64| super::align_up(b, 256);
        let mut base = crate::engine::moe::tests::qwen36_moe_spec();
        base.fp8_weights = true;
        let max_ctx = 8192u64;
        let max_chunks = 2u64;
        let n_lanes = 4usize;

        for (label, routed, pack, hot, hot_rows) in [
            ("dense-k0", false, MpPlan::MpPlain, 0u64, 0u64),
            ("routed-k0", true, MpPlan::MpPlain, 0, 0),
            ("routed-packed-k0", true, MpPlan::MpPacked(base.n_layers), 0, 0),
            ("routed-hot-k0", true, MpPlan::MpPacked(base.n_layers), 64, 16),
        ] {
            let mut spec = base.clone();
            spec.moe_routed = routed;
            spec.moe_slots = MoeSlots {
                pack,
                hot,
                hot_rows,
                ..Default::default()
            };
            let solo = build_decode_step_graph(&spec, max_ctx, max_chunks, &[]);
            let mut weight_specs = BTreeMap::new();
            let mut kv_specs = BTreeMap::new();
            let mut step_act_specs = BTreeMap::new();
            let mut ring_bytes = 0u64;
            for (name, _dt, _dims, bytes) in solo.persistent_tensor_specs() {
                if name.ends_with("_EGATE") {
                    continue;
                }
                if is_kv_tensor(&name) {
                    kv_specs.insert(name, bytes);
                } else if is_gdn_state_tensor(&name) {
                    ring_bytes += align256(bytes);
                } else if is_weight_or_table(&name) {
                    weight_specs.insert(name, bytes);
                } else {
                    step_act_specs.insert(name, bytes);
                }
            }
            if matches!(pack, MpPlan::MpPacked(_)) {
                let (e12, e3) = crate::engine::moe_slots::expert_bytes(&spec);
                let x = crate::engine::moe_pack::stage_count(&spec);
                weight_specs.insert(format!("{}EW12", crate::engine::moe::STAGE_PFX), x * e12);
                weight_specs.insert(format!("{}EW3", crate::engine::moe::STAGE_PFX), x * e3);
                weight_specs.insert(crate::engine::moe_pack::SRC_ALL.to_string(), spec.n_experts * 4);
            }
            let widest = build_batched_step_graph(&spec, max_ctx, max_chunks, n_lanes as u64, &[], true);
            let family = LaneFamily::K0 {
                hashes: Vec::new(),
                per_lane_rope: false,
            };
            let mut lane_act_specs = BTreeMap::new();
            for (name, _dt, _dims, bytes) in widest.persistent_tensor_specs() {
                if weight_specs.contains_key(&name)
                    || is_weight_or_table(&name)
                    || crate::engine::sampler::is_sampler_param(&name)
                    || family.bound(&name)
                    || is_step_io(&name)
                {
                    continue;
                }
                lane_act_specs.insert(name, bytes);
            }
            let io_bytes = ln_lane_io_bytes(io_names(n_lanes).len() as u64, IO_SCALAR);
            let lane_act_bytes = lane_act_specs.values().fold(io_bytes, |acc, &b| ln_lane_bufs_add(acc, b));

            let weights_bytes: u64 = weight_specs.values().map(|&b| align256(b)).sum();
            let kv_one = kv_specs.values().map(|&b| align256(b)).sum::<u64>() + ring_bytes;
            let kv_all = ln_lane_arena_bytes(kv_one, 0, n_lanes as u64);
            let act_fixed = step_act_specs.values().map(|&b| align256(b)).sum::<u64>() + lane_act_bytes;
            let planned_total = weights_bytes + kv_all + act_fixed;

            let mut r = MemReport::new();
            r.add_map(HbmCat::CatWeights, &weight_specs, trunk_weight_part);
            for _ in 0..n_lanes {
                r.add_map(HbmCat::CatKv, &kv_specs, |_| "kv-target");
                r.add(HbmCat::CatCheckpoints, "rings", "DeltaNet state rings", ring_bytes);
            }
            r.add_map(HbmCat::CatOther, &lane_act_specs, |_| "lanes");
            r.add(HbmCat::CatOther, "lanes", "step inputs and outputs", io_bytes);
            r.add_map(HbmCat::CatOther, &step_act_specs, |_| "activations");

            assert_eq!(
                r.total_bytes(),
                planned_total,
                "{label}: MemReport total ({}) != planned_total ({planned_total})",
                r.total_bytes()
            );
        }
    }

    #[test]
    fn the_batched_steps_have_every_tensor_the_step_taps_read() {
        let spec = qwen38_27b_spec();
        let m = crate::engine::qwen3::tap_model(&spec, crate::core::kv_cache::KvDtype::KvFp8);
        let u = m.default_radar_unit.expect("an attention layer");
        let wanted = [(m.hidden_name)(u), (m.query_name)(u), (m.hidden_name)(m.watchdog_unit)];
        for sampled in [false, true] {
            let g = build_batched_step_graph(&spec, 16384, 2, 2, &[], sampled);
            let acts: BTreeMap<String, u64> =
                g.persistent_tensor_specs().into_iter().map(|(n, _, _, b)| (n, b)).collect();
            let t = crate::engine::insight::path_tensors(&wanted, &tap_prefixes(2), &acts);
            // the rows every slot shares, and each slot's own query block
            assert_eq!(
                t,
                vec![format!("L{u}_out"), format!("s0_L{u}_qb"), format!("s1_L{u}_qb"), format!("L{}_out", m.watchdog_unit)]
            );
        }
    }

    #[test]
    fn batched_step_with_per_lane_rope_binds_slot_rope_tables() {
        let spec = qwen38_27b_spec();
        let g = build_batched_step_graph_with_rope(&spec, 16384, 2, 3, &[], false, true);
        let specs = g.persistent_tensor_specs();
        let dims = |n: &str| specs.iter().find(|s| s.0 == n).map(|s| s.2.clone());
        assert!(dims("rope_c").is_none(), "shared rope_c must not be present");
        assert!(dims("rope_s").is_none(), "shared rope_s must not be present");
        let views = g.node_io_views();
        for j in 0..3usize {
            assert_eq!(dims(&format!("s{j}_rope_c")), Some(vec![128, 16384]));
            assert_eq!(dims(&format!("s{j}_rope_s")), Some(vec![128, 16384]));
            assert_eq!(slot_bound(&format!("s{j}_rope_c")), Some((j, "rope_c")));
            assert_eq!(slot_bound(&format!("s{j}_rope_s")), Some((j, "rope_s")));
            let prep = views
                .iter()
                .find(|n| n.name == format!("s{j}_L3_attn_prep"))
                .expect("slot attn prep node");
            assert!(prep.inputs.iter().any(|t| t.name == format!("s{j}_rope_c")));
            assert!(prep.inputs.iter().any(|t| t.name == format!("s{j}_rope_s")));
        }
    }

    #[test]
    fn host_pick_spec_and_logits_col_decisions() {
        assert!(!slot_needs_host_pick(false, false));
        assert!(slot_needs_host_pick(true, false));
        assert!(slot_needs_host_pick(false, true));
        assert!(slot_needs_host_pick(true, true));

        assert!(!crate::core::lanes::slot_uses_spec(false, false, true, false, false, false));
        assert!(!crate::core::lanes::slot_uses_spec(true, true, true, false, false, false));
        assert!(!crate::core::lanes::slot_uses_spec(true, true, true, true, false, false));
        assert!(!crate::core::lanes::slot_uses_spec(true, false, false, true, false, false));
        assert!(!crate::core::lanes::slot_uses_spec(true, false, true, true, true, false));
        assert!(crate::core::lanes::slot_uses_spec(true, false, false, false, false, false));
        assert!(crate::core::lanes::slot_uses_spec(true, false, true, true, false, false));
        assert!(crate::core::lanes::slot_uses_spec(true, false, true, true, true, true));

        // the request's opt-out: never speculative; kept, the per-slot rule decides
        for bits in 0u8..64 {
            let b = |i: u8| bits & (1 << i) != 0;
            assert!(!slot_uses_spec_req(true, b(0), b(1), b(2), b(3), b(4), b(5)));
            assert_eq!(
                slot_uses_spec_req(false, b(0), b(1), b(2), b(3), b(4), b(5)),
                crate::core::lanes::slot_uses_spec(b(0), b(1), b(2), b(3), b(4), b(5))
            );
        }

        assert_eq!(crate::core::lanes::shared_buf_bytes(0, 512), 512);
        assert_eq!(crate::core::lanes::shared_buf_bytes(1024, 512), 1024);
        assert_eq!(crate::core::lanes::shared_buf_bytes(256, 256), 256);

        let vocab = 151_936u64;
        let vocab_bytes = (vocab as usize) * 2;
        let batch = 4u64;
        assert_eq!(logits_col_span(0, batch, vocab), Some((0, vocab_bytes)));
        assert_eq!(
            logits_col_span(1, batch, vocab),
            Some((vocab * 2, vocab_bytes))
        );
        assert_eq!(
            logits_col_span(3, batch, vocab),
            Some((3 * vocab * 2, vocab_bytes))
        );
        assert_eq!(logits_col_span(batch, batch, vocab), None);
        assert_eq!(logits_col_span(0, 0, vocab), None);
        assert_eq!(logits_col_span(0, batch, 0), None);
        assert_eq!(logits_col_span(0, u64::MAX / 2, 4), None);
    }

    #[test]
    fn paired_dspine_uses_only_storage_in_the_two_lane_plan() {
        let mut model = qwen38_27b_spec();
        model.fp8_weights = true;
        let hashes = vec![(spec::replay::GDNR_ELF.to_owned(), "test".to_owned())];
        let dc = spec::dspine::DSpineCfg::from_json(spec::dspine::tests::CFG_27B).unwrap();
        let graph = spec::lanes::SpecLaneGraph {
            lmax: 8192,
            ns: 16,
            narrow: 8,
            wide: 16,
            draft: spec::lanes::LaneDraft::DSpine(dc),
            per_lane_rope: true,
            hashes: hashes.clone(),
            samp_hashes: hashes,
        };
        let plain = LaneFamily::K0 {
            hashes: vec![],
            per_lane_rope: true,
        };
        let family = LaneFamily::Spec(graph.clone());
        assert!(!plain.pairs_plain(2));
        assert_eq!(family.planned_rows(2, 2, 2), graph.slot_rows(2));
        assert_eq!(family.planned_rows(4, 2, 1), graph.slot_rows(2));
        assert_eq!(family.planned_rows(2, 1, 1), graph.slot_rows(1));
        let mut expected = graph.slot_rows(2);
        expected.extend([vec![8, 1], vec![16, 1]]);
        assert_eq!(family.planned_rows(2, 2, 1), expected);
        let mut no_replay = graph.clone();
        no_replay.hashes.clear();
        assert!(!LaneFamily::Spec(no_replay).pairs_plain(2));
        for width in [2, 4, 8, 16, 32] {
            let mut fixed = graph.clone();
            fixed.narrow = width;
            fixed.wide = width;
            let shapes = LaneFamily::Spec(fixed).planned_rows(2, 2, 1);
            assert_eq!(shapes.contains(&vec![width, 1]), matches!(width, 8 | 16));
        }
        let (plan, _) = LanePlan::collect_buffers(
            2, &model, graph.lmax, 2, &family, true, Some((&plain, true)), &is_weight_or_table,
        );
        let mut largest = BTreeMap::new();
        for (fam, ts) in [(&family, vec![16, 16]), (&plain, vec![1, 1])] {
            let widest = fam.graph(&model, graph.lmax, &(ts, 2, true));
            for (name, ty, _, bytes) in widest.persistent_tensor_specs() {
                let entry = largest.entry(name.clone()).or_insert((ty, bytes));
                assert_eq!(entry.0, ty, "{name}");
                entry.1 = entry.1.max(bytes);
            }
        }
        for width in [8, 16] {
            for sampled in [false, true] {
                let step = family.graph(&model, graph.lmax, &(vec![width, 1], 1, sampled));
                let plain_step = plain.graph(&model, graph.lmax, &(vec![1, 1], 1, sampled));
                let normal = family.graph(&model, graph.lmax, &(vec![width, width], 1, sampled));
                // FP8 scale sites are part of the checkpoint's calibration contract.
                let sites = |g: &GraphBuilder| g.persistent_tensor_specs().into_iter()
                    .map(|p| p.0)
                    .filter(|n| n.ends_with("_cs") || n.ends_with("_sa"))
                    .collect::<std::collections::BTreeSet<_>>();
                let original = sites(&normal);
                assert!(!original.is_empty());
                assert_eq!(sites(&step), original);
                // The projection inputs are split out of differently sized GEMMs. The
                // ordinary lane's recurrent kernels must still see the exact same ABI.
                let recurrence = |g: &GraphBuilder| {
                    g.node_io_views().into_iter()
                        .filter(|n| n.name.starts_with("s1_")
                            && matches!(n.guid, "gaudium_gdn_prep" | "gaudium_gdn_gate" | "gaudium_gdn_f32"))
                        .map(|n| {
                            let shape = n.inputs.iter().chain(&n.outputs)
                                .map(|x| (x.dims.to_vec(), x.bytes, x.persistent.then(|| x.name.to_owned())))
                                .collect::<Vec<_>>();
                            (n.name.to_owned(), (n.guid.to_owned(), g.node_params(n.name).unwrap().to_vec(), n.inputs.len(), shape))
                        }).collect::<BTreeMap<_, _>>()
                };
                let expected = recurrence(&plain_step);
                assert_eq!(expected.len(), 48 * 3);
                assert_eq!(recurrence(&step), expected);
                for (name, ty, _, bytes) in step.persistent_tensor_specs() {
                    let &(planned_ty, capacity) = largest.get(&name)
                        .unwrap_or_else(|| panic!("unplanned paired tensor {name}"));
                    assert_eq!(ty, planned_ty, "{name}");
                    assert!(bytes <= capacity, "{name} needs {bytes} bytes, planned {capacity}");
                    if matches!(name.as_str(), "s1_ids" | "s1_tokens") {
                        assert_eq!(bytes, 4);
                    } else if name == crate::engine::sampler::SAMP_RSEL {
                        // The shared readout row selector is zeroed once at engine load.
                        assert_eq!(bytes, 4);
                    } else if (name.starts_with("s1_") && slot_bound(&name).is_some())
                        || (!name.starts_with("s1_") && family.bound(&name))
                        || is_weight_or_table(&name)
                    {
                        continue;
                    } else {
                        assert!(plan.get(&name).is_some_and(|&n| n >= bytes), "scratch {name}");
                    }
                }
            }
        }
    }

    #[test]
    fn collect_act_specs_keeps_k0_scratch_and_logits_for_both_greedy_and_sampled() {
        let spec = qwen38_27b_spec();
        let elfs = vec![("GAUDIUM_GDNS_ELF".to_string(), "aa".to_string())];
        let k0_fam = LaneFamily::K0 {
            hashes: elfs,
            per_lane_rope: false,
        };
        let g_greedy = k0_fam.graph(&spec, 16384, &(vec![1; 3], 2, false));
        let g_sampled = k0_fam.graph(&spec, 16384, &(vec![1; 3], 2, true));
        let mut act = BTreeMap::new();
        collect_act_specs(&mut act, &g_greedy, &k0_fam, &is_weight_or_table);
        collect_act_specs(&mut act, &g_sampled, &k0_fam, &is_weight_or_table);
        let logits_bytes = act.get("logits").copied().expect("persistent logits buffer");
        assert!(logits_bytes >= 3 * spec.vocab * 2);
        // Checkpoint buffers used inside K=0 GDN steps are not slot_bound, so they live in act_specs
        assert!(act.contains_key("s0_L0_S_ckpt"));
        assert!(act.contains_key("s2_L0_cs_ckpt"));
        // Slot-bound buffers are excluded from act_specs
        assert!(!act.contains_key("s0_L0_S_out"));
        assert!(!act.contains_key("s0_cursor"));
        assert!(!act.contains_key("s0_samp_f"));
        assert!(!act.contains_key("tokens"));
    }

}
