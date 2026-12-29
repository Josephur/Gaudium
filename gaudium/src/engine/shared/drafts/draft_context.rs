//! Shared context cache writes and graph inputs for block drafters.
//! Projection storage and the order of the projection nodes stay with each drafter.
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::engine::graph_shared::select_exact_bindings;
use crate::graph::{DataType as SynDataType, GraphBuilder as NeutralGraph, TensorId};
use crate::synapse::device::{HpuDevice, PinnedBuf};
use crate::synapse::graph::{CompiledRecipe, GraphBuilder};
use crate::synapse::recipe_cache::RecipeCache;
use super::dspine::CtxSlot;

pub const ROPE_PAD: u64 = 256;
pub(super) fn rope_tables(gb: &mut NeutralGraph, lmax: u64) -> (TensorId, TensorId) {
    let n = lmax + ROPE_PAD;
    (
        gb.get_or_add_persistent_tensor("rope128_c", SynDataType::Float, &[128, n]),
        gb.get_or_add_persistent_tensor("rope128_s", SynDataType::Float, &[128, n]),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_slots(
    gb: &mut NeutralGraph,
    slots: &[CtxSlot],
    lp: &str,
    kcs: &[TensorId],
    vcs: &[TensorId],
    kn_w: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    depth: TensorId,
    rows: u64,
    nkv: u64,
    head_dim: u64,
    ring: bool,
) {
    for (j, s) in slots.iter().enumerate() {
        let pfx = &s.pfx;
        let kcache = gb.get_or_add_persistent_tensor(
            format!("{pfx}{lp}kcache"),
            SynDataType::Bf16,
            &[head_dim, rows, nkv],
        );
        let vcache = gb.get_or_add_persistent_tensor(
            format!("{pfx}{lp}vcache"),
            SynDataType::Bf16,
            &[head_dim, rows, nkv],
        );
        // the context write fills the rows at the cursor; the earlier rows are context
        gb.mark_kept(kcache);
        gb.mark_kept(vcache);
        gb.add_node(
            if ring {
                "gaudium_ds_ctxr"
            } else {
                "gaudium_df_ctx"
            },
            format!("{pfx}ctx_{lp}kv"),
            &[kcs[j], vcs[j], kn_w, rope_c, rope_s, s.cursor, depth, s.fix],
            &[kcache, vcache],
            &[],
        );
    }
}

pub(super) fn context_inputs_graph(
    name: String,
    hidden: u64,
    taps: usize,
    t: u64,
    lmax: u64,
    elf_hashes: &[(String, String)],
    append: impl FnOnce(
        &mut NeutralGraph,
        &[TensorId],
        TensorId,
        TensorId,
        TensorId,
        TensorId,
        TensorId,
    ),
) -> NeutralGraph {
    let mut gb = NeutralGraph::new(name);
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let hs: Vec<TensorId> = (0..taps)
        .map(|i| gb.add_persistent_tensor(format!("df_tap{i}"), SynDataType::Bf16, &[hidden, t]))
        .collect();
    let cursor = gb.add_persistent_tensor("ctx_cursor", SynDataType::Int32, &[1]);
    let depth = gb.get_or_add_persistent_tensor("sp_depth", SynDataType::Int32, &[t]);
    let nofix = gb.get_or_add_persistent_tensor("df_nofix", SynDataType::Int32, &[2]);
    let (rc, rs) = rope_tables(&mut gb, lmax);
    append(&mut gb, &hs, cursor, depth, nofix, rc, rs);
    gb
}

pub(super) fn context_inputs(
    name: String,
    hidden: u64,
    taps: usize,
    t: u64,
    lmax: u64,
    elf_hashes: &[(String, String)],
    append: impl FnOnce(
        &mut NeutralGraph,
        &[TensorId],
        TensorId,
        TensorId,
        TensorId,
        TensorId,
        TensorId,
    ),
) -> GraphBuilder {
    context_inputs_graph(name, hidden, taps, t, lmax, elf_hashes, append).into()
}

/// Reuse a full prefill tile when it fits. Only a cache miss builds the
/// architecture-specific projection graph. Alternate tile buffers override
/// addresses in the launch bindings without changing the resident pool.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch(
    family: &str,
    dev: &HpuDevice,
    cache: &RecipeCache,
    driver_version: &str,
    recipes: &mut HashMap<u64, CompiledRecipe>,
    pool: &BTreeMap<String, u64>,
    over: Option<&BTreeMap<String, u64>>,
    tile_len: u64,
    build: impl FnOnce(u64) -> GraphBuilder,
) -> Result<(), String> {
    let recipe = match recipes.entry(tile_len) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => {
            let mut recipe = build(tile_len)
                .compile(Arc::clone(dev.api()), cache, driver_version)
                .map_err(|e| format!("compile {family} ctx T={tile_len}: {e}"))?;
            recipe
                .bind_shared_workspace(dev)
                .map_err(|e| format!("bind {family} ctx T={tile_len} ws: {e}"))?;
            e.insert(recipe)
        }
    };
    let mut exact = select_exact_bindings(recipe, pool)?;
    for (name, &addr) in over.into_iter().flatten() {
        if let Some(a) = exact.get_mut(name) {
            *a = addr;
        }
    }
    recipe
        .launch_checked(dev, &exact)
        .map_err(|e| format!("launch {family} ctx T={tile_len}: {e}"))
}

pub(super) fn set_floor(
    family: &str,
    dev: &HpuDevice,
    stage: &mut PinnedBuf,
    pool: &BTreeMap<String, u64>,
    current: &mut i32,
    floor: u64,
) -> Result<(), String> {
    let value = super::dspine::floor_word(floor)?;
    if *current != value {
        let &addr = pool
            .get("df_nofix")
            .ok_or_else(|| format!("{family}: no context bound tensor"))?;
        super::dspine::upload_floor(dev, stage, addr, value)?;
        *current = value;
    }
    Ok(())
}

impl super::dspine::DSpineLane {
    // TODO(rusty-bends-overhaul): exchanging a lane twice restores both
    // address maps and context bounds, leaving shared weights unchanged.
    pub(super) fn exchange(&mut self, pool: &mut BTreeMap<String, u64>, floor: &mut i32) {
        for (name, addr) in &mut self.pool {
            if let Some(a) = pool.get_mut(name) {
                std::mem::swap(a, addr);
            }
        }
        std::mem::swap(floor, &mut self.ctx_floor);
    }
}

#[test]
fn exchange_moves_the_context_bound_with_the_lane() {
    let mut lane = super::dspine::DSpineLane {
        pool: BTreeMap::from([("D0_kcache".into(), 128)]),
        ctx_floor: 17,
    };
    let mut pool = BTreeMap::from([("D0_kcache".into(), 256), ("weight".into(), 512)]);
    let mut floor = 3;
    lane.exchange(&mut pool, &mut floor);
    assert_eq!((pool["D0_kcache"], floor, pool["weight"]), (128, 17, 512));
    lane.exchange(&mut pool, &mut floor);
    assert_eq!((pool["D0_kcache"], floor, pool["weight"]), (256, 3, 512));
    assert_eq!((lane.pool["D0_kcache"], lane.ctx_floor), (128, 17));
}
