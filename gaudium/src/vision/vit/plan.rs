use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use crate::synapse::device::{HbmArena, HpuDevice, PinnedBuf};
use crate::synapse::ffi::SynapseApi;
use crate::synapse::graph::{CompiledRecipe, GraphBuilder, PreparedLaunch};
use crate::synapse::recipe_cache::RecipeCache;
use crate::verified::{align_up, vis_hbm_bytes, vis_plan_raise, VisDevice};
use crate::vision::host_vit::HostVision;
use crate::vision::VisionSpec;

use super::graphs::{
    build_vit_block_graph, build_vit_merge_graph, build_vit_patch_graph, generic_block_weight,
};
use super::CHAIN_TENSORS;

/// What the tower holds on the card, derived from the graph descriptions alone.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VisionMemoryPlan {
    /// Device weight name -> bytes (a block weight once per block).
    pub weights: BTreeMap<String, u64>,
    /// Activation / input buffer name -> bytes at the largest patch count.
    pub acts: BTreeMap<String, u64>,
    /// One block ping-pong buffer `{H, max_patches}` BF16 (two are allocated).
    pub xbuf_bytes: u64,
    /// Embedding buffer `{HID, max_tokens}` BF16.
    pub emb_bytes: u64,
}

fn align256(n: u64) -> u64 {
    align_up(n.max(256), 256)
}

impl VisionMemoryPlan {
    pub fn new(vs: &VisionSpec, max_patches: u64, max_tokens: u64) -> Self {
        let mut plan = Self {
            xbuf_bytes: vs.hidden * max_patches * 2,
            emb_bytes: vs.out_hidden * max_tokens * 2,
            ..Self::default()
        };
        for gb in [
            build_vit_patch_graph(vs, max_patches),
            build_vit_block_graph(vs, max_patches),
            build_vit_merge_graph(vs, max_patches),
        ] {
            for (name, _dt, _dims, bytes) in gb.persistent_tensor_specs() {
                if CHAIN_TENSORS.contains(&name.as_str()) {
                    continue;
                }
                if let Some(kind) = generic_block_weight(&name) {
                    for l in 0..vs.depth {
                        plan.weights.insert(format!("V{l}_{kind}"), bytes);
                    }
                } else if name.starts_with("V_") {
                    plan.weights.insert(name, bytes);
                } else {
                    let e = plan.acts.entry(name).or_insert(0);
                    *e = (*e).max(bytes);
                }
            }
        }
        plan
    }

    /// Bytes taken from the weights arena (256-byte aligned sub-allocations).
    pub fn weights_bytes(&self) -> u64 {
        self.weights.values().map(|&b| align256(b)).sum()
    }

    /// Bytes taken from the activation arena.
    pub fn act_bytes(&self) -> u64 {
        self.acts.values().map(|&b| align256(b)).sum::<u64>()
            + 2 * align256(self.xbuf_bytes)
            + align256(self.emb_bytes)
    }
}

pub(super) struct RecipeSet {
    pub(super) patch: CompiledRecipe,
    pub(super) block: CompiledRecipe,
    pub(super) merge: CompiledRecipe,
    pub(super) patch_launch: Option<PreparedLaunch>,
    pub(super) block_launches: Vec<PreparedLaunch>,
}

/// The vision tower of one engine: plan, device buffers, recipes per patch count, and the
/// request-scoped RoPE row bookkeeping of the decoder's slot-indexed table.
pub struct VisionTower {
    pub(super) vs: VisionSpec,
    pub(super) device: VisDevice,
    pub(super) host_budget_bytes: u64,
    pub(super) max_patches: u64,
    pub(super) max_tokens: u64,
    pub(super) plan: VisionMemoryPlan,
    pub(super) precompile: Vec<u64>,

    // recipes and pinned memory (dropped before the device by the owning engine's field order)
    pub(super) sets: HashMap<u64, RecipeSet>,
    pub(super) stage: Option<PinnedBuf>,
    pub(super) host: Option<HostVision>,

    pub(super) weights_addr: BTreeMap<String, u64>,
    pub(super) act_addr: BTreeMap<String, u64>,
    pub(super) xbuf: [u64; 2],
    pub(super) emb_addr: u64,

    pub(super) pos_table: Vec<u16>,
    /// Grid whose position rows and rotary tables are in the device input buffers.
    pub(super) tables_grid: Option<(usize, usize)>,
    /// Launches of the previous image may still read the shared input buffers.
    pub(super) compute_pending: bool,
    pub(super) compile_ms: f64,
}

impl VisionTower {
    /// Plans the tower on the card for images of up to `max_patches` patches and requests of up
    /// to `max_tokens` image tokens. Nothing is compiled or allocated here.
    pub fn plan(
        vs: VisionSpec,
        decoder_hidden: u64,
        max_patches: u64,
        max_tokens: u64,
        precompile: &[u64],
    ) -> Result<Self, String> {
        Self::plan_with_device(
            vs,
            decoder_hidden,
            max_patches,
            max_tokens,
            precompile,
            VisDevice::VisCard,
            0,
        )
    }

    /// Plans the tower on either the HPU card (`VisCard`) or host CPU (`VisHost`).
    /// In `VisHost` mode, zero HBM is planned (`hbm_weights_bytes() == 0`, `hbm_act_bytes() == 0`),
    /// no tower recipes are precompiled, and `host_budget_bytes` (0 = automatic) bounds each
    /// image encode's dynamic host working memory.
    pub fn plan_with_device(
        vs: VisionSpec,
        decoder_hidden: u64,
        max_patches: u64,
        max_tokens: u64,
        precompile: &[u64],
        device: VisDevice,
        host_budget_bytes: u64,
    ) -> Result<Self, String> {
        vs.validate()?;
        vs.without_deepstack("this engine")?;
        if vs.out_hidden != decoder_hidden {
            return Err(format!(
                "vision out_hidden_size {} != decoder hidden size {decoder_hidden}",
                vs.out_hidden
            ));
        }
        let ppt = vs.patches_per_token();
        if max_patches < ppt || !max_patches.is_multiple_of(ppt) {
            return Err(format!(
                "vision max patches {max_patches} must be a positive multiple of {ppt}"
            ));
        }
        // The token rows also cover the largest image alone (verified `vis_plan_raise`).
        let max_tokens = vis_plan_raise(max_tokens, max_patches / ppt);
        let pre: Vec<u64> = if device == VisDevice::VisHost {
            Vec::new()
        } else {
            let mut pre: Vec<u64> = precompile.to_vec();
            pre.sort_unstable();
            pre.dedup();
            for &n in &pre {
                if n == 0 || !n.is_multiple_of(ppt) || n > max_patches {
                    return Err(format!(
                        "image of {n} patches does not fit the planned vision buffers ({max_patches} patches)"
                    ));
                }
            }
            pre
        };
        let plan = VisionMemoryPlan::new(&vs, max_patches, max_tokens);
        Ok(Self {
            vs,
            device,
            host_budget_bytes,
            max_patches,
            max_tokens,
            plan,
            precompile: pre,
            sets: HashMap::new(),
            stage: None,
            host: None,
            weights_addr: BTreeMap::new(),
            act_addr: BTreeMap::new(),
            xbuf: [0; 2],
            emb_addr: 0,
            pos_table: Vec::new(),
            tables_grid: None,
            compute_pending: false,
            compile_ms: 0.0,
        })
    }

    pub fn device(&self) -> VisDevice {
        self.device
    }

    pub fn is_host(&self) -> bool {
        self.device == VisDevice::VisHost
    }

    pub fn host_budget_bytes(&self) -> u64 {
        self.host_budget_bytes
    }

    /// HBM bytes reserved for vision weights (0 in `VisHost` mode, via verified `vis_hbm_bytes`).
    pub fn hbm_weights_bytes(&self) -> u64 {
        vis_hbm_bytes(self.device, self.plan.weights_bytes())
    }

    /// HBM bytes reserved for vision activations and embeddings (0 in `VisHost` mode, via
    /// verified `vis_hbm_bytes`).
    pub fn hbm_act_bytes(&self) -> u64 {
        vis_hbm_bytes(self.device, self.plan.act_bytes())
    }

    /// Host RAM permanently held by packed tower weights in `VisHost` mode (0 in `VisCard` mode).
    pub fn host_weights_bytes(&self) -> u64 {
        self.host.as_ref().map_or(0, HostVision::weights_bytes)
    }

    pub fn spec(&self) -> &VisionSpec {
        &self.vs
    }

    pub fn max_patches(&self) -> u64 {
        self.max_patches
    }

    pub fn max_tokens(&self) -> u64 {
        self.max_tokens
    }

    pub fn memory_plan(&self) -> &VisionMemoryPlan {
        &self.plan
    }

    /// HBM address of the request's image embeddings `{HID, max_tokens}` BF16, rows in prompt
    /// order (`ImageSpan::emb_row`). `None` in `VisHost` mode (no HBM buffer is allocated).
    pub fn embeddings_addr(&self) -> Option<u64> {
        (!self.is_host()).then_some(self.emb_addr)
    }

    pub(super) fn compile_set(
        vs: &VisionSpec,
        n: u64,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
    ) -> Result<RecipeSet, String> {
        let c = |gb: GraphBuilder| -> Result<CompiledRecipe, String> {
            gb.compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile vision recipe for {n} patches: {e}"))
        };
        Ok(RecipeSet {
            patch: c(build_vit_patch_graph(vs, n))?,
            block: c(build_vit_block_graph(vs, n))?,
            merge: c(build_vit_merge_graph(vs, n))?,
            patch_launch: None,
            block_launches: Vec::new(),
        })
    }

    /// Compiles (or loads) the recipes of the patch counts known at start-up, before the HBM
    /// plan is made. Returns the largest workspace they need.
    pub fn precompile(
        &mut self,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        verbose: bool,
    ) -> Result<u64, String> {
        if self.is_host() {
            return Ok(0);
        }
        let mut max_ws = 0u64;
        for n in self.precompile.clone() {
            let t0 = Instant::now();
            let set = Self::compile_set(&self.vs, n, api, cache, driver_version)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.compile_ms += ms;
            for r in [&set.patch, &set.block, &set.merge] {
                max_ws = max_ws.max(r.ws_size);
                if verbose {
                    eprintln!(
                        "[gaudium] recipe {} cache_hit={} ws={:.2} MiB",
                        r.name,
                        r.from_cache,
                        r.ws_size as f64 / (1024.0 * 1024.0)
                    );
                }
            }
            self.sets.insert(n, set);
        }
        Ok(max_ws)
    }

    /// Compiles the recipes of the patch counts `sizes` into the recipe cache without keeping
    /// them (off-card cache building). Counts outside the plan are skipped. Returns `(recipes
    /// found in the cache, recipes compiled, largest workspace)`.
    pub fn compile_into_cache(
        &self,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        sizes: &[u64],
    ) -> Result<(usize, usize, u64), String> {
        if self.is_host() {
            return Ok((0, 0, 0));
        }
        let ppt = self.vs.patches_per_token();
        let (mut hit, mut compiled, mut ws) = (0usize, 0usize, 0u64);
        for &n in sizes {
            if n == 0
                || !n.is_multiple_of(ppt)
                || n > self.max_patches
                || self.sets.contains_key(&n)
            {
                continue;
            }
            let set = Self::compile_set(&self.vs, n, api, cache, driver_version)?;
            for r in [&set.patch, &set.block, &set.merge] {
                if r.from_cache {
                    hit += 1;
                } else {
                    compiled += 1;
                }
                ws = ws.max(r.ws_size);
            }
        }
        Ok((hit, compiled, ws))
    }

    /// Sub-allocates every weight and buffer of the plan from the engine's arenas (pre-seal),
    /// governed directly by the verified `vis_hbm_bytes` totals (`0` in `VisHost` mode).
    pub fn allocate(
        &mut self,
        weights_arena: &mut HbmArena,
        act_arena: &mut HbmArena,
    ) -> Result<(), String> {
        let w_budget = self.hbm_weights_bytes();
        let a_budget = self.hbm_act_bytes();
        if w_budget == 0 && a_budget == 0 {
            return Ok(());
        }
        let dev = self.device;
        let sub = |arena: &mut HbmArena,
                   bytes: u64,
                   used: &mut u64,
                   budget: u64,
                   kind: &str|
         -> Result<u64, String> {
            let need = vis_hbm_bytes(dev, align256(bytes));
            if need == 0 {
                return Ok(0);
            }
            let next = used
                .checked_add(need)
                .ok_or_else(|| format!("vision {kind} suballoc overflow"))?;
            if next > budget {
                return Err(format!(
                    "vision {kind} suballoc ({next} B) exceeds verified HBM plan ({budget} B)"
                ));
            }
            let (addr, _) = arena
                .suballoc(need, 256)
                .map_err(|e| format!("vision arena suballoc: {e}"))?;
            *used = next;
            Ok(addr)
        };
        let mut w_used = 0u64;
        for (name, &bytes) in &self.plan.weights {
            let addr = sub(weights_arena, bytes, &mut w_used, w_budget, "weights")?;
            self.weights_addr.insert(name.clone(), addr);
        }
        let mut a_used = 0u64;
        for (name, &bytes) in &self.plan.acts {
            let addr = sub(act_arena, bytes, &mut a_used, a_budget, "activations")?;
            self.act_addr.insert(name.clone(), addr);
        }
        self.xbuf = [
            sub(act_arena, self.plan.xbuf_bytes, &mut a_used, a_budget, "activations")?,
            sub(act_arena, self.plan.xbuf_bytes, &mut a_used, a_budget, "activations")?,
        ];
        self.emb_addr = sub(act_arena, self.plan.emb_bytes, &mut a_used, a_budget, "activations")?;
        Ok(())
    }

    pub(super) fn addr_of(&self, name: &str) -> Result<u64, String> {
        self.weights_addr
            .get(name)
            .or_else(|| self.act_addr.get(name))
            .copied()
            .ok_or_else(|| format!("vision tensor '{name}' has no planned HBM buffer"))
    }

    /// Binds the shared workspace and pre-validates the fixed launches of one recipe set.
    pub(super) fn finish_set(&self, dev: &HpuDevice, set: &mut RecipeSet) -> Result<(), String> {
        for r in [&mut set.patch, &mut set.block, &mut set.merge] {
            r.bind_shared_workspace(dev)
                .map_err(|e| format!("bind vision recipe workspace: {e}"))?;
        }
        let mut pb = BTreeMap::new();
        for t in set.patch.tensors() {
            let addr = if t.name == "v_x0" {
                self.xbuf[0]
            } else {
                self.addr_of(&t.name)?
            };
            pb.insert(t.name.clone(), addr);
        }
        set.patch_launch = Some(
            set.patch
                .prepare_launch(&pb)
                .map_err(|e| format!("prepare vision patch launch: {e}"))?,
        );
        set.block_launches.clear();
        for l in 0..self.vs.depth as usize {
            let mut bb = BTreeMap::new();
            for t in set.block.tensors() {
                let addr = match t.name.as_str() {
                    "vb_x_in" => self.xbuf[l & 1],
                    "vb_x_out" => self.xbuf[(l + 1) & 1],
                    name => match generic_block_weight(name) {
                        Some(kind) => self.addr_of(&format!("V{l}_{kind}"))?,
                        None => self.addr_of(name)?,
                    },
                };
                bb.insert(t.name.clone(), addr);
            }
            set.block_launches.push(
                set.block
                    .prepare_launch(&bb)
                    .map_err(|e| format!("prepare vision block {l} launch: {e}"))?,
            );
        }
        Ok(())
    }
}
