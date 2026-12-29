use std::collections::BTreeMap;
use std::sync::Arc;

use crate::synapse::ffi::SynapseApi;
use crate::synapse::graph::{CompiledRecipe, GraphBuilder};
use crate::synapse::recipe_cache::RecipeCache;
use crate::verified::{align_up, vis_hbm_bytes, vis_plan_raise, VisDevice};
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

struct RecipeSet {
    patch: CompiledRecipe,
    block: CompiledRecipe,
    merge: CompiledRecipe,
}

/// The vision tower plan and offline recipe precompiler.
pub struct VisionTower {
    pub(super) vs: VisionSpec,
    pub(super) device: VisDevice,
    pub(super) host_budget_bytes: u64,
    pub(super) max_patches: u64,
    pub(super) max_tokens: u64,
    pub(super) plan: VisionMemoryPlan,
    pub(super) precompile: Vec<u64>,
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

    fn compile_set(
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
            let set = Self::compile_set(&self.vs, n, api, cache, driver_version)?;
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
                || self.precompile.contains(&n)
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
}
