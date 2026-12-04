//! Decode recipe keys for a resident model. The queue holds keys, not graphs or handles,
//! so deferred steps keep the same host-memory footprint as on-demand decoding.

use crate::synapse::{device::HpuDevice, graph::GraphBuilder, recipe_cache::RecipeCache};

#[doc(hidden)]
#[derive(Debug)]
pub enum DecodeRecipe {
    Plain(u64),
    Sampled(u64),
    Verify(u64, u64, bool),
    Lane(Vec<u64>, u64, bool),
    QwenDraft(u64),
    GemmaVerify(u64, u64, u64),
    GemmaDraft(u64, u64),
    InklingStep {
        rows: u64,
        bucket: u64,
        sampled: bool,
    },
    InklingDraft(u64, bool),
    InklingSampledHead,
    InklingDraftContext(u64),
}

/// Compile and save one graph with the same fingerprint and workspace check as a first use.
/// No launch or allocation is needed. The handle is dropped before another job can start.
pub(super) fn prepare(
    graph: GraphBuilder,
    dev: &HpuDevice,
    cache: &RecipeCache,
    driver: &str,
    wait: bool,
) -> Result<bool, String> {
    let error = |e| format!("prepare {}: {e}", graph.recipe_name());
    let Some(mut recipe) = graph
        .compile_for_cache(dev.api().clone(), cache, driver, wait)
        .map_err(error)?
    else {
        return Ok(false);
    };
    recipe.bind_shared_workspace(dev).map_err(error)?;
    Ok(true)
}
