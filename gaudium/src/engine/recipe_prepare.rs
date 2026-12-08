//! Decode recipe keys for a resident model. The queue holds keys, not graphs or handles,
//! and preparation drops each handle after it writes the recipe to disk.

use crate::synapse::{device::HpuDevice, graph::GraphBuilder, recipe_cache::RecipeCache};

#[doc(hidden)]
#[derive(Debug)]
pub enum DecodeRecipe {
    Plain(u64),
    Sampled(u64),
    Verify(u64, u64, bool),
    Lane(Vec<u64>, u64, bool),
    LaneK0(Vec<u64>, u64, bool),
    QwenDraft(u64),
    GemmaVerify(u64, u64, u64),
    GemmaDraft(u64, u64),
    GemmaSampledHead,
    GemmaLane {
        b: u64,
        t: u64,
        kd: u64,
        nch: u64,
        sampled: bool,
    },
    InklingStep {
        rows: u64,
        bucket: u64,
        sampled: bool,
    },
    InklingDraft(u64, bool),
    InklingSampledHead,
    InklingDraftContext(u64),
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparedDecodeRecipe {
    Cached,
    Built,
    Contended,
}

/// Describe the graph before touching vendor state. A panic in a deferred builder is
/// reported as a preparation failure and cannot unwind across the server's operation lock.
pub(super) fn prepare(
    describe: impl FnOnce() -> Result<GraphBuilder, String>,
    dev: &HpuDevice,
    cache: &RecipeCache,
    driver: &str,
) -> Result<PreparedDecodeRecipe, String> {
    let graph = std::panic::catch_unwind(std::panic::AssertUnwindSafe(describe))
        .map_err(|_| "decode recipe graph builder panicked".to_string())??;
    graph
        .prepare_cache(dev, cache, driver)
        .map_err(|e| format!("prepare {}: {e}", graph.recipe_name()))
}
