//! Decode recipe keys for a resident model. The queue holds keys, not graphs or handles,
//! and preparation drops each handle after it writes the recipe to disk.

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

pub use crate::synapse::graph::PreparedDecodeRecipe;
