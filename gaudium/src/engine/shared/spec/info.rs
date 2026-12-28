//! The speculative runtime of a loaded engine as a readout names it.

use crate::synapse::ffi::SynDataType;

/// The speculative runtime of a loaded engine, as configured.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecInfo {
    /// `SpecConfig::method_name`: `dspine`, `dflash2`, `mtp`, `mtp-tree`, `oracle`, `oracle-tree`.
    pub method: &'static str,
    /// Drafts verified per launch, widest first (several values: the adaptive policy's set).
    pub draft_k: Vec<u64>,
    /// Whether sampled requests run speculatively too (otherwise they take the `K = 0` loop).
    pub samples: bool,
    /// Shape name of a tree method.
    pub tree: Option<String>,
    /// Device data type of a block drafter's own projection matrices (`None`: the method has
    /// no drafter checkpoint of its own).
    pub drafter_matrix: Option<SynDataType>,
}
