//! The speculative runtime of a loaded engine as a readout names it.

use crate::graph::DataType as SynDataType;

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

/// Family-owned drafting facts shared by a Direct load's announced [`SpecInfo`]
/// and the server's pre-load planning for an unloaded Direct model.
#[derive(Debug, Clone, Copy)]
pub struct DirectDrafting {
    /// Whether sampled requests run speculatively too.
    pub samples: bool,
    /// Single width verified when several lanes share a step (when present in the planned set).
    pub multi_lane_width: Option<u64>,
    /// Fixed widths the Direct engine always announces for a drafter kind (`(kind, widths)`).
    pub fixed_widths: &'static [(&'static str, &'static [u64])],
    /// Additional draft widths contributed by a second drafter (`--draft-beside`), joined the
    /// same way the loaded engine joins its drafters' widths.
    pub beside_widths: Option<fn(&std::path::Path) -> Vec<u64>>,
    /// The most drafts a prompt lookup puts in a step beside a drafter kind, where that may be more than the
    /// drafter's own (0: it is off).
    pub lookup: Option<fn(&str) -> u64>,
}

impl DirectDrafting {
    /// Joins additional draft widths into `target`, widest first and deduplicated.
    pub fn join_widths(target: &mut Vec<u64>, extra: &[u64]) {
        target.extend_from_slice(extra);
        target.sort_unstable_by(|a, b| b.cmp(a));
        target.dedup();
    }

    /// Resolves planned draft widths and sampling support for a Direct model of `lanes` lanes.
    pub fn apply(
        self,
        kind: &str,
        lanes: usize,
        beside: Option<&std::path::Path>,
        ks: &mut Vec<u64>,
    ) -> bool {
        if let Some((_, fixed)) = self.fixed_widths.iter().find(|(k, _)| *k == kind) {
            *ks = fixed.to_vec();
        } else if lanes > 1 {
            if let Some(width) = self.multi_lane_width {
                if ks.contains(&width) {
                    *ks = vec![width];
                }
            }
        }
        if let (Some(dir), Some(extra)) = (beside, self.beside_widths) {
            Self::join_widths(ks, &extra(dir));
        }
        self.samples
    }
}
