//! Which drafter a load runs and how wide it drafts: the choice every family reads from its configuration.

use std::path::PathBuf;

use crate::tree::TreeShape;

/// Most verify rows a step may carry (the decode builds of the DeltaNet kernels handle `T <= 32`).
pub const SPEC_MAX_ROWS: u64 = 32;

/// One request of the host-side oracle drafter (test mode): the known continuation and the
/// generated-token indices whose draft is deliberately replaced by a wrong token.
#[derive(Debug, Clone, Default)]
pub struct OracleRequest {
    pub stream: Vec<i32>,
    pub corrupt: Vec<usize>,
}

#[derive(Debug, Clone)]
pub enum SpecMethod {
    /// A request-pinned DFusion head supplies the chain on the host.
    DFusion,
    /// Drafts come from a known token stream on the host (verify / accept / rollback test).
    Oracle { requests: Vec<OracleRequest> },
    /// The DSpine block drafter runs on the card inside the step recipe.
    DSpine { draft_model: PathBuf },
    /// The DFlash2 block drafter runs on the card inside the step recipe.
    DFlash2 { draft_model: PathBuf },
    /// The target's own MTP head drafts on the card: a chain of `draft_k` tokens, or (`tree`)
    /// a caterpillar tree whose leaves are the head's runner-up candidates. `reference` (tree
    /// only): known streams, one per request, whose first divergence is reported.
    /// `draft_vocab` > 0: the head's readouts cover only the first `draft_vocab` token ids.
    Mtp {
        tree: Option<TreeShape>,
        reference: Vec<Vec<i32>>,
        draft_vocab: u64,
    },
    /// Host oracle drafts laid out on a draft tree (tree verify / accept / path-move test).
    OracleTree {
        requests: Vec<OracleRequest>,
        shape: TreeShape,
    },
    /// A Gemma 4 size's own drafter checkpoint (`-assistant`): a small decoder that attends the
    /// target's K / V state, run on the card inside the step recipe (`engine/gemma4_spec.rs`).
    Assistant { draft_model: PathBuf },
    /// Training-free layer-skip self-drafting (`engine/layer_skip.rs`, issue #293): skips a
    /// selected subset of target layers/sub-blocks during drafting using zero extra weight HBM.
    LayerSkip { schedule: String },
}

impl SpecMethod {
    /// The drafter the lane rule judges (`ln_lane_kind`).
    pub fn lane_kind(&self) -> crate::verified::DraftKind {
        use crate::verified::DraftKind;
        match self {
            SpecMethod::DSpine { .. } => DraftKind::DkDSpine,
            SpecMethod::DFlash2 { .. } => DraftKind::DkDFlash2,
            SpecMethod::Mtp { tree: None, .. } | SpecMethod::Assistant { .. } => DraftKind::DkMtp,
            _ => DraftKind::DkOther,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SpecConfig {
    pub method: SpecMethod,
    /// Drafts verified per launch. One value = fixed width; several = the adaptive policy's set.
    pub draft_k: Vec<u64>,
}

impl SpecConfig {
    /// The drafter checkpoint of a method that has one.
    pub fn draft_model(&self) -> Option<&std::path::Path> {
        match &self.method {
            SpecMethod::DSpine { draft_model } | SpecMethod::DFlash2 { draft_model } | SpecMethod::Assistant { draft_model } => Some(draft_model),
            _ => None,
        }
    }

    pub fn method_name(&self) -> &'static str {
        match self.method {
            SpecMethod::DFusion => "dfusion",
            SpecMethod::Oracle { .. } => "oracle",
            SpecMethod::DSpine { .. } => "dspine",
            SpecMethod::DFlash2 { .. } => "dflash2",
            SpecMethod::Mtp { tree: None, .. } => "mtp",
            SpecMethod::Mtp { .. } => "mtp-tree",
            SpecMethod::OracleTree { .. } => "oracle-tree",
            SpecMethod::Assistant { .. } => "assistant",
            SpecMethod::LayerSkip { .. } => "layerskip",
        }
    }
}
