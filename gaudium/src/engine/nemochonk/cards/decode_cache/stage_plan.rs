//! The parts of a planned stage program, and the launcher its kernels go through.

use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::direct_stage::BankLauncher;
use crate::engine::nemochonk::experts::direct_kernels::KernelLauncher;
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::Node;
use g2cf_exec::tpc::{Launch, Tensor};

pub(crate) trait PinnedLauncher: KernelLauncher {
    fn launch_pinned(
        &self,
        p: &Pinned,
        tensors: &[Tensor],
        scalars: &[u32],
    ) -> Result<Launch, String>;
}

impl PinnedLauncher for BankLauncher<'_> {
    fn launch_pinned(
        &self,
        p: &Pinned,
        tensors: &[Tensor],
        scalars: &[u32],
    ) -> Result<Launch, String> {
        self.bank.launch_pinned(self.binder, p, tensors, scalars)
    }
}

/// One planned joined group of compute nodes + its deduplicated reuse spans.
pub(crate) struct JoinedNodeGroup {
    pub nodes: Vec<Node>,
    pub reuse: Vec<Span>,
    pub block_count: usize,
}

/// One sequential unit in a planned stage decode program: either a joined plain DAG group
/// (`prepare_tiled_windows_reusing`) or a unified routed [`WideMoeSchedule`] block
/// (`prepare_tiled_mixed_pipeline` via N2's `experts/wide.rs` interface).
pub(crate) enum StageDecodeUnit {
    Plain(JoinedNodeGroup),
    WideMoe {
        /// Index into `StageArenaPlan::blocks`.
        stage_block_idx: usize,
        /// Global trunk block index.
        block_idx: usize,
        r_block_in: Span,
        r_post_mixer: Span,
        r_out: Span,
        scratch: Span,
    },
}
