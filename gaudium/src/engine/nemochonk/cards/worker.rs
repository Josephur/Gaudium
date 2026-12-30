//! Re-export of the shared model-agnostic multi-card worker protocol (`engine::multi_card::worker`)
//! with NemoChonk's CLI worker flag.

pub use crate::engine::multi_card::worker::{
    build_chain_rings, CACHE_FMT_BF16, CACHE_FMT_DEFAULT, CACHE_FMT_FP8, CardCluster,
    CardStageBackend, ClusterMember, ClusterStepResult, ClusterTileResult,
    configure_worker_command_with_flag, DraftRequest, DraftSampleSpec, fd_pass, LaneNote, NoBreak, Outcome, pump_card, read_cmd,
    read_open_spec, read_reply, Scores, serve_card_worker, serve_card_worker_with, StepOutput, TileBreak, WorkerCmd, WorkerHandle,
    WorkerOpenSpec, WorkerReply, write_cmd, write_open_spec, write_reply,
};
pub(crate) use crate::engine::multi_card::worker::pump_card_peer;
use std::path::Path;
use gaudium_base::process::Command;

/// CLI flag passed to `/proc/self/exe` to enter the NemoChonk per-card worker loop.
pub const CARD_WORKER_FLAG: &str = "--nemochonk-card-worker";

/// Configures a spawned NemoChonk card worker subprocess with [`CARD_WORKER_FLAG`].
pub fn configure_worker_command(
    cmd: &mut Command,
    spec: &WorkerOpenSpec,
    base_live_tag: &str,
    cardlock_dir: Option<&Path>,
    card_owner: Option<&str>,
) {
    configure_worker_command_with_flag(
        cmd,
        CARD_WORKER_FLAG,
        spec,
        base_live_tag,
        cardlock_dir,
        card_owner,
    );
}
