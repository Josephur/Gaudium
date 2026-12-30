//! Direct device-to-device copies on the card's idle network DMA engines (opt-in, off by default:
//! `--prefix-park-copy edma`).
//!
//! Three of the card's DMA engines serve the runtime's collective-communication layer. With that
//! layer switched off (`--no-comm-layer`) nothing uses them or the scheduler core that feeds
//! them, and a linear copy on them moves device memory several times faster than the ordinary
//! device-to-device path. This module binds one command stream of that scheduler which the
//! communication layer never opens, writes linear-copy commands into a ring of its own, and
//! counts the engines' completion signals on two sync objects that belong to no pool of the
//! runtime.
//!
//! What it never does: touch a stream, a sync object, a completion group or the engines'
//! global context that the communication layer uses; run while that layer is on; submit after a
//! wait that timed out or a count that went wrong. A transport that dies while a command may
//! still be running keeps its ring, and tells the device not to free device memory
//! ([`NetEdma::may_free`]): the device release then tears the context down in one step.
//!
//! Every decision is the decision crate's (`gaudium/decisions/src/net_edma.rs`): whether the transport may
//! be opened, whether a range may be copied this way and how it is cut into commands, where a
//! command lies in the ring (also after the ring wraps), how many commands one submission holds,
//! when a submission is complete, and the life of the transport. This file holds the library
//! calls, the command bytes and the polling.
//!
//! Evidence for the command format and the stream layout: the runtime's public
//! communication-library sources (command structures, opcodes and stream numbering) and
//! measurements on the card; `docs/prefix-park.md` lists both.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::atomic::{fence, Ordering};
use std::time::{Duration, Instant};

use crate::decisions::{
    ne_apart, ne_batch_cmds, ne_batch_room, ne_batch_target, ne_cmd_off, ne_cmd_slot, ne_count_done,
    ne_count_over, ne_geometry_ok, ne_is_dead, ne_may_free, ne_may_open, ne_may_submit, ne_next_gen,
    ne_outside_pool, ne_piece, ne_range_ok, ne_ring_slots, ne_signals_ok, ne_step,
    ne_stream_free, ne_wait_limit_ms, NeEv, NeState,
};

mod commands;
mod engine;
mod probe;
mod scal;
#[cfg(test)]
mod tests;

pub use commands::{encode_copy, plan_commands, EdmaError, EdmaStats};
pub use engine::NetEdma;
pub use probe::probe;

/// The stream this transport binds, and the scheduler it must be on.
pub(super) const STREAM_NAME: &str = "network_garbage_collector_and_reduction31";
pub(super) const SCHEDULER_NAME: &str = "network_garbage_collector_and_reduction";
/// Streams of that scheduler the communication layer never opens.
pub(super) const STREAM_LO: u64 = 18;
pub(super) const STREAM_HI: u64 = 31;
/// The sync manager and the two objects the completion signals are counted on.
pub(super) const OWN_SM: c_uint = 2;
pub(super) const OWN_OBJS: [u64; 2] = [4000, 4001];
/// Objects of one sync manager.
pub(super) const SM_OBJS: u64 = 8192;
/// The command ring: the size the communication layer uses for its own streams.
pub(super) const RING_BYTES: u64 = 1 << 18;
/// A scheduler command that carries one linear copy: a header word and seven words.
pub(super) const CMD_BYTES: u64 = 32;
/// Scheduler opcode of an engine operation, the engine group it goes to, and the engines'
/// opcode of a linear copy.
pub(super) const OP_ENGINE_OPS: u32 = 6;
pub(super) const GROUP_REDUCTION0: u32 = 2;
pub(super) const ENG_LINEAR_COPY: u32 = 1;
/// Element of a plain copy: 32-bit, so a range is a whole number of 4-byte words.
pub(super) const ELEM_32BIT: u32 = 2;
pub(super) const ELEM_FLOAT: u32 = 2;
pub(super) const WORD: u64 = 4;
/// The two addresses of a command must agree from this bit up: the command carries bits 32 to
/// 55 of the source and takes the highest bits from the destination, so the first bit it has
/// no source field for is the bound.
pub(super) const HIGH_PART: u64 = 1 << 56;
/// A sync object counts 15 bits.
pub(super) const COUNT_MAX: u64 = 0x7fff;
/// Words one command copies at most: 1 GiB, the largest single copy validated on the card.
pub(super) const MAX_PIECE_WORDS: u64 = (1 << 30) / WORD;
/// Sizes of the trial copies that settle the signal count; the smallest is also the smallest
/// range copied this way.
pub const TRIAL_BYTES: [u64; 3] = [4096, 64 * 1024, 4 * 1024 * 1024];
/// How long a submission may take: a floor, and one millisecond per megabyte (a tenth of a
/// percent of the engines' measured rate).
pub(super) const WAIT_FLOOR_MS: u64 = 1000;
pub(super) const WAIT_BYTES_PER_MS: u64 = 1_000_000;
/// How long the signal count of a trial copy must stay unchanged to be taken as settled.
pub(super) const SETTLE: Duration = Duration::from_millis(50);

/// Sync-object pools of the runtime's stock configuration. An object of this transport must lie
/// outside every one of them that is on its sync manager.
pub(super) const POOLS: &[&str] = &[
    "network_completion_queue_sos_0",
    "network_gp_sos_0",
    "network_completion_queue_sos_1",
    "network_gp_sos_1",
    "network_completion_queue_sos_2",
    "network_gp_sos_2",
    "network_completion_queue_sos_3",
    "network_gp_sos_3",
    "completion_group_credits_sos",
    "distributed_completion_group_credits_sos",
    "compute_completion_queues_sfg_sos",
    "host_fence_counters_sos",
    "compute_completion_queues_sos",
    "long_sos_network_completion_queue_internal_0",
    "long_sos_network_completion_queue_internal_1",
    "long_sos_network_completion_queue_internal_2",
    "long_sos_network_completion_queue_internal_3",
    "long_sos_network_completion_queue_external_0",
    "long_sos_network_completion_queue_external_1",
    "long_sos_network_completion_queue_external_2",
    "long_sos_network_completion_queue_external_3",
    "long_sos",
    "compute_sos_set_sos",
    "compute_completion_queue_tdr_sos",
    "pdma_rx_completion_queue_tdr_sos",
    "pdma_tx_completion_queue_tdr_sos",
    "pdma_tx_commands_completion_queue_tdr_sos",
    "pdma_device2device_completion_queue_tdr_sos",
    "reserved_sos_1",
    "pdma_tx_queues_sos",
    "pdma_tx_commands_queues_sos",
    "pdma_rx_queues_sos",
    "network_init_sos",
    "pdma_device2device_queues_sos",
    "reserved_sos_2",
    "lkd_reserved_sos",
    "compute_gp_sos",
    "sos_pool_long_monitor_wa",
];
