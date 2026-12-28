//! Level-0 live profiling for the live-stats record's optional `profile` block.
//!
//! Two host-only parts, both free of device calls:
//!
//! - [`Traffic`]: the engine's own byte model of one launch. Every graph node is charged the HBM
//!   bytes of the tensors it reads and writes (from the graph description's tensor sizes), split
//!   by data kind (weights / KV / recurrent state / activations) and by phase (verify trunk /
//!   drafts / readout / other), plus the FLOPs of its GEMMs. It is a model, not a hardware
//!   counter, and it never touches the graph or its fingerprint.
//! - [`StepTimeline`]: a rolling ~1 s window of decode launches timed on the host clock, turned
//!   into the `profile` JSON object (step time, launch-outstanding time, idle gap between
//!   launches, host split, modelled HBM GB/s by kind, modelled step split by phase) and the
//!   current request's prefill entry (running average and a ~1 s window of prefill tiles, both
//!   split by data kind).
//!
//! Timing basis: this engine synchronises every decode launch, so all times are host-clock
//! intervals around the launch. `dev_ms` is the time from entering the launch call until the
//! launch's tokens are on the host, which is an upper bound of the device time of the step (it
//! includes the token read-back); the gap is the host time from one launch's tokens to the next
//! launch call, a lower bound of the device's idle time between launches. The block says so in
//! its `timing_basis` field.
//!
//! A decode loop that keeps more than one launch in flight (enqueue-ahead speculative steps) sets
//! no launch marks. Its steps are timed by the interval between consecutive launches' tokens
//! reaching the host only ([`StepSample::marked`] is `false`): the block then carries `step_ms`,
//! the HBM flow and a split over `step_ms`, and leaves out `dev_ms`, `busy_pct`, the gaps and the
//! host split, which were not measured.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::card_meter::Counted;
use crate::synapse::graph::GraphBuilder;

mod parts;
#[cfg(test)]
mod tests;
mod timeline;
mod traffic;
pub use self::{parts::*, timeline::*, traffic::*};

/// Gaudi 2 HBM2E bandwidth reference, GB/s (vendor spec sheet figure recorded in the project's
/// hardware notes, evidence tier B). Used only as the scale of the dashboard's HBM flow chart.
pub use gaudium_base::card_meter::HBM_PEAK_GBPS;

/// Data kind of a tensor: what the bytes a launch moves are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Weight = 0,
    Kv = 1,
    State = 2,
    Act = 3,
}

/// Phase of a node inside a step: what the launch spends its bytes on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Verify = 0,
    Draft = 1,
    Readout = 2,
    Other = 3,
}

/// A weight table above this size read by a custom TPC kernel is indexed, not streamed, and is
/// charged [`INDEXED_TABLE_CHARGE`] bytes per launch (a deliberate cap, not a measurement).
const INDEXED_TABLE_MIN: f64 = 64.0 * 1024.0 * 1024.0;
const INDEXED_TABLE_CHARGE: f64 = 16.0 * 1024.0 * 1024.0;

pub const KIND_NAMES: [&str; 4] = ["weights", "kv", "state", "act"];
pub const PHASE_NAMES: [&str; 4] = ["verify", "drafts", "readout", "other"];
