//! The parent of a worker process as the worker's engine sees it: the private socket and what the parent asked
//! for. Each family's worker adds what it says over it.

use super::worker_link::Link;
use std::sync::{atomic::{AtomicBool, AtomicU32, AtomicU8}, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PickReply {
    Token(i32),
    NeedRow,
    Rejected,
}

pub(crate) struct Remote {
    pub(in crate::engine) wire: Mutex<Link>,
    pub(in crate::engine) rows: AtomicBool,
    pub(in crate::engine) shortlist: AtomicBool,
    pub(in crate::engine) previews: AtomicBool,
    pub(in crate::engine) steer_dose: AtomicU32,
    pub(in crate::engine) steer_mode: AtomicU8,
    pub(in crate::engine) steer_live_override: AtomicBool,
    pub(in crate::engine) steer_auto: Mutex<Option<(Option<usize>, usize)>>,
    pub(crate) queue_member: Option<u32>,
}
