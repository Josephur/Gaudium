//! NemoChonk runtime: multi-user pipeline scheduler, generic drafter slot (built-in
//! 3-deep MTP, DSpine, DFlash2), and server/CLI integration.

pub mod drafter;
pub mod engine;
#[cfg(test)]
mod pipelined_prefill_tests;
#[cfg(test)]
pub(crate) mod multiuser_tests;
pub mod scheduler;
pub mod tap_capture;
