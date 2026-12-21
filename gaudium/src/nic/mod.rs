//! Work on the card's idle NIC cores: the engine's own firmware on the NIC queue-manager ARC
//! cores (`--nic-firmware <image>`), opt-in and off by default.
//!
//! - [`start`]: the flag, the image check, and the runtime settings that load the image.
//! - [`cores`]: the engine's link to the cores that have a role.
//! - [`layout`]: the numbers the firmware and the engine share.
//! - [`twin`]: the engine's own integer model of what the firmware computes.
//! - [`wire`]: the requests a core takes, and the cutting of device memory at window ends.
//! - [`options`], [`insight`], [`radar`]: the context radar (`--context-radar`) and the tap a
//!   request receives its readouts through.
//! - [`probes`]: the mind reader (`--mind-reader`): linear probes on each token's hidden state.
//! - [`watchdog`]: the circuit breaker's scan for NaNs and infinities (`--circuit-breaker-nic`).
//! - [`recorder`]: the flight recorder on a NIC core (`--flight-recorder-nic`).
//! - [`steer`]: activation steering (`--steer`): the patcher core's readings, dose rule and
//!   control table.
//! - [`selftest`]: `--nic-selftest`, the cores checked against the model on the card.

pub mod cores;
pub mod insight;
pub mod layout;
pub mod options;
pub mod probe_train;
pub mod probes;
pub mod radar;
pub mod recorder;
pub mod selftest;
pub mod start;
pub mod steer;
pub mod twin;
pub mod watchdog;
pub mod wire;
