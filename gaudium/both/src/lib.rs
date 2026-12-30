//! The bottom of the workspace: which language runs a part that exists in Rust and in Rattle, the process's way out
//! after a panic there, and the signals that way needs. It depends on no other crate of the engine, so that the crates
//! of files and formats need not depend on `gaudium-base`.

#[cfg(feature = "rattle")]
pub mod both;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod panic_guard;
pub mod environment;
pub mod signals;
pub mod threads;
#[cfg(target_os = "linux")]
pub mod c_error;

/// Subprocesses below the engine and decoder. Cargo keeps its OS backend.
#[cfg(not(feature = "openrattle-native"))]
pub mod process {
    #[cfg(target_os = "linux")]
    pub use crate::{inherit_fd::InheritFd, queue_waiter::QueueWaiter};
    pub use std::process::{Child, Command, ExitStatus, Output, Stdio};
}

#[cfg(all(target_os = "linux", not(feature = "openrattle-native")))]
mod inherit_fd;
#[cfg(all(target_os = "linux", not(feature = "openrattle-native")))]
mod queue_waiter;

#[cfg(target_os = "linux")]
pub mod presence;

#[cfg(feature = "openrattle-native")]
pub mod process;

#[cfg(feature = "rattle-trial")]
pub use gaudium_rattle::{trial_panic, TRIAL_PANICS};
#[cfg(all(feature = "test-support", not(any(feature = "rattle-trial", feature = "openrattle-native")), target_os = "linux", target_arch = "x86_64"))]
mod trial;
#[cfg(all(feature = "test-support", not(any(feature = "rattle-trial", feature = "openrattle-native")), target_os = "linux", target_arch = "x86_64"))]
pub use trial::{trial_panic, TRIAL_PANICS};

/// Every way to a card of its own calls this before the process takes the card. In a build with Rattle, no call runs
/// there from then on (`both::close_for_a_card`): a panic in Rattle parks its thread, and the thread that drives a card
/// has to drain and close it. In a native OpenRattle build, records card ownership and refuses behind a panic.
/// An error: the card must not be taken.
pub fn before_a_card() -> Result<(), String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if !panic_guard::own_stack() {
        return Err("no memory for the stack of the panic guard: this process takes no card".into());
    }
    #[cfg(feature = "rattle")]
    both::close_for_a_card()?;
    #[cfg(all(not(feature = "rattle"), target_os = "linux", target_arch = "x86_64"))]
    panic_guard::before_a_card()?;
    Ok(())
}
