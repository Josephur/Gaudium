//! Faults of Rust code, for the tests of the panic guard in a build without `rattle-trial`. They stand in for the
//! panics of Rattle code there, under the same name and with the same signals.
use std::arch::asm;

/// What each kind of [`trial_panic`] is.
pub const TRIAL_PANICS: [&str; 6] = ["ud2", "ud2 in a call", "int3", "ud2", "ud2", "abort"];

/// Faults on the calling thread and does not come back, if the guard does its work.
#[allow(unsafe_code)]
pub fn trial_panic(kind: u32) -> u32 {
    #[inline(never)]
    fn below() {
        // SAFETY: raises SIGILL and touches nothing.
        unsafe { asm!("ud2") }
    }
    match kind {
        1 => below(),
        // SAFETY: raises SIGTRAP and touches nothing.
        2 => unsafe { asm!("int3") },
        5 => std::process::abort(),
        // SAFETY: as above.
        _ => unsafe { asm!("ud2") },
    }
    kind
}
