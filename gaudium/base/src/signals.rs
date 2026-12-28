//! The process's signals ([`gaudium_both::signals`]), and the two calls that need the SDK.
pub use gaudium_both::signals::*;

/// Register once for the CLI and for callers that load a Direct engine
/// through the library. The SDK calls back after loader and device operations,
/// including failed opens and destruction. Reasserting preserves a pending
/// stop. Installing handlers at ordinary service startup remains separate.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn register_direct() -> Result<(), &'static str> {
    use g2cf_exec::runtime::{install_signal_restore_hook, signal_restore_status};
    use std::sync::OnceLock;
    static REGISTERED: OnceLock<Result<(), &'static str>> = OnceLock::new();
    (*REGISTERED.get_or_init(|| install_signal_restore_hook(reassert)))?;
    signal_restore_status()
}

/// Run a standalone diagnostic in its own process. Install once before
/// preflight. Check the SDK's destructor status only after all owners have
/// drained and dropped. Servers install their own handlers at startup.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn run_direct_command(run: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    register_direct()?;
    install();
    let result = run();
    if let Err(error) = g2cf_exec::runtime::signal_restore_status() {
        return Err(match result {
            Ok(()) => error.to_owned(),
            Err(first) => format!("{first} ({error})"),
        });
    }
    result?;
    if term_requested() {
        return Err("stop requested during Direct-SCAL command".into());
    }
    Ok(())
}
