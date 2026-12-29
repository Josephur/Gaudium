//! Gaudium command-line entry point.

use std::env;
use std::process;

mod cli;

// A native executable defines its own allocator entry points. Install
// the same meter the Cargo library supplies to all its executables.
#[cfg(feature = "openrattle-native")]
#[global_allocator]
static ALLOCATOR: gaudium::heap_meter::Meter = gaudium::heap_meter::Meter;

fn main() {
    #[cfg(feature = "openrattle-native")]
    gaudium_base::process::run_queue_waiter();
    // This program runs every child entry of the engine, and tells one that asks.
    if gaudium::child_program::answered(&env::args().collect::<Vec<_>>()) {
        return;
    }
    gaudium::child_program::serves_children();
    gaudium::set_build_commit(option_env!("GAUDIUM_BUILD_COMMIT"));
    // A decoder process has nothing of the server's: not its signals, its clock or its options.
    if env::args().nth(1).as_deref() == Some(gaudium::media::soft::process::ARGUMENT) {
        gaudium::media::soft::process::serve();
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Err(error) = gaudium::signals::claim_child_exits() {
        eprintln!("Cannot collect child exits: {error}");
        process::exit(2);
    }
    // ahead of the first thread, so that every thread and worker has it
    gaudium::host_clock::ask();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Err(error) = gaudium::signals::register_direct() {
        eprintln!("Cannot register Direct-SCAL signal handling: {error}");
        process::exit(2);
    }

    #[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
    if let Err(error) = gaudium::panic_guard::install() {
        eprintln!("{error}");
        process::exit(2);
    }

    cli::run();
    #[cfg(all(not(any(feature = "rattle", feature = "openrattle-native")), target_os = "linux", target_arch = "x86_64"))]
    if let Some(code) = gaudium::server::fault_exit::behind_a_fault_signal() {
        process::exit(code);
    }
}
