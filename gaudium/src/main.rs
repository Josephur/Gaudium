//! Gaudium CLI entry point (Verified Core + Host Subsystems + Intel Gaudi 2 SynapseAI Shell).

use std::env;
use std::process;

mod cli;

fn main() {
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
    // ahead of the first thread, so that every thread and worker has it
    gaudium::host_clock::ask();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Err(error) = gaudium::signals::register_direct() {
        eprintln!("Cannot register Direct-SCAL signal handling: {error}");
        process::exit(2);
    }

    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    if let Err(error) = gaudium::panic_guard::install() {
        eprintln!("{error}");
        process::exit(2);
    }

    cli::run();
}
