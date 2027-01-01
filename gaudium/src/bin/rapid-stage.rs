//! The NemoChonk runner of `tools/rapid`: one load, many prefill and decode programs on the same tokens.

// A native executable defines its own allocator entry points. Install
// the same meter the Cargo library supplies to all its executables.
#[cfg(feature = "openrattle-native")]
#[global_allocator]
static ALLOCATOR: gaudium::heap_meter::Meter = gaudium::heap_meter::Meter;

fn main() {
    #[cfg(feature = "openrattle-native")]
    gaudium_base::process::run_queue_waiter();
    gaudium::set_build_commit(option_env!("GAUDIUM_BUILD_COMMIT"));
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version") if args.len() == 1 => {
            println!("rapid-stage {}", gaudium::version());
            return;
        }
        Some("--help" | "-h") if args.len() == 1 => {
            println!(
                "Usage: rapid-stage <kernels | check DIR MODEL KERNELS PROMPT | run DIR MODEL KERNELS PROMPT PCI DEADLINE QUEUE_HOOK H6 | live DIR MODEL KERNELS PROMPT PCI SOCK LEDGER QUEUE_HOOK H6>\nStart sessions with tools/rapid."
            );
            return;
        }
        _ => {}
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Err(error) = gaudium::signals::claim_child_exits() {
        eprintln!("Rapid stopped: cannot collect child exits: {error}");
        std::process::exit(1);
    }
    // Ahead of the first thread, so every worker and guard thread inherits it.
    gaudium::host_clock::ask();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Err(error) = gaudium::panic_guard::install() {
        eprintln!("Rapid stopped: {error}");
        std::process::exit(1);
    }
    if let Err(e) = gaudium::engine::nemochonk::cards::direct_stage::rapid::run() {
        eprintln!("Rapid stopped: {e}");
        std::process::exit(1);
    }
}
