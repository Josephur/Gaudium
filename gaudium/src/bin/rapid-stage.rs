//! The NemoChonk runner of `tools/rapid`: one load, many prefill and decode programs on the same tokens.

fn main() {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Err(error) = gaudium::signals::claim_child_exits() {
        eprintln!("Rapid stopped: cannot collect child exits: {error}");
        std::process::exit(1);
    }
    if let Err(e) = gaudium::engine::nemochonk::cards::direct_stage::rapid::run() {
        eprintln!("Rapid stopped: {e}");
        std::process::exit(1);
    }
}
