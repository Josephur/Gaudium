//! The NemoChonk runner of `tools/rapid`: one load, many prefill and decode programs on the same tokens.

fn main() {
    if let Err(e) = gaudium::engine::nemochonk::cards::direct_stage::rapid::run() {
        eprintln!("Rapid stopped: {e}");
        std::process::exit(1);
    }
}
