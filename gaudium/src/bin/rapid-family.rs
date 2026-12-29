fn main() {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Err(error) = gaudium::signals::claim_child_exits() {
        eprintln!("Rapid stopped: cannot collect child exits: {error}");
        std::process::exit(2);
    }
    gaudium::signals::install();
    if let Err(reason) = gaudium::engine::rapid_family::command() {
        eprintln!("Rapid stopped: {reason}");
        std::process::exit(2);
    }
}
