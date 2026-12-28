fn main() {
    gaudium::signals::install();
    if let Err(reason) = gaudium::engine::rapid_family::command() {
        eprintln!("Rapid stopped: {reason}");
        std::process::exit(2);
    }
}
