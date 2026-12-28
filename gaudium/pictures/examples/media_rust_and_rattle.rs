//! Reads the heads of media files in Rust and in Rattle, damaged and whole, compares every answer and prints the times:
//! `tools/rattle/cargo run --release -p gaudium-pictures --example media_rust_and_rattle -- [FOLDER ...]` (without one:
//! the pictures the tests decode).
use gaudium_both::both::{self, Dice};
use gaudium_pictures::media_both;
use std::path::Path;

fn main() {
    let mut files: Vec<_> = std::env::args_os().skip(1).flat_map(|a| media_both::files_in(Path::new(&a))).collect();
    if files.is_empty() {
        files = media_both::files_in(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data/vision")));
    }
    let mut dice = Dice(1207);
    let seen = media_both::answers(&mut dice, 60_000, &files);
    println!("media heads: {} inputs, {} differ, {} files", seen.inputs, seen.differ, files.len());
    println!("\n| Part | Bytes | Rust | Rattle | Rattle / Rust |\n|---|---|---|---|---|");
    media_both::races(&mut dice, &files);
    print!("\n{}", both::report());
    if seen.differ != 0 {
        std::process::exit(1);
    }
}
