//! Tells Cargo which target the engine is built for.

fn main() {
    // Verified core emission and snapshot copy now live in `gaudium/snapshot/build.rs`.
    println!("cargo:rerun-if-changed=build.rs");
}
