//! Native entry for the same frozen source Cargo stages via its build script.
//! This target never regenerates or edits the snapshot.
#[path = "verified_snapshot.rs"]
pub mod verified;
pub mod snapshot_hooks;
