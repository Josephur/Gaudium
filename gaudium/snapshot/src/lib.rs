//! The decision functions of the engine, the one place where every crate takes them from: plain functions of numbers
//! in `verified_snapshot.rs`, and the ones that ask OpenRattle too (`snapshot_hooks`).

#[path = "verified_snapshot.rs"]
#[allow(dead_code, clippy::all)]
pub mod verified;

pub mod snapshot_hooks;
