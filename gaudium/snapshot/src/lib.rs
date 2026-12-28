//! The verified decisions of the engine, the one place where every crate takes them from: plain functions of numbers,
//! from the committed snapshot `verified_snapshot.rs`, or emitted from `verified/*.bend` with the feature `rusty-bends`
//! (`build.rs`).

pub mod verified {
    #![allow(dead_code, clippy::all)]
    include!(concat!(env!("OUT_DIR"), "/verified.rs"));
}

// the twins that it asks are functions of the snapshot: a build that generates `verified` has none
#[cfg(not(feature = "rusty-bends"))]
pub mod snapshot_hooks;
