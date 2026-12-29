//! The border to the parts of Gaudium written in Rattle: the C functions of `rt/`, behind safe Rust.
//!
//! What crosses it are numbers, flat structs and borrowed slices. The library has a heap of its own, so
//! neither side frees what the other made.
#![allow(unsafe_code)]

pub mod bounds;
pub mod direct_prefix;
pub mod files;
pub mod gguf;
pub mod grammar;
pub mod hostmem;
pub mod media;
pub mod model_spec;
pub mod model_text;
pub mod nemochonk_spec;
pub mod retention;
pub mod safety;
pub mod server_text;
pub mod tokenizer;
pub mod video;

pub use files::{json, safetensors};

/// Raises one of the ways a Rattle library can end its thread, for the tests of the panic guard.
#[cfg(feature = "trial")]
pub fn trial_panic(kind: u32) -> u32 {
    extern "C" {
        fn gr_trial_panic(kind: u32, below: extern "C" fn()) -> u32;
    }
    extern "C" fn below() {
        panic!("a panic of Rust code below Rattle")
    }
    // SAFETY: two plain values.
    unsafe { gr_trial_panic(kind, below) }
}

/// The names of the ways, in the order of `trial_panic`'s argument.
#[cfg(feature = "trial")]
pub const TRIAL_PANICS: [&str; 6] = ["index", "panic", "stack", "division", "overflow", "rust"];
