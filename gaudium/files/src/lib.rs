//! The formats every other crate reads: JSON, base64 and the header of safetensors files.

#[cfg(feature = "rattle")]
use gaudium_both::both;

pub mod base64;
pub mod json;
pub mod safetensors;
