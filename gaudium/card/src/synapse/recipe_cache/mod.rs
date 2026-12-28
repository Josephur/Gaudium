//! Compiled-recipe cache, zero-dependency SHA-256, build-path-independent TPC ELF hashing,
//! and recipe placement / binding guards.

mod bindings;
mod elf;
mod sha256;
mod store;
#[cfg(test)]
mod tests;

pub use bindings::{verify_launch_bindings, BindingViolation, RetrievedTensorDesc};
pub use elf::{elf_text_sha256_hex, hash_tpc_elf_normalized};
pub use sha256::{sha256_hex, Sha256};
pub use store::{in_use_registry, refresh_recency, RecipeCache, RECIPE_EXT, SHA256_EXT};
pub(super) use store::CompileLock;
