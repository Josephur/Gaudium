//! Compiled-recipe cache and recipe placement / binding guards.

mod bindings;
mod store;
#[cfg(test)]
mod tests;

pub use bindings::{verify_launch_bindings, BindingViolation, RetrievedTensorDesc};
/// The old path of [`crate::sha256`], for branches that still use it.
pub use crate::sha256::{sha256_hex, Sha256};
pub use store::RecipeCache;
pub(super) use store::CompileLock;
