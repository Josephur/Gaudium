//! Private atomic checkpoints. The journal contains weights and aggregate numbers only.
//! Portable exports carry just the selected inference head and the binding to its base.

mod binding;
mod state;
mod store;
mod wire;
#[cfg(test)]
mod tests;

pub(super) use binding::{fingerprint, tokenizer_files};
pub(crate) use binding::{Binding, Needs, Stats};
pub(crate) use state::State;
pub(super) use store::read_file;
pub use store::{export, inspect};
pub(crate) use store::Store;
pub(crate) use wire::{Reader, Writer};

/// A file without [`Needs`], as the first versions wrote it.
pub(super) const MAGIC: &[u8; 8] = b"DFUSION\x01";
/// A file with [`Needs`] behind the binding.
pub(super) const MAGIC_NEEDS: &[u8; 8] = b"DFUSION\x02";
// Magic, export and backend tags, vocabulary, binding, needs, vector length and checksum.
pub(crate) const EXPORT_OVERHEAD: usize = 8 + 1 + 1 + 4 + 32 + Needs::MAX_BYTES + 8 + 32;
pub(crate) const EMPTY: u8 = 0;
pub(crate) const SETTLED: u8 = 1;
pub(crate) const LIMITED: u8 = 2;
