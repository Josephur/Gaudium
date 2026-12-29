//! The lengths that every family counts its K/V caches and its prompt tiles in.

/// KV cache chunk length (matches `CHUNK = 4096` in `attn_prep_gaudi2.c`).
pub const KV_CHUNK: u64 = 4096;
/// Widest prefill tile Qwen3 plans for.
pub const TILE_MAX: u64 = 512;
