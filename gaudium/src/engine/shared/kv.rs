//! The lengths that every family counts its K/V caches and its prompt tiles in.

/// KV cache chunk length (matches `CHUNK = 4096` in `attn_prep_gaudi2.c`).
pub const KV_CHUNK: u64 = 4096;
/// Rows of one DeltaNet chunk of the MME recurrence (the solve kernel's blocks are 16 rows; 64
/// rows is the largest chunk whose coefficient rows fit the TPC's local memory beside a table).
pub const GDN_CHUNK: u64 = 64;
/// Widest prefill tile Qwen3 plans for.
pub const TILE_MAX: u64 = 512;
