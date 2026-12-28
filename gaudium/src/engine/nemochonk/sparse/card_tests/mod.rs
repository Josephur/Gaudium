//! On-card verification, 1M-context retrieval, per-token latency measurements, and real Nano
//! block-3 reference comparison for all 16 NemoChonk DSA Sparse Attention + Indexer kernels
//! (`#[ignore = "needs a NemoChonk card"]`).
//!
//! Run on one card with `--ignored --exact --test-threads=1 --nocapture` and:
//! - `GAUDIUM_KERNELS`: directory containing rebuilt `dsa_*_gaudi2.o` objects
//! - `GAUDIUM_H6`: path to verified H6 SFU coefficients table
//! - `GAUDIUM_MODEL`: path to NemoChonk-Nano checkpoint directory
//! - `GAUDIUM_NEMO_REF` (optional, used by `card_dsa_real_nano_block3_against_n1_ref`): directory
//!   containing the 32-bit reference `.npy` dumps for a prompt (e.g. `capital`).

mod all_kernels_tests;
mod decode_index_ab_tests;
mod memory;
mod nano_block3_tests;
mod numbers;
mod profile;
mod programs;
mod reference;
mod speed_breakdown_tests;
mod sram_streaming_tests;
mod tiled_attention_tests;

/// Tests ALL 16 DSA kernels on a real card:
/// 1. `dsa_layernorm` (Nano 3072 & Flash 5632) + concurrent busy MMEs + poisoned output
/// 2. `dsa_idx_prep` (FP8 & BF16) + zero-clobber on poisoned adjacent slots + concurrent MMEs
/// 3. Single-stage 8K exact top-2,048 (signed weights, 200-way tie, NaN, causal mask, `dsa.sharing`,
///    FP8 & BF16 KV attention) + concurrent MMEs
/// 4. FULL 1,048,576-TOKEN (`1M`) two-stage exact top-2,048 + start(17)/middle(524,288)/end(1,048,550)
///    needle retrieval + cross-chunk tie plateau + wide `T=16` == single-row `T=1 x 16` BIT-EXACT!
/// 5. Real on-card latency (`Evidence A`) at 8K, 128K, and 1M for Nano & Flash (`T=1` & `T=16`)!
#[test]
#[ignore = "needs a NemoChonk card"]
fn card_dsa_all_16_kernels_exact_1m_and_concurrent_mme() {
    all_kernels_tests::card_dsa_all_16_kernels_exact_1m_and_concurrent_mme();
}

/// Runs REAL NemoChonk-Nano block 3 (`*` Sparse MQA + Lightning Indexer, sublayer `layers.5.*`)
/// on a Gaudi 2 card against N1's 32-bit CPU reference (`GAUDIUM_NEMO_REF`, e.g. `capital`):
/// compares prefill (6 tokens) and decode step 0 (`pos=6`) `sparse_indices`, `indexer_scores`,
/// and `mixer_out` using on-card MME projections + our real DSA TPC kernels!
#[test]
#[ignore = "needs a NemoChonk card"]
fn card_dsa_real_nano_block3_against_n1_ref() {
    nano_block3_tests::card_dsa_real_nano_block3_against_n1_ref();
}

/// Captures exact HL-225 per-launch hardware traces (`direct_trace::capture`, 50 MHz PSOC clock),
/// streamed wall-clock host launch gaps, and active HBM traffic for:
/// 1. NemoChonk DSA 1M Indexer + Sparse Attention across T = 1, 4, 16, 64, 256, 512, 1024 at
///    8K, 128K, 1M (Flash H_idx=8/H_q=32 + Nano H_idx=4/H_q=16 comparison).
/// 2. NemoChonk GDP Recurrence across T = 1, T = 4 drafted, and wide prompt tiles T = 64, 256,
///    512, 1024 (Flash H=40 and Nano H=24).
///
/// Requires `GAUDIUM_KERNELS` containing all 27 `gdp_*` + `dsa_*` `.o` objects, `GAUDIUM_H6`,
/// and `GAUDIUM_MODEL`.
#[test]
#[ignore = "needs a NemoChonk card"]
fn card_dsa_and_gdp_speed_breakdown() {
    speed_breakdown_tests::card_dsa_and_gdp_speed_breakdown();
}

/// Real HL-225 verification & full 8K / 128K / 1M speed scorecard for the 48 MiB SRAM descending
/// (newest -> oldest, `>=` tie rule) exact streaming indexer across:
/// - Random uniform keys,
/// - Strictly rising keys (favors recent tokens),
/// - Strictly falling keys (100% adversarial worst case for descending),
/// - 1M-way tie plateau (+ scattered needles),
/// - Real Nano Block 3 weights (`wq_b`, `wk`, `k_norm`, `weights_proj`) on real token embeddings!
/// Also verifies 0 bit differences across `T = 1 == 4 == 16 == 64 == 256 == 512 == 1,024` and
/// compares against updated HBM two-stage (`hold=true` + fast even/odd score + `<32 KiB` select).
#[test]
#[ignore = "needs a NemoChonk card"]
fn card_dsa_sram_streaming_1m_benchmark_and_verify() {
    sram_streaming_tests::card_dsa_sram_streaming_1m_benchmark_and_verify();
}

/// On-card verification and timing of 32-row ping-pong tiled sparse attention (`155 MiB` scratch
/// vs `4.3 GiB` untiled) across `T = 1, 16, 27, 32, 50, 64, 256, 1,024` for Flash (`H_q=32`) and
/// Nano (`H_q=16`), verifying 0 bit diffs vs flat / single-row execution in both FP8 KV and BF16 KV.
#[test]
#[ignore = "needs a NemoChonk card"]
fn card_dsa_tiled_sparse_attention_1024_and_verify() {
    tiled_attention_tests::card_dsa_tiled_sparse_attention_1024_and_verify();
}

/// Focused HL-225 A/B micro-benchmark & 0-bit-diff verification for Nano-95B (`H_idx = 4`, FP8
/// indexer) decode/verify HBM scan (`64K..1M`, `T = 1, 2, 3, 4, 8, 16`): compares legacy serial
/// single-`raw` two-stage (`decode_idx_fastpath = false`) vs fast-path (`decode_idx_fastpath = true`,
/// `fastpath_chunks_batch`, `balanced_pack_ns`, ping-pong `raw_alt`, `dsa_dag_predecessors`,
/// single-stage `64K`).
#[test]
#[ignore = "needs a NemoChonk card"]
fn card_nano_decode_hbm_index_ab() {
    decode_index_ab_tests::card_nano_decode_hbm_index_ab();
}
