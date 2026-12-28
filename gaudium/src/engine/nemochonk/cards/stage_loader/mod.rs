//! Per-card HBM weight/state arena layout and parallel streaming loader for NemoChonk.
//!
//! Works uniformly from `N = 1` (Nano, ~63 GB on one HL-225) to `N = 4+` (Flash, ~258 GB across
//! four HL-225 cards) with zero hardcoded dimensions. Every tensor offset, padding rule, and state
//! buffer is derived from [`NemoChonkSpec`], [`PlacementPlan`], and [`CardStagePlan`].
//!
//! - Reuses [`MoeWeightsPlan`], [`DenseFfnWeightsPlan`], [`HeadWeightsPlan`], and their
//!   streaming uploaders from `engine::nemochonk::experts::weights` directly (zero duplication).
//! - Packs GDP convolution weights into `[4, 704 * H]` BF16 and pads `a_log`/`dt_bias` to 64
//!   FP32 lanes to match `engine::nemochonk::recurrent` kernels exactly.
//! - Pads narrow MME projection outputs (`w_decay`, `w_beta`, `indexer.weights_proj`) up to a
//!   multiple of 128 rows with zero rows so standard `direct_dense::bf16_nk` runs them cleanly.
//! - Calls `safetensors::advise_dontneed` on large mapped tensors immediately after PDMA upload
//!   so 4 parallel Flash workers stay well within host RAM limits.

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod live;
pub(crate) mod compact;
mod formats;
mod plan;
mod reads;
#[cfg(test)]
pub(super) use reads::tests::{place_state, placed, placed_rows};
pub(crate) mod speed;

pub use formats::*;
pub use plan::*;
pub use reads::*;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub const LOAD_CHECK_FLAG: &str = "--nemochonk-load-check";
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub const LOAD_WORKER_FLAG: &str = "--nemochonk-load-worker";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::cards::pci::parse_pci_list;
    use crate::engine::nemochonk::cards::placement::{
        plan_placement, CardBudget, PlacementPlan, PlacementRequest, SpecPlacementOpts,
    };
    use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};

    #[test]
    fn stage_arena_plans_real_nano_1card_and_flash_4cards_with_exact_disjoint_slices() {
        // 1. Nano on 1 HL-225 at 1M context, 1 lane, MTP enabled.
        let nano = nano_spec_for_tests();
        let nano_pcis = parse_pci_list("01:00.0").unwrap();
        let nano_budgets = vec![CardBudget::test_hl225(nano_pcis[0].clone())];
        let nano_state = nano.default_state_opts(1_048_576, 1);
        let nano_req = PlacementRequest::from_spec(
            &nano,
            SpecPlacementOpts {
                state: nano_state,
                max_step_rows: 16,
                tile_rows: 64,
                prefix_slots: 0,
                include_vision: false,
                include_mtp: true,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: 2,
            },
            nano_budgets,
        )
        .unwrap();
        let nano_plan = plan_placement(&nano_req).unwrap();
        assert_eq!(nano_plan.stages.len(), 1);
        let nano_arena = StageArenaPlan::plan(
            &nano,
            &nano_plan,
            &nano_plan.stages[0],
            nano_state,
            64,
            2,
            0,
        )
        .unwrap();
        assert!(nano_arena.tok_embeddings.is_some());
        assert!(nano_arena.head.is_some());
        assert!(nano_arena.mtp.is_some());
        assert_eq!(nano_arena.blocks.len(), nano.num_blocks);
        assert!(nano_arena.total_hbm_bytes < 80 << 30);
        // Every top-level slice must be 128-byte aligned.
        assert_eq!(nano_arena.border_rx.offset % 128, 0);
        assert_eq!(nano_arena.border_tx.offset % 128, 0);
        assert_eq!(nano_arena.scratch.offset % 128, 0);

        // 2. Flash on 4 HL-225 cards at 1M context, 4 lanes, MTP enabled.
        let flash = flash_spec_for_tests();
        let flash_pcis = parse_pci_list("01:00.0,02:00.0,03:00.0,04:00.0").unwrap();
        let flash_budgets: Vec<CardBudget> = flash_pcis
            .into_iter()
            .map(CardBudget::test_hl225)
            .collect();
        let flash_state = flash.default_state_opts(1_048_576, 4);
        let flash_req = PlacementRequest::from_spec(
            &flash,
            SpecPlacementOpts {
                state: flash_state,
                max_step_rows: 16,
                tile_rows: 64,
                prefix_slots: 0,
                include_vision: false,
                include_mtp: true,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: 2,
            },
            flash_budgets,
        )
        .unwrap();
        let flash_plan = plan_placement(&flash_req).unwrap();
        assert_eq!(flash_plan.stages.len(), 4);

        let mut covered = 0usize;
        let mut sum_weights = 0u64;
        for (rank, st) in flash_plan.stages.iter().enumerate() {
            let arena = StageArenaPlan::plan(
                &flash,
                &flash_plan,
                st,
                flash_state,
                64,
                2,
                0,
            )
            .unwrap();
            assert_eq!(arena.tok_embeddings.is_some(), rank == 0 || rank == 3);
            assert_eq!(arena.head.is_some(), rank == 3);
            assert_eq!(arena.mtp.is_some(), rank == 3);
            assert_eq!(arena.lane_state.total_lanes_bytes, arena.state_arena.bytes);
            assert_eq!(arena.block_start, covered);
            covered = arena.block_end;
            sum_weights += arena.weight_bytes;
            assert!(arena.total_hbm_bytes < 90 << 30);
        }
        assert_eq!(covered, flash.num_blocks);
        // Planned HBM weights should match checkpoint trunk+MTP bytes + card-3 MTP local tok_embeddings
        // closely (within MME padding + F32 logits < 512 MiB).
        let ckpt_text_bytes = flash.trunk_weight_bytes().unwrap()
            + flash.mtp_weight_bytes().unwrap()
            + flash.tok_embeddings.bytes().unwrap();
        // The drafter's FP8 head is a second copy of the readout, resident beside the MTP weights.
        let draft_head = StageFormats::from_env(&flash).unwrap().draft_head;
        let ckpt_text_bytes = ckpt_text_bytes
            + draft_head.weight_bytes(flash.dim, flash.vocab_size as usize)
                .unwrap();
        assert!(sum_weights >= ckpt_text_bytes);
        assert!(
            sum_weights - ckpt_text_bytes < (512 << 20),
            "unexpected weight overhead: sum={sum_weights}, ckpt={ckpt_text_bytes}"
        );
    }

    #[test]
    fn flash_4hpu_fp8_kv_and_indexer_memory_accounting_and_hbm_savings_across_contexts_and_lanes() {
        use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};

        let flash = flash_spec_for_tests();
        let make_budgets = || {
            parse_pci_list("01:00.0,02:00.0,03:00.0,04:00.0")
                .unwrap()
                .into_iter()
                .map(CardBudget::test_hl225)
                .collect::<Vec<_>>()
        };

        let plan_and_check = |ctx: u64,
                              lanes: u64,
                              kv: Option<KvCacheFormat>,
                              idx: Option<IndexerCacheFormat>|
         -> Result<(PlacementPlan, Vec<StageArenaPlan>), String> {
            let state = flash
                .default_state_opts(ctx, lanes)
                .with_cache_formats(kv, idx);
            let req = PlacementRequest::from_spec(
                &flash,
                SpecPlacementOpts {
                    state,
                    max_step_rows: 8,
                    tile_rows: 1024,
                    prefix_slots: 0,
                    include_vision: false,
                    include_mtp: true,
                    kernel_code_bytes_per_card: 16 << 20,
                    border_buffers: 2,
                },
                make_budgets(),
            )?;
            let plan = plan_placement(&req)?;
            let mut arenas = Vec::with_capacity(plan.stages.len());
            for st in &plan.stages {
                let arena = StageArenaPlan::plan(&flash, &plan, st, state, 1024, 2, 8)?;
                // Verify exact format & MTP byte accounting parity between PlacementPlan and StageArenaPlan.
                assert_eq!(arena.lane_state.kv_format, state.kv_format);
                assert_eq!(arena.lane_state.indexer_format, state.indexer_format);
                assert_eq!(arena.lane_state.mtp_kv_format, state.mtp_kv_format);
                assert_eq!(arena.lane_state.mtp_indexer_format, state.mtp_indexer_format);
                if st.has_drafter {
                    assert_eq!(arena.lane_state.mtp_blocks.len(), 1);
                    let mtp_off = arena.lane_state.mtp_blocks[0];
                    let exp_kv_tok = state
                        .mtp_kv_format
                        .bytes_per_token(flash.n_kv_heads, flash.head_dim)
                        .unwrap();
                    let exp_idx_tok = state
                        .mtp_indexer_format
                        .bytes_per_token(flash.mtp.as_ref().unwrap().dsa.head_dim)
                        .unwrap();
                    assert_eq!(
                        mtp_off.k_row_bytes + mtp_off.v_row_bytes + mtp_off.kv_scale_row_bytes,
                        exp_kv_tok
                    );
                    assert_eq!(
                        mtp_off.idx_k_row_bytes + mtp_off.idx_k_scale_row_bytes,
                        exp_idx_tok
                    );
                    assert_eq!(
                        mtp_off.kv_scale_off.is_some(),
                        matches!(state.mtp_kv_format, KvCacheFormat::Fp8Group128F32Scale)
                    );
                    assert_eq!(
                        mtp_off.idx_k_scale_off.is_some(),
                        matches!(state.mtp_indexer_format, IndexerCacheFormat::Fp8Group128)
                    );
                }
                arenas.push(arena);
            }
            Ok((plan, arenas))
        };

        // Verify exact byte savings across 128K, 256K, 1M and B = 1, 2, 4, 8.
        for &ctx in &[131_072u64, 262_144, 1_048_576] {
            for &lanes in &[1u64, 2, 4, 8] {
                let res_bf16_bf16 = plan_and_check(
                    ctx,
                    lanes,
                    Some(KvCacheFormat::Bf16),
                    Some(IndexerCacheFormat::Bf16),
                );
                let res_default = plan_and_check(ctx, lanes, None, None);
                let res_fp8_fp8 = plan_and_check(
                    ctx,
                    lanes,
                    Some(KvCacheFormat::Fp8Group128F32Scale),
                    Some(IndexerCacheFormat::Fp8Group128),
                );

                // FP8 KV + FP8 Indexer fits across ALL tested contexts & B=1..=8 (including 1M x B=8!).
                let (p_fp8, a_fp8) = res_fp8_fp8.unwrap_or_else(|e| {
                    panic!("Flash 4-HPU FP8 KV+Idx must fit at ctx={ctx} B={lanes}: {e}")
                });
                let total_kv_idx = |arenas: &[StageArenaPlan]| -> u64 {
                    arenas
                        .iter()
                        .map(|a| {
                            u64::from(a.lane_state.lanes)
                                * (a.lane_state.summary.trunk_kv_bytes_per_lane
                                    + a.lane_state.summary.trunk_indexer_bytes_per_lane
                                    + a.lane_state.summary.mtp_bytes_per_lane)
                        })
                        .sum()
                };
                // 12 trunk '*' + 1 MTP = 13 layers, each 528 + 132 = 660 B/tok.
                assert_eq!(total_kv_idx(&a_fp8), 13 * 660 * ctx * lanes);

                if let Ok((p_def, a_def)) = &res_default {
                    // Default BF16 KV + FP8 Indexer: 13 layers, each 1,024 + 132 = 1,156 B/tok.
                    assert_eq!(total_kv_idx(a_def), 13 * 1156 * ctx * lanes);
                    let saved = total_kv_idx(a_def) - total_kv_idx(&a_fp8);
                    assert_eq!(saved, 13 * 496 * ctx * lanes);
                    assert!(
                        p_fp8.total_hbm_bytes < p_def.total_hbm_bytes,
                        "FP8 KV+Idx must strictly reduce total planned HBM at ctx={ctx} B={lanes}"
                    );
                    // Default must keep kv_scale absent on every trunk and MTP block.
                    for a in a_def {
                        assert!(a.lane_state.sparse_blocks.iter().all(|s| s.kv_scale_off.is_none()));
                        assert!(a.lane_state.mtp_blocks.iter().all(|s| s.kv_scale_off.is_none()));
                    }
                } else {
                    // At 1M x B=8, default BF16 KV exceeds 96 GiB/card while FP8 KV+Idx fits cleanly!
                    assert_eq!((ctx, lanes), (1_048_576, 8));
                }

                if let Ok((p_bb, a_bb)) = &res_bf16_bf16 {
                    // BF16 KV + BF16 Indexer: 13 layers, each 1,024 + 256 = 1,280 B/tok.
                    assert_eq!(total_kv_idx(a_bb), 13 * 1280 * ctx * lanes);
                    assert!(p_bb.total_hbm_bytes > p_fp8.total_hbm_bytes);
                }

                let fmt_stages = |res: &Result<(PlacementPlan, Vec<StageArenaPlan>), String>| -> String {
                    match res {
                        Ok((p, a)) => {
                            let st: Vec<String> = a
                                .iter()
                                .map(|x| format!("{:.2}", x.total_hbm_bytes as f64 / (1u64 << 30) as f64))
                                .collect();
                            let max_s = a.iter().map(|x| x.total_hbm_bytes).max().unwrap_or(0) as f64
                                / (1u64 << 30) as f64;
                            let tot_state = a.iter().map(|x| x.state_bytes).sum::<u64>() as f64
                                / (1u64 << 30) as f64;
                            let _ = p;
                            format!("[{}] max={max_s:.2}GiB state={tot_state:.2}GiB", st.join(","))
                        }
                        Err(_) => "OOM".into(),
                    }
                };
                eprintln!(
                    "FLASH4 ctx={ctx:7} B={lanes} | bf16+bf16: {} | bf16+fp8(def): {} | fp8+fp8: {}",
                    fmt_stages(&res_bf16_bf16),
                    fmt_stages(&res_default),
                    fmt_stages(&Ok((p_fp8, a_fp8))),
                );
            }
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn stage_load_summary_separates_v2_and_verify_phase_timers_truthfully() {
        let streamed = 54u64 * (1u64 << 30);
        let planned = 55u64 * (1u64 << 30);
        let v2_line = live::format_stage_load_summary(
            0, 1, 0.125, 10, streamed, planned, 6.0, 4.2, true, 1.5, 3.1, 0.05, 0.025, 0.018, 50,
        );
        assert!(v2_line.contains("streamed=54.00 GiB (planned=55.00 GiB) in 6.00 s (9.66 GB/s, pack_wait=4.20 s; v2_scan=1.50 s, v2_pack_chunk_max=3.10 s, v2_asm_meta=0.05 s) + mtp_extras=25.0 ms + verify=18.0 ms (50 tensor-kind samples OK)"), "{v2_line}");

        let bf16_line = live::format_stage_load_summary(
            0, 1, 0.0, 10, streamed, planned, 4.0, 3.0, false, 0.0, 0.0, 0.0, 0.012, 0.015, 54,
        );
        assert!(bf16_line.contains("streamed=54.00 GiB (planned=55.00 GiB) in 4.00 s (14.50 GB/s, pack_wait=3.00 s) + mtp_extras=12.0 ms + verify=15.0 ms (54 tensor-kind samples OK)"), "{bf16_line}");
        assert!(!bf16_line.contains("v2_scan="), "{bf16_line}");
    }
}
