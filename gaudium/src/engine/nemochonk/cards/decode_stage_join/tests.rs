//! Tests of the writing programs: binding, addresses and the unpacking of scores.

use super::compile::{order_shape, shape_digest};
use super::helpers::WritingPart;
use super::layout::cached_moe_schedule;
use super::exact_tests::{check_joined_stage, Noting};
use super::*;
use crate::engine::direct_abi::host_table;
use crate::engine::direct_experts::routes::Routes;
use crate::engine::nemochonk::cards::decode_cache::{
    dummy_launch, DecodeProgramKey, ExpertClass, JoinedNodeGroup, PinnedLauncher, StageDecodeUnit,
};
use crate::engine::nemochonk::cards::pci::PciAddr;
use crate::engine::nemochonk::cards::placement::{
    plan_placement, CardBudget, PlacementRequest, SpecPlacementOpts,
};
use crate::engine::nemochonk::cards::stage_loader::{
    FfnWeightsPlan, FormatVars, MixerWeightsPlan, StageArenaPlan, StageFormats, KEPT_SCORE_ROWS,
};
use crate::engine::nemochonk::experts::dense::DenseFfnConfig;
use crate::engine::nemochonk::experts::direct_kernels::{HostLauncher, DEFS};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::wide::{
    BankStorage, WideMoeBackend, WideMoeOptions, WideMoeSchedule,
};
use crate::engine::nemochonk::recurrent::GdpGeometry;
use crate::engine::nemochonk::sparse::DsaGeometry;
use crate::engine::nemochonk::spec::tests::flash_spec_for_tests;
use crate::engine::nemochonk::spec::{FfnSpec, NemoChonkSpec};
use g2cf_exec::{
    arena::{Arena, Span},
    packets::dag::{Dag, Node, Operation},
    tpc::KERNEL_BYTES,
};
use std::collections::BTreeMap;

pub(super) const STOCK_COMPLETION_DEPTH: u32 = 128;
pub(super) const STOCK_SHARED_PAGES: usize = 32_768;

pub(super) use super::super::lossless::admission::HostPinnedLauncher;

#[test]
fn writing_cursor_stays_absolute_across_context_buckets() {
    use crate::engine::nemochonk::cards::decode_cache::step_ctx_bucket;
    use crate::engine::nemochonk::cards::direct_stage::ScratchBump;

    let backing = Arena::hbm(0x1001_6008_0000_0000, 1 << 20).unwrap().backing();
    let capacity = 262_144u32;
    for rows in [1u32, 4] {
        let ctrl = UnifiedCtrlLayout::allocate(&mut ScratchBump::new(backing), rows, 1, 2).unwrap();
        for edge in [32_768u64, 65_536, 131_072] {
            for start in [edge - u64::from(rows), edge - 1, edge, edge + 4] {
                let end = start + u64::from(rows);
                let bucket = step_ctx_bucket(end, capacity, true).unwrap();
                let pack = |keys| ctrl.validate_and_pack(start, capacity.into(), keys, 64, true, &[1; 4], &[0], 2);
                let packed = pack(bucket).unwrap();
                for (&off, &(row, _)) in ctrl.cur_offs.iter().zip(&ctrl.gdp_chunks) {
                    let cursor = u32::from_le_bytes(packed[off..off + 4].try_into().unwrap());
                    assert_eq!(u64::from(cursor), start + u64::from(row));
                }
                if end > edge {
                    assert!(pack(edge as u32).is_err());
                }
            }
        }
    }
}

#[test]
fn bound_programs_require_their_own_scratch_and_can_only_be_taken_once() {
    let span = Arena::hbm(0x1001_6080_0000_0000, 256).unwrap().backing();
    let node = Node { op: Operation::Tpc(dummy_launch().unwrap()), after: vec![] };
    let mut units = [StageDecodeUnit::Plain(JoinedNodeGroup {
        nodes: vec![node.clone()],
        reuse: vec![span],
        block_count: 1,
    })];
    let mut heads = [vec![node]];
    let mut take = |part: WritingPart<'_>| part.take(&mut units, &mut heads);
    assert!(take(WritingPart::Group(0, &[])).is_err());
    assert!(take(WritingPart::Group(1, &[span])).is_err());
    assert!(take(WritingPart::Head(1)).is_err());
    assert_eq!(take(WritingPart::Group(0, &[span])).unwrap().len(), 1);
    assert!(take(WritingPart::Group(0, &[span])).is_err());
    assert_eq!(take(WritingPart::Head(0)).unwrap().len(), 1);
    assert!(take(WritingPart::Head(0)).is_err());
}

#[test]
fn blocked_fp32_logits_unpack_is_exact_for_all_rows_and_partial_tail() {
    let rows = 5u32;
    let vocab = 10_000u32;
    let cb = 4_096u32;
    let mut raw = Vec::new();
    let mut expected = vec![0.0f32; (rows * vocab) as usize];
    let mut col0 = 0u32;
    while col0 < vocab {
        let cols = (vocab - col0).min(cb);
        for r in 0..rows {
            for c in 0..cols {
                let val = (r as f32) * 100_000.0 + ((col0 + c) as f32) * 0.25;
                raw.extend_from_slice(&val.to_le_bytes());
                expected[(r * vocab + col0 + c) as usize] = val;
            }
        }
        col0 += cols;
    }
    let (tokens, got) = decode_blocked_fp32_logits(&raw, rows, vocab, cb, true).unwrap();
    assert_eq!(got.len(), expected.len());
    for (a, b) in got.iter().zip(expected.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(tokens, vec![vocab as i32 - 1; rows as usize]);
    let (greedy, scores) = decode_blocked_fp32_logits(&raw, rows, vocab, cb, false).unwrap();
    assert_eq!(tokens, greedy);
    assert_eq!(scores.capacity(), 0);
}

#[test]
fn blocked_head_greedy_respects_row_boundaries_ties_and_invalid_shapes() {
    // Blocks of widths 2, 2, 1. Row zero ties across blocks. Row one wins in the tail.
    let raw: Vec<_> = [
        f32::NAN, 9., 5., 4., 9., 0., -1., 7., 1., 8.,
    ].into_iter().flat_map(f32::to_le_bytes).collect();
    for want in [false, true] {
        let (ids, logits) = decode_blocked_fp32_logits(&raw, 2, 5, 2, want).unwrap();
        assert_eq!(ids, [1, 4]);
        assert_eq!(logits.len(), if want { 10 } else { 0 });
        for (r, v, c) in [(2, 5, 0), (2, 6, 2), (0, 5, 2), (u32::MAX, i32::MAX as u32, 1)] {
            assert!(decode_blocked_fp32_logits(&raw, r, v, c, want).is_err());
        }
    }
}

/// Steps and drafts run between the programs of a tile of another lane. Every program of theirs
/// binds with only the weights, their own lane, the memory of steps and the kept scores of their
/// lane, so none can reach a tile's scratch or borders, or another lane.
#[test]
fn steps_and_drafts_reach_no_memory_of_a_tile_or_of_another_lane() {
    check_flash_steps(8, FlashCheck::Memory, &StageFormats::BF16);
}

#[test]
fn fp8_dense_blocks_and_the_fp8_draft_head_bind_all_four_flash_stages() {
    let spec = flash_spec_for_tests();
    let formats = StageFormats::resolve(&spec, FormatVars { fp8: Some("1"), draft_head: Some("full-fp8"), dense: Some("fp8"), ..FormatVars::default() }).unwrap();
    check_flash_steps(8, FlashCheck::Memory, &formats);
}

/// FP8 weights and FP8 caches are chosen apart and meet in one plan.
#[test]
fn fp8_weights_with_fp8_kv_and_indexer_bind_all_four_flash_stages() {
    let spec = flash_spec_for_tests();
    let formats = StageFormats::resolve(&spec, FormatVars { fp8: Some("1"), draft_head: Some("full-fp8"), dense: Some("fp8"), ..FormatVars::default() }).unwrap();
    check_flash_steps(8, FlashCheck::Fp8Caches, &formats);
}

/// The BF16 load under the cut `GAUDIUM_NEMO_STAGE_BALANCE=decode` asks for: the last card holds
/// four blocks, the head and the drafter, and its steps and drafts bind as before.
#[test]
fn steps_and_drafts_bind_all_four_flash_stages_under_the_decode_cut() {
    let spec = flash_spec_for_tests();
    let formats = StageFormats::resolve(&spec, FormatVars { stage_balance: Some("decode"), ..FormatVars::default() }).unwrap();
    check_flash_steps(8, FlashCheck::Memory, &formats);
}

#[test]
fn full_fp8_projections_and_mixers_bf16_bind_all_four_flash_stages() {
    let spec = flash_spec_for_tests();
    let full = StageFormats::resolve(
        &spec,
        FormatVars { full_fp8: Some("1"), draft_head: Some("full-fp8"), ..FormatVars::default() },
    )
    .unwrap();
    check_flash_steps(8, FlashCheck::Memory, &full);

    let mixed = StageFormats::resolve(
        &spec,
        FormatVars {
            full_fp8: Some("1"),
            draft_head: Some("full-fp8"),
            mixers_bf16: Some("0,3,20,39"),
            ..FormatVars::default()
        },
    )
    .unwrap();
    check_flash_steps(8, FlashCheck::Fp8Caches, &mixed);
}

/// Proves Stage 3 FP8 target LM head + FP8 MTP drafter layers bind across all 4 Flash stages
/// inside `step_mem` + `kept_scores`, both with a dedicated FP8 draft head and with
/// `GAUDIUM_DRAFT_SHORTLIST=0` (reusing the FP8 target head directly in `MtpDraftHeadMode::FullBf16`
/// alongside FP8 KV + FP8 indexer caches).
#[test]
fn stage3_fp8_target_head_and_drafter_layers_bind_all_four_flash_stages() {
    let spec = flash_spec_for_tests();
    let full_s3 = StageFormats::resolve(
        &spec,
        FormatVars {
            full_fp8: Some("1"),
            draft_head: Some("full-fp8"),
            drafter_layers: Some("fp8"),
            target_head: Some("fp8"),
            ..FormatVars::default()
        },
    )
    .unwrap();
    check_flash_steps(8, FlashCheck::Memory, &full_s3);

    let shared_head = StageFormats::resolve(
        &spec,
        FormatVars {
            drafter_layers: Some("fp8"),
            target_head: Some("fp8"),
            draft_head: Some("0"),
            ..FormatVars::default()
        },
    )
    .unwrap();
    check_flash_steps(8, FlashCheck::Fp8Caches, &shared_head);
}

/// Proves the non-V2 unified stage writing planner (`plan_unified_stage_writing`) and
/// BF16-fallback `WideMoeSchedule` (`Routes::around` with FP8 `down_proj`/`up_proj`) both bind
/// cleanly under `GAUDIUM_NEMO_FULL_FP8=1` on Nano-95B and Flash-422B.
#[test]
fn decode_cache_and_wide_fallback_bind_with_full_fp8_projections() {
    use crate::engine::direct_abi::TableTexts;
    use crate::engine::direct_experts::routes::{RouteUser, ROUTE_ARENA};
    use crate::engine::nemochonk::spec::tests::nano_spec_for_tests;
    use g2cf_exec::packets::{dag::CompactOwner, SyncPool};
    use g2cf_proto::mme_indirect::CAP_ALL;

    let dir = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from);
    let texts = dir.as_ref().map(|d| TableTexts::load(&DEFS, d).expect("load real kernels"));
    let n2_auth = host_table(&DEFS, texts.as_ref()).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES).unwrap().backing();
    let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20).unwrap().backing();
    let mut control = Arena::hbm(0x1001_60f0_0000_0000, 64 << 20).unwrap();
    let words = control.persistent(ROUTE_ARENA, 4096).unwrap();
    let table = control.persistent(512 << 10, 4096).unwrap();
    let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();
    let staged: Vec<_> = n2_auth
        .iter()
        .enumerate()
        .map(|(i, k)| (n2_code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).unwrap(), k))
        .collect();

    for (label, spec, n_cards) in [
        ("Nano", nano_spec_for_tests(), 1usize),
        ("Flash", flash_spec_for_tests(), 4usize),
    ] {
        let formats = StageFormats::resolve(
            &spec,
            FormatVars {
                full_fp8: Some("1"),
                draft_head: Some("full-fp8"),
                drafter_layers: Some("fp8"),
                target_head: Some("fp8"),
                ..FormatVars::default()
            },
        )
        .unwrap();
        let budgets: Vec<CardBudget> = (0..n_cards)
            .map(|r| {
                CardBudget::from_dram_bytes(
                    PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap(),
                    96 << 30,
                    false,
                )
            })
            .collect();
        let state_opts = spec.default_state_opts(32_768, 1);
        let req = PlacementRequest::from_spec_with_formats(
            &spec,
            SpecPlacementOpts {
                state: state_opts,
                max_step_rows: 4,
                tile_rows: 1024,
                prefix_slots: 0,
                include_vision: false,
                include_mtp: true,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: 2,
            },
            budgets,
            &formats,
        )
        .unwrap();
        let placement = plan_placement(&req).unwrap();
        let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
        let dsa_geom = DsaGeometry::from_spec(
            &spec,
            &spec.dsa,
            state_opts.kv_format,
            state_opts.indexer_format,
        )
        .unwrap();

        for stage in &placement.stages {
            let arena = StageArenaPlan::plan_with_formats(
                &spec, &placement, stage, state_opts, 1024, 2, 4, &formats,
            )
            .unwrap();
            let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes)
                .unwrap()
                .backing();
            let lane0 = arena
                .lane_state
                .lane_span(arena.state_arena.bind(backing).unwrap(), 0)
                .unwrap();
            let bound = arena.lane_state.bind_lane(lane0).unwrap();
            let all = [backing, words, n2_code, n3_code];
            let launcher = HostPinnedLauncher {
                n2: HostLauncher { buffers: &all, code_base: n2_code, auth: &n2_auth },
                bufs: &all,
                n3_code,
            };
            let StageMaps { dense_cfgs, moe_cfgs, gdp_map, sp_map } = StageMaps::of(&spec, &arena);
            for &rows in &[1u32, 4] {
                let key = DecodeProgramKey {
                    lane: 0,
                    sub_rows: rows,
                    border_row_offset: 0,
                    ctx_bucket: 8_192,
                    want_all_logits: stage.rank + 1 == n_cards,
                    expert_class: ExpertClass::Writing,
                };
                let empty_v2 = BTreeMap::new();
                let planned = super::plan_unified_stage_writing(
                    &launcher,
                    &spec,
                    &arena,
                    backing,
                    None,
                    &bound,
                    gdp_geom,
                    dsa_geom,
                    &dense_cfgs,
                    &moe_cfgs,
                    &empty_v2,
                    &gdp_map,
                    &sp_map,
                    key,
                    true,
                    None,
                    |_| Ok(()),
                )
                .unwrap_or_else(|e| panic!("{label} s{} T={rows}: {e}", stage.rank));
                let mut checked_wide_blk = false;
                for unit in &planned.units {
                    match unit {
                        StageDecodeUnit::Plain(g) => {
                            let wired = Dag::with_tiled_reuse(g.nodes.clone(), &[backing], &g.reuse)
                                .unwrap_or_else(|e| {
                                    panic!("{label} s{} T={rows} plain: {e:?}", stage.rank)
                                });
                            let pages = Dag::tiled_window_pages(
                                &wired,
                                &g.reuse,
                                STOCK_COMPLETION_DEPTH,
                            )
                            .unwrap();
                            assert!(pages < STOCK_SHARED_PAGES);
                        }
                        StageDecodeUnit::WideMoe {
                            stage_block_idx,
                            block_idx,
                            r_block_in,
                            r_post_mixer,
                            r_out,
                            scratch,
                        } if !checked_wide_blk => {
                            checked_wide_blk = true;
                            let bp = &arena.blocks[*stage_block_idx];
                            let FfnWeightsPlan::ShortcutMoe(mp) = &bp.ffn else {
                                unreachable!()
                            };
                            let mw = mp.bind(bp.ffn_slice.unwrap().bind(backing).unwrap()).unwrap();
                            let cfg = &moe_cfgs[block_idx];
                            let mut routes = Routes::new(words);
                            routes.hand_to(RouteUser::Between);
                            let opts = WideMoeOptions {
                                storage: BankStorage::HbmDoubleBuffer,
                                scales_normal: [true; 2],
                            };
                            let sched = WideMoeSchedule::for_writing(
                                cfg,
                                *scratch,
                                Some(&mut routes),
                                rows,
                                opts,
                                WideMoeBackend::Bf16Fallback(None),
                            )
                            .unwrap();
                            let data = [backing, words];
                            let owner = CompactOwner {
                                table,
                                depth: STOCK_COMPLETION_DEPTH,
                                caps: CAP_ALL,
                            };
                            for pi in 0..sched.program_count() {
                                let nodes = sched
                                    .emit_program(
                                        pi, &launcher.n2, cfg, &mw, *r_block_in, *r_post_mixer,
                                        *r_out,
                                    )
                                    .unwrap();
                                Dag::new_tiled_mixed_routed(
                                    &nodes, &data, commands, &staged, &pool, owner,
                                )
                                .unwrap_or_else(|e| {
                                    panic!(
                                        "{label} s{} T={rows} wide-fallback p{pi}: {e:?}",
                                        stage.rank
                                    )
                                });
                            }
                        }
                        StageDecodeUnit::WideMoe { .. } => {}
                    }
                }
            }
        }
    }
}

#[test]
fn exact_bf16_batches_bind_all_four_flash_stages() {
    check_flash_steps(16, FlashCheck::Batches, &StageFormats::BF16);
}

/// What the plan of a stage looks up by block.
pub(super) struct StageMaps {
    pub(super) dense_cfgs: BTreeMap<usize, DenseFfnConfig>,
    pub(super) moe_cfgs: BTreeMap<usize, MoeBlockConfig>,
    pub(super) gdp_map: BTreeMap<usize, usize>,
    pub(super) sp_map: BTreeMap<usize, usize>,
}

impl StageMaps {
    pub(super) fn of(spec: &NemoChonkSpec, arena: &StageArenaPlan) -> Self {
        // (the formats the arena was planned in)
        let (dense, latent) = (arena.formats.dense, arena.formats.moe_latent);
        let (mut dense_cfgs, mut moe_cfgs) = (BTreeMap::new(), BTreeMap::new());
        let (mut gdp_map, mut sp_map) = (BTreeMap::new(), BTreeMap::new());
        for bp in &arena.blocks {
            let map = match &bp.mixer {
                MixerWeightsPlan::Gdp(_) => &mut gdp_map,
                MixerWeightsPlan::SparseMqa(_) => &mut sp_map,
            };
            let at = map.len();
            map.insert(bp.block_idx, at);
            let block = &spec.blocks[bp.block_idx];
            match &block.ffn {
                Some(FfnSpec::Dense(_)) => {
                    dense_cfgs.insert(bp.block_idx, DenseFfnConfig::from_block_with_precision(spec, block, dense).unwrap());
                }
                Some(FfnSpec::ShortcutMoe(_)) => {
                    moe_cfgs.insert(bp.block_idx, MoeBlockConfig::from_block_with_precisions(spec, block, dense, latent).unwrap());
                }
                None => {}
            }
        }
        Self { dense_cfgs, moe_cfgs, gdp_map, sp_map }
    }
}

/// The even batches and the midpoint buckets of a decode step stay inside the memory of steps,
/// whose size was planned without them.
#[test]
fn long_scans_in_even_batches_fit_the_memory_of_steps() {
    check_flash_steps(8, FlashCheck::LongScans, &StageFormats::BF16);
}

/// `GAUDIUM_NEMO_BF16_JOIN=1` beside the settings of a load's formats: each of the four stages runs
/// a step of one row and one of four rows as one program. This tests graph construction only.
#[test]
fn joined_experts_make_a_flash_step_four_programs_in_every_format_of_a_load() {
    let spec = flash_spec_for_tests();
    let resolve = |vars| StageFormats::resolve(&spec, vars).unwrap();
    let dense = Some("fp8");
    let all_fp8 = FormatVars { fp8: Some("1"), draft_head: Some("full-fp8"), dense, ..FormatVars::default() };
    assert!(resolve(all_fp8).bf16_join(Some("1"), false, None).is_err());
    for (vars, fp8_caches) in [
        (FormatVars::default(), false),
        (FormatVars { dense, ..FormatVars::default() }, true),
        (FormatVars { moe_v2: Some("0"), ..all_fp8 }, true),
    ] {
        let formats = resolve(vars);
        assert_eq!(formats.bf16_join(Some("1"), false, None), Ok(true), "{vars:?}");
        check_flash_steps(8, FlashCheck::Joined { fp8_caches }, &formats);
    }
}

/// The settings of the BF16 experts beside every other one a step may have: FP8 dense blocks,
/// mixers and caches, the index fast path, the time order and either cut into stages.
#[test]
fn joined_experts_meet_every_other_setting_of_a_flash_step() {
    let spec = flash_spec_for_tests();
    let vars = FormatVars { fp8: Some("1"), draft_head: Some("full-fp8"), moe_v2: Some("0"), dense: Some("fp8"), mixers: Some("fp8"), ..FormatVars::default() };
    for stage_balance in [None, Some("decode")] {
        let formats = StageFormats::resolve(&spec, FormatVars { stage_balance, ..vars }).unwrap();
        check_flash_steps(8, FlashCheck::Together, &formats);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum FlashCheck {
    Memory,
    /// [`Self::Memory`] with the K/V and indexer caches in FP8.
    Fp8Caches,
    Batches,
    LongScans,
    /// Exact experts inside the stage's program, with BF16 or FP8 caches.
    Joined { fp8_caches: bool },
    /// [`Self::Joined`] with FP8 caches, the index fast path and the time order.
    Together,
}

/// The writing steps and the drafts of Flash on four cards, planned in `formats` and held to the
/// memory a step may reach. (Without V2 rows: those need a checkpoint's scan.)
fn check_flash_steps(max_step_rows: u32, check: FlashCheck, formats: &StageFormats) {
    use crate::engine::direct_abi::TableTexts;
    use crate::engine::nemochonk::cards::decode_cache::{
        plan_cached_mtp_program, MtpDecodeUnit, MtpDraftHeadMode, MtpProgramKey, MtpProgramKind,
    };
    use crate::engine::nemochonk::experts::moe::MtpMoeConfig;
    use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};
    let (ctx, lanes_held) = if check == FlashCheck::LongScans { (1_048_576, 2) } else { (131_072, 4) };
    let dir = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from);
    let texts = dir.as_ref().map(|dir| TableTexts::load(&DEFS, dir).unwrap());
    let n2_auth = host_table(&DEFS, texts.as_ref()).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES).unwrap().backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES).unwrap().backing();
    let spec = flash_spec_for_tests();
    let budgets: Vec<CardBudget> = (0..4)
        .map(|r| CardBudget::from_dram_bytes(PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap(), 96 << 30, false))
        .collect();
    let mut state_opts = spec.default_state_opts(ctx, lanes_held);
    if matches!(check, FlashCheck::Fp8Caches | FlashCheck::Joined { fp8_caches: true } | FlashCheck::Together) {
        state_opts = state_opts
            .with_cache_formats(Some(KvCacheFormat::Fp8Group128F32Scale), Some(IndexerCacheFormat::Fp8Group128));
    }
    let opts = SpecPlacementOpts {
        state: state_opts,
        max_step_rows,
        tile_rows: 1024,
        prefix_slots: 0,
        include_vision: false,
        include_mtp: true,
        kernel_code_bytes_per_card: 16 << 20,
        border_buffers: 2,
    };
    let req = PlacementRequest::from_spec_with_formats(&spec, opts, budgets, formats).unwrap();
    let placement = plan_placement(&req).unwrap();
    let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
    let geom = |dsa| DsaGeometry::from_spec(&spec, dsa, state_opts.kv_format, state_opts.indexer_format).unwrap();
    let mut dsa_geom = geom(&spec.dsa);
    dsa_geom.even_batches = check == FlashCheck::LongScans;
    dsa_geom.decode_idx_fastpath = check == FlashCheck::Together;

    let mut programs = [0; 2];
    for stage in &placement.stages {
        let mut tiles = StageArenaPlan::plan_with_formats(&spec, &placement, stage, state_opts, 1024, 2, max_step_rows, formats).unwrap();
        // (a load with a head of its own drafts with that one, at the place its plan gave it)
        let own_head = formats.draft_head != StageFormats::BF16.draft_head;
        if let Some((_, mtp)) = tiles.mtp.as_mut().filter(|_| !own_head) {
            mtp.add_every_draft_head(&spec);
        }
        let own = tiles.step_mem.expect("steps have memory of their own with several lanes");
        let mut steps = tiles.clone();
        (steps.border_rows, steps.border_rx, steps.border_tx, steps.scratch) =
            (own.border_rows, own.border_rx, own.border_tx, own.scratch);
        let backing = Arena::hbm(0x1001_6080_0000_0000, tiles.total_hbm_bytes).unwrap().backing();
        let state = tiles.state_arena.bind(backing).unwrap();
        let weights = backing.subspan(0, tiles.state_arena.offset).unwrap();
        let last = stage.rank + 1 == placement.stages.len();

        let StageMaps { dense_cfgs, moe_cfgs, gdp_map, sp_map } = StageMaps::of(&spec, &tiles);

        let lanes: &[usize] = match check {
            FlashCheck::Memory | FlashCheck::Fp8Caches => &[0, 2],
            FlashCheck::Batches | FlashCheck::Joined { .. } | FlashCheck::Together => &[0],
            FlashCheck::LongScans => &[1],
        };
        for &lane in lanes {
            let lane_span = tiles.lane_state.lane_span(state, lane as u32).unwrap();
            let bound = tiles.lane_state.bind_lane(lane_span).unwrap();
            let mut allowed = vec![weights, lane_span];
            allowed.extend([own.border_rx, own.border_tx, own.scratch].map(|m| m.bind(backing).unwrap()));
            if let Some(kept) = kept_scores(&tiles, backing, lane, spec.vocab_size as u32, 0, KEPT_SCORE_ROWS).unwrap() {
                allowed.push(kept);
            }
            assert_eq!(allowed.len() == 6, last, "only the last card keeps scores");
            let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().backing();
            let all = [backing, n2_code, n3_code, sram];
            let launcher = HostPinnedLauncher {
                n2: HostLauncher { buffers: &all, code_base: n2_code, auth: &n2_auth },
                bufs: &all,
                n3_code,
            };
            let held = |nodes: &[Node], reuse: &[Span]| Dag::with_tiled_reuse(nodes.to_vec(), &allowed, reuse).map(|_| ());

            let scales: BTreeMap<_, _> = moe_cfgs.keys().map(|&b| (b, [true; 2])).collect();
            let plan_with = |launcher: &dyn PinnedLauncher, arena: &StageArenaPlan, rows, ctx_bucket, joined: bool, expert_class| {
                let key = DecodeProgramKey {
                    lane,
                    sub_rows: rows,
                    border_row_offset: 0,
                    ctx_bucket,
                    want_all_logits: last,
                    expert_class,
                };
                super::super::lossless::programs::plan_unified_stage_writing(
                    launcher, &spec, arena, backing, joined.then_some(sram), &bound, gdp_geom, dsa_geom, &dense_cfgs,
                    &moe_cfgs, &BTreeMap::new(), &gdp_map, &sp_map, key, true, joined.then_some(&scales), |_| Ok(()),
                )
                .unwrap_or_else(|e| panic!("card {} lane {lane} T={rows}: {e}", stage.rank))
            };
            let plan_step = |arena: &StageArenaPlan, rows, ctx_bucket| {
                plan_with(&launcher, arena, rows, ctx_bucket, false, ExpertClass::Writing)
            };
            if check == FlashCheck::LongScans {
                for rows in [1u32, 2, 3, 4, 5, 8] {
                    for keys in [32_768, 65_536, 131_072, 196_608, 262_144, 393_216, 786_432, 1_048_576] {
                        let plan = plan_step(&steps, rows, keys);
                        for unit in &plan.units {
                            let StageDecodeUnit::Plain(g) = unit else { continue };
                            held(&g.nodes, &g.reuse).unwrap_or_else(|e| {
                                panic!("card {} T={rows} keys={keys}: {e:?}", stage.rank)
                            });
                        }
                    }
                }
                continue;
            }
            if let FlashCheck::Joined { .. } | FlashCheck::Together = check {
                require_bf16_join(stage.rank, moe_cfgs.values()).unwrap();
                let mut data = allowed.clone();
                data.push(sram);
                for (at, rows) in [1u32, 4].into_iter().enumerate() {
                    for ctx_bucket in [8192, 131_072] {
                        let [split, joined] = [false, true].map(|joined| {
                            let noting = Noting::new(&launcher, own.scratch.bind(backing).unwrap());
                            let plan = plan_with(&noting, &steps, rows, ctx_bucket, joined, ExpertClass::Writing);
                            (plan, noting.taken())
                        });
                        let what = format!("card {} T={rows} ctx={ctx_bucket}", stage.rank);
                        check_joined_stage(&what, [(&split.0, split.1), (&joined.0, joined.1)], &moe_cfgs, &data, rows);
                        for unit in joined.0.units.iter().filter(|_| check == FlashCheck::Together) {
                            let StageDecodeUnit::Plain(g) = unit else { panic!("{what}: routed experts") };
                            let wired = Dag::with_tiled_reuse(g.nodes.clone(), &data, &g.reuse).unwrap();
                            assert!(check_issue_order(&wired, &data, &g.reuse).1 > 0, "{what}: nothing moved");
                        }
                        if ctx_bucket == 8192 {
                            programs[at] += joined.0.units.len() + joined.0.head_chunks.len();
                        }
                    }
                }
                continue;
            }
            if check == FlashCheck::Batches {
                for rows in 1..=4 {
                    let plan = plan_step(&steps, rows, 8192);
                    let counts = check_bf16_batches(&launcher.n2, &steps, &plan, &moe_cfgs, &allowed, backing, rows);
                    // From the four sequential stages at 8K, four lanes and one active user.
                    let one = [18, 19, 21, 17];
                    let two = [27, 28, 31, 25];
                    let baseline = [one, [54, 55, 61, 49], [54, 55, 61, 49], [72, 73, 81, 65]];
                    let expected = if rows == 1 { one } else { two };
                    let rank = stage.rank;
                    assert_eq!(counts, [baseline[rows as usize - 1][rank], expected[rank]]);

                    let mut data = allowed.clone();
                    data.push(sram);
                    for ctx_bucket in [8192, 131_072] {
                        let [split, joined] = [false, true].map(|joined| {
                            let noting = Noting::new(&launcher, own.scratch.bind(backing).unwrap());
                            let plan = plan_with(&noting, &steps, rows, ctx_bucket, joined, ExpertClass::Writing);
                            (plan, noting.taken())
                        });
                        let what = format!("card {rank} T={rows} ctx={ctx_bucket}");
                        let [nodes, pages] =
                            check_joined_stage(&what, [(&split.0, split.1), (&joined.0, joined.1)], &moe_cfgs, &data, rows);
                        eprintln!("BF16 joined {what}: {} -> 1 programs, {nodes} nodes, {pages} pages", counts[1]);
                    }
                }
                // Longer steps and prompt pieces keep their routed programs.
                for (rows, class) in [(5, ExpertClass::Writing), (4, ExpertClass::Reading)] {
                    let [off, on] = [false, true].map(|joined| plan_with(&launcher, &steps, rows, 8192, joined, class));
                    assert!(on.expert_words.is_none() && on.units.len() > 1 && on.units.len() == off.units.len());
                }
                continue;
            }

            // The same step planned in the memory of tiles is refused: the check sees them.
            for (arena, is_held) in [(&steps, true), (&tiles, false)] {
                for rows in [1u32, 2, 4, 5, 6, 8] {
                    let what = format!("card {} lane {lane} T={rows}", stage.rank);
                    let plan = plan_step(arena, rows, 512);
                    let mut ok = true;
                    for unit in &plan.units {
                        ok &= match unit {
                            StageDecodeUnit::Plain(g) => held(&g.nodes, &g.reuse).is_ok(),
                            StageDecodeUnit::WideMoe { r_block_in, r_post_mixer, r_out, scratch, .. } => {
                                [r_block_in, r_post_mixer, r_out, scratch]
                                    .iter()
                                    .all(|&&x| allowed.iter().any(|a| a.contains(x)))
                            }
                        };
                    }
                    ok &= plan.head_chunks.iter().all(|c| held(c, &[]).is_ok());
                    assert_eq!(ok, is_held, "{what}");
                }
            }

            let (Some(mtp), Some((_, weights))) = (spec.mtp.as_ref().filter(|_| last), &tiles.mtp) else { continue };
            let moe: Vec<_> = weights
                .layers
                .iter()
                .map(|(_, l)| {
                    MtpMoeConfig::from_spec_with_precision(&spec, l.layer_idx, formats.drafter_layers)
                        .unwrap()
                })
                .collect();
            let kinds = (1..=3)
                .map(|rows| (0, MtpProgramKind::Prime { rows }))
                .chain(if own_head { [MtpDraftHeadMode::of(weights, spec.vocab_size), MtpDraftHeadMode::FullBf16] } else { [MtpDraftHeadMode::ShortlistFp8, MtpDraftHeadMode::FullBf16] }.into_iter().flat_map(|head_mode| {
                    (1..=3).flat_map(move |depth| [false, true].map(|searched| (512, MtpProgramKind::DraftChain { depth, head_mode, searched })))
                }));
            for (ctx_bucket, kind) in kinds {
                let key = MtpProgramKey { lane, ctx_bucket, kind };
                let plan = plan_cached_mtp_program(
                    &launcher, &spec, &steps, backing, None, &[], &bound, geom(&mtp.dsa), &moe, key, false, true, |_| Ok(()),
                )
                .unwrap_or_else(|e| panic!("lane {lane} {kind:?}: {e}"));
                for unit in &plan.units {
                    let MtpDecodeUnit::Plain(g) = unit else { panic!("{kind:?}: plain programs only") };
                    held(&g.nodes, &g.reuse).unwrap_or_else(|e| panic!("lane {lane} {kind:?}: {e:?}"));
                }
            }
        }
    }
    if let FlashCheck::Joined { .. } | FlashCheck::Together = check {
        assert_eq!(programs, [4, 4], "one program per stage");
    }
}

pub(super) fn check_bf16_batches(
    host: &HostLauncher<'_>,
    arena: &StageArenaPlan,
    plan: &PlannedUnifiedWriting,
    configs: &BTreeMap<usize, MoeBlockConfig>,
    allowed: &[Span],
    backing: Span,
    rows: u32,
) -> [usize; 2] {
    use crate::engine::direct_experts::routes::{RouteUser, ROUTE_ARENA};
    use g2cf_exec::packets::{dag::CompactOwner, PacketError, SyncPool};
    use g2cf_proto::mme_indirect::CAP_ALL;

    let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20).unwrap().backing();
    let mut control = Arena::hbm(0x1001_60f0_0000_0000, 64 << 20).unwrap();
    let words = control.persistent(ROUTE_ARENA, 4096).unwrap();
    let table = control.persistent(512 << 10, 4096).unwrap();
    let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();
    let staged: Vec<_> = host.auth.iter().enumerate().map(|(i, k)| {
        (host.code_base.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).unwrap(), k)
    }).collect();
    let mut data = allowed.to_vec();
    data.push(words);
    let mut buffers = data.clone();
    buffers.push(host.code_base);
    let launcher = HostLauncher { buffers: &buffers, code_base: host.code_base, auth: host.auth };
    let rank = arena.rank;
    let mut dags = [0usize; 2];
    let mut pages = [0usize; 2];
    let mut windows = [0usize; 2];
    let mut banks = [0u32; 2];
    let mut room = 0;
    assert!(plan.head_chunks.is_empty());
    let mut routes = [Routes::new(words), Routes::new(words)];
    for unit in &plan.units {
        let StageDecodeUnit::WideMoe {
            stage_block_idx, block_idx, r_block_in, r_post_mixer, r_out, scratch,
        } = *unit else {
            let StageDecodeUnit::Plain(g) = unit else { unreachable!() };
            let wired = Dag::with_tiled_reuse(g.nodes.clone(), allowed, &g.reuse).unwrap();
            let n = Dag::tiled_window_pages(&wired, &g.reuse, STOCK_COMPLETION_DEPTH).unwrap();
            for i in 0..2 {
                dags[i] += 1;
                pages[i] += n;
            }
            continue;
        };
        room = scratch.bytes();
        let cfg = &configs[&block_idx];
        let block = &arena.blocks[stage_block_idx];
        let FfnWeightsPlan::ShortcutMoe(mp) = &block.ffn else { unreachable!() };
        let weights = mp.bind(block.ffn_slice.unwrap().bind(backing).unwrap()).unwrap();
        let opts = WideMoeOptions { storage: BankStorage::HbmDoubleBuffer, scales_normal: [true; 2] };
        let mut trains = [Vec::new(), Vec::new()];
        let bf16 = WideMoeBackend::Bf16Fallback(None);
        for i in 0..2 {
            routes[i].hand_to(RouteUser::Between);
            let sched = if i == 0 {
                let original = WideMoeSchedule::for_writing(
                    cfg, scratch, Some(&mut routes[i]), rows, opts, bf16,
                ).unwrap();
                let reading = cached_moe_schedule(
                    ExpertClass::Reading, cfg, scratch, Some(&mut Routes::new(words)), rows, opts, bf16,
                ).unwrap();
                assert_eq!(original.plan, reading.plan);
                assert_eq!(original.program_count(), reading.program_count());
                original
            } else {
                cached_moe_schedule(
                    ExpertClass::Writing, cfg, scratch, Some(&mut routes[i]), rows, opts, bf16,
                ).unwrap()
            };
            banks[i] = sched.plan.bank_count;
            dags[i] += sched.program_count();
            for pi in 0..sched.program_count() {
                let nodes = sched.emit_program(pi, &launcher, cfg, &weights, r_block_in, r_post_mixer, r_out).unwrap();
                let owner = CompactOwner { table, depth: STOCK_COMPLETION_DEPTH, caps: CAP_ALL };
                let dag = Dag::new_tiled_mixed_routed(&nodes, &data, commands, &staged, &pool, owner)
                    .unwrap_or_else(|e| panic!("s{rank} T={rows} block {block_idx} banks {banks:?} part {pi}: {e:?}"));
                if i == 0 && rows == 4 && pi == 0 {
                    // A dependency on the preceding train alone cannot authorize a second
                    // write into its bank. Reproduce the failure of a simple concatenation.
                    let mut joined = nodes.clone();
                    let base = joined.len();
                    let next = sched.emit_program(1, &launcher, cfg, &weights, r_block_in, r_post_mixer, r_out).unwrap();
                    for mut node in next {
                        for dep in &mut node.after { *dep += base; }
                        if node.after.is_empty() { node.after.push(base - 1); }
                        joined.push(node);
                    }
                    assert_eq!(
                        Dag::new_tiled_mixed_routed(&joined, &data, commands, &staged, &pool, owner).err(),
                        Some(PacketError::Address)
                    );
                }
                let credits = dag.window_increments();
                assert!(credits.iter().all(|&inc| (1..STOCK_COMPLETION_DEPTH).contains(&inc)));
                windows[i] += credits.len();
                pages[i] += dag.command_pages();
                for node in &nodes {
                    if let Operation::CompactMme(t) = &node.op {
                        assert!(scratch.contains(t.b()));
                        trains[i].push((t.k(), t.n(), t.rows(), t.slots(), t.count(), t.stride_bytes(),
                            t.row_strides(), t.b_layout(), t.a(), t.b().bytes(), t.c(), t.routes()));
                    }
                }
            }
            assert_eq!(trains[i].len(), sched.plan.total_trains() as usize);
        }
        assert_eq!(trains[0], trains[1]);
    }
    eprintln!("BF16 s{rank} T={rows} scratch={room} banks={banks:?} dags={dags:?} expert_windows={windows:?} pages={pages:?}");
    assert!(pages[1] <= pages[0] && pages[1] <= STOCK_SHARED_PAGES);
    dags
}

#[test]
fn the_stage_order_setting_is_off_by_default_and_refuses_what_it_does_not_know() {
    for inside in [false, true] {
        assert_eq!(StageOrder::parse(None, inside), Ok(StageOrder::Listed));
        assert_eq!(StageOrder::parse(Some("listed"), inside), Ok(StageOrder::Listed));
        for bad in ["", "1", "Time", "time ", "order"] {
            assert!(StageOrder::parse(Some(bad), inside).is_err(), "{bad:?}");
        }
    }
    let pipe = StageOrder::parse(Some("lbf16-pipe"), true).unwrap();
    assert_eq!(pipe.require_packed(true), Ok(StageOrder::Lbf16Pipe));
    assert!(pipe.require_packed(false).is_err());
    assert!(StageOrder::parse(Some("lbf16-pipe"), false).is_err());
    assert_eq!(pipe.of_program(ExpertClass::Reading, true), StageOrder::Listed);
    assert_eq!(pipe.of_program(ExpertClass::Writing, false), StageOrder::Listed);
    assert_eq!(pipe.of_program(ExpertClass::Writing, true), pipe);
    assert_eq!(StageOrder::parse(Some("large-gemm-first"), true), Ok(StageOrder::Large));
    assert!(StageOrder::parse(Some("large-gemm-first"), false).is_err());
    assert_eq!(StageOrder::parse(Some("time"), true), Ok(StageOrder::Time));
    // Routed exact experts, neither V2 nor joined.
    let refused = StageOrder::parse(Some("time"), false).unwrap_err();
    assert!(["MOE_V2=1", "BF16_JOIN=1"].iter().all(|way| refused.contains(way)), "{refused}");
    for (inside, experts, fits) in [(12, 12, true), (0, 12, false), (11, 12, false), (0, 0, false)] {
        assert_eq!(StageOrder::Time.require_inside(1, inside, experts).is_ok(), fits, "{inside} of {experts}");
        assert!(StageOrder::Listed.require_inside(1, inside, experts).is_ok());
    }
}

/// What each node does and what it waits for, by content instead of by place in the list.
pub(super) fn steps_and_edges(nodes: &[Node]) -> Vec<(u64, Vec<u64>)> {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let names: Vec<u64> = nodes
        .iter()
        .map(|n| {
            let mut h = DefaultHasher::new();
            match &n.op {
                Operation::Gemm(g) => format!("{g:?}").hash(&mut h),
                Operation::Fp32(g) => format!("{g:?}").hash(&mut h),
                Operation::DenseF32(g) => format!("{g:?}").hash(&mut h),
                Operation::Tpc(l) => (l.program(), l.context()).hash(&mut h),
                _ => panic!("a stage with its experts inside holds products and kernels only"),
            }
            h.finish()
        })
        .collect();
    nodes
        .iter()
        .zip(&names)
        .map(|(n, &name)| {
            let mut after: Vec<u64> = n.after.iter().map(|&p| names[p]).collect();
            after.sort_unstable();
            (name, after)
        })
        .collect()
}

// Check the polished graph at all tested context buckets, including cache reuse
// across long scans. Rebinding must find no missing reader or writer edges.
fn check_burst(wired: &[Node], buffers: &[Span], reuse: &[Span], order: StageOrder) -> usize {
    let issued = order.issue(wired.to_vec()).unwrap();
    let [mut before, mut after] = [wired, issued.as_slice()].map(steps_and_edges);
    before.sort_unstable();
    after.sort_unstable();
    assert!(before == after, "burst changed a step or edge");
    let again = Dag::with_tiled_reuse(issued.clone(), buffers, reuse).unwrap();
    assert!(again.iter().zip(&issued).all(|(a, b)| a.after == b.after));
    Dag::tiled_window_pages(&issued, reuse, STOCK_COMPLETION_DEPTH).unwrap()
}

/// `wired` as a writing step issues it: other places, the same steps, edges and bytes read. Prompt
/// pieces and steps with routed exact experts must get it back as it was. Also how many nodes moved.
pub(super) fn check_issue_order(wired: &[Node], buffers: &[Span], reuse: &[Span]) -> (Vec<Node>, usize) {
    let was = steps_and_edges(wired);
    for (set, class, inside) in [
        (StageOrder::Listed, ExpertClass::Writing, true),
        (StageOrder::Time, ExpertClass::Reading, true),
        (StageOrder::Time, ExpertClass::Reading, false),
        (StageOrder::Time, ExpertClass::Writing, false),
        (StageOrder::Large, ExpertClass::Reading, true),
        (StageOrder::Large, ExpertClass::Writing, false),
    ] {
        let kept = set.of_program(class, inside).issue(wired.to_vec()).unwrap();
        assert!(steps_and_edges(&kept) == was, "{set:?} {class:?} inside {inside} moved");
    }
    let burst = StageOrder::PolishBurst.of_program(ExpertClass::Writing, true);
    let burst_pages = check_burst(wired, buffers, reuse, burst);
    assert!((1..STOCK_SHARED_PAGES / 2).contains(&burst_pages));
    let timed = StageOrder::Time.of_program(ExpertClass::Writing, true).issue(wired.to_vec()).unwrap();
    let mut new = steps_and_edges(&timed);
    let moved = new.iter().zip(&was).filter(|(a, b)| a != b).count();
    let large = StageOrder::Large.issue(wired.to_vec()).unwrap();
    let mut other = steps_and_edges(&large);
    other.sort_unstable();
    let again = Dag::with_tiled_reuse(large.clone(), buffers, reuse).unwrap();
    assert!(again.iter().zip(&large).all(|(a, b)| a.after == b.after));
    let mut old = was;
    new.sort_unstable();
    old.sort_unstable();
    assert!(new == old && other == old, "a step or an edge changed");
    // Wired again in the new order, no read finds a writer it does not already wait for.
    let again = Dag::with_tiled_reuse(timed.clone(), buffers, reuse).unwrap();
    assert!(again.iter().zip(&timed).all(|(a, t)| a.after == t.after), "the new order needs another edge");
    let [a, b] = [wired, &timed].map(|n| shape_digest(&order_shape(n)));
    assert_eq!(moved > 0, a != b, "the digest in the log misses the move");
    (timed, moved)
}

#[test]
fn flash_4hpu_decode_and_mtp_bind_fp8_kv_and_fp8_indexer_across_8k_128k_1m() {
    use crate::engine::nemochonk::cards::decode_cache::{
        plan_cached_mtp_program, MtpDecodeUnit, MtpDraftHeadMode, MtpProgramKey, MtpProgramKind,
    };
    use crate::engine::nemochonk::experts::moe::MtpMoeConfig;
    use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};
    use std::collections::BTreeSet;

    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_backing = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().backing();
    let spec = flash_spec_for_tests();
    let budgets: Vec<CardBudget> = (0..4)
        .map(|r| {
            CardBudget::from_dram_bytes(
                PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap(),
                96 << 30,
                false,
            )
        })
        .collect();
    let state_opts = spec.default_state_opts(1_048_576, 4).with_cache_formats(
        Some(KvCacheFormat::Fp8Group128F32Scale),
        Some(IndexerCacheFormat::Fp8Group128),
    );
    let req = PlacementRequest::from_spec(
        &spec,
        SpecPlacementOpts {
            state: state_opts,
            max_step_rows: 8,
            tile_rows: 1024,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: true,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
        },
        budgets,
    )
    .unwrap();
    let placement = plan_placement(&req).unwrap();
    let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
    let dsa_geom = DsaGeometry::from_spec(
        &spec,
        &spec.dsa,
        state_opts.kv_format,
        state_opts.indexer_format,
    )
    .unwrap();
    let mtp_spec = spec.mtp.as_ref().expect("Flash MTP");
    let mtp_geom = DsaGeometry::from_spec(
        &spec,
        &mtp_spec.dsa,
        state_opts.mtp_kv_format,
        state_opts.mtp_indexer_format,
    )
    .unwrap();
    assert!(dsa_geom.is_fp8_kv() && dsa_geom.is_fp8_indexer());
    assert!(mtp_geom.is_fp8_kv() && mtp_geom.is_fp8_indexer());

    for stage in &placement.stages {
        let mut tiles = StageArenaPlan::plan(&spec, &placement, stage, state_opts, 1024, 2, 8).unwrap();
        if let Some((_, mtp)) = tiles.mtp.as_mut() {
            mtp.add_every_draft_head(&spec);
        }
        let own = tiles.step_mem.expect("4-lane step_mem");
        let mut steps = tiles.clone();
        (steps.border_rows, steps.border_rx, steps.border_tx, steps.scratch) =
            (own.border_rows, own.border_rx, own.border_tx, own.scratch);
        let backing = Arena::hbm(0x1001_6080_0000_0000, tiles.total_hbm_bytes).unwrap().backing();
        let state = tiles.state_arena.bind(backing).unwrap();
        let weights = backing.subspan(0, tiles.state_arena.offset).unwrap();
        let last = stage.rank + 1 == placement.stages.len();

        let (mut dense_cfgs, mut moe_cfgs) = (BTreeMap::new(), BTreeMap::new());
        let (mut gdp_map, mut sp_map) = (BTreeMap::new(), BTreeMap::new());
        for bp in &tiles.blocks {
            let map = match &bp.mixer {
                MixerWeightsPlan::Gdp(_) => &mut gdp_map,
                MixerWeightsPlan::SparseMqa(_) => &mut sp_map,
            };
            let at = map.len();
            map.insert(bp.block_idx, at);
            match &spec.blocks[bp.block_idx].ffn {
                Some(FfnSpec::Dense(_)) => {
                    dense_cfgs.insert(
                        bp.block_idx,
                        DenseFfnConfig::from_block(&spec, &spec.blocks[bp.block_idx]).unwrap(),
                    );
                }
                Some(FfnSpec::ShortcutMoe(_)) => {
                    moe_cfgs.insert(
                        bp.block_idx,
                        MoeBlockConfig::from_block(&spec, &spec.blocks[bp.block_idx]).unwrap(),
                    );
                }
                None => {}
            }
        }

        let lane_span = tiles.lane_state.lane_span(state, 0).unwrap();
        let bound = tiles.lane_state.bind_lane(lane_span).unwrap();
        assert!(bound.sparse.iter().all(|s| s.cache.kv_scale.is_some() && s.cache.idx_k_scale.is_some()));
        let mut allowed = vec![weights, lane_span];
        allowed.extend([own.border_rx, own.border_tx, own.scratch].map(|m| m.bind(backing).unwrap()));
        if let Some(kept) = kept_scores(&tiles, backing, 0, spec.vocab_size as u32, 0, KEPT_SCORE_ROWS).unwrap() {
            allowed.push(kept);
        }
        let all = [backing, n2_code, n3_code, sram_backing];
        let launcher = HostPinnedLauncher {
            n2: HostLauncher { buffers: &all, code_base: n2_code, auth: &n2_auth },
            bufs: &all,
            n3_code,
        };

        for &rows in &[1u32, 4] {
            for &ctx_bucket in &[8_192u32, 131_072, 1_048_576] {
                let key = DecodeProgramKey {
                    lane: 0,
                    sub_rows: rows,
                    border_row_offset: 0,
                    ctx_bucket,
                    want_all_logits: last,
                    expert_class: ExpertClass::Writing,
                };
                let mut pinned = BTreeSet::new();
                let plan = plan_unified_stage_writing(
                    &launcher, &spec, &steps, backing, None, &bound, gdp_geom, dsa_geom,
                    &dense_cfgs, &moe_cfgs, &BTreeMap::new(), &gdp_map, &sp_map, key, true, None,
                    |p| {
                        pinned.insert(p.file);
                        Ok(())
                    },
                )
                .unwrap_or_else(|e| panic!("FP8 trunk s{} T={rows} ctx={ctx_bucket}: {e}", stage.rank));
                assert!(pinned.contains("dsa_kv_write_fp8_gaudi2.o"));
                assert!(pinned.contains("dsa_gather_fp8_gaudi2.o"));
                assert!(pinned.contains("dsa_idx_prep_gaudi2.o"));
                assert!(!pinned.contains("dsa_kv_write_bf16_gaudi2.o"));
                assert!(!pinned.contains("dsa_gather_bf16_gaudi2.o"));
                for unit in &plan.units {
                    if let StageDecodeUnit::Plain(g) = unit {
                        let wired = Dag::with_tiled_reuse(g.nodes.clone(), &allowed, &g.reuse)
                            .unwrap_or_else(|e| panic!("FP8 trunk s{} T={rows} ctx={ctx_bucket}: {e:?}", stage.rank));
                        let pages = Dag::tiled_window_pages(&wired, &g.reuse, STOCK_COMPLETION_DEPTH).unwrap();
                        assert!(pages > 0 && pages < STOCK_SHARED_PAGES);
                    }
                }
            }
        }

        if last {
            assert_eq!(bound.mtp.len(), 1);
            assert!(bound.mtp[0].cache.kv_scale.is_some());
            assert!(bound.mtp[0].cache.idx_k_scale.is_some());
            let (_, mp) = tiles.mtp.as_ref().unwrap();
            let moe: Vec<_> = mp
                .layers
                .iter()
                .map(|(_, l)| MtpMoeConfig::from_spec(&spec, l.layer_idx).unwrap())
                .collect();
            let mut allowed_sram = allowed.clone();
            allowed_sram.push(sram_backing);

            // MTP Prime(1..=3) at ctx_bucket=0 (valid 0..1M) must emit FP8 KV write + FP8 idx prep.
            for rows in 1..=3 {
                let mut pinned = BTreeSet::new();
                let mplan = plan_cached_mtp_program(
                    &launcher, &spec, &steps, backing, None, &[[true, true]], &bound, mtp_geom,
                    &moe, MtpProgramKey { lane: 0, ctx_bucket: 0, kind: MtpProgramKind::Prime { rows } },
                    false, true, |p| { pinned.insert(p.file); Ok(()) },
                )
                .unwrap();
                assert!(pinned.contains("dsa_kv_write_fp8_gaudi2.o"));
                assert!(pinned.contains("dsa_idx_prep_gaudi2.o"));
                assert!(!pinned.contains("dsa_kv_write_bf16_gaudi2.o"));
                for u in &mplan.units {
                    let MtpDecodeUnit::Plain(g) = u else { panic!("Prime must be Plain") };
                    let wired = Dag::with_tiled_reuse(g.nodes.clone(), &allowed, &g.reuse).unwrap();
                    let pages = Dag::tiled_window_pages(&wired, &g.reuse, STOCK_COMPLETION_DEPTH).unwrap();
                    assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 4);
                }
            }

            // MTP DraftChain(3) at 8K, 128K, 1M (both SRAM-B single-DAG and HBM fallback) must emit FP8 KV + FP8 Indexer!
            for &ctx_bucket in &[8_192u32, 131_072, 1_048_576] {
                for (use_sram, head_mode) in [
                    (true, MtpDraftHeadMode::ShortlistFp8),
                    (false, MtpDraftHeadMode::FullBf16),
                ] {
                    let mut pinned = BTreeSet::new();
                    let key = MtpProgramKey {
                        lane: 0,
                        ctx_bucket,
                        kind: MtpProgramKind::DraftChain { depth: 3, head_mode, searched: false },
                    };
                    let mplan = plan_cached_mtp_program(
                        &launcher, &spec, &steps, backing,
                        use_sram.then_some(sram_backing),
                        &[[true, true]], &bound, mtp_geom, &moe, key, false, true,
                        |p| { pinned.insert(p.file); Ok(()) },
                    )
                    .unwrap_or_else(|e| panic!("FP8 MTP DraftChain(3) ctx={ctx_bucket} sram={use_sram}: {e}"));
                    assert!(pinned.contains("dsa_kv_write_fp8_gaudi2.o"));
                    assert!(pinned.contains("dsa_gather_fp8_gaudi2.o"));
                    assert!(pinned.contains("dsa_idx_prep_gaudi2.o"));
                    assert!(!pinned.contains("dsa_kv_write_bf16_gaudi2.o"));
                    assert!(!pinned.contains("dsa_gather_bf16_gaudi2.o"));
                    let bufs = if use_sram { &allowed_sram } else { &allowed };
                    for u in &mplan.units {
                        if let MtpDecodeUnit::Plain(g) = u {
                            let wired = Dag::with_tiled_reuse(g.nodes.clone(), bufs, &g.reuse).unwrap();
                            let pages = Dag::tiled_window_pages(&wired, &g.reuse, STOCK_COMPLETION_DEPTH).unwrap();
                            assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 2);
                            let burst = check_burst(&wired, bufs, &g.reuse, StageOrder::PolishBurst.for_mtp());
                            assert!((1..STOCK_SHARED_PAGES / 2).contains(&burst));
                            eprintln!("MTP-3 ctx={ctx_bucket} sram={use_sram} pages={pages} burst={burst}");
                        }
                    }
                }
            }
        }
    }
}

/// Verifies and quantifies the fused FP8/scaled wide-residual wiring (`nc_wres_wr_rn_fp8`,
/// `nc_wres_wr2_scaled_rn`, `nc_wres_wr2_scaled_rn2`) across 1-card Nano-95B and 4-card Flash-422B
/// under `GAUDIUM_NEMO_FULL_FP8=1` for:
/// - unified V2 decode (`plan_unified_stage_writing`, `T = 1, 4`, `ctx = 8,192`),
/// - cached prefill (`plan_cached_stage_prefill`, `T = 1,024`, both `use_wide_moe = true` and `false`),
/// - non-V2 wide-fallback stage writing (`plan_unified_stage_writing` without V2 weights, `T = 1`).
#[test]
fn fused_fp8_wres_wiring_eliminates_unfused_boundaries_on_nano_and_flash() {
    use crate::engine::direct_abi::Pinned;
    use crate::engine::nemochonk::cards::decode_cache::PinnedLauncher;
    use crate::engine::nemochonk::cards::prefill_cache::{
        plan_cached_stage_prefill, PrefillDagKind, PrefillOptions, PrefillProgramKey,
    };
    use crate::engine::nemochonk::experts::direct_kernels::{KernelLauncher, K};
    use crate::engine::nemochonk::experts::weights::{V2Fp8WeightSpans, V2Matrices};
    use crate::engine::nemochonk::spec::tests::nano_spec_for_tests;
    use g2cf_exec::{
        arena::CACHE_LINE,
        packets::dag::Operation,
        tpc::{IndexSpace, Launch, Tensor},
    };
    use std::cell::RefCell;

    struct CountingLauncher<'a> {
        inner: HostPinnedLauncher<'a>,
        k_counts: RefCell<BTreeMap<usize, usize>>,
    }
    impl KernelLauncher for CountingLauncher<'_> {
        fn launch(
            &self,
            k: K,
            views: &[(Span, &[u32])],
            scalars: &[u32],
            space: IndexSpace,
        ) -> Result<Launch, String> {
            *self.k_counts.borrow_mut().entry(k.idx()).or_insert(0) += 1;
            self.inner.launch(k, views, scalars, space)
        }
    }
    impl PinnedLauncher for CountingLauncher<'_> {
        fn launch_pinned(
            &self,
            pinned: &Pinned,
            tensors: &[Tensor],
            scalars: &[u32],
        ) -> Result<Launch, String> {
            self.inner.launch_pinned(pinned, tensors, scalars)
        }
    }
    impl CountingLauncher<'_> {
        fn reset(&self) {
            self.k_counts.borrow_mut().clear();
        }
        fn k_count(&self, k: K) -> usize {
            self.k_counts.borrow().get(&k.idx()).copied().unwrap_or(0)
        }
    }

    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES).unwrap().backing();
    let sram_arena = Arena::sram(48 << 20)
        .unwrap()
        .backing()
        .subspan(0, 46 << 20)
        .unwrap();

    let count_tpc = |nodes: &[g2cf_exec::packets::dag::Node]| -> usize {
        nodes
            .iter()
            .filter(|n| matches!(&n.op, Operation::Tpc(_)))
            .count()
    };

    for (label, spec, n_cards) in [
        ("Nano", nano_spec_for_tests(), 1usize),
        ("Flash", flash_spec_for_tests(), 4usize),
    ] {
        let formats = StageFormats::resolve(
            &spec,
            FormatVars { full_fp8: Some("1"), draft_head: Some("full-fp8"), ..FormatVars::default() },
        )
        .unwrap();
        let budgets: Vec<CardBudget> = (0..n_cards)
            .map(|r| {
                CardBudget::from_dram_bytes(
                    PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap(),
                    96 << 30,
                    false,
                )
            })
            .collect();
        let state_opts = spec.default_state_opts(32_768, 1);
        let req = PlacementRequest::from_spec_with_formats(
            &spec,
            SpecPlacementOpts {
                state: state_opts,
                max_step_rows: 4,
                tile_rows: 1024,
                prefix_slots: 0,
                include_vision: false,
                include_mtp: true,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: 2,
            },
            budgets,
            &formats,
        )
        .unwrap();
        let placement = plan_placement(&req).unwrap();
        let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
        let dsa_geom = DsaGeometry::from_spec(
            &spec,
            &spec.dsa,
            state_opts.kv_format,
            state_opts.indexer_format,
        )
        .unwrap();

        for stage in &placement.stages {
            let arena = StageArenaPlan::plan_with_formats(
                &spec, &placement, stage, state_opts, 1024, 2, 4, &formats,
            )
            .unwrap();
            let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes)
                .unwrap()
                .backing();
            let mut v2_arena =
                Arena::hbm(0x1001_6080_0000_0000 + (88 << 30), 24u64 << 30).unwrap();
            let lane0 = arena
                .lane_state
                .lane_span(arena.state_arena.bind(backing).unwrap(), 0)
                .unwrap();
            let bound = arena.lane_state.bind_lane(lane0).unwrap();
            let all = [backing, v2_arena.backing(), sram_arena, n2_code, n3_code];
            let launcher = CountingLauncher {
                inner: HostPinnedLauncher {
                    n2: HostLauncher { buffers: &all, code_base: n2_code, auth: &n2_auth },
                    bufs: &all,
                    n3_code,
                },
                k_counts: RefCell::new(BTreeMap::new()),
            };
            let (mut dense_cfgs, mut moe_cfgs, mut v2_weights) =
                (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
            let (mut gdp_map, mut sp_map) = (BTreeMap::new(), BTreeMap::new());
            let mut v2_by_live: BTreeMap<u32, V2Fp8WeightSpans> = BTreeMap::new();
            for bp in &arena.blocks {
                let map = match &bp.mixer {
                    MixerWeightsPlan::Gdp(_) => &mut gdp_map,
                    MixerWeightsPlan::SparseMqa(_) => &mut sp_map,
                };
                let at = map.len();
                map.insert(bp.block_idx, at);
                let block = &spec.blocks[bp.block_idx];
                match (&bp.ffn_slice, &bp.ffn, &block.ffn) {
                    (_, _, Some(FfnSpec::Dense(_))) => {
                        dense_cfgs.insert(
                            bp.block_idx,
                            DenseFfnConfig::from_block_with_precision(&spec, block, formats.dense)
                                .unwrap(),
                        );
                    }
                    (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp), Some(FfnSpec::ShortcutMoe(_))) => {
                        let cfg = MoeBlockConfig::from_block_with_precisions(
                            &spec,
                            block,
                            formats.dense,
                            formats.moe_latent,
                        )
                        .unwrap();
                        let mw = mp.bind(fsl.bind(backing).unwrap()).unwrap();
                        let d_exp_live = cfg.expert_hidden_dim;
                        let v2s = *v2_by_live.entry(d_exp_live).or_insert_with(|| {
                            let d_lat = u64::from(cfg.latent_dim);
                            let nt2 = d_lat / 256;
                            let nblk1 = d_lat / 32;
                            let nblk2 = u64::from(cfg.expert_hidden_dim) / 32;
                            let e = u64::from(cfg.num_experts);
                            let w1_tot = cfg.num_experts * (d_exp_live / 256);
                            let w1_lo = w1_tot / 2;
                            let w1_hi = w1_tot - w1_lo;
                            let w2_p_lo = (cfg.num_experts / 2) * (d_exp_live / 2);
                            let w2_p_hi = (cfg.num_experts - cfg.num_experts / 2) * (d_exp_live / 2);
                            let n_chunks =
                                1u64 << crate::engine::w4::v2_w2_chunks_shift(cfg.expert_hidden_dim);
                            let bm_dim0 = nblk2 / 4 + n_chunks;
                            V2Fp8WeightSpans {
                                d_exp_live,
                                w1_total_tiles: w1_tot,
                                w1_tiles_lo: w1_lo,
                                w1_tiles_hi: w1_hi,
                                w2_pairs_lo: w2_p_lo,
                                w2_pairs_hi: w2_p_hi,
                                w2_ovf_entries: 1,
                                has_ovf: false,
                                matrices: V2Matrices::Packed {
                                    w1_codes_lo: v2_arena
                                        .persistent(256 * (d_lat / 2) * u64::from(w1_lo), CACHE_LINE)
                                        .unwrap(),
                                    w1_codes_hi: v2_arena
                                        .persistent(256 * (d_lat / 2) * u64::from(w1_hi), CACHE_LINE)
                                        .unwrap(),
                                    w1_dshifts: v2_arena
                                        .persistent(256 * nblk1 * u64::from(w1_tot), CACHE_LINE)
                                        .unwrap(),
                                    w2_codes_lo: v2_arena
                                        .persistent(256 * u64::from(w2_p_lo) * nt2, CACHE_LINE)
                                        .unwrap(),
                                    w2_codes_hi: v2_arena
                                        .persistent(256 * u64::from(w2_p_hi) * nt2, CACHE_LINE)
                                        .unwrap(),
                                    w2_dshifts: v2_arena
                                        .persistent(256 * nblk2 * nt2 * e, CACHE_LINE)
                                        .unwrap(),
                                    w2_blk_meta: v2_arena
                                        .persistent(bm_dim0 * e * 4, CACHE_LINE)
                                        .unwrap(),
                                },
                                w1_r1_scale: v2_arena
                                    .persistent(256 * u64::from(w1_tot) * 2, CACHE_LINE)
                                    .unwrap(),
                                w2_r2_scale: v2_arena
                                    .persistent(d_lat * 2 * e, CACHE_LINE)
                                    .unwrap(),
                                w2_ovf_idx: v2_arena
                                    .persistent(2 * (d_lat / 128) * e * 4, CACHE_LINE)
                                    .unwrap(),
                                w2_ovf_meta: v2_arena.persistent(4 * 4, CACHE_LINE).unwrap(),
                                w2_ovf_w: v2_arena.persistent(64 * 4, CACHE_LINE).unwrap(),
                                exp_meta: v2_arena.persistent(4 * e * 4, CACHE_LINE).unwrap(),
                            }
                        });
                        moe_cfgs.insert(bp.block_idx, cfg);
                        v2_weights.insert(bp.block_idx, (mw, v2s));
                    }
                    _ => {}
                }
            }
            let n_dense = dense_cfgs.len();
            let n_moe = moe_cfgs.len();
            let is_last_stage = stage.rank + 1 == n_cards;
            let last_blk_is_moe = matches!(
                arena.blocks.last().map(|b| &b.ffn),
                Some(FfnWeightsPlan::ShortcutMoe(_))
            );
            let data_bufs = [backing, v2_arena.backing(), sram_arena];

            // 1. Unified V2 decode (T=1 and T=4)
            for &rows in &[1u32, 4] {
                launcher.reset();
                let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
                let key = DecodeProgramKey {
                    lane: 0,
                    sub_rows: rows,
                    border_row_offset: 0,
                    ctx_bucket: 8_192,
                    want_all_logits: is_last_stage,
                    expert_class: ExpertClass::Writing,
                };
                let planned = plan_unified_stage_writing(
                    &launcher, &spec, &arena, backing, Some(sram_arena), &bound,
                    gdp_geom, dsa_geom, &dense_cfgs, &moe_cfgs, &v2_weights,
                    &gdp_map, &sp_map, key, true, None,
                    |p| { *counts.entry(p.file).or_insert(0) += 1; Ok(()) },
                )
                .unwrap();

                let mut tot_nodes = 0usize;
                let mut tot_tpc = 0usize;
                for u in &planned.units {
                    if let StageDecodeUnit::Plain(g) = u {
                        tot_nodes += g.nodes.len();
                        tot_tpc += count_tpc(&g.nodes);
                        let wired = Dag::with_tiled_reuse(
                            g.nodes.clone(), &data_bufs, &g.reuse,
                        )
                        .unwrap();
                        let pages = Dag::tiled_window_pages(
                            &wired, &g.reuse, STOCK_COMPLETION_DEPTH,
                        )
                        .unwrap();
                        assert!(pages < STOCK_SHARED_PAGES);
                    }
                }
                let unfused_rn_fp8 = launcher.k_count(K::NcWresReadNormFp8);
                let unfused_wr2s = launcher.k_count(K::NcWresWrite2S);
                let unfused_wrs = launcher.k_count(K::NcWresWriteS);
                let unfused_wr = launcher.k_count(K::NcWresWrite);
                let unfused_rn = launcher.k_count(K::NcWresReadNorm);
                let bf16_to_fp8 = launcher.k_count(K::NcBf16ToFp8Row);
                let descale_bf16 = launcher.k_count(K::NcFp8DescaleBf16);
                let descale_pair = counts.get("nc_fp8_descale_bf16_pair_gaudi2.o").copied().unwrap_or(0);
                let descale_triple = counts.get("nc_fp8_descale_bf16_triple_gaudi2.o").copied().unwrap_or(0);
                let ffn_fused = counts.get("nc_fp8_descale_relu2_fp8_gaudi2.o").copied().unwrap_or(0);
                let wr_rn_fp8 = counts.get("nc_wres_wr_rn_fp8_gaudi2.o").copied().unwrap_or(0);
                let wrs_rn_fp8 = counts.get("nc_wres_wrs_rn_fp8_gaudi2.o").copied().unwrap_or(0);
                let wr2s_rn = counts.get("nc_wres_wr2_scaled_rn_gaudi2.o").copied().unwrap_or(0);
                let wr2s_rn2 = counts.get("nc_wres_wr2_scaled_rn2_gaudi2.o").copied().unwrap_or(0);
                let wr2s_rn_fp8 = counts.get("nc_wres_wr2_scaled_rn_fp8_gaudi2.o").copied().unwrap_or(0);
                let rn_dual = counts.get("nc_wres_read_norm_dual_gaudi2.o").copied().unwrap_or(0);
                let rn2_dual = counts.get("nc_wres_read2_norm_dual_gaudi2.o").copied().unwrap_or(0);
                let wr_rn_dual = counts.get("nc_wres_wr_rn_dual_gaudi2.o").copied().unwrap_or(0);
                let wr_rn2_dual = counts.get("nc_wres_wr_rn2_dual_gaudi2.o").copied().unwrap_or(0);
                let wrs_rn_dual = counts.get("nc_wres_wrs_rn_dual_gaudi2.o").copied().unwrap_or(0);
                let wrs_rn2_dual = counts.get("nc_wres_wrs_rn2_dual_gaudi2.o").copied().unwrap_or(0);
                let wr2s_rn_dual = counts.get("nc_wres_wr2_scaled_rn_dual_gaudi2.o").copied().unwrap_or(0);
                let wr2s_rn2_dual = counts.get("nc_wres_wr2_scaled_rn2_dual_gaudi2.o").copied().unwrap_or(0);
                let wrs_rn = counts.get("nc_wres_wrs_rn_gaudi2.o").copied().unwrap_or(0);
                let tot_dual = rn_dual
                    + rn2_dual
                    + wr_rn_dual
                    + wr_rn2_dual
                    + wrs_rn_dual
                    + wrs_rn2_dual
                    + wr2s_rn_dual
                    + wr2s_rn2_dual;
                let n_blks = arena.blocks.len();
                let n_gdp = gdp_map.len();
                let n_sp = sp_map.len();
                let n_shared_sp = arena
                    .blocks
                    .iter()
                    .filter(|b| matches!(&b.mixer, MixerWeightsPlan::SparseMqa(sp) if sp.indexer.is_none()))
                    .count();
                let expected_descale = 2 * n_moe;
                eprintln!(
                    "[FUSED-WRES-DEC] {label} s{} T={rows} units={} nodes={tot_nodes} tpc={tot_tpc} \
                     bf16_to_fp8={bf16_to_fp8} descale={descale_bf16}(exp={expected_descale}) pair={descale_pair} triple={descale_triple} ffn_fused={ffn_fused} \
                     dual={tot_dual}(rn={rn_dual},rn2={rn2_dual},wrs={wrs_rn_dual},wrs2={wrs_rn2_dual},ws1={wr2s_rn_dual},ws2={wr2s_rn2_dual}) \
                     wrs_rn_fp8={wrs_rn_fp8} wrs_rn={wrs_rn} wr2s_rn={wr2s_rn} wr2s_rn2={wr2s_rn2} wr2s_fp8={wr2s_rn_fp8} \
                     unfused(rn_fp8={unfused_rn_fp8}, wr2s={unfused_wr2s}, wrs={unfused_wrs}, wr={unfused_wr}, rn={unfused_rn})",
                    stage.rank, planned.units.len(),
                );
                // Every Dense/MoE shared FFN entry uses fused scaled wrs_rn_fp8 (zero unscaled wr_rn_fp8).
                assert_eq!(wr_rn_fp8, 0, "{label} s{} T={rows}: expected 0 unscaled wr_rn_fp8 under full_fp8", stage.rank);
                assert!(wrs_rn_fp8 >= n_dense + n_moe, "{label} s{} T={rows}: wrs_rn_fp8={wrs_rn_fp8} < {}", stage.rank, n_dense + n_moe);
                // Zero mixer K::NcFp8DescaleBf16 launches! GDP uses fused pair, DSA uses fused triple; only MoE down/up remain.
                assert_eq!(
                    descale_bf16, expected_descale,
                    "{label} s{} T={rows}: expected zero mixer NcFp8DescaleBf16 launches (got {descale_bf16}, expected {expected_descale})",
                    stage.rank
                );
                assert_eq!(
                    descale_pair, n_gdp,
                    "{label} s{} T={rows}: expected {n_gdp} GDP pair descale launches, got {descale_pair}",
                    stage.rank
                );
                assert_eq!(
                    descale_triple, n_sp,
                    "{label} s{} T={rows}: expected {n_sp} DSA triple descale launches, got {descale_triple}",
                    stage.rank
                );
                // Every FP8 Dense FFN uses zero-SFU Large-VLM nc_fp8_descale_relu2_fp8!
                assert_eq!(
                    ffn_fused, n_dense,
                    "{label} s{} T={rows}: expected {n_dense} nc_fp8_descale_relu2_fp8 launches, got {ffn_fused}",
                    stage.rank
                );
                // Zero mixer-entry NcBf16ToFp8Row! Remaining NcBf16ToFp8Row are strictly mixer wo (n_blks) + MoE latent down/up (2 * n_moe).
                assert_eq!(
                    bf16_to_fp8,
                    n_blks + 2 * n_moe,
                    "{label} s{} T={rows}: expected zero mixer-entry NcBf16ToFp8Row (got {bf16_to_fp8}, expected wo={n_blks} + moe_lat={})",
                    stage.rank,
                    2 * n_moe
                );
                // Any unfused NcWresReadNormFp8 may come ONLY from Shared SparseMqa fallback entries (never FFN).
                assert!(
                    unfused_rn_fp8 <= n_shared_sp,
                    "{label} s{} T={rows}: unfused_rn_fp8={unfused_rn_fp8} > n_shared_sp={n_shared_sp}",
                    stage.rank
                );
                // Every mixer entry across the stage uses a fused dual or FP8-only kernel (0 BF16-only mixer entries).
                let fp8_only_mix_entries = unfused_rn_fp8 + (wrs_rn_fp8 - (n_dense + n_moe)) + wr2s_rn_fp8;
                assert_eq!(
                    tot_dual + fp8_only_mix_entries,
                    n_blks,
                    "{label} s{} T={rows}: every mixer entry must be dual or FP8-only (dual={tot_dual} + fp8_only={fp8_only_mix_entries} != {n_blks})",
                    stage.rank
                );
                // Zero unfused BF16 NcWresReadNorm: even Dense->Final Head is fused via nc_wres_wrs_rn!
                assert_eq!(
                    unfused_rn, 0,
                    "{label} s{} T={rows}: unexpected unfused BF16 NcWresReadNorm ({unfused_rn})",
                    stage.rank
                );
                // Zero unscaled NcWresWrite under full_fp8 (scaled border/flush writes use NcWresWriteS).
                assert_eq!(unfused_wr, 0, "{label} s{} T={rows}: unexpected unscaled NcWresWrite ({unfused_wr})", stage.rank);
                let expected_plain_wrs = usize::from(!is_last_stage && !last_blk_is_moe)
                    + (planned.units.len() - 1);
                assert!(
                    unfused_wrs <= expected_plain_wrs,
                    "{label} s{} T={rows}: unfused_wrs={unfused_wrs} > {expected_plain_wrs}",
                    stage.rank
                );
                let expected_plain_wr2s = usize::from(!is_last_stage && last_blk_is_moe)
                    + (planned.units.len() - 1);
                assert!(
                    unfused_wr2s <= expected_plain_wr2s,
                    "{label} s{} T={rows}: unfused_wr2s={unfused_wr2s} > {expected_plain_wr2s}",
                    stage.rank
                );
                assert_eq!(
                    wr2s_rn + wr2s_rn2 + wr2s_rn_fp8 + wr2s_rn_dual + wr2s_rn2_dual + unfused_wr2s,
                    n_moe,
                    "{label} s{} T={rows}: every MoE block's scaled write2 accounted for",
                    stage.rank
                );
            }

            // 2. Cached prefill (T=1024, both use_wide_moe=true and use_wide_moe=false)
            for use_wide in [true, false] {
                launcher.reset();
                let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
                let pkey = PrefillProgramKey {
                    full_only: false,
                    lane: 0,
                    sub_rows: 1024,
                    border_row_offset: 0,
                    ctx_bucket: 8_192,
                    state_parity: 0,
                    conv_slot_in: 0,
                    want_all_hidden: false,
                    want_last_row_head: is_last_stage,
                    expert_class: ExpertClass::Reading,
                };
                let pplan = plan_cached_stage_prefill(
                    &launcher, &spec, &arena, backing, Some(sram_arena), &bound,
                    gdp_geom, dsa_geom, &dense_cfgs, &moe_cfgs, &gdp_map, &sp_map,
                    pkey, use_wide, PrefillOptions::default(),
                    |p: &Pinned| { *counts.entry(p.file).or_insert(0) += 1; Ok(()) },
                )
                .unwrap();
                let mut tot_tpc = 0usize;
                for d in &pplan.dags {
                    if matches!(d.kind, PrefillDagKind::Compute) {
                        tot_tpc += count_tpc(&d.nodes);
                    }
                }
                let unfused_rn_fp8 = launcher.k_count(K::NcWresReadNormFp8);
                let unfused_wr2s = launcher.k_count(K::NcWresWrite2S);
                let bf16_to_fp8 = launcher.k_count(K::NcBf16ToFp8Row);
                let descale_bf16 = launcher.k_count(K::NcFp8DescaleBf16);
                let descale_pair = counts.get("nc_fp8_descale_bf16_pair_gaudi2.o").copied().unwrap_or(0);
                let descale_triple = counts.get("nc_fp8_descale_bf16_triple_gaudi2.o").copied().unwrap_or(0);
                let old_relu2_fp8 = launcher.k_count(K::NcRelu2Fp8);
                let ffn_fused = counts.get("nc_fp8_descale_relu2_fp8_gaudi2.o").copied().unwrap_or(0);
                let wrs_rn_fp8 = counts.get("nc_wres_wrs_rn_fp8_gaudi2.o").copied().unwrap_or(0);
                let wr2s_rn = counts.get("nc_wres_wr2_scaled_rn_gaudi2.o").copied().unwrap_or(0);
                let wr2s_rn2 = counts.get("nc_wres_wr2_scaled_rn2_gaudi2.o").copied().unwrap_or(0);
                let wr2s_rn_fp8 = counts.get("nc_wres_wr2_scaled_rn_fp8_gaudi2.o").copied().unwrap_or(0);
                let rn_dual = counts.get("nc_wres_read_norm_dual_gaudi2.o").copied().unwrap_or(0);
                let rn2_dual = counts.get("nc_wres_read2_norm_dual_gaudi2.o").copied().unwrap_or(0);
                let wrs_rn_dual = counts.get("nc_wres_wrs_rn_dual_gaudi2.o").copied().unwrap_or(0);
                let wrs_rn2_dual = counts.get("nc_wres_wrs_rn2_dual_gaudi2.o").copied().unwrap_or(0);
                let wr2s_rn_dual = counts.get("nc_wres_wr2_scaled_rn_dual_gaudi2.o").copied().unwrap_or(0);
                let wr2s_rn2_dual = counts.get("nc_wres_wr2_scaled_rn2_dual_gaudi2.o").copied().unwrap_or(0);
                let tot_dual = rn_dual + rn2_dual + wrs_rn_dual + wrs_rn2_dual + wr2s_rn_dual + wr2s_rn2_dual;
                let n_gdp = gdp_map.len();
                let n_sp = sp_map.len();
                let n_shared_sp = arena
                    .blocks
                    .iter()
                    .filter(|b| matches!(&b.mixer, MixerWeightsPlan::SparseMqa(sp) if sp.indexer.is_none()))
                    .count();
                let moe_chunks =
                    1024u32.div_ceil(crate::engine::nemochonk::experts::moe::MAX_MOE_CHUNK_ROWS) as usize;
                let expected_q = n_gdp + 4 * n_sp + if use_wide { 0 } else { 2 * moe_chunks * n_moe };
                // Prefill preserves MME||TPC overlap: GDP keeps wqkv + wo_gate separate (2*n_gdp),
                // DSA keeps wq separate (n_sp) and fuses [wk, wv] via pair (n_sp).
                let expected_descale = 2 * n_gdp + n_sp + if use_wide { 0 } else { 2 * moe_chunks * n_moe };
                let expected_ffn_fused = n_dense + if use_wide { 0 } else { moe_chunks * n_moe };
                eprintln!(
                    "[FUSED-WRES-PRE] {label} s{} wide={use_wide} T=1024 dags={} nodes={} tpc={tot_tpc} \
                     bf16_to_fp8={bf16_to_fp8}(exp={expected_q}) descale={descale_bf16}(exp={expected_descale}) \
                     pair={descale_pair} triple={descale_triple} ffn_fused={ffn_fused}(exp={expected_ffn_fused}) dual={tot_dual} \
                     wrs_rn_fp8={wrs_rn_fp8} wr2s_fp8={wr2s_rn_fp8} unfused(rn_fp8={unfused_rn_fp8}, wr2s={unfused_wr2s})",
                    stage.rank, pplan.dags.len(), pplan.total_nodes,
                );
                assert_eq!(
                    bf16_to_fp8, expected_q,
                    "{label} s{} prefill wide={use_wide}: expected zero mixer-entry NcBf16ToFp8Row",
                    stage.rank
                );
                assert_eq!(
                    descale_bf16, expected_descale,
                    "{label} s{} prefill wide={use_wide}: expected overlap-preserving NcFp8DescaleBf16 count",
                    stage.rank
                );
                assert_eq!(
                    descale_pair, n_sp,
                    "{label} s{} prefill wide={use_wide}: expected {n_sp} DSA [wk,wv] pair descales, got {descale_pair}",
                    stage.rank
                );
                assert_eq!(
                    descale_triple, 0,
                    "{label} s{} prefill wide={use_wide}: prefill must not fuse wq into triple (preserves MME||TPC overlap)",
                    stage.rank
                );
                assert_eq!(
                    old_relu2_fp8, 0,
                    "{label} s{} prefill wide={use_wide}: expected 0 legacy NcRelu2Fp8 launches",
                    stage.rank
                );
                assert_eq!(
                    ffn_fused, expected_ffn_fused,
                    "{label} s{} prefill wide={use_wide}: expected {expected_ffn_fused} nc_fp8_descale_relu2_fp8 launches",
                    stage.rank
                );
                assert!(
                    unfused_rn_fp8 <= n_shared_sp,
                    "{label} s{} prefill wide={use_wide}: unfused_rn_fp8={unfused_rn_fp8} > n_shared_sp={n_shared_sp}",
                    stage.rank
                );
                if use_wide {
                    assert!(wrs_rn_fp8 >= n_dense, "{label} s{} prefill wide: Dense fused via wrs_rn_fp8", stage.rank);
                } else {
                    assert!(wrs_rn_fp8 >= n_dense + n_moe, "{label} s{} prefill non-wide: Dense+MoE fused via wrs_rn_fp8", stage.rank);
                    assert_eq!(
                        wr2s_rn + wr2s_rn2 + wr2s_rn_fp8 + wr2s_rn_dual + wr2s_rn2_dual + unfused_wr2s,
                        moe_chunks * n_moe,
                        "{label} s{} prefill non-wide: all MoE scaled writes accounted for",
                        stage.rank
                    );
                }
            }

            // 3. Non-V2 wide-fallback stage writing (`plan_unified_stage_writing` without V2 weights, T=1)
            {
                launcher.reset();
                let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
                let key = DecodeProgramKey {
                    lane: 0,
                    sub_rows: 1,
                    border_row_offset: 0,
                    ctx_bucket: 8_192,
                    want_all_logits: is_last_stage,
                    expert_class: ExpertClass::Writing,
                };
                let empty_v2 = BTreeMap::new();
                let _planned = super::plan_unified_stage_writing(
                    &launcher, &spec, &arena, backing, None, &bound,
                    gdp_geom, dsa_geom, &dense_cfgs, &moe_cfgs, &empty_v2, &gdp_map, &sp_map,
                    key, true, None,
                    |p: &Pinned| { *counts.entry(p.file).or_insert(0) += 1; Ok(()) },
                )
                .unwrap();
                let wrs_rn_fp8 = counts.get("nc_wres_wrs_rn_fp8_gaudi2.o").copied().unwrap_or(0);
                let ffn_fused = counts.get("nc_fp8_descale_relu2_fp8_gaudi2.o").copied().unwrap_or(0);
                let rn_dual = counts.get("nc_wres_read_norm_dual_gaudi2.o").copied().unwrap_or(0);
                let wrs_rn_dual = counts.get("nc_wres_wrs_rn_dual_gaudi2.o").copied().unwrap_or(0);
                let unfused_rn_fp8 = launcher.k_count(K::NcWresReadNormFp8);
                let bf16_to_fp8 = launcher.k_count(K::NcBf16ToFp8Row);
                let descale_bf16 = launcher.k_count(K::NcFp8DescaleBf16);
                let descale_pair = counts.get("nc_fp8_descale_bf16_pair_gaudi2.o").copied().unwrap_or(0);
                let descale_triple = counts.get("nc_fp8_descale_bf16_triple_gaudi2.o").copied().unwrap_or(0);
                let n_blks = arena.blocks.len();
                let n_gdp = gdp_map.len();
                let n_sp = sp_map.len();
                let n_shared_sp = arena
                    .blocks
                    .iter()
                    .filter(|b| matches!(&b.mixer, MixerWeightsPlan::SparseMqa(sp) if sp.indexer.is_none()))
                    .count();
                assert!(wrs_rn_fp8 >= n_dense, "{label} s{} non-V2 wide: Dense fused via wrs_rn_fp8", stage.rank);
                assert_eq!(ffn_fused, n_dense, "{label} s{} non-V2 wide: Dense uses nc_fp8_descale_relu2_fp8", stage.rank);
                assert_eq!(rn_dual + wrs_rn_dual, n_blks - n_shared_sp, "{label} s{} non-V2 wide: GDP + Full SparseMqa use dual read_norm or fused wrs_rn_dual", stage.rank);
                assert_eq!(unfused_rn_fp8 + (wrs_rn_fp8 - n_dense), n_shared_sp, "{label} s{} non-V2 wide: Shared SparseMqa uses NcWresReadNormFp8 or fused wrs_rn_fp8", stage.rank);
                assert_eq!(bf16_to_fp8, n_blks, "{label} s{} non-V2 wide: zero mixer-entry NcBf16ToFp8Row (only wo)", stage.rank);
                assert_eq!(descale_bf16, 0, "{label} s{} non-V2 wide: zero standalone NcFp8DescaleBf16 launches", stage.rank);
                assert_eq!(descale_pair, n_gdp, "{label} s{} non-V2 wide: GDP uses pair descale", stage.rank);
                assert_eq!(descale_triple, n_sp, "{label} s{} non-V2 wide: DSA uses triple descale", stage.rank);
            }
        }
    }
}

#[test]
fn dual_wres_respects_mixers_bf16_escape_hatch_on_nano() {
    use crate::engine::direct_abi::Pinned;
    use crate::engine::nemochonk::cards::decode_cache::PinnedLauncher;
    use crate::engine::nemochonk::experts::direct_kernels::{KernelLauncher, K};
    use crate::engine::nemochonk::experts::weights::{V2Fp8WeightSpans, V2Matrices};
    use crate::engine::nemochonk::spec::tests::nano_spec_for_tests;
    use crate::engine::nemochonk::spec::{FfnSpec, IndexerCacheFormat, KvCacheFormat};
    use g2cf_exec::arena::CACHE_LINE;
    use std::cell::RefCell;

    struct CountingLauncher<'a> {
        inner: HostPinnedLauncher<'a>,
        k_counts: RefCell<BTreeMap<usize, usize>>,
    }
    impl KernelLauncher for CountingLauncher<'_> {
        fn launch(
            &self,
            k: K,
            views: &[(Span, &[u32])],
            scalars: &[u32],
            space: g2cf_exec::tpc::IndexSpace,
        ) -> Result<g2cf_exec::tpc::Launch, String> {
            *self.k_counts.borrow_mut().entry(k.idx()).or_insert(0) += 1;
            self.inner.launch(k, views, scalars, space)
        }
    }
    impl PinnedLauncher for CountingLauncher<'_> {
        fn launch_pinned(
            &self,
            p: &Pinned,
            tensors: &[g2cf_exec::tpc::Tensor],
            scalars: &[u32],
        ) -> Result<g2cf_exec::tpc::Launch, String> {
            self.inner.launch_pinned(p, tensors, scalars)
        }
    }

    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES).unwrap().backing();
    let sram_arena = Arena::sram(48 << 20).unwrap().backing().subspan(0, 46 << 20).unwrap();

    let spec = nano_spec_for_tests();
    let formats = StageFormats::resolve(
        &spec,
        FormatVars {
            full_fp8: Some("1"),
            draft_head: Some("full-fp8"),
            mixers_bf16: Some("0,3,20,39"),
            ..FormatVars::default()
        },
    )
    .unwrap();

    let budgets = vec![CardBudget::from_dram_bytes(
        PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10usize)).unwrap(),
        96 << 30,
        false,
    )];
    let state_opts = spec.default_state_opts(16_384, 1).with_cache_formats(
        Some(KvCacheFormat::Fp8Group128F32Scale),
        Some(IndexerCacheFormat::Fp8Group128),
    );
    let req = PlacementRequest::from_spec_with_formats(
        &spec,
        SpecPlacementOpts {
            state: state_opts,
            max_step_rows: 4,
            tile_rows: 1024,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: false,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
        },
        budgets,
        &formats,
    )
    .unwrap();
    let placement = plan_placement(&req).unwrap();
    let stage = &placement.stages[0];
    let arena = StageArenaPlan::plan_with_formats(
        &spec, &placement, stage, state_opts, 1024, 2, 4, &formats,
    )
    .unwrap();
    let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes).unwrap().backing();
    let mut v2_arena = Arena::hbm(0x1001_6080_0000_0000 + (88 << 30), 24u64 << 30).unwrap();
    let lane0 = arena.lane_state.lane_span(arena.state_arena.bind(backing).unwrap(), 0).unwrap();
    let bound = arena.lane_state.bind_lane(lane0).unwrap();
    let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
    let dsa_geom = DsaGeometry::from_spec(&spec, &spec.dsa, state_opts.kv_format, state_opts.indexer_format).unwrap();
    let all = [backing, v2_arena.backing(), sram_arena, n2_code, n3_code];
    let launcher = CountingLauncher {
        inner: HostPinnedLauncher {
            n2: HostLauncher { buffers: &all, code_base: n2_code, auth: &n2_auth },
            bufs: &all,
            n3_code,
        },
        k_counts: RefCell::new(BTreeMap::new()),
    };
    let (mut dense_cfgs, mut moe_cfgs, mut v2_weights) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    let (mut gdp_map, mut sp_map) = (BTreeMap::new(), BTreeMap::new());
    let mut v2_by_live: BTreeMap<u32, V2Fp8WeightSpans> = BTreeMap::new();
    for bp in &arena.blocks {
        let map = match &bp.mixer {
            MixerWeightsPlan::Gdp(_) => &mut gdp_map,
            MixerWeightsPlan::SparseMqa(_) => &mut sp_map,
        };
        let at = map.len();
        map.insert(bp.block_idx, at);
        let block = &spec.blocks[bp.block_idx];
        match (&bp.ffn_slice, &bp.ffn, &block.ffn) {
            (_, _, Some(FfnSpec::Dense(_))) => {
                dense_cfgs.insert(
                    bp.block_idx,
                    DenseFfnConfig::from_block_with_precision(&spec, block, formats.dense).unwrap(),
                );
            }
            (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp), Some(FfnSpec::ShortcutMoe(_))) => {
                let cfg = MoeBlockConfig::from_block_with_precisions(
                    &spec, block, formats.dense, formats.moe_latent,
                ).unwrap();
                let mw = mp.bind(fsl.bind(backing).unwrap()).unwrap();
                let d_exp_live = cfg.expert_hidden_dim;
                let v2s = *v2_by_live.entry(d_exp_live).or_insert_with(|| {
                    let d_lat = u64::from(cfg.latent_dim);
                    let nt2 = d_lat / 256;
                    let nblk1 = d_lat / 32;
                    let nblk2 = u64::from(cfg.expert_hidden_dim) / 32;
                    let e = u64::from(cfg.num_experts);
                    let w1_tot = cfg.num_experts * (d_exp_live / 256);
                    let w1_lo = w1_tot / 2;
                    let w1_hi = w1_tot - w1_lo;
                    let w2_p_lo = (cfg.num_experts / 2) * (d_exp_live / 2);
                    let w2_p_hi = (cfg.num_experts - cfg.num_experts / 2) * (d_exp_live / 2);
                    let n_chunks = 1u64 << crate::engine::w4::v2_w2_chunks_shift(cfg.expert_hidden_dim);
                    let bm_dim0 = nblk2 / 4 + n_chunks;
                    V2Fp8WeightSpans {
                        d_exp_live, w1_total_tiles: w1_tot, w1_tiles_lo: w1_lo, w1_tiles_hi: w1_hi,
                        w2_pairs_lo: w2_p_lo, w2_pairs_hi: w2_p_hi, w2_ovf_entries: 1, has_ovf: false,
                        matrices: V2Matrices::Packed {
                            w1_codes_lo: v2_arena.persistent(256 * (d_lat / 2) * u64::from(w1_lo), CACHE_LINE).unwrap(),
                            w1_codes_hi: v2_arena.persistent(256 * (d_lat / 2) * u64::from(w1_hi), CACHE_LINE).unwrap(),
                            w1_dshifts: v2_arena.persistent(256 * nblk1 * u64::from(w1_tot), CACHE_LINE).unwrap(),
                            w2_codes_lo: v2_arena.persistent(256 * u64::from(w2_p_lo) * nt2, CACHE_LINE).unwrap(),
                            w2_codes_hi: v2_arena.persistent(256 * u64::from(w2_p_hi) * nt2, CACHE_LINE).unwrap(),
                            w2_dshifts: v2_arena.persistent(256 * nblk2 * nt2 * e, CACHE_LINE).unwrap(),
                            w2_blk_meta: v2_arena.persistent(bm_dim0 * e * 4, CACHE_LINE).unwrap(),
                        },
                        w1_r1_scale: v2_arena.persistent(256 * u64::from(w1_tot) * 2, CACHE_LINE).unwrap(),
                        w2_r2_scale: v2_arena.persistent(d_lat * 2 * e, CACHE_LINE).unwrap(),
                        w2_ovf_idx: v2_arena.persistent(2 * (d_lat / 128) * e * 4, CACHE_LINE).unwrap(),
                        w2_ovf_meta: v2_arena.persistent(4 * 4, CACHE_LINE).unwrap(),
                        w2_ovf_w: v2_arena.persistent(64 * 4, CACHE_LINE).unwrap(),
                        exp_meta: v2_arena.persistent(4 * e * 4, CACHE_LINE).unwrap(),
                    }
                });
                moe_cfgs.insert(bp.block_idx, cfg);
                v2_weights.insert(bp.block_idx, (mw, v2s));
            }
            _ => {}
        }
    }

    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let key = DecodeProgramKey {
        lane: 0,
        sub_rows: 1,
        border_row_offset: 0,
        ctx_bucket: 8_192,
        want_all_logits: true,
        expert_class: ExpertClass::Writing,
    };
    let planned = plan_unified_stage_writing(
        &launcher, &spec, &arena, backing, Some(sram_arena), &bound,
        gdp_geom, dsa_geom, &dense_cfgs, &moe_cfgs, &v2_weights,
        &gdp_map, &sp_map, key, true, None,
        |p| { *counts.entry(p.file).or_insert(0) += 1; Ok(()) },
    )
    .unwrap();
    let data_bufs = [backing, v2_arena.backing(), sram_arena];
    for u in &planned.units {
        if let StageDecodeUnit::Plain(g) = u {
            let wired = Dag::with_tiled_reuse(g.nodes.clone(), &data_bufs, &g.reuse).unwrap();
            let pages = Dag::tiled_window_pages(&wired, &g.reuse, STOCK_COMPLETION_DEPTH).unwrap();
            assert!(pages < STOCK_SHARED_PAGES);
        }
    }
    let bf16_to_fp8 = launcher.k_counts.borrow().get(&K::NcBf16ToFp8Row.idx()).copied().unwrap_or(0);
    // 36 FP8 mixers -> 36 wo quant launches (0 mixer-entry quant launches); 4 BF16 mixers -> 0 wo, 0 entry quant; + 2*n_moe latent quant.
    assert_eq!(
        bf16_to_fp8,
        36 + 2 * moe_cfgs.len(),
        "expected 36 FP8 mixer wo + {} MoE latent quant launches, got {bf16_to_fp8}",
        2 * moe_cfgs.len()
    );
    let tot_dual = counts.get("nc_wres_read_norm_dual_gaudi2.o").copied().unwrap_or(0)
        + counts.get("nc_wres_read2_norm_dual_gaudi2.o").copied().unwrap_or(0)
        + counts.get("nc_wres_wr_rn_dual_gaudi2.o").copied().unwrap_or(0)
        + counts.get("nc_wres_wr_rn2_dual_gaudi2.o").copied().unwrap_or(0)
        + counts.get("nc_wres_wrs_rn_dual_gaudi2.o").copied().unwrap_or(0)
        + counts.get("nc_wres_wrs_rn2_dual_gaudi2.o").copied().unwrap_or(0)
        + counts.get("nc_wres_wr2_scaled_rn_dual_gaudi2.o").copied().unwrap_or(0)
        + counts.get("nc_wres_wr2_scaled_rn2_dual_gaudi2.o").copied().unwrap_or(0);
    assert_eq!(tot_dual, 36, "expected exactly 36 dual mixer entries (40 - 4 BF16 overrides), got {tot_dual}");
    // Block 0 is BF16 GDP -> uses plain NcWresReadNorm, not dual!
    let unfused_rn = launcher.k_counts.borrow().get(&K::NcWresReadNorm.idx()).copied().unwrap_or(0);
    assert!(unfused_rn >= 1, "block 0 BF16 GDP must use BF16 NcWresReadNorm, not dual");
    // All 4 BF16-overridden mixer blocks (0, 3, 20, 39) stay on BF16 wres read/fused kernels.
    let bf16_fused = counts.get("nc_wres_read2_norm_gaudi2.o").copied().unwrap_or(0)
        + counts.get("nc_wres_wr_rn_gaudi2.o").copied().unwrap_or(0)
        + counts.get("nc_wres_wr_rn2_gaudi2.o").copied().unwrap_or(0)
        + counts.get("nc_wres_wrs_rn_gaudi2.o").copied().unwrap_or(0)
        + counts.get("nc_wres_wrs_rn2_gaudi2.o").copied().unwrap_or(0)
        + counts.get("nc_wres_wr2_scaled_rn_gaudi2.o").copied().unwrap_or(0)
        + counts.get("nc_wres_wr2_scaled_rn2_gaudi2.o").copied().unwrap_or(0);
    assert!(
        unfused_rn + bf16_fused >= 4,
        "expected >= 4 BF16 mixer entry reads for blocks [0,3,20,39], got unfused_rn={unfused_rn} + bf16_fused={bf16_fused}"
    );
    // Zero mixer NcFp8DescaleBf16 launches: FP8 GDP uses pair, FP8 DSA uses triple; only MoE down/up remain.
    let descale_bf16 = launcher.k_counts.borrow().get(&K::NcFp8DescaleBf16.idx()).copied().unwrap_or(0);
    let descale_pair = counts.get("nc_fp8_descale_bf16_pair_gaudi2.o").copied().unwrap_or(0);
    let descale_triple = counts.get("nc_fp8_descale_bf16_triple_gaudi2.o").copied().unwrap_or(0);
    let fp8_gdp = arena.blocks.iter().filter(|b| matches!(&b.mixer, MixerWeightsPlan::Gdp(g) if g.proj_precision == crate::engine::nemochonk::experts::weights::DensePrecision::Fp8)).count();
    let fp8_sp = arena.blocks.iter().filter(|b| matches!(&b.mixer, MixerWeightsPlan::SparseMqa(s) if s.proj_precision == crate::engine::nemochonk::experts::weights::DensePrecision::Fp8)).count();
    assert_eq!(
        descale_bf16,
        2 * moe_cfgs.len(),
        "expected zero mixer NcFp8DescaleBf16 launches under mixers_bf16 override"
    );
    assert_eq!(descale_pair, fp8_gdp, "expected {fp8_gdp} FP8 GDP pair descale launches");
    assert_eq!(descale_triple, fp8_sp, "expected {fp8_sp} FP8 DSA triple descale launches");
}

#[test]
fn flash_4hpu_decode_and_mtp_fp8_mme_decode_bind_single_dag_across_t1_t4_t8_and_1m() {
    use crate::engine::nemochonk::cards::decode_cache::{
        plan_cached_mtp_program, MtpDecodeUnit, MtpDraftHeadMode, MtpProgramKey, MtpProgramKind,
    };
    use crate::engine::nemochonk::experts::moe::MtpMoeConfig;
    use crate::engine::nemochonk::sparse::DSA_HEAD_DIM;
    use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};
    use g2cf_exec::packets::dag::Operation;
    use g2cf_mme_desc::Input;
    use std::collections::BTreeSet;

    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_backing = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().backing();
    let spec = flash_spec_for_tests();
    let budgets: Vec<CardBudget> = (0..4)
        .map(|r| {
            CardBudget::from_dram_bytes(
                PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap(),
                96 << 30,
                false,
            )
        })
        .collect();
    let state_opts = spec.default_state_opts(1_048_576, 4).with_cache_formats(
        Some(KvCacheFormat::Fp8Group128F32Scale),
        Some(IndexerCacheFormat::Fp8Group128),
    );
    let req = PlacementRequest::from_spec(
        &spec,
        SpecPlacementOpts {
            state: state_opts,
            max_step_rows: 8,
            tile_rows: 1024,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: true,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
        },
        budgets,
    )
    .unwrap();
    let placement = plan_placement(&req).unwrap();
    let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
    let dsa_geom_base = DsaGeometry::from_spec(
        &spec,
        &spec.dsa,
        state_opts.kv_format,
        state_opts.indexer_format,
    )
    .unwrap()
    .with_dsa_fp8_mme_decode(true);
    let mtp_spec = spec.mtp.as_ref().expect("Flash MTP");
    let mtp_geom = DsaGeometry::from_spec(
        &spec,
        &mtp_spec.dsa,
        state_opts.mtp_kv_format,
        state_opts.mtp_indexer_format,
    )
    .unwrap()
    .with_dsa_fp8_mme_decode(true);

    for stage in &placement.stages {
        let mut tiles = StageArenaPlan::plan(&spec, &placement, stage, state_opts, 1024, 2, 8).unwrap();
        if let Some((_, mtp)) = tiles.mtp.as_mut() {
            mtp.add_every_draft_head(&spec);
        }
        let own = tiles.step_mem.expect("4-lane step_mem");
        let mut steps = tiles.clone();
        (steps.border_rows, steps.border_rx, steps.border_tx, steps.scratch) =
            (own.border_rows, own.border_rx, own.border_tx, own.scratch);
        let backing = Arena::hbm(0x1001_6080_0000_0000, tiles.total_hbm_bytes).unwrap().backing();
        let state = tiles.state_arena.bind(backing).unwrap();
        let weights = backing.subspan(0, tiles.state_arena.offset).unwrap();
        let last = stage.rank + 1 == placement.stages.len();

        let (mut dense_cfgs, mut moe_cfgs) = (BTreeMap::new(), BTreeMap::new());
        let (mut gdp_map, mut sp_map) = (BTreeMap::new(), BTreeMap::new());
        for bp in &tiles.blocks {
            let map = match &bp.mixer {
                MixerWeightsPlan::Gdp(_) => &mut gdp_map,
                MixerWeightsPlan::SparseMqa(_) => &mut sp_map,
            };
            let at = map.len();
            map.insert(bp.block_idx, at);
            match &spec.blocks[bp.block_idx].ffn {
                Some(FfnSpec::Dense(_)) => {
                    dense_cfgs.insert(
                        bp.block_idx,
                        DenseFfnConfig::from_block(&spec, &spec.blocks[bp.block_idx]).unwrap(),
                    );
                }
                Some(FfnSpec::ShortcutMoe(_)) => {
                    moe_cfgs.insert(
                        bp.block_idx,
                        MoeBlockConfig::from_block(&spec, &spec.blocks[bp.block_idx]).unwrap(),
                    );
                }
                None => {}
            }
        }

        let lane_span = tiles.lane_state.lane_span(state, 0).unwrap();
        let bound = tiles.lane_state.bind_lane(lane_span).unwrap();
        let mut allowed = vec![weights, lane_span];
        allowed.extend([own.border_rx, own.border_tx, own.scratch].map(|m| m.bind(backing).unwrap()));
        if let Some(kept) = kept_scores(&tiles, backing, 0, spec.vocab_size as u32, 0, KEPT_SCORE_ROWS).unwrap() {
            allowed.push(kept);
        }
        let all = [backing, n2_code, n3_code, sram_backing];
        let launcher = HostPinnedLauncher {
            n2: HostLauncher { buffers: &all, code_base: n2_code, auth: &n2_auth },
            bufs: &all,
            n3_code,
        };

        for &fastpath in &[false, true] {
            let dsa_geom = dsa_geom_base.with_decode_idx_fastpath(fastpath);
            for &rows in &[1u32, 4, 8] {
                for &ctx_bucket in &[8_192u32, 131_072, 1_048_576] {
                    let key = DecodeProgramKey {
                        lane: 0,
                        sub_rows: rows,
                        border_row_offset: 0,
                        ctx_bucket,
                        want_all_logits: last,
                        expert_class: ExpertClass::Writing,
                    };
                    let mut pinned = BTreeSet::new();
                    let plan = plan_unified_stage_writing(
                        &launcher, &spec, &steps, backing, None, &bound, gdp_geom, dsa_geom,
                        &dense_cfgs, &moe_cfgs, &BTreeMap::new(), &gdp_map, &sp_map, key, true, None,
                        |p| {
                            pinned.insert(p.file);
                            Ok(())
                        },
                    )
                    .unwrap_or_else(|e| {
                        panic!("FP8-MME decode s{} fp={fastpath} T={rows} ctx={ctx_bucket}: {e}", stage.rank)
                    });
                    assert!(pinned.contains("dsa_kv_write_fp8_gaudi2.o"));
                    assert!(pinned.contains("dsa_gather_fp8_mme_gaudi2.o"));
                    assert!(pinned.contains("dsa_q_quant_fp8_gaudi2.o"));
                    assert!(pinned.contains("dsa_softmax_fp8_gaudi2.o"));
                    assert!(pinned.contains("dsa_out_gaudi2.o"));
                    assert!(!pinned.contains("dsa_gather_fp8_gaudi2.o"));
                    assert!(!pinned.contains("dsa_softmax_gaudi2.o"));
                    let mut fp8_attn_gemms = 0usize;
                    for unit in &plan.units {
                        if let StageDecodeUnit::Plain(g) = unit {
                            for n in &g.nodes {
                                if let Operation::Fp32(fg) = &n.op {
                                    let [a, b, c] = fg.matrix_spans();
                                    if matches!(fg.input(), Input::Fp8_143 { bias_a: 7, bias_b: 7 })
                                        && b.1 == u64::from(dsa_geom.topk * DSA_HEAD_DIM)
                                        && (a.1 == u64::from(dsa_geom.q_heads * DSA_HEAD_DIM)
                                            || c.1 == u64::from(dsa_geom.q_heads * DSA_HEAD_DIM) * 4)
                                    {
                                        fp8_attn_gemms += 1;
                                    }
                                }
                            }
                            let wired = Dag::with_tiled_reuse(g.nodes.clone(), &allowed, &g.reuse)
                                .unwrap_or_else(|e| {
                                    panic!("FP8-MME decode s{} fp={fastpath} T={rows} ctx={ctx_bucket}: {e:?}", stage.rank)
                                });
                            let pages = Dag::tiled_window_pages(&wired, &g.reuse, STOCK_COMPLETION_DEPTH).unwrap();
                            assert!(pages > 0 && pages < STOCK_SHARED_PAGES);
                        }
                    }
                    assert_eq!(
                        fp8_attn_gemms,
                        sp_map.len() * 2 * rows as usize,
                        "s{} fp={fastpath} T={rows} ctx={ctx_bucket} expected {} FP8 attention GEMMs",
                        stage.rank,
                        sp_map.len() * 2 * rows as usize
                    );
                }
            }
        }

        if last {
            let (_, mp) = tiles.mtp.as_ref().unwrap();
            let moe: Vec<_> = mp
                .layers
                .iter()
                .map(|(_, l)| MtpMoeConfig::from_spec(&spec, l.layer_idx).unwrap())
                .collect();
            let mut allowed_sram = allowed.clone();
            allowed_sram.push(sram_backing);

            for &ctx_bucket in &[8_192u32, 131_072, 1_048_576] {
                for (use_sram, head_mode) in [
                    (true, MtpDraftHeadMode::ShortlistFp8),
                    (true, MtpDraftHeadMode::FullFp8),
                    (true, MtpDraftHeadMode::Grouped),
                    (false, MtpDraftHeadMode::FullBf16),
                ] {
                    let mut pinned = BTreeSet::new();
                    let key = MtpProgramKey {
                        lane: 0,
                        ctx_bucket,
                        kind: MtpProgramKind::DraftChain { depth: 3, head_mode, searched: false },
                    };
                    let mplan = plan_cached_mtp_program(
                        &launcher, &spec, &steps, backing,
                        use_sram.then_some(sram_backing),
                        &[[true, true]], &bound, mtp_geom, &moe, key, false, true,
                        |p| { pinned.insert(p.file); Ok(()) },
                    )
                    .unwrap_or_else(|e| {
                        panic!("FP8-MME MTP DraftChain(3) ctx={ctx_bucket} mode={head_mode:?}: {e}")
                    });
                    assert_eq!(mplan.units.len(), 1, "MTP DraftChain(3) must fuse into 1 single DAG");
                    assert!(pinned.contains("dsa_kv_write_fp8_gaudi2.o"));
                    assert!(pinned.contains("dsa_gather_fp8_mme_gaudi2.o"));
                    assert!(pinned.contains("dsa_q_quant_fp8_gaudi2.o"));
                    assert!(pinned.contains("dsa_softmax_fp8_gaudi2.o"));
                    assert!(!pinned.contains("dsa_gather_fp8_gaudi2.o"));
                    assert!(!pinned.contains("dsa_softmax_gaudi2.o"));
                    let bufs = if use_sram { &allowed_sram } else { &allowed };
                    let MtpDecodeUnit::Plain(g) = &mplan.units[0] else {
                        panic!("expected single Plain unit");
                    };
                    let fp8_attn_gemms = g
                        .nodes
                        .iter()
                        .filter(|n| {
                            if let Operation::Fp32(fg) = &n.op {
                                let [a, b, c] = fg.matrix_spans();
                                matches!(fg.input(), Input::Fp8_143 { bias_a: 7, bias_b: 7 })
                                    && b.1 == u64::from(mtp_geom.topk * DSA_HEAD_DIM)
                                    && (a.1 == u64::from(mtp_geom.q_heads * DSA_HEAD_DIM)
                                        || c.1 == u64::from(mtp_geom.q_heads * DSA_HEAD_DIM) * 4)
                            } else {
                                false
                            }
                        })
                        .count();
                    assert_eq!(fp8_attn_gemms, 3 * mp.layers.len() * 2);
                    let wired = Dag::with_tiled_reuse(g.nodes.clone(), bufs, &g.reuse).unwrap();
                    let pages = Dag::tiled_window_pages(&wired, &g.reuse, STOCK_COMPLETION_DEPTH).unwrap();
                    assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 2);
                }
            }

            // BF16 KV must stay 100% on exact BF16 attention even if `dsa_fp8_mme_decode=true`!
            let mtp_bf16_kv = DsaGeometry {
                kv_format: KvCacheFormat::Bf16,
                ..mtp_geom
            };
            assert!(!mtp_bf16_kv.use_fp8_mme_decode(1));
        }
    }
}

#[test]
fn lbf16_shared_head_and_mtp_bind_all_rows() {
    use crate::engine::nemochonk::cards::{
        decode_cache::{MtpDecodeUnit, MtpDraftHeadMode, MtpProgramKey, MtpProgramKind, plan_cached_mtp_program},
        lossless,
        stage_loader::{DraftReads, StepReads, placed},
    };
    use crate::engine::nemochonk::{experts::moe::MtpMoeConfig, spec::tests::nano_spec_for_tests};
    let auth = host_table(&DEFS, None).unwrap();
    let code = |base, bytes| Arena::hbm(base, bytes).unwrap().backing();
    let n2 = code(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES);
    let n3_code = code(0x1001_60fa_0000_0000, KERNEL_BYTES);
    let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().backing();
    for (spec, cards) in [(nano_spec_for_tests(), 1), (flash_spec_for_tests(), 4)] {
        let f = StageFormats::resolve(
            &spec,
            FormatVars {
                lbf16_head: Some("1"),
                lbf16_drafter: Some("1"),
                ..Default::default()
            },
        )
        .unwrap();
        let (plan, state) = placed(&spec, cards, 1, &f);
        let mut stages = plan
            .stages
            .iter()
            .map(|s| StageArenaPlan::plan_with_formats(&spec, &plan, s, state, 1024, 2, 8, &f).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(stages.iter().filter(|a| a.packed_join.is_some()).count(), 1);
        let mut arena = stages.pop().unwrap();
        let base = code(0x1001_6008_0000_0000, arena.total_hbm_bytes);
        lossless::fixture(&mut arena, &spec, base, sram);
        let packed = arena.packed.as_ref().unwrap();
        assert_eq!(
            Some(StepReads::of(&arena).target_head),
            DraftReads::of(&arena).unwrap().head
        );
        assert!(packed.head < spec.output.bytes().unwrap());
        assert!(packed.traffic() < packed.resident() && packed.resident() <= packed.reserved());
        let raw = StageFormats::BF16;
        let plain =
            StageArenaPlan::plan_with_formats(&spec, &plan, &plan.stages[cards - 1], state, 1024, 2, 8, &raw).unwrap();
        assert!(plain.total_hbm_bytes > arena.total_hbm_bytes);
        assert!(DraftReads::of(&plain).unwrap().layers() > DraftReads::of(&arena).unwrap().layers());
        let banks = packed.banks.banks();
        assert!(!banks[0].overlaps(banks[1]));
        let all = [base, sram, n2, n3_code];
        let launcher = HostPinnedLauncher {
            n2: HostLauncher {
                buffers: &all,
                code_base: n2,
                auth: &auth,
            },
            bufs: &all,
            n3_code,
        };
        let lane = arena
            .lane_state
            .lane_span(arena.state_arena.bind(base).unwrap(), 0)
            .unwrap();
        let bound = arena.lane_state.bind_lane(lane).unwrap();
        let maps = StageMaps::of(&spec, &arena);
        let scales = maps.moe_cfgs.keys().map(|&b| (b, [true; 2])).collect();
        let geom = |dsa| DsaGeometry::from_spec(&spec, dsa, state.kv_format, state.indexer_format).unwrap();
        let gdp = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
        let check = |g: &JoinedNodeGroup| {
            let wired = Dag::with_tiled_reuse(g.nodes.clone(), &[base, sram], &g.reuse)
                .unwrap_or_else(|e| panic!("{cards}c {} nodes: {e:?}", g.nodes.len()));
            let pages = Dag::tiled_window_pages(&wired, &g.reuse, STOCK_COMPLETION_DEPTH).unwrap();
            assert!((1..4096).contains(&pages));
            pages
        };
        for sub_rows in [1, 4, 8] {
            let key = DecodeProgramKey {
                lane: 0,
                sub_rows,
                border_row_offset: 0,
                ctx_bucket: 8192,
                want_all_logits: true,
                expert_class: ExpertClass::Writing,
            };
            let p = plan_unified_stage_writing(
                &launcher,
                &spec,
                &arena,
                base,
                Some(sram),
                &bound,
                gdp,
                geom(&spec.dsa),
                &maps.dense_cfgs,
                &maps.moe_cfgs,
                &BTreeMap::new(),
                &maps.gdp_map,
                &maps.sp_map,
                key,
                sub_rows <= 4,
                Some(&scales),
                |_| Ok(()),
            )
            .unwrap();
            let StageDecodeUnit::Plain(head) = p.units.last().unwrap() else {
                panic!("head missing")
            };
            assert_eq!(head.reuse, banks);
            // Every unpack supplies one complete score block, including all rows.
            let logits = p.head_logits.unwrap();
            let pitch = spec.dim * 2;
            let width = 2048;
            let slots = 2;
            assert!(banks.iter().all(|b| pitch * width <= b.bytes()));
            let pick = p.head_pick.expect("packed readout");
            let HeadPickKind::F32 { of, best } = pick.kind else { panic!("exact scores are FP32") };
            assert_eq!((of.width, of.rows), (u32::try_from(width).unwrap(), sub_rows));
            assert_eq!(of.best_bytes(), best.bytes());
            if sub_rows > 1 {
                assert!(
                    matches!(p.head_layout, HeadLogitsLayout::BlockedFp32{col_block} if u64::from(col_block)==width)
                );
            }
            let mut written = head
                .nodes
                .iter()
                .filter_map(|node| match &node.op {
                    Operation::Fp32(g) => Some((g.matrix_spans(), node.after[0])),
                    _ => None,
                })
                .enumerate()
                .map(|(i, ([(_, input), (addr, len), c], load))| {
                    assert!(matches!(head.nodes[load].op, Operation::Tpc(_)));
                    assert_eq!(input, pitch * u64::from(sub_rows));
                    assert_eq!(addr, banks[i % slots].address());
                    assert_eq!(len, pitch * width);
                    assert_eq!(c.1, 4 * width * u64::from(sub_rows));
                    assert_eq!(c.0, logits.address() + i as u64 * c.1);
                    c
                })
                .collect::<Vec<_>>();
            assert_eq!(written.len() as u64, spec.vocab_size / width);
            written.sort_unstable();
            let end = written.iter().fold(logits.address(), |next, &(addr, len)| {
                assert_eq!(addr, next);
                addr + len
            });
            assert_eq!(end, logits.address() + logits.bytes());
            if sub_rows == 4 {
                let (hs, hp) = arena.head.as_ref().unwrap();
                let weight = hp.bind(hs.bind(base).unwrap()).unwrap().output_w;
                let input = p.head_hfinal.unwrap();
                assert!(
                    packed
                        .head_product(&launcher, weight, input, logits, sub_rows, true, Some(128))
                        .is_err()
                );
                let plain = packed
                    .head_product(&launcher, weight, input, logits, sub_rows, true, None)
                    .unwrap();
                let mut count = 0;
                for node in &plain {
                    if let Operation::Fp32(g) = &node.op {
                        let [(x, xlen), _, (y, ylen)] = g.matrix_spans();
                        let row = count % u64::from(sub_rows);
                        assert_eq!((x, xlen), (input.address() + row * pitch, pitch));
                        assert_eq!(
                            (y, ylen),
                            (
                                logits.address() + 4 * (row * spec.vocab_size + count / u64::from(sub_rows) * width),
                                4 * width
                            )
                        );
                        count += 1;
                    }
                }
                assert_eq!(count, u64::from(sub_rows) * spec.vocab_size / width);
                Dag::with_tiled_reuse(plain, &[base, sram], &head.reuse).unwrap();
            }
            let mut unsafe_nodes = head.nodes.clone();
            let rewrite = unsafe_nodes
                .iter_mut()
                .find(|n| {
                    matches!(n.op, Operation::Tpc(_))
                        && n.after.len() == 1
                        && matches!(head.nodes[n.after[0]].op, Operation::Fp32(_))
                })
                .unwrap();
            rewrite.after.clear();
            assert!(Dag::with_tiled_reuse(unsafe_nodes, &[base, sram], &head.reuse).is_err());
            let pages = p
                .units
                .iter()
                .map(|u| match u {
                    StageDecodeUnit::Plain(g) => check(g),
                    _ => panic!("non-inline expert"),
                })
                .sum::<usize>();
            assert!(pages < 4096);
            eprintln!("LBF16 {cards}c T={sub_rows} pages={pages}");
        }
        let moe = [MtpMoeConfig::from_spec(&spec, 0).unwrap()];
        for kind in [
            MtpProgramKind::PrimeBatch { rows: 1024 },
            MtpProgramKind::DraftChain {
                depth: 3,
                head_mode: MtpDraftHeadMode::FullBf16,
                searched: false,
            },
        ] {
            let key = MtpProgramKey {
                lane: 0,
                ctx_bucket: if matches!(kind, MtpProgramKind::PrimeBatch { .. }) {
                    0
                } else {
                    8192
                },
                kind,
            };
            let p = plan_cached_mtp_program(
                &launcher,
                &spec,
                &arena,
                base,
                Some(sram),
                &[[true, true]],
                &bound,
                geom(&spec.mtp.as_ref().unwrap().dsa),
                &moe,
                key,
                true,
                true,
                |_| Ok(()),
            )
            .unwrap();
            let pages = p
                .units
                .iter()
                .map(|u| match u {
                    MtpDecodeUnit::Plain(g) => check(g),
                    _ => panic!("non-inline expert"),
                })
                .sum::<usize>();
            assert!(pages < 4096);
            if matches!(kind, MtpProgramKind::DraftChain { .. }) {
                assert!((1..=2).contains(&p.units.len()));
            }
            eprintln!("LBF16 {cards}c {kind:?} pages={pages} dags={}", p.units.len());
        }
    }
}

#[test]
fn bf16_burst_requires_joined_exact_storage_before_open() {
    use crate::engine::nemochonk::experts::weights::DensePrecision;
    let resolve = |join, formats, measured| StageOrder::resolve(Some("bf16-burst"), join, &formats, measured);
    let automatic = |order: StageOrder, join, automatic, formats: &StageFormats, measured| order.or_automatic(join, automatic, formats, measured);
    let pure = StageFormats::BF16;
    let packed = StageFormats { lbf16_trunk: true, lbf16_head: true, lbf16_drafter: true, ..pure };
    // Pure BF16 and the three packed groups take the order on every layout, as before.
    for (valid, measured) in [(pure, false), (pure, true), (packed, false), (packed, true)] {
        assert!(resolve(false, valid, measured).is_err());
        let order = resolve(true, valid, measured).unwrap();
        assert_eq!(order, StageOrder::Bf16Burst);
        assert_eq!(order.of_program(ExpertClass::Writing, true), order);
        assert_eq!(order.of_program(ExpertClass::Reading, true), StageOrder::Listed);
        assert_eq!(order.of_program(ExpertClass::Writing, false), StageOrder::Listed);
        assert_eq!(StageOrder::resolve(None, true, &valid, measured), Ok(StageOrder::Listed));
        assert_eq!(order.for_mtp(), order);
        let first = if valid == pure { StageOrder::Bf16Burst } else { StageOrder::Listed };
        assert_eq!(automatic(StageOrder::Listed, true, true, &valid, measured), first);
        assert_eq!(automatic(StageOrder::Listed, false, true, &valid, measured), StageOrder::Listed);
        assert_eq!(automatic(StageOrder::Listed, true, false, &valid, measured), StageOrder::Listed);
    }
    const FP8: DensePrecision = DensePrecision::Fp8;
    // Beside one FP8 part only in a measured load. A forced join elsewhere, Flash on four cards without a drafter
    // for example, keeps its listed order, and the burst is refused there as it was.
    for beside in [
        StageFormats { mtp_v2_experts: true, ..pure },
        StageFormats { drafter_layers: FP8, ..pure },
        StageFormats { target_head: FP8, ..pure },
        StageFormats { dense: FP8, ..pure },
        StageFormats { recurrent_mixers: FP8, ..pure },
        StageFormats { attention_mixers: FP8, ..pure },
        StageFormats { moe_latent: FP8, ..pure },
    ] {
        assert_eq!(beside.bf16_join(Some("1"), false, None), Ok(true));
        assert_eq!(resolve(true, beside, true), Ok(StageOrder::Bf16Burst));
        assert!(resolve(false, beside, true).is_err());
        assert!(resolve(true, beside, false).unwrap_err().contains("one card with one slot"));
        for measured in [false, true] {
            assert_eq!(StageOrder::resolve(None, true, &beside, measured), Ok(StageOrder::Listed));
            assert_eq!(StageOrder::resolve(Some("listed"), true, &beside, measured), Ok(StageOrder::Listed));
            assert_eq!(StageOrder::resolve(Some("time"), true, &beside, measured), Ok(StageOrder::Time));
        }
        assert_eq!(automatic(StageOrder::Listed, true, true, &beside, true), StageOrder::Bf16Burst);
        assert_eq!(automatic(StageOrder::Listed, true, true, &beside, false), StageOrder::Listed);
        assert_eq!(automatic(StageOrder::Listed, false, true, &beside, true), StageOrder::Listed);
        assert_eq!(automatic(StageOrder::Listed, true, false, &beside, true), StageOrder::Listed);
    }
    for invalid in [
        StageFormats { v2_experts: true, ..pure },
        StageFormats { fp8_mode: true, ..pure },
        StageFormats { dense: FP8, recurrent_mixers: FP8, ..pure },
        StageFormats { attention_mixers: FP8, moe_latent: FP8, ..pure },
        StageFormats { target_head: FP8, ..packed },
        StageFormats { lbf16_drafter: false, ..packed },
        StageFormats { lbf16_trunk: false, ..packed },
    ] {
        for measured in [false, true] {
            assert!(resolve(true, invalid, measured).is_err());
            assert_eq!(automatic(StageOrder::Listed, true, true, &invalid, measured), StageOrder::Listed);
        }
    }
    // An order that was asked for stays.
    assert_eq!(automatic(StageOrder::PolishBurst, true, true, &pure, true), StageOrder::PolishBurst);
}
