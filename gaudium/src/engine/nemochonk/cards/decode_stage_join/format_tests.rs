//! Prompt tiles in the formats a load may ask for, bound on the host like the writing steps in `tests`.

use super::tests::{HostPinnedLauncher, StageMaps, STOCK_COMPLETION_DEPTH, STOCK_SHARED_PAGES};
use crate::engine::direct_abi::{host_table, TableTexts};
use crate::engine::nemochonk::cards::decode_cache::{DecodeProgramKey, ExpertClass, StageDecodeUnit};
use crate::engine::nemochonk::cards::pci::PciAddr;
use crate::engine::nemochonk::cards::placement::{plan_placement, CardBudget, PlacementRequest, SpecPlacementOpts};
use crate::engine::nemochonk::cards::prefill_cache::{plan_cached_stage_prefill, PrefillDagKind, PrefillOptions, PrefillProgramKey, TileOptions, WaveOrder};
use crate::engine::nemochonk::cards::stage_loader::{
    FfnWeightsPlan, FormatVars, StageArenaPlan, StageFormats,
};
use crate::engine::nemochonk::experts::direct_kernels::{HostLauncher, DEFS};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::{V2Fp8WeightSpans, V2Matrices};
use crate::engine::nemochonk::experts::wide::{BankStorage, WideMoeBackend, WideMoeOptions, WideMoeSchedule};
use crate::engine::nemochonk::recurrent::GdpGeometry;
use crate::engine::nemochonk::sparse::{DsaGeometry, DSA_SRAM_ARENA_BYTES};
use crate::engine::nemochonk::runtime::scheduler::CANONICAL_WIDE_PREFILL_BUCKETS;
use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat, NemoChonkSpec};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE, SCAL_BARRIER_BYTES, SRAM_BYTES},
    packets::dag::Dag,
    tpc::KERNEL_BYTES,
};

/// The attention and index caches of `--precision fp8`.
const FP8_CACHES: Option<(KvCacheFormat, IndexerCacheFormat)> =
    Some((KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Fp8Group128));

/// Every stage's tile of 64 and of 1,024 rows, with the experts on the card's own path and on the
/// wide one, and its steps of 1 and 4 rows from the planner that joins blocks without the wide
/// experts: the nodes of each program and how many of them there are.
fn tiles(formats_of: impl Fn(&NemoChonkSpec) -> StageFormats) -> Vec<usize> {
    tiles_with(formats_of, PrefillOptions::default(), None, 8_192, &[64, 1024])
}

/// [`tiles`] of the widths `widths` with `ctx_bucket` keys, planned with `options`. Programs of up to
/// 131,072 keys also hold to the command pages of a stage. (With the real kernels' text under
/// `GAUDIUM_KERNELS`.)
fn tiles_with(
    formats_of: impl Fn(&NemoChonkSpec) -> StageFormats,
    options: PrefillOptions,
    caches: Option<(KvCacheFormat, IndexerCacheFormat)>,
    ctx_bucket: u32,
    widths: &[u32],
) -> Vec<usize> {
    binding_counts(formats_of, options, caches, ctx_bucket, widths, false)
}

#[test]
fn step_readers_preserve_the_nodes_of_both_models_at_one_and_four_rows() {
    let run = |observe| binding_counts(|_| StageFormats::BF16, PrefillOptions::default(), None, 32_768, &[], observe);
    let count = run(false);
    assert_eq!(count.len(), 10);
    assert_eq!(count, run(true));
}

fn binding_counts(
    formats_of: impl Fn(&NemoChonkSpec) -> StageFormats,
    options: PrefillOptions,
    caches: Option<(KvCacheFormat, IndexerCacheFormat)>,
    ctx_bucket: u32,
    widths: &[u32],
    observe: bool,
) -> Vec<usize> {
    let dir = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from);
    let texts = dir.as_ref().map(|d| TableTexts::load(&DEFS, d).expect("load real kernels"));
    let n2_auth = host_table(&DEFS, texts.as_ref()).unwrap();
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES).unwrap().backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES).unwrap().backing();
    let sram = Arena::sram(SRAM_BYTES - SCAL_BARRIER_BYTES).unwrap().backing().subspan(0, DSA_SRAM_ARENA_BYTES).unwrap();
    let tile_rows = widths.iter().copied().fold(1024, u32::max);
    let mut counts = Vec::new();
    for (spec, cards) in [(nano_spec_for_tests(), 1usize), (flash_spec_for_tests(), 4)] {
        let formats = formats_of(&spec);
        let ctx_bucket = if cards == 1 { ctx_bucket.min(131_072) } else { ctx_bucket };
        let expert_pages = if options.mask_tail {
            crate::engine::nemochonk::experts::wide::reading_pages(&spec, formats.dense, 1024)
        } else {
            0
        };
        let budgets: Vec<CardBudget> =
            (0..cards).map(|i| CardBudget::test_hl225(PciAddr::parse(&format!("0000:1{i}:00.0")).unwrap())).collect();
        let mut state = spec.default_state_opts(u64::from(ctx_bucket.max(32_768)), 1);
        if let Some((kv, indexer)) = caches {
            state = state.with_cache_formats(Some(kv), Some(indexer));
        }
        let opts = SpecPlacementOpts {
            state,
            max_step_rows: 4,
            tile_rows,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: false,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 1,
        };
        let placement = plan_placement(&PlacementRequest::from_spec_with_formats(&spec, opts, budgets, &formats).unwrap()).unwrap();
        let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
        let dsa_geom = DsaGeometry::from_spec(&spec, &spec.dsa, state.kv_format, state.indexer_format).unwrap();
        for stage in &placement.stages {
            let mut arena = StageArenaPlan::plan_with_formats(&spec, &placement, stage, state, tile_rows, 2, 4, &formats).unwrap();
            let backing = Arena::hbm(0x1001_6008_0000_0000, arena.total_hbm_bytes).unwrap().backing();
            // (as the stage does it: in the formats of the blocks' planned weights)
            for b in &arena.blocks {
                match &b.ffn {
                    FfnWeightsPlan::Dense(p) => assert_eq!(p.dense_precision, formats.dense),
                    FfnWeightsPlan::ShortcutMoe(p) => {
                        assert_eq!((p.shared_precision, p.latent_precision), (formats.dense, formats.moe_latent));
                    }
                    FfnWeightsPlan::None => {}
                }
            }
            let StageMaps { dense_cfgs, moe_cfgs, gdp_map, sp_map } = StageMaps::of(&spec, &arena);
            if observe {
                arena.step_readers = Some(super::StepReaders {
                    hidden: arena.block_start..arena.block_end, query: sp_map.keys().next().copied(),
                });
            }
            let lane = arena.lane_state.lane_span(arena.state_arena.bind(backing).unwrap(), 0).unwrap();
            let bound = arena.lane_state.bind_lane(lane).unwrap();
            let all = [backing, sram, n2_code, n3_code];
            let launcher = HostPinnedLauncher {
                n2: HostLauncher { buffers: &all, code_base: n2_code, auth: &n2_auth },
                bufs: &all,
                n3_code,
            };
            let last = stage.rank + 1 == cards;
            for rows in [1u32, 4] {
                let key = DecodeProgramKey {
                    lane: 0,
                    sub_rows: rows,
                    border_row_offset: 0,
                    ctx_bucket,
                    want_all_logits: last,
                    expert_class: ExpertClass::Writing,
                };
                let what = format!("{cards} cards, stage {}, step of {rows} rows", stage.rank);
                let empty_v2 = std::collections::BTreeMap::new();
                let planned = super::plan_unified_stage_writing(
                    &launcher, &spec, &arena, backing, Some(sram), &bound, gdp_geom, dsa_geom, &dense_cfgs, &moe_cfgs, &empty_v2,
                    &gdp_map, &sp_map, key, false, None, |_| Ok(()),
                )
                .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(planned.readers.is_some(), observe);
                if let Some(outputs) = planned.readers {
                    assert_eq!(outputs.border.is_some(), !last);
                    assert!(arena.scratch.bind(backing).unwrap().contains(outputs.region.unwrap()));
                }
                let mut nodes = 0;
                for unit in &planned.units {
                    let StageDecodeUnit::Plain(group) = unit else { panic!("{what}: a wide unit") };
                    Dag::with_tiled_reuse(group.nodes.clone(), &[backing, sram], &group.reuse).unwrap_or_else(|e| panic!("{what}: {e:?}"));
                    nodes += group.nodes.len();
                }
                counts.push(nodes);
            }
            for wide in [false, true] {
                for &sub_rows in widths {
                    let key = PrefillProgramKey {
                        full_only: false,
                        lane: 0,
                        sub_rows,
                        border_row_offset: 0,
                        ctx_bucket,
                        state_parity: 0,
                        conv_slot_in: 0,
                        want_all_hidden: last && sub_rows == 1024,
                        want_last_row_head: last,
                        expert_class: ExpertClass::Reading,
                    };
                    let what = format!("{cards} cards, stage {}, wide {wide}, {sub_rows} rows", stage.rank);
                    let planned = plan_cached_stage_prefill(
                        &launcher, &spec, &arena, backing, Some(sram), &bound, gdp_geom, dsa_geom, &dense_cfgs,
                        &moe_cfgs, &gdp_map, &sp_map, key, wide, options, |_| Ok(()),
                    )
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let mut nodes = 0;
                    let mut pages = 0usize;
                    for (di, dag) in planned.dags.iter().enumerate() {
                        if matches!(dag.kind, PrefillDagKind::Compute | PrefillDagKind::AttentionWave) {
                            let wired = Dag::with_tiled_reuse(dag.nodes.clone(), &[backing, sram], &dag.reuse)
                                .unwrap_or_else(|e| panic!("{what}, dag {di}: {e:?}"));
                            if ctx_bucket <= 131_072 {
                                let pages = Dag::tiled_window_pages(&wired, &dag.reuse, STOCK_COMPLETION_DEPTH)
                                    .unwrap_or_else(|e| panic!("{what} pages: {e:?}"));
                                assert!(pages < STOCK_SHARED_PAGES, "{what}: {pages} pages");
                            }
                            if options.mask_tail && wide && sub_rows == 1024 {
                                pages += Dag::tiled_window_pages(&wired, &dag.reuse, 128).unwrap();
                            }
                            nodes += dag.nodes.len();
                        }
                    }
                    if options.mask_tail && wide && sub_rows == 1024 {
                        // Budget three trunk entries at the 32K cost. All three use the same expert programs.
                        let experts = moe_cfgs.len() * expert_pages;
                        let pool = (g2cf_exec::runtime::dag::MAX_STOCK_SHARED_BYTES / 4096) as usize;
                        let guard = crate::engine::nemochonk::cards::decode_cache::MIN_FREE_CMD_PAGES_FOR_COMPILE;
                        eprintln!("{what}, ctx {ctx_bucket}, caches {caches:?}: {pages} prefill + {experts} expert pages");
                        assert!(pages > 0 && experts > 0 && 3 * pages + experts + guard < pool, "{what}");
                    }
                    counts.push(nodes);
                }
            }
        }
    }
    counts
}

#[test]
fn prompt_tiles_and_steps_bind_on_nano_and_flash_in_every_fp8_format() {
    let bf16 = tiles(|_| StageFormats::BF16);
    let of = |dense: Option<&'static str>, mixers: Option<&'static str>| {
        tiles(move |spec| StageFormats::resolve(spec, FormatVars { dense, mixers, ..FormatVars::default() }).unwrap())
    };
    // An FP8 product has a cast of its input and scales for its result. The launch of the write before
    // it or after it takes them along where it can: prompt tiles have at least as many nodes as BF16,
    // while unified writing steps fuse an FP8 dense block's exit write with the next block's read
    // (BF16 dense writes at once, saving up to one launch per dense block on the stage). Two formats
    // never add more than one by one, and may add less than one alone: only a scaled write of an FP8
    // dense or shared expert can leave FP8 rows for the mixer after it.
    let dense = of(Some("fp8"), None);
    let mixers = of(None, Some("fp8"));
    let both = of(Some("fp8"), Some("fp8"));
    assert_eq!([dense.len(), mixers.len(), both.len()], [bf16.len(); 3]);
    for i in 0..bf16.len() {
        let [d, m, b] = [&dense, &mixers, &both].map(|f| f[i] as isize - bf16[i] as isize);
        let min_d = if i % 6 < 2 { -4 } else { 0 };
        assert!(d >= min_d && m > 0 && b <= d + m, "program {i}: {d} {m} {b}");
    }
}

/// The widths `GAUDIUM_NEMO_PREFILL_BUCKETS=1` cuts a prompt's tail into, in the formats of
/// `--precision fp8` with FP8 caches, long enough for the split scan, in both orders of the waves.
#[test]
fn every_tail_width_binds_with_fp8_mixers_fp8_caches_and_the_split_scan() {
    let formats = |spec: &NemoChonkSpec| {
        StageFormats::resolve(spec, FormatVars { dense: Some("fp8"), mixers: Some("fp8"), ..FormatVars::default() }).unwrap()
    };
    let [listed, timed] = [WaveOrder::Listed, WaveOrder::Time].map(|wave_order| {
        let options = PrefillOptions { split_scan: true, wave_order, ..Default::default() };
        tiles_with(formats, options, FP8_CACHES, 131_072, &CANONICAL_WIDE_PREFILL_BUCKETS)
    });
    // One step of 1 row and one of 4, then every width on both expert paths, in each of five stages.
    assert_eq!(listed.len(), 5 * (2 + 2 * CANONICAL_WIDE_PREFILL_BUCKETS.len()));
    assert_eq!(listed, timed, "an order adds no step");
}

/// `GAUDIUM_NEMO_FULL_FP8=1`, alone and with blocks 0, 3, 20 and 39 left in BF16.
#[test]
fn prompt_tiles_and_steps_bind_with_every_projection_in_fp8() {
    let of = |mixers_bf16: Option<&'static str>| {
        move |spec: &NemoChonkSpec| {
            StageFormats::resolve(spec, FormatVars { full_fp8: Some("1"), draft_head: Some("full-fp8"), mixers_bf16, ..FormatVars::default() }).unwrap()
        }
    };
    let bf16 = tiles(|_| StageFormats::BF16);
    let [full, mixed] = [None, Some("0,3,20,39")].map(|kept| tiles(of(kept)));
    assert_eq!((bf16.len(), bf16.len()), (full.len(), mixed.len()));
    // Every stage has FP8 mixers in both, and a kept block has fewer steps than an FP8 one.
    for i in 0..bf16.len() {
        assert!(bf16[i] < mixed[i] && mixed[i] <= full[i], "program {i}: {} {} {}", bf16[i], mixed[i], full[i]);
    }
    assert!(mixed.iter().zip(&full).any(|(m, f)| m < f), "{mixed:?} {full:?}");
    // The longest context (131,072 keys on one card), as listed and with the split scan in the
    // order of the waves.
    let waves = PrefillOptions { split_scan: true, wave_order: WaveOrder::Time, ..Default::default() };
    for options in [PrefillOptions::default(), waves] {
        let long = tiles_with(of(None), options, None, 1_048_576, &[64, 1024]);
        assert_eq!(long.len(), full.len());
    }
}

/// What a prompt tile hands from launch to launch leaves the V2 experts the scratch they need: every
/// block on the wide path opens its schedule over the memory the plan gives it, with slots of 32 and
/// of 64 rows, in every format and for every tile a load may ask for.
#[test]
fn a_prompt_tile_leaves_the_v2_experts_their_scratch_in_every_format() {
    let n2_auth = host_table(&DEFS, None).unwrap();
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES).unwrap().backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES).unwrap().backing();
    let sram = Arena::sram(SRAM_BYTES - SCAL_BARRIER_BYTES).unwrap().backing();
    let dsa_sram = sram.subspan(0, DSA_SRAM_ARENA_BYTES).unwrap();
    // (a schedule is sized by the shapes of its experts, never by what their weights hold)
    let any = Arena::hbm(0x1001_60c0_0000_0000, 1 << 30).unwrap().persistent(64 << 20, CACHE_LINE).unwrap();
    let cases = [
        FormatVars::default(),
        FormatVars { moe_v2: Some("1"), ..FormatVars::default() },
        FormatVars { fp8: Some("1"), draft_head: Some("full-fp8"), dense: Some("fp8"), ..FormatVars::default() },
        FormatVars { full_fp8: Some("1"), draft_head: Some("full-fp8"), ..FormatVars::default() },
        FormatVars { full_fp8: Some("1"), draft_head: Some("full-fp8"), mixers_bf16: Some("0,3,20,39"), ..FormatVars::default() },
    ];
    // (each height of the expert slots with the placement that was made for it, as a load does)
    for (spec, cards, max_ctx, slot_h) in [
        (nano_spec_for_tests(), 1usize, 131_072u64, 32u32),
        (nano_spec_for_tests(), 1, 131_072, 64),
        (flash_spec_for_tests(), 4, 270_336, 32),
        (flash_spec_for_tests(), 4, 270_336, 64),
    ] {
        for (case, (tile_rows, widths)) in
            (0..cases.len()).flat_map(|c| [(c, (1024u32, vec![64u32, 512, 992, 1024])), (c, (4096, vec![1024, 2048, 4096]))])
        {
            let formats = StageFormats::resolve(&spec, cases[case]).unwrap();
            // (a load whose every product runs in BF16 reads its wide tiles through its own programs, never through V2)
            if formats.checked_tiles(tile_rows) {
                continue;
            }
            let budgets: Vec<CardBudget> =
                (0..cards).map(|i| CardBudget::test_hl225(PciAddr::parse(&format!("0000:1{i}:00.0")).unwrap())).collect();
            let state = spec.default_state_opts(max_ctx, 1);
            let opts = SpecPlacementOpts {
                state,
                max_step_rows: 4,
                tile_rows,
                prefix_slots: 0,
                include_vision: false,
                include_mtp: true,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: 2,
            };
            let request = PlacementRequest::from_spec_with_tiles(
                &spec, opts, budgets, &formats, TileOptions { slot_h, ..Default::default() },
            ).unwrap();
            let placement = plan_placement(&request).unwrap();
            let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
            let dsa_geom = DsaGeometry::from_spec(&spec, &spec.dsa, state.kv_format, state.indexer_format).unwrap();
            for stage in &placement.stages {
                let arena = StageArenaPlan::plan_with_formats(&spec, &placement, stage, state, tile_rows, 2, 4, &formats).unwrap();
                let backing = Arena::hbm(0x1001_6008_0000_0000, arena.total_hbm_bytes).unwrap().backing();
                let StageMaps { dense_cfgs, moe_cfgs, gdp_map, sp_map } = StageMaps::of(&spec, &arena);
                let lane = arena.lane_state.lane_span(arena.state_arena.bind(backing).unwrap(), 0).unwrap();
                let bound = arena.lane_state.bind_lane(lane).unwrap();
                let all = [backing, dsa_sram, n2_code, n3_code];
                let launcher = HostPinnedLauncher {
                    n2: HostLauncher { buffers: &all, code_base: n2_code, auth: &n2_auth },
                    bufs: &all,
                    n3_code,
                };
                let last = stage.rank + 1 == cards;
                for &sub_rows in &widths {
                    let what = format!("{cards} cards, case {case}, stage {}, {sub_rows} of {tile_rows} rows", stage.rank);
                    let key = PrefillProgramKey {
                        full_only: false,
                        lane: 0,
                        sub_rows,
                        border_row_offset: 0,
                        ctx_bucket: 8_192,
                        state_parity: 0,
                        conv_slot_in: 0,
                        want_all_hidden: last && sub_rows == tile_rows,
                        want_last_row_head: last,
                        expert_class: ExpertClass::Reading,
                    };
                    let planned = plan_cached_stage_prefill(
                        &launcher, &spec, &arena, backing, Some(dsa_sram), &bound, gdp_geom, dsa_geom, &dense_cfgs,
                        &moe_cfgs, &gdp_map, &sp_map, key, true, PrefillOptions::default(), |_| Ok(()),
                    )
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let mut opened = 0;
                    for dag in &planned.dags {
                        let PrefillDagKind::WideMoe(wm) = dag.kind else { continue };
                        let cfg = &moe_cfgs[&wm.block_idx];
                        let options = WideMoeOptions {
                            storage: BankStorage::SramBDoubleBuffer { sram_arena: sram },
                            scales_normal: [true, true],
                        };
                        let v2 = WideMoeBackend::V2Fp8(v2_over(cfg, any));
                        WideMoeSchedule::for_reading_with_slot_h(cfg, wm.work_base, None, sub_rows, options, v2, slot_h)
                            .unwrap_or_else(|e| panic!("{what}, block {}, slots of {slot_h}: {e}", wm.block_idx));
                        opened += 1;
                    }
                    assert!(opened > 0, "{what}: no wide block");
                }
            }
        }
    }
}

/// The V2 weights of an experts' block with nothing pruned, every table over `any`.
fn v2_over(cfg: &MoeBlockConfig, any: Span) -> V2Fp8WeightSpans {
    let w1_tiles = cfg.expert_hidden_dim / 256 * cfg.num_experts;
    let w2_pairs = cfg.expert_hidden_dim / 2 * cfg.num_experts;
    V2Fp8WeightSpans {
        d_exp_live: cfg.expert_hidden_dim,
        w1_total_tiles: w1_tiles,
        w1_tiles_lo: w1_tiles / 2,
        w1_tiles_hi: w1_tiles - w1_tiles / 2,
        w2_pairs_lo: w2_pairs / 2,
        w2_pairs_hi: w2_pairs - w2_pairs / 2,
        w2_ovf_entries: 1,
        has_ovf: false,
        matrices: V2Matrices::Packed {
            w1_codes_lo: any,
            w1_codes_hi: any,
            w1_dshifts: any,
            w2_codes_lo: any,
            w2_codes_hi: any,
            w2_dshifts: any,
            w2_blk_meta: any,
        },
        w1_r1_scale: any,
        w2_r2_scale: any,
        w2_ovf_idx: any,
        w2_ovf_meta: any,
        w2_ovf_w: any,
        exp_meta: any,
    }
}

/// The target's head in FP8 on top of `GAUDIUM_NEMO_FULL_FP8=1`, at 8,192 keys and at the longest context.
#[test]
fn prompt_tiles_and_steps_bind_with_the_target_head_in_fp8() {
    let formats = |spec: &NemoChonkSpec| {
        StageFormats::resolve(spec, FormatVars { full_fp8: Some("1"), draft_head: Some("full-fp8"), target_head: Some("fp8"), ..FormatVars::default() }).unwrap()
    };
    let short = tiles(formats);
    let long = tiles_with(formats, PrefillOptions::default(), None, 1_048_576, &[64, 1024]);
    assert_eq!(long.len(), short.len());
}
#[test]
fn masked_prefill_nano_flash_binds_both_precisions() {
    let opts = PrefillOptions { mask_tail: true, ..Default::default() };
    let fp8 = FormatVars { dense: Some("fp8"), mixers: Some("fp8"), ..FormatVars::default() };
    let full = FormatVars { full_fp8: Some("1"), draft_head: Some("full-fp8"), target_head: Some("fp8"), ..FormatVars::default() };
    // One padded program (the widest below a larger tile is never padded).
    let padded: Vec<u32> = CANONICAL_WIDE_PREFILL_BUCKETS.into_iter().filter(|&w| w <= 1024).collect();
    for vars in [FormatVars::default(), fp8, full] {
        let formats = |spec: &NemoChonkSpec| StageFormats::resolve(spec, vars).unwrap();
        for caches in [
            None, // Checkpoint default, BF16 KV with FP8 indexer.
            Some((KvCacheFormat::Bf16, IndexerCacheFormat::Bf16)),
            FP8_CACHES,
            Some((KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Bf16)),
        ] {
            let widths: &[u32] = match caches {
                None | Some((KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Bf16)) => &[1024],
                _ => &padded,
            };
            let bound = tiles_with(formats, opts, caches, 32_768, widths);
            assert_eq!(bound.len(), 5 * (2 + 2 * widths.len()));
        }
    }
}
