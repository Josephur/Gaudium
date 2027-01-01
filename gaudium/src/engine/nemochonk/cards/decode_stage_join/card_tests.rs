//! Tests of the writing program of a whole stage in its formats and cuts.

use super::layout::cached_moe_schedule;
use super::tests::{
    check_bf16_batches, check_issue_order, HostPinnedLauncher, STOCK_COMPLETION_DEPTH,
    STOCK_SHARED_PAGES,
};
use super::*;
use crate::engine::direct_abi::{host_table, TableTexts};
use crate::engine::direct_experts::routes::Routes;
use crate::engine::nemochonk::cards::decode_cache::{
    DecodeProgramKey, ExpertClass, StageDecodeUnit,
};
use crate::engine::nemochonk::cards::pci::PciAddr;
use crate::engine::nemochonk::cards::placement::{
    plan_placement, CardBudget, PlacementRequest, SpecPlacementOpts,
};
use crate::engine::nemochonk::cards::stage_loader::{
    FfnWeightsPlan, FormatVars, MixerWeightsPlan, StageArenaPlan, StageFormats,
};
use crate::engine::nemochonk::experts::dense::DenseFfnConfig;
use crate::engine::nemochonk::experts::direct_kernels::{HostLauncher, DEFS};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::{DensePrecision, V2Fp8WeightSpans};
use crate::engine::nemochonk::experts::wide::{
    BankStorage, WideMoeBackend, WideMoeOptions, EXPERT_SRAM_ARENA_BYTES,
};
use crate::engine::nemochonk::recurrent::GdpGeometry;
use crate::engine::nemochonk::sparse::DsaGeometry;
use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
use crate::engine::nemochonk::spec::{FfnSpec, NemoChonkSpec};
use g2cf_exec::{
    arena::{Arena, CACHE_LINE},
    packets::dag::Dag,
    tpc::KERNEL_BYTES,
};
use g2cf_proto::mem_map::SRAM_SIZE;
use std::collections::BTreeMap;

/// Proves that EVERY stage of 4-card Flash (T=1,2,3,4,5,8 -> literally 1 PreparedDag/stage
/// including Final Head!) and 1-card Nano (T=1,2,3,4 -> 1 PreparedDag for the entire 40-block
/// model; T=5,8 -> 1–2 PreparedDags) plus T=16,64 passes `Dag::with_tiled_reuse` and
/// `Dag::tiled_window_pages` across short and 1M contexts with V2 FP8-143 SRAM-B experts and
/// R1 #11 fused wide-residual boundaries.
#[test]
fn unified_v2_stage_writing_collapses_flash_and_nano_to_one_dag_per_stage() {
    check_unified_v2(&StageFormats::BF16, false);
}

/// The same with the dense blocks and the shared experts in FP8, the load `GAUDIUM_NEMO_FP8=1
/// GAUDIUM_NEMO_DENSE=fp8` asks for: a stage is still one program.
#[test]
fn unified_v2_stage_writing_is_one_dag_per_stage_with_fp8_dense_blocks_too() {
    let fp8 = |spec: &NemoChonkSpec| {
        StageFormats::resolve(spec, FormatVars { fp8: Some("1"), draft_head: Some("full-fp8"), dense: Some("fp8"), ..FormatVars::default() }).unwrap()
    };
    assert_eq!(fp8(&flash_spec_for_tests()), fp8(&nano_spec_for_tests()));
    check_unified_v2(&fp8(&flash_spec_for_tests()), false);
}

/// The same formats under the cut `GAUDIUM_NEMO_STAGE_BALANCE=decode` asks for, which leaves the
/// last card seven blocks beside the head and the drafter: a stage is one program there too.
#[test]
fn unified_v2_stage_writing_is_one_dag_per_stage_under_the_decode_cut() {
    let spec = flash_spec_for_tests();
    let vars = FormatVars { fp8: Some("1"), draft_head: Some("full-fp8"), dense: Some("fp8"), mixers: Some("fp8"), stage_balance: Some("decode"), ..FormatVars::default() };
    check_unified_v2(&StageFormats::resolve(&spec, vars).unwrap(), false);
}

/// The same with `GAUDIUM_NEMO_FULL_FP8=1` (all trunk mixers, MoE latent projections, dense FFN,
/// shared experts, V2 experts, and FP8 draft head): every Flash stage (T=1..=8, 512..1M) and
/// Nano (T=1..=4, 512..128K) remains ONE single `PreparedDag` per stage.
#[test]
fn unified_v2_stage_writing_is_one_dag_per_stage_with_full_fp8_projections() {
    let full = |spec: &NemoChonkSpec| {
        StageFormats::resolve(spec, FormatVars { full_fp8: Some("1"), draft_head: Some("full-fp8"), ..FormatVars::default() }).unwrap()
    };
    assert_eq!(full(&flash_spec_for_tests()), full(&nano_spec_for_tests()));
    check_unified_v2(&full(&flash_spec_for_tests()), false);
}

/// `GAUDIUM_NEMO_FULL_FP8=1` with `GAUDIUM_NEMO_MIXERS_BF16=0,3,20,39` keeps those four blocks'
/// mixers in BF16 alongside FP8 blocks inside the same 1-DAG stage.
#[test]
fn unified_v2_stage_writing_binds_with_full_fp8_and_mixers_bf16_escape_hatch() {
    let mixed = StageFormats::resolve(
        &flash_spec_for_tests(),
        FormatVars {
            full_fp8: Some("1"),
            draft_head: Some("full-fp8"),
            mixers_bf16: Some("0,3,20,39"),
            ..FormatVars::default()
        },
    )
    .unwrap();
    check_unified_v2(&mixed, false);
}

/// Full Stage 3 FP8 optimization (`GAUDIUM_NEMO_FULL_FP8=1 GAUDIUM_NEMO_DRAFTER_LAYERS=fp8
/// GAUDIUM_NEMO_TARGET_HEAD=fp8`): every Flash stage (`T = 1..=8`, `512..1M`) remains ONE single
/// `PreparedDag` including the FP8 target LM head + `direct_row_list` `HeadPickKind::Bf16ListsOnly`,
/// and `T = 16, 64` + Nano (`T = 1..=64`, `512..128K`) pass `with_tiled_reuse` and `check_issue_order`.
#[test]
fn unified_v2_stage_writing_is_one_dag_per_stage_with_full_fp8_and_fp8_target_head() {
    let s3 = |spec: &NemoChonkSpec| {
        StageFormats::resolve(
            spec,
            FormatVars {
                full_fp8: Some("1"),
                draft_head: Some("full-fp8"),
                drafter_layers: Some("fp8"),
                target_head: Some("fp8"),
                ..FormatVars::default()
            },
        )
        .unwrap()
    };
    assert_eq!(s3(&flash_spec_for_tests()), s3(&nano_spec_for_tests()));
    check_unified_v2(&s3(&flash_spec_for_tests()), false);
}

/// With `GAUDIUM_NEMO_MOE_SRAM=1` every step keeps its launches, their order and its command pages.
#[test]
fn moe_sram_unified_v2_keeps_the_steps_and_pages_of_a_decode() {
    let fp8 = FormatVars { fp8: Some("1"), draft_head: Some("full-fp8"), dense: Some("fp8"), ..FormatVars::default() };
    check_unified_v2(&StageFormats::BF16, true);
    check_unified_v2(&StageFormats::resolve(&flash_spec_for_tests(), fp8).unwrap(), true);
}

fn check_unified_v2(formats: &StageFormats, moe: bool) {
    let dir = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from);
    let texts = dir.as_ref().map(|d| TableTexts::load(&DEFS, d).expect("load real kernels"));
    let n2_auth = host_table(&DEFS, texts.as_ref()).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_arena = Arena::sram(SRAM_SIZE)
        .unwrap()
        .backing()
        .subspan(0, EXPERT_SRAM_ARENA_BYTES)
        .unwrap();

    let extra = Arena::sram(SRAM_SIZE).unwrap().backing()
        .subspan(EXPERT_SRAM_ARENA_BYTES, SRAM_SIZE - EXPERT_SRAM_ARENA_BYTES).unwrap();
    for (label, spec, n_cards, max_ctx) in [
        ("Flash", flash_spec_for_tests(), 4usize, 1_048_576u64),
        ("Nano", nano_spec_for_tests(), 1usize, 131_072u64),
    ] {
        let budgets: Vec<CardBudget> = (0..n_cards)
            .map(|r| {
                let pci = PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap();
                CardBudget::from_dram_bytes(pci, 96 << 30, false)
            })
            .collect();
        let state_opts = spec.default_state_opts(max_ctx, 1);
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
            formats,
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
            let mut arena =
                StageArenaPlan::plan_with_formats(&spec, &placement, stage, state_opts, 1024, 2, 4, formats).unwrap();
            let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes)
                .unwrap()
                .backing();
            let mut v2_arena = Arena::hbm(0x1001_6080_0000_0000 + (88 << 30), 40 << 30).unwrap();
            let data_bufs = [backing, v2_arena.backing(), sram_arena, extra];
            let launch_bufs = [backing, v2_arena.backing(), sram_arena, extra, n2_code, n3_code];
            let launcher = HostPinnedLauncher {
                n2: HostLauncher {
                    buffers: &launch_bufs,
                    code_base: n2_code,
                    auth: &n2_auth,
                },
                bufs: &launch_bufs,
                n3_code,
            };
            let state_span = arena.state_arena.bind(backing).unwrap();
            let lane0 = arena.lane_state.lane_span(state_span, 0).unwrap();
            let bound = arena.lane_state.bind_lane(lane0).unwrap();

            let mut dense_cfgs = BTreeMap::new();
            let mut moe_cfgs = BTreeMap::new();
            let mut v2_weights = BTreeMap::new();
            let mut v2_by_live: BTreeMap<u32, V2Fp8WeightSpans> = BTreeMap::new();
            let mut gdp_map = BTreeMap::new();
            let mut sp_map = BTreeMap::new();
            let (mut gi, mut si) = (0usize, 0usize);
            // Exercise a measured mixed-width stage and the full-width later stages.
            let live_cycle: &[u32] = if moe && n_cards == 4 && stage.rank == 0 {
                &[5376, 6656, 7168, 5888, 7168, 2560, 7168, 6144, 7168]
            } else if moe {
                &[spec.moe.expert_hidden_dim as u32]
            } else if label == "Flash" {
                &[5120, 2304, 2816, 4096, 5120, 6144, 7168]
            } else {
                &[3584, 4096]
            };
            let mut moe_ord = 0usize;
            for bp in &arena.blocks {
                match &bp.mixer {
                    MixerWeightsPlan::Gdp(_) => {
                        gdp_map.insert(bp.block_idx, gi);
                        gi += 1;
                    }
                    MixerWeightsPlan::SparseMqa(_) => {
                        sp_map.insert(bp.block_idx, si);
                        si += 1;
                    }
                }
                let bspec = &spec.blocks[bp.block_idx];
                match (&bp.ffn_slice, &bp.ffn, &bspec.ffn) {
                    (Some(_), FfnWeightsPlan::Dense(_), Some(FfnSpec::Dense(_))) => {
                        dense_cfgs.insert(
                            bp.block_idx,
                            DenseFfnConfig::from_block_with_precision(&spec, bspec, formats.dense).unwrap(),
                        );
                    }
                    (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp), Some(FfnSpec::ShortcutMoe(_))) => {
                        let cfg = MoeBlockConfig::from_block_with_precisions(
                            &spec,
                            bspec,
                            formats.dense,
                            formats.moe_latent,
                        )
                        .unwrap();
                        let mw = mp.bind(fsl.bind(backing).unwrap()).unwrap();
                        let d_exp_live = live_cycle[moe_ord % live_cycle.len()];
                        moe_ord += 1;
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
                                d_exp_live,
                                w1_total_tiles: w1_tot,
                                w1_tiles_lo: w1_lo,
                                w1_tiles_hi: w1_hi,
                                w2_pairs_lo: w2_p_lo,
                                w2_pairs_hi: w2_p_hi,
                                w2_ovf_entries: 1,
                                has_ovf: false,
                                matrices: crate::engine::nemochonk::experts::weights::V2Matrices::Packed {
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
                        v2_weights.insert(bp.block_idx, (mw, v2s));
                        moe_cfgs.insert(bp.block_idx, cfg);
                    }
                    _ => {}
                }
            }

            let buckets: &[u32] = if moe { &[512, 8192] } else if max_ctx >= 1_048_576 {
                &[512, 8_192, 131_072, 1_048_576]
            } else {
                &[512, 8_192, 131_072]
            };
            let widths: &[u32] = if moe { &[1, 4, 8] } else { &[1, 2, 3, 4, 5, 8, 16, 64] };
            let modes: &[bool] = if moe { &[false, true] } else { &[false] };
            for &rows in widths {
                let mut plain = None;
                for (&bucket, &on_chip) in buckets.iter().flat_map(|b| modes.iter().map(move |m| (b, m))) {
                    arena.moe_sram = on_chip;
                    arena.moe_extra = on_chip.then_some(extra);
                    // Exercise 1M at T=1,4,8 and 8K at all widths including T=16,64.
                    if rows > 8 && bucket != 8_192 {
                        continue;
                    }
                    if (rows == 2 || rows == 3) && bucket != 8_192 {
                        continue;
                    }
                    let key = DecodeProgramKey {
                        lane: 0,
                        sub_rows: rows,
                        border_row_offset: 0,
                        ctx_bucket: bucket,
                        want_all_logits: stage.rank + 1 == n_cards,
                        expert_class: ExpertClass::Writing,
                    };
                    let planned = plan_unified_stage_writing(
                        &launcher,
                        &spec,
                        &arena,
                        backing,
                        Some(sram_arena),
                        &bound,
                        gdp_geom,
                        dsa_geom,
                        &dense_cfgs,
                        &moe_cfgs,
                        &v2_weights,
                        &gdp_map,
                        &sp_map,
                        key,
                        true,
                        None,
                        |_| Ok(()),
                    )
                    .unwrap_or_else(|e| panic!("{label} s{} T={rows} ctx={bucket}: {e}", stage.rank));

                    let plain_dags = planned
                        .units
                        .iter()
                        .filter(|u| matches!(u, StageDecodeUnit::Plain(_)))
                        .count();
                    let wide_units = planned.units.len() - plain_dags;
                    if label == "Flash" && rows <= 8 {
                        assert_eq!(
                            planned.units.len(),
                            1,
                            "Flash s{} T={rows} ctx={bucket}: expected 1 single PreparedDag, got {} units + {} head",
                            stage.rank,
                            planned.units.len(),
                            planned.head_chunks.len()
                        );
                        assert_eq!(planned.head_chunks.len(), 0);
                        assert_eq!(wide_units, 0);
                    }
                    if label == "Nano" && rows <= 4 {
                        // All 40 blocks of Nano are one program for 1 to 4 rows. With FP8 mixers a
                        // step has a few hundred casts and scaled writes more, and one of 4 rows no
                        // longer fits `MAX_JOINED_STAGE_NODES` with its head: two programs.
                        let fp8_mixers = formats.recurrent_mixers == DensePrecision::Fp8;
                        let max_programs = if fp8_mixers && rows == 4 { 2 } else { 1 };
                        let programs = planned.units.len() + planned.head_chunks.len();
                        assert!(
                            planned.units.len() >= 1 && programs <= max_programs,
                            "Nano T={rows} ctx={bucket}: expected <= {max_programs} PreparedDag(s), got {} units + {} head",
                            planned.units.len(),
                            planned.head_chunks.len()
                        );
                    }

                    let mut shape = Vec::new();
                    let mut resident = 0u64;
                    let mut total_pages = 0usize;
                    let mut total_nodes = 0usize;
                    let (mut timed_pages, mut moved) = (0usize, 0usize);
                    for (gidx, unit) in planned.units.iter().enumerate() {
                        if let StageDecodeUnit::Plain(grp) = unit {
                            total_nodes += grp.nodes.len();
                            if moe {
                                use crate::engine::nemochonk::experts::activation;
                                shape.push(activation::topology(&grp.nodes));
                                resident += activation::on_chip(&grp.nodes, sram_arena) + activation::on_chip(&grp.nodes, extra);
                            }
                            let wired = Dag::with_tiled_reuse(
                                grp.nodes.clone(),
                                &data_bufs,
                                &grp.reuse,
                            )
                            .unwrap_or_else(|e| {
                                panic!(
                                    "{label} s{} g{gidx} T={rows} ctx={bucket} with_tiled_reuse: {e:?}",
                                    stage.rank
                                )
                            });
                            let pages = Dag::tiled_window_pages(
                                &wired,
                                &grp.reuse,
                                STOCK_COMPLETION_DEPTH,
                            )
                            .unwrap_or_else(|e| {
                                panic!(
                                    "{label} s{} g{gidx} T={rows} ctx={bucket} tiled_window_pages: {e:?}",
                                    stage.rank
                                )
                            });
                            total_pages += pages;
                            let (timed, n) = check_issue_order(&wired, &data_bufs, &grp.reuse);
                            if moe {
                                use crate::engine::nemochonk::experts::activation;
                                shape.push(activation::topology(&wired));
                                shape.push(activation::topology(&timed));
                            }
                            timed_pages += Dag::tiled_window_pages(&timed, &grp.reuse, STOCK_COMPLETION_DEPTH).unwrap();
                            moved += n;
                        }
                    }
                    // At 64 rows the experts are programs of their own and what is left are chains.
                    assert!(moved > 0 || rows == 64, "{label} s{} T={rows} ctx={bucket}: time order moved nothing", stage.rank);
                    assert!(timed_pages < STOCK_SHARED_PAGES / 2, "{label} s{} T={rows}: {timed_pages} pages", stage.rank);
                    if moe {
                        match plain.take() {
                            None => plain = Some((total_pages, resident, shape)),
                            Some((pages, before, old_shape)) => {
                                assert!(on_chip && total_pages <= pages, "{label} s{} T={rows} ctx={bucket} {pages}->{total_pages}", stage.rank);
                                assert_eq!(shape, old_shape);
                                assert!(rows > 4 || resident > before);
                                eprintln!("[moe_sram {label} s{}] T={rows} ctx={bucket}: {} bytes moved, pages {pages}->{total_pages}", stage.rank, 2 * (resident - before));
                            }
                        }
                    } else if bucket == 8_192 {
                        eprintln!(
                            "[unified {label} s{}] T={rows:2} ctx={bucket:7}: dags={} (wide={wide_units} head={}) nodes={total_nodes:4} pages={total_pages:4} timed: pages={timed_pages:4} moved={moved:4}",
                            stage.rank,
                            plain_dags + planned.head_chunks.len(),
                            planned.head_chunks.len(),
                        );
                    }
                    assert!(
                        total_pages < STOCK_SHARED_PAGES / 2,
                        "{label} s{} T={rows} ctx={bucket}: pages {total_pages} too large",
                        stage.rank
                    );
                }
            }
        }
    }
}

/// Card proof on 1-card Nano-95B (`ig-nemo1`): verifies 0 differing bits (logits, hidden,
/// argmax, and drafted rollback) across `T = 4, 3, 1, 2, 5, 8, 16, 64` vs uncached `T = 1`
/// sequential reference, and measures `dags`, `prep_ms`, and steady `run_ms` per width.
#[test]
#[ignore = "needs a NemoChonk card"]
fn card_unified_writing_exact_and_speed_nano() {
    use crate::engine::{
        direct_vit::card_tests::path,
        nemochonk::{
            block::LaneStepSlice,
            cards::{direct_stage::DirectStageBackend, worker::CardStageBackend},
            spec::KvCacheFormat,
        },
    };
    use crate::live_report::LiveReporter;

    let model_dir = path("GAUDIUM_MODEL");
    let kernels_dir = path("GAUDIUM_KERNELS");
    let h6_path = path("GAUDIUM_H6");
    let h6_bytes = std::fs::read(&h6_path).expect("read GAUDIUM_H6");
    let spec = NemoChonkSpec::from_dir(&model_dir).expect("load Nano spec");
    let pci = std::env::var("GAUDIUM_PCI")
        .ok()
        .and_then(|s| PciAddr::parse(&s).ok())
        .unwrap_or(PciAddr { domain: 0, bus: 0, device: 0, function: 0 });
    let card = CardBudget::from_dram_bytes(pci, 96 << 30, false);

    let max_ctx = 32_768u64;
    let mut state_opts = spec.default_state_opts(max_ctx, 1);
    state_opts.kv_format = KvCacheFormat::Bf16;
    let req = PlacementRequest::from_spec(
        &spec,
        SpecPlacementOpts {
            state: state_opts,
            max_step_rows: 4,
            tile_rows: 1024,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: false,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 1,
        },
        vec![card],
    )
    .unwrap();
    let plan = plan_placement(&req).unwrap();
    let stage = &plan.stages[0];
    let arena = StageArenaPlan::plan(&spec, &plan, stage, state_opts, 1024, 2, 4).unwrap();
    let live = LiveReporter::for_active_device(&model_dir);
    let (mut backend, _shared, _rep) =
        DirectStageBackend::open(spec, arena, &model_dir, &kernels_dir, &h6_bytes, None, live)
            .unwrap();

    let make_toks = |n: usize, seed: u32| -> Vec<i32> {
        let mut s = seed;
        (0..n)
            .map(|i| {
                if i == 0 {
                    1
                } else {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    10 + ((s >> 16) % 30_000) as i32
                }
            })
            .collect()
    };

    // Build 64-token ground-truth logits & argmax via uncached T=1 step-by-step.
    let toks64 = make_toks(64, 0x2468_1357);
    backend.set_decode_cache(false);
    backend.reset_lane(0).unwrap();
    let mut ref_argmax = Vec::with_capacity(64);
    let mut ref_logits: Vec<Vec<u32>> = Vec::with_capacity(64);
    let mut ref_hidden: Vec<Vec<u16>> = Vec::with_capacity(64);
    let mut uncached_t1_dags = 0u32;
    let mut uncached_t1_run_ms = 0.0f64;
    for (i, &tok) in toks64.iter().enumerate() {
        backend.reset_step_profile();
        let o = backend
            .exec_lane_rows(
                0,
                i as u64,
                1,
                &[tok],
                0,
                false,
                true,
                false,
                false,
                ExpertClass::Writing,
                None,
            )
            .unwrap();
        if i == 0 {
            let p = backend.step_profile();
            uncached_t1_dags = p.dag_count;
            uncached_t1_run_ms = p.run_us / 1e3;
        }
        ref_argmax.push(o.argmax_tokens[0]);
        ref_logits.push(o.logits_f32.iter().map(|x| x.to_bits()).collect());
        ref_hidden.push(o.last_hidden_bf16);
    }
    eprintln!(
        "[UNIFIED NANO REF] uncached T=1: dags={uncached_t1_dags} run={uncached_t1_run_ms:.2}ms"
    );

    let vocab = ref_logits[0].len();
    let dim = ref_hidden[0].len();
    backend.set_decode_cache(true);

    // Verify bit-exactness (0 differing bits!) + steady-state timing for every width.
    for &w in &[4u32, 3, 1, 2, 5, 8, 16, 64] {
        backend.reset_lane(0).unwrap();
        backend.reset_step_profile();
        let o = backend
            .exec_lane_rows(
                0,
                0,
                w,
                &toks64[..w as usize],
                0,
                false,
                true,
                false,
                false,
                ExpertClass::Writing,
                None,
            )
            .unwrap();
        let p_first = backend.step_profile();

        let mut bit_diffs_logits = 0usize;
        let mut bit_diffs_hidden = 0usize;
        for r in 0..(w as usize) {
            assert_eq!(o.argmax_tokens[r], ref_argmax[r], "T={w} row {r} argmax mismatch");
            let got_row = &o.logits_f32[r * vocab..(r + 1) * vocab];
            for (a, &b) in got_row.iter().zip(ref_logits[r].iter()) {
                if a.to_bits() != b {
                    bit_diffs_logits += 1;
                }
            }
            let got_h = &o.last_hidden_bf16[r * dim..(r + 1) * dim];
            for (&a, &b) in got_h.iter().zip(ref_hidden[r].iter()) {
                if a != b {
                    bit_diffs_hidden += 1;
                }
            }
        }
        assert_eq!(bit_diffs_logits, 0, "T={w} logits had {bit_diffs_logits} bit diffs!");
        assert_eq!(bit_diffs_hidden, 0, "T={w} hidden had {bit_diffs_hidden} bit diffs!");

        // The worker can request only IDs. A multi-row blocked head must still
        // return the same winners as the uncached, single-row reference.
        backend.reset_lane(0).unwrap();
        let (ids, scores) = backend.exec_step_with_logits(
            &toks64[..w as usize],
            &[LaneStepSlice { lane: 0, start_pos: 0, row_count: w, row_offset: 0 }],
            false,
            false,
        ).unwrap();
        assert_eq!(ids, &ref_argmax[..w as usize], "T={w} greedy worker output");
        assert!(scores.is_empty());
        backend.reset_lane(0).unwrap();

        // Steady-state cached hit measurement (5 repeats, take median).
        let mut run_ms_samples = Vec::with_capacity(5);
        let mut hit_dags = 0u32;
        let mut hit_prep_ms = 0.0f64;
        for rep in 0..5u32 {
            let pos = u64::from(rep) * u64::from(w);
            backend.reset_step_profile();
            let _ = backend
                .exec_lane_rows(
                    0,
                    pos,
                    w,
                    &toks64[..w as usize],
                    0,
                    false,
                    true,
                    false,
                    false,
                    ExpertClass::Writing,
                    None,
                )
                .unwrap();
            let p = backend.step_profile();
            hit_dags = p.dag_count;
            hit_prep_ms = p.prepare_us / 1e3;
            run_ms_samples.push(p.run_us / 1e3);
        }
        run_ms_samples.sort_by(|a, b| a.total_cmp(b));
        let med_ms = run_ms_samples[2];
        assert_eq!(hit_prep_ms, 0.0, "T={w} hit had non-zero prep {hit_prep_ms:.3}ms");
        eprintln!(
            "[UNIFIED NANO] T={w:2}: dags={hit_dags:2} first_prep={:.2}ms hit_prep=0.00ms med_run={med_ms:.2}ms ({:.2}ms/tok) | 0 bit diffs (logits+hidden+argmax)",
            p_first.prepare_us / 1e3,
            med_ms / f64::from(w),
        );
    }

    // Exact drafted rollback proof: T=4 with snapshot -> accept 1 (rollback 3) -> verify pos 1
    // and pos 2..6 match ref_logits bit-for-bit!
    backend.reset_lane(0).unwrap();
    let (toks_rb, logits_rb) = backend
        .exec_step_with_logits(
            &toks64[..4],
            &[LaneStepSlice { lane: 0, start_pos: 0, row_count: 4, row_offset: 0 }],
            true,
            true,
        )
        .unwrap();
    assert_eq!(toks_rb[0], ref_argmax[0]);
    assert_eq!(
        logits_rb[..vocab].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref_logits[0],
        "rollback step row 0 logits diff"
    );
    backend.rollback_lane(0, 1).unwrap();
    let (toks_after, logits_after) = backend
        .exec_step_with_logits(
            &toks64[1..5],
            &[LaneStepSlice { lane: 0, start_pos: 1, row_count: 4, row_offset: 0 }],
            true,
            true,
        )
        .unwrap();
    for r in 0..4usize {
        assert_eq!(toks_after[r], ref_argmax[1 + r], "post-rollback row {r} argmax diff");
        let got = &logits_after[r * vocab..(r + 1) * vocab];
        for (a, &b) in got.iter().zip(ref_logits[1 + r].iter()) {
            assert_eq!(a.to_bits(), b, "post-rollback row {r} logits bit diff");
        }
    }
    eprintln!("[UNIFIED NANO ROLLBACK] T=4 -> accept 1 -> rollback 3 -> T=4: 0 bit diffs PASS!");

    backend.drain_and_close().unwrap();
}

/// Stage 1 candidate proof from ONE binary on the exact 4-card Flash served configuration
/// (`lanes=1`, `max_ctx=8192`, `max_step_rows=4`):
/// - Arm A (BF16 default, `v2_weights` empty): selects batched BF16 `for_batched_writing` ->
///   `[18, 19, 21, 17]` (`75` total) at `T=1`, `[27, 28, 31, 25]` (`111` total) at `T=2..=4`
///   (down from `[72, 73, 81, 65]` = `291` unbatched at `T=4`).
/// - Arm B (V2 opt-in, `v2_weights` populated): embeds all MoE blocks into `[1, 1, 1, 1]`
///   (`4` total, 1 program per stage) at `T=1..=4` using 23 MiB rotating SRAM-B banks and
///   never enters BF16-only extra-bank batching.
#[test]
fn stage1_candidate_proves_arm_schedule_selection_bf16_111_vs_v2_one_per_stage() {
    use crate::engine::direct_abi::TableTexts;
    use crate::engine::direct_experts::routes::{RouteUser, ROUTE_ARENA};

    let dir = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from);
    let texts = dir.as_ref().map(|d| TableTexts::load(&DEFS, d).unwrap());
    let n2_auth = host_table(&DEFS, texts.as_ref()).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES).unwrap().backing();
    let sram_arena = Arena::sram(48 << 20).unwrap().backing();

    let spec = flash_spec_for_tests();
    let budgets: Vec<CardBudget> = (0..4)
        .map(|r| {
            CardBudget::from_dram_bytes(
                PciAddr { domain: 0, bus: 0x10 + r as u8, device: 0, function: 0 },
                96 << 30,
                false,
            )
        })
        .collect();
    let state_opts = spec.default_state_opts(8_192, 1);
    let req = PlacementRequest::from_spec(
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

    let mut bf16_t1 = [0usize; 4];
    let mut bf16_t4_unbatched = [0usize; 4];
    let mut bf16_t4_batched = [0usize; 4];
    let mut v2_t1 = [0usize; 4];
    let mut v2_t4 = [0usize; 4];

    let live_cycle: &[u32] = &[5120, 2304, 2816, 4096, 5120, 6144, 7168];

    for stage in &placement.stages {
        let arena = StageArenaPlan::plan(&spec, &placement, stage, state_opts, 1024, 2, 4).unwrap();
        let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes)
            .unwrap()
            .backing();
        let mut v2_arena = Arena::hbm(0x1001_6080_0000_0000 + (88 << 30), 24 << 30).unwrap();
        let data_bufs = [backing, v2_arena.backing(), sram_arena];
        let launch_bufs = [backing, v2_arena.backing(), sram_arena, n2_code, n3_code];
        let launcher = HostPinnedLauncher {
            n2: HostLauncher { buffers: &launch_bufs, code_base: n2_code, auth: &n2_auth },
            bufs: &launch_bufs,
            n3_code,
        };
        let state_span = arena.state_arena.bind(backing).unwrap();
        let lane0 = arena.lane_state.lane_span(state_span, 0).unwrap();
        let bound = arena.lane_state.bind_lane(lane0).unwrap();

        let mut dense_cfgs = BTreeMap::new();
        let mut moe_cfgs = BTreeMap::new();
        let mut v2_weights = BTreeMap::new();
        let mut v2_by_live: BTreeMap<u32, V2Fp8WeightSpans> = BTreeMap::new();
        let mut gdp_map = BTreeMap::new();
        let mut sp_map = BTreeMap::new();
        let (mut gi, mut si, mut moe_ord) = (0usize, 0usize, 0usize);
        for bp in &arena.blocks {
            match &bp.mixer {
                MixerWeightsPlan::Gdp(_) => {
                    gdp_map.insert(bp.block_idx, gi);
                    gi += 1;
                }
                MixerWeightsPlan::SparseMqa(_) => {
                    sp_map.insert(bp.block_idx, si);
                    si += 1;
                }
            }
            let bspec = &spec.blocks[bp.block_idx];
            match (&bp.ffn_slice, &bp.ffn, &bspec.ffn) {
                (Some(_), FfnWeightsPlan::Dense(_), Some(FfnSpec::Dense(_))) => {
                    dense_cfgs.insert(bp.block_idx, DenseFfnConfig::from_block(&spec, bspec).unwrap());
                }
                (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp), Some(FfnSpec::ShortcutMoe(_))) => {
                    let cfg = MoeBlockConfig::from_block(&spec, bspec).unwrap();
                    let mw = mp.bind(fsl.bind(backing).unwrap()).unwrap();
                    let d_exp_live = live_cycle[moe_ord % live_cycle.len()];
                    moe_ord += 1;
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
                            d_exp_live,
                            w1_total_tiles: w1_tot,
                            w1_tiles_lo: w1_lo,
                            w1_tiles_hi: w1_hi,
                            w2_pairs_lo: w2_p_lo,
                            w2_pairs_hi: w2_p_hi,
                            w2_ovf_entries: 1,
                            has_ovf: false,
                            matrices: crate::engine::nemochonk::experts::weights::V2Matrices::Packed {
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
                    v2_weights.insert(bp.block_idx, (mw, v2s));
                    moe_cfgs.insert(bp.block_idx, cfg);
                }
                _ => {}
            }
        }

        let is_last = stage.rank + 1 == 4;
        for &rows in &[1u32, 2, 3, 4] {
            let key = DecodeProgramKey {
                lane: 0,
                sub_rows: rows,
                border_row_offset: 0,
                ctx_bucket: 8_192,
                want_all_logits: is_last,
                expert_class: ExpertClass::Writing,
            };

            // Arm A: BF16 default (`v2_weights` empty) -> batched BF16 schedule via `cached_moe_schedule`.
            let bf16_plan = plan_unified_stage_writing(
                &launcher, &spec, &arena, backing, None, &bound, gdp_geom, dsa_geom,
                &dense_cfgs, &moe_cfgs, &BTreeMap::new(), &gdp_map, &sp_map, key, true, None, |_| Ok(()),
            )
            .unwrap();
            let [orig_cnt, batched_cnt] = check_bf16_batches(
                &launcher.n2, &arena, &bf16_plan, &moe_cfgs, &[backing], backing, rows,
            );
            let expected_batched = if rows == 1 {
                [18, 19, 21, 17][stage.rank]
            } else {
                [27, 28, 31, 25][stage.rank]
            };
            assert_eq!(batched_cnt, expected_batched, "BF16 s{} T={rows}", stage.rank);
            if rows == 1 {
                bf16_t1[stage.rank] = batched_cnt;
            }
            if rows == 4 {
                bf16_t4_unbatched[stage.rank] = orig_cnt;
                bf16_t4_batched[stage.rank] = batched_cnt;
            }

            // Arm B: V2 opt-in (`v2_weights` populated) -> 1 joined PreparedDag/stage, 0 WideMoe units.
            let v2_plan = plan_unified_stage_writing(
                &launcher, &spec, &arena, backing, Some(sram_arena), &bound, gdp_geom, dsa_geom,
                &dense_cfgs, &moe_cfgs, &v2_weights, &gdp_map, &sp_map, key, true, None, |_| Ok(()),
            )
            .unwrap();
            assert_eq!(v2_plan.units.len(), 1, "V2 s{} T={rows} must join into 1 unit", stage.rank);
            assert!(v2_plan.head_chunks.is_empty(), "V2 s{} T={rows} head must join", stage.rank);
            let StageDecodeUnit::Plain(grp) = &v2_plan.units[0] else {
                panic!("V2 s{} T={rows} fell out of joined single-program path", stage.rank);
            };
            let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &data_bufs, &grp.reuse).unwrap();
            let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH).unwrap();
            assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 2);
            if rows == 1 {
                v2_t1[stage.rank] = v2_plan.units.len();
            }
            if rows == 4 {
                v2_t4[stage.rank] = v2_plan.units.len();
            }
        }

        // Direct guard check on stage 0: `cached_moe_schedule(Writing)` with V2 never enters BF16 batching.
        if stage.rank == 0 {
            let (&blk_idx, &(_, v2s)) = v2_weights.iter().next().unwrap();
            let cfg = &moe_cfgs[&blk_idx];
            let scratch = arena.scratch.bind(backing).unwrap();
            let words = Arena::hbm(0x1001_60f2_0000_0000, ROUTE_ARENA).unwrap().backing();
            for storage in [
                BankStorage::SramBDoubleBuffer { sram_arena },
                BankStorage::HbmDoubleBuffer,
            ] {
                let mut routes = Routes::new(words);
                routes.hand_to(RouteUser::Between);
                let sched = cached_moe_schedule(
                    ExpertClass::Writing,
                    cfg,
                    scratch,
                    Some(&mut routes),
                    4,
                    WideMoeOptions { storage, scales_normal: [true, true] },
                    WideMoeBackend::V2Fp8(v2s),
                )
                .unwrap();
                assert!(sched.is_v2());
                assert_eq!(sched.program_count(), 1);
            }
        }
    }

    assert_eq!(bf16_t1, [18, 19, 21, 17]);
    assert_eq!(bf16_t1.iter().sum::<usize>(), 75);
    assert_eq!(bf16_t4_unbatched, [72, 73, 81, 65]);
    assert_eq!(bf16_t4_unbatched.iter().sum::<usize>(), 291);
    assert_eq!(bf16_t4_batched, [27, 28, 31, 25]);
    assert_eq!(bf16_t4_batched.iter().sum::<usize>(), 111);
    assert_eq!(v2_t1, [1, 1, 1, 1]);
    assert_eq!(v2_t4, [1, 1, 1, 1]);
}

fn build_synthetic_v2_maps(
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    backing: g2cf_exec::arena::Span,
    v2_arena: &mut Arena,
) -> (
    BTreeMap<usize, DenseFfnConfig>,
    BTreeMap<usize, MoeBlockConfig>,
    BTreeMap<usize, (crate::engine::nemochonk::experts::weights::MoeWeightSpans, V2Fp8WeightSpans)>,
    BTreeMap<usize, usize>,
    BTreeMap<usize, usize>,
) {
    let mut dense_cfgs = BTreeMap::new();
    let mut moe_cfgs = BTreeMap::new();
    let mut v2_weights = BTreeMap::new();
    let mut gdp_map = BTreeMap::new();
    let mut sp_map = BTreeMap::new();
    let (mut gi, mut si) = (0usize, 0usize);
    let mut cached_v2: Option<V2Fp8WeightSpans> = None;
    for bp in &arena.blocks {
        match &bp.mixer {
            MixerWeightsPlan::Gdp(_) => {
                gdp_map.insert(bp.block_idx, gi);
                gi += 1;
            }
            MixerWeightsPlan::SparseMqa(_) => {
                sp_map.insert(bp.block_idx, si);
                si += 1;
            }
        }
        let bspec = &spec.blocks[bp.block_idx];
        match (&bp.ffn_slice, &bp.ffn, &bspec.ffn) {
            (Some(_), FfnWeightsPlan::Dense(_), Some(FfnSpec::Dense(_))) => {
                dense_cfgs.insert(
                    bp.block_idx,
                    DenseFfnConfig::from_block(spec, bspec).unwrap(),
                );
            }
            (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp), Some(FfnSpec::ShortcutMoe(_))) => {
                let cfg = MoeBlockConfig::from_block(spec, bspec).unwrap();
                let mw = mp.bind(fsl.bind(backing).unwrap()).unwrap();
                let v2s = *cached_v2.get_or_insert_with(|| {
                    let d_exp_live = 4096u32.min(cfg.expert_hidden_dim);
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
                        d_exp_live,
                        w1_total_tiles: w1_tot,
                        w1_tiles_lo: w1_lo,
                        w1_tiles_hi: w1_hi,
                        w2_pairs_lo: w2_p_lo,
                        w2_pairs_hi: w2_p_hi,
                        w2_ovf_entries: 1,
                        has_ovf: false,
                        matrices: crate::engine::nemochonk::experts::weights::V2Matrices::Packed {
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
                v2_weights.insert(bp.block_idx, (mw, v2s));
                moe_cfgs.insert(bp.block_idx, cfg);
            }
            _ => {}
        }
    }
    (dense_cfgs, moe_cfgs, v2_weights, gdp_map, sp_map)
}

/// Verifies that 1-card Nano-95B unified V2 Writing under `GAUDIUM_NEMO_IDX_FASTPATH=1` at long
/// contexts (`64K`, `128K`, `262K`, `512K`, `1M`) keeps 1 PreparedDag/stage for `T = 1..=4`,
/// overlaps ping-pong two-stage indexer MMEs and attention Q/K/V projections behind TPC
/// scoring/selection/packing, and passes `Dag::with_tiled_reuse`, `Dag::tiled_window_pages`,
/// and `StageOrder::Time` across `T = 1, 2, 3, 4, 8, 16`.
#[test]
fn nano_long_context_writing_overlaps_indexer_and_qkv_in_one_dag() {
    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_arena = Arena::sram(SRAM_SIZE)
        .unwrap()
        .backing()
        .subspan(0, EXPERT_SRAM_ARENA_BYTES)
        .unwrap();

    let spec = nano_spec_for_tests();
    let max_ctx = 1_048_576u64;
    let budgets = vec![CardBudget::from_dram_bytes(
        PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10)).unwrap(),
        96 << 30,
        false,
    )];
    let state_opts = spec.default_state_opts(max_ctx, 1);
    let req = PlacementRequest::from_spec(
        &spec,
        SpecPlacementOpts {
            state: state_opts,
            max_step_rows: 16,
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
    let stage = &placement.stages[0];
    let arena = StageArenaPlan::plan(&spec, &placement, stage, state_opts, 1024, 2, 16).unwrap();
    let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes)
        .unwrap()
        .backing();
    let mut v2_arena = Arena::hbm(0x1001_6080_0000_0000 + (88 << 30), 24 << 30).unwrap();
    let data_bufs = [backing, v2_arena.backing(), sram_arena];
    let launch_bufs = [backing, v2_arena.backing(), sram_arena, n2_code, n3_code];
    let launcher = HostPinnedLauncher {
        n2: HostLauncher {
            buffers: &launch_bufs,
            code_base: n2_code,
            auth: &n2_auth,
        },
        bufs: &launch_bufs,
        n3_code,
    };
    let state_span = arena.state_arena.bind(backing).unwrap();
    let lane0 = arena.lane_state.lane_span(state_span, 0).unwrap();
    let bound = arena.lane_state.bind_lane(lane0).unwrap();
    let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
    let dsa_fast = DsaGeometry::from_spec(
        &spec,
        &spec.dsa,
        state_opts.kv_format,
        state_opts.indexer_format,
    )
    .unwrap()
    .with_decode_idx_fastpath(true);
    let (dense_cfgs, moe_cfgs, v2_weights, gdp_map, sp_map) =
        build_synthetic_v2_maps(&spec, &arena, backing, &mut v2_arena);

    for &bucket in &[65_536u32, 131_072, 262_144, 524_288, 1_048_576] {
        for &rows in &[1u32, 2, 3, 4, 8, 16] {
            let key = DecodeProgramKey {
                lane: 0,
                sub_rows: rows,
                border_row_offset: 0,
                ctx_bucket: bucket,
                want_all_logits: true,
                expert_class: ExpertClass::Writing,
            };
            let planned = plan_unified_stage_writing(
                &launcher, &spec, &arena, backing, Some(sram_arena), &bound, gdp_geom, dsa_fast,
                &dense_cfgs, &moe_cfgs, &v2_weights, &gdp_map, &sp_map, key, true, None, |_| Ok(()),
            )
            .unwrap_or_else(|e| panic!("Nano writing T={rows} ctx={bucket}: {e}"));
            if rows <= 4 {
                assert_eq!(planned.units.len(), 1, "Nano T={rows} ctx={bucket} must stay 1 DAG");
            }
            for unit in &planned.units {
                let StageDecodeUnit::Plain(grp) = unit else {
                    continue;
                };
                let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &data_bufs, &grp.reuse)
                    .unwrap_or_else(|e| panic!("with_tiled_reuse Nano T={rows} ctx={bucket}: {e:?}"));
                let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH)
                    .unwrap_or_else(|e| panic!("tiled_window_pages Nano T={rows} ctx={bucket}: {e:?}"));
                assert!(pages > 0 && pages < STOCK_SHARED_PAGES);
                let (_, moved) = check_issue_order(&wired, &data_bufs, &grp.reuse);
                assert!(moved > 0, "StageOrder::Time must overlap independent ops at T={rows} ctx={bucket}");
            }
        }
    }
}

/// Verifies 4-card Flash-422B (12 trunk Sparse MQA + 1 MTP layer) under
/// `GAUDIUM_NEMO_IDX_FASTPATH=1` across `T = 1, 2, 3, 4, 8, 16` and `ctx_bucket = 64K..=1M`
/// (including R2 half-octave buckets `192K, 384K, 768K`) for BOTH BF16 KV and FP8 KV (plus BF16
/// indexer), confirming:
/// 1. 1 `PreparedDag`/stage for `T = 1..=8` across all 4 stages, zero bank/scratch conflicts, and
///    `Dag::tiled_window_pages` budget under `STOCK_SHARED_PAGES`.
/// 2. True `wq/wk/wv + dsa_kv_write || indexer_scan` overlap (`wq` GEMMs never wait on
///    `dsa_idx_pack0`/`dsa_idx_pack2` under fastpath, whereas baseline OFF serializes them).
/// 3. Stage-3 MTP `DraftChain(3)` (single-lane and `M=4` batched) binds cleanly with fastpath ON.
/// 4. OOM-proof `raw_alt` guard in `plan_hbm_indexer_scan` degrades cleanly to `raw_alt: None` on
///    tight synthetic scratch while keeping `raw_alt: Some(...)` with normal headroom.
#[test]
fn flash_4hpu_decode_index_fastpath_t1_to_t16_64k_to_1m_bf16_and_fp8_kv() {
    use crate::engine::nemochonk::cards::decode_cache::{
        plan_cached_mtp_batch_program, plan_cached_mtp_program, MtpBatchKey, MtpBatchLaneKey,
        MtpDecodeUnit, MtpDraftHeadMode, MtpProgramKey, MtpProgramKind,
    };
    use crate::engine::nemochonk::cards::direct_stage::{plan_hbm_indexer_scan, ScratchBump};
    use crate::engine::nemochonk::experts::moe::MtpMoeConfig;
    use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};
    use g2cf_exec::packets::dag::Operation;

    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_arena = Arena::sram(SRAM_SIZE)
        .unwrap()
        .backing()
        .subspan(0, EXPERT_SRAM_ARENA_BYTES)
        .unwrap();
    let mtp_sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().backing();

    let spec = flash_spec_for_tests();
    let max_ctx = 1_048_576u64;
    let budgets: Vec<CardBudget> = (0..4usize)
        .map(|r| {
            let pci = PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap();
            CardBudget::from_dram_bytes(pci, 96 << 30, false)
        })
        .collect();
    let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();

    for &(fmt_label, kv_fmt, idx_fmt) in &[
        ("bf16kv-fp8idx", KvCacheFormat::Bf16, IndexerCacheFormat::Fp8Group128),
        ("fp8kv-fp8idx", KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Fp8Group128),
        ("bf16kv-bf16idx", KvCacheFormat::Bf16, IndexerCacheFormat::Bf16),
    ] {
        let mut state_opts = spec.default_state_opts(max_ctx, 4);
        state_opts = state_opts.with_cache_formats(Some(kv_fmt), Some(idx_fmt));
        let req = PlacementRequest::from_spec(
            &spec,
            SpecPlacementOpts {
                state: state_opts,
                max_step_rows: 16,
                tile_rows: 1024,
                prefix_slots: 0,
                include_vision: false,
                include_mtp: true,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: 2,
            },
            budgets.clone(),
        )
        .unwrap();
        let placement = plan_placement(&req).unwrap();
        let dsa_base = DsaGeometry::from_spec(&spec, &spec.dsa, kv_fmt, idx_fmt).unwrap();
        let dsa_fast = dsa_base.with_decode_idx_fastpath(true);

        // Exercise all 4 stages for FP8-indexer modes (BF16 KV & FP8 KV) and stages 0 & 3 for BF16 indexer.
        let stage_indices: &[usize] = if matches!(idx_fmt, IndexerCacheFormat::Bf16) {
            &[0, 3]
        } else {
            &[0, 1, 2, 3]
        };
        let buckets: &[u32] = if matches!(idx_fmt, IndexerCacheFormat::Bf16) {
            &[65_536, 262_144, 1_048_576]
        } else {
            &[65_536, 131_072, 196_608, 262_144, 393_216, 524_288, 786_432, 1_048_576]
        };

        for &si in stage_indices {
            let stage = &placement.stages[si];
            let arena = StageArenaPlan::plan(&spec, &placement, stage, state_opts, 1024, 2, 16).unwrap();
            let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes)
                .unwrap()
                .backing();
            let v2_base =
                (backing.address() + backing.bytes() + (1 << 30) - 1) & !((1 << 30) - 1);
            let mut v2_arena = Arena::hbm(v2_base, 24 << 30).unwrap();
            let data_bufs = [backing, v2_arena.backing(), sram_arena];
            let launch_bufs = [backing, v2_arena.backing(), sram_arena, n2_code, n3_code];
            let launcher = HostPinnedLauncher {
                n2: HostLauncher {
                    buffers: &launch_bufs,
                    code_base: n2_code,
                    auth: &n2_auth,
                },
                bufs: &launch_bufs,
                n3_code,
            };
            let state_span = arena.state_arena.bind(backing).unwrap();
            let bound_lanes: Vec<_> = (0..4u32)
                .map(|l| arena.lane_state.bind_lane(arena.lane_state.lane_span(state_span, l).unwrap()).unwrap())
                .collect();
            let (dense_cfgs, moe_cfgs, v2_weights, gdp_map, sp_map) =
                build_synthetic_v2_maps(&spec, &arena, backing, &mut v2_arena);

            // Pick first Sparse MQA block's `wq` and `indexer.wk` addresses to verify
            // `wq/wk/wv || indexer_scan` overlap (both read `s_h` directly from mixer norm).
            let first_sp_addrs = arena.blocks.iter().find_map(|bp| {
                let MixerWeightsPlan::SparseMqa(sp) = &bp.mixer else {
                    return None;
                };
                let bound_sp = sp.bind(bp.mixer_slice.bind(backing).unwrap()).unwrap();
                let idx_wk = bound_sp.indexer?.wk.address();
                Some((bound_sp.wq.address(), idx_wk))
            });

            for &bucket in buckets {
                for &rows in &[1u32, 2, 3, 4, 8, 16] {
                    // Keep runtime crisp: test full 8-bucket × 6-width matrix on stage 0 & 3,
                    // and key widths T={1,4,8,16} × {64K,262K,1M} on stages 1 & 2.
                    if (si == 1 || si == 2)
                        && (!matches!(bucket, 65_536 | 262_144 | 1_048_576)
                            || !matches!(rows, 1 | 4 | 8 | 16))
                    {
                        continue;
                    }
                    let key = DecodeProgramKey {
                        lane: 0,
                        sub_rows: rows,
                        border_row_offset: 0,
                        ctx_bucket: bucket,
                        want_all_logits: si == 3,
                        expert_class: ExpertClass::Writing,
                    };
                    let planned = plan_unified_stage_writing(
                        &launcher, &spec, &arena, backing, Some(sram_arena), &bound_lanes[0],
                        gdp_geom, dsa_fast, &dense_cfgs, &moe_cfgs, &v2_weights, &gdp_map,
                        &sp_map, key, true, None, |_| Ok(()),
                    )
                    .unwrap_or_else(|e| panic!("Flash {fmt_label} s{si} T={rows} ctx={bucket}: {e}"));
                    if rows <= 8 {
                        assert_eq!(
                            planned.units.len(),
                            1,
                            "Flash {fmt_label} s{si} T={rows} ctx={bucket} must collapse to 1 DAG"
                        );
                    }
                    let mut total_pages = 0usize;
                    let mut checked_qkv_overlap = false;
                    for unit in &planned.units {
                        let StageDecodeUnit::Plain(grp) = unit else {
                            continue;
                        };
                        let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &data_bufs, &grp.reuse)
                            .unwrap_or_else(|e| {
                                panic!("with_tiled_reuse Flash {fmt_label} s{si} T={rows} ctx={bucket}: {e:?}")
                            });
                        let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH)
                            .unwrap_or_else(|e| {
                                panic!("tiled_window_pages Flash {fmt_label} s{si} T={rows} ctx={bucket}: {e:?}")
                            });
                        assert!(pages > 0 && pages < STOCK_SHARED_PAGES);
                        total_pages += pages;

                        // Confirm QKV projection overlaps indexer scan (same parent as `idx_wq_b`,
                        // never serialized behind the indexer scan).
                        if let Some((wq_addr, idx_wqb_addr)) = first_sp_addrs {
                            if let (Some(wq_idx), Some(idx_idx)) = (
                                grp.nodes.iter().position(|n| {
                                    matches!(&n.op, Operation::Gemm(g) if g.matrix_spans()[1].0 == wq_addr)
                                }),
                                grp.nodes.iter().position(|n| {
                                    matches!(&n.op, Operation::Gemm(g) if g.matrix_spans()[1].0 == idx_wqb_addr)
                                }),
                            ) {
                                assert_eq!(
                                    grp.nodes[wq_idx].after, grp.nodes[idx_idx].after,
                                    "Flash {fmt_label} s{si} T={rows} ctx={bucket}: wq must share mixer-norm parent with indexer scan"
                                );
                                checked_qkv_overlap = true;
                            }
                        }
                    }
                    assert!(total_pages < STOCK_SHARED_PAGES);
                    if first_sp_addrs.is_some() && rows == 4 && bucket == 1_048_576 {
                        assert!(checked_qkv_overlap);
                        // Also confirm baseline OFF keeps the legacy sequential chain (`wq` waits
                        // on indexer tail rather than sharing mixer-norm parent with `idx_wq_b`).
                        if si == 0 {
                            let base_planned = plan_unified_stage_writing(
                                &launcher, &spec, &arena, backing, Some(sram_arena),
                                &bound_lanes[0], gdp_geom, dsa_base, &dense_cfgs, &moe_cfgs,
                                &v2_weights, &gdp_map, &sp_map, key, true, None, |_| Ok(()),
                            )
                            .unwrap();
                            let StageDecodeUnit::Plain(bgrp) = &base_planned.units[0] else {
                                panic!("expected baseline Plain unit");
                            };
                            let (wq_addr, idx_wqb_addr) = first_sp_addrs.unwrap();
                            let bwq = bgrp.nodes.iter().position(|n| {
                                matches!(&n.op, Operation::Gemm(g) if g.matrix_spans()[1].0 == wq_addr)
                            }).unwrap();
                            let bidx = bgrp.nodes.iter().position(|n| {
                                matches!(&n.op, Operation::Gemm(g) if g.matrix_spans()[1].0 == idx_wqb_addr)
                            }).unwrap();
                            assert_ne!(
                                bgrp.nodes[bwq].after, bgrp.nodes[bidx].after,
                                "baseline OFF must preserve legacy sequential indexer -> wq chain"
                            );
                        }
                    }
                }
            }

            // Stage 3 MTP: verify both single-lane and M=4 batched DraftChain(3) bind with fastpath ON!
            if si == 3 && !matches!(idx_fmt, IndexerCacheFormat::Bf16) {
                let mtp_spec = spec.mtp.as_ref().unwrap();
                let mtp_geom = DsaGeometry::from_spec(&spec, &mtp_spec.dsa, kv_fmt, idx_fmt)
                    .unwrap()
                    .with_decode_idx_fastpath(true);
                let (_, mp) = arena.mtp.as_ref().unwrap();
                let mtp_moe: Vec<MtpMoeConfig> = mp
                    .layers
                    .iter()
                    .map(|(_, l)| MtpMoeConfig::from_spec(&spec, l.layer_idx).unwrap())
                    .collect();
                let mtp_bufs = [backing, mtp_sram];
                let mtp_launch_bufs = [backing, mtp_sram, n2_code, n3_code];
                let mtp_launcher = HostPinnedLauncher {
                    n2: HostLauncher {
                        buffers: &mtp_launch_bufs,
                        code_base: n2_code,
                        auth: &n2_auth,
                    },
                    bufs: &mtp_launch_bufs,
                    n3_code,
                };
                for &bucket in &[65_536u32, 262_144, 1_048_576] {
                    let single_key = MtpProgramKey {
                        lane: 0,
                        ctx_bucket: bucket,
                        kind: MtpProgramKind::DraftChain {
                            depth: 3,
                            head_mode: MtpDraftHeadMode::FullBf16,
                            searched: false,
                        },
                    };
                    let sp = plan_cached_mtp_program(
                        &mtp_launcher, &spec, &arena, backing, Some(mtp_sram), &[[true, true]],
                        &bound_lanes[0], mtp_geom, &mtp_moe, single_key, true, true, |_| Ok(()),
                    )
                    .unwrap();
                    let MtpDecodeUnit::Plain(grp) = &sp.units[0] else {
                        panic!("expected single-lane MTP Plain unit");
                    };
                    let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &mtp_bufs, &grp.reuse).unwrap();
                    assert!(Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH).unwrap() < STOCK_SHARED_PAGES);
                }
                let batch_key = MtpBatchKey::new(
                    &[
                        MtpBatchLaneKey { lane: 0, ctx_bucket: 65_536, searched: false },
                        MtpBatchLaneKey { lane: 1, ctx_bucket: 196_608, searched: true },
                        MtpBatchLaneKey { lane: 2, ctx_bucket: 524_288, searched: false },
                        MtpBatchLaneKey { lane: 3, ctx_bucket: 1_048_576, searched: true },
                    ],
                    3,
                    MtpDraftHeadMode::FullBf16,
                )
                .unwrap();
                let bp = plan_cached_mtp_batch_program(
                    &mtp_launcher, &spec, &arena, backing, Some(mtp_sram), &[[true, true]],
                    &bound_lanes, mtp_geom, &mtp_moe, &[], &batch_key, true, |_| Ok(()),
                )
                .unwrap();
                assert_eq!(bp.units.len(), 1);
                let MtpDecodeUnit::Plain(grp) = &bp.units[0] else {
                    panic!("expected batched MTP Plain unit");
                };
                let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &mtp_bufs, &grp.reuse).unwrap();
                assert!(Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH).unwrap() < STOCK_SHARED_PAGES);
            }
        }
    }

    // 4. OOM-proof `raw_alt` guard on synthetic tight scratch (Flash BF16 indexer @ 1M, T=16):
    //    single bank + ukey/bm1/cand/bm2 needs ~62 MiB; 75 MiB fits single-bank cleanly (`raw_alt=None`)
    //    while 128 MiB allocates ping-pong (`raw_alt=Some`).
    let flash_bf16 = DsaGeometry::from_spec(
        &spec,
        &spec.dsa,
        KvCacheFormat::Bf16,
        IndexerCacheFormat::Bf16,
    )
    .unwrap()
    .with_decode_idx_fastpath(true);
    let tight_arena = Arena::hbm(0x1001_6090_0000_0000, 75 << 20).unwrap();
    let mut tight_sc = ScratchBump::new(tight_arena.backing());
    let mut tight_reuse = Vec::new();
    let tight_work = plan_hbm_indexer_scan(
        flash_bf16, 1_048_576, 16, false, &mut tight_sc, &mut tight_reuse,
    )
    .unwrap();
    assert!(
        tight_work.raw_alt.is_none(),
        "75 MiB tight scratch must degrade cleanly to raw_alt=None without OOM"
    );

    let roomy_arena = Arena::hbm(0x1001_60a0_0000_0000, 128 << 20).unwrap();
    let mut roomy_sc = ScratchBump::new(roomy_arena.backing());
    let mut roomy_reuse = Vec::new();
    let roomy_work = plan_hbm_indexer_scan(
        flash_bf16, 1_048_576, 16, false, &mut roomy_sc, &mut roomy_reuse,
    )
    .unwrap();
    assert!(
        roomy_work.raw_alt.is_some(),
        "128 MiB scratch must allocate ping-pong raw_alt=Some"
    );
    assert!(roomy_reuse.contains(&roomy_work.raw_alt.unwrap()));
}
