//! Count the tiled command pages of one real host bind per shape.
//! The server splits 65,536 positions across sixteen slots even at low occupancy.
use super::*;
use crate::engine::nemochonk::cards::{
    decode_cache::{residency as fixture, *},
    decode_stage_join::{plan_unified_stage_writing, StageOrder},
    placement::plan_direct,
    prefill_cache::{plan_cached_stage_prefill, PrefillDagKind, PrefillProgramKey},
    stage_loader::{FormatVars, StageFormats},
};
use crate::engine::nemochonk::experts::moe::MtpMoeConfig;
use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};

#[test]
fn serving_command_pages_at_sixteen_slots() {
    let auth = host_table(&DEFS, None).unwrap();
    let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let pinned = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES).unwrap().backing();
    let sram = Arena::sram(SRAM_SIZE)
        .unwrap()
        .backing()
        .subspan(0, EXPERT_SRAM_ARENA_BYTES)
        .unwrap();
    let mut measured_rows = Vec::new();
    for (label, spec, ranks) in [("Flash", flash_spec_for_tests(), 4), ("Nano", nano_spec_for_tests(), 1)] {
        let state = spec.default_state_opts(65536 / 16, 16).with_cache_formats(
            Some(KvCacheFormat::Fp8Group128F32Scale),
            Some(IndexerCacheFormat::Fp8Group128),
        );
        let opts = SpecPlacementOpts {
            state,
            max_step_rows: 16,
            tile_rows: 1024,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: true,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
        };
        let formats = StageFormats::resolve(
            &spec,
            FormatVars {
                fp8: Some("1"),
                draft_head: Some("groups"),
                ..Default::default()
            },
        )
        .unwrap();
        let cards = (0..ranks)
            .map(|r| CardBudget::test_hl225(PciAddr::parse(&format!("{:02x}:00.0", 0x30 + r)).unwrap()))
            .collect();
        let placement = plan_direct(&spec, opts, cards, None, 0, &formats, Default::default()).unwrap();
        let gdp = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
        let dsa = DsaGeometry::from_spec(&spec, &spec.dsa, state.kv_format, state.indexer_format).unwrap();
        for stage in &placement.stages {
            let rank = stage.rank;
            let last = rank + 1 == ranks;
            let mut fx = build_stage_fixture(label, &spec, &placement, stage, state, 16, true, &formats);
            if let Some((_, mp)) = fx.arena_steps.mtp.as_mut() {
                mp.add_every_draft_head(&spec);
            }
            let (bound, _) = bind_lanes_and_spans(&fx, &[0, 1, 2, 3]);
            let buffers = [fx.backing, fx.v2_backing, sram, code, pinned];
            let host = HostPinnedLauncher {
                n2: HostLauncher {
                    buffers: &buffers,
                    code_base: code,
                    auth: &auth,
                },
                bufs: &buffers,
                n3_code: pinned,
            };
            let pages = |nodes, reuse: &[Span]| {
                let wired = Dag::with_tiled_reuse(nodes, &buffers[..3], reuse).unwrap();
                Dag::tiled_window_pages(&wired, reuse, STOCK_COMPLETION_DEPTH).unwrap()
            };
            let trunk = |units: Vec<StageDecodeUnit>| {
                units
                    .into_iter()
                    .map(|u| {
                        let StageDecodeUnit::Plain(g) = u else {
                            panic!("expected joined V2")
                        };
                        let wired = Dag::with_tiled_reuse(g.nodes, &buffers[..3], &g.reuse).unwrap();
                        let issued = StageOrder::Time.issue(wired).unwrap();
                        Dag::tiled_window_pages(&issued, &g.reuse, STOCK_COMPLETION_DEPTH).unwrap()
                    })
                    .sum::<usize>()
            };
            let scalar = [1, 2, 3, 4, 5].map(|sub_rows| {
                let key = DecodeProgramKey {
                    lane: 0,
                    sub_rows,
                    border_row_offset: 0,
                    ctx_bucket: 2048,
                    want_all_logits: last,
                    expert_class: ExpertClass::Writing,
                };
                let plan = plan_unified_stage_writing(
                    &host,
                    &spec,
                    &fx.arena_steps,
                    fx.backing,
                    Some(sram),
                    &bound[0],
                    gdp,
                    dsa,
                    &fx.dense_cfgs,
                    &fx.moe_cfgs,
                    &fx.v2_weights,
                    &fx.gdp_map,
                    &fx.sp_map,
                    key,
                    true,
                    None,
                    |_| Ok(()),
                )
                .unwrap();
                assert!(plan.head_chunks.is_empty());
                trunk(plan.units)
            });
            let packed = [1, 4].map(|row_count| {
                let slices = [0, 1, 2, 3].map(|lane| PackedLaneSlice {
                    lane,
                    row_offset: lane as u32 * row_count,
                    row_count,
                    start_pos: 1200,
                    ctx_bucket: 2048,
                });
                let key = PackedProgramKey::from_slices(&slices, 0, last, ExpertClass::Writing).unwrap();
                let plan = plan_packed_stage_writing(
                    &host,
                    &spec,
                    &fx.arena_steps,
                    fx.backing,
                    Some(sram),
                    &bound,
                    gdp,
                    dsa,
                    &fx.dense_cfgs,
                    &fx.moe_cfgs,
                    &fx.v2_weights,
                    &fx.gdp_map,
                    &fx.sp_map,
                    &key,
                    16,
                    true,
                    |_| Ok(()),
                )
                .unwrap();
                assert!(plan.head_chunks.is_empty());
                trunk(plan.units)
            });
            assert!(packed[1] * 4 <= trunk_page_shares(16).1, "{label} {packed:?}");
            let key = PrefillProgramKey {
                full_only: false,
                lane: 0,
                sub_rows: 1024,
                border_row_offset: 0,
                ctx_bucket: 2048,
                state_parity: 0,
                conv_slot_in: 0,
                want_all_hidden: last,
                want_last_row_head: last,
                expert_class: ExpertClass::Reading,
            };
            let tile = plan_cached_stage_prefill(
                &host,
                &spec,
                &fx.arena_tiles,
                fx.backing,
                Some(sram),
                &bound[0],
                gdp,
                dsa,
                &fx.dense_cfgs,
                &fx.moe_cfgs,
                &fx.gdp_map,
                &fx.sp_map,
                key,
                true,
                Default::default(),
                |_| Ok(()),
            )
            .unwrap();
            let (mut prompt, mut wide) = (0, 0);
            for dag in tile.dags {
                match dag.kind {
                    PrefillDagKind::Compute | PrefillDagKind::AttentionWave => prompt += pages(dag.nodes, &dag.reuse),
                    PrefillDagKind::WideMoe(w) => {
                        let cfg = &fx.moe_cfgs[&w.block_idx];
                        let (weights, v2) = &fx.v2_weights[&w.block_idx];
                        let schedule = open_wide_moe_schedule(
                            ExpertClass::Reading,
                            cfg,
                            w.work_base,
                            None,
                            1024,
                            Some(sram),
                            [true; 2],
                            Some(*v2),
                            fx.arena_tiles.moe_sram,
                        )
                        .unwrap();
                        for i in 0..schedule.program_count() {
                            let nodes = schedule
                                .emit_program(i, &host, cfg, weights, w.r_block_in, w.r_post_mixer, w.r_out)
                                .unwrap();
                            wide += pages(nodes, schedule.reuse_spans(i));
                        }
                    }
                    _ => panic!("expected unsplit compute and expert schedules"),
                }
            }
            eprintln!(
                "{label} r{rank} hbm={} free={} scalar={scalar:?} packed={packed:?} tile={prompt} wide={wide}",
                stage.total_hbm_bytes,
                stage.headroom_bytes()
            );
            let (draft, chain) = if let Some((_, mp)) = &fx.arena_steps.mtp {
                let geom = DsaGeometry::from_spec(
                    &spec,
                    &spec.mtp.as_ref().unwrap().dsa,
                    state.mtp_kv_format,
                    state.mtp_indexer_format,
                )
                .unwrap();
                let moe = mp
                    .layers
                    .iter()
                    .map(|(_, l)| MtpMoeConfig::from_spec(&spec, l.layer_idx).unwrap())
                    .collect::<Vec<_>>();
                let draft = |units: Vec<MtpDecodeUnit>| {
                    units
                        .into_iter()
                        .map(|u| {
                            let MtpDecodeUnit::Plain(g) = u else {
                                panic!("expected SRAM draft")
                            };
                            pages(g.nodes, &g.reuse)
                        })
                        .sum::<usize>()
                };
                let head_mode = MtpDraftHeadMode::Grouped;
                let single = [1, 2, 3, 0].map(|rows| {
                    let kind = if rows == 0 {
                        MtpProgramKind::DraftChain {
                            depth: 3,
                            head_mode,
                            searched: false,
                        }
                    } else {
                        MtpProgramKind::Prime { rows }
                    };
                    let key = MtpProgramKey {
                        lane: 0,
                        ctx_bucket: if rows == 0 { 2048 } else { 0 },
                        kind,
                    };
                    draft(
                        plan_cached_mtp_program(
                            &host,
                            &spec,
                            &fx.arena_steps,
                            fx.backing,
                            Some(sram),
                            &[[true; 2]],
                            &bound[0],
                            geom,
                            &moe,
                            key,
                            false,
                            true,
                            |_| Ok(()),
                        )
                        .unwrap()
                        .units,
                    )
                });
                let batch = [false, true].map(|searched| {
                    let lanes = [0, 1, 2, 3].map(|lane| MtpBatchLaneKey {
                        lane,
                        ctx_bucket: 2048,
                        searched,
                    });
                    let key = MtpBatchKey::new(&lanes, 3, head_mode).unwrap();
                    draft(
                        plan_cached_mtp_batch_program(
                            &host,
                            &spec,
                            &fx.arena_steps,
                            fx.backing,
                            Some(sram),
                            &[[true; 2]],
                            &bound,
                            geom,
                            &moe,
                            &[],
                            &key,
                            true,
                            |_| Ok(()),
                        )
                        .unwrap()
                        .units,
                    )
                });
                eprintln!("{label} r{rank} prime+chain={single:?} draft={batch:?}");
                assert_eq!(single[..3], [5; 3]);
                (batch, single[3])
            } else {
                ([0; 2], 0)
            };
            let measured = fixture::Cost {
                scalar,
                packed,
                prompt,
                wide,
                draft,
                chain,
            };
            measured_rows.push(measured);
        }
    }
    assert_eq!(measured_rows, fixture::BINDINGS);
}
