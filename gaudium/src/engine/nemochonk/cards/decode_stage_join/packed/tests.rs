//! Deterministic offline host tests for packed multi-lane trunk writing steps (`M >= 2`).

mod residency;
use super::layout::parse_packed_step_env;
use super::*;
use crate::engine::direct_abi::host_table;
use crate::engine::nemochonk::cards::decode_cache::{ExpertClass, StageDecodeUnit};
use crate::engine::nemochonk::cards::decode_stage_join::tests::{
    HostPinnedLauncher, StageMaps, STOCK_COMPLETION_DEPTH, STOCK_SHARED_PAGES,
};
use crate::engine::nemochonk::cards::decode_stage_join::{HeadPickKind, UnifiedCtrlLayout};
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::pci::PciAddr;
use crate::engine::nemochonk::cards::placement::{
    plan_placement, CardBudget, PlacementRequest, SpecPlacementOpts,
};
use crate::engine::nemochonk::cards::stage_loader::{
    FfnWeightsPlan, FormatVars, StageArenaPlan, StageFormats,
};
use crate::engine::nemochonk::experts::dense::DenseFfnConfig;
use crate::engine::nemochonk::experts::direct_kernels::{HostLauncher, DEFS};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::{MoeWeightSpans, V2Fp8WeightSpans};
use crate::engine::nemochonk::experts::wide::EXPERT_SRAM_ARENA_BYTES;
use crate::engine::nemochonk::recurrent::GdpGeometry;
use crate::engine::nemochonk::sparse::DsaGeometry;
use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::dag::{Dag, Operation},
    tpc::KERNEL_BYTES,
};
use g2cf_proto::mem_map::SRAM_SIZE;
use std::collections::BTreeMap;

struct StageFixture {
    arena_tiles: StageArenaPlan,
    arena_steps: StageArenaPlan,
    backing: Span,
    v2_backing: Span,
    dense_cfgs: BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: BTreeMap<usize, MoeBlockConfig>,
    v2_weights: BTreeMap<usize, (MoeWeightSpans, V2Fp8WeightSpans)>,
    gdp_map: BTreeMap<usize, usize>,
    sp_map: BTreeMap<usize, usize>,
}

fn build_stage_fixture(
    label: &str,
    spec: &NemoChonkSpec,
    placement: &crate::engine::nemochonk::cards::placement::PlacementPlan,
    stage: &crate::engine::nemochonk::cards::placement::CardStagePlan,
    state_opts: crate::engine::nemochonk::spec::StatePlanOpts,
    max_step_rows: u32,
    with_v2: bool,
    formats: &StageFormats,
) -> StageFixture {
    let arena_tiles = StageArenaPlan::plan_with_formats(
        spec,
        placement,
        stage,
        state_opts,
        1024,
        2,
        max_step_rows,
        formats,
    )
    .unwrap();
    let own = arena_tiles
        .step_mem
        .expect("multi-lane fixture must allocate dedicated step_mem");
    let mut arena_steps = arena_tiles.clone();
    (
        arena_steps.border_rows,
        arena_steps.border_rx,
        arena_steps.border_tx,
        arena_steps.scratch,
    ) = (own.border_rows, own.border_rx, own.border_tx, own.scratch);

    let backing = Arena::hbm(0x1001_6080_0000_0000, arena_tiles.total_hbm_bytes)
        .unwrap()
        .backing();
    let mut v2_arena = Arena::hbm(0x1001_6080_0000_0000 + (88 << 30), 24 << 30).unwrap();

    let StageMaps { dense_cfgs, moe_cfgs, gdp_map, sp_map } = StageMaps::of(spec, &arena_tiles);
    let mut v2_weights = BTreeMap::new();
    let mut v2_by_live: BTreeMap<u32, V2Fp8WeightSpans> = BTreeMap::new();
    let live_cycle: &[u32] = if label == "Flash" {
        &[5120, 2304, 2816, 4096, 5120, 6144, 7168]
    } else {
        &[3584, 4096]
    };
    let mut moe_ord = 0usize;

    for bp in &arena_tiles.blocks {
        if let (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) = (&bp.ffn_slice, &bp.ffn) {
                let cfg = &moe_cfgs[&bp.block_idx];
                if with_v2 {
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
                            matrices:
                                crate::engine::nemochonk::experts::weights::V2Matrices::Packed {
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
                                        .persistent(
                                            256 * u64::from(w2_p_lo) * nt2,
                                            CACHE_LINE,
                                        )
                                        .unwrap(),
                                    w2_codes_hi: v2_arena
                                        .persistent(
                                            256 * u64::from(w2_p_hi) * nt2,
                                            CACHE_LINE,
                                        )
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
                    v2_weights.insert(bp.block_idx, (mw, v2s));
                }
        }
    }

    StageFixture {
        arena_tiles,
        arena_steps,
        backing,
        v2_backing: v2_arena.backing(),
        dense_cfgs,
        moe_cfgs,
        v2_weights,
        gdp_map,
        sp_map,
    }
}

fn bind_lanes_and_spans(
    fx: &StageFixture,
    lanes: &[usize],
) -> (Vec<BoundLaneState>, Vec<Span>) {
    let state_span = fx.arena_tiles.state_arena.bind(fx.backing).unwrap();
    let mut bound = Vec::with_capacity(lanes.len());
    let mut spans = Vec::with_capacity(lanes.len());
    for &lane in lanes {
        let lsp = fx
            .arena_tiles
            .lane_state
            .lane_span(state_span, lane as u32)
            .unwrap();
        bound.push(fx.arena_tiles.lane_state.bind_lane(lsp).unwrap());
        spans.push(lsp);
    }
    (bound, spans)
}

#[test]
fn packed_key_validation_ctrl_slab_and_env_gate_enforce_all_invariants() {
    // 1. Default OFF opt-in env parser.
    assert!(!parse_packed_step_env(None));
    assert!(!parse_packed_step_env(Some("")));
    assert!(!parse_packed_step_env(Some("0")));
    assert!(!parse_packed_step_env(Some("false")));
    assert!(parse_packed_step_env(Some("1")));
    assert!(parse_packed_step_env(Some("true")));
    assert!(parse_packed_step_env(Some("TRUE")));

    let spec = flash_spec_for_tests();
    let budgets: Vec<CardBudget> = (0..4)
        .map(|r| {
            CardBudget::from_dram_bytes(
                PciAddr::parse(&format!("0000:{:02x}:00.0", 0x20 + r)).unwrap(),
                96 << 30,
                false,
            )
        })
        .collect();
    let state_opts = spec.default_state_opts(131_072, 4);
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
    let pl = plan_placement(&req).unwrap();
    let fx = build_stage_fixture("Flash", &spec, &pl, &pl.stages[0], state_opts, 16, false, &StageFormats::BF16);

    // 2. Rejects M < 2 and M > PACKED_MAX_ROWS, while admitting M > 4 (e.g. 5 lanes) cleanly.
    assert!(PackedProgramKey::from_slices(
        &[PackedLaneSlice { lane: 0, row_offset: 0, row_count: 4, start_pos: 0, ctx_bucket: 8192 }],
        0,
        false,
        ExpertClass::Writing,
    )
    .is_err());
    let five_slices: Vec<_> = (0..5)
        .map(|lane| PackedLaneSlice {
            lane,
            row_offset: lane as u32,
            row_count: 1,
            start_pos: 0,
            ctx_bucket: 512,
        })
        .collect();
    assert!(PackedProgramKey::from_slices(&five_slices, 0, false, ExpertClass::Writing).is_ok());
    let too_many: Vec<_> = (0..=(PACKED_MAX_ROWS as usize))
        .map(|lane| PackedLaneSlice {
            lane,
            row_offset: lane as u32,
            row_count: 1,
            start_pos: 0,
            ctx_bucket: 512,
        })
        .collect();
    assert!(PackedProgramKey::from_slices(&too_many, 0, false, ExpertClass::Writing).is_err());

    // 3. Rejects duplicate lanes before planning/launch!
    let dup = PackedProgramKey::from_slices(
        &[
            PackedLaneSlice { lane: 2, row_offset: 0, row_count: 4, start_pos: 10, ctx_bucket: 8192 },
            PackedLaneSlice { lane: 2, row_offset: 4, row_count: 4, start_pos: 20, ctx_bucket: 8192 },
        ],
        0,
        false,
        ExpertClass::Writing,
    )
    .unwrap();
    assert!(dup.validate(&fx.arena_steps, 16).unwrap_err().contains("duplicate lane"));

    // 4. Rejects OOB lane, non-contiguous offset, row_count==0, >16 rows, >max_step_rows,
    //    OOB ctx_bucket, and ExpertClass::Reading.
    let bad_cases = [
        (
            vec![
                PackedLaneSlice { lane: 0, row_offset: 0, row_count: 4, start_pos: 0, ctx_bucket: 512 },
                PackedLaneSlice { lane: 4, row_offset: 4, row_count: 4, start_pos: 0, ctx_bucket: 512 },
            ],
            16,
            ExpertClass::Writing,
        ),
        (
            vec![
                PackedLaneSlice { lane: 0, row_offset: 0, row_count: 4, start_pos: 0, ctx_bucket: 512 },
                PackedLaneSlice { lane: 1, row_offset: 5, row_count: 4, start_pos: 0, ctx_bucket: 512 },
            ],
            16,
            ExpertClass::Writing,
        ),
        (
            vec![
                PackedLaneSlice { lane: 0, row_offset: 0, row_count: 33, start_pos: 0, ctx_bucket: 512 },
                PackedLaneSlice { lane: 1, row_offset: 33, row_count: 32, start_pos: 0, ctx_bucket: 512 },
            ],
            64,
            ExpertClass::Writing,
        ),
        (
            vec![
                PackedLaneSlice { lane: 0, row_offset: 0, row_count: 4, start_pos: 0, ctx_bucket: 512 },
                PackedLaneSlice { lane: 1, row_offset: 4, row_count: 4, start_pos: 0, ctx_bucket: 512 },
            ],
            6,
            ExpertClass::Writing,
        ),
        (
            vec![
                PackedLaneSlice { lane: 0, row_offset: 0, row_count: 4, start_pos: 0, ctx_bucket: 0 },
                PackedLaneSlice { lane: 1, row_offset: 4, row_count: 4, start_pos: 0, ctx_bucket: 512 },
            ],
            16,
            ExpertClass::Writing,
        ),
        (
            vec![
                PackedLaneSlice { lane: 0, row_offset: 0, row_count: 4, start_pos: 0, ctx_bucket: 512 },
                PackedLaneSlice { lane: 1, row_offset: 4, row_count: 4, start_pos: 0, ctx_bucket: 512 },
            ],
            16,
            ExpertClass::Reading,
        ),
    ];
    for (sls, max_r, cls) in bad_cases {
        let k = PackedProgramKey::from_slices(&sls, 0, false, cls).unwrap();
        assert!(k.validate(&fx.arena_steps, max_r).is_err());
    }

    // 5. PackedCtrlLayout exact packing & conv_slot parity against UnifiedCtrlLayout.
    let sc_backing = Arena::hbm(0x1001_6090_0000_0000, 1 << 20).unwrap().backing();
    let mut sc_p = ScratchBump::new(sc_backing);
    let rt_slices = [
        PackedLaneSlice { lane: 3, row_offset: 0, row_count: 4, start_pos: 120, ctx_bucket: 8192 },
        PackedLaneSlice { lane: 1, row_offset: 4, row_count: 1, start_pos: 90_000, ctx_bucket: 131_072 },
    ];
    let key = PackedProgramKey::from_slices(&rt_slices, 0, false, ExpertClass::Writing).unwrap();
    let ctrl = PackedCtrlLayout::allocate(&mut sc_p, key.slices(), 5, 3, &[16, 16]).unwrap();

    let mut s0_slots = vec![0u32, 16, 3];
    let mut s1_slots = vec![17u32, 2, 16];
    let toks = [11i32, 22, 33, 44, 55];
    let packed_bytes = ctrl
        .validate_and_pack(
            &rt_slices,
            131_072,
            spec.vocab_size,
            true,
            &toks,
            &[&s0_slots, &s1_slots],
            &[16, 16],
        )
        .unwrap();
    for (i, &want_t) in toks.iter().enumerate() {
        let got = i32::from_le_bytes(packed_bytes[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(got, want_t);
    }
    let cur0 = u32::from_le_bytes(
        packed_bytes[ctrl.cur_offs[0][0]..ctrl.cur_offs[0][0] + 4]
            .try_into()
            .unwrap(),
    );
    let cur1 = u32::from_le_bytes(
        packed_bytes[ctrl.cur_offs[1][0]..ctrl.cur_offs[1][0] + 4]
            .try_into()
            .unwrap(),
    );
    assert_eq!(cur0, 120);
    assert_eq!(cur1, 90_000);

    // Negative dynamic bounds checks: pos_end > ctx_bucket, OOB token, OOB conv_slot.
    let mut bad_pos = rt_slices;
    bad_pos[0].start_pos = 8190; // 8190 + 4 = 8194 > 8192
    assert!(ctrl
        .validate_and_pack(&bad_pos, 131_072, spec.vocab_size, true, &toks, &[&s0_slots, &s1_slots], &[16, 16])
        .is_err());
    let bad_toks = [11i32, 22, -1, 44, 55];
    assert!(ctrl
        .validate_and_pack(&rt_slices, 131_072, spec.vocab_size, true, &bad_toks, &[&s0_slots, &s1_slots], &[16, 16])
        .is_err());
    let bad_slots = vec![32u32, 0, 0];
    assert!(ctrl
        .validate_and_pack(&rt_slices, 131_072, spec.vocab_size, true, &toks, &[&bad_slots, &s1_slots], &[16, 16])
        .is_err());

    // Advance conv slots matches UnifiedCtrlLayout bit-for-bit on both slices.
    let mut sc_u = ScratchBump::new(sc_backing);
    let u0 = UnifiedCtrlLayout::allocate(&mut sc_u, 4, 3, 16).unwrap();
    let u1 = UnifiedCtrlLayout::allocate(&mut sc_u, 1, 3, 16).unwrap();
    let mut u0_slots = s0_slots.clone();
    let mut u1_slots = s1_slots.clone();
    let (mut p0_base, mut u0_base) = (vec![0u32; 3], vec![0u32; 3]);
    let (mut p1_base, mut u1_base) = (vec![0u32; 3], vec![0u32; 3]);
    ctrl.advance_conv_slots(0, &mut s0_slots, 16, Some(&mut p0_base));
    ctrl.advance_conv_slots(1, &mut s1_slots, 16, Some(&mut p1_base));
    u0.advance_conv_slots(&mut u0_slots, 16, Some(&mut u0_base));
    u1.advance_conv_slots(&mut u1_slots, 16, Some(&mut u1_base));
    assert_eq!((s0_slots, p0_base), (u0_slots, u0_base));
    assert_eq!((s1_slots, p1_base), (u1_slots, u1_base));
}

/// The formats a load may ask for beside BF16: every FP8 trunk product, the same with an FP8 target
/// head, and FP8 mixers alone.
fn fp8_formats(spec: &NemoChonkSpec) -> [(&'static str, StageFormats); 3] {
    let of = |vars| StageFormats::resolve(spec, vars).unwrap();
    [
        ("full FP8", of(FormatVars { full_fp8: Some("1"), ..FormatVars::default() })),
        ("full FP8 + head", of(FormatVars { full_fp8: Some("1"), target_head: Some("fp8"), ..FormatVars::default() })),
        ("FP8 mixers", of(FormatVars { mixers: Some("fp8"), ..FormatVars::default() })),
    ]
}

#[test]
fn packed_v2_flash_422b_all_four_stages_bind_with_exact_isolation_and_pages() {
    check_packed_flash("BF16", &StageFormats::BF16, &["Flash-B2-256K", "Flash-B4-1M", "Flash-B8-256K"]);
}

#[test]
fn packed_v2_flash_steps_bind_in_every_fp8_format_of_a_load() {
    for (name, formats) in fp8_formats(&flash_spec_for_tests()) {
        check_packed_flash(name, &formats, &["Flash-B4-1M"]);
    }
}

fn check_packed_flash(fmt: &str, formats: &StageFormats, only: &[&str]) {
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

    let spec = flash_spec_for_tests();
    let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();

    // Test B=2, B=4 (up to 1M ctx), and B=8 (up to 256K ctx) placements on 4-card Flash-422B!
    let configs: &[(&str, u64, u64, &[(&str, &[PackedLaneSlice])])] = &[
        (
            "Flash-B2-256K",
            2,
            262_144,
            &[(
                "M2[4,4]@256K",
                &[
                    PackedLaneSlice { lane: 0, row_offset: 0, row_count: 4, start_pos: 100, ctx_bucket: 262_144 },
                    PackedLaneSlice { lane: 1, row_offset: 4, row_count: 4, start_pos: 200, ctx_bucket: 262_144 },
                ],
            )],
        ),
        (
            "Flash-B4-1M",
            4,
            1_048_576,
            &[
                (
                    "M2[4,4]@1M",
                    &[
                        PackedLaneSlice { lane: 0, row_offset: 0, row_count: 4, start_pos: 500, ctx_bucket: 1_048_576 },
                        PackedLaneSlice { lane: 2, row_offset: 4, row_count: 4, start_pos: 900, ctx_bucket: 1_048_576 },
                    ],
                ),
                (
                    "M2[4,1]@8K+256K",
                    &[
                        PackedLaneSlice { lane: 1, row_offset: 0, row_count: 4, start_pos: 100, ctx_bucket: 8_192 },
                        PackedLaneSlice { lane: 3, row_offset: 4, row_count: 1, start_pos: 200_000, ctx_bucket: 262_144 },
                    ],
                ),
                (
                    "M4[1,1,1,1]@8K",
                    &[
                        PackedLaneSlice { lane: 0, row_offset: 0, row_count: 1, start_pos: 10, ctx_bucket: 8_192 },
                        PackedLaneSlice { lane: 1, row_offset: 1, row_count: 1, start_pos: 20, ctx_bucket: 8_192 },
                        PackedLaneSlice { lane: 2, row_offset: 2, row_count: 1, start_pos: 30, ctx_bucket: 8_192 },
                        PackedLaneSlice { lane: 3, row_offset: 3, row_count: 1, start_pos: 40, ctx_bucket: 8_192 },
                    ],
                ),
                (
                    "M4[4,4,4,4]@256K",
                    &[
                        PackedLaneSlice { lane: 0, row_offset: 0, row_count: 4, start_pos: 100, ctx_bucket: 262_144 },
                        PackedLaneSlice { lane: 1, row_offset: 4, row_count: 4, start_pos: 200, ctx_bucket: 262_144 },
                        PackedLaneSlice { lane: 2, row_offset: 8, row_count: 4, start_pos: 300, ctx_bucket: 262_144 },
                        PackedLaneSlice { lane: 3, row_offset: 12, row_count: 4, start_pos: 400, ctx_bucket: 262_144 },
                    ],
                ),
            ],
        ),
        (
            "Flash-B16-32K",
            16,
            32_768,
            &[(
                "M4[4,4,4,4]@32K-B16",
                &[
                    PackedLaneSlice { lane: 12, row_offset: 0, row_count: 4, start_pos: 32_764, ctx_bucket: 32_768 },
                    PackedLaneSlice { lane: 13, row_offset: 4, row_count: 4, start_pos: 32_764, ctx_bucket: 32_768 },
                    PackedLaneSlice { lane: 14, row_offset: 8, row_count: 4, start_pos: 32_764, ctx_bucket: 32_768 },
                    PackedLaneSlice { lane: 15, row_offset: 12, row_count: 4, start_pos: 32_764, ctx_bucket: 32_768 },
                ],
            )],
        ),
        (
            "Flash-B8-256K",
            8,
            262_144,
            &[
                (
                    "M2[4,4]@8K+256K-B8",
                    &[
                        PackedLaneSlice { lane: 1, row_offset: 0, row_count: 4, start_pos: 40, ctx_bucket: 8_192 },
                        PackedLaneSlice { lane: 6, row_offset: 4, row_count: 4, start_pos: 120_000, ctx_bucket: 262_144 },
                    ],
                ),
                (
                    "M4[4,4,4,4]@8K-B8",
                    &[
                        PackedLaneSlice { lane: 0, row_offset: 0, row_count: 4, start_pos: 10, ctx_bucket: 8_192 },
                        PackedLaneSlice { lane: 2, row_offset: 4, row_count: 4, start_pos: 20, ctx_bucket: 8_192 },
                        PackedLaneSlice { lane: 5, row_offset: 8, row_count: 4, start_pos: 30, ctx_bucket: 8_192 },
                        PackedLaneSlice { lane: 7, row_offset: 12, row_count: 4, start_pos: 40, ctx_bucket: 8_192 },
                    ],
                ),
            ],
        ),
    ];

    for &(cfg_label, lanes, max_ctx, shapes) in configs {
        if !only.contains(&cfg_label) {
            continue;
        }
        let cfg_label = format!("{cfg_label} {fmt}");
        let budgets: Vec<CardBudget> = (0..4)
            .map(|r| {
                CardBudget::from_dram_bytes(
                    PciAddr::parse(&format!("0000:{:02x}:00.0", 0x30 + r)).unwrap(),
                    96 << 30,
                    false,
                )
            })
            .collect();
        let state_opts = spec.default_state_opts(max_ctx, lanes);
        let dsa_geom = DsaGeometry::from_spec(
            &spec,
            &spec.dsa,
            state_opts.kv_format,
            state_opts.indexer_format,
        )
        .unwrap();
        let req = PlacementRequest::from_spec_with_formats(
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
            formats,
        )
        .unwrap();
        let placement = plan_placement(&req).unwrap();

        for stage in &placement.stages {
            let fx = build_stage_fixture("Flash", &spec, &placement, stage, state_opts, 16, true, formats);
            let is_last = stage.rank + 1 == 4;
            let weights_span = fx
                .backing
                .subspan(0, fx.arena_tiles.state_arena.offset)
                .unwrap();
            let own = fx.arena_tiles.step_mem.unwrap();
            let step_spans = [
                own.border_rx.bind(fx.backing).unwrap(),
                own.border_tx.bind(fx.backing).unwrap(),
                own.scratch.bind(fx.backing).unwrap(),
            ];
            let launch_bufs = [fx.backing, fx.v2_backing, sram_arena, n2_code, n3_code];
            let launcher = HostPinnedLauncher {
                n2: HostLauncher {
                    buffers: &launch_bufs,
                    code_base: n2_code,
                    auth: &n2_auth,
                },
                bufs: &launch_bufs,
                n3_code,
            };

            let mut mixed_8k_256k_nodes: Option<usize> = None;

            for &(shape_name, sls) in shapes {
                let active_lanes: Vec<usize> = sls.iter().map(|s| s.lane).collect();
                let (bound_lanes, active_lane_spans) = bind_lanes_and_spans(&fx, &active_lanes);
                let total_rows: u32 = sls.iter().map(|s| s.row_count).sum();
                let key = PackedProgramKey::from_slices(sls, 0, is_last, ExpertClass::Writing)
                    .unwrap();

                let planned = plan_packed_stage_writing(
                    &launcher,
                    &spec,
                    &fx.arena_steps,
                    fx.backing,
                    Some(sram_arena),
                    &bound_lanes,
                    gdp_geom,
                    dsa_geom,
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
                .unwrap_or_else(|e| {
                    panic!("{cfg_label} s{} {shape_name}: plan failed: {e}", stage.rank)
                });

                let wide_units = planned
                    .units
                    .iter()
                    .filter(|u| matches!(u, StageDecodeUnit::WideMoe { .. }))
                    .count();
                assert_eq!(wide_units, 0, "{cfg_label} s{} {shape_name}: expected embedded V2", stage.rank);
                assert_eq!(planned.head_chunks.len(), 0, "{cfg_label} s{} {shape_name}: expected joined head", stage.rank);
                if total_rows <= 8 {
                    assert_eq!(
                        planned.units.len(),
                        1,
                        "{cfg_label} s{} {shape_name}: expected 1 single PreparedDag/stage, got {}",
                        stage.rank,
                        planned.units.len()
                    );
                } else {
                    assert!(
                        planned.units.len() <= 2,
                        "{cfg_label} s{} {shape_name}: expected <= 2 joined DAGs/stage at T=16 (MAX_WINDOWED_NODES=4096), got {}",
                        stage.rank,
                        planned.units.len()
                    );
                }

                // Build STRICT isolation `allowed` list: weights + V2 + SRAM + step_mem + ONLY active lanes
                // (NO inactive lanes, NO tile scratch, NO tile borders!).
                let mut allowed = vec![weights_span, fx.v2_backing, sram_arena];
                allowed.extend_from_slice(&step_spans);
                allowed.extend_from_slice(&active_lane_spans);

                let mut total_nodes = 0usize;
                let mut total_pages = 0usize;
                for (ui, unit) in planned.units.iter().enumerate() {
                    let StageDecodeUnit::Plain(grp) = unit else { unreachable!() };
                    total_nodes += grp.nodes.len();
                    let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &allowed, &grp.reuse)
                        .unwrap_or_else(|e| {
                            panic!(
                                "{cfg_label} s{} {shape_name} unit {ui} strict isolation failed: {e:?}",
                                stage.rank
                            )
                        });
                    let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH)
                        .unwrap_or_else(|e| {
                            panic!(
                                "{cfg_label} s{} {shape_name} unit {ui} tiled_window_pages failed: {e:?}",
                                stage.rank
                            )
                        });
                    total_pages += pages;
                }
                if lanes >= 8 && total_rows == PACKED_STEP_DEFAULT_ROWS {
                    // One steady verify key per four-lane group on this stage.
                    assert!(total_pages * (lanes as usize / 4) <= DEFAULT_PACKED_MAX_COMMAND_PAGES);
                }
                assert!(
                    total_pages <= DEFAULT_PACKED_MAX_COMMAND_PAGES && total_pages < STOCK_SHARED_PAGES / 2,
                    "{cfg_label} s{} {shape_name}: pages {total_pages} exceed budget",
                    stage.rank
                );

                // Negative isolation check: dropping ANY active lane span from `allowed` MUST fail
                // (proves every active slice genuinely accesses its own lane state and zero cross-lane bleed).
                for drop_idx in 0..active_lane_spans.len() {
                    let mut missing = vec![weights_span, fx.v2_backing, sram_arena];
                    missing.extend_from_slice(&step_spans);
                    for (j, &sp) in active_lane_spans.iter().enumerate() {
                        if j != drop_idx {
                            missing.push(sp);
                        }
                    }
                    let all_ok = planned.units.iter().all(|u| {
                        let StageDecodeUnit::Plain(grp) = u else { unreachable!() };
                        Dag::with_tiled_reuse(grp.nodes.clone(), &missing, &grp.reuse).is_ok()
                    });
                    assert!(
                        !all_ok,
                        "{cfg_label} s{} {shape_name}: dropping active lane {} should have failed address check",
                        stage.rank,
                        active_lanes[drop_idx]
                    );
                }

                // Shared head readout check on rank 3.
                if is_last {
                    assert!(planned.head_hfinal.is_some());
                    assert!(planned.head_logits.is_some());
                    let hp = planned.head_pick.expect("Flash last stage must build HeadPick");
                    match hp.kind {
                        HeadPickKind::F32 { of, .. } => assert_eq!(of.rows, total_rows),
                        HeadPickKind::Bf16ListsOnly { rows, .. } => assert_eq!(rows, total_rows),
                    }
                    assert!(!hp.kept, "multi-lane HeadPick stages rows in scratch");
                }

                if shape_name == "M2[4,1]@8K+256K" {
                    mixed_8k_256k_nodes = Some(total_nodes);
                }

                eprintln!(
                    "[packed {cfg_label} s{}] {shape_name:18} T={total_rows:2}: dags={} nodes={total_nodes:4} pages={total_pages:4}",
                    stage.rank,
                    planned.units.len()
                );
            }

            // Prove heterogeneous `[4, 1]` with `8K + 256K` emits STRICTLY fewer indexer scan nodes
            // than homogeneous `[4, 1]` with `256K + 256K` (so the 8K user NEVER scans a 256K cache!).
            if let Some(mixed_nodes) = mixed_8k_256k_nodes {
                let both_256k = [
                    PackedLaneSlice { lane: 1, row_offset: 0, row_count: 4, start_pos: 100, ctx_bucket: 262_144 },
                    PackedLaneSlice { lane: 3, row_offset: 4, row_count: 1, start_pos: 200_000, ctx_bucket: 262_144 },
                ];
                let (bl, _) = bind_lanes_and_spans(&fx, &[1, 3]);
                let k256 = PackedProgramKey::from_slices(&both_256k, 0, is_last, ExpertClass::Writing)
                    .unwrap();
                let p256 = plan_packed_stage_writing(
                    &launcher,
                    &spec,
                    &fx.arena_steps,
                    fx.backing,
                    Some(sram_arena),
                    &bl,
                    gdp_geom,
                    dsa_geom,
                    &fx.dense_cfgs,
                    &fx.moe_cfgs,
                    &fx.v2_weights,
                    &fx.gdp_map,
                    &fx.sp_map,
                    &k256,
                    16,
                    true,
                    |_| Ok(()),
                )
                .unwrap();
                let nodes_256: usize = p256
                    .units
                    .iter()
                    .map(|u| match u {
                        StageDecodeUnit::Plain(g) => g.nodes.len(),
                        _ => 0,
                    })
                    .sum();
                assert!(
                    mixed_nodes < nodes_256,
                    "{cfg_label} s{}: mixed 8K+256K ({mixed_nodes} nodes) must scan fewer nodes than 256K+256K ({nodes_256})",
                    stage.rank
                );
            }
        }
    }
}

#[test]
fn packed_v2_nano_95b_m2_and_m4_bind_with_exact_isolation_and_pages() {
    for lanes in [4, 8, 16] {
        check_packed_nano("BF16", &StageFormats::BF16, lanes);
    }
}

#[test]
fn packed_v2_nano_steps_bind_in_every_fp8_format_of_a_load() {
    for (name, formats) in fp8_formats(&nano_spec_for_tests()) {
        check_packed_nano(name, &formats, 4);
    }
}

fn check_packed_nano(fmt: &str, formats: &StageFormats, lanes: usize) {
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
    // Hold total KV capacity constant as the number of users grows.
    let state_opts = spec.default_state_opts(524_288 / lanes as u64, lanes as u64);
    let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
    let dsa_geom = DsaGeometry::from_spec(
        &spec,
        &spec.dsa,
        state_opts.kv_format,
        state_opts.indexer_format,
    )
    .unwrap();
    let req = PlacementRequest::from_spec_with_formats(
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
        vec![CardBudget::from_dram_bytes(
            PciAddr::parse("10:00.0").unwrap(),
            96 << 30,
            false,
        )],
        formats,
    )
    .unwrap();
    let placement = plan_placement(&req).unwrap();
    let fx = build_stage_fixture(
        "Nano",
        &spec,
        &placement,
        &placement.stages[0],
        state_opts,
        16,
        true,
        formats,
    );
    let weights_span = fx
        .backing
        .subspan(0, fx.arena_tiles.state_arena.offset)
        .unwrap();
    let own = fx.arena_tiles.step_mem.unwrap();
    let step_spans = [
        own.border_rx.bind(fx.backing).unwrap(),
        own.border_tx.bind(fx.backing).unwrap(),
        own.scratch.bind(fx.backing).unwrap(),
    ];
    let launch_bufs = [fx.backing, fx.v2_backing, sram_arena, n2_code, n3_code];
    let launcher = HostPinnedLauncher {
        n2: HostLauncher {
            buffers: &launch_bufs,
            code_base: n2_code,
            auth: &n2_auth,
        },
        bufs: &launch_bufs,
        n3_code,
    };

    let nano_shapes: &[(&str, &[PackedLaneSlice])] = &[
        (
            "Nano-M2[1,1]@8K",
            &[
                PackedLaneSlice { lane: 0, row_offset: 0, row_count: 1, start_pos: 10, ctx_bucket: 8_192 },
                PackedLaneSlice { lane: 3, row_offset: 1, row_count: 1, start_pos: 20, ctx_bucket: 8_192 },
            ],
        ),
        (
            "Nano-M2[4,1]@8K+128K",
            &[
                PackedLaneSlice { lane: 0, row_offset: 0, row_count: 4, start_pos: 10, ctx_bucket: 8_192 },
                PackedLaneSlice { lane: 2, row_offset: 4, row_count: 1, start_pos: 100_000, ctx_bucket: 131_072 },
            ],
        ),
        (
            "Nano-M2[4,4]@8K",
            &[
                PackedLaneSlice { lane: 1, row_offset: 0, row_count: 4, start_pos: 10, ctx_bucket: 8_192 },
                PackedLaneSlice { lane: 2, row_offset: 4, row_count: 4, start_pos: 20, ctx_bucket: 8_192 },
            ],
        ),
        (
            "Nano-M4[1,1,1,1]@8K",
            &[
                PackedLaneSlice { lane: 0, row_offset: 0, row_count: 1, start_pos: 10, ctx_bucket: 8_192 },
                PackedLaneSlice { lane: 1, row_offset: 1, row_count: 1, start_pos: 20, ctx_bucket: 8_192 },
                PackedLaneSlice { lane: 2, row_offset: 2, row_count: 1, start_pos: 30, ctx_bucket: 8_192 },
                PackedLaneSlice { lane: 3, row_offset: 3, row_count: 1, start_pos: 40, ctx_bucket: 8_192 },
            ],
        ),
        (
            "Nano-M4[4,4,4,4]@8K",
            &[
                PackedLaneSlice { lane: 0, row_offset: 0, row_count: 4, start_pos: 10, ctx_bucket: 8_192 },
                PackedLaneSlice { lane: 1, row_offset: 4, row_count: 4, start_pos: 20, ctx_bucket: 8_192 },
                PackedLaneSlice { lane: 2, row_offset: 8, row_count: 4, start_pos: 30, ctx_bucket: 8_192 },
                PackedLaneSlice { lane: 3, row_offset: 12, row_count: 4, start_pos: 40, ctx_bucket: 8_192 },
            ],
        ),
    ];

    for &(name, sls) in nano_shapes {
        let what = format!("{name} {fmt}");
        if lanes > 4 && sls.len() != 4 {
            continue;
        }
        let mut group = sls.to_vec();
        for sl in &mut group {
            sl.lane += lanes - 4;
        }
        let sls = &group;
        let active_lanes: Vec<usize> = sls.iter().map(|s| s.lane).collect();
        let (bound_lanes, active_lane_spans) = bind_lanes_and_spans(&fx, &active_lanes);
        let total_rows: u32 = sls.iter().map(|s| s.row_count).sum();
        let key = PackedProgramKey::from_slices(sls, 0, true, ExpertClass::Writing).unwrap();
        let planned = plan_packed_stage_writing(
            &launcher,
            &spec,
            &fx.arena_steps,
            fx.backing,
            Some(sram_arena),
            &bound_lanes,
            gdp_geom,
            dsa_geom,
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
        .unwrap_or_else(|e| panic!("{what}: plan failed: {e}"));

        assert!(planned.head_chunks.is_empty());
        assert!(planned.units.iter().all(|u| matches!(u, StageDecodeUnit::Plain(_))));
        if name == "Nano-M2[1,1]@8K" {
            assert_eq!(planned.units.len(), 1, "Nano M2[1,1] fits in 1 single DAG");
        }

        let mut allowed = vec![weights_span, fx.v2_backing, sram_arena];
        allowed.extend_from_slice(&step_spans);
        allowed.extend_from_slice(&active_lane_spans);

        let mut total_nodes = 0usize;
        let mut total_pages = 0usize;
        for (ui, unit) in planned.units.iter().enumerate() {
            let StageDecodeUnit::Plain(grp) = unit else { unreachable!() };
            total_nodes += grp.nodes.len();
            let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &allowed, &grp.reuse)
                .unwrap_or_else(|e| panic!("{what} unit {ui} isolation failed: {e:?}"));
            total_pages += Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH)
                .unwrap_or_else(|e| panic!("{what} unit {ui} pages failed: {e:?}"));
        }
        assert!(total_pages * (lanes / 4) <= DEFAULT_PACKED_MAX_COMMAND_PAGES);
        eprintln!(
            "[packed Nano B={lanes}] {what:34} T={total_rows:2}: dags={} nodes={total_nodes:5} pages={total_pages:4}",
            planned.units.len()
        );
    }
}

#[test]
fn packed_bf16_flash_and_aliased_bound_lane_refusal_pass() {
    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();

    let spec = flash_spec_for_tests();
    let state_opts = spec.default_state_opts(131_072, 4);
    let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
    let dsa_geom = DsaGeometry::from_spec(
        &spec,
        &spec.dsa,
        state_opts.kv_format,
        state_opts.indexer_format,
    )
    .unwrap();
    let budgets: Vec<CardBudget> = (0..4)
        .map(|r| {
            CardBudget::from_dram_bytes(
                PciAddr::parse(&format!("0000:{:02x}:00.0", 0x40 + r)).unwrap(),
                96 << 30,
                false,
            )
        })
        .collect();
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

    for stage in &placement.stages {
        let fx = build_stage_fixture("Flash", &spec, &placement, stage, state_opts, 16, false, &StageFormats::BF16);
        let is_last = stage.rank + 1 == 4;
        let weights_span = fx
            .backing
            .subspan(0, fx.arena_tiles.state_arena.offset)
            .unwrap();
        let own = fx.arena_tiles.step_mem.unwrap();
        let step_spans = [
            own.border_rx.bind(fx.backing).unwrap(),
            own.border_tx.bind(fx.backing).unwrap(),
            own.scratch.bind(fx.backing).unwrap(),
        ];
        let launch_bufs = [fx.backing, n2_code, n3_code];
        let launcher = HostPinnedLauncher {
            n2: HostLauncher {
                buffers: &launch_bufs,
                code_base: n2_code,
                auth: &n2_auth,
            },
            bufs: &launch_bufs,
            n3_code,
        };

        // 1. Deliberately aliased `bound_lanes` (same lane0 state passed twice with distinct key IDs)
        //    must be rejected BEFORE emitting any DAG node!
        let sls = [
            PackedLaneSlice { lane: 0, row_offset: 0, row_count: 4, start_pos: 10, ctx_bucket: 8_192 },
            PackedLaneSlice { lane: 2, row_offset: 4, row_count: 4, start_pos: 20, ctx_bucket: 8_192 },
        ];
        let key = PackedProgramKey::from_slices(&sls, 0, is_last, ExpertClass::Writing).unwrap();
        let (aliased_bound, _) = bind_lanes_and_spans(&fx, &[0, 0]);
        let alias_err = plan_packed_stage_writing(
            &launcher,
            &spec,
            &fx.arena_steps,
            fx.backing,
            None,
            &aliased_bound,
            gdp_geom,
            dsa_geom,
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
        .err()
        .expect("aliased bound_lanes must fail closed");
        assert!(alias_err.contains("state overlap"), "{alias_err}");

        // 2. Valid BF16 packed M=2 [4,4] binds cleanly with shared WideMoe units and strict lane isolation.
        let (bound_lanes, active_lane_spans) = bind_lanes_and_spans(&fx, &[0, 2]);
        let planned = plan_packed_stage_writing(
            &launcher,
            &spec,
            &fx.arena_steps,
            fx.backing,
            None,
            &bound_lanes,
            gdp_geom,
            dsa_geom,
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
        .unwrap_or_else(|e| panic!("BF16 Flash s{} packed M2[4,4] failed: {e}", stage.rank));

        let mut allowed = vec![weights_span];
        allowed.extend_from_slice(&step_spans);
        allowed.extend_from_slice(&active_lane_spans);

        let mut plain_dags = 0usize;
        let mut wide_units = 0usize;
        let mut total_pages = 0usize;
        for unit in &planned.units {
            match unit {
                StageDecodeUnit::Plain(grp) => {
                    plain_dags += 1;
                    let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &allowed, &grp.reuse)
                        .unwrap_or_else(|e| panic!("BF16 Flash s{} plain isolation: {e:?}", stage.rank));
                    total_pages +=
                        Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH)
                            .unwrap();
                }
                StageDecodeUnit::WideMoe {
                    r_block_in,
                    r_post_mixer,
                    r_out,
                    scratch,
                    ..
                } => {
                    wide_units += 1;
                    assert!(
                        [r_block_in, r_post_mixer, r_out, scratch]
                            .iter()
                            .all(|&&sp| allowed.iter().any(|a| a.contains(sp))),
                        "BF16 Flash s{} WideMoe span escaped step_mem",
                        stage.rank
                    );
                }
            }
        }
        assert!(wide_units > 0, "BF16 Flash s{} expected shared WideMoe units", stage.rank);
        assert!(total_pages < STOCK_SHARED_PAGES / 2);

        // Verify shared MME GEMM count on rank 3 head (output_w read ONCE, not M times).
        if is_last {
            let fp32_head_gemms: usize = planned
                .units
                .iter()
                .filter_map(|u| match u {
                    StageDecodeUnit::Plain(g) => Some(g),
                    _ => None,
                })
                .last()
                .map(|g| {
                    g.nodes
                        .iter()
                        .filter(|n| matches!(n.op, Operation::Fp32(_)))
                        .count()
                })
                .unwrap_or(0);
            let want_blocks = (spec.vocab_size as usize).div_ceil(4096);
            assert!(
                fp32_head_gemms >= want_blocks && fp32_head_gemms < 2 * want_blocks,
                "expected shared Final Head (~{want_blocks} Fp32Gemm blocks), got {fp32_head_gemms}"
            );
        }
        eprintln!(
            "[packed BF16 Flash s{}] M2[4,4] T=8: plain={plain_dags} wide={wide_units} plain_pages={total_pages}",
            stage.rank
        );
    }
}

#[test]
fn packed_program_key_is_copy_and_resident_hits_work_for_arbitrary_lanes() {
    use crate::engine::multi_card::program_cache::PreparedProgramCache;

    fn assert_copy<T: Copy>() {}
    assert_copy::<PackedProgramKey>();

    let slices = [
        PackedLaneSlice { lane: 18, row_offset: 0, row_count: 4, start_pos: 10, ctx_bucket: 8192 },
        PackedLaneSlice { lane: 23, row_offset: 4, row_count: 4, start_pos: 20, ctx_bucket: 8192 },
    ];
    let key = PackedProgramKey::from_slices(&slices, 0, true, ExpertClass::Writing).unwrap();
    assert_eq!(key.slices().len(), 2);
    assert_eq!(key.slices()[0].lane, 18);
    assert_eq!(key.slices()[1].lane, 23);

    let mut cache: PreparedProgramCache<PackedProgramKey, u32> = PreparedProgramCache::new(8);
    cache.try_insert_miss(key, 7, &[], |_| panic!("unexpected evict")).unwrap();
    assert!(cache.keep(&key));
    assert_eq!(cache.pin(key), 1);
    assert_eq!(cache.get_hit(&key), Some(&7));
    assert!(cache.unpin(key));
}
