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
        ("full FP8", of(FormatVars { full_fp8: Some("1"), draft_head: Some("full-fp8"), ..FormatVars::default() })),
        ("full FP8 + head", of(FormatVars { full_fp8: Some("1"), draft_head: Some("full-fp8"), target_head: Some("fp8"), ..FormatVars::default() })),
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
                    PciAddr::parse(&format!("0000:{:02x}:00.0", 0x20 + r)).unwrap(),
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

struct BoundaryPinnedLauncher<'a> {
    n2: HostLauncher<'a>,
    bufs: &'a [Span],
    n3_code: Span,
    kernels_dir: Option<&'a std::path::Path>,
    pinned_texts: &'a std::cell::RefCell<crate::engine::direct_abi::Texts>,
}

impl crate::engine::nemochonk::experts::direct_kernels::KernelLauncher
    for BoundaryPinnedLauncher<'_>
{
    fn launch(
        &self,
        k: crate::engine::nemochonk::experts::direct_kernels::K,
        views: &[(Span, &[u32])],
        scalars: &[u32],
        space: g2cf_exec::tpc::IndexSpace,
    ) -> Result<g2cf_exec::tpc::Launch, String> {
        self.n2.launch(k, views, scalars, space)
    }
}

impl crate::engine::nemochonk::cards::decode_cache::PinnedLauncher
    for BoundaryPinnedLauncher<'_>
{
    fn launch_pinned(
        &self,
        p: &crate::engine::direct_abi::Pinned,
        tensors: &[g2cf_exec::tpc::Tensor],
        scalars: &[u32],
    ) -> Result<g2cf_exec::tpc::Launch, String> {
        let mut texts = self.pinned_texts.borrow_mut();
        let slot = texts
            .load_pinned(
                *p,
                None,
                self.kernels_dir.unwrap_or_else(|| std::path::Path::new("")),
            )
            .map_err(|e| format!("load_pinned {}: {e}", p.file))?;
        let real = if texts.unread {
            None
        } else {
            Some(
                p.authenticate(&texts.files[p.file], None)
                    .map_err(|e| format!("authenticate {}: {e}", p.file))?,
            )
        };
        let auth = crate::engine::direct_abi::host_kernel(p.spec, None, real)
            .map_err(|e| format!("host_kernel {}: {e}", p.file))?;
        let window = self
            .n3_code
            .subspan((slot as u64) * KERNEL_BYTES, KERNEL_BYTES)
            .map_err(|e| e.to_string())?;
        auth.launch(self.bufs, window, tensors, scalars, p.space, g2cf_exec::tpc::Cache::Prefetch)
            .map_err(|e| format!("launch {}: {e:?}", p.file))
    }
}

#[test]
fn packed_and_unified_v2_four_by_four_boundary_proves_embedded_static_and_split_routing() {
    let dir = std::env::var_os("GAUDIUM_KERNELS")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from);
    check_packed_and_unified_v2_four_by_four_boundary(dir.as_deref());
}

#[test]
#[ignore = "reads the kernels in GAUDIUM_KERNELS"]
fn packed_and_unified_v2_four_by_four_boundary_binds_real_pinned_objects() {
    let raw = std::env::var_os("GAUDIUM_KERNELS")
        .filter(|v| !v.is_empty())
        .expect("GAUDIUM_KERNELS must name the built TPC kernel object directory");
    let dir = std::path::PathBuf::from(raw);
    assert!(
        dir.is_dir(),
        "GAUDIUM_KERNELS directory does not exist: {}",
        dir.display()
    );
    let missing_dir = dir.join("__nonexistent_kernel_subdir__");
    assert!(
        crate::engine::direct_abi::TableTexts::load(&DEFS, &missing_dir).is_err(),
        "missing object directory must fail rather than falling back"
    );
    check_packed_and_unified_v2_four_by_four_boundary(Some(&dir));
}

fn check_packed_and_unified_v2_four_by_four_boundary(kernels_dir: Option<&std::path::Path>) {
    use crate::engine::direct_abi::{TableTexts, Texts};
    use crate::engine::direct_experts::routes::{Routes, ROUTE_ARENA};
    use crate::engine::nemochonk::cards::decode_cache::DecodeProgramKey;
    use crate::engine::nemochonk::cards::decode_stage_join::{
        compile::open_writing_wide_moe_unit, plan_unified_stage_writing, V2MoeBlockCounts,
    };
    use crate::engine::nemochonk::cards::direct_stage::{V2MoeProgramKind, V2MoeSelectionStats};
    use crate::engine::nemochonk::cards::lossless::programs::plan_unified_stage_writing as plan_unified_live;
    use g2cf_exec::packets::{dag::CompactOwner, SyncPool};
    use g2cf_proto::mme_indirect::{
        CAP_ALL, CAP_COMPACT_PITCHES, CAP_COMPACT_ROWS_128, CAP_COMPACT_SRAM_B,
    };

    let sram_b_caps = CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES | CAP_COMPACT_ROWS_128;
    let sram_arena = Arena::sram(SRAM_SIZE)
        .unwrap()
        .backing()
        .subspan(0, EXPERT_SRAM_ARENA_BYTES)
        .unwrap();
    let table_read = kernels_dir.map(|dir| {
        TableTexts::load(&DEFS, dir)
            .unwrap_or_else(|e| panic!("TableTexts::load({}): {e}", dir.display()))
    });
    let n2_auth = host_table(&DEFS, table_read.as_ref()).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, 256 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let mut init_texts = Texts::new();
    init_texts.unread = kernels_dir.is_none();
    let pinned_texts = std::cell::RefCell::new(init_texts);
    fn build_staged_pinned(texts: &Texts) -> Vec<g2cf_exec::tpc::Authenticated<'_>> {
        texts
            .pinned
            .iter()
            .map(|&(p, words)| {
                let real = if texts.unread {
                    None
                } else {
                    Some(
                        p.authenticate(&texts.files[p.file], words)
                            .unwrap_or_else(|e| panic!("authenticate {}: {e}", p.file)),
                    )
                };
                crate::engine::direct_abi::host_kernel(p.spec, words, real)
                    .unwrap_or_else(|e| panic!("host_kernel {}: {e}", p.file))
            })
            .collect()
    }
    let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20).unwrap().backing();
    let mut control = Arena::hbm(0x1001_60f0_0000_0000, 64 << 20).unwrap();
    let words_buf = control.persistent(ROUTE_ARENA, 4096).unwrap();
    let table_buf = control.persistent(512 << 10, 4096).unwrap();
    let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();

    // 1. Live 4-card Flash (top_k = 10) packed 4 lanes x 4 rows (total_rows = 16):
    //    `vp.n_chunks() == 1` (`160..162 * 16 <= 4,096`), so ALL 9 V2 MoE blocks per stage remain
    //    single-chunk embedded static (`StageDecodeUnit::Plain`), consume 0 route words, emit 0
    //    `CompactMme` nodes, and report `V2MoeBlockCounts { routed: 0, static_wide: 0, static_short: 9 }`
    //    identically whether MME SRAM-B caps are ON or OFF.
    let flash = flash_spec_for_tests();
    let flash_budgets: Vec<CardBudget> = ["01:00.0", "02:00.0", "03:00.0", "04:00.0"]
        .into_iter()
        .map(|s| CardBudget::from_dram_bytes(PciAddr::parse(s).unwrap(), 96 << 30, false))
        .collect();
    let flash_state = flash.default_state_opts(32_768, 4);
    let v2_formats = StageFormats::resolve(
        &flash,
        FormatVars {
            moe_v2: Some("1"),
            ..FormatVars::default()
        },
    )
    .unwrap();
    let flash_req = PlacementRequest::from_spec_with_formats(
        &flash,
        SpecPlacementOpts {
            state: flash_state,
            max_step_rows: 32,
            tile_rows: 1024,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: true,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
        },
        flash_budgets,
        &v2_formats,
    )
    .unwrap();
    let flash_pl = plan_placement(&flash_req).unwrap();
    let gdp_flash = GdpGeometry::from_config(&flash.gdp, flash.norm_eps).unwrap();
    let dsa_flash = DsaGeometry::from_spec(
        &flash,
        &flash.dsa,
        flash_state.kv_format,
        flash_state.indexer_format,
    )
    .unwrap();

    let sls_4x4 = [
        PackedLaneSlice { lane: 0, row_offset: 0, row_count: 4, start_pos: 64, ctx_bucket: 2_048 },
        PackedLaneSlice { lane: 1, row_offset: 4, row_count: 4, start_pos: 128, ctx_bucket: 2_048 },
        PackedLaneSlice { lane: 2, row_offset: 8, row_count: 4, start_pos: 192, ctx_bucket: 2_048 },
        PackedLaneSlice { lane: 3, row_offset: 12, row_count: 4, start_pos: 256, ctx_bucket: 2_048 },
    ];

    let mut total_flash_v2 = 0u32;
    for stage in &flash_pl.stages {
        let fx = build_stage_fixture(
            "Flash",
            &flash,
            &flash_pl,
            stage,
            flash_state,
            32,
            true,
            &v2_formats,
        );
        let stage_v2 = fx.v2_weights.len() as u32;
        assert!(stage_v2 > 0);
        total_flash_v2 += stage_v2;
        let is_last = stage.rank + 1 == flash_pl.stages.len();
        let (bound_lanes, _lane_spans) = bind_lanes_and_spans(&fx, &[0, 1, 2, 3]);
        let data_bufs = [fx.backing, fx.v2_backing, sram_arena, words_buf];
        let launch_bufs = [fx.backing, fx.v2_backing, sram_arena, words_buf, n2_code, n3_code];
        let launcher = BoundaryPinnedLauncher {
            n2: HostLauncher { buffers: &launch_bufs, code_base: n2_code, auth: &n2_auth },
            bufs: &launch_bufs,
            n3_code,
            kernels_dir,
            pinned_texts: &pinned_texts,
        };
        let key_4x4 =
            PackedProgramKey::from_slices(&sls_4x4, 0, is_last, ExpertClass::Writing).unwrap();

        for pair_caps in [[sram_b_caps, sram_b_caps], [CAP_ALL, CAP_ALL], [0, 0]] {
            let mut routes = Routes::new(words_buf);
            let planned = plan_packed_stage_writing(
                &launcher,
                &flash,
                &fx.arena_steps,
                fx.backing,
                Some(sram_arena),
                &bound_lanes,
                gdp_flash,
                dsa_flash,
                &fx.dense_cfgs,
                &fx.moe_cfgs,
                &fx.v2_weights,
                &fx.gdp_map,
                &fx.sp_map,
                &key_4x4,
                16,
                true,
                |_| Ok(()),
            )
            .unwrap();
            let borrowed_pinned = pinned_texts.borrow();
            let pinned_auth = build_staged_pinned(&borrowed_pinned);
            let all_staged: Vec<_> = n2_auth
                .iter()
                .enumerate()
                .map(|(i, k)| (n2_code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).unwrap(), k))
                .chain(pinned_auth.iter().enumerate().map(|(i, k)| {
                    (n3_code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).unwrap(), k)
                }))
                .collect();
            let mut counts = V2MoeBlockCounts::default();
            let mut wide_v2 = 0usize;
            for unit in &planned.units {
                match unit {
                    StageDecodeUnit::Plain(grp) => {
                        assert!(grp.nodes.iter().all(|n| !matches!(n.op, Operation::CompactMme(_))));
                        let wired =
                            Dag::with_tiled_reuse(grp.nodes.clone(), &data_bufs, &grp.reuse)
                                .unwrap();
                        assert!(Dag::tiled_window_pages(&wired, &grp.reuse, 128).is_ok());
                        if pair_caps == [sram_b_caps, sram_b_caps] {
                            let plain_dag = Dag::new_tiled_mixed_routed_reusing(
                                &wired,
                                &data_bufs,
                                &grp.reuse,
                                commands,
                                &all_staged,
                                &pool,
                                CompactOwner { table: table_buf, depth: 0x7fff, caps: CAP_ALL },
                            )
                            .unwrap();
                            assert!(
                                plain_dag
                                    .window_increments()
                                    .iter()
                                    .all(|&n| (1..0x7fff).contains(&n))
                            );
                        }
                    }
                    &StageDecodeUnit::WideMoe { stage_block_idx, block_idx, scratch, .. } => {
                        let _ = open_writing_wide_moe_unit(
                            ExpertClass::Writing,
                            16,
                            stage_block_idx,
                            block_idx,
                            scratch,
                            &fx.arena_steps,
                            fx.backing,
                            Some(sram_arena),
                            &BTreeMap::new(),
                            &fx.moe_cfgs,
                            &fx.v2_weights,
                            Some(&mut routes),
                            pair_caps,
                            &mut counts,
                            &mut wide_v2,
                        )
                        .unwrap();
                    }
                }
            }
            counts.finish_with_embedded(fx.v2_weights.len(), wide_v2);
            assert_eq!(wide_v2, 0, "Flash s{} 4x4 top-k=10 must stay single-chunk embedded", stage.rank);
            assert_eq!(routes.taken_bytes(), 0, "embedded static writing must allocate 0 route bytes");
            assert_eq!(
                counts,
                V2MoeBlockCounts { routed: 0, static_wide: 0, static_short: stage_v2 },
                "Flash s{} 4x4 writing counts must be embedded static_short for caps={pair_caps:#x?}",
                stage.rank
            );
        }

        // Unified single-lane writing boundary on Flash stage 0: T=16 stays embedded static_short,
        // while T=32 crosses `vp.n_chunks() > 1` into `StageDecodeUnit::WideMoe` (`routed=stage_v2`
        // when caps are ON, `static_wide=stage_v2` when caps are OFF).
        if stage.rank == 0 {
            let mut prefill_stats = V2MoeSelectionStats::default();
            prefill_stats.note_compiled(V2MoeProgramKind::Routed, u64::from(stage_v2));
            prefill_stats.note_executed(V2MoeProgramKind::Routed, 8 * u64::from(stage_v2));
            let mut writing_stats = V2MoeSelectionStats::default();

            for (sub_rows, pair_caps, want_counts, want_route_nonzero) in [
                (16u32, [sram_b_caps, sram_b_caps], V2MoeBlockCounts { routed: 0, static_wide: 0, static_short: stage_v2 }, false),
                (16u32, [0, 0], V2MoeBlockCounts { routed: 0, static_wide: 0, static_short: stage_v2 }, false),
                (32u32, [sram_b_caps, sram_b_caps], V2MoeBlockCounts { routed: stage_v2, static_wide: 0, static_short: 0 }, true),
                (32u32, [0, 0], V2MoeBlockCounts { routed: 0, static_wide: stage_v2, static_short: 0 }, false),
            ] {
                let ukey = DecodeProgramKey {
                    lane: 0,
                    sub_rows,
                    border_row_offset: 0,
                    ctx_bucket: 2_048,
                    want_all_logits: false,
                    expert_class: ExpertClass::Writing,
                };
                let mut routes = Routes::new(words_buf);
                let planned_u = plan_unified_live(
                    &launcher,
                    &flash,
                    &fx.arena_steps,
                    fx.backing,
                    Some(sram_arena),
                    &bound_lanes[0],
                    gdp_flash,
                    dsa_flash,
                    &fx.dense_cfgs,
                    &fx.moe_cfgs,
                    &fx.v2_weights,
                    &fx.gdp_map,
                    &fx.sp_map,
                    ukey,
                    true,
                    None,
                    |_| Ok(()),
                )
                .unwrap();
                // Cross-check direct `decode_stage_join::plan_unified_stage_writing` agrees in unit count.
                let direct_u = plan_unified_stage_writing(
                    &launcher,
                    &flash,
                    &fx.arena_steps,
                    fx.backing,
                    Some(sram_arena),
                    &bound_lanes[0],
                    gdp_flash,
                    dsa_flash,
                    &fx.dense_cfgs,
                    &fx.moe_cfgs,
                    &fx.v2_weights,
                    &fx.gdp_map,
                    &fx.sp_map,
                    ukey,
                    true,
                    None,
                    |_| Ok(()),
                )
                .unwrap();
                assert_eq!(planned_u.units.len(), direct_u.units.len());

                let mut u_counts = V2MoeBlockCounts::default();
                let mut u_wide = 0usize;
                let mut checked_first_u_wide = false;
                for unit in &planned_u.units {
                    if let &StageDecodeUnit::WideMoe {
                        stage_block_idx,
                        block_idx,
                        r_block_in,
                        r_post_mixer,
                        r_out,
                        scratch,
                    } = unit
                    {
                        let (mw, sched) = open_writing_wide_moe_unit(
                            ExpertClass::Writing,
                            sub_rows,
                            stage_block_idx,
                            block_idx,
                            scratch,
                            &fx.arena_steps,
                            fx.backing,
                            Some(sram_arena),
                            &BTreeMap::new(),
                            &fx.moe_cfgs,
                            &fx.v2_weights,
                            Some(&mut routes),
                            pair_caps,
                            &mut u_counts,
                            &mut u_wide,
                        )
                        .unwrap();
                        if !checked_first_u_wide {
                            checked_first_u_wide = true;
                            let m_cfg = &fx.moe_cfgs[&block_idx];
                            let borrowed_pinned = pinned_texts.borrow();
                            let pinned_auth = build_staged_pinned(&borrowed_pinned);
                            let all_staged: Vec<_> = n2_auth
                                .iter()
                                .enumerate()
                                .map(|(i, k)| {
                                    (
                                        n2_code
                                            .subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES)
                                            .unwrap(),
                                        k,
                                    )
                                })
                                .chain(pinned_auth.iter().enumerate().map(|(i, k)| {
                                    (
                                        n3_code
                                            .subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES)
                                            .unwrap(),
                                        k,
                                    )
                                }))
                                .collect();
                            let mut saw_compact = false;
                            for pi in 0..sched.program_count() {
                                let nodes_p = sched
                                    .emit_program(
                                        pi,
                                        &launcher.n2,
                                        m_cfg,
                                        &mw,
                                        r_block_in,
                                        r_post_mixer,
                                        r_out,
                                    )
                                    .unwrap();
                                let reuse_p = sched.reuse_spans(pi);
                                let wired_p =
                                    Dag::with_tiled_reuse(nodes_p, &data_bufs, reuse_p).unwrap();
                                saw_compact |= wired_p
                                    .iter()
                                    .any(|n| matches!(n.op, Operation::CompactMme(_)));
                                let dag_p = Dag::new_tiled_mixed_routed_reusing(
                                    &wired_p,
                                    &data_bufs,
                                    reuse_p,
                                    commands,
                                    &all_staged,
                                    &pool,
                                    CompactOwner {
                                        table: table_buf,
                                        depth: 128,
                                        caps: if want_route_nonzero { sram_b_caps } else { CAP_ALL },
                                    },
                                )
                                .unwrap();
                                assert!(dag_p
                                    .window_increments()
                                    .iter()
                                    .all(|&n| (1..128).contains(&n)));
                            }
                            assert_eq!(saw_compact, want_route_nonzero);
                        }
                    }
                }
                u_counts.finish_with_embedded(fx.v2_weights.len(), u_wide);
                assert_eq!(u_counts, want_counts, "Flash unified T={sub_rows} caps={pair_caps:#x?}");
                assert_eq!(routes.taken_bytes() > 0, want_route_nonzero);
                if sub_rows == 16 && pair_caps[0] == sram_b_caps {
                    writing_stats.note_compiled_counts(u_counts);
                    writing_stats.note_executed_counts(u_counts);
                }
            }
            let total_stats = prefill_stats.plus(writing_stats);
            assert_eq!(total_stats.executed_routed, 8 * u64::from(stage_v2));
            assert_eq!(total_stats.executed_static_short, u64::from(stage_v2));
            assert_eq!(writing_stats.executed_routed, 0);
        }
    }
    assert_eq!(total_flash_v2, 36);

    // 2. Live 1-card Nano (`top_k = 10`) packed 4 lanes x 4 rows (`total_rows = 16`) stays
    //    single-chunk embedded static (`n_slots * 16 <= 2,592 <= 4,096`, `vp.n_chunks() == 1`)
    //    and binds all real pinned `.o` objects. Below that, a synthetic `top_k = 16` planner
    //    fixture (`n_slots * 16 = 258 * 16 = 4,128 > 4,096`, `vp.n_chunks() == 2`) verifies
    //    `StageDecodeUnit::WideMoe` selection inside `PACKED_STEP_DEFAULT_ROWS = 16` together with
    //    expected `nc_route_gaudi2.o` (`top_k in 1..=12`) launch-bind rejection.
    let nano = nano_spec_for_tests();
    let nano_budgets = vec![CardBudget::from_dram_bytes(
        PciAddr::parse("01:00.0").unwrap(),
        96 << 30,
        false,
    )];
    let nano_state = nano.default_state_opts(32_768, 4);
    let nano_req = PlacementRequest::from_spec_with_formats(
        &nano,
        SpecPlacementOpts {
            state: nano_state,
            max_step_rows: 16,
            tile_rows: 1024,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: true,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
        },
        nano_budgets,
        &v2_formats,
    )
    .unwrap();
    let nano_pl = plan_placement(&nano_req).unwrap();
    let gdp_nano = GdpGeometry::from_config(&nano.gdp, nano.norm_eps).unwrap();
    let dsa_nano = DsaGeometry::from_spec(
        &nano,
        &nano.dsa,
        nano_state.kv_format,
        nano_state.indexer_format,
    )
    .unwrap();
    let nfx = build_stage_fixture(
        "Nano",
        &nano,
        &nano_pl,
        &nano_pl.stages[0],
        nano_state,
        16,
        true,
        &v2_formats,
    );
    let n_v2 = nfx.v2_weights.len() as u32;
    assert!(n_v2 > 0);
    let (n_bound, _n_lane_spans) = bind_lanes_and_spans(&nfx, &[0, 1, 2, 3]);
    let n_data_bufs = [nfx.backing, nfx.v2_backing, sram_arena, words_buf];
    let n_launch_bufs = [nfx.backing, nfx.v2_backing, sram_arena, words_buf, n2_code, n3_code];
    let n_launcher = BoundaryPinnedLauncher {
        n2: HostLauncher { buffers: &n_launch_bufs, code_base: n2_code, auth: &n2_auth },
        bufs: &n_launch_bufs,
        n3_code,
        kernels_dir,
        pinned_texts: &pinned_texts,
    };
    let n_key_4x4 = PackedProgramKey::from_slices(&sls_4x4, 0, true, ExpertClass::Writing).unwrap();

    // Live Nano also has top_k = 10 (`n_slots * 16 <= 2,592 <= 4,096`), so live 4x4 packed writing
    // stays single-chunk embedded static (`static_short = n_v2`, 0 route bytes) too.
    {
        let routes = Routes::new(words_buf);
        let planned_live = plan_packed_stage_writing(
            &n_launcher,
            &nano,
            &nfx.arena_steps,
            nfx.backing,
            Some(sram_arena),
            &n_bound,
            gdp_nano,
            dsa_nano,
            &nfx.dense_cfgs,
            &nfx.moe_cfgs,
            &nfx.v2_weights,
            &nfx.gdp_map,
            &nfx.sp_map,
            &n_key_4x4,
            16,
            true,
            |_| Ok(()),
        )
        .unwrap();
        assert!(planned_live.units.iter().all(|u| matches!(u, StageDecodeUnit::Plain(_))));
        assert_eq!(routes.taken_bytes(), 0);
        let borrowed_pinned = pinned_texts.borrow();
        let pinned_auth = build_staged_pinned(&borrowed_pinned);
        let all_staged: Vec<_> = n2_auth
            .iter()
            .enumerate()
            .map(|(i, k)| (n2_code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).unwrap(), k))
            .chain(pinned_auth.iter().enumerate().map(|(i, k)| {
                (n3_code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).unwrap(), k)
            }))
            .collect();
        for unit in &planned_live.units {
            if let StageDecodeUnit::Plain(grp) = unit {
                let wired =
                    Dag::with_tiled_reuse(grp.nodes.clone(), &n_data_bufs, &grp.reuse).unwrap();
                let plain_dag = Dag::new_tiled_mixed_routed_reusing(
                    &wired,
                    &n_data_bufs,
                    &grp.reuse,
                    commands,
                    &all_staged,
                    &pool,
                    CompactOwner { table: table_buf, depth: 0x7fff, caps: CAP_ALL },
                )
                .unwrap();
                assert!(
                    plain_dag
                        .window_increments()
                        .iter()
                        .all(|&n| (1..0x7fff).contains(&n))
                );
            }
        }
    }

    // When `top_k = 16` at 4x4 (`n_slots * 16 = 258 * 16 = 4,128 > 4,096`, `vp.n_chunks() == 2`),
    // `plan_packed_stage_writing` splits V2 blocks into `StageDecodeUnit::WideMoe`, selecting
    // routed `CompactTrain::fp32_with_layout` when caps are ON and `static_wide` when caps are OFF.
    let mut moe_cfgs_k16 = nfx.moe_cfgs.clone();
    for cfg in moe_cfgs_k16.values_mut() {
        cfg.top_k = 16;
    }

    for (pair_caps, want_counts, want_compact) in [
        (
            [sram_b_caps, sram_b_caps],
            V2MoeBlockCounts { routed: n_v2, static_wide: 0, static_short: 0 },
            true,
        ),
        (
            [CAP_ALL, CAP_ALL],
            V2MoeBlockCounts { routed: 0, static_wide: n_v2, static_short: 0 },
            false,
        ),
        (
            [0, 0],
            V2MoeBlockCounts { routed: 0, static_wide: n_v2, static_short: 0 },
            false,
        ),
    ] {
        let mut routes = Routes::new(words_buf);
        let planned = plan_packed_stage_writing(
            &n_launcher,
            &nano,
            &nfx.arena_steps,
            nfx.backing,
            Some(sram_arena),
            &n_bound,
            gdp_nano,
            dsa_nano,
            &nfx.dense_cfgs,
            &moe_cfgs_k16,
            &nfx.v2_weights,
            &nfx.gdp_map,
            &nfx.sp_map,
            &n_key_4x4,
            16,
            true,
            |_| Ok(()),
        )
        .unwrap();
        let mut counts = V2MoeBlockCounts::default();
        let mut wide_v2 = 0usize;
        let mut checked_first_n_wide = false;
        for unit in &planned.units {
            if let &StageDecodeUnit::WideMoe {
                stage_block_idx,
                block_idx,
                r_block_in,
                r_post_mixer,
                r_out,
                scratch,
            } = unit
            {
                let (mw, sched) = open_writing_wide_moe_unit(
                    ExpertClass::Writing,
                    16,
                    stage_block_idx,
                    block_idx,
                    scratch,
                    &nfx.arena_steps,
                    nfx.backing,
                    Some(sram_arena),
                    &BTreeMap::new(),
                    &moe_cfgs_k16,
                    &nfx.v2_weights,
                    Some(&mut routes),
                    pair_caps,
                    &mut counts,
                    &mut wide_v2,
                )
                .unwrap();
                assert_eq!(sched.has_v2_compact(), want_compact);
                if want_compact && !checked_first_n_wide {
                    checked_first_n_wide = true;
                    // `nc_route_gaudi2.o`'s launch contract restricts `top_k` to `1..=12`, so
                    // emitting synthetic `top_k = 16` router launches must fail closed at bind time.
                    let m_cfg = &moe_cfgs_k16[&block_idx];
                    let err = sched
                        .emit_program(0, &n_launcher.n2, m_cfg, &mw, r_block_in, r_post_mixer, r_out)
                        .err()
                        .expect("synthetic top_k=16 launch must fail closed");
                    assert!(err.contains("nc_route_gaudi2.o"), "unexpected err: {err}");
                }
            }
        }
        counts.finish_with_embedded(nfx.v2_weights.len(), wide_v2);
        assert_eq!(wide_v2 as u32, n_v2);
        assert_eq!(counts, want_counts, "packed 4x4 top-k=16 caps={pair_caps:#x?}");
        assert_eq!(routes.taken_bytes() > 0, want_compact);
    }

    if let Some(dir) = kernels_dir {
        let texts = pinned_texts.borrow();
        let pinned_auth = build_staged_pinned(&texts);
        audit_real_bound_objects(dir, &n2_auth, &texts, &pinned_auth);
    }
}

fn audit_real_bound_objects(
    dir: &std::path::Path,
    n2_auth: &[g2cf_exec::tpc::Authenticated<'_>],
    texts: &crate::engine::direct_abi::Texts,
    pinned_auth: &[g2cf_exec::tpc::Authenticated<'_>],
) {
    use crate::engine::direct_abi::admit_object;
    use crate::engine::nemochonk::experts::direct_kernels::K;
    use g2cf_exec::{kernel::Kernel, tpc::KernelSpec};
    use std::collections::BTreeSet;

    let dummy_image = Kernel::binary(&[0u8; 32]).unwrap().image();
    assert_eq!(n2_auth.len(), DEFS.len());
    assert_eq!(pinned_auth.len(), texts.pinned.len());
    assert!(
        !texts.files.is_empty() && !texts.pinned.is_empty(),
        "real-object boundary run must authenticate pinned kernel .o files from {}",
        dir.display()
    );

    let mut table_direct = BTreeSet::new();
    let mut table_h6 = BTreeSet::new();
    for (i, def) in DEFS.iter().enumerate() {
        let blob = std::fs::read(dir.join(def.file))
            .unwrap_or_else(|e| panic!("read {}: {e}", dir.join(def.file).display()));
        let elf =
            Kernel::elf(&blob, ".text").unwrap_or_else(|e| panic!("Kernel::elf {}: {e}", def.file));
        let elf_image = elf.image();
        assert_ne!(
            elf_image, dummy_image,
            "{} ELF .text must not match empty stand-in",
            def.file
        );
        let spec = KernelSpec {
            text_sha384: def.pin,
            operands: def.operands,
            scalar_words: def.scalars,
            validate: def.validate,
        };
        // Check `needs_h6()` on the authentic `.o` BEFORE `host_kernel` can substitute `[0; 32]`.
        let pre_sub = admit_object(def.file, spec, &blob, None)
            .unwrap_or_else(|e| panic!("pre-substitution admit_object {}: {e}", def.file));
        assert_eq!(pre_sub.image(), elf_image, "{} pre-sub image != ELF .text", def.file);
        if pre_sub.needs_h6() {
            assert_eq!(
                n2_auth[i].image(),
                dummy_image,
                "{} genuinely needs H6; host_kernel must substitute stand-in offline",
                def.file
            );
            table_h6.insert(def.file);
        } else {
            assert!(!n2_auth[i].needs_h6(), "{} bound needs_h6 mismatch", def.file);
            assert_eq!(
                n2_auth[i].image(),
                elf_image,
                "{} bound Authenticated.image() must match pinned ELF .text byte-for-byte",
                def.file
            );
            table_direct.insert(def.file);
        }
    }

    // All V2 FP8-143 routed/static MoE, router, MXFP4 dequant, and FP8 quant/descale kernels use
    // zero SFU lookups (`!pre_sub.needs_h6()`) and bind their exact pinned ELF `.text` bytes.
    for k in [
        K::NcRoute,
        K::V2DeqFp8W1,
        K::V2DeqFp8W2,
        K::V2Split2Row,
        K::V2Relu2Split,
        K::V2Comb2Row,
        K::V2RoutePlan,
        K::V2PlanCount,
        K::V2PlanPlace,
        K::V2CopyFp8W1,
        K::V2CopyFp8W2,
        K::NcBf16ToFp8Row,
        K::NcFp8DescaleBf16,
        K::V2RoutePlanR,
        K::V2PlanPlaceR,
    ] {
        assert!(
            table_direct.contains(k.file()) && !table_h6.contains(k.file()),
            "{} must be verified !needs_h6 before substitution and bind real ELF .text",
            k.file()
        );
    }

    let mut pinned_direct = BTreeSet::new();
    let mut pinned_h6 = BTreeSet::new();
    for (slot, &(p, words)) in texts.pinned.iter().enumerate() {
        let disk_blob = std::fs::read(dir.join(p.file))
            .unwrap_or_else(|e| panic!("read pinned {}: {e}", dir.join(p.file).display()));
        let blob = &texts.files[p.file];
        assert_eq!(blob, &disk_blob, "cached pinned bytes != disk bytes for {}", p.file);
        let elf = Kernel::elf(blob, ".text")
            .unwrap_or_else(|e| panic!("Kernel::elf pinned {}: {e}", p.file));
        let elf_image = elf.image();
        assert_ne!(
            elf_image, dummy_image,
            "pinned {} ELF .text must not match empty stand-in",
            p.file
        );
        // Check `needs_h6()` on the authentic `Pinned` `.o` BEFORE `host_kernel` substitution.
        let pre_sub = p
            .authenticate(blob, words)
            .unwrap_or_else(|e| panic!("pre-substitution Pinned::authenticate {}: {e}", p.file));
        assert_eq!(pre_sub.image(), elf_image, "pinned {} pre-sub image != ELF .text", p.file);
        if pre_sub.needs_h6() {
            assert_eq!(
                pinned_auth[slot].image(),
                dummy_image,
                "pinned {} (slot {slot}) genuinely needs H6; host_kernel must substitute stand-in offline",
                p.file
            );
            pinned_h6.insert(p.file);
        } else {
            assert!(
                !pinned_auth[slot].needs_h6(),
                "pinned {} (slot {slot}) bound needs_h6 mismatch",
                p.file
            );
            assert_eq!(
                pinned_auth[slot].image(),
                elf_image,
                "pinned {} (slot {slot}) bound Authenticated.image() must match pinned ELF .text byte-for-byte",
                p.file
            );
            pinned_direct.insert(p.file);
        }
    }
    assert!(
        !pinned_direct.is_empty(),
        "expected non-H6 staged Pinned kernels to bind real ELF .text directly"
    );
    // Any `Pinned` kernel must be either byte-identical direct `.text` or genuinely `needs_h6`, never both.
    assert!(pinned_direct.is_disjoint(&pinned_h6));
    assert!(table_direct.is_disjoint(&table_h6));
    assert_eq!(
        table_h6,
        BTreeSet::from([
            "ga_rmsnorm_gaudi2.o",
            "mxfp4_mv_w1_gaudi2.o",
            "nc_relu2_fp8_gaudi2.o",
            "nc_relu2_gaudi2.o",
            "nc_relu2_p2_gaudi2.o",
        ]),
        "unexpected change in table DEFS H6 SFU stand-in set"
    );
    assert_eq!(
        pinned_h6,
        BTreeSet::from([
            "dsa_idx_prep_gaudi2.o",
            "dsa_layernorm_gaudi2.o",
            "dsa_out_gaudi2.o",
            "gdp_gate_gaudi2.o",
            "gdp_post_gaudi2.o",
            "gdp_preps_gaudi2.o",
        ]),
        "unexpected change in staged Pinned H6 SFU stand-in set"
    );

    eprintln!(
        "[packed_v2_real_objects] table: {}/{} direct .text (h6_standin={table_h6:?}); pinned: {}/{} files ({} launch slots) direct .text (h6_standin={pinned_h6:?}) from {}",
        table_direct.len(),
        DEFS.len(),
        pinned_direct.len(),
        texts.files.len(),
        texts.pinned.len(),
        dir.display()
    );
}
