//! Host tests for batched Stage-3 `MtpDraft` (`M = 2..=4`).

use super::mtp::{MtpCtrlLayout, MtpDecodeUnit, MtpDraftHeadMode};
use super::mtp_batch::{
    batch_chunk_sizes, plan_cached_mtp_batch_program, MtpBatchCtrlLayout, MtpBatchDraftInput,
    MtpBatchKey, MtpBatchLaneKey,
};
use super::mtp_compile::bind_mtp_v2;
use super::stage_plan::PinnedLauncher;
use super::tests::v2_drafter_experts;
use crate::engine::direct_abi::{host_kernel, host_table, Pinned};
use crate::engine::draft_shortlist::{groups, pack_draft_sample_ctrl, pack_draft_sample_ctrl_greedy};
use crate::engine::nemochonk::cards::pci::PciAddr;
use crate::engine::nemochonk::cards::placement::{
    plan_placement, CardBudget, PlacementRequest, SpecPlacementOpts,
};
use crate::engine::nemochonk::cards::stage_loader::{FormatVars, StageArenaPlan, StageFormats};
use crate::engine::nemochonk::experts::direct_kernels::{HostLauncher, KernelLauncher, DEFS, K};
use crate::engine::nemochonk::experts::moe::MtpMoeConfig;
use crate::engine::nemochonk::experts::weights::DensePrecision;
use crate::engine::nemochonk::sparse::DsaGeometry;
use crate::engine::nemochonk::spec::{
    tests::flash_spec_for_tests, IndexerCacheFormat, KvCacheFormat,
};
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::arena::{Arena, Span, CACHE_LINE, SRAM_BYTES};
use g2cf_exec::packets::dag::{Dag, Operation};
use g2cf_exec::runtime::dag::MAX_STOCK_SHARED_BYTES;
use g2cf_exec::tpc::{Cache, IndexSpace, Launch, Tensor, KERNEL_BYTES};
use std::cell::RefCell;
use std::collections::BTreeSet;

const STOCK_COMPLETION_DEPTH: u32 = 128;
const STOCK_SHARED_PAGES: usize = (MAX_STOCK_SHARED_BYTES / 4096) as usize;

struct HostPinnedLauncher<'a> {
    inner: HostLauncher<'a>,
    buffers: Vec<Span>,
    pinned_code: Span,
    recorded_tpc_spans: RefCell<Vec<Vec<Span>>>,
}

impl<'a> HostPinnedLauncher<'a> {
    fn new(inner: HostLauncher<'a>, buffers: Vec<Span>, pinned_code: Span) -> Self {
        Self {
            inner,
            buffers,
            pinned_code,
            recorded_tpc_spans: RefCell::new(Vec::new()),
        }
    }
}

impl KernelLauncher for HostPinnedLauncher<'_> {
    fn launch(
        &self,
        k: K,
        views: &[(Span, &[u32])],
        scalars: &[u32],
        space: IndexSpace,
    ) -> Result<Launch, String> {
        self.recorded_tpc_spans
            .borrow_mut()
            .push(views.iter().map(|(s, _)| *s).collect());
        self.inner.launch(k, views, scalars, space)
    }
}

impl PinnedLauncher for HostPinnedLauncher<'_> {
    fn launch_pinned(
        &self,
        p: &Pinned,
        tensors: &[Tensor],
        scalars: &[u32],
    ) -> Result<Launch, String> {
        self.recorded_tpc_spans
            .borrow_mut()
            .push(tensors.iter().map(|t| t.buffer).collect());
        let k = host_kernel(p.spec, None, None)
            .map_err(|e| format!("host_kernel {}: {e}", p.file))?;
        let code = self
            .pinned_code
            .subspan(0, KERNEL_BYTES)
            .map_err(|e| e.to_string())?;
        k.launch(&self.buffers, code, tensors, scalars, p.space, Cache::Prefetch)
            .map_err(|e| format!("host launch_pinned {}: {e:?}", p.file))
    }
}

fn flash_stage3_setup(
    ctx_cap: u64,
    lanes: usize,
    kv_fmt: KvCacheFormat,
    idx_fmt: IndexerCacheFormat,
    vars: FormatVars<'_>,
) -> (
    crate::engine::nemochonk::spec::NemoChonkSpec,
    StageArenaPlan,
    DsaGeometry,
    Vec<MtpMoeConfig>,
) {
    let spec = flash_spec_for_tests();
    let formats = StageFormats::resolve(&spec, vars).unwrap();
    let cards: Vec<CardBudget> = (0..4)
        .map(|i| CardBudget::test_hl225(PciAddr::parse(&format!("0000:1{i}:00.0")).unwrap()))
        .collect();
    let state_opts = spec
        .default_state_opts(ctx_cap, lanes as u64)
        .with_cache_formats(Some(kv_fmt), Some(idx_fmt));
    let req = PlacementRequest::from_spec_with_formats(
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
        cards,
        &formats,
    )
    .unwrap();
    let plan = plan_placement(&req).unwrap();
    let stage3 = &plan.stages[3];
    let arena = StageArenaPlan::plan_with_formats(&spec, &plan, stage3, state_opts, 1024, 2, 8, &formats).unwrap();

    let mtp_geom = DsaGeometry::from_spec(
        &spec,
        &spec.mtp.as_ref().unwrap().dsa,
        arena.lane_state.mtp_kv_format,
        arena.lane_state.mtp_indexer_format,
    )
    .unwrap();
    let (_, mp) = arena.mtp.as_ref().unwrap();
    let moe: Vec<_> = mp
        .layers
        .iter()
        .map(|(_, l)| {
            MtpMoeConfig::from_spec_with_precision(&spec, l.layer_idx, mp.proj_precision).unwrap()
        })
        .collect();
    (spec, arena, mtp_geom, moe)
}

#[test]
fn flash_4hpu_batched_mtp_draft_binds_m2_m3_m4_across_heads_and_kv_formats() {
    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_arena = Arena::sram(SRAM_BYTES).unwrap();
    let sram = sram_arena.backing();

    let cases: &[(&str, KvCacheFormat, MtpDraftHeadMode, Option<&str>)] = &[
        ("bf16kv-FullBf16", KvCacheFormat::Bf16, MtpDraftHeadMode::FullBf16, None),
        ("fp8kv-FullBf16", KvCacheFormat::Fp8Group128F32Scale, MtpDraftHeadMode::FullBf16, None),
        ("bf16kv-FullFp8", KvCacheFormat::Bf16, MtpDraftHeadMode::FullFp8, Some("full-fp8")),
        (
            "fp8kv-FullFp8",
            KvCacheFormat::Fp8Group128F32Scale,
            MtpDraftHeadMode::FullFp8,
            Some("full-fp8"),
        ),
        (
            "fp8kv-ShortlistFp8",
            KvCacheFormat::Fp8Group128F32Scale,
            MtpDraftHeadMode::ShortlistFp8,
            Some("65536"),
        ),
        ("bf16kv-Grouped", KvCacheFormat::Bf16, MtpDraftHeadMode::Grouped, Some("groups")),
        (
            "fp8kv-Grouped",
            KvCacheFormat::Fp8Group128F32Scale,
            MtpDraftHeadMode::Grouped,
            Some("groups"),
        ),
    ];

    for &(label, kv_fmt, head_mode, draft_head) in cases {
        let (spec, mut arena, mtp_geom, moe) = flash_stage3_setup(
            262_144,
            4,
            kv_fmt,
            IndexerCacheFormat::Fp8Group128,
            FormatVars { draft_head, ..FormatVars::default() },
        );
        assert_eq!(MtpDraftHeadMode::of(&arena.mtp.as_ref().unwrap().1, spec.vocab_size), head_mode, "{label}");
        if let Some(sm) = arena.step_mem {
            arena.scratch = sm.scratch;
        }
        let backing = Arena::hbm(
            0x1001_6008_0000_0000,
            arena.total_hbm_bytes.next_multiple_of(4096),
        )
        .unwrap()
        .backing();
        let state_span = arena.state_arena.bind(backing).unwrap();
        let all_lanes: Vec<BoundLaneState> = (0..4u32)
            .map(|l| {
                let ls = arena.lane_state.lane_span(state_span, l).unwrap();
                arena.lane_state.bind_lane(ls).unwrap()
            })
            .collect();
        let n2_bufs = [backing, sram, n2_code];
        let allowed = [backing, sram];

        let (msl, mp) = arena.mtp.as_ref().unwrap();
        let mw = mp.bind(msl.bind(backing).unwrap()).unwrap();
        let linear_addr = mw.linear.address();
        let wo_addr = mw.layers[0].attn.wo.address();
        let sh1_addr = mw.layers[0].moe.shared_w1.address();
        let head_w_addr = match head_mode {
            MtpDraftHeadMode::FullBf16 => {
                let (hsl, hp) = arena.head.as_ref().unwrap();
                Some(hp.bind(hsl.bind(backing).unwrap()).unwrap().output_w.address())
            }
            MtpDraftHeadMode::FullFp8 | MtpDraftHeadMode::ShortlistFp8 => {
                Some(mw.draft_shortlist.unwrap().w_fp8.address())
            }
            MtpDraftHeadMode::Grouped => None,
        };

        for m in [2usize, 3, 4] {
            let launcher = HostPinnedLauncher::new(
                HostLauncher { buffers: &n2_bufs, code_base: n2_code, auth: &n2_auth },
                vec![backing, sram, n3_code],
                n3_code,
            );
            let lane_keys: Vec<MtpBatchLaneKey> = (0..m)
                .map(|i| MtpBatchLaneKey {
                    lane: i as u16,
                    ctx_bucket: 8_192,
                    searched: i % 2 == 1,
                })
                .collect();
            let batch_key = MtpBatchKey::new(&lane_keys, 3, head_mode).unwrap();
            let mut pinned = BTreeSet::new();
            let planned = plan_cached_mtp_batch_program(
                &launcher,
                &spec,
                &arena,
                backing,
                Some(sram),
                &[[true, true]],
                &all_lanes[..m],
                mtp_geom,
                &moe,
                &[],
                &batch_key,
                true,
                |p| {
                    pinned.insert(p.file);
                    Ok(())
                },
            )
            .unwrap_or_else(|e| panic!("{label} M={m}: plan failed: {e}"));

            assert_eq!(planned.units.len(), 1, "{label} M={m} must fuse into 1 PreparedDag");
            let MtpDecodeUnit::Plain(grp) = &planned.units[0] else {
                panic!("{label} M={m} expected Plain unit");
            };

            if matches!(kv_fmt, KvCacheFormat::Fp8Group128F32Scale) {
                assert!(pinned.contains("dsa_kv_write_fp8_gaudi2.o"));
                assert!(pinned.contains("dsa_gather_fp8_gaudi2.o"));
                assert!(!pinned.contains("dsa_kv_write_bf16_gaudi2.o"));
            } else {
                assert!(pinned.contains("dsa_kv_write_bf16_gaudi2.o"));
                assert!(pinned.contains("dsa_gather_bf16_gaudi2.o"));
                assert!(!pinned.contains("dsa_kv_write_fp8_gaudi2.o"));
            }

            // Prove shared weight matrices (`mtp.linear`, `wo`, `shared_w1`, and LM head) are read
            // ONCE per depth (3 times total across DraftChain(3)), NOT `3 * M` times!
            let count_gemm_weight = |addr: u64| -> usize {
                grp.nodes
                    .iter()
                    .filter(|n| match &n.op {
                        Operation::Gemm(g) => g.matrix_spans()[1].0 == addr,
                        _ => false,
                    })
                    .count()
            };
            assert_eq!(count_gemm_weight(linear_addr), 3, "{label} M={m}: mtp.linear 1x/depth");
            assert_eq!(count_gemm_weight(wo_addr), 3, "{label} M={m}: attn.wo 1x/depth");
            assert_eq!(count_gemm_weight(sh1_addr), 3, "{label} M={m}: shared_w1 1x/depth");
            if let Some(hw_addr) = head_w_addr {
                assert_eq!(
                    count_gemm_weight(hw_addr),
                    3,
                    "{label} M={m}: LM head weight must run 1x/depth (amortized {m}x)"
                );
            }

            let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &allowed, &grp.reuse)
                .unwrap_or_else(|e| panic!("{label} M={m}: with_tiled_reuse failed: {e:?}"));
            super::tests::check_bf16_burst(&wired, &allowed, &grp.reuse);
            let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH)
                .unwrap_or_else(|e| panic!("{label} M={m}: tiled_window_pages failed: {e:?}"));
            assert!(
                pages > 0 && pages < STOCK_SHARED_PAGES / 2,
                "{label} M={m}: pages {pages} exceeds half of {STOCK_SHARED_PAGES}"
            );
            eprintln!(
                "MTP_BATCH {label:18} M={m} d=3 | nodes={:4} pages={:3}/{STOCK_SHARED_PAGES}",
                wired.len(),
                pages,
            );
        }
    }
}

#[test]
fn flash_4hpu_batched_mtp_distinct_ctx_buckets_and_zero_cross_lane_bleed() {
    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram = Arena::sram(SRAM_BYTES).unwrap().backing();

    let (spec, mut arena, mtp_geom, moe) = flash_stage3_setup(
        1_048_576,
        4,
        KvCacheFormat::Fp8Group128F32Scale,
        IndexerCacheFormat::Fp8Group128,
        FormatVars::default(),
    );
    if let Some(sm) = arena.step_mem {
        arena.scratch = sm.scratch;
    }
    let backing = Arena::hbm(
        0x1001_6008_0000_0000,
        arena.total_hbm_bytes.next_multiple_of(4096),
    )
    .unwrap()
    .backing();
    let state_span = arena.state_arena.bind(backing).unwrap();
    let bound_lanes: Vec<BoundLaneState> = (0..4u32)
        .map(|l| {
            let ls = arena.lane_state.lane_span(state_span, l).unwrap();
            arena.lane_state.bind_lane(ls).unwrap()
        })
        .collect();
    let lane_spans: Vec<Span> = (0..4u32)
        .map(|l| arena.lane_state.lane_span(state_span, l).unwrap())
        .collect();

    // Mix 8K (single-stage), 32K (single-stage), 256K (two-stage), and 1M (two-stage) PLUS
    // mixed greedy (`searched=false`) and top_k/top_p (`searched=true`) in ONE M=4 batch!
    let mixed_lanes = [
        MtpBatchLaneKey { lane: 0, ctx_bucket: 8_192, searched: false },
        MtpBatchLaneKey { lane: 1, ctx_bucket: 32_768, searched: true },
        MtpBatchLaneKey { lane: 2, ctx_bucket: 262_144, searched: false },
        MtpBatchLaneKey { lane: 3, ctx_bucket: 1_048_576, searched: true },
    ];
    let key = MtpBatchKey::new(&mixed_lanes, 3, MtpDraftHeadMode::FullBf16).unwrap();

    let n2_bufs = [backing, sram, n2_code];
    let launcher = HostPinnedLauncher::new(
        HostLauncher { buffers: &n2_bufs, code_base: n2_code, auth: &n2_auth },
        vec![backing, sram, n3_code],
        n3_code,
    );
    let planned = plan_cached_mtp_batch_program(
        &launcher,
        &spec,
        &arena,
        backing,
        Some(sram),
        &[[true, true]],
        &bound_lanes,
        mtp_geom,
        &moe,
        &[],
        &key,
        true,
        |_| Ok(()),
    )
    .unwrap();

    // 1. Verify all control, carry, and token-out spans are 128-byte aligned and pairwise disjoint.
    let ctrl = &planned.ctrl;
    let mut fixed_spans = vec![ctrl.s_draft_tok0, ctrl.s_draft_h0];
    for d in 0..3 {
        fixed_spans.push(ctrl.s_h_carry[d]);
        for m in 0..4 {
            fixed_spans.push(ctrl.s_draft_cur_4[d][m]);
            fixed_spans.push(ctrl.s_draft_tok_out[d][m]);
        }
    }
    for m in 0..4 {
        fixed_spans.push(ctrl.s_draft_samp_ctrl[m]);
        fixed_spans.push(ctrl.s_draft_recent[m]);
    }
    for (i, a) in fixed_spans.iter().enumerate() {
        assert_eq!(a.address() % CACHE_LINE, 0, "ctrl span[{i}] not 128B aligned");
        assert!(!a.overlaps(ctrl.work_base), "ctrl span[{i}] overlaps work_base");
        for b in &fixed_spans[i + 1..] {
            assert!(!a.overlaps(*b), "ctrl spans overlap: {a:?} vs {b:?}");
        }
    }

    // 2. Verify zero cross-lane state bleed: no single TPC or GEMM op touches two different lanes!
    let MtpDecodeUnit::Plain(grp) = &planned.units[0] else {
        panic!("expected Plain unit");
    };
    let mut touched_lanes_count = [0usize; 4];
    for spans in launcher.recorded_tpc_spans.borrow().iter() {
        let mut op_lanes = BTreeSet::new();
        for &sp in spans {
            for (l, lspan) in lane_spans.iter().enumerate() {
                if lspan.overlaps(sp) {
                    op_lanes.insert(l);
                }
            }
        }
        assert!(
            op_lanes.len() <= 1,
            "cross-lane state bleed in TPC op: touched multiple lanes {op_lanes:?}"
        );
        if let Some(&l) = op_lanes.iter().next() {
            touched_lanes_count[l] += 1;
        }
    }
    for node in &grp.nodes {
        if let Operation::Gemm(g) = &node.op {
            let mut op_lanes = BTreeSet::new();
            for (addr, bytes) in g.matrix_spans() {
                if let Some(rel) = addr.checked_sub(backing.address()) {
                    if let Ok(sp) = backing.subspan(rel, bytes) {
                        for (l, lspan) in lane_spans.iter().enumerate() {
                            if lspan.overlaps(sp) {
                                op_lanes.insert(l);
                            }
                        }
                    }
                }
            }
            assert!(
                op_lanes.len() <= 1,
                "cross-lane state bleed in GEMM op: touched multiple lanes {op_lanes:?}"
            );
            if let Some(&l) = op_lanes.iter().next() {
                touched_lanes_count[l] += 1;
            }
        }
    }
    assert!(touched_lanes_count.iter().all(|&c| c >= 6));
    assert!(
        touched_lanes_count[3] > touched_lanes_count[0],
        "1M lane 3 ({}) must execute more indexer scan ops than 8K lane 0 ({})",
        touched_lanes_count[3],
        touched_lanes_count[0]
    );

    let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &[backing, sram], &grp.reuse).unwrap();
    let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH).unwrap();
    assert!(pages > 0 && pages < STOCK_SHARED_PAGES);
    eprintln!(
        "MTP_BATCH mixed [8K,32K,256K,1M] M=4 d=3 | nodes={} pages={}/{STOCK_SHARED_PAGES} lane_ops={:?}",
        wired.len(),
        pages,
        touched_lanes_count,
    );
}

#[test]
fn mtp_batch_ctrl_pack_unpack_tight_scratch_and_chunk_invariants() {
    // 1. Key validation rejects invalid counts, duplicates, zero depth/ctx_bucket.
    assert!(MtpBatchKey::new(&[], 3, MtpDraftHeadMode::FullBf16).is_err());
    assert!(MtpBatchKey::new(
        &[MtpBatchLaneKey { lane: 0, ctx_bucket: 8192, searched: false }],
        3,
        MtpDraftHeadMode::FullBf16
    )
    .is_err());
    assert!(MtpBatchKey::new(
        &[
            MtpBatchLaneKey { lane: 2, ctx_bucket: 8192, searched: false },
            MtpBatchLaneKey { lane: 2, ctx_bucket: 8192, searched: false },
        ],
        3,
        MtpDraftHeadMode::FullBf16
    )
    .is_err());
    assert!(MtpBatchKey::new(
        &[
            MtpBatchLaneKey { lane: 0, ctx_bucket: 0, searched: false },
            MtpBatchLaneKey { lane: 1, ctx_bucket: 8192, searched: false },
        ],
        3,
        MtpDraftHeadMode::FullBf16
    )
    .is_err());
    assert!(MtpBatchKey::new(
        &[
            MtpBatchLaneKey { lane: 0, ctx_bucket: 8192, searched: false },
            MtpBatchLaneKey { lane: 1, ctx_bucket: 8192, searched: false },
        ],
        0,
        MtpDraftHeadMode::FullBf16
    )
    .is_err());

    // 2. Pack/unpack parity against single-lane `MtpCtrlLayout::pack_draft` (exact greedy + seeded).
    let dim = 5632u32;
    let scratch = Arena::hbm(0x1001_6008_0000_0000, 64 << 20).unwrap().backing();
    let single_ctrl = MtpCtrlLayout::allocate(scratch, dim).unwrap();
    let batch_ctrl = MtpBatchCtrlLayout::allocate(scratch, dim, 3, 3).unwrap();

    let dev_seeded = crate::sampler::SampleParams {
        temperature: 0.7,
        top_k: 40,
        top_p: 0.9,
        min_p: 0.01,
        seed: 12345,
        ..Default::default()
    }
    .to_dev(262_144);
    let ctrl0 = pack_draft_sample_ctrl_greedy(10);
    let ctrl1 = pack_draft_sample_ctrl(&dev_seeded, 5000);
    let ctrl2 = pack_draft_sample_ctrl_greedy(100_000);
    let h0 = vec![0x3C00u16; dim as usize];
    let h1 = vec![0x4000u16; dim as usize];
    let h2 = vec![0x4200u16; dim as usize];
    let r0 = groups::RecentTiles::default();
    let r1 = groups::RecentTiles::default();
    let r2 = groups::RecentTiles::default();
    let inputs = [
        MtpBatchDraftInput {
            anchor_pos: 10,
            ctx_bucket: 8192,
            anchor_token: 42,
            anchor_h_bf16: &h0,
            sample_ctrl: &ctrl0,
            recent: &r0,
        },
        MtpBatchDraftInput {
            anchor_pos: 5000,
            ctx_bucket: 8192,
            anchor_token: 1337,
            anchor_h_bf16: &h1,
            sample_ctrl: &ctrl1,
            recent: &r1,
        },
        MtpBatchDraftInput {
            anchor_pos: 100_000,
            ctx_bucket: 131_072,
            anchor_token: 262_143,
            anchor_h_bf16: &h2,
            sample_ctrl: &ctrl2,
            recent: &r2,
        },
    ];
    let packed = batch_ctrl.pack_batch_draft(1_048_576, 262_144, &inputs).unwrap();

    for (m, inp) in inputs.iter().enumerate() {
        let single_packed = single_ctrl
            .pack_draft(
                inp.anchor_pos,
                3,
                1_048_576,
                inp.ctx_bucket,
                262_144,
                inp.anchor_token,
                inp.anchor_h_bf16,
                inp.sample_ctrl,
                inp.recent,
            )
            .unwrap();
        assert_eq!(&packed[m * 4..(m + 1) * 4], &single_packed[0..4]);
        for d in 0..3 {
            let b_off = batch_ctrl.draft_cur_off[d][m];
            let s_off = single_ctrl.draft_cur_off[d];
            assert_eq!(&packed[b_off..b_off + 4], &single_packed[s_off..s_off + 4]);
        }
        let b_sc = batch_ctrl.draft_samp_ctrl_off[m];
        let s_sc = single_ctrl.draft_samp_ctrl_off;
        assert_eq!(&packed[b_sc..b_sc + 128], &single_packed[s_sc..s_sc + 128]);
        let b_h = batch_ctrl.draft_h0_off + m * (dim as usize) * 2;
        let s_h = single_ctrl.draft_h0_off;
        assert_eq!(
            &packed[b_h..b_h + (dim as usize) * 2],
            &single_packed[s_h..s_h + (dim as usize) * 2]
        );
    }

    let line = CACHE_LINE as usize;
    let mut fake_dl = vec![0u8; 3 * 3 * line];
    for d in 0..3 {
        for m in 0..3 {
            let tok = (1000 * (m as i32 + 1)) + d as i32;
            let off = (d * 3 + m) * line;
            fake_dl[off..off + 4].copy_from_slice(&tok.to_le_bytes());
        }
    }
    let got = MtpBatchCtrlLayout::unpack_draft_tokens(&fake_dl, 3, 3).unwrap();
    assert_eq!(got, vec![vec![1000, 1001, 1002], vec![2000, 2001, 2002], vec![3000, 3001, 3002]]);
    assert!(MtpBatchCtrlLayout::unpack_draft_tokens(&fake_dl[..128], 3, 3).is_err());

    // 3. Tight scratch fallback (48 MiB scratch) splits cleanly into per-depth Plain units
    //    reusing `ctrl.work_base`, with every unit passing `Dag::with_tiled_reuse` and page bounds.
    let n2_auth = host_table(&DEFS, None).unwrap();
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
    let (spec, mut arena, mtp_geom, moe) = flash_stage3_setup(
        131_072,
        4,
        KvCacheFormat::Bf16,
        IndexerCacheFormat::Fp8Group128,
        FormatVars::default(),
    );
    arena.scratch.bytes = 48 << 20;
    let backing = Arena::hbm(
        0x1001_6008_0000_0000,
        arena.total_hbm_bytes.next_multiple_of(4096),
    )
    .unwrap()
    .backing();
    let state_span = arena.state_arena.bind(backing).unwrap();
    let lanes: Vec<BoundLaneState> = (0..4u32)
        .map(|l| arena.lane_state.bind_lane(arena.lane_state.lane_span(state_span, l).unwrap()).unwrap())
        .collect();
    let n2_bufs = [backing, sram, n2_code];
    let launcher = HostPinnedLauncher::new(
        HostLauncher { buffers: &n2_bufs, code_base: n2_code, auth: &n2_auth },
        vec![backing, sram, n3_code],
        n3_code,
    );
    let key = MtpBatchKey::new(
        &[
            MtpBatchLaneKey { lane: 0, ctx_bucket: 8192, searched: false },
            MtpBatchLaneKey { lane: 1, ctx_bucket: 8192, searched: false },
            MtpBatchLaneKey { lane: 2, ctx_bucket: 131_072, searched: true },
            MtpBatchLaneKey { lane: 3, ctx_bucket: 131_072, searched: true },
        ],
        3,
        MtpDraftHeadMode::FullBf16,
    )
    .unwrap();
    let planned = plan_cached_mtp_batch_program(
        &launcher,
        &spec,
        &arena,
        backing,
        Some(sram),
        &[[true, true]],
        &lanes,
        mtp_geom,
        &moe,
        &[],
        &key,
        true,
        |_| Ok(()),
    )
    .unwrap();
    assert_eq!(
        planned.units.len(),
        3,
        "48 MiB tight scratch should fall back cleanly to 3 per-depth Plain DAGs"
    );
    let mut total_pages = 0usize;
    let mut total_nodes = 0usize;
    for unit in &planned.units {
        let MtpDecodeUnit::Plain(grp) = unit else {
            panic!("expected Plain unit in tight-scratch fallback");
        };
        let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &[backing, sram], &grp.reuse).unwrap();
        let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH).unwrap();
        assert!(pages > 0 && pages < STOCK_SHARED_PAGES);
        total_pages += pages;
        total_nodes += wired.len();
    }
    assert!(total_pages < STOCK_SHARED_PAGES);
    eprintln!(
        "MTP_BATCH tight-48MiB M=4 d=3 | units={} nodes={} pages={}/{}",
        planned.units.len(),
        total_nodes,
        total_pages,
        STOCK_SHARED_PAGES
    );

    // 4. Chunking partition never leaves a singleton tail for B >= 2 across any hardware batch cap.
    assert_eq!(batch_chunk_sizes(0, 4), Vec::<usize>::new());
    assert_eq!(batch_chunk_sizes(1, 4), vec![1]);
    assert_eq!(batch_chunk_sizes(2, 4), vec![2]);
    assert_eq!(batch_chunk_sizes(3, 4), vec![3]);
    assert_eq!(batch_chunk_sizes(4, 4), vec![4]);
    assert_eq!(batch_chunk_sizes(5, 4), vec![3, 2]);
    assert_eq!(batch_chunk_sizes(6, 4), vec![4, 2]);
    assert_eq!(batch_chunk_sizes(7, 4), vec![4, 3]);
    assert_eq!(batch_chunk_sizes(8, 4), vec![4, 4]);
    assert_eq!(batch_chunk_sizes(16, 16), vec![16]);
    assert_eq!(batch_chunk_sizes(17, 16), vec![15, 2]);
    assert_eq!(batch_chunk_sizes(24, 16), vec![16, 8]);
    assert_eq!(batch_chunk_sizes(32, 16), vec![16, 16]);
    assert_eq!(batch_chunk_sizes(33, 16), vec![16, 15, 2]);
    // Key accepts up to MTP_BATCH_MAX_ROWS (16) distinct lanes and rejects > 16.
    let wide16: Vec<_> = (0..16u16)
        .map(|lane| MtpBatchLaneKey { lane, ctx_bucket: 8192, searched: false })
        .collect();
    assert!(MtpBatchKey::new(&wide16, 3, MtpDraftHeadMode::FullBf16).is_ok());
    let wide17: Vec<_> = (0..17u16)
        .map(|lane| MtpBatchLaneKey { lane, ctx_bucket: 8192, searched: false })
        .collect();
    assert!(MtpBatchKey::new(&wide17, 3, MtpDraftHeadMode::FullBf16).is_err());
}

/// An FP8 load as its settings give it: FP8 weights with the full FP8 draft head, and FP8 K/V and
/// indexer caches. Four lanes of very different lengths draft in one program, which reads the
/// drafter's weights once a depth and stays inside the memory of its lanes and of steps.
#[test]
fn four_lanes_of_mixed_lengths_draft_in_one_program_of_an_fp8_load() {
    let n2_auth = host_table(&DEFS, None).unwrap();
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES).unwrap().backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES).unwrap().backing();
    let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
    let (spec, tiles, mtp_geom, moe) = flash_stage3_setup(
        1_048_576,
        4,
        KvCacheFormat::Fp8Group128F32Scale,
        IndexerCacheFormat::Fp8Group128,
        FormatVars { fp8: Some("1"), draft_head: Some("full-fp8"), dense: Some("fp8"), ..FormatVars::default() },
    );
    let head_mode = MtpDraftHeadMode::of(&tiles.mtp.as_ref().unwrap().1, spec.vocab_size);
    assert_eq!(head_mode, MtpDraftHeadMode::FullFp8);
    let own = tiles.step_mem.expect("steps have memory of their own with several lanes");
    let mut steps = tiles.clone();
    steps.scratch = own.scratch;

    let backing = Arena::hbm(0x1001_6008_0000_0000, tiles.total_hbm_bytes.next_multiple_of(4096)).unwrap().backing();
    let state = tiles.state_arena.bind(backing).unwrap();
    let weights = backing.subspan(0, tiles.state_arena.offset).unwrap();
    let (msl, mp) = tiles.mtp.as_ref().unwrap();
    let head = mp.bind(msl.bind(backing).unwrap()).unwrap().draft_shortlist.unwrap().w_fp8.address();
    let buffers = [backing, sram, n2_code];
    let order = [3u16, 1, 0, 2];
    let lanes = order.map(|l| tiles.lane_state.lane_span(state, u32::from(l)).unwrap());
    let bound = lanes.map(|l| tiles.lane_state.bind_lane(l).unwrap());
    let mut held = vec![weights, own.scratch.bind(backing).unwrap(), sram];
    held.extend(lanes);

    for depth in 1..=3u32 {
        for contexts in [[8_192u32, 32_768, 262_144, 1_048_576], [1_048_576, 8_192, 1_048_576, 32_768]] {
            let what = format!("depth {depth} {contexts:?}");
            let keys: Vec<_> = (0..4)
                .map(|m| MtpBatchLaneKey { lane: order[m], ctx_bucket: contexts[m], searched: m % 2 == 1 })
                .collect();
            let key = MtpBatchKey::new(&keys, depth, head_mode).unwrap();
            let launcher = HostPinnedLauncher::new(
                HostLauncher { buffers: &buffers, code_base: n2_code, auth: &n2_auth },
                vec![backing, sram, n3_code],
                n3_code,
            );
            let mut pinned = BTreeSet::new();
            let plan = plan_cached_mtp_batch_program(
                &launcher, &spec, &steps, backing, Some(sram), &[[true, true]], &bound, mtp_geom, &moe, &[], &key, true,
                |p| {
                    pinned.insert(p.file);
                    Ok(())
                },
            )
            .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(pinned.contains("dsa_kv_write_fp8_gaudi2.o") && !pinned.contains("dsa_kv_write_bf16_gaudi2.o"));
            let [MtpDecodeUnit::Plain(group)] = plan.units.as_slice() else {
                panic!("{what}: {} programs", plan.units.len());
            };
            let reads_head = |n: &&g2cf_exec::packets::dag::Node| match &n.op {
                Operation::Gemm(g) => g.matrix_spans()[1].0 == head,
                _ => false,
            };
            assert_eq!(group.nodes.iter().filter(reads_head).count(), depth as usize, "{what}");
            let wired = Dag::with_tiled_reuse(group.nodes.clone(), &held, &group.reuse).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            let pages = Dag::tiled_window_pages(&wired, &group.reuse, STOCK_COMPLETION_DEPTH).unwrap();
            assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 2, "{what}: {pages} pages");
            // The check sees every lane: without the memory of any one of them it refuses.
            for lane in lanes {
                let fewer: Vec<Span> = held.iter().copied().filter(|&s| s != lane).collect();
                assert!(Dag::with_tiled_reuse(group.nodes.clone(), &fewer, &group.reuse).is_err(), "{what}");
            }
        }
    }
}

/// Several lanes draft in the formats the stage has loaded: FP8 layers, FP8 experts, an FP8 readout.
#[test]
fn batched_drafts_read_every_weight_in_its_loaded_format() {
    let auth = host_table(&DEFS, None).unwrap();
    let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES).unwrap().backing();
    let pinned_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES).unwrap().backing();
    let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
    let fp8_kv = (KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Fp8Group128);
    for layers in [None, Some("fp8")] {
        for v2 in [None, Some("1")] {
            for readout in [None, Some("fp8")] {
                let vars = FormatVars {
                    drafter_layers: layers,
                    mtp_moe_v2: v2,
                    target_head: readout,
                    ..FormatVars::default()
                };
                let (spec, mut arena, geom, moe) = flash_stage3_setup(262_144, 4, fp8_kv.0, fp8_kv.1, vars);
                let what = format!("layers {layers:?}, experts {v2:?}, readout {readout:?}");
                if let Some(memory) = arena.step_mem {
                    arena.scratch = memory.scratch;
                }
                let hbm = Arena::hbm(0x1001_6008_0000_0000, arena.total_hbm_bytes.next_multiple_of(4096))
                    .unwrap()
                    .backing();
                let state = arena.state_arena.bind(hbm).unwrap();
                let bound: Vec<BoundLaneState> = (0..4u32)
                    .map(|l| arena.lane_state.bind_lane(arena.lane_state.lane_span(state, l).unwrap()).unwrap())
                    .collect();
                let (slice, plan) = arena.mtp.as_ref().unwrap();
                assert_eq!(plan.proj_precision == DensePrecision::Fp8, layers.is_some(), "{what}");
                let base = slice.bind(hbm).unwrap();
                let v2_plans = match v2 {
                    Some(_) => v2_drafter_experts(&arena, moe[0].expert_hidden_dim, moe[0].num_experts as usize),
                    None => Vec::new(),
                };
                let experts = bind_mtp_v2(&arena, hbm, &v2_plans).unwrap();
                let weights = plan.bind(base).unwrap();
                let attn = &weights.layers[0].attn;
                let head = {
                    let (slice, plan) = arena.head.as_ref().unwrap();
                    plan.bind(slice.bind(hbm).unwrap()).unwrap().output_w
                };
                let layer_reads = [weights.linear, attn.wq, attn.wk, attn.wv, attn.wo];
                for m in [2usize, 3, 4] {
                    let lanes: Vec<_> = (0..m)
                        .map(|i| MtpBatchLaneKey { lane: i as u16, ctx_bucket: 8_192, searched: i % 2 == 1 })
                        .collect();
                    let key = MtpBatchKey::new(&lanes, 3, MtpDraftHeadMode::FullBf16).unwrap();
                    let buffers = [hbm, sram, code];
                    let launcher = HostPinnedLauncher::new(
                        HostLauncher { buffers: &buffers, code_base: code, auth: &auth },
                        vec![hbm, sram, pinned_code],
                        pinned_code,
                    );
                    let planned = plan_cached_mtp_batch_program(
                        &launcher, &spec, &arena, hbm, Some(sram), &[[true, true]], &bound[..m], geom, &moe,
                        &experts, &key, true, |_| Ok(()),
                    )
                    .unwrap_or_else(|e| panic!("{what}, M={m}: {e}"));
                    let [MtpDecodeUnit::Plain(group)] = planned.units.as_slice() else {
                        panic!("{what}, M={m}: {} programs", planned.units.len());
                    };
                    // An FP8 matrix is half as long as the same matrix in BF16.
                    let d = spec.dim as u64;
                    let queries = u64::from(geom.q_heads) * 256;
                    let elements = [2 * d * d, d * queries, d * 256, d * 256, d * queries];
                    let expected = layer_reads.iter().zip(elements).map(|(w, n)| (w.address(), n, layers.is_some()));
                    for (at, n, fp8) in expected.chain([(head.address(), d * spec.vocab_size as u64, readout.is_some())]) {
                        let read: Vec<u64> = group
                            .nodes
                            .iter()
                            .filter_map(|node| match &node.op {
                                Operation::Gemm(g) => Some(g.matrix_spans()[1]),
                                _ => None,
                            })
                            .filter(|&(from, _)| from == at)
                            .map(|(_, bytes)| bytes)
                            .collect();
                        assert_eq!(read, [if fp8 { n } else { 2 * n }; 3], "{what}, M={m}: one read a depth");
                    }
                    let wired = Dag::with_tiled_reuse(group.nodes.clone(), &[hbm, sram], &group.reuse)
                        .unwrap_or_else(|e| panic!("{what}, M={m}: {e:?}"));
                    let pages = Dag::tiled_window_pages(&wired, &group.reuse, STOCK_COMPLETION_DEPTH).unwrap();
                    assert!(pages > 0 && pages < STOCK_SHARED_PAGES, "{what}, M={m}: {pages} pages");
                    eprintln!("MTP_BATCH {what} M={m}: nodes {} pages {pages}", wired.len());
                }
            }
        }
    }
}

/// Batched Stage-3 `MtpDraft` (`M=2..=4`, `depth=3`, mixed `[8K, 32K, 256K, 1M]` buckets) with
/// `GAUDIUM_NEMO_DSA_FP8_MME_DECODE=1` fuses into ONE single `PreparedDag` using FP8 MME sparse
/// attention across all 4 draft head modes while keeping per-lane isolation strict.
#[test]
fn batched_mtp_draft_uses_fp8_mme_decode_in_one_program_across_m2_to_m4() {
    use g2cf_mme_desc::Input;

    let n2_auth = host_table(&DEFS, None).unwrap();
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES).unwrap().backing();
    let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
    let (spec, mut tiles, mtp_geom_base, moe) = flash_stage3_setup(
        1_048_576,
        4,
        KvCacheFormat::Fp8Group128F32Scale,
        IndexerCacheFormat::Fp8Group128,
        FormatVars { fp8: Some("1"), draft_head: Some("full-fp8"), dense: Some("fp8"), ..FormatVars::default() },
    );
    if let Some((_, mtp)) = tiles.mtp.as_mut() {
        mtp.add_every_draft_head(&spec);
    }
    let mtp_geom = mtp_geom_base.with_dsa_fp8_mme_decode(true);
    let own = tiles.step_mem.expect("4-lane step_mem");
    let mut steps = tiles.clone();
    steps.scratch = own.scratch;

    let backing = Arena::hbm(
        0x1001_6008_0000_0000,
        tiles.total_hbm_bytes.next_multiple_of(4096),
    )
    .unwrap()
    .backing();
    let state = tiles.state_arena.bind(backing).unwrap();
    let weights = backing.subspan(0, tiles.state_arena.offset).unwrap();
    let buffers = [backing, sram, n2_code];
    let all_lanes = [0u16, 1, 2, 3];
    let lane_spans = all_lanes.map(|l| tiles.lane_state.lane_span(state, u32::from(l)).unwrap());
    let bound_all = lane_spans.map(|l| tiles.lane_state.bind_lane(l).unwrap());
    let buckets = [8_192u32, 32_768, 262_144, 1_048_576];

    for m_count in [2usize, 3, 4] {
        for head_mode in [
            MtpDraftHeadMode::FullFp8,
            MtpDraftHeadMode::ShortlistFp8,
            MtpDraftHeadMode::Grouped,
            MtpDraftHeadMode::FullBf16,
        ] {
            let lane_keys: Vec<_> = (0..m_count)
                .map(|m| MtpBatchLaneKey {
                    lane: all_lanes[m],
                    ctx_bucket: buckets[m],
                    searched: m % 2 == 1,
                })
                .collect();
            let key = MtpBatchKey::new(&lane_keys, 3, head_mode).unwrap();
            let launcher = HostPinnedLauncher::new(
                HostLauncher { buffers: &buffers, code_base: n2_code, auth: &n2_auth },
                vec![backing, sram, n3_code],
                n3_code,
            );
            let mut pinned = BTreeSet::new();
            let plan = plan_cached_mtp_batch_program(
                &launcher,
                &spec,
                &steps,
                backing,
                Some(sram),
                &[[true, true]],
                &bound_all[..m_count],
                mtp_geom,
                &moe,
                &[],
                &key,
                true,
                |p| {
                    pinned.insert(p.file);
                    Ok(())
                },
            )
            .unwrap_or_else(|e| panic!("batched FP8-MME M={m_count} {head_mode:?}: {e}"));
            assert!(pinned.contains("dsa_kv_write_fp8_gaudi2.o"));
            assert!(pinned.contains("dsa_gather_fp8_mme_gaudi2.o"));
            assert!(pinned.contains("dsa_q_quant_fp8_gaudi2.o"));
            assert!(pinned.contains("dsa_softmax_fp8_gaudi2.o"));
            assert!(!pinned.contains("dsa_gather_fp8_gaudi2.o"));
            assert!(!pinned.contains("dsa_softmax_gaudi2.o"));

            let [MtpDecodeUnit::Plain(group)] = plan.units.as_slice() else {
                panic!("M={m_count} {head_mode:?} must fuse into 1 single DAG, got {}", plan.units.len());
            };
            let fp8_attn_gemms = group
                .nodes
                .iter()
                .filter(|n| {
                    if let Operation::Fp32(fg) = &n.op {
                        let [a, b, c] = fg.matrix_spans();
                        matches!(fg.input(), Input::Fp8_143 { bias_a: 7, bias_b: 7 })
                            && b.1 == u64::from(mtp_geom.topk * 256)
                            && (a.1 == u64::from(mtp_geom.q_heads * 256)
                                || c.1 == u64::from(mtp_geom.q_heads * 256) * 4)
                    } else {
                        false
                    }
                })
                .count();
            assert_eq!(fp8_attn_gemms, 3 * m_count * 2);

            let mut held = vec![weights, own.scratch.bind(backing).unwrap(), sram];
            held.extend_from_slice(&lane_spans[..m_count]);
            let wired = Dag::with_tiled_reuse(group.nodes.clone(), &held, &group.reuse)
                .unwrap_or_else(|e| panic!("M={m_count} {head_mode:?} with_tiled_reuse: {e:?}"));
            let pages = Dag::tiled_window_pages(&wired, &group.reuse, STOCK_COMPLETION_DEPTH).unwrap();
            assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 2);

            // Cross-lane isolation: omitting ANY active lane must fail dataflow validation.
            for &ls in &lane_spans[..m_count] {
                let fewer: Vec<Span> = held.iter().copied().filter(|&s| s != ls).collect();
                assert!(Dag::with_tiled_reuse(group.nodes.clone(), &fewer, &group.reuse).is_err());
            }
        }
    }
}

#[test]
fn lbf16_batched_chain_shares_the_head_and_consumes_each_bound_product_once() {
    use super::mtp_compile::BoundProducts;
    use crate::engine::nemochonk::cards::lossless;
    let auth = host_table(&DEFS, None).unwrap();
    let code = |base, bytes| Arena::hbm(base, bytes).unwrap().backing();
    let n2 = code(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES);
    let n3 = code(0x1001_60fa_0000_0000, KERNEL_BYTES);
    let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
    for (head, draft) in [("1", "0"), ("0", "1"), ("1", "1")] {
        let vars = FormatVars {
            lbf16_head: Some(head),
            lbf16_drafter: Some(draft),
            ..Default::default()
        };
        let (spec, mut arena, geom, moe) =
            flash_stage3_setup(8192, 4, KvCacheFormat::Bf16, IndexerCacheFormat::Fp8Group128, vars);
        let base = code(0x1001_6008_0000_0000, arena.total_hbm_bytes);
        lossless::fixture(&mut arena, &spec, base, sram);
        let (s, p) = arena.head.as_ref().unwrap();
        let weight = p.output_w.bind(s.bind(base).unwrap()).unwrap();
        let all = [base, sram, n2, n3];
        let launcher = HostPinnedLauncher::new(
            HostLauncher {
                buffers: &all,
                code_base: n2,
                auth: &auth,
            },
            all.to_vec(),
            n3,
        );
        let lane = |l| {
            arena
                .lane_state
                .bind_lane(
                    arena
                        .lane_state
                        .lane_span(arena.state_arena.bind(base).unwrap(), l)
                        .unwrap(),
                )
                .unwrap()
        };
        let lanes = (0..4).map(lane).collect::<Vec<_>>();
        let keys = (0..4)
            .map(|lane| MtpBatchLaneKey {
                lane,
                ctx_bucket: 8192,
                searched: false,
            })
            .collect::<Vec<_>>();
        let key = MtpBatchKey::new(&keys, 3, MtpDraftHeadMode::FullBf16).unwrap();
        let plan = plan_cached_mtp_batch_program(
            &launcher,
            &spec,
            &arena,
            base,
            Some(sram),
            &[[true; 2]],
            &lanes,
            geom,
            &moe,
            &[],
            &key,
            true,
            |_| Ok(()),
        )
        .unwrap();
        let reads = launcher
            .recorded_tpc_spans
            .borrow()
            .iter()
            .filter(|args| args.first().is_some_and(|s| s.address() == weight.address()))
            .count();
        assert_eq!(reads, if head == "1" { 3 } else { 0 });
        let mut once = BoundProducts::default();
        let reuse = plan
            .units
            .iter()
            .map(|u| match u {
                MtpDecodeUnit::Plain(g) => g.reuse.clone(),
                _ => unreachable!(),
            })
            .collect::<Vec<_>>();
        let mut bound = Some(plan.units);
        let mut pages = 0;
        for (idx, r) in reuse.iter().enumerate() {
            let nodes = once.take(reuse.len(), idx, r, || Ok(bound.take().unwrap())).unwrap();
            let wired = Dag::with_tiled_reuse(nodes, &[base, sram], r).unwrap();
            pages += Dag::tiled_window_pages(&wired, r, STOCK_COMPLETION_DEPTH).unwrap();
            assert!(once.take(reuse.len(), idx, r, || unreachable!()).is_err());
        }
        assert!(pages < 4096);
        eprintln!("LBF16 4c M=4 d=3 head={head} draft={draft} pages={pages}");
    }
}

#[test]
fn mtp_batch_cache_keys_are_copy_and_resident_hits_work_above_sixteen_slots() {
    use crate::engine::multi_card::program_cache::PreparedProgramCache;
    use super::mtp::{MtpProgramKey, MtpProgramKind};

    fn assert_copy<T: Copy>() {}
    assert_copy::<MtpBatchKey>();
    assert_copy::<MtpProgramKind>();
    assert_copy::<MtpProgramKey>();

    let mut cache: PreparedProgramCache<MtpProgramKey, u32> = PreparedProgramCache::new(8);
    let pair = MtpBatchKey::new(
        &[
            MtpBatchLaneKey { lane: 0, ctx_bucket: 512, searched: false },
            MtpBatchLaneKey { lane: 1, ctx_bucket: 512, searched: false },
        ],
        3,
        MtpDraftHeadMode::FullFp8,
    )
    .unwrap();
    let pair_key = MtpProgramKey {
        lane: 0,
        ctx_bucket: 0,
        kind: MtpProgramKind::BatchDraftChain(pair),
    };
    cache.try_insert_miss(pair_key, 42, &[], |_| panic!("unexpected evict")).unwrap();
    assert!(cache.keep(&pair_key));
    assert_eq!(cache.pin(pair_key), 1);
    assert_eq!(cache.get_hit(&pair_key), Some(&42));
    assert!(cache.unpin(pair_key));

    // Inline row storage bounds per-program rows (MTP_BATCH_MAX_ROWS=16), never lane indices.
    let high_lanes: [MtpBatchLaneKey; 16] = core::array::from_fn(|i| MtpBatchLaneKey {
        lane: (100 + i) as u16,
        ctx_bucket: 8192,
        searched: false,
    });
    let wide = MtpBatchKey::new(&high_lanes, 3, MtpDraftHeadMode::FullFp8).unwrap();
    assert_eq!(wide.count(), 16);
    assert_eq!(wide.active()[15].lane, 115);
    let wide_key = MtpProgramKey {
        lane: 0,
        ctx_bucket: 0,
        kind: MtpProgramKind::BatchDraftChain(wide),
    };
    cache.try_insert_miss(wide_key, 99, &[], |_| panic!("unexpected evict")).unwrap();
    assert!(cache.keep(&wide_key));
    assert_eq!(cache.get_hit(&wide_key), Some(&99));
}
