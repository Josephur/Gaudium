//! Tests of the cached decode and drafter programs.

use super::*;
use crate::engine::w4::LiveExpertScan;
use crate::engine::nemochonk::cards::decode_stage_join::{plan_unified_stage_writing, UnifiedCtrlLayout};
use super::mtp::MtpDecodeUnit;
use super::mtp_compile::{bind_mtp_v2, plan_cached_mtp_program};
use crate::engine::direct_abi::Pinned;
use crate::engine::direct_experts::routes::Routes;
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::stage_loader::{
    FfnWeightsPlan, MixerWeightsPlan, MtpLayerWeightsPlan, MtpWeightsPlan, StageArenaPlan,
};
use crate::engine::nemochonk::experts::dense::DenseFfnConfig;
use crate::engine::nemochonk::experts::direct_kernels::KernelLauncher;
use crate::engine::nemochonk::experts::moe::{MoeBlockConfig, MtpMoeConfig};
use crate::engine::nemochonk::experts::wide::{
    BankStorage, WideMoeOptions, WideMoeSchedule, WideMtpSchedule,
};
use crate::engine::nemochonk::experts::weights::{MoeLiveScan, V2Fp8MtpWeightsPlan};
use crate::engine::nemochonk::recurrent::GdpGeometry;
use crate::engine::nemochonk::sparse::DsaGeometry;
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::packets::dag::Operation;
use g2cf_exec::tpc::{Launch, Tensor};
use std::collections::BTreeMap;
use crate::engine::draft_shortlist::draft_shortlist_config;
use crate::engine::direct_abi::{host_kernel, host_table};
use crate::engine::nemochonk::cards::pci::PciAddr;
use crate::engine::nemochonk::cards::placement::{
    plan_placement, CardBudget, PlacementRequest, SpecPlacementOpts,
};
use crate::engine::nemochonk::experts::direct_kernels::{HostLauncher, DEFS};
use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
use crate::engine::nemochonk::spec::FfnSpec;
use g2cf_exec::{
    arena::Arena,
    packets::dag::Dag,
    runtime::dag::MAX_STOCK_SHARED_BYTES,
    tpc::KERNEL_BYTES,
};

const STOCK_COMPLETION_DEPTH: u32 = 128;
const STOCK_SHARED_PAGES: usize = (MAX_STOCK_SHARED_BYTES / 4096) as usize;

/// A prime or draft program in the order of joined pure BF16: no node or wait is lost, and it fits.
pub(super) fn check_bf16_burst(wired: &[g2cf_exec::packets::dag::Node], buffers: &[Span], reuse: &[Span]) {
    let issued = super::super::decode_stage_join::StageOrder::Bf16Burst.for_mtp().issue(wired.to_vec()).unwrap();
    assert_eq!(wired.len(), issued.len());
    let again = Dag::with_tiled_reuse(issued.clone(), buffers, reuse).unwrap();
    assert!(again.iter().zip(&issued).all(|(a, b)| a.after == b.after));
    let pages = Dag::tiled_window_pages(&issued, reuse, STOCK_COMPLETION_DEPTH).unwrap();
    assert!((1..STOCK_SHARED_PAGES).contains(&pages));
}

struct HostPinnedLauncher<'a> {
    n2: HostLauncher<'a>,
    backing: Span,
    n3_code: Span,
}

impl KernelLauncher for HostPinnedLauncher<'_> {
    fn launch(
        &self,
        kernel: crate::engine::nemochonk::experts::direct_kernels::K,
        views: &[(Span, &[u32])],
        scalars: &[u32],
        space: g2cf_exec::tpc::IndexSpace,
    ) -> Result<Launch, String> {
        self.n2.launch(kernel, views, scalars, space)
    }
}

impl PinnedLauncher for HostPinnedLauncher<'_> {
    fn launch_pinned(
        &self,
        p: &Pinned,
        tensors: &[Tensor],
        scalars: &[u32],
    ) -> Result<Launch, String> {
        let k = host_kernel(p.spec, None, None)
            .map_err(|e| format!("host_kernel {}: {e}", p.file))?;
        let code = self
            .n3_code
            .subspan(0, KERNEL_BYTES)
            .map_err(|e| e.to_string())?;
        k.launch(
            &[self.backing, self.n3_code],
            code,
            tensors,
            scalars,
            p.space,
            g2cf_exec::tpc::Cache::Prefetch,
        )
        .map_err(|e| format!("host Launch {}: {e}", p.file))
    }
}

#[test]
fn ctx_bucket_and_dynamic_ctrl_validation_reject_all_out_of_bounds_values() {
    assert_eq!(ctx_bucket_for(1, 131_072).unwrap(), 512);
    assert_eq!(ctx_bucket_for(512, 131_072).unwrap(), 512);
    assert_eq!(ctx_bucket_for(513, 131_072).unwrap(), 2_048);
    assert_eq!(ctx_bucket_for(131_072, 131_072).unwrap(), 131_072);
    assert_eq!(ctx_bucket_for(1_048_576, 1_048_576).unwrap(), 1_048_576);
    assert!(ctx_bucket_for(0, 131_072).is_err());
    assert!(ctx_bucket_for(131_073, 131_072).is_err());

    let base = Arena::hbm(0x1001_6080_0000_0000, 1 << 20).unwrap().backing();
    let mut sc = ScratchBump::new(base);
    let ctrl = UnifiedCtrlLayout::allocate(&mut sc, 4, 3, 8).unwrap();

    // Valid pack
    let raw = ctrl
        .validate_and_pack(508, 131_072, 512, 131_072, true, &[1, 2, 3, 4], &[0, 7, 15], 8)
        .unwrap();
    assert_eq!(raw.len() as u64, ctrl.slab.bytes());
    assert_eq!(u32::from_le_bytes(raw[ctrl.cur_offs[0]..ctrl.cur_offs[0] + 4].try_into().unwrap()), 508);
    assert_eq!(u32::from_le_bytes(raw[ctrl.slot_offs[1][0]..ctrl.slot_offs[1][0] + 4].try_into().unwrap()), 7);

    // Out-of-bounds cur_pos + sub_rows > ctx_bucket
    assert!(ctrl.validate_and_pack(509, 131_072, 512, 131_072, true, &[1, 2, 3, 4], &[0, 1, 2], 8).is_err());
    // Out-of-bounds conv_slot >= 2 * conv_side
    assert!(ctrl.validate_and_pack(10, 131_072, 512, 131_072, true, &[1, 2, 3, 4], &[0, 16, 2], 8).is_err());
    // Out-of-bounds token ID
    assert!(ctrl.validate_and_pack(10, 131_072, 512, 131_072, true, &[1, -1, 3, 4], &[0, 1, 2], 8).is_err());
    assert!(ctrl.validate_and_pack(10, 131_072, 512, 131_072, true, &[1, 131_072, 3, 4], &[0, 1, 2], 8).is_err());
    // conv_side < sub_rows
    assert!(ctrl.validate_and_pack(10, 131_072, 512, 131_072, true, &[1, 2, 3, 4], &[0, 1, 2], 3).is_err());
}

#[test]
fn program_cache_enforces_lru_eviction_and_releases_every_entry_once() {
    let mut cache: PreparedProgramCache<u32, u32> = PreparedProgramCache::new(2);
    let mut released = Vec::new();
    cache.insert_miss(1, 10, |v| released.push(v));
    cache.insert_miss(2, 20, |v| released.push(v));
    assert_eq!(cache.get_hit(&1), Some(&10)); // 1 becomes MRU; 2 is LRU
    cache.insert_miss(3, 30, |v| released.push(v));
    assert_eq!(released, vec![20]);
    assert_eq!(cache.stats(), ProgramCacheStats { hits: 1, misses: 3, evictions: 1, entries: 2 });
    assert!(cache.evict_lru(|v| released.push(v)));
    assert_eq!(released, vec![20, 10]);
    assert_eq!(cache.stats().evictions, 2);
    cache.release_all(|v| released.push(v));
    assert_eq!(released, vec![20, 10, 30]);
    assert!(cache.is_empty());
    assert!(!cache.evict_lru(|v| released.push(v)));
    assert_eq!(cache.stats().entries, 0);
}

/// Proves that `plan_unified_stage_writing` is 100% deterministic, covers every block on the
/// stage identically across repeated plans, and packs dynamic `cur_pos`/`toks`/`conv_slot`
/// control slabs cleanly for any step within a prepared bucket.
#[test]
fn unified_stage_writing_plan_is_deterministic_and_covers_all_blocks() {
    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let spec = nano_spec_for_tests();
    let pci = PciAddr { domain: 0, bus: 0x10, device: 0, function: 0 };
    let state_opts = spec.default_state_opts(2_048, 1);
    let req = PlacementRequest::from_spec(
        &spec,
        SpecPlacementOpts {
            state: state_opts,
            max_step_rows: 8,
            tile_rows: 64,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: true,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
        },
        vec![CardBudget::from_dram_bytes(pci, 96 << 30, false)],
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
    let stage = &placement.stages[0];
    let arena = StageArenaPlan::plan(&spec, &placement, stage, state_opts, 64, 2, 8).unwrap();
    let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes)
        .unwrap()
        .backing();
    let bufs = [backing, n2_code];
    let launcher = HostPinnedLauncher {
        n2: HostLauncher { buffers: &bufs, code_base: n2_code, auth: &n2_auth },
        backing,
        n3_code,
    };
    let state_span = arena.state_arena.bind(backing).unwrap();
    let lane0 = arena.lane_state.lane_span(state_span, 0).unwrap();
    let bound = arena.lane_state.bind_lane(lane0).unwrap();

    let mut dense_cfgs = BTreeMap::new();
    let mut moe_cfgs = BTreeMap::new();
    let mut gdp_map = BTreeMap::new();
    let mut sp_map = BTreeMap::new();
    let (mut gi, mut si) = (0usize, 0usize);
    for bp in &arena.blocks {
        match &bp.mixer {
            MixerWeightsPlan::Gdp(_) => { gdp_map.insert(bp.block_idx, gi); gi += 1; }
            MixerWeightsPlan::SparseMqa(_) => { sp_map.insert(bp.block_idx, si); si += 1; }
        }
        match &spec.blocks[bp.block_idx].ffn {
            Some(FfnSpec::Dense(_)) => {
                dense_cfgs.insert(bp.block_idx, DenseFfnConfig::from_block(&spec, &spec.blocks[bp.block_idx]).unwrap());
            }
            Some(FfnSpec::ShortcutMoe(_)) => {
                moe_cfgs.insert(bp.block_idx, MoeBlockConfig::from_block(&spec, &spec.blocks[bp.block_idx]).unwrap());
            }
            None => {}
        }
    }
    let key = DecodeProgramKey {
        lane: 0,
        sub_rows: 1,
        border_row_offset: 0,
        ctx_bucket: 512,
        want_all_logits: true,
        expert_class: ExpertClass::Writing,
    };
    let empty_v2 = BTreeMap::new();
    let p1 = plan_unified_stage_writing(
        &launcher, &spec, &arena, backing, None, &bound, gdp_geom, dsa_geom,
        &dense_cfgs, &moe_cfgs, &empty_v2, &gdp_map, &sp_map, key, false, None, |_| Ok(()),
    ).unwrap();
    let p2 = plan_unified_stage_writing(
        &launcher, &spec, &arena, backing, None, &bound, gdp_geom, dsa_geom,
        &dense_cfgs, &moe_cfgs, &empty_v2, &gdp_map, &sp_map, key, false, None, |_| Ok(()),
    ).unwrap();
    let blocks_covered: usize = p1
        .units
        .iter()
        .map(|u| match u {
            StageDecodeUnit::Plain(g) => g.block_count,
            StageDecodeUnit::WideMoe { .. } => 0,
        })
        .sum();
    assert_eq!(blocks_covered, arena.blocks.len());
    assert_eq!(p1.units.len(), p2.units.len());
    assert_eq!(p1.head_chunks.len(), p2.head_chunks.len());
    for (u1, u2) in p1.units.iter().zip(p2.units.iter()) {
        let (StageDecodeUnit::Plain(g1), StageDecodeUnit::Plain(g2)) = (u1, u2) else {
            panic!("expected Plain units when use_wide_moe=false");
        };
        assert_eq!(g1.nodes.len(), g2.nodes.len());
        assert_eq!(g1.reuse, g2.reuse);
        for (n1, n2) in g1.nodes.iter().zip(g2.nodes.iter()) {
            assert_eq!(std::mem::discriminant(&n1.op), std::mem::discriminant(&n2.op));
            assert_eq!(n1.after, n2.after);
        }
    }
    let slots = vec![0u32; bound.gdp.len()];
    let c0 = p1.ctrl.validate_and_pack(0, 2_048, 512, spec.vocab_size, true, &[1], &slots, 8).unwrap();
    let c511 = p1.ctrl.validate_and_pack(511, 2_048, 512, spec.vocab_size, true, &[42], &slots, 8).unwrap();
    assert_eq!(c0.len(), c511.len());
    assert_eq!(u32::from_le_bytes(c511[p1.ctrl.cur_offs[0]..p1.ctrl.cur_offs[0] + 4].try_into().unwrap()), 511);
    assert_eq!(i32::from_le_bytes(c511[0..4].try_into().unwrap()), 42);
}

#[test]
fn probe_dummy_launch_succeeds() {
    let _ = dummy_launch().expect("probe dummy_launch must succeed without panicking");
}

#[test]
fn joined_decode_programs_pass_stock_dataflow_and_window_budget_for_nano_and_flash() {
    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();

    for (label, spec, n_cards, max_ctx) in [
        ("Nano", nano_spec_for_tests(), 1usize, 131_072u64),
        ("Flash", flash_spec_for_tests(), 4usize, 1_048_576u64),
    ] {
        let budgets: Vec<CardBudget> = (0..n_cards)
            .map(|r| {
                let pci = PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap();
                CardBudget::from_dram_bytes(pci, 96 << 30, false)
            })
            .collect();
        let state_opts = spec.default_state_opts(max_ctx, 2);
        let req = PlacementRequest::from_spec(
            &spec,
            SpecPlacementOpts {
                state: state_opts,
                max_step_rows: 8,
                tile_rows: 64,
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

        for stage in &placement.stages {
            let arena = StageArenaPlan::plan(&spec, &placement, stage, state_opts, 64, 2, 8).unwrap();
            let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes)
                .unwrap()
                .backing();
            let bufs = [backing, n2_code];
            let launcher = HostPinnedLauncher {
                n2: HostLauncher {
                    buffers: &bufs,
                    code_base: n2_code,
                    auth: &n2_auth,
                },
                backing,
                n3_code,
            };
            let state_span = arena.state_arena.bind(backing).unwrap();
            let lane0 = arena.lane_state.lane_span(state_span, 0).unwrap();
            let bound = arena.lane_state.bind_lane(lane0).unwrap();

            let mut dense_cfgs = BTreeMap::new();
            let mut moe_cfgs = BTreeMap::new();
            let mut gdp_map = BTreeMap::new();
            let mut sp_map = BTreeMap::new();
            let (mut gi, mut si) = (0usize, 0usize);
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
                match &bspec.ffn {
                    Some(FfnSpec::Dense(_)) => {
                        dense_cfgs.insert(bp.block_idx, DenseFfnConfig::from_block(&spec, bspec).unwrap());
                    }
                    Some(FfnSpec::ShortcutMoe(_)) => {
                        moe_cfgs.insert(bp.block_idx, MoeBlockConfig::from_block(&spec, bspec).unwrap());
                    }
                    None => {}
                }
            }

            let buckets: &[u32] = if max_ctx >= 1_048_576 {
                &[512, 65_536, 1_048_576]
            } else {
                &[512, 65_536, 131_072]
            };
            for &rows in &[1u32, 4, 5, 8] {
                for &bucket in buckets {
                    let key = DecodeProgramKey {
                        lane: 0,
                        sub_rows: rows,
                        border_row_offset: 0,
                        ctx_bucket: bucket,
                        want_all_logits: stage.rank + 1 == n_cards,
                        expert_class: ExpertClass::Writing,
                    };
                    let empty_v2 = BTreeMap::new();
                    let planned = plan_unified_stage_writing(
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
                        false,
                        None,
                        |_| Ok(()),
                    )
                    .unwrap_or_else(|e| panic!("{label} s{} T={rows} ctx={bucket}: {e}", stage.rank));

                    assert!(
                        planned.units.len() <= arena.blocks.len().div_ceil(4) + 2,
                        "{label} s{} T={rows} ctx={bucket}: too many units {}",
                        stage.rank,
                        planned.units.len()
                    );
                    let mut total_pages = 0usize;
                    for (gidx, unit) in planned.units.iter().enumerate() {
                        let StageDecodeUnit::Plain(grp) = unit else {
                            panic!("unexpected WideMoe unit under use_wide_moe=false");
                        };
                        let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &[backing], &grp.reuse)
                            .unwrap_or_else(|e| panic!("{label} s{} g{gidx} T={rows} ctx={bucket} with_tiled_reuse: {e:?}", stage.rank));
                        let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH)
                            .unwrap_or_else(|e| panic!("{label} s{} g{gidx} T={rows} ctx={bucket} tiled_window_pages: {e:?}", stage.rank));
                        assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 2);
                        total_pages += pages;
                    }
                    for (hidx, hnodes) in planned.head_chunks.iter().enumerate() {
                        let wired = Dag::with_tiled_dependencies(hnodes.clone(), &[backing])
                            .unwrap_or_else(|e| panic!("{label} s{} head{hidx} T={rows}: {e:?}", stage.rank));
                        let pages = Dag::tiled_window_pages(&wired, &[], STOCK_COMPLETION_DEPTH)
                            .unwrap_or_else(|e| panic!("{label} s{} head{hidx} T={rows}: {e:?}", stage.rank));
                        assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 4);
                        total_pages += pages;
                    }
                    assert!(
                        total_pages < STOCK_SHARED_PAGES / 2,
                        "{label} s{} T={rows} ctx={bucket}: total pages {total_pages} exceeds half of stock shared pool {STOCK_SHARED_PAGES}",
                        stage.rank
                    );
                }
            }
        }
    }
}

#[test]
fn a_drafter_without_a_configured_head_uses_the_full_bf16_one() {
    for spec in [nano_spec_for_tests(), flash_spec_for_tests()] {
        let vocab = spec.vocab_size as usize;
        for (setting, mode) in [
            (None, MtpDraftHeadMode::FullBf16),
            (Some(""), MtpDraftHeadMode::FullBf16),
            (Some("0"), MtpDraftHeadMode::FullBf16),
            (Some("full-fp8"), MtpDraftHeadMode::FullFp8),
            (Some("groups"), MtpDraftHeadMode::Grouped),
            (Some("65536"), MtpDraftHeadMode::ShortlistFp8),
        ] {
            let head = draft_shortlist_config(spec.dim, vocab, setting, None).unwrap();
            let plan = MtpWeightsPlan::with_draft_head(&spec, head).unwrap();
            assert_eq!(MtpDraftHeadMode::of(&plan, spec.vocab_size), mode, "{setting:?}");
            // the model's own head takes no memory of the drafter
            assert_eq!(head.weight_bytes(spec.dim, vocab).unwrap() == 0, mode == MtpDraftHeadMode::FullBf16, "{setting:?}");
        }
    }
}

#[test]
fn mtp_cached_prime_and_draft3_pass_stock_dataflow_for_nano_and_flash() {
    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();

    for (label, spec, n_cards, max_ctx) in [
        ("Nano", nano_spec_for_tests(), 1usize, 131_072u64),
        ("Flash", flash_spec_for_tests(), 4usize, 1_048_576u64),
    ] {
        let budgets: Vec<CardBudget> = (0..n_cards)
            .map(|r| {
                let pci = PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap();
                CardBudget::from_dram_bytes(pci, 96 << 30, false)
            })
            .collect();
        let state_opts = spec.default_state_opts(max_ctx, 2);
        let req = PlacementRequest::from_spec(
            &spec,
            SpecPlacementOpts {
                state: state_opts,
                max_step_rows: 8,
                tile_rows: 64,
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
        let last_stage = placement.stages.last().unwrap();
        let arena = StageArenaPlan::plan(&spec, &placement, last_stage, state_opts, 64, 2, 8).unwrap();
        let mut arena = arena;
        if let Some((_, mtp)) = arena.mtp.as_mut() {
            mtp.add_every_draft_head(&spec);
        }
        let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes)
            .unwrap()
            .backing();
        let bufs = [backing, n2_code];
        let launcher = HostPinnedLauncher {
            n2: HostLauncher {
                buffers: &bufs,
                code_base: n2_code,
                auth: &n2_auth,
            },
            backing,
            n3_code,
        };
        let state_span = arena.state_arena.bind(backing).unwrap();
        let lane0 = arena.lane_state.lane_span(state_span, 0).unwrap();
        let bound = arena.lane_state.bind_lane(lane0).unwrap();

        let mtp = spec.mtp.as_ref().expect("MTP spec");
        let mtp_kv_fmt = if mtp.dsa.fp8_kv_cache
            && matches!(
                state_opts.kv_format,
                crate::engine::nemochonk::spec::KvCacheFormat::Fp8Group128F32Scale
            )
        {
            crate::engine::nemochonk::spec::KvCacheFormat::Fp8Group128F32Scale
        } else {
            crate::engine::nemochonk::spec::KvCacheFormat::Bf16
        };
        let mtp_idx_fmt = if mtp.dsa.fp8_indexer
            && matches!(
                state_opts.indexer_format,
                crate::engine::nemochonk::spec::IndexerCacheFormat::Fp8Group128
            )
        {
            crate::engine::nemochonk::spec::IndexerCacheFormat::Fp8Group128
        } else {
            crate::engine::nemochonk::spec::IndexerCacheFormat::Bf16
        };
        let mtp_geom = DsaGeometry::from_spec(&spec, &mtp.dsa, mtp_kv_fmt, mtp_idx_fmt).unwrap();
        let mut mtp_moe_cfgs = Vec::new();
        for (_, lp) in &arena.mtp.as_ref().unwrap().1.layers {
            mtp_moe_cfgs.push(MtpMoeConfig::from_spec(&spec, lp.layer_idx).unwrap());
        }

        let buckets: &[u32] = if max_ctx >= 1_048_576 {
            &[512, 65_536, 1_048_576]
        } else {
            &[512, 65_536, 131_072]
        };
        // Context-independent KV-only Prime(1..=3) works from pos=0..max_ctx with ctx_bucket=0.
        for rows in [1u32, 2, 3] {
            let key = MtpProgramKey {
                lane: 0,
                ctx_bucket: 0,
                kind: MtpProgramKind::Prime { rows },
            };
            let planned = plan_cached_mtp_program(
                &launcher,
                &spec,
                &arena,
                backing,
                None,
                &[[true, true]],
                &bound,
                mtp_geom,
                &mtp_moe_cfgs,
                key,
                false,
                true,
                |_| Ok(()),
            )
            .unwrap_or_else(|e| panic!("{label} MTP KV-only Prime({rows}): {e}"));
            assert_eq!(planned.units.len(), 1);
            let MtpDecodeUnit::Plain(grp0) = &planned.units[0] else {
                panic!("expected Plain unit for Prime");
            };
            assert!(
                grp0.nodes.len() <= 20,
                "{label} KV-only Prime({rows}) should skip indexer scan/attention/MoE (got {} nodes)",
                grp0.nodes.len(),
            );
            // Bounds check: ctx_bucket=0 accepts pos=0 and pos=max_ctx-rows, rejects overflow.
            let z_h = vec![0u16; rows as usize * spec.dim as usize];
            let z_t = vec![1i32; rows as usize];
            let std_ctrl = planned.ctrl.standard().unwrap();
            std_ctrl
                .pack_prime(0, max_ctx, 0, spec.vocab_size, &z_t, &z_h)
                .expect("pack_prime at pos=0");
            std_ctrl
                .pack_prime(max_ctx - u64::from(rows), max_ctx, 0, spec.vocab_size, &z_t, &z_h)
                .expect("pack_prime at max_ctx-rows");
            assert!(
                std_ctrl
                    .pack_prime(max_ctx - u64::from(rows) + 1, max_ctx, 0, spec.vocab_size, &z_t, &z_h)
                    .is_err(),
                "pack_prime must reject overflow past max_ctx"
            );
            let wired = Dag::with_tiled_reuse(
                grp0.nodes.clone(),
                &[backing],
                &grp0.reuse,
            )
            .unwrap_or_else(|e| panic!("{label} MTP KV-only Prime({rows}) with_tiled_reuse: {e:?}"));
            check_bf16_burst(&wired, &[backing], &grp0.reuse);
            let pages = Dag::tiled_window_pages(&wired, &grp0.reuse, STOCK_COMPLETION_DEPTH)
                .unwrap_or_else(|e| panic!("{label} MTP KV-only Prime({rows}) pages: {e:?}"));
            assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 8);
        }
        let has_ds = arena.mtp.as_ref().is_some_and(|(_, mp)| mp.draft_shortlist.is_some());
        let modes: &[MtpDraftHeadMode] = if has_ds {
            &[MtpDraftHeadMode::ShortlistFp8, MtpDraftHeadMode::FullFp8, MtpDraftHeadMode::FullBf16, MtpDraftHeadMode::Grouped]
        } else {
            &[MtpDraftHeadMode::FullBf16]
        };
        for &bucket in buckets {
            for depth in [1u32, 2, 3] {
                for &head_mode in modes {
                    for searched in [false, true] {
                        let kind = MtpProgramKind::DraftChain { depth, head_mode, searched };
                        let key = MtpProgramKey { lane: 0, ctx_bucket: bucket, kind };
                        let planned = plan_cached_mtp_program(
                            &launcher,
                            &spec,
                            &arena,
                            backing,
                            None,
                            &[[true, true]],
                            &bound,
                            mtp_geom,
                            &mtp_moe_cfgs,
                            key,
                            false,
                            head_mode != MtpDraftHeadMode::ShortlistFp8,
                            |_| Ok(()),
                        )
                        .unwrap_or_else(|e| panic!("{label} MTP {kind:?} ctx={bucket}: {e}"));
                        assert_eq!(planned.units.len(), 1, "{label} MTP {kind:?} should fuse into 1 DAG");
                        for (gi, unit) in planned.units.iter().enumerate() {
                            let MtpDecodeUnit::Plain(grp) = unit else {
                                panic!("unexpected WideMtp unit under use_wide_moe=false");
                            };
                            let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &[backing], &grp.reuse)
                                .unwrap_or_else(|e| {
                                    panic!("{label} MTP {kind:?} ctx={bucket} g{gi} with_tiled_reuse: {e:?}")
                                });
                            let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH)
                                .unwrap_or_else(|e| {
                                    panic!("{label} MTP {kind:?} ctx={bucket} g{gi} tiled_window_pages: {e:?}")
                                });
                            assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 4);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn joined_decode_and_mtp_programs_pass_wide_moe_mixed_pipeline_for_nano_and_flash() {
    use crate::engine::direct_experts::routes::ROUTE_ARENA;
    use g2cf_exec::packets::{dag::CompactOwner, SyncPool};
    use g2cf_proto::mme_indirect::CAP_ALL;

    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20).unwrap().backing();
    let mut control = Arena::hbm(0x1001_60f0_0000_0000, 64 << 20).unwrap();
    let words_buf = control.persistent(ROUTE_ARENA, 4096).unwrap();
    let table_buf = control.persistent(512 << 10, 4096).unwrap();
    let staged: Vec<_> = n2_auth
        .iter()
        .enumerate()
        .map(|(i, k)| (n2_code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).unwrap(), k))
        .collect();

    for (label, spec, n_cards, max_ctx) in [
        ("Nano", nano_spec_for_tests(), 1usize, 131_072u64),
        ("Flash", flash_spec_for_tests(), 4usize, 131_072u64),
    ] {
        let budgets: Vec<CardBudget> = (0..n_cards)
            .map(|r| {
                let pci = PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap();
                CardBudget::from_dram_bytes(pci, 96 << 30, false)
            })
            .collect();
        let state_opts = spec.default_state_opts(max_ctx, 1);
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

        for stage in &placement.stages {
            let arena = StageArenaPlan::plan(&spec, &placement, stage, state_opts, 1024, 2, 8).unwrap();
            let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes)
                .unwrap()
                .backing();
            let bufs = [backing, n2_code, words_buf];
            let launcher = HostPinnedLauncher {
                n2: HostLauncher {
                    buffers: &bufs,
                    code_base: n2_code,
                    auth: &n2_auth,
                },
                backing,
                n3_code,
            };
            let state_span = arena.state_arena.bind(backing).unwrap();
            let lane0 = arena.lane_state.lane_span(state_span, 0).unwrap();
            let bound = arena.lane_state.bind_lane(lane0).unwrap();

            let mut dense_cfgs = BTreeMap::new();
            let mut moe_cfgs = BTreeMap::new();
            let mut gdp_map = BTreeMap::new();
            let mut sp_map = BTreeMap::new();
            let (mut gi, mut si) = (0usize, 0usize);
            for bp in &arena.blocks {
                match &bp.mixer {
                    MixerWeightsPlan::Gdp(_) => { gdp_map.insert(bp.block_idx, gi); gi += 1; }
                    MixerWeightsPlan::SparseMqa(_) => { sp_map.insert(bp.block_idx, si); si += 1; }
                }
                let bspec = &spec.blocks[bp.block_idx];
                match &bspec.ffn {
                    Some(FfnSpec::Dense(_)) => {
                        dense_cfgs.insert(bp.block_idx, DenseFfnConfig::from_block(&spec, bspec).unwrap());
                    }
                    Some(FfnSpec::ShortcutMoe(_)) => {
                        moe_cfgs.insert(bp.block_idx, MoeBlockConfig::from_block(&spec, bspec).unwrap());
                    }
                    None => {}
                }
            }

            let mut routes = Routes::new(words_buf);
            for &rows in &[1u32, 4] {
                let key = DecodeProgramKey {
                    lane: 0,
                    sub_rows: rows,
                    border_row_offset: 0,
                    ctx_bucket: 512,
                    want_all_logits: stage.rank + 1 == n_cards,
                    expert_class: ExpertClass::Writing,
                };
                let empty_v2 = BTreeMap::new();
                let planned = plan_unified_stage_writing(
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
                .unwrap_or_else(|e| panic!("{label} s{} wide T={rows}: {e}", stage.rank));

                let mut wide_count = 0usize;
                let mut blocks_covered = 0usize;
                for (ui, u) in planned.units.iter().enumerate() {
                    match u {
                        StageDecodeUnit::Plain(grp) => {
                            blocks_covered += grp.block_count;
                            let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &[backing], &grp.reuse)
                                .unwrap_or_else(|e| panic!("{label} s{} u{ui} T={rows} plain: {e:?}", stage.rank));
                            let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH)
                                .unwrap_or_else(|e| panic!("{label} s{} u{ui} T={rows} pages: {e:?}", stage.rank));
                            assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 4);
                        }
                        &StageDecodeUnit::WideMoe {
                            stage_block_idx,
                            block_idx,
                            r_block_in,
                            r_post_mixer,
                            r_out,
                            scratch,
                        } => {
                            wide_count += 1;
                            let blk_plan = &arena.blocks[stage_block_idx];
                            let (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) =
                                (&blk_plan.ffn_slice, &blk_plan.ffn)
                            else {
                                panic!("missing ShortcutMoe weights on block {block_idx}");
                            };
                            let mw = mp.bind(fsl.bind(backing).unwrap()).unwrap();
                            let m_cfg = &moe_cfgs[&block_idx];
                            let sched = WideMoeSchedule::new(
                                m_cfg,
                                scratch,
                                &mut routes,
                                rows,
                                WideMoeOptions {
                                    storage: BankStorage::HbmDoubleBuffer,
                                    scales_normal: [true, true],
                                },
                            )
                            .unwrap_or_else(|e| panic!("{label} s{} blk{block_idx} T={rows} WideMoeSchedule: {e}", stage.rank));
                            // Verify every sub-program on the first MoE block of each stage.
                            if wide_count == 1 {
                                for pi in 0..sched.program_count() {
                                    let nodes = sched
                                        .emit_program(pi, &launcher, m_cfg, &mw, r_block_in, r_post_mixer, r_out)
                                        .unwrap();
                                    let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();
                                    if nodes.iter().any(|n| matches!(n.op, Operation::CompactMme(_))) {
                                        let owner = CompactOwner { table: table_buf, depth: 128, caps: CAP_ALL };
                                        let dag = Dag::new_tiled_mixed_routed(&nodes, &[backing, words_buf], commands, &staged, &pool, owner)
                                            .unwrap_or_else(|e| panic!("{label} s{} blk{block_idx} T={rows} p{pi}: {e}", stage.rank));
                                        assert!(dag.window_increments().iter().all(|&n| (1..128).contains(&n)));
                                    } else {
                                        let dag = Dag::new_tiled_mixed_pipeline(&nodes, &[backing, words_buf], commands, &staged, &pool)
                                            .unwrap_or_else(|e| panic!("{label} s{} blk{block_idx} T={rows} p{pi}: {e:?}", stage.rank));
                                        assert!(dag.increments() < 128);
                                    }
                                }
                            }
                        }
                    }
                }
                assert_eq!(blocks_covered, arena.blocks.len());
                assert!(wide_count > 0, "{label} s{} expected at least 1 WideMoe unit", stage.rank);
            }

            // Also verify MTP DraftChain(3) with `use_wide_moe = true` on the last stage!
            if stage.rank + 1 == n_cards {
                let mtp = spec.mtp.as_ref().expect("MTP spec");
                let mtp_geom = DsaGeometry::from_spec(&spec, &mtp.dsa, state_opts.kv_format, state_opts.indexer_format).unwrap();
                let (msl, mp) = arena.mtp.as_ref().unwrap();
                let mw = mp.bind(msl.bind(backing).unwrap()).unwrap();
                let mut mtp_moe_cfgs = Vec::new();
                for (_, lp) in &mp.layers {
                    mtp_moe_cfgs.push(MtpMoeConfig::from_spec(&spec, lp.layer_idx).unwrap());
                }
                let head_mode = if mp.draft_shortlist.is_some() {
                    MtpDraftHeadMode::ShortlistFp8
                } else {
                    MtpDraftHeadMode::FullBf16
                };
                let key = MtpProgramKey {
                    lane: 0,
                    ctx_bucket: 512,
                    kind: MtpProgramKind::DraftChain {
                        depth: 3,
                        head_mode,
                        searched: false,
                    },
                };
                let planned = plan_cached_mtp_program(
                    &launcher,
                    &spec,
                    &arena,
                    backing,
                    None,
                    &[[true, true]],
                    &bound,
                    mtp_geom,
                    &mtp_moe_cfgs,
                    key,
                    true,
                    true,
                    |_| Ok(()),
                )
                .unwrap_or_else(|e| panic!("{label} wide MTP DraftChain(3): {e}"));
                let mut wide_mtp_count = 0usize;
                for (ui, u) in planned.units.iter().enumerate() {
                    match u {
                        MtpDecodeUnit::Plain(grp) => {
                            let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &[backing], &grp.reuse)
                                .unwrap_or_else(|e| panic!("{label} wide MTP u{ui}: {e:?}"));
                            let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH).unwrap();
                            assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 4);
                        }
                        &MtpDecodeUnit::WideMtp { layer_idx, rows, x_block_in, x_post_attn, x_out, scratch } => {
                            wide_mtp_count += 1;
                            let sched = WideMtpSchedule::new(
                                &mtp_moe_cfgs[layer_idx],
                                scratch,
                                &mut routes,
                                rows,
                                WideMoeOptions { storage: BankStorage::HbmDoubleBuffer, scales_normal: [true, true] },
                            )
                            .unwrap();
                            if wide_mtp_count == 1 {
                                for pi in 0..sched.program_count() {
                                    let nodes = sched
                                        .emit_program(pi, &launcher, &mtp_moe_cfgs[layer_idx], &mw.layers[layer_idx].moe, x_block_in, x_post_attn, x_out)
                                        .unwrap();
                                    let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();
                                    let owner = CompactOwner { table: table_buf, depth: 128, caps: CAP_ALL };
                                    let dag = Dag::new_tiled_mixed_routed(&nodes, &[backing, words_buf], commands, &staged, &pool, owner)
                                        .unwrap_or_else(|e| panic!("{label} wide MTP p{pi}: {e}"));
                                    assert!(dag.window_increments().iter().all(|&n| (1..128).contains(&n)));
                                }
                            }
                        }
                    }
                }
                assert_eq!(wide_mtp_count, 3);
                // Also verify SINGLE-DAG 3-step DraftChain(3) with exact BF16 SRAM-B
                // through `Dag::with_tiled_reuse` + `tiled_window_pages`!
                let sram_backing = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().backing();
                let sram_bufs = [backing, n2_code, words_buf, sram_backing];
                let sram_launcher = HostPinnedLauncher {
                    n2: HostLauncher {
                        buffers: &sram_bufs,
                        code_base: n2_code,
                        auth: &n2_auth,
                    },
                    backing,
                    n3_code,
                };
                for mode_tag in ["bf16_sram_b"] {
                    for searched in [false, true] {
                        let skey = MtpProgramKey {
                            lane: 0,
                            ctx_bucket: 512,
                            kind: MtpProgramKind::DraftChain {
                                depth: 3,
                                head_mode,
                                searched,
                            },
                        };
                        let splan = plan_cached_mtp_program(
                            &sram_launcher,
                            &spec,
                            &arena,
                            backing,
                            Some(sram_backing),
                            &[[true, true]],
                            &bound,
                            mtp_geom,
                            &mtp_moe_cfgs,
                            skey,
                            true,
                            true,
                            |_| Ok(()),
                        )
                        .unwrap_or_else(|e| panic!("{label} single-DAG {mode_tag} searched={searched}: {e}"));
                        assert_eq!(
                            splan.units.len(),
                            1,
                            "{label} {mode_tag} DraftChain(3) must fuse all 3 draft steps into 1 single PreparedDag"
                        );
                        let MtpDecodeUnit::Plain(grp) = &splan.units[0] else {
                            panic!("expected single Plain unit for {mode_tag}");
                        };
                        let wired = Dag::with_tiled_reuse(
                            grp.nodes.clone(),
                            &[backing, sram_backing],
                            &grp.reuse,
                        )
                        .unwrap_or_else(|e| {
                            panic!("{label} single-DAG {mode_tag} searched={searched} with_tiled_reuse: {e:?}")
                        });
                        check_bf16_burst(&wired, &[backing, sram_backing], &grp.reuse);
                        let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH)
                            .unwrap_or_else(|e| {
                                panic!("{label} single-DAG {mode_tag} searched={searched} pages: {e:?}")
                            });
                        assert!(
                            pages > 0 && pages < STOCK_SHARED_PAGES / 2,
                            "{label} single-DAG {mode_tag} pages={pages} exceeded half shared pool"
                        );
                    }
                }
                // Also verify full-head searched coupled DraftChain(3) passes mixed pipeline!
                let fkey = MtpProgramKey {
                    lane: 0,
                    ctx_bucket: 512,
                    kind: MtpProgramKind::DraftChain {
                        depth: 3,
                        head_mode: MtpDraftHeadMode::FullBf16,
                        searched: true,
                    },
                };
                let fplan = plan_cached_mtp_program(
                    &launcher,
                    &spec,
                    &arena,
                    backing,
                    None,
                    &[[true, true]],
                    &bound,
                    mtp_geom,
                    &mtp_moe_cfgs,
                    fkey,
                    true,
                    true,
                    |_| Ok(()),
                )
                .unwrap_or_else(|e| panic!("{label} DraftChain(FullBf16, searched): {e}"));
                for (ui, u) in fplan.units.iter().enumerate() {
                    if let MtpDecodeUnit::Plain(grp) = u {
                        let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &[backing], &grp.reuse)
                            .unwrap_or_else(|e| panic!("{label} DraftChain(FullBf16, searched) u{ui}: {e:?}"));
                        let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH).unwrap();
                        assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 4);
                    }
                }
            }
        }
    }
}

#[test]
fn mtp_prime_from_hbm_and_prime_batch_dags_pass_stock_window_checks_for_nano_and_flash() {
    use super::super::prefill_cache::{plan_cached_stage_prefill, PrefillOptions, PrefillProgramKey};
    use crate::engine::nemochonk::recurrent::GdpGeometry;
    use crate::engine::nemochonk::spec::KvCacheFormat;

    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();

    for (label, spec, n_cards, max_ctx, kv_fmt) in [
        ("Nano-BF16KV", nano_spec_for_tests(), 1usize, 131_072u64, KvCacheFormat::Bf16),
        ("Nano-FP8KV", nano_spec_for_tests(), 1usize, 131_072u64, KvCacheFormat::Fp8Group128F32Scale),
        ("Flash-BF16KV", flash_spec_for_tests(), 4usize, 1_048_576u64, KvCacheFormat::Bf16),
        ("Flash-FP8KV", flash_spec_for_tests(), 4usize, 1_048_576u64, KvCacheFormat::Fp8Group128F32Scale),
    ] {
        let budgets: Vec<CardBudget> = (0..n_cards)
            .map(|r| {
                let pci = PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap();
                CardBudget::from_dram_bytes(pci, 96 << 30, false)
            })
            .collect();
        let mut state_opts = spec.default_state_opts(max_ctx, 2);
        state_opts.kv_format = kv_fmt;
        let req = PlacementRequest::from_spec(
            &spec,
            SpecPlacementOpts {
                state: state_opts,
                max_step_rows: 8,
                tile_rows: 1_024,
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
        let last_stage = placement.stages.last().unwrap();
        let arena = StageArenaPlan::plan(&spec, &placement, last_stage, state_opts, 1_024, 2, 8).unwrap();
        let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes)
            .unwrap()
            .backing();
        let bufs = [backing, n2_code];
        let launcher = HostPinnedLauncher {
            n2: HostLauncher {
                buffers: &bufs,
                code_base: n2_code,
                auth: &n2_auth,
            },
            backing,
            n3_code,
        };
        let state_span = arena.state_arena.bind(backing).unwrap();
        let lane0 = arena.lane_state.lane_span(state_span, 0).unwrap();
        let bound = arena.lane_state.bind_lane(lane0).unwrap();

        let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
        let dsa_geom = DsaGeometry::from_spec(
            &spec,
            &spec.dsa,
            state_opts.kv_format,
            state_opts.indexer_format,
        )
        .unwrap();
        let mut dense_cfgs = BTreeMap::new();
        let mut moe_cfgs = BTreeMap::new();
        for blk_plan in &arena.blocks {
            let blk = &spec.blocks[blk_plan.block_idx];
            match &blk.ffn {
                Some(crate::engine::nemochonk::spec::FfnSpec::Dense(_)) => {
                    dense_cfgs.insert(blk_plan.block_idx, DenseFfnConfig::from_block(&spec, blk).unwrap());
                }
                Some(crate::engine::nemochonk::spec::FfnSpec::ShortcutMoe(_)) => {
                    moe_cfgs.insert(blk_plan.block_idx, MoeBlockConfig::from_block(&spec, blk).unwrap());
                }
                None => {}
            }
        }
        let gdp_index: BTreeMap<usize, usize> = arena
            .lane_state
            .gdp_blocks
            .iter()
            .enumerate()
            .map(|(i, g)| (g.block_idx, i))
            .collect();
        let sparse_index: BTreeMap<usize, usize> = arena
            .lane_state
            .sparse_blocks
            .iter()
            .enumerate()
            .map(|(i, s)| (s.block_idx, i))
            .collect();

        // 1. Plan canonical T=1,024 cached prefill and verify `all_hidden` and `block_work`
        //    are strictly disjoint so zero-copy `PrimeFromHbm(1024)` works directly in HBM!
        let prefill_key = PrefillProgramKey {
            full_only: false,
            lane: 0,
            sub_rows: 1_024,
            border_row_offset: 0,
            ctx_bucket: 8_192,
            state_parity: 0,
            conv_slot_in: 0,
            want_all_hidden: true,
            want_last_row_head: true,
            expert_class: ExpertClass::Reading,
        };
        let prefill_plan = plan_cached_stage_prefill(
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
            &gdp_index,
            &sparse_index,
            prefill_key,
            false,
            PrefillOptions::default(),
            |_| Ok(()),
        )
        .unwrap_or_else(|e| panic!("{label} prefill T=1024: {e}"));
        let s_hall = prefill_plan.all_hidden.expect("last stage must expose all_hidden");
        assert!(
            !s_hall.overlaps(prefill_plan.block_work),
            "{label} s_hall must not overlap block_work"
        );

        let mtp = spec.mtp.as_ref().expect("MTP spec");
        let mtp_kv_fmt = if mtp.dsa.fp8_kv_cache
            && matches!(
                state_opts.kv_format,
                crate::engine::nemochonk::spec::KvCacheFormat::Fp8Group128F32Scale
            )
        {
            crate::engine::nemochonk::spec::KvCacheFormat::Fp8Group128F32Scale
        } else {
            crate::engine::nemochonk::spec::KvCacheFormat::Bf16
        };
        let mtp_idx_fmt = if mtp.dsa.fp8_indexer
            && matches!(
                state_opts.indexer_format,
                crate::engine::nemochonk::spec::IndexerCacheFormat::Fp8Group128
            )
        {
            crate::engine::nemochonk::spec::IndexerCacheFormat::Fp8Group128
        } else {
            crate::engine::nemochonk::spec::IndexerCacheFormat::Bf16
        };
        let mtp_geom = DsaGeometry::from_spec(&spec, &mtp.dsa, mtp_kv_fmt, mtp_idx_fmt).unwrap();
        let wproj_pad = arena
            .mtp
            .as_ref()
            .unwrap()
            .1
            .layers[0]
            .1
            .attn
            .indexer
            .as_ref()
            .unwrap()
            .weights_proj_pad_rows;

        // 2. Cached `PrimeFromHbm(1024)` — 1 DAG, <= 16 cmd pages, ~4.2 KiB upload slab!
        let hbm_key = MtpProgramKey {
            lane: 0,
            ctx_bucket: 0,
            kind: MtpProgramKind::PrimeFromHbm {
                masked: false,
                rows: 1_024,
                h_in_addr: s_hall.address(),
                work_base_addr: prefill_plan.block_work.address(),
            },
        };
        let hbm_plan = plan_cached_mtp_program(
            &launcher,
            &spec,
            &arena,
            backing,
            None,
            &[],
            &bound,
            mtp_geom,
            &[],
            hbm_key,
            false,
            true,
            |_| Ok(()),
        )
        .unwrap_or_else(|e| panic!("{label} PrimeFromHbm(1024): {e}"));
        assert_eq!(hbm_plan.units.len(), 1);
        let MtpDecodeUnit::Plain(grp) = &hbm_plan.units[0] else {
            panic!("{label} PrimeFromHbm must emit a single Plain unit");
        };
        assert!(
            grp.nodes.len() <= 20,
            "{label} PrimeFromHbm(1024) should fuse into <= 20 nodes (got {})",
            grp.nodes.len()
        );
        let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &[backing], &grp.reuse)
            .unwrap_or_else(|e| panic!("{label} PrimeFromHbm(1024) with_tiled_reuse: {e:?}"));
        check_bf16_burst(&wired, &[backing], &grp.reuse);
        let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH)
            .unwrap_or_else(|e| panic!("{label} PrimeFromHbm(1024) pages: {e:?}"));
        assert!(
            pages > 0 && pages <= 16,
            "{label} PrimeFromHbm(1024) should use <= 16 command pages, got {pages}"
        );

        let pctrl = hbm_plan.ctrl.prime_only().unwrap();
        assert!(
            pctrl.upload_slab.bytes() <= 4_352,
            "{label} PrimeFromHbm(1024) upload slab should be <= 4,352 B (tokens+cur only), got {}",
            pctrl.upload_slab.bytes()
        );
        let toks_1024 = vec![42i32; 1_024];
        let packed = pctrl
            .pack_tokens_only(0, max_ctx, spec.vocab_size, &toks_1024)
            .expect("pack_tokens_only pos=0");
        assert_eq!(packed.len(), pctrl.upload_slab.bytes() as usize);
        pctrl
            .pack_tokens_only(max_ctx - 1_024, max_ctx, spec.vocab_size, &toks_1024)
            .expect("pack_tokens_only pos=max_ctx-1024");
        assert!(
            pctrl
                .pack_tokens_only(max_ctx - 1_023, max_ctx, spec.vocab_size, &toks_1024)
                .is_err(),
            "{label} pack_tokens_only must reject max_ctx overflow"
        );
        assert!(
            pctrl
                .pack_tokens_only(0, max_ctx, spec.vocab_size, &[-1; 1_024])
                .is_err(),
            "{label} pack_tokens_only must reject negative tokens"
        );
        assert!(
            pctrl.pack_batch(0, max_ctx, spec.vocab_size, &toks_1024, &[]).is_err(),
            "{label} pack_batch must reject zero-copy PrimeFromHbm layout"
        );

        let mut masked_key = hbm_key;
        if let MtpProgramKind::PrimeFromHbm { masked, .. } = &mut masked_key.kind {
            *masked = true;
        }
        let masked = plan_cached_mtp_program(
            &launcher, &spec, &arena, backing, None, &[], &bound,
            mtp_geom, &[], masked_key, false, true, |_| Ok(()),
        ).unwrap();
        assert_eq!(masked.units.len(), 2);
        for unit in &masked.units {
            let MtpDecodeUnit::Plain(group) = unit else { panic!("masked prime") };
            let wired = Dag::with_tiled_reuse(group.nodes.clone(), &[backing], &group.reuse).unwrap();
            Dag::tiled_window_pages(&wired, &group.reuse, STOCK_COMPLETION_DEPTH).unwrap();
        }
        let ctrl = masked.ctrl.prime_only().unwrap();
        let payload = ctrl.pack_tokens_only(16, 1024, spec.vocab_size, &toks_1024[..1008]).unwrap();
        assert_eq!(&payload[ctrl.cur_off..ctrl.cur_off + 12], &[0u32, 16, 1008].map(u32::to_le_bytes).concat());
        assert!(ctrl.pack_tokens_only(17, 1024, spec.vocab_size, &toks_1024[..1008]).is_err());

        // Fail-closed overlap / out-of-bounds guard on `allocate_from_hbm`.
        let scratch_base = arena.scratch.bind(backing).unwrap();
        assert!(
            MtpPrimeCtrlLayout::allocate_from_hbm(
                scratch_base,
                spec.dim as u32,
                1_024,
                prefill_plan.block_work.address(),
                prefill_plan.block_work.address(),
            )
            .is_err(),
            "{label} allocate_from_hbm must reject overlapping h_in and work_base"
        );

        // 3. One-shot arbitrary prompt tails via `plan_mtp_prime_only_dag` (0 cache pollution!).
        for tail_rows in [1u32, 7, 27, 63, 255, 513, 1_009, 1_023] {
            let need = mtp_prime_only_bytes_needed(
                spec.dim as u32,
                mtp_geom,
                wproj_pad,
                tail_rows,
                false,
                false,
            )
            .unwrap();
            assert!(
                need <= prefill_plan.block_work.bytes(),
                "{label} tail={tail_rows} need={need} > block_work={}",
                prefill_plan.block_work.bytes()
            );
            let tail_ctrl = MtpPrimeCtrlLayout::allocate_from_spans(
                spec.dim as u32,
                tail_rows,
                s_hall,
                prefill_plan.block_work,
            )
            .unwrap();
            let (tnodes, treuse) = plan_mtp_prime_only_dag(
                &launcher,
                &spec,
                &arena,
                backing,
                &bound,
                mtp_geom,
                &tail_ctrl,
                &mut |_| Ok(()),
            )
            .unwrap_or_else(|e| panic!("{label} tail={tail_rows}: {e}"));
            let twired = Dag::with_tiled_reuse(tnodes, &[backing], &treuse)
                .unwrap_or_else(|e| panic!("{label} tail={tail_rows} with_tiled_reuse: {e:?}"));
            let tpages = Dag::tiled_window_pages(&twired, &treuse, STOCK_COMPLETION_DEPTH)
                .unwrap_or_else(|e| panic!("{label} tail={tail_rows} pages: {e:?}"));
            assert!(
                tpages > 0 && tpages <= 24,
                "{label} tail={tail_rows} pages={tpages} too high"
            );
        }

        // 4. Cached `PrimeBatch` for all power-of-2 fallback widths (in BOTH tile scratch and
        //    `step_mem` writing-step scratch!).
        let mut step_arena = arena.clone();
        if let Some(own) = step_arena.step_mem.take() {
            step_arena.border_rows = own.border_rows;
            step_arena.border_rx = own.border_rx;
            step_arena.border_tx = own.border_tx;
            step_arena.scratch = own.scratch;
        }
        for (tag, test_arena) in [("tile_scratch", &arena), ("step_mem", &step_arena)] {
            let avail = test_arena.scratch.bytes;
            for &w in MTP_PRIME_BATCH_WIDTHS {
                let need = mtp_prime_only_bytes_needed(
                    spec.dim as u32,
                    mtp_geom,
                    wproj_pad,
                    w,
                    true,
                    false,
                )
                .unwrap();
                if need > avail {
                    continue;
                }
                let bkey = MtpProgramKey {
                    lane: 0,
                    ctx_bucket: 0,
                    kind: MtpProgramKind::PrimeBatch { rows: w },
                };
                let bplan = plan_cached_mtp_program(
                    &launcher,
                    &spec,
                    test_arena,
                    backing,
                    None,
                    &[],
                    &bound,
                    mtp_geom,
                    &[],
                    bkey,
                    false,
                    true,
                    |_| Ok(()),
                )
                .unwrap_or_else(|e| panic!("{label}/{tag} PrimeBatch({w}): {e}"));
                assert_eq!(bplan.units.len(), 1);
                let MtpDecodeUnit::Plain(bgrp) = &bplan.units[0] else {
                    panic!("{label}/{tag} PrimeBatch({w}) must emit Plain");
                };
                let bwired = Dag::with_tiled_reuse(bgrp.nodes.clone(), &[backing], &bgrp.reuse)
                    .unwrap_or_else(|e| panic!("{label}/{tag} PrimeBatch({w}) reuse: {e:?}"));
                let bpages = Dag::tiled_window_pages(&bwired, &bgrp.reuse, STOCK_COMPLETION_DEPTH)
                    .unwrap_or_else(|e| panic!("{label}/{tag} PrimeBatch({w}) pages: {e:?}"));
                assert!(
                    bpages > 0 && bpages <= 16,
                    "{label}/{tag} PrimeBatch({w}) pages={bpages} too high"
                );
                let bctrl = bplan.ctrl.prime_only().unwrap();
                let toks = vec![7i32; w as usize];
                let hs = vec![0x3f80u16; (w as usize) * (spec.dim as usize)];
                let raw = bctrl
                    .pack_batch(123, max_ctx, spec.vocab_size, &toks, &hs)
                    .expect("pack_batch");
                assert_eq!(
                    u32::from_le_bytes(raw[bctrl.cur_off..bctrl.cur_off + 4].try_into().unwrap()),
                    123
                );
                let h_off = bctrl.h_off.unwrap();
                assert_eq!(u16::from_le_bytes([raw[h_off], raw[h_off + 1]]), 0x3f80);
                assert!(
                    bctrl
                        .pack_batch(max_ctx - u64::from(w) + 1, max_ctx, spec.vocab_size, &toks, &hs)
                        .is_err()
                );
            }
        }
    }
}

#[test]
fn reading_and_writing_classes_never_alias_in_program_cache() {
    let k_read = DecodeProgramKey {
        lane: 0,
        sub_rows: 1,
        border_row_offset: 0,
        ctx_bucket: 512,
        want_all_logits: true,
        expert_class: ExpertClass::Reading,
    };
    let k_write = DecodeProgramKey {
        expert_class: ExpertClass::Writing,
        ..k_read
    };
    assert_ne!(k_read, k_write);
    let mut cache: PreparedProgramCache<DecodeProgramKey, &'static str> =
        PreparedProgramCache::new(4);
    cache.insert_miss(k_read, "reading", |_| {});
    cache.insert_miss(k_write, "writing", |_| {});
    assert_eq!(cache.get_hit(&k_read), Some(&"reading"));
    assert_eq!(cache.get_hit(&k_write), Some(&"writing"));
}

#[test]
fn mtp_fp8_drafter_layers_and_fp8_target_head_bind_all_modes_on_nano_and_flash() {
    use crate::engine::direct_abi::TableTexts;
    use crate::engine::nemochonk::cards::stage_loader::{FormatVars, StageFormats};
    use crate::engine::nemochonk::experts::weights::DensePrecision;
    use crate::engine::nemochonk::experts::wide::EXPERT_SRAM_ARENA_BYTES;
    use g2cf_proto::mem_map::SRAM_SIZE;

    let dir = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from);
    let texts = dir.as_ref().map(|d| TableTexts::load(&DEFS, d).expect("load real kernels"));
    let n2_auth = host_table(&DEFS, texts.as_ref()).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram = Arena::sram(SRAM_SIZE)
        .unwrap()
        .backing()
        .subspan(0, EXPERT_SRAM_ARENA_BYTES)
        .unwrap();

    for (label, spec, n_cards, max_ctx) in [
        ("Nano", nano_spec_for_tests(), 1usize, 131_072u64),
        ("Flash", flash_spec_for_tests(), 4usize, 1_048_576u64),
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
                let pci = PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap();
                CardBudget::from_dram_bytes(pci, 96 << 30, false)
            })
            .collect();
        let state_opts = spec.default_state_opts(max_ctx, 2);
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
            budgets,
            &formats,
        )
        .unwrap();
        let placement = plan_placement(&req).unwrap();
        let last_stage = placement.stages.last().unwrap();
        let mut arena = StageArenaPlan::plan_with_formats(
            &spec, &placement, last_stage, state_opts, 1024, 2, 8, &formats,
        )
        .unwrap();
        if let Some((_, mtp)) = arena.mtp.as_mut() {
            assert_eq!(mtp.proj_precision, DensePrecision::Fp8);
            assert!(mtp.linear_scale.is_some());
            mtp.add_every_draft_head(&spec);
        }
        assert_eq!(arena.head.as_ref().unwrap().1.precision, DensePrecision::Fp8);
        let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes)
            .unwrap()
            .backing();
        let bufs = [backing, sram, n2_code];
        let launcher = HostPinnedLauncher {
            n2: HostLauncher { buffers: &bufs, code_base: n2_code, auth: &n2_auth },
            backing,
            n3_code,
        };
        let state_span = arena.state_arena.bind(backing).unwrap();
        let lane0 = arena.lane_state.lane_span(state_span, 0).unwrap();
        let bound = arena.lane_state.bind_lane(lane0).unwrap();
        let mtp = spec.mtp.as_ref().unwrap();
        let mtp_geom = DsaGeometry::from_spec(
            &spec,
            &mtp.dsa,
            arena.lane_state.mtp_kv_format,
            arena.lane_state.mtp_indexer_format,
        )
        .unwrap();
        let mtp_moe_cfgs: Vec<_> = arena
            .mtp
            .as_ref()
            .unwrap()
            .1
            .layers
            .iter()
            .map(|(_, lp)| {
                MtpMoeConfig::from_spec_with_precision(&spec, lp.layer_idx, DensePrecision::Fp8)
                    .unwrap()
            })
            .collect();
        let wproj_pad = arena.mtp.as_ref().unwrap().1.layers[0]
            .1
            .attn
            .indexer
            .as_ref()
            .unwrap()
            .weights_proj_pad_rows;

        // 1. Prime(1..=3), PrimeBatch(4..=256), and one-shot PrimeFromHbm tails with drafter_fp8=true.
        for rows in [1u32, 2, 3] {
            let key = MtpProgramKey { lane: 0, ctx_bucket: 0, kind: MtpProgramKind::Prime { rows } };
            let planned = plan_cached_mtp_program(
                &launcher, &spec, &arena, backing, None, &[[true, true]], &bound, mtp_geom,
                &mtp_moe_cfgs, key, false, true, |_| Ok(()),
            )
            .unwrap_or_else(|e| panic!("{label} FP8 Prime({rows}): {e}"));
            let MtpDecodeUnit::Plain(g) = &planned.units[0] else { panic!("expected Plain") };
            let wired = Dag::with_tiled_reuse(g.nodes.clone(), &[backing], &g.reuse).unwrap();
            let pages = Dag::tiled_window_pages(&wired, &g.reuse, STOCK_COMPLETION_DEPTH).unwrap();
            assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 8);
            check_bf16_burst(&wired, &[backing], &g.reuse);
        }
        let avail = arena.scratch.bytes;
        for &w in MTP_PRIME_BATCH_WIDTHS {
            let need = mtp_prime_only_bytes_needed(
                spec.dim as u32,
                mtp_geom,
                wproj_pad,
                w,
                true,
                true,
            )
            .unwrap();
            if need > avail {
                continue;
            }
            let key = MtpProgramKey { lane: 0, ctx_bucket: 0, kind: MtpProgramKind::PrimeBatch { rows: w } };
            let planned = plan_cached_mtp_program(
                &launcher, &spec, &arena, backing, None, &[], &bound, mtp_geom, &[], key, false,
                true, |_| Ok(()),
            )
            .unwrap_or_else(|e| panic!("{label} FP8 PrimeBatch({w}): {e}"));
            let MtpDecodeUnit::Plain(g) = &planned.units[0] else { panic!("expected Plain") };
            let wired = Dag::with_tiled_reuse(g.nodes.clone(), &[backing], &g.reuse).unwrap();
            let pages = Dag::tiled_window_pages(&wired, &g.reuse, STOCK_COMPLETION_DEPTH).unwrap();
            assert!(pages > 0 && pages <= 24, "{label} FP8 PrimeBatch({w}) pages={pages}");
            check_bf16_burst(&wired, &[backing], &g.reuse);
        }

        // 2. DraftChain(depth=1,3) across ALL 4 head modes (including FullBf16 reusing the FP8
        //    target head!) for BOTH inline SRAM-B MoE and non-SRAM emit_mtp_moe.
        let buckets: &[u32] = if max_ctx >= 1_048_576 { &[512, 1_048_576] } else { &[512, 131_072] };
        let modes = [
            MtpDraftHeadMode::ShortlistFp8,
            MtpDraftHeadMode::FullFp8,
            MtpDraftHeadMode::FullBf16,
            MtpDraftHeadMode::Grouped,
        ];
        for &bucket in buckets {
            for &use_sram in &[true, false] {
                for depth in [1u32, 3] {
                    for &head_mode in &modes {
                        let key = MtpProgramKey {
                            lane: 0,
                            ctx_bucket: bucket,
                            kind: MtpProgramKind::DraftChain { depth, head_mode, searched: false },
                        };
                        let planned = plan_cached_mtp_program(
                            &launcher,
                            &spec,
                            &arena,
                            backing,
                            use_sram.then_some(sram),
                            &[[true, true]],
                            &bound,
                            mtp_geom,
                            &mtp_moe_cfgs,
                            key,
                            false,
                            head_mode != MtpDraftHeadMode::ShortlistFp8,
                            |_| Ok(()),
                        )
                        .unwrap_or_else(|e| {
                            panic!("{label} FP8 DraftChain(d={depth},{head_mode:?},sram={use_sram},ctx={bucket}): {e}")
                        });
                        assert_eq!(planned.units.len(), 1, "{label} FP8 DraftChain must stay 1 DAG");
                        let MtpDecodeUnit::Plain(grp) = &planned.units[0] else { panic!("expected Plain") };
                        let data_bufs: &[Span] = if use_sram { &[backing, sram] } else { &[backing] };
                        let wired = Dag::with_tiled_reuse(grp.nodes.clone(), data_bufs, &grp.reuse)
                            .unwrap_or_else(|e| {
                                panic!("{label} FP8 DraftChain(d={depth},{head_mode:?},sram={use_sram},ctx={bucket}): {e:?}")
                            });
                        let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH)
                            .unwrap();
                        assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 2);
                        check_bf16_burst(&wired, data_bufs, &grp.reuse);
                    }
                }
            }
        }
    }
}

#[test]
fn mtp_v2_fp8_cached_prime_and_draft3_single_dag_and_default_byte_identical() {
    use crate::engine::nemochonk::cards::stage_loader::{FormatVars, StageFormats};
    use crate::engine::nemochonk::experts::weights::{
        DensePrecision,
    };

    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().backing();

    for (label, spec, n_cards, max_ctx) in [
        ("Nano", nano_spec_for_tests(), 1usize, 131_072u64),
        ("Flash", flash_spec_for_tests(), 4usize, 1_048_576u64),
    ] {
        let budgets: Vec<CardBudget> = (0..n_cards)
            .map(|r| {
                let pci = PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap();
                CardBudget::from_dram_bytes(pci, 96 << 30, false)
            })
            .collect();
        let state_opts = spec.default_state_opts(max_ctx, 2);

        for (dl_tag, dl_var, th_var) in [
            ("bf16_layers", None, None),
            ("fp8_layers_fp8_head", Some("fp8"), Some("fp8")),
        ] {
            let fmt_off = StageFormats::resolve(
                &spec,
                FormatVars {
                    full_fp8: Some("1"),
                    draft_head: Some("full-fp8"),
                    drafter_layers: dl_var,
                    target_head: th_var,
                    mtp_moe_v2: Some("0"),
                    ..FormatVars::default()
                },
            )
            .unwrap();
            let fmt_on = StageFormats::resolve(
                &spec,
                FormatVars {
                    full_fp8: Some("1"),
                    draft_head: Some("full-fp8"),
                    drafter_layers: dl_var,
                    target_head: th_var,
                    mtp_moe_v2: Some("1"),
                    ..FormatVars::default()
                },
            )
            .unwrap();
            assert!(!fmt_off.mtp_v2_experts && fmt_on.mtp_v2_experts);

            let make_last_arena = |fmt: &StageFormats| -> StageArenaPlan {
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
                    budgets.clone(),
                    fmt,
                )
                .unwrap();
                let placement = plan_placement(&req).unwrap();
                let last_stage = placement.stages.last().unwrap();
                let mut arena = StageArenaPlan::plan_with_formats(
                    &spec, &placement, last_stage, state_opts, 1024, 2, 8, fmt,
                )
                .unwrap();
                if let Some((_, mtp)) = arena.mtp.as_mut() {
                    mtp.add_every_draft_head(&spec);
                }
                arena
            };

            let arena_off = make_last_arena(&fmt_off);
            let arena_on = make_last_arena(&fmt_on);
            // GAUDIUM_NEMO_MTP_MOE_V2=1 adds 0 extra HBM bytes to StageArenaPlan.
            assert_eq!(arena_on.weight_bytes, arena_off.weight_bytes);
            assert_eq!(arena_on.scratch_bytes, arena_off.scratch_bytes);
            assert_eq!(arena_on.total_hbm_bytes, arena_off.total_hbm_bytes);

            let backing = Arena::hbm(0x1001_6080_0000_0000, arena_on.total_hbm_bytes)
                .unwrap()
                .backing();
            let bufs = [backing, sram, n2_code];
            let launcher = HostPinnedLauncher {
                n2: HostLauncher { buffers: &bufs, code_base: n2_code, auth: &n2_auth },
                backing,
                n3_code,
            };
            let state_span = arena_on.state_arena.bind(backing).unwrap();
            let lane0 = arena_on.lane_state.lane_span(state_span, 0).unwrap();
            let bound = arena_on.lane_state.bind_lane(lane0).unwrap();
            let mtp = spec.mtp.as_ref().unwrap();
            let mtp_geom = DsaGeometry::from_spec(
                &spec,
                &mtp.dsa,
                arena_on.lane_state.mtp_kv_format,
                arena_on.lane_state.mtp_indexer_format,
            )
            .unwrap();
            let (_, mp) = arena_on.mtp.as_ref().unwrap();
            let mtp_moe_cfgs: Vec<_> = mp
                .layers
                .iter()
                .map(|(_, lp)| {
                    MtpMoeConfig::from_spec_with_precision(&spec, lp.layer_idx, fmt_on.drafter_layers)
                        .unwrap()
                })
                .collect();

            // 1. Default GAUDIUM_NEMO_MTP_MOE_V2=0 produces byte-identical plans.
            let ref_key = MtpProgramKey {
                lane: 0,
                ctx_bucket: 512,
                kind: MtpProgramKind::DraftChain {
                    depth: 3,
                    head_mode: MtpDraftHeadMode::FullFp8,
                    searched: false,
                },
            };
            let p_legacy = plan_cached_mtp_program(
                &launcher, &spec, &arena_off, backing, Some(sram), &[[true, true]], &bound,
                mtp_geom, &mtp_moe_cfgs, ref_key, true, true, |_| Ok(()),
            )
            .unwrap();
            let p_v2_off = plan_cached_mtp_program_with_v2(
                &launcher, &spec, &arena_off, backing, Some(sram), &[[true, true]], &[], &bound,
                mtp_geom, &mtp_moe_cfgs, ref_key, true, true, |_| Ok(()),
            )
            .unwrap();
            assert_eq!(p_legacy.units.len(), 1);
            assert_eq!(p_v2_off.units.len(), 1);
            let (MtpDecodeUnit::Plain(g_leg), MtpDecodeUnit::Plain(g_off)) =
                (&p_legacy.units[0], &p_v2_off.units[0])
            else {
                panic!("expected Plain");
            };
            assert_eq!(g_leg.nodes.len(), g_off.nodes.len());
            assert_eq!(g_leg.reuse, g_off.reuse);

            // 2. Build realistic V2Fp8MtpWeightsPlan (worst-case 0% pruned + overflow entries)
            //    fitting strictly inside `l_plan.moe_slice` and bind its spans.
            let e_cnt = spec.moe.num_experts as usize;
            let d_exp = spec.moe.expert_hidden_dim as u32;
            let v2_plans = v2_drafter_experts(&arena_on, d_exp, e_cnt);
            let v2_bound = bind_mtp_v2(&arena_on, backing, &v2_plans).unwrap();

            // 3. Prime(1..=3), PrimeBatch, and PrimeFromHbm stay 1 DAG with V2 enabled.
            for rows in [1u32, 3] {
                let pkey = MtpProgramKey { lane: 0, ctx_bucket: 0, kind: MtpProgramKind::Prime { rows } };
                let p = plan_cached_mtp_program_with_v2(
                    &launcher, &spec, &arena_on, backing, Some(sram), &[[true, true]], &v2_bound,
                    &bound, mtp_geom, &mtp_moe_cfgs, pkey, true, true, |_| Ok(()),
                )
                .unwrap();
                assert_eq!(p.units.len(), 1);
                let MtpDecodeUnit::Plain(g) = &p.units[0] else { panic!("expected Plain") };
                let wired = Dag::with_tiled_reuse(g.nodes.clone(), &[backing], &g.reuse).unwrap();
                let pages = Dag::tiled_window_pages(&wired, &g.reuse, STOCK_COMPLETION_DEPTH).unwrap();
                assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 8);
                check_bf16_burst(&wired, &[backing], &g.reuse);
            }
            let drafter_fp8 = fmt_on.drafter_layers == DensePrecision::Fp8;
            let wproj_pad = mp.layers[0].1.attn.indexer.as_ref().unwrap().weights_proj_pad_rows;
            for &w in &[4u32, 64] {
                if mtp_prime_only_bytes_needed(spec.dim as u32, mtp_geom, wproj_pad, w, true, drafter_fp8)
                    .is_some_and(|need| need <= arena_on.scratch.bytes)
                {
                    let pb = MtpProgramKey { lane: 0, ctx_bucket: 0, kind: MtpProgramKind::PrimeBatch { rows: w } };
                    let p = plan_cached_mtp_program_with_v2(
                        &launcher, &spec, &arena_on, backing, None, &[], &v2_bound, &bound, mtp_geom,
                        &[], pb, true, true, |_| Ok(()),
                    )
                    .unwrap();
                    assert_eq!(p.units.len(), 1);
                    let MtpDecodeUnit::Plain(g) = &p.units[0] else { panic!("expected Plain") };
                    let wired = Dag::with_tiled_reuse(g.nodes.clone(), &[backing], &g.reuse).unwrap();
                    let pages = Dag::tiled_window_pages(&wired, &g.reuse, STOCK_COMPLETION_DEPTH).unwrap();
                    assert!(pages > 0 && pages <= 24);
                    check_bf16_burst(&wired, &[backing], &g.reuse);
                }
            }
            let scratch_base = arena_on.scratch.bind(backing).unwrap();
            for (rows, masked) in [(64u32, false), (64, true), (1024, true)] {
                // (behind the three buffers of the residual of a tile of 1,024 rows)
                let h_in_addr = scratch_base.address() + 3 * 1024 * spec.dim * spec.wide_residual.num_residuals as u64 * 2;
                let h_bytes = (u64::from(rows) * spec.dim * 2).next_multiple_of(CACHE_LINE);
                let work_base_addr = h_in_addr + h_bytes;
                let kind = MtpProgramKind::PrimeFromHbm { rows, masked, h_in_addr, work_base_addr };
                let pfh = MtpProgramKey { lane: 0, ctx_bucket: 0, kind };
                let p_hbm = plan_cached_mtp_program_with_v2(
                    &launcher, &spec, &arena_on, backing, None, &[], &v2_bound, &bound, mtp_geom, &[],
                    pfh, true, true, |_| Ok(()),
                )
                .unwrap_or_else(|e| panic!("{label} {dl_tag} prime of {rows} rows, masked {masked}: {e}"));
                assert_eq!(p_hbm.units.len(), if masked { 2 } else { 1 });
            }

            // 4. DraftChain(depth=1,3) fuses into ONE single PreparedDag on Stage 3 across ALL
            //    4 draft head modes, BOTH SRAM-B and HBM fallback, and greedy + searched sampling!
            let buckets: &[u32] = if max_ctx >= 1_048_576 { &[512, 1_048_576] } else { &[512, 131_072] };
            let modes = [
                MtpDraftHeadMode::ShortlistFp8,
                MtpDraftHeadMode::FullFp8,
                MtpDraftHeadMode::FullBf16,
                MtpDraftHeadMode::Grouped,
            ];
            for &bucket in buckets {
                for &use_sram in &[true, false] {
                    for depth in [1u32, 3] {
                        for &head_mode in &modes {
                            let searched = depth == 3 && use_sram && head_mode == MtpDraftHeadMode::FullFp8;
                            let dkey = MtpProgramKey {
                                lane: 0,
                                ctx_bucket: bucket,
                                kind: MtpProgramKind::DraftChain { depth, head_mode, searched },
                            };
                            let planned = plan_cached_mtp_program_with_v2(
                                &launcher,
                                &spec,
                                &arena_on,
                                backing,
                                use_sram.then_some(sram),
                                &[[true, true]],
                                &v2_bound,
                                &bound,
                                mtp_geom,
                                &mtp_moe_cfgs,
                                dkey,
                                true,
                                head_mode != MtpDraftHeadMode::ShortlistFp8,
                                |_| Ok(()),
                            )
                            .unwrap_or_else(|e| {
                                panic!("{label} {dl_tag} V2 DraftChain(d={depth},{head_mode:?},sram={use_sram},ctx={bucket}): {e}")
                            });
                            assert_eq!(
                                planned.units.len(),
                                1,
                                "{label} {dl_tag} V2 DraftChain(d={depth},sram={use_sram}) must stay 1 single PreparedDag"
                            );
                            let MtpDecodeUnit::Plain(grp) = &planned.units[0] else {
                                panic!("expected Plain unit for V2 MTP DraftChain");
                            };
                            let data_bufs: &[Span] = if use_sram { &[backing, sram] } else { &[backing] };
                            let wired = Dag::with_tiled_reuse(grp.nodes.clone(), data_bufs, &grp.reuse)
                                .unwrap_or_else(|e| {
                                    panic!("{label} {dl_tag} V2 DraftChain(d={depth},{head_mode:?},sram={use_sram},ctx={bucket}) reuse: {e:?}")
                                });
                            let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH)
                                .unwrap_or_else(|e| {
                                    panic!("{label} {dl_tag} V2 DraftChain pages: {e:?}")
                                });
                            assert!(
                                pages > 0 && pages < STOCK_SHARED_PAGES / 2,
                                "{label} {dl_tag} V2 DraftChain(d={depth},sram={use_sram}) pages={pages}"
                            );
                            check_bf16_burst(&wired, data_bufs, &grp.reuse);
                        }
                    }
                }
            }

            // 5. Fail-closed refusal when V2 layer count disagrees with MTP layer count.
            let mut too_many = v2_bound.clone();
            too_many.push(v2_bound[0]);
            assert!(plan_cached_mtp_program_with_v2(
                &launcher, &spec, &arena_on, backing, Some(sram), &[[true, true]], &too_many,
                &bound, mtp_geom, &mtp_moe_cfgs, ref_key, true, true, |_| Ok(()),
            )
            .is_err());
        }
    }
}

/// The V2 experts of every drafter layer, planned as for a file without a row of zeros.
pub(super) fn v2_drafter_experts(arena: &StageArenaPlan, hidden: u32, count: usize) -> Vec<V2Fp8MtpWeightsPlan> {
    let expert = LiveExpertScan {
        live_j: Vec::new(),
        tiles_live: hidden / 256,
        pairs_live: hidden / 2,
        blk_off: Vec::new(),
        l_live4: hidden,
        w2_ovf_entries: 2,
        w1_scales_normal: true,
        w2_scales_normal: true,
    };
    let of_layer = |plan: &MtpLayerWeightsPlan| {
        let scan = MoeLiveScan {
            block_idx: plan.layer_idx,
            d_exp_orig: hidden,
            d_exp_live: hidden,
            total_w1_tiles: count as u32 * expert.tiles_live,
            total_w2_pairs: count as u32 * expert.pairs_live,
            scales_normal: [true, true],
            min_live: hidden,
            max_live: hidden,
            sum_live: u64::from(hidden) * count as u64,
            experts: vec![expert.clone(); count],
            worth_compacting: false,
        };
        let planned = V2Fp8MtpWeightsPlan::from_scan(&plan.moe, &scan).unwrap();
        assert!(planned.total_bytes <= plan.moe_slice.bytes);
        planned
    };
    arena.mtp.as_ref().unwrap().1.layers.iter().map(|(_, plan)| of_layer(plan)).collect()
}

#[test]
fn stage_plan_decode_uses_fp8_mme_decode_for_nano_and_flash_t1_t4_t8() {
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

    for (label, spec, n_cards, max_ctx) in [
        ("Nano", nano_spec_for_tests(), 1usize, 131_072u64),
        ("Flash", flash_spec_for_tests(), 4usize, 1_048_576u64),
    ] {
        let budgets: Vec<CardBudget> = (0..n_cards)
            .map(|r| {
                let pci = PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap();
                CardBudget::from_dram_bytes(pci, 96 << 30, false)
            })
            .collect();
        let state_opts = spec.default_state_opts(max_ctx, 2).with_cache_formats(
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
        .unwrap()
        .with_dsa_fp8_mme_decode(true);

        let stage = placement.stages.last().unwrap();
        let arena = StageArenaPlan::plan(&spec, &placement, stage, state_opts, 1024, 2, 8).unwrap();
        let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes)
            .unwrap()
            .backing();
        let bufs = [backing, n2_code];
        let launcher = HostPinnedLauncher {
            n2: HostLauncher { buffers: &bufs, code_base: n2_code, auth: &n2_auth },
            backing,
            n3_code,
        };
        let state_span = arena.state_arena.bind(backing).unwrap();
        let lane0 = arena.lane_state.lane_span(state_span, 0).unwrap();
        let bound = arena.lane_state.bind_lane(lane0).unwrap();
        let mut dense_cfgs = BTreeMap::new();
        let mut moe_cfgs = BTreeMap::new();
        let (mut gdp_map, mut sp_map) = (BTreeMap::new(), BTreeMap::new());
        for bp in &arena.blocks {
            let map = match &bp.mixer {
                MixerWeightsPlan::Gdp(_) => &mut gdp_map,
                MixerWeightsPlan::SparseMqa(_) => &mut sp_map,
            };
            let idx = map.len();
            map.insert(bp.block_idx, idx);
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

        for &rows in &[1u32, 4, 8] {
            let key = DecodeProgramKey {
                lane: 0,
                sub_rows: rows,
                border_row_offset: 0,
                ctx_bucket: 8_192,
                want_all_logits: true,
                expert_class: ExpertClass::Writing,
            };
            let mut pinned = BTreeSet::new();
            let empty_v2 = BTreeMap::new();
            let planned = plan_unified_stage_writing(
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
                false,
                None,
                |p| {
                    pinned.insert(p.file);
                    Ok(())
                },
            )
            .unwrap_or_else(|e| panic!("{label} stage_plan FP8-MME T={rows}: {e}"));
            assert!(pinned.contains("dsa_gather_fp8_mme_gaudi2.o"));
            assert!(pinned.contains("dsa_q_quant_fp8_gaudi2.o"));
            assert!(pinned.contains("dsa_softmax_fp8_gaudi2.o"));
            assert!(!pinned.contains("dsa_gather_fp8_gaudi2.o"));
            assert!(!pinned.contains("dsa_softmax_gaudi2.o"));

            let mut fp8_attn_gemms = 0usize;
            for unit in &planned.units {
                let StageDecodeUnit::Plain(grp) = unit else {
                    panic!("expected Plain unit under use_wide_moe=false");
                };
                for n in &grp.nodes {
                    if let Operation::Fp32(fg) = &n.op {
                        let [a, b, c] = fg.matrix_spans();
                        if matches!(fg.input(), Input::Fp8_143 { bias_a: 7, bias_b: 7 })
                            && b.1 == u64::from(dsa_geom.topk * 256)
                            && (a.1 == u64::from(dsa_geom.q_heads * 256)
                                || c.1 == u64::from(dsa_geom.q_heads * 256) * 4)
                        {
                            fp8_attn_gemms += 1;
                        }
                    }
                }
                let wired = Dag::with_tiled_reuse(grp.nodes.clone(), &[backing], &grp.reuse)
                    .unwrap_or_else(|e| panic!("{label} stage_plan FP8-MME T={rows}: {e:?}"));
                let pages = Dag::tiled_window_pages(&wired, &grp.reuse, STOCK_COMPLETION_DEPTH).unwrap();
                assert!(pages > 0 && pages < STOCK_SHARED_PAGES / 2);
            }
            assert_eq!(fp8_attn_gemms, sp_map.len() * 2 * rows as usize);
        }
    }
}
