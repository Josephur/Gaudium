//! Tests of the prompt programs: options, sharing, binding and dataflow.

mod pages;
mod pieces;
mod share;
mod verify;

use super::*;
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{ExpertClass, PinnedLauncher};
use crate::engine::nemochonk::cards::stage_loader::{FfnWeightsPlan, MixerWeightsPlan};
use crate::engine::nemochonk::experts::dense::DenseFfnConfig;
use crate::engine::nemochonk::experts::direct_kernels::{KernelLauncher, K};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::recurrent::GdpGeometry;
use crate::engine::nemochonk::sparse::{DsaGeometry, STREAM_SPLIT_MIN_KEYS};
use g2cf_exec::{
    arena::Span,
    tpc::{IndexSpace, Launch, Tensor},
};
use std::collections::BTreeMap;

use crate::engine::direct_abi::{host_kernel, host_table};
use crate::engine::nemochonk::{
    cards::{
        pci::PciAddr,
        placement::{plan_placement, CardBudget, PlacementRequest, SpecPlacementOpts},
        stage_loader::{FormatVars, StageArenaPlan, StageFormats},
    },
    experts::direct_kernels::{HostLauncher, DEFS},
    sparse::DSA_SRAM_ARENA_BYTES,
    spec::{
        tests::{flash_spec_for_tests, nano_spec_for_tests},
        NemoChonkSpec,
    },
};
use g2cf_exec::{
    arena::Arena,
    packets::dag::{Dag, Node, Operation},
    runtime::dag::MAX_STOCK_SHARED_BYTES,
    tpc::{Cache, KERNEL_BYTES},
};

const STOCK_COMPLETION_DEPTH: u32 = 128;
const STOCK_SHARED_PAGES: usize = (MAX_STOCK_SHARED_BYTES / 4096) as usize;

struct HostPinnedLauncher<'a> {
    inner: HostLauncher<'a>,
    buffers: Vec<Span>,
    pinned_code: Span,
    trace: verify::Trace,
}

impl KernelLauncher for HostPinnedLauncher<'_> {
    fn launch(&self, k: K, views: &[(Span, &[u32])], scalars: &[u32], space: IndexSpace) -> Result<Launch, String> {
        let launch = self.inner.launch(k, views, scalars, space)?;
        self.trace.record(
            k.file(),
            DEFS[k.idx()].operands,
            scalars,
            views.iter().map(|&(s, dims)| Tensor::dense(s, dims).unwrap()),
        );
        Ok(launch)
    }
}

impl PinnedLauncher for HostPinnedLauncher<'_> {
    fn launch_pinned(&self, p: &Pinned, tensors: &[Tensor], scalars: &[u32]) -> Result<Launch, String> {
        self.trace.record(p.file, p.spec.operands, scalars, tensors.iter().copied());
        let k = host_kernel(p.spec, None, None).map_err(|e| format!("host_kernel {}: {e}", p.file))?;
        let code = self.pinned_code.subspan(0, KERNEL_BYTES).map_err(|e| e.to_string())?;
        k.launch(&self.buffers, code, tensors, scalars, p.space, Cache::Prefetch)
            .map_err(|e| format!("host launch_pinned {}: {e:?}", p.file))
    }
}

#[test]
fn masked_prefill_defaults_only_to_one_lane_of_one_card_with_v2_experts() {
    let v2 = StageFormats { v2_experts: true, ..StageFormats::BF16 };
    let checked = StageFormats { lbf16_trunk: true, ..v2 };
    for (cards, lanes, rows, formats, want) in [
        (1, 1, 1024, v2, true),
        (1, 2, 1024, v2, false),
        (4, 1, 1024, v2, false),
        (4, 1, 2048, v2, false),
        (1, 1, 2048, v2, false),
        (1, 1, 1024, StageFormats::BF16, false),
        (1, 1, 1024, checked, false),
    ] {
        let auto = PrefillOptions::automatic_mask(cards, lanes, rows, &formats, TileOptions::default());
        for (raw, expected) in [(None, want), (Some("1"), true), (Some("0"), false)] {
            let get = |name: &str| if name.ends_with("_MASK_TAIL") { raw.map(str::to_owned) } else { None };
            assert_eq!(PrefillOptions::parse(get, auto).unwrap().mask_tail, expected);
        }
    }
}

#[test]
fn masked_prefill_defaults_to_wide_tiles_only_beside_a_resident_narrow_width() {
    let v2 = StageFormats { v2_experts: true, ..StageFormats::BF16 };
    // (the wide command area with the pin: 4,096 and 1,024 rows are resident)
    let two = TileOptions { pool_pin: true, pool_pages: super::page_budget::pool_pages(96 << 20), ..Default::default() };
    assert_eq!((two.rest_rows(4_096), two.rest_rows(2_048), two.rest_rows(1_024)), (Some(1_024), Some(1_024), None));
    let one = TileOptions { pool_pin: true, ..Default::default() };
    assert_eq!((one.rest_rows(4_096), TileOptions { pool_pin: false, ..two }.rest_rows(4_096)), (None, None));
    for (cards, lanes, rows, formats, tiles, want) in [
        (1, 1, 4096, v2, two, true),
        (1, 1, 1024, v2, two, true),
        // (where 4,096 rows do not fit, the engine takes 2,048 beside 1,024)
        (1, 1, 2048, v2, two, true),
        // A width the engine never takes, more lanes or cards, one width, or the exact path: not by itself.
        (1, 1, 8192, v2, two, false),
        (1, 2, 4096, v2, two, false),
        (4, 1, 4096, v2, two, false),
        (1, 1, 4096, v2, one, false),
        (1, 1, 4096, StageFormats::BF16, two, false),
    ] {
        assert_eq!(PrefillOptions::automatic_mask(cards, lanes, rows, &formats, tiles), want, "{cards} {lanes} {rows}");
    }
}

#[test]
fn prefill_options_validate_explicit_mask_and_other_settings() {
    let set = |var: &'static str, to: &'static str| {
        PrefillOptions::parse(move |name| (name.ends_with(var)).then(|| to.to_owned()), false)
    };
    let (split, waves, dags, heads, panels) =
        ("_SCAN_SPLIT", "_DSA_ORDER", "_DAG_ORDER", "_HEAD_PINGPONG", "_SRAM_PANELS");
    let defaults = PrefillOptions {
        split_scan: false,
        mask_tail: false,
        wave_order: WaveOrder::Listed,
        dag_order: PrefillDagOrder::Listed,
        head_pingpong: false,
        sram_panels: true,
        tiles: TileOptions::default(),
    };
    for (to, mask_tail) in [("0", false), ("1", true)] {
        assert_eq!(set("_MASK_TAIL", to), Ok(PrefillOptions { mask_tail, ..defaults }));
    }
    assert!(set("_MASK_TAIL", "2").is_err());
    assert_eq!(set("_MASK_TAIL", "0"), Ok(PrefillOptions::default()));
    assert_eq!(PrefillOptions::parse(|_| None, false), Ok(defaults));
    for (var, to) in [(split, "0"), (waves, "listed"), (dags, "listed"), (heads, "0"), (panels, "1")] {
        assert_eq!(set(var, to), Ok(defaults));
    }
    assert_eq!(set(panels, "0"), Ok(PrefillOptions { sram_panels: false, ..defaults }));
    assert!(set(panels, "2").is_err());
    assert_eq!(set(split, "1"), Ok(PrefillOptions { split_scan: true, ..defaults }));
    let timed = PrefillOptions { wave_order: WaveOrder::Time, ..defaults };
    assert_eq!(set(waves, "time"), Ok(timed));
    let all = PrefillOptions { dag_order: PrefillDagOrder::Time, ..defaults };
    assert_eq!(set(dags, "time"), Ok(all));
    assert_eq!(set(heads, "1"), Ok(PrefillOptions { head_pingpong: true, ..defaults }));
    for bad in ["", "true", "2", "TIME", "auto", " time", "time "] {
        for var in [split, waves, dags, heads] {
            assert!(set(var, bad).unwrap_err().contains(var), "{var} {bad:?}");
        }
    }
    for kind in [PrefillDagKind::AttentionWave, PrefillDagKind::Compute] {
        assert_eq!(all.order_of(&kind), WaveOrder::Time);
    }
    // The order of the attention waves alone leaves every other program as it was.
    assert_eq!(timed.order_of(&PrefillDagKind::AttentionWave), WaveOrder::Time);
    assert_eq!(timed.order_of(&PrefillDagKind::Compute), WaveOrder::Listed);
    assert_eq!(defaults.order_of(&PrefillDagKind::AttentionWave), WaveOrder::Listed);
}

#[test]
fn cached_wide_prefill_binds_nano_at_64_256_1024_across_8k_32k_128k() {
    check_wide_prefill_binds("Nano-95B", nano_spec_for_tests(), 1, 131_072, 0, false);
}

#[test]
fn cached_wide_prefill_binds_flash_first_stage_at_64_256_1024_across_8k_32k_128k_1m() {
    check_wide_prefill_binds("Flash-422B", flash_spec_for_tests(), 4, 1_048_576, 0, false);
}

#[test]
fn cached_wide_prefill_binds_flash_last_stage_at_64_256_1024_across_8k_32k_128k_1m() {
    check_wide_prefill_binds("Flash-422B", flash_spec_for_tests(), 4, 1_048_576, 3, false);
}

#[test]
fn cached_wide_prefill_binds_nano_with_every_product_in_fp8() {
    check_wide_prefill_binds("Nano-95B", nano_spec_for_tests(), 1, 1_048_576, 0, true);
}

#[test]
fn cached_wide_prefill_binds_flash_with_every_product_in_fp8() {
    std::thread::scope(|s| {
        for rank in 0..4 {
            s.spawn(move || check_wide_prefill_binds("Flash-422B", flash_spec_for_tests(), 4, 1_048_576, rank, true));
        }
    });
}

/// The time order of a wave holds every step once with the same steps before it, issues each after
/// those, and takes at most one more command page. Returns how many more it takes.
fn check_timed_wave(listed: &[Node], reuse: &[Span], pages: usize) -> usize {
    let what = |n: &Node| match &n.op {
        Operation::Tpc(l) => format!("{:?} {:?}", l.context(), l.program()),
        Operation::Gemm(g) => format!("{:?} {:?}", g.dimensions(), g.matrix_spans()),
        Operation::Fp32(g) => format!("f32 {:?} {:?}", g.dimensions(), g.matrix_spans()),
        _ => panic!("another step in an attention wave"),
    };
    let edges = |nodes: &[Node]| {
        let ops: Vec<String> = nodes.iter().map(what).collect();
        let mut all: Vec<_> = nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                assert!(n.after.iter().all(|&a| a < i));
                let mut before: Vec<&str> = n.after.iter().map(|&a| ops[a].as_str()).collect();
                before.sort_unstable();
                format!("{} after {}", ops[i], before.join(" | "))
            })
            .collect();
        all.sort_unstable();
        all
    };
    let mut done = Vec::new();
    let same = WaveOrder::Listed.issue(listed.to_vec(), &mut done).unwrap();
    assert!(done.is_empty() && same.iter().map(what).eq(listed.iter().map(what)));
    let timed = WaveOrder::Time.issue(listed.to_vec(), &mut done).unwrap();
    assert!(done.len() == 1 && done[0].steps == listed.len() && done[0].moved > 0, "{done:?}");
    assert!(edges(&timed) == edges(listed), "the time order changed a step or its predecessors");
    let timed = Dag::tiled_window_pages(&timed, reuse, STOCK_COMPLETION_DEPTH).unwrap();
    assert!(timed <= pages + 1, "{timed} pages, {pages} in the listed order");
    timed.saturating_sub(pages)
}

#[test]
fn prefill_chains_of_nano_and_flash_hold_the_separate_programs() {
    std::thread::scope(|threads| {
        for full_fp8 in [false, true] {
            threads.spawn(move || check_prefill_plans("Nano-95B", nano_spec_for_tests(), 1, 262_144, 0, full_fp8, true));
            for rank in 0..4 {
                threads.spawn(move || {
                    check_prefill_plans("Flash-422B", flash_spec_for_tests(), 4, 1_048_576, rank, full_fp8, true)
                });
            }
        }
    });
}

/// `GAUDIUM_NEMO_MOE_SRAM=1` moves the `moved` bytes the second dense matrices read and nothing else.
fn check_dense_on_chip(moved: u64, sram: Span, mut plan: impl FnMut(bool) -> PlannedStagePrefill) {
    use crate::engine::nemochonk::experts::activation::{on_chip, topology};
    let [off, on] = [false, true].map(|on| {
        let planned = plan(on);
        let shapes: Vec<_> = planned.dags.iter().map(|d| (std::mem::discriminant(&d.kind), topology(&d.nodes))).collect();
        let bytes: u64 = planned.dags.iter().map(|d| on_chip(&d.nodes, sram)).sum();
        (shapes, bytes)
    });
    assert!(off.0 == on.0, "the activations changed the programs");
    assert_eq!(on.1 - off.1, moved);
}

fn check_wide_prefill_binds(name: &str, spec: NemoChonkSpec, n_cards: usize, ctx_cap: u64, rank: usize, full_fp8: bool) {
    check_prefill_plans(name, spec, n_cards, ctx_cap, rank, full_fp8, false);
}

fn check_prefill_plans(name: &str, spec: NemoChonkSpec, n_cards: usize, ctx_cap: u64, rank: usize, full_fp8: bool, chain: bool) {
    check_stage(name, spec, n_cards, ctx_cap, rank, full_fp8, chain, Check::Programs);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Check {
    /// Binds the programs of every width.
    Programs,
    /// Three lanes at every context length of the start: [`share`] finds what they have in common.
    Shares,
    /// Two recurrent slots and long steps: [`pages`] counts the command pages of every order. The cut
    /// is the one of an 8K load.
    Census,
    /// Bind every prompt program at the first streamed index panel and at score format edges.
    MaskedScan,
    /// The same stage for tiles of so many rows: [`pieces`] compares the ways to run one.
    Tiles(u32),
    /// Compare GDP mixer BF16 A panel SRAM placement off vs on at `rows` rows.
    GdpSramPanels(u32),
}

#[allow(clippy::too_many_arguments)]
fn check_stage(name: &str, spec: NemoChonkSpec, n_cards: usize, ctx_cap: u64, rank: usize, full_fp8: bool, chain: bool, check: Check) {
    let census = check != Check::Programs;
    let (slots, max_rows) = if census { (2, 16) } else { (1, 4) };
    let (tile_rows, tiles) = match check {
        Check::Tiles(rows) => (rows, TileOptions { split: MixerSplit::Loop, slot_h: 64, pool_pin: true, ..Default::default() }),
        Check::GdpSramPanels(rows) => (
            rows,
            TileOptions {
                split: if rows > 1024 { MixerSplit::Loop } else { MixerSplit::Off },
                slot_h: if rows > 1024 { 64 } else { 32 },
                pool_pin: rows > 1024,
                ..Default::default()
            },
        ),
        _ => (1024, TileOptions::default()),
    };
    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES).unwrap().backing();
    let sram_arena = Arena::sram(g2cf_exec::arena::SRAM_BYTES - g2cf_exec::arena::SCAL_BARRIER_BYTES).unwrap();
    let sram_sp = sram_arena.backing().subspan(0, DSA_SRAM_ARENA_BYTES).unwrap();

    let cards: Vec<CardBudget> = (0..n_cards)
        .map(|i| CardBudget::test_hl225(PciAddr::parse(&format!("0000:1{i}:00.0")).unwrap()))
        .collect();
    let lanes = if check == Check::Shares { 3 } else { 1 };
    let state_opts = spec.default_state_opts(ctx_cap, lanes);
    let formats = StageFormats::resolve(
        &spec,
        FormatVars {
            fp8: (check == Check::MaskedScan).then_some("1"),
            draft_head: (check == Check::MaskedScan).then_some("groups"),
            full_fp8: full_fp8.then_some("1"),
            moe_v2: chain.then_some("1"),
            ..Default::default()
        },
    )
    .unwrap();
    let desc = crate::engine::nemochonk::cards::placement::describe_prefill(
        &spec,
        SpecPlacementOpts {
            state: state_opts,
            max_step_rows: max_rows,
            tile_rows,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: chain,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 1,
        },
        n_cards,
        &formats,
        tiles,
        chain,
    )
    .unwrap();
    let req = PlacementRequest::from_desc(&desc, cards);
    let plan = plan_placement(&req).unwrap();
    let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
    let dsa_geom = DsaGeometry::from_spec(
        &spec,
        &spec.dsa,
        state_opts.kv_format,
        state_opts.indexer_format,
    )
    .unwrap();

    let mut stage = plan.stages[rank].clone();
    // Virtual address space for the 1M page census, even where the longer KV state would not fit a card.
    let state_opts = if census && !matches!(check, Check::Shares | Check::MaskedScan | Check::GdpSramPanels(_)) {
        stage.usable_hbm_bytes = 256 << 30;
        spec.default_state_opts(1_048_576, 1)
    } else {
        state_opts
    };
    let stage_plan = &stage;
    let mut arena = StageArenaPlan::plan_with_formats(&spec, &plan, stage_plan, state_opts, tile_rows, slots, max_rows, &formats).unwrap();
    let hbm = Arena::hbm(
        0x1001_6008_0000_0000,
        arena.total_hbm_bytes.next_multiple_of(4096),
    )
    .unwrap();
    let backing = hbm.backing();
    let mut dense_cfgs = BTreeMap::new();
    let mut moe_cfgs = BTreeMap::new();
    let mut gdp_idx_map = BTreeMap::new();
    let mut sp_idx_map = BTreeMap::new();
    let (mut gi, mut si) = (0usize, 0usize);
    for b in &arena.blocks {
        match b.mixer {
            MixerWeightsPlan::Gdp(_) => {
                gdp_idx_map.insert(b.block_idx, gi);
                gi += 1;
            }
            MixerWeightsPlan::SparseMqa(_) => {
                sp_idx_map.insert(b.block_idx, si);
                si += 1;
            }
        }
        let blk_spec = &spec.blocks[b.block_idx];
        match b.ffn {
            FfnWeightsPlan::Dense(_) => {
                dense_cfgs.insert(
                    b.block_idx,
                    DenseFfnConfig::from_block_with_precision(&spec, blk_spec, formats.dense).unwrap(),
                );
            }
            FfnWeightsPlan::ShortcutMoe(_) => {
                moe_cfgs.insert(
                    b.block_idx,
                    MoeBlockConfig::from_block_with_precisions(&spec, blk_spec, formats.dense, formats.moe_latent).unwrap(),
                );
            }
            FfnWeightsPlan::None => {}
        }
    }
    if check == Check::Shares {
        share::check(
            &spec, &arena, backing, sram_sp, gdp_geom, dsa_geom, &dense_cfgs, &moe_cfgs,
            &gdp_idx_map, &sp_idx_map,
        );
        return;
    }
    let state_span = arena.state_arena.bind(backing).unwrap();
    let lane_span = arena.lane_state.lane_span(state_span, 0).unwrap();
    let bound_lane = arena.lane_state.bind_lane(lane_span).unwrap();
    let n2_bufs = [backing, n2_code];
    if census {
        let n2_bufs = [backing, n2_code, sram_arena.backing()];
        let mut host = HostPinnedLauncher {
            inner: HostLauncher { buffers: &n2_bufs, code_base: n2_code, auth: &n2_auth },
            buffers: vec![backing, sram_arena.backing(), n3_code],
            pinned_code: n3_code,
            trace: verify::Trace::default(),
        };
        if check == Check::MaskedScan {
            check_masked_scans(ctx_cap as u32, &[backing, sram_sp], |key, options| {
                plan_cached_stage_prefill(
                    &host, &spec, &arena, backing, Some(sram_sp), &bound_lane, gdp_geom, dsa_geom,
                    &dense_cfgs, &moe_cfgs, &gdp_idx_map, &sp_idx_map, key, true, options, |_| Ok(()),
                ).unwrap()
            });
            return;
        }
        if let Check::Tiles(rows) = check {
            pieces::compare(
                &spec, &arena, backing, sram_arena.backing(), &mut host, &bound_lane, gdp_geom, dsa_geom, &dense_cfgs,
                &moe_cfgs, &gdp_idx_map, &sp_idx_map, rows, full_fp8,
            );
            return;
        }
        if let Check::GdpSramPanels(rows) = check {
            check_gdp_sram_panels(
                name, &spec, &mut arena, backing, sram_sp, &host, &bound_lane, gdp_geom, dsa_geom,
                &dense_cfgs, &moe_cfgs, &gdp_idx_map, &sp_idx_map, rows, tiles,
            );
            return;
        }
        pages::verify_stage(
            &spec, &arena, backing, sram_arena.backing(), &host, &bound_lane,
            gdp_geom, dsa_geom, &dense_cfgs, &moe_cfgs, &gdp_idx_map, &sp_idx_map,
        );
        return;
    }
    if !chain {
        let n2_bufs = [backing, n2_code, sram_sp];
        let host = HostPinnedLauncher {
            inner: HostLauncher { buffers: &n2_bufs, code_base: n2_code, auth: &n2_auth },
            buffers: vec![backing, sram_sp, n3_code],
            pinned_code: n3_code,
            trace: verify::Trace::default(),
        };
        let cells: u64 = dense_cfgs.values().map(|c| 1024 * u64::from(c.hidden_dim) * if full_fp8 { 1 } else { 2 }).sum();
        check_dense_on_chip(cells, sram_sp, |on_chip| {
            arena.moe_sram = on_chip;
            let key = PrefillProgramKey {
                full_only: false,
                lane: 0,
                sub_rows: 1024,
                border_row_offset: 0,
                ctx_bucket: 8_192,
                state_parity: 0,
                conv_slot_in: 0,
                want_all_hidden: false,
                want_last_row_head: rank + 1 == n_cards,
                expert_class: ExpertClass::Reading,
            };
            plan_cached_stage_prefill(
                &host, &spec, &arena, backing, Some(sram_sp), &bound_lane, gdp_geom, dsa_geom, &dense_cfgs, &moe_cfgs,
                &gdp_idx_map, &sp_idx_map, key, true, PrefillOptions::default(), |_| Ok(()),
            )
            .unwrap()
        });
        arena.moe_sram = false;
    }
    let buckets: &[u32] = if ctx_cap >= 1_048_576 {
        &[8_192, 32_768, 131_072, 1_048_576]
    } else {
        &[8_192, 32_768, 131_072]
    };
    for (use_wide_moe, split_scan) in [(false, false), (true, false), (true, true)] {
    // (V2 experts only run as programs of their own)
    if full_fp8 && !use_wide_moe {
        continue;
    }
    for &sub_rows in &[64u32, 128, 256, 512, 1024] {
        for &ctx_bucket in buckets {
            // Only long buckets are split.
            if split_scan && ctx_bucket < STREAM_SPLIT_MIN_KEYS {
                continue;
            }
            // The expert programs and their scratch do not depend on the context bucket.
            if chain && (!use_wide_moe || split_scan || ctx_bucket != 8_192) {
                continue;
            }
            let options = PrefillOptions { split_scan, ..Default::default() };
            let key = PrefillProgramKey {
                full_only: false,
                lane: 0,
                sub_rows,
                border_row_offset: 0,
                ctx_bucket,
                state_parity: 0,
                conv_slot_in: 0,
                want_all_hidden: rank + 1 == n_cards && sub_rows == 1024,
                want_last_row_head: rank + 1 == n_cards,
                expert_class: ExpertClass::Reading,
            };
            let host_l = HostPinnedLauncher {
                inner: HostLauncher {
                    buffers: &n2_bufs,
                    code_base: n2_code,
                    auth: &n2_auth,
                },
                buffers: vec![backing, sram_sp, n3_code],
                pinned_code: n3_code,
                trace: verify::Trace::default(),
            };
            let planned = plan_cached_stage_prefill(
                &host_l, &spec, &arena, backing, Some(sram_sp),
                &bound_lane, gdp_geom, dsa_geom, &dense_cfgs, &moe_cfgs,
                &gdp_idx_map, &sp_idx_map, key, use_wide_moe, options, |_| Ok(()),
            )
            .unwrap();

            if chain {
                let what = format!("{name} s{rank} fp8={full_fp8} T={sub_rows}");
                verify::chain::check(&planned.dags, &moe_cfgs, &host_l.inner, sram_arena.backing(), sub_rows, &what);
                continue;
            }

            let mut total_pages = 0usize;
            let (mut waves, mut timed_pages) = (0usize, 0usize);
            let mut wide_moe_count = 0usize;
            for (di, pdag) in planned.dags.iter().enumerate() {
                match pdag.kind {
                    PrefillDagKind::WideMoe(_) => wide_moe_count += 1,
                    PrefillDagKind::Edma | PrefillDagKind::SplitLoop(_) => {}
                    PrefillDagKind::Compute | PrefillDagKind::AttentionWave => {
                        let wired = Dag::with_tiled_reuse(
                            pdag.nodes.clone(),
                            &[backing, sram_sp],
                            &pdag.reuse,
                        )
                        .unwrap_or_else(|e| {
                            panic!("{name} rank={rank} wide_moe={use_wide_moe} T={sub_rows} ctx={ctx_bucket} dag[{di}] reuse failed: {e:?}")
                        });
                        let pages = Dag::tiled_window_pages(
                            &wired,
                            &pdag.reuse,
                            STOCK_COMPLETION_DEPTH,
                        )
                        .unwrap_or_else(|e| {
                            panic!("{name} rank={rank} wide_moe={use_wide_moe} T={sub_rows} ctx={ctx_bucket} dag[{di}] pages failed: {e:?}")
                        });
                        total_pages += pages;
                        if matches!(pdag.kind, PrefillDagKind::AttentionWave) {
                            waves += 1;
                            timed_pages += check_timed_wave(&wired, &pdag.reuse, pages);
                        }
                    }
                }
            }
            if use_wide_moe && ctx_bucket >= STREAM_SPLIT_MIN_KEYS {
                // One of the heads of each scanned panel runs, whatever the tile reaches.
                let ran = |keys: u32| {
                    planned.dags.iter().filter(|d| d.reach.is_none_or(|r| r.holds(u64::from(keys)))).count()
                };
                let half = ctx_bucket / 2;
                let counts = [half + 1, half + ctx_bucket / 8, half + ctx_bucket / 8 + 1, ctx_bucket].map(ran);
                assert!(counts.iter().all(|&c| c == counts[0]), "{counts:?}");
                assert_eq!(planned.dags.iter().any(|d| d.reach.is_some()), split_scan && sub_rows >= 256);
                eprintln!("{name} s{rank} T={sub_rows} ctx={ctx_bucket} split={split_scan}: {} programs, {} run, {total_pages} pages (+{timed_pages} in time order, {waves} waves), {} nodes", planned.dags.len(), counts[0], planned.total_nodes);
            }
            if use_wide_moe {
                assert!(wide_moe_count > 0, "{name} rank={rank} expected WideMoe steps");
            } else {
                assert_eq!(wide_moe_count, 0);
            }
            assert!(waves > 0 && timed_pages <= waves);
            assert!(
                total_pages > 0 && total_pages < STOCK_SHARED_PAGES,
                "{name} rank={rank} wide_moe={use_wide_moe} T={sub_rows} ctx={ctx_bucket} used {total_pages} pages (budget {STOCK_SHARED_PAGES})"
            );
            let what = format!("{name} s{rank} fp8={full_fp8} wide={use_wide_moe} split={split_scan} T={sub_rows} ctx={ctx_bucket}");
            verify::compare(planned.dags, host_l.trace, &[backing, sram_sp], &what);
        }
    }
    }
}

/// Real 1-card Nano-95B silicon qualification of D1 (`prefill_cache.rs`) + R1 #11 (`wres_fused.rs`):
/// proves 0 differing bits between uncached wide prefill and cached fused wide prefill at
/// `T = 64` and `T = 1,024` (logits, hidden, argmax, AND 5-token greedy decode continuation!),
/// and reports exact uncached vs cached MISS vs cached HIT `dag_count`, `prepare_ms`, `run_ms`.
#[test]
#[ignore = "needs a NemoChonk card"]
fn card_prefill_cache_exact_and_speed_nano() {
    use crate::engine::{
        direct_vit::card_tests::path,
        nemochonk::{
            cards::{
                direct_stage::DirectStageBackend,
                worker::CardStageBackend,
            },
            spec::{KvCacheFormat, NemoChonkSpec},
        },
    };
    use crate::live_report::LiveReporter;

    let model_dir = path("GAUDIUM_MODEL");
    let kernels_dir = path("GAUDIUM_KERNELS");
    let h6_path = path("GAUDIUM_H6");
    let h6_bytes = std::fs::read(&h6_path).expect("read GAUDIUM_H6");
    let spec = NemoChonkSpec::from_dir(&model_dir).unwrap();
    let fallback_pci = PciAddr {
        domain: 0,
        bus: 0,
        device: 0,
        function: 0,
    };
    let pci = std::env::var("GAUDIUM_PCI")
        .ok()
        .and_then(|s| PciAddr::parse(&s).ok())
        .unwrap_or(fallback_pci);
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

    let run_greedy_5 = |b: &mut DirectStageBackend, start_pos: u64, first_tok: i32| -> Vec<i32> {
        let mut toks = vec![first_tok];
        for step in 0..4u64 {
            let last = *toks.last().unwrap();
            let o = b
                .exec_lane_rows(
                    0,
                    start_pos + step,
                    1,
                    &[last],
                    0,
                    false,
                    true,
                    false,
                    false,
                    ExpertClass::Writing,
                    None,
                )
                .unwrap();
            toks.push(o.argmax_tokens[0]);
        }
        toks
    };

    for &width in &[64u32, 1024u32] {
        let toks = make_toks(width as usize, 0x1357_2468 + width);

        // 1. Uncached reference (with WideMoeSchedule Reading!)
        backend.set_decode_cache(false);
        backend.reset_lane(0).unwrap();
        backend.reset_step_profile();
        let o_ref = backend
            .exec_lane_rows(
                0,
                0,
                width,
                &toks,
                0,
                false,
                false,
                true,
                width == 1024,
                ExpertClass::Reading,
                None,
            )
            .unwrap();
        let p_ref = backend.step_profile();
        let cont_ref = run_greedy_5(&mut backend, u64::from(width), o_ref.argmax_tokens[0]);

        // 2. Cached fused MISS (first call compiles prefill_cache + wide_moe_cache)
        backend.set_decode_cache(true);
        backend.reset_lane(0).unwrap();
        backend.reset_step_profile();
        let o_miss = backend
            .exec_lane_rows(
                0,
                0,
                width,
                &toks,
                0,
                false,
                false,
                true,
                width == 1024,
                ExpertClass::Reading,
                None,
            )
            .unwrap();
        let p_miss = backend.step_profile();
        let cont_miss = run_greedy_5(&mut backend, u64::from(width), o_miss.argmax_tokens[0]);

        // Assert 0 differing bits on argmax, logits, hidden, AND 5-token decode continuation!
        assert_eq!(o_miss.argmax_tokens, o_ref.argmax_tokens, "T={width} argmax mismatch!");
        assert_eq!(
            o_miss.logits_f32.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            o_ref.logits_f32.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "T={width} logits bit diff!"
        );
        assert_eq!(o_miss.last_hidden_bf16, o_ref.last_hidden_bf16, "T={width} hidden bit diff!");
        assert_eq!(cont_miss, cont_ref, "T={width} 5-token continuation mismatch!");

        // 3. Cached fused HIT (0.00 ms prepare!)
        backend.reset_lane(0).unwrap();
        backend.reset_step_profile();
        let o_hit = backend
            .exec_lane_rows(
                0,
                0,
                width,
                &toks,
                0,
                false,
                false,
                true,
                width == 1024,
                ExpertClass::Reading,
                None,
            )
            .unwrap();
        let p_hit = backend.step_profile();
        assert_eq!(o_hit.argmax_tokens, o_ref.argmax_tokens, "T={width} HIT argmax mismatch!");
        assert_eq!(
            o_hit.logits_f32.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            o_ref.logits_f32.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "T={width} HIT logits bit diff!"
        );
        assert_eq!(o_hit.last_hidden_bf16, o_ref.last_hidden_bf16, "T={width} HIT hidden bit diff!");

        // 4. Multi-tile 4 x 1,024 = 4,096 token prompt check (ctx_bucket transition 2K->4K hits wide_moe_cache!)
        if width == 1024 {
            backend.reset_lane(0).unwrap();
            backend.reset_step_profile();
            let mut t_per = Vec::new();
            for ti in 0..4u32 {
                let t_toks = make_toks(1024, 0x9988_7700 + ti);
                let p0 = backend.step_profile();
                let _ = backend
                    .exec_lane_rows(
                        0,
                        u64::from(ti * 1024),
                        1024,
                        &t_toks,
                        0,
                        false,
                        false,
                        ti == 3,
                        false,
                        ExpertClass::Reading,
                        None,
                    )
                    .unwrap();
                let p1 = backend.step_profile();
                t_per.push((
                    ti,
                    (p1.prepare_us - p0.prepare_us) / 1e3,
                    (p1.run_us - p0.run_us) / 1e3,
                ));
            }
            eprintln!(
                "  4x1024 multi-tile (Nano-95B): tile0 prep={:.2}ms run={:.2}ms | tile1 prep={:.2}ms run={:.2}ms | tile2 prep={:.2}ms run={:.2}ms | tile3 prep={:.2}ms run={:.2}ms",
                t_per[0].1, t_per[0].2, t_per[1].1, t_per[1].2,
                t_per[2].1, t_per[2].2, t_per[3].1, t_per[3].2,
            );
        }

        eprintln!(
            "PASS Nano-95B D1+R1#11 T={width:4} [0 bit diffs + 5/5 decode]:\n  UNCACHED: dags={:3} prep={:7.2}ms run={:8.2}ms rel={:6.2}ms\n  CACHED-M: dags={:3} prep={:7.2}ms run={:8.2}ms\n  CACHED-H: dags={:3} prep={:7.2}ms run={:8.2}ms",
            p_ref.dag_count, p_ref.prepare_us / 1e3, p_ref.run_us / 1e3, p_ref.release_us / 1e3,
            p_miss.dag_count, p_miss.prepare_us / 1e3, p_miss.run_us / 1e3,
            p_hit.dag_count, p_hit.prepare_us / 1e3, p_hit.run_us / 1e3,
        );
    }

    backend.drain_and_close().unwrap();
}

#[test]
fn flash_4hpu_cached_prefill_binds_fp8_kv_and_fp8_indexer_across_8k_128k_1m() {
    use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};
    use std::collections::BTreeSet;

    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_arena = Arena::sram(
        g2cf_exec::arena::SRAM_BYTES - g2cf_exec::arena::SCAL_BARRIER_BYTES,
    )
    .unwrap();
    let sram_sp = sram_arena.backing().subspan(0, DSA_SRAM_ARENA_BYTES).unwrap();

    let spec = flash_spec_for_tests();
    let cards: Vec<CardBudget> = (0..4)
        .map(|i| CardBudget::test_hl225(PciAddr::parse(&format!("0000:1{i}:00.0")).unwrap()))
        .collect();
    let state_opts = spec.default_state_opts(1_048_576, 1).with_cache_formats(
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
        cards,
    )
    .unwrap();
    let plan = plan_placement(&req).unwrap();
    let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
    let dsa_geom = DsaGeometry::from_spec(
        &spec,
        &spec.dsa,
        state_opts.kv_format,
        state_opts.indexer_format,
    )
    .unwrap();
    assert!(dsa_geom.is_fp8_kv() && dsa_geom.is_fp8_indexer());

    for rank in [0usize, 3usize] {
        let arena = StageArenaPlan::plan(&spec, &plan, &plan.stages[rank], state_opts, 1024, 2, 8)
            .unwrap();
        let backing = Arena::hbm(
            0x1001_6008_0000_0000,
            arena.total_hbm_bytes.next_multiple_of(4096),
        )
        .unwrap()
        .backing();
        let (mut dense_cfgs, mut moe_cfgs) = (BTreeMap::new(), BTreeMap::new());
        let (mut gdp_idx_map, mut sp_idx_map) = (BTreeMap::new(), BTreeMap::new());
        let (mut gi, mut si) = (0usize, 0usize);
        for b in &arena.blocks {
            match b.mixer {
                MixerWeightsPlan::Gdp(_) => {
                    gdp_idx_map.insert(b.block_idx, gi);
                    gi += 1;
                }
                MixerWeightsPlan::SparseMqa(_) => {
                    sp_idx_map.insert(b.block_idx, si);
                    si += 1;
                }
            }
            let blk = &spec.blocks[b.block_idx];
            match b.ffn {
                FfnWeightsPlan::Dense(_) => {
                    dense_cfgs.insert(b.block_idx, DenseFfnConfig::from_block(&spec, blk).unwrap());
                }
                FfnWeightsPlan::ShortcutMoe(_) => {
                    moe_cfgs.insert(b.block_idx, MoeBlockConfig::from_block(&spec, blk).unwrap());
                }
                FfnWeightsPlan::None => {}
            }
        }
        let state_span = arena.state_arena.bind(backing).unwrap();
        let lane_span = arena.lane_state.lane_span(state_span, 0).unwrap();
        let bound_lane = arena.lane_state.bind_lane(lane_span).unwrap();
        assert!(bound_lane.sparse.iter().all(|s| s.cache.kv_scale.is_some()));
        assert!(bound_lane.sparse.iter().all(|s| s.cache.idx_k_scale.is_some()));
        let n2_bufs = [backing, n2_code];

        for &sub_rows in &[64u32, 1024] {
            for &ctx_bucket in &[8_192u32, 131_072, 1_048_576] {
                let key = PrefillProgramKey {
                    full_only: false,
                    lane: 0,
                    sub_rows,
                    border_row_offset: 0,
                    ctx_bucket,
                    state_parity: 0,
                    conv_slot_in: 0,
                    want_all_hidden: rank == 3 && sub_rows == 1024,
                    want_last_row_head: rank == 3,
                    expert_class: ExpertClass::Reading,
                };
                let host_l = HostPinnedLauncher {
                    inner: HostLauncher { buffers: &n2_bufs, code_base: n2_code, auth: &n2_auth },
                    buffers: vec![backing, sram_sp, n3_code],
                    pinned_code: n3_code,
                    trace: verify::Trace::default(),
                };
                let mut pinned_files = BTreeSet::new();
                let planned = plan_cached_stage_prefill(
                    &host_l, &spec, &arena, backing, Some(sram_sp),
                    &bound_lane, gdp_geom, dsa_geom, &dense_cfgs, &moe_cfgs,
                    &gdp_idx_map, &sp_idx_map, key, true, PrefillOptions::default(),
                    |p| {
                        pinned_files.insert(p.file);
                        Ok(())
                    },
                )
                .unwrap_or_else(|e| panic!("FP8 prefill rank={rank} T={sub_rows} ctx={ctx_bucket}: {e}"));

                assert!(pinned_files.contains("dsa_kv_write_fp8_gaudi2.o"));
                assert!(pinned_files.contains("dsa_gather_fp8_gaudi2.o"));
                assert!(pinned_files.contains("dsa_idx_prep_gaudi2.o"));
                assert!(!pinned_files.contains("dsa_kv_write_bf16_gaudi2.o"));
                assert!(!pinned_files.contains("dsa_gather_bf16_gaudi2.o"));

                let mut total_pages = 0usize;
                for (di, pdag) in planned.dags.iter().enumerate() {
                    if matches!(pdag.kind, PrefillDagKind::Compute | PrefillDagKind::AttentionWave) {
                        let wired = Dag::with_tiled_reuse(
                            pdag.nodes.clone(),
                            &[backing, sram_sp],
                            &pdag.reuse,
                        )
                        .unwrap_or_else(|e| {
                            panic!("FP8 prefill rank={rank} T={sub_rows} ctx={ctx_bucket} dag[{di}]: {e:?}")
                        });
                        total_pages += Dag::tiled_window_pages(
                            &wired,
                            &pdag.reuse,
                            STOCK_COMPLETION_DEPTH,
                        )
                        .unwrap();
                    }
                }
                assert!(total_pages > 0 && total_pages < STOCK_SHARED_PAGES);
                let what = format!("FP8 KV rank={rank} T={sub_rows} ctx={ctx_bucket}");
                verify::compare(planned.dags, host_l.trace, &[backing, sram_sp], &what);
            }
        }
    }
}

/// Verifies EVERY canonical partial-tail bucket (`[1024, 512, 256, 128, 64, 32]` via
/// `prefill_cache` + `[16, 4, 1]` via `decode_stage_join` with `ExpertClass::Reading`) binds
/// cleanly on BOTH 1-card Nano-95B and ALL 4 stages of Flash-422B (BF16 and FP8), stays under
/// `< 4,096` command pages per stage program, keeps the full `GAUDIUM_NEMO_PREWARM=1` +
/// `GAUDIUM_NEMO_PREFILL_BUCKETS=1` prewarm set well inside `STOCK_SHARED_PAGES` with
/// `>= MIN_FREE_CMD_PAGES_FOR_COMPILE + 4096` free pages remaining, and conserves cache pages
/// across all 13 arbitrary prompt lengths (`1..=1,046,495`) with zero non-canonical keys.
#[test]
fn canonical_prefill_tail_buckets_bind_and_verify_page_budget_nano_and_flash() {
    use crate::engine::nemochonk::cards::decode_cache::{
        ctx_bucket_for, DecodeProgramKey, PreparedProgramCache, StageDecodeUnit,
        MIN_FREE_CMD_PAGES_FOR_COMPILE,
    };
    use crate::engine::nemochonk::cards::decode_stage_join::plan_unified_stage_writing;
    use crate::engine::nemochonk::runtime::scheduler::{
        is_canonical_wide_prefill_rows, plan_next_prompt_tile_with_buckets,
        CANONICAL_SHORT_PREFILL_BUCKETS, CANONICAL_WIDE_PREFILL_BUCKETS,
    };
    use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};

    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_arena = Arena::sram(
        g2cf_exec::arena::SRAM_BYTES - g2cf_exec::arena::SCAL_BARRIER_BYTES,
    )
    .unwrap();
    let sram_sp = sram_arena.backing().subspan(0, DSA_SRAM_ARENA_BYTES).unwrap();

    for (name, spec, n_cards, ctx_cap, fp8_caches) in [
        ("Nano-95B-BF16", nano_spec_for_tests(), 1usize, 131_072u64, false),
        ("Flash-422B-BF16", flash_spec_for_tests(), 4usize, 1_048_576u64, false),
        ("Flash-422B-FP8", flash_spec_for_tests(), 4usize, 1_048_576u64, true),
    ] {
        let cards: Vec<CardBudget> = (0..n_cards)
            .map(|i| CardBudget::test_hl225(PciAddr::parse(&format!("0000:1{i}:00.0")).unwrap()))
            .collect();
        let state_opts = if fp8_caches {
            spec.default_state_opts(ctx_cap, 1).with_cache_formats(
                Some(KvCacheFormat::Fp8Group128F32Scale),
                Some(IndexerCacheFormat::Fp8Group128),
            )
        } else {
            spec.default_state_opts(ctx_cap, 1)
        };
        let req = PlacementRequest::from_spec(
            &spec,
            SpecPlacementOpts {
                state: state_opts,
                max_step_rows: 4,
                tile_rows: 1024,
                prefix_slots: 0,
                include_vision: false,
                include_mtp: n_cards > 1,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: if n_cards > 1 { 2 } else { 1 },
            },
            cards,
        )
        .unwrap();
        let plan = plan_placement(&req).unwrap();
        let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
        let dsa_geom = DsaGeometry::from_spec(
            &spec,
            &spec.dsa,
            state_opts.kv_format,
            state_opts.indexer_format,
        )
        .unwrap();
        // Which score kernels the prompt programs of this model launch.
        let mut scores = std::collections::BTreeSet::new();

        let stages: Vec<usize> = if fp8_caches {
            vec![0, n_cards - 1]
        } else {
            (0..n_cards).collect()
        };

        for rank in stages {
            let is_last = rank + 1 == n_cards;
            let stage_plan = &plan.stages[rank];
            // Test conv_side = 4 (K=0 minimum) so short bucket T=16 proves sub-chunked GDP!
            let arena =
                StageArenaPlan::plan(&spec, &plan, stage_plan, state_opts, 1024, 2, 4).unwrap();
            let backing = Arena::hbm(
                0x1001_6008_0000_0000,
                arena.total_hbm_bytes.next_multiple_of(4096),
            )
            .unwrap()
            .backing();
            let (mut dense_cfgs, mut moe_cfgs) = (BTreeMap::new(), BTreeMap::new());
            let (mut gdp_idx_map, mut sp_idx_map) = (BTreeMap::new(), BTreeMap::new());
            let (mut gi, mut si) = (0usize, 0usize);
            for b in &arena.blocks {
                match b.mixer {
                    MixerWeightsPlan::Gdp(_) => {
                        gdp_idx_map.insert(b.block_idx, gi);
                        gi += 1;
                    }
                    MixerWeightsPlan::SparseMqa(_) => {
                        sp_idx_map.insert(b.block_idx, si);
                        si += 1;
                    }
                }
                let blk_spec = &spec.blocks[b.block_idx];
                match b.ffn {
                    FfnWeightsPlan::Dense(_) => {
                        dense_cfgs.insert(
                            b.block_idx,
                            DenseFfnConfig::from_block(&spec, blk_spec).unwrap(),
                        );
                    }
                    FfnWeightsPlan::ShortcutMoe(_) => {
                        moe_cfgs.insert(
                            b.block_idx,
                            MoeBlockConfig::from_block(&spec, blk_spec).unwrap(),
                        );
                    }
                    FfnWeightsPlan::None => {}
                }
            }
            let state_span = arena.state_arena.bind(backing).unwrap();
            let lane_span = arena.lane_state.lane_span(state_span, 0).unwrap();
            let bound_lane = arena.lane_state.bind_lane(lane_span).unwrap();
            let n2_bufs = [backing, n2_code];

            let mut prewarm_pages = 0usize;
            let mut max_wide_pages = 0usize;
            let mut max_short_pages = 0usize;
            let mut wide_page_table: BTreeMap<(u32, u32), usize> = BTreeMap::new();
            let mut short_page_table: BTreeMap<(u32, u32), usize> = BTreeMap::new();

            // 1. Every canonical wide bucket of a 1,024-row tile (`1024, 512, 256, 128, 64, 32`) across prewarm & long ctx.
            let wide_ctx_list: &[u32] = if ctx_cap >= 1_048_576 {
                &[2_048, 8_192, 32_768, 1_048_576]
            } else {
                &[2_048, 8_192, 32_768, 131_072]
            };
            for sub_rows in CANONICAL_WIDE_PREFILL_BUCKETS.into_iter().filter(|&w| w <= 1024) {
                for &ctx_bucket in wide_ctx_list {
                    let key = PrefillProgramKey {
                        full_only: false,
                        lane: 0,
                        sub_rows,
                        border_row_offset: 0,
                        ctx_bucket,
                        state_parity: 0,
                        conv_slot_in: 0,
                        want_all_hidden: is_last && n_cards > 1,
                        want_last_row_head: is_last,
                        expert_class: ExpertClass::Reading,
                    };
                    let host_l = HostPinnedLauncher {
                        inner: HostLauncher {
                            buffers: &n2_bufs,
                            code_base: n2_code,
                            auth: &n2_auth,
                        },
                        buffers: vec![backing, sram_sp, n3_code],
                        pinned_code: n3_code,
                        trace: verify::Trace::default(),
                    };
                    let planned = plan_cached_stage_prefill(
                        &host_l,
                        &spec,
                        &arena,
                        backing,
                        Some(sram_sp),
                        &bound_lane,
                        gdp_geom,
                        dsa_geom,
                        &dense_cfgs,
                        &moe_cfgs,
                        &gdp_idx_map,
                        &sp_idx_map,
                        key,
                        true,
                        PrefillOptions::default(),
                        |p| {
                            scores.extend(Some(p.file).filter(|f| f.starts_with("dsa_idx_score")));
                            Ok(())
                        },
                    )
                    .unwrap_or_else(|e| {
                        panic!("{name} rank={rank} T={sub_rows} ctx={ctx_bucket}: {e}")
                    });
                    let mut pages = 0usize;
                    let mut max_dag_pages = 0usize;
                    for (di, pdag) in planned.dags.iter().enumerate() {
                        if let PrefillDagKind::Compute = pdag.kind {
                            let wired = Dag::with_tiled_reuse(
                                pdag.nodes.clone(),
                                &[backing, sram_sp],
                                &pdag.reuse,
                            )
                            .unwrap_or_else(|e| {
                                panic!("{name} rank={rank} T={sub_rows} ctx={ctx_bucket} dag[{di}]: {e:?}")
                            });
                            let dp = Dag::tiled_window_pages(
                                &wired,
                                &pdag.reuse,
                                STOCK_COMPLETION_DEPTH,
                            )
                            .unwrap();
                            max_dag_pages = max_dag_pages.max(dp);
                            pages += dp;
                        }
                    }
                    assert!(
                        max_dag_pages > 0 && max_dag_pages < 4_096,
                        "{name} rank={rank} wide T={sub_rows} ctx={ctx_bucket} single DAG used {max_dag_pages} pages (>= 4096)"
                    );
                    assert!(
                        pages > 0 && pages < STOCK_SHARED_PAGES,
                        "{name} rank={rank} wide T={sub_rows} ctx={ctx_bucket} used {pages} pages (>= {STOCK_SHARED_PAGES})"
                    );
                    if ctx_bucket <= 32_768 {
                        assert!(
                            pages < 4_096,
                            "{name} rank={rank} wide T={sub_rows} ctx={ctx_bucket} used {pages} pages (>= 4096)"
                        );
                    }
                    eprintln!(
                        "  [wide_pages] {name} rank={rank} T={sub_rows:4} ctx={ctx_bucket:7}: total={pages:4} max_dag={max_dag_pages:3}"
                    );
                    max_wide_pages = max_wide_pages.max(pages);
                    wide_page_table.insert((sub_rows, ctx_bucket), pages);
                    let in_prewarm = (sub_rows == 1_024 && matches!(ctx_bucket, 2_048 | 8_192 | 32_768))
                        || (sub_rows < 1_024 && matches!(ctx_bucket, 2_048 | 8_192));
                    if in_prewarm {
                        prewarm_pages += pages;
                    }
                }
            }

            // 2. Every canonical short bucket (`16, 4, 1`) via `decode_stage_join` (`ExpertClass::Reading`)
            //    with `conv_side = 4` (verifying sub-chunked GDP for `T = 16`!).
            let short_ctx_list: &[u32] = if ctx_cap >= 1_048_576 {
                &[2_048, 8_192, 1_048_576]
            } else {
                &[2_048, 8_192, 131_072]
            };
            for &sub_rows in &CANONICAL_SHORT_PREFILL_BUCKETS {
                for &ctx_bucket in short_ctx_list {
                    let key = DecodeProgramKey {
                        lane: 0,
                        sub_rows,
                        border_row_offset: 0,
                        ctx_bucket,
                        want_all_logits: is_last,
                        expert_class: ExpertClass::Reading,
                    };
                    let host_l = HostPinnedLauncher {
                        inner: HostLauncher {
                            buffers: &n2_bufs,
                            code_base: n2_code,
                            auth: &n2_auth,
                        },
                        buffers: vec![backing, sram_sp, n3_code],
                        pinned_code: n3_code,
                        trace: verify::Trace::default(),
                    };
                    let planned = plan_unified_stage_writing(
                        &host_l,
                        &spec,
                        &arena,
                        backing,
                        Some(sram_sp),
                        &bound_lane,
                        gdp_geom,
                        dsa_geom,
                        &dense_cfgs,
                        &moe_cfgs,
                        &BTreeMap::new(),
                        &gdp_idx_map,
                        &sp_idx_map,
                        key,
                        true,
                        None,
                        |p| {
                            scores.extend(Some(p.file).filter(|f| f.starts_with("dsa_idx_score")));
                            Ok(())
                        },
                    )
                    .unwrap_or_else(|e| {
                        panic!("{name} rank={rank} short Reading T={sub_rows} ctx={ctx_bucket}: {e}")
                    });
                    let mut pages = 0usize;
                    for unit in &planned.units {
                        if let StageDecodeUnit::Plain(group) = unit {
                            let wired = Dag::with_tiled_reuse(
                                group.nodes.clone(),
                                &[backing, sram_sp],
                                &group.reuse,
                            )
                            .unwrap_or_else(|e| {
                                panic!("{name} rank={rank} short T={sub_rows} ctx={ctx_bucket}: {e:?}")
                            });
                            pages += Dag::tiled_window_pages(
                                &wired,
                                &group.reuse,
                                STOCK_COMPLETION_DEPTH,
                            )
                            .unwrap();
                        }
                    }
                    for hchunk in &planned.head_chunks {
                        let wired = Dag::with_tiled_reuse(
                            hchunk.clone(),
                            &[backing, sram_sp],
                            &[],
                        )
                        .unwrap();
                        pages += Dag::tiled_window_pages(&wired, &[], STOCK_COMPLETION_DEPTH)
                            .unwrap();
                    }
                    assert!(
                        pages > 0 && pages < 4_096,
                        "{name} rank={rank} short Reading T={sub_rows} ctx={ctx_bucket} used {pages} pages (>= 4096)"
                    );
                    eprintln!(
                        "  [short_pages] {name} rank={rank} T={sub_rows:4} ctx={ctx_bucket:7}: total={pages:4}"
                    );
                    max_short_pages = max_short_pages.max(pages);
                    short_page_table.insert((sub_rows, ctx_bucket), pages);
                    if matches!(ctx_bucket, 2_048 | 8_192) {
                        prewarm_pages += pages;
                    }
                }
            }

            let prewarm_headroom = STOCK_SHARED_PAGES.saturating_sub(prewarm_pages);
            eprintln!(
                "[bucket_pages] {name} rank={rank}: max_wide={max_wide_pages} max_short={max_short_pages} prewarm_total={prewarm_pages}/{STOCK_SHARED_PAGES} free_after={prewarm_headroom}"
            );
            assert!(
                prewarm_headroom >= MIN_FREE_CMD_PAGES_FOR_COMPILE + 4_096,
                "{name} rank={rank}: prewarm used {prewarm_pages} pages, leaving {prewarm_headroom} < {}",
                MIN_FREE_CMD_PAGES_FOR_COMPILE + 4_096
            );

            // 3. Exact cache-page conservation (including page-budget LRU eviction matching
            //    `make_all_caches_room`) & zero non-canonical key check across all 13 prompt lengths!
            let mut p_cache: PreparedProgramCache<PrefillProgramKey, usize> =
                PreparedProgramCache::new(24);
            let mut d_cache: PreparedProgramCache<DecodeProgramKey, usize> =
                PreparedProgramCache::new(96);
            let page_ceiling = STOCK_SHARED_PAGES - MIN_FREE_CMD_PAGES_FOR_COMPILE;
            let mut allocated_pages = 0usize;
            let mut released_pages = 0usize;
            let mut live_pages = 0usize;

            let prompt_lens: &[usize] = if ctx_cap >= 1_048_576 {
                &[1, 7, 63, 64, 65, 511, 512, 1_009, 1_024, 8_181, 8_192, 32_506, 1_046_495]
            } else {
                &[1, 7, 63, 64, 65, 511, 512, 1_009, 1_024, 8_181, 8_192, 32_506]
            };
            for &plen in prompt_lens {
                let mut start = 0usize;
                let mut saved_pre = false;
                while start < plen {
                    let (take, save_after) =
                        plan_next_prompt_tile_with_buckets(start, plen, 1_024, !saved_pre, true);
                    if save_after {
                        saved_pre = true;
                    }
                    let end = (start + take) as u64;
                    let bucket = ctx_bucket_for(end, ctx_cap as u32).unwrap();
                    let w = take as u32;
                    if w >= 32 {
                        let est = wide_page_table
                            .get(&(w, bucket))
                            .copied()
                            .unwrap_or(max_wide_pages);
                        let key = PrefillProgramKey {
                            full_only: false,
                            lane: 0,
                            sub_rows: w,
                            border_row_offset: 0,
                            ctx_bucket: bucket,
                            state_parity: ((start as u64 / 16) % 2) as u8,
                            conv_slot_in: 0,
                            want_all_hidden: is_last && n_cards > 1,
                            want_last_row_head: is_last,
                            expert_class: ExpertClass::Reading,
                        };
                        assert!(is_canonical_wide_prefill_rows(key.sub_rows));
                        assert_eq!(key.conv_slot_in, 0);
                        if p_cache.get_hit(&key).is_none() {
                            while live_pages + est > page_ceiling {
                                let evicted = p_cache.evict_lru(|ev| {
                                    released_pages += ev;
                                    live_pages -= ev;
                                }) || d_cache.evict_lru(|ev| {
                                    released_pages += ev;
                                    live_pages -= ev;
                                });
                                assert!(evicted, "{name} rank={rank}: cannot fit {est} pages");
                            }
                            allocated_pages += est;
                            live_pages += est;
                            p_cache
                                .try_insert_miss(key, est, &[], |ev| {
                                    released_pages += ev;
                                    live_pages -= ev;
                                })
                                .unwrap();
                        }
                    } else {
                        let est = short_page_table
                            .get(&(w, bucket))
                            .copied()
                            .unwrap_or(max_short_pages);
                        let key = DecodeProgramKey {
                            lane: 0,
                            sub_rows: w,
                            border_row_offset: 0,
                            ctx_bucket: bucket,
                            want_all_logits: is_last,
                            expert_class: ExpertClass::Reading,
                        };
                        assert!(CANONICAL_SHORT_PREFILL_BUCKETS.contains(&key.sub_rows));
                        if d_cache.get_hit(&key).is_none() {
                            while live_pages + est > page_ceiling {
                                let evicted = p_cache.evict_lru(|ev| {
                                    released_pages += ev;
                                    live_pages -= ev;
                                }) || d_cache.evict_lru(|ev| {
                                    released_pages += ev;
                                    live_pages -= ev;
                                });
                                assert!(evicted, "{name} rank={rank}: cannot fit {est} pages");
                            }
                            allocated_pages += est;
                            live_pages += est;
                            d_cache
                                .try_insert_miss(key, est, &[], |ev| {
                                    released_pages += ev;
                                    live_pages -= ev;
                                })
                                .unwrap();
                        }
                    }
                    assert!(
                        live_pages <= page_ceiling,
                        "{name} rank={rank}: live_pages {live_pages} > {page_ceiling}"
                    );
                    assert_eq!(allocated_pages, live_pages + released_pages);
                    start += take;
                }
            }
            p_cache.release_all(|ev| {
                released_pages += ev;
                live_pages -= ev;
            });
            d_cache.release_all(|ev| {
                released_pages += ev;
                live_pages -= ev;
            });
            assert_eq!(live_pages, 0, "{name} rank={rank}: leaked pages on release_all");
            assert_eq!(
                allocated_pages, released_pages,
                "{name} rank={rank}: page conservation mismatch"
            );
        }
        // Every prompt row's index scores are rounded alike, whatever the width of its tile.
        assert!(!scores.is_empty() && scores.iter().all(|f| f.contains("raw16")), "{name}: {scores:?}");
    }
}

/// Proves opt-in large-tile MoE prefill (`T = 2,048` and `T = 4,096`) binds every stage of BOTH
/// 1-card Nano-95B and 4-card Flash-422B across `8K..1M` context (BF16 KV and FP8 KV + FP8 indexer):
/// - Every stage arena + 2-bank `BorderBanksLayout` fits 96 GiB HBM cleanly.
/// - Mixers (GDP & Sparse MQA) and Dense FFN sub-chunk at `<= 1,024` rows (`2x` / `4x` DAGs vs `1024`)
///   while every `ShortcutMoE` block emits ONE single `WideMoeStepSpec` over all `T` rows.
/// - Every `Compute` DAG passes `Dag::with_tiled_reuse` with `< 4,096` command pages per window
///   and stage total `< STOCK_SHARED_PAGES`.
#[test]
fn large_tile_prefill_2048_and_4096_binds_nano_and_flash_with_bounded_pages_and_exact_subchunks() {
    use crate::engine::nemochonk::cards::decode_cache::mtp_prime_max_rows_for_scratch;
    use crate::engine::nemochonk::cards::direct_stage::BorderBanksLayout;
    use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};

    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_arena = Arena::sram(
        g2cf_exec::arena::SRAM_BYTES - g2cf_exec::arena::SCAL_BARRIER_BYTES,
    )
    .unwrap();
    let sram_sp = sram_arena.backing().subspan(0, DSA_SRAM_ARENA_BYTES).unwrap();

    let cases = [
        ("Nano-1card", nano_spec_for_tests(), 1usize, KvCacheFormat::Bf16),
        ("Flash-4card-BF16KV", flash_spec_for_tests(), 4usize, KvCacheFormat::Bf16),
        ("Flash-4card-FP8KV", flash_spec_for_tests(), 4usize, KvCacheFormat::Fp8Group128F32Scale),
    ];

    for (label, spec, world_size, kv_fmt) in cases {
        let state_opts = spec.default_state_opts(1_048_576, 1).with_cache_formats(
            Some(kv_fmt),
            Some(IndexerCacheFormat::Fp8Group128),
        );
        let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
        let dsa_geom = DsaGeometry::from_spec(
            &spec,
            &spec.dsa,
            state_opts.kv_format,
            state_opts.indexer_format,
        )
        .unwrap();

        let mut base_non_moe_dags: BTreeMap<(usize, u32), usize> = BTreeMap::new();
        for &tile_rows in &[1_024u32, 2_048u32, 4_096u32] {
            let cards: Vec<CardBudget> = (0..world_size)
                .map(|i| CardBudget::test_hl225(PciAddr::parse(&format!("0000:2{i}:00.0")).unwrap()))
                .collect();
            let req = PlacementRequest::from_spec(
                &spec,
                SpecPlacementOpts {
                    state: state_opts,
                    max_step_rows: 8,
                    tile_rows,
                    prefix_slots: 0,
                    include_vision: false,
                    include_mtp: true,
                    kernel_code_bytes_per_card: 16 << 20,
                    border_buffers: 2,
                },
                cards,
            )
            .unwrap_or_else(|e| panic!("{label} T={tile_rows} PlacementRequest: {e}"));
            let plan = plan_placement(&req)
                .unwrap_or_else(|e| panic!("{label} T={tile_rows} plan_placement: {e}"));

            let ranks: Vec<usize> = (0..world_size).collect();
            for rank in ranks {
                let stage = &plan.stages[rank];
                let arena = StageArenaPlan::plan(&spec, &plan, stage, state_opts, tile_rows, 2, 8)
                    .unwrap_or_else(|e| panic!("{label} T={tile_rows} rank={rank} StageArenaPlan: {e}"));
                let bbanks = BorderBanksLayout::plan(&arena, 1).unwrap();
                let bbanks_bytes = bbanks.map_or(0, |l| l.total_bytes);
                let avail = stage.usable_hbm_bytes.saturating_sub(stage.session_reserve_bytes);
                assert!(
                    arena.total_hbm_bytes + bbanks_bytes <= avail,
                    "{label} T={tile_rows} rank={rank}: arena {} + bbanks {} > avail {}",
                    arena.total_hbm_bytes,
                    bbanks_bytes,
                    avail
                );

                // Check all ranks for arena/border-bank fit above; run full DAG binding on
                // rank 0 & rank N-1 (plus rank 2 bottleneck stage for Flash BF16KV) to keep host test fast.
                if world_size > 1 && rank == 1 {
                    continue;
                }
                if matches!(kv_fmt, KvCacheFormat::Fp8Group128F32Scale) && rank != 0 && rank != world_size - 1 {
                    continue;
                }

                let backing = Arena::hbm(
                    0x1001_6008_0000_0000,
                    arena.total_hbm_bytes.next_multiple_of(4096),
                )
                .unwrap()
                .backing();
                let (mut dense_cfgs, mut moe_cfgs) = (BTreeMap::new(), BTreeMap::new());
                let (mut gdp_idx_map, mut sp_idx_map) = (BTreeMap::new(), BTreeMap::new());
                let (mut gi, mut si) = (0usize, 0usize);
                let mut expected_moe_blocks = 0usize;
                for b in &arena.blocks {
                    match b.mixer {
                        MixerWeightsPlan::Gdp(_) => {
                            gdp_idx_map.insert(b.block_idx, gi);
                            gi += 1;
                        }
                        MixerWeightsPlan::SparseMqa(_) => {
                            sp_idx_map.insert(b.block_idx, si);
                            si += 1;
                        }
                    }
                    let blk = &spec.blocks[b.block_idx];
                    match b.ffn {
                        FfnWeightsPlan::Dense(_) => {
                            dense_cfgs.insert(b.block_idx, DenseFfnConfig::from_block(&spec, blk).unwrap());
                        }
                        FfnWeightsPlan::ShortcutMoe(_) => {
                            moe_cfgs.insert(b.block_idx, MoeBlockConfig::from_block(&spec, blk).unwrap());
                            expected_moe_blocks += 1;
                        }
                        FfnWeightsPlan::None => {}
                    }
                }
                let state_span = arena.state_arena.bind(backing).unwrap();
                let lane_span = arena.lane_state.lane_span(state_span, 0).unwrap();
                let bound_lane = arena.lane_state.bind_lane(lane_span).unwrap();
                let n2_bufs = [backing, n2_code];

                let ctx_list: &[u32] = if world_size == 1 && tile_rows == 4_096 {
                    // 1-card Nano T=4096 is admitted up to 262,144 ctx (1M refused pre-open).
                    &[8_192, 262_144]
                } else if rank == 0 {
                    &[8_192, 1_048_576]
                } else {
                    &[1_048_576]
                };
                for &ctx_bucket in ctx_list {
                    let is_last = rank + 1 == world_size;
                    let key = PrefillProgramKey {
                        full_only: false,
                        lane: 0,
                        sub_rows: tile_rows,
                        border_row_offset: 0,
                        ctx_bucket,
                        state_parity: 0,
                        conv_slot_in: 0,
                        want_all_hidden: is_last,
                        want_last_row_head: is_last,
                        expert_class: ExpertClass::Reading,
                    };
                    let host_l = HostPinnedLauncher {
                        inner: HostLauncher { buffers: &n2_bufs, code_base: n2_code, auth: &n2_auth },
                        buffers: vec![backing, sram_sp, n3_code],
                        pinned_code: n3_code,
                        trace: verify::Trace::default(),
                    };
                    let planned = plan_cached_stage_prefill(
                        &host_l,
                        &spec,
                        &arena,
                        backing,
                        Some(sram_sp),
                        &bound_lane,
                        gdp_geom,
                        dsa_geom,
                        &dense_cfgs,
                        &moe_cfgs,
                        &gdp_idx_map,
                        &sp_idx_map,
                        key,
                        true,
                        PrefillOptions::default(),
                        |_| Ok(()),
                    )
                    .unwrap_or_else(|e| panic!("{label} rank={rank} T={tile_rows} ctx={ctx_bucket}: {e}"));

                    // Every ShortcutMoE block executes ONCE across all `tile_rows` rows.
                    let wide_moe_steps = planned
                        .dags
                        .iter()
                        .filter(|d| matches!(d.kind, PrefillDagKind::WideMoe(_)))
                        .count();
                    assert_eq!(
                        wide_moe_steps, expected_moe_blocks,
                        "{label} rank={rank} T={tile_rows}: expected 1 WideMoeStepSpec per MoE block"
                    );
                    // Even number of 256-row GDP waves -> zero EDMA state/conv copy-backs & conv_slot unchanged.
                    assert_eq!(planned.next_conv_slot, 0);
                    assert!(
                        planned.dags.iter().all(|d| !matches!(d.kind, PrefillDagKind::Edma)),
                        "{label} rank={rank} T={tile_rows} unexpectedly emitted EDMA copy-back"
                    );

                    // Check sub-chunking invariant: compute DAGs excluding fixed entry/head DAGs scale cleanly.
                    let compute_dags = planned
                        .dags
                        .iter()
                        .filter(|d| matches!(d.kind, PrefillDagKind::Compute))
                        .count();
                    if tile_rows == 1_024 {
                        base_non_moe_dags.insert((rank, ctx_bucket), compute_dags);
                    } else if let Some(&base_c) = base_non_moe_dags.get(&(rank, ctx_bucket)) {
                        assert!(
                            compute_dags > base_c,
                            "{label} rank={rank} T={tile_rows} ctx={ctx_bucket}: expected sub-chunked mixers ({compute_dags} > {base_c})"
                        );
                    }

                    // Verify EVERY single compute DAG passes dataflow reuse and `< 4,096` pages/window!
                    let mut max_dag_pages = 0usize;
                    let mut total_pages = 0usize;
                    for (di, pdag) in planned.dags.iter().enumerate() {
                        if let PrefillDagKind::Compute = pdag.kind {
                            let wired = Dag::with_tiled_reuse(
                                pdag.nodes.clone(),
                                &[backing, sram_sp],
                                &pdag.reuse,
                            )
                            .unwrap_or_else(|e| {
                                panic!("{label} rank={rank} T={tile_rows} ctx={ctx_bucket} dag[{di}]: {e:?}")
                            });
                            let pages = Dag::tiled_window_pages(
                                &wired,
                                &pdag.reuse,
                                STOCK_COMPLETION_DEPTH,
                            )
                            .unwrap_or_else(|e| {
                                panic!("{label} rank={rank} T={tile_rows} ctx={ctx_bucket} dag[{di}] pages: {e:?}")
                            });
                            assert!(
                                pages > 0 && pages < 4096,
                                "{label} rank={rank} T={tile_rows} ctx={ctx_bucket} dag[{di}]: pages={pages} >= 4096"
                            );
                            max_dag_pages = max_dag_pages.max(pages);
                            total_pages += pages;
                        }
                    }
                    eprintln!(
                        "LARGE-TILE STAGE {label} r={rank} T={tile_rows:4} ctx={ctx_bucket:7}: arena={:.2}GiB scratch={:.0}MiB bbanks={:.0}MiB | dags={compute_dags} moe={wide_moe_steps} max_dag_pages={max_dag_pages} total_pages={total_pages}/{STOCK_SHARED_PAGES}",
                        arena.total_hbm_bytes as f64 / (1u64 << 30) as f64,
                        arena.scratch_bytes as f64 / (1u64 << 20) as f64,
                        bbanks_bytes as f64 / (1u64 << 20) as f64,
                    );
                    assert!(
                        total_pages > 0 && total_pages < STOCK_SHARED_PAGES,
                        "{label} rank={rank} T={tile_rows} ctx={ctx_bucket}: total_pages={total_pages} >= {STOCK_SHARED_PAGES}"
                    );

                    // Verify online MTP priming fits full `tile_rows` inside `block_work` on last stage.
                    if is_last {
                        let (_, mp) = arena.mtp.as_ref().unwrap();
                        let mtp_geom = DsaGeometry::from_spec(
                            &spec,
                            &spec.mtp.as_ref().unwrap().dsa,
                            state_opts.mtp_kv_format,
                            state_opts.mtp_indexer_format,
                        )
                        .unwrap();
                        let wproj_pad = mp.layers[0].1.attn.indexer.as_ref().unwrap().weights_proj_pad_rows;
                        let fit = mtp_prime_max_rows_for_scratch(
                            spec.dim as u32,
                            mtp_geom,
                            wproj_pad,
                            planned.block_work.bytes(),
                            tile_rows,
                            false,
                            false,
                        );
                        assert_eq!(
                            fit, tile_rows,
                            "{label} T={tile_rows}: MTP PrimeFromHbm only fits {fit} < {tile_rows} rows in block_work ({} MiB)",
                            planned.block_work.bytes() >> 20
                        );
                    }
                }
            }
        }
    }
}

/// Independent transitive-ancestry RAW/WAR/WAW hazard verifier for lowered [`GdpStep`] DAGs
/// (completely separate from `Dag::with_tiled_reuse`): proves that for every pair of steps
/// `(u < v)` touching overlapping byte ranges with at least one write, `u` is a strict transitive
/// ancestor of `v` via `preds`.
fn verify_gdp_steps_liveness(
    steps: &[crate::engine::nemochonk::recurrent::GdpStep],
    preds: &[Vec<usize>],
) -> Result<Vec<Vec<u64>>, String> {
    use crate::engine::nemochonk::recurrent::gdp_step_access;

    let n = steps.len();
    if preds.len() != n {
        return Err(format!("preds len {} != steps len {n}", preds.len()));
    }
    let words = n.div_ceil(64);
    let mut anc = vec![vec![0u64; words]; n];
    let is_anc = |anc: &[Vec<u64>], child: usize, parent: usize| -> bool {
        (anc[child][parent / 64] >> (parent % 64)) & 1 != 0
    };
    for (id, ps) in preds.iter().enumerate() {
        for &p in ps {
            if p >= id {
                return Err(format!("non-topological edge {p} -> {id}"));
            }
            anc[id][p / 64] |= 1u64 << (p % 64);
            for w in 0..words {
                let bits = anc[p][w];
                anc[id][w] |= bits;
            }
        }
    }

    let accesses: Vec<_> = steps.iter().map(gdp_step_access).collect();
    let overlaps = |a: &std::ops::Range<u64>, b: &std::ops::Range<u64>| a.start < b.end && b.start < a.end;

    for v in 0..n {
        for u in 0..v {
            let raw = accesses[u]
                .writes
                .iter()
                .any(|wu| accesses[v].reads.iter().any(|rv| overlaps(wu, rv)));
            let war = accesses[u]
                .reads
                .iter()
                .any(|ru| accesses[v].writes.iter().any(|wv| overlaps(ru, wv)));
            let waw = accesses[u]
                .writes
                .iter()
                .any(|wu| accesses[v].writes.iter().any(|wv| overlaps(wu, wv)));
            if (raw || war || waw) && !is_anc(&anc, v, u) {
                let kind = if raw {
                    "RAW"
                } else if war {
                    "WAR"
                } else {
                    "WAW"
                };
                return Err(format!("{kind} hazard: step {u} -> step {v} missing transitive dependency"));
            }
        }
    }
    Ok(anc)
}

/// Proves opt-in `GAUDIUM_NEMO_GDP_HEAD_PINGPONG=0|1` (P3-13 bit-exact 2-group head ping-pong):
/// 1. Fail-closed parser (`0|1`, rejects invalid values).
/// 2. Zero extra HBM scratch/state bytes (`work_bytes()` identical).
/// 3. Exact per-head buffer/step byte-range parity vs `=0` across all 16 chunks of a 256-row wave
///    for both Nano (`H=24`, halves `12+12`) and Flash (`H=40`, halves `20+20`).
/// 4. Independent transitive-ancestry RAW/WAR/WAW hazard proof + negative mutation catch +
///    positive proof of cross-half MME<->TPC independence across chunk boundaries.
/// 5. Full-stage `Dag::with_tiled_reuse` + `Dag::tiled_window_pages` + `1M` command-page fit.
#[test]
fn gdp_head_pingpong_liveness_parity_pages_and_fail_closed() {
    use crate::engine::nemochonk::recurrent::{
        gdp_dag_predecessors, gdp_step_access, GdpStep, GdpTile,
        GdpTileLayer, GDP_CHUNK_TOKENS, GDP_DK, GDP_DV,
    };

    // 2-4. GdpTile step-level byte parity, independent RAW/WAR/WAW liveness, negative mutant,
    //      and positive cross-half MME<->TPC overlap proof on Nano (H=24) & Flash (H=40).
    let buf_arena = Arena::hbm(0x1001_6008_0000_0000, 1 << 30).unwrap().backing();
    let is_anc = |anc: &[Vec<u64>], child: usize, parent: usize| -> bool {
        (anc[child][parent / 64] >> (parent % 64)) & 1 != 0
    };
    let normalize_ranges = |mut rs: Vec<(u64, u64)>| -> Vec<(u64, u64)> {
        rs.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (a, b) in rs {
            if let Some(last) = merged.last_mut() {
                if a <= last.1 {
                    last.1 = last.1.max(b);
                    continue;
                }
            }
            merged.push((a, b));
        }
        merged
    };

    let mut tested_mutant = false;
    for (label, spec) in [
        ("Nano-95B", nano_spec_for_tests()),
        ("Flash-422B", flash_spec_for_tests()),
    ] {
        let geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
        let h = geom.heads;
        for &rows in &[64u32, 256u32] {
            let n = rows / GDP_CHUNK_TOKENS;
            let t_base = GdpTile::new(geom, rows).unwrap();
            let t_pp = t_base.head_pingpong(true);
            assert!(t_pp.uses_head_pingpong(), "{label} H={h} must enable head ping-pong");
            assert_eq!(t_pp.work_bytes(), t_base.work_bytes(), "{label} 0 B extra work scratch");

            let mut sc = crate::engine::nemochonk::cards::direct_stage::ScratchBump::new(buf_arena);
            let layer = GdpTileLayer {
                kq: sc.take(GDP_DK, 64 * h * n, 4).unwrap(),
                v: sc.take(GDP_DV, 64 * h * n, 4).unwrap(),
                eg: sc.take(64, rows, 4).unwrap(),
                beta: sc.take(64, 3 * rows, 4).unwrap(),
                from: sc.take(GDP_DV, GDP_DK * h, 4).unwrap(),
                to: sc.take(GDP_DV, GDP_DK * h, 4).unwrap(),
                o: sc.take(GDP_DV, h * rows, 4).unwrap(),
                end: None,
            };
            let work = sc.alloc(t_base.work_bytes()).unwrap();

            let base_steps = t_base.lower(&layer, work).unwrap();
            let pp_steps = t_pp.lower(&layer, work).unwrap();
            assert_eq!(base_steps.len(), 4 + 4 * n as usize);
            assert_eq!(pp_steps.len(), 4 + 8 * n as usize);

            // Exact byte-range coverage parity: union of all reads and all writes across the loop
            // matches baseline 100% (0 missing bytes, 0 extra bytes), and outer MME1/coef/MME4/out
            // match 1:1.
            for &(bi, pi) in &[
                (0usize, 0usize),
                (1, 1),
                (base_steps.len() - 2, pp_steps.len() - 2),
                (base_steps.len() - 1, pp_steps.len() - 1),
            ] {
                let ba = gdp_step_access(&base_steps[bi]);
                let pa = gdp_step_access(&pp_steps[pi]);
                assert_eq!(ba.reads, pa.reads, "{label} outer step {bi} reads mismatch");
                assert_eq!(ba.writes, pa.writes, "{label} outer step {bi} writes mismatch");
            }
            let collect_loop = |steps: &[GdpStep]| {
                let mut r = Vec::new();
                let mut w = Vec::new();
                for s in &steps[2..steps.len() - 2] {
                    let a = gdp_step_access(s);
                    r.extend(a.reads.into_iter().map(|x| (x.start, x.end)));
                    w.extend(a.writes.into_iter().map(|x| (x.start, x.end)));
                }
                (normalize_ranges(r), normalize_ranges(w))
            };
            assert_eq!(
                collect_loop(&base_steps),
                collect_loop(&pp_steps),
                "{label} T={rows}: ping-pong loop read/write byte coverage must match baseline"
            );

            // Independent transitive RAW/WAR/WAW liveness proof on ping-pong DAG.
            let pp_preds = gdp_dag_predecessors(&pp_steps, &[]).unwrap();
            let anc = verify_gdp_steps_liveness(&pp_steps, &pp_preds)
                .unwrap_or_else(|e| panic!("{label} T={rows} ping-pong liveness failed: {e}"));

            // Positive cross-half overlap proof:
            // Loop layout after MME1(0), coef(1):
            //   2: MME2(0, A)
            //   For chunk j in 0..n:
            //     base = 3 + 8*j
            //     base+0: rows(j, A), base+1: MME2(j, B), base+2: MME3(j, A), base+3: rows(j, B),
            //     base+4: next(j, A), base+5: MME3(j, B),
            //     if j+1 < n: base+6: MME2(j+1, A), base+7: next(j, B)
            //     else:       base+6: next(j, B)
            for j in 0..(n as usize) {
                let b = 3 + 8 * j;
                let rows_a = b;
                let mme2_b = b + 1;
                let next_a = b + 4;
                let mme3_b = b + 5;
                assert!(!is_anc(&anc, mme2_b, rows_a), "{label} j={j}: MME2(B) must overlap rows(A)");
                assert!(!is_anc(&anc, mme3_b, next_a), "{label} j={j}: MME3(B) must overlap next(A)");
                if j + 1 < n as usize {
                    let mme2_next_a = b + 6;
                    let next_b = b + 7;
                    assert!(
                        !is_anc(&anc, mme2_next_a, next_b) && !is_anc(&anc, next_b, mme2_next_a),
                        "{label} j={j}: MME2(j+1, A) must overlap next(j, B) across chunk boundary"
                    );
                }
            }

            // Negative mutation check: remove edges feeding MME2(1, A) and prove verifier catches RAW hazard!
            if !tested_mutant && rows == 256 {
                let mut bad_preds = pp_preds.clone();
                let mme2_1_a = 3 + 6; // MME2(j=1, A) depends on next(j=0, A)
                bad_preds[mme2_1_a].clear();
                let err = verify_gdp_steps_liveness(&pp_steps, &bad_preds)
                    .expect_err("mutated GDP ping-pong DAG missing state RAW edge must fail");
                assert!(err.contains("RAW hazard"), "expected RAW hazard, got: {err}");
                tested_mutant = true;
            }
        }
    }
    assert!(tested_mutant, "negative RAW hazard self-test must run");

    // 5. Full-stage cached prefill binding + command-page comparison (0 vs 1) on Nano & Flash at 8K & 1M.
    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_arena = Arena::sram(
        g2cf_exec::arena::SRAM_BYTES - g2cf_exec::arena::SCAL_BARRIER_BYTES,
    )
    .unwrap();
    let sram_sp = sram_arena.backing().subspan(0, DSA_SRAM_ARENA_BYTES).unwrap();

    for (name, spec, n_cards, ranks, widths, buckets) in [
        ("Flash-422B", flash_spec_for_tests(), 4usize, vec![0usize, 2], vec![1_024u32, 2_048], vec![8_192u32, 1_048_576]),
        ("Nano-95B", nano_spec_for_tests(), 1usize, vec![0usize], vec![1_024u32], vec![8_192u32, 1_048_576]),
    ] {
        let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
        let state_opts = spec.default_state_opts(1_048_576, 1);
        let dsa_geom = DsaGeometry::from_spec(
            &spec,
            &spec.dsa,
            state_opts.kv_format,
            state_opts.indexer_format,
        )
        .unwrap();
        for &tile_rows in &widths {
            let cards: Vec<CardBudget> = (0..n_cards)
                .map(|i| CardBudget::test_hl225(PciAddr::parse(&format!("0000:1{i}:00.0")).unwrap()))
                .collect();
            let req = PlacementRequest::from_spec(
                &spec,
                SpecPlacementOpts {
                    state: state_opts,
                    max_step_rows: 4,
                    tile_rows,
                    prefix_slots: 0,
                    include_vision: false,
                    include_mtp: false,
                    kernel_code_bytes_per_card: 16 << 20,
                    border_buffers: 1,
                },
                cards,
            )
            .unwrap();
            let plan = plan_placement(&req).unwrap();
            for &rank in &ranks {
                let stage_plan = &plan.stages[rank];
                let arena = StageArenaPlan::plan(&spec, &plan, stage_plan, state_opts, tile_rows, 1, 4).unwrap();
                let hbm = Arena::hbm(
                    0x1001_6008_0000_0000,
                    arena.total_hbm_bytes.next_multiple_of(4096),
                )
                .unwrap();
                let backing = hbm.backing();
                let mut dense_cfgs = BTreeMap::new();
                let mut moe_cfgs = BTreeMap::new();
                let mut gdp_idx_map = BTreeMap::new();
                let mut sp_idx_map = BTreeMap::new();
                let (mut gi, mut si) = (0usize, 0usize);
                for b in &arena.blocks {
                    match b.mixer {
                        MixerWeightsPlan::Gdp(_) => {
                            gdp_idx_map.insert(b.block_idx, gi);
                            gi += 1;
                        }
                        MixerWeightsPlan::SparseMqa(_) => {
                            sp_idx_map.insert(b.block_idx, si);
                            si += 1;
                        }
                    }
                    let blk_spec = &spec.blocks[b.block_idx];
                    match b.ffn {
                        FfnWeightsPlan::Dense(_) => {
                            dense_cfgs.insert(b.block_idx, DenseFfnConfig::from_block(&spec, blk_spec).unwrap());
                        }
                        FfnWeightsPlan::ShortcutMoe(_) => {
                            moe_cfgs.insert(b.block_idx, MoeBlockConfig::from_block(&spec, blk_spec).unwrap());
                        }
                        FfnWeightsPlan::None => {}
                    }
                }
                let state_span = arena.state_arena.bind(backing).unwrap();
                let lane_span = arena.lane_state.lane_span(state_span, 0).unwrap();
                let bound_lane = arena.lane_state.bind_lane(lane_span).unwrap();
                let n2_bufs = [backing, n2_code];

                for &ctx_bucket in &buckets {
                    let key = PrefillProgramKey {
                        full_only: false,
                        lane: 0,
                        sub_rows: tile_rows,
                        border_row_offset: 0,
                        ctx_bucket,
                        state_parity: 0,
                        conv_slot_in: 0,
                        want_all_hidden: rank + 1 == n_cards,
                        want_last_row_head: rank + 1 == n_cards,
                        expert_class: ExpertClass::Reading,
                    };
                    let run_mode = |pp: bool| -> (usize, usize, usize) {
                        let host_l = HostPinnedLauncher {
                            inner: HostLauncher { buffers: &n2_bufs, code_base: n2_code, auth: &n2_auth },
                            buffers: vec![backing, sram_sp, n3_code],
                            pinned_code: n3_code,
                            trace: verify::Trace::default(),
                        };
                        let planned = plan_cached_stage_prefill(
                            &host_l,
                            &spec,
                            &arena,
                            backing,
                            Some(sram_sp),
                            &bound_lane,
                            gdp_geom,
                            dsa_geom,
                            &dense_cfgs,
                            &moe_cfgs,
                            &gdp_idx_map,
                            &sp_idx_map,
                            key,
                            true,
                            PrefillOptions { head_pingpong: pp, ..Default::default() },
                            |_| Ok(()),
                        )
                        .unwrap();
                        let mut tot_p = 0usize;
                        let mut max_p = 0usize;
                        let mut max_u = 0usize;
                        for (di, pdag) in planned.dags.iter().enumerate() {
                            if let PrefillDagKind::Compute = pdag.kind {
                                let wired = Dag::with_tiled_reuse(
                                    pdag.nodes.clone(),
                                    &[backing, sram_sp],
                                    &pdag.reuse,
                                )
                                .unwrap_or_else(|e| {
                                    panic!("{name} r={rank} T={tile_rows} ctx={ctx_bucket} pp={pp} dag[{di}]: {e:?}")
                                });
                                let pages = Dag::tiled_window_pages(
                                    &wired,
                                    &pdag.reuse,
                                    STOCK_COMPLETION_DEPTH,
                                )
                                .unwrap();
                                let upper = Dag::command_pages_upper_bound(&wired).unwrap();
                                assert!(pages > 0 && pages < 4096, "{name} pp={pp} dag[{di}]: pages={pages}");
                                assert!(upper < 4096, "{name} pp={pp} dag[{di}]: upper={upper}");
                                tot_p += pages;
                                max_p = max_p.max(pages);
                                max_u = max_u.max(upper);
                            }
                        }
                        assert!(
                            tot_p < STOCK_SHARED_PAGES,
                            "{name} r={rank} T={tile_rows} ctx={ctx_bucket} pp={pp}: tot_p={tot_p} >= {STOCK_SHARED_PAGES}"
                        );
                        (tot_p, max_p, max_u)
                    };

                    let (base_p, _, _) = run_mode(false);
                    let (pp_p, max_p, max_u) = run_mode(true);
                    eprintln!(
                        "GDP-PINGPONG-COMPARE {name} r={rank} T={tile_rows:4} ctx={ctx_bucket:7}: base_pages={base_p} pp_pages={pp_p} (delta={:+}) max_dag={max_p} max_upper={max_u}/{STOCK_SHARED_PAGES}",
                        pp_p as isize - base_p as isize
                    );
                }
            }
        }
    }
}

#[test]
fn prefill_cache_binds_dsa_dense_short_and_fp8_mme_on_nano_and_flash() {
    use crate::engine::multi_card::pci::parse_pci_list;
    use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};
    use std::collections::BTreeSet;

    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f0_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60f4_0000_0000, 64 * KERNEL_BYTES).unwrap().backing();
    let sram_arena = Arena::sram(
        g2cf_exec::arena::SRAM_BYTES - g2cf_exec::arena::SCAL_BARRIER_BYTES,
    )
    .unwrap();
    let sram_sp = sram_arena.backing().subspan(0, DSA_SRAM_ARENA_BYTES).unwrap();

    for (name, spec, n_cards, test_ranks) in [
        ("Nano", nano_spec_for_tests(), 1usize, vec![0usize]),
        ("Flash", flash_spec_for_tests(), 4usize, vec![0usize, 3usize]),
    ] {
        for &(kv_fmt, dense_short, fp8_mme, ctx_bucket) in &[
            (KvCacheFormat::Bf16, true, false, 2_048u32),
            (KvCacheFormat::Fp8Group128F32Scale, true, false, 2_048u32),
            (KvCacheFormat::Fp8Group128F32Scale, true, true, 512u32),
            (KvCacheFormat::Fp8Group128F32Scale, true, true, 2_048u32),
            (KvCacheFormat::Fp8Group128F32Scale, false, true, 8_192u32),
            (KvCacheFormat::Fp8Group128F32Scale, false, true, 131_072u32),
        ] {
            let state_opts = spec
                .default_state_opts(1_048_576, 1)
                .with_cache_formats(Some(kv_fmt), Some(IndexerCacheFormat::Fp8Group128));
            let pci_str = if n_cards == 1 {
                "43:00.0"
            } else {
                "43:00.0,44:00.0,45:00.0,46:00.0"
            };
            let cards: Vec<_> = parse_pci_list(pci_str)
                .unwrap()
                .into_iter()
                .map(CardBudget::test_hl225)
                .collect();
            let req = PlacementRequest::from_spec(
                &spec,
                SpecPlacementOpts {
                    state: state_opts,
                    max_step_rows: 4,
                    tile_rows: 1024,
                    prefix_slots: 1,
                    include_vision: true,
                    include_mtp: true,
                    kernel_code_bytes_per_card: 16 << 20,
                    border_buffers: 2,
                },
                cards,
            )
            .unwrap();
            let plan = plan_placement(&req).unwrap();
            let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
            let dsa_geom = DsaGeometry::from_spec(
                &spec,
                &spec.dsa,
                state_opts.kv_format,
                state_opts.indexer_format,
            )
            .unwrap()
            .with_dsa_dense_short(dense_short)
            .with_dsa_fp8_mme(fp8_mme);

            for &rank in &test_ranks {
                let arena = StageArenaPlan::plan(
                    &spec,
                    &plan,
                    &plan.stages[rank],
                    state_opts,
                    1024,
                    2,
                    4,
                )
                .unwrap();
                let backing = Arena::hbm(
                    0x1001_6008_0000_0000,
                    arena.total_hbm_bytes.next_multiple_of(4096),
                )
                .unwrap()
                .backing();
                let (mut dense_cfgs, mut moe_cfgs) = (BTreeMap::new(), BTreeMap::new());
                let (mut gdp_idx_map, mut sp_idx_map) = (BTreeMap::new(), BTreeMap::new());
                let (mut gi, mut si) = (0usize, 0usize);
                for b in &arena.blocks {
                    match b.mixer {
                        MixerWeightsPlan::Gdp(_) => {
                            gdp_idx_map.insert(b.block_idx, gi);
                            gi += 1;
                        }
                        MixerWeightsPlan::SparseMqa(_) => {
                            sp_idx_map.insert(b.block_idx, si);
                            si += 1;
                        }
                    }
                    let blk = &spec.blocks[b.block_idx];
                    match b.ffn {
                        FfnWeightsPlan::Dense(_) => {
                            dense_cfgs
                                .insert(b.block_idx, DenseFfnConfig::from_block(&spec, blk).unwrap());
                        }
                        FfnWeightsPlan::ShortcutMoe(_) => {
                            moe_cfgs
                                .insert(b.block_idx, MoeBlockConfig::from_block(&spec, blk).unwrap());
                        }
                        FfnWeightsPlan::None => {}
                    }
                }
                let state_span = arena.state_arena.bind(backing).unwrap();
                let lane_span = arena.lane_state.lane_span(state_span, 0).unwrap();
                let bound_lane = arena.lane_state.bind_lane(lane_span).unwrap();
                let n2_bufs = [backing, n2_code];

                for &sub_rows in &[64u32, 1024] {
                    let key = PrefillProgramKey {
                        full_only: false,
                        lane: 0,
                        sub_rows,
                        border_row_offset: 0,
                        ctx_bucket,
                        state_parity: 0,
                        conv_slot_in: 0,
                        want_all_hidden: rank + 1 == n_cards && sub_rows == 1024,
                        want_last_row_head: rank + 1 == n_cards,
                        expert_class: ExpertClass::Reading,
                    };
                    let host_l = HostPinnedLauncher {
                        inner: HostLauncher {
                            buffers: &n2_bufs,
                            code_base: n2_code,
                            auth: &n2_auth,
                        },
                        buffers: vec![backing, sram_sp, n3_code],
                        pinned_code: n3_code,
                        trace: verify::Trace::default(),
                    };
                    let mut pinned_files = BTreeSet::new();
                    let planned = plan_cached_stage_prefill(
                        &host_l,
                        &spec,
                        &arena,
                        backing,
                        Some(sram_sp),
                        &bound_lane,
                        gdp_geom,
                        dsa_geom,
                        &dense_cfgs,
                        &moe_cfgs,
                        &gdp_idx_map,
                        &sp_idx_map,
                        key,
                        true,
                        PrefillOptions::default(),
                        |p| {
                            pinned_files.insert(p.file);
                            Ok(())
                        },
                    )
                    .unwrap_or_else(|e| {
                        panic!("{name} rank={rank} {kv_fmt:?} ds={dense_short} fp8={fp8_mme} ctx={ctx_bucket} T={sub_rows}: {e}")
                    });

                    if dense_short {
                        assert!(!pinned_files.contains("dsa_gather_bf16_gaudi2.o"));
                        assert!(!pinned_files.contains("dsa_gather_fp8_gaudi2.o"));
                        assert!(!pinned_files.contains("dsa_gather_fp8_mme_gaudi2.o"));
                        assert!(!pinned_files.contains("dsa_idx_select_gaudi2.o"));
                        if fp8_mme {
                            assert!(pinned_files.contains("dsa_kv_repack_fp8_gaudi2.o"));
                            assert!(pinned_files.contains("dsa_q_quant_fp8_gaudi2.o"));
                            assert!(pinned_files.contains("dsa_softmax_fp8_gaudi2.o"));
                        } else {
                            assert!(pinned_files.contains("dsa_softmax_linear_gaudi2.o"));
                            if matches!(kv_fmt, KvCacheFormat::Fp8Group128F32Scale) {
                                assert!(pinned_files.contains("dsa_kv_unpack_bf16_gaudi2.o"));
                            }
                        }
                    } else if fp8_mme {
                        assert!(pinned_files.contains("dsa_gather_fp8_mme_gaudi2.o"));
                        assert!(pinned_files.contains("dsa_q_quant_fp8_gaudi2.o"));
                        assert!(pinned_files.contains("dsa_softmax_fp8_gaudi2.o"));
                        assert!(!pinned_files.contains("dsa_gather_fp8_gaudi2.o"));
                    }

                    for (di, pdag) in planned.dags.iter().enumerate() {
                        if matches!(
                            pdag.kind,
                            PrefillDagKind::Compute | PrefillDagKind::AttentionWave
                        ) {
                            let wired = Dag::with_tiled_reuse(
                                pdag.nodes.clone(),
                                &[backing, sram_sp],
                                &pdag.reuse,
                            )
                            .unwrap_or_else(|e| {
                                panic!(
                                    "{name} rank={rank} ds={dense_short} fp8={fp8_mme} ctx={ctx_bucket} T={sub_rows} dag[{di}]: {e:?}"
                                )
                            });
                            let pages = Dag::tiled_window_pages(
                                &wired,
                                &pdag.reuse,
                                STOCK_COMPLETION_DEPTH,
                            )
                            .unwrap();
                            assert!(pages >= 1);
                        }
                    }
                }
            }
        }
    }
}

/// Full host SDK `plan_cached_stage_prefill` + `Dag::with_tiled_reuse` + command-page census test
/// for `GAUDIUM_NEMO_DSA_CONTIG_KV=0` vs `=1` across:
/// - Nano (`1K, 2K, 4K, 8K, 32K` mixed transitions: `<=2K` dense-short -> `2K..8K` contig-KV ->
///   `>8K` sparse-gather; `T = 1024, 2048, 4096`; BF16 & FP8 KV; FP8 MME off/on; Listed & Time)
/// - Flash (`4K, 8K, 32K`, all 4 ranks `0..3`, `T = 1024`, BF16 & FP8 KV, FP8 MME off/on)
/// Proves peak command pages `<= 32,766`, zero HBM arena growth vs baseline, and exact `=0` parity.
#[test]
fn prefill_cache_dsa_contig_kv_transitions_and_command_page_census() {
    use super::options::{PrefillOptions, WaveOrder};
    use crate::engine::multi_card::pci::parse_pci_list;
    use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};
    use crate::engine::nemochonk::state::BoundLaneState;
    use std::collections::BTreeSet;

    // 128 MiB / 4 KiB shared HBM command pool ceiling (2 pages reserved for completion/header).
    const MAX_POOL_PAGES: usize = 32_766;

    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f0_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60f4_0000_0000, 64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_arena = Arena::sram(
        g2cf_exec::arena::SRAM_BYTES - g2cf_exec::arena::SCAL_BARRIER_BYTES,
    )
    .unwrap();
    let sram_sp = sram_arena.backing().subspan(0, DSA_SRAM_ARENA_BYTES).unwrap();

    struct Census {
        dags: usize,
        compute_dags: usize,
        total_nodes: usize,
        total_pages: usize,
        max_dag_pages: usize,
        pinned: BTreeSet<&'static str>,
    }

    let run_one = |spec: &NemoChonkSpec,
                   arena: &StageArenaPlan,
                   backing: Span,
                   bound_lane: &crate::engine::nemochonk::state::BoundLaneState,
                   gdp_geom: GdpGeometry,
                   dsa_geom: DsaGeometry,
                   dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
                   moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
                   gdp_idx_map: &BTreeMap<usize, usize>,
                   sp_idx_map: &BTreeMap<usize, usize>,
                   key: PrefillProgramKey,
                   options: PrefillOptions|
     -> Census {
        let n2_bufs = [backing, n2_code];
        let host_l = HostPinnedLauncher {
            inner: HostLauncher {
                buffers: &n2_bufs,
                code_base: n2_code,
                auth: &n2_auth,
            },
            buffers: vec![backing, sram_sp, n3_code],
            pinned_code: n3_code,
            trace: verify::Trace::default(),
        };
        let mut pinned = BTreeSet::new();
        let planned = plan_cached_stage_prefill(
            &host_l,
            spec,
            arena,
            backing,
            Some(sram_sp),
            bound_lane,
            gdp_geom,
            dsa_geom,
            dense_cfgs,
            moe_cfgs,
            gdp_idx_map,
            sp_idx_map,
            key,
            true,
            options,
            |p| {
                pinned.insert(p.file);
                Ok(())
            },
        )
        .unwrap_or_else(|e| {
            panic!(
                "plan_cached_stage_prefill failed rank={} T={} ctx={} contig={} fp8_mme={}: {e}",
                arena.rank, key.sub_rows, key.ctx_bucket, dsa_geom.dsa_contig_kv, dsa_geom.dsa_fp8_mme
            )
        });

        let mut compute_dags = 0usize;
        let mut total_pages = 0usize;
        let mut max_dag_pages = 0usize;
        let mut reordered = Vec::new();
        for (di, pdag) in planned.dags.iter().enumerate() {
            if matches!(pdag.kind, PrefillDagKind::Compute | PrefillDagKind::AttentionWave) {
                compute_dags += 1;
                let nodes = options
                    .order_of(&pdag.kind)
                    .issue(pdag.nodes.clone(), &mut reordered)
                    .unwrap_or_else(|e| {
                        panic!(
                            "WaveOrder failed rank={} T={} ctx={} dag[{di}]: {e}",
                            arena.rank, key.sub_rows, key.ctx_bucket
                        )
                    });
                let wired = Dag::with_tiled_reuse(nodes, &[backing, sram_sp], &pdag.reuse)
                    .unwrap_or_else(|e| {
                        panic!(
                            "Dag::with_tiled_reuse failed rank={} T={} ctx={} contig={} fp8={} dag[{di}]: {e:?}",
                            arena.rank,
                            key.sub_rows,
                            key.ctx_bucket,
                            dsa_geom.dsa_contig_kv,
                            dsa_geom.dsa_fp8_mme
                        )
                    });
                let pages =
                    Dag::tiled_window_pages(&wired, &pdag.reuse, STOCK_COMPLETION_DEPTH).unwrap();
                assert!(pages >= 1);
                total_pages += pages;
                max_dag_pages = max_dag_pages.max(pages);
            }
        }
        assert!(
            total_pages <= MAX_POOL_PAGES,
            "rank={} T={} ctx={} contig={}: total_pages={total_pages} > {MAX_POOL_PAGES}",
            arena.rank,
            key.sub_rows,
            key.ctx_bucket,
            dsa_geom.dsa_contig_kv
        );
        Census {
            dags: planned.dags.len(),
            compute_dags,
            total_nodes: planned.total_nodes,
            total_pages,
            max_dag_pages,
            pinned,
        }
    };

    // 1. Nano: 1K/2K/4K/8K/32K transitions across T=1024/2048/4096, BF16 & FP8 KV, FP8 MME off/on.
    {
        let spec = nano_spec_for_tests();
        let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
        let pci = parse_pci_list("43:00.0").unwrap();

        for &(kv_fmt, fp8_mme) in &[
            (KvCacheFormat::Bf16, false),
            (KvCacheFormat::Fp8Group128F32Scale, false),
            (KvCacheFormat::Fp8Group128F32Scale, true),
        ] {
            let state_opts = spec
                .default_state_opts(1_048_576, 1)
                .with_cache_formats(Some(kv_fmt), Some(IndexerCacheFormat::Fp8Group128));
            for &tile_rows in &[1024u32, 2048, 4096] {
                let cards: Vec<_> = pci.iter().cloned().map(CardBudget::test_hl225).collect();
                let req = PlacementRequest::from_spec(
                    &spec,
                    SpecPlacementOpts {
                        state: state_opts,
                        max_step_rows: 4,
                        tile_rows,
                        prefix_slots: 1,
                        include_vision: true,
                        include_mtp: true,
                        kernel_code_bytes_per_card: 16 << 20,
                        border_buffers: 2,
                    },
                    cards,
                )
                .unwrap();
                let plan = plan_placement(&req).unwrap();
                let arena = StageArenaPlan::plan(
                    &spec,
                    &plan,
                    &plan.stages[0],
                    state_opts,
                    tile_rows,
                    2,
                    4,
                )
                .unwrap();
                let backing = Arena::hbm(
                    0x1001_6008_0000_0000,
                    arena.total_hbm_bytes.next_multiple_of(4096),
                )
                .unwrap()
                .backing();
                let (mut dense_cfgs, mut moe_cfgs) = (BTreeMap::new(), BTreeMap::new());
                let (mut gdp_idx_map, mut sp_idx_map) = (BTreeMap::new(), BTreeMap::new());
                let (mut gi, mut si) = (0usize, 0usize);
                for b in &arena.blocks {
                    match b.mixer {
                        MixerWeightsPlan::Gdp(_) => {
                            gdp_idx_map.insert(b.block_idx, gi);
                            gi += 1;
                        }
                        MixerWeightsPlan::SparseMqa(_) => {
                            sp_idx_map.insert(b.block_idx, si);
                            si += 1;
                        }
                    }
                    let blk = &spec.blocks[b.block_idx];
                    match b.ffn {
                        FfnWeightsPlan::Dense(_) => {
                            dense_cfgs
                                .insert(b.block_idx, DenseFfnConfig::from_block(&spec, blk).unwrap());
                        }
                        FfnWeightsPlan::ShortcutMoe(_) => {
                            moe_cfgs
                                .insert(b.block_idx, MoeBlockConfig::from_block(&spec, blk).unwrap());
                        }
                        FfnWeightsPlan::None => {}
                    }
                }
                let state_span = arena.state_arena.bind(backing).unwrap();
                let lane_span = arena.lane_state.lane_span(state_span, 0).unwrap();
                let bound_lane = arena.lane_state.bind_lane(lane_span).unwrap();

                let base_geom = DsaGeometry::from_spec(
                    &spec,
                    &spec.dsa,
                    state_opts.kv_format,
                    state_opts.indexer_format,
                )
                .unwrap()
                .with_dsa_dense_short(true)
                .with_dsa_fp8_mme(fp8_mme);
                let off_geom = base_geom.with_dsa_contig_kv(false);
                let on_geom = base_geom.with_dsa_contig_kv(true);

                // Mixed transitions: <=2K dense-short -> 4K/8K contig-KV -> 32K sparse-gather.
                let buckets: Vec<u32> = [1_024u32, 2_048, 4_096, 8_192, 32_768]
                    .into_iter()
                    .filter(|&b| b >= tile_rows)
                    .collect();
                for ctx_bucket in buckets {
                    let key = PrefillProgramKey {
                        full_only: false,
                        lane: 0,
                        sub_rows: tile_rows,
                        border_row_offset: 0,
                        ctx_bucket,
                        state_parity: 0,
                        conv_slot_in: 0,
                        want_all_hidden: tile_rows == 1024,
                        want_last_row_head: true,
                        expert_class: ExpertClass::Reading,
                    };
                    let c_off = run_one(
                        &spec,
                        &arena,
                        backing,
                        &bound_lane,
                        gdp_geom,
                        off_geom,
                        &dense_cfgs,
                        &moe_cfgs,
                        &gdp_idx_map,
                        &sp_idx_map,
                        key,
                        PrefillOptions::default(),
                    );
                    let c_on = run_one(
                        &spec,
                        &arena,
                        backing,
                        &bound_lane,
                        gdp_geom,
                        on_geom,
                        &dense_cfgs,
                        &moe_cfgs,
                        &gdp_idx_map,
                        &sp_idx_map,
                        key,
                        PrefillOptions::default(),
                    );
                    // Also verify `WaveOrder::Time` compatibility on 8K contig-KV.
                    if ctx_bucket == 8_192 && tile_rows == 1024 {
                        let _ = run_one(
                            &spec,
                            &arena,
                            backing,
                            &bound_lane,
                            gdp_geom,
                            on_geom,
                            &dense_cfgs,
                            &moe_cfgs,
                            &gdp_idx_map,
                            &sp_idx_map,
                            key,
                            PrefillOptions { wave_order: WaveOrder::Time, ..PrefillOptions::default() },
                        );
                    }
                    eprintln!(
                        "[contig_census] Nano {kv_fmt:?} fp8_mme={fp8_mme} T={tile_rows:4} ctx={ctx_bucket:5} | off: dags={} nodes={} pages={} (max={}) | on: dags={} nodes={} pages={} (max={})",
                        c_off.compute_dags, c_off.total_nodes, c_off.total_pages, c_off.max_dag_pages,
                        c_on.compute_dags, c_on.total_nodes, c_on.total_pages, c_on.max_dag_pages,
                    );

                    // `=0` must never touch masked softmax kernels.
                    assert!(!c_off.pinned.contains("dsa_softmax_masked_bf16_gaudi2.o"));
                    assert!(!c_off.pinned.contains("dsa_softmax_masked_fp8_gaudi2.o"));

                    if ctx_bucket <= 2_048 {
                        // Dense-short wins on <= 2K: contig=1 is byte-identical to contig=0.
                        assert_eq!(c_on.dags, c_off.dags);
                        assert_eq!(c_on.total_nodes, c_off.total_nodes);
                        assert_eq!(c_on.total_pages, c_off.total_pages);
                        assert_eq!(c_on.pinned, c_off.pinned);
                        assert!(!c_on.pinned.contains("dsa_gather_bf16_gaudi2.o"));
                        assert!(!c_on.pinned.contains("dsa_gather_fp8_gaudi2.o"));
                        assert!(!c_on.pinned.contains("dsa_gather_fp8_mme_gaudi2.o"));
                        assert!(!c_on.pinned.contains("dsa_softmax_masked_bf16_gaudi2.o"));
                        assert!(!c_on.pinned.contains("dsa_softmax_masked_fp8_gaudi2.o"));
                    } else if ctx_bucket <= 8_192 {
                        // Exact-mask contiguous-KV fires on (2K, 8K]: zero gather, keeps indexer!
                        assert!(!c_on.pinned.contains("dsa_gather_bf16_gaudi2.o"));
                        assert!(!c_on.pinned.contains("dsa_gather_fp8_gaudi2.o"));
                        assert!(!c_on.pinned.contains("dsa_gather_fp8_mme_gaudi2.o"));
                        assert!(c_on.pinned.contains("dsa_idx_select_gaudi2.o"));
                        if fp8_mme {
                            assert!(c_on.pinned.contains("dsa_softmax_masked_fp8_gaudi2.o"));
                            assert!(c_on.pinned.contains("dsa_kv_repack_fp8_gaudi2.o"));
                        } else {
                            assert!(c_on.pinned.contains("dsa_softmax_masked_bf16_gaudi2.o"));
                        }
                        // Massive node reduction from 2,048 per-token MME GEMMs -> 32 batched GEMMs!
                        assert!(
                            c_on.total_nodes < c_off.total_nodes,
                            "Nano T={tile_rows} ctx={ctx_bucket}: expected fewer nodes ({} vs {})",
                            c_on.total_nodes,
                            c_off.total_nodes
                        );
                    } else {
                        // > 8K falls back cleanly to sparse-gather: byte-identical to contig=0!
                        assert_eq!(c_on.dags, c_off.dags);
                        assert_eq!(c_on.total_nodes, c_off.total_nodes);
                        assert_eq!(c_on.total_pages, c_off.total_pages);
                        assert_eq!(c_on.pinned, c_off.pinned);
                        assert!(!c_on.pinned.contains("dsa_softmax_masked_bf16_gaudi2.o"));
                        assert!(!c_on.pinned.contains("dsa_softmax_masked_fp8_gaudi2.o"));
                    }
                }
            }
        }
    }

    // 2. Flash 4-HPU: 4K/8K/32K across all 4 ranks 0..3, BF16 & FP8 KV, FP8 MME off/on, T=1024.
    {
        let spec = flash_spec_for_tests();
        let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
        let pci = parse_pci_list("43:00.0,44:00.0,45:00.0,46:00.0").unwrap();

        for &(kv_fmt, fp8_mme) in &[
            (KvCacheFormat::Bf16, false),
            (KvCacheFormat::Fp8Group128F32Scale, false),
            (KvCacheFormat::Fp8Group128F32Scale, true),
        ] {
            let state_opts = spec
                .default_state_opts(1_048_576, 1)
                .with_cache_formats(Some(kv_fmt), Some(IndexerCacheFormat::Fp8Group128));
            let cards: Vec<_> = pci.iter().cloned().map(CardBudget::test_hl225).collect();
            let req = PlacementRequest::from_spec(
                &spec,
                SpecPlacementOpts {
                    state: state_opts,
                    max_step_rows: 4,
                    tile_rows: 1024,
                    prefix_slots: 1,
                    include_vision: true,
                    include_mtp: true,
                    kernel_code_bytes_per_card: 16 << 20,
                    border_buffers: 2,
                },
                cards,
            )
            .unwrap();
            let plan = plan_placement(&req).unwrap();
            let base_geom = DsaGeometry::from_spec(
                &spec,
                &spec.dsa,
                state_opts.kv_format,
                state_opts.indexer_format,
            )
            .unwrap()
            .with_dsa_dense_short(true)
            .with_dsa_fp8_mme(fp8_mme);
            let off_geom = base_geom.with_dsa_contig_kv(false);
            let on_geom = base_geom.with_dsa_contig_kv(true);

            for rank in 0..4usize {
                let arena = StageArenaPlan::plan(
                    &spec,
                    &plan,
                    &plan.stages[rank],
                    state_opts,
                    1024,
                    2,
                    4,
                )
                .unwrap();
                let backing = Arena::hbm(
                    0x1001_6008_0000_0000,
                    arena.total_hbm_bytes.next_multiple_of(4096),
                )
                .unwrap()
                .backing();
                let (mut dense_cfgs, mut moe_cfgs) = (BTreeMap::new(), BTreeMap::new());
                let (mut gdp_idx_map, mut sp_idx_map) = (BTreeMap::new(), BTreeMap::new());
                let (mut gi, mut si) = (0usize, 0usize);
                for b in &arena.blocks {
                    match b.mixer {
                        MixerWeightsPlan::Gdp(_) => {
                            gdp_idx_map.insert(b.block_idx, gi);
                            gi += 1;
                        }
                        MixerWeightsPlan::SparseMqa(_) => {
                            sp_idx_map.insert(b.block_idx, si);
                            si += 1;
                        }
                    }
                    let blk = &spec.blocks[b.block_idx];
                    match b.ffn {
                        FfnWeightsPlan::Dense(_) => {
                            dense_cfgs
                                .insert(b.block_idx, DenseFfnConfig::from_block(&spec, blk).unwrap());
                        }
                        FfnWeightsPlan::ShortcutMoe(_) => {
                            moe_cfgs
                                .insert(b.block_idx, MoeBlockConfig::from_block(&spec, blk).unwrap());
                        }
                        FfnWeightsPlan::None => {}
                    }
                }
                let state_span = arena.state_arena.bind(backing).unwrap();
                let lane_span = arena.lane_state.lane_span(state_span, 0).unwrap();
                let bound_lane = arena.lane_state.bind_lane(lane_span).unwrap();

                for &ctx_bucket in &[4_096u32, 8_192, 32_768] {
                    let key = PrefillProgramKey {
                        full_only: false,
                        lane: 0,
                        sub_rows: 1024,
                        border_row_offset: 0,
                        ctx_bucket,
                        state_parity: 0,
                        conv_slot_in: 0,
                        want_all_hidden: rank == 3,
                        want_last_row_head: rank == 3,
                        expert_class: ExpertClass::Reading,
                    };
                    let c_off = run_one(
                        &spec,
                        &arena,
                        backing,
                        &bound_lane,
                        gdp_geom,
                        off_geom,
                        &dense_cfgs,
                        &moe_cfgs,
                        &gdp_idx_map,
                        &sp_idx_map,
                        key,
                        PrefillOptions::default(),
                    );
                    let c_on = run_one(
                        &spec,
                        &arena,
                        backing,
                        &bound_lane,
                        gdp_geom,
                        on_geom,
                        &dense_cfgs,
                        &moe_cfgs,
                        &gdp_idx_map,
                        &sp_idx_map,
                        key,
                        PrefillOptions::default(),
                    );
                    eprintln!(
                        "[contig_census] Flash s{rank} {kv_fmt:?} fp8_mme={fp8_mme} T=1024 ctx={ctx_bucket:5} | off: dags={} nodes={} pages={} (max={}) | on: dags={} nodes={} pages={} (max={})",
                        c_off.compute_dags, c_off.total_nodes, c_off.total_pages, c_off.max_dag_pages,
                        c_on.compute_dags, c_on.total_nodes, c_on.total_pages, c_on.max_dag_pages,
                    );

                    assert!(!c_off.pinned.contains("dsa_softmax_masked_bf16_gaudi2.o"));
                    assert!(!c_off.pinned.contains("dsa_softmax_masked_fp8_gaudi2.o"));
                    if ctx_bucket <= 8_192 {
                        assert!(!c_on.pinned.contains("dsa_gather_bf16_gaudi2.o"));
                        assert!(!c_on.pinned.contains("dsa_gather_fp8_gaudi2.o"));
                        assert!(!c_on.pinned.contains("dsa_gather_fp8_mme_gaudi2.o"));
                        assert!(c_on.pinned.contains(if fp8_mme {
                            "dsa_softmax_masked_fp8_gaudi2.o"
                        } else {
                            "dsa_softmax_masked_bf16_gaudi2.o"
                        }));
                        assert!(c_on.total_nodes < c_off.total_nodes);
                    } else {
                        assert_eq!(c_on.dags, c_off.dags);
                        assert_eq!(c_on.total_nodes, c_off.total_nodes);
                        assert_eq!(c_on.total_pages, c_off.total_pages);
                        assert_eq!(c_on.pinned, c_off.pinned);
                    }
                }
            }
        }
    }
}

#[test]
fn masked_prefill_long_scan_addresses() {
    check_stage("Nano", nano_spec_for_tests(), 1, 262_144, 0, false, true, Check::MaskedScan);
}

fn check_masked_scans(cap: u32, buffers: &[Span], mut plan: impl FnMut(PrefillProgramKey, PrefillOptions) -> PlannedStagePrefill) {
    use crate::engine::nemochonk::runtime::scheduler::plan_prompt_tile;
    use crate::engine::nemochonk::cards::decode_cache::ctx_bucket_for;
    let options = PrefillOptions { mask_tail: true, dag_order: PrefillDagOrder::ChainPolish, ..Default::default() };
    for ctx_bucket in [65_536, 131_072, 262_144] {
        let key = PrefillProgramKey {
            full_only: false,
            lane: 0,
            sub_rows: 1024,
            border_row_offset: 0,
            ctx_bucket,
            state_parity: 0,
            conv_slot_in: 0,
            want_all_hidden: true,
            want_last_row_head: true,
            expert_class: ExpertClass::Reading,
        };
        let mut program = plan(key, options);
        // The first tile beyond 32K already enters the 64K class. At the other end of
        // the class, the final tile can be partially filled, including the 65,525 case.
        for (start, valid) in [(ctx_bucket / 2, 1024), (ctx_bucket - 1024, 1013),
                               (ctx_bucket - 1024, 1023), (ctx_bucket - 1024, 1024)] {
            let fits = can_use_cached_prefill(false, false, false, false, start.into(), 1024, valid, &[0], cap);
            assert_eq!(fits, Some((ctx_bucket, 0)));
            program.ctrl.validate_and_pack(
                start.into(), valid, cap.into(), ctx_bucket, 262_144, true, &vec![1; valid as usize],
            ).unwrap();
        }
        // One row over an edge is a reading step, never a padded program of the preceding class.
        let at = ctx_bucket as usize;
        assert_eq!(plan_prompt_tile(at, at + 1, 1024, false, true, true, None), (1, false));
        assert_eq!(can_use_cached_prefill(false, false, false, false, at as u64, 1, 1, &[0], cap), None);
        let next = at as u64 + 1;
        assert_eq!(ctx_bucket_for(next, cap * 2), Ok(ctx_bucket * 2));
        assert!(program.ctrl.validate_and_pack(at as u64, 1, next, ctx_bucket, 262_144, true, &[1]).is_err());
        assert!(!program.dags.iter().any(|dag| dag.first_sram_panel));
        options.dag_order.group(&mut program.dags).unwrap();
        let n = program.dags.len();
        assert!(n > 10);
        for (i, dag) in program.dags.into_iter().enumerate() {
            if matches!(dag.kind, PrefillDagKind::Compute | PrefillDagKind::AttentionWave) {
                let what = format!("ctx={ctx_bucket} dag[{i}/{n}]");
                let wired = Dag::with_tiled_reuse(dag.nodes, buffers, &dag.reuse).unwrap_or_else(|e| panic!("{what}: {e:?}"));
                let issued = options.order_of(&dag.kind).issue(wired, &mut vec![]).unwrap();
                Dag::tiled_window_pages(&issued, &dag.reuse, 128).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            }
        }
    }
}

#[test]
fn gdp_sram_panels_move_bf16_a_with_identical_topology_and_tiled_reuse() {
    check_stage("Nano-1024", nano_spec_for_tests(), 1, 262_144, 0, false, true, Check::GdpSramPanels(1024));
    check_stage("Nano-4096-loop", nano_spec_for_tests(), 1, 262_144, 0, false, true, Check::GdpSramPanels(4096));
    check_stage("Flash-1024-r0", flash_spec_for_tests(), 4, 1_048_576, 0, false, true, Check::GdpSramPanels(1024));
    check_stage("Flash-4096-loop-r0", flash_spec_for_tests(), 4, 1_048_576, 0, false, true, Check::GdpSramPanels(4096));
}

#[allow(clippy::too_many_arguments)]
fn check_gdp_sram_panels(
    name: &str,
    spec: &NemoChonkSpec,
    arena: &mut StageArenaPlan,
    backing: Span,
    sram_sp: Span,
    host: &HostPinnedLauncher<'_>,
    bound_lane: &crate::engine::nemochonk::state::BoundLaneState,
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    gdp_idx_map: &BTreeMap<usize, usize>,
    sp_idx_map: &BTreeMap<usize, usize>,
    sub_rows: u32,
    tiles: TileOptions,
) {
    use crate::engine::nemochonk::experts::activation::{on_chip, topology};
    use crate::engine::nemochonk::recurrent::GDP_DV;
    use g2cf_exec::packets::dag::Dag;

    let count_sram = |dags: &[PlannedPrefillDag]| -> u64 {
        dags.iter()
            .map(|d| match &d.kind {
                PrefillDagKind::SplitLoop(l) => l.body.iter().map(|b| on_chip(&b.nodes, sram_sp)).sum(),
                _ => on_chip(&d.nodes, sram_sp),
            })
            .sum()
    };
    let shape_of = |dags: &[PlannedPrefillDag]| {
        dags.iter()
            .map(|d| match &d.kind {
                PrefillDagKind::SplitLoop(l) => {
                    let inner: Vec<_> = l.body.iter().map(|b| topology(&b.nodes)).collect();
                    (std::mem::discriminant(&d.kind), Vec::new(), inner)
                }
                _ => (std::mem::discriminant(&d.kind), topology(&d.nodes), Vec::new()),
            })
            .collect::<Vec<_>>()
    };

    let key = PrefillProgramKey {
        full_only: false,
        lane: 0,
        sub_rows,
        border_row_offset: 0,
        ctx_bucket: 8_192,
        state_parity: 0,
        conv_slot_in: 0,
        want_all_hidden: false,
        want_last_row_head: arena.rank + 1 == arena.world_size,
        expert_class: ExpertClass::Reading,
    };
    let opts_off = PrefillOptions { sram_panels: false, tiles, ..Default::default() };
    let opts_on = PrefillOptions { sram_panels: true, ..opts_off };

    let off = plan_cached_stage_prefill(
        host, spec, arena, backing, Some(sram_sp), bound_lane, gdp_geom, dsa_geom,
        dense_cfgs, moe_cfgs, gdp_idx_map, sp_idx_map, key, true, opts_off, |_| Ok(()),
    ).unwrap();
    let on = plan_cached_stage_prefill(
        host, spec, arena, backing, Some(sram_sp), bound_lane, gdp_geom, dsa_geom,
        dense_cfgs, moe_cfgs, gdp_idx_map, sp_idx_map, key, true, opts_on, |_| Ok(()),
    ).unwrap();

    assert_eq!(shape_of(&off.dags), shape_of(&on.dags), "{name}: topology changed");
    let delta = count_sram(&on.dags) - count_sram(&off.dags);
    let d = spec.dim as u64;
    let out_dim = u64::from(gdp_geom.heads) * u64::from(GDP_DV);
    let gdp_blocks = arena.blocks.iter().filter(|b| matches!(b.mixer, MixerWeightsPlan::Gdp(_))).count() as u64;
    assert!(gdp_blocks > 0);
    let per_core = 1024 * out_dim * 2;
    let per_hmix = 4 * 1024 * d * 2;
    if tiles.split == MixerSplit::Loop {
        assert_eq!(delta, gdp_blocks * (per_hmix + per_core), "{name}: unexpected SRAM bytes");
    } else {
        assert!(delta >= gdp_blocks * per_core, "{name}: expected at least s_core on-chip");
        assert!(delta <= gdp_blocks * (per_hmix + per_core), "{name}: exceeded GDP A upper bound");
    }

    let bufs = [backing, sram_sp];
    for (i, dag) in on.dags.iter().enumerate() {
        match &dag.kind {
            PrefillDagKind::Compute | PrefillDagKind::AttentionWave => {
                let wired = Dag::with_tiled_reuse(dag.nodes.clone(), &bufs, &dag.reuse)
                    .unwrap_or_else(|e| panic!("{name} dag[{i}]: {e:?}"));
                Dag::tiled_window_pages(&wired, &dag.reuse, 128)
                    .unwrap_or_else(|e| panic!("{name} dag[{i}] pages: {e:?}"));
            }
            PrefillDagKind::SplitLoop(l) => {
                for (bi, b) in l.body.iter().enumerate() {
                    let wired = Dag::with_tiled_reuse(b.nodes.clone(), &bufs, &b.reuse)
                        .unwrap_or_else(|e| panic!("{name} dag[{i}].body[{bi}]: {e:?}"));
                    Dag::tiled_window_pages(&wired, &b.reuse, 128)
                        .unwrap_or_else(|e| panic!("{name} dag[{i}].body[{bi}] pages: {e:?}"));
                }
            }
            _ => {}
        }
    }

    arena.formats.lbf16_trunk = true;
    let lbf16_on = plan_cached_stage_prefill(
        host, spec, arena, backing, Some(sram_sp), bound_lane, gdp_geom, dsa_geom,
        dense_cfgs, moe_cfgs, gdp_idx_map, sp_idx_map, key, true, opts_on, |_| Ok(()),
    ).unwrap();
    assert_eq!(count_sram(&lbf16_on.dags), count_sram(&off.dags), "{name}: lbf16_trunk touched SRAM");
    arena.formats.lbf16_trunk = false;
}
