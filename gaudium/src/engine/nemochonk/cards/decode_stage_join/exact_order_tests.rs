//! Whole stages with their exact experts inside, issued in time order.

use super::tests::{
    check_issue_order, steps_and_edges, HostPinnedLauncher, StageMaps, STOCK_COMPLETION_DEPTH, STOCK_SHARED_PAGES,
};
use super::*;
use crate::engine::direct_abi::{host_table, Pinned};
use crate::engine::nemochonk::cards::decode_cache::{DecodeProgramKey, ExpertClass, PinnedLauncher, StageDecodeUnit};
use crate::engine::nemochonk::cards::pci::PciAddr;
use crate::engine::nemochonk::cards::placement::{plan_placement, CardBudget, PlacementRequest, SpecPlacementOpts};
use crate::engine::nemochonk::cards::stage_loader::{StageArenaPlan, StageFormats};
use crate::engine::nemochonk::experts::direct_kernels::{HostLauncher, KernelLauncher, DEFS, K};
use crate::engine::nemochonk::experts::weights::DensePrecision;
use crate::engine::nemochonk::experts::wide::joined_bf16_plan;
use crate::engine::nemochonk::recurrent::GdpGeometry;
use crate::engine::nemochonk::sparse::DsaGeometry;
use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
use crate::engine::nemochonk::spec::NemoChonkSpec;
use g2cf_exec::{
    arena::{Arena, Span, SRAM_BYTES},
    packets::dag::{Dag, Node, Operation},
    tpc::{IndexSpace, Launch, Tensor, KERNEL_BYTES},
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Notes which launches write into SRAM, and where, apart from any edge of the plan.
struct Fills<'a> {
    host: &'a HostPinnedLauncher<'a>,
    sram: Span,
    seen: RefCell<BTreeMap<u64, Span>>,
}

impl KernelLauncher for Fills<'_> {
    fn launch(&self, k: K, views: &[(Span, &[u32])], scalars: &[u32], space: IndexSpace) -> Result<Launch, String> {
        let launch = self.host.launch(k, views, scalars, space)?;
        for &(span, _) in views.iter().filter(|(s, _)| s.overlaps(self.sram)) {
            assert!(k == K::Mxfp4DeqSel, "kernel {} works in SRAM", k as usize);
            let node = Node { op: Operation::Tpc(launch.clone()), after: vec![] };
            let old = self.seen.borrow_mut().insert(steps_and_edges(&[node])[0].0, span);
            assert!(old.is_none(), "one unpack has two places in SRAM, or is planned twice");
        }
        Ok(launch)
    }
}

impl PinnedLauncher for Fills<'_> {
    fn launch_pinned(&self, p: &Pinned, tensors: &[Tensor], scalars: &[u32]) -> Result<Launch, String> {
        self.host.launch_pinned(p, tensors, scalars)
    }
}

/// Which unpack each product with weights in SRAM reads, by content. Refuses a list in which an
/// unpack could run before a product that still reads what it overwrites, or after one that needs
/// it, whatever the engines do with the time the edges leave them.
fn bank_readers(nodes: &[Node], fills: &BTreeMap<u64, Span>, sram: Span) -> Result<Vec<(u64, u64)>, String> {
    let names: Vec<u64> = steps_and_edges(nodes).into_iter().map(|(name, _)| name).collect();
    let mut before: Vec<Vec<u64>> = Vec::with_capacity(nodes.len());
    for n in nodes {
        let mut all = vec![0u64; nodes.len().div_ceil(64)];
        for &p in &n.after {
            all.iter_mut().zip(&before[p]).for_each(|(a, b)| *a |= b);
            all[p / 64] |= 1 << (p % 64);
        }
        before.push(all);
    }
    let waits = |late: usize, early: usize| before[late][early / 64] >> (early % 64) & 1 == 1;
    let writes: Vec<(usize, Span)> = (0..nodes.len()).filter_map(|i| Some((i, *fills.get(&names[i])?))).collect();
    for (at, &(i, a)) in writes.iter().enumerate() {
        if let Some((j, _)) = writes[at + 1..].iter().find(|&&(j, b)| a.overlaps(b) && !waits(j, i)) {
            return Err(format!("unpacks {i} and {j} write one bank in any order"));
        }
    }
    let (low, high) = (sram.address(), sram.address() + sram.bytes());
    let mut read = Vec::new();
    for (i, n) in nodes.iter().enumerate() {
        let [a, b, c] = match &n.op {
            Operation::Gemm(g) => g.matrix_spans(),
            Operation::Fp32(g) => g.matrix_spans(),
            Operation::DenseF32(g) => g.matrix_spans(),
            _ => continue,
        };
        let inside = |(at, bytes): (u64, u64)| at < high && low < at + bytes;
        if inside(a) || inside(c) {
            return Err(format!("product {i} has rows in SRAM"));
        }
        if !inside(b) {
            continue;
        }
        let mut from = None;
        for &(w, s) in writes.iter().filter(|(_, s)| b.0 < s.address() + s.bytes() && s.address() < b.0 + b.1) {
            match (waits(i, w), waits(w, i)) {
                // The unpacks of a bank wait for each other, so the last one it waits for is the newest.
                (true, _) => from = Some((w, s)),
                (_, true) => {}
                _ => return Err(format!("product {i} and unpack {w} use one bank in any order")),
            }
        }
        match from {
            Some((w, s)) if s.address() <= b.0 && b.0 + b.1 <= s.address() + s.bytes() => read.push((names[i], names[w])),
            _ => return Err(format!("product {i} reads weights no unpack before it wrote")),
        }
    }
    read.sort_unstable();
    Ok(read)
}

/// `wired` with the unpack at `at` no longer waiting for the products that read its bank.
fn forget_readers(wired: &[Node], at: usize) -> Vec<Node> {
    let mut nodes = wired.to_vec();
    nodes[at].after.retain(|&p| matches!(wired[p].op, Operation::Tpc(_)));
    assert!(nodes[at].after.len() < wired[at].after.len());
    nodes
}

/// Every context bucket up to 1,048,576.
fn every_bucket() -> Vec<u32> {
    (9..=20).map(|k| 1 << k).collect()
}

/// Every stage of `spec` in `formats`, 1 to 4 rows, the context buckets `buckets`, whose last is the context.
fn check_model(name: &str, spec: &NemoChonkSpec, cards: usize, buckets: &[u32], formats: &StageFormats) {
    let max_ctx = *buckets.last().unwrap();
    let budgets = (0..cards)
        .map(|r| CardBudget::from_dram_bytes(PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap(), 96 << 30, false))
        .collect();
    let state = spec.default_state_opts(u64::from(max_ctx), 1);
    let opts = SpecPlacementOpts {
        state,
        max_step_rows: 4,
        tile_rows: 1024,
        prefix_slots: 0,
        include_vision: false,
        include_mtp: true,
        kernel_code_bytes_per_card: 16 << 20,
        border_buffers: 2,
    };
    let placement = plan_placement(&PlacementRequest::from_spec_with_formats(spec, opts, budgets, formats).unwrap()).unwrap();
    assert_eq!(placement.stages.len(), cards);
    let arenas: Vec<_> =
        placement.stages.iter().map(|s| StageArenaPlan::plan_with_formats(spec, &placement, s, state, 1024, 2, 4, formats).unwrap()).collect();
    // (what a load asks of its arena before it takes this order beside an FP8 part)
    assert!(arenas.iter().all(|a| a.mixed_join_measured(spec) == (cards == 1)));
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| loop {
                let job = next.fetch_add(1, Ordering::Relaxed);
                let Some(arena) = arenas.get(job % cards).filter(|_| job < 4 * cards) else { break };
                check_stage(&format!("{name} stage {}", job % cards), spec, arena, job % cards + 1 == cards, (job / cards) as u32 + 1, buckets);
            });
        }
    });
}

fn check_stage(name: &str, spec: &NemoChonkSpec, arena: &StageArenaPlan, last: bool, rows: u32, buckets: &[u32]) {
    let max_ctx = *buckets.last().unwrap();
    let auth = host_table(&DEFS, None).unwrap();
    let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES).unwrap().backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, KERNEL_BYTES).unwrap().backing();
    let backing = Arena::hbm(0x1001_6080_0000_0000, arena.total_hbm_bytes).unwrap().backing();
    let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
    let (data, all) = ([backing, sram], [backing, code, n3_code, sram]);
    let host =
        HostPinnedLauncher { n2: HostLauncher { buffers: &all, code_base: code, auth: &auth }, bufs: &all, n3_code };
    let lane = arena.lane_state.lane_span(arena.state_arena.bind(backing).unwrap(), 0).unwrap();
    let bound = arena.lane_state.bind_lane(lane).unwrap();
    let gdp = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
    let state = spec.default_state_opts(u64::from(max_ctx), 1);
    let dsa = DsaGeometry::from_spec(spec, &spec.dsa, state.kv_format, state.indexer_format).unwrap();
    let maps = StageMaps::of(spec, arena);
    let scales: BTreeMap<_, _> = maps.moe_cfgs.keys().map(|&b| (b, [true; 2])).collect();

    let waves = joined_bf16_plan(maps.moe_cfgs.values().next().unwrap(), rows).unwrap();
    let unpacks = maps.moe_cfgs.len() * waves.total_trains() as usize;
    let mut shown = [0usize; 5];
    for &ctx_bucket in buckets {
        let what = format!("{name} T={rows} ctx={ctx_bucket}");
        let key = DecodeProgramKey {
            lane: 0,
            sub_rows: rows,
            border_row_offset: 0,
            ctx_bucket,
            // Both readouts of the last card take turns.
            want_all_logits: last && ctx_bucket.ilog2() % 2 == 0,
            expert_class: ExpertClass::Writing,
        };
        let launcher = Fills { host: &host, sram, seen: RefCell::default() };
        let plan = plan_unified_stage_writing(
            &launcher, spec, arena, backing, Some(sram), &bound, gdp, dsa, &maps.dense_cfgs, &maps.moe_cfgs,
            &BTreeMap::new(), &maps.gdp_map, &maps.sp_map, key, true, Some(&scales), |_| Ok(()),
        )
        .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert!(plan.expert_words.is_some() && plan.head_chunks.is_empty(), "{what}");
        let fills = launcher.seen.take();
        assert_eq!(fills.len(), unpacks, "{what}");
        // A long stage of one card is cut between blocks where a program would get too many nodes.
        assert!(plan.units.len() <= if last && rows == 4 { 2 } else { 1 }, "{what}: {} programs", plan.units.len());
        shown = [plan.units.len(), 0, 0, 0, 0];
        let (mut seen, mut products) = (0, 0);
        for unit in &plan.units {
            let StageDecodeUnit::Plain(group) = unit else { panic!("{what}: routed experts") };
            let wired = Dag::with_tiled_reuse(group.nodes.clone(), &data, &group.reuse).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            // The same steps, operands and edges, and no read or write in HBM or SRAM that needs another edge.
            let (timed, moved) = check_issue_order(&wired, &data, &group.reuse);
            assert!(moved > 0, "{what}: nothing moved");
            let [listed, issued] =
                [&wired, &timed].map(|n| bank_readers(n, &fills, sram).unwrap_or_else(|e| panic!("{what}: {e}")));
            assert!(listed == issued, "{what}: a product reads another unpack");
            let burst = StageOrder::Bf16Burst.issue(wired.clone()).unwrap();
            let rewired = Dag::with_tiled_reuse(burst.clone(), &data, &group.reuse).unwrap();
            assert!(rewired.iter().zip(&burst).all(|(a, b)| a.after == b.after));
            assert_eq!(bank_readers(&burst, &fills, sram).unwrap(), listed);
            let writers = |n: &[Node]| steps_and_edges(n).into_iter()
                .filter_map(|(name, _)| fills.contains_key(&name).then_some(name)).collect::<Vec<_>>();
            assert_eq!(writers(&wired), writers(&burst));
            let edges = |n: &[Node]| {
                let mut edges = steps_and_edges(n);
                edges.sort_unstable();
                edges
            };
            assert!(edges(&wired) == edges(&burst));
            products += issued.len();
            seen += steps_and_edges(&timed).iter().filter(|(name, _)| fills.contains_key(name)).count();

            let [listed_pages, pages] =
                [&wired, &timed].map(|n| Dag::tiled_window_pages(n, &group.reuse, STOCK_COMPLETION_DEPTH).unwrap());
            assert!(pages < STOCK_SHARED_PAGES / 8, "{what}: {pages} pages");
            for (sum, n) in shown[1..].iter_mut().zip([timed.len(), moved, listed_pages, pages]) {
                *sum += n;
            }

            // Both checks see one lost edge, in either order.
            if ctx_bucket == 512 {
                for list in [&wired, &timed] {
                    let on_product = |n: &Node| n.after.iter().any(|&p| !matches!(list[p].op, Operation::Tpc(_)));
                    let names = steps_and_edges(list);
                    let at = (0..list.len())
                        .find(|&i| fills.contains_key(&names[i].0) && on_product(&list[i]))
                        .expect("a bank is written again");
                    let bad = forget_readers(list, at);
                    assert!(bank_readers(&bad, &fills, sram).is_err(), "{what}");
                    assert!(Dag::with_tiled_reuse(bad, &data, &group.reuse).is_err(), "{what}");
                }
            }
        }
        assert_eq!((seen, products), (unpacks, unpacks * if waves.pair_bytes() > 0 { 1 } else { waves.w_exp as usize }), "{what}");
    }
    let [programs, nodes, moved, listed, timed] = shown;
    eprintln!("BF16 joined, time order: {name} T={rows} ctx={max_ctx}: {programs} programs, {nodes} nodes, {moved} moved, pages {listed} -> {timed}");
}

#[test]
fn joined_exact_experts_of_flash_keep_their_steps_edges_and_banks_in_time_order() {
    check_model("Flash", &flash_spec_for_tests(), 4, &every_bucket(), &StageFormats::BF16);
}

#[test]
fn joined_exact_experts_of_nano_keep_their_steps_edges_and_banks_in_time_order() {
    check_model("Nano", &nano_spec_for_tests(), 1, &every_bucket(), &StageFormats::BF16);
}

/// The FP8 products of a part of the joined program are ordered with the experts: the shortest and the longest
/// bucket and two between them, two with the output layer and two without.
#[test]
fn joined_exact_experts_of_nano_keep_their_steps_edges_and_banks_beside_one_fp8_part() {
    const FP8: DensePrecision = DensePrecision::Fp8;
    for (part, formats) in [
        ("output layer", StageFormats { target_head: FP8, ..StageFormats::BF16 }),
        ("attention", StageFormats { attention_mixers: FP8, ..StageFormats::BF16 }),
        ("latent", StageFormats { moe_latent: FP8, ..StageFormats::BF16 }),
        ("dense", StageFormats { dense: FP8, ..StageFormats::BF16 }),
        ("recurrent", StageFormats { recurrent_mixers: FP8, ..StageFormats::BF16 }),
    ] {
        assert!(formats.joins_beside_fp8(true), "{part}");
        check_model(&format!("Nano, FP8 {part}"), &nano_spec_for_tests(), 1, &[512, 8_192, 65_536, 1 << 20], &formats);
    }
}

/// A planned load of Nano with an FP8 part asks for the new join only with the caches, the slot and the drafter it
/// was compared with. With another cache of the target or of the drafter alone, no drafter or two slots, it keeps
/// its separate programs.
#[test]
fn a_planned_load_joins_beside_an_fp8_part_only_with_the_measured_caches_slot_and_drafter() {
    use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat, StatePlanOpts};
    let spec = nano_spec_for_tests();
    let formats = StageFormats { target_head: DensePrecision::Fp8, ..StageFormats::BF16 };
    let usual = spec.default_state_opts(65_536, 1);
    let fp8 = Some(KvCacheFormat::Fp8Group128F32Scale);
    for (what, state, include_mtp, joined) in [
        ("as measured", usual, true, true),
        ("no drafter", usual, false, false),
        ("FP8 K/V", usual.with_cache_formats(fp8, None), true, false),
        ("FP8 K/V, no drafter", usual.with_cache_formats(fp8, None), false, false),
        ("BF16 index", usual.with_cache_formats(None, Some(IndexerCacheFormat::Bf16)), true, false),
        ("FP8 K/V of the drafter", StatePlanOpts { mtp_kv_format: KvCacheFormat::Fp8Group128F32Scale, ..usual }, true, false),
        ("BF16 index of the drafter", StatePlanOpts { mtp_indexer_format: IndexerCacheFormat::Bf16, ..usual }, true, false),
        ("two slots", spec.default_state_opts(131_072, 2), true, false),
    ] {
        let opts = SpecPlacementOpts {
            state,
            max_step_rows: 4,
            tile_rows: 1024,
            prefix_slots: 0,
            include_vision: false,
            include_mtp,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
        };
        let budget = CardBudget::from_dram_bytes(PciAddr::parse("01:00.0").unwrap(), 96 << 30, false);
        let placement = plan_placement(&PlacementRequest::from_spec_with_formats(&spec, opts, vec![budget], &formats).unwrap()).unwrap();
        let arena = StageArenaPlan::plan_with_formats(&spec, &placement, &placement.stages[0], state, 1024, 2, 4, &formats).unwrap();
        assert_eq!(arena.mtp.is_some(), include_mtp, "{what}");
        let measured = arena.mixed_join_measured(&spec);
        assert_eq!(measured, joined, "{what}");
        let drafting = include_mtp.then_some((arena.world_size, arena.lanes));
        let auto = arena.formats.auto_join(true, drafting, measured).unwrap();
        assert_eq!(auto, joined, "{what}");
        let order = StageOrder::Listed.or_automatic(auto, true, &arena.formats, measured);
        assert_eq!(order, if joined { StageOrder::Bf16Burst } else { StageOrder::Listed }, "{what}");
        assert_eq!(StageOrder::resolve(Some("bf16-burst"), true, &arena.formats, measured).is_ok(), joined, "{what}");
    }
}
