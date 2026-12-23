use super::*;
use crate::engine::qwen4::{
    direct::planner::{RowsPlan, TWO_SLOT_RING},
    tests::spec_35b,
};
use crate::synapse::graph::NodeIoView;
use g2cf_exec::{
    arena::Arena,
    packets::dag::Operation,
};
use std::collections::HashMap;

const MODEL_BASE: u64 = 0x1001_6000_0000_0000;

struct TestSlabs {
    model: Span,
    scratch: Span,
    id_lines: Span,
    storage: Span,
    taps: Option<Span>,
}

fn alloc_slabs(plans: &TwoSlotPlans) -> TestSlabs {
    let total = plans.hbm_bytes().unwrap() + ROUTES + (4 << 20);
    let mut arena = Arena::hbm(MODEL_BASE, total).unwrap();
    let model = arena
        .persistent(plans.layout().bytes(), CACHE_LINE)
        .unwrap();
    let scratch = arena
        .persistent(plans.scratch_bytes, CACHE_LINE)
        .unwrap();
    let id_lines = arena
        .persistent(plans.id_line_bytes, CACHE_LINE)
        .unwrap();
    let storage = arena.persistent(ROUTES, CACHE_LINE).unwrap();
    let taps = plans
        .capture_taps()
        .then(|| arena.persistent(plans.tap_bytes, CACHE_LINE).unwrap());
    TestSlabs {
        model,
        scratch,
        id_lines,
        storage,
        taps,
    }
}

#[test]
fn two_slot_plans_share_layout_weights_and_fail_closed_on_bad_inputs() {
    let spec = spec_35b();
    for bad_rows in [0, 2, 3, 5, 8, 16, 32, 64] {
        assert!(
            RowsPlan::build_two_slot_replay(&spec, bad_rows).is_err(),
            "unexpectedly accepted slot_rows={bad_rows}"
        );
    }
    for bad_ctx in [0, 2048, 4095, 4097, 8192, 16384] {
        assert!(
            RowsPlan::build_two_slot_replay_ctx(&spec, 4, bad_ctx).is_err(),
            "unexpectedly accepted ctx={bad_ctx}"
        );
    }
    let mut fp8_moe = spec.clone();
    fp8_moe.fp8_moe_experts = true;
    assert!(TwoSlotPlans::build(&fp8_moe).is_err());
    let mut fp8_all = spec.clone();
    fp8_all.fp8_weights = true;
    assert!(TwoSlotPlans::build(&fp8_all).is_err());
    let mut lm8 = spec.clone();
    lm8.lm_head = crate::engine::lm_head::LmHeadPrecision::Fp8;
    assert!(TwoSlotPlans::build(&lm8).is_err());
    let mut dense = spec.clone();
    dense.moe_routed = false;
    assert!(TwoSlotPlans::build(&dense).is_err());

    let plain = TwoSlotPlans::build(&spec).unwrap();
    let with_taps = TwoSlotPlans::build_with_taps(&spec, true).unwrap();
    assert_eq!(plain.layout(), with_taps.layout());
    assert_eq!(plain.verify.layout, plain.single.layout);
    assert_eq!(plain.layout().pairs(), 2 * (30 * 5 + 1));
    assert_eq!(plain.verify.rows, 8);
    assert_eq!(plain.single.rows, 2);
    assert_eq!(
        plain.verify.slot_spec().unwrap(),
        crate::engine::qwen4::direct::planner::SlotSpecConfig {
            lanes: 2,
            slot_rows: 4,
            ring: 4,
        }
    );
    assert_eq!(
        plain.single.slot_spec().unwrap(),
        crate::engine::qwen4::direct::planner::SlotSpecConfig {
            lanes: 2,
            slot_rows: 1,
            ring: 4,
        }
    );
    assert_eq!(plain.tap_bytes, 0);
    assert_eq!(with_taps.tap_bytes, 5 * HIDDEN as u64 * 8 * 2);
    assert_eq!(plain.route_bytes, ROUTES);
    assert_eq!(TwoSlotStep::from_slot_rows(1), Some(TwoSlotStep::Single1));
    assert_eq!(TwoSlotStep::from_slot_rows(4), Some(TwoSlotStep::Verify4));
    assert_eq!(TwoSlotStep::from_slot_rows(2), None);
    assert!(plain.reserved_bytes().unwrap() <= super::super::hbm_limit().unwrap());
    assert!(with_taps.reserved_bytes().unwrap() <= super::super::hbm_limit().unwrap());

    // Exact KV footprint: 2 slots * 10 QSA layers * (kcache + vcache + ikcache + ibcache).
    let one_qsa_kv = 256 * 4096 * 2 * 2 * 2 + 128 * 4096 * 2 + 128 * 1024 * 2;
    assert_eq!(plain.layout().kv, 2 * 10 * one_qsa_kv);

    // Reject overlapping, misaligned, undersized, or mismatched tap slabs at bind time.
    let slabs = alloc_slabs(&with_taps);
    assert!(plain
        .bind(TwoSlotStep::Verify4, slabs.model, slabs.scratch, slabs.id_lines, slabs.taps)
        .is_err());
    assert!(with_taps
        .bind(TwoSlotStep::Verify4, slabs.model, slabs.scratch, slabs.id_lines, None)
        .is_err());
    assert!(plain
        .bind(TwoSlotStep::Verify4, slabs.model, slabs.model, slabs.id_lines, None)
        .is_err());
    assert!(plain
        .bind(TwoSlotStep::Verify4, slabs.model, slabs.scratch, slabs.model, None)
        .is_err());
    assert!(plain
        .bind(
            TwoSlotStep::Verify4,
            slabs.model,
            slabs.scratch,
            slabs.id_lines.subspan(0, line_bytes(8) - CACHE_LINE).unwrap(),
            None,
        )
        .is_err());
    assert!(with_taps
        .bind(
            TwoSlotStep::Verify4,
            slabs.model,
            slabs.scratch,
            slabs.id_lines,
            Some(slabs.taps.unwrap().subspan(0, tap_bytes(8) - CACHE_LINE).unwrap()),
        )
        .is_err());
    assert!(with_taps
        .bind(
            TwoSlotStep::Verify4,
            slabs.model,
            slabs.scratch,
            slabs.id_lines,
            Some(slabs.scratch.subspan(0, tap_bytes(8)).unwrap()),
        )
        .is_err());
}

#[test]
fn both_steps_lower_with_real_routed_dispatch_head_outputs_and_optional_taps() {
    let spec = spec_35b();
    for capture_taps in [false, true] {
        let plans = TwoSlotPlans::build_with_taps(&spec, capture_taps).unwrap();
        let slabs = alloc_slabs(&plans);
        for step in [TwoSlotStep::Verify4, TwoSlotStep::Single1] {
            let bound = plans
                .bind(step, slabs.model, slabs.scratch, slabs.id_lines, slabs.taps)
                .unwrap();
            let even = bound.lower(slabs.storage, false).unwrap();
            let odd = bound.lower(slabs.storage, true).unwrap();
            assert_eq!(even.published(), odd.published());
            assert_eq!(even.stock_wds(), odd.stock_wds());
            assert_eq!(even.labels(), odd.labels());
            assert_eq!(edges(&even.sequence.ops), edges(&odd.sequence.ops));

            let s = even.summary();
            assert_eq!(even.step(), step);
            assert_eq!(even.op_count(), s.ops);
            assert_eq!(s.step, step);
            assert_eq!(s.sections, 1, "{step:?} fits in one submission");
            assert_eq!(s.published_layers, LAYERS);
            assert_eq!(s.has_taps, capture_taps);
            assert!(s.max_section_ops <= 4096);
            assert!(s.max_control_deps <= 64);
            let want_routed_wds = LAYERS as u32 * 2 * (8 * step.total_rows() as u32);
            assert_eq!(s.routed_wds, want_routed_wds);
            assert!(u64::from(s.total_route_words) * 4 <= ROUTES);

            // Check real routed CompactTrain dispatch and publisher files.
            let mut routed_trains = 0usize;
            let mut plan_publishers = 0usize;
            let mut logits_gemms = 0usize;
            let mut argmaxes = 0usize;
            let mut accepts = 0usize;
            let mut taps_ops = 0usize;
            for (op, label) in even.sequence.ops.iter().zip(even.labels()) {
                match op {
                    Work::Routed(train, slots) => {
                        routed_trains += 1;
                        assert_eq!(*slots, 8 * step.total_rows() as u32);
                        assert!(label.ends_with("_W12") || label.ends_with("_W3"));
                        let _ = train;
                    }
                    Work::Matrix(Operation::Gemm(g)) if label == "logits_gemm" => {
                        logits_gemms += 1;
                        assert_eq!(g.dimensions(), [step.total_rows() as u32, 2048, VOCAB as u32]);
                        assert_eq!(g.tile_count(), 61);
                    }
                    Work::Kernel(p, args, scalars) => {
                        // Validate ABI and check no output overlaps any other operand.
                        (p.spec.validate)(args, scalars, &p.space)
                            .unwrap_or_else(|e| panic!("{label} ({}): {e}", p.file));
                        let in_count = p
                            .spec
                            .operands
                            .iter()
                            .take_while(|op| matches!(op, Input(_)))
                            .count();
                        for (oi, out) in args.iter().enumerate().skip(in_count) {
                            for (aj, other) in args.iter().enumerate() {
                                assert!(
                                    oi == aj || !out.buffer.overlaps(other.buffer),
                                    "{label} ({}): output {oi} overlaps operand {aj}",
                                    p.file
                                );
                            }
                        }
                        if matches!(p.file, rows::PLAN | rows::PLAN8) {
                            plan_publishers += 1;
                            assert_eq!(
                                p.file == rows::PLAN8,
                                step == TwoSlotStep::Verify4
                            );
                        }
                        if p.file == "ga_argmax_gaudi2.o" {
                            argmaxes += 1;
                            assert!(label == "s0_argmax" || label == "s1_argmax");
                            assert_eq!(args[0].size[0], VOCAB as u32);
                            assert_eq!(args[0].size[1], step.slot_rows() as u32);
                            assert_eq!(args[1].size[0], 1);
                            assert_eq!(args[1].size[1], step.slot_rows() as u32);
                        }
                        if p.file == "accept_t_gaudi2.o" {
                            accepts += 1;
                            assert!(label == "s0_accept" || label == "s1_accept");
                            assert_eq!(args[0].size[0], step.slot_rows() as u32);
                        }
                        if p.file == TAPS_FILE {
                            taps_ops += 1;
                            assert_eq!(label, "df_taps");
                            assert_eq!(scalars, &[step.total_rows() as u32]);
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(routed_trains, 2 * LAYERS);
            assert_eq!(
                plan_publishers,
                if step == TwoSlotStep::Verify4 {
                    2 * LAYERS
                } else {
                    LAYERS
                }
            );
            assert_eq!(logits_gemms, 1);
            assert_eq!(argmaxes, 2);
            assert_eq!(accepts, 2);
            assert_eq!(taps_ops, usize::from(capture_taps));

            // Head logits split cleanly into two cache-aligned per-slot columns.
            let logits_all = bound.tensor("logits", false).unwrap();
            let col_bytes = 2 * VOCAB as u64 * step.slot_rows();
            assert_eq!(col_bytes % CACHE_LINE, 0);
            for slot in 0..LANES {
                let out = bound.slot_outputs(slot, false).unwrap();
                assert_eq!(
                    out.logits,
                    logits_all
                        .subspan(slot as u64 * col_bytes, col_bytes)
                        .unwrap()
                );
                assert_eq!(out.tokens.bytes(), 4 * step.slot_rows());
                assert_eq!(out.emitted.bytes(), 4 * step.slot_rows());
                assert_eq!(out.a_out.bytes(), 4);
                assert_eq!(out.cursor_out.bytes(), 4);
                assert_eq!(out.fix_out.bytes(), 8);
            }

            // Reject overlapping compact route storage on lower().
            assert!(bound.lower(slabs.model.subspan(0, ROUTES).unwrap(), false).is_err());

            // Negative ABI checks on every distinct kernel object lowered in this step.
            let mut tested_files = BTreeSet::new();
            for (op, label) in even.sequence.ops.iter().zip(even.labels()) {
                let Work::Kernel(p, args, scalars) = op else {
                    continue;
                };
                if !tested_files.insert(p.file) {
                    continue;
                }
                let check = p.spec.validate;
                check(args, scalars, &p.space)
                    .unwrap_or_else(|e| panic!("negative-abi base {label}: {e}"));
                assert!(check(&args[1..], scalars, &p.space).is_err(), "{label} arity");
                for i in 0..args.len() {
                    let mut bad = args.clone();
                    bad[i].size[0] += 1;
                    assert!(check(&bad, scalars, &p.space).is_err(), "{label} size[{i}]");
                    bad[i] = args[i];
                    bad[i].stride[0] += 1;
                    assert!(check(&bad, scalars, &p.space).is_err(), "{label} stride[{i}]");
                }
                for i in 0..scalars.len() {
                    let mut bad = scalars.clone();
                    bad[i] ^= 1;
                    // Route publisher offset scalar stays valid across 0..32 when paired
                    // with a matching descriptor length; mutating it without changing
                    // args[2].size[0] must still fail.
                    assert!(check(args, &bad, &p.space).is_err(), "{label} scalar[{i}]");
                }
                let mut bad_space = p.space;
                bad_space.grid[0] += 1;
                assert!(check(args, scalars, &bad_space).is_err(), "{label} grid");
            }
            assert_eq!(tested_files, s.kernel_files);
            eprintln!(
                "TWO_SLOT step={step:?} taps={capture_taps} ops={} sections={} stock_wds={} routed_wds={} route_words={} max_deps={} kernels={} model_bytes={} kv={} recurrent={} step_io={} scratch={} peak={} gathers={} hbm={} reserved={}",
                s.ops,
                s.sections,
                s.stock_wds,
                s.routed_wds,
                s.total_route_words,
                s.max_control_deps,
                s.kernel_files.len(),
                plans.layout().bytes(),
                plans.layout().kv,
                plans.layout().recurrent,
                plans.layout().step_io,
                bound.plan().scratch_bytes,
                bound.plan().peak_bytes,
                bound.plan().gather_bytes,
                plans.hbm_bytes().unwrap(),
                plans.reserved_bytes().unwrap(),
            );
        }
    }
}

#[test]
fn slot_zero_and_slot_one_views_and_reset_spans_are_strictly_disjoint() {
    let spec = spec_35b();
    let plans = TwoSlotPlans::build_with_taps(&spec, true).unwrap();
    let slabs = alloc_slabs(&plans);
    for step in [TwoSlotStep::Verify4, TwoSlotStep::Single1] {
        let bound = plans
            .bind(step, slabs.model, slabs.scratch, slabs.id_lines, slabs.taps)
            .unwrap();
        let w = step.slot_rows();
        for parity in [false, true] {
            let mut slot_spans: [Vec<(String, Span)>; LANES] = [Vec::new(), Vec::new()];
            // Collect every s0_* / s1_* tensor referenced in the real graph.
            let mut seen = BTreeSet::new();
            for node in bound.plan().graph.node_io_views() {
                for t in node.inputs.iter().chain(&node.outputs) {
                    if let Some((slot, _)) = crate::core::lanes::slot_bound(t.name) {
                        if seen.insert(t.name) {
                            let s = bound.tensor(t.name, parity).unwrap();
                            assert_eq!(s.address() % CACHE_LINE, 0, "{} unaligned", t.name);
                            slot_spans[slot].push((t.name.to_owned(), s));
                        }
                    }
                }
            }
            // Add typed slot inputs, outputs, tap sources, captured taps, and reset spans.
            for slot in 0..LANES {
                let inp = bound.slot_inputs(slot, parity).unwrap();
                assert_eq!(inp.id_lines.len(), w as usize);
                slot_spans[slot].push(("ple_emb".into(), inp.ple_emb));
                for (r, &line) in inp.id_lines.iter().enumerate() {
                    slot_spans[slot].push((format!("id_line_{r}"), line));
                }
                for (i, &src) in bound.slot_tap_sources(slot).unwrap().iter().enumerate() {
                    assert_eq!(src.address() % CACHE_LINE, 0);
                    slot_spans[slot].push((format!("tap_src_{i}"), src));
                }
                let captured = bound.slot_taps(slot).unwrap().unwrap();
                for (i, &dst) in captured.iter().enumerate() {
                    assert_eq!(dst.address() % CACHE_LINE, 0);
                    assert_eq!(dst.bytes(), TAP_ROW_BYTES * w);
                    slot_spans[slot].push((format!("tap_dst_{i}"), dst));
                }
                let resets = bound.slot_reset_spans(slot, parity).unwrap();
                assert_eq!(resets.len(), 40 + 30 * 5 + 1);
                for (i, &rspan) in resets.iter().enumerate() {
                    assert_eq!(rspan.address() % CACHE_LINE, 0);
                    // Reset spans must never touch weights or shared tables.
                    assert!(
                        rspan.address() >= slabs.model.address() + plans.layout().weights,
                        "reset span {i} overlaps weights"
                    );
                    slot_spans[slot].push((format!("reset_{i}"), rspan));
                }
            }
            for (n0, s0) in &slot_spans[0] {
                for (n1, s1) in &slot_spans[1] {
                    assert!(
                        !s0.overlaps(*s1),
                        "cross-slot overlap in {step:?} parity={parity}: s0:{n0} ({s0:?}) vs s1:{n1} ({s1:?})"
                    );
                }
            }
        }
    }
}

#[test]
fn parity_flip_cross_width_and_k0_handoff_endpoints_match_exactly() {
    let spec = spec_35b();
    let plans = TwoSlotPlans::build(&spec).unwrap();
    let slabs = alloc_slabs(&plans);
    let b_verify = plans
        .bind(TwoSlotStep::Verify4, slabs.model, slabs.scratch, slabs.id_lines, None)
        .unwrap();
    let b_single = plans
        .bind(TwoSlotStep::Single1, slabs.model, slabs.scratch, slabs.id_lines, None)
        .unwrap();
    let both = [&b_single, &b_verify];

    for reader in both {
        for writer in both {
            let w_rows = writer.step().slot_rows();
            let written: BTreeMap<_, _> = writer
                .plan()
                .graph
                .node_io_views()
                .into_iter()
                .map(|n| (n.name, n))
                .collect();
            let mut checked_pairs = 0usize;
            for r in reader.plan().graph.node_io_views() {
                let Some((slot, _)) = crate::core::lanes::slot_bound(r.name) else {
                    continue;
                };
                assert!(slot < LANES);
                let w = &written[r.name];
                assert_eq!(r.guid, w.guid);
                let links: &[(usize, usize)] = match r.guid {
                    "gaudium_gdn_prep" => &[(2, 4)],
                    "gaudium_gdn_f32r" => &[(0, 1), (7, 2)],
                    "gaudium_ple_conv" => &[(3, 1)],
                    _ => &[],
                };
                for parity in [false, true] {
                    for &(i, o) in links {
                        let read = reader.tensor(r.inputs[i].name, parity).unwrap();
                        let wrote = writer.tensor(w.outputs[o].name, !parity).unwrap();
                        assert_eq!(read.address(), wrote.address(), "{}", r.name);
                        let whole = r.guid == "gaudium_gdn_f32r" && i == 0;
                        let expected_bytes = if whole {
                            read.bytes()
                        } else {
                            read.bytes() / TWO_SLOT_RING * w_rows
                        };
                        assert_eq!(wrote.bytes(), expected_bytes, "{}", r.name);
                        let same_parity_out = reader.tensor(r.outputs[o].name, parity).unwrap();
                        assert!(!read.overlaps(same_parity_out), "{}", r.name);
                        checked_pairs += 1;
                    }
                    if r.guid == "gaudium_gdn_f32r" {
                        for (ring, live) in [(6, 2), (8, 4)] {
                            let read = reader.tensor(r.inputs[ring].name, parity).unwrap();
                            let wrote = writer.tensor(w.inputs[live].name, !parity).unwrap();
                            assert_eq!(read.address(), wrote.address(), "{}", r.name);
                            assert_eq!(wrote.bytes(), read.bytes() / TWO_SLOT_RING * w_rows);
                            assert!(!read.overlaps(
                                reader.tensor(r.inputs[live].name, parity).unwrap()
                            ));
                            checked_pairs += 1;
                        }
                    }
                }
            }
            assert_eq!(checked_pairs, 2 * LANES * (30 * 5 + 1));
        }

        // Plain K=0 state handoff writes row 0 of each slot's replay state pair at `!parity`.
        for slot in 0..LANES {
            let pfx = format!("s{slot}_");
            for parity in [false, true] {
                for l in 0..LAYERS {
                    if (l + 1) % 4 == 0 {
                        for cache in ["kcache", "vcache", "ikcache", "ibcache"] {
                            let name = format!("L{l}_{cache}");
                            assert_eq!(
                                reader.plain_handoff(slot, &name, parity).unwrap(),
                                reader.tensor(&format!("{pfx}{name}"), parity).unwrap()
                            );
                        }
                    } else {
                        let s_in = reader.tensor(&format!("{pfx}L{l}_S_in"), parity).unwrap();
                        let s_plain = reader
                            .plain_handoff(slot, &format!("L{l}_S_out"), !parity)
                            .unwrap();
                        assert_eq!(s_in, s_plain);

                        let cs_in = reader.tensor(&format!("{pfx}L{l}_cs_in"), parity).unwrap();
                        let cs_plain = reader
                            .plain_handoff(slot, &format!("L{l}_cs_out"), !parity)
                            .unwrap();
                        assert_eq!(cs_in.address(), cs_plain.address());
                        assert_eq!(cs_in.bytes(), cs_plain.bytes() * TWO_SLOT_RING);
                    }
                }
                let ps_in = reader.tensor(&format!("{pfx}L1_ps_in"), parity).unwrap();
                let ps_plain = reader.plain_handoff(slot, "L1_ps_out", !parity).unwrap();
                assert_eq!(ps_in.address(), ps_plain.address());
                assert_eq!(ps_in.bytes(), ps_plain.bytes() * TWO_SLOT_RING);
            }
            // Reject non-handoff plain names and out-of-range slots.
            assert!(reader.plain_handoff(slot, "ids", false).is_err());
            assert!(reader.plain_handoff(slot, "tokens", false).is_err());
        }
        assert!(reader.plain_handoff(2, "L0_S_out", false).is_err());
    }
}

// ============================================================================
// Exact two-lane bound-operand stateful replay value model (zero-compromise
// verification across independent cursors, parities, accept counts, width
// switches, K=0 handoffs, and mid-stream single-lane reset).
// ============================================================================

type Memory = HashMap<(u64, u64), u64>;

fn mix(a: u64, b: u64) -> u64 {
    (a.rotate_left(17) ^ b)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(0x2545_f491_4f6c_dd1d)
}
fn conv(history: u64, x: u64) -> u64 {
    mix(history, x)
}
fn key(history: u64) -> u64 {
    mix(history, 1)
}
fn decay(x: u64) -> u64 {
    mix(x, 2)
}
fn delta(s: u64, k: u64, x: u64) -> u64 {
    mix(mix(s, k), x)
}
fn update(s: u64, k: u64, d: u64, g: u64) -> u64 {
    mix(mix(mix(s, g), k), d)
}
fn attend(seen: &[u64]) -> u64 {
    seen.iter().fold(5, |acc, &v| mix(acc, v))
}
fn read_mem(m: &Memory, at: Span, row: u64) -> u64 {
    *m.get(&(at.address(), row))
        .unwrap_or(&mix(at.address(), row ^ 0xdead_beef))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Ple,
    Prep,
    Gate,
    Recurrence,
    Attention,
}

fn slot_stages<'a>(plan: &'a RowsPlan, slot: usize) -> Vec<(Stage, NodeIoView<'a>)> {
    plan.graph
        .node_io_views()
        .into_iter()
        .filter_map(|n| {
            let (s, _) = crate::core::lanes::slot_bound(n.name)?;
            if s != slot {
                return None;
            }
            let stage = match n.guid {
                "gaudium_ple_conv" => Stage::Ple,
                "gaudium_gdn_prep" => Stage::Prep,
                "gaudium_gdn_gate" => Stage::Gate,
                "gaudium_gdn_f32r" => Stage::Recurrence,
                "gaudium_attn_prep" => Stage::Attention,
                _ => return None,
            };
            Some((stage, n))
        })
        .collect()
}

struct LaneRef {
    order: Vec<Stage>,
    state: Vec<u64>,
    caches: Vec<Vec<u64>>,
    out: Vec<u64>,
}

impl LaneRef {
    fn new(order: &[Stage], salt: u64) -> Self {
        Self {
            state: (0..order.len() as u64).map(|i| mix(i, salt)).collect(),
            caches: vec![vec![]; order.len()],
            order: order.to_vec(),
            out: vec![],
        }
    }

    fn zeroed(order: &[Stage]) -> Self {
        Self {
            state: vec![0; order.len()],
            caches: vec![vec![]; order.len()],
            order: order.to_vec(),
            out: vec![],
        }
    }

    fn token(&mut self, x: u64) {
        let pos = self.out.len() as u64;
        let (mut h, mut k, mut g) = (x, 0, 0);
        for (i, &stage) in self.order.iter().enumerate() {
            let s = &mut self.state[i];
            match stage {
                Stage::Ple => {
                    *s = conv(*s, h);
                    h = mix(*s, h);
                }
                Stage::Prep => {
                    *s = conv(*s, h);
                    k = key(*s);
                }
                Stage::Gate => g = decay(h),
                Stage::Recurrence => {
                    let d = delta(*s, k, h);
                    *s = update(*s, k, d, g);
                    h = mix(*s, h);
                }
                Stage::Attention => {
                    self.caches[i].push(mix(h, pos));
                    h = mix(h, attend(&self.caches[i]));
                }
            }
        }
        self.out.push(h);
    }
}

struct BoundStepSim {
    slot_rows: u64,
    slot_nodes: [Vec<(Stage, [(Vec<Span>, Vec<Span>); 2])>; LANES],
}

impl BoundStepSim {
    fn new(b: &TwoSlotBindings<'_>) -> Self {
        let slot_nodes = std::array::from_fn(|slot| {
            slot_stages(b.plan(), slot)
                .into_iter()
                .map(|(stage, node)| {
                    let at = [false, true].map(|parity| {
                        let ins = node
                            .inputs
                            .iter()
                            .map(|t| b.tensor(t.name, parity).unwrap())
                            .collect();
                        let outs = node
                            .outputs
                            .iter()
                            .map(|t| b.tensor(t.name, parity).unwrap())
                            .collect();
                        (ins, outs)
                    });
                    (stage, at)
                })
                .collect()
        });
        Self {
            slot_rows: b.step().slot_rows(),
            slot_nodes,
        }
    }

    fn launch(&self, parity: bool, m: &mut Memory, ids: [&[u64]; LANES]) -> [Vec<u64>; LANES] {
        let rows = self.slot_rows;
        std::array::from_fn(|slot| {
            assert_eq!(ids[slot].len() as u64, rows);
            let mut h = ids[slot].to_vec();
            for (stage, at) in &self.slot_nodes[slot] {
                let (input, output) = &at[usize::from(parity)];
                match stage {
                    Stage::Ple => {
                        let sl = read_mem(m, input[5], 0);
                        assert!(sl < TWO_SLOT_RING);
                        let mut s = read_mem(m, input[3], sl);
                        for (t, h) in h.iter_mut().enumerate() {
                            s = conv(s, *h);
                            m.insert((output[1].address(), t as u64), s);
                            *h = mix(s, *h);
                        }
                    }
                    Stage::Prep => {
                        let sl = read_mem(m, input[4], 0);
                        assert!(sl < TWO_SLOT_RING);
                        let mut s = read_mem(m, input[2], sl);
                        for (t, &h) in h.iter().enumerate() {
                            s = conv(s, h);
                            m.insert((output[1].address(), t as u64), key(s));
                            m.insert((output[4].address(), t as u64), s);
                        }
                    }
                    Stage::Gate => {
                        for (t, &h) in h.iter().enumerate() {
                            m.insert((output[0].address(), t as u64), decay(h));
                        }
                    }
                    Stage::Recurrence => {
                        let sl = read_mem(m, input[9], 0);
                        let cur = read_mem(m, input[10], 0);
                        let first = read_mem(m, input[11], 0);
                        let replayed = if cur == first { 0 } else { sl + 1 };
                        assert!(replayed <= TWO_SLOT_RING);
                        let mut s = read_mem(m, input[0], 0);
                        for r in 0..replayed {
                            let k = read_mem(m, input[6], r);
                            let d = read_mem(m, input[7], r);
                            let g = read_mem(m, input[8], r);
                            s = update(s, k, d, g);
                        }
                        m.insert((output[1].address(), 0), s);
                        for (t, h) in h.iter_mut().enumerate() {
                            let k = read_mem(m, input[2], t as u64);
                            let g = read_mem(m, input[4], t as u64);
                            let d = delta(s, k, *h);
                            s = update(s, k, d, g);
                            m.insert((output[2].address(), t as u64), d);
                            *h = mix(s, *h);
                        }
                    }
                    Stage::Attention => {
                        let cur = read_mem(m, input[7], 0);
                        assert!(cur + rows <= MAX_CTX);
                        let cache = output[1].address();
                        for (t, &h) in h.iter().enumerate() {
                            let pos = cur + t as u64;
                            m.insert((cache, pos), mix(h, pos));
                        }
                        let mut seen: Vec<_> = (0..cur).map(|p| m[&(cache, p)]).collect();
                        for (t, h) in h.iter_mut().enumerate() {
                            seen.push(m[&(cache, cur + t as u64)]);
                            *h = mix(*h, attend(&seen));
                        }
                    }
                }
            }
            h
        })
    }
}

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *seed >> 33
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FaultMode {
    None,
    WrongParity,
    SwapSlotAIn,
    StaleAInLane1,
    NoReplayLane0,
}

fn seed_plain_handoff(
    b: &TwoSlotBindings<'_>,
    slot: usize,
    ref_lane: &LaneRef,
    write_parity: bool,
    m: &mut Memory,
) {
    for (i, (stage, node)) in slot_stages(b.plan(), slot).into_iter().enumerate() {
        match stage {
            Stage::Ple | Stage::Prep | Stage::Recurrence => {
                let in_idx = match stage {
                    Stage::Ple => 3,
                    Stage::Prep => 2,
                    Stage::Recurrence => 0,
                    _ => unreachable!(),
                };
                let rest = crate::core::lanes::slot_bound(node.inputs[in_idx].name)
                    .unwrap()
                    .1;
                let out_name = format!("{}_out", rest.strip_suffix("_in").unwrap());
                let dst = b.plain_handoff(slot, &out_name, write_parity).unwrap();
                m.insert((dst.address(), 0), ref_lane.state[i]);
            }
            Stage::Attention => {
                let cache = b.tensor(node.outputs[1].name, false).unwrap().address();
                for (pos, &val) in ref_lane.caches[i].iter().enumerate() {
                    m.insert((cache, pos as u64), val);
                }
            }
            Stage::Gate => {}
        }
    }
}

fn zero_slot_state(b: &TwoSlotBindings<'_>, slot: usize, parity: bool, m: &mut Memory) {
    for (stage, node) in slot_stages(b.plan(), slot) {
        match stage {
            Stage::Ple => {
                let s = b.tensor(node.inputs[3].name, parity).unwrap();
                for r in 0..TWO_SLOT_RING {
                    m.insert((s.address(), r), 0);
                }
            }
            Stage::Prep => {
                let s = b.tensor(node.inputs[2].name, parity).unwrap();
                for r in 0..TWO_SLOT_RING {
                    m.insert((s.address(), r), 0);
                }
            }
            Stage::Recurrence => {
                let s = b.tensor(node.inputs[0].name, parity).unwrap();
                m.insert((s.address(), 0), 0);
            }
            Stage::Attention => {
                let cache = b.tensor(node.outputs[1].name, false).unwrap().address();
                m.retain(|&(addr, _), _| addr != cache);
            }
            Stage::Gate => {}
        }
    }
}

fn run_two_lane_sim(
    b_single: &TwoSlotBindings<'_>,
    b_verify: &TwoSlotBindings<'_>,
    sim_single: &BoundStepSim,
    sim_verify: &BoundStepSim,
    fault: FaultMode,
    mut seed: u64,
) -> Option<(usize, usize)> {
    let order0: Vec<Stage> = slot_stages(b_verify.plan(), 0)
        .into_iter()
        .map(|(s, _)| s)
        .collect();
    let order1: Vec<Stage> = slot_stages(b_verify.plan(), 1)
        .into_iter()
        .map(|(s, _)| s)
        .collect();
    assert_eq!(order0, order1);

    let tokens0: Vec<u64> = (0..180).map(|i| mix(i, 101)).collect();
    let tokens1_a: Vec<u64> = (0..180).map(|i| mix(i, 211)).collect();
    let tokens1_b: Vec<u64> = (0..180).map(|i| mix(i, 307)).collect();

    // Independent K=0 plain handoff cursors: slot 0 at prompt 9, slot 1 at prompt 14.
    let prompt0 = 9usize;
    let prompt1 = 14usize;
    let mut ref0 = LaneRef::new(&order0, 7);
    let mut ref1 = LaneRef::new(&order1, 13);
    for &x in &tokens0[..prompt0] {
        ref0.token(x);
    }
    for &x in &tokens1_a[..prompt1] {
        ref1.token(x);
    }

    let mut m = Memory::new();
    let mut state = TwoSlotState::new();
    // Both lanes hand off plain K=0 state to `!state.odd()` so first replay reads `state.odd()`.
    seed_plain_handoff(b_verify, 0, &ref0, !state.odd(), &mut m);
    seed_plain_handoff(b_verify, 1, &ref1, !state.odd(), &mut m);
    state.admit_k0_handoff(0, prompt0).unwrap();
    state.admit_k0_handoff(1, prompt1).unwrap();

    for &x in &tokens0[prompt0..] {
        ref0.token(x);
    }
    for &x in &tokens1_a[prompt1..] {
        ref1.token(x);
    }
    let mut active_tokens1 = &tokens1_a;
    let mut reset_done = false;

    for step_idx in 0..42usize {
        // Mid-stream independent lane-1 reset & fresh admission (cursor=0) while lane 0 continues.
        if step_idx == 18 && !reset_done && fault == FaultMode::None {
            zero_slot_state(b_verify, 1, state.odd(), &mut m);
            state.admit_fresh(1).unwrap();
            ref1 = LaneRef::zeroed(&order1);
            for &x in &tokens1_b {
                ref1.token(x);
            }
            active_tokens1 = &tokens1_b;
            reset_done = true;
        }

        // Mix Verify4 ([4, 4]) and Single1 ([1, 1]) arbitrarily, including forced endpoint pairs.
        let use_single = match step_idx {
            3 | 11 | 19 | 27 | 35 => true,
            _ => lcg(&mut seed) % 4 == 0,
        };
        let step = if use_single {
            TwoSlotStep::Single1
        } else {
            TwoSlotStep::Verify4
        };
        let (b, sim) = match step {
            TwoSlotStep::Single1 => (b_single, sim_single),
            TwoSlotStep::Verify4 => (b_verify, sim_verify),
        };
        let w = step.slot_rows() as usize;

        // Exercise every accepted-slot endpoint (1 and 4, asymmetric pairs, and random 1..=w).
        let (acc0, acc1) = if w == 1 {
            (1, 1)
        } else {
            match step_idx {
                0 => (4, 1),
                1 => (1, 4),
                2 => (4, 4),
                4 => (1, 1),
                _ => (
                    (lcg(&mut seed) as usize % w) + 1,
                    (lcg(&mut seed) as usize % w) + 1,
                ),
            }
        };

        let s0 = *state.slot(0).unwrap();
        let s1 = *state.slot(1).unwrap();
        let rows0: Vec<u64> = (0..w)
            .map(|r| tokens0[s0.cursor + r] ^ u64::from(r >= acc0))
            .collect();
        let rows1: Vec<u64> = (0..w)
            .map(|r| active_tokens1[s1.cursor + r] ^ u64::from(r >= acc1))
            .collect();

        let inp0 = b.slot_inputs(0, state.odd()).unwrap();
        let inp1 = b.slot_inputs(1, state.odd()).unwrap();
        m.insert((inp0.cursor.address(), 0), s0.cursor as u64);
        m.insert((inp1.cursor.address(), 0), s1.cursor as u64);
        let (a0, a1) = match fault {
            FaultMode::SwapSlotAIn => (s1.a_in, s0.a_in),
            FaultMode::StaleAInLane1 => (s0.a_in, 0),
            _ => (s0.a_in, s1.a_in),
        };
        m.insert((inp0.a_in.address(), 0), a0 as u64);
        m.insert((inp1.a_in.address(), 0), a1 as u64);
        let rp0 = if fault == FaultMode::NoReplayLane0 {
            s0.cursor
        } else {
            s0.rp_first
        };
        m.insert((inp0.rp_first.address(), 0), rp0 as u64);
        m.insert((inp1.rp_first.address(), 0), s1.rp_first as u64);

        let launch_parity = if fault == FaultMode::WrongParity {
            !state.odd()
        } else {
            state.odd()
        };
        let outs = sim.launch(launch_parity, &mut m, [&rows0, &rows1]);
        for r in 0..acc0 {
            if outs[0][r] != ref0.out[s0.cursor + r] {
                return Some((0, s0.cursor + r));
            }
        }
        for r in 0..acc1 {
            if outs[1][r] != ref1.out[s1.cursor + r] {
                return Some((1, s1.cursor + r));
            }
        }
        state.advance(step, [Some(acc0), Some(acc1)]).unwrap();
    }
    None
}

#[test]
fn independent_two_lane_stateful_replay_matches_one_token_reference_and_catches_faults() {
    let spec = spec_35b();
    let plans = TwoSlotPlans::build(&spec).unwrap();
    let slabs = alloc_slabs(&plans);
    let b_single = plans
        .bind(TwoSlotStep::Single1, slabs.model, slabs.scratch, slabs.id_lines, None)
        .unwrap();
    let b_verify = plans
        .bind(TwoSlotStep::Verify4, slabs.model, slabs.scratch, slabs.id_lines, None)
        .unwrap();
    let sim_single = BoundStepSim::new(&b_single);
    let sim_verify = BoundStepSim::new(&b_verify);

    for seed in 0..12u64 {
        assert_eq!(
            run_two_lane_sim(&b_single, &b_verify, &sim_single, &sim_verify, FaultMode::None, seed),
            None,
            "seed {seed} diverged from independent 1-token references"
        );
    }
    for fault in [
        FaultMode::WrongParity,
        FaultMode::SwapSlotAIn,
        FaultMode::StaleAInLane1,
        FaultMode::NoReplayLane0,
    ] {
        assert!(
            run_two_lane_sim(&b_single, &b_verify, &sim_single, &sim_verify, fault, 1).is_some(),
            "fault {fault:?} went undetected"
        );
    }
}

#[test]
fn per_slot_k0_inside_verify4_and_exact_4096_tail_via_single1_match_reference() {
    let spec = spec_35b();
    let plans = TwoSlotPlans::build(&spec).unwrap();
    let slabs = alloc_slabs(&plans);
    let b_single = plans
        .bind(TwoSlotStep::Single1, slabs.model, slabs.scratch, slabs.id_lines, None)
        .unwrap();
    let b_verify = plans
        .bind(TwoSlotStep::Verify4, slabs.model, slabs.scratch, slabs.id_lines, None)
        .unwrap();
    let sim_single = BoundStepSim::new(&b_single);
    let sim_verify = BoundStepSim::new(&b_verify);

    let order: Vec<Stage> = slot_stages(b_verify.plan(), 0)
        .into_iter()
        .map(|(s, _)| s)
        .collect();

    // Lane 0 hands off at cursor 4086 (approaching the 4096 context ceiling);
    // Lane 1 hands off at cursor 12 and runs per-slot K=0 (accept=1) inside Verify4
    // while lane 0 accepts 3, then 4 -> lands at 4093 -> exact Single1 tail to 4096.
    let prompt0 = 4086usize;
    let prompt1 = 12usize;
    let mut ref0 = LaneRef::new(&order, 19);
    let mut ref1 = LaneRef::new(&order, 23);
    let tokens0: Vec<u64> = (0..4096).map(|i| mix(i, 401)).collect();
    let tokens1: Vec<u64> = (0..64).map(|i| mix(i, 503)).collect();

    // Seed pre-4086 KV cache directly and compute exact recurrent states for prompt prefixes.
    for &x in &tokens0[..prompt0] {
        // Fast-forward attention caches with exact mix(h, pos) via token(); 4086 * 10 = 40K entries.
        let pos = ref0.out.len() as u64;
        let (mut h, mut k, mut g) = (x, 0, 0);
        for (i, &stage) in ref0.order.iter().enumerate() {
            let s = &mut ref0.state[i];
            match stage {
                Stage::Ple => {
                    *s = conv(*s, h);
                    h = mix(*s, h);
                }
                Stage::Prep => {
                    *s = conv(*s, h);
                    k = key(*s);
                }
                Stage::Gate => g = decay(h),
                Stage::Recurrence => {
                    let d = delta(*s, k, h);
                    *s = update(*s, k, d, g);
                    h = mix(*s, h);
                }
                Stage::Attention => {
                    let kv = mix(h, pos);
                    ref0.caches[i].push(kv);
                    // Only the final 16 positions' outputs are compared, so keep the exact cache.
                    h = mix(h, kv);
                }
            }
        }
        ref0.out.push(h);
    }
    for &x in &tokens1[..prompt1] {
        ref1.token(x);
    }

    let mut m = Memory::new();
    let mut state = TwoSlotState::new();
    seed_plain_handoff(&b_verify, 0, &ref0, !state.odd(), &mut m);
    seed_plain_handoff(&b_verify, 1, &ref1, !state.odd(), &mut m);
    state.admit_k0_handoff(0, prompt0).unwrap();
    state.admit_k0_handoff(1, prompt1).unwrap();

    // Compute exact full-attention reference outputs for the live tail steps.
    for &x in &tokens0[prompt0..4096] {
        ref0.token(x);
    }
    for &x in &tokens1[prompt1..32] {
        ref1.token(x);
    }

    // Step 1: Verify4 -> lane 0 accepts 3 (4086 -> 4089), lane 1 K=0 accepts 1 (12 -> 13).
    // Step 2: Verify4 -> lane 0 accepts 4 (4089 -> 4093), lane 1 K=0 accepts 1 (13 -> 14).
    // Steps 3..5: Verify4 now exceeds 4096 on lane 0 -> select_step chooses Single1 for 4093->4096!
    let schedule = [
        (TwoSlotStep::Verify4, 3usize, 1usize),
        (TwoSlotStep::Verify4, 4usize, 1usize),
        (TwoSlotStep::Single1, 1usize, 1usize),
        (TwoSlotStep::Single1, 1usize, 1usize),
        (TwoSlotStep::Single1, 1usize, 1usize),
    ];
    for (want_step, acc0, acc1) in schedule {
        assert_eq!(state.select_step([true, false]).unwrap(), want_step);
        let (b, sim) = match want_step {
            TwoSlotStep::Single1 => (&b_single, &sim_single),
            TwoSlotStep::Verify4 => (&b_verify, &sim_verify),
        };
        let w = want_step.slot_rows() as usize;
        let s0 = *state.slot(0).unwrap();
        let s1 = *state.slot(1).unwrap();
        let rows0: Vec<u64> = (0..w)
            .map(|r| tokens0[s0.cursor + r] ^ u64::from(r >= acc0))
            .collect();
        // Lane 1 supplies its real row 0 and repeats dummy row 0 on unused rows 1..w.
        let rows1: Vec<u64> = (0..w)
            .map(|r| if r == 0 { tokens1[s1.cursor] } else { tokens1[s1.cursor] ^ 0x55 })
            .collect();
        let inp0 = b.slot_inputs(0, state.odd()).unwrap();
        let inp1 = b.slot_inputs(1, state.odd()).unwrap();
        m.insert((inp0.cursor.address(), 0), s0.cursor as u64);
        m.insert((inp1.cursor.address(), 0), s1.cursor as u64);
        m.insert((inp0.a_in.address(), 0), s0.a_in as u64);
        m.insert((inp1.a_in.address(), 0), s1.a_in as u64);
        m.insert((inp0.rp_first.address(), 0), s0.rp_first as u64);
        m.insert((inp1.rp_first.address(), 0), s1.rp_first as u64);
        let outs = sim.launch(state.odd(), &mut m, [&rows0, &rows1]);
        for r in 0..acc0 {
            assert_eq!(outs[0][r], ref0.out[s0.cursor + r], "lane 0 pos {}", s0.cursor + r);
        }
        assert_eq!(outs[1][0], ref1.out[s1.cursor], "lane 1 pos {}", s1.cursor);
        state.advance(want_step, [Some(acc0), Some(acc1)]).unwrap();
    }
    assert_eq!(state.slot(0).unwrap().cursor, 4096);
    assert_eq!(state.slot(1).unwrap().cursor, 17);
    assert!(state.select_step([true, true]).is_err());
}

#[test]
fn two_slot_state_machine_enforces_endpoints_tails_k0_transitions_and_fails_closed() {
    let mut st = TwoSlotState::new();
    assert!(!st.odd());
    assert!(st.select_step([true, true]).is_err(), "no active slot");
    assert!(st.admit_fresh(2).is_err(), "slot out of range");

    // Admit slot 0 fresh, leave slot 1 idle -> single active lane can still step cleanly.
    st.admit_fresh(0).unwrap();
    assert_eq!(st.slot(0).unwrap().replayed_rows(), 0);
    assert_eq!(st.select_step([true, false]).unwrap(), TwoSlotStep::Verify4);
    let staged = st
        .stage_step(TwoSlotStep::Verify4, [&[10, 11, 12, 13], &[0, 0, 0, 0]])
        .unwrap();
    assert_eq!(staged.id_lines.len(), 8 * CACHE_LINE as usize);
    for (line, want) in [10i32, 11, 12, 13, 0, 0, 0, 0].into_iter().enumerate() {
        let off = line * CACHE_LINE as usize;
        assert_eq!(&staged.id_lines[off..off + 4], &want.to_le_bytes());
        assert!(staged.id_lines[off + 4..off + CACHE_LINE as usize]
            .iter()
            .all(|&b| b == 0));
    }
    // Reject wrong active/idle commit accounting without mutating state.
    assert!(st.advance(TwoSlotStep::Verify4, [Some(4), Some(1)]).is_err());
    assert!(st.advance(TwoSlotStep::Verify4, [None, None]).is_err());
    assert!(st.advance(TwoSlotStep::Verify4, [Some(0), None]).is_err());
    assert!(st.advance(TwoSlotStep::Verify4, [Some(5), None]).is_err());
    assert!(!st.odd());
    assert_eq!(st.slot(0).unwrap().cursor, 0);

    // Commit max endpoint (4 accepted -> a_in = 3) on slot 0 while slot 1 stays parked.
    st.advance(TwoSlotStep::Verify4, [Some(4), None]).unwrap();
    assert!(st.odd());
    assert_eq!(st.slot(0).unwrap().cursor, 4);
    assert_eq!(st.slot(0).unwrap().a_in, 3);
    assert_eq!(st.slot(0).unwrap().replayed_rows(), 4);
    assert!(!st.slot(1).unwrap().active);

    // Admit slot 1 via K=0 handoff near context end (cursor = 4092): Verify4 fits exact endpoint 4096.
    st.admit_k0_handoff(1, 4092).unwrap();
    assert_eq!(st.slot(1).unwrap().replayed_rows(), 0);
    assert_eq!(st.select_step([true, true]).unwrap(), TwoSlotStep::Verify4);
    assert!(st
        .stage_step(TwoSlotStep::Verify4, [&[1, 2, 3, 4], &[5, 6, 7, 8]])
        .is_ok());

    // Advance slot 1 by 1 token to 4093: Verify4 would exceed 4096 -> must fall back to Single1.
    st.advance(TwoSlotStep::Verify4, [Some(2), Some(1)]).unwrap();
    assert_eq!(st.slot(0).unwrap().cursor, 6);
    assert_eq!(st.slot(0).unwrap().a_in, 1);
    assert_eq!(st.slot(1).unwrap().cursor, 4093);
    assert_eq!(st.slot(1).unwrap().a_in, 0);
    assert_eq!(st.select_step([true, true]).unwrap(), TwoSlotStep::Single1);
    assert!(st
        .stage_step(TwoSlotStep::Verify4, [&[1, 2, 3, 4], &[5, 6, 7, 8]])
        .is_err());

    // Exact 1-row/slot short tail reaches 4096 and then refuses any further step.
    for pos in 4093..4096 {
        assert_eq!(st.slot(1).unwrap().cursor, pos);
        let s1 = st.stage_step(TwoSlotStep::Single1, [&[42], &[99]]).unwrap();
        assert_eq!(s1.id_lines.len(), 2 * CACHE_LINE as usize);
        assert_eq!(&s1.id_lines[0..4], &42i32.to_le_bytes());
        assert_eq!(
            &s1.id_lines[CACHE_LINE as usize..CACHE_LINE as usize + 4],
            &99i32.to_le_bytes()
        );
        st.advance(TwoSlotStep::Single1, [Some(1), Some(1)]).unwrap();
    }
    assert_eq!(st.slot(1).unwrap().cursor, 4096);
    assert!(st.select_step([false, false]).is_err());
    assert!(st.stage_step(TwoSlotStep::Single1, [&[42], &[99]]).is_err());

    // Parking slot 1 unblocks slot 0 immediately.
    st.park_idle(1).unwrap();
    assert_eq!(st.select_step([true, false]).unwrap(), TwoSlotStep::Verify4);

    // Reject out-of-vocab tokens and corrupted replay invariants.
    assert!(st
        .stage_step(TwoSlotStep::Single1, [&[-1], &[0]])
        .is_err());
    assert!(st
        .stage_step(TwoSlotStep::Single1, [&[VOCAB as i32], &[0]])
        .is_err());
    assert!(SlotReplayState::from_k0_handoff(4097).is_err());
    let bad_first = SlotReplayState {
        cursor: 5,
        rp_first: 5,
        a_in: 1,
        prev_rows: 4,
        active: true,
    };
    assert!(bad_first.validate_step(1, &[0]).is_err());
    let bad_ain = SlotReplayState {
        cursor: 5,
        rp_first: 0,
        a_in: 1,
        prev_rows: 1,
        active: true,
    };
    assert!(bad_ain.validate_step(1, &[0]).is_err());
}

#[test]
fn partial_build_failures_release_all_prepared_programs_and_preserve_errors() {
    #[derive(Clone, Copy)]
    enum Fault {
        None,
        EvenVerify,
        OddLease,
        OddReset,
        OddPrepare,
        OddVerify,
    }

    struct FakeOps {
        fault: Fault,
        fail_release_ids: BTreeSet<usize>,
        next_id: usize,
        lease_calls: usize,
        reset_calls: usize,
        live: BTreeSet<usize>,
        released: Vec<usize>,
    }

    impl FakeOps {
        fn new(fault: Fault, fail_release_ids: &[usize]) -> Self {
            Self {
                fault,
                fail_release_ids: fail_release_ids.iter().copied().collect(),
                next_id: 0,
                lease_calls: 0,
                reset_calls: 0,
                live: BTreeSet::new(),
                released: Vec::new(),
            }
        }
    }

    impl TwoSlotBuildOps for FakeOps {
        type Program = usize;

        fn verify_lease(&mut self) -> Result<()> {
            self.lease_calls += 1;
            if matches!(self.fault, Fault::OddLease) && self.lease_calls == 2 {
                return Err("injected odd lease failure".into());
            }
            Ok(())
        }

        fn reset_routes(&mut self) -> Result<()> {
            self.reset_calls += 1;
            if matches!(self.fault, Fault::OddReset) && self.reset_calls == 2 {
                return Err("injected odd route reset failure".into());
            }
            Ok(())
        }

        fn prepare_section(
            &mut self,
            odd: bool,
            part_idx: usize,
            _section: &Section<'_>,
        ) -> Result<usize> {
            if matches!(self.fault, Fault::OddPrepare) && odd && part_idx == 0 {
                return Err("injected odd prepare failure".into());
            }
            let id = self.next_id;
            self.next_id += 1;
            assert!(self.live.insert(id));
            Ok(id)
        }

        fn check_and_verify(&mut self, program: &usize) -> Result<()> {
            match (self.fault, *program) {
                (Fault::EvenVerify, 0) => Err("injected even verify failure".into()),
                (Fault::OddVerify, 1) => Err("injected odd verify failure".into()),
                _ => Ok(()),
            }
        }

        fn release_program(&mut self, program: usize) -> Result<()> {
            assert!(
                self.live.remove(&program),
                "double-release or unknown program {program}"
            );
            self.released.push(program);
            if self.fail_release_ids.contains(&program) {
                return Err(format!("injected release failure for dag {program}").into());
            }
            Ok(())
        }
    }

    let spec = spec_35b();
    let plans = TwoSlotPlans::build(&spec).unwrap();
    let slabs = alloc_slabs(&plans);
    for step in [TwoSlotStep::Verify4, TwoSlotStep::Single1] {
        let plan = plans.step_plan(step);
        let id_lines = slabs.id_lines.subspan(0, line_bytes(plan.rows)).unwrap();

        // Clean build prepares 2 programs (even=0, odd=1) and releases none on Ok.
        let mut ok_ops = FakeOps::new(Fault::None, &[]);
        let [even, odd] = build_two_slot_programs(
            &mut ok_ops,
            plan,
            slabs.model,
            slabs.scratch,
            id_lines,
            slabs.storage,
            None,
        )
        .unwrap();
        assert_eq!(even.len(), 1);
        assert_eq!(odd.len(), 1);
        assert_eq!(ok_ops.live, BTreeSet::from([0, 1]));
        assert!(ok_ops.released.is_empty());

        // Single-fault cases across every partial-build boundary release every prepared DAG.
        for (fault, want_err, want_released) in [
            (Fault::EvenVerify, "injected even verify failure", vec![0]),
            (Fault::OddLease, "injected odd lease failure", vec![0]),
            (Fault::OddReset, "injected odd route reset failure", vec![0]),
            (Fault::OddPrepare, "injected odd prepare failure", vec![0]),
            (Fault::OddVerify, "injected odd verify failure", vec![1, 0]),
        ] {
            let mut ops = FakeOps::new(fault, &[]);
            let err = build_two_slot_programs(
                &mut ops,
                plan,
                slabs.model,
                slabs.scratch,
                id_lines,
                slabs.storage,
                None,
            )
            .err()
            .expect("fault must fail");
            assert!(
                err.to_string().contains(want_err),
                "lost original error: {err}"
            );
            assert!(ops.live.is_empty(), "leaked programs: {:?}", ops.live);
            assert_eq!(ops.released, want_released);
        }

        // Combined original + teardown release errors preserve EVERY error and still release all DAGs.
        let mut both_fail = FakeOps::new(Fault::OddVerify, &[1, 0]);
        let err = build_two_slot_programs(
            &mut both_fail,
            plan,
            slabs.model,
            slabs.scratch,
            id_lines,
            slabs.storage,
            None,
        )
        .err()
        .expect("fault must fail");
        let msg = err.to_string();
        assert!(msg.contains("injected odd verify failure"), "{msg}");
        assert!(msg.contains("injected release failure for dag 1"), "{msg}");
        assert!(msg.contains("injected release failure for dag 0"), "{msg}");
        assert!(both_fail.live.is_empty());
        assert_eq!(both_fail.released, vec![1, 0]);
    }

    // Panel release continues past a failing release so no later DAG is leaked.
    let mut released = Vec::new();
    let errs = release_programs([1usize, 0usize], |id| {
        released.push(id);
        if id == 1 {
            Err("first release failed".into())
        } else {
            Ok(())
        }
    });
    assert_eq!(released, vec![1, 0]);
    assert_eq!(errs, vec!["first release failed".to_string()]);

    // Multi-section rollback exercises the real `prepare_sections_into` loop across 3 sections,
    // failing on section 2 verify and releasing pending + earlier sections in LIFO order.
    let verify_plan = plans.step_plan(TwoSlotStep::Verify4);
    let verify_ids = slabs
        .id_lines
        .subspan(0, line_bytes(verify_plan.rows))
        .unwrap();
    let verify_seq = Bound {
        p: verify_plan,
        b: verify_plan.bind(slabs.model, slabs.scratch).unwrap(),
        odd: false,
        id_lines: verify_ids,
        prefill_commit: false,
    }
    .lower_with_taps(slabs.storage, None)
    .unwrap();
    let one_sec = verify_seq.sections(verify_plan).unwrap();
    let three_secs = [
        Section {
            ops: one_sec[0].ops,
            pairs: vec![],
            labels: one_sec[0].labels,
            layers: one_sec[0].layers,
            beside: false,
            core: false,
        },
        Section {
            ops: one_sec[0].ops,
            pairs: vec![],
            labels: one_sec[0].labels,
            layers: one_sec[0].layers,
            beside: false,
            core: false,
        },
        Section {
            ops: one_sec[0].ops,
            pairs: vec![],
            labels: one_sec[0].labels,
            layers: one_sec[0].layers,
            beside: false,
            core: false,
        },
    ];
    struct MultiSecOps {
        inner: FakeOps,
        fail_verify_id: usize,
    }
    impl TwoSlotBuildOps for MultiSecOps {
        type Program = usize;
        fn verify_lease(&mut self) -> Result<()> {
            self.inner.verify_lease()
        }
        fn reset_routes(&mut self) -> Result<()> {
            self.inner.reset_routes()
        }
        fn prepare_section(
            &mut self,
            odd: bool,
            part_idx: usize,
            section: &Section<'_>,
        ) -> Result<usize> {
            self.inner.prepare_section(odd, part_idx, section)
        }
        fn check_and_verify(&mut self, program: &usize) -> Result<()> {
            if *program == self.fail_verify_id {
                return Err(format!("injected section {program} verify failure").into());
            }
            Ok(())
        }
        fn release_program(&mut self, program: usize) -> Result<()> {
            self.inner.release_program(program)
        }
    }
    let mut multi_ops = MultiSecOps {
        inner: FakeOps::new(Fault::None, &[1]),
        fail_verify_id: 2,
    };
    let mut parts = Vec::new();
    let mut pending = None;
    let err = prepare_sections_into(
        &mut multi_ops,
        false,
        verify_plan.rows,
        &three_secs,
        &mut parts,
        &mut pending,
    )
    .unwrap_err();
    let mut to_release = Vec::new();
    if let Some(p) = pending.take() {
        to_release.push(p);
    }
    to_release.extend(parts.into_iter().rev().map(|p| p.program));
    let teardown = release_programs(to_release, |p| multi_ops.release_program(p));
    let combined = combine_build_errors(err, teardown).to_string();
    assert!(
        combined.contains("injected section 2 verify failure"),
        "{combined}"
    );
    assert!(
        combined.contains("injected release failure for dag 1"),
        "{combined}"
    );
    assert!(multi_ops.inner.live.is_empty());
    assert_eq!(multi_ops.inner.released, vec![2, 1, 0]);
}

#[test]
#[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
fn release_two_slot_objects_authenticate() {
    let spec = spec_35b();
    let dir = std::path::PathBuf::from(std::env::var("GAUDIUM_KERNELS").unwrap());
    for capture_taps in [false, true] {
        let plans = TwoSlotPlans::build_with_taps(&spec, capture_taps).unwrap();
        plans.audit(&dir).unwrap();
    }
}
