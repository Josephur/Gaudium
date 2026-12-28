use super::*;
use crate::engine::shared::drafts::dflash2::DFlash2;
use crate::engine::qwen4::tests::{drafter_cfg, spec_35b};
use crate::safetensors::SafetensorsStore;

const HBM: u64 = 0x1001_6000_0000_0000;

fn bare_checkpoint() -> Checkpoint {
    Checkpoint::with_test(
        DFlash2::for_test_store(drafter_cfg(), SafetensorsStore::empty()),
        &spec_35b(),
        Options::direct(),
    )
    .unwrap()
}

fn synthetic_site(plans: &BatchedPlans) -> (BatchCarve, TargetTapSources, BTreeMap<u64, TargetTapSources>, Arena) {
    let mem = plans.memory();
    let mut arena = Arena::hbm(HBM, 16 << 30).unwrap();
    let carve = BatchCarve {
        weights: arena.persistent(mem.weights, CACHE_LINE).unwrap(),
        lanes: [
            arena.persistent(mem.lane_bytes, CACHE_LINE).unwrap(),
            arena.persistent(mem.lane_bytes, CACHE_LINE).unwrap(),
        ],
        scratch: arena.persistent(mem.scratch, CACHE_LINE).unwrap(),
        taps: arena.persistent(mem.taps, CACHE_LINE).unwrap(),
        handoff: arena.persistent(mem.handoff, CACHE_LINE).unwrap(),
    };
    carve.validate(&mem).unwrap();
    let embed = arena
        .persistent(2 * HIDDEN as u64 * VOCAB as u64, CACHE_LINE)
        .unwrap();
    let max_rows = plans
        .prompt_widths()
        .into_iter()
        .chain(std::iter::once(B2_K3_TOTAL_ROWS))
        .max()
        .unwrap();
    let backing: [Span; 5] = std::array::from_fn(|_| {
        arena
            .persistent(4 * tap_bytes(max_rows), CACHE_LINE)
            .unwrap()
    });
    let make = |rows: u64| -> TargetTapSources {
        let layers: [Span; 5] =
            std::array::from_fn(|i| backing[i].subspan(0, 4 * tap_bytes(rows)).unwrap());
        TargetTapSources::from_spans(rows, layers, embed).unwrap()
    };
    let b2_src = make(B2_K3_TOTAL_ROWS);
    let prompt_srcs = plans
        .prompt_widths()
        .into_iter()
        .map(|w| (w, make(w)))
        .collect();
    (carve, b2_src, prompt_srcs, arena)
}

#[test]
fn tap_adapter_binds_all_five_views_from_eight_target_rows_and_partitions_two_lanes() -> Result<()> {
    let spec = spec_35b();
    let target = RowsPlan::build(&spec, B2_K3_TOTAL_ROWS)?;
    let mut arena = Arena::hbm(HBM, 90 << 30)?;
    let model = arena.persistent(target.layout.bytes(), CACHE_LINE)?;
    let scratch = arena.persistent(target.scratch_bytes, CACHE_LINE)?;
    let bindings = target.bind(model, scratch)?;

    // Extracts all five parity-invariant 4-stream HC taps and embed_table from RowsBindings.
    let sources = TargetTapSources::from_rows_bindings(&bindings, B2_K3_TOTAL_ROWS)?;
    assert_eq!(sources.rows, 8);
    for l in sources.layers {
        assert_eq!(l.bytes(), 4 * 2048 * 8 * 2);
        assert!(l.address().is_multiple_of(CACHE_LINE));
    }

    let taps_out = arena.persistent(5 * tap_bytes(8), CACHE_LINE)?;
    let guard_a = arena.persistent(4096, CACHE_LINE)?;
    let adapter = TapAdapter::bind(sources, taps_out, &[guard_a])?;
    let views = adapter.tap_views();
    for i in 0..5 {
        assert_eq!(views[i].bytes(), 2048 * 8 * 2);
        assert_eq!(views[i].address(), taps_out.address() + i as u64 * 2048 * 8 * 2);
        for j in 0..i {
            assert!(!views[i].overlaps(views[j]));
        }
    }
    // Two independent 4-row sequences occupy disjoint cache-line-aligned halves of each tap.
    let lane0 = adapter.lane_tap_views(0)?;
    let lane1 = adapter.lane_tap_views(1)?;
    for i in 0..5 {
        assert_eq!(lane0[i].address(), views[i].address());
        assert_eq!(lane0[i].bytes(), 2048 * 4 * 2);
        assert_eq!(lane1[i].address(), views[i].address() + 2048 * 4 * 2);
        assert_eq!(lane1[i].bytes(), 2048 * 4 * 2);
        assert!(!lane0[i].overlaps(lane1[i]));
        assert!(lane0[i].address().is_multiple_of(CACHE_LINE));
        assert!(lane1[i].address().is_multiple_of(CACHE_LINE));
    }
    assert!(adapter.lane_tap_views(2).is_err());

    // Splitting 8-row TargetTapSources into two 4-row lane sources yields exact 64 KiB aligned slices.
    let [src0, src1] = sources.split_b2_lanes()?;
    assert_eq!((src0.rows, src1.rows), (4, 4));
    for i in 0..5 {
        assert_eq!(src0.layers[i].address(), sources.layers[i].address());
        assert_eq!(src0.layers[i].bytes(), 65_536);
        assert_eq!(src1.layers[i].address(), sources.layers[i].address() + 65_536);
        assert_eq!(src1.layers[i].bytes(), 65_536);
        assert!(!src0.layers[i].overlaps(src1.layers[i]));
    }
    assert!(src0.split_b2_lanes().is_err());

    // Refuses overlapping or undersized taps output, overlapping forbidden spans, or bad widths.
    assert!(TapAdapter::bind(sources, taps_out.subspan(0, 5 * tap_bytes(8) - 128)?, &[]).is_err());
    assert!(TapAdapter::bind(sources, taps_out, &[sources.layers[2]]).is_err());
    assert!(TapAdapter::bind(sources, taps_out, &[taps_out]).is_err());
    assert!(TapAdapter::bind(sources, sources.layers[0], &[]).is_err());
    assert!(TargetTapSources::from_spans(6, sources.layers, sources.embed_table).is_err());
    let mut dup = sources.layers;
    dup[4] = dup[0];
    assert!(TargetTapSources::from_spans(8, dup, sources.embed_table).is_err());
    Ok(())
}

#[test]
fn b2_plans_lower_verify_dataflow_and_isolate_lanes_across_all_modes_and_prompt_widths() -> Result<()> {
    let spec = spec_35b();
    let ckpt = bare_checkpoint();
    let plans = BatchedPlans::from_checkpoint(ckpt, &spec, &DEFAULT_PROMPT_WIDTHS)?;

    // Verify exact HBM extent accounting.
    let mem = plans.memory();
    let total = mem.total_bytes()?;
    let cats = mem.categories()?;
    assert_eq!(cats[0] + cats[1] + cats[2], total);
    assert_eq!(mem.lanes, 2);
    assert_eq!(mem.handoff, HandoffLayout::BYTES);
    assert_eq!(mem.handoff, 1536);
    assert!(mem.weights > (1 << 30) && mem.weights < (1200 << 20));
    assert!(mem.lane_bytes > (12 << 20) && mem.lane_bytes < (14 << 20));
    assert!(mem.scratch > (30 << 20) && mem.scratch < (40 << 20));
    assert_eq!(mem.taps, 5 * tap_bytes(64));

    let (carve, b2_src, prompt_srcs, mut arena) = synthetic_site(&plans);

    // 1. Owned handoff B=2 Full, Context, and Taps modes.
    let full = BatchedStep::lower(
        plans.b2_plan(),
        connect_b2(plans.b2_plan(), b2_src, carve, BatchHandoff::Owned)?,
        Mode::Full,
    )?;
    let ctx = BatchedStep::lower(
        plans.b2_plan(),
        connect_b2(plans.b2_plan(), b2_src, carve, BatchHandoff::Owned)?,
        Mode::Context,
    )?;
    let taps_only = BatchedStep::lower(
        plans.b2_plan(),
        connect_b2(plans.b2_plan(), b2_src, carve, BatchHandoff::Owned)?,
        Mode::Taps,
    )?;
    assert_eq!(taps_only.ops.len(), 1);
    assert_eq!(taps_only.stock, 0);
    // Context pass: 1 taps + 5 folded Fp32 + 1 fold_sum + 1 ctx_cn + 10 ctx k/v + 10 ds_ctxr = 28 ops.
    assert_eq!(ctx.ops.len(), 28);
    assert!(full.ops.len() > 250 && full.ops.len() < 300);
    assert!(full.stock > 0 && ctx.stock > 0);

    // Verify no `s0_*` op accesses `lanes[1]` or `s1_*` handoffs and vice versa.
    let mut all_bufs = vec![
        carve.weights,
        carve.lanes[0],
        carve.lanes[1],
        carve.scratch,
        carve.taps,
        carve.handoff,
        b2_src.embed_table,
    ];
    all_bufs.extend(b2_src.layers);
    let s0_h = [
        HandoffLayout::cursor(carve.handoff, 0)?,
        HandoffLayout::a_out(carve.handoff, 0)?,
        HandoffLayout::cursor_out(carve.handoff, 0)?,
        HandoffLayout::tokens(carve.handoff, 0, 4)?,
    ];
    let s1_h = [
        HandoffLayout::cursor(carve.handoff, 1)?,
        HandoffLayout::a_out(carve.handoff, 1)?,
        HandoffLayout::cursor_out(carve.handoff, 1)?,
        HandoffLayout::tokens(carve.handoff, 1, 4)?,
    ];
    for ((w, _), label) in full.ops.iter().zip(&full.labels) {
        let accesses = work_accesses(w, &all_bufs)?;
        // Never write into shared weights or handoff or embed_table!
        for a in &accesses {
            if a.write {
                assert!(!a.span.overlaps(carve.weights), "write into weights at {label}");
                assert!(!a.span.overlaps(carve.handoff), "write into handoff at {label}");
                assert!(!a.span.overlaps(b2_src.embed_table), "write into embed at {label}");
            }
        }
        if let Ok((Some(lane), _)) = parse_slot_prefix(label, BATCH_LANES) {
            let other_lane = carve.lanes[1 - lane];
            let other_h = if lane == 0 { &s1_h } else { &s0_h };
            for a in &accesses {
                assert!(!a.span.overlaps(other_lane), "{label} touched lane {}", 1 - lane);
                assert!(
                    !other_h.iter().any(|h| a.span.overlaps(*h)),
                    "{label} touched lane {} handoff",
                    1 - lane
                );
            }
        }
    }

    // 2. External target-owned handoff spans also bind, lower and verify cleanly.
    let ext_depth = arena.persistent(4 * K3_ROWS_PER_LANE, CACHE_LINE)?;
    let ext_slots: [SlotHandoffSpans; 2] = std::array::from_fn(|_| SlotHandoffSpans {
        cursor: arena.persistent(4, CACHE_LINE).unwrap(),
        tokens: arena.persistent(4 * K3_ROWS_PER_LANE, CACHE_LINE).unwrap(),
        a_out: arena.persistent(4, CACHE_LINE).unwrap(),
        cursor_out: arena.persistent(4, CACHE_LINE).unwrap(),
    });
    let ext_full = BatchedStep::lower(
        plans.b2_plan(),
        connect_b2(
            plans.b2_plan(),
            b2_src,
            carve,
            BatchHandoff::External {
                sp_depth: ext_depth,
                slots: ext_slots,
            },
        )?,
        Mode::Full,
    )?;
    assert_eq!(ext_full.ops.len(), full.ops.len());
    assert_eq!(ext_full.stock, full.stock);

    // Reject external handoff overlapping target taps or drafter handoff.
    assert!(connect_b2(
        plans.b2_plan(),
        b2_src,
        carve,
        BatchHandoff::External {
            sp_depth: carve.handoff.subspan(0, 16)?,
            slots: ext_slots,
        },
    )
    .is_err());

    // 3. Single-lane prompt init on lane 0 NEVER touches `lanes[1]`, and lane 1 NEVER touches `lanes[0]`.
    for &rows in &DEFAULT_PROMPT_WIDTHS {
        let p = plans.prompt_plan(rows).unwrap();
        let src = prompt_srcs[&rows];
        for lane in 0..BATCH_LANES {
            for mode in [Mode::Context, Mode::Full] {
                let connected = connect_single_lane(p, lane, src, carve)?;
                let step = BatchedStep::lower(p, connected, mode)?;
                let mut lane_bufs = vec![
                    carve.weights,
                    carve.lanes[lane],
                    carve.scratch,
                    carve.taps,
                    carve.handoff,
                    src.embed_table,
                ];
                lane_bufs.extend(src.layers);
                for (w, _) in &step.ops {
                    for a in work_accesses(w, &lane_bufs)? {
                        assert!(
                            !a.span.overlaps(carve.lanes[1 - lane]),
                            "single-lane prompt width {rows} lane {lane} touched sibling lane!"
                        );
                    }
                }
            }
        }
    }
    // Also verify minimal B=2-only plan (`prompt_widths = &[]`) keeps minimal taps & scratch.
    let b2_only = BatchedPlans::from_checkpoint(bare_checkpoint(), &spec, &[])?;
    assert!(b2_only.prompt_widths().is_empty());
    assert_eq!(b2_only.memory().taps, 5 * tap_bytes(B2_K3_TOTAL_ROWS));
    assert_eq!(
        b2_only.memory().scratch,
        b2_only.b2_plan().scratch_bytes(Layout::Whole)
    );
    Ok(())
}

#[test]
fn rejects_bad_slots_cursors_floors_tokens_and_checks_wrapping_ring_bounds() {
    let ready_at = |pos: usize, floor: usize| LaneStateTracker {
        pos,
        floor,
        ready: true,
    };
    let ok_in = |cursor: usize, accepted: usize, floor: usize| LaneStepInput {
        cursor,
        tokens: vec![10, 20, 30, 40],
        accepted,
        floor,
    };

    // Valid K=3 steps including right up to LMAX = 4096.
    for accepted in 1..=4 {
        let v = validate_lane_step(0, 4, 4096, RING, WINDOW, &ready_at(0, 0), &ok_in(0, accepted, 0))
            .unwrap();
        assert_eq!((v.a_out, v.cursor_out, v.anchor), (accepted - 1, accepted, (accepted as i32) * 10));
    }
    assert!(validate_lane_step(1, 4, 4096, RING, WINDOW, &ready_at(4092, 0), &ok_in(4092, 4, 0)).is_ok());

    // Reject bad lane indices & uninitialized lane.
    assert!(validate_lane_step(2, 4, 4096, RING, WINDOW, &ready_at(0, 0), &ok_in(0, 1, 0)).is_err());
    assert!(validate_lane_step(0, 4, 4096, RING, WINDOW, &LaneStateTracker::default(), &ok_in(0, 1, 0)).is_err());

    // Reject bad accepted counts (0 and > rows).
    assert!(validate_lane_step(0, 4, 4096, RING, WINDOW, &ready_at(0, 0), &ok_in(0, 0, 0)).is_err());
    assert!(validate_lane_step(0, 4, 4096, RING, WINDOW, &ready_at(0, 0), &ok_in(0, 5, 0)).is_err());

    // Reject bad cursors (drift from tracked pos, past LMAX).
    assert!(validate_lane_step(0, 4, 4096, RING, WINDOW, &ready_at(8, 0), &ok_in(4, 4, 0)).is_err());
    assert!(validate_lane_step(0, 4, 4096, RING, WINDOW, &ready_at(4093, 0), &ok_in(4093, 3, 0)).is_err());
    assert!(validate_lane_step(0, 4, 4096, RING, WINDOW, &ready_at(4096, 0), &ok_in(4096, 1, 0)).is_err());

    // Reject bad floors (mismatch, > cursor, non-zero on linear cache).
    assert!(validate_lane_step(0, 4, 4096, RING, WINDOW, &ready_at(100, 100), &ok_in(100, 2, 0)).is_err());
    assert!(validate_lane_step(0, 4, 4096, RING, WINDOW, &ready_at(100, 200), &ok_in(100, 2, 200)).is_err());
    assert!(validate_lane_step(0, 4, 4096, 0, WINDOW, &ready_at(100, 100), &ok_in(100, 2, 100)).is_err());
    assert!(validate_lane_floor(2, 0, 4096, RING).is_err());
    assert!(validate_lane_floor(0, 4097, 4096, RING).is_err());
    assert!(validate_lane_floor(0, 1, 4096, 0).is_err());
    assert!(validate_lane_floor(1, 512, 4096, RING).is_ok());

    // Reject wrong token length or out-of-vocab token IDs.
    let mut short = ok_in(0, 2, 0);
    short.tokens.pop();
    assert!(validate_lane_step(0, 4, 4096, RING, WINDOW, &ready_at(0, 0), &short).is_err());
    let mut bad_tok = ok_in(0, 2, 0);
    bad_tok.tokens[3] = VOCAB as i32;
    assert!(validate_lane_step(0, 4, 4096, RING, WINDOW, &ready_at(0, 0), &bad_tok).is_err());
    bad_tok.tokens[3] = -1;
    assert!(validate_lane_step(0, 4, 4096, RING, WINDOW, &ready_at(0, 0), &bad_tok).is_err());

    // Reject undersized ring that cannot separate uncommitted tail from window.
    assert!(validate_lane_step(0, 4, 4096, 2048, WINDOW, &ready_at(2048, 0), &ok_in(2048, 1, 0)).is_err());
    assert!(validate_lane_step(0, 64, 4096, 2100, WINDOW, &ready_at(2100, 0), &LaneStepInput {
        cursor: 2100,
        tokens: vec![1; 64],
        accepted: 1,
        floor: 0,
    }).is_err());

    // Exhaustive wrapping-ring simulation around RING = 2432:
    // Verify uncommitted speculative/padded rows NEVER clobber any slot attended by `ds_softr`!
    for rows in [4usize, 64] {
        for cursor in [0usize, 1, 2047, 2048, 2428, 2429, 2430, 2431, 2432, 2433, 2435, 4096 - rows] {
            for accepted in [1usize, rows / 2, rows] {
                let input = LaneStepInput {
                    cursor,
                    tokens: vec![42; rows],
                    accepted,
                    floor: 0,
                };
                let v = validate_lane_step(0, rows, 4096, RING, WINDOW, &ready_at(cursor, 0), &input)
                    .unwrap();
                // Slots overwritten by uncommitted rows `accepted..rows` in `ds_ctxr`.
                let overwritten: BTreeSet<usize> = (accepted..rows)
                    .map(|t| (cursor + t) % RING)
                    .collect();
                // Slots attended by query row 0 at `cursor_out` in `ds_softr`:
                // `max(cursor_out - (WINDOW - 1), 0) .. cursor_out`.
                let win_start = v.cursor_out.saturating_sub(WINDOW - 1);
                for pos in win_start..v.cursor_out {
                    let slot = pos % RING;
                    assert!(
                        !overwritten.contains(&slot),
                        "ring wrap collision: rows={rows} cursor={cursor} accepted={accepted} pos={pos} slot={slot}"
                    );
                }
            }
        }
    }

    // Validate output checking (exact anchor, K=3 prefix, out-of-vocab rejection).
    let raw = [30, 100, 200, 300, 400, 500, 600, 700];
    let out = validate_lane_output(1, 30, 42, &raw).unwrap();
    assert_eq!(out.anchor, 30);
    assert_eq!(out.block_ids, raw);
    assert_eq!(out.k3_ids, [30, 100, 200, 300]);
    assert_eq!(out.next_cursor, 42);
    assert!(validate_lane_output(1, 31, 42, &raw).is_err());
    assert!(validate_lane_output(2, 30, 42, &raw).is_err());
    assert!(validate_lane_output(0, 30, 42, &raw[..4]).is_err());
    let mut bad_raw = raw;
    bad_raw[2] = VOCAB as i32;
    assert!(validate_lane_output(0, 30, 42, &bad_raw).is_err());
}

#[test]
fn prompt_initialization_and_multi_step_cursor_progression_across_ring_wrap() {
    // Simulates real prompt init on two asymmetric lanes:
    // Lane 0: 70-token prompt (64-row context chunk + 8-row padded final chunk, accepted=6 -> pos=70)
    // Lane 1: 10-token prompt (4-row context chunk + 4-row context chunk + 4-row padded final chunk, accepted=2 -> pos=10)
    // Followed by synchronized B=2 K=3 steps crossing RING=2432 on Lane 0 while Lane 1 lags behind!
    let mut s0 = LaneStateTracker { pos: 0, floor: 0, ready: true };
    let mut s1 = LaneStateTracker { pos: 0, floor: 0, ready: true };

    // Lane 0 prompt chunk 1 (64 rows, context only).
    let v = validate_lane_step(0, 64, 4096, RING, WINDOW, &s0, &LaneStepInput {
        cursor: 0, tokens: vec![1; 64], accepted: 64, floor: 0,
    }).unwrap();
    s0.pos = v.cursor_out;
    assert_eq!(s0.pos, 64);

    // Lane 0 final prompt chunk (8 rows, 6 real prompt rows padded to 8, anchor at row 5).
    let v = validate_lane_step(0, 8, 4096, RING, WINDOW, &s0, &LaneStepInput {
        cursor: 64, tokens: vec![10, 11, 12, 13, 14, 777, 777, 777], accepted: 6, floor: 0,
    }).unwrap();
    assert_eq!((v.a_out, v.anchor, v.cursor_out), (5, 777, 70));
    s0.pos = v.cursor_out;

    // Lane 1 prompt chunks (4 + 4 + padded 2 of 4 -> pos = 10).
    for (cur, acc) in [(0, 4), (4, 4), (8, 2)] {
        let v = validate_lane_step(1, 4, 4096, RING, WINDOW, &s1, &LaneStepInput {
            cursor: cur, tokens: vec![20, 888, 888, 888], accepted: acc, floor: 0,
        }).unwrap();
        s1.pos = v.cursor_out;
    }
    assert_eq!((s0.pos, s1.pos), (70, 10));

    // Synchronized B=2 K=3 steps advancing both lanes independently through the 2432 wrap on Lane 0.
    let mut step = 0usize;
    while s0.pos + 4 <= 2440 {
        let a0 = (step % 4) + 1;
        let a1 = ((step + 2) % 4) + 1;
        let v0 = validate_lane_step(0, 4, 4096, RING, WINDOW, &s0, &LaneStepInput {
            cursor: s0.pos, tokens: vec![100, 101, 102, 103], accepted: a0, floor: 0,
        }).unwrap();
        let v1 = validate_lane_step(1, 4, 4096, RING, WINDOW, &s1, &LaneStepInput {
            cursor: s1.pos, tokens: vec![200, 201, 202, 203], accepted: a1, floor: 0,
        }).unwrap();
        s0.pos = v0.cursor_out;
        s1.pos = v1.cursor_out;
        step += 1;
    }
    assert!(s0.pos > RING && s1.pos < RING);
}

#[test]
fn handoff_layout_and_carve_reject_overlaps_and_overflow() {
    let mem = BatchMemoryPlan {
        weights: u64::MAX,
        lane_bytes: 128,
        lanes: 2,
        scratch: 128,
        taps: 128,
        handoff: HandoffLayout::BYTES,
    };
    assert!(mem.total_bytes().is_err());

    let h = Arena::hbm(HBM, HandoffLayout::BYTES).unwrap().backing();
    let spans = [
        HandoffLayout::depth(h, 64).unwrap(),
        HandoffLayout::cursor(h, 0).unwrap(),
        HandoffLayout::a_out(h, 0).unwrap(),
        HandoffLayout::cursor_out(h, 0).unwrap(),
        HandoffLayout::tokens(h, 0, 64).unwrap(),
        HandoffLayout::cursor(h, 1).unwrap(),
        HandoffLayout::a_out(h, 1).unwrap(),
        HandoffLayout::cursor_out(h, 1).unwrap(),
        HandoffLayout::tokens(h, 1, 64).unwrap(),
    ];
    for (i, a) in spans.iter().enumerate() {
        assert!(a.address().is_multiple_of(CACHE_LINE));
        for b in &spans[..i] {
            assert!(!a.overlaps(*b));
        }
    }
    assert!(HandoffLayout::depth(h, 0).is_err());
    assert!(HandoffLayout::depth(h, 65).is_err());
    assert!(HandoffLayout::cursor(h, 2).is_err());
    assert!(HandoffLayout::tokens(h, 0, 65).is_err());
}

#[test]
fn partial_prepare_failures_release_all_prepared_dags_and_preserve_errors() -> Result<()> {
    #[derive(Clone, Copy)]
    enum Fault {
        None,
        LeaseBeforeFull,
        PrepareFull,
        FullCompact,
        FullVerify,
        LeaseBeforeContext,
        PrepareContext,
        ContextCompact,
        ContextVerify,
        InitDepth,
        FinalLease,
        FinalVerifyFull,
        FinalVerifyContext,
    }

    struct FakeDrafterOps {
        fault: Fault,
        fail_release_ids: BTreeSet<usize>,
        next_id: usize,
        lease_calls: usize,
        verify_calls: usize,
        live: BTreeSet<usize>,
        released: Vec<usize>,
    }

    impl FakeDrafterOps {
        fn new(fault: Fault, fail_release_ids: &[usize]) -> Self {
            Self {
                fault,
                fail_release_ids: fail_release_ids.iter().copied().collect(),
                next_id: 0,
                lease_calls: 0,
                verify_calls: 0,
                live: BTreeSet::new(),
                released: Vec::new(),
            }
        }
    }

    impl DrafterPrepareOps for FakeDrafterOps {
        type Program = usize;

        fn verify_lease(&mut self) -> Result<()> {
            self.lease_calls += 1;
            match (self.fault, self.lease_calls) {
                (Fault::LeaseBeforeFull, 1) => Err("lease before full failed".into()),
                (Fault::LeaseBeforeContext, 2) => Err("lease before context failed".into()),
                (Fault::FinalLease, 3) => Err("final verify lease failed".into()),
                _ => Ok(()),
            }
        }

        fn prepare_dag(&mut self, _step: BatchedStep) -> Result<usize> {
            match (self.fault, self.next_id) {
                (Fault::PrepareFull, 0) => return Err("prepare b2_full failed".into()),
                (Fault::PrepareContext, 1) => return Err("prepare b2_context failed".into()),
                _ => {}
            }
            let id = self.next_id;
            self.next_id += 1;
            assert!(self.live.insert(id));
            Ok(id)
        }

        fn check_non_compact(&self, program: &usize) -> Result<()> {
            match (self.fault, *program) {
                (Fault::FullCompact, 0) => Err("unexpected compact MME in full".into()),
                (Fault::ContextCompact, 1) => Err("unexpected compact MME in context".into()),
                _ => Ok(()),
            }
        }

        fn verify_program(&mut self, program: &usize) -> Result<()> {
            self.verify_calls += 1;
            match (self.fault, self.verify_calls, *program) {
                (Fault::FullVerify, 1, 0) => Err("verify full failed".into()),
                (Fault::ContextVerify, 2, 1) => Err("verify context failed".into()),
                (Fault::FinalVerifyFull, 3, 0) => Err("final verify full failed".into()),
                (Fault::FinalVerifyContext, 4, 1) => Err("final verify context failed".into()),
                _ => Ok(()),
            }
        }

        fn init_depth(&mut self, depth_bytes: &[u8]) -> Result<()> {
            assert_eq!(depth_bytes, HandoffLayout::depth_init_bytes().as_slice());
            if matches!(self.fault, Fault::InitDepth) {
                return Err("sp_depth readback mismatch".into());
            }
            Ok(())
        }

        fn release_program(&mut self, program: usize) -> Result<()> {
            assert!(
                self.live.remove(&program),
                "double-release or unknown drafter dag {program}"
            );
            self.released.push(program);
            if self.fail_release_ids.contains(&program) {
                return Err(format!("release drafter dag {program} failed").into());
            }
            Ok(())
        }
    }

    let spec = spec_35b();
    let plans = BatchedPlans::from_checkpoint(bare_checkpoint(), &spec, &[])?;
    let (carve, b2_src, _, _arena) = synthetic_site(&plans);
    let make_steps = || -> Result<(BatchedStep, BatchedStep)> {
        let full = BatchedStep::lower(
            plans.b2_plan(),
            connect_b2(plans.b2_plan(), b2_src, carve, BatchHandoff::Owned)?,
            Mode::Full,
        )?;
        let ctx = BatchedStep::lower(
            plans.b2_plan(),
            connect_b2(plans.b2_plan(), b2_src, carve, BatchHandoff::Owned)?,
            Mode::Context,
        )?;
        Ok((full, ctx))
    };

    // Clean preparation produces both DAGs without releasing either.
    let (full_s, ctx_s) = make_steps()?;
    let mut ok_ops = FakeDrafterOps::new(Fault::None, &[]);
    let (full, ctx) = prepare_b2_programs(&mut ok_ops, full_s, ctx_s)?;
    assert_eq!((full.dag, ctx.dag), (0, 1));
    assert_eq!(ok_ops.live, BTreeSet::from([0, 1]));
    assert!(ok_ops.released.is_empty());

    // Every single partial-prepare failure releases all already-prepared DAGs in LIFO order.
    for (fault, want_err, want_released) in [
        (Fault::LeaseBeforeFull, "lease before full failed", vec![]),
        (Fault::PrepareFull, "prepare b2_full failed", vec![]),
        (Fault::FullCompact, "unexpected compact MME in full", vec![0]),
        (Fault::FullVerify, "verify full failed", vec![0]),
        (Fault::LeaseBeforeContext, "lease before context failed", vec![0]),
        (Fault::PrepareContext, "prepare b2_context failed", vec![0]),
        (Fault::ContextCompact, "unexpected compact MME in context", vec![1, 0]),
        (Fault::ContextVerify, "verify context failed", vec![1, 0]),
        (Fault::InitDepth, "sp_depth readback mismatch", vec![1, 0]),
        (Fault::FinalLease, "final verify lease failed", vec![1, 0]),
        (Fault::FinalVerifyFull, "final verify full failed", vec![1, 0]),
        (Fault::FinalVerifyContext, "final verify context failed", vec![1, 0]),
    ] {
        let (full_s, ctx_s) = make_steps()?;
        let mut ops = FakeDrafterOps::new(fault, &[]);
        let err = prepare_b2_programs(&mut ops, full_s, ctx_s)
            .err()
            .expect("fault must fail");
        assert!(
            err.to_string().contains(want_err),
            "lost original error: {err}"
        );
        assert!(ops.live.is_empty(), "leaked drafter DAGs: {:?}", ops.live);
        assert_eq!(ops.released, want_released);
    }

    // Combined original + nested teardown release errors preserve EVERY error and release all DAGs.
    let (full_s, ctx_s) = make_steps()?;
    let mut nested = FakeDrafterOps::new(Fault::ContextCompact, &[1, 0]);
    let err = prepare_b2_programs(&mut nested, full_s, ctx_s)
        .err()
        .expect("fault must fail");
    let msg = err.to_string();
    assert!(msg.contains("unexpected compact MME in context"), "{msg}");
    assert!(msg.contains("release drafter dag 1 failed"), "{msg}");
    assert!(msg.contains("release drafter dag 0 failed"), "{msg}");
    assert!(nested.live.is_empty());
    assert_eq!(nested.released, vec![1, 0]);

    let (full_s, ctx_s) = make_steps()?;
    let mut depth_and_rel = FakeDrafterOps::new(Fault::InitDepth, &[1]);
    let err = prepare_b2_programs(&mut depth_and_rel, full_s, ctx_s)
        .err()
        .expect("fault must fail");
    let msg = err.to_string();
    assert!(msg.contains("sp_depth readback mismatch"), "{msg}");
    assert!(msg.contains("release drafter dag 1 failed"), "{msg}");
    assert!(depth_and_rel.live.is_empty());
    assert_eq!(depth_and_rel.released, vec![1, 0]);

    // BatchedDrafter::release helper releases every DAG even if the first fails.
    let mut rel_log = Vec::new();
    let errs = release_programs([1usize, 0usize], |id| {
        rel_log.push(id);
        if id == 1 {
            Err("ctx release boom".into())
        } else {
            Ok(())
        }
    });
    assert_eq!(rel_log, vec![1, 0]);
    assert_eq!(errs, vec!["ctx release boom".to_string()]);
    Ok(())
}

#[test]
#[ignore = "authenticates all B=2 and prompt-init release objects in GAUDIUM_KERNELS"]
fn batched_b2_and_prompt_widths_bind_and_authenticate_release_objects() -> Result<()> {
    let spec = spec_35b();
    let dir = std::path::PathBuf::from(std::env::var("GAUDIUM_KERNELS")?);
    let mut plans = BatchedPlans::from_checkpoint(bare_checkpoint(), &spec, &DEFAULT_PROMPT_WIDTHS)?;
    plans.audit_images(&dir)?;
    // Confirm df_convb_gaudi2.o and direct_q4_taps_gaudi2.o were both authenticated.
    assert!(plans.images.0.contains_key("df_convb_gaudi2.o"));
    assert!(plans.images.0.contains_key("direct_q4_taps_gaudi2.o"));
    assert!(plans.images.0.contains_key("ds_ctxr_gaudi2.o"));
    assert!(plans.images.0.contains_key("ds_softr_gaudi2.o"));
    assert!(plans.images.0.contains_key("df_topk1_gaudi2.o"));
    assert!(plans.images.0.contains_key("df_topk2_gaudi2.o"));
    Ok(())
}
