use super::*;
use crate::engine::qwen3::spec::dflash2::DFlash2;
use crate::engine::qwen4::{
    direct::{
        draft::store::{Checkpoint, Options},
        multi::drafter::batch::{
            validate_lane_floor, validate_lane_output, validate_lane_step, LaneStateTracker, BLOCK,
            RING, WINDOW,
        },
        multi::two_slot::TwoSlotStep,
    },
    tests::{drafter_cfg, spec_35b},
};
use crate::safetensors::SafetensorsStore;
use g2cf_exec::arena::Arena;

const HBM_BASE: u64 = 0x1001_6000_0000_0000;

fn bare_checkpoint() -> Checkpoint {
    Checkpoint::with_test(
        DFlash2::for_test_store(drafter_cfg(), SafetensorsStore::empty()),
        &spec_35b(),
        Options::direct(),
    )
    .unwrap()
}

/// Deterministic history-dependent greedy oracle: every single token in `history`
/// affects the next predicted token ID, so any stale/rejected/padded token leak
/// into target state or PLE immediately diverges from the 1-token reference.
fn oracle_next(salt: u64, history: &[i32]) -> i32 {
    let mut h = salt ^ 0x9e37_79b9_7f4a_7c15;
    for &tok in history {
        h = (h.rotate_left(13) ^ (tok as u64).wrapping_add(1))
            .wrapping_mul(0x2545_f491_4f6c_dd1d)
            .wrapping_add(0x1000_0000_01b3);
    }
    ((h % 200_000) + 10) as i32
}

fn reference_greedy(
    salt: u64,
    prompt: &[i32],
    max_new: u64,
    stop_on_eos: bool,
    eos_ids: &[i32],
    override_next: &dyn Fn(usize, &[i32]) -> Option<i32>,
) -> (Vec<i32>, bool, Vec<i32>) {
    let mut hist = prompt.to_vec();
    let mut gen = Vec::new();
    let mut stopped_by_eos = false;
    while (gen.len() as u64) < max_new {
        let pos = hist.len() - 1;
        let tok = override_next(pos, &hist).unwrap_or_else(|| oracle_next(salt, &hist));
        gen.push(tok);
        if stop_on_eos && eos_ids.contains(&tok) {
            stopped_by_eos = true;
            break;
        }
        if hist.len() >= MAX_CTX as usize {
            break;
        }
        hist.push(tok);
    }
    // Exact PLE history consumed by target steps: prompt + all decode inputs (all generated except last
    // if we stopped before feeding it, or up to MAX_CTX).
    let ple_expected = if gen.is_empty() {
        prompt.to_vec()
    } else if prompt.len() + gen.len() - 1 > MAX_CTX as usize {
        hist[..MAX_CTX as usize].to_vec()
    } else {
        let mut p = prompt.to_vec();
        p.extend_from_slice(&gen[..gen.len() - 1]);
        p
    };
    (gen, stopped_by_eos, ple_expected)
}

#[derive(Clone, Copy)]
enum DraftPolicy {
    /// Never matches any draft (forces 1-accept on every verify step).
    AlwaysMiss,
    /// Matches all 3 drafts (forces 4-accept whenever budget/EOS allow).
    AlwaysHit,
    /// Matches exactly `k` (`0..=3`) drafts on this lane for step index `step_idx`.
    Pattern(&'static [usize]),
}

struct SimSummary {
    reports: [LaneReport; LANES],
    ple_histories: [Vec<i32>; LANES],
    steps_run: Vec<TwoSlotStep>,
    drafter_resets_seen: Vec<(usize, usize)>,
    drafter_full_calls: usize,
    drafter_ctx_calls: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_simulated_pair(
    pair_idx: usize,
    target_state: &mut TwoSlotState,
    drafter_states: &mut [LaneStateTracker; LANES],
    reqs: [SpecRequest; LANES],
    salts: [u64; LANES],
    policies: [DraftPolicy; LANES],
    stop_on_eos: bool,
    eos_ids: Vec<i32>,
    overrides: [&dyn Fn(usize, &[i32]) -> Option<i32>; LANES],
) -> SimSummary {
    for j in 0..LANES {
        target_state.admit_fresh(j).unwrap();
        drafter_states[j] = LaneStateTracker {
            pos: 0,
            floor: 0,
            ready: true,
        };
    }
    let mut driver = PairDriver::new(pair_idx, reqs.clone(), stop_on_eos, eos_ids.clone()).unwrap();
    let mut ple_hist: [Vec<i32>; LANES] = [Vec::new(), Vec::new()];
    // Target causal history per lane (must equal ple_hist at all times!).
    let mut target_hist: [Vec<i32>; LANES] = [Vec::new(), Vec::new()];
    let mut steps_run = Vec::new();
    let mut drafter_resets_seen = Vec::new();
    let mut drafter_full_calls = 0usize;
    let mut drafter_ctx_calls = 0usize;
    let mut verify_idx = [0usize; LANES];
    let mut completed: [Option<LaneReport>; LANES] = [None, None];
    let mut clock_ms = 0.0f64;

    loop {
        let dpos = [drafter_states[0].pos, drafter_states[1].pos];
        let Some(plan) = driver.plan_step(target_state, dpos).unwrap() else {
            break;
        };
        steps_run.push(plan.step);
        for (j, floor) in plan.drafter_resets.into_iter().enumerate() {
            if let Some(floor) = floor {
                validate_lane_floor(j, floor, MAX_CTX as usize, RING).unwrap();
                drafter_states[j] = LaneStateTracker {
                    pos: floor,
                    floor,
                    ready: true,
                };
                drafter_resets_seen.push((j, floor));
            }
        }

        // Stage step through the real TwoSlotState validator.
        let _staging = target_state
            .stage_step(plan.step, [&plan.input_ids[0], &plan.input_ids[1]])
            .unwrap();

        // Simulate exact causal target step on each active lane.
        let w = plan.step.slot_rows() as usize;
        let mut target_tokens: [Vec<i32>; LANES] = [Vec::new(), Vec::new()];
        for j in 0..LANES {
            if matches!(plan.roles[j], SlotRole::Idle) {
                continue;
            }
            let cur = target_state.slot(j).unwrap().cursor;
            assert_eq!(target_hist[j].len(), cur);
            assert_eq!(ple_hist[j].len(), cur);
            let mut tmp_hist = target_hist[j].clone();
            let mut toks = Vec::with_capacity(w);
            for r in 0..w {
                tmp_hist.push(plan.input_ids[j][r]);
                let pos = cur + r;
                let pred = overrides[j](pos, &tmp_hist)
                    .unwrap_or_else(|| oracle_next(salts[j], &tmp_hist));
                toks.push(pred);
            }
            if plan.check_device_accept[j] {
                let d = toks
                    .iter()
                    .zip(&plan.input_ids[j][1..])
                    .take_while(|(p, q)| p == q)
                    .count();
                let mut dev_emitted = vec![-1i32; w];
                for i in 0..d {
                    dev_emitted[i] = plan.input_ids[j][i + 1];
                }
                dev_emitted[d] = toks[d];
                let raw_acc = verify_device_accept(
                    &plan.input_ids[j],
                    &toks,
                    cur,
                    d as i32,
                    (cur + d + 1) as i32,
                    &dev_emitted,
                )
                .unwrap();
                assert_eq!(raw_acc, d + 1);
            }
            target_tokens[j] = toks;
        }

        let target_ms = if plan.step == TwoSlotStep::Verify4 {
            10.0
        } else {
            5.0
        };
        clock_ms += target_ms;
        let cur_dpos = [drafter_states[0].pos, drafter_states[1].pos];
        let cur_dfloor = [drafter_states[0].floor, drafter_states[1].floor];
        let post = driver
            .apply_target(
                &plan,
                target_state,
                [&target_tokens[0], &target_tokens[1]],
                cur_dpos,
                cur_dfloor,
                target_ms,
                clock_ms,
            )
            .unwrap();

        // Advance PLE and causal target history strictly by committed rows only.
        for j in 0..LANES {
            if let Some(n) = post.committed[j] {
                assert_eq!(post.ple_advance[j].len(), n);
                ple_hist[j].extend_from_slice(&post.ple_advance[j]);
                target_hist[j].extend_from_slice(&post.ple_advance[j]);
            } else {
                assert!(post.ple_advance[j].is_empty());
            }
        }

        // Simulate BatchedDrafter using real `validate_lane_step` & `validate_lane_output`!
        if let Some(ref d_inputs) = post.drafter_inputs {
            let v0 = validate_lane_step(
                0,
                4,
                MAX_CTX as usize,
                RING,
                WINDOW,
                &drafter_states[0],
                &d_inputs[0],
            )
            .unwrap();
            let v1 = validate_lane_step(
                1,
                4,
                MAX_CTX as usize,
                RING,
                WINDOW,
                &drafter_states[1],
                &d_inputs[1],
            )
            .unwrap();
            drafter_states[0].pos = v0.cursor_out;
            drafter_states[1].pos = v1.cursor_out;
            let draft_ms = if post.drafter_action == DrafterAction::Context {
                drafter_ctx_calls += 1;
                0.5
            } else {
                drafter_full_calls += 1;
                2.0
            };
            clock_ms += draft_ms;

            let outputs = if post.drafter_action == DrafterAction::Full {
                let mut make_out = |j: usize, v: crate::engine::qwen4::direct::multi::drafter::batch::ValidatedLaneStep| {
                    let mut raw = [0i32; BLOCK];
                    raw[0] = v.anchor;
                    let want_hits = match policies[j] {
                        DraftPolicy::AlwaysMiss => 0,
                        DraftPolicy::AlwaysHit => 3,
                        DraftPolicy::Pattern(pat) => {
                            let idx = verify_idx[j];
                            verify_idx[j] += 1;
                            pat[idx % pat.len()]
                        }
                    };
                    // Compute future oracle predictions from post-commit history to control exact hits.
                    let mut sim_hist = target_hist[j].clone();
                    sim_hist.push(v.anchor);
                    for d in 0..7usize {
                        let pos = sim_hist.len() - 1;
                        let true_next = overrides[j](pos, &sim_hist)
                            .unwrap_or_else(|| oracle_next(salts[j], &sim_hist));
                        let drafted = if d < want_hits {
                            true_next
                        } else {
                            ((true_next + 7) % (VOCAB as i32 - 20)) + 5
                        };
                        raw[d + 1] = drafted;
                        sim_hist.push(drafted);
                    }
                    validate_lane_output(j, v.anchor, v.cursor_out, &raw).unwrap()
                };
                Some([make_out(0, v0), make_out(1, v1)])
            } else {
                None
            };
            driver.apply_drafter(&post, outputs, draft_ms).unwrap();
        }

        let dones = driver.commit_target(target_state, &plan, &post).unwrap();
        for rep in dones {
            let j = rep.lane;
            assert!(completed[j].is_none(), "duplicate completion for lane {j}");
            completed[j] = Some(rep);
        }
    }

    let reports = [completed[0].take().unwrap(), completed[1].take().unwrap()];
    // Verify BOTH lanes are 100% token-identical to independent 1-token greedy references!
    for j in 0..LANES {
        let (want_gen, want_eos, want_ple) = reference_greedy(
            salts[j],
            &reqs[j].prompt,
            reqs[j].max_new,
            stop_on_eos,
            &eos_ids,
            overrides[j],
        );
        assert_eq!(
            reports[j].generated, want_gen,
            "lane {j} generated tokens diverged from 1-token greedy oracle"
        );
        assert_eq!(
            reports[j].stopped_by_eos, want_eos,
            "lane {j} EOS flag mismatch"
        );
        assert_eq!(
            ple_hist[j], want_ple,
            "lane {j} PLE history contaminated by rejected/padded tokens"
        );
    }

    SimSummary {
        reports,
        ple_histories: ple_hist,
        steps_run,
        drafter_resets_seen,
        drafter_full_calls,
        drafter_ctx_calls,
    }
}

#[test]
fn joint_plan_accounts_hbm_ledger_reserve_and_verifies_disjoint_target_drafter_views() -> Result<()>
{
    let spec = spec_35b();
    let two_slot = TwoSlotPlans::build(&spec)?;
    let draft = BatchedPlans::from_checkpoint(bare_checkpoint(), &spec, &[])?;
    let plan = B2SpecPlan::from_parts(two_slot, draft)?;

    // No duplicate target tap capture: drafter owns the single 5-tap reduction.
    assert!(!plan.two_slot.capture_taps());
    assert_eq!(plan.two_slot.tap_bytes, 0);
    assert!(plan.config.hbm_bytes + RESERVE_BYTES <= crate::engine::direct_hbm::limit().unwrap());
    assert!(plan.report.matches_plan(plan.planned_total));
    assert!(plan.report.unclassified().is_empty());

    // Carve all 9 resident slabs from one synthetic HBM arena and verify pointer disjointness
    // plus `TargetTapSources` compatibility between `TwoSlotStep::Verify4` and `BatchedPlans`.
    let dmem = plan.draft.memory();
    let mut arena = Arena::hbm(HBM_BASE, plan.config.hbm_bytes)?;
    let model = arena.persistent(plan.two_slot.layout().bytes(), CACHE_LINE)?;
    let scratch = arena.persistent(plan.two_slot.scratch_bytes, CACHE_LINE)?;
    let ids = arena.persistent(plan.two_slot.id_line_bytes, CACHE_LINE)?;
    let d_weights = arena.persistent(dmem.weights, CACHE_LINE)?;
    let d_lane0 = arena.persistent(dmem.lane_bytes, CACHE_LINE)?;
    let d_lane1 = arena.persistent(dmem.lane_bytes, CACHE_LINE)?;
    let d_scratch = arena.persistent(dmem.scratch, CACHE_LINE)?;
    let d_taps = arena.persistent(dmem.taps, CACHE_LINE)?;
    let d_handoff = arena.persistent(dmem.handoff, CACHE_LINE)?;

    let v_bindings = plan.two_slot.verify.bind(model, scratch)?;
    let taps = TargetTapSources::from_rows_bindings(&v_bindings, B2_K3_TOTAL_ROWS)?;
    let target_slabs = [model, scratch, ids];
    let drafter_slabs = [d_weights, d_lane0, d_lane1, d_scratch, d_taps, d_handoff];
    verify_span_disjointness(target_slabs, drafter_slabs, taps)?;

    // Reject overlapping slabs or taps escaping target scratch.
    assert!(verify_span_disjointness(
        target_slabs,
        [scratch, d_lane0, d_lane1, d_scratch, d_taps, d_handoff],
        taps
    )
    .is_err());
    let mut bad_taps = taps;
    bad_taps.embed_table = d_weights
        .subspan(0, taps.embed_table.bytes())
        .unwrap_or(d_weights);
    assert!(verify_span_disjointness(target_slabs, drafter_slabs, bad_taps).is_err());
    Ok(())
}

#[test]
fn one_accept_never_advances_rejected_suffix_in_target_ple_or_drafter() {
    let mut target = TwoSlotState::new();
    let mut drafter = [LaneStateTracker::default(); LANES];
    let reqs = [
        SpecRequest {
            id: "r0".into(),
            prompt: vec![11, 22, 33, 44, 55, 66, 77, 88],
            max_new: 10,
        },
        SpecRequest {
            id: "r1".into(),
            prompt: vec![101, 102, 103, 104, 105, 106, 107, 108],
            max_new: 10,
        },
    ];
    let no_ov = |_: usize, _: &[i32]| None;
    let sim = run_simulated_pair(
        0,
        &mut target,
        &mut drafter,
        reqs,
        [1, 2],
        [DraftPolicy::AlwaysMiss, DraftPolicy::AlwaysMiss],
        true,
        vec![],
        [&no_ov, &no_ov],
    );
    for j in 0..LANES {
        assert_eq!(sim.reports[j].generated.len(), 10);
        assert_eq!(sim.reports[j].decode_cycles, 9);
        assert_eq!(sim.reports[j].draft_accepted, 0);
        // 8 Verify4 decode steps with K=3 drafts + final rem_new==1 Single1 step -> 24 drafted.
        assert_eq!(sim.reports[j].drafted, 24);
        assert!((sim.reports[j].al - 1.0).abs() < 1e-9);
        assert_eq!(sim.ple_histories[j].len(), 8 + 9);
    }
    assert_eq!(sim.steps_run.last(), Some(&TwoSlotStep::Single1));
    assert!(sim.drafter_resets_seen.is_empty());
}

#[test]
fn all_accept_reaches_al4_and_matches_greedy_oracle() {
    let mut target = TwoSlotState::new();
    let mut drafter = [LaneStateTracker::default(); LANES];
    // 1 first token + 3 * 4 = 13 generated tokens -> exactly 3 full Verify4 decode cycles, AL = 4.0.
    let reqs = [
        SpecRequest {
            id: "all0".into(),
            prompt: vec![10, 20, 30, 40],
            max_new: 13,
        },
        SpecRequest {
            id: "all1".into(),
            prompt: vec![50, 60, 70, 80],
            max_new: 13,
        },
    ];
    let no_ov = |_: usize, _: &[i32]| None;
    let sim = run_simulated_pair(
        0,
        &mut target,
        &mut drafter,
        reqs,
        [3, 4],
        [DraftPolicy::AlwaysHit, DraftPolicy::AlwaysHit],
        true,
        vec![],
        [&no_ov, &no_ov],
    );
    for j in 0..LANES {
        assert_eq!(sim.reports[j].generated.len(), 13);
        assert_eq!(sim.reports[j].decode_cycles, 3);
        assert_eq!(sim.reports[j].drafted, 9);
        assert_eq!(sim.reports[j].draft_accepted, 9);
        assert!((sim.reports[j].al - 4.0).abs() < 1e-9);
    }
    assert!(sim.steps_run.iter().all(|&s| s == TwoSlotStep::Verify4));
    assert_eq!(sim.steps_run.len(), 4); // 1 prefill + 3 decode
    assert_eq!(sim.drafter_full_calls, 3);
    assert_eq!(sim.drafter_ctx_calls, 0);
}

#[test]
fn mixed_pair_different_predictions_acceptance_eos_no_eos_and_budget() {
    let eos = 99999;
    // Lane 0 hits EOS at pos 10 (mid-prefix even when draft matches EOS!); Lane 1 hits max_new=15.
    let ov0 = |pos: usize, _: &[i32]| (pos == 10).then_some(eos);
    let no_ov = |_: usize, _: &[i32]| None;
    let reqs = [
        SpecRequest {
            id: "mix0".into(),
            prompt: vec![1, 2, 3, 4, 5, 6, 7, 8],
            max_new: 20,
        },
        SpecRequest {
            id: "mix1".into(),
            prompt: vec![9, 10, 11, 12, 13, 14, 15, 16],
            max_new: 15,
        },
    ];
    let mut target = TwoSlotState::new();
    let mut drafter = [LaneStateTracker::default(); LANES];
    let sim_eos = run_simulated_pair(
        0,
        &mut target,
        &mut drafter,
        reqs.clone(),
        [10, 20],
        [
            DraftPolicy::Pattern(&[3, 0, 2, 1]),
            DraftPolicy::Pattern(&[0, 3, 1, 2]),
        ],
        true,
        vec![eos],
        [&ov0, &no_ov],
    );
    assert!(sim_eos.reports[0].stopped_by_eos);
    assert_eq!(*sim_eos.reports[0].generated.last().unwrap(), eos);
    // prompt len 8 -> pos 7 emits gen[0], pos 8 -> gen[1], pos 9 -> gen[2], pos 10 -> gen[3] == eos.
    assert_eq!(sim_eos.reports[0].generated.len(), 4);
    assert!(!sim_eos.reports[1].stopped_by_eos);
    assert_eq!(sim_eos.reports[1].generated.len(), 15);

    // With `--no-eos` (stop_on_eos = false), lane 0 must emit `eos` and keep decoding to max_new=20!
    let mut target2 = TwoSlotState::new();
    let mut drafter2 = [LaneStateTracker::default(); LANES];
    let sim_no_eos = run_simulated_pair(
        1,
        &mut target2,
        &mut drafter2,
        reqs,
        [10, 20],
        [
            DraftPolicy::Pattern(&[3, 0, 2, 1]),
            DraftPolicy::Pattern(&[0, 3, 1, 2]),
        ],
        false,
        vec![eos],
        [&ov0, &no_ov],
    );
    assert!(!sim_no_eos.reports[0].stopped_by_eos);
    assert_eq!(sim_no_eos.reports[0].generated.len(), 20);
    assert_eq!(sim_no_eos.reports[0].generated[3], eos);

    // Direct accept_t cross-check verifies all d in 0..=3 and rejects any corrupted readback.
    let ids = [10, 20, 30, 40];
    assert_eq!(
        verify_device_accept(&ids, &[99, 30, 40, 50], 100, 0, 101, &[99, -1, -1, -1]).unwrap(),
        1
    );
    assert_eq!(
        verify_device_accept(&ids, &[20, 30, 40, 50], 100, 3, 104, &[20, 30, 40, 50]).unwrap(),
        4
    );
    assert!(verify_device_accept(&ids, &[20, 30, 40, 50], 100, 2, 104, &[20, 30, 40, 50]).is_err());
    assert!(verify_device_accept(&ids, &[20, 30, 40, 50], 100, 3, 105, &[20, 30, 40, 50]).is_err());
    assert!(verify_device_accept(&ids, &[20, 99, 40, 50], 100, 1, 102, &[20, 99, 0, -1]).is_err());
}

#[test]
fn tail_near_4096_switches_to_single1_and_resyncs_sibling_drafter_floor() {
    // Keep the sibling active past the first lane's single-row tail. The
    // sibling must resume verification from its actual committed cursor.
    let p0: Vec<i32> = (0..4091).map(|i| (i % 1000) + 10).collect();
    let p1: Vec<i32> = (0..4060).map(|i| (i % 900) + 20).collect();
    let mut target = TwoSlotState::new();
    let mut drafter = [LaneStateTracker::default(); LANES];
    let no_ov = |_: usize, _: &[i32]| None;
    let sim = run_simulated_pair(
        0,
        &mut target,
        &mut drafter,
        [
            SpecRequest {
                id: "tail0".into(),
                prompt: p0,
                max_new: 20,
            },
            SpecRequest {
                id: "mid1".into(),
                prompt: p1,
                max_new: 30,
            },
        ],
        [31, 37],
        [DraftPolicy::Pattern(&[1]), DraftPolicy::AlwaysMiss],
        true,
        vec![],
        [&no_ov, &no_ov],
    );
    // The first prediction and five remaining positions yield six tokens.
    assert_eq!(sim.reports[0].generated.len(), 6);
    assert_eq!(sim.reports[1].generated.len(), 30);
    // The three tail steps advance lane 1 from 4069 to 4072. Later,
    // the last token of its own budget also requires a single-row step.
    assert!(
        sim.drafter_resets_seen.contains(&(1, 4072)),
        "expected a reset at the committed cursor, got {:?}",
        sim.drafter_resets_seen
    );
    use TwoSlotStep::{Single1, Verify4};
    assert!(sim.steps_run.windows(4).any(|w| w == [Single1, Single1, Single1, Verify4]));
    assert_eq!(sim.steps_run.last(), Some(&Single1));
    // Also check exact prompt length 4095 and 4096 endpoints.
    let mut t2 = TwoSlotState::new();
    let mut d2 = [LaneStateTracker::default(); LANES];
    let sim_end = run_simulated_pair(
        1,
        &mut t2,
        &mut d2,
        [
            SpecRequest {
                id: "p4095".into(),
                prompt: (0..4095).map(|i| (i % 500) + 20).collect(),
                max_new: 5,
            },
            SpecRequest {
                id: "p4096".into(),
                prompt: (0..4096).map(|i| (i % 500) + 30).collect(),
                max_new: 5,
            },
        ],
        [41, 43],
        [DraftPolicy::AlwaysHit, DraftPolicy::AlwaysHit],
        true,
        vec![],
        [&no_ov, &no_ov],
    );
    assert_eq!(sim_end.reports[0].generated.len(), 2); // pos 4094 + pos 4095
    assert_eq!(sim_end.reports[1].generated.len(), 1); // pos 4095 only
}

#[test]
fn stale_sibling_parked_lane_and_multi_pair_parity_never_contaminate() {
    let mut target = TwoSlotState::new();
    let mut drafter = [LaneStateTracker::default(); LANES];
    let no_ov = |_: usize, _: &[i32]| None;

    // Pair 0: Lane 0 finishes at max_new=2 while Lane 1 continues for 25 tokens;
    // ensure odd parity carries cleanly into Pair 1 with zero state bleed.
    let sim0 = run_simulated_pair(
        0,
        &mut target,
        &mut drafter,
        [
            SpecRequest {
                id: "short0".into(),
                prompt: vec![1, 2, 3, 4],
                max_new: 2,
            },
            SpecRequest {
                id: "long1".into(),
                prompt: vec![5, 6, 7, 8],
                max_new: 25,
            },
        ],
        [51, 53],
        [DraftPolicy::AlwaysHit, DraftPolicy::Pattern(&[2, 1, 3, 0])],
        true,
        vec![],
        [&no_ov, &no_ov],
    );
    assert_eq!(sim0.reports[0].generated.len(), 2);
    assert_eq!(sim0.reports[1].generated.len(), 25);
    assert!(!target.slot(0).unwrap().active && !target.slot(1).unwrap().active);

    // Pair 1 starts at whatever parity Pair 0 ended on (even or odd).
    let sim1 = run_simulated_pair(
        1,
        &mut target,
        &mut drafter,
        [
            SpecRequest {
                id: "p1_0".into(),
                prompt: vec![10, 20, 30, 40, 50],
                max_new: 11,
            },
            SpecRequest {
                id: "p1_1".into(),
                prompt: vec![60, 70, 80],
                max_new: 9,
            },
        ],
        [61, 67],
        [DraftPolicy::Pattern(&[1, 3]), DraftPolicy::Pattern(&[3, 0])],
        true,
        vec![],
        [&no_ov, &no_ov],
    );
    assert_eq!(sim1.reports[0].generated.len(), 11);
    assert_eq!(sim1.reports[1].generated.len(), 9);

    // Parked lane drafter reset triggers cleanly if parked lane's drafter cursor hits > 4092.
    let mut t_wrap = TwoSlotState::new();
    let mut d_wrap = [LaneStateTracker::default(); LANES];
    let p_near_end: Vec<i32> = (0..4092).map(|i| (i % 700) + 10).collect();
    let sim_wrap = run_simulated_pair(
        2,
        &mut t_wrap,
        &mut d_wrap,
        [
            SpecRequest {
                id: "park_at_4092".into(),
                prompt: p_near_end,
                max_new: 1, // finishes at end of prefill (cursor 4092), then parks while lane 1 decodes!
            },
            SpecRequest {
                id: "active_sibling".into(),
                prompt: vec![7, 8, 9, 10],
                max_new: 20,
            },
        ],
        [71, 73],
        [DraftPolicy::AlwaysMiss, DraftPolicy::AlwaysMiss],
        true,
        vec![],
        [&no_ov, &no_ov],
    );
    assert_eq!(sim_wrap.reports[0].generated.len(), 1);
    assert_eq!(sim_wrap.reports[1].generated.len(), 20);

    // Stale/corrupted draft anchor or OOV prediction fails closed without mutating state.
    let mut t_err = TwoSlotState::new();
    t_err.admit_fresh(0).unwrap();
    t_err.admit_fresh(1).unwrap();
    let mut drv = PairDriver::new(
        0,
        [
            SpecRequest {
                id: "a".into(),
                prompt: vec![1, 2, 3, 4],
                max_new: 5,
            },
            SpecRequest {
                id: "b".into(),
                prompt: vec![5, 6, 7, 8],
                max_new: 5,
            },
        ],
        true,
        vec![],
    )
    .unwrap();
    let plan = drv.plan_step(&t_err, [0, 0]).unwrap().unwrap();
    // Out-of-vocab target prediction on lane 1 must fail closed without mutating lane 0.
    assert!(drv
        .apply_target(
            &plan,
            &t_err,
            [&[10, 11, 12, 13], &[10, 11, VOCAB as i32, 13]],
            [0, 0],
            [0, 0],
            1.0,
            1.0
        )
        .is_err());
    assert!(drv.lanes[0].generated.is_empty());
    assert!(drv.lanes[1].generated.is_empty());

    // Valid target output followed by corrupted drafter anchor must fail closed.
    let post = drv
        .apply_target(
            &plan,
            &t_err,
            [&[10, 11, 12, 13], &[20, 21, 22, 23]],
            [0, 0],
            [0, 0],
            1.0,
            1.0,
        )
        .unwrap();
    let bad_out = [
        LaneDraftOutput {
            anchor: 999,
            block_ids: [999; 8],
            k3_ids: [999, 1, 2, 3],
            next_cursor: 4,
        },
        LaneDraftOutput {
            anchor: 23,
            block_ids: [23; 8],
            k3_ids: [23, 1, 2, 3],
            next_cursor: 4,
        },
    ];
    assert!(drv.apply_drafter(&post, Some(bad_out), 0.5).is_err());
}

#[test]
fn asymmetric_prompt_lengths_prefill_and_overlap_decode_without_pad_leak() {
    let mut target = TwoSlotState::new();
    let mut drafter = [LaneStateTracker::default(); LANES];
    let no_ov = |_: usize, _: &[i32]| None;

    // Extreme asymmetry: L0 = 1 (3 padded rows on step 0, immediately enters K=3 decode on step 1!)
    // while L1 = 15 (still prefilling through step 3 with 1 padded row on step 3!).
    let sim = run_simulated_pair(
        0,
        &mut target,
        &mut drafter,
        [
            SpecRequest {
                id: "len1".into(),
                prompt: vec![42],
                max_new: 18,
            },
            SpecRequest {
                id: "len15".into(),
                prompt: (100..115).collect(),
                max_new: 14,
            },
        ],
        [83, 89],
        [
            DraftPolicy::Pattern(&[3, 1, 2, 0]),
            DraftPolicy::Pattern(&[2, 3, 0, 1]),
        ],
        true,
        vec![],
        [&no_ov, &no_ov],
    );
    assert_eq!(sim.reports[0].generated.len(), 18);
    assert_eq!(sim.reports[1].generated.len(), 14);
    assert_eq!(sim.reports[0].prefill_cycles, 1);
    assert_eq!(sim.reports[1].prefill_cycles, 4);

    // Classic asymmetric pair: L0 = 10, L1 = 7 (default bench prompt length).
    let sim2 = run_simulated_pair(
        1,
        &mut target,
        &mut drafter,
        [
            SpecRequest {
                id: "len10".into(),
                prompt: (200..210).collect(),
                max_new: 12,
            },
            SpecRequest {
                id: "len7".into(),
                prompt: DEFAULT_BENCH_PROMPT.to_vec(),
                max_new: 12,
            },
        ],
        [97, 101],
        [DraftPolicy::AlwaysHit, DraftPolicy::Pattern(&[1, 2])],
        true,
        vec![],
        [&no_ov, &no_ov],
    );
    assert_eq!(sim2.reports[0].generated.len(), 12);
    assert_eq!(sim2.reports[1].generated.len(), 12);
}

#[test]
fn refusal_fails_closed_on_sampled_non_b2_non4096_odd_lone_padded_and_draft_options() {
    let base = || SpecCliArgs {
        model_dir: Some(PathBuf::from("/model")),
        kernels_dir: Some(PathBuf::from("/kernels")),
        h6_path: Some(PathBuf::from("/h6.bin")),
        prompts_path: None,
        out_path: None,
        draft_model: Some(PathBuf::from("/draft")),
        draft_k: Some("3".into()),
        lanes: 2,
        max_ctx: 4096,
        max_new: 64,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: None,
        stop_on_eos: true,
    };
    assert!(validate_cli(base()).is_ok());

    for seed in [0, 42, u64::MAX] {
        let mut cfg = base();
        cfg.seed = Some(seed);
        assert!(validate_cli(cfg).err().is_some_and(|msg| msg.contains("--seed")));
    }

    // Non-B2 lanes (including default 8 and 1, 3, 4).
    for bad_lanes in [0, 1, 3, 4, 8, 64] {
        let mut a = base();
        a.lanes = bad_lanes;
        assert!(validate_cli(a).is_err(), "accepted lanes={bad_lanes}");
    }

    // Non-4096 context.
    for bad_ctx in [0, 2048, 4095, 8192, 16384] {
        let mut a = base();
        a.max_ctx = bad_ctx;
        assert!(validate_cli(a).is_err(), "accepted max_ctx={bad_ctx}");
    }

    // Sampled options (temperature, top_k, top_p, NaN/Inf).
    for bad_temp in [0.1, 0.7, -0.1, f32::NAN, f32::INFINITY] {
        let mut a = base();
        a.temperature = bad_temp;
        assert!(validate_cli(a).is_err(), "accepted temp={bad_temp}");
    }
    {
        let mut a = base();
        a.top_k = 40;
        assert!(validate_cli(a).is_err());
    }
    for bad_top_p in [0.9, 0.0, 1.1, f32::NAN] {
        let mut a = base();
        a.top_p = bad_top_p;
        assert!(validate_cli(a).is_err(), "accepted top_p={bad_top_p}");
    }

    // Draft options (missing model, empty model, missing K, wrong K, comma list).
    {
        let mut a = base();
        a.draft_model = None;
        assert!(validate_cli(a).is_err());
    }
    {
        let mut a = base();
        a.draft_model = Some(PathBuf::new());
        assert!(validate_cli(a).is_err());
    }
    {
        let mut a = base();
        a.draft_k = None;
        assert!(validate_cli(a).is_err());
    }
    for bad_k in ["", "0", "1", "2", "4", "7", "1,3", "1,3,7", "abc"] {
        let mut a = base();
        a.draft_k = Some(bad_k.into());
        assert!(validate_cli(a).is_err(), "accepted draft_k={bad_k}");
    }

    // max_new == 0 and missing required paths.
    {
        let mut a = base();
        a.max_new = 0;
        assert!(validate_cli(a).is_err());
    }
    {
        let mut a = base();
        a.model_dir = None;
        assert!(validate_cli(a).is_err());
    }
    {
        let mut a = base();
        a.kernels_dir = None;
        assert!(validate_cli(a).is_err());
    }
    {
        let mut a = base();
        a.h6_path = None;
        assert!(validate_cli(a).is_err());
    }

    // Odd / lone / empty / short-remainder request lists & bad prompts.
    let ok_req = |id: &str| SpecRequest {
        id: id.into(),
        prompt: vec![1, 2, 3],
        max_new: 8,
    };
    assert!(validate_requests(&[]).is_err());
    assert!(validate_requests(&[ok_req("lone")]).is_err());
    assert!(validate_requests(&[ok_req("a"), ok_req("b"), ok_req("rem")]).is_err());
    assert!(validate_requests(&[ok_req("a"), ok_req("b")]).is_ok());

    // Empty prompt, >4096 prompt, OOV token, max_new == 0.
    assert!(validate_requests(&[
        SpecRequest {
            id: "e".into(),
            prompt: vec![],
            max_new: 4
        },
        ok_req("b"),
    ])
    .is_err());
    assert!(validate_requests(&[
        SpecRequest {
            id: "big".into(),
            prompt: vec![1; 4097],
            max_new: 4
        },
        ok_req("b"),
    ])
    .is_err());
    assert!(validate_requests(&[
        SpecRequest {
            id: "oov".into(),
            prompt: vec![VOCAB as i32],
            max_new: 4
        },
        ok_req("b"),
    ])
    .is_err());
    assert!(validate_requests(&[
        SpecRequest {
            id: "z".into(),
            prompt: vec![1],
            max_new: 0
        },
        ok_req("b"),
    ])
    .is_err());

    // Strict JSONL refusals (sampled fields, max_new=0, bad draft_k, force_tokens, OOV).
    for bad_json in [
        r#"{"prompt_ids":[1,2],"max_new":0}"#,
        r#"{"prompt_ids":[1,2],"max_new":-3}"#,
        r#"{"prompt_ids":[1,2],"temperature":0.7}"#,
        r#"{"prompt_ids":[1,2],"top_k":10}"#,
        r#"{"prompt_ids":[1,2],"top_p":0.9}"#,
        r#"{"prompt_ids":[1,2],"force_tokens":[5]}"#,
        r#"{"prompt_ids":[1,2],"draft_k":7}"#,
        r#"{"prompt_ids":[1,2],"draft_k":3,"spec_k":7}"#,
        r#"{"prompt_ids":[1,2],"temperature":0,"temperature":1}"#,
        r#"{"prompt_ids":[1,2],"min_p":0.2}"#,
        r#"{"prompt_ids":[1,2],"id":1}"#,
        r#"{"prompt_ids":[1,2],"presence_penalty":1}"#,
        r#"{"prompt_ids":[248320]}"#,
        r#"{"prompt_ids":[-1]}"#,
    ] {
        assert!(
            parse_spec_jsonl_line(bad_json, 0, 16).is_err(),
            "accepted bad JSONL: {bad_json}"
        );
    }
    let good =
        parse_spec_jsonl_line(r#"{"id":"x","prompt_ids":[1,2,3],"max_new":12}"#, 0, 16).unwrap();
    assert_eq!(
        good,
        SpecRequest {
            id: "x".into(),
            prompt: vec![1, 2, 3],
            max_new: 12
        }
    );

    // Non-BF16 / non-routed model specs fail closed at plan build time.
    let mut fp8 = spec_35b();
    fp8.fp8_moe_experts = true;
    assert!(TwoSlotPlans::build(&fp8).is_err());
    let mut dense = spec_35b();
    dense.moe_routed = false;
    assert!(TwoSlotPlans::build(&dense).is_err());
}

#[test]
fn verify4_single_section_and_tap_non_overwrite_holds_and_rejects_violations() -> Result<()> {
    use super::super::super::{line_bytes, ROUTES};
    use super::plan::{
        verify_both_parities_single_program, verify_tap_writers_for_parity,
        verify_verify4_lowered_taps, verify_verify4_taps_and_single_section,
    };
    use crate::engine::qwen4::direct::planner::RowsPlan;

    let spec = spec_35b();
    let two_slot = TwoSlotPlans::build(&spec)?;
    let arena_bytes = two_slot.layout().bytes()
        + two_slot.scratch_bytes
        + two_slot.id_line_bytes
        + ROUTES
        + (4 << 20);
    let mut arena = Arena::hbm(HBM_BASE, arena_bytes)?;
    let model = arena.persistent(two_slot.layout().bytes(), CACHE_LINE)?;
    let scratch = arena.persistent(two_slot.scratch_bytes, CACHE_LINE)?;
    let id_lines = arena.persistent(two_slot.id_line_bytes, CACHE_LINE)?;
    let storage = arena.persistent(ROUTES, CACHE_LINE)?;

    let v_bindings = two_slot.verify.bind(model, scratch)?;
    let taps = TargetTapSources::from_rows_bindings(&v_bindings, B2_K3_TOTAL_ROWS)?;

    // Real Verify4 passes both graph/plan alias checks and lowered single-section checks on both parities.
    verify_verify4_taps_and_single_section(
        &two_slot.verify,
        model,
        scratch,
        id_lines,
        storage,
        taps,
    )?;

    // Intentional output and view aliases in the real Verify4 plan are preserved.
    let logits = v_bindings.tensor("logits", false)?;
    assert!(logits.overlaps(v_bindings.tensor("s0_logit_col", false)?));
    assert!(logits.overlaps(v_bindings.tensor("s1_logit_col", false)?));
    let qkvz = v_bindings.tensor("L0_qkvz", false)?;
    assert!(qkvz.overlaps(v_bindings.tensor("s0_L0_qkvz", false)?));
    assert!(qkvz.overlaps(v_bindings.tensor("s1_L0_qkvz", false)?));
    for tap in taps.layers {
        assert!(scratch.contains(tap));
    }
    assert!(model.contains(taps.embed_table));

    // Intentional read-only tap alias in scratch (no second writer) is preserved cleanly.
    let mut with_ro_alias = RowsPlan::build_two_slot_replay(&spec, 4)?;
    with_ro_alias.test_insert_read_only_activation_alias("L19_R_out_ro_alias", "L19_R_out")?;
    let ro_bindings = with_ro_alias.bind(model, scratch)?;
    assert_eq!(
        ro_bindings.tensor("L19_R_out_ro_alias", false)?,
        ro_bindings.tensor("L19_R_out", false)?
    );
    verify_verify4_taps_and_single_section(
        &with_ro_alias,
        model,
        scratch,
        id_lines,
        storage,
        taps,
    )?;

    // Real graph/plan + lowered Sequence independently catch overlapping writers of every op class:
    // 1) later TPC kernel reusing L19_R_out scratch,
    // 2) later dense MME GEMM partially overlapping L35_R_out at +4 KiB,
    // 3) later routed MoE CompactTrain overlapping L19_R_out,
    // 4) same-op second output (L24_ahc_xn) overlapping L23_R_out.
    let (clean_taps, clean_producers) = two_slot.verify.verify_two_slot_tap_spans(&v_bindings)?;
    let id_slice = id_lines.subspan(0, line_bytes(two_slot.verify.rows))?;
    let bound_owned = [
        model.subspan(0, two_slot.verify.layout.bytes())?,
        scratch.subspan(0, two_slot.verify.scratch_bytes)?,
        id_slice,
        storage,
    ];
    for (writer_tensor, tap_tensor, rel_off) in [
        ("L25_r_mid", "L19_R_out", 0u64),
        ("L36_ahc_dn", "L35_R_out", 4096u64),
        ("L36_qkvz", "L31_R_out", 0u64),
        ("L30_mw_GU", "L19_R_out", 0u64),
        ("L24_ahc_xn", "L23_R_out", 0u64),
    ] {
        let mut mutated = RowsPlan::build_two_slot_replay(&spec, 4)?;
        mutated.test_overlap_activation(writer_tensor, tap_tensor, rel_off)?;
        let mb = mutated.bind(model, scratch)?;
        assert!(
            mutated.verify_two_slot_tap_spans(&mb).is_err(),
            "graph check missed overwrite {writer_tensor} -> {tap_tensor} (+{rel_off})"
        );
        assert!(
            verify_verify4_taps_and_single_section(&mutated, model, scratch, id_lines, storage, taps)
                .is_err(),
            "joint check missed overwrite {writer_tensor} -> {tap_tensor} (+{rel_off})"
        );
        assert!(
            verify_verify4_lowered_taps(
                &mutated,
                mb,
                bound_owned,
                id_slice,
                storage,
                clean_taps,
                &clean_producers,
            )
            .is_err(),
            "lowered-op check missed overwrite {writer_tensor} -> {tap_tensor} (+{rel_off})"
        );
    }

    // Host-written scratch input `L1_ple_emb` overlapping any tap is also rejected fail-closed.
    let mut ple_overlap = RowsPlan::build_two_slot_replay(&spec, 4)?;
    ple_overlap.test_overlap_activation("L1_ple_emb", "L19_R_out", 0)?;
    let pb = ple_overlap.bind(model, scratch)?;
    assert!(ple_overlap.verify_two_slot_tap_spans(&pb).is_err());
    assert!(verify_verify4_taps_and_single_section(
        &ple_overlap,
        model,
        scratch,
        id_lines,
        storage,
        taps
    )
    .is_err());

    // Wrong geometry (Single1 instead of Verify4) and mismatched TargetTapSources fail closed.
    assert!(verify_verify4_taps_and_single_section(
        &two_slot.single,
        model,
        scratch,
        id_lines,
        storage,
        taps
    )
    .is_err());
    let mut swapped_taps = taps;
    swapped_taps.layers.swap(0, 1);
    assert!(verify_verify4_taps_and_single_section(
        &two_slot.verify,
        model,
        scratch,
        id_lines,
        storage,
        swapped_taps
    )
    .is_err());

    // Both parities must own exactly one prepared program before use.
    assert!(verify_both_parities_single_program(1, 1).is_ok());
    for (even, odd) in [(0, 1), (1, 0), (2, 1), (1, 2), (2, 2), (0, 0)] {
        assert!(
            verify_both_parities_single_program(even, odd).is_err(),
            "accepted non-single program counts ({even}, {odd})"
        );
    }

    // Per-parity writer audit rejects extra overlapping writer (even partial tail on odd=true),
    // partial span from producer, duplicate write, wrong producer name, and missing tap writer.
    let base_writes = || -> Vec<(&str, Span)> {
        clean_producers
            .iter()
            .zip(clean_taps)
            .map(|(name, span)| (name.as_str(), span))
            .collect()
    };
    verify_tap_writers_for_parity(false, &clean_taps, &clean_producers, base_writes())?;
    verify_tap_writers_for_parity(true, &clean_taps, &clean_producers, base_writes())?;

    let mut odd_tail_overwrite = base_writes();
    let tail = clean_taps[4].subspan(clean_taps[4].bytes() - CACHE_LINE, CACHE_LINE)?;
    odd_tail_overwrite.push(("L39_late_writer", tail));
    assert!(
        verify_tap_writers_for_parity(true, &clean_taps, &clean_producers, odd_tail_overwrite)
            .is_err()
    );

    let mut partial_prod = base_writes();
    partial_prod[1].1 = clean_taps[1].subspan(0, clean_taps[1].bytes() - CACHE_LINE)?;
    assert!(
        verify_tap_writers_for_parity(false, &clean_taps, &clean_producers, partial_prod).is_err()
    );

    let mut dup_prod = base_writes();
    dup_prod.push((clean_producers[2].as_str(), clean_taps[2]));
    assert!(verify_tap_writers_for_parity(false, &clean_taps, &clean_producers, dup_prod).is_err());

    let mut wrong_prod = base_writes();
    wrong_prod[0].0 = "L19_unexpected_writer";
    assert!(
        verify_tap_writers_for_parity(false, &clean_taps, &clean_producers, wrong_prod).is_err()
    );

    let mut missing_prod = base_writes();
    missing_prod.remove(3);
    assert!(
        verify_tap_writers_for_parity(true, &clean_taps, &clean_producers, missing_prod).is_err()
    );
    Ok(())
}

#[test]
fn runner_teardown_releases_all_resources_in_order_and_preserves_every_error() {
    use super::runner::release_runner_resources;

    let mut log = Vec::new();
    let errs = release_runner_resources(
        &mut log,
        Some("drafter"),
        Some("single"),
        Some("verify"),
        |d, s| {
            s.push(d);
            Ok(())
        },
        |p, s| {
            s.push(p);
            Ok(())
        },
    );
    assert!(errs.is_empty());
    assert_eq!(log, vec!["drafter", "single", "verify"]);

    // Teardown failure on drafter does not skip single or verify, and every error is preserved.
    let mut log2 = Vec::new();
    let errs2 = release_runner_resources(
        &mut log2,
        Some("drafter"),
        Some("single"),
        Some("verify"),
        |d, s| {
            s.push(d);
            Err("drafter boom".into())
        },
        |p, s| {
            s.push(p);
            if p == "verify" {
                Err("verify boom".into())
            } else {
                Ok(())
            }
        },
    );
    assert_eq!(log2, vec!["drafter", "single", "verify"]);
    assert_eq!(errs2.len(), 2);
    assert!(errs2[0].contains("drafter boom"));
    assert!(errs2[1].contains("verify boom"));

    // Partial init state (only panels built, no drafter yet) releases only built panels.
    let mut log3 = Vec::new();
    let errs3 = release_runner_resources(
        &mut log3,
        None::<&str>,
        Some("single"),
        Some("verify"),
        |d, s| {
            s.push(d);
            Ok(())
        },
        |p, s| {
            s.push(p);
            Ok(())
        },
    );
    assert!(errs3.is_empty());
    assert_eq!(log3, vec!["single", "verify"]);
}

#[test]
#[ignore = "authenticates all B=2 target and drafter release objects in GAUDIUM_KERNELS"]
fn joint_b2_spec_authenticates_all_target_and_drafter_release_objects() -> Result<()> {
    let spec = spec_35b();
    let dir = PathBuf::from(std::env::var("GAUDIUM_KERNELS")?);
    let two_slot = TwoSlotPlans::build(&spec)?;
    let mut draft = BatchedPlans::from_checkpoint(bare_checkpoint(), &spec, &[])?;
    draft.audit_images(&dir)?;
    let plan = B2SpecPlan::from_parts(two_slot, draft)?;
    let _libs = plan.audit_target(&dir)?;
    Ok(())
}

#[test]
fn paired_batch_ids_round_trip_in_one_json_line_per_completion() {
    use std::io::{Read, Seek};
    let dest = std::env::temp_dir().join(format!("gaudium-paired-id-{}", std::process::id()));
    let mut log = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&dest)
        .unwrap();
    std::fs::remove_file(dest).unwrap();
    let id = "λ\\pair\"a\t\n\r\u{0001}😀";
    let row = format!(r#"{{"id":{},"prompt_ids":[42]}}"#, crate::json::quote_json(id));
    let req = parse_spec_jsonl_line(&row, 1, 4).unwrap();
    assert_eq!(req.id, id);
    for (key, stop) in [(id, false), ("second", true)] {
        write_jsonl_result(&mut log, key, req.prompt.len(), &[7, 8], stop).unwrap();
    }
    log.rewind().unwrap();
    let mut raw = String::new();
    log.read_to_string(&mut raw).unwrap();
    assert_eq!(raw.lines().count(), 2);
    for (line, (key, stop)) in raw.lines().zip([(id, false), ("second", true)]) {
        let v = crate::json::parse_json(line).unwrap();
        assert_eq!(v.get("id").unwrap().as_str(), Some(key));
        assert_eq!(v.get("stopped_by_eos").unwrap().as_bool(), Some(stop));
        assert_eq!(v.get("prompt_tokens").unwrap().as_i64(), Some(1));
        let tokens = v.get("generated_ids").unwrap().as_array().unwrap();
        assert_eq!(tokens.iter().map(|x| x.as_i64().unwrap()).collect::<Vec<_>>(), [7, 8]);
    }
}
