//! Tests of the adapter: gradients, training steps and damaged checkpoints.

use super::*;

type Probe<'a> = (&'a [u32], usize, &'a [u32], &'a [f32]);
type Example<'a> = (&'a [u32], usize, &'a [u32], &'a [f32], u32);

fn heap_capacity_bytes(adapter: &Adapter) -> usize {
    (adapter.u.capacity()
        + adapter.u_m.capacity()
        + adapter.u_v.capacity()
        + adapter.v.capacity()
        + adapter.v_m.capacity()
        + adapter.v_v.capacity())
        * size_of::<f32>()
        + (adapter.u_steps.capacity() + adapter.v_steps.capacity()) * size_of::<u16>()
}

fn eval_ce_loss_f64(
    adapter: &Adapter,
    history: &[u32],
    position: usize,
    ids: &[u32],
    base: &[f32],
    target_idx: usize,
) -> f64 {
    let mut out = vec![0.0_f32; ids.len()];
    adapter
        .logits(history, position, ids, base, &mut out)
        .expect("logits must succeed");
    let max_l = out
        .iter()
        .map(|&v| v as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = out.iter().map(|&v| ((v as f64) - max_l).exp()).sum();
    let lse = max_l + sum_exp.ln();
    (lse - (out[target_idx] as f64)).max(0.0)
}

fn resign_checkpoint(buf: &mut [u8]) {
    let crc = checkpoint_crc64(buf);
    buf[40..48].copy_from_slice(&crc.to_le_bytes());
}

#[test]
fn exact_identity_at_init_and_gradient_live() {
    assert!((32..=128).contains(&MAX_RANK));

    for &rank in &[1, 4, 16, MAX_RANK] {
        let mut adapter = Adapter::new(rank, 0x1234_5678_9abc_def0).unwrap();
        assert_eq!(adapter.rank(), rank);
        assert_eq!(adapter.steps(), 0);
        assert!(adapter.u.iter().any(|&x| x != 0.0));
        assert!(adapter.v.iter().all(|&x| x == 0.0));
        assert!(adapter.cal_w.iter().all(|&x| x == 0.0));

        let cases: &[Probe<'_>] = &[
            (&[], 0, &[7], &[1.25]),
            (&[10, 20, 30], 0, &[100, 101, 102], &[2.5, -0.5, 0.25]),
            (
                &[1, 2, 3, 4, 5, 6, 7, 8],
                30,
                &[
                    10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
                ],
                &[
                    3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0,
                    -3.5, -4.0, -4.5,
                ],
            ),
            (&[0, u32::MAX], 15, &[0, u32::MAX], &[-1e10, 1e10]),
        ];

        for &(hist, pos, ids, base) in cases {
            let mut out = vec![999.0_f32; ids.len()];
            adapter.logits(hist, pos, ids, base, &mut out).unwrap();
            for i in 0..ids.len() {
                assert_eq!(
                    out[i].to_bits(),
                    base[i].to_bits(),
                    "rank={rank} pos={pos} idx={i} not bit-identical at init"
                );
            }
        }

        // Step 1: V and cal_w move immediately; step 2: U moves immediately.
        let ids = [500, 501, 502, 503];
        let base = [2.0, 0.2, -0.5, -1.0];
        let u_before = adapter.u.clone();
        let loss1 = adapter
            .train(&[11, 22, 33], 2, &ids, &base, 501, 0.05)
            .unwrap()
            .unwrap();
        assert!(loss1.is_finite() && loss1 > 0.0);
        assert_eq!(adapter.steps(), 1);
        assert!(
            adapter.v.iter().any(|&x| x != 0.0),
            "V must be gradient-live on step 1"
        );
        assert!(
            adapter.cal_w.iter().any(|&x| x != 0.0),
            "cal_w must be gradient-live on step 1"
        );
        assert_eq!(adapter.u, u_before, "U has zero step-1 grad when V=0");

        let loss2 = adapter
            .train(&[11, 22, 33], 2, &ids, &base, 501, 0.05)
            .unwrap()
            .unwrap();
        assert!(loss2.is_finite() && loss2 < loss1);
        assert_eq!(adapter.steps(), 2);
        assert_ne!(adapter.u, u_before, "U must be gradient-live by step 2");
    }
}

#[test]
fn finite_difference_gradients_match_analytic() {
    let mut adapter = Adapter::new(6, 42).unwrap();
    let history = [101, 202, 303, 202];
    let position = 5;
    let ids = [401, 202, 403, 404, 405];
    let base = [1.4, 0.9, 0.3, -0.4, -1.2];
    let target_idx = 2;

    // Warm up a few steps so cal_w, U, and V are all non-zero and interacting.
    for step in 0..6 {
        let tgt = ids[(step + 1) % ids.len()];
        adapter
            .train(&history, position, &ids, &base, tgt, 0.08)
            .unwrap()
            .unwrap();
    }

    let grads = adapter
        .compute_gradients(&history, position, &ids, &base, target_idx)
        .unwrap();
    let eps = 1e-3_f32;
    let rank = adapter.rank();

    // 1. Check all calibration weights cal_w.
    for k in 0..CAL_DIM {
        let mut plus = adapter.clone();
        let mut minus = adapter.clone();
        plus.cal_w[k] += eps;
        minus.cal_w[k] -= eps;
        let num = (eval_ce_loss_f64(&plus, &history, position, &ids, &base, target_idx)
            - eval_ce_loss_f64(&minus, &history, position, &ids, &base, target_idx))
            / (2.0 * eps as f64);
        let ana = grads.cal_grad[k];
        let err = (num - ana).abs();
        let tol = 2e-3 + 1e-2 * ana.abs().max(num.abs());
        assert!(
            err <= tol,
            "cal_w[{k}] finite diff mismatch: num={num}, ana={ana}, err={err}"
        );
    }

    // 2. Check active rows of U across all lanes.
    for p in 0..grads.ctx_x.len {
        let i = grads.ctx_x.idx[p] as usize;
        let xv = grads.ctx_x.val[p] as f64;
        for r in 0..rank {
            let mut plus = adapter.clone();
            let mut minus = adapter.clone();
            plus.u[i * rank + r] += eps;
            minus.u[i * rank + r] -= eps;
            let num = (eval_ce_loss_f64(&plus, &history, position, &ids, &base, target_idx)
                - eval_ce_loss_f64(&minus, &history, position, &ids, &base, target_idx))
                / (2.0 * eps as f64);
            let ana = xv * grads.d_a[r];
            let err = (num - ana).abs();
            let tol = 2e-3 + 1e-2 * ana.abs().max(num.abs());
            assert!(
                err <= tol,
                "U[{i},{r}] finite diff mismatch: num={num}, ana={ana}, err={err}"
            );
        }
    }

    // 3. Check a sample of active rows of V across all lanes.
    let mut checked_v = 0_usize;
    for word_idx in 0..CAND_MASK_WORDS {
        let mut word = grads.q_mask[word_idx];
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            word &= word - 1;
            let j = word_idx * 64 + bit;
            let qv = grads.q_acc[j];
            for r in 0..rank {
                let mut plus = adapter.clone();
                let mut minus = adapter.clone();
                plus.v[j * rank + r] += eps;
                minus.v[j * rank + r] -= eps;
                let num =
                    (eval_ce_loss_f64(&plus, &history, position, &ids, &base, target_idx)
                        - eval_ce_loss_f64(
                            &minus, &history, position, &ids, &base, target_idx,
                        ))
                        / (2.0 * eps as f64);
                let ana = qv * (grads.a[r] as f64);
                let err = (num - ana).abs();
                let tol = 2e-3 + 1e-2 * ana.abs().max(num.abs());
                assert!(
                    err <= tol,
                    "V[{j},{r}] finite diff mismatch: num={num}, ana={ana}, err={err}"
                );
            }
            checked_v += 1;
        }
    }
    assert!(
        checked_v >= 15,
        "expected many active V rows, got {checked_v}"
    );
}

#[test]
fn online_learning_bilinear_disambiguation_and_calibration() {
    // Pure long-range bilinear test: identical base logits AND identical immediate predecessor (20),
    // differing ONLY in lag-2/lag-3 history tokens. Neither cal_w nor (prev, cand) can solve this.
    let mut adapter = Adapter::new(8, 1337).unwrap();
    let ids = [9001, 9002, 9003, 9004];
    let base = [0.5, 0.5, 0.5, 0.5];
    let tasks: &[(&[u32], usize, u32)] = &[
        (&[10, 100, 20], 1, 9001),
        (&[11, 200, 20], 1, 9002),
        (&[12, 300, 20], 1, 9003),
        (&[13, 400, 20], 1, 9004),
    ];

    let mut init_loss = 0.0_f64;
    for &(hist, pos, tgt) in tasks {
        let idx = ids.iter().position(|&id| id == tgt).unwrap();
        init_loss += eval_ce_loss_f64(&adapter, hist, pos, &ids, &base, idx);
    }
    init_loss /= tasks.len() as f64;

    for _epoch in 0..40 {
        for &(hist, pos, tgt) in tasks {
            let loss = adapter
                .train(hist, pos, &ids, &base, tgt, 0.05)
                .unwrap()
                .unwrap();
            assert!(loss.is_finite());
        }
    }

    let mut final_loss = 0.0_f64;
    let mut out = [0.0_f32; 4];
    for &(hist, pos, tgt) in tasks {
        let idx = ids.iter().position(|&id| id == tgt).unwrap();
        final_loss += eval_ce_loss_f64(&adapter, hist, pos, &ids, &base, idx);
        adapter.logits(hist, pos, &ids, &base, &mut out).unwrap();
        let pred = out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(pred, idx, "adapter failed to disambiguate bilinear context");
    }
    final_loss /= tasks.len() as f64;
    assert!(
        final_loss < init_loss * 0.1,
        "expected >10x loss reduction: init={init_loss:.4}, final={final_loss:.4}"
    );

    // Position-dependent base-logit recalibration test.
    let mut cal_adapter = Adapter::new(4, 99).unwrap();
    let cal_ids = [1000, 2000, 3000];
    let cal_base = [2.2, 0.4, -1.0];
    let loss_before = eval_ce_loss_f64(&cal_adapter, &[50], 24, &cal_ids, &cal_base, 1);
    for _ in 0..40 {
        // At position 0, drafter rank-0 is right; at position 24, drafter rank-1 is right.
        cal_adapter
            .train(&[50], 0, &cal_ids, &cal_base, 1000, 0.05)
            .unwrap();
        cal_adapter
            .train(&[50], 24, &cal_ids, &cal_base, 2000, 0.05)
            .unwrap();
    }
    let loss_after = eval_ce_loss_f64(&cal_adapter, &[50], 24, &cal_ids, &cal_base, 1);
    assert!(loss_after < loss_before * 0.25);

    let mut out0 = [0.0_f32; 3];
    let mut out24 = [0.0_f32; 3];
    cal_adapter
        .logits(&[50], 0, &cal_ids, &cal_base, &mut out0)
        .unwrap();
    cal_adapter
        .logits(&[50], 24, &cal_ids, &cal_base, &mut out24)
        .unwrap();
    assert!(out0[0] > out0[1]);
    assert!(out24[1] > out24[0]);
}

#[test]
fn missing_target_returns_none_without_mutation() {
    let mut adapter = Adapter::new(8, 7).unwrap();
    adapter
        .train(&[1, 2], 0, &[10, 20, 30], &[1.0, 0.0, -1.0], 20, 0.05)
        .unwrap()
        .unwrap();
    let before = adapter.encode(true);
    let steps_before = adapter.steps();

    let res = adapter
        .train(&[1, 2], 0, &[10, 20, 30], &[1.0, 0.0, -1.0], 999, 0.05)
        .unwrap();
    assert_eq!(res, None);
    assert_eq!(adapter.steps(), steps_before);
    assert_eq!(adapter.encode(true), before);
}

#[test]
fn permutation_equivariance_logits_and_train() {
    let mut a = Adapter::new(8, 77).unwrap();
    let mut b = Adapter::new(8, 77).unwrap();

    let hist = [5, 15, 25];
    let ids_a = [101, 202, 303, 404, 505];
    let base_a = [1.5, 0.5, 0.5, -0.3, -1.8];
    let perm = [3, 0, 4, 2, 1];
    let ids_b: Vec<u32> = perm.iter().map(|&i| ids_a[i]).collect();
    let base_b: Vec<f32> = perm.iter().map(|&i| base_a[i]).collect();

    for step in 0..10 {
        let tgt = ids_a[step % ids_a.len()];
        let la = a
            .train(&hist, 3, &ids_a, &base_a, tgt, 0.04)
            .unwrap()
            .unwrap();
        let lb = b
            .train(&hist, 3, &ids_b, &base_b, tgt, 0.04)
            .unwrap()
            .unwrap();
        assert_eq!(la.to_bits(), lb.to_bits());
    }

    assert_eq!(a.encode(true), b.encode(true));

    let mut out_a = [0.0_f32; 5];
    let mut out_b = [0.0_f32; 5];
    a.logits(&hist, 3, &ids_a, &base_a, &mut out_a).unwrap();
    b.logits(&hist, 3, &ids_b, &base_b, &mut out_b).unwrap();
    for (pb, &pa) in perm.iter().enumerate() {
        assert_eq!(out_b[pb].to_bits(), out_a[pa].to_bits());
    }
}

#[test]
fn grow_preserves_outputs_and_optimizer_and_learns_new_lanes() {
    let mut adapter = Adapter::new(4, 555).unwrap();
    let probes: &[Probe<'_>] = &[
        (&[10, 20], 0, &[100, 101, 102, 103], &[1.2, 0.4, -0.2, -1.0]),
        (&[30, 40, 50], 7, &[200, 201, 202], &[0.1, 0.1, 0.1]),
        (&[], 29, &[300, 301], &[2.0, -2.0]),
    ];

    for _ in 0..15 {
        adapter
            .train(
                &[10, 20],
                0,
                &[100, 101, 102, 103],
                &[1.2, 0.4, -0.2, -1.0],
                102,
                0.05,
            )
            .unwrap();
    }

    let before_outs: Vec<Vec<u32>> = probes
        .iter()
        .map(|&(h, p, ids, base)| {
            let mut out = vec![0.0_f32; ids.len()];
            adapter.logits(h, p, ids, base, &mut out).unwrap();
            out.iter().map(|v| v.to_bits()).collect()
        })
        .collect();
    let before_u = adapter.u.clone();
    let before_um = adapter.u_m.clone();
    let before_uv = adapter.u_v.clone();
    let before_v = adapter.v.clone();
    let before_vm = adapter.v_m.clone();
    let before_vv = adapter.v_v.clone();
    let before_us = adapter.u_steps.clone();
    let before_vs = adapter.v_steps.clone();
    let before_steps = adapter.steps();

    // Grow from 4 -> 12 lanes.
    adapter.resize(12).unwrap();
    assert_eq!(adapter.rank(), 12);
    assert_eq!(adapter.steps(), before_steps);
    assert_eq!(
        heap_capacity_bytes(&adapter),
        Adapter::bytes_for(12).unwrap()
    );

    // Outputs must be bit-for-bit identical on all probes.
    for (k, &(h, p, ids, base)) in probes.iter().enumerate() {
        let mut out = vec![0.0_f32; ids.len()];
        adapter.logits(h, p, ids, base, &mut out).unwrap();
        let bits: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
        assert_eq!(bits, before_outs[k], "grow altered output on probe {k}");
    }

    // Old lanes 0..4 and their optimizer moments must be untouched; new lanes 4..12 have V=0.
    for i in 0..CTX_DIM {
        assert_eq!(&adapter.u[i * 12..i * 12 + 4], &before_u[i * 4..i * 4 + 4]);
        assert_eq!(
            &adapter.u_m[i * 12..i * 12 + 4],
            &before_um[i * 4..i * 4 + 4]
        );
        assert_eq!(
            &adapter.u_v[i * 12..i * 12 + 4],
            &before_uv[i * 4..i * 4 + 4]
        );
        assert!(adapter.u[i * 12 + 4..i * 12 + 12].iter().any(|&x| x != 0.0));
    }
    for j in 0..CAND_DIM {
        assert_eq!(&adapter.v[j * 12..j * 12 + 4], &before_v[j * 4..j * 4 + 4]);
        assert_eq!(
            &adapter.v_m[j * 12..j * 12 + 4],
            &before_vm[j * 4..j * 4 + 4]
        );
        assert_eq!(
            &adapter.v_v[j * 12..j * 12 + 4],
            &before_vv[j * 4..j * 4 + 4]
        );
        assert!(adapter.v[j * 12 + 4..j * 12 + 12].iter().all(|&x| x == 0.0));
    }
    for (before, after) in [
        (&before_us, &adapter.u_steps),
        (&before_vs, &adapter.v_steps),
    ] {
        for (old, row) in before
            .as_chunks::<4>()
            .0
            .iter()
            .zip(after.as_chunks::<12>().0)
        {
            assert_eq!(&row[..4], old);
            assert_eq!(&row[4..], &[0; 8]);
        }
    }

    // Shrinking right back to 4 before training new lanes drops the 8 idle lanes cleanly.
    let mut shrunk_back = adapter.clone();
    shrunk_back.resize(4).unwrap();
    assert_eq!(shrunk_back.u, before_u);
    assert_eq!(shrunk_back.v, before_v);
    assert_eq!(shrunk_back.u_m, before_um);
    assert_eq!(shrunk_back.v_m, before_vm);
    for (k, &(h, p, ids, base)) in probes.iter().enumerate() {
        let mut out = vec![0.0_f32; ids.len()];
        shrunk_back.logits(h, p, ids, base, &mut out).unwrap();
        let bits: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
        assert_eq!(bits, before_outs[k]);
    }

    // Continuing training activates the newly appended lanes 4..12.
    for _ in 0..10 {
        adapter
            .train(
                &[30, 40, 50],
                7,
                &[200, 201, 202],
                &[0.1, 0.1, 0.1],
                202,
                0.05,
            )
            .unwrap();
    }
    for r in 4..12 {
        let v_sq: f64 = (0..CAND_DIM)
            .map(|j| {
                let val = adapter.v[j * 12 + r] as f64;
                val * val
            })
            .sum();
        assert!(v_sq > 0.0, "newly appended lane {r} did not learn");
    }
}

#[test]
fn shrink_keeps_useful_lanes_and_reclaims_memory() {
    let mut adapter = Adapter::new(8, 2025).unwrap();
    let hist = [11, 22, 33];
    let ids = [700, 701, 702, 703];
    let base = [1.0, 0.5, 0.0, -0.5];

    for _ in 0..25 {
        adapter.train(&hist, 2, &ids, &base, 702, 0.05).unwrap();
    }

    // Artificially weaken lanes 0, 2, 5, 7 to verify shrink selects exact top-4 useful lanes (1, 3, 4, 6).
    let weak = [0_usize, 2, 5, 7];
    let strong = [1_usize, 3, 4, 6];
    for &r in &weak {
        for j in 0..CAND_DIM {
            adapter.v[j * 8 + r] *= 0.01;
        }
    }
    let strong_v_col1: Vec<f32> = (0..CAND_DIM).map(|j| adapter.v[j * 8 + 1]).collect();
    let strong_v_col6: Vec<f32> = (0..CAND_DIM).map(|j| adapter.v[j * 8 + 6]).collect();
    let loss_before = eval_ce_loss_f64(&adapter, &hist, 2, &ids, &base, 2);

    // No-op resize preserves everything.
    let snap = adapter.encode(true);
    adapter.resize(8).unwrap();
    assert_eq!(adapter.encode(true), snap);

    // Shrink 8 -> 4.
    adapter.resize(4).unwrap();
    assert_eq!(adapter.rank(), 4);
    assert_eq!(
        heap_capacity_bytes(&adapter),
        Adapter::bytes_for(4).unwrap()
    );

    // Retained lane 0 corresponds to old lane 1; retained lane 3 corresponds to old lane 6.
    let kept_v_col0: Vec<f32> = (0..CAND_DIM).map(|j| adapter.v[j * 4]).collect();
    let kept_v_col3: Vec<f32> = (0..CAND_DIM).map(|j| adapter.v[j * 4 + 3]).collect();
    assert_eq!(kept_v_col0, strong_v_col1);
    assert_eq!(kept_v_col3, strong_v_col6);
    let _ = strong;

    let loss_after = eval_ce_loss_f64(&adapter, &hist, 2, &ids, &base, 2);
    assert!(
        (loss_after - loss_before).abs() < 0.05,
        "shrinking weak lanes degraded loss unexpectedly: before={loss_before}, after={loss_after}"
    );
}

#[test]
fn encode_decode_resumable_and_inference_only_export() {
    let mut orig = Adapter::new(10, 0xfeed_face).unwrap();
    let seq: &[Example<'_>] = &[
        (
            &[1, 2, 3],
            0,
            &[10, 11, 12, 13],
            &[1.2, 0.3, -0.4, -1.1],
            11,
        ),
        (&[4, 5], 4, &[20, 21, 22], &[0.5, 0.5, 0.5], 22),
        (
            &[6, 7, 8, 9],
            12,
            &[30, 31, 32, 33, 34],
            &[2.0, 1.0, 0.0, -1.0, -2.0],
            31,
        ),
    ];

    for i in 0..18 {
        let (h, p, ids, base, tgt) = seq[i % seq.len()];
        orig.train(h, p, ids, base, tgt, 0.04).unwrap().unwrap();
    }

    // Full checkpoint round-trip + bit-exact training replay.
    let full_bytes = orig.encode(true);
    let mut resumed = Adapter::decode(&full_bytes).unwrap();
    assert_eq!(resumed.rank(), orig.rank());
    assert_eq!(resumed.steps(), orig.steps());
    assert_eq!(resumed.encode(true), full_bytes);
    assert_eq!(
        heap_capacity_bytes(&resumed),
        Adapter::bytes_for(10).unwrap()
    );

    let mut replay_orig = orig.clone();
    for i in 0..18 {
        let (h, p, ids, base, tgt) = seq[(i + 1) % seq.len()];
        let l1 = replay_orig
            .train(h, p, ids, base, tgt, 0.04)
            .unwrap()
            .unwrap();
        let l2 = resumed.train(h, p, ids, base, tgt, 0.04).unwrap().unwrap();
        assert_eq!(l1.to_bits(), l2.to_bits());
    }
    assert_eq!(replay_orig.encode(true), resumed.encode(true));

    // Inference-only export keeps the same logits without optimizer storage.
    let inf_bytes = orig.encode(false);
    assert!(
        inf_bytes.len() * 2 < full_bytes.len(),
        "inference export ({}) should be >2x smaller than full ({})",
        inf_bytes.len(),
        full_bytes.len()
    );

    let mut inf_decoded = Adapter::decode(&inf_bytes).unwrap();
    assert_eq!(inf_decoded.rank(), orig.rank());
    assert_eq!(inf_decoded.steps(), 0);
    assert!(!inf_decoded.has_optimizer());
    assert_eq!(
        heap_capacity_bytes(&inf_decoded),
        (CTX_DIM + CAND_DIM) * 10 * size_of::<f32>()
    );
    assert_eq!(inf_decoded.encode(false), inf_bytes);
    let mut fresh = Adapter::decode(&inf_decoded.encode(true)).unwrap();
    assert!(fresh.has_optimizer());
    assert!(fresh.u_steps.iter().chain(&fresh.v_steps).all(|&n| n == 0));
    let mut shrunk = inf_decoded.clone();
    shrunk.resize(4).unwrap();
    assert_eq!(heap_capacity_bytes(&shrunk), Adapter::bytes_for(4).unwrap());
    assert_eq!(inf_decoded.cal_step, 0);

    for &(h, p, ids, base, _) in seq {
        let mut o1 = vec![0.0_f32; ids.len()];
        let mut o2 = vec![0.0_f32; ids.len()];
        orig.logits(h, p, ids, base, &mut o1).unwrap();
        inf_decoded.logits(h, p, ids, base, &mut o2).unwrap();
        assert_eq!(
            o1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            o2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    // Freshly decoded inference export can cleanly resume training and resize.
    let loss_resumed = inf_decoded
        .train(seq[0].0, seq[0].1, seq[0].2, seq[0].3, seq[0].4, 0.03)
        .unwrap()
        .unwrap();
    assert!(loss_resumed.is_finite());
    assert_eq!(
        heap_capacity_bytes(&inf_decoded),
        Adapter::bytes_for(10).unwrap()
    );
    fresh
        .train(seq[0].0, seq[0].1, seq[0].2, seq[0].3, seq[0].4, 0.03)
        .unwrap();
    assert_eq!(fresh.encode(true), inf_decoded.encode(true));
    assert_eq!(inf_decoded.steps(), 1);
    inf_decoded.resize(14).unwrap();
    assert_eq!(inf_decoded.rank(), 14);
}

#[test]
fn bytes_for_accounts_exact_heap_across_ranks() {
    assert!(Adapter::bytes_for(0).is_err());
    assert!(Adapter::bytes_for(MAX_RANK + 1).is_err());
    assert!(Adapter::bytes_for(usize::MAX).is_err());

    let mut prev = 0;
    for rank in [1, 2, 4, 8, 16, 32, MAX_RANK] {
        let b = Adapter::bytes_for(rank).unwrap();
        assert!(b > prev);
        prev = b;
        let a = Adapter::new(rank, 1).unwrap();
        assert_eq!(heap_capacity_bytes(&a), b);
    }
    assert_eq!(adam_bias_correction(u64::from(u16::MAX)), (1., 1.));
    // Includes per-weight sparse clocks and both moment arrays.
    assert!(Adapter::bytes_for(MAX_RANK).unwrap() < 1024 * 1024);
}

#[test]
fn bad_inputs_rejected_without_panic_or_mutation() {
    assert!(Adapter::new(0, 1).is_err());
    assert!(Adapter::new(MAX_RANK + 1, 1).is_err());
    assert!(Adapter::new(usize::MAX, 1).is_err());

    let mut adapter = Adapter::new(4, 1).unwrap();
    let snap = adapter.encode(true);

    assert!(adapter.resize(0).is_err());
    assert!(adapter.resize(MAX_RANK + 1).is_err());

    let mut out1 = [0.0_f32; 1];
    let mut out2 = [0.0_f32; 2];
    let mut out17 = [0.0_f32; 17];
    let ids17: [u32; 17] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let base17 = [0.0_f32; 17];

    // Empty candidates, >16 candidates, mismatched lengths, duplicates, bad position, >8 history, non-finite base.
    assert!(adapter.logits(&[], 0, &[], &[], &mut []).is_err());
    assert!(adapter.logits(&[], 0, &ids17, &base17, &mut out17).is_err());
    assert!(adapter.logits(&[], 0, &[1, 2], &[0.0], &mut out2).is_err());
    assert!(adapter
        .logits(&[], 0, &[1, 2], &[0.0, 1.0], &mut out1)
        .is_err());
    assert!(adapter
        .logits(&[], 0, &[5, 5], &[0.0, 1.0], &mut out2)
        .is_err());
    assert!(adapter.logits(&[], 31, &[1], &[0.0], &mut out1).is_err());
    assert!(adapter
        .logits(&[], usize::MAX, &[1], &[0.0], &mut out1)
        .is_err());
    assert!(adapter
        .logits(&[1, 2, 3, 4, 5, 6, 7, 8, 9], 0, &[1], &[0.0], &mut out1)
        .is_err());
    assert!(adapter
        .logits(&[], 0, &[1, 2], &[f32::NAN, 0.0], &mut out2)
        .is_err());
    assert!(adapter
        .logits(&[], 0, &[1, 2], &[f32::INFINITY, 0.0], &mut out2)
        .is_err());
    assert!(adapter
        .logits(&[], 0, &[1, 2], &[f32::NEG_INFINITY, 0.0], &mut out2)
        .is_err());

    // Bad learning rates (even when target is absent, validation must fail first).
    for bad_lr in [0.0_f32, -0.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(adapter
            .train(&[], 0, &[1, 2], &[0.0, 1.0], 999, bad_lr)
            .is_err());
        assert!(adapter
            .train(&[], 0, &[1, 2], &[0.0, 1.0], 1, bad_lr)
            .is_err());
    }

    // Extreme base span that overflows f32 cross-entropy loss must error cleanly without mutating.
    assert!(adapter
        .train(&[], 0, &[1, 2], &[3.0e38, -3.0e38], 2, 0.01)
        .is_err());

    assert_eq!(
        adapter.encode(true),
        snap,
        "failed calls must not mutate adapter"
    );
}

#[test]
fn malicious_and_malformed_checkpoints_rejected() {
    let mut adapter = Adapter::new(4, 123).unwrap();
    adapter
        .train(&[1, 2], 1, &[10, 20, 30], &[1.0, 0.2, -0.5], 20, 0.05)
        .unwrap();
    let valid_full = adapter.encode(true);
    let valid_inf = adapter.encode(false);

    // Short / empty / truncated / trailing garbage.
    assert!(Adapter::decode(&[]).is_err());
    assert!(Adapter::decode(&valid_inf[..10]).is_err());
    assert!(Adapter::decode(&valid_inf[..valid_inf.len() - 1]).is_err());
    assert!(Adapter::decode(&valid_full[..valid_full.len() - 1]).is_err());
    let mut with_extra = valid_inf.clone();
    with_extra.push(0);
    assert!(Adapter::decode(&with_extra).is_err());

    // Header-only malicious huge rank / dimensions (must reject immediately without allocating).
    let mut malicious_hdr = valid_inf[..CHECKPOINT_HEADER_LEN].to_vec();
    malicious_hdr[8..10].copy_from_slice(&u16::MAX.to_le_bytes()); // rank = 65535
    assert!(Adapter::decode(&malicious_hdr).is_err());

    let mut malicious_zero_rank = valid_inf.clone();
    malicious_zero_rank[8..10].copy_from_slice(&0_u16.to_le_bytes());
    resign_checkpoint(&mut malicious_zero_rank);
    assert!(Adapter::decode(&malicious_zero_rank).is_err());

    let mut malicious_over_rank = valid_inf.clone();
    malicious_over_rank[8..10].copy_from_slice(&((MAX_RANK + 1) as u16).to_le_bytes());
    resign_checkpoint(&mut malicious_over_rank);
    assert!(Adapter::decode(&malicious_over_rank).is_err());

    let mut bad_magic = valid_inf.clone();
    bad_magic[0] = b'X';
    resign_checkpoint(&mut bad_magic);
    assert!(Adapter::decode(&bad_magic).is_err());

    let mut bad_ver = valid_inf.clone();
    bad_ver[4..6].copy_from_slice(&2_u16.to_le_bytes());
    resign_checkpoint(&mut bad_ver);
    assert!(Adapter::decode(&bad_ver).is_err());

    let mut bad_flags = valid_inf.clone();
    bad_flags[6] = 0x80;
    resign_checkpoint(&mut bad_flags);
    assert!(Adapter::decode(&bad_flags).is_err());

    let mut bad_reserved = valid_inf.clone();
    bad_reserved[7] = 1;
    resign_checkpoint(&mut bad_reserved);
    assert!(Adapter::decode(&bad_reserved).is_err());

    let mut bad_ctx = valid_inf.clone();
    bad_ctx[10..12].copy_from_slice(&u16::MAX.to_le_bytes());
    resign_checkpoint(&mut bad_ctx);
    assert!(Adapter::decode(&bad_ctx).is_err());

    let mut bad_cand = valid_inf.clone();
    bad_cand[12..14].copy_from_slice(&1234_u16.to_le_bytes());
    resign_checkpoint(&mut bad_cand);
    assert!(Adapter::decode(&bad_cand).is_err());

    let mut bad_cal = valid_inf.clone();
    bad_cal[14..16].copy_from_slice(&99_u16.to_le_bytes());
    resign_checkpoint(&mut bad_cal);
    assert!(Adapter::decode(&bad_cal).is_err());

    let mut bad_next_lane = valid_inf.clone();
    bad_next_lane[24..32].copy_from_slice(&2_u64.to_le_bytes()); // < rank 4
    resign_checkpoint(&mut bad_next_lane);
    assert!(Adapter::decode(&bad_next_lane).is_err());

    // Single bit-flip without re-signing fails CRC-64.
    let mut flipped = valid_full.clone();
    flipped[CHECKPOINT_HEADER_LEN + 17] ^= 0x01;
    assert!(Adapter::decode(&flipped).is_err());

    // Re-signed checkpoints containing NaN, +Inf, -Inf, or out-of-range weight in cal_w / U / V.
    for bad_val in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        MAX_WEIGHT_ABS + 1.0,
    ] {
        let mut tampered = valid_inf.clone();
        tampered[CHECKPOINT_HEADER_LEN..CHECKPOINT_HEADER_LEN + 4]
            .copy_from_slice(&bad_val.to_le_bytes());
        resign_checkpoint(&mut tampered);
        assert!(Adapter::decode(&tampered).is_err());
    }

    // Re-signed full checkpoint with negative Adam second moment `v < 0` must be rejected.
    let weights_bytes = (CAL_DIM + (CTX_DIM + CAND_DIM) * 4) * 4;
    let cal_v_offset = CHECKPOINT_HEADER_LEN + weights_bytes + 8 + CAL_DIM * 4;
    let mut neg_v = valid_full.clone();
    neg_v[cal_v_offset..cal_v_offset + 4].copy_from_slice(&(-1e-6_f32).to_le_bytes());
    resign_checkpoint(&mut neg_v);
    assert!(Adapter::decode(&neg_v).is_err());

    // Re-signed full checkpoint with step counter exceeding total steps must be rejected.
    let cal_step_offset = CHECKPOINT_HEADER_LEN + weights_bytes;
    let mut bad_step = valid_full.clone();
    bad_step[cal_step_offset..cal_step_offset + 8]
        .copy_from_slice(&(adapter.steps() + 1).to_le_bytes());
    resign_checkpoint(&mut bad_step);
    assert!(Adapter::decode(&bad_step).is_err());
}

#[test]
fn no_raw_token_ids_stored_in_checkpoints() {
    let mut adapter = Adapter::new(8, 31415).unwrap();
    let sentinels: [u32; 4] = [0x1357_9bdf, 0xcafe_babe, 0xdead_beef, 0x2468_ace0];
    let base = [1.0, 0.5, 0.0, -0.5];

    for _ in 0..20 {
        adapter
            .train(&sentinels, 3, &sentinels, &base, sentinels[2], 0.05)
            .unwrap();
    }

    for optimizer in [false, true] {
        let bytes = adapter.encode(optimizer);
        for &tok in &sentinels {
            let le = tok.to_le_bytes();
            let be = tok.to_be_bytes();
            assert!(
                !bytes.windows(4).any(|w| w == le || w == be),
                "raw sentinel token 0x{tok:08x} found in encoded checkpoint (optimizer={optimizer})"
            );
        }
    }
}

#[test]
fn single_candidate_and_stress_stability() {
    let mut adapter = Adapter::new(16, 8080).unwrap();

    // Single candidate edge case.
    let mut out1 = [0.0_f32; 1];
    adapter.logits(&[42], 0, &[77], &[1.5], &mut out1).unwrap();
    assert_eq!(out1[0].to_bits(), 1.5_f32.to_bits());
    assert_eq!(
        adapter.train(&[42], 0, &[77], &[1.5], 77, 0.05).unwrap(),
        Some(0.0)
    );
    assert_eq!(adapter.steps(), 1);
    assert_eq!(
        adapter.train(&[42], 0, &[77], &[1.5], 88, 0.05).unwrap(),
        None
    );
    assert_eq!(adapter.steps(), 1);

    // Aggressive 300-step stress test across varying sizes, positions, histories, and high lr.
    let mut state = 0x1234_5678_u64;
    for step in 0..300_u64 {
        state = mix64(state ^ step);
        let n = ((state as usize) % MAX_CANDIDATES) + 1;
        let h_len = ((state >> 8) as usize) % (MAX_HISTORY + 1);
        let pos = ((state >> 16) as usize) % (MAX_POSITION + 1);

        let mut hist = Vec::with_capacity(h_len);
        for k in 0..h_len {
            hist.push((mix64(state ^ (k as u64)) & 0x3ffff) as u32);
        }
        let mut ids = Vec::with_capacity(n);
        let mut base = Vec::with_capacity(n);
        for k in 0..n {
            let tok = ((mix64(state.wrapping_add(k as u64 * 17)) & 0x3ffff) as u32)
                .wrapping_add((k as u32) << 18);
            ids.push(tok);
            let b = (((mix64(state ^ (k as u64 * 31)) & 0xffff) as f32) / 65535.0 - 0.5) * 10.0;
            base.push(b);
        }
        let target = ids[((state >> 24) as usize) % n];
        let loss = adapter
            .train(&hist, pos, &ids, &base, target, 0.5)
            .unwrap()
            .unwrap();
        assert!(loss.is_finite() && loss >= 0.0);

        let mut out = vec![0.0_f32; n];
        adapter.logits(&hist, pos, &ids, &base, &mut out).unwrap();
        for i in 0..n {
            assert!(out[i].is_finite());
            assert!(
                (out[i] - base[i]).abs() <= MAX_RESIDUAL + 1e-4,
                "residual exceeded safety bound: {}",
                out[i] - base[i]
            );
        }
    }

    // All internal weights and moments must stay finite and bounded.
    assert!(adapter
        .u
        .iter()
        .all(|&x| x.is_finite() && x.abs() <= MAX_WEIGHT_ABS));
    assert!(adapter
        .v
        .iter()
        .all(|&x| x.is_finite() && x.abs() <= MAX_WEIGHT_ABS));
    assert!(adapter
        .cal_w
        .iter()
        .all(|&x| x.is_finite() && x.abs() <= MAX_WEIGHT_ABS));
    assert!(adapter.u_v.iter().all(|&x| x.is_finite() && x >= 0.0));
    assert!(adapter.v_v.iter().all(|&x| x.is_finite() && x >= 0.0));
    assert!(adapter.cal_v.iter().all(|&x| x.is_finite() && x >= 0.0));
}

#[test]
fn shift_invariant_extreme_base_and_extreme_lr_stability() {
    // Huge identical base logits must not suffer catastrophic cancellation in log-softmax.
    let mut adapter = Adapter::new(4, 909).unwrap();
    let loss = adapter
        .train(&[1, 2], 0, &[10, 20], &[1.0e38, 1.0e38], 10, 0.01)
        .unwrap()
        .unwrap();
    assert!(
        (loss as f64 - std::f64::consts::LN_2).abs() < 1e-5,
        "expected ln(2) loss at huge equal base logits, got {loss}"
    );
    // Step 1 had V=0 so U rows must not have burned u_steps yet.
    assert!(adapter.u_steps.iter().all(|&s| s == 0));

    // Step 2 activates U rows and gives them exact step-1 count.
    let loss2 = adapter
        .train(&[1, 2], 0, &[10, 20], &[1.0, 1.0], 10, 0.01)
        .unwrap()
        .unwrap();
    assert!(loss2.is_finite());
    assert!(adapter.u_steps.contains(&1));
    assert!(adapter.u_steps.iter().all(|&s| s <= 1));

    // Extreme positive learning rates stay finite and bounded.
    for lr in [1.0e-12_f32, 1.0e20_f32] {
        let l = adapter
            .train(&[1, 2], 1, &[10, 20, 30], &[1.0, 0.0, -1.0], 20, lr)
            .unwrap()
            .unwrap();
        assert!(l.is_finite());
        assert!(adapter
            .u
            .iter()
            .all(|&x| x.is_finite() && x.abs() <= MAX_WEIGHT_ABS));
        assert!(adapter
            .v
            .iter()
            .all(|&x| x.is_finite() && x.abs() <= MAX_WEIGHT_ABS));
        assert!(adapter
            .cal_w
            .iter()
            .all(|&x| x.is_finite() && x.abs() <= MAX_WEIGHT_ABS));
    }
}

#[test]
fn rare_features_in_new_lanes_start_on_their_first_actual_update() {
    let mut a = Adapter::new(1, 42).unwrap();
    let train = |a: &mut Adapter, x: u32| {
        a.train(&[x], 0, &[x + 1, x + 2], &[0.0, 0.1], x + 1, 0.0001)
            .unwrap()
            .unwrap();
    };
    for _ in 0..16 {
        train(&mut a, 77);
    }
    a.resize(2).unwrap();
    for _ in 0..32 {
        train(&mut a, 91);
    }
    let untouched: Vec<_> = a
        .v_steps
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
        .filter_map(|(i, r)| (r[0] >= 16 && r[1] == 0).then_some(i))
        .collect();
    assert!(!untouched.is_empty());
    train(&mut a, 77);
    for i in untouched {
        let k = i * 2 + 1;
        assert_eq!(a.v_steps[k], 1);
        assert!((a.v[k].abs() - 0.0001).abs() < 1e-6);
    }
}

#[test]
fn grow_shrink_grow_cycles_and_seed_determinism() {
    let a1 = Adapter::new(6, 777).unwrap();
    let a2 = Adapter::new(6, 777).unwrap();
    let a3 = Adapter::new(6, 778).unwrap();
    assert_eq!(a1.encode(true), a2.encode(true));
    assert_ne!(a1.u, a3.u);

    // Shrink on freshly initialized adapter (tie-breaking) keeps lower indices deterministically.
    let mut a = a1.clone();
    let orig_u_col0: Vec<f32> = (0..CTX_DIM).map(|i| a.u[i * 6]).collect();
    let orig_u_col1: Vec<f32> = (0..CTX_DIM).map(|i| a.u[i * 6 + 1]).collect();
    a.resize(2).unwrap();
    let kept_u_col0: Vec<f32> = (0..CTX_DIM).map(|i| a.u[i * 2]).collect();
    let kept_u_col1: Vec<f32> = (0..CTX_DIM).map(|i| a.u[i * 2 + 1]).collect();
    assert_eq!(kept_u_col0, orig_u_col0);
    assert_eq!(kept_u_col1, orig_u_col1);

    // Growing back after shrinking uses fresh lane IDs distinct from original lanes 2..6.
    a.resize(6).unwrap();
    assert_eq!(a.next_lane_id, 10);
    let new_u_col2: Vec<f32> = (0..CTX_DIM).map(|i| a.u[i * 6 + 2]).collect();
    let old_u_col2: Vec<f32> = (0..CTX_DIM).map(|i| a1.u[i * 6 + 2]).collect();
    assert_ne!(new_u_col2, old_u_col2);
}
