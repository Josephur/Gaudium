//! Tests of the top-64 readout against the whole row.

use super::*;
use crate::sampler::SampleResult;
use crate::{
    fp8::f32_to_bf16_rne,
    logprobs::LogprobTap,
    sampler::{sample_row, SampleParams, BLK},
    sampler_penalty::{Bias, Penalties, TokenMask},
};
use g2cf_exec::{
    arena::{Arena, SRAM_BYTES},
    kernel::Kernel,
};
use std::io::Cursor;

fn assert_sample_result_bit_identical(got: SampleResult, want: SampleResult, ctx: &str) {
    assert_eq!(got.token, want.token, "{ctx}: token mismatch");
    assert_eq!(got.tau_key, want.tau_key, "{ctx}: tau_key mismatch");
    assert_eq!(
        got.thr.to_bits(),
        want.thr.to_bits(),
        "{ctx}: thr bits mismatch"
    );
    assert_eq!(got.state.lo, want.state.lo, "{ctx}: state.lo mismatch");
    assert_eq!(got.state.hi, want.state.hi, "{ctx}: state.hi mismatch");
    assert_eq!(
        got.state.done, want.state.done,
        "{ctx}: state.done mismatch"
    );
    assert_eq!(
        got.state.target.to_bits(),
        want.state.target.to_bits(),
        "{ctx}: state.target bits mismatch"
    );
    assert_eq!(
        got.state.max_logit.to_bits(),
        want.state.max_logit.to_bits(),
        "{ctx}: state.max_logit bits mismatch"
    );
    assert_eq!(
        got.z_best.to_bits(),
        want.z_best.to_bits(),
        "{ctx}: z_best bits mismatch"
    );
    assert_eq!(got.second, want.second, "{ctx}: second mismatch");
    assert_eq!(
        got.z_second.to_bits(),
        want.z_second.to_bits(),
        "{ctx}: z_second bits mismatch"
    );
}

fn synthetic_row(vocab: usize, seed: u64) -> Vec<u16> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    let mut row = Vec::with_capacity(vocab);
    for i in 0..vocab {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let h = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        // Background logits in [-12.0, -2.0]; sparse peaks injected below.
        let bg = -12.0f32 + ((h & 0xFFFF) as f32 / 65535.0) * 10.0;
        row.push(f32_to_bf16_rne(bg));
        if i % 4099 == 17 {
            let peak = 2.0f32 + (((h >> 16) & 0xFF) as f32) * 0.05;
            row[i] = f32_to_bf16_rne(peak);
        }
    }
    row
}

#[test]
fn measured_d2h_and_ipc_footprints_confirm_compact_reduction() {
    let f1 = D2hFootprint::for_rows(1);
    assert_eq!(f1.full_d2h_bytes, 496_640);
    assert_eq!(f1.shortlist_d2h_bytes, 768);
    assert_eq!(f1.full_ipc_bytes, 496_649);
    assert_eq!(f1.shortlist_ipc_bytes, 405);
    assert!(f1.d2h_reduction_ratio() > 646.0);
    assert!(f1.ipc_reduction_ratio() > 1225.0);

    let f8 = D2hFootprint::for_rows(8);
    assert_eq!(f8.full_d2h_bytes, 3_973_120);
    assert_eq!(f8.shortlist_d2h_bytes, 6_144);
    assert_eq!(f8.full_ipc_bytes, 8 * 496_649);
    assert_eq!(f8.shortlist_ipc_bytes, 8 * 405);

    // The reserved scratch includes page rounding.
    assert_eq!(ScratchLayout::for_max_rows(1).unwrap().total_bytes, 20_480);
    assert_eq!(ScratchLayout::for_max_rows(8).unwrap().total_bytes, 155_648);
    assert_eq!(reserved_bytes(1), 20_480);
    assert_eq!(reserved_bytes(8), 155_648);
}

#[test]
fn all_65536_bf16_patterns_biject_or_latch_nonfinite_identically() {
    let mut finite_count = 0usize;
    let mut nonfinite_count = 0usize;
    let mut prev_pos_key = None;
    for raw in 0u16..=u16::MAX {
        let u = raw as i16;
        let is_nf = (u & 0x7F80) == 0x7F80;
        assert_eq!(is_nf, is_nonfinite_bf16(raw));
        if is_nf {
            nonfinite_count += 1;
            continue;
        }
        finite_count += 1;
        // Exact Stage-1 signed key -> packed code -> Stage-1 out_k -> Stage-2 decode.
        let ks: i16 = if u < 0 { u ^ 0x7FFF } else { u };
        let code = (i32::from(ks) << 16) | 0xFFFF;
        assert!(code > NEG_CODE, "finite {raw:#06x} collided with NEG_CODE");
        let out_k = ((code >> 16) & 0xFFFF) ^ 0x8000;
        assert_eq!(
            out_k,
            key_of_bits(u32::from(raw)),
            "key mismatch at {raw:#06x}"
        );
        assert!(is_valid_finite_key(out_k));
        let dec = if (out_k & 0x8000) == 0 {
            ((out_k ^ 0xFFFF) & 0xFFFF) as u16
        } else {
            (out_k & 0x7FFF) as u16
        };
        assert_eq!(dec, raw, "round-trip failed for {raw:#06x}");
        if raw <= 0x7F7F {
            if let Some(pk) = prev_pos_key {
                assert!(out_k > pk);
            }
            prev_pos_key = Some(out_k);
        }
    }
    assert_eq!(finite_count, 65_280);
    assert_eq!(nonfinite_count, 256);
    // -0.0 and +0.0 remain distinct keys with key(-0.0) < key(+0.0).
    assert_eq!(key_of_bits(0x8000), 0x7FFF);
    assert_eq!(key_of_bits(0x0000), 0x8000);
}

#[test]
fn full_vocab_shortlist_is_bit_identical_to_sample_row_on_benchmark_settings() {
    let mut row = synthetic_row(SHORTLIST_VOCAB, 42);
    // At k=64 there must be no tie spilling past the last candidate.
    // The sparse peaks above provide 61 unique positions. Add three more.
    for i in 0..3 {
        row[800 + i] = f32_to_bf16_rne(2.0 + i as f32);
    }
    let sl = extract_shortlist_cpu(&row, SHORTLIST_CH);
    assert!(!sl.nonfinite);
    assert_eq!(sl.valid_count, SHORTLIST_K as u32);
    sl.validate(SHORTLIST_VOCAB).unwrap();

    // Device and wire round-trips preserve every bit.
    let dev_bytes = sl.to_device_bytes();
    assert_eq!(dev_bytes.len() as u64, SHORTLIST_ROW_BYTES);
    assert_eq!(
        ShortlistRow::from_device_bytes(&dev_bytes, SHORTLIST_VOCAB).unwrap(),
        sl
    );
    let mut wire = Vec::new();
    sl.write_wire(&mut wire).unwrap();
    assert_eq!(wire.len(), SHORTLIST_WIRE_MAX_BYTES);
    assert_eq!(
        ShortlistRow::read_wire(&mut Cursor::new(&wire), SHORTLIST_VOCAB).unwrap(),
        sl
    );

    let cases = [
        (0.65f32, 32u64, 0.90f32, 0.0f32, 12731u64),
        (0.25, 5, 0.99, 0.0, 12732),
        (0.76, 32, 0.93, 0.0, 109),
        (0.80, 40, 0.95, 0.05, 8379),
        (1.00, 64, 0.95, 0.02, 8380),
        (0.60, 1, 1.00, 0.0, 8381),
        (0.55, 40, 1.00, 0.10, 8382),
    ];
    for &(temperature, top_k, top_p, min_p, seed) in &cases {
        let params = GenParams {
            temperature,
            top_k,
            top_p,
            min_p,
            seed,
            ..GenParams::default()
        };
        assert!(eligible(&params, SHORTLIST_VOCAB as u64));
        let dev = SampleParams {
            temperature,
            top_k,
            top_p,
            min_p,
            seed,
            coupled: true,
            draft_trunc: true,
        }
        .to_dev(SHORTLIST_VOCAB as u64);
        for pos in [0u32, 1, 17, 63, 2047, 4095] {
            let want = sample_row(&row, &dev, 0, pos, true);
            let got = match pick_from_shortlist(&params, SHORTLIST_VOCAB, &sl, u64::from(pos))
                .unwrap()
            {
                ShortlistOutcome::Exact(res) => res,
                other => panic!(
                    "expected Exact for T={temperature} k={top_k} p={top_p} min_p={min_p} pos={pos}, got {other:?}"
                ),
            };
            assert_sample_result_bit_identical(
                got,
                want,
                &format!("T={temperature} k={top_k} p={top_p} min_p={min_p} pos={pos}"),
            );
        }
    }
}

#[test]
fn top_p_reduction_order_matches_reduce64_when_candidates_collide_in_blocks_and_lanes() {
    // Place all top-48 candidates inside the same 1024-token block (block 7) AND colliding
    // on the same 64-lane indices across q=0..8 and h=0..2, plus a second cluster in block 242
    // (the half-size final 512-token block of Qwen4!).
    let mut row = vec![f32_to_bf16_rne(-20.0); SHORTLIST_VOCAB];
    let mut peaks = Vec::new();
    // Block 7: hit lanes 0, 1, 17, 63 across multiple q and h=0,1.
    for q in 0..8usize {
        for h in 0..2usize {
            peaks.push(7 * BLK + 128 * q + 2 * 17 + h);
            peaks.push(7 * BLK + 128 * q + 2 * 0 + h);
        }
    }
    // Final block 242 (only 512 tokens = 4 * 128): hit lanes 5 and 63.
    for q in 0..4usize {
        for h in 0..2usize {
            peaks.push(242 * BLK + 128 * q + 2 * 5 + h);
            peaks.push(242 * BLK + 128 * q + 2 * 63 + h);
        }
    }
    assert_eq!(peaks.len(), 48);
    for (idx, &v) in peaks.iter().enumerate() {
        // Distinct close logits so Phase B top_p sums many non-zero weights per lane.
        let val = 8.0f32 - (idx as f32) * 0.0625;
        row[v] = f32_to_bf16_rne(val);
    }

    let sl = extract_shortlist_cpu(&row, SHORTLIST_CH);
    for &(top_k, top_p) in &[
        (48u64, 0.50f32),
        (48, 0.75),
        (48, 0.90),
        (48, 0.95),
        (48, 0.999),
        (32, 0.85),
    ] {
        let dev = SampleParams {
            temperature: 0.7,
            top_k,
            top_p,
            min_p: 0.0,
            seed: 999,
            coupled: true,
            draft_trunc: true,
        }
        .to_dev(SHORTLIST_VOCAB as u64);
        for pos in [0u32, 5, 123] {
            let want = sample_row(&row, &dev, 0, pos, true);
            let ShortlistOutcome::Exact(got) = sample_shortlist(&sl, SHORTLIST_VOCAB, &dev, pos)
            else {
                panic!("expected exact match for collision test k={top_k} p={top_p}");
            };
            assert_sample_result_bit_identical(got, want, "block/lane collision");
        }
    }
}

#[test]
fn adversarial_single_chunk_single_lane_and_ties_are_exact_or_fallback() {
    // 1. All 64 peaks concentrated in chunk 0 AND the exact same lane (lane 0, h=0 -> stride 128).
    let mut single_chunk = vec![f32_to_bf16_rne(-15.0); SHORTLIST_VOCAB];
    for r in 0..64usize {
        single_chunk[128 * r] = f32_to_bf16_rne(10.0 - r as f32 * 0.125);
    }
    let sl = extract_shortlist_cpu(&single_chunk, SHORTLIST_CH);
    let dev64 = SampleParams {
        temperature: 0.8,
        top_k: 64,
        top_p: 0.92,
        min_p: 0.01,
        seed: 77,
        ..SampleParams::default()
    }
    .to_dev(SHORTLIST_VOCAB as u64);
    let want = sample_row(&single_chunk, &dev64, 0, 19, true);
    let ShortlistOutcome::Exact(got) = sample_shortlist(&sl, SHORTLIST_VOCAB, &dev64, 19) else {
        panic!("expected exact match when all 64 peaks share one chunk and one lane");
    };
    assert_sample_result_bit_identical(got, want, "single chunk single lane");

    // 2. Threshold tie at top_k=32 spanning 50 tokens (<= 64): MUST be Exact and include all 50 ties.
    let mut tie_fit = vec![f32_to_bf16_rne(-10.0); SHORTLIST_VOCAB];
    for i in 0..10usize {
        tie_fit[i * 1000 + 3] = f32_to_bf16_rne(6.0);
    }
    for i in 0..40usize {
        tie_fit[i * 3000 + 77] = f32_to_bf16_rne(3.5);
    }
    let sl_fit = extract_shortlist_cpu(&tie_fit, SHORTLIST_CH);
    let dev32 = SampleParams {
        temperature: 0.9,
        top_k: 32,
        top_p: 0.95,
        min_p: 0.0,
        seed: 31415,
        ..SampleParams::default()
    }
    .to_dev(SHORTLIST_VOCAB as u64);
    for pos in 0..16u32 {
        let want = sample_row(&tie_fit, &dev32, 0, pos, true);
        let ShortlistOutcome::Exact(got) = sample_shortlist(&sl_fit, SHORTLIST_VOCAB, &dev32, pos)
        else {
            panic!("50-way tie fits in 64-entry shortlist and must be Exact");
        };
        assert_sample_result_bit_identical(got, want, "50-way tie fits in 64");
    }

    // 3. Threshold tie at top_k=32 spanning 80 tokens (> 64): MUST fall back cleanly.
    let mut tie_spill = vec![f32_to_bf16_rne(-10.0); SHORTLIST_VOCAB];
    for i in 0..80usize {
        tie_spill[i * 2000 + 5] = f32_to_bf16_rne(3.5);
    }
    let sl_spill = extract_shortlist_cpu(&tie_spill, SHORTLIST_CH);
    assert_eq!(
        sample_shortlist(&sl_spill, SHORTLIST_VOCAB, &dev32, 0),
        ShortlistOutcome::Fallback(FallbackReason::TiedOrTruncatedSupport)
    );

    // 4. Tie at top_k=64 spanning 65 tokens: MUST fall back cleanly.
    let mut tie65 = vec![f32_to_bf16_rne(-10.0); SHORTLIST_VOCAB];
    for i in 0..63usize {
        tie65[i * 100 + 1] = f32_to_bf16_rne(10.0 - i as f32 * 0.0625);
    }
    tie65[90_000] = f32_to_bf16_rne(1.0);
    tie65[190_000] = f32_to_bf16_rne(1.0); // 65th token ties 64th!
    let sl65 = extract_shortlist_cpu(&tie65, SHORTLIST_CH);
    assert_eq!(
        sample_shortlist(&sl65, SHORTLIST_VOCAB, &dev64, 0),
        ShortlistOutcome::Fallback(FallbackReason::TiedOrTruncatedSupport)
    );

    // 5. All identical logits: MUST fall back cleanly.
    let flat = vec![f32_to_bf16_rne(1.0); 1024];
    let sl_flat = extract_shortlist_cpu(&flat, 4);
    assert_eq!(
        sample_shortlist(&sl_flat, flat.len(), &dev32, 0),
        ShortlistOutcome::Fallback(FallbackReason::TiedOrTruncatedSupport)
    );
}

#[test]
fn signed_zero_subnormals_delta_window_underflow_and_nonfinite_behave_exactly() {
    let dev5 = SampleParams {
        temperature: 0.7,
        top_k: 5,
        top_p: 0.9,
        min_p: 0.0,
        seed: 55,
        ..SampleParams::default()
    }
    .to_dev(1024);

    // Both signs of zero can make the reference maximum order-dependent.
    let mut zfit = vec![f32_to_bf16_rne(-1.0); 1024];
    zfit[10] = 0x0000;
    zfit[20] = 0x8000;
    let sl = extract_shortlist_cpu(&zfit, 4);
    assert_eq!(
        sample_shortlist(&sl, zfit.len(), &dev5, 0),
        ShortlistOutcome::Fallback(FallbackReason::AmbiguousMaximum)
    );

    // 2. Cross-boundary +0.0 / -0.0 tie (3 x +0.0 and 100 x -0.0): MUST fall back even for top_k=1!
    let mut zspill = vec![f32_to_bf16_rne(-1.0); 1024];
    zspill[1] = 0x0000;
    zspill[2] = 0x0000;
    zspill[3] = 0x0000;
    for i in 100..200 {
        zspill[i] = 0x8000;
    }
    let sl_zspill = extract_shortlist_cpu(&zspill, 4);
    for k in [1u64, 5] {
        let dev = SampleParams {
            temperature: 0.7,
            top_k: k,
            top_p: 0.9,
            seed: 1,
            ..SampleParams::default()
        }
        .to_dev(1024);
        assert!(matches!(
            sample_shortlist(&sl_zspill, zspill.len(), &dev, 0),
            ShortlistOutcome::Fallback(
                FallbackReason::TiedOrTruncatedSupport | FallbackReason::AmbiguousMaximum
            )
        ));
    }

    // 3. All-(-0.0) maximum with strictly negative tail: preserves exact -0.0 sign bit in m.
    let mut neg_zero_max = vec![0x8001u16; 1024]; // -subnormal
    neg_zero_max[7] = 0x8000; // -0.0
    neg_zero_max[800] = 0x8000; // -0.0
    let sl_nzm = extract_shortlist_cpu(&neg_zero_max, 4);
    let dev2 = SampleParams {
        temperature: 0.5,
        top_k: 2,
        top_p: 0.95,
        seed: 9,
        ..SampleParams::default()
    }
    .to_dev(1024);
    let want = sample_row(&neg_zero_max, &dev2, 0, 3, true);
    // With signed zero at the upper bracket the full sampler can
    // search above the row maximum. Request the original row in that case.
    assert_eq!(want.state.max_logit.to_bits(), 0x8000_0000);
    assert!(want.thr > want.state.max_logit);
    assert_eq!(
        sample_shortlist(&sl_nzm, neg_zero_max.len(), &dev2, 3),
        ShortlistOutcome::Fallback(FallbackReason::EmptySupport)
    );
    let no_p = SampleParams {
        temperature: 0.5,
        top_k: 2,
        top_p: 1.0,
        seed: 9,
        ..SampleParams::default()
    }
    .to_dev(1024);
    let want = sample_row(&neg_zero_max, &no_p, 0, 3, true);
    let ShortlistOutcome::Exact(got) = sample_shortlist(&sl_nzm, neg_zero_max.len(), &no_p, 3)
    else {
        panic!("expected exact signed-zero sample without a top-p search");
    };
    assert_sample_result_bit_identical(got, want, "negative zero and negative subnormal tail");

    // 4. Sparse DELTA*T window (fewer than top_k tokens within 20.5*T of m): EXACT.
    let mut sparse = vec![f32_to_bf16_rne(-20.0); 1024];
    sparse[12] = f32_to_bf16_rne(15.0);
    sparse[513] = f32_to_bf16_rne(14.5);
    let sl_sparse = extract_shortlist_cpu(&sparse, 4);
    let dev_cold = SampleParams {
        temperature: 0.05,
        top_k: 40,
        top_p: 0.95,
        seed: 123,
        ..SampleParams::default()
    }
    .to_dev(1024);
    let want = sample_row(&sparse, &dev_cold, 0, 4, true);
    let ShortlistOutcome::Exact(got) = sample_shortlist(&sl_sparse, sparse.len(), &dev_cold, 4)
    else {
        panic!("sparse DELTA*T window must be Exact");
    };
    assert_sample_result_bit_identical(got, want, "sparse DELTA*T");

    // 5. Underflow row (max <= NEG = -1e30): falls back.
    let underflow = vec![f32_to_bf16_rne(-2e30); 1024];
    let sl_uf = extract_shortlist_cpu(&underflow, 4);
    assert_eq!(
        sample_shortlist(&sl_uf, underflow.len(), &dev5, 0),
        ShortlistOutcome::Fallback(FallbackReason::EmptyOrUnderflowMax)
    );

    // 6. Non-finite anywhere in a full 248,320 row (including deep in the tail) latches NonFinite!
    for &(bad_bits, pos) in &[
        (0x7FC0u16, 0usize),
        (0xFFC0, 123_456),
        (0x7F80, SHORTLIST_VOCAB - 1),
        (0xFF80, SHORTLIST_VOCAB - 7),
        (0xFFFF, 50_000),
    ] {
        let mut bad = vec![f32_to_bf16_rne(-1.0); SHORTLIST_VOCAB];
        bad[10] = f32_to_bf16_rne(5.0);
        bad[pos] = bad_bits;
        let sl_bad = extract_shortlist_cpu(&bad, SHORTLIST_CH);
        assert!(
            sl_bad.nonfinite,
            "missed nonfinite {bad_bits:#06x} at {pos}"
        );
        sl_bad.validate(SHORTLIST_VOCAB).unwrap();
        assert_eq!(
            sample_shortlist(&sl_bad, SHORTLIST_VOCAB, &dev5, 0),
            ShortlistOutcome::NonFinite
        );
    }

    // 7. Non-128-aligned small vocabularies (V < 64, V == 64, V == 65, V == 129, V == 1025).
    for v in [10usize, 63, 64, 65, 129, 1025] {
        let mut small: Vec<u16> = (0..v)
            .map(|i| f32_to_bf16_rne(-5.0 + (i as f32) * 0.03125))
            .collect();
        small[v / 2] = f32_to_bf16_rne(4.0);
        let sl_s = extract_shortlist_cpu(&small, 4);
        sl_s.validate(v).unwrap();
        let dev_s = SampleParams {
            temperature: 0.8,
            top_k: 5.min(v as u64),
            top_p: 0.9,
            min_p: 0.01,
            seed: 42,
            ..SampleParams::default()
        }
        .to_dev(v as u64);
        let want = sample_row(&small, &dev_s, 0, 11, true);
        let ShortlistOutcome::Exact(got) = sample_shortlist(&sl_s, v, &dev_s, 11) else {
            panic!("small vocab v={v} must be Exact");
        };
        assert_sample_result_bit_identical(got, want, &format!("small vocab {v}"));
    }
}

#[test]
fn eligibility_gate_rejects_every_unsupported_or_uncertain_request() {
    let base = GenParams {
        temperature: 0.7,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.05,
        seed: 123,
        ..GenParams::default()
    };
    assert!(eligible(&base, SHORTLIST_VOCAB as u64));

    // Boundary top_k values
    let mut p = base.clone();
    p.top_k = 1;
    assert!(eligible(&p, SHORTLIST_VOCAB as u64));
    p.top_k = 64;
    assert!(eligible(&p, SHORTLIST_VOCAB as u64));
    p.top_k = 0;
    assert!(!eligible(&p, SHORTLIST_VOCAB as u64));
    p.top_k = 65;
    assert!(!eligible(&p, SHORTLIST_VOCAB as u64));
    p.top_k = u64::MAX;
    assert!(!eligible(&p, SHORTLIST_VOCAB as u64));

    // Greedy & non-finite / extreme temperature
    for t in [0.0f32, -0.5, f32::NAN, f32::INFINITY, 1e-40, 1e38] {
        let mut p = base.clone();
        p.temperature = t;
        assert!(!eligible(&p, SHORTLIST_VOCAB as u64), "T={t}");
    }

    // Penalties & logit bias
    let mut p = base.clone();
    p.penalties = Penalties {
        presence: 0.5,
        ..Penalties::for_vocab(SHORTLIST_VOCAB as u64)
    };
    assert!(!eligible(&p, SHORTLIST_VOCAB as u64));

    let mut p = base.clone();
    p.penalties = Penalties {
        frequency: 0.1,
        ..Penalties::for_vocab(SHORTLIST_VOCAB as u64)
    };
    assert!(!eligible(&p, SHORTLIST_VOCAB as u64));

    let mut p = base.clone();
    p.penalties = Penalties {
        repetition: 1.1,
        ..Penalties::for_vocab(SHORTLIST_VOCAB as u64)
    };
    assert!(!eligible(&p, SHORTLIST_VOCAB as u64));

    let mut p = base.clone();
    p.penalties = Penalties {
        bias: TokenMask::new(vec![(0, Bias::Ban)]),
        ..Penalties::for_vocab(SHORTLIST_VOCAB as u64)
    };
    assert!(!eligible(&p, SHORTLIST_VOCAB as u64));

    // Forced tokens, logprobs, sample_check
    let mut p = base.clone();
    p.force_tokens = Some(vec![7]);
    assert!(!eligible(&p, SHORTLIST_VOCAB as u64));

    let mut p = base.clone();
    p.logprobs = Some(LogprobTap::new(5));
    assert!(!eligible(&p, SHORTLIST_VOCAB as u64));

    let mut p = base.clone();
    p.sample_check = true;
    assert!(!eligible(&p, SHORTLIST_VOCAB as u64));

    // Direct sample_shortlist also refuses top_k == 0 or > 64 or greedy
    let row = synthetic_row(1024, 1);
    let sl = extract_shortlist_cpu(&row, 4);
    for dev in [
        SampleParams::default().to_dev(1024), // greedy
        SampleParams {
            temperature: 0.8,
            top_k: 0,
            ..SampleParams::default()
        }
        .to_dev(1024),
        SampleParams {
            temperature: 0.8,
            top_k: 65,
            ..SampleParams::default()
        }
        .to_dev(1024),
    ] {
        assert_eq!(
            sample_shortlist(&sl, 1024, &dev, 0),
            ShortlistOutcome::Fallback(FallbackReason::UnsupportedParams)
        );
    }
}

#[test]
fn corrupted_device_words_and_wire_payloads_fail_closed() {
    let row = synthetic_row(SHORTLIST_VOCAB, 7);
    let sl = extract_shortlist_cpu(&row, SHORTLIST_CH);
    let base = sl.to_device_words();
    assert!(ShortlistRow::from_device_words(&base, SHORTLIST_VOCAB).is_ok());

    let mut duplicate = base;
    duplicate[SHORTLIST_K - 1] = duplicate[0];
    assert!(ShortlistRow::from_device_words(&duplicate, SHORTLIST_VOCAB).is_err());

    // 1. Nonzero reserved metadata word
    let mut bad = base;
    bad[2 * SHORTLIST_K + 5] = 1;
    assert!(ShortlistRow::from_device_words(&bad, SHORTLIST_VOCAB).is_err());

    // 2. Nonzero upper 16 bits of bf16_bits or tail_max_bits
    let mut bad = base;
    bad[SHORTLIST_K] |= 0x0001_0000;
    assert!(ShortlistRow::from_device_words(&bad, SHORTLIST_VOCAB).is_err());
    let mut bad = base;
    bad[2 * SHORTLIST_K] |= 0x0001_0000;
    assert!(ShortlistRow::from_device_words(&bad, SHORTLIST_VOCAB).is_err());

    // 3. Invalid nonfinite flag
    let mut bad = base;
    bad[2 * SHORTLIST_K + 2] = 2;
    assert!(ShortlistRow::from_device_words(&bad, SHORTLIST_VOCAB).is_err());

    // 4. Out-of-bounds token ID
    let mut bad = base;
    bad[0] = SHORTLIST_VOCAB as u32;
    assert!(ShortlistRow::from_device_words(&bad, SHORTLIST_VOCAB).is_err());

    // 5. Duplicate IDs / broken ordering
    let mut bad = base;
    bad[1] = bad[0];
    bad[SHORTLIST_K + 1] = bad[SHORTLIST_K];
    assert!(ShortlistRow::from_device_words(&bad, SHORTLIST_VOCAB).is_err());

    // 6. Mismatched top0_key
    let mut bad = base;
    bad[2 * SHORTLIST_K + 4] ^= 1;
    assert!(ShortlistRow::from_device_words(&bad, SHORTLIST_VOCAB).is_err());

    // 7. tail_max_key > smallest shortlisted key
    let mut bad = base;
    bad[2 * SHORTLIST_K] = u32::from(sl.bf16_bits[0]);
    bad[2 * SHORTLIST_K + 1] = key_of_bits(u32::from(sl.bf16_bits[0])) as u32;
    assert!(ShortlistRow::from_device_words(&bad, SHORTLIST_VOCAB).is_err());

    // 8. Truncated wire payload
    let mut wire = Vec::new();
    sl.write_wire(&mut wire).unwrap();
    assert!(
        ShortlistRow::read_wire(&mut Cursor::new(&wire[..wire.len() - 1]), SHORTLIST_VOCAB)
            .is_err()
    );
}

#[test]
fn pinned_abi_scratch_layout_and_synthetic_authentication_hold_for_all_widths() {
    let text1 = [0u8; 32];
    let text2 = [0u8; 64];
    let test_pins = [
        g2cf_proto::crypto::sha384(&text1),
        g2cf_proto::crypto::sha384(&text2),
    ];

    let hbm = Arena::hbm(0x1001_6000_5000_0000, 64 << 20)
        .unwrap()
        .backing();
    let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
    let scratch_hbm = hbm
        .subspan(
            32 << 20,
            ScratchLayout::for_max_rows(8).unwrap().total_bytes,
        )
        .unwrap();

    for &t in &SHORTLIST_WIDTHS {
        let progs = programs_with_pins(t, test_pins).unwrap();
        assert_eq!(progs[0].file, STAGE1_FILE);
        assert_eq!(progs[1].file, STAGE2_FILE);
        assert_eq!(
            progs[0].scalars,
            &[SHORTLIST_CH as u32, SHORTLIST_VB as u32]
        );
        assert_eq!(progs[1].scalars, &[SHORTLIST_CH as u32]);
        // Stage 1 uses all 24 TPC boxes; Stage 2 uses T <= 24 TPC boxes.
        assert_eq!(progs[0].space.grid[0] / progs[0].space.box_size[0], 24);
        assert_eq!(
            progs[1].space.grid[0] / progs[1].space.box_size[0],
            t as u32
        );

        // Authenticate synthetic binaries against exact pins and reject 1-bit tamper.
        assert!(progs[0]
            .spec
            .authenticate(Kernel::binary(&text1).unwrap())
            .is_ok());
        assert!(progs[1]
            .spec
            .authenticate(Kernel::binary(&text2).unwrap())
            .is_ok());
        let mut tampered = text1;
        tampered[0] ^= 1;
        assert!(progs[0]
            .spec
            .authenticate(Kernel::binary(&tampered).unwrap())
            .is_err());

        // Bind both HBM logits (DFlash2) and SRAM logits (K=0 when T == 1).
        let layout = ScratchLayout::for_max_rows(8).unwrap();
        let bound = layout.bind(scratch_hbm, t).unwrap();
        let logits_hbm = hbm.subspan(0, t * FULL_ROW_BYTES).unwrap();
        let (s1, s2) = bind_tensors(t, logits_hbm, bound, &progs).unwrap();
        assert_eq!((s1.len(), s2.len()), (4, 4));

        if t == 1 {
            let logits_sram = sram.subspan(0, FULL_ROW_BYTES).unwrap();
            assert!(bind_tensors(1, logits_sram, bound, &progs).is_ok());
        }

        // Reject overlapping logits and scratch.
        assert!(bind_tensors(t, scratch_hbm, bound, &progs).is_err());
        // Reject wrong scalar or index space.
        assert!((progs[0].spec.validate)(&s1, &[24, 1939], &progs[0].space).is_err());
        assert!((progs[1].spec.validate)(&s2, &[16], &progs[1].space).is_err());
        assert!((progs[0].spec.validate)(&s1, progs[0].scalars, &progs[1].space).is_err());
    }

    for bad_t in [0u64, 3, 16, 32, 64] {
        assert!(programs_with_pins(bad_t, test_pins).is_err());
        assert!(ScratchLayout::for_max_rows(bad_t).is_err());
    }
    let layout1 = ScratchLayout::for_max_rows(1).unwrap();
    assert!(layout1.bind(scratch_hbm, 2).is_err());
}

#[test]
fn finite_max_above_unused_thresholds_must_request_the_full_row() {
    let mut logits = vec![0x7f62; SHORTLIST_VOCAB];
    logits[10] = 0x7f7f;
    logits[20..28].fill(0x7f64);
    let row = extract_shortlist_cpu(&logits, SHORTLIST_CH);
    let settings = SampleParams {
        temperature: 1e37,
        top_k: 64,
        top_p: 0.5,
        min_p: 0.,
        seed: 42,
        ..SampleParams::default()
    }
    .to_dev(logits.len() as u64);
    assert!(matches!(
        sample_shortlist(&row, logits.len(), &settings, 0),
        ShortlistOutcome::Fallback(_)
    ));
}

#[test]
fn malformed_device_parameters_cannot_choose_a_token() {
    let mut logits = vec![f32_to_bf16_rne(-10.); 1024];
    logits[10] = f32_to_bf16_rne(5.);
    logits[20] = f32_to_bf16_rne(4.);
    logits[149] = f32_to_bf16_rne(3.9375);
    let row = extract_shortlist_cpu(&logits, 4);
    let mut settings = SampleParams {
        temperature: 0.7,
        top_k: 2,
        top_p: 0.9,
        min_p: 0.05,
        seed: 42,
        ..SampleParams::default()
    }
    .to_dev(logits.len() as u64);
    for (field, invalid) in [
        (3, f32::NAN),
        (3, 1.),
        (1, -1.),
        (1, f32::INFINITY),
        (2, -0.1),
        (2, 1.1),
        (2, f32::NAN),
        (2, 0.),
    ] {
        let old = std::mem::replace(&mut settings.f[field], invalid);
        assert_eq!(
            sample_shortlist(&row, logits.len(), &settings, 0),
            ShortlistOutcome::Fallback(FallbackReason::UnsupportedParams),
            "field={field} value={invalid}"
        );
        settings.f[field] = old;
    }
}

#[test]
fn signed_zero_cutoff_crossing_the_shortlist_needs_the_full_row() {
    let mut logits = vec![f32_to_bf16_rne(-10.); 2048];
    logits[0] = f32_to_bf16_rne(1.);
    logits[1..4].fill(0);
    logits[1024..1124].fill(0x8000);
    let row = extract_shortlist_cpu(&logits, 4);
    assert_eq!(row.tail_max_bits, 0x8000);
    for top_p in [0., 0.99999994, 1.] {
        let dev = SampleParams {
            temperature: 0.7,
            top_k: 4,
            top_p,
            min_p: 0.,
            seed: 42,
            ..SampleParams::default()
        }
        .to_dev(logits.len() as u64);
        assert_eq!(
            sample_shortlist(&row, logits.len(), &dev, 0),
            ShortlistOutcome::Fallback(FallbackReason::TiedOrTruncatedSupport)
        );
    }
}

#[test]
fn signed_zero_maximum_is_safe_in_both_id_orders_and_across_blocks() {
    for (a, b) in [(0, 1), (1, 0), (0, 1500), (1500, 0)] {
        let mut logits = vec![f32_to_bf16_rne(-10.); 2048];
        logits[a] = 0x0000;
        logits[b] = 0x8000;
        let row = extract_shortlist_cpu(&logits, 4);
        for top_p in [0.5, 1.] {
            let dev = SampleParams {
                temperature: 0.7,
                top_k: 1,
                top_p,
                min_p: 0.,
                seed: 42,
                ..SampleParams::default()
            }
            .to_dev(logits.len() as u64);
            if let ShortlistOutcome::Exact(got) = sample_shortlist(&row, logits.len(), &dev, 0) {
                assert_sample_result_bit_identical(
                    got,
                    sample_row(&logits, &dev, 0, 0, true),
                    "zero max",
                );
            }
        }
    }
}

#[test]
fn no_tail_exists_for_a_complete_small_vocabulary() {
    for vocab in [1, 32, 64] {
        let mut row = extract_shortlist_cpu(&vec![0x3f80; vocab], 1);
        assert!(row.validate(vocab).is_ok());
        row.tail_max_bits = 0x3f80;
        row.tail_max_key = key_of_bits(0x3f80);
        assert!(row.validate(vocab).is_err());
    }
}

#[test]
fn old_kernel_directory_supports_full_rows_but_a_partial_install_fails() {
    let dir = std::env::temp_dir().join(format!("q4-shortlist-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    assert!(Objects::load_if_present(&dir).unwrap().is_none());
    std::fs::write(dir.join(STAGE1_FILE), b"bad").unwrap();
    assert!(Objects::load_if_present(&dir).is_err());
    std::fs::write(dir.join(STAGE2_FILE), b"bad").unwrap();
    assert!(Objects::load_if_present(&dir).is_err());
    for file in [STAGE1_FILE, STAGE2_FILE] {
        std::fs::remove_file(dir.join(file)).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
}

#[test]
#[ignore = "authenticates both release objects in GAUDIUM_KERNELS"]
fn shortlist_release_images_match_the_pins_for_every_width() {
    let path = std::env::var("GAUDIUM_KERNELS").unwrap();
    let obj = Objects::load_if_present(Path::new(&path)).unwrap().unwrap();
    for width in SHORTLIST_WIDTHS {
        obj.authenticate(width).unwrap();
    }
}

/// A host-picked request's pick from the shortlist against the whole row's pick
/// (`sampler_penalty::pick_masked_at`, what `Picker::pick` runs): on random rows, ledgers,
/// biases and grammar masks, greedy and sampled, a proof is always the whole row's token, and
/// a whole-row pick that fails is never proven.
#[test]
fn an_adjusted_pick_is_the_whole_rows_pick_or_needs_the_row() {
    use crate::grammar::constraint::Mask;
    use crate::sampler_penalty::{pick_masked_at, PenaltyState};
    let v = SHORTLIST_VOCAB;
    let mut x = 0x5DEE_CE66_D1CE_4E5Bu64;
    let mut rnd = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    let (mut proven, mut needed, mut trials, mut sampled) = (0, 0, 0, 0);
    for trial in 0..96u64 {
        let mut row = synthetic_row(v, trial);
        // a band of values just under and over the 64th: ties and near-ties at the boundary
        for _ in 0..rnd(120) {
            let id = rnd(v as u64) as usize;
            row[id] = f32_to_bf16_rne(1.5 + rnd(8) as f32 * 0.125);
        }
        let sl = extract_shortlist_cpu(&row, SHORTLIST_CH);
        let listed: Vec<u32> = sl.ids[..sl.valid_count as usize].iter().map(|&i| i as u32).collect();
        let pick_id = |rnd: &mut dyn FnMut(u64) -> u64| -> u32 {
            if rnd(2) == 0 {
                listed[rnd(listed.len() as u64) as usize]
            } else {
                rnd(v as u64) as u32
            }
        };
        let mut bias = Vec::new();
        for _ in 0..rnd(4) {
            let id = pick_id(&mut rnd);
            bias.push((id, match rnd(4) {
                0 => Bias::Ban,
                1 => Bias::Add(30.0),
                _ => Bias::Add(rnd(9) as f32 - 4.0),
            }));
        }
        let penalties = Penalties {
            presence: [0.0, 0.8, -0.5][rnd(3) as usize],
            frequency: [0.0, 0.3][rnd(2) as usize],
            repetition: [1.0, 1.3, 0.8][rnd(3) as usize],
            bias: TokenMask::new(bias),
            ..Penalties::for_vocab(v as u64)
        };
        let prompt = 5;
        let mut st = PenaltyState::begin(prompt);
        let generated = rnd(6);
        for _ in 0..generated {
            st.commit(&penalties, pick_id(&mut rnd) as i32).unwrap_or(());
        }
        let seq = prompt as u32 + st.total() as u32;
        let mask = match rnd(5) {
            0 => None,
            // a few ids, all in the shortlist: nothing outside it is admitted
            1 => Some(Mask::of(v, (0..1 + rnd(6)).map(|_| listed[rnd(listed.len() as u64) as usize]))),
            // a few ids anywhere
            2 => Some(Mask::of(v, (0..1 + rnd(6)).map(|_| pick_id(&mut rnd)))),
            // about half the vocabulary
            3 => Some(Mask::of(v, (0..v as u32).filter(|i| (i.wrapping_mul(2_654_435_761) >> 7) & 1 == 0))),
            _ => Some(Mask::of(v, (0..v as u32).filter(|i| !listed.contains(i) || i % 2 == 0))),
        };
        let params = GenParams {
            temperature: [0.0, 0.0, 0.8, 1.0][rnd(4) as usize],
            top_k: [1, 20, 64][rnd(3) as usize],
            top_p: [1.0, 0.9][rnd(2) as usize],
            min_p: [0.0, 0.05][rnd(2) as usize],
            seed: trial,
            penalties: penalties.clone(),
            ..GenParams::default()
        };
        if !params.host_picked() {
            continue;
        }
        trials += 1;
        let dev = sample_settings(v as u64, &params);
        let mut full = row.clone();
        let want = pick_masked_at(&penalties, &st, &mut full, &dev, seq, seq - 1, mask.as_ref());
        match pick_adjusted(&params, v, &sl, &st, mask.as_ref(), seq, seq - 1).unwrap() {
            Proof::Token(t) => {
                assert_eq!(Ok(t), want, "trial {trial}");
                proven += 1;
                sampled += (params.temperature > 0.0) as u32;
            }
            Proof::NeedRow => needed += 1,
            Proof::NonFinite => panic!("trial {trial}: a finite row"),
        }
    }
    // both sides are exercised
    eprintln!("proven {proven} ({sampled} sampled), needed {needed} of {trials}");
    assert!(proven > trials / 3 && sampled > 0 && needed > 0, "proven {proven}, needed {needed} of {trials}");
}

/// The cases the shortlist decides and the ones it leaves to the row.
#[test]
fn an_adjusted_pick_proves_only_what_the_bound_allows() {
    use crate::grammar::constraint::Mask;
    use crate::sampler_penalty::PenaltyState;
    let v = SHORTLIST_VOCAB;
    // three peaks, then a tail at -8 (the list ends with its lowest ids: 100000 is unlisted)
    let mut row = vec![f32_to_bf16_rne(-8.0); v];
    row[11] = f32_to_bf16_rne(4.0);
    row[22] = f32_to_bf16_rne(3.5);
    row[33] = f32_to_bf16_rne(3.0);
    let sl = extract_shortlist_cpu(&row, SHORTLIST_CH);
    assert!(!sl.ids.contains(&100_000));
    let st = |done: &[i32], p: &Penalties| {
        let mut s = PenaltyState::begin(4);
        for &t in done {
            s.commit(p, t).unwrap();
        }
        s
    };
    let greedy = |penalties: Penalties| GenParams { temperature: 0.0, penalties, ..GenParams::default() };
    // a presence penalty on the top token: the second is above everything outside
    let p = greedy(Penalties { presence: 1.0, ..Penalties::for_vocab(v as u64) });
    assert_eq!(pick_adjusted(&p, v, &sl, &st(&[11], &p.penalties), None, 5, 4), Ok(Proof::Token(22)));
    // a bias that lifts an unlisted token over the list: only the row knows its logit
    let p = greedy(Penalties {
        bias: TokenMask::new(vec![(100_000, Bias::Add(20.0))]),
        ..Penalties::for_vocab(v as u64)
    });
    assert_eq!(pick_adjusted(&p, v, &sl, &st(&[], &p.penalties), None, 4, 3), Ok(Proof::NeedRow));
    // the same bias on a token the grammar refuses: proven
    let mask = Mask::of(v, [11, 22, 33, 7]);
    assert_eq!(pick_adjusted(&p, v, &sl, &st(&[], &p.penalties), Some(&mask), 4, 3), Ok(Proof::Token(11)));
    // a grammar that admits only listed tokens proves its pick even below the tail
    let p = greedy(Penalties { bias: TokenMask::new(vec![(33, Bias::Add(-20.0))]), ..Penalties::for_vocab(v as u64) });
    let only = Mask::of(v, [33]);
    assert_eq!(pick_adjusted(&p, v, &sl, &st(&[], &p.penalties), Some(&only), 4, 3), Ok(Proof::Token(33)));
    // ... but not when it admits an unlisted token too
    let more = Mask::of(v, [33, 100_000]);
    assert_eq!(pick_adjusted(&p, v, &sl, &st(&[], &p.penalties), Some(&more), 4, 3), Ok(Proof::NeedRow));
    // a grammar that admits nothing, a ledger that does not match, a non-finite row
    assert_eq!(pick_adjusted(&p, v, &sl, &st(&[], &p.penalties), Some(&Mask::of(v, [])), 4, 3), Ok(Proof::NeedRow));
    assert_eq!(pick_adjusted(&p, v, &sl, &st(&[], &p.penalties), None, 9, 8), Ok(Proof::NeedRow));
    let mut bad = sl.clone();
    bad.nonfinite = true;
    assert_eq!(pick_adjusted(&p, v, &bad, &st(&[], &p.penalties), None, 4, 3), Ok(Proof::NonFinite));
    // eligibility: host-picked, no forced tokens, logprobs or checks, monotone penalties
    let mut q = greedy(Penalties { presence: 1.0, ..Penalties::for_vocab(v as u64) });
    assert!(eligible_adjusted(&q, v as u64) && proves(&q, v as u64) && !eligible(&q, v as u64));
    q.penalties.repetition = 0.0;
    assert!(!eligible_adjusted(&q, v as u64));
    q.penalties.repetition = 1.0;
    q.force_tokens = Some(vec![1]);
    assert!(!eligible_adjusted(&q, v as u64));
    q.force_tokens = None;
    q.temperature = 0.7;
    q.top_k = 0;
    assert!(!eligible_adjusted(&q, v as u64));
    q.top_k = 40;
    assert!(eligible_adjusted(&q, v as u64));
    assert!(!eligible_adjusted(&GenParams { temperature: 0.0, ..GenParams::default() }, v as u64));
}

/// Two host-picked requests whose rows alternate on one host (as lanes of one parent would
/// pick them): each picks from the shortlist when it proves the pick and from the whole row
/// otherwise, and each stream equals its own `K = 0` stream of whole rows. A request's ledger
/// and grammar never see the other's tokens.
#[test]
fn interleaved_host_picked_requests_keep_their_own_k0_streams() {
    use crate::engine::qwen4::pick::Picker;
    use crate::grammar::vocab::{Kind, TokenTable};
    const V: usize = 8192;
    const END: i32 = 8000;
    let row_of = |history: &[i32]| -> Vec<u16> {
        let mut h: u64 = 0x9e37_79b9_7f4a_7c15;
        for &t in history {
            h = (h ^ t as u64).wrapping_mul(0x100_0000_01b3);
        }
        let mut next = || {
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
            h
        };
        let mut row: Vec<u16> = (0..V).map(|_| f32_to_bf16_rne(-12.0 + (next() % 1000) as f32 / 100.0)).collect();
        let quiet = next() % 4 == 0;
        for &b in b"{}\":,ab0123456789x" {
            row[b as usize] = f32_to_bf16_rne(if quiet { -9.0 } else { (next() % 600) as f32 / 100.0 - 1.0 });
        }
        row[END as usize] = f32_to_bf16_rne(0.5);
        row
    };
    let mut bytes: Vec<Vec<u8>> =
        (0..V).map(|i| if i < 128 { vec![i as u8] } else { format!("~{i}").into_bytes() }).collect();
    let mut kinds = vec![Kind::Text; V];
    bytes[END as usize] = Vec::new();
    kinds[END as usize] = Kind::End;
    let table = std::sync::Arc::new(TokenTable::new(bytes, kinds));
    let schema = crate::json::parse_json(
        r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string","maxLength":3}},
            "required":["a","b"]}"#,
    )
    .unwrap();
    let g = crate::grammar::build::schema_doc(&schema).unwrap();
    let start = g.start().unwrap();
    let plan = crate::grammar::constraint::Plan::new(g, table, None, start, "t".into());
    let a = GenParams {
        temperature: 0.0,
        grammar: Some(std::sync::Arc::new(plan)),
        penalties: Penalties { presence: 0.7, ..Penalties::for_vocab(V as u64) },
        ..GenParams::default()
    };
    let b = GenParams {
        temperature: 0.9,
        top_k: 20,
        seed: 3,
        penalties: Penalties {
            frequency: 0.4,
            bias: TokenMask::new(vec![(b'5' as u32, Bias::Add(3.0)), (b'{' as u32, Bias::Ban)]),
            ..Penalties::for_vocab(V as u64)
        },
        ..GenParams::default()
    };
    let n = 24;
    let k0 = |p: &GenParams, prompt: &[i32]| -> Vec<i32> {
        let mut picker = Picker::begin(p, prompt.len());
        let mut history = prompt.to_vec();
        let mut out = Vec::new();
        while out.len() < n && out.last() != Some(&END) {
            let pos = (history.len() - 1) as u64;
            let id = picker.pick(p, &mut row_of(&history), pos).unwrap();
            out.push(id);
            history.push(id);
        }
        out
    };
    let prompts = [vec![1, 2, 3], vec![4, 5, 6, 7, 8]];
    let want = [k0(&a, &prompts[0]), k0(&b, &prompts[1])];
    let params = [&a, &b];
    let mut pickers = [Picker::begin(&a, 3), Picker::begin(&b, 5)];
    let mut histories = prompts.clone();
    let mut got = [Vec::new(), Vec::new()];
    let mut proven = [0, 0];
    for _ in 0..n {
        for lane in 0..2 {
            let p = params[lane];
            if got[lane].len() == want[lane].len() {
                continue;
            }
            let history = &mut histories[lane];
            let mut row = row_of(history);
            let pos = (history.len() - 1) as u32;
            let sl = extract_shortlist_cpu(&row, 1);
            let id = match pickers[lane]
                .pick_proven(p, |counts, mask| {
                    Ok(match pick_adjusted(p, V, &sl, counts, mask, pos + 1, pos)? {
                        Proof::Token(t) => Some(t),
                        _ => None,
                    })
                })
                .unwrap()
            {
                Some(t) => {
                    proven[lane] += 1;
                    t
                }
                None => pickers[lane].pick(p, &mut row, pos as u64).unwrap(),
            };
            got[lane].push(id);
            history.push(id);
        }
    }
    assert_eq!(got, want);
    assert!(proven[0] > 0 && proven[1] > 0, "{proven:?}");
    assert!(proven[0] < want[0].len() && proven[1] < want[1].len(), "{proven:?}");
}
