//! Unit tests for BF16->F32 widening, FP8-143 packing scales, and parallel MXFP4 enqueue.

use super::*;
use crate::fp8::e4m3_to_f32;

#[test]
fn bf16_wide_residual_logits_widen_to_f32_exactly() {
    // Real Nano/Flash checkpoints store S=3 wide-residual logits as 6-byte BF16 vectors;
    // TPC kernels read them as 12-byte F32 vectors.
    let vals = [-0.3125f32, 0.25f32, 0.8125f32];
    let bf16_bytes: Vec<u8> = vals
        .iter()
        .flat_map(|&v| f32_to_bf16_rne(v).to_le_bytes())
        .collect();
    assert_eq!(bf16_bytes.len(), 6);
    let f32_bytes = widen_bf16_to_f32_bytes(&bf16_bytes).unwrap();
    assert_eq!(f32_bytes.len(), 12);
    for (i, ch) in f32_bytes.chunks_exact(4).enumerate() {
        let got = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        assert_eq!(got, vals[i]);
    }
    assert!(widen_bf16_to_f32_bytes(&[0u8; 5]).is_err());
}

#[test]
fn fp8_packing_uses_stored_ue8m0_scales_with_zero_clipping_on_gaudi2() {
    // 3 rows x 64 cols (2 UE8M0 blocks of 32 per row):
    // - Row 0: amax = 200 * 2^-6 = 3.125, stored qscale = 2^-6 (fits in Gaudi 2 240*2^-6 -> keeps 2^-6)
    // - Row 1: amax = 350 * 2^-6 = 5.46875, stored qscale = 2^-6 (exceeds 240*2^-6 -> bumps to 2^-5, zero clip!)
    // - Row 2: all zeros -> scale = 1.0, codes = 0
    let rows = 3usize;
    let cols = 64usize;
    let mut w_bf16 = vec![0u16; rows * cols];
    w_bf16[0] = f32_to_bf16_rne(3.125);
    w_bf16[1] = f32_to_bf16_rne(-1.5);
    w_bf16[cols] = f32_to_bf16_rne(5.46875);
    w_bf16[cols + 32] = f32_to_bf16_rne(-2.25);

    let w_bytes: Vec<u8> = w_bf16.iter().flat_map(|b| b.to_le_bytes()).collect();
    let qscales = [
        2.0f32.powi(-6), 2.0f32.powi(-7), // row 0 max = 2^-6
        2.0f32.powi(-6), 2.0f32.powi(-6), // row 1 max = 2^-6
        2.0f32.powi(-8), 2.0f32.powi(-8), // row 2 zero weights
    ];
    let q_bytes: Vec<u8> = qscales.iter().flat_map(|q| q.to_le_bytes()).collect();

    let (w8, s_bf16) =
        pack_bf16_to_fp8_with_qscale(&w_bytes, Some(&q_bytes), rows, cols, 2).unwrap();
    assert_eq!(bf16_to_f32(s_bf16[0]), 2.0f32.powi(-6));
    assert_eq!(bf16_to_f32(s_bf16[1]), 2.0f32.powi(-5));
    assert_eq!(bf16_to_f32(s_bf16[2]), 1.0);

    // Zero clipping and exact reconstruction within E4M3 precision.
    for r in 0..rows {
        let s = bf16_to_f32(s_bf16[r]);
        for c in 0..cols {
            let code = w8[r * cols + c];
            assert_ne!(code & 0x7F, 0x7F, "unexpected NaN fp8 code");
            let want = bf16_to_f32(w_bf16[r * cols + c]);
            let got = e4m3_to_f32(code) * s;
            let tol = (want.abs() * 0.08).max(1e-6);
            assert!((got - want).abs() <= tol, "r={r} c={c}: got {got} want {want}");
        }
    }

    // Reject non-power-of-two stored qscale_weight cleanly.
    let bad_q: Vec<u8> = [0.3f32; 6].iter().flat_map(|q| q.to_le_bytes()).collect();
    assert!(pack_bf16_to_fp8_with_qscale(&w_bytes, Some(&bad_q), rows, cols, 2).is_err());

    // Fallback without stored qscale_weight matches exact per-row quantization.
    let (w8_fb, s_fb) = pack_bf16_to_fp8_with_qscale(&w_bytes, None, rows, cols, 0).unwrap();
    assert_eq!(s_fb, s_bf16);
    assert_eq!(w8_fb, w8);

    // Streaming row-slice packer (`pack_bf16_rows_fp8_into`, used by FP8 target LM head upload &
    // verification) matches `pack_bf16_to_fp8_with_qscale(..., None, ...)` bit for bit.
    let mut w8_stream = vec![0u8; rows * cols];
    let mut s_stream = vec![0u8; rows * 2];
    pack_bf16_rows_fp8_into(&w_bytes, rows, cols, Some(&mut w8_stream), Some(&mut s_stream)).unwrap();
    assert_eq!(w8_stream, w8_fb);
    let want_s_bytes: Vec<u8> = s_fb.iter().flat_map(|s| s.to_le_bytes()).collect();
    assert_eq!(s_stream, want_s_bytes);
}

#[test]
fn enqueue_mxfp4_pool_matches_single_threaded_pack_across_thread_counts() {
    use crate::engine::nemochonk::spec::{RoutedExpertsSpec, TensorDtype, WeightFormat};
    use g2cf_exec::arena::Arena;
    use std::io::Write;

    let e_cnt = 6usize;
    let out_rows = 512usize;
    let in_cols = 128usize;
    let ext = W4Format::MXFP4
        .tiled_extents(out_rows as u64, in_cols as u64, e_cnt as u64)
        .unwrap();
    let rb = ext.inner_cols as usize;
    let rs = ext.nblk as usize;
    let ec = ext.expert_code_bytes() as usize;
    let es = ext.expert_scale_bytes() as usize;

    // Write a tiny valid safetensors file with 6 MXFP4 experts (w1 + w2).
    let dir = std::env::temp_dir().join(format!(
        "gaudium-mxfp4-pool-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut payload = Vec::new();
    let mut entries = Vec::new();
    let mut ref_codes = vec![0u8; e_cnt * ec];
    let mut ref_scales = vec![0u8; e_cnt * es];
    for e in 0..e_cnt {
        let src_c: Vec<u8> = (0..ec)
            .map(|i| ((i.wrapping_mul(31) ^ e.wrapping_mul(97) ^ 0x5A) & 0xFF) as u8)
            .collect();
        let src_s: Vec<u8> = (0..es)
            .map(|i| ((i.wrapping_mul(17) ^ e.wrapping_mul(53) ^ 0xA3) & 0xFF) as u8)
            .collect();
        pack_mxfp4_expert_into(
            &src_c,
            &src_s,
            out_rows,
            in_cols,
            NibbleOrder::Interleaved,
            &mut ref_codes[e * ec..(e + 1) * ec],
            &mut ref_scales[e * es..(e + 1) * es],
        )
        .unwrap();

        let c0 = payload.len();
        payload.extend_from_slice(&src_c);
        let c1 = payload.len();
        entries.push(format!(
            "\"layers.0.experts.{e}.w1.weight\":{{\"dtype\":\"U8\",\"shape\":[{out_rows},{rb}],\"data_offsets\":[{c0},{c1}]}}"
        ));
        let s0 = payload.len();
        payload.extend_from_slice(&src_s);
        let s1 = payload.len();
        entries.push(format!(
            "\"layers.0.experts.{e}.w1.weight_scale\":{{\"dtype\":\"U8\",\"shape\":[{out_rows},{rs}],\"data_offsets\":[{s0},{s1}]}}"
        ));
    }
    let header = format!("{{{}}}", entries.join(","));
    let hbytes = header.as_bytes();
    let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    f.write_all(&(hbytes.len() as u64).to_le_bytes()).unwrap();
    f.write_all(hbytes).unwrap();
    f.write_all(&payload).unwrap();
    drop(f);

    let store = SafetensorsStore::open(&dir).unwrap();
    let dummy = LinearWeightSpec {
        weight: TensorSpec {
            name: "dummy".into(),
            shape: vec![1, 1],
            dtype: TensorDtype::Bf16,
            shard: None,
        },
        scale: None,
        format: WeightFormat::Bf16,
        out_features: 1,
        in_features: 1,
    };
    let moe = MoeBlockTensors {
        gate: dummy.clone(),
        router_biases: TensorSpec {
            name: "b".into(),
            shape: vec![e_cnt as u64],
            dtype: TensorDtype::F32,
            shard: None,
        },
        routed_expert_down_proj: dummy.clone(),
        routed_expert_norm: TensorSpec {
            name: "n".into(),
            shape: vec![1],
            dtype: TensorDtype::Bf16,
            shard: None,
        },
        routed_expert_up_proj: dummy.clone(),
        shared_w1: dummy.clone(),
        shared_w2: dummy,
        experts: RoutedExpertsSpec {
            prefix: "layers.0.experts".into(),
            num_experts: e_cnt as u64,
            latent_dim: in_cols as u64,
            expert_hidden_dim: out_rows as u64,
            format: WeightFormat::Mxfp4 { block_size: 32 },
        },
    };

    let mut cur = LayoutCursor::new();
    let (co, cb) = cur.alloc(ext.code_bytes).unwrap();
    let (so, sb) = cur.alloc(ext.scale_bytes).unwrap();
    let codes_slice = SpanSlice { offset: co, bytes: cb };
    let scales_slice = SpanSlice { offset: so, bytes: sb };
    let total = cur.total_bytes();
    let base = Arena::hbm(0x1001_6000_0000_0000, total.next_multiple_of(4096))
        .unwrap()
        .backing()
        .subspan(0, total)
        .unwrap();

    for threads in [1usize, 4, 12] {
        let mut hbm = vec![0xCCu8; total as usize];
        let store_ref = &store;
        let moe_ref = &moe;
        let want_normal = ref_scales.iter().all(|&s| (2..=252).contains(&s));
        let (norm_flag, _) = direct_load::packing::run(
            threads,
            |link| {
                link.pool(|pool| {
                    Ok(enqueue_mxfp4_pool(
                        pool,
                        base,
                        codes_slice,
                        scales_slice,
                        ext,
                        moe_ref,
                        true,
                        store_ref,
                    )?)
                })
            },
            |piece, bytes| {
                let off = (piece.part.address() - base.address()) as usize;
                hbm[off..off + bytes.len()].copy_from_slice(bytes);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            norm_flag.load(std::sync::atomic::Ordering::Acquire),
            want_normal,
            "all_normal mismatch at threads={threads}"
        );
        assert_eq!(
            &hbm[co as usize..(co + cb) as usize],
            &ref_codes[..],
            "codes mismatch at threads={threads}"
        );
        assert_eq!(
            &hbm[so as usize..(so + sb) as usize],
            &ref_scales[..],
            "scales mismatch at threads={threads}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v2_mtp_weights_plan_and_bind_fit_prebudgeted_slice_on_nano_and_flash() {
    use crate::engine::nemochonk::cards::stage_loader::MtpLayerWeightsPlan;
    use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
    use g2cf_exec::arena::Arena;

    let make_scan = |layer_idx: usize, e_cnt: usize, d_exp: u32, l_live4: u32, ovf: u32| {
        let tiles_live = l_live4.next_multiple_of(256).max(256) / 256;
        let pairs_live = (l_live4 / 2).max(2);
        let experts: Vec<LiveExpertScan> = (0..e_cnt)
            .map(|_| LiveExpertScan {
                live_j: Vec::new(),
                tiles_live,
                pairs_live,
                blk_off: Vec::new(),
                l_live4,
                w2_ovf_entries: ovf,
                w1_scales_normal: true,
                w2_scales_normal: true,
            })
            .collect();
        MoeLiveScan {
            block_idx: layer_idx,
            d_exp_orig: d_exp,
            d_exp_live: l_live4.next_multiple_of(256).max(256),
            total_w1_tiles: (e_cnt as u32) * tiles_live,
            total_w2_pairs: (e_cnt as u32) * pairs_live,
            scales_normal: [true, true],
            min_live: l_live4,
            max_live: l_live4,
            sum_live: u64::from(l_live4) * (e_cnt as u64),
            experts,
            worth_compacting: l_live4 < d_exp,
        }
    };

    for (label, spec) in [("Nano", nano_spec_for_tests()), ("Flash", flash_spec_for_tests())] {
        let mtp_w = spec.mtp_weights.as_ref().unwrap();
        let layer_spec = &mtp_w.layers[0];
        let e_cnt = spec.moe.num_experts as usize;
        let d_exp = spec.moe.expert_hidden_dim as u32;
        for prec in [DensePrecision::Bf16, DensePrecision::Fp8] {
            let l_plan =
                MtpLayerWeightsPlan::from_layer_with_precision(&spec, layer_spec, prec).unwrap();
            let moe_span = Arena::hbm(
                0x1001_6010_0000_0000,
                l_plan.moe_slice.bytes.next_multiple_of(4096),
            )
            .unwrap()
            .backing()
            .subspan(0, l_plan.moe_slice.bytes)
            .unwrap();

            for (tag, live4, ovf) in [
                ("unpruned_ovf", d_exp, 4u32),
                ("pruned_half_ovf", (d_exp / 2).next_multiple_of(256), 16u32),
                ("pruned_half_no_ovf", (d_exp / 2).next_multiple_of(256), 0u32),
            ] {
                let scan = make_scan(layer_spec.layer_idx, e_cnt, d_exp, live4, ovf);
                let v2 = V2Fp8MtpWeightsPlan::from_scan(&l_plan.moe, &scan)
                    .unwrap_or_else(|e| panic!("{label} {prec:?} {tag}: {e}"));
                assert!(
                    v2.total_bytes <= l_plan.moe_slice.bytes,
                    "{label} {prec:?} {tag}: V2 MTP {} B > prebudgeted moe_slice {} B",
                    v2.total_bytes,
                    l_plan.moe_slice.bytes
                );
                // Dense prefix offsets match `MtpMoeWeightsPlan` verbatim.
                assert_eq!(v2.base.shortcut_norm_w, l_plan.moe.shortcut_norm_w);
                assert_eq!(v2.base.ffn_norm_w, l_plan.moe.ffn_norm_w);
                assert_eq!(v2.base.gate_w, l_plan.moe.gate_w);
                assert_eq!(v2.base.router_biases, l_plan.moe.router_biases);
                assert_eq!(v2.base.down_proj_w, l_plan.moe.down_proj_w);
                assert_eq!(v2.base.down_proj_scale, l_plan.moe.down_proj_scale);
                assert_eq!(v2.base.latent_norm_w, l_plan.moe.latent_norm_w);
                assert_eq!(v2.base.up_proj_w, l_plan.moe.up_proj_w);
                assert_eq!(v2.base.up_proj_scale, l_plan.moe.up_proj_scale);
                assert_eq!(v2.base.shared_w1, l_plan.moe.shared_w1);
                assert_eq!(v2.base.shared_w1_scale, l_plan.moe.shared_w1_scale);
                assert_eq!(v2.base.shared_w2, l_plan.moe.shared_w2);
                assert_eq!(v2.base.shared_w2_scale, l_plan.moe.shared_w2_scale);
                assert_eq!(v2.has_ovf, ovf > 0);
                if live4 < d_exp {
                    assert!(v2.saved_bytes > 0, "{label} {prec:?} {tag} should save HBM bytes");
                }

                let (mw, v2s) = v2.bind(moe_span).unwrap();
                let V2Matrices::Packed {
                    w1_codes_lo,
                    w1_codes_hi,
                    w1_dshifts,
                    w2_codes_lo,
                    w2_codes_hi,
                    w2_dshifts,
                    w2_blk_meta,
                } = v2s.matrices
                else {
                    panic!("expected packed V2 MTP matrices");
                };
                let all_spans = [
                    mw.ffn_norm_w,
                    mw.gate_w,
                    mw.router_biases,
                    mw.down_proj_w,
                    mw.latent_norm_w,
                    mw.up_proj_w,
                    mw.shared_w1,
                    mw.shared_w2,
                    w1_codes_lo,
                    w1_codes_hi,
                    w1_dshifts,
                    v2s.w1_r1_scale,
                    w2_codes_lo,
                    w2_codes_hi,
                    w2_dshifts,
                    v2s.w2_r2_scale,
                    w2_blk_meta,
                    v2s.w2_ovf_idx,
                    v2s.w2_ovf_meta,
                    v2s.w2_ovf_w,
                    v2s.exp_meta,
                ];
                for (i, &sp) in all_spans.iter().enumerate() {
                    assert!(moe_span.contains(sp), "{label} {tag} span[{i}] outside moe_span");
                    assert_eq!(sp.address() % CACHE_LINE, 0, "{label} {tag} span[{i}] unaligned");
                    for &prev in &all_spans[..i] {
                        assert!(!prev.overlaps(sp), "{label} {tag} overlapping V2 MTP spans");
                    }
                }
            }

            // Fail-closed checks on layer mismatch, dim mismatch, and wrong expert count.
            let bad_layer = make_scan(layer_spec.layer_idx + 1, e_cnt, d_exp, d_exp, 0);
            assert!(V2Fp8MtpWeightsPlan::from_scan(&l_plan.moe, &bad_layer).is_err());
            let bad_dim = make_scan(layer_spec.layer_idx, e_cnt, d_exp + 256, d_exp, 0);
            assert!(V2Fp8MtpWeightsPlan::from_scan(&l_plan.moe, &bad_dim).is_err());
            let bad_e = make_scan(layer_spec.layer_idx, e_cnt - 1, d_exp, d_exp, 0);
            assert!(V2Fp8MtpWeightsPlan::from_scan(&l_plan.moe, &bad_e).is_err());
        }
    }
}
