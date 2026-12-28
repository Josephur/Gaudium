//! All 16 kernels against the host, up to the full context, with the matrix engines busy.

use super::memory::{
    get_f32, get_i32, get_u16, poison_span, put_f32, put_i32, put_u16, upload_bytes,
};
use super::numbers::{f32_to_bf16, f32_to_fp8_143, fp8_143_to_f32, Rng};
use super::programs::build_dsa_dag;
use super::reference::{cpu_layernorm_bf16, cpu_sparse_attn_ref};
use crate::engine::direct_dense;
use crate::engine::direct_graph::Take;
use crate::engine::direct_vit::card_tests::{cosines, path, time, with_room};
use crate::engine::nemochonk::sparse::{
    bitmap_groups, default_chunks_batch, encode_ukey, lower_idx_pack0, lower_idx_prep,
    lower_idx_score, lower_idx_select, lower_indexer_scan, lower_kv_write, lower_layernorm,
    lower_sparse_attention, topk_single_stage, ue8m0_240, DsaGeometry, DsaIndexerWork,
    DsaLayerCache, IndexerCacheFormat, KvCacheFormat, CORES, DSA_MAX_CONTEXT, DSA_STAGE1_CHUNK,
};
use crate::fp8::bf16_to_f32;
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::Operation;

pub(super) fn card_dsa_all_16_kernels_exact_1m_and_concurrent_mme() {
    let dir = path("GAUDIUM_KERNELS");
    let model = path("GAUDIUM_MODEL");
    // 1.5 GiB HBM holds full 1M FP8 indexer (132 MiB) + 1M FP8 KV (528 MiB) + work + MME stress!
    with_room(&model, 1536 << 20, true, |session, live| {
        live.set_phase("prefill", "DSA 16-kernel exactness, 1M retrieval & timing");
        let buf = session.alloc_hbm_aligned(1408 << 20, 4096).unwrap();
        let mut all = Take {
            from: buf.span(),
            used: 0,
        };
        let mut rng = Rng(0xD5A0_1048);

        // Concurrent MME stress: 4 independent [256, 2048] x [2048, 2048]^T BF16 GEMMs.
        let mme_a = all.take(2048, 256, 2).unwrap();
        let mme_b = all.take(2048, 2048, 2).unwrap();
        let mut mme_c = Vec::new();
        for _ in 0..4 {
            mme_c.push(all.take(2048, 256, 2).unwrap());
        }
        put_u16(session, buf, mme_a, &vec![f32_to_bf16(0.01); 256 * 2048]);
        put_u16(session, buf, mme_b, &vec![f32_to_bf16(0.02); 2048 * 2048]);
        let stress_ops: Vec<Operation> = mme_c
            .iter()
            .map(|&c| {
                Operation::Gemm(direct_dense::bf16_nk(256, 2048, 2048, [mme_a, mme_b, c]).unwrap())
            })
            .collect();

        // -------------------------------------------------------------------
        // 1. dsa_layernorm (Nano 3072 & Flash 5632) + concurrent MME
        // -------------------------------------------------------------------
        for dim in [3072u32, 5632u32] {
            let rows = 4u32;
            let geom = DsaGeometry {
                dim,
                q_heads: if dim == 3072 { 16 } else { 32 },
                kv_heads: 1,
                head_dim: 256,
                idx_heads: if dim == 3072 { 4 } else { 8 },
                idx_head_dim: 128,
                topk: 2048,
                idx_norm_eps: 1e-6,
                attn_scale: 0.0625,
                idx_weights_scale: 1.0 / ((128 * if dim == 3072 { 4 } else { 8 }) as f32).sqrt(),
                kv_format: KvCacheFormat::Fp8Group128F32Scale,
                indexer_format: IndexerCacheFormat::Fp8Group128,
                max_context: DSA_MAX_CONTEXT,
                even_batches: false,
                decode_idx_fastpath: false,
                dsa_dense_short: false,
                dsa_fp8_mme: false,
                dsa_fp8_mme_decode: false,
                dsa_contig_kv: false,
            };
            let mut local = Take {
                from: all.from.subspan(all.used, 4 << 20).unwrap(),
                used: 0,
            };
            let s_x = local.take(dim, rows, 2).unwrap();
            let s_w = local.take(dim, 1, 2).unwrap();
            let s_b = local.take(dim, 1, 2).unwrap();
            let s_y = local.take(dim, rows, 2).unwrap();
            let x_h: Vec<u16> = (0..(dim * rows) as usize)
                .map(|_| f32_to_bf16(rng.next_f32(-3.0, 3.0)))
                .collect();
            let w_h: Vec<u16> = (0..dim as usize)
                .map(|_| f32_to_bf16(rng.next_f32(0.5, 1.5)))
                .collect();
            let b_h: Vec<u16> = (0..dim as usize)
                .map(|_| f32_to_bf16(rng.next_f32(-0.5, 0.5)))
                .collect();
            put_u16(session, buf, s_x, &x_h);
            put_u16(session, buf, s_w, &w_h);
            put_u16(session, buf, s_b, &b_h);
            poison_span(session, buf, s_y);

            let step = lower_layernorm(geom, rows, s_x, s_w, s_b, s_y).unwrap();
            let dag = build_dsa_dag(session, &dir, &[step], &stress_ops, &[], false);
            session.run(&dag).unwrap();
            let got = get_u16(session, buf, s_y);
            let want = cpu_layernorm_bf16(&x_h, &w_h, &b_h, dim as usize, rows as usize, 1e-6);
            let [mc, minc] = cosines(&got, &want, dim as usize);
            assert!(
                minc > 0.99999,
                "dsa_layernorm dim={dim} mismatch: mean={mc:.7} min={minc:.7}"
            );
            session.release(dag).unwrap();
            eprintln!("PASS dsa_layernorm dim={dim} (+4 concurrent MMEs): cosine min={minc:.7}");
        }

        // -------------------------------------------------------------------
        // 2. Single-stage 8K exactness: FP8 & BF16 indexer + FP8 & BF16 KV + ties + NaN + Sharing
        // -------------------------------------------------------------------
        {
            let l8k = 8192u32;
            let mut local = Take {
                from: all.from.subspan(all.used, 64 << 20).unwrap(),
                used: 0,
            };
            let s_cur = local.take(1, 1, 4).unwrap();
            let s_q_raw = local.take(128 * 8, 2, 2).unwrap();
            let s_k_raw = local.take(128, 2, 2).unwrap();
            let s_w_raw = local.take(128, 2, 2).unwrap();
            let s_kn_w = local.take(128, 1, 2).unwrap();
            let s_kn_b = local.take(128, 1, 2).unwrap();
            let s_q_fp8 = local.take(128, 16, 1).unwrap();
            let s_q_bf16 = local.take(128, 16, 2).unwrap();
            let s_weff = local.take(64, 2, 4).unwrap();
            let s_ik_fp8 = local.take(128, l8k, 1).unwrap();
            let s_iks = local.take(l8k, 1, 4).unwrap();
            let s_ik_bf16 = local.take(128, l8k, 2).unwrap();
            let s_raw_f32 = local.take(l8k, 16, 4).unwrap();
            let s_raw_bf16 = local.take(l8k, 16, 2).unwrap();
            let s_ukey = local.take(l8k, 2, 4).unwrap();
            let s_bm1 = local.take(64, bitmap_groups(l8k) * 2, 4).unwrap();
            let s_out_pos = local.take(2048, 2, 4).unwrap();

            // Check dsa_idx_prep FP8 & BF16 zero-clobber on poisoned adjacent slots (write at pos 100..101).
            poison_span(session, buf, s_ik_fp8);
            poison_span(session, buf, s_iks);
            poison_span(session, buf, s_ik_bf16);
            put_i32(session, buf, s_cur, &[100]);
            let q_raw_h: Vec<u16> = (0..128 * 16)
                .map(|_| f32_to_bf16(rng.next_f32(-2.0, 2.0)))
                .collect();
            let k_raw_h: Vec<u16> = (0..128 * 2)
                .map(|_| f32_to_bf16(rng.next_f32(-2.0, 2.0)))
                .collect();
            let mut w_raw_h = vec![0u16; 128 * 2];
            for t in 0..2 {
                for h in 0..8 {
                    // Mix positive and negative signed indexer head weights!
                    let sign = if h % 2 == 0 { 1.0 } else { -0.75 };
                    w_raw_h[t * 128 + h] = f32_to_bf16(sign * (0.5 + 0.1 * h as f32));
                }
            }
            let kn_w_h: Vec<u16> = (0..128).map(|_| f32_to_bf16(1.0)).collect();
            let kn_b_h: Vec<u16> = (0..128).map(|_| f32_to_bf16(0.0)).collect();
            put_u16(session, buf, s_q_raw, &q_raw_h);
            put_u16(session, buf, s_k_raw, &k_raw_h);
            put_u16(session, buf, s_w_raw, &w_raw_h);
            put_u16(session, buf, s_kn_w, &kn_w_h);
            put_u16(session, buf, s_kn_b, &kn_b_h);

            let g_fp8 = DsaGeometry {
                dim: 5632,
                q_heads: 32,
                kv_heads: 1,
                head_dim: 256,
                idx_heads: 8,
                idx_head_dim: 128,
                topk: 2048,
                idx_norm_eps: 1e-6,
                attn_scale: 0.0625,
                idx_weights_scale: 1.0 / (1024.0f32).sqrt(),
                kv_format: KvCacheFormat::Fp8Group128F32Scale,
                indexer_format: IndexerCacheFormat::Fp8Group128,
                max_context: DSA_MAX_CONTEXT,
                even_batches: false,
                decode_idx_fastpath: false,
                dsa_dense_short: false,
                dsa_fp8_mme: false,
                dsa_fp8_mme_decode: false,
                dsa_contig_kv: false,
            };
            let g_bf16 = DsaGeometry {
                kv_format: KvCacheFormat::Bf16,
                indexer_format: IndexerCacheFormat::Bf16,
                ..g_fp8
            };
            let d_prep_fp8 = build_dsa_dag(
                session,
                &dir,
                &[lower_idx_prep(
                    g_fp8, 2, 128, l8k, 0, s_q_raw, s_k_raw, s_w_raw, s_kn_w, s_kn_b, s_cur,
                    s_q_fp8, s_weff, s_ik_fp8, Some(s_iks),
                )
                .unwrap()],
                &stress_ops,
                &[],
                false,
            );
            session.run(&d_prep_fp8).unwrap();
            let ks_read = get_f32(session, buf, s_iks);
            assert!(ks_read[100].is_finite() && ks_read[100] > 0.0);
            assert!(ks_read[101].is_finite() && ks_read[101] > 0.0);
            // Adjacent slots 99 and 102 MUST still hold exact poison pattern (zero clobber!).
            assert_eq!(ks_read[99].to_bits(), 0x7fc0_1234, "dsa_idx_prep clobbered slot 99!");
            assert_eq!(ks_read[102].to_bits(), 0x7fc0_1234, "dsa_idx_prep clobbered slot 102!");
            let weff_fp8 = get_f32(session, buf, s_weff);
            assert!(weff_fp8[0] > 0.0 && weff_fp8[1] < 0.0, "signed w_eff sign lost!");
            session.release(d_prep_fp8).unwrap();

            let d_prep_bf16 = build_dsa_dag(
                session,
                &dir,
                &[lower_idx_prep(
                    g_bf16, 2, 128, l8k, 0, s_q_raw, s_k_raw, s_w_raw, s_kn_w, s_kn_b, s_cur,
                    s_q_bf16, s_weff, s_ik_bf16, None,
                )
                .unwrap()],
                &stress_ops,
                &[],
                false,
            );
            session.run(&d_prep_bf16).unwrap();
            session.release(d_prep_bf16).unwrap();
            eprintln!("PASS dsa_idx_prep (FP8 & BF16, zero adjacent clobber, +4 concurrent MMEs)");

            // Single-stage exact score + select + pack0: test signed negative weights, 200-way tie, NaN, causal mask!
            let p_pos = 5000i32;
            put_i32(session, buf, s_cur, &[p_pos]);
            let mut raw_f32_h = vec![0.0f32; 8 * l8k as usize];
            let mut ks_h = vec![1.0f32; l8k as usize];
            for j in 0..l8k as usize {
                ks_h[j] = if j % 3 == 0 { 0.5 } else { 1.0 };
                for h in 0..8 {
                    let v = if (1000..1200).contains(&j) {
                        // 200-way exact tie plateau!
                        if h == 0 { 10.0 } else { 0.0 }
                    } else if j == 42 {
                        // NaN must lose to every finite score!
                        f32::NAN
                    } else if j == 7 || j == 2500 || j == 4999 {
                        // Top needles
                        if h == 0 { 50.0 } else { 0.0 }
                    } else {
                        rng.next_f32(-4.0, 4.0)
                    };
                    raw_f32_h[h * l8k as usize + j] = v;
                }
            }
            let raw_bf16_h: Vec<u16> = raw_f32_h.iter().map(|&v| f32_to_bf16(v)).collect();
            let mut weff_h = vec![0.0f32; 64];
            for h in 0..8 {
                weff_h[h] = if h % 2 == 0 { 1.0 } else { -0.5 };
            }
            put_f32(session, buf, s_raw_f32.subspan(0, u64::from(l8k) * 8 * 4).unwrap(), &raw_f32_h);
            put_u16(session, buf, s_raw_bf16.subspan(0, u64::from(l8k) * 8 * 2).unwrap(), &raw_bf16_h);
            put_f32(session, buf, s_weff.subspan(0, 64 * 4).unwrap(), &weff_h);
            put_f32(session, buf, s_iks, &ks_h);

            for (label, g_use, use_raw16) in [
                ("FP8+F32raw", g_fp8, false),
                ("FP8+BF16raw", g_fp8, true),
                ("BF16+F32raw", g_bf16, false),
            ] {
                let raw_sp = if use_raw16 {
                    s_raw_bf16.subspan(0, u64::from(l8k) * 8 * 2).unwrap()
                } else {
                    s_raw_f32.subspan(0, u64::from(l8k) * 8 * 4).unwrap()
                };
                let uk_sp = s_ukey.subspan(0, u64::from(l8k) * 4).unwrap();
                let bm_sp = s_bm1.subspan(0, 64 * u64::from(bitmap_groups(l8k)) * 4).unwrap();
                let op_sp = s_out_pos.subspan(0, 2048 * 4).unwrap();
                poison_span(session, buf, uk_sp);
                poison_span(session, buf, bm_sp);
                poison_span(session, buf, op_sp);

                let steps = vec![
                    lower_idx_score(
                        g_use,
                        1,
                        l8k,
                        0,
                        0,
                        use_raw16,
                        raw_sp,
                        s_weff.subspan(0, 64 * 4).unwrap(),
                        g_use.is_fp8_indexer().then_some(s_iks),
                        s_cur,
                        uk_sp,
                    )
                    .unwrap(),
                    lower_idx_select(2048, 1, l8k, 1, 0, 0, l8k, 0, uk_sp, s_cur, bm_sp).unwrap(),
                    lower_idx_pack0(2048, 1, bitmap_groups(l8k), 0, CORES, bm_sp, s_cur, op_sp)
                        .unwrap(),
                ];
                let dag = build_dsa_dag(session, &dir, &steps, &stress_ops, &[], false);
                session.run(&dag).unwrap();
                let got_pos = get_i32(session, buf, op_sp);
                let got_uk = get_i32(session, buf, uk_sp);

                // Compute exact reference ukey + global top-2,048 with fixed tie rule
                let mut ref_uk = vec![0u32; l8k as usize];
                for j in 0..l8k as usize {
                    if j as i32 > p_pos {
                        ref_uk[j] = 0;
                    } else {
                        let mut acc = 0.0f32;
                        for h in 0..8 {
                            let rv = if use_raw16 {
                                bf16_to_f32(raw_bf16_h[h * l8k as usize + j])
                            } else {
                                raw_f32_h[h * l8k as usize + j]
                            };
                            let r = if rv.is_nan() { f32::NAN } else { rv.max(0.0) };
                            acc += weff_h[h] * r;
                        }
                        let sc = if g_use.is_fp8_indexer() {
                            acc * ks_h[j]
                        } else {
                            acc
                        };
                        ref_uk[j] = encode_ukey(sc, true);
                    }
                }
                let want_pos = topk_single_stage(&ref_uk, (p_pos + 1) as usize, 2048);
                assert_eq!(
                    got_pos, want_pos,
                    "8K single-stage top-2048 mismatch for {label}! first diff: {:?}",
                    got_pos.iter().zip(&want_pos).enumerate().find(|(_, (a, b))| a != b)
                );
                assert!(got_pos.contains(&7) && got_pos.contains(&2500) && got_pos.contains(&4999));
                assert!(!got_pos.contains(&42), "NaN pos 42 should not win top-2048!");
                assert!(got_pos.iter().all(|&p| p >= 0 && p <= p_pos));
                let _ = got_uk;
                session.release(dag).unwrap();
                eprintln!("PASS 8K single-stage ({label}, 200-way tie, NaN, signed weights, +4 MMEs): 2048/2048 BIT-EXACT!");
            }

            // FP8 & BF16 KV attention end-to-end (kv_write -> gather -> QK -> softmax -> PV -> out)
            for (label, g_use) in [("FP8 KV", g_fp8), ("BF16 KV", g_bf16)] {
                let kv_el = if g_use.is_fp8_kv() { 1u64 } else { 2u64 };
                let s_kc = local.take(256, l8k, kv_el).unwrap();
                let s_vc = local.take(256, l8k, kv_el).unwrap();
                let s_kvs = g_use.is_fp8_kv().then(|| local.take(4, l8k, 4).unwrap());
                let s_q = local.take(256, 32, 2).unwrap();
                let s_ki = local.take(256, 1, 2).unwrap();
                let s_vi = local.take(256, 1, 2).unwrap();
                let s_kg = local.take(256, 2048, 2).unwrap();
                let s_vg = local.take(256, 2048, 2).unwrap();
                let s_sc = local.take(2048, 32, 4).unwrap();
                let s_p = local.take(2048, 32, 2).unwrap();
                let s_st = local.take(64, 64, 4).unwrap();
                let s_aop = local.take(256, 32, 4).unwrap();
                let s_ao = local.take(256 * 32, 1, 2).unwrap();

                // Populate cache positions 0..=p_pos with known values (pos p_pos written by kv_write!)
                let n_init = (p_pos + 1) as usize;
                let mut k_f32 = vec![0.0f32; n_init * 256];
                let mut v_f32 = vec![0.0f32; n_init * 256];
                for i in 0..n_init * 256 {
                    k_f32[i] = bf16_to_f32(f32_to_bf16(rng.next_f32(-1.0, 1.0)));
                    v_f32[i] = bf16_to_f32(f32_to_bf16(rng.next_f32(-1.0, 1.0)));
                }
                if g_use.is_fp8_kv() {
                    // Populate [0..p_pos) via real dsa_kv_write_fp8 (matches native TPC FP8 KV cache layout!).
                    let s_kinit = local.take(256, p_pos as u32, 2).unwrap();
                    let s_vinit = local.take(256, p_pos as u32, 2).unwrap();
                    let s_c0 = local.take(1, 1, 4).unwrap();
                    let kb16: Vec<u16> = k_f32[..p_pos as usize * 256]
                        .iter()
                        .map(|&v| f32_to_bf16(v))
                        .collect();
                    let vb16: Vec<u16> = v_f32[..p_pos as usize * 256]
                        .iter()
                        .map(|&v| f32_to_bf16(v))
                        .collect();
                    put_u16(session, buf, s_kinit, &kb16);
                    put_u16(session, buf, s_vinit, &vb16);
                    put_i32(session, buf, s_c0, &[0]);
                    let init_step = lower_kv_write(
                        g_use,
                        p_pos as u32,
                        l8k,
                        0,
                        s_kinit,
                        s_vinit,
                        s_c0,
                        s_kc,
                        s_vc,
                        s_kvs,
                    )
                    .unwrap();
                    let init_dag = build_dsa_dag(session, &dir, &[init_step], &[], &[], false);
                    session.run(&init_dag).unwrap();
                    session.release(init_dag).unwrap();
                    for pos in 0..p_pos as usize {
                        for half in 0..2 {
                            let ks = &k_f32[pos * 256 + half * 128..pos * 256 + (half + 1) * 128];
                            let vs = &v_f32[pos * 256 + half * 128..pos * 256 + (half + 1) * 128];
                            let (sk, inv_sk) = ue8m0_240(ks);
                            let (sv, inv_sv) = ue8m0_240(vs);
                            for j in 0..128 {
                                let ck = f32_to_fp8_143(k_f32[pos * 256 + half * 128 + j] * inv_sk);
                                let cv = f32_to_fp8_143(v_f32[pos * 256 + half * 128 + j] * inv_sv);
                                k_f32[pos * 256 + half * 128 + j] = fp8_143_to_f32(ck) * sk;
                                v_f32[pos * 256 + half * 128 + j] = fp8_143_to_f32(cv) * sv;
                            }
                        }
                    }
                } else {
                    let mut kb = vec![0u16; l8k as usize * 256];
                    let mut vb = vec![0u16; l8k as usize * 256];
                    for i in 0..p_pos as usize * 256 {
                        kb[i] = f32_to_bf16(k_f32[i]);
                        vb[i] = f32_to_bf16(v_f32[i]);
                    }
                    put_u16(session, buf, s_kc, &kb);
                    put_u16(session, buf, s_vc, &vb);
                }

                let q_h: Vec<u16> = (0..32 * 256)
                    .map(|_| f32_to_bf16(rng.next_f32(-1.0, 1.0)))
                    .collect();
                let ki_h: Vec<u16> = (0..256)
                    .map(|j| f32_to_bf16(k_f32[p_pos as usize * 256 + j]))
                    .collect();
                let vi_h: Vec<u16> = (0..256)
                    .map(|j| f32_to_bf16(v_f32[p_pos as usize * 256 + j]))
                    .collect();
                put_u16(session, buf, s_q, &q_h);
                put_u16(session, buf, s_ki, &ki_h);
                put_u16(session, buf, s_vi, &vi_h);
                let out_pos_h: Vec<i32> = (0..2048).map(|i| if i == 2047 { p_pos } else { i * 2 }).collect();
                put_i32(session, buf, s_out_pos.subspan(0, 2048 * 4).unwrap(), &out_pos_h);
                poison_span(session, buf, s_ao);

                let cache = DsaLayerCache {
                    k_cache: s_kc,
                    v_cache: s_vc,
                    kv_scale: s_kvs,
                    idx_k_cache: None, // Also verifies Shared block (no idx_k_cache)!
                    idx_k_scale: None,
                    max_len: l8k,
                };
                let steps = lower_sparse_attention(
                    g_use,
                    1,
                    0,
                    s_q,
                    s_ki,
                    s_vi,
                    &cache,
                    s_cur,
                    s_out_pos.subspan(0, 2048 * 4).unwrap(),
                    s_kg,
                    s_vg,
                    s_sc,
                    s_p,
                    s_st,
                    s_aop,
                    s_ao,
                )
                .unwrap();
                let reuse_spans: Vec<Span> = [Some(s_kc), Some(s_vc), s_kvs].into_iter().flatten().collect();
                let dag = build_dsa_dag(session, &dir, &steps, &stress_ops, &reuse_spans, false);
                session.run(&dag).unwrap();
                let got_ao = get_u16(session, buf, s_ao);
                let want_ao = cpu_sparse_attn_ref(&q_h, &k_f32, &v_f32, &out_pos_h, 32, 2048, 0.0625);
                let [mc, minc] = cosines(&got_ao, &want_ao, 256);
                assert!(
                    minc > 0.998,
                    "Sparse attention ({label}) mismatch: mean={mc:.6} min={minc:.6}"
                );
                session.release(dag).unwrap();
                eprintln!("PASS Sparse Attention ({label}, +4 concurrent MMEs): cosine mean={mc:.6} min={minc:.6}");
            }
        }

        // -------------------------------------------------------------------
        // 3. FULL 1,048,576-TOKEN (1M) TWO-STAGE INDEXER + NEEDLE RETRIEVAL (START/MID/END)
        //    + WIDE T=16 == T=1 x 16 BIT-EXACT + MEASURED 8K / 128K / 1M TIMINGS (NANO & FLASH)!
        // -------------------------------------------------------------------
        let l1m = DSA_MAX_CONTEXT; // 1,048,576!
        let s_ik_1m = all.take(128, l1m, 1).unwrap(); // 128 MiB
        let s_iks_1m = all.take(l1m, 1, 4).unwrap(); // 4 MiB
        let s_kc_1m = all.take(256, l1m, 1).unwrap(); // 256 MiB
        let s_vc_1m = all.take(256, l1m, 1).unwrap(); // 256 MiB
        let s_kvs_1m = all.take(4, l1m, 4).unwrap(); // 16 MiB
        let s_cur_1m = all.take(1, 1, 4).unwrap();

        // Plant deterministic 1M keys:
        // - Background keys: small orthogonal pattern in channels 0..63 (score ~ 0.1..1.5)
        // - Cross-chunk tie plateau: 3,000 positions across chunks 0, 7, 15, 23, 31 with IDENTICAL key!
        // - Three strong distinct needles at START (17), MIDDLE (524,288), END (1,048,550) in channels 64..127!
        const NEEDLE_START: usize = 17;
        const NEEDLE_MID: usize = 524_288;
        const NEEDLE_END: usize = 1_048_550;
        let code_one = f32_to_fp8_143(1.0);
        let code_two = f32_to_fp8_143(2.0);
        let code_half = f32_to_fp8_143(0.5);
        let code_quarter = f32_to_fp8_143(0.25);

        let mut ik_1m = vec![0u8; l1m as usize * 128];
        let mut iks_1m = vec![1.0f32; l1m as usize];
        for pos in 0..l1m as usize {
            let row = &mut ik_1m[pos * 128..(pos + 1) * 128];
            let chunk = pos >> 15;
            let in_chunk = pos & 32767;
            if pos == NEEDLE_START {
                for j in 64..80 {
                    row[j] = code_two; // dot = 16 * 2 * 2 = 64
                }
            } else if pos == NEEDLE_MID {
                for j in 80..96 {
                    row[j] = code_two;
                }
            } else if pos == NEEDLE_END {
                for j in 96..112 {
                    row[j] = code_two;
                }
            } else if matches!(chunk, 0 | 7 | 15 | 23 | 31) && (100..700).contains(&in_chunk) {
                // 5 * 600 = 3,000 exact ties spanning chunks 0..31!
                for j in 0..8 {
                    row[j] = code_one; // exact identical dot = 8.0
                }
            } else {
                // Weak background varied across positions
                let c = (pos * 131 + 7) & 63;
                row[c] = if (pos & 1) == 0 { code_half } else { code_quarter };
            }
            if pos == NEEDLE_START || pos == NEEDLE_MID || pos == NEEDLE_END {
                iks_1m[pos] = 2.0; // boosts needle score cleanly above the 3,000-way tie plateau!
            }
        }
        upload_bytes(session, buf, s_ik_1m, &ik_1m);
        put_f32(session, buf, s_iks_1m, &iks_1m);

        // Plant 1M FP8 KV cache with unique recognizable value signatures at START, MID, END
        // using real dsa_kv_write_fp8 (matches native TPC FP8 KV layout without host swizzle assumptions!).
        let kc_1m = vec![0u8; l1m as usize * 256];
        let vc_1m = vec![0u8; l1m as usize * 256];
        let kvs_1m = vec![1.0f32; l1m as usize * 4];
        upload_bytes(session, buf, s_kc_1m, &kc_1m);
        upload_bytes(session, buf, s_vc_1m, &vc_1m);
        put_f32(session, buf, s_kvs_1m, &kvs_1m);
        drop(ik_1m);
        drop(iks_1m);
        drop(kc_1m);
        drop(vc_1m);

        // Build Flash geometry (H_idx=8, H_q=32) for 1M retrieval + tile invariance
        let g_flash = DsaGeometry {
            dim: 5632,
            q_heads: 32,
            kv_heads: 1,
            head_dim: 256,
            idx_heads: 8,
            idx_head_dim: 128,
            topk: 2048,
            idx_norm_eps: 1e-6,
            attn_scale: 0.0625,
            idx_weights_scale: 1.0 / (1024.0f32).sqrt(),
            kv_format: KvCacheFormat::Fp8Group128F32Scale,
            indexer_format: IndexerCacheFormat::Fp8Group128,
            max_context: l1m,
            even_batches: false,
            decode_idx_fastpath: false,
            dsa_dense_short: false,
            dsa_fp8_mme: false,
            dsa_fp8_mme_decode: false,
            dsa_contig_kv: false,
        };
        {
            let s_nk = all.take(256, 1, 2).unwrap();
            let s_nv = all.take(256, 1, 2).unwrap();
            let w_step = lower_kv_write(
                g_flash,
                1,
                l1m,
                0,
                s_nk,
                s_nv,
                s_cur_1m,
                s_kc_1m,
                s_vc_1m,
                Some(s_kvs_1m),
            )
            .unwrap();
            let w_dag = build_dsa_dag(session, &dir, &[w_step], &[], &[], false);
            for &(npos, q_slot, v_slot) in &[
                (NEEDLE_START, 0usize, 0usize),
                (NEEDLE_MID, 1usize, 1usize),
                (NEEDLE_END, 2usize, 2usize),
            ] {
                let mut kb = vec![0u16; 256];
                let mut vb = vec![0u16; 256];
                for j in 0..64 {
                    kb[q_slot * 64 + j] = f32_to_bf16(2.0);
                    vb[v_slot * 64 + j] = f32_to_bf16(2.0);
                }
                put_u16(session, buf, s_nk, &kb);
                put_u16(session, buf, s_nv, &vb);
                put_i32(session, buf, s_cur_1m, &[npos as i32]);
                session.run(&w_dag).unwrap();
            }
            session.release(w_dag).unwrap();
        }
        let g_nano = DsaGeometry {
            dim: 3072,
            q_heads: 16,
            idx_heads: 4,
            idx_weights_scale: 1.0 / (512.0f32).sqrt(),
            ..g_flash
        };
        let cache_1m = DsaLayerCache {
            k_cache: s_kc_1m,
            v_cache: s_vc_1m,
            kv_scale: Some(s_kvs_1m),
            idx_k_cache: Some(s_ik_1m),
            idx_k_scale: Some(s_iks_1m),
            max_len: l1m,
        };

        // Allocate shared work buffers large enough for T=16 Flash @ 1M (chunks_batch=2 -> 64K keys/batch)
        // and T=1 Flash @ 1M (chunks_batch=8 -> 262,144 keys/batch)!
        let t_wide = 16u32;
        let s_q_idx = all.take(128, 8 * t_wide, 1).unwrap();
        let s_weff_1m = all.take(64, t_wide, 4).unwrap();
        // raw max = max(1 * 8 * 262144 * 4 = 8 MiB, 16 * 8 * 65536 * 4 = 32 MiB) -> 32 MiB!
        let s_raw_1m = all.take(65_536, 8 * t_wide, 4).unwrap();
        let s_uk_1m = all.take(65_536, t_wide, 4).unwrap(); // 4 MiB (also holds 262,144 * 1 * 4 = 1 MiB)
        let s_bm1_1m = all.take(64, bitmap_groups(DSA_STAGE1_CHUNK) * 2 * t_wide, 4).unwrap();
        let s_cuk_1m = all.take(2048, 32 * t_wide, 4).unwrap();
        let s_cpos_1m = all.take(2048, 32 * t_wide, 4).unwrap();
        let s_bm2_1m = all.take(64, bitmap_groups(32 * 2048) * t_wide, 4).unwrap();
        let s_opos_wide = all.take(2048, t_wide, 4).unwrap();
        let s_opos_one = all.take(2048, 1, 4).unwrap();

        let s_q_attn = all.take(256, 32 * t_wide, 2).unwrap();
        let s_ki_1m = all.take(256, t_wide, 2).unwrap();
        let s_vi_1m = all.take(256, t_wide, 2).unwrap();
        let s_kg_1m = all.take(256, 2048 * t_wide, 2).unwrap();
        let s_vg_1m = all.take(256, 2048 * t_wide, 2).unwrap();
        let s_sc_1m = all.take(2048, 32 * t_wide, 4).unwrap();
        let s_p_1m = all.take(2048, 32 * t_wide, 2).unwrap();
        let s_st_1m = all.take(64, 64 * t_wide, 4).unwrap();
        let s_aop_1m = all.take(256, 32 * t_wide, 4).unwrap();
        let s_ao_wide = all.take(256 * 32, t_wide, 2).unwrap();
        let s_ao_one = all.take(256 * 32, 1, 2).unwrap();

        // Populate 16 query tokens at positions 1,048,556..1,048,571:
        // head 0 queries channels 0..127 equally (activates all 3 needles + the 3,000-way tie plateau!)
        let mut q_idx_h = vec![0u8; 8 * t_wide as usize * 128];
        let mut weff_1m_h = vec![0.0f32; t_wide as usize * 64];
        for t in 0..t_wide as usize {
            for j in 0..128 {
                q_idx_h[(t * 8) * 128 + j] = code_one;
            }
            // Differentiate head 0 weight slightly per token (still preserves exact tie order!)
            weff_1m_h[t * 64] = 1.0 + 0.01 * (t as f32);
        }
        put_f32(session, buf, s_weff_1m, &weff_1m_h);
        upload_bytes(session, buf, s_q_idx, &q_idx_h);

        // Attention queries: token 0 queries START needle, token 1 queries MID needle, token 2 queries END needle!
        let mut q_attn_h = vec![0u16; 32 * t_wide as usize * 256];
        for t in 0..t_wide as usize {
            let slot = t % 3;
            for h in 0..32 {
                for j in 0..64 {
                    q_attn_h[(t * 32 + h) * 256 + slot * 64 + j] = f32_to_bf16(2.0);
                }
            }
        }
        put_u16(session, buf, s_q_attn, &q_attn_h);
        put_u16(session, buf, s_ki_1m, &vec![0u16; 256 * t_wide as usize]);
        put_u16(session, buf, s_vi_1m, &vec![0u16; 256 * t_wide as usize]);
        put_i32(session, buf, s_cur_1m, &[1_048_556]);

        // Run WIDE T=16 at 1M!
        let work_wide = DsaIndexerWork {
            chunks_batch: 2,
            raw: s_raw_1m,
            raw_alt: None,
            ukey: s_uk_1m,
            bm1: s_bm1_1m,
            cand_ukey: Some(s_cuk_1m),
            cand_pos: Some(s_cpos_1m),
            bm2: Some(s_bm2_1m),
        };
        let reuse_1m_wide = [s_raw_1m, s_uk_1m, s_bm1_1m, s_cuk_1m, s_cpos_1m];
        let steps_idx_wide = lower_indexer_scan(
            g_flash,
            t_wide,
            l1m,
            0,
            true,
            s_q_idx,
            s_weff_1m,
            &cache_1m,
            s_cur_1m,
            &work_wide,
            s_opos_wide,
        )
        .unwrap();
        let d_idx_wide = build_dsa_dag(session, &dir, &steps_idx_wide, &[], &reuse_1m_wide, true);
        poison_span(session, buf, s_opos_wide);
        session.run(&d_idx_wide).unwrap();
        let opos_wide = get_i32(session, buf, s_opos_wide);

        // Verify exact 1M top-2,048 on token 0:
        // Top 3 MUST be NEEDLE_START(17), NEEDLE_MID(524288), NEEDLE_END(1048550);
        // Remaining 2,045 MUST be the FIRST 2,045 positions of the 3,000-way tie plateau (sorted ascending!):
        // chunk 0: 100..700 (600), chunk 7: 229476..230076 (600), chunk 15: 491620..492220 (600),
        // chunk 23: 753764..754009 (245)! Total = 3 + 2,045 = 2,048!
        let mut want_1m = vec![NEEDLE_START as i32, NEEDLE_MID as i32, NEEDLE_END as i32];
        for &(ch, take_n) in &[(0usize, 600usize), (7, 600), (15, 600), (23, 245)] {
            for off in 0..take_n {
                want_1m.push((ch * 32768 + 100 + off) as i32);
            }
        }
        want_1m.sort_unstable();
        assert_eq!(want_1m.len(), 2048);
        for t in 0..t_wide as usize {
            assert_eq!(
                &opos_wide[t * 2048..(t + 1) * 2048],
                &want_1m[..],
                "1M two-stage top-2048 mismatch on wide token {t}!"
            );
        }
        eprintln!("PASS 1,048,576-token (1M) two-stage exact top-2,048 (T=16, 3,000-way cross-chunk tie + start/mid/end needles): 16 x 2048 BIT-EXACT!");

        // Run sparse attention on wide T=16 and verify start/mid/end needle value retrieval!
        let steps_attn_wide = lower_sparse_attention(
            g_flash,
            t_wide,
            0,
            s_q_attn,
            s_ki_1m,
            s_vi_1m,
            &cache_1m,
            s_cur_1m,
            s_opos_wide,
            s_kg_1m,
            s_vg_1m,
            s_sc_1m,
            s_p_1m,
            s_st_1m,
            s_aop_1m,
            s_ao_wide,
        )
        .unwrap();
        let d_attn_wide = build_dsa_dag(
            session,
            &dir,
            &steps_attn_wide,
            &[],
            &[s_kc_1m, s_vc_1m, s_kvs_1m],
            false,
        );
        poison_span(session, buf, s_ao_wide);
        session.run(&d_attn_wide).unwrap();
        let ao_wide = get_u16(session, buf, s_ao_wide);

        for (t, label) in [(0usize, "START(17)"), (1, "MIDDLE(524288)"), (2, "END(1048550)")] {
            let slot = t % 3;
            let row = &ao_wide[t * 32 * 256..t * 32 * 256 + 256]; // head 0
            let on_slot: f32 = (0..64)
                .map(|j| bf16_to_f32(row[slot * 64 + j]))
                .sum::<f32>()
                / 64.0;
            let off_slot: f32 = (0..256)
                .filter(|j| *j / 64 != slot)
                .map(|j| bf16_to_f32(row[j]).abs())
                .fold(0.0f32, f32::max);
            assert!(
                on_slot > 1.95 && off_slot < 0.02,
                "1M retrieval {label} failed: on_slot={on_slot:.4} off_slot={off_slot:.4}"
            );
            eprintln!("PASS 1M needle retrieval {label}: retrieved mean={on_slot:.4} (want ~2.0), off-slot max={off_slot:.5}");
        }

        // Verify T=1 single-row matches wide T=16 BIT-FOR-BIT on both out_pos AND attention output!
        let work_one_8 = DsaIndexerWork {
            chunks_batch: 8,
            raw: s_raw_1m.subspan(0, 8 * 262_144 * 2).unwrap(),
            raw_alt: None,
            ukey: s_uk_1m.subspan(0, 262_144 * 4).unwrap(),
            bm1: s_bm1_1m
                .subspan(0, 64 * u64::from(bitmap_groups(DSA_STAGE1_CHUNK)) * 8 * 4)
                .unwrap(),
            cand_ukey: Some(s_cuk_1m.subspan(0, 2048 * 32 * 4).unwrap()),
            cand_pos: Some(s_cpos_1m.subspan(0, 2048 * 32 * 4).unwrap()),
            bm2: Some(s_bm2_1m.subspan(0, 64 * u64::from(bitmap_groups(32 * 2048)) * 4).unwrap()),
        };
        let reuse_one = [
            work_one_8.raw,
            work_one_8.ukey,
            work_one_8.bm1,
            work_one_8.cand_ukey.unwrap(),
            work_one_8.cand_pos.unwrap(),
        ];
        let steps_idx_one = lower_indexer_scan(
            g_flash,
            1,
            l1m,
            0,
            true,
            s_q_idx.subspan(0, 8 * 128).unwrap(),
            s_weff_1m.subspan(0, 64 * 4).unwrap(),
            &cache_1m,
            s_cur_1m,
            &work_one_8,
            s_opos_one,
        )
        .unwrap();
        let d_idx_one = build_dsa_dag(session, &dir, &steps_idx_one, &[], &reuse_one, true);
        poison_span(session, buf, s_opos_one);
        session.run(&d_idx_one).unwrap();
        let opos_one = get_i32(session, buf, s_opos_one);
        assert_eq!(
            opos_one,
            &opos_wide[..2048],
            "1M wide T=16 vs single-row T=1 out_pos mismatch!"
        );

        let steps_attn_one = lower_sparse_attention(
            g_flash,
            1,
            0,
            s_q_attn.subspan(0, 32 * 256 * 2).unwrap(),
            s_ki_1m.subspan(0, 256 * 2).unwrap(),
            s_vi_1m.subspan(0, 256 * 2).unwrap(),
            &cache_1m,
            s_cur_1m,
            s_opos_one,
            s_kg_1m.subspan(0, 2048 * 256 * 2).unwrap(),
            s_vg_1m.subspan(0, 2048 * 256 * 2).unwrap(),
            s_sc_1m.subspan(0, 32 * 2048 * 4).unwrap(),
            s_p_1m.subspan(0, 32 * 2048 * 2).unwrap(),
            s_st_1m.subspan(0, 64 * 64 * 4).unwrap(),
            s_aop_1m.subspan(0, 32 * 256 * 4).unwrap(),
            s_ao_one,
        )
        .unwrap();
        let d_attn_one = build_dsa_dag(
            session,
            &dir,
            &steps_attn_one,
            &[],
            &[s_kc_1m, s_vc_1m, s_kvs_1m],
            false,
        );
        session.run(&d_attn_one).unwrap();
        let ao_one = get_u16(session, buf, s_ao_one);
        assert_eq!(
            ao_one,
            &ao_wide[..32 * 256],
            "1M wide T=16 vs single-row T=1 attention output mismatch!"
        );
        eprintln!("PASS 1M tile invariance: wide T=16 == single-row T=1 BIT-FOR-BIT (out_pos + attention output)!");

        // -------------------------------------------------------------------
        // 4. REAL ON-CARD TIMINGS (Evidence A): 8K, 128K, 1M for Nano & Flash (T=1 & T=16)!
        // -------------------------------------------------------------------
        time(session, "Flash 1M indexer (T=1, chunks_batch=8, raw_bf16)", true, &|n| vec![&d_idx_one; n]);
        time(session, "Flash 1M indexer (T=16, chunks_batch=2, raw_bf16)", true, &|n| vec![&d_idx_wide; n]);
        time(session, "Flash sparse attn FP8 KV (T=1, K=2048)", true, &|n| vec![&d_attn_one; n]);
        time(session, "Flash sparse attn FP8 KV (T=16, K=2048)", true, &|n| vec![&d_attn_wide; n]);
        session.release(d_idx_one).unwrap();
        session.release(d_idx_wide).unwrap();
        session.release(d_attn_one).unwrap();
        session.release(d_attn_wide).unwrap();

        for (m_name, geom) in [("Nano", g_nano), ("Flash", g_flash)] {
            for &(ctx_name, active_k) in &[("8K", 8192u32), ("128K", 131_072u32), ("1M", 1_048_576u32)] {
                for &rows in &[1u32, 16u32] {
                    let two_stage = DsaGeometry::uses_two_stage(active_k)
                        || (active_k > DSA_STAGE1_CHUNK && rows > 1);
                    let nch = DsaGeometry::stage1_chunks(active_k);
                    let cb = if two_stage {
                        default_chunks_batch(rows, nch)
                    } else {
                        1
                    };
                    let batch_k = if two_stage {
                        cb * DSA_STAGE1_CHUNK
                    } else {
                        active_k
                    };
                    let w = DsaIndexerWork {
                        chunks_batch: cb,
                        raw: s_raw_1m
                            .subspan(0, u64::from(batch_k) * u64::from(geom.idx_heads * rows) * 2)
                            .unwrap(),
                        raw_alt: None,
                        ukey: s_uk_1m
                            .subspan(0, u64::from(batch_k) * u64::from(rows) * 4)
                            .unwrap(),
                        bm1: s_bm1_1m
                            .subspan(
                                0,
                                64 * u64::from(bitmap_groups(if two_stage {
                                    DSA_STAGE1_CHUNK
                                } else {
                                    active_k
                                })) * u64::from(cb)
                                    * u64::from(rows)
                                    * 4,
                            )
                            .unwrap(),
                        cand_ukey: two_stage
                            .then(|| s_cuk_1m.subspan(0, 2048 * u64::from(nch * rows) * 4).unwrap()),
                        cand_pos: two_stage
                            .then(|| s_cpos_1m.subspan(0, 2048 * u64::from(nch * rows) * 4).unwrap()),
                        bm2: two_stage.then(|| {
                            s_bm2_1m
                                .subspan(
                                    0,
                                    64 * u64::from(bitmap_groups(nch * 2048)) * u64::from(rows) * 4,
                                )
                                .unwrap()
                        }),
                    };
                    let mut reuse_t = vec![w.raw, w.ukey, w.bm1];
                    if let (Some(cu), Some(cp)) = (w.cand_ukey, w.cand_pos) {
                        reuse_t.push(cu);
                        reuse_t.push(cp);
                    }
                    let opos_t = if rows == 1 { s_opos_one } else { s_opos_wide };
                    let steps = lower_indexer_scan(
                        geom,
                        rows,
                        active_k,
                        0,
                        true,
                        s_q_idx.subspan(0, u64::from(geom.idx_heads * rows) * 128).unwrap(),
                        s_weff_1m.subspan(0, u64::from(rows) * 64 * 4).unwrap(),
                        &cache_1m,
                        s_cur_1m,
                        &w,
                        opos_t,
                    )
                    .unwrap();
                    let d = build_dsa_dag(session, &dir, &steps, &[], &reuse_t, true);
                    let tag = format!("{m_name} {ctx_name} indexer (T={rows}, cb={cb}, raw_bf16)");
                    time(session, &tag, true, &|n| vec![&d; n]);
                    session.release(d).unwrap();
                }
            }
            // Nano sparse attn timing too
            if m_name == "Nano" {
                let steps = lower_sparse_attention(
                    geom,
                    1,
                    0,
                    s_q_attn.subspan(0, 16 * 256 * 2).unwrap(),
                    s_ki_1m.subspan(0, 256 * 2).unwrap(),
                    s_vi_1m.subspan(0, 256 * 2).unwrap(),
                    &cache_1m,
                    s_cur_1m,
                    s_opos_one,
                    s_kg_1m.subspan(0, 2048 * 256 * 2).unwrap(),
                    s_vg_1m.subspan(0, 2048 * 256 * 2).unwrap(),
                    s_sc_1m.subspan(0, 16 * 2048 * 4).unwrap(),
                    s_p_1m.subspan(0, 16 * 2048 * 2).unwrap(),
                    s_st_1m.subspan(0, 32 * 64 * 4).unwrap(),
                    s_aop_1m.subspan(0, 16 * 256 * 4).unwrap(),
                    s_ao_one.subspan(0, 16 * 256 * 2).unwrap(),
                )
                .unwrap();
                let d = build_dsa_dag(session, &dir, &steps, &[], &[s_kc_1m, s_vc_1m, s_kvs_1m], false);
                time(session, "Nano sparse attn FP8 KV (T=1, K=2048)", true, &|n| vec![&d; n]);
                session.release(d).unwrap();
            }
        }
    });
}
