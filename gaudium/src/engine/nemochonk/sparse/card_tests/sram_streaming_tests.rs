//! The scan that streams through SRAM: exactness and speed.

use super::memory::{get_i32, put_f32, put_i32, upload_bytes};
use super::numbers::f32_to_fp8_143;
use super::programs::{build_dsa_dag_dataflow, build_dsa_dag_fallible};
use crate::engine::direct_graph::Take;
use crate::engine::direct_vit::card_tests::{path, with_room};
use crate::engine::nemochonk::sparse::{
    bitmap_groups, default_chunks_batch, lower_idx_stream_pack, lower_idx_stream_score,
    lower_idx_stream_sel, lower_indexer_scan, lower_indexer_sram_stream, ue8m0_240, BLayout,
    DsaGeometry, DsaIndexerWork, DsaLayerCache, DsaSramStreamPlan, DsaStep, IndexerCacheFormat,
    KvCacheFormat, DSA_MAX_CONTEXT, DSA_SRAM_ARENA_BYTES, DSA_STAGE1_CHUNK,
    DSA_STREAM_MAX_PANEL_ROWS,
};
use crate::engine::nemochonk::spec::{MixerSpec, NemoChonkSpec};
use crate::fp8::bf16_to_f32;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::packets::dag::Operation;
use g2cf_exec::runtime::dag::DagSession;
use std::collections::BTreeMap;

pub(super) fn card_dsa_sram_streaming_1m_benchmark_and_verify() {
    let dir = path("GAUDIUM_KERNELS");
    let model_dir = path("GAUDIUM_MODEL");
    let spec = NemoChonkSpec::from_dir(&model_dir).expect("load Nano spec");

    let g_nano = DsaGeometry::from_spec(
        &spec,
        &spec.dsa,
        KvCacheFormat::Fp8Group128F32Scale,
        IndexerCacheFormat::Fp8Group128,
    )
    .unwrap();
    let g_flash = DsaGeometry {
        dim: 5632,
        q_heads: 32,
        kv_heads: 1,
        head_dim: 256,
        idx_heads: 8,
        idx_head_dim: 128,
        topk: 2048,
        idx_norm_eps: 1e-6,
        attn_scale: 1.0 / (256.0f32).sqrt(),
        idx_weights_scale: 1.0 / (128.0f32 * 8.0).sqrt(),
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

    let l8k = 8_192u32;
    let l128k = 131_072u32;
    let l1m = 1_048_576u32;
    let max_t = 1_024u32;

    with_room(&model_dir, 1u64 << 30, true, |session, live| {
        live.set_phase("prefill", "N3 DSA 48 MiB SRAM descending streaming 1M verify+bench");
        let _ = crate::engine::direct_trace::configure_sob_audit(session);
        let buf = session.alloc_hbm_aligned(512u64 << 20, 4096).unwrap();
        let mut all = Take {
            from: buf.span(),
            used: 0,
        };
        let s_ikc = all.take(128, l1m, 1).unwrap();      // 128 MiB idx_k_cache
        let s_iks = all.take(1, l1m, 4).unwrap();        // 4 MiB idx_k_scale
        let s_kc = all.take(256, 256, 1).unwrap();
        let s_vc = all.take(256, 256, 1).unwrap();
        let s_kvs = all.take(4, 256, 4).unwrap();
        let s_q_idx = all.take(128 * 8, max_t, 1).unwrap(); // 1 MiB Q_idx [1024*8, 128]
        let s_weff = all.take(64, max_t, 4).unwrap();       // 256 KiB w_eff [64, 1024]
        let s_cur = all.take(1, 1, 4).unwrap();
        let s_opos_stream = all.take(2048, max_t, 4).unwrap();
        let s_opos_ref = all.take(2048, max_t, 4).unwrap();
        let s_meta_diag = all.take(64, 256, 4).unwrap();
        // Compact HBM workspace for T=1..16 two-stage exact reference & comparison
        let s_raw_hbm = all.take(262_144, 8 * 16, 2).unwrap();
        let s_uk_hbm = all.take(262_144, 16, 4).unwrap();
        let s_bm1_hbm = all.take(64, 16 * 8 * 16, 4).unwrap();
        let s_cuk_hbm = all.take(2048, 32 * 16, 4).unwrap();
        let s_cpos_hbm = all.take(2048, 32 * 16, 4).unwrap();
        let s_bm2_hbm = all.take(64, 32 * 16, 4).unwrap();

        let cache = DsaLayerCache {
            max_len: l1m,
            k_cache: s_kc,
            v_cache: s_vc,
            kv_scale: Some(s_kvs),
            idx_k_cache: Some(s_ikc),
            idx_k_scale: Some(s_iks),
        };

        // Allocate ONE N2+N3 agreed 46 MiB transient SRAM arena!
        let sram_buf = session.alloc_sram(DSA_SRAM_ARENA_BYTES).unwrap();
        let sram_span = sram_buf.span();
        eprintln!(
            "Allocated agreed transient SRAM arena: {} MiB ({} B) at {:#x}",
            sram_span.bytes() >> 20,
            sram_span.bytes(),
            sram_span.address()
        );

        let run_stream = |session: &mut DagSession,
                          geom: DsaGeometry,
                          active_k: u32,
                          rows: u32,
                          diag_meta: bool|
         -> (f64, f64, f64, f64, f64, f64, Vec<i32>, Vec<i32>) {
            let panel = rows.min(DSA_STREAM_MAX_PANEL_ROWS);
            let n_panels = rows / panel;
            assert_eq!(n_panels * panel, rows);
            let mut plan = DsaSramStreamPlan::bind(sram_span, geom, panel).unwrap();
            if diag_meta {
                plan.meta = s_meta_diag.subspan(0, 64 * u64::from(panel) * 4).unwrap();
            }
            let mut total_dev = 0.0;
            let mut total_mme = 0.0;
            let mut total_tpc = 0.0;
            let mut total_both = 0.0;
            let mut total_union = 0.0;
            let mut total_neither = 0.0;
            let mut all_meta = Vec::new();
            for p_idx in 0..n_panels {
                let row0 = p_idx * panel;
                let q_sub = s_q_idx
                    .subspan(
                        u64::from(row0 * geom.idx_heads) * 128,
                        u64::from(panel * geom.idx_heads) * 128,
                    )
                    .unwrap();
                let w_sub = s_weff
                    .subspan(u64::from(row0) * 64 * 4, u64::from(panel) * 64 * 4)
                    .unwrap();
                let o_sub = s_opos_stream
                    .subspan(u64::from(row0) * 2048 * 4, u64::from(panel) * 2048 * 4)
                    .unwrap();
                let steps = lower_indexer_sram_stream(
                    geom, active_k, row0, q_sub, w_sub, &cache, s_cur, &plan, o_sub,
                )
                .unwrap();
                let reuse = plan.reuse_spans(o_sub);
                let dag = build_dsa_dag_dataflow(session, &dir, &steps, &reuse).unwrap();
                // Warmup once, then measure 3 runs via direct_trace::capture and take median.
                session.run(&dag).unwrap();
                let mut runs = Vec::with_capacity(3);
                for _ in 0..3 {
                    let (split, _) = crate::engine::direct_trace::capture(session, &dag).unwrap();
                    runs.push(split);
                }
                runs.sort_by_key(|s| s.span);
                let sp = &runs[1];
                let dev_us = sp.span as f64 / 50.0;
                let mme_u = sp.mme;
                let tpc_u = sp.tpc;
                let both_u = sp.both;
                let uni_u = mme_u + tpc_u - both_u;
                let nei_u = sp.idle;
                total_dev += dev_us;
                total_mme += mme_u as f64 / 50.0;
                total_tpc += tpc_u as f64 / 50.0;
                total_both += both_u as f64 / 50.0;
                total_union += uni_u as f64 / 50.0;
                total_neither += nei_u as f64 / 50.0;
                if diag_meta {
                    all_meta.extend_from_slice(&get_i32(session, buf, plan.meta));
                }
                session.release(dag).unwrap();
            }
            let out = get_i32(
                session,
                buf,
                s_opos_stream.subspan(0, u64::from(rows) * 2048 * 4).unwrap(),
            );
            (
                total_dev,
                total_mme,
                total_tpc,
                total_both,
                total_union,
                total_neither,
                out,
                all_meta,
            )
        };

        // Helper to upload synthetic Q_idx, w_eff, idx_k_cache, idx_k_scale for any workload.
        let mut rng_state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u32 = || -> u32 {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            (rng_state >> 16) as u32
        };

        // Prepare baseline random FP8 keys (1M) + varied Q_idx (1024x8) + signed w_eff (1024x64)
        let mut k_rand = vec![0u8; (l1m as usize) * 128];
        for (idx, b) in k_rand.iter_mut().enumerate() {
            let v = ((idx.wrapping_mul(2654435761) >> 24) as u8) & 0x3F;
            *b = if (idx & 7) == 0 { 0x38 | (v & 7) } else { v };
        }
        let mut ks_rand = vec![0.0f32; l1m as usize];
        for (j, s) in ks_rand.iter_mut().enumerate() {
            let r = (next_u32() & 0xFFFF) as f32 / 65536.0;
            *s = 0.25 + r * 1.75 + if j == 17 || j == 524_288 || j == 1_048_550 { 20.0 } else { 0.0 };
        }
        let mut q_rand = vec![0u8; (max_t as usize) * 8 * 128];
        for (idx, b) in q_rand.iter_mut().enumerate() {
            *b = 0x30 | ((idx.wrapping_mul(1103515245) >> 16) as u8 & 0x0F);
        }
        let mut we_rand = vec![0.0f32; (max_t as usize) * 64];
        for t in 0..max_t as usize {
            for h in 0..8 {
                let sgn = if h % 3 == 2 { -0.25 } else { 0.5 };
                we_rand[t * 64 + h] = sgn * (1.0 + 0.001 * (t as f32));
            }
        }

        // === PART A: 1M BIT-EXACTNESS & TILE INVARIANCE (T=1 == 4 == 16 == 64 == 256 == 512 == 1024) ===
        eprintln!("\n=== PART A: 1M BIT-EXACTNESS & TILE INVARIANCE (Flash H_idx=8, FP8) ===");
        upload_bytes(session, buf, s_ikc, &k_rand);
        put_f32(session, buf, s_iks, &ks_rand);
        upload_bytes(session, buf, s_q_idx, &q_rand);
        put_f32(session, buf, s_weff, &we_rand);
        let cur_1m = l1m - max_t;
        put_i32(session, buf, s_cur, &[cur_1m as i32]);

        // Reference via existing card-qualified HBM two-stage at T=16 (rows 0..16)
        let ref_w = DsaIndexerWork {
            chunks_batch: 2,
            raw: s_raw_hbm.subspan(0, 65_536 * 8 * 16 * 2).unwrap(),
            raw_alt: None,
            ukey: s_uk_hbm.subspan(0, 65_536 * 16 * 4).unwrap(),
            bm1: s_bm1_hbm.subspan(0, 64 * 16 * 2 * 16 * 4).unwrap(),
            cand_ukey: Some(s_cuk_hbm.subspan(0, 2048 * 32 * 16 * 4).unwrap()),
            cand_pos: Some(s_cpos_hbm.subspan(0, 2048 * 32 * 16 * 4).unwrap()),
            bm2: Some(s_bm2_hbm.subspan(0, 64 * 32 * 16 * 4).unwrap()),
        };
        let ref_steps = lower_indexer_scan(
            g_flash,
            16,
            l1m,
            0,
            true,
            s_q_idx.subspan(0, 16 * 8 * 128).unwrap(),
            s_weff.subspan(0, 16 * 64 * 4).unwrap(),
            &cache,
            s_cur,
            &ref_w,
            s_opos_ref.subspan(0, 16 * 2048 * 4).unwrap(),
        )
        .unwrap();
        let ref_reuse = vec![ref_w.raw, ref_w.ukey, ref_w.bm1, ref_w.cand_ukey.unwrap(), ref_w.cand_pos.unwrap()];
        let ref_dag = build_dsa_dag_fallible(session, &dir, &ref_steps, &ref_reuse, true).unwrap();
        session.run(&ref_dag).unwrap();
        let ref_t16 = get_i32(session, buf, s_opos_ref.subspan(0, 16 * 2048 * 4).unwrap());
        session.release(ref_dag).unwrap();

        let mut prev_out: Option<(u32, Vec<i32>)> = None;
        for &rows in &[1u32, 4, 16, 64, 256, 512, 1024] {
            let (dev, mme, tpc, both, _uni, nei, out, meta) =
                run_stream(session, g_flash, l1m, rows, true);
            // Bit-exact against HBM two-stage reference for overlapping rows (0..min(rows, 16))
            let chk = rows.min(16) as usize;
            assert_eq!(
                &out[..chk * 2048],
                &ref_t16[..chk * 2048],
                "SRAM stream T={rows} mismatched HBM two-stage reference!"
            );
            if let Some((pr, ref pout)) = prev_out {
                let ov = pr.min(rows) as usize;
                assert_eq!(
                    &out[..ov * 2048],
                    &pout[..ov * 2048],
                    "Tile invariance break between T={pr} and T={rows}!"
                );
            }
            let mean_pass = (0..rows as usize).map(|t| meta[t * 64 + 3] as f64).sum::<f64>() / rows as f64;
            let mean_merges = (0..rows as usize).map(|t| meta[t * 64 + 4] as f64).sum::<f64>() / rows as f64;
            eprintln!(
                "  EXACT 1M RANDOM T={rows:4} | dev={dev:8.1}us ({:6.2}us/tok) | mme={mme:7.1} tpc={tpc:7.1} both={both:7.1} nei={nei:5.1} | pass={mean_pass:7.0} ({:.1}/4K) merges={mean_merges:.1}/256",
                dev / rows as f64,
                mean_pass / 256.0,
            );
            prev_out = Some((rows, out));
        }

        // === PART B: ADVERSARIAL & REAL-KEY WORKLOADS AT 1M (T=256 & T=1024) ===
        eprintln!("\n=== PART B: 1M WORKLOAD STRESS (RISING, FALLING WORST CASE, 1M-WAY TIES, REAL NANO KEYS) ===");
        let k_ones = vec![0x38u8; (l1m as usize) * 128]; // all FP8 1.0
        let q_ones = vec![0x38u8; (max_t as usize) * 8 * 128];
        let mut we_one = vec![0.0f32; (max_t as usize) * 64];
        for t in 0..max_t as usize { we_one[t * 64] = 1.0; }
        upload_bytes(session, buf, s_ikc, &k_ones);
        upload_bytes(session, buf, s_q_idx, &q_ones);
        put_f32(session, buf, s_weff, &we_one);

        // 1. Strictly RISING (newest tokens highest — mirrors strong LLM recency bias)
        let ks_rising: Vec<f32> = (0..l1m).map(|j| 0.001 * (j as f32 + 1.0)).collect();
        put_f32(session, buf, s_iks, &ks_rising);
        let (dev_r, mme_r, tpc_r, both_r, _, _, out_r, meta_r) = run_stream(session, g_flash, l1m, 256, true);
        for t in 0..256usize {
            let p = cur_1m as i32 + t as i32;
            for r in 0..2048usize {
                assert_eq!(out_r[t * 2048 + r], p - 2047 + r as i32, "1M rising mismatch t={t} r={r}");
            }
        }
        eprintln!(
            "  PASS 1M STRICTLY RISING  T=256  | dev={dev_r:7.1}us ({:5.2}us/tok) | mme={mme_r:6.1} tpc={tpc_r:6.1} both={both_r:6.1} | pass={} ({:.1}/4K) merges={}/256",
            dev_r / 256.0, meta_r[3], meta_r[3] as f64 / 256.0, meta_r[4]
        );

        // 2. Strictly FALLING (oldest tokens highest — 100% adversarial worst case for descending!)
        let ks_falling: Vec<f32> = (0..l1m).map(|j| 0.001 * ((l1m - j) as f32)).collect();
        put_f32(session, buf, s_iks, &ks_falling);
        for &rows in &[1u32, 16, 256, 1024] {
            let (dev_f, mme_f, tpc_f, both_f, _, _, out_f, meta_f) = run_stream(session, g_flash, l1m, rows, true);
            for t in 0..rows as usize {
                for r in 0..2048usize {
                    assert_eq!(out_f[t * 2048 + r], r as i32, "1M falling worst-case mismatch rows={rows} t={t} r={r}");
                }
            }
            eprintln!(
                "  PASS 1M STRICTLY FALLING T={rows:4} | dev={dev_f:8.1}us ({:6.2}us/tok) | mme={mme_f:7.1} tpc={tpc_f:7.1} both={both_f:7.1} | pass={} ({:.1}/4K) merges={}/256",
                dev_f / rows as f64, meta_f[3], meta_f[3] as f64 / 256.0, meta_f[4]
            );
        }

        // 3. 1M-WAY TIE PLATEAU (all scores equal = 1.0, plus 3 needles at 17, 524288, 1047000!)
        let mut ks_tie = vec![1.0f32; l1m as usize];
        ks_tie[17] = 5.0;
        ks_tie[524_288] = 5.0;
        ks_tie[1_047_000] = 5.0;
        put_f32(session, buf, s_iks, &ks_tie);
        let (dev_t, mme_t, tpc_t, both_t, _, _, out_t, meta_t) = run_stream(session, g_flash, l1m, 256, true);
        let mut want_tie: Vec<i32> = (0..2046).collect(); // 0..2045 includes 17 (2,046 items) + 524288 + 1047000 = 2,048!
        want_tie.push(524_288);
        want_tie.push(1_047_000);
        for t in 0..256usize {
            assert_eq!(&out_t[t * 2048..(t + 1) * 2048], &want_tie[..], "1M-way tie mismatch t={t}");
        }
        eprintln!(
            "  PASS 1M-WAY TIE PLATEAU  T=256  | dev={dev_t:7.1}us ({:5.2}us/tok) | mme={mme_t:6.1} tpc={tpc_t:6.1} both={both_t:6.1} | pass={} ({:.1}/4K) merges={}/256",
            dev_t / 256.0, meta_t[3], meta_t[3] as f64 / 256.0, meta_t[4]
        );

        // 4. REAL NANO BLOCK 3 KEYS (from real checkpoint weights + real token embeddings via spec!)
        if let Some(mqa_spec) = spec.blocks.iter().find_map(|b| match &b.mixer {
            MixerSpec::SparseMqa(m) if m.indexer.is_some() => Some(m),
            _ => None,
        }) {
            let idx_t = mqa_spec.indexer.as_ref().unwrap();
            let need_names = [
                idx_t.wk.weight.name.as_str(),
                idx_t.wq_b.weight.name.as_str(),
                idx_t.weights_proj.weight.name.as_str(),
                idx_t.k_norm_weight.name.as_str(),
                idx_t.k_norm_bias.name.as_str(),
                spec.tok_embeddings.name.as_str(),
            ];
            let mut shard_stores: BTreeMap<String, SafetensorsStore> = BTreeMap::new();
            for &n in &need_names {
                if let Some(sh) = spec.shard_of(n) {
                    if !shard_stores.contains_key(sh) {
                        if let Ok(st) = SafetensorsStore::open_file(model_dir.join(sh)) {
                            shard_stores.insert(sh.to_owned(), st);
                        }
                    }
                }
            }
            let load_bf16 = |name: &str| -> Option<Vec<f32>> {
                let sh = spec.shard_of(name)?;
                let raw = shard_stores.get(sh)?.tensor_data(name).ok()?;
                Some(
                    raw.chunks_exact(2)
                        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                        .collect(),
                )
            };
            if let (Some(wk), Some(wqb), Some(wp), Some(knw), Some(knb)) = (
                load_bf16(&idx_t.wk.weight.name),
                load_bf16(&idx_t.wq_b.weight.name),
                load_bf16(&idx_t.weights_proj.weight.name),
                load_bf16(&idx_t.k_norm_weight.name),
                load_bf16(&idx_t.k_norm_bias.name),
            ) {
                let dim = g_nano.dim as usize; // 3072
                let h_idx = g_nano.idx_heads as usize; // 4
                let q_dim = wqb.len() / (h_idx * 128);
                let emb_raw = spec
                    .shard_of(&spec.tok_embeddings.name)
                    .and_then(|sh| shard_stores.get(sh))
                    .and_then(|st| st.tensor_data(&spec.tok_embeddings.name).ok());
                let n_vocab = emb_raw.as_ref().map(|r| r.len() / (2 * dim)).unwrap_or(0);
                // Generate 4,096 distinct real Nano token-embedding-derived keys + recency-modulated 1M cache
                let n_unique = 4096usize;
                let mut k_uniq_fp8 = vec![0u8; n_unique * 128];
                let mut ks_uniq = vec![0.0f32; n_unique];
                let mut q_real_fp8 = vec![0u8; 256 * h_idx * 128];
                let mut we_real = vec![0.0f32; 256 * 64];
                for j in 0..n_unique {
                    let mut x = vec![0.0f32; dim];
                    if let Some(er) = &emb_raw {
                        let tok = (j.wrapping_mul(197) + 100) % n_vocab.max(1);
                        let base = tok * dim * 2;
                        for d in 0..dim {
                            x[d] = bf16_to_f32(u16::from_le_bytes([er[base + 2 * d], er[base + 2 * d + 1]]));
                        }
                    }
                    // k = LayerNorm(wk @ x) -> FP8 group-128 UE8M0
                    let mut kv = [0.0f32; 128];
                    for r in 0..128 {
                        let mut acc = 0.0f32;
                        let row = &wk[r * dim..(r + 1) * dim];
                        for d in 0..dim { acc += row[d] * x[d]; }
                        kv[r] = acc;
                    }
                    let mean = kv.iter().sum::<f32>() / 128.0;
                    let var = kv.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / 128.0;
                    let inv = 1.0 / (var + 1e-6).sqrt();
                    for r in 0..128 {
                        kv[r] = (kv[r] - mean) * inv * knw[r] + knb[r];
                    }
                    let (sc, inv_sc) = ue8m0_240(&kv);
                    ks_uniq[j] = sc;
                    for r in 0..128 {
                        k_uniq_fp8[j * 128 + r] = f32_to_fp8_143(kv[r] * inv_sc);
                    }
                    // First 256 also produce real queries + signed head weights
                    if j < 256 {
                        for h in 0..h_idx {
                            let mut qv = [0.0f32; 128];
                            for r in 0..128 {
                                let row_idx = h * 128 + r;
                                let mut acc = 0.0f32;
                                let row = &wqb[row_idx * q_dim..(row_idx + 1) * q_dim];
                                for d in 0..q_dim.min(dim) { acc += row[d] * x[d]; }
                                qv[r] = acc;
                            }
                            let (qsc, inv_qsc) = ue8m0_240(&qv);
                            for r in 0..128 {
                                q_real_fp8[(j * h_idx + h) * 128 + r] = f32_to_fp8_143(qv[r] * inv_qsc);
                            }
                            let mut wr = 0.0f32;
                            let wrow = &wp[h * dim..(h + 1) * dim];
                            for d in 0..dim { wr += wrow[d] * x[d]; }
                            we_real[j * 64 + h] = wr * qsc * g_nano.idx_weights_scale;
                        }
                    }
                }
                // Tile the 4,096 real Nano keys across 1M with realistic mild recency drift (1.0 .. 1.35)
                let mut k_1m = vec![0u8; (l1m as usize) * 128];
                let mut ks_1m = vec![0.0f32; l1m as usize];
                for j in 0..l1m as usize {
                    let u = (j.wrapping_mul(251) ^ (j >> 10)) & 4095;
                    k_1m[j * 128..(j + 1) * 128].copy_from_slice(&k_uniq_fp8[u * 128..(u + 1) * 128]);
                    let recency = 1.0 + 0.35 * (j as f32 / l1m as f32);
                    ks_1m[j] = ks_uniq[u] * recency;
                }
                upload_bytes(session, buf, s_ikc, &k_1m);
                put_f32(session, buf, s_iks, &ks_1m);
                upload_bytes(session, buf, s_q_idx.subspan(0, 256 * (h_idx as u64) * 128).unwrap(), &q_real_fp8);
                put_f32(session, buf, s_weff.subspan(0, 256 * 64 * 4).unwrap(), &we_real);
                put_i32(session, buf, s_cur, &[(l1m - 256) as i32]);
                let (dev_n, mme_n, tpc_n, both_n, _, _, out_n, meta_n) =
                    run_stream(session, g_nano, l1m, 256, true);
                let mean_pass = (0..256).map(|t| meta_n[t * 64 + 3] as f64).sum::<f64>() / 256.0;
                let max_pass = (0..256).map(|t| meta_n[t * 64 + 3]).max().unwrap_or(0);
                let mean_m = (0..256).map(|t| meta_n[t * 64 + 4] as f64).sum::<f64>() / 256.0;
                // Spot-check bit-exactness of token 0 against HBM two-stage on real Nano keys!
                let ref_w1 = DsaIndexerWork {
                    chunks_batch: 8,
                    raw: s_raw_hbm.subspan(0, 262_144 * 4 * 2).unwrap(),
                    raw_alt: None,
                    ukey: s_uk_hbm.subspan(0, 262_144 * 4).unwrap(),
                    bm1: s_bm1_hbm.subspan(0, 64 * 16 * 8 * 4).unwrap(),
                    cand_ukey: Some(s_cuk_hbm.subspan(0, 2048 * 32 * 4).unwrap()),
                    cand_pos: Some(s_cpos_hbm.subspan(0, 2048 * 32 * 4).unwrap()),
                    bm2: Some(s_bm2_hbm.subspan(0, 64 * 32 * 4).unwrap()),
                };
                let ref_s1 = lower_indexer_scan(
                    g_nano, 1, l1m, 0, true,
                    s_q_idx.subspan(0, 4 * 128).unwrap(),
                    s_weff.subspan(0, 64 * 4).unwrap(),
                    &cache, s_cur, &ref_w1, s_opos_ref.subspan(0, 2048 * 4).unwrap(),
                ).unwrap();
                let ref_r1 = vec![ref_w1.raw, ref_w1.ukey, ref_w1.bm1, ref_w1.cand_ukey.unwrap(), ref_w1.cand_pos.unwrap()];
                let ref_d1 = build_dsa_dag_fallible(session, &dir, &ref_s1, &ref_r1, true).unwrap();
                session.run(&ref_d1).unwrap();
                let ref_o1 = get_i32(session, buf, s_opos_ref.subspan(0, 2048 * 4).unwrap());
                session.release(ref_d1).unwrap();
                assert_eq!(&out_n[..2048], &ref_o1[..], "Real Nano keys 1M token 0 mismatch!");
                eprintln!(
                    "  PASS 1M REAL NANO BLK3   T=256  | dev={dev_n:7.1}us ({:5.2}us/tok) | mme={mme_n:6.1} tpc={tpc_n:6.1} both={both_n:6.1} | pass_mean={mean_pass:7.0} ({:.1}/4K) max={max_pass} merges={mean_m:.1}/256 [BIT-EXACT vs HBM!]",
                    dev_n / 256.0, mean_pass / 256.0,
                );
            }
        }

        // === PART C: FULL 8K / 128K / 1M SCORECARD TABLE (PURE SRAM META, FLASH & NANO) ===
        eprintln!("\n=== PART C: FULL 8K / 128K / 1M SCORECARD (48 MiB SRAM STREAMING vs UPDATED HBM) ===");
        upload_bytes(session, buf, s_ikc, &k_rand);
        put_f32(session, buf, s_iks, &ks_rand);
        upload_bytes(session, buf, s_q_idx, &q_rand);
        put_f32(session, buf, s_weff, &we_rand);

        for (model_name, geom) in [("Flash", g_flash), ("Nano", g_nano)] {
            for (ctx_name, active_k) in [("8K", l8k), ("128K", l128k), ("1M", l1m)] {
                put_i32(session, buf, s_cur, &[(active_k - max_t) as i32]);
                let algo_base = u64::from(active_k) * 132;
                for &rows in &[1u32, 4, 16, 64, 256, 512, 1024] {
                    if model_name == "Nano" && !matches!(rows, 1 | 16 | 256 | 1024) {
                        continue;
                    }
                    let (dev, mme, tpc, both, uni, nei, _, _) =
                        run_stream(session, geom, active_k, rows, false);
                    let algo_b = algo_base + u64::from(geom.idx_heads * rows) * 128 + u64::from(rows) * 2048 * 4;
                    let gbs = if dev > 0.0 { algo_b as f64 / (dev * 1e3) } else { 0.0 };
                    eprintln!(
                        "  STREAM {model_name:5} {ctx_name:4} T={rows:4} | dev={dev:8.1}us ({:6.2}us/tok) | mme={mme:7.1} tpc={tpc:7.1} both={both:7.1} uni={uni:7.1} nei={nei:5.1} | algo={gbs:6.1}GB/s ({:4.1}%)",
                        dev / rows as f64,
                        100.0 * gbs / 2450.0,
                    );
                }
            }
        }

        // Compare updated HBM two-stage (fast even/odd score_raw16 + <32KiB select + hold=true + butterfly pack) at T=1,4,16,64,256
        eprintln!("\n=== PART D: UPDATED HBM TWO-STAGE AT T=1..256 (8K / 128K / 1M, Flash) + SINGLE-TILE STREAM MICRO-TIMING ===");
        {
            let plan256 = DsaSramStreamPlan::bind(sram_span, g_flash, 256).unwrap();
            let ks4 = s_iks.subspan(0, 4096 * 4).unwrap();
            let q256 = s_q_idx.subspan(0, 256 * 8 * 128).unwrap();
            let w256 = s_weff.subspan(0, 256 * 64 * 4).unwrap();
            let o256 = s_opos_stream.subspan(0, 256 * 2048 * 4).unwrap();
            let g_mme = g2cf_mme_desc::Gemm::fp8_143(
                2048, 128, 4096, BLayout::Nk,
                g2cf_mme_desc::Fp8Matrix::new(q256.address(), q256.bytes(), 128, 7),
                g2cf_mme_desc::Fp8Matrix::new(s_ikc.address(), 4096 * 128, 128, 7),
                g2cf_mme_desc::Bf16Matrix::new(plan256.raw_sram[0].address(), plan256.raw_sram[0].bytes(), 4096),
            ).unwrap();
            let g_mme = g_mme.with_row_loop().unwrap_or(g_mme);
            let s_mme = DsaStep::Product(Operation::Gemm(g_mme));
            let s_sc = lower_idx_stream_score(g_flash, 256, 4096, 1, 0, 0, 1, plan256.raw_sram[0], w256, ks4, s_cur, plan256.meta, plan256.tile_uk, plan256.pass_bm, plan256.pass_cnt).unwrap();
            let s_sl = lower_idx_stream_sel(2048, 256, 1, 0, 0, 1, plan256.tile_uk, plan256.pass_bm, plan256.pass_cnt, plan256.pool_uk, s_cur, plan256.buf_uk, plan256.buf_pos, plan256.meta, plan256.merge_bm).unwrap();
            let s_pk = lower_idx_stream_pack(2048, 256, 0, 3, plan256.tile_uk, plan256.buf_uk, plan256.buf_pos, plan256.merge_bm, plan256.meta, plan256.pool_uk, plan256.pool_pos, o256).unwrap();
            for (lbl, st) in [("MME 2048x128x4096", s_mme), ("stream_score (T=256)", s_sc), ("stream_sel (T=256, merge)", s_sl), ("stream_pack (T=256, merge)", s_pk)] {
                let d = build_dsa_dag_fallible(session, &dir, &[st], &[], false).unwrap();
                session.run(&d).unwrap();
                let (sp, _) = crate::engine::direct_trace::capture(session, &d).unwrap();
                eprintln!("  MICRO 4K-tile {lbl:<28} | dev={:6.2}us (mme={:.2} tpc={:.2})", sp.span as f64 / 50.0, sp.mme as f64 / 50.0, sp.tpc as f64 / 50.0);
                session.release(d).unwrap();
            }
        }
        for (ctx_name, active_k) in [("8K", l8k), ("128K", l128k), ("1M", l1m)] {
            put_i32(session, buf, s_cur, &[(active_k - 64) as i32]);
            let two_stage = DsaGeometry::uses_two_stage(active_k);
            let nch = DsaGeometry::stage1_chunks(active_k);
            for &rows in &[1u32, 4, 16] {
                let cb = if two_stage { default_chunks_batch(rows, nch).min(8) } else { 1 };
                let batch_k = if two_stage { cb * DSA_STAGE1_CHUNK } else { active_k };
                let w = DsaIndexerWork {
                    chunks_batch: cb,
                    raw: s_raw_hbm.subspan(0, u64::from(batch_k) * u64::from(g_flash.idx_heads * rows) * 2).unwrap(),
                    raw_alt: None,
                    ukey: s_uk_hbm.subspan(0, u64::from(batch_k) * u64::from(rows) * 4).unwrap(),
                    bm1: s_bm1_hbm.subspan(0, 64 * u64::from(bitmap_groups(if two_stage { DSA_STAGE1_CHUNK } else { active_k })) * u64::from(cb * rows) * 4).unwrap(),
                    cand_ukey: two_stage.then(|| s_cuk_hbm.subspan(0, 2048 * u64::from(nch * rows) * 4).unwrap()),
                    cand_pos: two_stage.then(|| s_cpos_hbm.subspan(0, 2048 * u64::from(nch * rows) * 4).unwrap()),
                    bm2: two_stage.then(|| s_bm2_hbm.subspan(0, 64 * u64::from(bitmap_groups(nch * 2048)) * u64::from(rows) * 4).unwrap()),
                };
                let mut rt = vec![w.raw, w.ukey, w.bm1];
                if let (Some(cu), Some(cp)) = (w.cand_ukey, w.cand_pos) { rt.push(cu); rt.push(cp); }
                let steps = lower_indexer_scan(
                    g_flash, rows, active_k, 0, true,
                    s_q_idx.subspan(0, u64::from(g_flash.idx_heads * rows) * 128).unwrap(),
                    s_weff.subspan(0, u64::from(rows) * 64 * 4).unwrap(),
                    &cache, s_cur, &w, s_opos_ref.subspan(0, 2048 * u64::from(rows) * 4).unwrap(),
                ).unwrap();
                let dag = build_dsa_dag_fallible(session, &dir, &steps, &rt, true).unwrap();
                session.run(&dag).unwrap();
                let (sp, _) = crate::engine::direct_trace::capture(session, &dag).unwrap();
                let dev = sp.span as f64 / 50.0;
                eprintln!(
                    "  HBM2S  Flash {ctx_name:4} T={rows:2} (cb={cb}) | dev={dev:8.1}us ({:6.2}us/tok) | mme={:.1} tpc={:.1} both={:.1} nei={:.1}",
                    dev / rows as f64,
                    sp.mme as f64 / 50.0,
                    sp.tpc as f64 / 50.0,
                    sp.both as f64 / 50.0,
                    sp.idle as f64 / 50.0,
                );
                session.release(dag).unwrap();
            }
        }
    });
}
