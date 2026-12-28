//! Attention in tiles of 32 rows: exactness and speed.

use super::memory::{get_i32, get_u16, poison_span, put_f32, put_i32, put_u16, upload_bytes};
use super::numbers::{f32_to_bf16, f32_to_fp8_143, Rng};
use super::programs::{build_dsa_dag_dataflow, build_dsa_dag_fallible};
use super::reference::cpu_sparse_attn_ref;
use crate::engine::direct_graph::Take;
use crate::engine::direct_vit::card_tests::{cosines, path, with_room};
use crate::engine::nemochonk::sparse::{
    balanced_gather_ns, bitmap_groups, lower_gather, lower_indexer_scan, lower_indexer_sram_stream,
    lower_kv_write, lower_sparse_attention, lower_sparse_attention_tiled, DsaAttnTiledWork,
    DsaGeometry, DsaIndexerWork, DsaLayerCache, DsaSramStreamPlan, IndexerCacheFormat,
    KvCacheFormat, DSA_ATTN_TILE_Q, DSA_ATTN_WAVE_Q, DSA_MAX_CONTEXT, DSA_SRAM_ARENA_BYTES,
    DSA_STREAM_MAX_PANEL_ROWS,
};
use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::fp8::bf16_to_f32;
use g2cf_exec::arena::Span;

pub(super) fn card_dsa_tiled_sparse_attention_1024_and_verify() {
    let dir = path("GAUDIUM_KERNELS");
    let model_dir = path("GAUDIUM_MODEL");
    let spec = NemoChonkSpec::from_dir(&model_dir).unwrap();
    let dsa_nano = spec.dsa.clone();
    let mut spec_flash = spec.clone();
    spec_flash.dim = 5632;
    spec_flash.n_heads = 32;
    spec_flash.max_position_embeddings = u64::from(DSA_MAX_CONTEXT);
    let mut dsa_flash = dsa_nano.clone();
    dsa_flash.n_heads = 8;

    with_room(&model_dir, 2 << 30, true, |session, live| {
        live.set_phase("prefill", "N3 P2 32-row tiled sparse attention T=1..1024 verify & bench");
        let buf = session.alloc_hbm_aligned(1900 << 20, 4096).unwrap();

        let l_cache: u32 = 8192;
        let max_t: u32 = 1024;
        let mut rng = Rng(0x2026_1225);

        // Deterministic Q, K_in, V_in, and pre-populated cache + ascending out_pos for all 1,024 rows
        let q_flash: Vec<u16> = (0..(max_t as usize) * 32 * 256)
            .map(|_| f32_to_bf16(rng.next_f32(-0.5, 0.5)))
            .collect();
        let k_in_h: Vec<u16> = (0..(max_t as usize) * 256)
            .map(|_| f32_to_bf16(rng.next_f32(-0.8, 0.8)))
            .collect();
        let v_in_h: Vec<u16> = (0..(max_t as usize) * 256)
            .map(|_| f32_to_bf16(rng.next_f32(-0.8, 0.8)))
            .collect();
        let k_hist: Vec<u16> = (0..(l_cache as usize) * 256)
            .map(|_| f32_to_bf16(rng.next_f32(-0.8, 0.8)))
            .collect();
        let v_hist: Vec<u16> = (0..(l_cache as usize) * 256)
            .map(|_| f32_to_bf16(rng.next_f32(-0.8, 0.8)))
            .collect();
        let cur_start: u32 = 4096; // >= 2048 so every row has 2,048 valid selected keys (plus self!)
        let mut opos_h = vec![0i32; (max_t as usize) * 2048];
        for t in 0..max_t as usize {
            let p_cur = cur_start as usize + t;
            // Pick 2,048 deterministic ascending positions in [0, p_cur], always including p_cur
            // (so newly written K/V from kv_write is exercised by gather!) and spread across cache.
            let step = (p_cur / 2048).max(1);
            for r in 0..2047usize {
                opos_h[t * 2048 + r] = ((r * step) % p_cur) as i32;
            }
            opos_h[t * 2048 + 2047] = p_cur as i32;
            opos_h[t * 2048..(t + 1) * 2048].sort_unstable();
            // Deduplicate strictly ascending
            for r in 1..2048usize {
                if opos_h[t * 2048 + r] <= opos_h[t * 2048 + r - 1] {
                    opos_h[t * 2048 + r] = opos_h[t * 2048 + r - 1] + 1;
                }
            }
            // Clamp top to p_cur by shifting down if needed
            let excess = opos_h[t * 2048 + 2047] - p_cur as i32;
            if excess > 0 {
                for r in 0..2048usize {
                    opos_h[t * 2048 + r] = (opos_h[t * 2048 + r] - excess).max(0);
                }
            }
        }

        for (model_name, kv_fmt, geom) in [
            (
                "Flash-FP8KV",
                KvCacheFormat::Fp8Group128F32Scale,
                DsaGeometry::from_spec(&spec_flash, &dsa_flash, KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Fp8Group128).unwrap(),
            ),
            (
                "Flash-BF16KV",
                KvCacheFormat::Bf16,
                DsaGeometry::from_spec(&spec_flash, &dsa_flash, KvCacheFormat::Bf16, IndexerCacheFormat::Fp8Group128).unwrap(),
            ),
            (
                "Nano-FP8KV",
                KvCacheFormat::Fp8Group128F32Scale,
                DsaGeometry::from_spec(&spec, &dsa_nano, KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Fp8Group128).unwrap(),
            ),
        ] {
            let mut all = Take { from: buf.span(), used: 0 };
            let kv_el = if geom.is_fp8_kv() { 1 } else { 2 };
            let s_kc = all.take(256, l_cache, kv_el).unwrap();
            let s_vc = all.take(256, l_cache, kv_el).unwrap();
            let s_kvs = geom.is_fp8_kv().then(|| all.take(4, l_cache, 4).unwrap());
            let s_cur = all.take(1, 1, 4).unwrap();
            let s_q = all.take(256 * geom.q_heads, max_t, 2).unwrap();
            let s_ki = all.take(256, max_t, 2).unwrap();
            let s_vi = all.take(256, max_t, 2).unwrap();
            let s_kh = all.take(256, cur_start, 2).unwrap();
            let s_vh = all.take(256, cur_start, 2).unwrap();
            let s_opos = all.take(2048, max_t, 4).unwrap();
            let s_ao_ref = all.take(256 * geom.q_heads, 64, 2).unwrap();
            let s_ao_tiled = all.take(256 * geom.q_heads, max_t, 2).unwrap();
            let need_tiled = DsaAttnTiledWork::bytes_needed(geom, DSA_ATTN_TILE_Q, DSA_ATTN_WAVE_Q);
            let s_tiled_scratch = all.take(1, (need_tiled / 4) as u32, 4).unwrap();
            let tiled_work =
                DsaAttnTiledWork::bind(s_tiled_scratch, geom, DSA_ATTN_TILE_Q, DSA_ATTN_WAVE_Q)
                    .unwrap();
            // Small flat reference workspace for T=64 bit-exact check
            let s_kg_ref = all.take(256, 2048 * 64, 2).unwrap();
            let s_vg_ref = all.take(256, 2048 * 64, 2).unwrap();
            let s_sc_ref = all.take(2048, geom.q_heads * 64, 4).unwrap();
            let s_p_ref = all.take(2048, geom.q_heads * 64, 2).unwrap();
            let s_st_ref = all.take(64, 2 * geom.q_heads * 64, 4).unwrap();
            let s_aop_ref = all.take(256, geom.q_heads * 64, 4).unwrap();

            let cache = DsaLayerCache {
                max_len: l_cache,
                k_cache: s_kc,
                v_cache: s_vc,
                kv_scale: s_kvs,
                idx_k_cache: None,
                idx_k_scale: None,
            };

            // Populate [0..cur_start) via real dsa_kv_write (0 host packing assumptions!)
            put_u16(session, buf, s_kh, &k_hist[..(cur_start as usize) * 256]);
            put_u16(session, buf, s_vh, &v_hist[..(cur_start as usize) * 256]);
            put_i32(session, buf, s_cur, &[0]);
            let init_step = lower_kv_write(
                geom, cur_start, l_cache, 0, s_kh, s_vh, s_cur, s_kc, s_vc, s_kvs,
            ).unwrap();
            let init_dag = build_dsa_dag_fallible(session, &dir, &[init_step], &[], false).unwrap();
            session.run(&init_dag).unwrap();
            session.release(init_dag).unwrap();

            // Upload Q, K_in, V_in, out_pos, cursor = cur_start
            let q_slice: Vec<u16> = if geom.q_heads == 32 {
                q_flash.clone()
            } else {
                (0..max_t as usize)
                    .flat_map(|t| q_flash[t * 32 * 256..t * 32 * 256 + 16 * 256].iter().copied())
                    .collect()
            };
            put_u16(session, buf, s_q, &q_slice);
            put_u16(session, buf, s_ki, &k_in_h);
            put_u16(session, buf, s_vi, &v_in_h);
            put_i32(session, buf, s_opos, &opos_h);
            put_i32(session, buf, s_cur, &[cur_start as i32]);

            // Flat reference at T=64 (first 64 rows)
            let ref_steps = lower_sparse_attention(
                geom,
                64,
                0,
                s_q.subspan(0, 64 * u64::from(256 * geom.q_heads) * 2).unwrap(),
                s_ki.subspan(0, 64 * 256 * 2).unwrap(),
                s_vi.subspan(0, 64 * 256 * 2).unwrap(),
                &cache,
                s_cur,
                s_opos.subspan(0, 64 * 2048 * 4).unwrap(),
                s_kg_ref,
                s_vg_ref,
                s_sc_ref,
                s_p_ref,
                s_st_ref,
                s_aop_ref,
                s_ao_ref,
            ).unwrap();
            let mut ref_reuse = vec![s_kc, s_vc];
            if let Some(sc) = s_kvs { ref_reuse.push(sc); }
            let ref_dag = build_dsa_dag_dataflow(session, &dir, &ref_steps, &ref_reuse).unwrap();
            poison_span(session, buf, s_ao_ref);
            session.run(&ref_dag).unwrap();
            let ao_ref64 = get_u16(session, buf, s_ao_ref);
            let (sp_flat64, _) = crate::engine::direct_trace::capture(session, &ref_dag).unwrap();
            session.release(ref_dag).unwrap();

            // Verify row 0 & row 26 against exact CPU attention reference (proves native FP8 & BF16 gather linear channel accuracy!).
            {
                let mut k_all_f32 = vec![0.0f32; (cur_start as usize + 64) * 256];
                let mut v_all_f32 = vec![0.0f32; (cur_start as usize + 64) * 256];
                for i in 0..(cur_start as usize) * 256 {
                    k_all_f32[i] = bf16_to_f32(k_hist[i]);
                    v_all_f32[i] = bf16_to_f32(v_hist[i]);
                }
                for i in 0..64 * 256 {
                    k_all_f32[(cur_start as usize) * 256 + i] = bf16_to_f32(k_in_h[i]);
                    v_all_f32[(cur_start as usize) * 256 + i] = bf16_to_f32(v_in_h[i]);
                }
                for chk_row in [0usize, 26usize] {
                    let hq = geom.q_heads as usize;
                    let q_row = &q_slice[chk_row * hq * 256..(chk_row + 1) * hq * 256];
                    let op_row = &opos_h[chk_row * 2048..(chk_row + 1) * 2048];
                    let got_row = &ao_ref64[chk_row * hq * 256..(chk_row + 1) * hq * 256];
                    let want_row = cpu_sparse_attn_ref(q_row, &k_all_f32, &v_all_f32, op_row, hq, 2048, 0.0625);
                    let [mc, minc] = cosines(got_row, &want_row, 256);
                    let floor = if geom.is_fp8_kv() { 0.996 } else { 0.9999 };
                    assert!(
                        minc > floor,
                        "{model_name} CPU ref mismatch row={chk_row}: mean={mc:.6} min={minc:.6} < {floor}"
                    );
                    if chk_row == 0 {
                        eprintln!("  CPU REF {model_name:12} row=0: cosine mean={mc:.6} min={minc:.6} (PASS)");
                    }
                }
            }

            // Isolated hardware-trace benchmark of dsa_gather (proves exact GB/s & us/tok before MME overlap!).
            if model_name == "Flash-BF16KV" || model_name == "Flash-FP8KV" {
                let bytes_per_tok: f64 = if geom.is_fp8_kv() {
                    2048.0 * (528.0 + 1024.0 + 4.0)
                } else {
                    2048.0 * (1024.0 + 1024.0 + 4.0)
                };
                for &g_rows in &[1u32, 16, 32, 64] {
                    let ns = balanced_gather_ns(g_rows);
                    let g_step = lower_gather(
                        geom,
                        g_rows,
                        l_cache,
                        ns,
                        s_kc,
                        s_vc,
                        s_kvs,
                        s_opos.subspan(0, u64::from(g_rows) * 2048 * 4).unwrap(),
                        s_kg_ref.subspan(0, u64::from(g_rows) * 2048 * 256 * 2).unwrap(),
                        s_vg_ref.subspan(0, u64::from(g_rows) * 2048 * 256 * 2).unwrap(),
                    )
                    .unwrap();
                    let gd = build_dsa_dag_fallible(session, &dir, &[g_step], &[], false).unwrap();
                    session.run(&gd).unwrap();
                    let mut gs = [0u64; 3];
                    for x in &mut gs {
                        let (sp, _) = crate::engine::direct_trace::capture(session, &gd).unwrap();
                        *x = sp.span;
                    }
                    gs.sort_unstable();
                    let us = gs[1] as f64 / 50.0;
                    let gbs = (bytes_per_tok * g_rows as f64) / (us * 1e3);
                    eprintln!(
                        "  GATHER-ONLY {model_name:12} T={g_rows:2} (ns={ns:2}) | dev={us:7.1}us ({:5.2}us/tok) | HBM={gbs:6.1} GB/s ({:4.1}%)",
                        us / g_rows as f64,
                        100.0 * gbs / 2450.0,
                    );
                    session.release(gd).unwrap();
                }
            }

            eprintln!(
                "\n=== TILED SPARSE ATTENTION ({model_name}, scratch={:.1} MiB vs flat 64-row dev={:.1}us ({:.2}us/tok)) ===",
                need_tiled as f64 / (1024.0 * 1024.0),
                sp_flat64.span as f64 / 50.0,
                (sp_flat64.span as f64 / 50.0) / 64.0,
            );

            let mut prev_out: Option<(u32, Vec<u16>)> = None;
            let widths: &[u32] = if model_name == "Flash-FP8KV" {
                &[1, 4, 16, 27, 32, 50, 64, 256, 512, 1024]
            } else {
                &[1, 27, 64, 256, 1024]
            };
            for &rows in widths {
                let r = u64::from(rows);
                let waves = lower_sparse_attention_tiled(
                    geom,
                    rows,
                    0,
                    s_q.subspan(0, r * u64::from(256 * geom.q_heads) * 2).unwrap(),
                    s_ki.subspan(0, r * 256 * 2).unwrap(),
                    s_vi.subspan(0, r * 256 * 2).unwrap(),
                    &cache,
                    s_cur,
                    s_opos.subspan(0, r * 2048 * 4).unwrap(),
                    &tiled_work,
                    s_ao_tiled.subspan(0, r * u64::from(256 * geom.q_heads) * 2).unwrap(),
                ).unwrap();
                let mut dags = Vec::with_capacity(waves.len());
                for (wi, steps) in waves.iter().enumerate() {
                    let mut reuse = tiled_work.reuse_spans();
                    if wi == 0 {
                        reuse.push(s_kc);
                        reuse.push(s_vc);
                        if let Some(sc) = s_kvs { reuse.push(sc); }
                    }
                    dags.push(build_dsa_dag_dataflow(session, &dir, steps, &reuse).unwrap());
                }
                poison_span(session, buf, s_ao_tiled.subspan(0, r * u64::from(256 * geom.q_heads) * 2).unwrap());
                for dag in &dags {
                    session.run(dag).unwrap();
                }
                let out = get_u16(session, buf, s_ao_tiled.subspan(0, r * u64::from(256 * geom.q_heads) * 2).unwrap());

                // 0 bit diffs vs flat T=64 reference on overlapping rows!
                let chk = rows.min(64) as usize * (256 * geom.q_heads as usize);
                assert_eq!(
                    &out[..chk],
                    &ao_ref64[..chk],
                    "{model_name} ({kv_fmt:?}) tiled T={rows} mismatched flat T=64 reference!"
                );
                // 0 bit diffs vs previous width across all overlapping rows (full T=1024 invariance!)
                if let Some((pr, ref pout)) = prev_out {
                    let ov = pr.min(rows) as usize * (256 * geom.q_heads as usize);
                    assert_eq!(
                        &out[..ov],
                        &pout[..ov],
                        "{model_name} tiled invariance break between T={pr} and T={rows}!"
                    );
                }

                // Median of 3 captures (summed across waves) + wall-clock ms
                let mut runs = Vec::with_capacity(3);
                for _ in 0..3 {
                    let (mut span, mut mme, mut tpc, mut both, mut idle) = (0u64, 0u64, 0u64, 0u64, 0u64);
                    for dag in &dags {
                        let (sp, _) = crate::engine::direct_trace::capture(session, dag).unwrap();
                        span += sp.span;
                        mme += sp.mme;
                        tpc += sp.tpc;
                        both += sp.both;
                        idle += sp.idle;
                    }
                    runs.push((span, mme, tpc, both, idle));
                }
                runs.sort_by_key(|r| r.0);
                let (span, mme, tpc, both, idle) = runs[1];
                let t0 = std::time::Instant::now();
                for _ in 0..3 {
                    for dag in &dags {
                        session.run(dag).unwrap();
                    }
                }
                let wall = t0.elapsed().as_secs_f64() * 1e6 / 3.0;
                let dev = span as f64 / 50.0;
                eprintln!(
                    "  TILED {model_name:12} T={rows:4} ({}w) | dev={dev:8.1}us ({:5.2}us/tok) wall={wall:8.1}us | mme={:7.1} tpc={:7.1} both={:7.1} nei={:5.1} [0 bit diffs]",
                    dags.len(),
                    dev / rows as f64,
                    mme as f64 / 50.0,
                    tpc as f64 / 50.0,
                    both as f64 / 50.0,
                    idle as f64 / 50.0,
                );
                for dag in dags {
                    session.release(dag).unwrap();
                }
                prev_out = Some((rows, out));
            }
        }

        // === PART 2: 8K / 16K / 32K INDEXER SRAM-STREAM vs HBM-SCAN AT T=64, 256, 1,024 (Remark #3) ===
        {
            eprintln!("\n=== INDEXER 8K / 16K / 32K SRAM-STREAM vs HBM-SCAN (T=64, 256, 1024) ===");
            let sram_buf = session.alloc_sram_aligned(DSA_SRAM_ARENA_BYTES, 4096).unwrap();
            let sram_span = sram_buf.span();
            let mut all = Take { from: buf.span(), used: 0 };
            let l32k = 32_768u32;
            let s_ikc = all.take(128, l32k, 1).unwrap();
            let s_iks = all.take(l32k, 1, 4).unwrap();
            let s_kc_d = all.take(256, l32k, 2).unwrap();
            let s_vc_d = all.take(256, l32k, 2).unwrap();
            let s_cur = all.take(1, 1, 4).unwrap();
            let s_q_idx = all.take(128, 8 * max_t, 1).unwrap();
            let s_weff = all.take(64, max_t, 4).unwrap();
            let s_opos_s = all.take(2048, max_t, 4).unwrap();
            let s_opos_h = all.take(2048, max_t, 4).unwrap();
            let s_raw_h = all.take(l32k, 8 * 64, 2).unwrap();
            let s_raw_h1 = all.take(l32k, 8 * 64, 2).unwrap();
            let s_uk_h = all.take(l32k, 256, 4).unwrap();
            let s_bm_h = all.take(64, bitmap_groups(l32k) * 256, 4).unwrap();

            let mut rng_i = Rng(0x7331_8192);
            let k_r: Vec<u8> = (0..(l32k as usize) * 128)
                .map(|_| f32_to_fp8_143(rng_i.next_f32(-1.0, 1.0)))
                .collect();
            let ks_r: Vec<f32> = (0..l32k as usize)
                .map(|j| 0.5 + 0.5 * (j as f32 / l32k as f32))
                .collect();
            let q_r: Vec<u8> = (0..(max_t as usize) * 8 * 128)
                .map(|_| f32_to_fp8_143(rng_i.next_f32(-1.0, 1.0)))
                .collect();
            let mut we_r = vec![0.0f32; (max_t as usize) * 64];
            for t in 0..max_t as usize {
                for h in 0..8 {
                    we_r[t * 64 + h] = rng_i.next_f32(-0.5, 1.0);
                }
            }
            upload_bytes(session, buf, s_ikc, &k_r);
            put_f32(session, buf, s_iks, &ks_r);
            upload_bytes(session, buf, s_q_idx, &q_r);
            put_f32(session, buf, s_weff, &we_r);
            let cache_32k = DsaLayerCache {
                k_cache: s_kc_d,
                v_cache: s_vc_d,
                kv_scale: None,
                idx_k_cache: Some(s_ikc),
                idx_k_scale: Some(s_iks),
                max_len: l32k,
            };
            let g_fl = DsaGeometry::from_spec(&spec_flash, &dsa_flash, KvCacheFormat::Bf16, IndexerCacheFormat::Fp8Group128).unwrap();
            let g_na = DsaGeometry::from_spec(&spec, &dsa_nano, KvCacheFormat::Bf16, IndexerCacheFormat::Fp8Group128).unwrap();

            for (mname, geom) in [("Flash", g_fl), ("Nano", g_na)] {
                for &(cname, ak) in &[("8K", 8_192u32), ("16K", 16_384u32), ("32K", 32_768u32)] {
                    put_i32(session, buf, s_cur, &[(ak - max_t) as i32]);
                    for &rows in &[64u32, 256, 1024] {
                        // SRAM stream (<= 256-row panels)
                        let mut s_dags = Vec::new();
                        let mut r0 = 0u32;
                        while r0 < rows {
                            let rt = (rows - r0).min(DSA_STREAM_MAX_PANEL_ROWS);
                            let sp = DsaSramStreamPlan::bind(sram_span, geom, rt).unwrap();
                            let qi = s_q_idx.subspan(u64::from(r0 * geom.idx_heads) * 128, u64::from(rt * geom.idx_heads) * 128).unwrap();
                            let we = s_weff.subspan(u64::from(r0) * 64 * 4, u64::from(rt) * 64 * 4).unwrap();
                            let op = s_opos_s.subspan(u64::from(r0) * 2048 * 4, u64::from(rt) * 2048 * 4).unwrap();
                            let steps = lower_indexer_sram_stream(geom, ak, r0, qi, we, &cache_32k, s_cur, &sp, op).unwrap();
                            s_dags.push(build_dsa_dag_dataflow(session, &dir, &steps, &sp.reuse_spans(op)).unwrap());
                            r0 += rt;
                        }
                        for d in &s_dags { session.run(d).unwrap(); }
                        let mut s_span = 0u64;
                        for d in &s_dags { s_span += crate::engine::direct_trace::capture(session, d).unwrap().0.span; }
                        let out_s = get_i32(session, buf, s_opos_s.subspan(0, u64::from(rows) * 2048 * 4).unwrap());
                        let s_n = s_dags.len();
                        for d in s_dags { session.release(d).unwrap(); }

                        // HBM scan (1-DAG ping-pong fused when multiple full chunks, matching direct_stage.rs!)
                        let chunk_r = if ak <= 8_192 { rows.min(128) } else { rows.min(64) };
                        let n_ch = rows / chunk_r;
                        let r0_raw = s_raw_h.subspan(0, u64::from(ak) * u64::from(geom.idx_heads * chunk_r) * 2).unwrap();
                        let r1_raw = s_raw_h1.subspan(0, u64::from(ak) * u64::from(geom.idx_heads * chunk_r) * 2).unwrap();
                        let r_uk = s_uk_h.subspan(0, u64::from(ak) * u64::from(chunk_r) * 4).unwrap();
                        let r_bm = s_bm_h.subspan(0, 64 * u64::from(bitmap_groups(ak) * chunk_r) * 4).unwrap();
                        let mut h_steps = Vec::new();
                        for ci in 0..n_ch {
                            let r0 = ci * chunk_r;
                            let qi = s_q_idx.subspan(u64::from(r0 * geom.idx_heads) * 128, u64::from(chunk_r * geom.idx_heads) * 128).unwrap();
                            let we = s_weff.subspan(u64::from(r0) * 64 * 4, u64::from(chunk_r) * 64 * 4).unwrap();
                            let op = s_opos_h.subspan(u64::from(r0) * 2048 * 4, u64::from(chunk_r) * 2048 * 4).unwrap();
                            let w = DsaIndexerWork {
                                chunks_batch: 1,
                                raw: if ci & 1 == 0 { r0_raw } else { r1_raw },
                                raw_alt: None,
                                ukey: r_uk,
                                bm1: r_bm,
                                cand_ukey: None,
                                cand_pos: None,
                                bm2: None,
                            };
                            h_steps.extend(lower_indexer_scan(geom, chunk_r, ak, r0, true, qi, we, &cache_32k, s_cur, &w, op).unwrap());
                        }
                        let h_reuse: Vec<Span> = if n_ch > 1 {
                            vec![r0_raw, r1_raw, r_uk, r_bm, s_ikc, s_iks]
                        } else {
                            vec![s_ikc, s_iks]
                        };
                        let h_dag = build_dsa_dag_dataflow(session, &dir, &h_steps, &h_reuse).unwrap();
                        session.run(&h_dag).unwrap();
                        let (h_sp, _) = crate::engine::direct_trace::capture(session, &h_dag).unwrap();
                        let out_h = get_i32(session, buf, s_opos_h.subspan(0, u64::from(rows) * 2048 * 4).unwrap());
                        session.release(h_dag).unwrap();

                        assert_eq!(out_s, out_h, "{mname} {cname} T={rows} SRAM stream != fused 1-DAG HBM scan!");
                        let sus = s_span as f64 / 50.0;
                        let hus = h_sp.span as f64 / 50.0;
                        eprintln!(
                            "  {mname:5} {cname:3} T={rows:4} | SRAM({s_n:2}d)={sus:7.1}us ({:5.2}us/tok) vs HBM-FUSED(1d)={hus:7.1}us ({:5.2}us/tok, mme={:.1} tpc={:.1} both={:.1}) | ratio={:.2}x [0 bit diffs]",
                            sus / rows as f64, hus / rows as f64,
                            h_sp.mme as f64 / 50.0, h_sp.tpc as f64 / 50.0, h_sp.both as f64 / 50.0,
                            hus / sus,
                        );
                    }
                }
            }
        }
    });
}
