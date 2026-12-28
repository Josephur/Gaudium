//! Time and traffic of each launch of the attention and of the recurrence.

use super::memory::{put_f32, put_i32, put_u16, put_u32, upload_bytes};
use super::numbers::{f32_to_bf16, Rng};
use super::profile::{dsa_step_label_and_bytes, gdp_step_label_and_bytes, profile_dag};
use super::programs::{build_dsa_dag_fallible, build_gdp_dag_fallible};
use crate::engine::direct_dense;
use crate::engine::direct_graph::Take;
use crate::engine::direct_vit::card_tests::{path, with_room};
use crate::engine::nemochonk::sparse::{
    bitmap_groups, default_chunks_batch, lower_idx_pack1, lower_idx_pack2, lower_idx_score,
    lower_idx_select, lower_indexer_scan, lower_sparse_attention, BLayout, Bf16Matrix, DsaGeometry,
    DsaIndexerWork, DsaLayerCache, DsaStep, IndexerCacheFormat, KvCacheFormat, CORES,
    DSA_MAX_CONTEXT, DSA_STAGE1_CHUNK,
};
use g2cf_exec::packets::dag::Operation;
use g2cf_exec::runtime::dag::DagSession;

pub(super) fn card_dsa_and_gdp_speed_breakdown() {
    use crate::engine::nemochonk::recurrent::{
        lower_gate, lower_grid, lower_post, lower_prep, lower_prepj, lower_preps, GdpGeometry,
        GdpTile, GdpTileLayer, GDP_DK, GDP_DV,
    };
    use crate::engine::nemochonk::spec::GdpConfig;

    let dir = path("GAUDIUM_KERNELS");
    let model_dir = path("GAUDIUM_MODEL");

    let g_flash = DsaGeometry {
        dim: 6144,
        q_heads: 32,
        kv_heads: 1,
        head_dim: 256,
        idx_heads: 8,
        idx_head_dim: 128,
        topk: 2048,
        idx_norm_eps: 1e-6,
        attn_scale: 1.0 / 16.0,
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
    let g_nano = DsaGeometry {
        dim: 4096,
        q_heads: 16,
        idx_heads: 4,
        idx_weights_scale: 1.0 / (128.0f32 * 4.0).sqrt(),
        ..g_flash
    };

    with_room(&model_dir, 4u64 << 30, true, |session, live| {
        live.set_phase("prefill", "N3 DSA+GDP per-launch hardware breakdown");
        let buf = session.alloc_hbm_aligned(3600u64 << 20, 4096).unwrap();
        let mut all = Take {
            from: buf.span(),
            used: 0,
        };

        // -------------------------------------------------------------------
        // PART 1: DSA Indexer + Sparse Attention Breakdown (8K, 128K, 1M)
        // -------------------------------------------------------------------
        let l1m = DSA_MAX_CONTEXT;
        let t_max_idx = 1024u32;
        let t_max_attn = 256u32;

        let s_kc = all.take(256, l1m, 1).unwrap();
        let s_vc = all.take(256, l1m, 1).unwrap();
        let s_kvs = all.take(4, l1m, 4).unwrap();
        let s_ikc = all.take(128, l1m, 1).unwrap();
        let s_iks = all.take(1, l1m, 4).unwrap();
        let s_cur = all.take(1, 1, 4).unwrap();

        let s_q_idx = all.take(128, 8 * t_max_idx, 1).unwrap();
        let s_weff = all.take(64, t_max_idx, 4).unwrap();
        // Raw BF16 scratch: max(32768 * 8 * 1024 * 2 = 512 MiB, 8*32768 * 8 * 1 * 2 = 4 MiB)
        let s_raw = all.take(DSA_STAGE1_CHUNK, 8 * t_max_idx, 2).unwrap();
        let s_uk = all.take(DSA_STAGE1_CHUNK, t_max_idx, 4).unwrap();
        let s_bm1 = all
            .take(64, bitmap_groups(DSA_STAGE1_CHUNK) * t_max_idx, 4)
            .unwrap();
        let s_cuk = all.take(2048, 32 * t_max_idx, 4).unwrap();
        let s_cpos = all.take(2048, 32 * t_max_idx, 4).unwrap();
        let s_bm2 = all
            .take(64, bitmap_groups(32 * 2048) * t_max_idx, 4)
            .unwrap();
        let s_opos = all.take(2048, t_max_idx, 4).unwrap();

        // Sparse attention buffers up to T = 256 (Flash H_q = 32)
        let s_q_attn = all.take(256, 32 * t_max_attn, 2).unwrap();
        let s_ki = all.take(256, t_max_attn, 2).unwrap();
        let s_vi = all.take(256, t_max_attn, 2).unwrap();
        let s_kg = all.take(256, 2048 * t_max_attn, 2).unwrap();
        let s_vg = all.take(256, 2048 * t_max_attn, 2).unwrap();
        let s_sc = all.take(2048, 32 * t_max_attn, 4).unwrap();
        let s_p = all.take(2048, 32 * t_max_attn, 2).unwrap();
        let s_st = all.take(64, 2 * 32 * t_max_attn, 4).unwrap();
        let s_aop = all.take(256, 32 * t_max_attn, 4).unwrap();
        let s_ao = all.take(32 * 256, t_max_attn, 2).unwrap();

        // Initialize non-degenerate inputs (varied valid FP8 keys, positive scales, sorted out_pos).
        let mut rng = Rng(0x5eed_cafe);
        let tile_k_bytes: Vec<u8> = (0..(128 * 4096))
            .map(|_| {
                let code = (rng.next_u32() % 0x68) as u8;
                let sign = if (rng.next_u32() & 1) == 0 { 0 } else { 0x80 };
                sign | code
            })
            .collect();
        // Repeat 4096-key pattern across 1M quickly (256 uploads of 512 KiB = 128 MiB -> ~20 ms)
        let ikc_base = s_ikc.address() - buf.address();
        for ch in 0..256u64 {
            session
                .upload_range(buf, ikc_base + ch * (tile_k_bytes.len() as u64), &tile_k_bytes)
                .unwrap();
        }
        let iks_vals = vec![1.0f32; l1m as usize];
        put_f32(session, buf, s_iks, &iks_vals);
        let q_idx_bytes: Vec<u8> = (0..(128 * 8 * t_max_idx as usize))
            .map(|_| ((rng.next_u32() % 0x60) as u8) | if (rng.next_u32() & 1) == 0 { 0 } else { 0x80 })
            .collect();
        upload_bytes(session, buf, s_q_idx, &q_idx_bytes);
        let mut weff_vals = vec![0.0f32; 64 * t_max_idx as usize];
        for t in 0..t_max_idx as usize {
            for h in 0..8 {
                weff_vals[t * 64 + h] = rng.next_f32(-0.5, 1.0);
            }
        }
        put_f32(session, buf, s_weff, &weff_vals);
        let mut opos_init = vec![0i32; 2048 * t_max_idx as usize];
        for t in 0..t_max_idx as usize {
            for r in 0..2048 {
                opos_init[t * 2048 + r] = (r as i32) * 512;
            }
        }
        put_i32(session, buf, s_opos, &opos_init);
        let kvs_tile = vec![1.0f32; 4 * 4096];
        let kvs_bytes: Vec<u8> = kvs_tile.iter().flat_map(|x| x.to_le_bytes()).collect();
        let kvs_base = s_kvs.address() - buf.address();
        for ch in 0..256u64 {
            session
                .upload_range(buf, kvs_base + ch * (kvs_bytes.len() as u64), &kvs_bytes)
                .unwrap();
        }
        let q_attn_vals = vec![f32_to_bf16(0.25); 32 * 256 * t_max_attn as usize];
        put_u16(session, buf, s_q_attn, &q_attn_vals);
        let kv_in_vals = vec![f32_to_bf16(0.25); 256 * t_max_attn as usize];
        put_u16(session, buf, s_ki, &kv_in_vals);
        put_u16(session, buf, s_vi, &kv_in_vals);

        let cache = DsaLayerCache {
            k_cache: s_kc,
            v_cache: s_vc,
            kv_scale: Some(s_kvs),
            idx_k_cache: Some(s_ikc),
            idx_k_scale: Some(s_iks),
            max_len: l1m,
        };

        eprintln!("\n=== PART 1A: FLASH DSA INDEXER BREAKDOWN (FP8, raw_bf16, baseline chained=true) ===");
        let _ = crate::engine::direct_trace::configure_sob_audit(session);
        for &(ctx_name, active_k) in &[("8K", 8192u32), ("128K", 131_072u32), ("1M", 1_048_576u32)] {
            for &rows in &[1u32, 4, 16, 64, 256, 512, 1024] {
                // Place cursor at end of active_k so ALL active_k keys are causally valid.
                put_i32(session, buf, s_cur, &[(active_k - rows) as i32]);
                let two_stage = DsaGeometry::uses_two_stage(active_k)
                    || (active_k > DSA_STAGE1_CHUNK && rows > 1);
                let nch = DsaGeometry::stage1_chunks(active_k);
                let cb = if two_stage {
                    // Cap cb so raw/ukey/bm1 fit inside allocated scratch spans
                    let max_cb_raw = (s_raw.bytes() / (u64::from(DSA_STAGE1_CHUNK) * u64::from(g_flash.idx_heads * rows) * 2)).max(1) as u32;
                    let max_cb_uk = (s_uk.bytes() / (u64::from(DSA_STAGE1_CHUNK) * u64::from(rows) * 4)).max(1) as u32;
                    let max_cb_bm = (s_bm1.bytes() / (64 * u64::from(bitmap_groups(DSA_STAGE1_CHUNK)) * u64::from(rows) * 4)).max(1) as u32;
                    default_chunks_batch(rows, nch)
                        .min(max_cb_raw)
                        .min(max_cb_uk)
                        .min(max_cb_bm)
                        .max(1)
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
                    raw: s_raw
                        .subspan(0, u64::from(batch_k) * u64::from(g_flash.idx_heads * rows) * 2)
                        .unwrap(),
                    raw_alt: None,
                    ukey: s_uk
                        .subspan(0, u64::from(batch_k) * u64::from(rows) * 4)
                        .unwrap(),
                    bm1: s_bm1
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
                        .then(|| s_cuk.subspan(0, 2048 * u64::from(nch * rows) * 4).unwrap()),
                    cand_pos: two_stage
                        .then(|| s_cpos.subspan(0, 2048 * u64::from(nch * rows) * 4).unwrap()),
                    bm2: two_stage.then(|| {
                        s_bm2
                            .subspan(
                                0,
                                64 * u64::from(bitmap_groups(nch * 2048)) * u64::from(rows) * 4,
                            )
                            .unwrap()
                    }),
                };
                let mut reuse_t = vec![w.ukey, w.bm1];
                // When m_q > 1024, fp8_scores writes w.raw in disjoint 1024-row panels; list each
                // panel subspan separately so Dag::with_tiled_reuse sees full coverage per rewrite.
                let m_q = g_flash.idx_heads * rows;
                let row_raw_bytes = u64::from(batch_k) * 2;
                for (first, rblk) in direct_dense::row_blocks(m_q) {
                    reuse_t.push(
                        w.raw
                            .subspan(u64::from(first) * row_raw_bytes, u64::from(rblk) * row_raw_bytes)
                            .unwrap(),
                    );
                }
                if let (Some(cu), Some(cp)) = (w.cand_ukey, w.cand_pos) {
                    reuse_t.push(cu);
                    reuse_t.push(cp);
                }
                let steps = lower_indexer_scan(
                    g_flash,
                    rows,
                    active_k,
                    0,
                    true,
                    s_q_idx.subspan(0, u64::from(g_flash.idx_heads * rows) * 128).unwrap(),
                    s_weff.subspan(0, u64::from(rows) * 64 * 4).unwrap(),
                    &cache,
                    s_cur,
                    &w,
                    s_opos.subspan(0, 2048 * u64::from(rows) * 4).unwrap(),
                )
                .unwrap();
                let info: Vec<_> = steps.iter().map(dsa_step_label_and_bytes).collect();
                // Algorithmic roofline bytes: reading idx_k_cache (128 B/key) + idx_k_scale (4 B/key) + Q_idx + out_pos
                let algo_bytes = u64::from(active_k) * 132
                    + u64::from(g_flash.idx_heads * rows) * 128
                    + u64::from(rows) * 2048 * 4;
                let tag = format!("Flash {ctx_name} idx (cb={cb})");
                let dump = active_k == l1m && matches!(rows, 1 | 4);
                match build_dsa_dag_fallible(session, &dir, &steps, &reuse_t, true) {
                    Ok(dag) => {
                        profile_dag(session, &tag, rows, algo_bytes, &info, &dag, dump);
                        session.release(dag).unwrap();
                    }
                    Err(e) => eprintln!("PROF {tag} | T={rows} | build REFUSED: {e}"),
                }
            }
        }

        eprintln!("\n=== PART 1B: NANO 1M INDEXER COMPARISON (T=1, 16, 256) ===");
        put_i32(session, buf, s_cur, &[(l1m - 256) as i32]);
        for &rows in &[1u32, 16, 256] {
            let nch = DsaGeometry::stage1_chunks(l1m);
            let cb = default_chunks_batch(rows, nch).min(
                (s_uk.bytes() / (u64::from(DSA_STAGE1_CHUNK) * u64::from(rows) * 4)).max(1) as u32,
            );
            let batch_k = cb * DSA_STAGE1_CHUNK;
            let w = DsaIndexerWork {
                chunks_batch: cb,
                raw: s_raw
                    .subspan(0, u64::from(batch_k) * u64::from(g_nano.idx_heads * rows) * 2)
                    .unwrap(),
                raw_alt: None,
                ukey: s_uk.subspan(0, u64::from(batch_k) * u64::from(rows) * 4).unwrap(),
                bm1: s_bm1
                    .subspan(0, 64 * u64::from(bitmap_groups(DSA_STAGE1_CHUNK)) * u64::from(cb * rows) * 4)
                    .unwrap(),
                cand_ukey: Some(s_cuk.subspan(0, 2048 * u64::from(nch * rows) * 4).unwrap()),
                cand_pos: Some(s_cpos.subspan(0, 2048 * u64::from(nch * rows) * 4).unwrap()),
                bm2: Some(s_bm2.subspan(0, 64 * u64::from(bitmap_groups(nch * 2048)) * u64::from(rows) * 4).unwrap()),
            };
            let reuse_t = [w.raw, w.ukey, w.bm1, w.cand_ukey.unwrap(), w.cand_pos.unwrap()];
            let steps = lower_indexer_scan(
                g_nano,
                rows,
                l1m,
                0,
                true,
                s_q_idx.subspan(0, u64::from(g_nano.idx_heads * rows) * 128).unwrap(),
                s_weff.subspan(0, u64::from(rows) * 64 * 4).unwrap(),
                &cache,
                s_cur,
                &w,
                s_opos.subspan(0, 2048 * u64::from(rows) * 4).unwrap(),
            )
            .unwrap();
            let info: Vec<_> = steps.iter().map(dsa_step_label_and_bytes).collect();
            let algo_bytes = u64::from(l1m) * 132 + u64::from(g_nano.idx_heads * rows) * 128 + u64::from(rows) * 2048 * 4;
            let tag = format!("Nano 1M idx (cb={cb})");
            match build_dsa_dag_fallible(session, &dir, &steps, &reuse_t, true) {
                Ok(dag) => {
                    profile_dag(session, &tag, rows, algo_bytes, &info, &dag, false);
                    session.release(dag).unwrap();
                }
                Err(e) => eprintln!("PROF {tag} | T={rows} | build REFUSED: {e}"),
            }
        }

        eprintln!("\n=== PART 1C: FLASH SPARSE ATTENTION BREAKDOWN (K=2048, FP8 KV, unchained) ===");
        put_i32(session, buf, s_cur, &[(l1m - t_max_attn) as i32]);
        for &rows in &[1u32, 4, 16, 64, 256] {
            let steps = lower_sparse_attention(
                g_flash,
                rows,
                0,
                s_q_attn.subspan(0, 32 * 256 * u64::from(rows) * 2).unwrap(),
                s_ki.subspan(0, 256 * u64::from(rows) * 2).unwrap(),
                s_vi.subspan(0, 256 * u64::from(rows) * 2).unwrap(),
                &cache,
                s_cur,
                s_opos.subspan(0, 2048 * u64::from(rows) * 4).unwrap(),
                s_kg.subspan(0, 2048 * 256 * u64::from(rows) * 2).unwrap(),
                s_vg.subspan(0, 2048 * 256 * u64::from(rows) * 2).unwrap(),
                s_sc.subspan(0, 32 * 2048 * u64::from(rows) * 4).unwrap(),
                s_p.subspan(0, 32 * 2048 * u64::from(rows) * 2).unwrap(),
                s_st.subspan(0, 64 * 2 * 32 * u64::from(rows) * 4).unwrap(),
                s_aop.subspan(0, 32 * 256 * u64::from(rows) * 4).unwrap(),
                s_ao.subspan(0, 32 * 256 * u64::from(rows) * 2).unwrap(),
            )
            .unwrap();
            let info: Vec<_> = steps.iter().map(dsa_step_label_and_bytes).collect();
            // Algorithmic bytes: reading 2048 FP8 KV rows (528 B) + Q + O per token
            let algo_bytes = u64::from(rows) * (2048 * 528 + 32 * 256 * 4);
            let tag = "Flash sparse_attn (K=2048, FP8 KV)";
            let dump = matches!(rows, 1 | 4);
            match build_dsa_dag_fallible(session, &dir, &steps, &[s_kc, s_vc, s_kvs], false) {
                Ok(dag) => {
                    profile_dag(session, tag, rows, algo_bytes, &info, &dag, dump);
                    session.release(dag).unwrap();
                }
                Err(e) => eprintln!("PROF {tag} | T={rows} | build REFUSED: {e}"),
            }
        }

        // -------------------------------------------------------------------
        // PART 2: GDP RECURRENCE BREAKDOWN (T=1, T=4 drafted, T=64/256/512/1024)
        // -------------------------------------------------------------------
        eprintln!("\n=== PART 2: GDP RECURRENCE BREAKDOWN (Flash H=40 & Nano H=24) ===");
        let gdp_base = all.used;
        let flash_gdp = GdpConfig {
            n_qk_heads: 40,
            n_v_heads: 40,
            qk_head_dim: 128,
            v_head_dim: 64,
            conv_kernel_size: 4,
            num_householder: 3,
            decay_lower_bound: Some(-20.0),
        };
        let nano_gdp = GdpConfig {
            n_qk_heads: 24,
            n_v_heads: 24,
            decay_lower_bound: None,
            ..flash_gdp
        };

        for (m_name, cfg) in [("Flash", &flash_gdp), ("Nano", &nano_gdp)] {
            all.used = gdp_base;
            let geom = GdpGeometry::from_config(cfg, 1e-5).unwrap();
            let h = geom.heads;
            let c_conv = geom.conv_channels;
            let out_dim = h * GDP_DV;
            let t_max = 1024u32;

            let s_qkv = all.take(c_conv, t_max, 2).unwrap();
            let s_conv_w = all.take(c_conv, 4, 2).unwrap();
            let s_cs_in = all.take(c_conv, 3, 4).unwrap();
            let s_cs_out = all.take(c_conv, 3, 4).unwrap();
            let s_cs_ring = all.take(c_conv, 3 * 8, 4).unwrap(); // side=4 -> 2*side=8
            let s_dec_in = all.take(h, t_max, 2).unwrap();
            let s_bet_in = all.take(3 * h, t_max, 2).unwrap();
            let s_alog = all.take(64, 1, 4).unwrap();
            let s_dt = all.take(64, 1, 4).unwrap();
            let s_slot = all.take(2, 1, 4).unwrap();
            let s_gcur = all.take(1, 1, 4).unwrap();
            let s_gval = all.take(1, 1, 4).unwrap();
            let s_eg = all.take(64, t_max, 4).unwrap();
            let s_beta = all.take(64, 3 * t_max, 4).unwrap();
            let s_z = all.take(out_dim, t_max, 2).unwrap();
            let s_nw = all.take(out_dim, 1, 2).unwrap();
            let s_core = all.take(out_dim, t_max, 2).unwrap();
            let s_o = all.take(GDP_DV, h * t_max, 4).unwrap();

            // Grid (T=1 and T=4 drafted)
            let s_gq = all.take(GDP_DK, h * 4, 4).unwrap();
            let s_gk = all.take(GDP_DK, 3 * h * 4, 4).unwrap();
            let s_gv = all.take(GDP_DV, 3 * h * 4, 4).unwrap();
            let s_gs = all.take(GDP_DV, GDP_DK * h * 2, 4).unwrap();
            let s_gkp = all.take(64, 224 * h * 2, 4).unwrap();
            let s_gp = all.take(64, 64 * h * 2, 4).unwrap();

            // Tile buffers (up to 1024 tokens = 64 chunks, split into sub-tiles of 256 tokens)
            let s_kq = all.take(GDP_DK, 64 * h * 64, 4).unwrap();
            let s_tv = all.take(GDP_DV, 64 * h * 64, 4).unwrap();
            let s_state0 = all.take(GDP_DV, GDP_DK * h, 4).unwrap();
            let s_state1 = all.take(GDP_DV, GDP_DK * h, 4).unwrap();
            let s_state2 = all.take(GDP_DV, GDP_DK * h, 4).unwrap();
            let s_state3 = all.take(GDP_DV, GDP_DK * h, 4).unwrap();
            let s_state4 = all.take(GDP_DV, GDP_DK * h, 4).unwrap();
            let tile256 = GdpTile::new(geom, 256).unwrap().apart();
            let wb256 = tile256.work_bytes();
            let s_work0 = all.take(32, (wb256 / 128) as u32, 4).unwrap();
            let s_work1 = all.take(32, (wb256 / 128) as u32, 4).unwrap();
            let s_work2 = all.take(32, (wb256 / 128) as u32, 4).unwrap();
            let s_work3 = all.take(32, (wb256 / 128) as u32, 4).unwrap();

            put_u32(session, buf, s_slot, &[0, 0]);
            put_u32(session, buf, s_gcur, &[0]);
            put_u32(session, buf, s_gval, &[4]);
            put_f32(session, buf, s_alog, &vec![0.1f32; 64]);
            put_f32(session, buf, s_dt, &vec![0.0f32; 64]);

            // T=1 decode core: gate -> prep -> grid(1) -> post
            {
                put_u32(session, buf, s_gval, &[1]);
                let steps = vec![
                    lower_gate(
                        geom, 1,
                        s_dec_in.subspan(0, u64::from(h) * 2).unwrap(),
                        s_bet_in.subspan(0, u64::from(3 * h) * 2).unwrap(),
                        s_alog, s_dt, s_slot,
                        s_eg.subspan(0, 64 * 4).unwrap(),
                        s_beta.subspan(0, 64 * 3 * 4).unwrap(),
                    ).unwrap(),
                    lower_prep(
                        geom, 1,
                        s_qkv.subspan(0, u64::from(c_conv) * 2).unwrap(),
                        s_conv_w, s_cs_in, s_slot,
                        s_gq.subspan(0, u64::from(GDP_DK * h) * 4).unwrap(),
                        s_gk.subspan(0, u64::from(GDP_DK * 3 * h) * 4).unwrap(),
                        s_gv.subspan(0, u64::from(GDP_DV * 3 * h) * 4).unwrap(),
                        s_cs_out,
                    ).unwrap(),
                    lower_grid(
                        geom, 1, 1, 1,
                        s_gq.subspan(0, u64::from(GDP_DK * h) * 4).unwrap(),
                        s_gk.subspan(0, u64::from(GDP_DK * 3 * h) * 4).unwrap(),
                        s_gv.subspan(0, u64::from(GDP_DV * 3 * h) * 4).unwrap(),
                        s_eg.subspan(0, 64 * 4).unwrap(),
                        s_beta.subspan(0, 64 * 3 * 4).unwrap(),
                        s_gcur, s_gval,
                        s_gs.subspan(0, u64::from(GDP_DV * GDP_DK * h) * 4).unwrap(),
                        s_gkp.subspan(0, 64 * 224 * u64::from(h) * 4).unwrap(),
                        s_gp.subspan(0, 64 * 64 * u64::from(h) * 4).unwrap(),
                        s_o.subspan(0, u64::from(out_dim) * 4).unwrap(),
                    ).unwrap(),
                    lower_post(
                        geom, 1, out_dim, 0,
                        s_o.subspan(0, u64::from(out_dim) * 4).unwrap(),
                        s_z.subspan(0, u64::from(out_dim) * 2).unwrap(),
                        s_nw,
                        s_core.subspan(0, u64::from(out_dim) * 2).unwrap(),
                    ).unwrap(),
                ];
                let info: Vec<_> = steps.iter().map(gdp_step_label_and_bytes).collect();
                let state_b = u64::from(GDP_DV * GDP_DK * h) * 4;
                let algo_b = 2 * state_b + u64::from(c_conv + out_dim) * 4;
                let tag = format!("{m_name} GDP decode (T=1)");
                let dag = build_gdp_dag_fallible(session, &dir, &steps, &[s_gs, s_gkp, s_gp], false).unwrap();
                profile_dag(session, &tag, 1, algo_b, &info, &dag, m_name == "Flash");
                session.release(dag).unwrap();
            }

            // T=4 drafted rows: gate(4) -> preps(4, side=4) -> grid(4, slots=2) -> post(4)
            {
                put_u32(session, buf, s_gval, &[4]);
                let steps = vec![
                    lower_gate(
                        geom, 4,
                        s_dec_in.subspan(0, u64::from(h * 4) * 2).unwrap(),
                        s_bet_in.subspan(0, u64::from(3 * h * 4) * 2).unwrap(),
                        s_alog, s_dt, s_slot,
                        s_eg.subspan(0, 64 * 4 * 4).unwrap(),
                        s_beta.subspan(0, 64 * 3 * 4 * 4).unwrap(),
                    ).unwrap(),
                    lower_preps(
                        geom, 4, 4,
                        s_qkv.subspan(0, u64::from(c_conv * 4) * 2).unwrap(),
                        s_conv_w, s_slot,
                        s_gq, s_gk, s_gv, s_cs_ring,
                    ).unwrap(),
                    lower_grid(
                        geom, 4, 1, 2,
                        s_gq, s_gk, s_gv,
                        s_eg.subspan(0, 64 * 4 * 4).unwrap(),
                        s_beta.subspan(0, 64 * 3 * 4 * 4).unwrap(),
                        s_gcur, s_gval, s_gs, s_gkp, s_gp,
                        s_o.subspan(0, u64::from(out_dim * 4) * 4).unwrap(),
                    ).unwrap(),
                    lower_post(
                        geom, 4, out_dim, 0,
                        s_o.subspan(0, u64::from(out_dim * 4) * 4).unwrap(),
                        s_z.subspan(0, u64::from(out_dim * 4) * 2).unwrap(),
                        s_nw,
                        s_core.subspan(0, u64::from(out_dim * 4) * 2).unwrap(),
                    ).unwrap(),
                ];
                let info: Vec<_> = steps.iter().map(gdp_step_label_and_bytes).collect();
                let state_b = u64::from(GDP_DV * GDP_DK * h) * 4;
                let algo_b = 2 * state_b + u64::from(c_conv + out_dim) * 4 * 4;
                let tag = format!("{m_name} GDP drafted (T=4, rollback)");
                let dag = build_gdp_dag_fallible(session, &dir, &steps, &[s_gs, s_gkp, s_gp, s_cs_ring], false).unwrap();
                profile_dag(session, &tag, 4, algo_b, &info, &dag, m_name == "Flash");
                session.release(dag).unwrap();
            }

            // Wide prompt tiles: T = 64, 256, 512, 1024 (gate + prepj + GdpTile(s) + post)
            for &rows in &[64u32, 256, 512, 1024] {
                let n_sub = (rows / 256).max(1);
                let sub_rows = rows / n_sub;
                let sub_chunks = sub_rows / 16;
                let states = [s_state0, s_state1, s_state2, s_state3, s_state4];
                let works = [s_work0, s_work1, s_work2, s_work3];
                let tile = GdpTile::new(geom, sub_rows).unwrap().apart();
                let mut steps = vec![
                    lower_gate(
                        geom, rows,
                        s_dec_in.subspan(0, u64::from(h * rows) * 2).unwrap(),
                        s_bet_in.subspan(0, u64::from(3 * h * rows) * 2).unwrap(),
                        s_alog, s_dt, s_slot,
                        s_eg.subspan(0, 64 * u64::from(rows) * 4).unwrap(),
                        s_beta.subspan(0, 64 * 3 * u64::from(rows) * 4).unwrap(),
                    ).unwrap(),
                    lower_prepj(
                        geom, rows,
                        s_qkv.subspan(0, u64::from(c_conv * rows) * 2).unwrap(),
                        s_conv_w, s_cs_in, s_slot,
                        s_kq.subspan(0, u64::from(GDP_DK * 64 * h * (rows / 16)) * 4).unwrap(),
                        s_tv.subspan(0, u64::from(GDP_DV * 64 * h * (rows / 16)) * 4).unwrap(),
                        s_cs_out,
                    ).unwrap(),
                ];
                let kq_sub_b = u64::from(GDP_DK * 64 * h * sub_chunks) * 4;
                let tv_sub_b = u64::from(GDP_DV * 64 * h * sub_chunks) * 4;
                let eg_sub_b = 64 * u64::from(sub_rows) * 4;
                let bt_sub_b = 64 * 3 * u64::from(sub_rows) * 4;
                let o_sub_b = u64::from(out_dim * sub_rows) * 4;
                for st in 0..n_sub as usize {
                    let layer = GdpTileLayer {
                        kq: s_kq.subspan(st as u64 * kq_sub_b, kq_sub_b).unwrap(),
                        v: s_tv.subspan(st as u64 * tv_sub_b, tv_sub_b).unwrap(),
                        eg: s_eg.subspan(st as u64 * eg_sub_b, eg_sub_b).unwrap(),
                        beta: s_beta.subspan(st as u64 * bt_sub_b, bt_sub_b).unwrap(),
                        from: states[st],
                        to: states[st + 1],
                        o: s_o.subspan(st as u64 * o_sub_b, o_sub_b).unwrap(),
                        end: None,
                    };
                    steps.extend(
                        tile.lower(&layer, works[st].subspan(0, tile.work_bytes()).unwrap())
                            .unwrap(),
                    );
                }
                steps.push(
                    lower_post(
                        geom, rows, out_dim, 0,
                        s_o.subspan(0, u64::from(out_dim * rows) * 4).unwrap(),
                        s_z.subspan(0, u64::from(out_dim * rows) * 2).unwrap(),
                        s_nw,
                        s_core.subspan(0, u64::from(out_dim * rows) * 2).unwrap(),
                    ).unwrap(),
                );
                let info: Vec<_> = steps.iter().map(gdp_step_label_and_bytes).collect();
                let state_b = u64::from(GDP_DV * GDP_DK * h) * 4;
                let algo_b = 2 * state_b + u64::from(c_conv + out_dim) * u64::from(rows) * 2;
                for &(chained, mode_lbl) in if rows == 256 && m_name == "Flash" {
                    &[(false, "dataflow"), (true, "chained")][..]
                } else {
                    &[(false, "dataflow")][..]
                } {
                    let tag = format!("{m_name} GDP wide (T={rows}, {n_sub}x{sub_rows}, {mode_lbl})");
                    let dump = m_name == "Flash" && rows == 256 && !chained;
                    match build_gdp_dag_fallible(session, &dir, &steps, &[], chained) {
                        Ok(dag) => {
                            profile_dag(session, &tag, rows, algo_b, &info, &dag, dump);
                            session.release(dag).unwrap();
                        }
                        Err(e) => eprintln!("PROF {tag} | T={rows} | build REFUSED: {e}"),
                    }
                }
            }
        }

        // -------------------------------------------------------------------
        // PART 3: EXACT PER-LAUNCH HARDWARE BREAKDOWN (1-node direct_trace::capture)
        // + 48 MiB SRAM MME/TPC MICRO-PROBES (Evidence A for optimization plan)
        // -------------------------------------------------------------------
        let time_one_dsa = |session: &mut DagSession, tag: &str, step: DsaStep| -> f64 {
            let (lbl, bytes) = dsa_step_label_and_bytes(&step);
            match build_dsa_dag_fallible(session, &dir, &[step], &[], false) {
                Ok(dag) => {
                    session.run(&dag).unwrap();
                    let (split, _) = crate::engine::direct_trace::capture(session, &dag).unwrap();
                    session.release(dag).unwrap();
                    let us = split.span as f64 / 50.0;
                    let gbs = if us > 0.0 {
                        (bytes as f64) / (us * 1e-6) / 1e9
                    } else {
                        0.0
                    };
                    eprintln!(
                        "  LAUNCH {:<42} ({:<26}) dev={:8.2}us | mme={:7.2} tpc={:7.2} | hbm={:7.2}MiB ({:6.1}GB/s, {:4.1}%)",
                        tag,
                        lbl,
                        us,
                        split.mme as f64 / 50.0,
                        split.tpc as f64 / 50.0,
                        bytes as f64 / (1024.0 * 1024.0),
                        gbs,
                        100.0 * gbs / 2450.0,
                    );
                    us
                }
                Err(e) => {
                    eprintln!("  LAUNCH {:<42} REFUSED: {e}", tag);
                    0.0
                }
            }
        };

        let time_one_gdp = |session: &mut DagSession, tag: &str, step: crate::engine::nemochonk::recurrent::GdpStep| -> f64 {
            let (lbl, bytes) = gdp_step_label_and_bytes(&step);
            match build_gdp_dag_fallible(session, &dir, &[step], &[], false) {
                Ok(dag) => {
                    session.run(&dag).unwrap();
                    let (split, _) = crate::engine::direct_trace::capture(session, &dag).unwrap();
                    session.release(dag).unwrap();
                    let us = split.span as f64 / 50.0;
                    let gbs = if us > 0.0 {
                        (bytes as f64) / (us * 1e-6) / 1e9
                    } else {
                        0.0
                    };
                    eprintln!(
                        "  LAUNCH {:<42} ({:<26}) dev={:8.2}us | mme={:7.2} tpc={:7.2} | hbm={:7.2}MiB ({:6.1}GB/s, {:4.1}%)",
                        tag,
                        lbl,
                        us,
                        split.mme as f64 / 50.0,
                        split.tpc as f64 / 50.0,
                        bytes as f64 / (1024.0 * 1024.0),
                        gbs,
                        100.0 * gbs / 2450.0,
                    );
                    us
                }
                Err(e) => {
                    eprintln!("  LAUNCH {:<42} REFUSED: {e}", tag);
                    0.0
                }
            }
        };

        eprintln!("\n=== PART 3A: EXACT PER-LAUNCH DSA INDEXER BREAKDOWN (Flash H_idx=8, 1M) ===");
        put_i32(session, buf, s_cur, &[(l1m - 1024) as i32]);
        for &(rows, cb) in &[(1u32, 8u32), (4, 4), (16, 2), (64, 1), (256, 1), (1024, 1)] {
            let nk = cb * DSA_STAGE1_CHUNK;
            let n_batches = 32 / cb;
            let m_q = g_flash.idx_heads * rows;
            let q_s = s_q_idx.subspan(0, u64::from(m_q) * 128).unwrap();
            let k_s = s_ikc.subspan(0, u64::from(nk) * 128).unwrap();
            let ks_s = s_iks.subspan(0, u64::from(nk) * 4).unwrap();
            let raw_s = s_raw.subspan(0, u64::from(nk) * u64::from(m_q) * 2).unwrap();
            let uk_s = s_uk.subspan(0, u64::from(nk) * u64::from(rows) * 4).unwrap();
            let ng_ch = bitmap_groups(DSA_STAGE1_CHUNK);
            let bm1_s = s_bm1.subspan(0, 64 * u64::from(ng_ch * cb * rows) * 4).unwrap();
            let cuk_s = s_cuk.subspan(0, 2048 * 32 * u64::from(rows) * 4).unwrap();
            let cpos_s = s_cpos.subspan(0, 2048 * 32 * u64::from(rows) * 4).unwrap();
            let bm2_s = s_bm2.subspan(0, 64 * u64::from(bitmap_groups(32 * 2048) * rows) * 4).unwrap();
            let opos_s = s_opos.subspan(0, 2048 * u64::from(rows) * 4).unwrap();
            let weff_s = s_weff.subspan(0, 64 * u64::from(rows) * 4).unwrap();

            eprintln!("-- Flash 1M T={rows} (cb={cb}, {n_batches} Stage-1 batches + 1 Stage-2 merge) --");
            let gemms = direct_dense::fp8_scores(m_q, 128, nk, [q_s, k_s, raw_s]).unwrap();
            let n_mme = gemms.len();
            let t_mme_one = time_one_dsa(
                session,
                &format!("T={rows} MME idx (x{n_mme}/batch)"),
                DsaStep::Product(Operation::Gemm(gemms[0])),
            );
            let t_mme_batch = t_mme_one * (n_mme as f64);
            let t_score = time_one_dsa(
                session,
                &format!("T={rows} dsa_idx_score_raw16 ({nk})"),
                lower_idx_score(g_flash, rows, nk, 0, 0, true, raw_s, weff_s, Some(ks_s), s_cur, uk_s).unwrap(),
            );
            let t_sel1 = time_one_dsa(
                session,
                &format!("T={rows} dsa_idx_select(m1, {cb}x32K)"),
                lower_idx_select(2048, rows, DSA_STAGE1_CHUNK, cb, 0, 0, DSA_STAGE1_CHUNK, 1, uk_s, s_cur, bm1_s).unwrap(),
            );
            let ns_s1 = (CORES / (cb * rows)).max(1);
            let t_pack1 = time_one_dsa(
                session,
                &format!("T={rows} dsa_idx_pack1 ({cb}x32K, NS={ns_s1})"),
                lower_idx_pack1(2048, rows, ng_ch, cb, 32, 0, 0, DSA_STAGE1_CHUNK, DSA_STAGE1_CHUNK, ns_s1, bm1_s, uk_s, s_cur, cuk_s, cpos_s).unwrap(),
            );
            let t_sel2 = time_one_dsa(
                session,
                &format!("T={rows} dsa_idx_select(m2, 64K)"),
                lower_idx_select(2048, rows, 32 * 2048, 1, 0, 0, 32 * 2048, 2, cuk_s, s_cur, bm2_s).unwrap(),
            );
            let ns_p = (CORES / rows).max(1);
            let t_pack2 = time_one_dsa(
                session,
                &format!("T={rows} dsa_idx_pack2 (64K, NS={ns_p})"),
                lower_idx_pack2(2048, rows, bitmap_groups(32 * 2048), 32 * 2048, 0, ns_p, bm2_s, cpos_s, s_cur, opos_s).unwrap(),
            );
            let mme_tot = t_mme_batch * f64::from(n_batches);
            let score_tot = t_score * f64::from(n_batches);
            let sel1_tot = t_sel1 * f64::from(n_batches);
            let pack1_tot = t_pack1 * f64::from(n_batches);
            let sum_tot = mme_tot + score_tot + sel1_tot + pack1_tot + t_sel2 + t_pack2;
            eprintln!(
                "  SUM 1M T={rows}: total={sum_tot:.1}us ({:.2}us/tok) | MME={mme_tot:.1}us ({:.1}%) score={score_tot:.1}us ({:.1}%) sel1={sel1_tot:.1}us ({:.1}%) pack1={pack1_tot:.1}us ({:.1}%) sel2={t_sel2:.1}us ({:.1}%) pack2={t_pack2:.1}us ({:.1}%)",
                sum_tot / f64::from(rows),
                100.0 * mme_tot / sum_tot,
                100.0 * score_tot / sum_tot,
                100.0 * sel1_tot / sum_tot,
                100.0 * pack1_tot / sum_tot,
                100.0 * t_sel2 / sum_tot,
                100.0 * t_pack2 / sum_tot,
            );
        }

        eprintln!("\n=== PART 3B: 48 MiB SRAM MME/TPC MICRO-PROBES (Evidence A for SRAM Plan) ===");
        {
            use g2cf_exec::arena::SRAM_BYTES;
            use g2cf_mme_desc::{Fp8Matrix, Gemm};
            let sram = session.alloc_sram(SRAM_BYTES).unwrap();
            let mut st = Take { from: sram.span(), used: 0 };
            let sr_q = st.take(128, 2048, 1).unwrap();          // 256 KiB Q_idx [2048, 128] FP8
            let sr_k4 = st.take(128, 4096, 1).unwrap();         // 512 KiB K_tile [4096, 128] FP8
            let sr_raw = st.take(4096, 2048, 2).unwrap();       // 16 MiB raw [2048, 4096] BF16
            let sr_uk = st.take(4096, 256, 4).unwrap();         // 4 MiB ukey [256, 4096] I32
            let sr_ks = st.take(1, 4096, 4).unwrap();           // 16 KiB k_scale [4096] F32
            let sr_weff = st.take(64, 256, 4).unwrap();         // 64 KiB w_eff [64, 256] F32

            // 1. T=256 (M=2048) x 4096 keys: Q_sram x K_hbm -> raw_sram (with_row_loop)
            let g_sram_hbm = Gemm::fp8_143(
                2048, 128, 4096, BLayout::Nk,
                Fp8Matrix::new(sr_q.address(), sr_q.bytes(), 128, 7),
                Fp8Matrix::new(s_ikc.address(), 4096 * 128, 128, 7),
                Bf16Matrix::new(sr_raw.address(), sr_raw.bytes(), 4096),
            ).unwrap().with_row_loop().unwrap();
            let t_sram_mme_khbm = time_one_dsa(session, "SRAM MME 2048x128x4096 (K=HBM,C=SRAM)", DsaStep::Product(Operation::Gemm(g_sram_hbm)));

            // 2. T=256 (M=2048) x 4096 keys: ALL 3 IN SRAM (Q_sram x K_sram -> raw_sram) for 4x256=1024 reuse!
            let g_sram_all = Gemm::fp8_143(
                2048, 128, 4096, BLayout::Nk,
                Fp8Matrix::new(sr_q.address(), sr_q.bytes(), 128, 7),
                Fp8Matrix::new(sr_k4.address(), sr_k4.bytes(), 128, 7),
                Bf16Matrix::new(sr_raw.address(), sr_raw.bytes(), 4096),
            ).unwrap().with_row_loop().unwrap();
            let t_sram_mme_all = time_one_dsa(session, "SRAM MME 2048x128x4096 (A,B,C=SRAM)", DsaStep::Product(Operation::Gemm(g_sram_all)));

            // 3. T=256 x 4096 keys: dsa_idx_score_raw16 reading raw_sram -> writing ukey_sram!
            let t_sram_score = time_one_dsa(
                session,
                "SRAM dsa_idx_score_raw16 (256x4096)",
                lower_idx_score(g_flash, 256, 4096, 0, 0, true, sr_raw, sr_weff, Some(sr_ks), s_cur, sr_uk).unwrap(),
            );
            eprintln!(
                "  EXTRAPOLATED 1M (256 x 4K tiles) at T=256: MME(K=HBM)={:.1}us ({:.2}us/tok), MME(K=SRAM)={:.1}us ({:.2}us/tok), score(SRAM)={:.1}us ({:.2}us/tok)",
                256.0 * t_sram_mme_khbm, 256.0 * t_sram_mme_khbm / 256.0,
                256.0 * t_sram_mme_all, 256.0 * t_sram_mme_all / 256.0,
                256.0 * t_sram_score, 256.0 * t_sram_score / 256.0,
            );

            // 4. Compare panel_walk hold=true vs hold=false on HBM (1024x128x32768)!
            let g_hold_f = Gemm::fp8_143_panel_nk(
                1024, 128, 32768,
                Fp8Matrix::new(s_q_idx.address(), 1024 * 128, 128, 7),
                Fp8Matrix::new(s_ikc.address(), 32768 * 128, 128, 7),
                Bf16Matrix::new(s_raw.address(), 1024 * 32768 * 2, 32768),
            ).unwrap().with_panel_walk(512, 32768, false).unwrap();
            let g_hold_t = Gemm::fp8_143_panel_nk(
                1024, 128, 32768,
                Fp8Matrix::new(s_q_idx.address(), 1024 * 128, 128, 7),
                Fp8Matrix::new(s_ikc.address(), 32768 * 128, 128, 7),
                Bf16Matrix::new(s_raw.address(), 1024 * 32768 * 2, 32768),
            ).unwrap().with_panel_walk(512, 32768, true).unwrap();
            let _ = time_one_dsa(session, "HBM panel 1024x128x32768 (hold=false)", DsaStep::Product(Operation::Gemm(g_hold_f)));
            let _ = time_one_dsa(session, "HBM panel 1024x128x32768 (hold=true)", DsaStep::Product(Operation::Gemm(g_hold_t)));

            // 5. T=1 (M=8) x 32768 keys into SRAM vs 262144 HBM repeated_nk!
            let sr_raw_1 = sr_raw.subspan(0, 8 * 32768 * 2).unwrap();
            let g_t1_sram = Gemm::fp8_143(
                8, 128, 32768, BLayout::Nk,
                Fp8Matrix::new(sr_q.address(), 8 * 128, 128, 7),
                Fp8Matrix::new(s_ikc.address(), 32768 * 128, 128, 7),
                Bf16Matrix::new(sr_raw_1.address(), sr_raw_1.bytes(), 32768),
            ).unwrap();
            let t_t1_sram = time_one_dsa(session, "SRAM MME T=1 8x128x32768 (K=HBM,C=SRAM)", DsaStep::Product(Operation::Gemm(g_t1_sram)));
            eprintln!("  EXTRAPOLATED 1M T=1 (32 x 32K SRAM tiles): MME={:.1}us", 32.0 * t_t1_sram);
        }

        eprintln!("\n=== PART 3C: EXACT PER-LAUNCH SPARSE ATTENTION BREAKDOWN (Flash H_q=32, K=2048) ===");
        for &rows in &[1u32, 4, 16, 64, 256] {
            let steps = lower_sparse_attention(
                g_flash, rows, 0,
                s_q_attn.subspan(0, 32 * 256 * u64::from(rows) * 2).unwrap(),
                s_ki.subspan(0, 256 * u64::from(rows) * 2).unwrap(),
                s_vi.subspan(0, 256 * u64::from(rows) * 2).unwrap(),
                &cache, s_cur,
                s_opos.subspan(0, 2048 * u64::from(rows) * 4).unwrap(),
                s_kg.subspan(0, 2048 * 256 * u64::from(rows) * 2).unwrap(),
                s_vg.subspan(0, 2048 * 256 * u64::from(rows) * 2).unwrap(),
                s_sc.subspan(0, 32 * 2048 * u64::from(rows) * 4).unwrap(),
                s_p.subspan(0, 32 * 2048 * u64::from(rows) * 2).unwrap(),
                s_st.subspan(0, 64 * 2 * 32 * u64::from(rows) * 4).unwrap(),
                s_aop.subspan(0, 32 * 256 * u64::from(rows) * 4).unwrap(),
                s_ao.subspan(0, 32 * 256 * u64::from(rows) * 2).unwrap(),
            ).unwrap();
            eprintln!("-- Flash Sparse Attn T={rows} --");
            // steps layout: [0]=kv_write, [1]=gather, [2..2+T]=QK, [2+T]=softmax, [3+T..3+2T]=PV, [3+2T]=out
            let mut it = steps.into_iter();
            let s_kvw = it.next().unwrap();
            let s_gath = it.next().unwrap();
            let s_qk0 = it.next().unwrap();
            for _ in 1..rows { let _ = it.next(); }
            let s_soft = it.next().unwrap();
            let s_pv0 = it.next().unwrap();
            for _ in 1..rows { let _ = it.next(); }
            let s_out0 = it.next().unwrap();

            let t_kvw = time_one_dsa(session, &format!("T={rows} dsa_kv_write_fp8"), s_kvw);
            let t_gath = time_one_dsa(session, &format!("T={rows} dsa_gather_fp8"), s_gath);
            let t_qk1 = time_one_dsa(session, &format!("T={rows} MME QK 1-tok (x{rows})"), s_qk0);
            let t_soft = time_one_dsa(session, &format!("T={rows} dsa_softmax"), s_soft);
            let t_pv1 = time_one_dsa(session, &format!("T={rows} MME PV 1-tok (x{rows})"), s_pv0);
            let t_out = time_one_dsa(session, &format!("T={rows} dsa_out"), s_out0);
            let tot = t_kvw + t_gath + t_qk1 * f64::from(rows) + t_soft + t_pv1 * f64::from(rows) + t_out;
            eprintln!(
                "  SUM Attn T={rows}: {tot:.1}us ({:.2}us/tok) | kvw={t_kvw:.1} gather={t_gath:.1} QK={:.1} soft={t_soft:.1} PV={:.1} out={t_out:.1}",
                tot / f64::from(rows), t_qk1 * f64::from(rows), t_pv1 * f64::from(rows)
            );
        }

        eprintln!("\n=== PART 3D: EXACT PER-LAUNCH GDP RECURRENCE BREAKDOWN (Flash H=40) ===");
        {
            all.used = gdp_base;
            let geom = GdpGeometry::from_config(&flash_gdp, 1e-5).unwrap();
            let h = geom.heads;
            let c_conv = geom.conv_channels;
            let out_dim = h * GDP_DV;
            let s_qkv = all.take(c_conv, 1024, 2).unwrap();
            let s_conv_w = all.take(c_conv, 4, 2).unwrap();
            let s_cs_in = all.take(c_conv, 3, 4).unwrap();
            let s_cs_out = all.take(c_conv, 3, 4).unwrap();
            let s_cs_ring = all.take(c_conv, 3 * 8, 4).unwrap();
            let s_dec_in = all.take(h, 1024, 2).unwrap();
            let s_bet_in = all.take(3 * h, 1024, 2).unwrap();
            let s_alog = all.take(64, 1, 4).unwrap();
            let s_dt = all.take(64, 1, 4).unwrap();
            let s_slot = all.take(2, 1, 4).unwrap();
            let s_gcur = all.take(1, 1, 4).unwrap();
            let s_gval = all.take(1, 1, 4).unwrap();
            let s_eg = all.take(64, 1024, 4).unwrap();
            let s_beta = all.take(64, 3 * 1024, 4).unwrap();
            let s_z = all.take(out_dim, 1024, 2).unwrap();
            let s_nw = all.take(out_dim, 1, 2).unwrap();
            let s_core = all.take(out_dim, 1024, 2).unwrap();
            let s_o = all.take(GDP_DV, h * 1024, 4).unwrap();
            let s_gq = all.take(GDP_DK, h * 4, 4).unwrap();
            let s_gk = all.take(GDP_DK, 3 * h * 4, 4).unwrap();
            let s_gv = all.take(GDP_DV, 3 * h * 4, 4).unwrap();
            let s_gs = all.take(GDP_DV, GDP_DK * h * 2, 4).unwrap();
            let s_gkp = all.take(64, 224 * h * 2, 4).unwrap();
            let s_gp = all.take(64, 64 * h * 2, 4).unwrap();
            let s_kq = all.take(GDP_DK, 64 * h * 16, 4).unwrap();
            let s_tv = all.take(GDP_DV, 64 * h * 16, 4).unwrap();
            let s_st0 = all.take(GDP_DV, GDP_DK * h, 4).unwrap();
            let s_st1 = all.take(GDP_DV, GDP_DK * h, 4).unwrap();
            let tile256 = GdpTile::new(geom, 256).unwrap().apart();
            let s_w256 = all.take(32, (tile256.work_bytes() / 128) as u32, 4).unwrap();

            eprintln!("-- Flash GDP T=4 drafted --");
            let _ = time_one_gdp(session, "T=4 gdp_gate", lower_gate(geom, 4, s_dec_in.subspan(0, u64::from(h * 4) * 2).unwrap(), s_bet_in.subspan(0, u64::from(3 * h * 4) * 2).unwrap(), s_alog, s_dt, s_slot, s_eg.subspan(0, 64 * 4 * 4).unwrap(), s_beta.subspan(0, 64 * 3 * 4 * 4).unwrap()).unwrap());
            let _ = time_one_gdp(session, "T=4 gdp_preps (rollback)", lower_preps(geom, 4, 4, s_qkv.subspan(0, u64::from(c_conv * 4) * 2).unwrap(), s_conv_w, s_slot, s_gq, s_gk, s_gv, s_cs_ring).unwrap());
            let _ = time_one_gdp(session, "T=4 gdp_grid (rollback)", lower_grid(geom, 4, 1, 2, s_gq, s_gk, s_gv, s_eg.subspan(0, 64 * 4 * 4).unwrap(), s_beta.subspan(0, 64 * 3 * 4 * 4).unwrap(), s_gcur, s_gval, s_gs, s_gkp, s_gp, s_o.subspan(0, u64::from(out_dim * 4) * 4).unwrap()).unwrap());
            let _ = time_one_gdp(session, "T=4 gdp_post", lower_post(geom, 4, out_dim, 0, s_o.subspan(0, u64::from(out_dim * 4) * 4).unwrap(), s_z.subspan(0, u64::from(out_dim * 4) * 2).unwrap(), s_nw, s_core.subspan(0, u64::from(out_dim * 4) * 2).unwrap()).unwrap());

            eprintln!("-- Flash GDP T=256 wide tile (16 chunks) --");
            let t_gate256 = time_one_gdp(session, "T=256 gdp_gate", lower_gate(geom, 256, s_dec_in.subspan(0, u64::from(h * 256) * 2).unwrap(), s_bet_in.subspan(0, u64::from(3 * h * 256) * 2).unwrap(), s_alog, s_dt, s_slot, s_eg.subspan(0, 64 * 256 * 4).unwrap(), s_beta.subspan(0, 64 * 3 * 256 * 4).unwrap()).unwrap());
            let t_prep256 = time_one_gdp(session, "T=256 gdp_prepj", lower_prepj(geom, 256, s_qkv.subspan(0, u64::from(c_conv * 256) * 2).unwrap(), s_conv_w, s_cs_in, s_slot, s_kq, s_tv, s_cs_out).unwrap());
            let layer256 = GdpTileLayer {
                kq: s_kq, v: s_tv,
                eg: s_eg.subspan(0, 64 * 256 * 4).unwrap(),
                beta: s_beta.subspan(0, 64 * 3 * 256 * 4).unwrap(),
                from: s_st0, to: s_st1,
                o: s_o.subspan(0, u64::from(out_dim * 256) * 4).unwrap(),
                end: None,
            };
            let tile_steps = tile256.lower(&layer256, s_w256.subspan(0, tile256.work_bytes()).unwrap()).unwrap();
            // [0]=MME CR, [1]=gdp_coef, [2]=MME AB(j=0), [3]=gdp_rows(j=0), [4]=MME Z(j=0), [5]=gdp_next(j=0), ..., [n-2]=MME Y, [n-1]=gdp_out
            let n_st = tile_steps.len();
            let mut it = tile_steps.into_iter();
            let t_cr = time_one_gdp(session, "T=256 MME CR (640)", it.next().unwrap());
            let t_coef = time_one_gdp(session, "T=256 gdp_coef (640)", it.next().unwrap());
            let t_ab = time_one_gdp(session, "T=256 MME AB (40, x16)", it.next().unwrap());
            let t_rows = time_one_gdp(session, "T=256 gdp_rows (40, x16)", it.next().unwrap());
            let t_z = time_one_gdp(session, "T=256 MME Z (40, x16)", it.next().unwrap());
            let t_next = time_one_gdp(session, "T=256 gdp_next (40, x16)", it.next().unwrap());
            for _ in 6..(n_st - 2) { let _ = it.next(); }
            let t_y = time_one_gdp(session, "T=256 MME Y (640)", it.next().unwrap());
            let t_out = time_one_gdp(session, "T=256 gdp_out (640)", it.next().unwrap());
            let t_post256 = time_one_gdp(session, "T=256 gdp_post", lower_post(geom, 256, out_dim, 0, s_o.subspan(0, u64::from(out_dim * 256) * 4).unwrap(), s_z.subspan(0, u64::from(out_dim * 256) * 2).unwrap(), s_nw, s_core.subspan(0, u64::from(out_dim * 256) * 2).unwrap()).unwrap());
            let t_post1024 = time_one_gdp(session, "T=1024 gdp_post", lower_post(geom, 1024, out_dim, 0, s_o, s_z, s_nw, s_core).unwrap());
            let sum_256 = t_gate256 + t_prep256 + t_cr + t_coef + 16.0 * (t_ab + t_rows + t_z + t_next) + t_y + t_out + t_post256;
            eprintln!(
                "  SUM GDP T=256: {sum_256:.1}us ({:.2}us/tok) | gate={t_gate256:.1} prepj={t_prep256:.1} CR={t_cr:.1} coef={t_coef:.1} 16x(AB={:.1} rows={:.1} Z={:.1} next={:.1}) Y={t_y:.1} out={t_out:.1} post={t_post256:.1} (post1024={t_post1024:.1})",
                sum_256 / 256.0, 16.0 * t_ab, 16.0 * t_rows, 16.0 * t_z, 16.0 * t_next
            );
        }
    });
}
