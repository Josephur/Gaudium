//! Block 3 of the real Nano model against the reference.

use super::memory::{get_i32, get_u16, put_i32, put_u16};
use super::numbers::f32_to_bf16;
use super::programs::build_dsa_dag;
use super::reference::{load_npy_f32, load_npy_i32};
use crate::engine::direct_dense;
use crate::engine::direct_graph::Take;
use crate::engine::direct_vit::card_tests::{cosines, path, with_room};
use crate::engine::nemochonk::sparse::{
    bitmap_groups, lower_idx_prep, lower_indexer_scan, lower_layernorm, lower_sparse_attention,
    DsaGeometry, DsaIndexerWork, DsaLayerCache, DsaStep, IndexerCacheFormat, KvCacheFormat,
};
use crate::engine::nemochonk::spec::{MixerSpec, NemoChonkSpec};
use crate::fp8::bf16_to_f32;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::packets::dag::Operation;
use g2cf_exec::runtime::dag::DagSession;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn card_dsa_real_nano_block3_against_n1_ref() {
    let dir = path("GAUDIUM_KERNELS");
    let model = path("GAUDIUM_MODEL");
    let ref_dir = path("GAUDIUM_NEMO_REF");
    let spec = NemoChonkSpec::from_dir(&model).unwrap();
    let block = spec
        .blocks
        .iter()
        .find(|b| b.kind.is_sparse_mqa())
        .expect("no SparseMqa block in spec");
    let bidx = block.block_idx;
    let MixerSpec::SparseMqa(mqa) = &block.mixer else {
        unreachable!()
    };
    let idx_t = mqa.indexer.as_ref().expect("first SparseMqa must be Full");
    let geom = DsaGeometry::from_spec(
        &spec,
        &spec.dsa,
        KvCacheFormat::Fp8Group128F32Scale,
        IndexerCacheFormat::Fp8Group128,
    )
    .unwrap();
    let dim = spec.dim as usize;
    let h_q = spec.n_heads as usize;
    let h_idx = spec.dsa.n_heads as usize;

    // Load N1's 32-bit reference streams (input to block `bidx` = output of block `bidx - 1`)
    let (p_sh, p_streams) = load_npy_f32(&ref_dir.join(format!("prefill_block_{:02}_streams_out.npy", bidx - 1)));
    let (d_sh, d_streams) = load_npy_f32(&ref_dir.join(format!("decode_00_block_{:02}_streams_out.npy", bidx - 1)));
    let (_, ref_prefill_idx_sc) = load_npy_f32(&ref_dir.join(format!("prefill_block_{:02}_indexer_scores.npy", bidx)));
    let (_, ref_prefill_idx) = load_npy_i32(&ref_dir.join(format!("prefill_block_{:02}_sparse_indices.npy", bidx)));
    let (_, ref_prefill_mix) = load_npy_f32(&ref_dir.join(format!("prefill_block_{:02}_mixer_out.npy", bidx)));
    let (_, ref_dec_mix) = load_npy_f32(&ref_dir.join(format!("decode_00_block_{:02}_mixer_out.npy", bidx)));
    let t_pre = p_sh[0];
    assert_eq!(p_sh, vec![t_pre, 3, dim]);
    assert_eq!(d_sh, vec![1, 3, dim]);

    // Load real weights from Nano safetensors shards
    let need_names = [
        block.residual.reads[0].read_logit.name.as_str(),
        block.residual.reads[0].norm_weight.name.as_str(),
        mqa.wq.weight.name.as_str(),
        mqa.wk.weight.name.as_str(),
        mqa.wv.weight.name.as_str(),
        mqa.wo.weight.name.as_str(),
        idx_t.q_input_norm_weight.name.as_str(),
        idx_t.q_input_norm_bias.name.as_str(),
        idx_t.wq_b.weight.name.as_str(),
        idx_t.wk.weight.name.as_str(),
        idx_t.weights_proj.weight.name.as_str(),
        idx_t.k_norm_weight.name.as_str(),
        idx_t.k_norm_bias.name.as_str(),
    ];
    let mut shard_stores: BTreeMap<String, SafetensorsStore> = BTreeMap::new();
    let shards: BTreeSet<String> = need_names
        .iter()
        .map(|&n| spec.shard_of(n).unwrap().to_owned())
        .collect();
    for sh in shards {
        shard_stores.insert(
            sh.clone(),
            SafetensorsStore::open_file(model.join(&sh)).unwrap(),
        );
    }
    let load_bf16 = |name: &str| -> Vec<u16> {
        let sh = spec.shard_of(name).unwrap();
        let raw = shard_stores[sh].tensor_data(name).unwrap();
        raw.chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    };
    let load_f32_from_bf16 = |name: &str| -> Vec<f32> {
        load_bf16(name).into_iter().map(bf16_to_f32).collect()
    };

    let read_logit = load_f32_from_bf16(&block.residual.reads[0].read_logit.name);
    let attn_norm_w = load_f32_from_bf16(&block.residual.reads[0].norm_weight.name);
    let make_h_attn = |streams: &[f32], rows: usize| -> Vec<u16> {
        let w: Vec<f32> = read_logit.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
        let mut out = vec![0u16; rows * dim];
        for r in 0..rows {
            let mut x = vec![0.0f32; dim];
            let mut ss = 0.0f32;
            for j in 0..dim {
                let mut s = 0.0f32;
                for st in 0..w.len() {
                    s += w[st] * streams[(r * w.len() + st) * dim + j];
                }
                x[j] = s;
                ss += s * s;
            }
            let inv = 1.0f32 / (ss / (dim as f32) + spec.norm_eps as f32).sqrt();
            for j in 0..dim {
                out[r * dim + j] = f32_to_bf16(x[j] * inv * attn_norm_w[j]);
            }
        }
        out
    };
    let h_pre_bf = make_h_attn(&p_streams, t_pre);
    let h_dec_bf = make_h_attn(&d_streams, 1);

    let wq = load_bf16(&mqa.wq.weight.name);
    let wk = load_bf16(&mqa.wk.weight.name);
    let wv = load_bf16(&mqa.wv.weight.name);
    let wo = load_bf16(&mqa.wo.weight.name);
    let q_ln_w = load_bf16(&idx_t.q_input_norm_weight.name);
    let q_ln_b = load_bf16(&idx_t.q_input_norm_bias.name);
    let idx_wqb = load_bf16(&idx_t.wq_b.weight.name);
    let idx_wk = load_bf16(&idx_t.wk.weight.name);
    let idx_wp_raw = load_bf16(&idx_t.weights_proj.weight.name); // [h_idx, dim]
    let kn_w = load_bf16(&idx_t.k_norm_weight.name);
    let kn_b = load_bf16(&idx_t.k_norm_bias.name);
    // Pad weights_proj from [h_idx, dim] to [128, dim] so it runs cleanly on MME!
    let mut idx_wp_128 = vec![0u16; 128 * dim];
    idx_wp_128[..h_idx * dim].copy_from_slice(&idx_wp_raw);

    with_room(&model, 512 << 20, true, |session, live| {
        live.set_phase("prefill", "Real Nano block 3 DSA vs N1 FP32 ref");
        let buf = session.alloc_hbm_aligned(384 << 20, 4096).unwrap();
        let mut all = Take {
            from: buf.span(),
            used: 0,
        };
        let cap = 128u32;

        // Upload real block 3 weights once
        let s_wq = all.take(dim as u32, (h_q * 256) as u32, 2).unwrap();
        let s_wk = all.take(dim as u32, 256, 2).unwrap();
        let s_wv = all.take(dim as u32, 256, 2).unwrap();
        let s_wo = all.take((h_q * 256) as u32, dim as u32, 2).unwrap();
        let s_qlnw = all.take(dim as u32, 1, 2).unwrap();
        let s_qlnb = all.take(dim as u32, 1, 2).unwrap();
        let s_iwqb = all.take(dim as u32, (h_idx * 128) as u32, 2).unwrap();
        let s_iwk = all.take(dim as u32, 128, 2).unwrap();
        let s_iwp = all.take(dim as u32, 128, 2).unwrap();
        let s_knw = all.take(128, 1, 2).unwrap();
        let s_knb = all.take(128, 1, 2).unwrap();
        put_u16(session, buf, s_wq, &wq);
        put_u16(session, buf, s_wk, &wk);
        put_u16(session, buf, s_wv, &wv);
        put_u16(session, buf, s_wo, &wo);
        put_u16(session, buf, s_qlnw, &q_ln_w);
        put_u16(session, buf, s_qlnb, &q_ln_b);
        put_u16(session, buf, s_iwqb, &idx_wqb);
        put_u16(session, buf, s_iwk, &idx_wk);
        put_u16(session, buf, s_iwp, &idx_wp_128);
        put_u16(session, buf, s_knw, &kn_w);
        put_u16(session, buf, s_knb, &kn_b);

        // Allocate persistent KV + indexer cache (cap = 128)
        let s_kc = all.take(256, cap, 1).unwrap();
        let s_vc = all.take(256, cap, 1).unwrap();
        let s_kvs = all.take(4, cap, 4).unwrap();
        let s_ikc = all.take(128, cap, 1).unwrap();
        let s_iks = all.take(cap, 1, 4).unwrap();
        let cache = DsaLayerCache {
            k_cache: s_kc,
            v_cache: s_vc,
            kv_scale: Some(s_kvs),
            idx_k_cache: Some(s_ikc),
            idx_k_scale: Some(s_iks),
            max_len: cap,
        };
        let s_cur = all.take(1, 1, 4).unwrap();

        let run_step = |session: &mut DagSession,
                        h_bf: &[u16],
                        rows: u32,
                        cursor_pos: i32|
         -> (Vec<i32>, Vec<u16>) {
            let mut local = Take {
                from: all.from.subspan(all.used, 64 << 20).unwrap(),
                used: 0,
            };
            let s_h = local.take(dim as u32, rows, 2).unwrap();
            let s_qin = local.take(dim as u32, rows, 2).unwrap();
            let s_iq_raw = local.take((h_idx * 128) as u32, rows, 2).unwrap();
            let s_ik_raw = local.take(128, rows, 2).unwrap();
            let s_iw_raw = local.take(128, rows, 2).unwrap();
            let s_iq = local.take(128, (h_idx as u32) * rows, 1).unwrap();
            let s_weff = local.take(64, rows, 4).unwrap();
            let s_raw = local.take(cap, (h_idx as u32) * rows, 4).unwrap();
            let s_uk = local.take(cap, rows, 4).unwrap();
            let s_bm = local.take(64, bitmap_groups(cap) * rows, 4).unwrap();
            let s_opos = local.take(2048, rows, 4).unwrap();
            let s_q = local.take(256, (h_q as u32) * rows, 2).unwrap();
            let s_ki = local.take(256, rows, 2).unwrap();
            let s_vi = local.take(256, rows, 2).unwrap();
            let s_kg = local.take(256, 2048 * rows, 2).unwrap();
            let s_vg = local.take(256, 2048 * rows, 2).unwrap();
            let s_sc = local.take(2048, (h_q as u32) * rows, 4).unwrap();
            let s_p = local.take(2048, (h_q as u32) * rows, 2).unwrap();
            let s_st = local.take(64, 2 * (h_q as u32) * rows, 4).unwrap();
            let s_aop = local.take(256, (h_q as u32) * rows, 4).unwrap();
            let s_ao = local.take((h_q * 256) as u32, rows, 2).unwrap();
            let s_u = local.take(dim as u32, rows, 2).unwrap();

            put_u16(session, buf, s_h, h_bf);
            put_i32(session, buf, s_cur, &[cursor_pos]);

            let mut steps = vec![
                lower_layernorm(geom, rows, s_h, s_qlnw, s_qlnb, s_qin).unwrap(),
                DsaStep::Product(Operation::Gemm(
                    direct_dense::bf16_nk(rows, dim as u32, (h_idx * 128) as u32, [s_qin, s_iwqb, s_iq_raw]).unwrap(),
                )),
                DsaStep::Product(Operation::Gemm(
                    direct_dense::bf16_nk(rows, dim as u32, 128, [s_h, s_iwk, s_ik_raw]).unwrap(),
                )),
                DsaStep::Product(Operation::Gemm(
                    direct_dense::bf16_nk(rows, dim as u32, 128, [s_h, s_iwp, s_iw_raw]).unwrap(),
                )),
                lower_idx_prep(
                    geom, rows, 128, cap, 0, s_iq_raw, s_ik_raw, s_iw_raw, s_knw, s_knb, s_cur,
                    s_iq, s_weff, s_ikc, Some(s_iks),
                )
                .unwrap(),
            ];
            let work = DsaIndexerWork {
                chunks_batch: 1,
                raw: s_raw,
                raw_alt: None,
                ukey: s_uk,
                bm1: s_bm,
                cand_ukey: None,
                cand_pos: None,
                bm2: None,
            };
            steps.extend(
                lower_indexer_scan(
                    geom, rows, cap, 0, false, s_iq, s_weff, &cache, s_cur, &work, s_opos,
                )
                .unwrap(),
            );
            steps.push(DsaStep::Product(Operation::Gemm(
                direct_dense::bf16_nk(rows, dim as u32, (h_q * 256) as u32, [s_h, s_wq, s_q]).unwrap(),
            )));
            steps.push(DsaStep::Product(Operation::Gemm(
                direct_dense::bf16_nk(rows, dim as u32, 256, [s_h, s_wk, s_ki]).unwrap(),
            )));
            steps.push(DsaStep::Product(Operation::Gemm(
                direct_dense::bf16_nk(rows, dim as u32, 256, [s_h, s_wv, s_vi]).unwrap(),
            )));
            steps.extend(
                lower_sparse_attention(
                    geom, rows, 0, s_q, s_ki, s_vi, &cache, s_cur, s_opos, s_kg, s_vg, s_sc, s_p,
                    s_st, s_aop, s_ao,
                )
                .unwrap(),
            );
            steps.push(DsaStep::Product(Operation::Gemm(
                direct_dense::bf16_nk(rows, (h_q * 256) as u32, dim as u32, [s_ao, s_wo, s_u]).unwrap(),
            )));
            let dag = build_dsa_dag(
                session,
                &dir,
                &steps,
                &[],
                &[s_kc, s_vc, s_kvs, s_ikc, s_iks],
                false,
            );
            session.run(&dag).unwrap();
            let opos = get_i32(session, buf, s_opos);
            let u_out = get_u16(session, buf, s_u);
            session.release(dag).unwrap();
            (opos, u_out)
        };

        // Prefill (6 tokens at pos 0..5)
        let (pre_opos, pre_u) = run_step(session, &h_pre_bf, t_pre as u32, 0);
        for t in 0..t_pre {
            // For t < 2048, dense causal prefix [0..=t] MUST match N1's sparse_indices!
            let got_valid: Vec<i32> = pre_opos[t * 2048..t * 2048 + t + 1].to_vec();
            let mut want_valid: Vec<i32> = ref_prefill_idx[t * t_pre..t * t_pre + t + 1].to_vec();
            want_valid.sort_unstable();
            assert_eq!(got_valid, want_valid, "Nano block {bidx} prefill sparse_indices mismatch at t={t}");
        }
        let ref_pre_bf: Vec<u16> = ref_prefill_mix.iter().map(|&x| f32_to_bf16(x)).collect();
        let [pre_mc, pre_minc] = cosines(&pre_u, &ref_pre_bf, dim);
        eprintln!(
            "Real Nano block {bidx} prefill ({t_pre} tok) vs N1 FP32 ref: mixer_out cosine mean={pre_mc:.6} min={pre_minc:.6} (ref_idx_sc len={})",
            ref_prefill_idx_sc.len()
        );
        assert!(
            pre_minc > 0.995,
            "Real Nano block {bidx} prefill mixer_out cosine too low: mean={pre_mc:.6} min={pre_minc:.6}"
        );

        // Decode step 0 (1 token at pos = t_pre = 6)
        let (dec_opos, dec_u) = run_step(session, &h_dec_bf, 1, t_pre as i32);
        assert_eq!(&dec_opos[..t_pre + 1], &(0..=(t_pre as i32)).collect::<Vec<_>>()[..]);
        let ref_dec_bf: Vec<u16> = ref_dec_mix.iter().map(|&x| f32_to_bf16(x)).collect();
        let [dec_mc, dec_minc] = cosines(&dec_u, &ref_dec_bf, dim);
        eprintln!("Real Nano block {bidx} decode_00 (pos={t_pre}) vs N1 FP32 ref: mixer_out cosine mean={dec_mc:.6} min={dec_minc:.6}");
        assert!(
            dec_minc > 0.995,
            "Real Nano block {bidx} decode_00 mixer_out cosine too low: mean={dec_mc:.6} min={dec_minc:.6}"
        );
    });
}
