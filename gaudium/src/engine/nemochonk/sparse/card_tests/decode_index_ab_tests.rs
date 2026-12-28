//! Focused HL-225 A/B card microbenchmark for the long-context decode/verify HBM index fast path.

use super::memory::{get_i32, put_f32, put_i32, upload_bytes};
use super::numbers::Rng;
use super::programs::{build_dsa_dag_dataflow, build_dsa_dag_fallible};
use crate::engine::direct_graph::Take;
use crate::engine::direct_vit::card_tests::{path, with_room};
use crate::engine::nemochonk::sparse::{
    bitmap_groups, indexer_two_stage_batches, lower_indexer_scan, DsaGeometry, DsaIndexerWork,
    DsaLayerCache, DSA_STAGE1_CHUNK,
};
use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat, NemoChonkSpec};

pub(super) fn card_nano_decode_hbm_index_ab() {
    let dir = path("GAUDIUM_KERNELS");
    let model_dir = path("GAUDIUM_MODEL");
    let spec = NemoChonkSpec::from_dir(&model_dir).unwrap();
    let dsa_nano = spec.dsa.clone();
    let g_base = DsaGeometry::from_spec(
        &spec,
        &dsa_nano,
        KvCacheFormat::Bf16,
        IndexerCacheFormat::Fp8Group128,
    )
    .unwrap();
    let g_fast = g_base.with_decode_idx_fastpath(true);

    with_room(&model_dir, 1400 << 20, true, |session, live| {
        live.set_phase("decode", "Nano-95B decode/verify HBM index selection A/B (64K..1M)");
        let buf = session.alloc_hbm_aligned(1200 << 20, 4096).unwrap();
        let l1m: u32 = 1_048_576;
        let max_t: u32 = 16;
        let mut t = Take { from: buf.span(), used: 0 };
        let s_ikc = t.take(128, l1m, 1).unwrap();
        let s_iks = t.take(l1m, 1, 4).unwrap();
        let s_q_idx = t.take(128, g_base.idx_heads * max_t, 1).unwrap();
        let s_weff = t.take(64, max_t, 4).unwrap();
        let s_cur = t.take(1, 1, 4).unwrap();
        let s_opos_a = t.take(2048, max_t, 4).unwrap();
        let s_opos_b = t.take(2048, max_t, 4).unwrap();
        let s_raw0 = t.take(1, 24 << 20, 1).unwrap();
        let s_raw1 = t.take(1, 24 << 20, 1).unwrap();
        let s_uk = t.take(1, 16 << 20, 1).unwrap();
        let s_bm1 = t.take(1, 16 << 20, 1).unwrap();
        let s_cuk = t.take(2048, 32 * 16, 4).unwrap();
        let s_cpos = t.take(2048, 32 * 16, 4).unwrap();
        let s_bm2 = t.take(64, 32 * 16, 4).unwrap();

        let mut rng = Rng(0x2026_1226);
        let mut fp8_lut = [0u8; 256];
        for (i, slot) in fp8_lut.iter_mut().enumerate() {
            let sign = if (i & 0x80) != 0 { 0x80u8 } else { 0u8 };
            let exp = ((i >> 3) & 0x07) as u8 + 1;
            let mant = (i & 0x07) as u8;
            *slot = sign | (exp << 3) | mant;
        }
        let k_rand: Vec<u8> = (0..(l1m as usize) * 128)
            .map(|_| fp8_lut[(rng.next_u32() >> 24) as usize])
            .collect();
        let ks_rand: Vec<f32> = (0..l1m as usize).map(|_| rng.next_f32(0.25, 1.75)).collect();
        let q_rand: Vec<u8> = (0..(max_t as usize) * (g_base.idx_heads as usize) * 128)
            .map(|_| fp8_lut[(rng.next_u32() >> 24) as usize])
            .collect();
        let mut we_rand = vec![0.0f32; (max_t as usize) * 64];
        for r in 0..max_t as usize {
            for h in 0..g_base.idx_heads as usize {
                we_rand[r * 64 + h] = rng.next_f32(0.1, 1.0);
            }
        }
        upload_bytes(session, buf, s_ikc, &k_rand);
        put_f32(session, buf, s_iks, &ks_rand);
        upload_bytes(session, buf, s_q_idx, &q_rand);
        put_f32(session, buf, s_weff, &we_rand);

        let cache = DsaLayerCache {
            k_cache: s_ikc,
            v_cache: s_ikc,
            kv_scale: None,
            idx_k_cache: Some(s_ikc),
            idx_k_scale: Some(s_iks),
            max_len: l1m,
        };

        eprintln!("\n=== NANO DECODE/VERIFY HBM INDEX A/B (64K..1M, T=1,2,3,4,8,16) ===");
        for &(cname, ak) in &[
            ("64K", 65_536u32),
            ("128K", 131_072),
            ("262K", 262_144),
            ("512K", 524_288),
            ("1M", 1_048_576),
        ] {
            put_i32(session, buf, s_cur, &[(ak - 16) as i32]);
            let nch = DsaGeometry::stage1_chunks(ak);
            for &rows in &[1u32, 2, 3, 4, 8, 16] {
                let qi = s_q_idx.subspan(0, u64::from(rows * g_base.idx_heads) * 128).unwrap();
                let we = s_weff.subspan(0, u64::from(rows) * 64 * 4).unwrap();
                let opa = s_opos_a.subspan(0, u64::from(rows) * 2048 * 4).unwrap();
                let opb = s_opos_b.subspan(0, u64::from(rows) * 2048 * 4).unwrap();

                let two_a = g_base.uses_two_stage_scan(ak, rows, true);
                let cba = if two_a { g_base.scan_chunks_batch(rows, nch) } else { 1 };
                let bka = if two_a { cba * DSA_STAGE1_CHUNK } else { ak };
                let wa = DsaIndexerWork {
                    chunks_batch: cba,
                    raw: s_raw0.subspan(0, u64::from(bka) * u64::from(g_base.idx_heads * rows) * 2).unwrap(),
                    raw_alt: None,
                    ukey: s_uk.subspan(0, u64::from(bka) * u64::from(rows) * 4).unwrap(),
                    bm1: s_bm1.subspan(0, 64 * u64::from(bitmap_groups(if two_a { DSA_STAGE1_CHUNK } else { ak })) * u64::from(cba * rows) * 4).unwrap(),
                    cand_ukey: two_a.then(|| s_cuk.subspan(0, 2048 * u64::from(nch * rows) * 4).unwrap()),
                    cand_pos: two_a.then(|| s_cpos.subspan(0, 2048 * u64::from(nch * rows) * 4).unwrap()),
                    bm2: two_a.then(|| s_bm2.subspan(0, 64 * u64::from(bitmap_groups(nch * 2048)) * u64::from(rows) * 4).unwrap()),
                };
                let mut ra = vec![wa.raw, wa.ukey, wa.bm1];
                if let (Some(cu), Some(cp)) = (wa.cand_ukey, wa.cand_pos) { ra.push(cu); ra.push(cp); }
                let steps_a = lower_indexer_scan(g_base, rows, ak, 0, true, qi, we, &cache, s_cur, &wa, opa).unwrap();
                let dag_a = build_dsa_dag_fallible(session, &dir, &steps_a, &ra, true).unwrap();
                session.run(&dag_a).unwrap();
                let (spa, _) = crate::engine::direct_trace::capture(session, &dag_a).unwrap();
                let out_a = get_i32(session, buf, opa);
                session.release(dag_a).unwrap();

                let two_b = g_fast.uses_two_stage_scan(ak, rows, true);
                let cbb = if two_b { g_fast.scan_chunks_batch(rows, nch) } else { 1 };
                let nb = if two_b { indexer_two_stage_batches(ak, cbb) } else { 1 };
                let bkb = if two_b { cbb * DSA_STAGE1_CHUNK } else { ak };
                let wb = DsaIndexerWork {
                    chunks_batch: cbb,
                    raw: s_raw0.subspan(0, u64::from(bkb) * u64::from(g_fast.idx_heads * rows) * 2).unwrap(),
                    raw_alt: (two_b && nb >= 2).then(|| s_raw1.subspan(0, u64::from(bkb) * u64::from(g_fast.idx_heads * rows) * 2).unwrap()),
                    ukey: s_uk.subspan(0, u64::from(bkb) * u64::from(rows) * 4).unwrap(),
                    bm1: s_bm1.subspan(0, 64 * u64::from(bitmap_groups(if two_b { DSA_STAGE1_CHUNK } else { ak })) * u64::from(cbb * rows) * 4).unwrap(),
                    cand_ukey: two_b.then(|| s_cuk.subspan(0, 2048 * u64::from(nch * rows) * 4).unwrap()),
                    cand_pos: two_b.then(|| s_cpos.subspan(0, 2048 * u64::from(nch * rows) * 4).unwrap()),
                    bm2: two_b.then(|| s_bm2.subspan(0, 64 * u64::from(bitmap_groups(nch * 2048)) * u64::from(rows) * 4).unwrap()),
                };
                let mut rb = Vec::new();
                if two_b {
                    rb.extend([wb.raw, wb.ukey, wb.bm1]);
                    if let Some(alt) = wb.raw_alt { rb.push(alt); }
                    if let (Some(cu), Some(cp)) = (wb.cand_ukey, wb.cand_pos) { rb.push(cu); rb.push(cp); }
                }
                let steps_b = lower_indexer_scan(g_fast, rows, ak, 0, true, qi, we, &cache, s_cur, &wb, opb).unwrap();
                let dag_b = build_dsa_dag_dataflow(session, &dir, &steps_b, &rb).unwrap();
                session.run(&dag_b).unwrap();
                let (spb, _) = crate::engine::direct_trace::capture(session, &dag_b).unwrap();
                let out_b = get_i32(session, buf, opb);
                session.release(dag_b).unwrap();

                assert_eq!(out_a, out_b, "Nano decode A/B bit mismatch {cname} T={rows}!");
                let us_a = spa.span as f64 / 50.0;
                let us_b = spb.span as f64 / 50.0;
                eprintln!(
                    "  NANO {cname:4} T={rows:2} | A(cb={cba})={us_a:7.1}us (mme={:5.1} tpc={:6.1} both={:5.1} idle={:4.1}) vs B(cb={cbb},pp={})={us_b:7.1}us (mme={:5.1} tpc={:6.1} both={:5.1} idle={:4.1}) | {:+.1}% ({:+.2}ms x8) [0 diffs]",
                    spa.mme as f64 / 50.0, spa.tpc as f64 / 50.0, spa.both as f64 / 50.0, spa.idle as f64 / 50.0,
                    wb.raw_alt.is_some(),
                    spb.mme as f64 / 50.0, spb.tpc as f64 / 50.0, spb.both as f64 / 50.0, spb.idle as f64 / 50.0,
                    100.0 * (us_b - us_a) / us_a,
                    (us_b - us_a) * 8.0 / 1000.0,
                );
            }
        }
    });
}
