//! Top-level `--nc-direct-check blocks` runner, Embed+Block0 check, and Final Head check.

use super::block3::check_and_bench_block3;
use super::common::*;
use super::split_pool::check_flash_split_pool_over_2gib;
use super::*;

/// Runs all Nano block-by-block reference checks against `ref_dir` PLUS the full hardware time
/// and HBM-bandwidth breakdown of real 512-expert Block 3 across `T = 1, 4, 8, 64, 256, 512` (including Path A
/// Direct TPC GEMV vs Path B `mxfp4_deq_sel` + MME BF16 GEMM).
pub fn run_blocks_check(
    kernels_dir: &Path,
    model_dir: &Path,
    ref_dir: &Path,
    h6_path: &Path,
) -> Result<(), String> {
    let _grant = direct_owner::acquire(None)?;
    let live = LiveReporter::for_active_device(model_dir);
    live.set_phase("loading", "nc-direct-check blocks + expert breakdown");

    let spec = NemoChonkSpec::from_dir(model_dir).map_err(|e| format!("NemoChonkSpec: {e}"))?;
    let store = SafetensorsStore::open(model_dir).map_err(|e| format!("open safetensors: {e}"))?;
    let h6_bytes = direct_load::load_h6(h6_path).map_err(|e| e.to_string())?;
    let texts = TableTexts::load(&DEFS, kernels_dir).map_err(|e| e.to_string())?;

    // 4.5 GiB arena: reused across Embed+Block0 (~1.8 GiB), Block3+Bench (~2.6 GiB), Head (~1.7 GiB).
    let config = direct_owner::stock_config(5u64 << 30)?;
    let mut session =
        DagSession::open_stock_sram(config).map_err(|e| format!("open stock SRAM session: {e}"))?;
    let res = (|| -> Result<(), String> {
        session
            .install_h6(
                &Coefficients::verify(H6_VERSION, &h6_bytes)
                    .map_err(|e| format!("verify H6: {e}"))?,
            )
            .map_err(|e| format!("install H6: {e}"))?;
        let kernels = texts.stage(&mut session).map_err(|e| e.to_string())?;
        let buf = session
            .alloc_hbm_aligned(4400 << 20, 4096)
            .map_err(|e| format!("alloc 4.4 GiB HBM: {e}"))?;
        let sram = session
            .alloc_sram_aligned(42 << 20, 4096)
            .map_err(|e| format!("alloc 42 MiB SRAM: {e}"))?;

        live.set_phase("verify", "Nano Embed + Block 0 Dense FFN vs CPU ref");
        check_embed_and_block0(&mut session, &kernels, buf, &spec, &store, ref_dir)?;

        live.set_phase("verify", "Nano Block 3 (512 real MXFP4 experts) vs CPU ref + breakdown + Step A");
        check_and_bench_block3(&mut session, &kernels, buf, sram, &spec, &store, ref_dir)?;

        live.set_phase("verify", "Nano Final Readout + Norm + FP32 LM Head vs CPU ref");
        check_final_head(&mut session, &kernels, buf, &spec, &store, ref_dir)?;

        live.set_phase("verify", "Flash-size 2.625 GiB MXFP4 split-pool + SRAM-B Step A bench");
        check_flash_split_pool_over_2gib(&mut session, &kernels, buf, sram)?;
        Ok(())
    })();

    live.set_phase("closing", "draining and closing card session");
    let close_res = session.close().map_err(|e| format!("close session: {e}"));
    direct_owner::finish_command(res, close_res)
}

pub(super) fn check_embed_and_block0(
    session: &mut DagSession,
    k: &TableKernels<'_>,
    buf: ResidentBuffer,
    spec: &NemoChonkSpec,
    store: &SafetensorsStore,
    ref_dir: &Path,
) -> Result<(), String> {
    let mut bump = Bump::new(buf);
    let d = spec.dim as u32;
    let s = spec.wide_residual.num_residuals as u32;
    let v = spec.vocab_size as u32;

    // Prompt tokens from N1's capital meta.json
    let prompt_tokens = [1i32, 2599, 9056, 1398, 10188, 1460];
    let t = prompt_tokens.len() as u32;

    let ref_embed = read_npy_f32(&ref_dir.join("prefill_embed.npy"))?;
    let ref_b0_mixer = read_npy_f32(&ref_dir.join("prefill_block_00_mixer_out.npy"))?;
    let ref_b0_ffn = read_npy_f32(&ref_dir.join("prefill_block_00_ffn_out.npy"))?;
    let ref_b0_streams = read_npy_f32(&ref_dir.join("prefill_block_00_streams_out.npy"))?;

    let s_emb_w = bump.alloc(spec.tok_embeddings.bytes().map_err(|e| e.to_string())?)?;
    store.stream_tensor_bytes(&spec.tok_embeddings.name, |bytes| {
        upload(session, buf, &bump, s_emb_w, bytes)
    })?;

    let s_toks = bump.alloc(u64::from(t) * 4)?;
    let s_emb_out = bump.alloc(u64::from(d) * u64::from(t) * 2)?;
    let s_st_in = bump.alloc(u64::from(d) * u64::from(s) * u64::from(t) * 2)?;
    upload(session, buf, &bump, s_toks, &i32s_to_bytes(&prompt_tokens))?;

    run_one_dag(session, |b| {
        let launcher = SessionLauncher { binder: b, kernels: k };
        let mut nodes = Vec::new();
        let _ = emit_embed_and_wres_init(
            &launcher, v, d, s, t, s_emb_w, s_toks, s_emb_out, s_st_in, &[], &mut nodes,
        )?;
        Ok(nodes)
    })?;

    let got_emb = bytes_to_u16s(&download(session, buf, &bump, s_emb_out)?);
    let got_st0 = bytes_to_u16s(&download(session, buf, &bump, s_st_in)?);
    let emb_stats = compare_bf16_vs_f32(&got_emb, &ref_embed)?;
    let mut bit_errs = 0usize;
    for (&g, &w) in got_emb.iter().zip(&ref_embed) {
        if g != f32_to_bf16_rne(w) {
            bit_errs += 1;
        }
    }
    for row in 0..(t as usize) {
        for si in 0..(s as usize) {
            let off = (row * (s as usize) + si) * (d as usize);
            if got_st0[off..off + d as usize] != got_emb[row * d as usize..(row + 1) * d as usize] {
                return Err(format!("wres_init broadcast mismatch at row={row} s={si}"));
            }
        }
    }
    if bit_errs != 0 || emb_stats.nans != 0 {
        return Err(format!("Embed mismatch: bit_errs={bit_errs} max_abs={:.6}", emb_stats.max_abs));
    }
    println!(
        "[PASS] Nano Embed + wres_init (T={t}): 0 bit errors vs prefill_embed.npy (cos={:.7}, 3 streams identical)",
        emb_stats.cos
    );

    // Block 0 (M- Dense FFN)
    let b0 = &spec.blocks[0];
    let d_cfg = DenseFfnConfig::from_block(spec, b0)?;
    let d_plan = DenseFfnWeightsPlan::from_block(spec, b0)?;
    let s_dw = bump.alloc(d_plan.total_bytes)?;
    upload_dense_ffn_weights(session, buf, bump.offset(s_dw), &d_plan, b0, store)?;
    let dw = d_plan.bind(s_dw)?;

    // Mixer writer (layers.0.attention_connection.writer) to build PostMixer streams from mixer_out ref
    let mixer_wr = &b0.residual.writes[0];
    let s_mwl = bump.alloc(u64::from(s) * 4)?;
    let s_mrl = bump.alloc(u64::from(s) * 4)?;
    upload_spec_f32_vec(session, buf, &bump, s_mwl, store, &mixer_wr.write_logit)?;
    upload_spec_f32_vec(session, buf, &bump, s_mrl, store, &mixer_wr.retention_logit)?;

    let s_mixer_out = bump.alloc(u64::from(d) * u64::from(t) * 2)?;
    let s_st_mid = bump.alloc(u64::from(d) * u64::from(s) * u64::from(t) * 2)?;
    let s_st_out = bump.alloc(u64::from(d) * u64::from(s) * u64::from(t) * 2)?;
    let sc_layout = DenseFfnScratchLayout::plan(&d_cfg, t)?;
    let s_sc = bump.alloc(sc_layout.total_bytes)?;
    upload(session, buf, &bump, s_mixer_out, &f32_to_bf16_bytes(&ref_b0_mixer))?;

    run_one_dag(session, |b| {
        let launcher = SessionLauncher { binder: b, kernels: k };
        let mut nodes = Vec::new();
        let n_mwr = emit_wres_write(
            &launcher,
            d,
            s,
            t,
            d_cfg.max_forget,
            s_st_in,
            s_mixer_out,
            s_mwl,
            s_mrl,
            s_st_mid,
            &[],
            &mut nodes,
        )?;
        let _ = emit_dense_ffn(
            &launcher, &d_cfg, &dw, s_st_mid, s_st_out, s_sc, t, &[n_mwr], &mut nodes,
        )?;
        Ok(nodes)
    })?;

    let got_ffn = bytes_to_u16s(&download(session, buf, &bump, sc_layout.u_out.bind(s_sc)?)?);
    let got_st_out = bytes_to_u16s(&download(session, buf, &bump, s_st_out)?);
    let ffn_stats = compare_bf16_vs_f32(&got_ffn, &ref_b0_ffn)?;
    let st_stats = compare_bf16_vs_f32(&got_st_out, &ref_b0_streams)?;
    if ffn_stats.nans != 0 || st_stats.nans != 0 || ffn_stats.cos < 0.999 || st_stats.cos < 0.999 {
        return Err(format!(
            "Block 0 Dense FFN failed: ffn cos={:.6} rel_l2={:.6} max={:.5}; streams cos={:.6} rel_l2={:.6}",
            ffn_stats.cos, ffn_stats.rel_l2, ffn_stats.max_abs, st_stats.cos, st_stats.rel_l2
        ));
    }

    // Verify T=1 row-0 bit-identity against T=6 row 0.
    let s_st_out1 = bump.alloc(u64::from(d) * u64::from(s) * 2)?;
    let s_st_mid1 = s_st_mid.subspan(0, u64::from(d) * u64::from(s) * 2).map_err(|e| e.to_string())?;
    run_one_dag(session, |b| {
        let launcher = SessionLauncher { binder: b, kernels: k };
        let mut nodes = Vec::new();
        let _ = emit_dense_ffn(
            &launcher, &d_cfg, &dw, s_st_mid1, s_st_out1, s_sc, 1, &[], &mut nodes,
        )?;
        Ok(nodes)
    })?;
    let got_st_out1 = bytes_to_u16s(&download(session, buf, &bump, s_st_out1)?);
    let row_elems = (d * s) as usize;
    if got_st_out1 != got_st_out[..row_elems] {
        return Err("Block 0 Dense FFN row-0 differs between T=1 and T=6!".into());
    }
    println!(
        "[PASS] Nano Block 0 Dense FFN BF16 (T={t}): ffn_out cos={:.7} rel_l2={:.5} max_abs={:.4}; streams_out cos={:.7} rel_l2={:.5} max_abs={:.4}; T=1==T=6 row-0 bit-exact",
        ffn_stats.cos, ffn_stats.rel_l2, ffn_stats.max_abs, st_stats.cos, st_stats.rel_l2, st_stats.max_abs
    );

    // Block 0 Dense FFN in FP8 (using Nano's stored UE8M0 qscale_weight!) vs BF16 & CPU ref + timing!
    let bf16_t1_us = time_one_dag_us(session, |b| {
        let launcher = SessionLauncher { binder: b, kernels: k };
        let mut nodes = Vec::new();
        let _ = emit_dense_ffn(&launcher, &d_cfg, &dw, s_st_mid1, s_st_out1, s_sc, 1, &[], &mut nodes)?;
        Ok(nodes)
    })?;
    let bf16_t6_us = time_one_dag_us(session, |b| {
        let launcher = SessionLauncher { binder: b, kernels: k };
        let mut nodes = Vec::new();
        let _ = emit_dense_ffn(&launcher, &d_cfg, &dw, s_st_mid, s_st_out, s_sc, t, &[], &mut nodes)?;
        Ok(nodes)
    })?;

    let f8_cfg = DenseFfnConfig::from_block_with_precision(spec, b0, DensePrecision::Fp8)?;
    let f8_plan = DenseFfnWeightsPlan::from_block_with_precision(spec, b0, DensePrecision::Fp8)?;
    let s_f8w = bump.alloc(f8_plan.total_bytes)?;
    upload_dense_ffn_weights(session, buf, bump.offset(s_f8w), &f8_plan, b0, store)?;
    let f8w = f8_plan.bind(s_f8w)?;
    let f8_sc_layout = DenseFfnScratchLayout::plan(&f8_cfg, t)?;
    let s_f8_sc = bump.alloc(f8_sc_layout.total_bytes)?;
    let s_f8_out = bump.alloc(u64::from(d) * u64::from(s) * u64::from(t) * 2)?;
    let s_f8_out1 = bump.alloc(u64::from(d) * u64::from(s) * 2)?;

    run_one_dag(session, |b| {
        let launcher = SessionLauncher { binder: b, kernels: k };
        let mut nodes = Vec::new();
        let _ = emit_dense_ffn(&launcher, &f8_cfg, &f8w, s_st_mid, s_f8_out, s_f8_sc, t, &[], &mut nodes)?;
        Ok(nodes)
    })?;
    let got_f8_st = bytes_to_u16s(&download(session, buf, &bump, s_f8_out)?);
    let f8_st = compare_bf16_vs_f32(&got_f8_st, &ref_b0_streams)?;
    if f8_st.nans != 0 || f8_st.cos < 0.995 {
        return Err(format!(
            "Block 0 Dense FFN FP8 failed: cos={:.6} rel_l2={:.5} max_abs={:.4} nans={}",
            f8_st.cos, f8_st.rel_l2, f8_st.max_abs, f8_st.nans
        ));
    }
    let fp8_t1_us = time_one_dag_us(session, |b| {
        let launcher = SessionLauncher { binder: b, kernels: k };
        let mut nodes = Vec::new();
        let _ = emit_dense_ffn(&launcher, &f8_cfg, &f8w, s_st_mid1, s_f8_out1, s_f8_sc, 1, &[], &mut nodes)?;
        Ok(nodes)
    })?;
    let fp8_t6_us = time_one_dag_us(session, |b| {
        let launcher = SessionLauncher { binder: b, kernels: k };
        let mut nodes = Vec::new();
        let _ = emit_dense_ffn(&launcher, &f8_cfg, &f8w, s_st_mid, s_f8_out, s_f8_sc, t, &[], &mut nodes)?;
        Ok(nodes)
    })?;
    println!(
        "[PASS] Nano Block 0 Dense FFN FP8  (T={t}, stored qscale_weight): streams_out cos={:.7} rel_l2={:.5} max_abs={:.4} nans=0 | weights {:.1}->{:.1} MiB | T=1: {bf16_t1_us:.1}->{fp8_t1_us:.1} us ({:.2}x), T=6: {bf16_t6_us:.1}->{fp8_t6_us:.1} us ({:.2}x)",
        f8_st.cos,
        f8_st.rel_l2,
        f8_st.max_abs,
        d_plan.total_bytes as f64 / (1024.0 * 1024.0),
        f8_plan.total_bytes as f64 / (1024.0 * 1024.0),
        bf16_t1_us / fp8_t1_us.max(1e-3),
        bf16_t6_us / fp8_t6_us.max(1e-3),
    );
    Ok(())
}


pub(super) fn check_final_head(
    session: &mut DagSession,
    k: &TableKernels<'_>,
    buf: ResidentBuffer,
    spec: &NemoChonkSpec,
    store: &SafetensorsStore,
    ref_dir: &Path,
) -> Result<(), String> {
    let mut bump = Bump::new(buf);
    let head_plan = HeadWeightsPlan::from_spec(spec)?;
    let s_hw = bump.alloc(head_plan.total_bytes)?;
    upload_head_weights(session, buf, bump.offset(s_hw), &head_plan, spec, store)?;
    let hw = head_plan.bind(s_hw)?;

    let ref_st = read_npy_f32(&ref_dir.join("decode_00_block_39_streams_out.npy"))?;
    let ref_h = read_npy_f32(&ref_dir.join("decode_00_final_hidden.npy"))?;
    let ref_lg = read_npy_f32(&ref_dir.join("decode_00_logits.npy"))?;

    let s_fin = bump.alloc(u64::from(head_plan.dim) * u64::from(head_plan.num_streams) * 2)?;
    let s_h = bump.alloc(u64::from(head_plan.dim) * 2)?;
    let s_lg = bump.alloc(u64::from(head_plan.vocab_size) * 4)?;
    upload(session, buf, &bump, s_fin, &f32_to_bf16_bytes(&ref_st))?;

    // Prepare and run all completion-window-safe chunks.
    let mut prepared = Vec::new();
    let chunk_count = {
        let dummy_dags = session
            .prepare(|b| {
                let launcher = SessionLauncher { binder: b, kernels: k };
                let chunks = emit_final_head_chunks(
                    &launcher, &head_plan, &hw, spec.norm_eps as f32, s_fin, s_h, s_lg, 1,
                )
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                Ok(chunks.into_iter().next().unwrap_or_default())
            })
            .map_err(|e| format!("prepare head chunk 0: {e}"))?;
        prepared.push(dummy_dags);
        // Compute total chunk count cleanly and prepare chunks 1..N.
        let mut n_chunks = 1usize;
        let mut idx = 1usize;
        loop {
            let mut got_chunk = false;
            let dag = session.prepare(|b| {
                let launcher = SessionLauncher { binder: b, kernels: k };
                let chunks = emit_final_head_chunks(
                    &launcher, &head_plan, &hw, spec.norm_eps as f32, s_fin, s_h, s_lg, 1,
                )
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                n_chunks = chunks.len();
                if idx < chunks.len() {
                    got_chunk = true;
                    Ok(chunks.into_iter().nth(idx).unwrap())
                } else {
                    Ok(Vec::new())
                }
            });
            if !got_chunk {
                if let Ok(d) = dag {
                    let _ = session.release(d);
                }
                break;
            }
            prepared.push(dag.map_err(|e| format!("prepare head chunk {idx}: {e}"))?);
            idx += 1;
        }
        n_chunks
    };

    let refs: Vec<&PreparedDag> = prepared.iter().collect();
    let run_res = session.run_sequence(&refs).map_err(|e| format!("run head chunks: {e}"));
    let t_head_us = if run_res.is_ok() {
        let mut best = [f64::MAX; 2];
        for (i, reps) in [4usize, 12usize].into_iter().enumerate() {
            let mut seq = Vec::with_capacity(reps * refs.len());
            for _ in 0..reps {
                seq.extend_from_slice(&refs);
            }
            let t0 = Instant::now();
            session.run_sequence_streamed(&seq).map_err(|e| e.to_string())?;
            best[i] = t0.elapsed().as_secs_f64() * 1e6;
        }
        ((best[1] - best[0]) / 8.0).max(0.0)
    } else {
        0.0
    };
    for d in prepared {
        session.release(d).map_err(|e| format!("release head dag: {e}"))?;
    }
    run_res?;

    let got_h = bytes_to_u16s(&download(session, buf, &bump, s_h)?);
    let got_lg = bytes_to_f32s(&download(session, buf, &bump, s_lg)?);
    let h_st = compare_bf16_vs_f32(&got_h, &ref_h)?;
    let lg_st = compare_f32_slices(&got_lg, &ref_lg)?;

    let mut top_got: Vec<(usize, f32)> = got_lg.iter().copied().enumerate().collect();
    top_got.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut top_ref: Vec<(usize, f32)> = ref_lg.iter().copied().enumerate().collect();
    top_ref.sort_by(|a, b| b.1.total_cmp(&a.1));

    if h_st.nans != 0 || lg_st.nans != 0 || top_got[0].0 != top_ref[0].0 || lg_st.cos < 0.999 {
        return Err(format!(
            "Final head mismatch: top1 got={} ({:.4}) vs ref={} ({:.4}); h cos={:.6}; logits cos={:.6} max_abs={:.4}",
            top_got[0].0, top_got[0].1, top_ref[0].0, top_ref[0].1, h_st.cos, lg_st.cos, lg_st.max_abs
        ));
    }
    let head_gbps = (head_plan.output_w.bytes as f64) / (t_head_us * 1e3);
    println!(
        "[PASS] Nano Final Head ({chunk_count} chunks, V={}, FP32 logits): top1={} ({:.4} vs ref {:.4}), h_final cos={:.7}, logits cos={:.7} max_abs={:.4}, time={t_head_us:.1} us ({head_gbps:.1} GB/s)",
        head_plan.vocab_size,
        top_got[0].0,
        top_got[0].1,
        top_ref[0].1,
        h_st.cos,
        lg_st.cos,
        lg_st.max_abs
    );
    print!("  top-8 got vs ref:");
    for i in 0..8 {
        print!(" [{}({:.2})/{}({:.2})]", top_got[i].0, top_got[i].1, top_ref[i].0, top_ref[i].1);
    }
    println!();
    Ok(())
}

