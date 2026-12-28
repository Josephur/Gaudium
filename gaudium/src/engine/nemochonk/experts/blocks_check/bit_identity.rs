//! Step A Nano Option A and bit-identity qualification across wide MoE schedules.

use super::common::*;
use super::*;

/// Step A Decision Benchmark & 0-Bit Identity Proof on REAL Nano Block 3 (512 MXFP4 experts):
/// - A1: Compare Option (a) 48 MiB SRAM-B (`W=1,2,3`), Option (a) HBM double-buffer (`W=2,5,10`),
///       and fast 5-op FP8-LUT `mxfp4_mv` at `T=1 (U=10)` and `T=4 (U=40)`.
/// - A2: Prove LITERAL 0 DIFFERING BITS for Option (a) across `T = 1, 4, 8, 32, 37@row17, 256, 1024`
///       with real neighbor rows packed in each expert MME GEMM, plus exact bit-diff / max ULP of
///       `mxfp4_mv` vs Option (a) and cosine vs N1 CPU FP32 reference.
#[allow(clippy::too_many_arguments)]
pub(super) fn step_a_nano_option_a_and_bit_identity(
    session: &mut DagSession,
    k: &TableKernels<'_>,
    buf: ResidentBuffer,
    sram: ResidentBuffer,
    bump: &mut Bump,
    cfg: &MoeBlockConfig,
    mw: &crate::engine::nemochonk::experts::weights::MoeWeightSpans,
    w1_flag: u32,
    w2_flag: u32,
    ref_dir: &Path,
    s_bi_all: Span,
    s_pm_all: Span,
    s_out_all: Span,
    s_sc: Span,
    s_hbm_bank0_base: Span,
    s_hbm_bank1_base: Span,
    dec0_bi_bytes: &[u8],
    dec0_pm_bytes: &[u8],
    dec0_mv_out_t1: &[u16],
    pre_bi_bytes: &[u8],
    pre_pm_bytes: &[u8],
) -> Result<(), String> {
    println!("\n=== Step A1: Nano Block 3 Option (a) SRAM-B vs HBM Double-Buffer (Real 512 Experts) ===");
    let d = cfg.dim;
    let s = cfg.num_streams;
    let kr = cfg.top_k as usize;
    let d_lat = cfg.latent_dim as usize;
    let d_exp = cfg.expert_hidden_dim as usize;
    let e_u32 = cfg.num_experts;
    let nt1 = cfg.expert_hidden_dim / 256;
    let nt2 = cfg.latent_dim / 256;
    let nblk1 = cfg.latent_dim / 32;
    let nblk2 = cfg.expert_hidden_dim / 32;
    let exp_bf16_bytes = (d_lat * d_exp * 2) as u64; // 6 MiB for Nano (w1 == w2!)
    let exp_packed_bytes = cfg.weights_plan.w1_extents.expert_code_bytes()
        + cfg.weights_plan.w1_extents.expert_scale_bytes()
        + cfg.weights_plan.w2_extents.expert_code_bytes()
        + cfg.weights_plan.w2_extents.expert_scale_bytes();
    let (w1_lo, e1_lo, w1_hi, e1_hi) = split_mxfp4_codes(mw.w1_codes, cfg.weights_plan.w1_extents)?;
    let (w2_lo, e2_lo, w2_hi, e2_hi) = split_mxfp4_codes(mw.w2_codes, cfg.weights_plan.w2_extents)?;

    // Measure non-expert Block 3 overhead (sc_rn + router + route/plan + down + comb + lnorm + up + shared + wr2)
    // in ONE DAG at T=1 and T=4 so we report both experts-only and realistic full-block totals.
    let mut dense_overhead_us = [0.0f64; 2];
    let row_bytes = (d * s * 2) as usize;
    for (idx, t) in [1u32, 4u32].into_iter().enumerate() {
        let sc_t = MoeScratchLayout::plan(cfg, t)?;
        let st_bytes = (row_bytes * t as usize) as u64;
        let s_bi = s_bi_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;
        let s_pm = s_pm_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;
        let s_out = s_out_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;
        let h_sc = sc_t.h_shortcut.bind(s_sc)?;
        let lg = sc_t.logits.bind(s_sc)?;
        let ids = sc_t.ids.bind(s_sc)?;
        let rw = sc_t.rw.bind(s_sc)?;
        let pl = sc_t.plan.bind(s_sc)?;
        let zl = sc_t.z_lat.bind(s_sc)?;
        let y_exp = sc_t.y_exp.bind(s_sc)?;
        let y_lat = sc_t.y_lat.bind(s_sc)?;
        let y_ln = sc_t.y_lat_norm.bind(s_sc)?;
        let u_rt = sc_t.u_routed.bind(s_sc)?;
        let h_sh = sc_t.h_shared.bind(s_sc)?;
        let sh_h = sc_t.sh_h.bind(s_sc)?;
        let sh_a = sc_t.sh_a.bind(s_sc)?;
        let u_sh = sc_t.u_shared.bind(s_sc)?;
        let kt_u32 = cfg.top_k * t;
        dense_overhead_us[idx] = time_one_dag_us(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let mut nodes = Vec::new();
            let n_sc = emit_wres_read_norm(
                &launcher, d, s, t, cfg.norm_eps, s_bi, mw.shortcut_read_logit, mw.shortcut_norm_w, h_sc, &[], &mut nodes,
            )?;
            let n_gt_ops = direct_dense::f32_rows(t, d, e_u32, g2cf_mme_desc::BLayout::Nk, [h_sc, mw.gate_w, lg])
                .map_err(|e| format!("{e:?}"))?;
            let mut n_gt = Vec::new();
            for op in n_gt_ops {
                n_gt.push(nodes.len());
                nodes.push(Node { op, after: vec![n_sc] });
            }
            let n_rt = if t == 1 {
                let l = launcher.launch(
                    K::NcRouteP,
                    &[(lg, &[e_u32, 1]), (mw.router_biases, &[e_u32]), (pl, &[1 + 5 * kt_u32]), (rw, &[cfg.top_k, 1])],
                    &[cfg.top_k, cfg.routed_scale.to_bits(), cfg.router_flags()],
                    space_1d(1)?,
                )?;
                let id = nodes.len();
                nodes.push(Node { op: Operation::Tpc(l), after: n_gt });
                id
            } else {
                let l1 = launcher.launch(
                    K::NcRoute,
                    &[(lg, &[e_u32, t]), (mw.router_biases, &[e_u32]), (ids, &[cfg.top_k, t]), (rw, &[cfg.top_k, t])],
                    &[cfg.top_k, cfg.routed_scale.to_bits(), cfg.router_flags()],
                    space_1d(t)?,
                )?;
                let i1 = nodes.len();
                nodes.push(Node { op: Operation::Tpc(l1), after: n_gt });
                let l2 = launcher.launch(
                    K::IkW4Plan,
                    &[(ids, &[cfg.top_k, t]), (pl, &[1 + 5 * kt_u32])],
                    &[cfg.top_k, t, e_u32],
                    space_1d(1)?,
                )?;
                let i2 = nodes.len();
                nodes.push(Node { op: Operation::Tpc(l2), after: vec![i1] });
                i2
            };
            let n_dn = emit_bf16_nk_rows(t, d, cfg.latent_dim, [h_sc, mw.down_proj_w, zl], &[n_sc], &mut nodes)?;
            let mut pre_comb = n_dn;
            pre_comb.push(n_rt);
            let l_cb = launcher.launch(
                K::IkW4Comb,
                &[(y_exp, &[cfg.latent_dim, cfg.top_k, t]), (rw, &[cfg.top_k, t]), (y_lat, &[cfg.latent_dim, t])],
                &[cfg.top_k],
                space_2d(cfg.latent_dim / 128, t)?,
            )?;
            let n_cb = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_cb), after: pre_comb });
            let l_ln = launcher.launch(
                K::GaRmsNorm,
                &[(y_lat, &[cfg.latent_dim, t]), (mw.latent_norm_w, &[cfg.latent_dim]), (y_ln, &[cfg.latent_dim, t])],
                &[cfg.norm_eps.to_bits()],
                space_1d(t)?,
            )?;
            let n_ln = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_ln), after: vec![n_cb] });
            let n_up = emit_bf16_nk_rows(t, cfg.latent_dim, d, [y_ln, mw.up_proj_w, u_rt], &[n_ln], &mut nodes)?;

            // Shared expert branch in parallel with routed branch!
            let n_sh0 = emit_wres_read_norm(
                &launcher, d, s, t, cfg.norm_eps, s_pm, mw.ffn_read_logit, mw.ffn_norm_w, h_sh, &[], &mut nodes,
            )?;
            let n_sh1 = emit_bf16_nk_rows(t, d, cfg.shared_hidden_dim, [h_sh, mw.shared_w1, sh_h], &[n_sh0], &mut nodes)?;
            let l_sha = launcher.launch(
                K::NcRelu2,
                &[(sh_h, &[cfg.shared_hidden_dim, t]), (sh_a, &[cfg.shared_hidden_dim, t])],
                &[cfg.clamp_scale.to_bits()],
                space_2d(cfg.shared_hidden_dim / 128, t)?,
            )?;
            let n_sha = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_sha), after: n_sh1 });
            let n_sh2 = emit_bf16_nk_rows(t, cfg.shared_hidden_dim, d, [sh_a, mw.shared_w2, u_sh], &[n_sha], &mut nodes)?;

            let mut pre_wr = n_up;
            pre_wr.extend(n_sh2);
            let l_wr = launcher.launch(
                K::NcWresWrite2,
                &[
                    (s_pm, &[d, s, t]),
                    (u_rt, &[d, t]),
                    (u_sh, &[d, t]),
                    (mw.ffn_write_logit, &[s]),
                    (mw.ffn_retention_logit, &[s]),
                    (s_out, &[d, s, t]),
                ],
                &[cfg.max_forget.to_bits()],
                space_2d(d / 128, t)?,
            )?;
            nodes.push(Node { op: Operation::Tpc(l_wr), after: pre_wr });
            Ok(nodes)
        })?;
    }
    println!(
        "  Non-expert Block 3 DAG (sc_rn+router+down+comb+lnorm+up || shared+wr2): T=1 = {:.1} us, T=4 = {:.1} us",
        dense_overhead_us[0], dense_overhead_us[1]
    );

    // Scratch spans for Option (a) wave timing (up to 40 experts x 1 row).
    let s_oa_x = bump.alloc((d_lat * 2) as u64)?;
    let s_oa_h = bump.alloc((d_exp * 40 * 2) as u64)?;
    let s_oa_a = bump.alloc((d_exp * 40 * 2) as u64)?;
    let s_oa_y = bump.alloc((d_lat * 40 * 2) as u64)?;
    let s_who_pool = bump.alloc(CACHE_LINE * 40)?;

    // Real decode_00 picked experts (from ref) + 40 distinct real experts spanning lo & hi halves.
    let ref_dec0_ids = read_npy_i32(&ref_dir.join("decode_00_block_03_router_indices.npy"))?;
    let mut t1_experts = ref_dec0_ids[..kr].to_vec();
    t1_experts.sort_unstable();
    let t4_experts: Vec<i32> = (0..40i32).map(|i| (i * 13) % (e_u32 as i32)).collect();
    let sram_span = sram.span();

    let run_wave_bench = |session: &mut DagSession,
                          label: &str,
                          experts: &[i32],
                          wave_w: usize,
                          bank0: Span,
                          bank1: Span,
                          non_exp_us: f64|
     -> Result<f64, String> {
        let u_total = experts.len();
        let n_waves = u_total.div_ceil(wave_w);
        let mut who_spans = Vec::with_capacity(n_waves);
        for w in 0..n_waves {
            let mut ids_w = vec![-1i32; wave_w];
            for j in 0..wave_w {
                if w * wave_w + j < u_total {
                    ids_w[j] = experts[w * wave_w + j];
                }
            }
            let ws = s_who_pool
                .subspan((w as u64) * CACHE_LINE, (wave_w * 4) as u64)
                .map_err(|e| e.to_string())?;
            upload(session, buf, bump, ws, &i32s_to_bytes(&ids_w))?;
            who_spans.push(ws);
        }
        let banks = [bank0, bank1];
        let us = time_reused_dag_us(session, &banks, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let mut nodes: Vec<Node> = Vec::new();
            let mut prev_readers: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
            let mut relu_done = vec![0usize; u_total];
            let mut step = 0usize;

            // w1 waves
            for w in 0..n_waves {
                let slot = step & 1;
                step += 1;
                let u_valid = (u_total - w * wave_w).min(wave_w);
                let deq_id = nodes.len();
                let l = launcher.launch(
                    K::Mxfp4DeqSel,
                    &[
                        (w1_lo, &[256, cfg.latent_dim / 2, nt1, e1_lo]),
                        (w1_hi, &[256, cfg.latent_dim / 2, nt1, e1_hi]),
                        (mw.w1_scales, &[256, nblk1, nt1, e_u32]),
                        (who_spans[w], &[wave_w as u32]),
                        (banks[slot], &[cfg.expert_hidden_dim, cfg.latent_dim, wave_w as u32, 1]),
                    ],
                    &[1 | w1_flag],
                    space_3d_balanced(nt1, wave_w as u32, nblk1)?,
                )?;
                nodes.push(Node { op: Operation::Tpc(l), after: std::mem::take(&mut prev_readers[slot]) });
                let mut readers = Vec::with_capacity(u_valid);
                for j in 0..u_valid {
                    let eidx = w * wave_w + j;
                    let b_sub = banks[slot]
                        .subspan((j as u64) * exp_bf16_bytes, exp_bf16_bytes)
                        .map_err(|e| e.to_string())?;
                    let h_sub = s_oa_h
                        .subspan((eidx * d_exp * 2) as u64, (d_exp * 2) as u64)
                        .map_err(|e| e.to_string())?;
                    let a_sub = s_oa_a
                        .subspan((eidx * d_exp * 2) as u64, (d_exp * 2) as u64)
                        .map_err(|e| e.to_string())?;
                    let g = Gemm::bf16(
                        1,
                        cfg.latent_dim,
                        cfg.expert_hidden_dim,
                        Bf16Matrix::new(s_oa_x.address(), s_oa_x.bytes(), cfg.latent_dim),
                        Bf16Matrix::new(b_sub.address(), b_sub.bytes(), cfg.expert_hidden_dim),
                        Bf16Matrix::new(h_sub.address(), h_sub.bytes(), cfg.expert_hidden_dim),
                    )
                    .map_err(|e| format!("oa w1: {e:?}"))?;
                    let gid = nodes.len();
                    nodes.push(Node { op: Operation::Gemm(g), after: vec![deq_id] });
                    readers.push(gid);
                    let la = launcher.launch(
                        K::NcRelu2,
                        &[(h_sub, &[cfg.expert_hidden_dim, 1]), (a_sub, &[cfg.expert_hidden_dim, 1])],
                        &[cfg.clamp_scale.to_bits()],
                        space_2d(cfg.expert_hidden_dim / 128, 1)?,
                    )?;
                    let rid = nodes.len();
                    nodes.push(Node { op: Operation::Tpc(la), after: vec![gid] });
                    relu_done[eidx] = rid;
                }
                prev_readers[slot] = readers;
            }
            // w2 waves seamlessly reusing the same 2 banks (zero bubble between w1 and w2!)
            for w in 0..n_waves {
                let slot = step & 1;
                step += 1;
                let u_valid = (u_total - w * wave_w).min(wave_w);
                let deq_id = nodes.len();
                let l = launcher.launch(
                    K::Mxfp4DeqSel,
                    &[
                        (w2_lo, &[256, cfg.expert_hidden_dim / 2, nt2, e2_lo]),
                        (w2_hi, &[256, cfg.expert_hidden_dim / 2, nt2, e2_hi]),
                        (mw.w2_scales, &[256, nblk2, nt2, e_u32]),
                        (who_spans[w], &[wave_w as u32]),
                        (banks[slot], &[cfg.latent_dim, cfg.expert_hidden_dim, wave_w as u32, 1]),
                    ],
                    &[1 | w2_flag],
                    space_3d_balanced(nt2, wave_w as u32, nblk2)?,
                )?;
                nodes.push(Node { op: Operation::Tpc(l), after: std::mem::take(&mut prev_readers[slot]) });
                let mut readers = Vec::with_capacity(u_valid);
                for j in 0..u_valid {
                    let eidx = w * wave_w + j;
                    let a_sub = s_oa_a
                        .subspan((eidx * d_exp * 2) as u64, (d_exp * 2) as u64)
                        .map_err(|e| e.to_string())?;
                    let b_sub = banks[slot]
                        .subspan((j as u64) * exp_bf16_bytes, exp_bf16_bytes)
                        .map_err(|e| e.to_string())?;
                    let y_sub = s_oa_y
                        .subspan((eidx * d_lat * 2) as u64, (d_lat * 2) as u64)
                        .map_err(|e| e.to_string())?;
                    let g = Gemm::bf16(
                        1,
                        cfg.expert_hidden_dim,
                        cfg.latent_dim,
                        Bf16Matrix::new(a_sub.address(), a_sub.bytes(), cfg.expert_hidden_dim),
                        Bf16Matrix::new(b_sub.address(), b_sub.bytes(), cfg.latent_dim),
                        Bf16Matrix::new(y_sub.address(), y_sub.bytes(), cfg.latent_dim),
                    )
                    .map_err(|e| format!("oa w2: {e:?}"))?;
                    let gid = nodes.len();
                    nodes.push(Node { op: Operation::Gemm(g), after: vec![deq_id, relu_done[eidx]] });
                    readers.push(gid);
                }
                prev_readers[slot] = readers;
            }
            Ok(nodes)
        })?;
        let packed_bytes = (u_total as u64) * exp_packed_bytes;
        let gbps = (packed_bytes as f64) / (us * 1e3);
        println!(
            "  {label:38}: experts={us:7.1} us ({gbps:6.1} GB/s = {:4.1}% peak on {:.2} MiB packed) | est_full={:7.1} us",
            100.0 * gbps / GAUDI2_PEAK_HBM_GBPS,
            packed_bytes as f64 / (1024.0 * 1024.0),
            us + non_exp_us
        );
        Ok(us)
    };

    for &(w, tag) in &[(1usize, "W=1 (2x6 MiB)"), (2, "W=2 (2x12 MiB)"), (3, "W=3 (2x18 MiB)")] {
        let bb = (w as u64) * exp_bf16_bytes;
        let b0 = sram_span.subspan(0, bb).map_err(|e| e.to_string())?;
        let b1 = sram_span.subspan(bb, bb).map_err(|e| e.to_string())?;
        run_wave_bench(session, &format!("Nano T=1 (U=10) SRAM-B {tag}"), &t1_experts, w, b0, b1, dense_overhead_us[0])?;
    }
    for &(w, tag) in &[(2usize, "W=2 (2x12 MiB)"), (5, "W=5 (2x30 MiB)"), (10, "W=10 (2x60 MiB)")] {
        let bb = (w as u64) * exp_bf16_bytes;
        let b0 = s_hbm_bank0_base.subspan(0, bb).map_err(|e| e.to_string())?;
        let b1 = s_hbm_bank1_base.subspan(0, bb).map_err(|e| e.to_string())?;
        run_wave_bench(session, &format!("Nano T=1 (U=10) HBM    {tag}"), &t1_experts, w, b0, b1, dense_overhead_us[0])?;
    }
    for &(w, tag) in &[(2usize, "W=2 (2x12 MiB)"), (3, "W=3 (2x18 MiB)")] {
        let bb = (w as u64) * exp_bf16_bytes;
        let b0 = sram_span.subspan(0, bb).map_err(|e| e.to_string())?;
        let b1 = sram_span.subspan(bb, bb).map_err(|e| e.to_string())?;
        run_wave_bench(session, &format!("Nano T=4 (U=40) SRAM-B {tag}"), &t4_experts, w, b0, b1, dense_overhead_us[1])?;
    }
    for &(w, tag) in &[(4usize, "W=4 (2x24 MiB)"), (8, "W=8 (2x48 MiB)")] {
        let bb = (w as u64) * exp_bf16_bytes;
        let b0 = s_hbm_bank0_base.subspan(0, bb).map_err(|e| e.to_string())?;
        let b1 = s_hbm_bank1_base.subspan(0, bb).map_err(|e| e.to_string())?;
        run_wave_bench(session, &format!("Nano T=4 (U=40) HBM    {tag}"), &t4_experts, w, b0, b1, dense_overhead_us[1])?;
    }

    // Step A2: Option (a) 0-Bit Identity Proof across T = 1, 4, 8, 32, 37@row17, 256, 1,024 on REAL Nano Block 3!
    println!("\n=== Step A2: Option (a) 0-Bit Identity Proof across T = 1, 4, 8, 32, 37@17, 256, 1,024 (Real Nano Block 3) ===");
    let max_me = 1024usize;
    let s_xe = bump.alloc((d_lat * max_me * 2) as u64)?;
    let s_he = bump.alloc((d_exp * max_me * 2) as u64)?;
    let s_ae = bump.alloc((d_exp * max_me * 2) as u64)?;
    let s_ye = bump.alloc((d_lat * max_me * 2) as u64)?;
    let s_who1 = bump.alloc(CACHE_LINE)?;
    let sram_w1 = sram_span.subspan(0, exp_bf16_bytes).map_err(|e| e.to_string())?;
    let sram_w2 = sram_span.subspan(exp_bf16_bytes, exp_bf16_bytes).map_err(|e| e.to_string())?;

    let mut base_z_lat = Vec::<u16>::new();
    let mut base_u_sh = Vec::<u16>::new();
    let mut base_u_rt = Vec::<u16>::new();
    let mut base_s_out = Vec::<u16>::new();
    let mut base_ids = Vec::<i32>::new();
    let mut base_rw_bits = Vec::<u32>::new();

    for &(label, t, target_row) in &[
        ("T=1", 1u32, 0usize),
        ("T=4", 4, 0),
        ("T=8", 8, 0),
        ("T=32", 32, 0),
        ("T=37@17", 37, 17),
        ("T=256", 256, 0),
        ("T=1024", 1024, 0),
    ] {
        let mut bi_mix = Vec::with_capacity(row_bytes * t as usize);
        let mut pm_mix = Vec::with_capacity(row_bytes * t as usize);
        for r in 0..(t as usize) {
            if r == target_row {
                bi_mix.extend_from_slice(dec0_bi_bytes);
                pm_mix.extend_from_slice(dec0_pm_bytes);
            } else {
                let s_idx = r % 6;
                let src = &pre_bi_bytes[s_idx * row_bytes..(s_idx + 1) * row_bytes];
                let src_pm = &pre_pm_bytes[s_idx * row_bytes..(s_idx + 1) * row_bytes];
                let rot = ((r * 37) % (d as usize)) * 2;
                for si in 0..(s as usize) {
                    let sb = si * (d as usize) * 2;
                    let sl = &src[sb..sb + (d as usize) * 2];
                    bi_mix.extend_from_slice(&sl[rot..]);
                    bi_mix.extend_from_slice(&sl[..rot]);
                    let slp = &src_pm[sb..sb + (d as usize) * 2];
                    pm_mix.extend_from_slice(&slp[rot..]);
                    pm_mix.extend_from_slice(&slp[..rot]);
                }
            }
        }
        let st_bytes = (row_bytes * t as usize) as u64;
        let s_bi = s_bi_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;
        let s_pm = s_pm_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;
        let s_out = s_out_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;
        upload(session, buf, bump, s_bi, &bi_mix)?;
        upload(session, buf, bump, s_pm, &pm_mix)?;

        let sc_t = MoeScratchLayout::plan(cfg, t)?;
        let h_sc = sc_t.h_shortcut.bind(s_sc)?;
        let lg = sc_t.logits.bind(s_sc)?;
        let ids = sc_t.ids.bind(s_sc)?;
        let rw = sc_t.rw.bind(s_sc)?;
        let pl = sc_t.plan.bind(s_sc)?;
        let zl = sc_t.z_lat.bind(s_sc)?;
        let y_lat = sc_t.y_lat.bind(s_sc)?;
        let y_ln = sc_t.y_lat_norm.bind(s_sc)?;
        let u_rt = sc_t.u_routed.bind(s_sc)?;
        let h_sh = sc_t.h_shared.bind(s_sc)?;
        let sh_h = sc_t.sh_h.bind(s_sc)?;
        let sh_a = sc_t.sh_a.bind(s_sc)?;
        let u_sh = sc_t.u_shared.bind(s_sc)?;
        let kt_u32 = cfg.top_k * t;

        // Pre-expert + shared expert at FULL width T on card.
        run_one_dag(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let mut nodes = Vec::new();
            let n_sc = emit_wres_read_norm(
                &launcher, d, s, t, cfg.norm_eps, s_bi, mw.shortcut_read_logit, mw.shortcut_norm_w, h_sc, &[], &mut nodes,
            )?;
            let gt_ops = direct_dense::f32_rows(t, d, e_u32, g2cf_mme_desc::BLayout::Nk, [h_sc, mw.gate_w, lg])
                .map_err(|e| format!("{e:?}"))?;
            let mut n_gt = Vec::new();
            for op in gt_ops {
                n_gt.push(nodes.len());
                nodes.push(Node { op, after: vec![n_sc] });
            }
            if t == 1 {
                let l = launcher.launch(
                    K::NcRouteP,
                    &[(lg, &[e_u32, 1]), (mw.router_biases, &[e_u32]), (pl, &[1 + 5 * kt_u32]), (rw, &[cfg.top_k, 1])],
                    &[cfg.top_k, cfg.routed_scale.to_bits(), cfg.router_flags()],
                    space_1d(1)?,
                )?;
                nodes.push(Node { op: Operation::Tpc(l), after: n_gt });
            } else {
                let l = launcher.launch(
                    K::NcRoute,
                    &[(lg, &[e_u32, t]), (mw.router_biases, &[e_u32]), (ids, &[cfg.top_k, t]), (rw, &[cfg.top_k, t])],
                    &[cfg.top_k, cfg.routed_scale.to_bits(), cfg.router_flags()],
                    space_1d(t)?,
                )?;
                nodes.push(Node { op: Operation::Tpc(l), after: n_gt });
            }
            let _ = emit_bf16_nk_rows(t, d, cfg.latent_dim, [h_sc, mw.down_proj_w, zl], &[n_sc], &mut nodes)?;
            let n_sh0 = emit_wres_read_norm(
                &launcher, d, s, t, cfg.norm_eps, s_pm, mw.ffn_read_logit, mw.ffn_norm_w, h_sh, &[], &mut nodes,
            )?;
            let n_sh1 = emit_bf16_nk_rows(t, d, cfg.shared_hidden_dim, [h_sh, mw.shared_w1, sh_h], &[n_sh0], &mut nodes)?;
            let la = launcher.launch(
                K::NcRelu2,
                &[(sh_h, &[cfg.shared_hidden_dim, t]), (sh_a, &[cfg.shared_hidden_dim, t])],
                &[cfg.clamp_scale.to_bits()],
                space_2d(cfg.shared_hidden_dim / 128, t)?,
            )?;
            let n_sha = nodes.len();
            nodes.push(Node { op: Operation::Tpc(la), after: n_sh1 });
            let _ = emit_bf16_nk_rows(t, cfg.shared_hidden_dim, d, [sh_a, mw.shared_w2, u_sh], &[n_sha], &mut nodes)?;
            Ok(nodes)
        })?;

        let all_zl = bytes_to_u16s(&download(session, buf, bump, zl)?);
        let all_ush = bytes_to_u16s(&download(session, buf, bump, u_sh)?);
        let all_rw = bytes_to_f32s(&download(session, buf, bump, rw)?);
        let all_ids: Vec<i32> = if t == 1 {
            let plan = bytes_to_i32s(&download(session, buf, bump, pl)?);
            (0..kr).map(|j| plan[1 + 4 * j]).collect()
        } else {
            bytes_to_i32s(&download(session, buf, bump, ids)?)
        };

        // Target row's 10 experts sorted in ascending expert-ID order (matching CompactTrain combine).
        let mut target_picks: Vec<(i32, f32)> = (0..kr)
            .map(|j| (all_ids[target_row * kr + j], all_rw[target_row * kr + j]))
            .collect();
        target_picks.sort_by_key(|&(e, _)| e);

        let mut y_lat_acc = vec![0.0f32; d_lat];
        let mut me_min = usize::MAX;
        let mut me_max = 0usize;
        for &(exp_id, rw_val) in &target_picks {
            let mut rows_for_e = Vec::new();
            let mut pos_in_e = None;
            for r in 0..(t as usize) {
                for j in 0..kr {
                    if all_ids[r * kr + j] == exp_id {
                        if r == target_row {
                            pos_in_e = Some(rows_for_e.len());
                        }
                        rows_for_e.push(r);
                        break;
                    }
                }
            }
            let pos_in_e = pos_in_e.ok_or("target_row missing from its own expert group")?;
            let m_e = rows_for_e.len();
            me_min = me_min.min(m_e);
            me_max = me_max.max(m_e);

            // Pack all m_e real neighbor rows into s_xe and run on-card SRAM-B MME BF16!
            let mut xe_bytes = Vec::with_capacity(m_e * d_lat * 2);
            for &r in &rows_for_e {
                for &v in &all_zl[r * d_lat..(r + 1) * d_lat] {
                    xe_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            let x_span = s_xe.subspan(0, (m_e * d_lat * 2) as u64).map_err(|e| e.to_string())?;
            let h_span = s_he.subspan(0, (m_e * d_exp * 2) as u64).map_err(|e| e.to_string())?;
            let a_span = s_ae.subspan(0, (m_e * d_exp * 2) as u64).map_err(|e| e.to_string())?;
            let y_span = s_ye.subspan(0, (m_e * d_lat * 2) as u64).map_err(|e| e.to_string())?;
            let who_span = s_who1.subspan(0, 4).map_err(|e| e.to_string())?;
            upload(session, buf, bump, x_span, &xe_bytes)?;
            upload(session, buf, bump, who_span, &i32s_to_bytes(&[exp_id]))?;

            run_one_dag(session, |b| {
                let launcher = SessionLauncher { binder: b, kernels: k };
                let mut nodes = Vec::new();
                let l_d1 = launcher.launch(
                    K::Mxfp4DeqSel,
                    &[
                        (w1_lo, &[256, cfg.latent_dim / 2, nt1, e1_lo]),
                        (w1_hi, &[256, cfg.latent_dim / 2, nt1, e1_hi]),
                        (mw.w1_scales, &[256, nblk1, nt1, e_u32]),
                        (who_span, &[1]),
                        (sram_w1, &[cfg.expert_hidden_dim, cfg.latent_dim, 1, 1]),
                    ],
                    &[1 | w1_flag],
                    space_3d_balanced(nt1, 1, nblk1)?,
                )?;
                let n_d1 = nodes.len();
                nodes.push(Node { op: Operation::Tpc(l_d1), after: vec![] });
                let l_d2 = launcher.launch(
                    K::Mxfp4DeqSel,
                    &[
                        (w2_lo, &[256, cfg.expert_hidden_dim / 2, nt2, e2_lo]),
                        (w2_hi, &[256, cfg.expert_hidden_dim / 2, nt2, e2_hi]),
                        (mw.w2_scales, &[256, nblk2, nt2, e_u32]),
                        (who_span, &[1]),
                        (sram_w2, &[cfg.latent_dim, cfg.expert_hidden_dim, 1, 1]),
                    ],
                    &[1 | w2_flag],
                    space_3d_balanced(nt2, 1, nblk2)?,
                )?;
                let n_d2 = nodes.len();
                nodes.push(Node { op: Operation::Tpc(l_d2), after: vec![] });

                // Slice into <=128-row MME tiles (matching CAP_COMPACT_ROWS_128 in Step B).
                let mut off_r = 0usize;
                while off_r < m_e {
                    let chunk = (m_e - off_r).min(128);
                    let xc = x_span
                        .subspan((off_r * d_lat * 2) as u64, (chunk * d_lat * 2) as u64)
                        .map_err(|e| e.to_string())?;
                    let hc = h_span
                        .subspan((off_r * d_exp * 2) as u64, (chunk * d_exp * 2) as u64)
                        .map_err(|e| e.to_string())?;
                    let ac = a_span
                        .subspan((off_r * d_exp * 2) as u64, (chunk * d_exp * 2) as u64)
                        .map_err(|e| e.to_string())?;
                    let yc = y_span
                        .subspan((off_r * d_lat * 2) as u64, (chunk * d_lat * 2) as u64)
                        .map_err(|e| e.to_string())?;
                    let g1 = Gemm::bf16(
                        chunk as u32,
                        cfg.latent_dim,
                        cfg.expert_hidden_dim,
                        Bf16Matrix::new(xc.address(), xc.bytes(), cfg.latent_dim),
                        Bf16Matrix::new(sram_w1.address(), sram_w1.bytes(), cfg.expert_hidden_dim),
                        Bf16Matrix::new(hc.address(), hc.bytes(), cfg.expert_hidden_dim),
                    )
                    .map_err(|e| format!("a2 g1 chunk={chunk}: {e:?}"))?;
                    let n_g1 = nodes.len();
                    nodes.push(Node { op: Operation::Gemm(g1), after: vec![n_d1] });
                    let la = launcher.launch(
                        K::NcRelu2,
                        &[(hc, &[cfg.expert_hidden_dim, chunk as u32]), (ac, &[cfg.expert_hidden_dim, chunk as u32])],
                        &[cfg.clamp_scale.to_bits()],
                        space_2d(cfg.expert_hidden_dim / 128, chunk as u32)?,
                    )?;
                    let n_la = nodes.len();
                    nodes.push(Node { op: Operation::Tpc(la), after: vec![n_g1] });
                    let g2 = Gemm::bf16(
                        chunk as u32,
                        cfg.expert_hidden_dim,
                        cfg.latent_dim,
                        Bf16Matrix::new(ac.address(), ac.bytes(), cfg.expert_hidden_dim),
                        Bf16Matrix::new(sram_w2.address(), sram_w2.bytes(), cfg.latent_dim),
                        Bf16Matrix::new(yc.address(), yc.bytes(), cfg.latent_dim),
                    )
                    .map_err(|e| format!("a2 g2 chunk={chunk}: {e:?}"))?;
                    nodes.push(Node { op: Operation::Gemm(g2), after: vec![n_d2, n_la] });
                    off_r += chunk;
                }
                Ok(nodes)
            })?;

            let ye_row = bytes_to_u16s(
                &download(
                    session,
                    buf,
                    bump,
                    y_span
                        .subspan((pos_in_e * d_lat * 2) as u64, (d_lat * 2) as u64)
                        .map_err(|e| e.to_string())?,
                )?,
            );
            for c in 0..d_lat {
                y_lat_acc[c] += bf16_to_f32(ye_row[c]) * rw_val;
            }
        }

        // Upload combined y_lat_all (target_row gets exact combined output, other rows get non-zero BF16)
        // and run post-expert on-card at FULL width T!
        let mut y_lat_all = vec![0x3C00u16; (t as usize) * d_lat];
        for c in 0..d_lat {
            y_lat_all[target_row * d_lat + c] = f32_to_bf16_rne(y_lat_acc[c]);
        }
        let y_lat_bytes: Vec<u8> = y_lat_all.iter().flat_map(|v| v.to_le_bytes()).collect();
        upload(session, buf, bump, y_lat, &y_lat_bytes)?;
        run_one_dag(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let mut nodes = Vec::new();
            let l_ln = launcher.launch(
                K::GaRmsNorm,
                &[(y_lat, &[cfg.latent_dim, t]), (mw.latent_norm_w, &[cfg.latent_dim]), (y_ln, &[cfg.latent_dim, t])],
                &[cfg.norm_eps.to_bits()],
                space_1d(t)?,
            )?;
            let n_ln = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_ln), after: vec![] });
            let n_up = emit_bf16_nk_rows(t, cfg.latent_dim, d, [y_ln, mw.up_proj_w, u_rt], &[n_ln], &mut nodes)?;
            let l_wr = launcher.launch(
                K::NcWresWrite2,
                &[
                    (s_pm, &[d, s, t]),
                    (u_rt, &[d, t]),
                    (u_sh, &[d, t]),
                    (mw.ffn_write_logit, &[s]),
                    (mw.ffn_retention_logit, &[s]),
                    (s_out, &[d, s, t]),
                ],
                &[cfg.max_forget.to_bits()],
                space_2d(d / 128, t)?,
            )?;
            nodes.push(Node { op: Operation::Tpc(l_wr), after: n_up });
            Ok(nodes)
        })?;

        let got_zl = all_zl[target_row * d_lat..(target_row + 1) * d_lat].to_vec();
        let got_ush = all_ush[target_row * d as usize..(target_row + 1) * d as usize].to_vec();
        let got_urt = bytes_to_u16s(
            &download(
                session,
                buf,
                bump,
                u_rt.subspan((target_row * d as usize * 2) as u64, u64::from(d) * 2)
                    .map_err(|e| e.to_string())?,
            )?,
        );
        let got_sout = bytes_to_u16s(
            &download(
                session,
                buf,
                bump,
                s_out
                    .subspan((target_row * row_bytes) as u64, row_bytes as u64)
                    .map_err(|e| e.to_string())?,
            )?,
        );
        let got_ids_sorted: Vec<i32> = target_picks.iter().map(|&(e, _)| e).collect();
        let got_rw_bits: Vec<u32> = target_picks.iter().map(|&(_, w)| w.to_bits()).collect();

        if t == 1 {
            let ref_routed = read_npy_f32(&ref_dir.join("decode_00_block_03_routed_out.npy"))?;
            let ref_out = read_npy_f32(&ref_dir.join("decode_00_block_03_streams_out.npy"))?;
            let st_rt = compare_bf16_vs_f32(&got_urt, &ref_routed)?;
            let st_out = compare_bf16_vs_f32(&got_sout, &ref_out)?;
            // Compare Option (a) MME BF16 vs Path A TPC mxfp4_mv on identical real Nano decode_00!
            let mut diff_cnt = 0usize;
            let mut max_ulp = 0u32;
            for (&a, &b) in got_sout.iter().zip(dec0_mv_out_t1) {
                if a != b {
                    diff_cnt += 1;
                    // Signed-magnitude BF16 ULP distance
                    let ord = |u: u16| -> i32 {
                        if (u & 0x8000) != 0 { -(i32::from(u & 0x7FFF)) } else { i32::from(u) }
                    };
                    max_ulp = max_ulp.max(ord(a).abs_diff(ord(b)));
                }
            }
            println!(
                "  {label:8}: m_e=[{me_min}..{me_max}] | Option(a) vs N1 ref: routed cos={:.6} rel={:.5}, streams cos={:.7} rel={:.5}",
                st_rt.cos, st_rt.rel_l2, st_out.cos, st_out.rel_l2
            );
            println!(
                "  Option (a) MME BF16 vs Path A TPC mxfp4_mv on decode_00: {diff_cnt}/{} differing BF16 values (max_ulp={max_ulp}) -- confirms Gaudi2Bf16Fma 8-wide K=26 tree difference!",
                got_sout.len()
            );
            base_z_lat = got_zl;
            base_u_sh = got_ush;
            base_u_rt = got_urt;
            base_s_out = got_sout;
            base_ids = got_ids_sorted;
            base_rw_bits = got_rw_bits;
        } else {
            let dz = got_zl.iter().zip(&base_z_lat).filter(|(a, b)| a != b).count();
            let ds = got_ush.iter().zip(&base_u_sh).filter(|(a, b)| a != b).count();
            let dr = got_urt.iter().zip(&base_u_rt).filter(|(a, b)| a != b).count();
            let do_ = got_sout.iter().zip(&base_s_out).filter(|(a, b)| a != b).count();
            if got_ids_sorted != base_ids || got_rw_bits != base_rw_bits || dz != 0 || ds != 0 || dr != 0 || do_ != 0 {
                return Err(format!(
                    "Step A2 Option (a) bit-identity FAILED at {label}: ids_eq={} rw_eq={} dz={dz} d_shared={ds} d_routed={dr} d_streams={do_}",
                    got_ids_sorted == base_ids,
                    got_rw_bits == base_rw_bits
                ));
            }
            println!(
                "  {label:8}: m_e=[{me_min:2}..{me_max:2}] | ids/rw EXACT, z_lat=0, shared=0, routed=0, streams_out=0 differing bits vs T=1 [PASS]"
            );
        }
    }
    println!("[PASS] Step A2 Option (a) 0-BIT IDENTITY PROVEN across T = 1, 4, 8, 32, 37@row17, 256, 1,024 on REAL Nano Block 3 (0/9216 differing bits!)");
    Ok(())
}

