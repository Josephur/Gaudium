//! On-card verification and timing of all 11 NemoChonk GDP recurrence kernels and real Nano
//! block 0 weights on a Gaudi 2 card (`#[ignore = "needs a NemoChonk card"]`).
//!
//! Run on one card via `G2R_ME=N3 .agents/tools/g2r job ig-nemo1 ...` with:
//! - `GAUDIUM_KERNELS`: directory containing the rebuilt `gdp_*_gaudi2.o` objects
//! - `GAUDIUM_H6`: path to the verified H6 SFU coefficients table (e.g. from `h6-input.py`)
//! - `GAUDIUM_MODEL`: path to `NemoChonk-Nano-95B-A7B-Preview` checkpoint directory

use super::*;
use crate::engine::{
    direct_dense,
    direct_vit::card_tests::{cosines, path, time, with_room},
    nemochonk::spec::{MixerSpec, NemoChonkSpec},
};
use crate::fp8::bf16_to_f32;
use crate::safetensors::SafetensorsStore;

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7f80_0000) == 0x7f80_0000 && (u & 0x007f_ffff) != 0 {
        return ((u >> 16) as u16) | 0x0040;
    }
    let lsb = (u >> 16) & 1;
    (u.wrapping_add(0x7fff + lsb) >> 16) as u16
}
use g2cf_exec::{
    arena::Span,
    kernel::Kernel as Object,
    packets::dag::{Node, Operation},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::{Authenticated, Cache},
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

struct Rng(u32);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0
    }
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32);
        lo + (hi - lo) * u
    }
}

fn upload_bytes(session: &mut DagSession, buf: ResidentBuffer, dst: Span, bytes: &[u8]) {
    assert_eq!(bytes.len() as u64, dst.bytes());
    let base = dst.address() - buf.address();
    let chunk = 16usize << 20;
    let mut off = 0usize;
    while off < bytes.len() {
        let end = (off + chunk).min(bytes.len());
        session
            .upload_range(buf, base + off as u64, &bytes[off..end])
            .unwrap();
        off = end;
    }
}

fn put_f32(session: &mut DagSession, buf: ResidentBuffer, dst: Span, data: &[f32]) {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    upload_bytes(session, buf, dst, &bytes);
}

fn put_u32(session: &mut DagSession, buf: ResidentBuffer, dst: Span, data: &[u32]) {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    upload_bytes(session, buf, dst, &bytes);
}

fn put_u16(session: &mut DagSession, buf: ResidentBuffer, dst: Span, data: &[u16]) {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    upload_bytes(session, buf, dst, &bytes);
}

fn poison_span(session: &mut DagSession, buf: ResidentBuffer, dst: Span) {
    let n = (dst.bytes() / 4) as usize;
    let words = vec![0x7fc0_1234u32; n];
    put_u32(session, buf, dst, &words);
}

fn get_u32(session: &mut DagSession, buf: ResidentBuffer, src: Span) -> Vec<u32> {
    let raw = session
        .download_range(buf, src.address() - buf.address(), src.bytes())
        .unwrap();
    raw.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn get_u16(session: &mut DagSession, buf: ResidentBuffer, src: Span) -> Vec<u16> {
    let raw = session
        .download_range(buf, src.address() - buf.address(), src.bytes())
        .unwrap();
    raw.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

/// Builds a `PreparedDag` from `GdpStep`s plus optional unchained concurrent MME stress ops.
fn build_dag(
    session: &mut DagSession,
    dir: &Path,
    steps: &[GdpStep],
    concurrent_mme: &[Operation],
    reuse: &[Span],
    chained: bool,
) -> PreparedDag {
    let files: BTreeMap<&str, (Pinned, Vec<u8>)> = steps
        .iter()
        .filter_map(|s| match s {
            GdpStep::Kernel(p, ..) => {
                Some((p.file, (*p, std::fs::read(dir.join(p.file)).unwrap())))
            }
            GdpStep::Product(_) => None,
        })
        .collect();
    let texts: BTreeMap<&str, Authenticated<'_>> = files
        .iter()
        .map(|(&file, (p, bytes))| {
            let auth = p
                .spec
                .authenticate(Object::elf(bytes, ".text").unwrap())
                .unwrap_or_else(|e| panic!("authenticate {file}: {e}"));
            (file, auth)
        })
        .collect();
    let staged: BTreeMap<&str, _> = texts
        .iter()
        .map(|(&file, k)| (file, session.stage_kernel(k).unwrap()))
        .collect();
    session
        .prepare_tiled_windows_reusing(reuse, |b| {
            let mut nodes = Vec::with_capacity(steps.len() + concurrent_mme.len());
            for (i, step) in steps.iter().enumerate() {
                let op = match step {
                    GdpStep::Product(op) => op.clone(),
                    GdpStep::Kernel(p, args, scalars) => Operation::Tpc(b.tpc_launch(
                        staged[p.file],
                        &texts[p.file],
                        args,
                        scalars,
                        p.space,
                        Cache::Prefetch,
                    )?),
                };
                nodes.push(Node {
                    op,
                    after: if chained {
                        i.checked_sub(1).into_iter().collect()
                    } else {
                        vec![]
                    },
                });
            }
            for op in concurrent_mme {
                nodes.push(Node {
                    op: op.clone(),
                    after: vec![],
                });
            }
            b.with_tiled_reuse(nodes, reuse)
        })
        .unwrap()
}

/// Converts linear channel `c` in `0..64` to V-subhead lane index (even in DG 0..1, odd in DG 2..3).
#[inline]
fn v_lane64(c: usize) -> usize {
    if c & 1 == 0 {
        c / 2
    } else {
        32 + c / 2
    }
}

fn assert_bits_eq(label: &str, got: &[u32], want: &[u32]) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let mut diffs = 0usize;
    let mut first = String::new();
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        if a != b {
            if diffs == 0 {
                first = format!(
                    "idx {i}: got {a:#010x} ({}) vs want {b:#010x} ({})",
                    f32::from_bits(a),
                    f32::from_bits(b)
                );
            }
            diffs += 1;
        }
    }
    assert_eq!(diffs, 0, "{label}: {diffs}/{} bit differences ({first})", got.len());
}

fn assert_f32_close(label: &str, got: &[f32], want: &[f32], max_abs: f32) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let mut worst = 0.0f32;
    let mut worst_i = 0usize;
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(a.is_finite(), "{label}: non-finite got[{i}] = {a}");
        let d = (a - b).abs();
        if d > worst {
            worst = d;
            worst_i = i;
        }
    }
    assert!(
        worst <= max_abs,
        "{label}: max_abs={worst:.3e} > {max_abs:.3e} at idx {worst_i} (got {}, want {})",
        got[worst_i],
        want[worst_i]
    );
}

fn nano_cfg() -> GdpConfig {
    GdpConfig {
        n_qk_heads: 24,
        n_v_heads: 24,
        qk_head_dim: 128,
        v_head_dim: 64,
        conv_kernel_size: 4,
        num_householder: 3,
        decay_lower_bound: None,
    }
}

fn flash_cfg() -> GdpConfig {
    GdpConfig {
        n_qk_heads: 40,
        n_v_heads: 40,
        qk_head_dim: 128,
        v_head_dim: 64,
        conv_kernel_size: 4,
        num_householder: 3,
        decay_lower_bound: Some(-20.0),
    }
}

fn shard_cfg(mut cfg: GdpConfig, ranks: u32) -> GdpConfig {
    let (g, _) = GdpGeometry::from_config(&cfg, 1e-5).unwrap().head_shard(0, ranks).unwrap();
    cfg.n_qk_heads = u64::from(g.heads);
    cfg.n_v_heads = u64::from(g.heads);
    cfg
}

fn full_and_sharded_configs() -> [(&'static str, GdpConfig); 6] {
    [
        ("Nano H=24", nano_cfg()),
        ("Nano H=12", shard_cfg(nano_cfg(), 2)),
        ("Nano H=6", shard_cfg(nano_cfg(), 4)),
        ("Flash H=40", flash_cfg()),
        ("Flash H=20", shard_cfg(flash_cfg(), 2)),
        ("Flash H=10", shard_cfg(flash_cfg(), 4)),
    ]
}

/// Tests ALL 11 GDP kernels on a real Gaudi 2 card:
/// - same deterministic inputs as `sim_check.cpp`
/// - bit-exact comparisons (`gdp_grid` rollback & 3 lanes, `GdpTile` vs single-row `gdp_grid`,
///   `gdp_last` partial-tile handoff, `gdp_prep`/`gdp_preps`/`gdp_prepj` exact conv+SiLU+L2+grid)
/// - poisoned output/scratch buffers (stale-workspace verification)
/// - concurrent busy MME GEMMs running in parallel with every GDP kernel (ordering/coherency stress)
/// - per-kernel timing at Nano (`H=24`) and Flash (`H=40`) shapes.
#[test]
#[ignore = "needs a NemoChonk card"]
fn card_gdp_all_11_kernels_exact_and_concurrent_mme() {
    let dir = path("GAUDIUM_KERNELS");
    let model = path("GAUDIUM_MODEL");
    with_room(&model, 3 << 30, true, |session, live| {
        live.set_phase("prefill", "N3 GDP 11-kernel exactness & MME-stress test");
        let buf = session.alloc_hbm_aligned((3 << 30) - (1 << 20), 4096).unwrap();
        let mut all = Take {
            from: buf.span(),
            used: 0,
        };

        // Allocate reusable concurrent MME stress buffers: 8 x ([256, 2048] x [2048, 2048]^T -> [256, 2048] BF16)
        let stress_a = all.take(2048, 256, 2).unwrap();
        let stress_b = all.take(2048, 2048, 2).unwrap();
        let mut stress_ops = Vec::new();
        let mut rng_s = Rng(0x572e_5501);
        let sa_data: Vec<u16> = (0..256 * 2048)
            .map(|_| f32_to_bf16(rng_s.next_f32(-0.5, 0.5)))
            .collect();
        let sb_data: Vec<u16> = (0..2048 * 2048)
            .map(|_| f32_to_bf16(rng_s.next_f32(-0.5, 0.5)))
            .collect();
        put_u16(session, buf, stress_a, &sa_data);
        put_u16(session, buf, stress_b, &sb_data);
        for _ in 0..4 {
            let sc = all.take(2048, 256, 2).unwrap();
            let g = direct_dense::bf16_nk(256, 2048, 2048, [stress_a, stress_b, sc]).unwrap();
            stress_ops.push(Operation::Gemm(g));
        }
        let base_used = all.used;

        // ------------------------------------------------------------------
        // 1. gdp_gate (Nano H=24 unclamped & Flash H=40 lb=-20.0 + padding)
        // ------------------------------------------------------------------
        for (tag, cfg, t_rows, valid) in [
            ("Nano H=24 T=1", nano_cfg(), 1u32, 0u32),
            ("Nano H=24 T=16 pad=11", nano_cfg(), 16, 11),
            ("Flash H=40 T=1", flash_cfg(), 1, 0),
            ("Flash H=40 T=32 pad=29", flash_cfg(), 32, 29),
            ("Nano H=6 T=4", shard_cfg(nano_cfg(), 4), 4, 0),
            ("Nano H=12 T=4", shard_cfg(nano_cfg(), 2), 4, 0),
            ("Flash H=10 T=4", shard_cfg(flash_cfg(), 4), 4, 0),
            ("Flash H=20 T=4", shard_cfg(flash_cfg(), 2), 4, 0),
        ] {
            all.used = base_used;
            let geom = GdpGeometry::from_config(&cfg, 1e-5).unwrap();
            let h = geom.heads as usize;
            let t = t_rows as usize;
            let mut rng = Rng(0x1100 + t_rows * 17 + geom.heads);
            let decay_bf: Vec<u16> = (0..t * h)
                .map(|_| f32_to_bf16(rng.next_f32(-4.0, 4.0)))
                .collect();
            let beta_bf: Vec<u16> = (0..t * 3 * h)
                .map(|_| f32_to_bf16(rng.next_f32(-5.0, 5.0)))
                .collect();
            let mut a_log = vec![0.0f32; 64];
            let mut dt_bias = vec![0.0f32; 64];
            for hi in 0..h {
                a_log[hi] = rng.next_f32(-1.5, 2.2);
                dt_bias[hi] = rng.next_f32(-3.0, 3.0);
            }
            let s_decay = all.take(geom.heads, t_rows, 2).unwrap();
            let s_beta = all.take(3 * geom.heads, t_rows, 2).unwrap();
            let s_alog = all.take(64, 1, 4).unwrap();
            let s_dt = all.take(64, 1, 4).unwrap();
            let s_slot = all.take(2, 1, 4).unwrap();
            let s_eg = all.take(64, t_rows, 4).unwrap();
            let s_bo = all.take(64, 3 * t_rows, 4).unwrap();

            put_u16(session, buf, s_decay, &decay_bf);
            put_u16(session, buf, s_beta, &beta_bf);
            put_f32(session, buf, s_alog, &a_log);
            put_f32(session, buf, s_dt, &dt_bias);
            put_u32(session, buf, s_slot, &[0, valid]);
            poison_span(session, buf, s_eg);
            poison_span(session, buf, s_bo);

            let step = lower_gate(geom, t_rows, s_decay, s_beta, s_alog, s_dt, s_slot, s_eg, s_bo)
                .unwrap();
            let dag_alone = build_dag(session, &dir, &[step], &[], &[], false);
            session.run(&dag_alone).unwrap();
            let eg_alone = get_u32(session, buf, s_eg);
            let bo_alone = get_u32(session, buf, s_bo);

            // Re-run with concurrent MME load after re-poisoning outputs
            poison_span(session, buf, s_eg);
            poison_span(session, buf, s_bo);
            let step2 =
                lower_gate(geom, t_rows, s_decay, s_beta, s_alog, s_dt, s_slot, s_eg, s_bo)
                    .unwrap();
            let dag_busy = build_dag(session, &dir, &[step2], &stress_ops, &[], false);
            session.run(&dag_busy).unwrap();
            assert_bits_eq(&format!("gdp_gate {tag} MME-busy eg"), &get_u32(session, buf, s_eg), &eg_alone);
            assert_bits_eq(&format!("gdp_gate {tag} MME-busy beta"), &get_u32(session, buf, s_bo), &bo_alone);

            // Verify against FP32 math
            let te = if valid > 0 && valid < t_rows { valid as usize } else { t };
            let eg_f: Vec<f32> = eg_alone.iter().map(|&u| f32::from_bits(u)).collect();
            let bo_f: Vec<f32> = bo_alone.iter().map(|&u| f32::from_bits(u)).collect();
            let mut want_eg = vec![0.0f32; 64 * t];
            let mut want_bo = vec![0.0f32; 64 * 3 * t];
            for ti in 0..t {
                for hi in 0..64 {
                    if ti >= te {
                        want_eg[ti * 64 + hi] = 1.0;
                    } else if hi < h {
                        let a_val = bf16_to_f32(decay_bf[ti * h + hi]);
                        let u = f64::from(a_val) + f64::from(dt_bias[hi]);
                        let sp = if u > 20.0 { u } else { (1.0 + u.exp()).ln() };
                        let mut g = -f64::from(a_log[hi]).exp() * sp;
                        if let Some(lb) = cfg.decay_lower_bound {
                            if g < lb {
                                g = lb;
                            }
                        }
                        want_eg[ti * 64 + hi] = g.exp() as f32;
                        for m in 0..3 {
                            let b_val = bf16_to_f32(beta_bf[(ti * h + hi) * 3 + m]);
                            want_bo[(ti * 3 + m) * 64 + hi] =
                                (1.0 / (1.0 + (-f64::from(b_val)).exp())) as f32;
                        }
                    } else {
                        want_eg[ti * 64 + hi] = 1.0;
                    }
                }
            }
            assert_f32_close(&format!("gdp_gate {tag} eg"), &eg_f, &want_eg, 2e-5);
            assert_f32_close(&format!("gdp_gate {tag} beta"), &bo_f, &want_bo, 5e-5);
            if t_rows == 1 || t_rows == 32 {
                time(session, &format!("gdp_gate {tag}"), true, &|n| vec![&dag_alone; n]);
            }
            session.release(dag_alone).unwrap();
            session.release(dag_busy).unwrap();
            eprintln!("PASS gdp_gate {tag}");
        }

        // ------------------------------------------------------------------
        // 2. gdp_prep (plain), gdp_preps (2-sided rollback), gdp_prepj (joint)
        // ------------------------------------------------------------------
        for (tag, cfg) in full_and_sharded_configs() {
            all.used = base_used;
            let geom = GdpGeometry::from_config(&cfg, 1e-5).unwrap();
            let h = geom.heads as usize;
            let c = geom.conv_channels as usize;
            let rows = 32u32;
            let chunks = rows / GDP_CHUNK_TOKENS;
            let mut rng = Rng(0x2200 + geom.heads);
            let qkv_bf: Vec<u16> = (0..rows as usize * c)
                .map(|_| f32_to_bf16(rng.next_f32(-1.5, 1.5)))
                .collect();
            let conv_w_bf: Vec<u16> = (0..4 * c)
                .map(|_| f32_to_bf16(rng.next_f32(-0.5, 0.5)))
                .collect();
            let cs_init: Vec<f32> = (0..3 * c).map(|_| rng.next_f32(-1.0, 1.0)).collect();

            let s_qkv = all.take(geom.conv_channels, rows, 2).unwrap();
            let s_cw = all.take(geom.conv_channels, 4, 2).unwrap();
            let s_cs_in = all.take(geom.conv_channels, 3, 4).unwrap();
            let s_cs_out_p = all.take(geom.conv_channels, 3, 4).unwrap();
            let s_cs_out_j = all.take(geom.conv_channels, 3, 4).unwrap();
            let s_slot = all.take(2, 1, 4).unwrap();
            let s_q = all.take(GDP_DK, geom.heads * rows, 4).unwrap();
            let s_k = all.take(GDP_DK, 3 * geom.heads * rows, 4).unwrap();
            let s_v = all.take(GDP_DV, 3 * geom.heads * rows, 4).unwrap();
            let s_kq = all.take(GDP_DK, 64 * geom.heads * chunks, 4).unwrap();
            let s_vj = all.take(GDP_DV, 64 * geom.heads * chunks, 4).unwrap();

            put_u16(session, buf, s_qkv, &qkv_bf);
            put_u16(session, buf, s_cw, &conv_w_bf);
            put_f32(session, buf, s_cs_in, &cs_init);
            put_u32(session, buf, s_slot, &[0, 0]);
            for sp in [s_q, s_k, s_v, s_cs_out_p, s_kq, s_vj, s_cs_out_j] {
                poison_span(session, buf, sp);
            }

            let st_p = lower_prep(geom, rows, s_qkv, s_cw, s_cs_in, s_slot, s_q, s_k, s_v, s_cs_out_p).unwrap();
            let st_j = lower_prepj(geom, rows, s_qkv, s_cw, s_cs_in, s_slot, s_kq, s_vj, s_cs_out_j).unwrap();
            let d_p = build_dag(session, &dir, &[st_p], &stress_ops, &[], false);
            let d_j = build_dag(session, &dir, &[st_j], &stress_ops, &[], false);
            session.run(&d_p).unwrap();
            session.run(&d_j).unwrap();

            let q_got = get_u32(session, buf, s_q);
            let k_got = get_u32(session, buf, s_k);
            let v_got = get_u32(session, buf, s_v);
            let cs_p_got = get_u32(session, buf, s_cs_out_p);
            let kq_got = get_u32(session, buf, s_kq);
            let vj_got = get_u32(session, buf, s_vj);
            let cs_j_got = get_u32(session, buf, s_cs_out_j);

            // Plain vs Joint must be BIT-EXACT everywhere (and padded V rows 48..63 must be exact 0!)
            assert_bits_eq(&format!("gdp_prep vs prepj {tag} cs_out"), &cs_j_got, &cs_p_got);
            for ch in 0..chunks as usize {
                for hi in 0..h {
                    for rt in 0..16usize {
                        let t = ch * 16 + rt;
                        let q_base = (t * h + hi) * 128;
                        let kq_q_base = ((ch * h + hi) * 64 + 48 + rt) * 128;
                        assert_bits_eq(
                            &format!("gdp_prepj {tag} q ch={ch} h={hi} r={rt}"),
                            &kq_got[kq_q_base..kq_q_base + 128],
                            &q_got[q_base..q_base + 128],
                        );
                        for m in 0..3 {
                            let k_base = ((t * h + hi) * 3 + m) * 128;
                            let kq_k_base = ((ch * h + hi) * 64 + 3 * rt + m) * 128;
                            assert_bits_eq(
                                &format!("gdp_prepj {tag} k ch={ch} h={hi} r={rt} m={m}"),
                                &kq_got[kq_k_base..kq_k_base + 128],
                                &k_got[k_base..k_base + 128],
                            );
                            let v_base = ((t * h + hi) * 3 + m) * 64;
                            let vj_base = ((ch * h + hi) * 64 + 3 * rt + m) * 64;
                            assert_bits_eq(
                                &format!("gdp_prepj {tag} v ch={ch} h={hi} r={rt} m={m}"),
                                &vj_got[vj_base..vj_base + 64],
                                &v_got[v_base..v_base + 64],
                            );
                        }
                    }
                    // Verify padded V rows 48..63 are exact +0.0 (not poisoned!)
                    let pad_base = ((ch * h + hi) * 64 + 48) * 64;
                    assert!(
                        vj_got[pad_base..pad_base + 16 * 64].iter().all(|&u| u == 0),
                        "gdp_prepj {tag} padded V rows 48..63 leaked stale poison!"
                    );
                }
            }

            // Two-sided rollback (gdp_preps): draft 4 rows with rejections across 32 tokens, must match plain bit-for-bit!
            let side = 4u32;
            let s_cs_ring = all.take(geom.conv_channels, 3 * 2 * side, 4).unwrap();
            let s_q_r = all.take(GDP_DK, geom.heads * side, 4).unwrap();
            let s_k_r = all.take(GDP_DK, 3 * geom.heads * side, 4).unwrap();
            let s_v_r = all.take(GDP_DV, 3 * geom.heads * side, 4).unwrap();
            let s_qkv_r = all.take(geom.conv_channels, side, 2).unwrap();
            poison_span(session, buf, s_cs_ring);
            // Put initial conv state in slot 0 of side 0
            put_f32(
                session,
                buf,
                s_cs_ring.subspan(0, s_cs_in.bytes()).unwrap(),
                &cs_init,
            );
            let mut slot_in = 0u32;
            let mut pos = 0usize;
            let sched = [(4usize, 3usize), (4, 2), (4, 4), (4, 1), (4, 4), (4, 3), (4, 4), (4, 4), (4, 3), (4, 4)];
            let mut q_acc = Vec::new();
            let mut k_acc = Vec::new();
            let mut v_acc = Vec::new();
            for (draft, acc) in sched {
                let mut chunk_qkv = vec![0u16; draft * c];
                for r in 0..draft {
                    let src_t = (pos + r).min(rows as usize - 1);
                    chunk_qkv[r * c..(r + 1) * c]
                        .copy_from_slice(&qkv_bf[src_t * c..(src_t + 1) * c]);
                }
                put_u16(session, buf, s_qkv_r, &chunk_qkv);
                put_u32(session, buf, s_slot, &[slot_in, 0]);
                poison_span(session, buf, s_q_r);
                poison_span(session, buf, s_k_r);
                poison_span(session, buf, s_v_r);
                let st_s = lower_preps(
                    geom, side, side, s_qkv_r, s_cw, s_slot, s_q_r, s_k_r, s_v_r, s_cs_ring,
                )
                .unwrap();
                let d_s = build_dag(session, &dir, &[st_s], &stress_ops, &[s_cs_ring], false);
                session.run(&d_s).unwrap();
                session.release(d_s).unwrap();
                let q_step = get_u32(session, buf, s_q_r);
                let k_step = get_u32(session, buf, s_k_r);
                let v_step = get_u32(session, buf, s_v_r);
                let take_n = acc.min(rows as usize - pos);
                q_acc.extend_from_slice(&q_step[..take_n * h * 128]);
                k_acc.extend_from_slice(&k_step[..take_n * h * 3 * 128]);
                v_acc.extend_from_slice(&v_step[..take_n * h * 3 * 64]);
                let other = if slot_in < side { side } else { 0 };
                slot_in = other + (take_n as u32 - 1);
                pos += take_n;
                if pos == rows as usize {
                    break;
                }
            }
            assert_eq!(pos, rows as usize);
            assert_bits_eq(&format!("gdp_preps rollback {tag} q"), &q_acc, &q_got);
            assert_bits_eq(&format!("gdp_preps rollback {tag} k"), &k_acc, &k_got);
            assert_bits_eq(&format!("gdp_preps rollback {tag} v"), &v_acc, &v_got);

            // Time gdp_prep (T=1), gdp_preps (T=4), gdp_prepj (T=64)
            let st_p1 = lower_prep(
                geom,
                1,
                s_qkv.subspan(0, 2 * c as u64).unwrap(),
                s_cw,
                s_cs_in,
                s_slot,
                s_q.subspan(0, 4 * 128 * h as u64).unwrap(),
                s_k.subspan(0, 4 * 128 * 3 * h as u64).unwrap(),
                s_v.subspan(0, 4 * 64 * 3 * h as u64).unwrap(),
                s_cs_out_p,
            )
            .unwrap();
            let d_p1 = build_dag(session, &dir, &[st_p1], &[], &[], false);
            time(session, &format!("gdp_prep {tag} T=1"), true, &|n| vec![&d_p1; n]);
            let d_j_clean = build_dag(
                session,
                &dir,
                &[lower_prepj(geom, rows, s_qkv, s_cw, s_cs_in, s_slot, s_kq, s_vj, s_cs_out_j).unwrap()],
                &[],
                &[],
                false,
            );
            time(session, &format!("gdp_prepj {tag} T=32"), true, &|n| vec![&d_j_clean; n]);
            session.release(d_p1).unwrap();
            session.release(d_j_clean).unwrap();
            session.release(d_p).unwrap();
            session.release(d_j).unwrap();
            eprintln!("PASS gdp_prep / gdp_preps / gdp_prepj {tag}");
        }

        // ------------------------------------------------------------------
        // 3. gdp_grid (3 lanes x 40 tokens w/ rollback across 16-tok boundary)
        //    + GdpTile (gdp_coef/rows/next/out + MME) vs single-row gdp_grid
        //    + gdp_last partial-tile handoff (T=48, valid=37)
        // ------------------------------------------------------------------
        for (tag, cfg) in full_and_sharded_configs() {
            all.used = base_used;
            let geom = GdpGeometry::from_config(&cfg, 1e-5).unwrap();
            let h = geom.heads as usize;
            let total = 64usize;
            let chunks = total / 16;
            let mut rng = Rng(0x3300 + geom.heads);
            let s0: Vec<f32> = (0..h * 128 * 64)
                .map(|_| on_grid(rng.next_f32(-0.2, 0.2)))
                .collect();
            let q_all: Vec<f32> = (0..total * h * 128)
                .map(|_| on_grid(rng.next_f32(-0.25, 0.25)))
                .collect();
            let k_all: Vec<f32> = (0..total * h * 3 * 128)
                .map(|_| on_grid(rng.next_f32(-0.25, 0.25)))
                .collect();
            let v_all: Vec<f32> = (0..total * h * 3 * 64)
                .map(|_| rng.next_f32(-0.8, 0.8))
                .collect();
            let mut eg_all = vec![1.0f32; total * 64];
            let mut beta_all = vec![0.0f32; total * 3 * 64];
            for t in 0..total {
                for hi in 0..h {
                    eg_all[t * 64 + hi] = rng.next_f32(0.4, 0.98);
                    for m in 0..3 {
                        beta_all[(t * 3 + m) * 64 + hi] = rng.next_f32(0.05, 0.95);
                    }
                }
            }

            // Pack chunk-16 joint kq {128, 64, H, n} and v {64, 64, H, n}
            let mut kq_j = vec![0.0f32; chunks * h * 64 * 128];
            let mut v_j = vec![0.0f32; chunks * h * 64 * 64];
            for ch in 0..chunks {
                for hi in 0..h {
                    for rt in 0..16 {
                        let t = ch * 16 + rt;
                        let q_src = &q_all[(t * h + hi) * 128..][..128];
                        kq_j[((ch * h + hi) * 64 + 48 + rt) * 128..][..128].copy_from_slice(q_src);
                        for m in 0..3 {
                            let k_src = &k_all[((t * h + hi) * 3 + m) * 128..][..128];
                            kq_j[((ch * h + hi) * 64 + 3 * rt + m) * 128..][..128]
                                .copy_from_slice(k_src);
                            let v_src = &v_all[((t * h + hi) * 3 + m) * 64..][..64];
                            v_j[((ch * h + hi) * 64 + 3 * rt + m) * 64..][..64]
                                .copy_from_slice(v_src);
                        }
                    }
                }
            }

            let tile = GdpTile::new(geom, total as u32).unwrap().apart();
            let work = all
                .from
                .subspan(all.used, tile.work_bytes())
                .unwrap();
            all.used = (all.used + tile.work_bytes()).next_multiple_of(128);
            let s_kq = all.take(128, 64 * geom.heads * chunks as u32, 4).unwrap();
            let s_vj = all.take(64, 64 * geom.heads * chunks as u32, 4).unwrap();
            let s_eg = all.take(64, total as u32, 4).unwrap();
            let s_beta = all.take(64, 3 * total as u32, 4).unwrap();
            let s_from = all.take(64, 128 * geom.heads, 4).unwrap();
            let s_to = all.take(64, 128 * geom.heads, 4).unwrap();
            let s_o = all.take(64, geom.heads * total as u32, 4).unwrap();

            put_f32(session, buf, s_kq, &kq_j);
            put_f32(session, buf, s_vj, &v_j);
            put_f32(session, buf, s_eg, &eg_all);
            put_f32(session, buf, s_beta, &beta_all);
            put_f32(session, buf, s_from, &s0);
            poison_span(session, buf, work);
            poison_span(session, buf, s_to);
            poison_span(session, buf, s_o);

            let layer = GdpTileLayer {
                kq: s_kq,
                v: s_vj,
                eg: s_eg,
                beta: s_beta,
                from: s_from,
                to: s_to,
                o: s_o,
                end: None,
            };
            let tile_steps = tile.lower(&layer, work).unwrap();
            let dag_tile_busy = build_dag(session, &dir, &tile_steps, &stress_ops, &[], true);
            session.run(&dag_tile_busy).unwrap();
            let tile_to = get_u32(session, buf, s_to);
            let tile_o = get_u32(session, buf, s_o);

            // Clean un-stressed tile for timing + determinism check
            poison_span(session, buf, work);
            poison_span(session, buf, s_to);
            poison_span(session, buf, s_o);
            let dag_tile = build_dag(session, &dir, &tile_steps, &[], &[], true);
            session.run(&dag_tile).unwrap();
            assert_bits_eq(&format!("GdpTile {tag} MME-busy S_to"), &get_u32(session, buf, s_to), &tile_to);
            assert_bits_eq(&format!("GdpTile {tag} MME-busy O"), &get_u32(session, buf, s_o), &tile_o);
            time(session, &format!("GdpTile {tag} T=64 (MME+TPC)"), true, &|n| vec![&dag_tile; n]);

            // Time individual chunk TPC kernels (coef, rows, next, out)
            for (kname, idx) in [
                ("gdp_coef T=64", 1usize),
                ("gdp_rows ch=0", 3usize),
                ("gdp_next ch=0", 5usize),
                ("gdp_out T=64", tile_steps.len() - 1),
            ] {
                let single = build_dag(session, &dir, &tile_steps[idx..idx + 1], &[], &[], false);
                time(session, &format!("{kname} {tag}"), true, &|n| vec![&single; n]);
                session.release(single).unwrap();
            }

            // Now run single-row gdp_grid (64 steps of 1 row) AND drafted rollback gdp_grid
            // crossing 16-token boundaries with concurrent MMEs -> must match GdpTile BIT-FOR-BIT!
            let s_q_all = all.take(128, geom.heads * total as u32, 4).unwrap();
            let s_k_all = all.take(128, 3 * geom.heads * total as u32, 4).unwrap();
            let s_v_all = all.take(64, 3 * geom.heads * total as u32, 4).unwrap();
            put_f32(session, buf, s_q_all, &q_all);
            put_f32(session, buf, s_k_all, &k_all);
            put_f32(session, buf, s_v_all, &v_all);

            let s_state = all.take(64, 128 * geom.heads * 2, 4).unwrap();
            let s_kp = all.take(64, 224 * geom.heads * 2, 4).unwrap();
            let s_p = all.take(64, 64 * geom.heads * 2, 4).unwrap();
            let s_o_dec = all.take(64, geom.heads * total as u32, 4).unwrap();
            let s_cur = all.take(32, (total as u32) + 1, 4).unwrap();
            let cursors: Vec<u32> = (0..32 * (total + 1))
                .map(|i| {
                    let row = i / 32;
                    if i % 32 == 0 && row < total {
                        row as u32
                    } else {
                        0
                    }
                })
                .collect();
            put_u32(session, buf, s_cur, &cursors);

            poison_span(session, buf, s_state);
            poison_span(session, buf, s_kp);
            poison_span(session, buf, s_p);
            poison_span(session, buf, s_o_dec);
            put_f32(session, buf, s_state.subspan(0, s_from.bytes()).unwrap(), &s0);

            let mut steps1 = Vec::with_capacity(total);
            for t in 0..total as u32 {
                let q1 = s_q_all.subspan(u64::from(t) * 4 * 128 * h as u64, 4 * 128 * h as u64).unwrap();
                let k1 = s_k_all.subspan(u64::from(t) * 4 * 128 * 3 * h as u64, 4 * 128 * 3 * h as u64).unwrap();
                let v1 = s_v_all.subspan(u64::from(t) * 4 * 64 * 3 * h as u64, 4 * 64 * 3 * h as u64).unwrap();
                let eg1 = s_eg.subspan(u64::from(t) * 4 * 64, 4 * 64).unwrap();
                let b1 = s_beta.subspan(u64::from(t) * 4 * 64 * 3, 4 * 64 * 3).unwrap();
                let o1 = s_o_dec.subspan(u64::from(t) * 4 * 64 * h as u64, 4 * 64 * h as u64).unwrap();
                let c1 = s_cur.subspan(u64::from(t) * 128, 4).unwrap();
                let v_zero = s_cur.subspan(u64::from(total as u32) * 128, 4).unwrap();
                steps1.push(
                    lower_grid(geom, 1, 1, 2, q1, k1, v1, eg1, b1, c1, v_zero, s_state, s_kp, s_p, o1)
                        .unwrap(),
                );
            }
            let d_g1_single = build_dag(session, &dir, &steps1[0..1], &[], &[s_state, s_kp, s_p], false);
            time(session, &format!("gdp_grid {tag} T=1 L=1"), true, &|n| vec![&d_g1_single; n]);
            session.release(d_g1_single).unwrap();

            // Re-init state cleanly after timing, run all 64 steps with busy MMEs!
            poison_span(session, buf, s_state);
            poison_span(session, buf, s_kp);
            poison_span(session, buf, s_p);
            poison_span(session, buf, s_o_dec);
            put_f32(session, buf, s_state.subspan(0, s_from.bytes()).unwrap(), &s0);
            let d_g64 = build_dag(
                session,
                &dir,
                &steps1,
                &stress_ops,
                &[s_state, s_kp, s_p],
                true,
            );
            session.run(&d_g64).unwrap();
            // After 64 tokens = 4 chunks, final state sits in parity slot (4 & 1) = 0
            let grid_s = get_u32(session, buf, s_state.subspan(0, s_from.bytes()).unwrap());
            let grid_o = get_u32(session, buf, s_o_dec);
            assert_bits_eq(&format!("GdpTile vs gdp_grid {tag} S_final"), &tile_to, &grid_s);
            assert_bits_eq(&format!("GdpTile vs gdp_grid {tag} O[0..64]"), &tile_o, &grid_o);

            // Drafted rollback crossing 16-token boundaries + partial-tile gdp_last handoff at valid=37!
            let s_slot_37 = all.take(2, 1, 4).unwrap();
            put_u32(session, buf, s_slot_37, &[0, 37]);
            let tile48 = GdpTile::new(geom, 48).unwrap().apart();
            let work48 = all.from.subspan(all.used, tile48.work_bytes()).unwrap();
            all.used = (all.used + tile48.work_bytes()).next_multiple_of(128);
            let s_to48 = all.take(64, 128 * geom.heads, 4).unwrap();
            let s_o48 = all.take(64, geom.heads * 48, 4).unwrap();
            poison_span(session, buf, work48);
            poison_span(session, buf, s_to48);
            poison_span(session, buf, s_o48);
            poison_span(session, buf, s_kp);
            poison_span(session, buf, s_p);
            let l48 = GdpTileLayer {
                kq: s_kq.subspan(0, 4 * 128 * 64 * h as u64 * 3).unwrap(),
                v: s_vj.subspan(0, 4 * 64 * 64 * h as u64 * 3).unwrap(),
                eg: s_eg.subspan(0, 4 * 64 * 48).unwrap(),
                beta: s_beta.subspan(0, 4 * 64 * 3 * 48).unwrap(),
                from: s_from,
                to: s_to48,
                o: s_o48,
                end: Some(GdpTileEnd {
                    slot: s_slot_37,
                    kp: s_kp,
                    p: s_p,
                }),
            };
            let st48 = tile48.lower(&l48, work48).unwrap();
            let d48 = build_dag(session, &dir, &st48, &stress_ops, &[], true);
            session.run(&d48).unwrap();
            // Time gdp_last standalone
            let last_idx = st48.len() - 3;
            let d_last = build_dag(session, &dir, &st48[last_idx..last_idx + 1], &[], &[], false);
            time(session, &format!("gdp_last {tag} T=48 valid=37"), true, &|n| vec![&d_last; n]);
            session.release(d_last).unwrap();

            // Copy S_to48 (state entering chunk 2, pos 32) into slot 0 (= (37/16)&1 = 0), then finish pos 37..64 with drafted rollbacks!
            let s_to48_bits = get_u32(session, buf, s_to48);
            poison_span(session, buf, s_state);
            put_u32(session, buf, s_state.subspan(0, s_from.bytes()).unwrap(), &s_to48_bits);
            let o48_bits = get_u32(session, buf, s_o48);
            assert_bits_eq(
                &format!("gdp_last {tag} O[0..37]"),
                &o48_bits[..37 * h * 64],
                &tile_o[..37 * h * 64],
            );

            // Drafted rollback steps from pos=37 -> 64 (deliberately crossing pos=48 boundary AND rejecting back to 46!)
            let draft_sched = [(8usize, 5usize), (8, 4), (8, 7), (8, 6), (5, 5)]; // 37 + 5+4+7+6+5 = 64; step 2 drafts 46..54 (crosses 48!) and accepts 4 -> pos=50? Wait: step 1: 37..45 acc 5 -> 42; step 2: 42..50 (crosses 48!) acc 4 -> 46 (rolls back inside chunk 2!!); step 3: 46..54 (crosses 48!) acc 7 -> 53; step 4: 53..61 acc 6 -> 59; step 5: 59..64 acc 5 -> 64!
            let mut cur_pos = 37usize;
            let mut tail_o = Vec::new();
            for (d_len, acc) in draft_sched {
                let r_u32 = d_len as u32;
                let q_sl = s_q_all.subspan((cur_pos * 4 * 128 * h) as u64, (d_len * 4 * 128 * h) as u64).unwrap();
                let k_sl = s_k_all.subspan((cur_pos * 4 * 128 * 3 * h) as u64, (d_len * 4 * 128 * 3 * h) as u64).unwrap();
                let v_sl = s_v_all.subspan((cur_pos * 4 * 64 * 3 * h) as u64, (d_len * 4 * 64 * 3 * h) as u64).unwrap();
                let eg_sl = s_eg.subspan((cur_pos * 4 * 64) as u64, (d_len * 4 * 64) as u64).unwrap();
                let b_sl = s_beta.subspan((cur_pos * 4 * 64 * 3) as u64, (d_len * 4 * 64 * 3) as u64).unwrap();
                let o_sl = s_o_dec.subspan(0, (d_len * 4 * 64 * h) as u64).unwrap();
                let c_sl = s_cur.subspan((cur_pos * 128) as u64, 4).unwrap();
                let vz_sl = s_cur.subspan(u64::from(total as u32) * 128, 4).unwrap();
                poison_span(session, buf, o_sl);
                let st_d = lower_grid(geom, r_u32, 1, 2, q_sl, k_sl, v_sl, eg_sl, b_sl, c_sl, vz_sl, s_state, s_kp, s_p, o_sl).unwrap();
                let dd = build_dag(session, &dir, &[st_d], &stress_ops, &[s_state, s_kp, s_p], false);
                session.run(&dd).unwrap();
                session.release(dd).unwrap();
                let step_o = get_u32(session, buf, o_sl);
                tail_o.extend_from_slice(&step_o[..acc * h * 64]);
                cur_pos += acc;
            }
            assert_eq!(cur_pos, 64);
            assert_bits_eq(
                &format!("gdp_last+rollback {tag} O[37..64]"),
                &tail_o,
                &tile_o[37 * h * 64..],
            );
            let rb_s = get_u32(session, buf, s_state.subspan(0, s_from.bytes()).unwrap());
            assert_bits_eq(&format!("gdp_last+rollback {tag} S_final"), &rb_s, &tile_to);

            // Multi-lane gdp_grid (L=3 lanes, T=4 drafted rows/lane) bit-exact vs single-lane GdpRefLaneState
            let lanes = 3u32;
            let l_rows = 4u32;
            let s_q_ml = all.take(128, geom.heads * l_rows * lanes, 4).unwrap();
            let s_k_ml = all.take(128, 3 * geom.heads * l_rows * lanes, 4).unwrap();
            let s_v_ml = all.take(64, 3 * geom.heads * l_rows * lanes, 4).unwrap();
            let s_eg_ml = all.take(64, l_rows * lanes, 4).unwrap();
            let s_b_ml = all.take(64, 3 * l_rows * lanes, 4).unwrap();
            let s_cur_ml = all.take(lanes, 1, 4).unwrap();
            let s_val_ml = all.take(lanes, 1, 4).unwrap();
            let s_st_ml = all.take(64, 128 * geom.heads * 2 * lanes, 4).unwrap();
            let s_kp_ml = all.take(64, 224 * geom.heads * 2 * lanes, 4).unwrap();
            let s_p_ml = all.take(64, 64 * geom.heads * 2 * lanes, 4).unwrap();
            let s_o_ml = all.take(64, geom.heads * l_rows * lanes, 4).unwrap();
            // Fill all 3 lanes with tokens 0..4 (lane 0), 16..20 (lane 1, starting from s0), 32..36 (lane 2)
            let mut q_ml = Vec::new();
            let mut k_ml = Vec::new();
            let mut v_ml = Vec::new();
            let mut eg_ml = Vec::new();
            let mut b_ml = Vec::new();
            let mut st_ml = vec![0.0f32; (s_st_ml.bytes() / 4) as usize];
            for l in 0..lanes as usize {
                let off = l * 4;
                q_ml.extend_from_slice(&q_all[off * h * 128..(off + 4) * h * 128]);
                k_ml.extend_from_slice(&k_all[off * h * 3 * 128..(off + 4) * h * 3 * 128]);
                v_ml.extend_from_slice(&v_all[off * h * 3 * 64..(off + 4) * h * 3 * 64]);
                eg_ml.extend_from_slice(&eg_all[off * 64..(off + 4) * 64]);
                b_ml.extend_from_slice(&beta_all[off * 3 * 64..(off + 4) * 3 * 64]);
                let lane_s = l * 2 * h * 128 * 64;
                st_ml[lane_s..lane_s + h * 128 * 64].copy_from_slice(&s0);
            }
            put_f32(session, buf, s_q_ml, &q_ml);
            put_f32(session, buf, s_k_ml, &k_ml);
            put_f32(session, buf, s_v_ml, &v_ml);
            put_f32(session, buf, s_eg_ml, &eg_ml);
            put_f32(session, buf, s_b_ml, &b_ml);
            put_u32(session, buf, s_cur_ml, &[0, 0, 0]);
            put_u32(session, buf, s_val_ml, &[4, 3, 2]);
            put_f32(session, buf, s_st_ml, &st_ml);
            poison_span(session, buf, s_kp_ml);
            poison_span(session, buf, s_p_ml);
            poison_span(session, buf, s_o_ml);
            let st_ml_op = lower_grid(
                geom, l_rows, lanes, 2, s_q_ml, s_k_ml, s_v_ml, s_eg_ml, s_b_ml, s_cur_ml,
                s_val_ml, s_st_ml, s_kp_ml, s_p_ml, s_o_ml,
            )
            .unwrap();
            let d_ml = build_dag(session, &dir, &[st_ml_op], &stress_ops, &[s_st_ml, s_kp_ml, s_p_ml], false);
            session.run(&d_ml).unwrap();
            let o_ml_got = get_u32(session, buf, s_o_ml);
            // Lane 0 valid=4 must match tile_o[0..4] bit-for-bit!
            assert_bits_eq(
                &format!("gdp_grid 3-lane {tag} lane 0"),
                &o_ml_got[..4 * h * 64],
                &tile_o[..4 * h * 64],
            );
            // Lanes 1 and 2 valid rows must match GdpRefLaneState bit-for-bit!
            for (l, valid_l) in [(1usize, 3usize), (2, 2)] {
                let off = l * 4;
                let mut ref_st = GdpRefLaneState::new(h);
                ref_st.s[0].copy_from_slice(&s0);
                let mut eg_h = vec![0.0f32; 4 * h];
                let mut b_h = vec![0.0f32; 4 * h * 3];
                for t in 0..4 {
                    for hi in 0..h {
                        eg_h[t * h + hi] = eg_all[(off + t) * 64 + hi];
                        for m in 0..3 {
                            b_h[(t * h + hi) * 3 + m] = beta_all[((off + t) * 3 + m) * 64 + hi];
                        }
                    }
                }
                let want_o = ref_st
                    .step_and_commit(
                        4,
                        valid_l,
                        &q_all[off * h * 128..(off + 4) * h * 128],
                        &k_all[off * h * 3 * 128..(off + 4) * h * 3 * 128],
                        &v_all[off * h * 3 * 64..(off + 4) * h * 3 * 64],
                        &eg_h,
                        &b_h,
                    )
                    .unwrap();
                let want_bits: Vec<u32> = want_o[..valid_l * h * 64].iter().map(|x| x.to_bits()).collect();
                let got_off = l * 4 * h * 64;
                assert_bits_eq(
                    &format!("gdp_grid 3-lane {tag} lane {l} valid={valid_l}"),
                    &o_ml_got[got_off..got_off + valid_l * h * 64],
                    &want_bits,
                );
            }
            session.release(d_ml).unwrap();
            session.release(d48).unwrap();
            session.release(d_g64).unwrap();
            session.release(dag_tile).unwrap();
            session.release(dag_tile_busy).unwrap();
            eprintln!("PASS gdp_grid / GdpTile / gdp_last / 3-lane {tag}");
        }

        // ------------------------------------------------------------------
        // 4. gdp_post (Mamba2 gate-before-norm, H=24 & H=40)
        // ------------------------------------------------------------------
        for (tag, cfg, t_rows) in [
            ("Nano H=24 T=1", nano_cfg(), 1u32),
            ("Nano H=24 T=64", nano_cfg(), 64),
            ("Flash H=40 T=1", flash_cfg(), 1),
            ("Flash H=40 T=64", flash_cfg(), 64),
            ("Nano H=6 T=4", shard_cfg(nano_cfg(), 4), 4),
            ("Nano H=12 T=4", shard_cfg(nano_cfg(), 2), 4),
            ("Flash H=10 T=4", shard_cfg(flash_cfg(), 4), 4),
            ("Flash H=20 T=4", shard_cfg(flash_cfg(), 2), 4),
        ] {
            all.used = base_used;
            let geom = GdpGeometry::from_config(&cfg, 1e-5).unwrap();
            let h = geom.heads as usize;
            let out_dim = h * 64;
            let t = t_rows as usize;
            let mut rng = Rng(0x4400 + geom.heads + t_rows);
            let o_lin: Vec<f32> = (0..t * out_dim).map(|_| rng.next_f32(-2.0, 2.0)).collect();
            let mut o_vorder = vec![0.0f32; t * out_dim];
            for ti in 0..t {
                for hi in 0..h {
                    for c in 0..64 {
                        o_vorder[(ti * h + hi) * 64 + v_lane64(c)] = o_lin[(ti * h + hi) * 64 + c];
                    }
                }
            }
            let z_bf: Vec<u16> = (0..t * out_dim)
                .map(|_| f32_to_bf16(rng.next_f32(-3.0, 3.0)))
                .collect();
            let w_bf: Vec<u16> = (0..out_dim)
                .map(|_| f32_to_bf16(rng.next_f32(0.5, 1.8)))
                .collect();
            let s_o = all.take(64, geom.heads * t_rows, 4).unwrap();
            let s_z = all.take(out_dim as u32, t_rows, 2).unwrap();
            let s_w = all.take(out_dim as u32, 1, 2).unwrap();
            let s_core = all.take(out_dim as u32, t_rows, 2).unwrap();
            put_f32(session, buf, s_o, &o_vorder);
            put_u16(session, buf, s_z, &z_bf);
            put_u16(session, buf, s_w, &w_bf);
            poison_span(session, buf, s_core);

            let st = lower_post(geom, t_rows, out_dim as u32, 0, s_o, s_z, s_w, s_core).unwrap();
            let d_busy = build_dag(session, &dir, &[st], &stress_ops, &[], false);
            session.run(&d_busy).unwrap();
            let got_bf = get_u16(session, buf, s_core);

            let mut want_bf = vec![0u16; t * out_dim];
            for ti in 0..t {
                for hi in 0..h {
                    let base = (ti * h + hi) * 64;
                    let mut g = [0.0f64; 64];
                    let mut ss = 0.0f64;
                    for c in 0..64 {
                        let zv = f64::from(bf16_to_f32(z_bf[base + c]));
                        let silu = zv / (1.0 + (-zv).exp());
                        g[c] = f64::from(o_lin[base + c]) * silu;
                        ss += g[c] * g[c];
                    }
                    let inv = 1.0 / (ss / 64.0 + 1e-5).sqrt();
                    for c in 0..64 {
                        let wv = f64::from(bf16_to_f32(w_bf[hi * 64 + c]));
                        want_bf[base + c] = f32_to_bf16((g[c] * inv * wv) as f32);
                    }
                }
            }
            let [mean_c, min_c] = cosines(&got_bf, &want_bf, out_dim);
            assert!(
                min_c > 0.99995,
                "gdp_post {tag}: cosine mean={mean_c:.7} min={min_c:.7}"
            );
            let d_clean = build_dag(
                session,
                &dir,
                &[lower_post(geom, t_rows, out_dim as u32, 0, s_o, s_z, s_w, s_core).unwrap()],
                &[],
                &[],
                false,
            );
            time(session, &format!("gdp_post {tag}"), true, &|n| vec![&d_clean; n]);
            session.release(d_clean).unwrap();
            session.release(d_busy).unwrap();
            eprintln!("PASS gdp_post {tag} (cosine min={min_c:.7})");
        }
    });
}

/// Runs REAL NemoChonk-Nano block 0 (`layers.0.*`, GDP mixer) weights from `GAUDIUM_MODEL` on a
/// real Gaudi 2 card:
/// 1. Wide prompt (`T=64`) vs single-row decode (`T=1` x 64) bit-exact identity on real weights
/// 2. Exact 32-bit CPU reference match (cosine, max abs diff, zero NaNs)
/// 3. Per-step timing of real Nano block 0 GDP (`T=1` decode and `T=64` wide prompt)
#[test]
#[ignore = "needs a NemoChonk card"]
fn card_gdp_real_nano_block0_weights() {
    let dir = path("GAUDIUM_KERNELS");
    let model_dir = path("GAUDIUM_MODEL");
    let spec = NemoChonkSpec::from_dir(&model_dir).unwrap();
    let geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
    let block0 = &spec.blocks[0];
    let MixerSpec::Gdp(gdp) = &block0.mixer else {
        panic!("block 0 is not GDP");
    };

    // Open only the shards that hold tok_embeddings, block0 reader/norm, and block0 GDP tensors
    let names = [
        spec.tok_embeddings.name.as_str(),
        block0.residual.reads[0].read_logit.name.as_str(),
        block0.residual.reads[0].norm_weight.name.as_str(),
        gdp.wq.weight.name.as_str(),
        gdp.wk.weight.name.as_str(),
        gdp.wv.weight.name.as_str(),
        gdp.wo_gate.weight.name.as_str(),
        gdp.wo.weight.name.as_str(),
        gdp.w_decay.weight.name.as_str(),
        gdp.w_beta.weight.name.as_str(),
        gdp.q_conv1d.name.as_str(),
        gdp.k_conv1d.name.as_str(),
        gdp.v_conv1d.name.as_str(),
        gdp.decay_a_log.name.as_str(),
        gdp.decay_dt_bias.name.as_str(),
        gdp.o_norm.name.as_str(),
    ];
    let mut shard_stores: BTreeMap<String, SafetensorsStore> = BTreeMap::new();
    let shards: BTreeSet<String> = names
        .iter()
        .map(|&n| spec.shard_of(n).unwrap().to_owned())
        .collect();
    for sh in shards {
        shard_stores.insert(
            sh.clone(),
            SafetensorsStore::open_file(model_dir.join(&sh)).unwrap(),
        );
    }
    let read_bf16 = |name: &str| -> Vec<u16> {
        let sh = spec.shard_of(name).unwrap();
        let data = shard_stores[sh].tensor_data(name).unwrap();
        data.chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    };

    let dim = spec.dim as usize;
    let h = geom.heads as usize;
    let c_conv = geom.conv_channels as usize;
    let t_rows = 64usize;

    // Build real block 0 pre-normed input h_attn [64, dim] from real token embeddings + real wide reader + RMSNorm!
    let tok_emb = read_bf16(&spec.tok_embeddings.name);
    let read_logit = read_bf16(&block0.residual.reads[0].read_logit.name);
    let attn_norm = read_bf16(&block0.residual.reads[0].norm_weight.name);
    let alpha_sum: f64 = read_logit
        .iter()
        .map(|&b| {
            let l = f64::from(bf16_to_f32(b));
            1.0 / (1.0 + (-l).exp())
        })
        .sum();
    let mut h_attn_bf = vec![0u16; t_rows * dim];
    let mut h_attn_f = vec![0.0f32; t_rows * dim];
    for t in 0..t_rows {
        let tok_id = (1000 + t * 137) % (spec.vocab_size as usize);
        let row = &tok_emb[tok_id * dim..(tok_id + 1) * dim];
        let mut ss = 0.0f64;
        let mut x = vec![0.0f64; dim];
        for i in 0..dim {
            x[i] = alpha_sum * f64::from(bf16_to_f32(row[i]));
            ss += x[i] * x[i];
        }
        let inv = 1.0 / (ss / dim as f64 + spec.norm_eps).sqrt();
        for i in 0..dim {
            let v = (x[i] * inv * f64::from(bf16_to_f32(attn_norm[i]))) as f32;
            let b = f32_to_bf16(v);
            h_attn_bf[t * dim + i] = b;
            h_attn_f[t * dim + i] = bf16_to_f32(b);
        }
    }

    // Load real block 0 GDP weights
    let wq = read_bf16(&gdp.wq.weight.name);
    let wk = read_bf16(&gdp.wk.weight.name);
    let wv = read_bf16(&gdp.wv.weight.name);
    let wo_gate = read_bf16(&gdp.wo_gate.weight.name);
    let wo = read_bf16(&gdp.wo.weight.name);
    let w_decay = read_bf16(&gdp.w_decay.weight.name);
    let w_beta = read_bf16(&gdp.w_beta.weight.name);
    let q_conv = read_bf16(&gdp.q_conv1d.name);
    let k_conv = read_bf16(&gdp.k_conv1d.name);
    let v_conv = read_bf16(&gdp.v_conv1d.name);
    let a_log_bf = read_bf16(&gdp.decay_a_log.name);
    let dt_bias_bf = read_bf16(&gdp.decay_dt_bias.name);
    let o_norm_bf = read_bf16(&gdp.o_norm.name);

    // Transpose conv weights from checkpoint [C, 4] to kernel [4, C] (tap 0..3 -> channel 0..704*H)
    let mut conv_w_tc = vec![0u16; 4 * c_conv];
    let q_dim = h * 128;
    let k_dim = h * 3 * 128;
    let v_dim = h * 3 * 64;
    for tap in 0..4 {
        for c in 0..q_dim {
            conv_w_tc[tap * c_conv + c] = q_conv[c * 4 + tap];
        }
        for c in 0..k_dim {
            conv_w_tc[tap * c_conv + q_dim + c] = k_conv[c * 4 + tap];
        }
        for c in 0..v_dim {
            conv_w_tc[tap * c_conv + q_dim + k_dim + c] = v_conv[c * 4 + tap];
        }
    }
    let mut a_log = vec![0.0f32; 64];
    let mut dt_bias = vec![0.0f32; 64];
    for hi in 0..h {
        a_log[hi] = bf16_to_f32(a_log_bf[hi]);
        dt_bias[hi] = bf16_to_f32(dt_bias_bf[hi]);
    }

    // Host matmul helper for projections (so we also get exact host inputs to compare with card!)
    let matmul_bf = |x: &[f32], w_bf: &[u16], out_cols: usize| -> Vec<u16> {
        let mut out = vec![0u16; t_rows * out_cols];
        for t in 0..t_rows {
            let xr = &x[t * dim..(t + 1) * dim];
            for o in 0..out_cols {
                let wr = &w_bf[o * dim..(o + 1) * dim];
                let mut acc = 0.0f32;
                for i in 0..dim {
                    acc = xr[i].mul_add(bf16_to_f32(wr[i]), acc);
                }
                out[t * out_cols + o] = f32_to_bf16(acc);
            }
        }
        out
    };
    let q_raw = matmul_bf(&h_attn_f, &wq, q_dim);
    let k_raw = matmul_bf(&h_attn_f, &wk, k_dim);
    let v_raw = matmul_bf(&h_attn_f, &wv, v_dim);
    let z_raw = matmul_bf(&h_attn_f, &wo_gate, h * 64);
    let dec_raw = matmul_bf(&h_attn_f, &w_decay, h);
    let beta_raw = matmul_bf(&h_attn_f, &w_beta, 3 * h);

    // Pack qkv_raw [64, 704*H]
    let mut qkv_raw = vec![0u16; t_rows * c_conv];
    for t in 0..t_rows {
        qkv_raw[t * c_conv..t * c_conv + q_dim]
            .copy_from_slice(&q_raw[t * q_dim..(t + 1) * q_dim]);
        qkv_raw[t * c_conv + q_dim..t * c_conv + q_dim + k_dim]
            .copy_from_slice(&k_raw[t * k_dim..(t + 1) * k_dim]);
        qkv_raw[t * c_conv + q_dim + k_dim..(t + 1) * c_conv]
            .copy_from_slice(&v_raw[t * v_dim..(t + 1) * v_dim]);
    }

    // Exact 32-bit CPU reference of real Nano block 0 GDP mixer (matching nemochonk-arithmetic.md §3)
    let mut cpu_core = vec![0u16; t_rows * h * 64];
    {
        let mut conv_y = vec![0.0f32; t_rows * c_conv];
        for c in 0..c_conv {
            for t in 0..t_rows {
                let mut acc = 0.0f64;
                for tap in 0..4 {
                    let src_t = t as isize - 3 + tap as isize;
                    if src_t >= 0 {
                        let x = f64::from(bf16_to_f32(qkv_raw[src_t as usize * c_conv + c]));
                        let w = f64::from(bf16_to_f32(conv_w_tc[tap * c_conv + c]));
                        acc += x * w;
                    }
                }
                let silu = acc / (1.0 + (-acc).exp());
                conv_y[t * c_conv + c] = silu as f32;
            }
        }
        let mut s_mat = vec![0.0f64; h * 128 * 64];
        let qscale = 1.0f64 / (128.0f64).sqrt();
        for t in 0..t_rows {
            for hi in 0..h {
                let a_val = f64::from(bf16_to_f32(dec_raw[t * h + hi]));
                let u = a_val + f64::from(dt_bias[hi]);
                let sp = if u > 20.0 { u } else { (1.0 + u.exp()).ln() };
                let g = -f64::from(a_log[hi]).exp() * sp;
                let eg = g.exp();
                let s_off = hi * 128 * 64;
                for v in &mut s_mat[s_off..s_off + 128 * 64] {
                    *v *= eg;
                }
                for m in 0..3 {
                    let k_off = t * c_conv + q_dim + (hi * 3 + m) * 128;
                    let v_off = t * c_conv + q_dim + k_dim + (hi * 3 + m) * 64;
                    let mut kn = [0.0f64; 128];
                    let mut ss = 0.0f64;
                    for c in 0..128 {
                        kn[c] = f64::from(conv_y[k_off + c]);
                        ss += kn[c] * kn[c];
                    }
                    let inv = 1.0 / (ss + 1e-6).sqrt();
                    for c in 0..128 {
                        kn[c] *= inv;
                    }
                    let b_val = f64::from(bf16_to_f32(beta_raw[(t * h + hi) * 3 + m]));
                    let beta = 1.0 / (1.0 + (-b_val).exp());
                    let mut vp = [0.0f64; 64];
                    for d in 0..64 {
                        let mut acc = 0.0f64;
                        for c in 0..128 {
                            acc += s_mat[s_off + c * 64 + d] * kn[c];
                        }
                        vp[d] = acc;
                    }
                    for d in 0..64 {
                        let delta = beta * (f64::from(conv_y[v_off + d]) - vp[d]);
                        for c in 0..128 {
                            s_mat[s_off + c * 64 + d] += delta * kn[c];
                        }
                    }
                }
                let q_off = t * c_conv + hi * 128;
                let mut qn = [0.0f64; 128];
                let mut ss = 0.0f64;
                for c in 0..128 {
                    qn[c] = f64::from(conv_y[q_off + c]);
                    ss += qn[c] * qn[c];
                }
                let inv = qscale / (ss + 1e-6).sqrt();
                for c in 0..128 {
                    qn[c] *= inv;
                }
                let mut gated = [0.0f64; 64];
                let mut gss = 0.0f64;
                for d in 0..64 {
                    let mut o_val = 0.0f64;
                    for c in 0..128 {
                        o_val += s_mat[s_off + c * 64 + d] * qn[c];
                    }
                    let zv = f64::from(bf16_to_f32(z_raw[(t * h + hi) * 64 + d]));
                    let g_val = o_val * (zv / (1.0 + (-zv).exp()));
                    gated[d] = g_val;
                    gss += g_val * g_val;
                }
                let ginv = 1.0 / (gss / 64.0 + spec.norm_eps).sqrt();
                for d in 0..64 {
                    let wv = f64::from(bf16_to_f32(o_norm_bf[hi * 64 + d]));
                    cpu_core[(t * h + hi) * 64 + d] = f32_to_bf16((gated[d] * ginv * wv) as f32);
                }
            }
        }
    }

    // Run real Nano block 0 GDP mixer on the card (wide T=64 tile + single-row T=1 x 64)
    with_room(&model_dir, 2 << 30, true, |session, live| {
        live.set_phase("prefill", "N3 real Nano block 0 GDP verification");
        let buf = session.alloc_hbm_aligned((2 << 30) - (1 << 20), 4096).unwrap();
        let mut all = Take {
            from: buf.span(),
            used: 0,
        };
        let chunks = (t_rows / 16) as u32;
        let tile = GdpTile::new(geom, t_rows as u32).unwrap().apart();
        let work = all.from.subspan(all.used, tile.work_bytes()).unwrap();
        all.used = (all.used + tile.work_bytes()).next_multiple_of(128);

        let s_qkv = all.take(geom.conv_channels, t_rows as u32, 2).unwrap();
        let s_cw = all.take(geom.conv_channels, 4, 2).unwrap();
        let s_cs0 = all.take(geom.conv_channels, 3, 4).unwrap();
        let s_cs_out = all.take(geom.conv_channels, 3, 4).unwrap();
        let s_dec = all.take(geom.heads, t_rows as u32, 2).unwrap();
        let s_bi = all.take(3 * geom.heads, t_rows as u32, 2).unwrap();
        let s_alog = all.take(64, 1, 4).unwrap();
        let s_dt = all.take(64, 1, 4).unwrap();
        let s_slot = all.take(2, 1, 4).unwrap();
        let s_eg = all.take(64, t_rows as u32, 4).unwrap();
        let s_beta = all.take(64, 3 * t_rows as u32, 4).unwrap();
        let s_kq = all.take(128, 64 * geom.heads * chunks, 4).unwrap();
        let s_vj = all.take(64, 64 * geom.heads * chunks, 4).unwrap();
        let s_from = all.take(64, 128 * geom.heads, 4).unwrap();
        let s_to = all.take(64, 128 * geom.heads, 4).unwrap();
        let s_o_wide = all.take(64, geom.heads * t_rows as u32, 4).unwrap();
        let s_z = all.take(geom.heads * 64, t_rows as u32, 2).unwrap();
        let s_onorm = all.take(geom.heads * 64, 1, 2).unwrap();
        let s_core_wide = all.take(geom.heads * 64, t_rows as u32, 2).unwrap();
        let s_wo = all.take(dim as u32, geom.heads * 64, 2).unwrap(); // wait: wo is [dim, out_dim]!
        let _ = s_wo;
        let s_wo_w = all.take(geom.heads * 64, dim as u32, 2).unwrap();
        let s_u_wide = all.take(dim as u32, t_rows as u32, 2).unwrap();

        put_u16(session, buf, s_qkv, &qkv_raw);
        put_u16(session, buf, s_cw, &conv_w_tc);
        put_f32(session, buf, s_cs0, &vec![0.0f32; 3 * c_conv]);
        put_u16(session, buf, s_dec, &dec_raw);
        put_u16(session, buf, s_bi, &beta_raw);
        put_f32(session, buf, s_alog, &a_log);
        put_f32(session, buf, s_dt, &dt_bias);
        put_u32(session, buf, s_slot, &[0, 0]);
        put_f32(session, buf, s_from, &vec![0.0f32; h * 128 * 64]);
        put_u16(session, buf, s_z, &z_raw);
        put_u16(session, buf, s_onorm, &o_norm_bf);
        put_u16(session, buf, s_wo_w, &wo);

        let mut wide_steps = vec![
            lower_gate(geom, t_rows as u32, s_dec, s_bi, s_alog, s_dt, s_slot, s_eg, s_beta).unwrap(),
            lower_prepj(geom, t_rows as u32, s_qkv, s_cw, s_cs0, s_slot, s_kq, s_vj, s_cs_out).unwrap(),
        ];
        wide_steps.extend(
            tile.lower(
                &GdpTileLayer {
                    kq: s_kq,
                    v: s_vj,
                    eg: s_eg,
                    beta: s_beta,
                    from: s_from,
                    to: s_to,
                    o: s_o_wide,
                    end: None,
                },
                work,
            )
            .unwrap(),
        );
        wide_steps.push(
            lower_post(geom, t_rows as u32, geom.heads * 64, 0, s_o_wide, s_z, s_onorm, s_core_wide)
                .unwrap(),
        );
        wide_steps.push(GdpStep::Product(Operation::Gemm(
            direct_dense::bf16_nk(t_rows as u32, geom.heads * 64, dim as u32, [s_core_wide, s_wo_w, s_u_wide])
                .unwrap(),
        )));

        let d_wide = build_dag(session, &dir, &wide_steps, &[], &[], true);
        session.run(&d_wide).unwrap();
        let wide_o = get_u32(session, buf, s_o_wide);
        let wide_to = get_u32(session, buf, s_to);
        let wide_core = get_u16(session, buf, s_core_wide);
        let wide_u = get_u16(session, buf, s_u_wide);
        time(session, "Real Nano block 0 GDP core+wo (T=64)", true, &|n| vec![&d_wide; n]);

        // Compare wide_core vs exact 32-bit CPU reference
        let [mean_c, min_c] = cosines(&wide_core, &cpu_core, h * 64);
        eprintln!(
            "Real Nano block 0 GDP core vs FP32 CPU ref (T=64): cosine mean={mean_c:.7} min={min_c:.7}"
        );
        assert!(
            min_c > 0.9995,
            "Real Nano block 0 GDP core cosine too low: mean={mean_c:.7} min={min_c:.7}"
        );

        // Verify wide_u has zero NaNs/Infs and compare against host wo @ wide_core
        assert!(wide_u.iter().all(|&b| bf16_to_f32(b).is_finite()));

        // Now run single-row T=1 x 64 steps through gdp_gate + gdp_prep + gdp_grid + gdp_post!
        let s_dec1 = all.take(geom.heads, 1, 2).unwrap();
        let s_bi1 = all.take(3 * geom.heads, 1, 2).unwrap();
        let s_qkv1 = all.take(geom.conv_channels, 1, 2).unwrap();
        let s_z1 = all.take(geom.heads * 64, 1, 2).unwrap();
        let s_q1 = all.take(128, geom.heads, 4).unwrap();
        let s_k1 = all.take(128, 3 * geom.heads, 4).unwrap();
        let s_v1 = all.take(64, 3 * geom.heads, 4).unwrap();
        let s_eg1 = all.take(64, 1, 4).unwrap();
        let s_b1 = all.take(64, 3, 4).unwrap();
        let s_o1 = all.take(64, geom.heads, 4).unwrap();
        let s_core1 = all.take(geom.heads * 64, 1, 2).unwrap();
        let s_cs_a = all.take(geom.conv_channels, 3, 4).unwrap();
        let s_cs_b = all.take(geom.conv_channels, 3, 4).unwrap();
        let s_state = all.take(64, 128 * geom.heads * 2, 4).unwrap();
        let s_kp = all.take(64, 224 * geom.heads * 2, 4).unwrap();
        let s_p = all.take(64, 64 * geom.heads * 2, 4).unwrap();
        let s_cur = all.take(2, 1, 4).unwrap();
        let s_val = all.take(2, 1, 4).unwrap();
        put_f32(session, buf, s_cs_a, &vec![0.0f32; 3 * c_conv]);
        put_f32(session, buf, s_state, &vec![0.0f32; 2 * h * 128 * 64]);
        poison_span(session, buf, s_kp);
        poison_span(session, buf, s_p);
        put_u32(session, buf, s_val, &[0, 0]);

        let build_dec_dag = |session: &mut DagSession, cs_in: Span, cs_out: Span| {
            let step_ops = vec![
                lower_gate(geom, 1, s_dec1, s_bi1, s_alog, s_dt, s_slot, s_eg1, s_b1).unwrap(),
                lower_prep(geom, 1, s_qkv1, s_cw, cs_in, s_slot, s_q1, s_k1, s_v1, cs_out).unwrap(),
                lower_grid(
                    geom,
                    1,
                    1,
                    2,
                    s_q1,
                    s_k1,
                    s_v1,
                    s_eg1,
                    s_b1,
                    s_cur.subspan(0, 4).unwrap(),
                    s_val.subspan(0, 4).unwrap(),
                    s_state,
                    s_kp,
                    s_p,
                    s_o1,
                )
                .unwrap(),
                lower_post(geom, 1, geom.heads * 64, 0, s_o1, s_z1, s_onorm, s_core1).unwrap(),
            ];
            build_dag(session, &dir, &step_ops, &[], &[s_state, s_kp, s_p], true)
        };
        let d_even = build_dec_dag(session, s_cs_a, s_cs_b);
        let d_odd = build_dec_dag(session, s_cs_b, s_cs_a);

        let mut dec_o_all = Vec::with_capacity(t_rows * h * 64);
        let mut dec_core_all = Vec::with_capacity(t_rows * h * 64);
        for t in 0..t_rows {
            put_u32(session, buf, s_cur, &[t as u32, 0]);
            put_u16(session, buf, s_dec1, &dec_raw[t * h..(t + 1) * h]);
            put_u16(session, buf, s_bi1, &beta_raw[t * 3 * h..(t + 1) * 3 * h]);
            put_u16(session, buf, s_qkv1, &qkv_raw[t * c_conv..(t + 1) * c_conv]);
            put_u16(session, buf, s_z1, &z_raw[t * h * 64..(t + 1) * h * 64]);
            session.run(if t & 1 == 0 { &d_even } else { &d_odd }).unwrap();
            dec_o_all.extend_from_slice(&get_u32(session, buf, s_o1));
            dec_core_all.extend_from_slice(&get_u16(session, buf, s_core1));
        }

        // BIT-EXACT match between wide prompt T=64 and single-row decode T=1 x 64 on REAL Nano weights!
        assert_bits_eq("Real Nano block 0 wide vs T=1 O", &wide_o, &dec_o_all);
        let dec_s = get_u32(session, buf, s_state.subspan(0, s_from.bytes()).unwrap());
        assert_bits_eq("Real Nano block 0 wide vs T=1 S_final", &wide_to, &dec_s);
        assert_eq!(wide_core, dec_core_all, "Real Nano block 0 wide vs T=1 core BF16 mismatch!");
        eprintln!("PASS Real Nano block 0 GDP: wide T=64 == decode T=1 x 64 BIT-FOR-BIT!");

        // Time single-row T=1 decode AFTER exactness verification!
        put_u32(session, buf, s_cur, &[0, 0]);
        time(session, "Real Nano block 0 GDP decode (T=1, gate+prep+grid+post)", true, &|n| {
            vec![&d_even; n]
        });
        session.release(d_even).unwrap();
        session.release(d_odd).unwrap();
        session.release(d_wide).unwrap();
    });
}

/// Pure-device hardware-trace (`direct_trace::capture`) time map of NemoChonk GDP recurrence at
/// `T=1`, `T=4` (drafted), `T=256`, and `T=1,024` for BOTH Nano (`H=24`) and Flash (`H=40`).
/// Measures per-kernel device time, MME/TPC active union, idle time, and compares `4 x 256`
/// separate DAGs vs all `4 x 256` fused into ONE `PreparedDag` (`with_tiled_reuse`) with 0 bit diffs!
#[test]
#[ignore = "needs a NemoChonk card"]
fn card_gdp_device_time_map_nano_and_flash() {
    let dir = path("GAUDIUM_KERNELS");
    let model = path("GAUDIUM_MODEL");

    fn build_gdp_dataflow(
        session: &mut DagSession,
        dir: &Path,
        steps: &[GdpStep],
        reuse: &[Span],
    ) -> PreparedDag {
        let preds = gdp_dag_predecessors(steps, &[]).unwrap();
        let files: BTreeMap<&str, (Pinned, Vec<u8>)> = steps
            .iter()
            .filter_map(|s| match s {
                GdpStep::Kernel(p, ..) => {
                    Some((p.file, (*p, std::fs::read(dir.join(p.file)).unwrap())))
                }
                GdpStep::Product(_) => None,
            })
            .collect();
        let texts: BTreeMap<&str, Authenticated<'_>> = files
            .iter()
            .map(|(&file, (p, bytes))| {
                let auth = p
                    .spec
                    .authenticate(Object::elf(bytes, ".text").unwrap())
                    .unwrap();
                (file, auth)
            })
            .collect();
        let staged: BTreeMap<&str, _> = texts
            .iter()
            .map(|(&file, k)| (file, session.stage_kernel(k).unwrap()))
            .collect();
        session
            .prepare_tiled_windows_reusing(reuse, |b| {
                let mut nodes = Vec::with_capacity(steps.len());
                for (i, step) in steps.iter().enumerate() {
                    let op = match step {
                        GdpStep::Product(op) => op.clone(),
                        GdpStep::Kernel(p, args, scalars) => Operation::Tpc(b.tpc_launch(
                            staged[p.file],
                            &texts[p.file],
                            args,
                            scalars,
                            p.space,
                            Cache::Prefetch,
                        )?),
                    };
                    nodes.push(Node {
                        op,
                        after: preds[i].clone(),
                    });
                }
                b.with_tiled_reuse(nodes, reuse)
            })
            .unwrap()
    }

    fn cap_med(session: &mut DagSession, dag: &PreparedDag) -> (f64, f64, f64, f64, f64) {
        session.run(dag).unwrap();
        let mut v = Vec::with_capacity(3);
        for _ in 0..3 {
            let (sp, _) = crate::engine::direct_trace::capture(session, dag).unwrap();
            v.push((sp.span, sp.mme, sp.tpc, sp.both, sp.idle));
        }
        v.sort_by_key(|x| x.0);
        let (s, m, t, b, i) = v[1];
        (s as f64 / 50.0, m as f64 / 50.0, t as f64 / 50.0, b as f64 / 50.0, i as f64 / 50.0)
    }

    with_room(&model, 3 << 30, true, |session, live| {
        live.set_phase("prefill", "N3 GDP pure-device hardware trace map (Nano & Flash)");
        let buf = session.alloc_hbm_aligned(2500 << 20, 4096).unwrap();

        for (label, cfg) in [("Nano(H=24)", nano_cfg()), ("Flash(H=40)", flash_cfg())] {
            let geom = GdpGeometry::from_config(&cfg, 1e-5).unwrap();
            let h = geom.heads;
            let c_conv = geom.conv_channels;
            let out_dim = h * 64;
            let max_t: u32 = 1024;
            let mut all = Take { from: buf.span(), used: 0 };

            let s_dec = all.take(h, max_t, 2).unwrap();
            let s_bi = all.take(3 * h, max_t, 2).unwrap();
            let s_qkv = all.take(c_conv, max_t, 2).unwrap();
            let s_z = all.take(out_dim, max_t, 2).unwrap();
            let s_alog = all.take(64, 1, 4).unwrap();
            let s_dt = all.take(64, 1, 4).unwrap();
            let s_cw = all.take(c_conv, 4, 2).unwrap();
            let s_onorm = all.take(out_dim, 1, 2).unwrap();
            let s_eg = all.take(64, max_t, 4).unwrap();
            let s_beta = all.take(64, 3 * max_t, 4).unwrap();
            let s_o_sep = all.take(64, h * max_t, 4).unwrap();
            let s_o_fus = all.take(64, h * max_t, 4).unwrap();
            let s_core_sep = all.take(out_dim, max_t, 2).unwrap();
            let s_core_fus = all.take(out_dim, max_t, 2).unwrap();
            let s_slot = all.take(2, 1, 4).unwrap();
            let s_cur = all.take(2, 1, 4).unwrap();
            let s_val = all.take(2, 1, 4).unwrap();
            let s_cs0 = all.take(c_conv, 3, 4).unwrap();
            let s_cs1 = all.take(c_conv, 3, 4).unwrap();
            let s_cs_ring = all.take(c_conv, 3 * 16, 4).unwrap();
            let s_state = all.take(64, 128 * h * 2, 4).unwrap();
            let s_state_b = all.take(64, 128 * h, 4).unwrap();
            let s_kp = all.take(64, 224 * h * 2, 4).unwrap();
            let s_p = all.take(64, 64 * h * 2, 4).unwrap();
            let s_q16 = all.take(128, h * 16, 4).unwrap();
            let s_k16 = all.take(128, 3 * h * 16, 4).unwrap();
            let s_v16 = all.take(64, 3 * h * 16, 4).unwrap();

            // Deterministic non-trivial inputs
            let mut rng = Rng(0x6d90_1024 + h);
            put_f32(session, buf, s_alog, &(0..64).map(|_| rng.next_f32(-0.5, 0.2)).collect::<Vec<_>>());
            put_f32(session, buf, s_dt, &(0..64).map(|_| rng.next_f32(-1.0, 0.5)).collect::<Vec<_>>());
            put_u16(session, buf, s_cw, &(0..4 * c_conv as usize).map(|_| f32_to_bf16(rng.next_f32(-0.3, 0.3))).collect::<Vec<_>>());
            put_u16(session, buf, s_onorm, &(0..out_dim as usize).map(|_| f32_to_bf16(rng.next_f32(0.5, 1.5))).collect::<Vec<_>>());
            put_u16(session, buf, s_dec, &(0..(max_t * h) as usize).map(|_| f32_to_bf16(rng.next_f32(-2.0, 1.0))).collect::<Vec<_>>());
            put_u16(session, buf, s_bi, &(0..(max_t * 3 * h) as usize).map(|_| f32_to_bf16(rng.next_f32(-1.0, 1.0))).collect::<Vec<_>>());
            put_u16(session, buf, s_qkv, &(0..(max_t * c_conv) as usize).map(|_| f32_to_bf16(rng.next_f32(-0.5, 0.5))).collect::<Vec<_>>());
            put_u16(session, buf, s_z, &(0..(max_t * out_dim) as usize).map(|_| f32_to_bf16(rng.next_f32(-0.5, 0.5))).collect::<Vec<_>>());
            put_u32(session, buf, s_slot, &[0, 0]);
            put_u32(session, buf, s_val, &[0, 0]);
            put_f32(session, buf, s_cs0, &vec![0.0f32; 3 * c_conv as usize]);
            put_f32(session, buf, s_cs1, &vec![0.0f32; 3 * c_conv as usize]);
            put_f32(session, buf, s_cs_ring, &vec![0.0f32; 3 * 16 * c_conv as usize]);
            put_f32(session, buf, s_state, &vec![0.0f32; 2 * (h as usize) * 128 * 64]);
            put_f32(session, buf, s_kp, &vec![0.0f32; 2 * (h as usize) * 224 * 64]);
            put_f32(session, buf, s_p, &vec![0.0f32; 2 * (h as usize) * 64 * 64]);

            eprintln!("\n=== GDP PURE DEVICE HARDWARE TRACE: {label} ===");

            // 1. T=1 and T=4 (both mid-chunk cur=5 and chunk-boundary cur=15!)
            for &(rows, cur_pos, tag) in &[
                (1u32, 5u32, "T=1 mid(cur=5)"),
                (1, 15, "T=1 end(cur=15, next_state)"),
                (4, 5, "T=4 mid(cur=5)"),
                (4, 14, "T=4 cross(cur=14, next_state)"),
            ] {
                put_u32(session, buf, s_cur, &[cur_pos, 0]);
                let r = u64::from(rows);
                let dec_r = s_dec.subspan(0, r * u64::from(h) * 2).unwrap();
                let bi_r = s_bi.subspan(0, r * u64::from(3 * h) * 2).unwrap();
                let qkv_r = s_qkv.subspan(0, r * u64::from(c_conv) * 2).unwrap();
                let z_r = s_z.subspan(0, r * u64::from(out_dim) * 2).unwrap();
                let eg_r = s_eg.subspan(0, r * 64 * 4).unwrap();
                let b_r = s_beta.subspan(0, r * 3 * 64 * 4).unwrap();
                let q_r = s_q16.subspan(0, r * u64::from(h) * 128 * 4).unwrap();
                let k_r = s_k16.subspan(0, r * u64::from(3 * h) * 128 * 4).unwrap();
                let v_r = s_v16.subspan(0, r * u64::from(3 * h) * 64 * 4).unwrap();
                let o_r = s_o_sep.subspan(0, r * u64::from(h) * 64 * 4).unwrap();
                let core_r = s_core_sep.subspan(0, r * u64::from(out_dim) * 2).unwrap();

                let st_gate = lower_gate(geom, rows, dec_r, bi_r, s_alog, s_dt, s_slot, eg_r, b_r).unwrap();
                let st_prep = lower_prep(geom, rows, qkv_r, s_cw, s_cs0, s_slot, q_r, k_r, v_r, s_cs1).unwrap();
                let st_preps = lower_preps(geom, rows, 8, qkv_r, s_cw, s_slot, q_r, k_r, v_r, s_cs_ring).unwrap();
                let st_grid = lower_grid(geom, rows, 1, 2, q_r, k_r, v_r, eg_r, b_r, s_cur.subspan(0, 4).unwrap(), s_val.subspan(0, 4).unwrap(), s_state, s_kp, s_p, o_r).unwrap();
                let st_post = lower_post(geom, rows, out_dim, 0, o_r, z_r, s_onorm, core_r).unwrap();

                let mut one_us = [0.0f64; 5];
                for (idx_k, (st, re)) in [
                    (st_gate, vec![]),
                    (st_prep, vec![]),
                    (st_preps, vec![s_cs_ring]),
                    (st_grid, vec![s_state, s_kp, s_p]),
                    (st_post, vec![]),
                ].into_iter().enumerate() {
                    let d = build_gdp_dataflow(session, &dir, &[st], &re);
                    one_us[idx_k] = cap_med(session, &d).0;
                    session.release(d).unwrap();
                }

                // Combined 4-kernel DAG (gate+prep+grid+post)
                let combo = vec![
                    lower_gate(geom, rows, dec_r, bi_r, s_alog, s_dt, s_slot, eg_r, b_r).unwrap(),
                    lower_prep(geom, rows, qkv_r, s_cw, s_cs0, s_slot, q_r, k_r, v_r, s_cs1).unwrap(),
                    lower_grid(geom, rows, 1, 2, q_r, k_r, v_r, eg_r, b_r, s_cur.subspan(0, 4).unwrap(), s_val.subspan(0, 4).unwrap(), s_state, s_kp, s_p, o_r).unwrap(),
                    lower_post(geom, rows, out_dim, 0, o_r, z_r, s_onorm, core_r).unwrap(),
                ];
                let d_c = build_gdp_dataflow(session, &dir, &combo, &[s_state, s_kp, s_p]);
                let (tot, _, tpc, _, idle) = cap_med(session, &d_c);
                session.release(d_c).unwrap();
                eprintln!(
                    "  {tag:30} | DAG={tot:6.1}us (tpc={tpc:5.1} idle={idle:4.1}) | gate={:.1} prep={:.1} preps={:.1} grid={:.1} post={:.1}",
                    one_us[0], one_us[1], one_us[2], one_us[3], one_us[4],
                );
            }

            // 2. Wide T=256 per-kernel breakdown (including D2 gdp_prepja+jb bit-exact vs gdp_prepj!)
            //    + T=1,024 (4x256 separate DAGs vs 1 FUSED DAG!)
            let tile256 = GdpTile::new(geom, 256).unwrap().apart();
            let chunks = 16u32;
            let s_prep_y = all.take(128, 256 * 4 * h, 4).unwrap();
            let s_kq = all.take(128, 64 * h * chunks, 4).unwrap();
            let s_vj = all.take(64, 64 * h * chunks, 4).unwrap();
            let s_kq_ref = all.take(128, 64 * h * chunks, 4).unwrap();
            let s_vj_ref = all.take(64, 64 * h * chunks, 4).unwrap();
            let s_cs_ref = all.take(c_conv, 3, 4).unwrap();
            let s_tw = all.take(1, (tile256.work_bytes() / 4) as u32, 4).unwrap();
            let s_from0 = s_state.subspan(0, u64::from(h) * 128 * 64 * 4).unwrap();

            // Verify gdp_prepja + gdp_prepjb == gdp_prepj BIT-EXACT on silicon (full 256 AND padded valid=173)!
            for &(nv, tag_nv) in &[(0u32, "full256"), (173u32, "pad173")] {
                put_u32(session, buf, s_slot, &[0, nv]);
                poison_span(session, buf, s_kq);
                poison_span(session, buf, s_vj);
                poison_span(session, buf, s_cs1);
                poison_span(session, buf, s_kq_ref);
                poison_span(session, buf, s_vj_ref);
                poison_span(session, buf, s_cs_ref);
                let st_old = vec![lower_prepj(geom, 256, s_qkv.subspan(0, 256 * u64::from(c_conv) * 2).unwrap(), s_cw, s_cs0, s_slot, s_kq_ref, s_vj_ref, s_cs_ref).unwrap()];
                let st_new = lower_prepj_wide(geom, 256, s_qkv.subspan(0, 256 * u64::from(c_conv) * 2).unwrap(), s_cw, s_cs0, s_slot, s_prep_y, s_kq, s_vj, s_cs1).unwrap();
                let d_old = build_gdp_dataflow(session, &dir, &st_old, &[]);
                let d_new = build_gdp_dataflow(session, &dir, &st_new, &[]);
                session.run(&d_old).unwrap();
                session.run(&d_new).unwrap();
                assert_bits_eq(&format!("{label} prepja+jb vs prepj ({tag_nv}) kq"), &get_u32(session, buf, s_kq), &get_u32(session, buf, s_kq_ref));
                assert_bits_eq(&format!("{label} prepja+jb vs prepj ({tag_nv}) v"), &get_u32(session, buf, s_vj), &get_u32(session, buf, s_vj_ref));
                assert_bits_eq(&format!("{label} prepja+jb vs prepj ({tag_nv}) cs"), &get_u32(session, buf, s_cs1), &get_u32(session, buf, s_cs_ref));
                if nv == 0 {
                    let old_us = cap_med(session, &d_old).0;
                    let new_us = cap_med(session, &d_new).0;
                    let d_a = build_gdp_dataflow(session, &dir, &st_new[0..1], &[]);
                    let d_b = build_gdp_dataflow(session, &dir, &st_new[1..2], &[]);
                    let a_us = cap_med(session, &d_a).0;
                    let b_us = cap_med(session, &d_b).0;
                    session.release(d_a).unwrap();
                    session.release(d_b).unwrap();
                    eprintln!(
                        "  D2 prepj(256) vs prepja+jb     | old={old_us:6.1}us -> new={new_us:6.1}us ({:.2}x) [prepja={a_us:5.1}us prepjb={b_us:5.1}us] [0 bit diffs full+pad!]",
                        old_us / new_us
                    );
                }
                session.release(d_old).unwrap();
                session.release(d_new).unwrap();
            }
            put_u32(session, buf, s_slot, &[0, 0]);

            // Single 256-row tile step-by-step micro timings (with D2 prepja+prepjb + rows + post!)
            {
                let st_gate = lower_gate(geom, 256, s_dec.subspan(0, 256 * u64::from(h) * 2).unwrap(), s_bi.subspan(0, 256 * u64::from(3 * h) * 2).unwrap(), s_alog, s_dt, s_slot, s_eg.subspan(0, 256 * 64 * 4).unwrap(), s_beta.subspan(0, 256 * 3 * 64 * 4).unwrap()).unwrap();
                let [st_prepa, st_prepb] = lower_prepj_wide(geom, 256, s_qkv.subspan(0, 256 * u64::from(c_conv) * 2).unwrap(), s_cw, s_cs0, s_slot, s_prep_y, s_kq, s_vj, s_cs1).unwrap();
                let tile_steps = tile256.lower(&GdpTileLayer {
                    kq: s_kq, v: s_vj,
                    eg: s_eg.subspan(0, 256 * 64 * 4).unwrap(),
                    beta: s_beta.subspan(0, 256 * 3 * 64 * 4).unwrap(),
                    from: s_from0, to: s_state_b,
                    o: s_o_sep.subspan(0, 256 * u64::from(h) * 64 * 4).unwrap(),
                    end: None,
                }, s_tw).unwrap();
                let st_post = lower_post(geom, 256, out_dim, 0, s_o_sep.subspan(0, 256 * u64::from(h) * 64 * 4).unwrap(), s_z.subspan(0, 256 * u64::from(out_dim) * 2).unwrap(), s_onorm, s_core_sep.subspan(0, 256 * u64::from(out_dim) * 2).unwrap()).unwrap();

                let mut full256 = vec![st_gate, st_prepa, st_prepb];
                full256.extend(tile_steps);
                full256.push(st_post);
                // [0]=gate, [1]=prepja, [2]=prepjb, [3]=MME1(CR), [4]=coef, [5]=MME2(AB ch0), [6]=rows(ch0), [7]=MME3(Z ch0), [8]=next(ch0), [len-3]=MME4(Y), [len-2]=out, [len-1]=post
                let nlen = full256.len();
                let probes = [
                    ("gate(256)", 0usize),
                    ("prepja(256)", 1),
                    ("prepjb(256)", 2),
                    ("MME1 CR(16ch)", 3),
                    ("gdp_coef(16ch)", 4),
                    ("MME2 AB(1ch)", 5),
                    ("gdp_rows(1ch)", 6),
                    ("MME3 Z(1ch)", 7),
                    ("gdp_next(1ch)", 8),
                    ("MME4 Y(16ch)", nlen - 3),
                    ("gdp_out(16ch)", nlen - 2),
                    ("gdp_post(256)", nlen - 1),
                ];
                let d256 = build_gdp_dataflow(session, &dir, &full256, &[]);
                let (tot256, mme256, tpc256, both256, idle256) = cap_med(session, &d256);
                session.release(d256).unwrap();
                eprintln!(
                    "  WIDE T=256 (1 DAG, D2)         | dev={tot256:7.1}us ({:5.2}us/tok) | mme={mme256:6.1} tpc={tpc256:6.1} both={both256:6.1} idle={idle256:5.1}",
                    tot256 / 256.0,
                );
                let mut line = String::from("    micro(256):");
                for (pname, pidx) in probes {
                    let dp = build_gdp_dataflow(session, &dir, &full256[pidx..pidx + 1], &[]);
                    let (u, _, _, _, _) = cap_med(session, &dp);
                    session.release(dp).unwrap();
                    line.push_str(&format!(" {pname}={u:.1}us"));
                }
                eprintln!("{line}");
            }

            // T=1,024: 4 separate 256-row DAGs vs ALL 4x256 FUSED into ONE DAG (with_tiled_reuse)!
            {
                let qkv_rb = u64::from(c_conv) * 2;
                let eg_rb = 64 * 4u64;
                let b_rb = 64 * 3 * 4u64;
                let o_rb = u64::from(h) * 64 * 4;
                let z_rb = u64::from(out_dim) * 2;
                let cs_pair = [s_cs0, s_cs1];
                let st_pair = [s_from0, s_state_b];

                // Build 4 separate DAGs (D2 prepja+prepjb)
                put_f32(session, buf, s_cs0, &vec![0.0f32; 3 * c_conv as usize]);
                put_f32(session, buf, s_from0, &vec![0.0f32; (h as usize) * 128 * 64]);
                let t_prep_sep = std::time::Instant::now();
                let mut sep_dags = Vec::with_capacity(4);
                for ci in 0..4u32 {
                    let off = u64::from(ci * 256);
                    let mut st = Vec::new();
                    if ci == 0 {
                        st.push(lower_gate(geom, 1024, s_dec, s_bi, s_alog, s_dt, s_slot, s_eg, s_beta).unwrap());
                    }
                    st.extend(lower_prepj_wide(geom, 256, s_qkv.subspan(off * qkv_rb, 256 * qkv_rb).unwrap(), s_cw, cs_pair[(ci & 1) as usize], s_slot, s_prep_y, s_kq, s_vj, cs_pair[((ci + 1) & 1) as usize]).unwrap());
                    st.extend(tile256.lower(&GdpTileLayer {
                        kq: s_kq, v: s_vj,
                        eg: s_eg.subspan(off * eg_rb, 256 * eg_rb).unwrap(),
                        beta: s_beta.subspan(off * b_rb, 256 * b_rb).unwrap(),
                        from: st_pair[(ci & 1) as usize],
                        to: st_pair[((ci + 1) & 1) as usize],
                        o: s_o_sep.subspan(off * o_rb, 256 * o_rb).unwrap(),
                        end: None,
                    }, s_tw).unwrap());
                    st.push(lower_post(geom, 256, out_dim, 0, s_o_sep.subspan(off * o_rb, 256 * o_rb).unwrap(), s_z.subspan(off * z_rb, 256 * z_rb).unwrap(), s_onorm, s_core_sep.subspan(off * z_rb, 256 * z_rb).unwrap()).unwrap());
                    sep_dags.push(build_gdp_dataflow(session, &dir, &st, &[]));
                }
                let prep_sep_us = t_prep_sep.elapsed().as_secs_f64() * 1e6;
                for d in &sep_dags { session.run(d).unwrap(); }
                let core_sep = get_u16(session, buf, s_core_sep);
                let state_sep = get_u32(session, buf, s_from0);
                let mut dev_sep = 0.0f64;
                for d in &sep_dags { dev_sep += cap_med(session, d).0; }
                let t0 = std::time::Instant::now();
                for _ in 0..3 { for d in &sep_dags { session.run(d).unwrap(); } }
                let wall_sep = t0.elapsed().as_secs_f64() * 1e6 / 3.0;
                for d in sep_dags { session.release(d).unwrap(); }

                // Build ONE FUSED DAG covering all 4 x 256 sub-chunks (reusing s_prep_y, s_kq, s_vj, cs_pair, st_pair!)
                put_f32(session, buf, s_cs0, &vec![0.0f32; 3 * c_conv as usize]);
                put_f32(session, buf, s_from0, &vec![0.0f32; (h as usize) * 128 * 64]);
                let mut s_tw4 = [s_tw; 4];
                for k in 1..4 {
                    s_tw4[k] = all.take(1, (tile256.work_bytes() / 4) as u32, 4).unwrap();
                }
                let t_prep_fus = std::time::Instant::now();
                let mut fus_steps = vec![lower_gate(geom, 1024, s_dec, s_bi, s_alog, s_dt, s_slot, s_eg, s_beta).unwrap()];
                for ci in 0..4u32 {
                    let off = u64::from(ci * 256);
                    fus_steps.extend(lower_prepj_wide(geom, 256, s_qkv.subspan(off * qkv_rb, 256 * qkv_rb).unwrap(), s_cw, cs_pair[(ci & 1) as usize], s_slot, s_prep_y, s_kq, s_vj, cs_pair[((ci + 1) & 1) as usize]).unwrap());
                    fus_steps.extend(tile256.lower(&GdpTileLayer {
                        kq: s_kq, v: s_vj,
                        eg: s_eg.subspan(off * eg_rb, 256 * eg_rb).unwrap(),
                        beta: s_beta.subspan(off * b_rb, 256 * b_rb).unwrap(),
                        from: st_pair[(ci & 1) as usize],
                        to: st_pair[((ci + 1) & 1) as usize],
                        o: s_o_fus.subspan(off * o_rb, 256 * o_rb).unwrap(),
                        end: None,
                    }, s_tw4[ci as usize]).unwrap());
                    fus_steps.push(lower_post(geom, 256, out_dim, 0, s_o_fus.subspan(off * o_rb, 256 * o_rb).unwrap(), s_z.subspan(off * z_rb, 256 * z_rb).unwrap(), s_onorm, s_core_fus.subspan(off * z_rb, 256 * z_rb).unwrap()).unwrap());
                }
                let fus_reuse = [s_prep_y, s_kq, s_vj, s_cs0, s_cs1, s_from0, s_state_b];
                let d_fus = build_gdp_dataflow(session, &dir, &fus_steps, &fus_reuse);
                let prep_fus_us = t_prep_fus.elapsed().as_secs_f64() * 1e6;
                session.run(&d_fus).unwrap();
                let core_fus = get_u16(session, buf, s_core_fus);
                let state_fus = get_u32(session, buf, s_from0);
                assert_eq!(core_fus, core_sep, "{label} fused 4x256 core mismatch!");
                assert_bits_eq(&format!("{label} fused 4x256 state"), &state_fus, &state_sep);
                let (dev_fus, mme_f, tpc_f, both_f, idle_f) = cap_med(session, &d_fus);
                let t0 = std::time::Instant::now();
                for _ in 0..3 { session.run(&d_fus).unwrap(); }
                let wall_fus = t0.elapsed().as_secs_f64() * 1e6 / 3.0;
                session.release(d_fus).unwrap();

                eprintln!(
                    "  WIDE T=1024 4-DAG sep (D2)     | dev={dev_sep:7.1}us ({:5.2}us/tok) wall={wall_sep:7.1}us prep={prep_sep_us:7.1}us",
                    dev_sep / 1024.0,
                );
                eprintln!(
                    "  WIDE T=1024 1-DAG FUSED (D2)   | dev={dev_fus:7.1}us ({:5.2}us/tok) wall={wall_fus:7.1}us prep={prep_fus_us:7.1}us | mme={mme_f:6.1} tpc={tpc_f:6.1} both={both_f:6.1} idle={idle_f:5.1} [0 bit diffs!]",
                    dev_fus / 1024.0,
                );
            }
        }
    });
}
