//! Step 3 (per-kernel & per-GEMM) and Step 4 (Layer 0, Layer 3, and all 52 layers)
//! Direct-SCAL hardware verification against Step 2 Hugging Face CPU references.
use super::{
    abi::Texts,
    catalog::Slots,
    product::Dense,
    runtime::{bf16_bits_to_f32, build_rope_tables, load_h6, ResidentModel},
    Result, HEAD_DIM, HIDDEN, INTER, KV_CHUNK, KV_DIM, MAX_CTX, N_KV_HEADS, N_LAYERS, PV_CHUNK,
    Q_DIM, VOCAB, VOCAB_PAD,
};
use crate::safetensors::SafetensorsStore;
use g2cf_exec::{
    arena::{Arena, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagConfig, DagSession},
    tpc::{Coefficients, H6_VERSION},
};
use std::path::Path;
use std::time::Instant;

fn read_bf16_row(path: &Path, row: usize, cols: usize) -> Result<Vec<u8>> {
    let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let stride = cols * 2;
    let start = row * stride;
    if start + stride > data.len() {
        return Err(format!(
            "{}: expected at least {} bytes, got {}",
            path.display(),
            start + stride,
            data.len()
        )
        .into());
    }
    Ok(data[start..start + stride].to_vec())
}

fn read_bf16_htd_at_pos(path: &Path, heads: usize, t_len: usize, dim: usize, pos: usize) -> Result<Vec<u8>> {
    let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut out = Vec::with_capacity(heads * dim * 2);
    for h in 0..heads {
        let start = ((h * t_len + pos) * dim) * 2;
        out.extend_from_slice(&data[start..start + dim * 2]);
    }
    Ok(out)
}

fn read_f32_vec(path: &Path, len: usize) -> Result<Vec<f32>> {
    let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if data.len() < len * 4 {
        return Err(format!(
            "{}: expected {} f32 bytes, got {}",
            path.display(),
            len * 4,
            data.len()
        )
        .into());
    }
    Ok(data[..len * 4]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn bf16_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
        .collect()
}

struct Metrics {
    max_abs: f32,
    mean_abs: f32,
    cos_sim: f64,
}

fn compare_f32(got: &[f32], want: &[f32]) -> Metrics {
    assert_eq!(got.len(), want.len());
    let mut max_abs = 0.0_f32;
    let mut sum_abs = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&a, &b) in got.iter().zip(want.iter()) {
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += f64::from(d);
        let af = f64::from(a);
        let bf = f64::from(b);
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    let cos_sim = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    Metrics {
        max_abs,
        mean_abs: (sum_abs / got.len() as f64) as f32,
        cos_sim,
    }
}

fn report_stage(name: &str, got_bf16: &[u8], want_bf16: &[u8], max_tol: f32, min_cos: f64) -> Result<()> {
    let g = bf16_to_f32_vec(got_bf16);
    let w = bf16_to_f32_vec(want_bf16);
    let m = compare_f32(&g, &w);
    let ok = m.max_abs <= max_tol && m.cos_sim >= min_cos;
    println!(
        "[{}] {:36} max_abs={:.6} mean_abs={:.6} cos_sim={:.7}",
        if ok { "PASS" } else { "FAIL" },
        name,
        m.max_abs,
        m.mean_abs,
        m.cos_sim
    );
    if !ok {
        return Err(format!(
            "stage {name} failed tolerance (max_abs={} > {} or cos_sim={} < {})",
            m.max_abs, max_tol, m.cos_sim, min_cos
        )
        .into());
    }
    Ok(())
}

fn require_bf16<'a>(store: &'a SafetensorsStore, key: &str) -> Result<&'a [u8]> {
    Ok(store
        .tensor_bytes(key)?
        .ok_or_else(|| format!("missing tensor {key}"))?)
}

fn run_step3_unit_checks(
    model_dir: &Path,
    ref_dir: &Path,
    kernels_dir: &Path,
    h6_path: &Path,
    prefix: &str,
) -> Result<()> {
    println!("=== Step 3: Per-kernel & per-GEMM Direct-SCAL verification ===");
    let h6_bytes = load_h6(h6_path)?;
    let coeffs = Coefficients::verify(H6_VERSION, &h6_bytes)?;
    let mut texts = Texts::new();
    let slots = Slots::load_all(&mut texts, kernels_dir)?;
    let store = SafetensorsStore::open(model_dir)?;

    let hbm_cap = 6u64 << 30;
    let mut session = DagSession::open_stock_sram(DagConfig {
        hbm_bytes: hbm_cap + (64 << 20),
        shared_bytes: 16 << 20,
    })?;
    session.install_h6(&coeffs)?;
    let hbm = session.alloc_hbm_aligned(hbm_cap, 4096)?;
    let base = hbm.address();
    let mut ar = Arena::hbm(base, hbm.bytes())?;
    let mut alloc = |bytes: u64| -> Result<g2cf_exec::arena::Span> {
        Ok(ar.persistent(bytes, CACHE_LINE)?)
    };

    let h = u64::from(HIDDEN);
    let q = u64::from(Q_DIM);
    let kv = u64::from(KV_DIM);
    let inter = u64::from(INTER);
    let vpad = u64::from(VOCAB_PAD);
    let ctx = u64::from(MAX_CTX);
    let kchunk = u64::from(KV_CHUNK);
    let pchunk = u64::from(PV_CHUNK);
    let dh = u64::from(HEAD_DIM);
    let nkv = u64::from(N_KV_HEADS);

    let s_vocab_w = alloc(vpad * h * 2)?;
    let s_w_norm = alloc(h * 2)?;
    let s_w_q = alloc(q * h * 2)?;
    let s_w_kv = alloc(2 * kv * h * 2)?;
    let s_w_gate = alloc(q * h * 2)?;
    let s_w_o = alloc(h * q * 2)?;
    let s_w_mg = alloc(inter * h * 2)?;
    let s_w_mu = alloc(inter * h * 2)?;
    let s_w_md = alloc(h * inter * 2)?;
    let s_rope_c = alloc(ctx * dh * 2)?;
    let s_rope_s = alloc(ctx * dh * 2)?;
    let ring = u64::from(super::SWA_RING);
    let s_kcache = alloc(nkv * ctx * dh * 2)?;
    let s_vcache = alloc(nkv * ctx * dh * 2)?;
    let s_kcache_swa = alloc(nkv * ring * dh * 2)?;
    let s_vcache_swa = alloc(nkv * ring * dh * 2)?;

    let s_tok = alloc(4)?;
    let s_cur = alloc(4)?;
    let s_cs0 = alloc(256)?;
    let s_x = alloc(h * 2)?;
    let s_res = alloc(h * 2)?;
    let s_y = alloc(h * 2)?;
    let s_q = alloc(q * 2)?;
    let s_kv = alloc(2 * kv * 2)?;
    let s_k = s_kv.subspan(0, kv * 2)?;
    let s_v = s_kv.subspan(kv * 2, kv * 2)?;
    let s_gate = alloc(q * 2)?;
    let s_qgrp = alloc(nkv * 16 * dh * 2)?;
    let s_scores = alloc(nkv * 16 * kchunk * 4)?;
    let s_probs0 = alloc(nkv * 16 * pchunk * 2)?;
    let s_probs1 = alloc(nkv * 16 * pchunk * 2)?;
    let s_ml = alloc(nkv * 16 * dh * 4)?;
    let s_pv0 = alloc(nkv * 16 * dh * 2)?;
    let s_pv1 = alloc(nkv * 16 * dh * 2)?;
    let s_acc_o_in = alloc(nkv * 16 * dh * 4)?;
    let s_acc_ml_in = alloc(nkv * 16 * dh * 4)?;
    let s_acc_o_out = alloc(nkv * 16 * dh * 4)?;
    let s_acc_ml_out = alloc(nkv * 16 * dh * 4)?;
    let s_scores_swa = alloc(nkv * 16 * ring * 4)?;
    let s_probs_swa = alloc(nkv * 16 * ring * 2)?;
    let s_aogrp = alloc(nkv * 16 * dh * 2)?;
    let s_aoflat = alloc(q * 2)?;
    let s_mg = alloc(inter * 2)?;
    let s_mu = alloc(inter * 2)?;
    let s_mact = alloc(inter * 2)?;
    let s_lraw = alloc(vpad * 2)?;
    let s_lout = alloc(vpad * 2)?;

    let bound = texts.stage(|_, k| {
        let handle = session.stage_kernel(&k)?;
        Ok((handle, k))
    })?;

    let upload = |session: &mut DagSession, sp: g2cf_exec::arena::Span, bytes: &[u8]| -> Result<()> {
        let off = sp.address() - base;
        for (i, ch) in bytes.chunks(16 << 20).enumerate() {
            session.upload_range(hbm, off + (i * (16 << 20)) as u64, ch)?;
        }
        Ok(())
    };
    let download = |session: &mut DagSession, sp: g2cf_exec::arena::Span| -> Result<Vec<u8>> {
        Ok(session.download_range(hbm, sp.address() - base, sp.bytes())?)
    };

    let (rc, rs) = build_rope_tables();
    upload(&mut session, s_rope_c, &rc)?;
    upload(&mut session, s_rope_s, &rs)?;
    upload(&mut session, s_cs0, &[0u8; 256])?;

    {
        let emb_src = require_bf16(&store, &format!("{prefix}embed_tokens.weight"))?;
        let off = s_vocab_w.address() - base;
        for (i, ch) in emb_src.chunks(16 << 20).enumerate() {
            session.upload_range(hbm, off + (i * (16 << 20)) as u64, ch)?;
        }
        upload(&mut session, s_tok, &1917i32.to_le_bytes())?;
        let dag = session.prepare(|b| {
            let args = texts.programs[slots.embed].args(&[s_vocab_w, s_tok, s_y])?;
            Ok(vec![Node {
                op: Operation::Tpc(bound.launch(b, slots.embed, &args)?),
                after: vec![],
            }])
        })?;
        session.run(&dag)?;
        let got = download(&mut session, s_y)?;
        session.release(dag)?;
        let want = read_bf16_row(&ref_dir.join("embed_out.bf16"), 3, HIDDEN as usize)?;
        report_stage("1. mg_embed_gaudi2 (tok=1917)", &got, &want, 0.02, 0.9999)?;
    }

    {
        let x = read_bf16_row(&ref_dir.join("embed_out.bf16"), 3, HIDDEN as usize)?;
        let w = require_bf16(&store, &format!("{prefix}layers.0.input_layernorm.weight"))?;
        upload(&mut session, s_x, &x)?;
        upload(&mut session, s_w_norm, w)?;
        let dag = session.prepare(|b| {
            let args = texts.programs[slots.rmsnorm_layer].args(&[s_x, s_w_norm, s_y])?;
            Ok(vec![Node {
                op: Operation::Tpc(bound.launch(b, slots.rmsnorm_layer, &args)?),
                after: vec![],
            }])
        })?;
        session.run(&dag)?;
        let got = download(&mut session, s_y)?;
        session.release(dag)?;
        let want = read_bf16_row(&ref_dir.join("L0_in_norm.bf16"), 3, HIDDEN as usize)?;
        report_stage("2. mg_rmsnorm (L0 plus1=1)", &got, &want, 0.05, 0.9999)?;
    }

    {
        let x = read_bf16_row(&ref_dir.join("L0_in_norm.bf16"), 3, HIDDEN as usize)?;
        upload(&mut session, s_x, &x)?;
        upload(&mut session, s_w_q, require_bf16(&store, &format!("{prefix}layers.0.self_attn.q_proj.weight"))?)?;
        let wk = require_bf16(&store, &format!("{prefix}layers.0.self_attn.k_proj.weight"))?;
        let wv = require_bf16(&store, &format!("{prefix}layers.0.self_attn.v_proj.weight"))?;
        upload(&mut session, s_w_kv.subspan(0, wk.len() as u64)?, wk)?;
        upload(&mut session, s_w_kv.subspan(wk.len() as u64, wv.len() as u64)?, wv)?;
        upload(&mut session, s_w_gate, require_bf16(&store, &format!("{prefix}layers.0.self_attn.gate_proj.weight"))?)?;

        let dag = session.prepare(|_| {
            let mut ops = Vec::new();
            ops.push(Node {
                op: Dense::bf16_nk(1, HIDDEN, Q_DIM).products([s_x, s_w_q, s_q])?.pop().unwrap(),
                after: vec![],
            });
            ops.push(Node {
                op: Dense::bf16_nk(1, HIDDEN, 512).products([s_x, s_w_kv, s_kv])?.pop().unwrap(),
                after: vec![],
            });
            ops.push(Node {
                op: Dense::bf16_nk(1, HIDDEN, Q_DIM).products([s_x, s_w_gate, s_gate])?.pop().unwrap(),
                after: vec![],
            });
            Ok(ops)
        })?;
        session.run(&dag)?;
        let got_q = download(&mut session, s_q)?;
        let got_k = download(&mut session, s_k)?;
        let got_v = download(&mut session, s_v)?;
        let got_g = download(&mut session, s_gate)?;
        session.release(dag)?;
        report_stage("3. MME q_proj [4096, 6656]", &got_q, &read_bf16_row(&ref_dir.join("L0_q_proj.bf16"), 3, Q_DIM as usize)?, 0.1, 0.9999)?;
        report_stage("4a. MME kv_proj -> k [256, 6656]", &got_k, &read_bf16_row(&ref_dir.join("L0_k_proj.bf16"), 3, KV_DIM as usize)?, 0.1, 0.9999)?;
        report_stage("4b. MME kv_proj -> v [256, 6656]", &got_v, &read_bf16_row(&ref_dir.join("L0_v_proj.bf16"), 3, KV_DIM as usize)?, 0.1, 0.9999)?;
        report_stage("5. MME gate_proj [4096, 6656]", &got_g, &read_bf16_row(&ref_dir.join("L0_gate_proj.bf16"), 3, Q_DIM as usize)?, 0.1, 0.9999)?;
    }

    let k_chunk_bytes = nkv * kchunk * dh * 2;
    let v_chunk_bytes = nkv * pchunk * dh * 2;
    for (tag, use_rope, sliding) in [("L0", true, true), ("L3", false, false)] {
        let prep_slot = if use_rope { slots.attn_prep_rope } else { slots.attn_prep_nope };
        let kc = if sliding { s_kcache_swa } else { s_kcache };
        let vc = if sliding { s_vcache_swa } else { s_vcache };

        let prep_dag = session.prepare(|b| {
            let args = texts.programs[prep_slot].args(&[
                s_q, s_kv, s_cur, s_rope_c, s_rope_s, s_qgrp, kc, vc,
            ])?;
            Ok(vec![Node {
                op: Operation::Tpc(bound.launch(b, prep_slot, &args)?),
                after: vec![],
            }])
        })?;
        for pos in 0..4usize {
            upload(&mut session, s_q, &read_bf16_row(&ref_dir.join(format!("{tag}_q_proj.bf16")), pos, Q_DIM as usize)?)?;
            upload(&mut session, s_k, &read_bf16_row(&ref_dir.join(format!("{tag}_k_proj.bf16")), pos, KV_DIM as usize)?)?;
            upload(&mut session, s_v, &read_bf16_row(&ref_dir.join(format!("{tag}_v_proj.bf16")), pos, KV_DIM as usize)?)?;
            upload(&mut session, s_cur, &(pos as i32).to_le_bytes())?;
            session.run(&prep_dag)?;
        }
        let got_qgrp = download(&mut session, s_qgrp)?;
        session.release(prep_dag)?;

        let want_qrope = read_bf16_htd_at_pos(&ref_dir.join(format!("{tag}_q_rope.bf16")), 32, 4, HEAD_DIM as usize, 3)?;
        report_stage(
            &format!("6. mg_attn_prep {tag} (rope={use_rope}) Q"),
            &got_qgrp,
            &want_qrope,
            0.15,
            0.9998,
        )?;

        upload(&mut session, s_gate, &read_bf16_row(&ref_dir.join(format!("{tag}_gate_proj.bf16")), 3, Q_DIM as usize)?)?;
        let attn_dag = session.prepare_tiled_mixed_pipeline(|b| {
            let mut nodes = Vec::new();
            if sliding {
                let qk_ops = Dense::attn_scores(16, super::SWA_RING).products([s_qgrp, kc, s_scores_swa])?;
                let n_qk: Vec<usize> = qk_ops.into_iter().map(|op| {
                    let id = nodes.len();
                    nodes.push(Node { op, after: vec![] });
                    id
                }).collect();
                let sm_args = texts.programs[slots.softmax_sliding].args(&[s_scores_swa, s_cur, s_probs_swa])?;
                let n_sm = nodes.len();
                nodes.push(Node { op: Operation::Tpc(bound.launch(b, slots.softmax_sliding, &sm_args)?), after: n_qk });
                let pv_ops = Dense::attn_values(16, super::SWA_RING).products([s_probs_swa, vc, s_aogrp])?;
                let n_pv: Vec<usize> = pv_ops.into_iter().map(|op| {
                    let id = nodes.len();
                    nodes.push(Node { op, after: vec![n_sm] });
                    id
                }).collect();
                let ag_args = texts.programs[slots.attn_gate].args(&[s_aogrp, s_gate, s_aoflat])?;
                nodes.push(Node { op: Operation::Tpc(bound.launch(b, slots.attn_gate, &ag_args)?), after: n_pv });
            } else {
                let k0 = kc.subspan(0, k_chunk_bytes)?;
                let v0 = vc.subspan(0, v_chunk_bytes)?;
                let v1 = vc.subspan(v_chunk_bytes, v_chunk_bytes)?;
                let qk_ops = Dense::attn_scores(16, KV_CHUNK).products([s_qgrp, k0, s_scores])?;
                let n_qk: Vec<usize> = qk_ops.into_iter().map(|op| {
                    let id = nodes.len();
                    nodes.push(Node { op, after: vec![] });
                    id
                }).collect();
                let sm_args = texts.programs[slots.online_softmax].args(&[
                    s_scores, s_cur, s_cs0, s_probs0, s_probs1, s_ml,
                ])?;
                let n_sm = nodes.len();
                nodes.push(Node { op: Operation::Tpc(bound.launch(b, slots.online_softmax, &sm_args)?), after: n_qk });
                let pv0_ops = Dense::attn_values(16, PV_CHUNK).products([s_probs0, v0, s_pv0])?;
                let pv1_ops = Dense::attn_values(16, PV_CHUNK).products([s_probs1, v1, s_pv1])?;
                let mut n_pv = Vec::new();
                for op in pv0_ops.into_iter().chain(pv1_ops) {
                    let id = nodes.len();
                    nodes.push(Node { op, after: vec![n_sm] });
                    n_pv.push(id);
                }
                let acc_args = texts.programs[slots.online_accum_first].args(&[
                    s_pv0, s_pv1, s_ml, s_acc_o_in, s_acc_ml_in, s_acc_o_out, s_acc_ml_out,
                ])?;
                let n_acc = nodes.len();
                nodes.push(Node { op: Operation::Tpc(bound.launch(b, slots.online_accum_first, &acc_args)?), after: n_pv });
                let ag_args = texts.programs[slots.attn_gate_f32].args(&[s_acc_o_out, s_gate, s_aoflat])?;
                nodes.push(Node { op: Operation::Tpc(bound.launch(b, slots.attn_gate_f32, &ag_args)?), after: vec![n_acc] });
            }
            Ok(nodes)
        })?;
        session.run(&attn_dag)?;
        let got_ao = download(&mut session, s_aoflat)?;
        session.release(attn_dag)?;
        report_stage(
            &format!("7. QK+softmax+PV+attn_gate ({tag})"),
            &got_ao,
            &read_bf16_row(&ref_dir.join(format!("{tag}_attn_gated.bf16")), 3, Q_DIM as usize)?,
            0.1,
            0.9998,
        )?;
    }

    {
        upload(&mut session, s_aoflat, &read_bf16_row(&ref_dir.join("L0_attn_gated.bf16"), 3, Q_DIM as usize)?)?;
        upload(&mut session, s_w_o, require_bf16(&store, &format!("{prefix}layers.0.self_attn.o_proj.weight"))?)?;
        let dag = session.prepare(|_| {
            Ok(vec![Node {
                op: Dense::bf16_nk(1, Q_DIM, HIDDEN).products([s_aoflat, s_w_o, s_y])?.pop().unwrap(),
                after: vec![],
            }])
        })?;
        session.run(&dag)?;
        let got = download(&mut session, s_y)?;
        session.release(dag)?;
        report_stage("8. MME o_proj [6656, 4096]", &got, &read_bf16_row(&ref_dir.join("L0_o_proj.bf16"), 3, HIDDEN as usize)?, 0.1, 0.9999)?;
    }

    {
        upload(&mut session, s_x, &read_bf16_row(&ref_dir.join("L0_o_proj.bf16"), 3, HIDDEN as usize)?)?;
        upload(&mut session, s_res, &read_bf16_row(&ref_dir.join("embed_out.bf16"), 3, HIDDEN as usize)?)?;
        upload(&mut session, s_w_norm, require_bf16(&store, &format!("{prefix}layers.0.post_attention_layernorm.weight"))?)?;
        let dag = session.prepare(|b| {
            let args = texts.programs[slots.post_norm_add].args(&[s_x, s_w_norm, s_res, s_y])?;
            Ok(vec![Node {
                op: Operation::Tpc(bound.launch(b, slots.post_norm_add, &args)?),
                after: vec![],
            }])
        })?;
        session.run(&dag)?;
        let got = download(&mut session, s_y)?;
        session.release(dag)?;
        report_stage("9. mg_post_norm_add (eps=1e-8)", &got, &read_bf16_row(&ref_dir.join("L0_after_attn_res.bf16"), 3, HIDDEN as usize)?, 0.1, 0.9999)?;
    }

    {
        upload(&mut session, s_x, &read_bf16_row(&ref_dir.join("L0_pre_ff_norm.bf16"), 3, HIDDEN as usize)?)?;
        upload(&mut session, s_w_mg, require_bf16(&store, &format!("{prefix}layers.0.mlp.gate_proj.weight"))?)?;
        upload(&mut session, s_w_mu, require_bf16(&store, &format!("{prefix}layers.0.mlp.up_proj.weight"))?)?;
        upload(&mut session, s_w_md, require_bf16(&store, &format!("{prefix}layers.0.mlp.down_proj.weight"))?)?;
        let dag = session.prepare(|b| {
            let n0 = Node {
                op: Dense::bf16_nk(1, HIDDEN, INTER).products([s_x, s_w_mg, s_mg])?.pop().unwrap(),
                after: vec![],
            };
            let n1 = Node {
                op: Dense::bf16_nk(1, HIDDEN, INTER).products([s_x, s_w_mu, s_mu])?.pop().unwrap(),
                after: vec![],
            };
            let sw_args = texts.programs[slots.swiglu].args(&[s_mg, s_mu, s_mact])?;
            let n2 = Node {
                op: Operation::Tpc(bound.launch(b, slots.swiglu, &sw_args)?),
                after: vec![0, 1],
            };
            let n3 = Node {
                op: Dense::bf16_nk(1, INTER, HIDDEN).products([s_mact, s_w_md, s_y])?.pop().unwrap(),
                after: vec![2],
            };
            Ok(vec![n0, n1, n2, n3])
        })?;
        session.run(&dag)?;
        let got_act = download(&mut session, s_mact)?;
        let got_dn = download(&mut session, s_y)?;
        session.release(dag)?;
        report_stage("10. MME mlp_gu + mg_swiglu_bf16", &got_act, &read_bf16_row(&ref_dir.join("L0_mlp_act.bf16"), 3, INTER as usize)?, 0.2, 0.9998)?;
        report_stage("11. MME mlp.down_proj [6656, 19968]", &got_dn, &read_bf16_row(&ref_dir.join("L0_mlp_down.bf16"), 3, HIDDEN as usize)?, 0.5, 0.9998)?;
    }

    {
        let lm_src = require_bf16(&store, "lm_head.weight")?;
        let off = s_vocab_w.address() - base;
        for (i, ch) in lm_src.chunks(16 << 20).enumerate() {
            session.upload_range(hbm, off + (i * (16 << 20)) as u64, ch)?;
        }
        let pad = (VOCAB_PAD as usize - VOCAB) * HIDDEN as usize * 2;
        session.upload_range(hbm, off + lm_src.len() as u64, &vec![0u8; pad])?;

        upload(&mut session, s_x, &read_bf16_row(&ref_dir.join("final_norm_out.bf16"), 3, HIDDEN as usize)?)?;
        let dag = session.prepare(|b| {
            let n0 = Node {
                op: Dense::bf16_nk(1, HIDDEN, VOCAB_PAD).products([s_x, s_vocab_w, s_lraw])?.pop().unwrap(),
                after: vec![],
            };
            let sc_args = texts.programs[slots.logit_softcap].args(&[s_lraw, s_lout])?;
            let n1 = Node {
                op: Operation::Tpc(bound.launch(b, slots.logit_softcap, &sc_args)?),
                after: vec![0],
            };
            Ok(vec![n0, n1])
        })?;
        session.run(&dag)?;
        let got_raw = &download(&mut session, s_lraw)?[..VOCAB * 2];
        let got_cap = &download(&mut session, s_lout)?[..VOCAB * 2];
        session.release(dag)?;
        report_stage("12. MME lm_head [202240, 6656]", got_raw, &read_bf16_row(&ref_dir.join("logits_raw_last.bf16"), 0, VOCAB)?, 1.5, 0.9999)?;
        report_stage("13. mg_logit_softcap (mult+tanh)", got_cap, &read_bf16_row(&ref_dir.join("logits_final_last.bf16"), 0, VOCAB)?, 0.25, 0.9999)?;
    }

    session.close()?;
    println!("=== Step 3 PASSED ===");
    Ok(())
}

fn run_step4_full_model_check(
    model_dir: &Path,
    ref_dir: &Path,
    kernels_dir: &Path,
    h6_path: &Path,
    spec: &crate::model_spec::ModelSpec,
    live: &crate::live_report::LiveReporter,
) -> Result<()> {
    println!("=== Step 4: Layer 0, Layer 3, and all 52 layers Direct-SCAL verification ===");
    let t0 = Instant::now();
    let mut model = ResidentModel::open_and_load(model_dir, kernels_dir, h6_path, spec, live)?;
    live.set_phase("verify", "running Step 4 52-layer check");
    println!("Loaded full 52-layer BF16 model to HBM in {:.2}s", t0.elapsed().as_secs_f64());

    let prompt = [200000u32, 9906, 11, 1917];
    let sc = model.layout.scratch;
    let base = model.layout.base;

    let mut l0_out = Vec::new();
    let mut l3_out = Vec::new();
    let t_run = Instant::now();
    for (pos, &tok) in prompt.iter().enumerate() {
        model.session.upload_range(
            model.hbm,
            sc.tok_id.address() - base,
            &(tok as i32).to_le_bytes(),
        )?;
        model.session.upload_range(
            model.hbm,
            sc.cursor.address() - base,
            &(pos as i32).to_le_bytes(),
        )?;
        model.session.run(&model.embed_dag)?;
        for l in 0..N_LAYERS {
            let mut seq = Vec::with_capacity(8);
            model.layer_plans[l].append(1, &model.shared_t1, &model.stage_dags, &mut seq);
            model.session.run_sequence(&seq)?;
            if pos == prompt.len() - 1 && l == 0 {
                l0_out = model
                    .session
                    .download_range(model.hbm, sc.res_c.address() - base, sc.res_c.bytes())?;
            }
            if pos == prompt.len() - 1 && l == 3 {
                l3_out = model
                    .session
                    .download_range(model.hbm, sc.res_c.address() - base, sc.res_c.bytes())?;
            }
        }
        if pos == prompt.len() - 1 {
            model.session.run(&model.readout_dag)?;
        }
    }
    let elapsed_ms = t_run.elapsed().as_secs_f64() * 1e3;
    println!(
        "Ran 4-token prompt through all 52 layers in {:.2} ms ({:.2} ms/tok)",
        elapsed_ms,
        elapsed_ms / prompt.len() as f64
    );

    report_stage(
        "Layer 0 full output (sliding+RoPE)",
        &l0_out,
        &read_bf16_row(&ref_dir.join("L0_out.bf16"), 3, HIDDEN as usize)?,
        1.5,
        0.9995,
    )?;
    report_stage(
        "Layer 3 full output (full+NoPE)",
        &l3_out,
        &read_bf16_row(&ref_dir.join("L3_out.bf16"), 3, HIDDEN as usize)?,
        3.0,
        0.999,
    )?;

    let got_logits = model.read_logits_f32()?;
    let want_logits = read_f32_vec(&ref_dir.join("logits_final_last.f32"), VOCAB)?;
    let m = compare_f32(&got_logits, &want_logits);
    println!(
        "52-layer final logits: max_abs={:.6} mean_abs={:.6} cos_sim={:.7}",
        m.max_abs, m.mean_abs, m.cos_sim
    );

    let mut ranked: Vec<(usize, f32)> = got_logits.iter().copied().enumerate().collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    println!("Direct-SCAL Top-5: {:?}", &ranked[..5]);

    let mut ref_ranked: Vec<(usize, f32)> = want_logits.iter().copied().enumerate().collect();
    ref_ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    println!("CPU Ref     Top-5: {:?}", &ref_ranked[..5]);

    model.close()?;

    if ranked[0].0 != ref_ranked[0].0 {
        return Err(format!(
            "top-1 token mismatch: got {} ({:.4}), expected {} ({:.4})",
            ranked[0].0, ranked[0].1, ref_ranked[0].0, ref_ranked[0].1
        )
        .into());
    }
    println!("=== Step 4 PASSED (top-1 token {} matches CPU reference!) ===", ranked[0].0);
    Ok(())
}

pub fn verify_stage3_and_4(
    model_dir: &Path,
    ref_dir: &Path,
    kernels_dir: &Path,
    h6_path: &Path,
) -> Result<()> {
    let spec = crate::engine::model_spec(model_dir)?;
    let _mg = crate::engine::muse_glimmer::require_spec(&spec)?;
    let live = crate::live_report::LiveReporter::for_active_device(model_dir);
    live.set_phase("verify", "running Step 3 kernel/GEMM checks");
    run_step3_unit_checks(model_dir, ref_dir, kernels_dir, h6_path, &spec.text_prefix)?;
    live.set_phase("loading", "loading Step 4 52-layer model");
    run_step4_full_model_check(model_dir, ref_dir, kernels_dir, h6_path, &spec, &live)?;
    live.set_phase("closing", "finished Muse Glimmer Direct verify");
    Ok(())
}
