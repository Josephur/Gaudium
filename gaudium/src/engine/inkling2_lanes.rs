//! Parallel lanes (`--parallel N`) for the Intel Gaudi 2 Inkling 2 engine:
//! - Batched decode step graph builder (`K = 0` greedy/sampled and MTP verify trunk keeping
//!   taps across `sum(t_j)` rows, sharing weights and merging routed experts via `gaudium_ik_w4_plan`).
//! - Batched MTP context (`g_ik_mtp_ctx_B{b}`) and block+Markov RNN drafter (`g_ik_mtp_block_B{b}`).
//! - Per-lane device arena accounting (`IkLanePlan`, wired to `ikl_lane_bytes`, `ikl_lanes_total`,
//!   `ikl_lanes_fit`, `ikl_lanes_shortfall`, `ikl_batch_routed_rows_ok`), itemised `MemReport`,
//!   and the `LaneTable`-driven `serve` loop with `IkReuse` snapshot gating (`ikl_pick_resume`)
//!   and exclusive vision admission. Prompts are prefilled slice by slice through the shared
//!   driver (`engine::lane_slices`), so decoding lanes keep stepping while another lane's prompt
//!   is in.

use super::*;
use super::mtp::{layer_linear_as, mtp_linear_as, rms_as, rope, MtpGeom, DH};
use crate::engine::sampler::{append_sampler_as, is_sampler_param, SamplerAt, SAMP_F, SAMP_I};
use crate::verified::{
    ikl_batch_routed_rows_ok, ikl_lane_bytes, ikl_lane_io_arena, ikl_lane_kv_arena,
    ikl_lane_ring_arena, ikr_plan_len, MtpW,
};
#[cfg(test)]
use crate::engine::sampler::SAMP_RSEL;
#[cfg(test)]
use crate::verified::{ikl_lanes_fit, ikl_lanes_shortfall, ikl_lanes_total, ln_lanes_fit, ln_spec_batched};

/// Slot tensor name prefix (`s0_`, `s1_`, ...).
pub fn slot_pfx(slot: usize) -> String {
    format!("s{slot}_")
}

fn ts_tag(ts: &[u64]) -> String {
    if ts.iter().all(|&t| t == 1) {
        String::new()
    } else if ts.iter().all(|&t| t == ts[0]) {
        format!("_T{}", ts[0])
    } else {
        let joined: Vec<String> = ts.iter().map(u64::to_string).collect();
        format!("_T{}", joined.join("x"))
    }
}

/// Canonical recipe name for a batched Inkling 2 decode / verify step.
pub fn batched_step_name(
    d: &IkDims,
    ts: &[u64],
    nch: u64,
    sampled: bool,
    keep_taps: bool,
) -> String {
    let prefix = if sampled { "sbstep" } else { "bstep" };
    let taps = if keep_taps { "_MTP" } else { "" };
    format!(
        "g_ik_{prefix}{}{}_B{}_C{nch}_A{}{taps}{}",
        d.step_tag(),
        ts_tag(ts),
        ts.len(),
        d.n_apps,
        d.tap_tag()
    )
}

/// Canonical recipe name for a batched Inkling 2 MTP context projection pass.
pub fn batched_mtp_ctx_name(g: &MtpGeom, ts: &[u64]) -> String {
    let rows = if ts.iter().all(|&t| t == ts[0]) {
        format!("T{}", ts[0])
    } else {
        let joined: Vec<String> = ts.iter().map(u64::to_string).collect();
        format!("T{}", joined.join("x"))
    };
    format!(
        "g_ik_mtp_ctx{}_B{}_{rows}_C{}_R{}",
        if g.fp8_layers { "_F8" } else { "" },
        ts.len(),
        g.max_chunks,
        g.ring
    )
}

/// Canonical recipe name for a batched Inkling 2 MTP block + Markov RNN drafter pass.
pub fn batched_mtp_block_name(g: &MtpGeom, b: usize, nch: u64, sampled: bool) -> String {
    let f8 = match (g.fp8_layers, g.fp8_head) {
        (true, true) => "_F8LH",
        (true, false) => "_F8L",
        _ => "",
    };
    format!(
        "g_ik_mtp_{}{f8}_B{b}_Blk{}_C{nch}_R{}_X{}",
        if sampled { "sblock" } else { "block" },
        g.c.block,
        g.ring,
        g.ctx_rows
    )
}

fn split_cols(
    gb: &mut GraphBuilder,
    x: TensorId,
    dt: SynDataType,
    height: u64,
    counts: &[u64],
    tag: &str,
) -> Vec<TensorId> {
    if counts.len() == 1 {
        return vec![x];
    }
    let parts: Vec<TensorId> = counts
        .iter()
        .enumerate()
        .map(|(j, &c)| gb.add_intermediate(format!("{tag}_c{j}"), dt, &[height, c]))
        .collect();
    gb.op_split(format!("{tag}_split"), x, &parts, 1);
    parts
}

fn concat_cols(
    gb: &mut GraphBuilder,
    name: &str,
    parts: &[TensorId],
    dt: SynDataType,
    height: u64,
    total: u64,
    persistent: bool,
) -> TensorId {
    debug_assert!(!parts.is_empty());
    if parts.len() == 1 {
        return parts[0];
    }
    let out = if persistent {
        gb.add_persistent_tensor(name, dt, &[height, total])
    } else {
        gb.add_intermediate(name, dt, &[height, total])
    };
    gb.op_concat(format!("{name}_cat"), parts, out, 1);
    out
}

#[allow(clippy::too_many_arguments)]
fn append_ik_gate_batched(
    gb: &mut GraphBuilder,
    d: &IkDims,
    lpfx: &str,
    apfx: &str,
    which: &str,
    h: TensorId,
    jh: u32,
    m: TensorId,
    jm: u32,
    total_rows: u64,
) -> TensorId {
    let hid = d.hid;
    let gin = gb.add_intermediate(format!("{apfx}gi_{which}"), SynDataType::Bf16, &[2 * hid, total_rows]);
    gb.add_node(
        "gaudium_ik_gin",
        format!("{apfx}gin_{which}"),
        &[h, m],
        &[gin],
        &u32_params(&[jh, jm, f32_bits(d.eps)]),
    );
    let gd = ik_linear_as(
        gb,
        gin,
        &format!("{lpfx}W_gd_{which}"),
        2 * hid,
        d.rank,
        total_rows,
        &format!("{apfx}gd_{which}"),
        false,
    );
    let fg = if d.fg_f32 {
        ik_linear_f32_as(
            gb,
            gd,
            &format!("{lpfx}W_gf_{which}"),
            d.rank,
            2 * hid,
            total_rows,
            &format!("{apfx}fg_{which}"),
            false,
        )
    } else {
        ik_linear_as(
            gb,
            gd,
            &format!("{lpfx}W_gf_{which}"),
            d.rank,
            2 * hid,
            total_rows,
            &format!("{apfx}fg_{which}"),
            false,
        )
    };
    let out = gb.add_intermediate(
        format!("{apfx}go_{which}"),
        SynDataType::Float,
        &[hid, total_rows, 1],
    );
    gb.add_node(
        "gaudium_ik_mgate",
        format!("{apfx}mgate_{which}"),
        &[h, m, fg],
        &[out],
        &u32_params(&[jh, jm]),
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn append_ik_routed_moe_batched(
    gb: &mut GraphBuilder,
    d: &IkDims,
    lpfx: &str,
    apfx: &str,
    fmt: packer::IkExpertFmt,
    h2: TensorId,
    rl: TensorId,
    rb: TensorId,
    total_rows: u64,
    routed_plan_cap: Option<u64>,
) -> Result<TensorId, String> {
    let hid = d.hid;
    let i32t = SynDataType::Int32;
    let i8t = SynDataType::Int8;
    let u8t = SynDataType::Uint8;
    let f16t = SynDataType::Fp16;
    let f32t = SynDataType::Float;
    let bf = SynDataType::Bf16;
    let is_w8 = matches!(fmt, packer::IkExpertFmt::W8);
    let gu_tiles = crate::verified::ikr_gu_tiles(d.ef);
    let dn_tiles = crate::verified::ikr_dn_tiles(hid);
    let gu_ext = packer::routed_layer_extents(fmt, hid, gu_tiles, d.ne)?;
    let dn_ext = packer::routed_layer_extents(fmt, d.ef, dn_tiles, d.ne)?;

    let rids = gb.add_intermediate(format!("{apfx}rids"), i32t, &[d.ek, total_rows]);
    let rw = gb.add_intermediate(format!("{apfx}rw"), f32t, &[d.ek, total_rows]);
    gb.add_node(
        "gaudium_ik_route_r",
        format!("{apfx}route"),
        &[rl, rb],
        &[rids, rw],
        &u32_params(&[d.ek as u32, f32_bits(d.route_scale)]),
    );
    let needed = ikr_plan_len(d.ek, total_rows)
        .ok_or_else(|| "ikr_plan_len overflow in batched routed step".to_string())?;
    let plan_len = align_up(needed, 64);
    let cap = routed_plan_cap.unwrap_or(plan_len);
    if !ikl_batch_routed_rows_ok(d.ek, total_rows, cap) {
        return Err(format!(
            "batched routed MoE dispatch plan exceeds buffer capacity: ikr_plan_len({}, {})={needed} > cap={cap}",
            d.ek, total_rows
        ));
    }
    let plan = gb.add_intermediate(format!("{apfx}plan"), i32t, &[plan_len]);
    gb.add_node(
        "gaudium_ik_w4_plan",
        format!("{apfx}plan_node"),
        &[rids],
        &[plan],
        &u32_params(&[d.ne as u32]),
    );
    let xq = gb.add_intermediate(
        format!("{apfx}exq"),
        i8t,
        &[256, crate::verified::ik_f8_row_scales(hid), total_rows],
    );
    let xs = gb.add_intermediate(format!("{apfx}exs"), f32t, &[64, gu_ext.nblk, total_rows]);
    gb.add_node(
        if is_w8 {
            "gaudium_ik_w8_q8"
        } else {
            "gaudium_ik_w4_q8"
        },
        format!("{apfx}q8"),
        &[h2],
        &[xq, xs],
        &[],
    );
    let w13_c = gb.get_or_add_persistent_tensor(
        format!("{lpfx}W13_c"),
        if is_w8 { i8t } else { u8t },
        &gu_ext.code_dims,
    );
    let w13_s = gb.get_or_add_persistent_tensor(format!("{lpfx}W13_s"), f16t, &gu_ext.scale_dims);
    let w2_c = gb.get_or_add_persistent_tensor(
        format!("{lpfx}W2_c"),
        if is_w8 { i8t } else { u8t },
        &dn_ext.code_dims,
    );
    let w2_s = gb.get_or_add_persistent_tensor(format!("{lpfx}W2_s"), f16t, &dn_ext.scale_dims);
    let hq = gb.add_intermediate(format!("{apfx}hq"), i8t, &[256, d.ef / 16, d.ek, total_rows]);
    let hs = gb.add_intermediate(
        format!("{apfx}hs"),
        f32t,
        &[64, dn_ext.nblk, d.ek, total_rows],
    );
    let my = gb.add_intermediate(format!("{apfx}my"), f32t, &[hid, d.ek, total_rows]);
    if is_w8 {
        gb.add_node(
            "gaudium_ik_w8_gu",
            format!("{apfx}gu"),
            &[xq, xs, plan, w13_c, w13_s],
            &[hq, hs],
            &u32_params(&[f32_bits(d.gate_cap), f32_bits(d.up_cap)]),
        );
        gb.add_node(
            "gaudium_ik_w8_dn",
            format!("{apfx}dn"),
            &[hq, hs, plan, w2_c, w2_s],
            &[my],
            &[],
        );
    } else {
        let lut = gb.get_or_add_persistent_tensor("ik_nvfp4_lut", i8t, &[256]);
        gb.add_node(
            "gaudium_ik_w4_gu",
            format!("{apfx}gu"),
            &[xq, xs, plan, w13_c, w13_s, lut],
            &[hq, hs],
            &u32_params(&[f32_bits(d.gate_cap), f32_bits(d.up_cap)]),
        );
        gb.add_node(
            "gaudium_ik_w4_dn",
            format!("{apfx}dn"),
            &[hq, hs, plan, w2_c, w2_s, lut],
            &[my],
            &[],
        );
    }
    let mo = gb.add_intermediate(format!("{apfx}mo"), bf, &[hid, total_rows]);
    gb.add_node(
        "gaudium_ik_w4_comb",
        format!("{apfx}comb"),
        &[my, rw],
        &[mo],
        &u32_params(&[d.ek as u32]),
    );
    Ok(mo)
}

#[allow(clippy::too_many_arguments)]
fn append_ik_dense_moe_batched(
    gb: &mut GraphBuilder,
    d: &IkDims,
    lpfx: &str,
    apfx: &str,
    h2: TensorId,
    rl: TensorId,
    rb: TensorId,
    total_rows: u64,
) -> Result<TensorId, String> {
    let wide = crate::verified::ikh_stack(d.ef, d.ne)
        .ok_or_else(|| format!("dense expert width {} * {} overflows u64", d.ne, d.ef))?;
    let wd2 = gb.add_intermediate(
        format!("{apfx}wd2"),
        SynDataType::Float,
        &[d.ne / 2, 2, total_rows],
    );
    gb.add_node(
        "gaudium_ik_route",
        format!("{apfx}route"),
        &[rl, rb],
        &[wd2],
        &u32_params(&[d.ek as u32, f32_bits(d.route_scale)]),
    );
    let g = ik_linear_as(
        gb,
        h2,
        &format!("{lpfx}W_gate"),
        d.hid,
        wide,
        total_rows,
        &format!("{apfx}g"),
        false,
    );
    let u = ik_linear_as(
        gb,
        h2,
        &format!("{lpfx}W_up"),
        d.hid,
        wide,
        total_rows,
        &format!("{apfx}u"),
        false,
    );
    let act = gb.add_intermediate(format!("{apfx}act"), SynDataType::Bf16, &[wide, total_rows]);
    gb.add_node(
        "gaudium_ik_moe_act",
        format!("{apfx}moe_act"),
        &[g, u, wd2],
        &[act],
        &u32_params(&[d.ef as u32, f32_bits(d.gate_cap), f32_bits(d.up_cap)]),
    );
    Ok(ik_linear_as(
        gb,
        act,
        &format!("{lpfx}W_down"),
        wide,
        d.hid,
        total_rows,
        &format!("{apfx}mo"),
        false,
    ))
}

#[allow(clippy::too_many_arguments)]
fn append_ik_app_batched(
    gb: &mut GraphBuilder,
    d: &IkDims,
    lpfx: &str,
    apfx: &str,
    x_in: TensorId,
    x_in_s: &[TensorId],
    states: [TensorId; 4],
    msg: Option<([TensorId; 4], TensorId, TensorId)>,
    cursors: &[TensorId],
    tau: TensorId,
    kind: IkKind,
    ts: &[u64],
    nch: u64,
    keep_out: bool,
    routed_plan_cap: Option<u64>,
) -> Result<(TensorId, Vec<TensorId>), String> {
    let hid = d.hid;
    let total_rows: u64 = ts.iter().copied().sum();
    let b_slots = ts.len();
    let f32t = SynDataType::Float;
    let bf = SynDataType::Bf16;
    let sliding = kind.sliding;
    let ctl = gb.get_or_add_persistent_tensor(format!("{apfx}ctl"), SynDataType::Int32, &[8]);
    let mix_params = u32_params(&[f32_bits(d.eps_mix()), f32_bits((hid as f32).powf(-0.5))]);

    let msgs = msg.as_ref().map(|(p, ph, ctlp)| {
        let q = gb.get_or_add_persistent_tensor(format!("{lpfx}q_msg"), f32t, &[hid, 4]);
        let m = gb.add_intermediate(format!("{apfx}msg"), f32t, &[hid, total_rows, 4]);
        gb.add_node(
            "gaudium_ik_mix",
            format!("{apfx}mix_msg"),
            &[p[0], p[1], p[2], p[3], *ph, q, *ctlp],
            &[m],
            &mix_params,
        );
        m
    });

    let nq = if sliding { 1 } else { 3 };
    let q_attn = gb.get_or_add_persistent_tensor(format!("{lpfx}q_attn"), f32t, &[hid, nq]);
    let ha = gb.add_intermediate(format!("{apfx}ha"), f32t, &[hid, total_rows, nq]);
    gb.add_node(
        "gaudium_ik_mix",
        format!("{apfx}mix_attn"),
        &[states[0], states[1], states[2], states[3], x_in, q_attn, ctl],
        &[ha],
        &mix_params,
    );

    let mut xin = [TensorId(0); 3];
    for (j, which) in ["q", "k", "v"].into_iter().enumerate() {
        let jh = if sliding { 0 } else { j as u32 };
        if j > 0 && sliding && msgs.is_none() {
            xin[j] = xin[0];
            continue;
        }
        let (src, js) = match msgs {
            Some(m) => (
                append_ik_gate_batched(gb, d, lpfx, apfx, which, ha, jh, m, j as u32, total_rows),
                0,
            ),
            None => (ha, jh),
        };
        let w = gb.get_or_add_persistent_tensor(format!("{lpfx}w_{which}"), bf, &[hid]);
        // Keep exact `{apfx}x{which}` name so FP8 scale tensors match `A{a}_x{q,k,v}_{cs,sa}`.
        let y = gb.add_intermediate(format!("{apfx}x{which}"), bf, &[hid, total_rows]);
        gb.add_node(
            "gaudium_ik_norm",
            format!("{apfx}norm_{which}"),
            &[src, w],
            &[y],
            &u32_params(&[js, f32_bits(d.eps)]),
        );
        xin[j] = y;
    }

    // Shared attention projections over all slots.
    let kxw = d.kxw(sliding);
    let qx = ik_attn_linear_as(gb, xin[0], &format!("{lpfx}W_qx"), hid, d.qw, total_rows, &format!("{apfx}qx"), false);
    let sink = ik_linear_as(gb, xin[0], &format!("{lpfx}W_sink"), hid, d.nh, total_rows, &format!("{apfx}sink"), false);
    let kx = ik_attn_linear_as(gb, xin[1], &format!("{lpfx}W_kx"), hid, kxw, total_rows, &format!("{apfx}kx"), false);
    let vx = ik_attn_linear_as(gb, xin[2], &format!("{lpfx}W_vx"), hid, kxw, total_rows, &format!("{apfx}vx"), false);

    let qx_s = split_cols(gb, qx, bf, d.qw, ts, &format!("{apfx}qx"));
    let sink_s = split_cols(gb, sink, bf, d.nh, ts, &format!("{apfx}sink"));
    let kx_s = split_cols(gb, kx, bf, kxw, ts, &format!("{apfx}kx"));
    let vx_s = split_cols(gb, vx, bf, kxw, ts, &format!("{apfx}vx"));

    let kvw = 128 * d.nkv;
    let kv_dt = if d.kv_fp8 { SynDataType::Fp8_143 } else { bf };
    let (c, nchx) = if sliding { (d.ring, 1) } else { (IK_CHUNK, nch) };
    let kv_b = d.nkv * nchx;
    let ng = d.nh / 8;

    let qsc = gb.get_or_add_persistent_tensor(format!("{lpfx}qsc"), f32t, &[128, d.nh]);
    let rsc = gb.get_or_add_persistent_tensor(format!("{lpfx}rsc"), f32t, &[128, ng]);
    let kcw = gb.get_or_add_persistent_tensor(format!("{lpfx}kcw"), f32t, &[kvw, d.taps]);
    let vcw = gb.get_or_add_persistent_tensor(format!("{lpfx}vcw"), f32t, &[kvw, d.taps]);
    let isd_kv = if sliding {
        ((d.taps + 1) as f32).powf(-0.5)
    } else {
        ((2 * d.taps + 1) as f32).powf(-0.5)
    };
    let mut qprep_params = vec![
        0,
        d.nkv as u32,
        ik_rel_off(d.nh) as u32,
        u32::from(!sliding),
        f32_bits(d.qk_clip),
        f32_bits(d.rel_clip),
    ];
    if d.kv_fp8 {
        qprep_params.push(f32_bits(if sliding { d.kv_q_mul_s } else { d.kv_q_mul_g }));
    }
    let mut kvprep_params = vec![
        0,
        u32::from(sliding),
        u32::from(!sliding),
        kvw as u32,
        f32_bits(isd_kv),
        f32_bits(d.qk_clip),
    ];
    if d.kv_fp8 {
        kvprep_params.push(f32_bits(d.kv_k_mul));
        kvprep_params.push(f32_bits(d.kv_v_mul));
    }

    // Per-slot KV/history save + qprep + kvprep; collect `rs_s` to run `PROJ` once.
    let mut qb_s = Vec::with_capacity(b_slots);
    let mut rs_s = Vec::with_capacity(b_slots);
    let mut kc_s = Vec::with_capacity(b_slots);
    let mut vc_s = Vec::with_capacity(b_slots);
    for (j, &t_j) in ts.iter().enumerate() {
        let sa = format!("{}{apfx}", slot_pfx(j));
        let kraw = gb.get_or_add_persistent_tensor(format!("{sa}kraw"), bf, &[kvw, d.hist]);
        let vraw = gb.get_or_add_persistent_tensor(format!("{sa}vraw"), bf, &[kvw, d.hist]);
        gb.mark_kept(kraw);
        gb.mark_kept(vraw);
        gb.add_node("gaudium_ik_save", format!("{sa}save_k"), &[kx_s[j], cursors[j]], &[kraw], &u32_params(&[0]));
        gb.add_node("gaudium_ik_save", format!("{sa}save_v"), &[vx_s[j], cursors[j]], &[vraw], &u32_params(&[0]));

        // (a tapped query block is exposed by the step graph: `IkDims::insight`)
        let qb = gb.add_intermediate(format!("{sa}qb"), kv_dt, &[128, d.gq * t_j, kv_b]);
        let rs = gb.add_intermediate(format!("{sa}rs"), bf, &[128, ng * t_j]);
        gb.add_node(
            "gaudium_ik_qprep",
            format!("{sa}qprep"),
            &[qx_s[j], qsc, rsc, tau, cursors[j]],
            &[qb, rs],
            &u32_params(&qprep_params),
        );

        let (kk, vk) = if sliding { ("kring", "vring") } else { ("kcache", "vcache") };
        let kc = gb.get_or_add_persistent_tensor(format!("{sa}{kk}"), kv_dt, &[128, c, kv_b]);
        let vc = gb.get_or_add_persistent_tensor(format!("{sa}{vk}"), kv_dt, &[128, c, kv_b]);
        gb.mark_kept(kc);
        gb.mark_kept(vc);
        gb.add_node(
            "gaudium_ik_kvprep",
            format!("{sa}kvprep"),
            &[kraw, vraw, kx_s[j], vx_s[j], kcw, vcw, cursors[j]],
            &[kc, vc],
            &u32_params(&kvprep_params),
        );
        qb_s.push(qb);
        rs_s.push(rs);
        kc_s.push(kc);
        vc_s.push(vc);
    }

    // Shared `L<l>_PROJ` bias projection across all `ng * total_rows`.
    let rs_all = concat_cols(gb, &format!("{apfx}rs"), &rs_s, bf, 128, ng * total_rows, false);
    let rs3 = ik_view(gb, rs_all, &format!("{apfx}rs3"), bf, &[128, ng * total_rows, 1]);
    let proj = gb.get_or_add_persistent_tensor(format!("{lpfx}PROJ"), bf, &[128, 8 * d.bw, 1]);
    let bias3 = gb.add_intermediate(format!("{apfx}bias3"), f32t, &[8 * d.bw, ng * total_rows, 1]);
    gb.op_batch_gemm(format!("{apfx}bias_gemm"), rs3, proj, bias3, false, true);
    let bias_all = ik_view(gb, bias3, &format!("{apfx}bias"), f32t, &[8 * d.bw, ng * total_rows]);
    let bias_counts: Vec<u64> = ts.iter().map(|&t| ng * t).collect();
    let bias_s = split_cols(gb, bias_all, f32t, 8 * d.bw, &bias_counts, &format!("{apfx}bias"));

    // Per-slot attention score, softmax, PV, combine.
    let score_scale = if d.kv_fp8 {
        let qmul = if sliding { d.kv_q_mul_s } else { d.kv_q_mul_g };
        128f32.powf(-0.5) / (qmul * d.kv_k_mul)
    } else {
        128f32.powf(-0.5)
    };
    let mut comb_params = vec![nchx as u32, ik_gate_off(d.nh) as u32];
    if d.kv_fp8 {
        comb_params.push(f32_bits(1.0 / (d.kv_p_mul * d.kv_v_mul)));
    }
    let core_w = ik_heads_width(d.nh);
    let mut core_s = Vec::with_capacity(b_slots);
    for (j, &t_j) in ts.iter().enumerate() {
        let sa = format!("{}{apfx}", slot_pfx(j));
        let r_j = d.gq * t_j;
        let scores = gb.add_intermediate(format!("{sa}scores"), f32t, &[c, r_j, kv_b]);
        gb.op_batch_gemm(format!("{sa}qk"), qb_s[j], kc_s[j], scores, false, true);
        let pm = gb.add_intermediate(format!("{sa}P"), kv_dt, &[c, r_j, kv_b]);
        let stats = gb.add_intermediate(format!("{sa}stats"), f32t, &[64, 2, r_j, kv_b]);
        let mut soft_params = vec![
            t_j as u32,
            0,
            if sliding { d.window as u32 } else { 0 },
            u32::from(sliding),
            nchx as u32,
            d.gq as u32,
            d.boff as u32,
            f32_bits(score_scale),
        ];
        if d.kv_fp8 {
            soft_params.push(f32_bits(d.kv_p_mul));
        }
        gb.add_node(
            "gaudium_ik_softmax",
            format!("{sa}softmax"),
            &[scores, bias_s[j], cursors[j]],
            &[pm, stats],
            &u32_params(&soft_params),
        );
        let ao_part = gb.add_intermediate(format!("{sa}ao_part"), f32t, &[128, r_j, kv_b]);
        gb.op_batch_gemm(format!("{sa}pv"), pm, vc_s[j], ao_part, false, false);
        let core_j = gb.add_intermediate(format!("{sa}core"), bf, &[core_w, t_j]);
        gb.add_node(
            "gaudium_ik_combine",
            format!("{sa}combine"),
            &[ao_part, stats, qx_s[j], sink_s[j]],
            &[core_j],
            &u32_params(&comb_params),
        );
        core_s.push(core_j);
    }

    // Shared `W_o` output projection. Keep `{apfx}core` name for FP8 scale compatibility.
    let core = if b_slots == 1 {
        let renamed = gb.add_intermediate(format!("{apfx}core"), bf, &[core_w, total_rows]);
        gb.op_reshape(format!("{apfx}core_view"), core_s[0], renamed);
        renamed
    } else {
        concat_cols(gb, &format!("{apfx}core"), &core_s, bf, core_w, total_rows, false)
    };
    let attn = ik_attn_linear_as(gb, core, &format!("{lpfx}W_o"), core_w, hid, total_rows, &format!("{apfx}attn"), false);
    let attn_s = split_cols(gb, attn, bf, hid, ts, &format!("{apfx}attn"));

    // Per-slot attn conv -> `resid`, concatenated back for shared MLP.
    let isd = ((d.taps + 1) as f32).powf(-0.5);
    let acw = gb.get_or_add_persistent_tensor(format!("{lpfx}acw"), f32t, &[hid, d.taps]);
    let mut resid_s = Vec::with_capacity(b_slots);
    for (j, &t_j) in ts.iter().enumerate() {
        let sa = format!("{}{apfx}", slot_pfx(j));
        let araw = gb.get_or_add_persistent_tensor(format!("{sa}araw"), bf, &[hid, d.hist]);
        gb.mark_kept(araw);
        gb.add_node("gaudium_ik_save", format!("{sa}save_a"), &[attn_s[j], cursors[j]], &[araw], &u32_params(&[0]));
        let resid_j = gb.add_intermediate(format!("{sa}resid"), f32t, &[hid, t_j]);
        gb.add_node(
            "gaudium_ik_conv",
            format!("{sa}conv_a"),
            &[araw, acw, x_in_s[j], ctl, cursors[j]],
            &[resid_j],
            &u32_params(&[0, f32_bits(isd)]),
        );
        resid_s.push(resid_j);
    }
    let resid = concat_cols(gb, &format!("{apfx}resid"), &resid_s, f32t, hid, total_rows, false);

    // Shared MLP mix, gate, norm, router, and MoE (routed unioned via `gaudium_ik_w4_plan`).
    let q_mlp = gb.get_or_add_persistent_tensor(format!("{lpfx}q_mlp"), f32t, &[hid, 1]);
    let hm = gb.add_intermediate(format!("{apfx}hm"), f32t, &[hid, total_rows, 1]);
    gb.add_node(
        "gaudium_ik_mix",
        format!("{apfx}mix_mlp"),
        &[states[0], states[1], states[2], states[3], resid, q_mlp, ctl, x_in],
        &[hm],
        &mix_params,
    );
    let hsrc = match msgs {
        Some(m) => append_ik_gate_batched(gb, d, lpfx, apfx, "mlp", hm, 0, m, 3, total_rows),
        None => hm,
    };
    let w_mlp = gb.get_or_add_persistent_tensor(format!("{lpfx}w_mlp"), bf, &[hid]);
    let h2 = gb.add_intermediate(format!("{apfx}h2"), bf, &[hid, total_rows]);
    gb.add_node(
        "gaudium_ik_norm",
        format!("{apfx}norm_mlp"),
        &[hsrc, w_mlp],
        &[h2],
        &u32_params(&[0, f32_bits(d.eps)]),
    );
    let rl = ik_linear_as(gb, h2, &format!("{lpfx}W_router"), hid, d.ne, total_rows, &format!("{apfx}rl"), false);
    let rb = gb.get_or_add_persistent_tensor(format!("{lpfx}rb"), f32t, &[d.ne]);
    let mo = match kind.expert_fmt {
        Some(fmt) => append_ik_routed_moe_batched(gb, d, lpfx, apfx, fmt, h2, rl, rb, total_rows, routed_plan_cap)?,
        None => append_ik_dense_moe_batched(gb, d, lpfx, apfx, h2, rl, rb, total_rows)?,
    };

    // Per-slot MoE conv -> `out`.
    let mo_s = split_cols(gb, mo, bf, hid, ts, &format!("{apfx}mo"));
    let mcw = gb.get_or_add_persistent_tensor(format!("{lpfx}mcw"), f32t, &[hid, d.taps]);
    let out_name = format!("{apfx}out");
    if b_slots == 1 {
        let sa = format!("{}{apfx}", slot_pfx(0));
        let mraw = gb.get_or_add_persistent_tensor(format!("{sa}mraw"), bf, &[hid, d.hist]);
        gb.mark_kept(mraw);
        gb.add_node("gaudium_ik_save", format!("{sa}save_m"), &[mo_s[0], cursors[0]], &[mraw], &u32_params(&[0]));
        let out = if keep_out {
            gb.add_persistent_tensor(&out_name, bf, &[hid, total_rows])
        } else {
            gb.add_intermediate(&out_name, bf, &[hid, total_rows])
        };
        gb.add_node(
            "gaudium_ik_conv",
            format!("{sa}conv_m"),
            &[mraw, mcw, resid_s[0], cursors[0]],
            &[out],
            &u32_params(&[0, f32_bits(isd)]),
        );
        return Ok((out, vec![out]));
    }

    let mut out_s = Vec::with_capacity(b_slots);
    for (j, &t_j) in ts.iter().enumerate() {
        let sa = format!("{}{apfx}", slot_pfx(j));
        let mraw = gb.get_or_add_persistent_tensor(format!("{sa}mraw"), bf, &[hid, d.hist]);
        gb.mark_kept(mraw);
        gb.add_node("gaudium_ik_save", format!("{sa}save_m"), &[mo_s[j], cursors[j]], &[mraw], &u32_params(&[0]));
        let out_j = gb.add_intermediate(format!("{sa}out"), bf, &[hid, t_j]);
        gb.add_node(
            "gaudium_ik_conv",
            format!("{sa}conv_m"),
            &[mraw, mcw, resid_s[j], cursors[j]],
            &[out_j],
            &u32_params(&[0, f32_bits(isd)]),
        );
        out_s.push(out_j);
    }
    Ok((
        concat_cols(gb, &out_name, &out_s, bf, hid, total_rows, keep_out),
        out_s,
    ))
}

#[allow(clippy::too_many_arguments)]
fn append_ik_head_batched(
    gb: &mut GraphBuilder,
    d: &IkDims,
    h_final: TensorId,
    ts: &[u64],
    cursors: &[TensorId],
    sampled: bool,
) -> TensorId {
    let total_rows: u64 = ts.iter().copied().sum();
    // a batched `K = 0` step keeps its raw rows: a slot that asks for logprobs reads its own
    // (`k0_logprob`); a verify's rows stay intermediates
    let kept = ts.iter().all(|&t| t == 1);
    let logits = ik_linear_as(gb, h_final, "W_head", d.hid, d.vocab_pad, total_rows, "logits", kept);
    if !sampled {
        let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, total_rows]);
        gb.add_node(
            "gaudium_ik_argmax",
            "argmax",
            &[logits],
            &[tokens],
            &u32_params(&[d.vocab_out as u32]),
        );
        return tokens;
    }
    let logits_cap = gb.add_intermediate("logits_cap", SynDataType::Bf16, &[d.vocab_pad, total_rows]);
    gb.add_node(
        "gaudium_ik_softcap",
        "softcap",
        &[logits],
        &[logits_cap],
        &u32_params(&[f32_bits(d.logit_softcap), d.vocab_out as u32]),
    );
    let caps = split_cols(gb, logits_cap, SynDataType::Bf16, d.vocab_pad, ts, "logits_cap");
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, total_rows]);
    if ts.len() == 1 {
        let sp = slot_pfx(0);
        let at = SamplerAt {
            base: cursors[0],
            off: 0,
            role: 0,
        };
        let _ = append_sampler_as(
            gb,
            caps[0],
            d.vocab_pad,
            ts[0],
            &at,
            "tokens",
            &format!("{sp}{SAMP_F}"),
            &format!("{sp}{SAMP_I}"),
            Some(tokens),
        );
        return tokens;
    }
    let mut toks = Vec::with_capacity(ts.len());
    for (j, &t_j) in ts.iter().enumerate() {
        let sp = slot_pfx(j);
        let tok_j = gb.add_intermediate(format!("{sp}tokens"), SynDataType::Int32, &[1, t_j]);
        let at = SamplerAt {
            base: cursors[j],
            off: 0,
            role: 0,
        };
        let _ = append_sampler_as(
            gb,
            caps[j],
            d.vocab_pad,
            t_j,
            &at,
            &format!("{sp}tokens"),
            &format!("{sp}{SAMP_F}"),
            &format!("{sp}{SAMP_I}"),
            Some(tok_j),
        );
        toks.push(tok_j);
    }
    gb.op_concat("tokens_cat", &toks, tokens, 1);
    tokens
}

/// Fallible batched decode / verify step builder for `ts.len()` slots (`ts[j]` rows in slot `j`).
#[allow(clippy::too_many_arguments)]
pub fn try_build_batched_step_graph_with_cap(
    d: &IkDims,
    lmax: u64,
    nch: u64,
    ts: &[u64],
    elf_hashes: &[(String, String)],
    sampled: bool,
    keep_taps: bool,
    routed_plan_cap: Option<u64>,
) -> Result<GraphBuilder, String> {
    if ts.is_empty() || ts.iter().any(|&t| t == 0) {
        return Err("batched Inkling 2 step requires >= 1 row per slot".into());
    }
    let total_rows: u64 = ts
        .iter()
        .try_fold(0u64, |acc, &t| crate::verified::ikh_bytes_add(acc, t))
        .ok_or_else(|| "batched Inkling 2 step total_rows overflows u64".to_string())?;
    let mut gb = ik_graph_for(
        d,
        batched_step_name(d, ts, nch, sampled, keep_taps),
        elf_hashes,
    );
    gb.set_noreuse(true);

    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[total_rows]);
    let cursors: Vec<TensorId> = (0..ts.len())
        .map(|j| gb.add_persistent_tensor(format!("{}cursor", slot_pfx(j)), SynDataType::Int32, &[1]))
        .collect();
    let tau = gb.get_or_add_persistent_tensor("tau", SynDataType::Float, &[lmax]);

    // Embed
    let bf = SynDataType::Bf16;
    let table = gb.get_or_add_persistent_tensor("embed", bf, &[d.hid, d.vocab_in]);
    let w_embed = gb.get_or_add_persistent_tensor("w_embed", bf, &[d.hid]);
    let e = gb.add_intermediate("x0g", bf, &[d.hid, total_rows]);
    let keep_x0 = keep_taps && d.keep_srcs.contains(&0);
    let x0 = if keep_x0 {
        gb.add_persistent_tensor("x0", bf, &[d.hid, total_rows])
    } else {
        gb.add_intermediate("x0", bf, &[d.hid, total_rows])
    };
    gb.op_gather_bf16("embed_gather", table, ids, e, 1);
    gb.add_node("gaudium_ga_rmsnorm", "embed_norm", &[e, w_embed], &[x0], &d.eps.to_le_bytes());

    let x0_s = split_cols(&mut gb, x0, bf, d.hid, ts, "x0");
    let mut src = vec![x0];
    let mut src_slots = vec![x0_s];
    let ctl_msg = d
        .run_apps()
        .iter()
        .any(|a| a.msgs)
        .then(|| gb.get_or_add_persistent_tensor("ctl_msg", SynDataType::Int32, &[8]));
    for app in d.run_apps() {
        let w = &d.wires[app.index];
        let x_in = src[w.x_in];
        let x_in_s = &src_slots[w.x_in];
        let st: Vec<TensorId> = w.attn_states.iter().map(|&s| src[s]).collect();
        let msg = match (app.msgs, w.msg_prev) {
            (true, Some(prev)) => {
                let ms: Vec<TensorId> = w.msg_states.iter().map(|&s| src[s]).collect();
                Some((
                    four(&ms, src[prev]),
                    src[prev],
                    ctl_msg.ok_or_else(|| "missing ctl_msg tensor".to_string())?,
                ))
            }
            _ => None,
        };
        let lpfx = format!("L{}_", app.layer);
        let apfx = format!("A{}_", app.index);
        let kind = IkKind {
            sliding: app.sliding,
            msgs: app.msgs,
            expert_fmt: d.routed.then(|| d.layer_fmt[app.layer]),
        };
        // the drafter's taps stay in buffers of their own (the step taps' are exposed below)
        let keep_out = keep_taps && d.keep_srcs.contains(&(app.index + 1));
        let (out, out_s) = append_ik_app_batched(
            &mut gb,
            d,
            &lpfx,
            &apfx,
            x_in,
            x_in_s,
            four(&st, x_in),
            msg,
            &cursors,
            tau,
            kind,
            ts,
            nch,
            keep_out,
            routed_plan_cap,
        )?;
        src.push(out);
        src_slots.push(out_s);
    }

    let last = *src.last().ok_or_else(|| "at least the embedding".to_string())?;
    let fin: Vec<TensorId> = d.fin_states().iter().map(|&s| src[s]).collect();
    let fin_states_4 = four(&fin, last);
    let ctl_fin = gb.get_or_add_persistent_tensor("ctl_fin", SynDataType::Int32, &[8]);
    let q_fin = gb.get_or_add_persistent_tensor("q_fin", SynDataType::Float, &[d.hid, 1]);
    let hf = gb.add_intermediate("hf", SynDataType::Float, &[d.hid, total_rows, 1]);
    gb.add_node(
        "gaudium_ik_mix",
        "mix_fin",
        &[fin_states_4[0], fin_states_4[1], fin_states_4[2], fin_states_4[3], last, q_fin, ctl_fin],
        &[hf],
        &u32_params(&[f32_bits(d.eps_mix()), f32_bits((d.hid as f32).powf(-0.5))]),
    );
    let w_final = gb.get_or_add_persistent_tensor("w_final", bf, &[d.hid]);
    let h_final = if keep_taps {
        gb.add_persistent_tensor("h_final", bf, &[d.hid, total_rows])
    } else {
        gb.add_intermediate("h_final", bf, &[d.hid, total_rows])
    };
    gb.add_node(
        "gaudium_ik_norm",
        "norm_fin",
        &[hf, w_final],
        &[h_final],
        &u32_params(&[0, f32_bits(d.eps)]),
    );
    let _ = append_ik_head_batched(&mut gb, d, h_final, ts, &cursors, sampled);
    // step taps: the tapped tensors (the output rows every slot shares, each slot's own query
    // block) become persistent; without taps nothing changes (a tensor the drafter keeps is
    // persistent already)
    if let Some(w) = &d.insight {
        let prefixes: Vec<String> = (0..ts.len()).map(slot_pfx).collect();
        gb.expose(&crate::engine::insight::exposed_names(&w.tensors, &prefixes));
    }
    Ok(gb)
}

/// Builds a batched Inkling 2 decode / verify step graph without an external cap override.
#[cfg(test)]
pub fn try_build_batched_step_graph(
    d: &IkDims,
    lmax: u64,
    nch: u64,
    ts: &[u64],
    elf_hashes: &[(String, String)],
    sampled: bool,
    keep_taps: bool,
) -> Result<GraphBuilder, String> {
    try_build_batched_step_graph_with_cap(d, lmax, nch, ts, elf_hashes, sampled, keep_taps, None)
}

/// Builds a batched MTP context pass (`g_ik_mtp_ctx_B{b}`) consuming the verify trunk taps
/// `mti_tap0..3` over `sum(t_j)` rows, sharing `ik_dmix` and `mtw_L{l}_Wkvc`, and splitting per
/// slot for `gaudium_ik_dkv` into `s{j}_mts_L{l}_{k,v}` and `s{j}_mt_c3`.
pub fn try_build_batched_mtp_ctx_graph(
    g: &MtpGeom,
    ts: &[u64],
    elf_hashes: &[(String, String)],
) -> Result<GraphBuilder, String> {
    if ts.is_empty() || ts.iter().any(|&t| t == 0) {
        return Err("batched MTP ctx requires >= 1 row per slot".into());
    }
    let c = &g.c;
    let bf = SynDataType::Bf16;
    let total_rows: u64 = ts.iter().copied().sum();
    let mut gb = ik_graph(batched_mtp_ctx_name(g, ts), elf_hashes);
    gb.set_fp8_weights(g.fp8_layers);
    gb.set_noreuse(true);

    let taps: Vec<TensorId> = (0..4)
        .map(|j| gb.add_persistent_tensor(format!("mti_tap{j}"), bf, &[c.hid, total_rows]))
        .collect();
    let cursors: Vec<TensorId> = (0..ts.len())
        .map(|j| gb.add_persistent_tensor(format!("{}cursor", slot_pfx(j)), SynDataType::Int32, &[1]))
        .collect();
    let w = gb.get_or_add_persistent_tensor("mtw_wmix", bf, &[c.hid, 4]);
    let alpha = gb.get_or_add_persistent_tensor("mtw_alpha", SynDataType::Float, &[16]);

    // Keep exact `"mt_c0..2"` names so FP8 `mt_c{0..2}_{cs,sa}` match `MtpState::addr`.
    let mut mixes = Vec::with_capacity(4);
    for l in 0..3 {
        mixes.push(gb.add_intermediate(format!("mt_c{l}"), bf, &[c.hid, total_rows]));
    }
    let c3_slots: Vec<TensorId> = ts
        .iter()
        .enumerate()
        .map(|(j, &t_j)| {
            gb.add_persistent_tensor(format!("{}mt_c3", slot_pfx(j)), bf, &[c.hid, t_j])
        })
        .collect();
    let c3_mix = if ts.len() == 1 {
        c3_slots[0]
    } else {
        gb.add_intermediate("mt_c3_all", bf, &[c.hid, total_rows])
    };
    mixes.push(c3_mix);
    gb.add_node(
        "gaudium_ik_dmix",
        "mt_mix",
        &[taps[0], taps[1], taps[2], taps[3], w, alpha],
        &mixes,
        &u32_params(&[f32_bits(c.eps)]),
    );
    if ts.len() > 1 {
        gb.op_split("mt_c3_split", c3_mix, &c3_slots, 1);
    }

    let (hi, lo) = rope(&mut gb, g);
    let kvh = DH * c.nkv;
    for l in 0..c.local.len() {
        let kv_all = layer_linear_as(
            &mut gb,
            g,
            mixes[l.min(2)],
            &format!("mtw_L{l}_Wkvc"),
            MtpW::MtpWkv,
            total_rows,
            &format!("mt_ckv{l}"),
            false,
        );
        let kv_s = split_cols(&mut gb, kv_all, bf, 2 * kvh, ts, &format!("mt_ckv{l}"));
        let kn = gb.get_or_add_persistent_tensor(format!("mtw_L{l}_knc"), bf, &[DH]);
        let (cs, b_kv) = if c.local[l] {
            (g.ring, c.nkv)
        } else {
            (IK_CHUNK, c.nkv * g.max_chunks)
        };
        let dims = [DH, cs, b_kv];
        for j in 0..ts.len() {
            let sp = slot_pfx(j);
            let ks = gb.get_or_add_persistent_tensor(format!("{sp}mts_L{l}_k"), bf, &dims);
            let vs = gb.get_or_add_persistent_tensor(format!("{sp}mts_L{l}_v"), bf, &dims);
            gb.mark_kept(ks);
            gb.mark_kept(vs);
            gb.add_node(
                "gaudium_ik_dkv",
                format!("{sp}mt_kv{l}"),
                &[kv_s[j], kn, hi, lo, cursors[j]],
                &[ks, vs],
                &u32_params(&[u32::from(c.local[l]), f32_bits(c.eps)]),
            );
        }
    }
    Ok(gb)
}

/// Builds a batched MTP block + Markov RNN drafter pass (`g_ik_mtp_[s]block_B{b}_...`) sharing
/// trunk & head weights and Markov fold projections across `b` slots.
pub fn try_build_batched_mtp_block_graph(
    g: &MtpGeom,
    b: usize,
    nch: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> Result<GraphBuilder, String> {
    let c = &g.c;
    let blk = c.block;
    if b == 0 || blk < 2 {
        return Err("batched MTP block requires >= 1 slot and block >= 2".into());
    }
    let (bf, f32t, i32t) = (SynDataType::Bf16, SynDataType::Float, SynDataType::Int32);
    let total_rows = (b as u64) * blk;
    let mut gb = ik_graph(batched_mtp_block_name(g, b, nch, sampled), elf_hashes);
    let any_fp8 = g.fp8_layers || g.fp8_head;
    gb.set_fp8_weights(any_fp8);
    gb.set_noreuse(true);

    let anchors: Vec<TensorId> = (0..b)
        .map(|j| gb.add_persistent_tensor(format!("{}mt_anchor", slot_pfx(j)), i32t, &[1]))
        .collect();
    let fidxs: Vec<TensorId> = (0..b)
        .map(|j| gb.add_persistent_tensor(format!("{}mt_fidx", slot_pfx(j)), i32t, &[blk]))
        .collect();
    let ctls: Vec<TensorId> = (0..b)
        .map(|j| gb.add_persistent_tensor(format!("{}mt_ctl", slot_pfx(j)), i32t, &[8]))
        .collect();
    let c3s: Vec<TensorId> = (0..b)
        .map(|j| {
            gb.add_persistent_tensor(format!("{}mt_c3", slot_pfx(j)), bf, &[c.hid, g.ctx_rows])
        })
        .collect();

    // Shared anchor embedding + mask broadcast across all `b` slots.
    let anchors_all = if b == 1 {
        anchors[0]
    } else {
        let t = gb.add_intermediate("mt_anchors", i32t, &[b as u64]);
        gb.op_concat("mt_anchors_cat", &anchors, t, 0);
        t
    };
    let table = gb.get_or_add_persistent_tensor("embed", bf, &[c.hid, g.vocab_in]);
    let e0 = gb.add_intermediate("mt_e0", bf, &[c.hid, b as u64]);
    gb.op_gather_bf16("mt_embed", table, anchors_all, e0, 1);
    let x0_all = rms_as(&mut gb, e0, "w_embed", "mt_x0", c.hid, b as u64, c.eps, false);
    let x0_s = split_cols(&mut gb, x0_all, bf, c.hid, &vec![1u64; b], "mt_x0");
    let mask = gb.get_or_add_persistent_tensor("mtw_mask", bf, &[c.hid, blk - 1]);
    let mut blk_in = Vec::with_capacity(2 * b);
    for &x0_j in &x0_s {
        blk_in.push(x0_j);
        blk_in.push(mask);
    }
    let mut x = gb.add_intermediate("mt_x", bf, &[c.hid, total_rows]);
    gb.op_concat("mt_block_in", &blk_in, x, 1);

    // Drafter layers: shared Q/KV/O/MLP projections, per-slot context attention.
    let (hi, lo) = rope(&mut gb, g);
    let blk_counts = vec![blk; b];
    let q_cols = g.w_shape(MtpW::MtpWq).0;
    let kv_cols = g.w_shape(MtpW::MtpWkv).0;
    let core_cols = g.w_shape(MtpW::MtpWo).1;
    let r = g.gq() * blk;
    for l in 0..c.local.len() {
        let p = format!("mt_L{l}_");
        let a = rms_as(
            &mut gb,
            x,
            &format!("mtw_L{l}_win"),
            &format!("{p}a"),
            c.hid,
            total_rows,
            c.eps,
            false,
        );
        let q_all = layer_linear_as(&mut gb, g, a, &format!("mtw_L{l}_Wq"), MtpW::MtpWq, total_rows, &format!("{p}q"), false);
        let kv_all = layer_linear_as(&mut gb, g, a, &format!("mtw_L{l}_Wkv"), MtpW::MtpWkv, total_rows, &format!("{p}kv"), false);
        let q_s = split_cols(&mut gb, q_all, bf, q_cols, &blk_counts, &format!("{p}q"));
        let kv_s = split_cols(&mut gb, kv_all, bf, kv_cols, &blk_counts, &format!("{p}kv"));

        let qn = gb.get_or_add_persistent_tensor(format!("mtw_L{l}_qn"), bf, &[DH]);
        let kn = gb.get_or_add_persistent_tensor(format!("mtw_L{l}_kn"), bf, &[DH]);
        let (cs, b_kv, nx) = if c.local[l] {
            (g.ring, c.nkv, 1)
        } else {
            (IK_CHUNK, c.nkv * nch, nch)
        };
        let mut core_s = Vec::with_capacity(b);
        for j in 0..b {
            let sp = format!("{}{p}", slot_pfx(j));
            let ks = gb.get_or_add_persistent_tensor(format!("{}mts_L{l}_k", slot_pfx(j)), bf, &[DH, cs, b_kv]);
            let vs = gb.get_or_add_persistent_tensor(format!("{}mts_L{l}_v", slot_pfx(j)), bf, &[DH, cs, b_kv]);
            gb.mark_kept(ks);
            gb.mark_kept(vs);

            let qb = gb.add_intermediate(format!("{sp}qb"), bf, &[DH, r, c.nkv * nx]);
            let qbb = gb.add_intermediate(format!("{sp}qbb"), bf, &[DH, r, c.nkv]);
            let kb = gb.add_intermediate(format!("{sp}kb"), bf, &[DH, 128, c.nkv]);
            let vb = gb.add_intermediate(format!("{sp}vb"), bf, &[DH, 128, c.nkv]);
            gb.add_node(
                "gaudium_ik_dqprep",
                format!("{sp}qprep"),
                &[q_s[j], kv_s[j], qn, kn, hi, lo, ctls[j]],
                &[qb, qbb, kb, vb],
                &u32_params(&[f32_bits(c.eps)]),
            );
            let sc = gb.add_intermediate(format!("{sp}sc"), f32t, &[cs, r, c.nkv * nx]);
            gb.op_batch_gemm(format!("{sp}qk_ctx"), qb, ks, sc, false, true);
            let sb = gb.add_intermediate(format!("{sp}sb"), f32t, &[128, r, c.nkv]);
            gb.op_batch_gemm(format!("{sp}qk_blk"), qbb, kb, sb, false, true);
            let pc = gb.add_intermediate(format!("{sp}Pc"), bf, &[cs, r, c.nkv * nx]);
            let pb = gb.add_intermediate(format!("{sp}Pb"), bf, &[128, r, c.nkv]);
            let st = gb.add_intermediate(format!("{sp}st"), f32t, &[64, 2, r, c.nkv * (nx + 1)]);
            gb.add_node(
                "gaudium_ik_dsoft",
                format!("{sp}softmax"),
                &[sc, sb, ctls[j]],
                &[pc, pb, st],
                &u32_params(&[
                    blk as u32,
                    u32::from(c.local[l]),
                    u32::from(c.local[l]),
                    f32_bits((DH as f32).powf(-0.5)),
                ]),
            );
            let aoc = gb.add_intermediate(format!("{sp}aoc"), f32t, &[DH, r, c.nkv * nx]);
            gb.op_batch_gemm(format!("{sp}pv_ctx"), pc, vs, aoc, false, false);
            let aob = gb.add_intermediate(format!("{sp}aob"), f32t, &[DH, r, c.nkv]);
            gb.op_batch_gemm(format!("{sp}pv_blk"), pb, vb, aob, false, false);
            let core_j = gb.add_intermediate(format!("{sp}core"), bf, &[core_cols, blk]);
            gb.add_node(
                "gaudium_ik_dcomb",
                format!("{sp}comb"),
                &[aoc, aob, st],
                &[core_j],
                &u32_params(&[blk as u32]),
            );
            core_s.push(core_j);
        }

        // Preserve `mt_L{l}_core` name for FP8 calibration compatibility.
        let core = if b == 1 {
            let renamed = gb.add_intermediate(format!("{p}core"), bf, &[core_cols, total_rows]);
            gb.op_reshape(format!("{p}core_view"), core_s[0], renamed);
            renamed
        } else {
            concat_cols(&mut gb, &format!("{p}core"), &core_s, bf, core_cols, total_rows, false)
        };
        let o = layer_linear_as(&mut gb, g, core, &format!("mtw_L{l}_Wo"), MtpW::MtpWo, total_rows, &format!("{p}o"), false);
        let h1 = gb.add_intermediate(format!("{p}h1"), bf, &[c.hid, total_rows]);
        gb.op_add_bf16(format!("{p}res1"), x, o, h1);
        let bn = rms_as(&mut gb, h1, &format!("mtw_L{l}_wpost"), &format!("{p}b"), c.hid, total_rows, c.eps, false);
        let gu = layer_linear_as(&mut gb, g, bn, &format!("mtw_L{l}_Wgu"), MtpW::MtpWgu, total_rows, &format!("{p}gu"), false);
        let act = gb.add_intermediate(format!("{p}act"), bf, &[g.w_shape(MtpW::MtpWd).1, total_rows]);
        gb.add_node("gaudium_ik_dswiglu", format!("{p}swiglu"), &[gu], &[act], &[]);
        let m = layer_linear_as(&mut gb, g, act, &format!("mtw_L{l}_Wd"), MtpW::MtpWd, total_rows, &format!("{p}m"), false);
        let out = gb.add_intermediate(format!("{p}out"), bf, &[c.hid, total_rows]);
        gb.op_add_bf16(format!("{p}res2"), h1, m, out);
        x = out;
    }

    // Shared final norm, logits, and Markov context projection across `total_rows`.
    let z = rms_as(&mut gb, x, "mtw_norm", "mt_z", c.hid, total_rows, c.eps, false);
    let logits_all = mtp_linear_as(
        &mut gb,
        g.fp8_head,
        z,
        if g.fp8_head { "mtw_W_head" } else { "W_head" },
        c.hid,
        g.vocab_pad,
        total_rows,
        "mt_logits",
        false,
    );
    let logits_s = split_cols(&mut gb, logits_all, bf, g.vocab_pad, &blk_counts, "mt_logits");
    let z_s = split_cols(&mut gb, z, bf, c.hid, &blk_counts, "mt_z");
    let mut zf_s = Vec::with_capacity(b);
    for j in 0..b {
        let sp = slot_pfx(j);
        let fb = gb.add_intermediate(format!("{sp}mt_fb"), bf, &[c.hid, blk]);
        gb.op_gather_bf16(format!("{sp}mt_frnn"), c3s[j], fidxs[j], fb, 1);
        let zf = gb.add_intermediate(format!("{sp}mt_zf"), bf, &[2 * c.hid, blk]);
        gb.op_concat(format!("{sp}mt_zf_cat"), &[z_s[j], fb], zf, 0);
        zf_s.push(zf);
    }
    let zf_all = concat_cols(&mut gb, "mt_zf", &zf_s, bf, 2 * c.hid, total_rows, false);
    let rk = c.rank;
    let ctxp_all = ik_linear_f32_as(&mut gb, zf_all, "mtw_Wzf", 2 * c.hid, 3 * rk, total_rows, "mt_ctxp", false);
    let ctxp_s = split_cols(&mut gb, ctxp_all, f32t, 3 * rk, &blk_counts, "mt_ctxp");

    let rb = gb.get_or_add_persistent_tensor("mtw_rnnb", f32t, &[3 * rk]);
    let w1 = gb.get_or_add_persistent_tensor("mtw_w1", bf, &[rk, g.vocab_in]);
    let bfold = gb.get_or_add_persistent_tensor("mtw_bf", bf, &[g.vocab_pad]);
    let zero_s = gb.get_or_add_persistent_tensor("mtw_zero", bf, &[rk, 1]);
    let mut s_s = vec![zero_s; b];
    let mut prev_s = anchors.clone();
    let mut drafts_s: Vec<Vec<TensorId>> = (0..b).map(|_| Vec::with_capacity(blk as usize - 1)).collect();
    let unit_counts = vec![1u64; b];

    for i in 1..blk {
        let mut sw_s = Vec::with_capacity(b);
        for j in 0..b {
            let sp = slot_pfx(j);
            let w1p = gb.add_intermediate(format!("{sp}mt_w1p{i}"), bf, &[rk, 1]);
            gb.op_gather_bf16(format!("{sp}mt_w1g{i}"), w1, prev_s[j], w1p, 1);
            let sw = gb.add_intermediate(format!("{sp}mt_sw{i}"), bf, &[2 * rk, 1]);
            gb.op_concat(format!("{sp}mt_sw_cat{i}"), &[s_s[j], w1p], sw, 0);
            sw_s.push(sw);
        }
        let sw_all = concat_cols(&mut gb, &format!("mt_sw{i}"), &sw_s, bf, 2 * rk, b as u64, false);
        let swp_all = ik_linear_f32_as(&mut gb, sw_all, "mtw_Wsw", 2 * rk, 3 * rk, b as u64, &format!("mt_swp{i}"), false);
        let swp_s = split_cols(&mut gb, swp_all, f32t, 3 * rk, &unit_counts, &format!("mt_swp{i}"));

        let mut lat_s = Vec::with_capacity(b);
        for j in 0..b {
            let sp = slot_pfx(j);
            let sn = gb.add_intermediate(format!("{sp}mt_s{i}"), bf, &[rk, 1]);
            let lat = gb.add_intermediate(format!("{sp}mt_lat{i}"), bf, &[rk, 1]);
            gb.add_node(
                "gaudium_ik_mstep",
                format!("{sp}mt_step{i}"),
                &[ctxp_s[j], swp_s[j], rb, s_s[j]],
                &[sn, lat],
                &u32_params(&[i as u32]),
            );
            s_s[j] = sn;
            lat_s.push(lat);
        }
        let lat_all = concat_cols(&mut gb, &format!("mt_lat{i}"), &lat_s, bf, rk, b as u64, false);
        let bias_all = ik_linear_as(&mut gb, lat_all, "mtw_fold", rk, g.vocab_pad, b as u64, &format!("mt_bias{i}"), false);
        let bias_s = split_cols(&mut gb, bias_all, bf, g.vocab_pad, &unit_counts, &format!("mt_bias{i}"));

        for j in 0..b {
            let sp = slot_pfx(j);
            let di = if blk == 2 {
                gb.add_persistent_tensor(format!("{sp}mt_drafts"), i32t, &[1, 1])
            } else {
                gb.add_intermediate(format!("{sp}mt_d{i}"), i32t, &[1, 1])
            };
            if sampled {
                let cap_l = gb.add_intermediate(format!("{sp}mt_cap{i}"), bf, &[g.vocab_pad, 1]);
                gb.add_node(
                    "gaudium_ik_mcap",
                    format!("{sp}mt_mcap{i}"),
                    &[logits_s[j], bias_s[j], bfold],
                    &[cap_l],
                    &u32_params(&[i as u32, g.vocab_out as u32, f32_bits(g.logit_softcap)]),
                );
                let at = SamplerAt {
                    base: ctls[j],
                    off: (i - 1) as u32,
                    role: 1,
                };
                let _ = append_sampler_as(
                    &mut gb,
                    cap_l,
                    g.vocab_pad,
                    1,
                    &at,
                    &format!("{sp}mt_ds{i}"),
                    &format!("{sp}{SAMP_F}"),
                    &format!("{sp}{SAMP_I}"),
                    Some(di),
                );
            } else {
                gb.add_node(
                    "gaudium_ik_margmax",
                    format!("{sp}mt_argmax{i}"),
                    &[logits_s[j], bias_s[j], bfold],
                    &[di],
                    &u32_params(&[i as u32, g.vocab_out as u32]),
                );
            }
            prev_s[j] = ik_view(&mut gb, di, &format!("{sp}mt_dv{i}"), i32t, &[1]);
            drafts_s[j].push(di);
        }
    }

    if blk > 2 {
        for (j, drafts_j) in drafts_s.into_iter().enumerate() {
            let sp = slot_pfx(j);
            let out_j = gb.add_persistent_tensor(format!("{sp}mt_drafts"), i32t, &[1, blk - 1]);
            gb.op_concat(format!("{sp}mt_drafts_cat"), &drafts_j, out_j, 1);
        }
    }
    Ok(gb)
}

// ============================================================================
// Device HBM plan, MemReport, and Lane Runtime
// ============================================================================

/// Exact device-memory plan for an Inkling 2 multi-lane configuration.
#[derive(Debug, Clone)]
pub(super) struct IkLanePlan {
    pub lanes: usize,
    pub snap_on: bool,
    pub routed_plan_cap: u64,
    #[cfg(test)]
    pub global_kv_bytes: u64,
    #[cfg(test)]
    pub trunk_rings_bytes: u64,
    #[cfg(test)]
    pub rings_bytes: u64,
    #[cfg(test)]
    pub mtp_state_bytes: u64,
    #[cfg(test)]
    pub kv_arena_bytes: u64,
    #[cfg(test)]
    pub ring_arena_bytes: u64,
    #[cfg(test)]
    pub io_arena_bytes: u64,
    #[cfg(test)]
    pub lane_bytes: u64,
    #[cfg(test)]
    pub shared_bytes: u64,
    /// Batched step persistent I/O & verify taps shared across slots (`ids`, `tokens`, `A*_out`, `h_final`).
    pub batched_shared_acts: BTreeMap<String, u64>,
    /// Shared non-per-lane MTP scratch activations (`mp.acts` minus `mt_c3`, `mt_anchor`, ...).
    pub mtp_shared_acts: BTreeMap<String, u64>,
    /// Per-lane `mt_c3` byte size when MTP is configured.
    pub mt_c3_bytes: u64,
    /// Names & sizes of per-lane I/O buffers allocated in `io_arena`.
    pub io_items: Vec<(String, u64)>,
    #[cfg(test)]
    pub tap_lens: crate::engine::insight::CoreRead,
}

const MTP_LANE_ACT_NAMES: &[&str] = &["mt_c3", "mt_anchor", "mt_fidx", "mt_ctl", "mt_drafts"];

pub(super) fn sum_aligned(iter: impl IntoIterator<Item = u64>) -> Result<u64, String> {
    let mut acc = 0u64;
    for b in iter {
        acc = crate::verified::ikh_plan_add(acc, b)
            .ok_or_else(|| "Inkling 2 lane plan total overflows u64".to_string())?;
    }
    Ok(acc)
}

impl IkLanePlan {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_build(
        d: &IkDims,
        p: &IkPlan,
        max_ctx: u64,
        max_chunks: u64,
        ws_bytes: u64,
        vision: Option<&vision::IkVision>,
        mtp: Option<(&mtp::MtpPlan, &mtp::MtpGeom)>,
        samp_ready: bool,
        step_rows: u64,
        lanes: usize,
        snap_on: bool,
    ) -> Result<Self, String> {
        let total_step_rows = (lanes as u64)
            .checked_mul(step_rows)
            .ok_or_else(|| "batched step rows overflow u64".to_string())?;
        let routed_plan_cap = if d.routed {
            let needed = ikr_plan_len(d.ek, total_step_rows)
                .ok_or_else(|| "ikr_plan_len overflows u64".to_string())?;
            let cap = align_up(needed, 64);
            if !ikl_batch_routed_rows_ok(d.ek, total_step_rows, cap) {
                return Err(format!(
                    "batched routed step plan capacity overflow ({} experts x {total_step_rows} rows)",
                    d.ek
                ));
            }
            cap
        } else {
            0
        };

        // Per-lane KV caches (trunk global KV + MTP global context caches).
        let mut mtp_global_state = BTreeMap::new();
        let mut mtp_ring_names = std::collections::BTreeSet::new();
        let mut mp_rings_bytes = 0u64;
        if let Some((mp, g)) = mtp {
            for (name, b) in mp.rings(g) {
                mtp_ring_names.insert(name);
                mp_rings_bytes = crate::verified::ikh_bytes_add(mp_rings_bytes, b)
                    .ok_or_else(|| "MTP ring bytes overflow".to_string())?;
            }
            for (name, &b) in &mp.state {
                if !mtp_ring_names.contains(name) {
                    mtp_global_state.insert(name.clone(), b);
                }
            }
        }
        let trunk_kv_bytes = p.kv_bytes();
        let drafter_kv_bytes = mtp.map(|(mp, _)| mp.state_bytes()).unwrap_or(0);
        let kv_arena_bytes = ikl_lane_kv_arena(trunk_kv_bytes, drafter_kv_bytes)
            .ok_or_else(|| "Inkling 2 per-lane KV arena overflows u64".to_string())?;
        let global_kv_bytes = sum_aligned(
            p.kv.values()
                .copied()
                .chain(mtp_global_state.values().copied()),
        )?;
        if global_kv_bytes.checked_add(mp_rings_bytes) != Some(kv_arena_bytes) {
            return Err(format!(
                "Inkling 2 KV arena mismatch: global={global_kv_bytes} + mp_rings={mp_rings_bytes} != kv_arena={kv_arena_bytes}"
            ));
        }
        let trunk_rings_bytes = p.ring_bytes();
        let rings_bytes = crate::verified::ikh_bytes_add(trunk_rings_bytes, mp_rings_bytes)
            .ok_or_else(|| "lane ring bytes overflow".to_string())?;
        let ring_arena_bytes = ikl_lane_ring_arena(trunk_rings_bytes, snap_on, rings_bytes)
            .ok_or_else(|| "Inkling 2 per-lane ring arena overflows u64".to_string())?;

        // Per-lane MTP `mt_c3` and shared MTP acts.
        let mut mtp_shared_acts = BTreeMap::new();
        let mut mt_c3_bytes = 0u64;
        if let Some((mp, _)) = mtp {
            for (name, &b) in &mp.acts {
                if name == "mt_c3" {
                    mt_c3_bytes = checked_align256(b)?;
                } else if !MTP_LANE_ACT_NAMES.contains(&name.as_str()) {
                    mtp_shared_acts.insert(name.clone(), b);
                }
            }
        }
        let mtp_state_bytes = mt_c3_bytes;

        // Per-lane I/O buffers.
        let mut io_items = vec![("cursor".to_string(), CURSOR_BYTES)];
        if samp_ready {
            io_items.push((SAMP_F.to_string(), 32));
            io_items.push((SAMP_I.to_string(), 32));
        }
        if let Some((_, g)) = mtp {
            io_items.push(("mt_anchor".to_string(), 4));
            io_items.push(("mt_fidx".to_string(), 4 * g.c.block));
            io_items.push(("mt_ctl".to_string(), 32));
            io_items.push(("mt_drafts".to_string(), 4 * (g.c.block - 1)));
        }
        let io_bytes = sum_aligned(io_items.iter().map(|&(_, b)| b))?;
        let io_arena_bytes = ikl_lane_io_arena(mtp_state_bytes, io_bytes)
            .ok_or_else(|| "Inkling 2 per-lane I/O arena overflows u64".to_string())?;
        let lane_bytes = ikl_lane_bytes(
            trunk_kv_bytes,
            drafter_kv_bytes,
            trunk_rings_bytes,
            snap_on,
            rings_bytes,
            mtp_state_bytes,
            io_bytes,
        )
        .ok_or_else(|| "Inkling 2 per-lane HBM footprint overflows u64".to_string())?;

        // Batched step shared I/O + taps (keep names excluding per-slot & weights & samp_rsel).
        let mut batched_shared_acts = BTreeMap::new();
        let step_ts = vec![step_rows; lanes];
        let keep_taps = mtp.is_some();
        let bstep = try_build_batched_step_graph_with_cap(
            d,
            max_ctx,
            max_chunks,
            &step_ts,
            &[],
            false,
            keep_taps,
            d.routed.then_some(routed_plan_cap),
        )?;
        for (name, dt, dims, _) in bstep.persistent_tensor_specs() {
            if is_weight_name(&name)
                || is_kv_name(&name)
                || is_hist_name(&name)
                || name.starts_with('s') && name.contains('_') && {
                    let rest = name.split_once('_').map(|(_, r)| r).unwrap_or("");
                    is_kv_name(rest) || is_hist_name(rest) || rest == "cursor" || is_sampler_param(rest)
                }
                || is_sampler_param(&name)
            {
                continue;
            }
            let bytes = checked_tensor_bytes(&name, dt.byte_size(), &dims)?;
            let e = batched_shared_acts.entry(name).or_insert(0);
            *e = (*e).max(bytes);
        }
        // the batched `K = 0` steps' kept logits rows (`append_ik_head_batched`), which a verify
        // step of several rows per slot does not have
        if step_rows != 1 {
            let bytes = checked_tensor_bytes("logits", 2, &[d.vocab_pad, lanes as u64])?;
            let e = batched_shared_acts.entry("logits".to_string()).or_insert(0);
            *e = (*e).max(bytes);
        }
        // step taps: the slot buffers of the batched step's tapped tensors (the output rows the
        // slots share, each slot's own query block)
        let _tap_lens = match &d.insight {
            Some(w) => {
                let names = crate::engine::insight::path_tensors(
                    &w.tensors,
                    &super::insight_rt::batched_prefixes(lanes),
                    &batched_shared_acts,
                );
                crate::engine::insight::plan_alternates(&names, &mut batched_shared_acts)?
            }
            None => crate::engine::insight::CoreRead::new(),
        };

        // Shared footprint: trunk weights, vision, MTP weights + shared acts, single-lane step/pf acts,
        // batched shared I/O/taps, and shared workspace.
        let mut shared = p.weights_bytes();
        shared = crate::verified::ikh_bytes_add(shared, p.act_bytes())
            .ok_or_else(|| "shared HBM bytes overflow".to_string())?;
        if let Some(v) = vision {
            let (vw, va) = v.plan_bytes();
            let vtot = crate::verified::ikh_bytes_add(vw, va)
                .ok_or_else(|| "vision HBM bytes overflow".to_string())?;
            shared = crate::verified::ikh_bytes_add(shared, vtot)
                .ok_or_else(|| "vision HBM bytes overflow".to_string())?;
        }
        if let Some((mp, _)) = mtp {
            shared = crate::verified::ikh_bytes_add(shared, mp.weights_bytes())
                .ok_or_else(|| "MTP weights HBM bytes overflow".to_string())?;
            shared = crate::verified::ikh_bytes_add(shared, sum_aligned(mtp_shared_acts.values().copied())?)
                .ok_or_else(|| "MTP shared acts HBM bytes overflow".to_string())?;
        }
        shared = crate::verified::ikh_bytes_add(
            shared,
            sum_aligned(batched_shared_acts.values().copied())?,
        )
        .ok_or_else(|| "batched shared acts HBM bytes overflow".to_string())?;
        shared = crate::verified::ikh_bytes_add(shared, ws_bytes)
            .ok_or_else(|| "workspace HBM bytes overflow".to_string())?;

        let _ = (ring_arena_bytes, io_arena_bytes, lane_bytes, shared);
        Ok(Self {
            lanes,
            snap_on,
            routed_plan_cap,
            #[cfg(test)]
            global_kv_bytes,
            #[cfg(test)]
            trunk_rings_bytes,
            #[cfg(test)]
            rings_bytes,
            #[cfg(test)]
            mtp_state_bytes,
            #[cfg(test)]
            kv_arena_bytes,
            #[cfg(test)]
            ring_arena_bytes,
            #[cfg(test)]
            io_arena_bytes,
            #[cfg(test)]
            lane_bytes,
            #[cfg(test)]
            shared_bytes: shared,
            batched_shared_acts,
            mtp_shared_acts,
            mt_c3_bytes,
            io_items,
            #[cfg(test)]
            tap_lens: _tap_lens,
        })
    }

    #[cfg(test)]
    pub(super) fn total_bytes(&self) -> Result<u64, String> {
        ikl_lanes_total(self.lanes as u64, self.lane_bytes, self.shared_bytes)
            .ok_or_else(|| "Inkling 2 multi-lane HBM total overflows u64".to_string())
    }

    /// Checks whether all `self.lanes` fit inside `usable` HBM bytes, returning a descriptive
    /// shortfall error using the verified `ikl_lanes_fit` and `ikl_lanes_shortfall` rules.
    #[cfg(test)]
    pub(super) fn check_fit(&self, usable: u64, max_ctx: u64) -> Result<u64, String> {
        let total = self.total_bytes()?;
        if !ikl_lanes_fit(self.lanes as u64, self.lane_bytes, self.shared_bytes, usable) {
            let short = ikl_lanes_shortfall(
                self.lanes as u64,
                self.lane_bytes,
                self.shared_bytes,
                usable,
            );
            let fit = ln_lanes_fit(self.lane_bytes, self.shared_bytes, usable);
            return Err(match short {
                Some(s) => format!(
                    "--parallel {} at {max_ctx} tokens per lane does not fit: each lane needs {:.2} GiB (global KV {:.2}, rings {:.2}{}, drafter state {:.2} MiB), shared part {:.2} GiB, together {:.2} GiB of {:.2} GiB usable ({:.2} GiB short). At this context {fit} lane(s) fit; lower --max-ctx, --prefix-cache 0, or --parallel",
                    self.lanes,
                    gib(self.lane_bytes),
                    gib(self.global_kv_bytes),
                    gib(self.rings_bytes),
                    if self.snap_on { " x2 snap" } else { "" },
                    mib(self.mtp_state_bytes),
                    gib(self.shared_bytes),
                    gib(total),
                    gib(usable),
                    gib(s),
                ),
                None => format!(
                    "--parallel {} at {max_ctx} tokens per lane overflows HBM capacity ({} GiB usable); {fit} lane(s) fit",
                    self.lanes,
                    gib(usable)
                ),
            });
        }
        Ok(total)
    }

    /// Records every buffer of this multi-lane plan into the verified 5-category ledger.
    pub(super) fn record_ledger(
        &self,
        p: &IkPlan,
        ws_bytes: u64,
        vision: Option<&vision::IkvPlan>,
        mtp: Option<(&mtp::MtpPlan, &mtp::MtpGeom)>,
    ) -> HbmLedgerGuard {
        let mut l = HbmLedgerGuard::new();

        // Trunk weights
        record_map(&mut l, HbmCat::CatWeights, &p.weights);

        // Per-lane KV, rings, conv-rings, snapshots, drafter lanes, and lane I/O
        for _lane in 0..self.lanes {
            record_map(&mut l, HbmCat::CatKv, &p.kv);
            for &bytes in p.rings.values() {
                l.record(HbmCat::CatCheckpoints, align256(bytes));
            }
            if self.snap_on {
                p.record_ring_copy(&mut l);
                if let Some((mp, g)) = mtp {
                    mp.record_ring_copy(g, &mut l);
                }
            }
            if let Some((mp, _)) = mtp {
                record_map(&mut l, HbmCat::CatKv, &mp.state);
                if self.mt_c3_bytes > 0 {
                    l.record(HbmCat::CatScratch, self.mt_c3_bytes);
                }
            }
            for (_, bytes) in &self.io_items {
                l.record(HbmCat::CatScratch, align256(*bytes));
            }
        }

        // Shared drafter weights and shared scratch
        if let Some((mp, _)) = mtp {
            record_map(&mut l, HbmCat::CatWeights, &mp.weights);
            record_map(&mut l, HbmCat::CatScratch, &self.mtp_shared_acts);
        }

        // Batched shared step I/O + taps
        record_map(&mut l, HbmCat::CatScratch, &self.batched_shared_acts);

        // Single-lane step activations and prefill arena
        record_map(&mut l, HbmCat::CatScratch, &p.step_acts);
        record_map(&mut l, HbmCat::CatScratch, &p.pf_scratch);
        for _ in 0..p.pf_bufs + PF_DUMMIES + 1 {
            l.record(HbmCat::CatScratch, align256(p.pf_x_bytes));
        }
        l.record(HbmCat::CatScratch, align256(p.pf_ids_bytes));
        l.record(HbmCat::CatScratch, align256(CURSOR_BYTES));

        // Vision tower
        if let Some(v) = vision {
            v.record(&mut l);
        }

        // Workspace
        l.record(HbmCat::CatOther, ws_bytes);

        l
    }
}

#[derive(Hash, PartialEq, Eq, Clone, Debug)]
pub(super) struct BatchedStepKey {
    pub ts: Vec<u64>,
    pub nch: u64,
    pub sampled: bool,
    pub keep_taps: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BatchedRecipeTarget {
    Step(BatchedStepKey),
    MtpCtx(Vec<u64>),
    MtpBlk(usize, u64, bool),
}

pub(super) struct PreparedBatchedRecipes {
    pub max_ws: u64,
    pub hits: u64,
    pub built: u64,
}

pub(super) fn batched_prepare_keys(
    lanes_n: usize,
    buckets: &[u64],
    samp_ready: bool,
    has_mtp: bool,
    spec_rows: u64,
    mtp_samp_ready: bool,
) -> Vec<(BatchedRecipeTarget, String)> {
    let mut keys = Vec::new();
    for b in 1..=lanes_n {
        let ts_k0 = vec![1u64; b];
        for &nch in buckets {
            keys.push((
                BatchedRecipeTarget::Step(BatchedStepKey {
                    ts: ts_k0.clone(),
                    nch,
                    sampled: false,
                    keep_taps: false,
                }),
                format!("batched step B={b} C={nch}"),
            ));
            if samp_ready {
                keys.push((
                    BatchedRecipeTarget::Step(BatchedStepKey {
                        ts: ts_k0.clone(),
                        nch,
                        sampled: true,
                        keep_taps: false,
                    }),
                    format!("batched sampled step B={b} C={nch}"),
                ));
            }
        }
        if has_mtp {
            let ts_mtp = vec![spec_rows; b];
            keys.push((
                BatchedRecipeTarget::MtpCtx(ts_mtp.clone()),
                format!("batched MTP ctx B={b}"),
            ));
            for &nch in buckets {
                keys.push((
                    BatchedRecipeTarget::Step(BatchedStepKey {
                        ts: ts_mtp.clone(),
                        nch,
                        sampled: false,
                        keep_taps: true,
                    }),
                    format!("batched verify B={b} C={nch}"),
                ));
                if samp_ready {
                    keys.push((
                        BatchedRecipeTarget::Step(BatchedStepKey {
                            ts: ts_mtp.clone(),
                            nch,
                            sampled: true,
                            keep_taps: true,
                        }),
                        format!("batched sampled verify B={b} C={nch}"),
                    ));
                }
                keys.push((
                    BatchedRecipeTarget::MtpBlk(b, nch, false),
                    format!("batched MTP block B={b} C={nch}"),
                ));
                if mtp_samp_ready {
                    keys.push((
                        BatchedRecipeTarget::MtpBlk(b, nch, true),
                        format!("batched MTP sampled block B={b} C={nch}"),
                    ));
                }
            }
        }
    }
    keys
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_batched_recipes(
    api: &Arc<SynapseApi>,
    cache: &RecipeCache,
    driver_version: &str,
    dims: &IkDims,
    max_ctx: u64,
    buckets: &[u64],
    elf_hashes: &[(String, String)],
    samp_elf_hashes: &[(String, String)],
    mtp_geo: Option<&mtp::MtpGeom>,
    mtp_elf_hashes: &[(String, String)],
    mtp_samp_elf_hashes: &[(String, String)],
    routed_cap: Option<u64>,
    spec_rows: u64,
    lanes_n: usize,
    samp_ready: bool,
    verbose: bool,
) -> Result<PreparedBatchedRecipes, String> {
    let keys = batched_prepare_keys(
        lanes_n,
        buckets,
        samp_ready,
        mtp_geo.is_some(),
        spec_rows,
        samp_ready && !mtp_samp_elf_hashes.is_empty(),
    );
    let mut graphs = Vec::with_capacity(keys.len());
    for (target, _) in &keys {
        let gb = match target {
            BatchedRecipeTarget::Step(k) => {
                let hashes = if k.sampled {
                    samp_elf_hashes
                } else {
                    elf_hashes
                };
                try_build_batched_step_graph_with_cap(
                    dims,
                    max_ctx,
                    k.nch,
                    &k.ts,
                    hashes,
                    k.sampled,
                    k.keep_taps,
                    routed_cap,
                )?
            }
            BatchedRecipeTarget::MtpCtx(ts) => {
                let g = mtp_geo.expect("mtp_geo");
                try_build_batched_mtp_ctx_graph(g, ts, mtp_elf_hashes)?
            }
            BatchedRecipeTarget::MtpBlk(b, nch, sampled) => {
                let g = mtp_geo.expect("mtp_geo");
                let hashes = if *sampled {
                    mtp_samp_elf_hashes
                } else {
                    mtp_elf_hashes
                };
                try_build_batched_mtp_block_graph(g, *b, *nch, hashes, *sampled)?
            }
        };
        graphs.push(gb);
    }
    let mut cached = crate::synapse::graph::load_cached_parallel(
        graphs.len(),
        crate::synapse::graph::recipe_load_threads(),
        api,
        cache,
        driver_version,
        |i| graphs[i].clone(),
    );
    let (mut max_ws, mut hits, mut built) = (0u64, 0u64, 0u64);
    for (i, ((_target, label), gb)) in keys.into_iter().zip(graphs).enumerate() {
        let r = match std::mem::replace(&mut cached[i], Ok(None)) {
            Ok(Some(r)) => r,
            _ => gb
                .compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile {label}: {e}"))?,
        };
        if r.from_cache {
            hits += 1;
        } else {
            built += 1;
        }
        max_ws = max_ws.max(r.ws_size);
        if verbose {
            eprintln!(
                "[gaudium] recipe {} cache_hit={} ws={:.2} MiB",
                r.name,
                r.from_cache,
                mib(r.ws_size)
            );
        }
    }
    Ok(PreparedBatchedRecipes { max_ws, hits, built })
}

#[cfg(test)]
fn lane_uses_mtp(
    has_draft: bool,
    non_speculative: bool,
    has_force_tokens: bool,
    cursor: u64,
    spec_rows: u64,
    max_ctx: u64,
) -> bool {
    crate::verified::spec_request_runs_drafter(has_draft, non_speculative)
        && !has_force_tokens
        && ln_spec_batched(cursor, spec_rows, max_ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::inkling2::mtp::{MtpConfig, MtpGeom, MtpPlan, MtpTap, MtpWeights};
    use crate::verified::{ikl_lanes_ok, ikl_pick_resume, IkResume};

    fn test_mtp_config() -> MtpConfig {
        MtpConfig {
            hid: 2304,
            nh: 24,
            nkv: 8,
            ff: 1152,
            local: vec![false, true, false],
            window: 512,
            block: 4,
            rank: 256,
            theta: 10000.0,
            eps: 1e-6,
            taps: vec![4, 22, 40, 48],
            weights: MtpWeights::Checkpoint,
        }
        .validate()
        .unwrap()
    }

    fn routed_fmt(d: &IkDims) -> Vec<packer::IkExpertFmt> {
        (0..d.n_layers)
            .map(|l| {
                if l < 20 {
                    packer::IkExpertFmt::W4
                } else {
                    packer::IkExpertFmt::W8
                }
            })
            .collect()
    }

    #[test]
    fn batched_k0_routed_and_dense_greedy_and_sampled_graphs() {
        let spec_base = super::super::tests::mini();
        for (routed, fp8_w, kv_fp8) in [
            (false, false, false),
            (true, false, false),
            (true, true, true),
        ] {
            let mut spec = spec_base.clone();
            spec.inkling2.as_mut().unwrap().rel_extent = 64;
            let mut d = IkDims::from_spec(&spec, 8)
                .unwrap()
                .with_fp8(fp8_w)
                .with_kv_fp8(kv_fp8, 8192)
                .unwrap();
            if routed {
                let fmt = routed_fmt(&d);
                d = d.with_routed(true, fmt);
            }
            for &b in &[1usize, 2, 4] {
                let ts = vec![1u64; b];
                for sampled in [false, true] {
                    let gb =
                        try_build_batched_step_graph(&d, 8192, 2, &ts, &[], sampled, false)
                            .unwrap();
                    assert!(gb.persistent_reuse_off());
                    let specs = gb.persistent_tensor_specs();
                    let names: std::collections::BTreeSet<String> =
                        specs.iter().map(|t| t.0.clone()).collect();
                    // Shared weights appear once (no per-slot copy), and internals are intermediates.
                    assert!(names.contains("L0_W_qx"));
                    assert!(names.contains("L0_W_o"));
                    assert!(!names.contains("s0_L0_W_qx"));
                    assert!(!names.contains("A0_qx"));
                    assert!(!names.contains("A0_attn"));
                    assert!(!names.contains("A0_mo"));
                    // the raw rows a slot asking for logprobs reads: one padded row per slot
                    let logits = specs.iter().find(|t| t.0 == "logits").expect("kept logits rows");
                    assert_eq!(logits.2, vec![d.vocab_pad, b as u64]);

                    let kept: std::collections::BTreeSet<String> =
                        gb.kept_names().into_iter().collect();
                    let expect_kv = if kv_fp8 {
                        SynDataType::Fp8_143
                    } else {
                        SynDataType::Bf16
                    };
                    let expect_w = if fp8_w {
                        SynDataType::Fp8_143
                    } else {
                        SynDataType::Bf16
                    };
                    let dt_of = |target: &str| {
                        specs
                            .iter()
                            .find(|(n, ..)| n == target)
                            .unwrap_or_else(|| panic!("missing persistent {target}"))
                            .1
                    };
                    assert_eq!(dt_of("L0_W_qx"), expect_w);
                    if fp8_w {
                        assert!(names.contains("A0_xq_cs"));
                        assert!(names.contains("A0_xq_sa"));
                    }
                    for j in 0..b {
                        let sp = slot_pfx(j);
                        assert!(names.contains(&format!("{sp}cursor")));
                        assert_eq!(dt_of(&format!("{sp}A0_kring")), expect_kv);
                        assert_eq!(dt_of(&format!("{sp}A5_kcache")), expect_kv);
                        assert!(kept.contains(&format!("{sp}A0_kring")));
                        assert!(kept.contains(&format!("{sp}A5_kcache")));
                        assert!(kept.contains(&format!("{sp}A0_kraw")));
                        assert!(kept.contains(&format!("{sp}A0_mraw")));
                        assert_eq!(names.contains(&format!("{sp}{SAMP_F}")), sampled);
                        assert_eq!(names.contains(&format!("{sp}{SAMP_I}")), sampled);
                    }
                    assert_eq!(names.contains(SAMP_RSEL), sampled);

                    let nodes = gb.node_io_views();
                    assert_eq!(nodes.iter().any(|n| n.guid == "gaudium_ik_softcap"), sampled);
                    assert_eq!(nodes.iter().any(|n| n.guid == "gaudium_samp_gumbel"), sampled);
                    assert_eq!(nodes.iter().any(|n| n.guid == "gaudium_ik_argmax"), !sampled);
                    assert_eq!(nodes.iter().any(|n| n.guid == "gaudium_ik_w4_plan"), routed);
                    assert_eq!(nodes.iter().any(|n| n.guid == "gaudium_ik_w4_gu"), routed);
                    assert_eq!(nodes.iter().any(|n| n.guid == "gaudium_ik_w8_gu"), routed);
                    assert_eq!(nodes.iter().any(|n| n.guid == "gaudium_ik_moe_act"), !routed);
                }
            }

            if routed {
                // Verify ikl_batch_routed_rows_ok enforces cap bounds strictly without overflow.
                assert!(try_build_batched_step_graph_with_cap(
                    &d,
                    8192,
                    2,
                    &[2, 2],
                    &[],
                    false,
                    false,
                    Some(4),
                )
                .is_err());
            }
        }
    }

    #[test]
    fn batched_mtp_verify_ctx_and_block_graphs() {
        let mut spec = super::super::tests::mini();
        spec.inkling2.as_mut().unwrap().rel_extent = 64;
        let cfg = test_mtp_config();
        let mut d = IkDims::from_spec(&spec, 8).unwrap();
        let fmt = routed_fmt(&d);
        d = d.with_routed(true, fmt);
        let taps = cfg.check_target(&d).unwrap();
        d.keep_srcs = taps
            .iter()
            .filter_map(|t| match t {
                MtpTap::Source(s) => Some(*s),
                MtpTap::Final => None,
            })
            .collect();
        let mut g = MtpGeom::new(cfg, &d, 8192, 8).unwrap();
        g = g.with_fp8(false, false);

        // Verify trunk keeps taps A3_out, A21_out, A39_out, h_final.
        let v_gb =
            try_build_batched_step_graph(&d, 8192, 2, &[4, 4], &[], false, true).unwrap();
        let v_names: std::collections::BTreeSet<String> = v_gb
            .persistent_tensor_specs()
            .into_iter()
            .map(|t| t.0)
            .collect();
        for expected in ["A3_out", "A21_out", "A39_out", "h_final"] {
            assert!(v_names.contains(expected), "missing verify tap {expected}");
        }
        // a verify's rows stay intermediates (only a `K = 0` step keeps them, for logprobs)
        assert!(!v_names.contains("logits"));

        // Batched MTP context writes per-slot mts_L* (kept) and mt_c3.
        let ctx_gb = try_build_batched_mtp_ctx_graph(&g, &[4, 4], &[]).unwrap();
        assert!(ctx_gb.persistent_reuse_off());
        let ctx_names: std::collections::BTreeSet<String> = ctx_gb
            .persistent_tensor_specs()
            .into_iter()
            .map(|t| t.0)
            .collect();
        let ctx_kept: std::collections::BTreeSet<String> =
            ctx_gb.kept_names().into_iter().collect();
        for j in 0..2usize {
            let sp = slot_pfx(j);
            assert!(ctx_names.contains(&format!("{sp}mt_c3")));
            for l in 0..3 {
                for kv in ["k", "v"] {
                    let sname = format!("{sp}mts_L{l}_{kv}");
                    assert!(ctx_names.contains(&sname));
                    assert!(ctx_kept.contains(&sname));
                }
            }
        }

        // Batched MTP block greedy and sampled graphs share drafter weights and split per-slot I/O + sampler.
        for sampled in [false, true] {
            let blk_gb = try_build_batched_mtp_block_graph(&g, 2, 2, &[], sampled).unwrap();
            assert!(blk_gb.persistent_reuse_off());
            let b_names: std::collections::BTreeSet<String> = blk_gb
                .persistent_tensor_specs()
                .into_iter()
                .map(|t| t.0)
                .collect();
            let b_kept: std::collections::BTreeSet<String> =
                blk_gb.kept_names().into_iter().collect();
            assert!(b_names.contains("mtw_L0_Wq"));
            assert!(b_names.contains("W_head"));
            assert_eq!(b_names.contains(SAMP_RSEL), sampled);
            for j in 0..2usize {
                let sp = slot_pfx(j);
                for io in ["mt_anchor", "mt_fidx", "mt_ctl", "mt_c3", "mt_drafts"] {
                    assert!(b_names.contains(&format!("{sp}{io}")));
                }
                assert!(b_kept.contains(&format!("{sp}mts_L0_k")));
                assert_eq!(b_names.contains(&format!("{sp}{SAMP_F}")), sampled);
                assert_eq!(b_names.contains(&format!("{sp}{SAMP_I}")), sampled);
            }
            let b_nodes = blk_gb.node_io_views();
            assert_eq!(b_nodes.iter().any(|n| n.guid == "gaudium_ik_mcap"), sampled);
            assert_eq!(
                b_nodes.iter().any(|n| n.guid == "gaudium_ik_margmax"),
                !sampled
            );
            assert_eq!(
                b_nodes.iter().any(|n| n.guid == "gaudium_samp_gumbel"),
                sampled
            );
        }
    }

    #[test]
    fn lane_plan_and_mem_report_conserved_with_snap_and_mtp() {
        let mut spec = super::super::tests::mini();
        spec.inkling2.as_mut().unwrap().rel_extent = 64;
        let cfg = test_mtp_config();
        let mut d = IkDims::from_spec(&spec, 64).unwrap();
        let fmt = routed_fmt(&d);
        d = d.with_routed(true, fmt).with_kv_fp8(true, 8192).unwrap();
        let taps = cfg.check_target(&d).unwrap();
        d.keep_srcs = taps
            .iter()
            .filter_map(|t| match t {
                MtpTap::Source(s) => Some(*s),
                MtpTap::Final => None,
            })
            .collect();
        let g = MtpGeom::new(cfg, &d, 8192, 64).unwrap();
        let mp = MtpPlan::build(&g);
        let p = IkPlan::try_build(&d, 8192, 2, 64, 4).unwrap();
        let ws = MIN_SHARED_WORKSPACE_BYTES;

        // Single-lane MemReport conservation
        for snap in [true, false] {
            let l1 = try_load_ledger(&p, ws, None, Some((&mp, &g)), snap).unwrap();
            let r1 = super::super::build_mem_report_with_lanes(
                &p,
                ws,
                None,
                Some((&mp, &g)),
                snap,
                "inkling2",
                &d,
                8192,
                64,
                4,
                None,
            );
            assert!(r1.matches_plan(l1.total_bytes()));
            assert!(r1.unclassified().is_empty(), "{:?}", r1.unclassified());
            assert_eq!(r1.totals()[0], l1.breakdown().0);
            assert_eq!(r1.totals()[1], l1.breakdown().1);
            assert_eq!(r1.totals()[2], l1.breakdown().2);
        }

        // Multi-lane IkLanePlan + MemReport conservation across B=1, 2, 4 and snap toggle
        for &lanes in &[1usize, 2, 4] {
            let lp_snap = IkLanePlan::try_build(
                &d,
                &p,
                8192,
                2,
                ws,
                None,
                Some((&mp, &g)),
                true,
                4,
                lanes,
                true,
            )
            .unwrap();
            let lp_nosnap = IkLanePlan::try_build(
                &d,
                &p,
                8192,
                2,
                ws,
                None,
                Some((&mp, &g)),
                true,
                4,
                lanes,
                false,
            )
            .unwrap();
            assert_eq!(
                lp_snap.lane_bytes - lp_nosnap.lane_bytes,
                lp_snap.rings_bytes
            );
            assert_eq!(
                lp_snap.ring_arena_bytes - lp_nosnap.ring_arena_bytes,
                lp_snap.rings_bytes
            );
            assert_eq!(
                lp_snap.ring_arena_bytes,
                lp_snap.trunk_rings_bytes + lp_snap.rings_bytes
            );
            assert_eq!(lp_nosnap.ring_arena_bytes, lp_nosnap.trunk_rings_bytes);

            for lp in [&lp_snap, &lp_nosnap] {
                assert_eq!(
                    lp.kv_arena_bytes + lp.ring_arena_bytes + lp.io_arena_bytes,
                    lp.lane_bytes
                );
                let ledger = lp.record_ledger(&p, ws, None, Some((&mp, &g)));
                let report = super::super::build_mem_report_with_lanes(
                    &p,
                    ws,
                    None,
                    Some((&mp, &g)),
                    lp.snap_on,
                    "inkling2",
                    &d,
                    8192,
                    64,
                    4,
                    Some(lp),
                );
                let total = lp.total_bytes().unwrap();
                assert_eq!(ledger.total_bytes(), total);
                assert!(report.matches_plan(total));
                assert!(report.unclassified().is_empty(), "{:?}", report.unclassified());
                assert_eq!(report.totals()[0], ledger.breakdown().0);
                assert_eq!(report.totals()[1], ledger.breakdown().1);
                assert_eq!(report.totals()[2], ledger.breakdown().2);
                assert!(report.part_bytes("kv-target") > 0);
                assert!(report.part_bytes("lanes") > 0);
                assert!(report.part_bytes("drafter") > 0);
                if lanes > 1 {
                    assert!(report.part_bytes("kv-drafter-lanes") > 0);
                }
                assert_eq!(lp.check_fit(total, 8192), Ok(total));
                let err = lp.check_fit(total - 1, 8192).unwrap_err();
                assert!(err.contains(&format!("--parallel {lanes}")), "{err}");
                assert!(err.contains("short"), "{err}");
            }
        }

        // Verified capability-boundary gate rules (`ikl_lanes_admit` / `ikl_lanes_ok`)
        use crate::verified::{
            ikl_drafter_lane_safe, ikl_lanes_admit, ikl_single_stream_only, DraftKind, LaneDrafter,
        };
        assert!(ikl_lanes_ok(true, false, false, false));
        assert!(ikl_lanes_ok(true, false, true, true));
        assert!(!ikl_lanes_ok(true, false, true, false));
        assert!(!ikl_lanes_ok(true, true, false, false));
        assert!(!ikl_lanes_ok(false, false, false, false));
        assert!(!ikl_lanes_ok(false, false, true, true));
        assert!(!ikl_drafter_lane_safe(true, DraftKind::DkMtp, LaneDrafter::LdNone));
        assert!(!ikl_drafter_lane_safe(true, DraftKind::DkDFlash2, LaneDrafter::LdBatched));
        assert!(!ikl_drafter_lane_safe(true, DraftKind::DkDSpine, LaneDrafter::LdBatched));
        assert!(!ikl_drafter_lane_safe(true, DraftKind::DkOther, LaneDrafter::LdBatched));
        assert!(ikl_drafter_lane_safe(true, DraftKind::DkMtp, LaneDrafter::LdBatched));
        assert!(ikl_single_stream_only(false, false, false, 0, false, true));
        assert!(ikl_lanes_admit(
            true,
            false,
            false,
            false,
            0,
            false,
            false,
            true,
            DraftKind::DkMtp,
            LaneDrafter::LdBatched,
        ));
        assert!(!ikl_lanes_admit(
            true,
            false,
            false,
            false,
            0,
            false,
            true,
            true,
            DraftKind::DkMtp,
            LaneDrafter::LdBatched,
        ));

        // Zero global-KV sliding-only model keeps `kv_arena_bytes == 0` with exact arena conservation.
        let mut sliding_only = super::super::tests::mini();
        sliding_only.layer_types =
            vec!["sliding_attention".to_owned(); sliding_only.n_layers as usize];
        let d_sl = IkDims::from_spec(&sliding_only, 64).unwrap();
        let p_sl = IkPlan::try_build(&d_sl, 4096, 1, 64, 2).unwrap();
        assert_eq!(p_sl.kv_bytes(), 0);
        assert!(p_sl.kv.is_empty());
        let lp_sl = IkLanePlan::try_build(
            &d_sl,
            &p_sl,
            4096,
            1,
            MIN_SHARED_WORKSPACE_BYTES,
            None,
            None,
            true,
            1,
            2,
            false,
        )
        .unwrap();
        assert_eq!(lp_sl.kv_arena_bytes, 0);
        assert_eq!(lp_sl.ring_arena_bytes, lp_sl.trunk_rings_bytes);
        assert_eq!(
            lp_sl.kv_arena_bytes + lp_sl.ring_arena_bytes + lp_sl.io_arena_bytes,
            lp_sl.lane_bytes
        );
        let rep_sl = super::super::build_mem_report_with_lanes(
            &p_sl,
            MIN_SHARED_WORKSPACE_BYTES,
            None,
            None,
            false,
            "inkling2-sliding",
            &d_sl,
            4096,
            64,
            2,
            Some(&lp_sl),
        );
        assert!(rep_sl.matches_plan(lp_sl.total_bytes().unwrap()));
        assert!(lane_uses_mtp(true, false, false, 8, 4, 4096));
        assert!(!lane_uses_mtp(true, true, false, 8, 4, 4096));
        assert!(!lane_uses_mtp(true, false, true, 8, 4, 4096));
        assert!(!lane_uses_mtp(true, false, false, 4094, 4, 4096));
        assert!(ikl_batch_routed_rows_ok(8, 16, 704));
        assert!(!ikl_batch_routed_rows_ok(8, 16, 640));
        // Verify overflow-free checks do not panic near u64::MAX and preserve exact routed boundaries.
        assert!(!ikl_lanes_fit(u64::MAX, 2, 10, 100));
        assert!(!ikl_lanes_fit(2, u64::MAX, 10, 100));
        assert!(ikl_lanes_fit(0, u64::MAX, 100, 100));
        assert!(ikl_lanes_fit(4, 0, 100, 100));
        assert!(!ikl_batch_routed_rows_ok(u64::MAX / 2, 4, u64::MAX));
        assert!(!ikl_batch_routed_rows_ok(u64::MAX, 1, 100));
        assert!(!ikl_batch_routed_rows_ok(1, u64::MAX, 100));
        assert!(!ikl_batch_routed_rows_ok(1, 1, 5));
        assert!(ikl_batch_routed_rows_ok(1, 1, 6));
        assert!(!ikl_batch_routed_rows_ok(1, 1, 4));
    }

    #[test]
    fn batched_graphs_never_feed_concat_into_split() {
        let assert_no_concat_split = |label: &str, gb: &GraphBuilder| {
            let views = gb.node_io_views();
            let mut concat_outs: std::collections::BTreeSet<(usize, String)> =
                std::collections::BTreeSet::new();
            for n in &views {
                if n.guid == "concat" {
                    for o in &n.outputs {
                        if !o.persistent {
                            concat_outs.insert((o.id, o.name.to_string()));
                        }
                    }
                }
            }
            for n in &views {
                if n.guid == "split" {
                    for inp in &n.inputs {
                        assert!(
                            !concat_outs.contains(&(inp.id, inp.name.to_string())),
                            "{label}: split node '{}' consumes intermediate concat output '{}' (Synapse removeOppositeConcatSplitSequence hazard)",
                            n.name,
                            inp.name
                        );
                    }
                }
            }
        };

        let mut spec = super::super::tests::mini();
        spec.inkling2.as_mut().unwrap().rel_extent = 64;
        let cfg = test_mtp_config();
        let mut d = IkDims::from_spec(&spec, 8).unwrap();
        let fmt = routed_fmt(&d);
        d = d.with_routed(true, fmt);
        let taps = cfg.check_target(&d).unwrap();
        d.keep_srcs = taps
            .iter()
            .filter_map(|t| match t {
                MtpTap::Source(s) => Some(*s),
                MtpTap::Final => None,
            })
            .collect();
        let g = MtpGeom::new(cfg, &d, 8192, 8).unwrap().with_fp8(false, false);

        for keep_taps in [false, true] {
            let ts = if keep_taps { [4u64, 4] } else { [1u64, 1] };
            let step_gb =
                try_build_batched_step_graph(&d, 8192, 2, &ts, &[], true, keep_taps).unwrap();
            assert_no_concat_split(&format!("bstep(keep_taps={keep_taps})"), &step_gb);
        }
        let ctx_gb = try_build_batched_mtp_ctx_graph(&g, &[4, 4], &[]).unwrap();
        assert_no_concat_split("mtp_ctx", &ctx_gb);
        let blk_gb = try_build_batched_mtp_block_graph(&g, 2, 2, &[], true).unwrap();
        assert_no_concat_split("mtp_block", &blk_gb);
    }

    #[test]
    fn batched_prepare_keys_covers_all_reachable_shapes() {
        let buckets = crate::engine::graph_shared::step_buckets(4);
        let keys = batched_prepare_keys(3, &buckets, true, true, 4, true);
        for b in 1..=3 {
            let ts_k0 = vec![1u64; b];
            let ts_mtp = vec![4u64; b];
            assert!(
                keys.iter().any(|(t, _)| *t == BatchedRecipeTarget::MtpCtx(ts_mtp.clone())),
                "missing batched MTP ctx for B={b}"
            );
            for &nch in &buckets {
                for sampled in [false, true] {
                    assert!(
                        keys.iter().any(|(t, _)| {
                            *t == BatchedRecipeTarget::Step(BatchedStepKey {
                                ts: ts_k0.clone(),
                                nch,
                                sampled,
                                keep_taps: false,
                            })
                        }),
                        "missing batched K=0 step B={b} C={nch} sampled={sampled}"
                    );
                    assert!(
                        keys.iter().any(|(t, _)| {
                            *t == BatchedRecipeTarget::Step(BatchedStepKey {
                                ts: ts_mtp.clone(),
                                nch,
                                sampled,
                                keep_taps: true,
                            })
                        }),
                        "missing batched MTP verify B={b} C={nch} sampled={sampled}"
                    );
                    assert!(
                        keys.iter().any(|(t, _)| *t == BatchedRecipeTarget::MtpBlk(b, nch, sampled)),
                        "missing batched MTP block B={b} C={nch} sampled={sampled}"
                    );
                }
            }
        }
    }

    #[test]
    fn ik_reuse_snap_toggle_gates_snapshot_resume() {
        use crate::verified::{ikr_cap, ikr_pick, ikr_slack, ikr_start};
        let min_rows = 1u64;
        // Live hi=2000 wrote past r_live(599)+slack(1020), while snapshot holds exact prefix.
        assert_eq!(ikl_pick_resume(false, min_rows, 599, 2000, 599, 600, 1020), IkResume::IrFresh);
        assert_eq!(ikl_pick_resume(true, min_rows, 599, 2000, 599, 600, 1020), IkResume::IrSnap);
        // With zero live overlap (`r_live = 0`), both off and on return IrFresh even if rs > 0.
        assert_eq!(ikl_pick_resume(true, min_rows, 0, 0, 599, 600, 1020), IkResume::IrFresh);
        // Live-ring resume stays active when snap_on is false and hi_live is within slack,
        // and prefers live over snapshot when both are safe.
        assert_eq!(ikl_pick_resume(false, min_rows, 599, 1000, 599, 600, 1020), IkResume::IrLive);
        assert_eq!(ikl_pick_resume(true, min_rows, 599, 1000, 599, 600, 1020), IkResume::IrLive);
        // When r_snap > r_live and live exceeded slack while clamped min(r_snap, r_live) stays intact, snapshot resumes.
        assert_eq!(ikl_pick_resume(true, 64, 80, 120, 90, 90, 20), IkResume::IrSnap);

        // Exact positive resume fixtures preserved in Rust tests (laws state the safety bounds).
        assert_eq!(ikl_pick_resume(false, 1, 2, 2, 0, 0, 1), IkResume::IrLive);
        assert_eq!(ikl_pick_resume(true, 1, 2, 2, 0, 0, 1), IkResume::IrLive);
        assert_eq!(ikl_pick_resume(true, 1, 2, 4, 3, 2, 1), IkResume::IrSnap);

        // Verified ikr_* prefix-reuse contract checks (ported from deleted Wave inkling2_reuse.rs).
        let p = ikr_pick(100, 120, 100, 100, 508);
        assert_eq!((p, ikr_start(p, 100, 100)), (IkResume::IrLive, 100));
        let p = ikr_pick(50, 60, 80, 80, 508);
        assert_eq!((p, ikr_start(p, 50, 80)), (IkResume::IrLive, 50));
        let p = ikr_pick(100, 100 + 509, 100, 100, 508);
        assert_eq!((p, ikr_start(p, 100, 100)), (IkResume::IrSnap, 100));
        let p = ikr_pick(60, 1000, 90, 90, 508);
        assert_eq!((p, ikr_start(p, 60, 90)), (IkResume::IrSnap, 60));
        assert_eq!(ikr_pick(100, 1000, 100, 1000, 508), IkResume::IrFresh);
        assert_eq!(ikr_slack(2048, 1024, 512, 4), 508);
        assert_eq!(ikr_slack(2048, 1024, 1024, 4), 1020);
        assert_eq!(ikr_slack(1024, 1024, 512, 4), 0);
        assert_eq!(ikr_cap(1, 1), 0);
        assert_eq!(ikr_cap(5, 1), 0);
        assert_eq!(ikr_pick(ikr_cap(1, 1), 1, 0, 0, 508), IkResume::IrFresh);
        assert_eq!(ikr_cap(3, 0), 0);
        assert_eq!(ikl_pick_resume(true, 64, 63, 63, 63, 63, 1020), IkResume::IrFresh);
        assert_eq!(ikl_pick_resume(true, 64, 64, 64, 0, 0, 1020), IkResume::IrLive);
        assert_eq!(ikl_pick_resume(false, 64, 64, 64, 64, 64, 1020), IkResume::IrLive);
        assert_eq!(ikl_pick_resume(true, 64, 64, 2000, 64, 64, 1020), IkResume::IrSnap);
        assert_eq!(ikl_pick_resume(false, 64, 64, 2000, 64, 64, 1020), IkResume::IrFresh);
    }
}
