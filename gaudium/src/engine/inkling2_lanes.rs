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
use super::mtp::{layer_linear_as, mtp_linear_as, rms_as, rope, MtpGeom, DH, MAIN_SHARED};
use super::reuse::IkReuse;
use crate::core::lanes::{batch_chunks, run_done, step_chunks, LaneTable, Offer};
use crate::engine::graph_shared;
use crate::engine::lane_slices::{Slice, SliceDriver, SlicedLanes, Turn};
use crate::engine::sampler::{append_sampler_as, is_sampler_param, SamplerAt, SAMP_F, SAMP_I, SAMP_RSEL};
use crate::engine::{FeedHead, LaneDone, LaneFeed, LaneJob, LaneOut, LaneView};
use crate::verified::{
    ikl_batch_routed_rows_ok, ikl_lane_bytes, ikl_lane_io_arena, ikl_lane_kv_arena,
    ikl_lane_ring_arena, ikl_lanes_fit, ikl_lanes_shortfall, ikl_lanes_total, ikr_plan_len,
    ln_lane_cursor_next, ln_lanes_fit, ln_spec_batched, mtp_ctx_chunks, mtp_ctx_seen, mtp_frnn_row,
    sampling_request_admitted, MtpW,
};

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
    /// Per-lane aligned global KV caches (`plan.kv` + global `mts_L*`).
    pub global_kv_bytes: u64,
    /// Per-lane aligned trunk sliding/conv rings (`plan.rings`).
    pub trunk_rings_bytes: u64,
    /// Per-lane aligned sliding/conv/drafter-ring buffers (`plan.rings` + windowed `mts_L*`).
    pub rings_bytes: u64,
    /// Per-lane non-ring drafter state (`mt_c3`).
    pub mtp_state_bytes: u64,
    /// Exact verified per-lane KV arena size (`ikl_lane_kv_arena`).
    pub kv_arena_bytes: u64,
    /// Exact verified per-lane ring arena size (`ikl_lane_ring_arena`).
    pub ring_arena_bytes: u64,
    /// Exact verified per-lane I/O and drafter-scratch arena size (`ikl_lane_io_arena`).
    pub io_arena_bytes: u64,
    /// Exact verified footprint of one lane (`ikl_lane_bytes`).
    pub lane_bytes: u64,
    /// Aligned shared buffers outside all lanes (`shared` in `ikl_lanes_total`).
    pub shared_bytes: u64,
    /// Batched step persistent I/O & verify taps shared across slots (`ids`, `tokens`, `A*_out`, `h_final`).
    pub batched_shared_acts: BTreeMap<String, u64>,
    /// Shared non-per-lane MTP scratch activations (`mp.acts` minus `mt_c3`, `mt_anchor`, ...).
    pub mtp_shared_acts: BTreeMap<String, u64>,
    /// Per-lane `mt_c3` byte size when MTP is configured.
    pub mt_c3_bytes: u64,
    /// Names & sizes of per-lane I/O buffers allocated in `io_arena`.
    pub io_items: Vec<(String, u64)>,
    /// The step taps' buffers among `batched_shared_acts` that a NIC core reads, with their
    /// bytes (empty without taps).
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
        let tap_lens = match &d.insight {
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

        Ok(Self {
            lanes,
            snap_on,
            routed_plan_cap,
            global_kv_bytes,
            trunk_rings_bytes,
            rings_bytes,
            mtp_state_bytes,
            kv_arena_bytes,
            ring_arena_bytes,
            io_arena_bytes,
            lane_bytes,
            shared_bytes: shared,
            batched_shared_acts,
            mtp_shared_acts,
            mt_c3_bytes,
            io_items,
            tap_lens,
        })
    }

    pub(super) fn total_bytes(&self) -> Result<u64, String> {
        ikl_lanes_total(self.lanes as u64, self.lane_bytes, self.shared_bytes)
            .ok_or_else(|| "Inkling 2 multi-lane HBM total overflows u64".to_string())
    }

    /// Checks whether all `self.lanes` fit inside `usable` HBM bytes, returning a descriptive
    /// shortfall error using the verified `ikl_lanes_fit` and `ikl_lanes_shortfall` rules.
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

/// Per-lane device buffers and cached single-lane launches swapped on `activate(eng, lane)`.
pub(super) struct IkLaneBufs {
    pub kv_addr: BTreeMap<String, (u64, u64)>,
    pub reuse: IkReuse,
    pub pf_prepared: Vec<Option<(u64, u64, PreparedLaunch)>>,
    pub cursor: u64,
    pub samp_f: u64,
    pub samp_i: u64,
    /// MTP state & I/O addresses owned by this lane (`mts_L*`, `mt_c3`, `mt_{anchor,fidx,ctl,drafts}`).
    pub mtp_addr: BTreeMap<String, u64>,
    pub mtp_fidx: u64,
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
    pub step: HashMap<BatchedStepKey, CompiledRecipe>,
    pub mtp_ctx: HashMap<Vec<u64>, CompiledRecipe>,
    pub mtp_blk: HashMap<(usize, u64, bool), CompiledRecipe>,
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
    let mut step = HashMap::new();
    let mut mtp_ctx = HashMap::new();
    let mut mtp_blk = HashMap::new();
    let (mut max_ws, mut hits, mut built) = (0u64, 0u64, 0u64);
    for (i, ((target, label), gb)) in keys.into_iter().zip(graphs).enumerate() {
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
        match target {
            BatchedRecipeTarget::Step(k) => {
                step.insert(k, r);
            }
            BatchedRecipeTarget::MtpCtx(ts) => {
                mtp_ctx.insert(ts, r);
            }
            BatchedRecipeTarget::MtpBlk(b, nch, sampled) => {
                mtp_blk.insert((b, nch, sampled), r);
            }
        }
    }
    Ok(PreparedBatchedRecipes {
        step,
        mtp_ctx,
        mtp_blk,
        max_ws,
        hits,
        built,
    })
}

pub(super) struct IkLaneRt {
    pub n: usize,
    pub active: usize,
    pub table: LaneTable,
    pub plan: IkLanePlan,
    pub bufs: Vec<IkLaneBufs>,
    pub shared_acts: BTreeMap<String, (u64, u64)>,
    pub step_recipes: HashMap<BatchedStepKey, CompiledRecipe>,
    pub mtp_ctx_recipes: HashMap<Vec<u64>, CompiledRecipe>,
    pub mtp_blk_recipes: HashMap<(usize, u64, bool), CompiledRecipe>,
    pub drain_failed: bool,
}

impl IkLaneRt {
    /// Preserves batched lane recipe handles without calling `synRecipeDestroy` when device
    /// teardown cannot prove streams have drained cleanly.
    pub(super) fn leak_recipes_for_device_teardown(&mut self) {
        for r in self.step_recipes.values_mut() {
            r.leak_for_device_teardown();
        }
        for r in self.mtp_ctx_recipes.values_mut() {
            r.leak_for_device_teardown();
        }
        for r in self.mtp_blk_recipes.values_mut() {
            r.leak_for_device_teardown();
        }
    }
}

/// Swaps all per-lane mutable state between `eng` and `b`.
fn swap_fields(eng: &mut Inkling2Engine, b: &mut IkLaneBufs) {
    std::mem::swap(&mut eng.kv_addr, &mut b.kv_addr);
    std::mem::swap(&mut eng.reuse, &mut b.reuse);
    std::mem::swap(&mut eng.pf_prepared, &mut b.pf_prepared);
    if let Some(st) = eng.mtp.as_mut() {
        for (name, lane_addr) in &mut b.mtp_addr {
            if let Some(eng_addr) = st.addr.get_mut(name) {
                std::mem::swap(eng_addr, lane_addr);
            }
        }
        std::mem::swap(&mut st.fidx, &mut b.mtp_fidx);
    }
}

/// Makes `lane` the engine's active lane so existing prefill and single-lane helpers operate on it.
pub(super) fn activate(eng: &mut Inkling2Engine, lane: usize) {
    let Some(mut rt) = eng.lanes.take() else {
        return;
    };
    if rt.active != lane {
        let cur = rt.active;
        swap_fields(eng, &mut rt.bufs[cur]);
        swap_fields(eng, &mut rt.bufs[lane]);
        rt.active = lane;
        if let Some(st) = eng.mtp.as_mut() {
            st.lane = lane;
        }
    }
    eng.lanes = Some(rt);
}

pub(crate) struct Run {
    id: u64,
    params: GenParams,
    cancel: Arc<AtomicBool>,
    out: Box<dyn FnMut(LaneOut) + Send>,
    exclusive: bool,
    prompt_len: u64,
    budget: SequenceBudget,
    eos: Vec<i32>,
    cursor: u64,
    cur_tok: i32,
    sampled: bool,
    generated: Vec<i32>,
    stopped_by_eos: bool,
    stopped_by_cancel: bool,
    ttft_ms: f64,
    prefill_tok_s: f64,
    ttft_recipe_ms: f64,
    t_decode: Option<Instant>,
    steps: u64,
    reused: u64,
    prefix_common: u64,
    fidx: u64,
    drafted: u64,
    accepted: u64,
    used_mtp: bool,
    /// The decode launches reported to the request so far (`LaneOut::Step`).
    lane_steps: crate::engine::LaneSteps,
    /// `--circuit-breaker`: the request's watcher (its loop detector and the NIC scan of the
    /// lane's rows; a lane's batched steps pick their tokens on the card).
    breaker: Option<Arc<crate::circuit_breaker::Breaker>>,
    /// Penalties, `logit_bias`, a grammar: the request's own pick from its kept rows (it runs
    /// batched `K = 0` steps).
    pick: Option<graph_shared::LanePick>,
}

impl Run {
    graph_shared::lane_run_common!(emit);

    fn done(&self) -> bool {
        run_done(self.stopped_by_eos, self.stopped_by_cancel, self.budget.remaining())
    }

}

/// Every lane's decode launches handed over since the last report (`Run::report_steps`).
fn report_steps(runs: &mut [Option<Run>]) {
    for run in runs.iter_mut().flatten() {
        run.report_steps();
    }
}

fn view(rt: &IkLaneRt, runs: &[Option<Run>], pre: &[Option<Prefilling>]) -> Vec<LaneView> {
    graph_shared::lane_views(&rt.table, rt.n, |i| {
        // (a lane whose prompt is being prefilled holds its run in `pre`)
        let r = runs[i]
            .as_ref()
            .or_else(|| pre.get(i).and_then(Option::as_ref).map(|p| &p.run));
        r.map(|r| graph_shared::LaneJobView {
            id: r.id,
            prompt_tokens: r.prompt_len,
            generated: r.generated.len() as u64,
            reused: r.reused,
        })
    })
}

fn publish(eng: &Inkling2Engine, feed: &mut dyn LaneFeed, runs: &[Option<Run>], pre: &[Option<Prefilling>]) {
    let v = view(eng.lanes.as_ref().expect("lanes"), runs, pre);
    eng.live.lane_view(&v);
    feed.lanes(&v);
}

fn live_alone(eng: &Inkling2Engine) -> bool {
    eng.lanes.as_ref().is_none_or(|rt| rt.table.busy() <= 1)
}

fn done_event(report: Result<GenReport, String>, eng: &Inkling2Engine, exclusive: bool) -> LaneOut {
    LaneOut::Done(Box::new(LaneDone {
        report,
        vision: if exclusive { eng.last_vision_report() } else { None },
        prefix: eng.prefix_stats(),
        host_tier: None,
    }))
}

fn lane_offer(eng: &Inkling2Engine, lane: usize, job: &LaneJob) -> Offer {
    let rt = eng.lanes.as_ref().expect("lanes");
    let ru = if rt.active == lane {
        &eng.reuse
    } else {
        &rt.bufs[lane].reuse
    };
    let (img_tok, img_keys) = match (&eng.vision, &job.images) {
        (Some(v), Some(imgs)) if !imgs.is_empty() => {
            use std::hash::{Hash, Hasher};
            let m = v.merge();
            let keys: Vec<(u64, u64)> = imgs
                .iter()
                .map(|im| {
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    (im.grid_h, im.grid_w).hash(&mut h);
                    im.pixels.hash(&mut h);
                    (h.finish(), ((im.grid_h / m) * (im.grid_w / m)) as u64)
                })
                .collect();
            (v.image_token_id(), keys)
        }
        _ => (-1, Vec::new()),
    };
    ru.offer(&job.prompt, img_tok, &img_keys, job.params.cache_prompt)
}

fn check_unpoisoned(poisoned: bool) -> Result<(), String> {
    if poisoned {
        return Err("Inkling2 engine is poisoned after a failed stream drain".into());
    }
    Ok(())
}

fn record_drain_result(
    rt_opt: Option<&mut IkLaneRt>,
    dev_undrained: bool,
    err: &str,
    sync_res: Result<(), String>,
) -> Result<(), String> {
    let drain_ok = sync_res.is_ok() && !dev_undrained;
    let was_poisoned = rt_opt.as_ref().is_some_and(|rt| rt.drain_failed);
    let poisoned = crate::verified::ikl_poison_next(was_poisoned, drain_ok);
    if let Some(rt) = rt_opt {
        rt.drain_failed = crate::verified::ikl_poison_next(rt.drain_failed, drain_ok);
    }
    if let Err(de) = sync_res {
        return Err(format!("stream drain failed after error ({err}): {de}"));
    }
    if poisoned {
        return Err(format!(
            "device left undrained or staging abandoned after error ({err})"
        ));
    }
    Ok(())
}

fn fail_lane_start_with_drain(
    eng: &mut Inkling2Engine,
    end_live: bool,
    exclusive: bool,
    err: String,
    out: &mut Box<dyn FnMut(LaneOut) + Send>,
    breaker: Option<&crate::circuit_breaker::Breaker>,
    drain: impl FnOnce(&mut Inkling2Engine) -> Result<(), String>,
) -> Result<(), String> {
    if end_live {
        eng.live.end_request();
    }
    let sync_res = drain(eng);
    if sync_res.is_err() {
        eng.dev.mark_undrained();
    }
    // a failure the circuit breaker did not cause is recorded as its fault event
    if let Some(b) = breaker.filter(|b| !b.ended()) {
        b.fault(&err);
    }
    // step taps: the lane's request ends with its start
    let active = eng.lanes.as_ref().map_or(0, |rt| rt.active);
    let err = match super::insight_rt::end_request_on(eng, active) {
        Ok(()) => err,
        Err(te) => format!("{err}; {te}"),
    };
    let dev_undrained = eng.dev.is_undrained() || eng.stage_io.is_empty();
    if dev_undrained || sync_res.is_err() {
        eng.preserve_resources_for_teardown();
    }
    out(done_event(Err(err.clone()), eng, exclusive));
    record_drain_result(eng.lanes.as_mut(), dev_undrained, &err, sync_res)
}

fn fail_lane_start(
    eng: &mut Inkling2Engine,
    end_live: bool,
    exclusive: bool,
    err: String,
    out: &mut Box<dyn FnMut(LaneOut) + Send>,
    breaker: Option<&crate::circuit_breaker::Breaker>,
) -> Result<(), String> {
    fail_lane_start_with_drain(eng, end_live, exclusive, err, out, breaker, |e| {
        e.dev.sync_all().map_err(|se| se.to_string())
    })
}

/// A lane's request while its prompt is prefilled, tile by tile (the lane is in its prefill
/// state): its run as `begin_lane` set it up, and where the prefill stands.
pub(crate) struct Prefilling {
    run: Run,
    prompt: Vec<i32>,
    /// Prompt rows taken over from the lane's held prefix.
    start: usize,
    t_start: Instant,
    st: IkPrefill,
}

/// Admits `job` into the free lane `lane`: checks it, writes its sampler parameters and takes
/// over the prefix the lane holds. No prompt tile runs yet. `Ok(None)`: the request already
/// ended (its `Done` is sent).
fn begin_lane(eng: &mut Inkling2Engine, lane: usize, job: LaneJob) -> Result<Option<Prefilling>, String> {
    let exclusive = job.exclusive(true);
    let LaneJob {
        id,
        prompt,
        params,
        images,
        audio,
        cancel,
        mut out,
    } = job;
    if let Err(e) = check_unpoisoned(eng.is_poisoned()) {
        out(done_event(Err(e.clone()), eng, exclusive));
        return Err(e);
    }
    activate(eng, lane);
    out(LaneOut::Started { lane, steps: true });

    if audio.is_some_and(|clips| !clips.is_empty()) {
        out(done_event(
            Err("this model has no audio input".into()),
            eng,
            exclusive,
        ));
        return Ok(None);
    }
    if let Some(im) = images.filter(|v| !v.is_empty()) {
        if let Err(e) = eng.set_request_images(im) {
            out(done_event(Err(e), eng, false));
            return Ok(None);
        }
    }
    if let Some(v) = eng.vision.as_mut() {
        if let Err(e) = v.begin_request(&prompt, eng.step_prefill) {
            out(done_event(Err(e), eng, exclusive));
            return Ok(None);
        }
    }
    if prompt.is_empty() {
        out(done_event(Err("prompt must contain at least 1 token".into()), eng, exclusive));
        return Ok(None);
    }
    let sampled = params.temperature > 0.0;
    if !sampling_request_admitted(eng.samp_ready, sampled) {
        out(done_event(
            Err("a sampled request in a lane needs the on-card sampler, which this model or kernel directory lacks".into()),
            eng,
            exclusive,
        ));
        return Ok(None);
    }
    if let Some(why) = crate::engine::option_support::lane_refusal(&params) {
        out(done_event(Err(why.into()), eng, exclusive));
        return Ok(None);
    }
    if let Some(&bad) = prompt.iter().find(|&&tok| tok < 0 || (tok as u64) >= eng.dims.vocab_in) {
        out(done_event(
            Err(format!("prompt token id {bad} is outside vocabulary 0..{}", eng.dims.vocab_in)),
            eng,
            exclusive,
        ));
        return Ok(None);
    }
    let budget = match SequenceBudget::admit(prompt.len() as u64, Some(params.max_new), eng.max_ctx) {
        Ok(b) => b,
        Err(e) => {
            out(done_event(
                Err(format!("SequenceBudget rejected prompt/max_new: {e:?}")),
                eng,
                exclusive,
            ));
            return Ok(None);
        }
    };
    let mut eos = eng.eos_ids.clone();
    for &t in &params.extra_eos_ids {
        if !eos.contains(&t) {
            eos.push(t);
        }
    }

    // (the engine's own sampler parameters, which the prompt's readout reads, are written in the
    // lane's last prefill slice: another lane may be admitted before it)
    if sampled {
        // Mirror per-lane sampler params into the active slot's `s{j}_samp_{f,i}` buffers.
        let d = eng.dev_sample_params(&params);
        let (af, ai) = {
            let rt = eng.lanes.as_ref().expect("lanes");
            (rt.bufs[lane].samp_f, rt.bufs[lane].samp_i)
        };
        let buf = eng.stage_io.as_mut_slice();
        for (i, v) in d.f.iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in d.i.iter().enumerate() {
            buf[64 + i * 4..64 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        if let Err(e) = eng
            .dev
            .copy_h2d_pinned_batch_sync(&eng.stage_io, &[(0, 32, af), (64, 32, ai)])
        {
            fail_lane_start(
                eng,
                false,
                exclusive,
                format!("write lane sampler parameters H2D: {e}"),
                &mut out,
                None,
            )?;
            return Ok(None);
        }
    }

    let method_label = eng.live_method_label(&params);
    let running = eng.lanes.as_ref().map_or(1, |rt| rt.table.busy() as usize);
    eng.live.begin_lane(lane, prompt.len() as u64, &method_label, running);

    let t_start = Instant::now();
    // `--circuit-breaker`: the request's watcher; step taps: the lane's prompt, before its
    // prefill writes the lane's caches (also a request that asks for no readout)
    let breaker = crate::circuit_breaker::Breaker::begin();
    if let Err(e) = super::insight_rt::begin_request_on(eng, lane, &prompt, params.insight.clone(), params.steer_ask(), breaker.clone()) {
        fail_lane_start(eng, live_alone(eng), exclusive, e, &mut out, breaker.as_deref())?;
        return Ok(None);
    }
    let (start, prefix_common) = match eng.reuse_begin(&prompt, params.cache_prompt) {
        Ok(v) => v,
        Err(e) => {
            fail_lane_start(eng, live_alone(eng), exclusive, e, &mut out, breaker.as_deref())?;
            return Ok(None);
        }
    };
    if start > 0 {
        eng.live.set_cached(start as u64);
        out(LaneOut::PromptCached(start as u64));
    }
    let st = eng.prefill_begin(prompt.len(), start);
    let pick = graph_shared::LanePick::new(&params, prompt.len());
    let run = Run {
        id,
        params,
        cancel,
        out,
        exclusive,
        prompt_len: prompt.len() as u64,
        budget,
        eos,
        cursor: prompt.len() as u64,
        cur_tok: prompt[0],
        sampled,
        generated: Vec::new(),
        stopped_by_eos: false,
        stopped_by_cancel: false,
        ttft_ms: 0.0,
        prefill_tok_s: 0.0,
        ttft_recipe_ms: 0.0,
        t_decode: None,
        steps: 0,
        reused: start as u64,
        prefix_common: prefix_common as u64,
        // (set after the readout: `finish_prefill`)
        fidx: 0,
        drafted: 0,
        accepted: 0,
        used_mtp: false,
        lane_steps: crate::engine::LaneSteps::default(),
        breaker,
        pick,
    };
    Ok(Some(Prefilling {
        run,
        prompt,
        start,
        t_start,
        st,
    }))
}

/// Lane `lane`'s next prefill slice: one tile, and after the prompt's last tile the readout of
/// its last row (`Ready(Some(first token))`). A request cancelled since the slice before runs no
/// tile (`Ready(None)`). Each tile is synchronised: nothing is in flight after a slice.
fn prefill_slice(eng: &mut Inkling2Engine, lane: usize, p: &mut Prefilling) -> Result<Slice<Option<i32>>, String> {
    activate(eng, lane);
    let cancelled =
        p.run.cancel.load(Ordering::Relaxed) || p.run.breaker.as_ref().is_some_and(|b| b.ended());
    if cancelled {
        return Ok(Slice::Ready(None));
    }
    eng.live.select_prefill_lane(lane);
    if p.st.tiles_left() > 0 {
        eng.prefill_run_tile(&mut p.st, &p.prompt)?;
    }
    if p.st.tiles_left() > 0 {
        return Ok(Slice::More);
    }
    if p.run.sampled {
        eng.begin_samp_request(&p.run.params, p.prompt.len())?;
    }
    let first_tok = eng.prefill_readout(&mut p.st, &p.prompt, &p.run.params)?;
    Ok(Slice::Ready(Some(first_tok)))
}

/// After lane `lane`'s last prefill slice: its first token (`None`: the request was cancelled
/// before its prompt was in). `Ok(None)`: the request already ended (its `Done` is sent).
fn finish_prefill(
    eng: &mut Inkling2Engine,
    lane: usize,
    p: Prefilling,
    first: Option<i32>,
) -> Result<Option<Run>, String> {
    activate(eng, lane);
    let Prefilling {
        mut run,
        prompt,
        start,
        t_start,
        st,
    } = p;
    run.ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let Some(first_tok) = first else {
        run.stopped_by_cancel = true;
        return Ok(Some(run));
    };
    run.ttft_recipe_ms = st.recipe_ms();
    // the drafter's context column the readout set (the lane is active)
    run.fidx = eng.mtp.as_ref().map_or(0, |m| m.fidx);
    let prefilled = prompt.len() - start;
    run.prefill_tok_s = (prefilled as f64) / ((run.ttft_ms - run.ttft_recipe_ms).max(1e-6) / 1000.0);
    run.observe_cancel();
    if run.budget.remaining() > 0 && !run.stopped_by_cancel {
        eng.live.lane_first(run.ttft_ms);
        let logits = eng.pf_scratch["logits"];
        let taken = match run.pick.as_mut() {
            Some(pick) => {
                let sp = eng.dev_sample_params(&run.params);
                let (width, cap) = (eng.dims.vocab_out, eng.dims.logit_softcap);
                pick.take(&eng.dev, &mut eng.stage_io, &run.params, logits, width, cap, &sp, run.prompt_len - 1)
            }
            None => eng.push_logprob(logits, &run.params, first_tok).map(|()| Some(first_tok)),
        };
        match taken {
            Err(e) => {
                fail_lane_start(eng, live_alone(eng), run.exclusive, e, &mut run.out, run.breaker.as_deref())?;
                return Ok(None);
            }
            Ok(Some(tok)) => run.emit(tok),
            // the request's pick failed: it ends with the reason (`end_lane`)
            Ok(None) => run.stopped_by_cancel = true,
        }
    }
    if let Err(e) = eng.reuse_prompt_in() {
        fail_lane_start(eng, live_alone(eng), run.exclusive, e, &mut run.out, run.breaker.as_deref())?;
        return Ok(None);
    }
    run.t_decode = Some(Instant::now());
    Ok(Some(run))
}

impl SlicedLanes for Inkling2Engine {
    type Pre = Prefilling;
    type Ready = Option<i32>;
    type Run = Run;

    fn lane_table(&self) -> &LaneTable {
        &self.lanes.as_ref().expect("lanes").table
    }

    fn lane_table_mut(&mut self) -> &mut LaneTable {
        &mut self.lanes.as_mut().expect("lanes").table
    }

    fn tiles_left(p: &Prefilling) -> u64 {
        p.st.tiles_left()
    }

    fn prefill_slice(&mut self, lane: usize, p: &mut Prefilling) -> Result<Slice<Option<i32>>, String> {
        prefill_slice(self, lane, p)
    }

    fn finish_prefill(&mut self, lane: usize, p: Prefilling, first: Option<i32>) -> Result<Option<Run>, String> {
        finish_prefill(self, lane, p, first)
    }

    fn fail_prefill(&mut self, lane: usize, mut p: Prefilling, err: String) -> Result<Option<Run>, String> {
        activate(self, lane);
        let breaker = p.run.breaker.clone();
        fail_lane_start(self, live_alone(self), p.run.exclusive, err, &mut p.run.out, breaker.as_deref())?;
        Ok(None)
    }

    fn drain_prefill(&mut self) -> Result<(), String> {
        // (every tile is synchronised: nothing is in flight)
        Ok(())
    }

    fn run_done(run: &Run) -> bool {
        run.done()
    }
}

fn lane_report_method(
    draft_method: Option<&str>,
    used_mtp: bool,
    spec_rows: u64,
    prec: &str,
    sampled: bool,
) -> String {
    let mode = if sampled { "sampled" } else { "greedy" };
    match draft_method {
        Some(name) if used_mtp => {
            format!("{name} K={} {prec} {mode}", spec_rows - 1)
        }
        _ => format!("K=0 {prec} {mode}"),
    }
}

fn end_lane(eng: &mut Inkling2Engine, lane: usize, mut run: Run) {
    activate(eng, lane);
    // step taps: the lane's request ends (with a capture, its key rows are read back)
    let tap_end = super::insight_rt::end_request_on(eng, lane);
    // a request its circuit breaker ended fails with the breaker's reason; a failure of the
    // taps is recorded as the guard's fault event
    let failed = match (&run.breaker, tap_end) {
        (Some(b), _) if b.ended() => Some(b.why().unwrap_or_else(|| "circuit breaker".into())),
        (_, Ok(())) if run.pick.as_ref().is_some_and(|p| p.failed().is_some()) => {
            run.pick.as_ref().and_then(|p| p.failed()).map(str::to_string)
        }
        (b, Err(e)) => {
            if let Some(b) = b {
                b.fault(&e);
            }
            Some(e)
        }
        (_, Ok(())) => None,
    };
    if let Some(e) = failed {
        let generated = std::mem::take(&mut run.generated);
        eng.reuse_request_done(run.prompt_len as usize, &generated);
        eng.requests += 1;
        if live_alone(eng) {
            eng.live.end_request();
        }
        run.report_steps();
        let ev = done_event(Err(e), eng, run.exclusive);
        (run.out)(ev);
        return;
    }
    let decode_ms = run
        .t_decode
        .map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
    let n_dec = run.generated.len().saturating_sub(1) as u64;
    let rates = graph_shared::step_rates(n_dec, run.steps, decode_ms);
    let prec = super::readout::precision_label(eng.dims.fp8, eng.dims.kv_fp8);
    let method = lane_report_method(
        eng.draft.as_ref().map(|s| s.method_name()),
        run.used_mtp || run.drafted > 0,
        eng.spec_rows,
        prec,
        run.sampled,
    );
    let generated = std::mem::take(&mut run.generated);
    eng.reuse_request_done(run.prompt_len as usize, &generated);
    eng.requests += 1;
    let report = GenReport {
        prompt_tokens: run.prompt_len as usize,
        reused_tokens: run.reused,
        prefix_common: run.prefix_common,
        generated_tokens: generated,
        ttft_ms: run.ttft_ms,
        prefill_tok_s: run.prefill_tok_s,
        decode_ms,
        decode_tok_s: rates.decode_tok_s,
        ms_per_step: rates.ms_per_step,
        stopped_by_eos: run.stopped_by_eos,
        stopped_by_cancel: run.stopped_by_cancel,
        launches: run.steps,
        tokens_per_launch: rates.tokens_per_launch,
        method,
        ttft_recipe_ms: run.ttft_recipe_ms,
        drafted: run.drafted,
        draft_accepted: run.accepted,
        ..GenReport::default()
    };
    if live_alone(eng) {
        eng.live.end_request();
    }
    run.report_steps();
    let ev = done_event(Ok(report), eng, run.exclusive);
    (run.out)(ev);
}

fn batched_step_pool(eng: &Inkling2Engine, lanes: &[usize], sampled: bool) -> BTreeMap<String, u64> {
    let rt = eng.lanes.as_ref().expect("lanes");
    let mut pool = eng.weights_addr.clone();
    for (k, &(v, _)) in &rt.shared_acts {
        pool.insert(k.clone(), v);
    }
    if sampled {
        pool.insert(SAMP_RSEL.to_string(), eng.step_act_addr[SAMP_RSEL].0);
    }
    for (slot, &lane) in lanes.iter().enumerate() {
        let sp = slot_pfx(slot);
        let (kv_src, cursor, sf, si) = if rt.active == lane {
            (&eng.kv_addr, rt.bufs[lane].cursor, rt.bufs[lane].samp_f, rt.bufs[lane].samp_i)
        } else {
            (&rt.bufs[lane].kv_addr, rt.bufs[lane].cursor, rt.bufs[lane].samp_f, rt.bufs[lane].samp_i)
        };
        for (name, &(addr, _)) in kv_src {
            pool.insert(format!("{sp}{name}"), addr);
        }
        pool.insert(format!("{sp}cursor"), cursor);
        if sampled {
            pool.insert(format!("{sp}{SAMP_F}"), sf);
            pool.insert(format!("{sp}{SAMP_I}"), si);
        }
    }
    pool
}

fn ensure_batched_step(
    eng: &mut Inkling2Engine,
    key: &BatchedStepKey,
) -> Result<(), String> {
    if eng.lanes.as_ref().expect("lanes").step_recipes.contains_key(key) {
        return Ok(());
    }
    let hashes = if key.sampled {
        &eng.samp_elf_hashes
    } else {
        &eng.elf_hashes
    };
    let cap = eng
        .dims
        .routed
        .then(|| eng.lanes.as_ref().expect("lanes").plan.routed_plan_cap);
    let gb = try_build_batched_step_graph_with_cap(
        &eng.dims,
        eng.max_ctx,
        key.nch,
        &key.ts,
        hashes,
        key.sampled,
        key.keep_taps,
        cap,
    )?;
    let mut r = gb
        .compile(Arc::clone(eng.dev.api()), &eng.cache, &eng.driver_version)
        .map_err(|e| format!("compile batched step: {e}"))?;
    r.bind_shared_workspace(&eng.dev)
        .map_err(|e| format!("bind batched step ws: {e}"))?;
    eng.lanes
        .as_mut()
        .expect("lanes")
        .step_recipes
        .insert(key.clone(), r);
    Ok(())
}

// Use the same shapes and routed plan as the recipes. The live reporter builds
// this description only once per shape and never compiles or launches it.
fn mark_lane_launch(eng: &Inkling2Engine, key: &BatchedStepKey, block_chunks: Option<u64>) {
    let id = crate::live_report::lane_key(&("inkling2", key, block_chunks));
    eng.live.launch_begin_with(id, || {
        let cap = eng.dims.routed.then(|| eng.lanes.as_ref().expect("lanes").plan.routed_plan_cap);
        let draft = block_chunks.map(|db| (&eng.mtp_ref().g, db));
        readout::lane_step(&eng.dims, eng.max_ctx, key, cap, draft).unwrap_or_default()
    });
}

/// Logprobs: slot `slot` of the `b`-slot batched `K = 0` step just synchronised gave `tok` to
/// `run`; its raw row is soft-capped as the host sampler caps it (nothing is read when the
/// request does not ask).
fn k0_logprob(eng: &mut Inkling2Engine, run: &Run, slot: usize, b: usize, tok: i32) -> Result<(), String> {
    let Some(tap) = run.params.logprobs.as_ref() else {
        return Ok(());
    };
    let base = eng.lanes.as_ref().expect("lanes").shared_acts.get("logits").map(|&(a, _)| a);
    let base = base.ok_or("batched step: the lanes have no kept logits rows")?;
    let sp = eng.dev_sample_params(&run.params);
    let (stride, width, cap) = (eng.dims.vocab_pad, eng.dims.vocab_out, eng.dims.logit_softcap);
    graph_shared::push_lane_logprob(&eng.dev, &mut eng.stage_io, Some(tap), base, (slot as u64, b as u64), (stride, width), cap, &sp, tok)
}

/// Slot `slot` of the `b`-slot batched `K = 0` step just synchronised (input position `pos`)
/// gave `tok` to `run`: the token the request takes. A request with its own pick takes that, from
/// the slot's kept raw row soft-capped as the host sampler caps it (`None`: the pick failed, and
/// the request stops); another takes `tok`, with its logprobs when it asks.
fn k0_take(eng: &mut Inkling2Engine, run: &mut Run, slot: usize, b: usize, pos: u64, tok: i32) -> Result<Option<i32>, String> {
    let Some(pick) = run.pick.as_mut() else {
        k0_logprob(eng, run, slot, b, tok)?;
        return Ok(Some(tok));
    };
    let base = eng.lanes.as_ref().expect("lanes").shared_acts.get("logits").map(|&(a, _)| a);
    let base = base.ok_or("batched step: the lanes have no kept logits rows")?;
    let sp = eng.dev_sample_params(&run.params);
    let (stride, width, cap) = (eng.dims.vocab_pad, eng.dims.vocab_out, eng.dims.logit_softcap);
    let addr = graph_shared::lane_row_addr(base, slot as u64, b as u64, stride, width)?;
    let got = pick.take(&eng.dev, &mut eng.stage_io, &run.params, addr, width, cap, &sp, pos)?;
    if got.is_none() {
        run.stopped_by_cancel = true;
    }
    Ok(got)
}

fn step_k0_group(
    eng: &mut Inkling2Engine,
    runs: &mut [Option<Run>],
    group: &[usize],
    sampled: bool,
) -> Result<(), String> {
    if group.is_empty() {
        return Ok(());
    }
    let b = group.len();
    let max_pos = group
        .iter()
        .map(|&l| (runs[l].as_ref().expect("run").cursor, 1u64))
        .collect::<Vec<_>>();
    let need = batch_chunks(&max_pos, IK_CHUNK);
    let nch = step_chunks(need, eng.max_chunks);
    let key = BatchedStepKey {
        ts: vec![1; b],
        nch,
        sampled,
        keep_taps: false,
    };
    ensure_batched_step(eng, &key)?;

    // Record `will_write` for each participating lane and upload tokens + per-slot cursors.
    let mut writes: Vec<(usize, usize, u64)> = Vec::with_capacity(b + 1);
    let (ids_addr, tokens_addr) = {
        let rt = eng.lanes.as_ref().expect("lanes");
        (rt.shared_acts["ids"].0, rt.shared_acts["tokens"].0)
    };
    let buf = eng.stage_io.as_mut_slice();
    for (slot, &lane) in group.iter().enumerate() {
        let r = runs[lane].as_ref().expect("run");
        buf[slot * 4..slot * 4 + 4].copy_from_slice(&r.cur_tok.to_le_bytes());
        let rt = eng.lanes.as_mut().expect("lanes");
        let cur_addr = rt.bufs[lane].cursor;
        if rt.active == lane {
            eng.reuse.will_write(r.cursor + 1);
        } else {
            rt.bufs[lane].reuse.will_write(r.cursor + 1);
        }
        let coff = (b * 4).next_multiple_of(64) + slot * 64;
        buf[coff..coff + 4].copy_from_slice(&(r.cursor as i32).to_le_bytes());
        writes.push((coff, 4, cur_addr));
    }
    let mut batch_h2d = vec![(0, b * 4, ids_addr)];
    batch_h2d.extend(writes);
    eng.dev
        .copy_h2d_pinned_batch_sync(&eng.stage_io, &batch_h2d)
        .map_err(|e| format!("write batched step H2D: {e}"))?;

    let mut pool = batched_step_pool(eng, group, sampled);
    // step taps: the launch is counted before it is submitted, and writes its slot's buffers
    let tl = super::insight_rt::launch_lanes(eng, &mut pool);
    let recipe = &eng.lanes.as_ref().expect("lanes").step_recipes[&key];
    let exact = select_exact_bindings(recipe, &pool)?;
    mark_lane_launch(eng, &key, None);
    recipe
        .launch_checked(&eng.dev, &exact)
        .map_err(|e| format!("launch batched step B={b} C={nch}: {e}"))?;
    eng.live.launch_submitted();
    eng.sync_compute("batched decode step")?;

    eng.dev
        .copy_d2h_pinned_sync(tokens_addr, &mut eng.stage_io, b * 4)
        .map_err(|e| format!("read batched tokens D2H: {e}"))?;
    let got: Vec<i32> = eng.stage_io.as_slice()[..b * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();

    // step taps (only with a NIC-core feature on: without, no report is built)
    let tapped = eng.insight.is_some();
    let mut tap_slots = Vec::with_capacity(if tapped { b } else { 0 });
    for (slot, (&lane, mut tok)) in group.iter().zip(got).enumerate() {
        let run = runs[lane].as_mut().expect("decoding lane");
        // step taps: the lane's row read its last token at its cursor and gave `tok` (a readout
        // only when the lane hands `tok` over)
        let before = super::insight_rt::Handing { cursor: run.cursor, tok: run.cur_tok, had: run.generated.len() };
        let pos = run.cursor;
        run.cursor = ln_lane_cursor_next(run.cursor, 1, 1);
        run.steps += 1;
        run.observe_cancel();
        if !run.done() {
            if let Some(t) = k0_take(eng, run, slot, b, pos, tok)? {
                tok = t;
                run.emit(t);
            }
        }
        if tapped {
            tap_slots.push(super::insight_rt::SlotStep { lane, trows: 1, out: before.out(run.generated.len(), &[tok]) });
        }
        if run.done() {
            eng.lanes
                .as_mut()
                .expect("lanes")
                .table
                .finish(lane)
                .map_err(|e| format!("lanes: {e}"))?;
        }
    }
    eng.live.step(b as u64, 0, 0);
    if tapped {
        super::insight_rt::step_slots(eng, super::insight_rt::Path::Batched, tl, &tap_slots)?;
    }
    // one launch per lane: each lane's share of it
    report_steps(runs);
    Ok(())
}

fn ensure_batched_mtp(
    eng: &mut Inkling2Engine,
    b: usize,
    db: u64,
    vb: u64,
    sampled: bool,
) -> Result<(), String> {
    let ts = vec![eng.spec_rows; b];
    let step_key = BatchedStepKey {
        ts: ts.clone(),
        nch: vb,
        sampled,
        keep_taps: true,
    };
    ensure_batched_step(eng, &step_key)?;

    if !eng.lanes.as_ref().expect("lanes").mtp_ctx_recipes.contains_key(&ts) {
        let st = eng.mtp_ref();
        let gb = try_build_batched_mtp_ctx_graph(&st.g, &ts, &st.elf_hashes)?;
        let mut r = gb
            .compile(Arc::clone(eng.dev.api()), &eng.cache, &eng.driver_version)
            .map_err(|e| format!("compile batched MTP ctx: {e}"))?;
        r.bind_shared_workspace(&eng.dev)
            .map_err(|e| format!("bind batched MTP ctx ws: {e}"))?;
        eng.lanes.as_mut().expect("lanes").mtp_ctx_recipes.insert(ts, r);
    }

    if !eng
        .lanes
        .as_ref()
        .expect("lanes")
        .mtp_blk_recipes
        .contains_key(&(b, db, sampled))
    {
        let st = eng.mtp_ref();
        let hashes = if sampled { &st.samp_elf_hashes } else { &st.elf_hashes };
        let gb = try_build_batched_mtp_block_graph(&st.g, b, db, hashes, sampled)?;
        let mut r = gb
            .compile(Arc::clone(eng.dev.api()), &eng.cache, &eng.driver_version)
            .map_err(|e| format!("compile batched MTP block: {e}"))?;
        r.bind_shared_workspace(&eng.dev)
            .map_err(|e| format!("bind batched MTP block ws: {e}"))?;
        eng.lanes
            .as_mut()
            .expect("lanes")
            .mtp_blk_recipes
            .insert((b, db, sampled), r);
    }
    Ok(())
}

fn mtp_slot_addr(eng: &Inkling2Engine, lane: usize, name: &str) -> u64 {
    let rt = eng.lanes.as_ref().expect("lanes");
    if rt.active == lane {
        eng.mtp_ref().addr[name]
    } else {
        rt.bufs[lane].mtp_addr[name]
    }
}

fn emit_mtp_verified_block(run: &mut Run, accepted_toks: &[i32]) -> u64 {
    run.observe_cancel();
    if run.done() {
        return 0;
    }
    let mut emitted = 0u64;
    for &tok in accepted_toks {
        if run.budget.remaining() == 0 {
            break;
        }
        emitted += 1;
        run.emit(tok);
        if run.done() {
            break;
        }
    }
    emitted
}

fn step_mtp_group(
    eng: &mut Inkling2Engine,
    runs: &mut [Option<Run>],
    group: &[usize],
    sampled: bool,
) -> Result<(), String> {
    let b = group.len();
    if b == 0 {
        return Ok(());
    }
    let rows = eng.spec_rows as usize;
    let k = rows - 1;
    let (blk, window, n_local, draft_cnt, taps) = {
        let st = eng.mtp_ref();
        (
            st.g.c.block as usize,
            st.g.c.window,
            st.g.c.local.len(),
            st.g.drafts(k as u64) as usize,
            st.taps,
        )
    };
    let db = group
        .iter()
        .map(|&l| step_bucket(mtp_ctx_chunks(runs[l].as_ref().expect("run").cursor, IK_CHUNK), eng.max_chunks))
        .max()
        .unwrap_or(1);
    let vb = group
        .iter()
        .map(|&l| {
            let p = runs[l].as_ref().expect("run").cursor;
            step_bucket((p + eng.spec_rows).div_ceil(IK_CHUNK), eng.max_chunks)
        })
        .max()
        .unwrap_or(1);
    ensure_batched_mtp(eng, b, db, vb, sampled)?;

    let ts = vec![eng.spec_rows; b];
    let step_key = BatchedStepKey {
        ts: ts.clone(),
        nch: vb,
        sampled,
        keep_taps: true,
    };

    // Launch A: Batched drafter block (`g_ik_mtp_[s]block_B{b}`).
    let blk_addrs: Vec<(u64, u64, u64)> = group
        .iter()
        .map(|&lane| {
            (
                mtp_slot_addr(eng, lane, "mt_anchor"),
                mtp_slot_addr(eng, lane, "mt_fidx"),
                mtp_slot_addr(eng, lane, "mt_ctl"),
            )
        })
        .collect();
    let mut blk_h2d = Vec::with_capacity(b * 3);
    let mut off = 0usize;
    let buf = eng.stage_io.as_mut_slice();
    for (&lane, &(a_anchor, a_fidx, a_ctl)) in group.iter().zip(&blk_addrs) {
        let r = runs[lane].as_ref().expect("run");
        let p = r.cursor;
        let seen_w = mtp_ctx_seen(p, window, true);
        let seen_g = mtp_ctx_seen(p, window, false);

        buf[off..off + 4].copy_from_slice(&r.cur_tok.to_le_bytes());
        blk_h2d.push((off, 4, a_anchor));
        off += 64;

        for bi in 0..blk {
            buf[off + 4 * bi..off + 4 * bi + 4].copy_from_slice(&(r.fidx as i32).to_le_bytes());
        }
        blk_h2d.push((off, 4 * blk, a_fidx));
        off += (4 * blk).next_multiple_of(64);

        let ctl = [p as i32, seen_g as i32, seen_w as i32, 0, 0, 0, 0, 0];
        for (ci, v) in ctl.iter().enumerate() {
            buf[off + 4 * ci..off + 4 * ci + 4].copy_from_slice(&v.to_le_bytes());
        }
        blk_h2d.push((off, 32, a_ctl));
        off += 64;
    }
    eng.dev
        .copy_h2d_pinned_batch_sync(&eng.stage_io, &blk_h2d)
        .map_err(|e| format!("write batched MTP block inputs H2D: {e}"))?;

    let mut blk_pool = BTreeMap::new();
    for n in MAIN_SHARED {
        blk_pool.insert((*n).to_string(), eng.weights_addr[*n]);
    }
    {
        let st = eng.mtp_ref();
        for (k, &v) in &st.addr {
            blk_pool.insert(k.clone(), v);
        }
        if sampled {
            blk_pool.insert(SAMP_RSEL.to_string(), eng.step_act_addr[SAMP_RSEL].0);
        }
    }
    for (slot, &lane) in group.iter().enumerate() {
        let sp = slot_pfx(slot);
        for name in ["mt_anchor", "mt_fidx", "mt_ctl", "mt_c3", "mt_drafts"] {
            blk_pool.insert(format!("{sp}{name}"), mtp_slot_addr(eng, lane, name));
        }
        for l in 0..n_local {
            for kv in ["k", "v"] {
                let sname = format!("mts_L{l}_{kv}");
                blk_pool.insert(format!("{sp}{sname}"), mtp_slot_addr(eng, lane, &sname));
            }
        }
        if sampled {
            let rt = eng.lanes.as_ref().expect("lanes");
            blk_pool.insert(format!("{sp}{SAMP_F}"), rt.bufs[lane].samp_f);
            blk_pool.insert(format!("{sp}{SAMP_I}"), rt.bufs[lane].samp_i);
        }
    }
    {
        let rt = eng.lanes.as_ref().expect("lanes");
        let r_blk = &rt.mtp_blk_recipes[&(b, db, sampled)];
        let exact = select_exact_bindings(r_blk, &blk_pool)?;
        mark_lane_launch(eng, &step_key, Some(db));
        r_blk
            .launch_checked(&eng.dev, &exact)
            .map_err(|e| format!("launch batched MTP block B={b}: {e}"))?;
    }
    eng.live.launch_submitted();
    eng.sync_compute("batched drafter block")?;

    let mut slot_toks: Vec<Vec<i32>> = Vec::with_capacity(b);
    for &lane in group {
        let r = runs[lane].as_ref().expect("run");
        let a_drafts = mtp_slot_addr(eng, lane, "mt_drafts");
        eng.dev
            .copy_d2h_pinned_sync(a_drafts, &mut eng.stage_io, (blk - 1) * 4)
            .map_err(|e| format!("read lane drafts D2H: {e}"))?;
        let d_slice: Vec<i32> = eng.stage_io.as_slice()[..(blk - 1) * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .take(draft_cnt)
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        let mut t = Vec::with_capacity(rows);
        t.push(r.cur_tok);
        t.extend_from_slice(&d_slice);
        t.resize(rows, 0);
        slot_toks.push(t);
    }

    // Launch B: Queue batched verify trunk + batched MTP context back-to-back, sync once.
    let (ids_addr, tokens_addr) = {
        let rt = eng.lanes.as_ref().expect("lanes");
        (rt.shared_acts["ids"].0, rt.shared_acts["tokens"].0)
    };
    let mut v_h2d = Vec::with_capacity(b + 1);
    let total_v = b * rows;
    let coff_base = (total_v * 4).next_multiple_of(64);
    let buf = eng.stage_io.as_mut_slice();
    for (slot, (&lane, t_slot)) in group.iter().zip(&slot_toks).enumerate() {
        let r = runs[lane].as_ref().expect("run");
        for (ri, &id) in t_slot.iter().enumerate() {
            let idx = slot * rows + ri;
            buf[idx * 4..idx * 4 + 4].copy_from_slice(&id.to_le_bytes());
        }
        let rt = eng.lanes.as_mut().expect("lanes");
        let cur_addr = rt.bufs[lane].cursor;
        if rt.active == lane {
            eng.reuse.will_write(r.cursor + eng.spec_rows);
        } else {
            rt.bufs[lane].reuse.will_write(r.cursor + eng.spec_rows);
        }
        let coff = coff_base + slot * 64;
        buf[coff..coff + 4].copy_from_slice(&(r.cursor as i32).to_le_bytes());
        v_h2d.push((coff, 4, cur_addr));
    }
    let mut batch_v = vec![(0, total_v * 4, ids_addr)];
    batch_v.extend(v_h2d);
    eng.dev
        .copy_h2d_pinned_batch_sync(&eng.stage_io, &batch_v)
        .map_err(|e| format!("write batched MTP verify inputs H2D: {e}"))?;

    let mut v_pool = batched_step_pool(eng, group, sampled);
    // step taps: the verify launch is counted before it is submitted and writes its slot's
    // buffers; the drafter's context pass reads the ones it wrote
    let tl = super::insight_rt::launch_lanes(eng, &mut v_pool);
    let mut ctx_pool = blk_pool;
    for (j, tap) in taps.iter().enumerate() {
        ctx_pool.insert(format!("mti_tap{j}"), super::insight_rt::batched_written(eng, tl, &tap.step_name()));
    }
    for (slot, &lane) in group.iter().enumerate() {
        let rt = eng.lanes.as_ref().expect("lanes");
        ctx_pool.insert(format!("{}cursor", slot_pfx(slot)), rt.bufs[lane].cursor);
    }

    {
        let rt = eng.lanes.as_ref().expect("lanes");
        let r_ver = &rt.step_recipes[&step_key];
        let v_exact = select_exact_bindings(r_ver, &v_pool)?;
        r_ver
            .launch_checked(&eng.dev, &v_exact)
            .map_err(|e| format!("launch batched verify B={b}: {e}"))?;

        let r_ctx = &rt.mtp_ctx_recipes[&ts];
        let c_exact = select_exact_bindings(r_ctx, &ctx_pool)?;
        r_ctx
            .launch_checked(&eng.dev, &c_exact)
            .map_err(|e| format!("launch batched MTP ctx B={b}: {e}"))?;
    }
    eng.sync_compute("batched verify + drafter ctx")?;

    eng.dev
        .copy_d2h_pinned_sync(tokens_addr, &mut eng.stage_io, total_v * 4)
        .map_err(|e| format!("read batched verify tokens D2H: {e}"))?;
    let all_got: Vec<i32> = eng.stage_io.as_slice()[..total_v * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();

    let mut total_emitted = 0u64;
    let mut total_drafted = 0u64;
    let mut total_accepted = 0u64;
    // step taps (only with a NIC-core feature on: without, no report is built)
    let tapped = eng.insight.is_some();
    let mut tap_slots = Vec::with_capacity(if tapped { b } else { 0 });
    for (slot, (&lane, t_slot)) in group.iter().zip(&slot_toks).enumerate() {
        let got_slot = &all_got[slot * rows..(slot + 1) * rows];
        let accepted = super::chain_accept(&t_slot[..=draft_cnt], &got_slot[..=draft_cnt]);
        let run = runs[lane].as_mut().expect("decoding lane");
        // step taps: row 0 read the slot's first token, row `i` the draft it accepted as its
        // token `i - 1`; a readout for each token the lane hands over
        let before = super::insight_rt::Handing { cursor: run.cursor, tok: t_slot[0], had: run.generated.len() };
        run.used_mtp = true;
        run.fidx = mtp_frnn_row(accepted as u64, eng.spec_rows);
        run.drafted += draft_cnt as u64;
        run.accepted += accepted as u64;
        total_drafted += draft_cnt as u64;
        total_accepted += accepted as u64;
        let emitted = emit_mtp_verified_block(run, &got_slot[..=accepted]);
        total_emitted += emitted;
        if tapped {
            tap_slots.push(super::insight_rt::SlotStep {
                lane,
                trows: rows as u64,
                out: before.out(run.generated.len(), &got_slot[..=accepted]),
            });
        }
        run.cursor = ln_lane_cursor_next(run.cursor, emitted, (accepted + 1) as u64);
        run.steps += 1;
        let rt = eng.lanes.as_ref().expect("lanes");
        if rt.active == lane {
            eng.mtp_mut().fidx = run.fidx;
        }
        if run.done() {
            eng.lanes
                .as_mut()
                .expect("lanes")
                .table
                .finish(lane)
                .map_err(|e| format!("lanes: {e}"))?;
        }
    }
    eng.live.step(total_emitted, total_drafted, total_accepted);
    if tapped {
        super::insight_rt::step_slots(eng, super::insight_rt::Path::Batched, tl, &tap_slots)?;
    }
    // one launch per lane: each lane's share of it
    report_steps(runs);
    Ok(())
}

fn needs_serial_fallback(samp_ready: bool, sampled: bool) -> bool {
    !sampling_request_admitted(samp_ready, sampled)
}

fn run_serial_job(
    eng: &mut Inkling2Engine,
    feed: &mut dyn LaneFeed,
    runs: &[Option<Run>],
    job: LaneJob,
) -> Result<(), String> {
    let exclusive = job.exclusive(true);
    let LaneJob {
        id,
        prompt,
        params,
        images,
        audio,
        cancel,
        mut out,
    } = job;
    if let Err(e) = check_unpoisoned(eng.is_poisoned()) {
        out(done_event(Err(e.clone()), eng, exclusive));
        return Err(e);
    }
    let prompt_tokens = prompt.len() as u64;
    activate(eng, 0);
    eng.lanes
        .as_mut()
        .expect("lanes")
        .table
        .admit(0, true)
        .map_err(|e| format!("lanes: {e}"))?;
    // (a serial job runs only while every lane is free: none prefills)
    let mut serial_view = view(eng.lanes.as_ref().expect("lanes"), runs, &[]);
    serial_view[0] = LaneView {
        state: "prefill",
        job: Some(id),
        prompt_tokens,
        busy: true,
        ..LaneView::default()
    };
    feed.lanes(&serial_view);
    out(LaneOut::Started {
        lane: 0,
        steps: crate::engine::lane_feed_steps(&*eng),
    });

    let set = if audio.is_some_and(|clips| !clips.is_empty()) {
        Err("this model has no audio input".into())
    } else {
        match images.filter(|v| !v.is_empty()) {
            Some(im) => eng.set_request_images(im),
            None => Ok(()),
        }
    };
    let report = set.and_then(|()| {
        crate::engine::generate_in_lane(eng, &mut out, |e, on_token| {
            e.generate_cancellable(&prompt, &params, Some(&cancel), on_token)
        })
    });
    let drain_res = if report.is_err() || eng.is_poisoned() {
        let sync_res = eng.dev.sync_all().map_err(|se| se.to_string());
        if sync_res.is_err() {
            eng.dev.mark_undrained();
        }
        let dev_undrained = eng.dev.is_undrained() || eng.stage_io.is_empty();
        if dev_undrained || sync_res.is_err() {
            eng.preserve_resources_for_teardown();
        }
        let err_msg = report.as_ref().err().map_or("device poisoned", String::as_str);
        record_drain_result(eng.lanes.as_mut(), dev_undrained, err_msg, sync_res)
    } else {
        Ok(())
    };
    let req_ok = report.is_ok() && drain_res.is_ok();
    let final_report = match (report, &drain_res) {
        (Err(e), _) => Err(e),
        (Ok(_), Err(de)) => Err(de.clone()),
        (Ok(rep), Ok(())) => Ok(rep),
    };
    out(done_event(final_report, eng, exclusive));
    {
        let t = &mut eng.lanes.as_mut().expect("lanes").table;
        if req_ok {
            t.finish(0).map_err(|e| format!("lanes: {e}"))?;
        } else {
            t.fail(0).map_err(|e| format!("lanes: {e}"))?;
        }
        t.release(0).map_err(|e| format!("lanes: {e}"))?;
    }
    publish(eng, feed, runs, &[]);
    drain_res
}

/// Runs the lane session against `feed` until all queued work drains and `feed.head(true)` returns `End`.
pub(super) fn serve(eng: &mut Inkling2Engine, feed: &mut dyn LaneFeed) -> Result<(), String> {
    check_unpoisoned(eng.is_poisoned())?;
    let n = eng.lanes.as_ref().expect("lanes").n;
    let mut runs: Vec<Option<Run>> = (0..n).map(|_| None).collect();
    let mut pre: Vec<Option<Prefilling>> = (0..n).map(|_| None).collect();
    let mut pending_serial: Option<LaneJob> = None;
    let mut res = serve_loop(eng, feed, &mut runs, &mut pre, &mut pending_serial);
    if let Err(e) = &res {
        let sync_res = eng.dev.sync_all().map_err(|se| se.to_string());
        if sync_res.is_err() {
            eng.dev.mark_undrained();
        }
        let dev_undrained = eng.dev.is_undrained() || eng.stage_io.is_empty();
        if dev_undrained || sync_res.is_err() {
            eng.preserve_resources_for_teardown();
        }
        if let Some(job) = pending_serial.take() {
            let exclusive = job.exclusive(true);
            let mut out = job.out;
            out(done_event(Err(e.clone()), eng, exclusive));
        }
        // (the requests whose prompts were still being prefilled end with the same error)
        let prefilling = pre.iter_mut().map(|p| p.take().map(|p| p.run));
        for (lane, slot) in runs.iter_mut().map(Option::take).zip(prefilling).enumerate() {
            if let Some(mut run) = slot.0.or(slot.1) {
                activate(eng, lane);
                // a failure the circuit breaker did not cause is recorded as its fault event,
                // and the lane's request ends in the step taps
                if let Some(b) = run.breaker.as_ref().filter(|b| !b.ended()) {
                    b.fault(&e);
                }
                let err = match super::insight_rt::end_request_on(eng, lane) {
                    Ok(()) => e.clone(),
                    Err(te) => format!("{e}; {te}"),
                };
                let ev = done_event(Err(err), eng, run.exclusive);
                (run.out)(ev);
            }
        }
        let drain_res = record_drain_result(eng.lanes.as_mut(), dev_undrained, e, sync_res);
        if let Err(drain_err) = drain_res {
            res = Err(drain_err);
        }
        let rt = eng.lanes.as_mut().expect("lanes");
        if let Err(le) = rt.table.fail_all() {
            eprintln!("[gaudium] internal: lanes: {le}; resetting lane table");
            rt.table = LaneTable::new(n);
        }
        publish(eng, feed, &runs, &pre);
    }
    activate(eng, 0);
    res
}

fn serve_loop(
    eng: &mut Inkling2Engine,
    feed: &mut dyn LaneFeed,
    runs: &mut [Option<Run>],
    pre: &mut [Option<Prefilling>],
    pending_serial: &mut Option<LaneJob>,
) -> Result<(), String> {
    let mut drv = SliceDriver::new(runs.len());
    loop {
        check_unpoisoned(eng.is_poisoned())?;
        if eng.lanes.as_ref().expect("lanes").table.busy() == 0 {
            if let Some(job) = pending_serial.take() {
                run_serial_job(eng, feed, runs, job)?;
                continue;
            }
        }

        // 1. Admission loop.
        while pending_serial.is_none() {
            check_unpoisoned(eng.is_poisoned())?;
            let idle = eng.lanes.as_ref().expect("lanes").table.busy() == 0;
            let exclusive = match feed.head(idle) {
                FeedHead::End => {
                    debug_assert!(pending_serial.is_none());
                    return Ok(());
                }
                FeedHead::Empty => break,
                FeedHead::Job { exclusive } => exclusive,
            };
            if !eng
                .lanes
                .as_ref()
                .expect("lanes")
                .table
                .can_admit(exclusive)
            {
                break;
            }
            let Some(job) = feed.take() else { break };
            // (every tile is synchronised, so this only charges the last slice to the schedule)
            drv.settle(eng, None, pre)?;
            let sampled = job.params.temperature > 0.0;
            if needs_serial_fallback(eng.samp_ready, sampled) {
                if eng.lanes.as_ref().expect("lanes").table.busy() == 0 {
                    run_serial_job(eng, feed, runs, job)?;
                    break;
                }
                *pending_serial = Some(job);
                break;
            }
            let lane = {
                let rt = eng.lanes.as_ref().expect("lanes");
                rt.table.route(|i| lane_offer(eng, i, &job))
            }
            .ok_or_else(|| "internal: lane gate admitted a request with no free lane".to_string())?;

            eng.lanes
                .as_mut()
                .expect("lanes")
                .table
                .admit(lane, exclusive)
                .map_err(|e| format!("lanes: {e}"))?;
            publish(eng, feed, runs, pre);

            match begin_lane(eng, lane, job)? {
                None => {
                    let t = &mut eng.lanes.as_mut().expect("lanes").table;
                    t.fail(lane).map_err(|e| format!("lanes: {e}"))?;
                    t.release(lane).map_err(|e| format!("lanes: {e}"))?;
                }
                // (its prompt runs slice by slice from the next pass on)
                Some(p) => {
                    pre[lane] = Some(p);
                    drv.admitted(lane);
                }
            }
            publish(eng, feed, runs, pre);
        }

        // 2. The card's turn: one prefill slice of one lane, or one step of all decoding lanes
        // (grouped by greedy vs sampled, and MTP verify vs K=0 tail).
        let batch = eng.lanes.as_ref().expect("lanes").table.batch();
        let turn = drv.turn(eng, pre, !batch.is_empty(), false)?;
        if let Turn::Prefill(lane) = turn {
            if drv.prefill(eng, runs, pre, lane)? {
                publish(eng, feed, runs, pre);
            }
        }
        let t_step = Instant::now();
        let decode = if turn == Turn::Decode { &batch[..] } else { &[] };
        for sampled in [false, true] {
            let group: Vec<usize> = decode
                .iter()
                .copied()
                .filter(|&l| {
                    runs[l]
                        .as_ref()
                        .is_some_and(|r| r.sampled == sampled && !r.done())
                })
                .collect();
            if group.is_empty() {
                continue;
            }
            if eng.draft.is_some() && eng.mtp.is_some() {
                let (spec_g, tail_g): (Vec<usize>, Vec<usize>) = group.into_iter().partition(|&l| {
                    let run = runs[l].as_ref().expect("run");
                    // a slot asking for logprobs or picking its own tokens runs batched `K = 0`
                    // steps, whose rows are kept
                    lane_uses_mtp(
                        true,
                        run.params.non_speculative || run.params.logprobs.is_some() || run.pick.is_some(),
                        run.params.force_tokens.is_some(),
                        run.cursor,
                        eng.spec_rows,
                        eng.max_ctx,
                    )
                });
                if !spec_g.is_empty() {
                    step_mtp_group(eng, runs, &spec_g, sampled)?;
                }
                if !tail_g.is_empty() {
                    for &lane in &tail_g {
                        let cursor = runs[lane].as_ref().expect("run").cursor as usize;
                        let rt = eng.lanes.as_mut().expect("lanes");
                        if rt.active == lane {
                            eng.reuse.hold_before(cursor);
                        } else {
                            rt.bufs[lane].reuse.hold_before(cursor);
                        }
                    }
                    step_k0_group(eng, runs, &tail_g, sampled)?;
                }
            } else {
                step_k0_group(eng, runs, &group, sampled)?;
            }
        }
        if turn == Turn::Decode {
            drv.step_ended(t_step);
        }

        // 3. Release drained lanes.
        let drained = eng.lanes.as_ref().expect("lanes").table.drained();
        for lane in drained.iter().copied() {
            if let Some(run) = runs[lane].take() {
                end_lane(eng, lane, run);
            }
            eng.lanes
                .as_mut()
                .expect("lanes")
                .table
                .release(lane)
                .map_err(|e| format!("lanes: {e}"))?;
        }
        if !drained.is_empty() || (!batch.is_empty() && turn == Turn::Decode) {
            publish(eng, feed, runs, pre);
        }
    }
}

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

        let key = BatchedStepKey { ts: vec![4, 4], nch: 2, sampled: false, keep_taps: true };
        let trunk = readout::lane_step(&d, 8192, &key, None, None).unwrap();
        let mtp = readout::lane_step(&d, 8192, &key, None, Some((&g, 2))).unwrap();
        use crate::live_profile::{Kind, Phase};
        assert!(trunk.bytes[Phase::Verify as usize][Kind::Kv as usize] > 0.0);
        assert!(mtp.by_phase(Phase::Draft as usize) > 0.0);
        assert!(mtp.total() > trunk.total());
        let greedy = BatchedStepKey { ts: vec![1; 4], nch: 2, sampled: false, keep_taps: false };
        let step = readout::lane_step(&d, 8192, &greedy, None, None).unwrap();
        assert!(step.bytes[Phase::Verify as usize][Kind::Weight as usize] > 0.0);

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
    fn lane_report_method_reflects_actual_decode_path() {
        assert_eq!(
            lane_report_method(Some("mtp"), false, 4, "bf16", false),
            "K=0 bf16 greedy"
        );
        assert_eq!(
            lane_report_method(Some("mtp"), false, 4, "fp8", true),
            "K=0 fp8 sampled"
        );
        assert_eq!(
            lane_report_method(Some("mtp"), true, 4, "bf16", false),
            "mtp K=3 bf16 greedy"
        );
        assert_eq!(
            lane_report_method(None, true, 4, "bf16", true),
            "K=0 bf16 sampled"
        );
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
        let prompt: Vec<i32> = (1..=600).collect();
        let mut ru_on = IkReuse::new_with_snap(true, true, 2048, 1024, 1024, 4);
        assert!(ru_on.snap_on());
        ru_on.seed_for_test(&prompt, 2000, 600);
        let min_rows = super::reuse::IK_MIN_RESUME_ROWS;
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

        let o_on = ru_on.offer(&prompt, -1, &[], true);
        assert_eq!(o_on.resume, 599);

        let mut ru_off = IkReuse::new_with_snap(true, false, 2048, 1024, 1024, 4);
        assert!(!ru_off.snap_on());
        ru_off.seed_for_test(&prompt, 2000, 600);
        let o_off = ru_off.offer(&prompt, -1, &[], true);
        assert_eq!(o_off.resume, 0);
    }

    #[test]
    fn ik_lane_rt_drain_failed_marks_poisoned_state() {
        let spec = super::super::tests::mini();
        let d = IkDims::from_spec(&spec, 64).unwrap();
        let p = IkPlan::try_build(&d, 8192, 2, 64, 4).unwrap();
        let lp = IkLanePlan::try_build(
            &d,
            &p,
            8192,
            2,
            MIN_SHARED_WORKSPACE_BYTES,
            None,
            None,
            true,
            4,
            2,
            false,
        )
        .unwrap();
        let mut rt = IkLaneRt {
            n: 2,
            active: 0,
            table: LaneTable::new(2),
            plan: lp,
            bufs: Vec::new(),
            shared_acts: BTreeMap::new(),
            step_recipes: HashMap::new(),
            mtp_ctx_recipes: HashMap::new(),
            mtp_blk_recipes: HashMap::new(),
            drain_failed: false,
        };
        assert!(!rt.drain_failed);
        assert!(check_unpoisoned(rt.drain_failed).is_ok());

        // Ok drain preserves unpoisoned state and returns Ok.
        assert!(record_drain_result(Some(&mut rt), false, "prefill failure", Ok(())).is_ok());
        assert!(!rt.drain_failed);

        // Injected failing drain marks `drain_failed` and blocks subsequent lane admission.
        let err = record_drain_result(
            Some(&mut rt),
            false,
            "prefill failure",
            Err("injected stream sync failure".into()),
        )
        .unwrap_err();
        assert!(err.contains("stream drain failed after error (prefill failure)"), "{err}");
        assert!(err.contains("injected stream sync failure"), "{err}");
        assert!(rt.drain_failed);

        let adm_err = check_unpoisoned(rt.drain_failed).unwrap_err();
        assert!(adm_err.contains("poisoned"), "{adm_err}");

        // Prior poison stays sticky and continues failing even if recovery `sync_all` passes.
        let sticky_err =
            record_drain_result(Some(&mut rt), false, "later check", Ok(())).unwrap_err();
        assert!(sticky_err.contains("undrained or staging abandoned"), "{sticky_err}");
        assert!(rt.drain_failed);

        // Sticky device undrained / abandoned staging poisons the session even when `sync_all` passes.
        let mut rt_undrained = IkLaneRt {
            n: 2,
            active: 0,
            table: LaneTable::new(2),
            plan: rt.plan.clone(),
            bufs: Vec::new(),
            shared_acts: BTreeMap::new(),
            step_recipes: HashMap::new(),
            mtp_ctx_recipes: HashMap::new(),
            mtp_blk_recipes: HashMap::new(),
            drain_failed: false,
        };
        let undrained_err =
            record_drain_result(Some(&mut rt_undrained), true, "dma sync failed", Ok(()))
                .unwrap_err();
        assert!(undrained_err.contains("dma sync failed"), "{undrained_err}");
        assert!(rt_undrained.drain_failed);
    }

    #[test]
    fn needs_serial_fallback_only_when_sampled_without_card_sampler() {
        assert!(!needs_serial_fallback(false, false));
        assert!(needs_serial_fallback(false, true));
        assert!(!needs_serial_fallback(true, false));
        assert!(!needs_serial_fallback(true, true));
    }

    #[test]
    fn batched_mtp_cancel_skips_token_emission_and_sets_done() {
        let make_run = |cancel: Arc<AtomicBool>,
                        stream: std::sync::Arc<std::sync::Mutex<Vec<i32>>>| Run {
            id: 1,
            params: crate::engine::GenParams {
                stop_on_eos: true,
                ..crate::engine::GenParams::default()
            },
            cancel,
            out: Box::new(move |ev| {
                if let LaneOut::Token(tok) = ev {
                    stream.lock().unwrap().push(tok);
                }
            }),
            exclusive: false,
            prompt_len: 4,
            budget: SequenceBudget::admit(4, Some(4), 512).unwrap(),
            eos: vec![99],
            cursor: 4,
            cur_tok: 10,
            sampled: false,
            generated: Vec::new(),
            stopped_by_eos: false,
            stopped_by_cancel: false,
            ttft_ms: 0.0,
            prefill_tok_s: 0.0,
            ttft_recipe_ms: 0.0,
            t_decode: None,
            steps: 0,
            reused: 0,
            prefix_common: 0,
            fidx: 0,
            drafted: 0,
            accepted: 0,
            used_mtp: true,
            lane_steps: crate::engine::LaneSteps::default(),
            breaker: None,
            pick: None,
        };

        // Case 1: Cancelled before emission -> 0 tokens emitted, stream empty, done=true.
        let cancel_on = Arc::new(AtomicBool::new(true));
        let stream1 = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut r1 = make_run(cancel_on, std::sync::Arc::clone(&stream1));
        assert_eq!(emit_mtp_verified_block(&mut r1, &[11, 12, 13]), 0);
        assert!(r1.stopped_by_cancel);
        assert!(r1.done());
        assert!(r1.generated.is_empty());
        assert!(stream1.lock().unwrap().is_empty());

        // Case 2: Uncancelled -> emits accepted block cleanly and stops at EOS.
        let cancel_off = Arc::new(AtomicBool::new(false));
        let stream2 = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut r2 = make_run(cancel_off, std::sync::Arc::clone(&stream2));
        assert_eq!(emit_mtp_verified_block(&mut r2, &[21, 99, 23]), 2);
        assert!(!r2.stopped_by_cancel);
        assert!(r2.stopped_by_eos);
        assert!(r2.done());
        assert_eq!(r2.generated, vec![21, 99]);
        assert_eq!(&*stream2.lock().unwrap(), &[21, 99]);
    }
}
