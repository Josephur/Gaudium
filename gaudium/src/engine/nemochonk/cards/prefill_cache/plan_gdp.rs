//! The GDP recurrence of a prompt tile, wave after wave.

use super::mask::{commit, Control, WAVE};
use super::compile::{append_dsa_steps, emit_mixer_write_boundary};
use super::layout::{
    push_compute, push_unique, NextReadSpec, PlannedPrefillDag, PrefillCtrlLayout, PrefillDagKind,
    PrefillProgramKey,
};
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{MixerInput, PinnedLauncher};
use crate::engine::nemochonk::cards::direct_stage::{ScratchBump, PREFILL_MIXER_CHUNK_ROWS};
use crate::engine::nemochonk::cards::residual_write::emit_update_product;
use crate::engine::nemochonk::cards::stage_loader::{GdpWeightsPlan, StageBlockPlan};
use crate::engine::nemochonk::experts::moe::emit_bf16_nk_rows;
use crate::engine::nemochonk::experts::weights::DensePrecision;
use crate::engine::nemochonk::recurrent::{
    gdp_dag_predecessors, lower_gate_strided, lower_post, lower_prepj_wide, split_span_halves,
    GdpGeometry, GdpStep, GdpTile, GdpTileEnd, GdpTileLayer, GdpTileWork, GDP_CHUNK_TOKENS, GDP_DK, GDP_DV,
    GDP_HOUSEHOLDER,
};
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::{
    arena::{Span, CACHE_LINE, SCAL_BARRIER_BYTES, SRAM_BYTES},
    packets::dag::{EdmaTransfer, Node, Operation},
    tpc::Element,
};
use g2cf_proto::mem_map::SRAM_BASE_ADDR;
use crate::decisions::{gdp_panel_sram_plan, sram_usable_below_barrier};
use std::collections::{BTreeMap, BTreeSet};

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_gdp_mixer(
    launcher: &dyn PinnedLauncher,
    blk_plan: &StageBlockPlan,
    gp: &GdpWeightsPlan,
    arena_base: Span,
    sram_arena: Option<Span>,
    bound_lane: &BoundLaneState,
    gdp_geom: GdpGeometry,
    gdp_index_of_block: &BTreeMap<usize, usize>,
    key: PrefillProgramKey,
    ctrl: &PrefillCtrlLayout,
    d: u32,
    s: u32,
    sub_rows: u32,
    norm_eps: f32,
    max_forget: f32,
    block_in: Span,
    post_mixer: Span,
    block_work: Span,
    s_h_mix_pair: [Span; 2],
    s_h_mix_fp8_pair: Option<[(Span, Span); 2]>,
    mix_parity: usize,
    mixer_write_next: NextReadSpec,
    cur_h_mix: &mut Option<Span>,
    cur_h_mix_fp8: &mut Option<(Span, Span)>,
    final_conv_slot: &mut u32,
    gdp_pingpong: bool,
    dags: &mut Vec<PlannedPrefillDag>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<(), String> {
    let gw = gp.bind(
        arena_base
            .subspan(blk_plan.mixer_slice.offset, gp.total_bytes)
            .map_err(|e| e.to_string())?,
    )?;
    let gdp_idx = *gdp_index_of_block
        .get(&blk_plan.block_idx)
        .ok_or_else(|| format!("missing GDP state index for block {}", blk_plan.block_idx))?;
    let bg = bound_lane.gdp[gdp_idx];
    let conv_side = bg.conv_side();
    let h = gdp_geom.heads;
    let conv_dim = gdp_geom.conv_channels;
    let out_dim = h * GDP_DV;
    let row_stream_bytes = u64::from(d) * u64::from(s) * 2;
    let (h_ready, h_fp8_ready) = (cur_h_mix.take(), cur_h_mix_fp8.take());
    let ready = h_ready.is_some();
    let h_fp8 = match (ready, gp.proj_precision) {
        (true, _) => h_fp8_ready,
        (false, DensePrecision::Fp8) => {
            Some(s_h_mix_fp8_pair.ok_or("internal: missing FP8 mixer handoff spans")?[mix_parity])
        }
        (false, DensePrecision::Bf16) => None,
    };
    let input = MixerInput {
        bf16: Some(h_ready.unwrap_or(s_h_mix_pair[mix_parity])),
        fp8: h_fp8.map(|(x, scale)| [x, scale]),
        deps: Vec::new(),
    };

    // Sub-chunk GDP mixers at <= PREFILL_MIXER_CHUNK_ROWS (1,024) so large-tile MoE prefill
    // (2,048 / 4,096) keeps GDP scratch & DAG sizes identical to T=1,024 while threading
    // recurrent state parity and conv slots contiguously across chunks (bit-exact).
    // TODO(proof #1217): sub-chunks partition 0..sub_rows contiguously in multiples of
    // GDP_CHUNK_TOKENS with exact state_parity & conv_slot handoff between consecutive chunks.
    let mut chunk_state_parity = key.state_parity;
    let mut chunk_conv_slot_in = key.conv_slot_in;
    let mut r0 = 0u32;
    while r0 < sub_rows {
        let chunk_rows = (sub_rows - r0).min(PREFILL_MIXER_CHUNK_ROWS);
        let off_st = u64::from(r0) * row_stream_bytes;
        let len_st = u64::from(chunk_rows) * row_stream_bytes;
        let bi_sub = block_in.subspan(off_st, len_st).map_err(|e| e.to_string())?;
        let pm_sub = post_mixer.subspan(off_st, len_st).map_err(|e| e.to_string())?;
        let next_sub = mixer_write_next.slice(r0, chunk_rows, d)?;

        let (next_par, next_cs) = emit_gdp_mixer_chunk(
            launcher,
            gp,
            &gw,
            bg,
            gdp_geom,
            ctrl,
            d,
            s,
            h,
            conv_dim,
            out_dim,
            chunk_rows,
            chunk_state_parity,
            chunk_conv_slot_in,
            norm_eps,
            max_forget,
            bi_sub,
            pm_sub,
            block_work,
            sram_arena,
            input.slice(d, r0, chunk_rows)?,
            ready,
            next_sub,
            gdp_pingpong,
            dags,
            on_pinned,
        )?;
        chunk_state_parity = next_par;
        chunk_conv_slot_in = next_cs;
        r0 += chunk_rows;
    }
    if conv_side > 0 {
        *final_conv_slot = chunk_conv_slot_in;
    }
    Ok(())
}

/// What the waves of a chunk read and write, row after row.
#[derive(Clone, Copy)]
pub(super) struct WaveRows {
    pub qkv: Span,
    pub z: Span,
    pub eg: Span,
    pub beta: Span,
    pub o: Span,
    pub core: Span,
}

impl WaveRows {
    // TODO(proof #1217): every part holds the same rows of its buffer.
    fn slice(&self, geom: GdpGeometry, off: u32, rows: u32) -> Result<Self, String> {
        let cut = |s: Span, row_bytes: u32| {
            s.subspan(u64::from(off) * u64::from(row_bytes), u64::from(rows) * u64::from(row_bytes)).map_err(|e| e.to_string())
        };
        let out_dim = geom.heads * GDP_DV;
        Ok(Self {
            qkv: cut(self.qkv, geom.conv_channels * 2)?,
            z: cut(self.z, out_dim * 2)?,
            eg: cut(self.eg, 64 * 4)?,
            beta: cut(self.beta, 64 * GDP_HOUSEHOLDER * 4)?,
            o: cut(self.o, out_dim * 4)?,
            core: cut(self.core, out_dim * 2)?,
        })
    }
}

/// One group of rows that run through the recurrence together.
pub(super) struct Wave {
    pub off: u32,
    pub rows: u32,
    /// The convolution state it starts from and the one it leaves.
    pub conv: [Span; 2],
    pub state: [Span; 2],
    pub slot: Span,
    pub end: Option<GdpTileEnd>,
}

/// The steps of a wave: its preparation first, the launch that writes its rows last.
pub(super) fn lower_wave(
    geom: GdpGeometry,
    tile: &GdpTile,
    gw: &crate::engine::nemochonk::cards::stage_loader::GdpWeightSpans,
    rows: &WaveRows,
    [y, kq, v]: [Span; 3],
    work: &GdpTileWork,
    w: &Wave,
) -> Result<Vec<GdpStep>, String> {
    let r = rows.slice(geom, w.off, w.rows)?;
    let prepared = lower_prepj_wide(geom, w.rows, r.qkv, gw.conv_w, w.conv[0], w.slot, y, kq, v, w.conv[1]);
    let mut steps = Vec::from(prepared.map_err(|e| e.to_string())?);
    let layer = GdpTileLayer { kq, v, eg: r.eg, beta: r.beta, from: w.state[0], to: w.state[1], o: r.o, end: w.end };
    steps.extend(tile.lower_with_work(&layer, work).map_err(|e| e.to_string())?);
    steps.push(lower_post(geom, w.rows, geom.heads * GDP_DV, 0, r.o, r.z, gw.o_norm, r.core).map_err(|e| e.to_string())?);
    Ok(steps)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_gdp_mixer_chunk(
    launcher: &dyn PinnedLauncher,
    gp: &GdpWeightsPlan,
    gw: &crate::engine::nemochonk::cards::stage_loader::GdpWeightSpans,
    bg: crate::engine::nemochonk::state::BoundGdpBlock,
    gdp_geom: GdpGeometry,
    ctrl: &PrefillCtrlLayout,
    d: u32,
    s: u32,
    h: u32,
    conv_dim: u32,
    out_dim: u32,
    sub_rows: u32,
    state_parity: u8,
    conv_slot_in: u32,
    norm_eps: f32,
    max_forget: f32,
    block_in: Span,
    post_mixer: Span,
    block_work: Span,
    sram_arena: Option<Span>,
    input: MixerInput,
    ready: bool,
    mixer_write_next: NextReadSpec,
    gdp_pingpong: bool,
    dags: &mut Vec<PlannedPrefillDag>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<(u8, u32), String> {
    let conv_side = bg.conv_side();
    let next_side_base = if conv_side > 0 {
        if conv_slot_in < conv_side {
            conv_side
        } else {
            0
        }
    } else {
        0
    };

    let mut sc = ScratchBump::new(block_work);
    let s_qkv = sc.take(conv_dim, sub_rows, 2)?;
    let s_z = sc.take(out_dim, sub_rows, 2)?;
    let s_dec = sc.take(gp.decay_pad_rows, sub_rows, 2)?;
    let s_beta_in = sc.take(gp.beta_pad_rows, sub_rows, 2)?;
    let s_eg = sc.take(64, sub_rows, 4)?;
    let s_beta = sc.take(64, GDP_HOUSEHOLDER * sub_rows, 4)?;
    let s_o = sc.take(GDP_DV, h * sub_rows, 4)?;
    let s_core = sc.take(out_dim, sub_rows, 2)?;
    let s_u = sc.take(d, sub_rows, 2)?;

    let cs0 = bg.conv_slot(0).map_err(|e| e.to_string())?;
    let cs_slots: [(Span, u32); 2] = if conv_side > 0 {
        [
            (bg.conv_slot(conv_slot_in).map_err(|e| e.to_string())?, conv_slot_in),
            (bg.conv_slot(next_side_base).map_err(|e| e.to_string())?, next_side_base),
        ]
    } else {
        let cs_tmp = sc.alloc(cs0.bytes())?;
        [(cs0, 0), (cs_tmp, 1)]
    };

    let state_bytes = bg.state_slot(0).map_err(|e| e.to_string())?.bytes();
    let s_state_tmp = sc.alloc(state_bytes)?;
    let c0 = u32::from(state_parity) % bg.slots;
    let total_chunks = sub_rows / GDP_CHUNK_TOKENS;
    let c_end = (c0 + total_chunks) % bg.slots;
    let s_slot0 = bg.state_slot(c0).map_err(|e| e.to_string())?;
    let s_slot_end = bg.state_slot(c_end).map_err(|e| e.to_string())?;

    // Partition sub_rows into <=256-row waves (e.g. 1024 -> 4x256, 512 -> 2x256, 64 -> 1x64).
    let max_wave = gdp_geom.wave_rows(total_chunks);
    let mut wave_specs: Vec<(u32, u32)> = Vec::new();
    let mut off = 0u32;
    while off < sub_rows {
        let take = (sub_rows - off).min(max_wave);
        wave_specs.push((off, take));
        off += take;
    }
    let n_waves = wave_specs.len();
    let all_equal_waves = wave_specs.iter().all(|&(_, r)| r == wave_specs[0].1);

    let sram_usable = sram_arena.map_or(0, |sp| {
        sram_usable_below_barrier(
            sp.address(),
            sp.bytes(),
            SRAM_BASE_ADDR,
            SRAM_BYTES - SCAL_BARRIER_BYTES,
            CACHE_LINE,
        )
    });
    let sram_plan = gdp_panel_sram_plan(
        sram_usable,
        CACHE_LINE,
        sub_rows,
        d,
        out_dim,
        gp.proj_precision == DensePrecision::Bf16,
        ready,
        all_equal_waves,
    );
    let mut input = input;
    if let (Some(arena), Some(sl)) = (sram_arena, sram_plan.h_mix) {
        input.bf16 = Some(arena.subspan(sl.offset, sl.bytes).map_err(|e| e.to_string())?);
    }
    let s_core = match (sram_arena, sram_plan.core) {
        (Some(arena), Some(sl)) => arena.subspan(sl.offset, sl.bytes).map_err(|e| e.to_string())?,
        _ => s_core,
    };

    // Allocate ONE shared wave scratch (`s_prep_y`, `s_kq`, `s_vj`, plus shared `GdpTileWork`
    // spans) reused across all full waves, and per-wave disjoint `(ab, d)` spans so chunk-wise
    // writes + whole-wave reads (`MME 4`, `gdp_out`) satisfy `Dag::with_tiled_reuse` cleanly.
    let first_rows = wave_specs[0].1;
    let first_chunks = first_rows / GDP_CHUNK_TOKENS;
    // (a padded tile has a state of its own per wave, so its heads run as one group)
    let mut tile_first = GdpTile::new(gdp_geom, first_rows)
        .map_err(|e| e.to_string())?
        .head_pingpong(gdp_pingpong && ctrl.mask.is_none());
    // A padded tile may finish in any wave. Keep wave exits in scratch and select one
    // after the mixer. GDP_LAST leaves its two pending slots untouched on full waves.
    // TODO(proof #1217): every wave starts on an even local chunk and only one
    // partial wave writes pending K/P. Later scratch-only waves cannot change its exit.
    let mut commits = Vec::new();
    let exits = if let Some(mask) = ctrl.mask {
        if !all_equal_waves || max_wave != WAVE || !sub_rows.is_power_of_two() {
            return Err("masked GDP requires uniform power-of-two waves".into());
        }
        tile_first = tile_first.apart();
        let states = sc.alloc(state_bytes * n_waves as u64)?;
        let conv = sc.alloc(cs0.bytes() * n_waves as u64)?;
        commits.push(commit(states, bg.state, state_bytes, mask.control(Control::State)?)?);
        commits.push(commit(conv, cs0, cs0.bytes(), mask.control(Control::Conv)?)?);
        let mut pending = |live: Option<Span>| {
            let dst = live.ok_or("masked GDP needs grid buffers")?;
            let bytes = dst.bytes() / u64::from(bg.slots);
            let tmp = sc.alloc(2 * bytes)?;
            commits.push(commit(tmp, dst, bytes, mask.control(Control::Pending)?)?);
            Ok::<_, String>(tmp)
        };
        Some((states, conv, pending(bg.kp)?, pending(bg.p)?))
    } else {
        None
    };
    let main_wave_count = if all_equal_waves { n_waves } else { n_waves - 1 };
    let s_prep_y = sc.take(GDP_DK, first_rows * 4 * h, 4)?;
    let s_kq = sc.take(GDP_DK, 64 * h * first_chunks, 4)?;
    let s_vj = sc.take(GDP_DV, 64 * h * first_chunks, 4)?;
    let s_tw = sc.alloc(tile_first.work_bytes())?;
    let base_tw = tile_first.work(s_tw).map_err(|e| e.to_string())?;
    let mut wave_ab_d: Vec<(Span, Span)> = Vec::with_capacity(main_wave_count);
    wave_ab_d.push((base_tw.ab, base_tw.d));
    for _ in 1..main_wave_count {
        let ab = sc.take(64, 64 * h * first_chunks, 4)?;
        let d_buf = sc.take(GDP_DV, 64 * h * first_chunks, 4)?;
        wave_ab_d.push((ab, d_buf));
    }

    let rows_of = WaveRows { qkv: s_qkv, z: s_z, eg: s_eg, beta: s_beta, o: s_o, core: s_core };

    // Determine per-wave state ping-pong spans so even waves end directly in s_slot_end!
    let mut wave_states: Vec<(Span, Span)> = Vec::with_capacity(n_waves);
    let mut cur_st = s_slot0;
    let mut need_state_copy_back = false;
    for wi in 0..n_waves {
        let is_last_w = wi + 1 == n_waves;
        let next_st = if is_last_w {
            if cur_st.address() != s_slot_end.address() {
                s_slot_end
            } else {
                need_state_copy_back = true;
                s_state_tmp
            }
        } else if cur_st.address() == s_slot0.address() {
            s_state_tmp
        } else {
            s_slot0
        };
        wave_states.push((cur_st, next_st));
        cur_st = next_st;
    }

    // Build fused GDP DAG (all equal waves in ONE DAG; any smaller trailing wave runs as a 2nd DAG).
    let mut nodes: Vec<Node> = Vec::new();
    let mut reuse: Vec<Span> = Vec::new();
    let mut seen: BTreeSet<(u64, u64)> = BTreeSet::new();

    let input = if ready {
        input
    } else {
        input.fill(
            launcher, on_pinned, [d, s, sub_rows], norm_eps, [block_in, gw.mixer_read_logit, gw.mixer_norm_w], &[],
            &mut nodes,
        )?
    };
    let (h_span, h_deps) = (input.rows()?, input.deps.clone());
    let (n_wqkv, n_wogate) = match gp.proj_precision {
        DensePrecision::Bf16 => (
            emit_bf16_nk_rows(sub_rows, d, conv_dim, [h_span, gw.wqkv, s_qkv], &h_deps, &mut nodes)?,
            emit_bf16_nk_rows(sub_rows, d, out_dim, [h_span, gw.wo_gate, s_z], &h_deps, &mut nodes)?,
        ),
        DensePrecision::Fp8 => {
            // Keep `wqkv` and `wo_gate` descalers separate on prefill: `wqkv` (11x wider) descales
            // on TPC in parallel with `wo_gate` on MME (`MME || TPC` overlap saves ~1.73-1.77 ms
            // per 1K tile on Flash vs stalling `wqkv -> prepj_wide` behind a fused `pair`).
            let wqkv_sc = gw.wqkv_scale.ok_or("FP8 GDP prefill missing wqkv_scale")?;
            let wog_sc = gw.wo_gate_scale.ok_or("FP8 GDP prefill missing wo_gate_scale")?;
            let projs = [(conv_dim, gw.wqkv, wqkv_sc, s_qkv), (out_dim, gw.wo_gate, wog_sc, s_z)];
            let tails = input.emit_fp8_products(
                launcher, on_pinned, sub_rows, d, &[&projs[..1], &projs[1..]], &h_deps, &mut sc, &mut nodes,
            )?;
            (vec![tails[0]], vec![tails[1]])
        }
    };
    let n_wdec = emit_bf16_nk_rows(sub_rows, d, gp.decay_pad_rows, [h_span, gw.w_decay_pad, s_dec], &h_deps, &mut nodes)?;
    let n_wbeta = emit_bf16_nk_rows(sub_rows, d, gp.beta_pad_rows, [h_span, gw.w_beta_pad, s_beta_in], &h_deps, &mut nodes)?;

    let mut core_steps: Vec<GdpStep> = Vec::new();
    core_steps.push(
        lower_gate_strided(
            gdp_geom,
            sub_rows,
            gp.decay_pad_rows,
            gp.beta_pad_rows,
            s_dec,
            s_beta_in,
            gw.a_log,
            gw.dt_bias,
            ctrl.s_slot_full,
            s_eg,
            s_beta,
        )
        .map_err(|e| e.to_string())?,
    );
    let mut prepja_indices: Vec<usize> = Vec::with_capacity(main_wave_count);
    let mut post_indices: Vec<usize> = Vec::with_capacity(main_wave_count);

    for wi in 0..main_wave_count {
        let (w_off, w_rows) = wave_specs[wi];
        let (cs_in, cs_out, s_from, s_to, slot, end) = if let (Some(mask), Some((st, cs, kp, p))) = (ctrl.mask, exits) {
            let row = |span: Span, i: usize, bytes: u64| span.subspan(i as u64 * bytes, bytes).map_err(|e| e.to_string());
            let slot = mask.wave(wi)?;
            (
                if wi == 0 { cs_slots[0].0 } else { row(cs, wi - 1, cs0.bytes())? },
                row(cs, wi, cs0.bytes())?,
                if wi == 0 { s_slot0 } else { row(st, wi - 1, state_bytes)? },
                row(st, wi, state_bytes)?,
                slot, Some(GdpTileEnd { slot, kp, p }),
            )
        } else {
            let (from, to) = wave_states[wi];
            (cs_slots[wi & 1].0, cs_slots[(wi + 1) & 1].0, from, to, ctrl.s_slot_full, None)
        };
        let mut tw_i = base_tw;
        // GDP_LAST reads the full intermediate state stack. Rewriting one chunk
        // cannot cover that view, so later waves need disjoint stacks like AB and D.
        // TODO(proof #1217): no later wave writes a subset of an earlier read.
        if wi > 0 && end.is_some() {
            tw_i.states = sc.alloc(base_tw.states.bytes())?;
        }
        tw_i.ab = wave_ab_d[wi].0;
        tw_i.d = wave_ab_d[wi].1;

        prepja_indices.push(core_steps.len());
        let wave = Wave { off: w_off, rows: w_rows, conv: [cs_in, cs_out], state: [s_from, s_to], slot, end };
        core_steps.extend(lower_wave(gdp_geom, &tile_first, gw, &rows_of, [s_prep_y, s_kq, s_vj], &tw_i, &wave)?);
        post_indices.push(core_steps.len() - 1);
    }

    if main_wave_count > 1 {
        let mut shared = vec![s_prep_y, s_kq, s_vj];
        match exits {
            Some((_, _, kp, p)) => shared.extend([kp, p]),
            None => shared.extend([cs_slots[0].0, cs_slots[1].0]),
        }
        for sp in shared {
            push_unique(&mut reuse, &mut seen, sp);
        }
        // TODO(proof #1217): when 2-group head ping-pong is active, register state
        // buffers as their exact disjoint half-spans so every MME2/gdp_next access matches
        // a reuse span exactly with zero partial-reuse overlap.
        let states: &[Span] = if exits.is_none() { &[s_slot0, s_slot_end, s_state_tmp] } else { &[] };
        for &sp in states {
            if tile_first.uses_head_pingpong() {
                for half in split_span_halves(sp).map_err(|e| e.to_string())? {
                    push_unique(&mut reuse, &mut seen, half);
                }
            } else {
                push_unique(&mut reuse, &mut seen, sp);
            }
        }
    }
    for sp in tile_first
        .shared_reuse_spans(&base_tw, main_wave_count > 1)
        .map_err(|e| e.to_string())?
    {
        push_unique(&mut reuse, &mut seen, sp);
    }

    let core_preds = gdp_dag_predecessors(&core_steps, &[]).map_err(|e| e.to_string())?;
    let base_idx = nodes.len();
    for (i, step) in core_steps.iter().enumerate() {
        let mut after: Vec<usize> = core_preds[i].iter().map(|&p| base_idx + p).collect();
        if i == 0 {
            after.extend_from_slice(&n_wdec);
            after.extend_from_slice(&n_wbeta);
        } else if prepja_indices.contains(&i) {
            after.extend_from_slice(&n_wqkv);
        } else if post_indices.contains(&i) {
            after.extend_from_slice(&n_wogate);
        }
        let op = match step {
            GdpStep::Product(op) => op.clone(),
            GdpStep::Kernel(p, tensors, scalars) => {
                on_pinned(p)?;
                Operation::Tpc(launcher.launch_pinned(p, tensors, scalars)?)
            }
        };
        nodes.push(Node { op, after });
    }

    if all_equal_waves {
        let post_tails: Vec<usize> = post_indices.iter().map(|&i| base_idx + i).collect();
        let (wo_scale, n_wo) = emit_update_product(
            launcher, gp.proj_precision, [sub_rows, out_dim, d], [s_core, gw.wo, s_u], gw.wo_scale, &post_tails, &mut sc, &mut nodes,
        )?;
        let _ = emit_mixer_write_boundary(
            launcher,
            on_pinned,
            d,
            s,
            sub_rows,
            max_forget,
            norm_eps,
            block_in,
            s_u,
            wo_scale,
            gw.mixer_write_logit,
            gw.mixer_retention_logit,
            post_mixer,
            mixer_write_next,
            &n_wo,
            &mut nodes,
        )?;
        push_compute(dags, nodes, reuse);
    } else {
        push_compute(dags, nodes, reuse);
        // Trailing smaller wave + wo + fused wres write in one clean follow-up DAG.
        let wi = n_waves - 1;
        let (w_off, w_rows) = wave_specs[wi];
        let w_chunks = w_rows / GDP_CHUNK_TOKENS;
        let tile_last = GdpTile::new(gdp_geom, w_rows)
            .map_err(|e| e.to_string())?
            .head_pingpong(gdp_pingpong);
        let cs_in = cs_slots[wi & 1].0;
        let cs_out = cs_slots[(wi + 1) & 1].0;
        let (s_from, s_to) = wave_states[wi];
        let y_sub = s_prep_y
            .subspan(0, u64::from(GDP_DK * w_rows * 4 * h) * 4)
            .map_err(|e| e.to_string())?;
        let kq_sub = s_kq
            .subspan(0, u64::from(GDP_DK * 64 * h * w_chunks) * 4)
            .map_err(|e| e.to_string())?;
        let vj_sub = s_vj
            .subspan(0, u64::from(GDP_DV * 64 * h * w_chunks) * 4)
            .map_err(|e| e.to_string())?;
        let tw_sub = s_tw
            .subspan(0, tile_last.work_bytes())
            .map_err(|e| e.to_string())?;
        let tw_last = tile_last.work(tw_sub).map_err(|e| e.to_string())?;
        let tail_reuse = tile_last
            .shared_reuse_spans(&tw_last, false)
            .map_err(|e| e.to_string())?;
        let wave = Wave {
            off: w_off,
            rows: w_rows,
            conv: [cs_in, cs_out],
            state: [s_from, s_to],
            slot: ctrl.s_slot_full,
            end: None,
        };
        let tail_steps = lower_wave(gdp_geom, &tile_last, gw, &rows_of, [y_sub, kq_sub, vj_sub], &tw_last, &wave)?;
        let tail_preds = gdp_dag_predecessors(&tail_steps, &[]).map_err(|e| e.to_string())?;
        let mut t_nodes = Vec::with_capacity(tail_steps.len());
        for (i, step) in tail_steps.iter().enumerate() {
            let op = match step {
                GdpStep::Product(op) => op.clone(),
                GdpStep::Kernel(p, tensors, scalars) => {
                    on_pinned(p)?;
                    Operation::Tpc(launcher.launch_pinned(p, tensors, scalars)?)
                }
            };
            t_nodes.push(Node {
                op,
                after: tail_preds[i].clone(),
            });
        }
        push_compute(dags, t_nodes, tail_reuse);
        let mut wo_nodes = Vec::with_capacity(6);
        let (wo_scale, n_wo) = emit_update_product(
            launcher, gp.proj_precision, [sub_rows, out_dim, d], [s_core, gw.wo, s_u], gw.wo_scale, &[], &mut sc, &mut wo_nodes,
        )?;
        let _ = emit_mixer_write_boundary(
            launcher,
            on_pinned,
            d,
            s,
            sub_rows,
            max_forget,
            norm_eps,
            block_in,
            s_u,
            wo_scale,
            gw.mixer_write_logit,
            gw.mixer_retention_logit,
            post_mixer,
            mixer_write_next,
            &n_wo,
            &mut wo_nodes,
        )?;
        push_compute(dags, wo_nodes, Vec::new());
    }

    if exits.is_some() {
        let mut nodes = Vec::new();
        append_dsa_steps(launcher, on_pinned, &commits, &[], &mut nodes)?;
        push_compute(dags, nodes, vec![]);
        // (the controls choose the live state's slot, the convolution's inputs are always in slot 0)
        return Ok((c_end as u8, 0));
    }

    // Optional EDMA copy-back ONLY when an odd number of waves left state/conv in tmp (0 for T=512, 1024!).
    let need_conv_copy_back = conv_side == 0 && (n_waves & 1) == 1;
    if need_state_copy_back || need_conv_copy_back {
        let mut edma_nodes = Vec::with_capacity(2);
        if need_state_copy_back {
            let edma = EdmaTransfer::linear(
                s_state_tmp,
                s_slot_end,
                u32::try_from(s_state_tmp.bytes())
                    .map_err(|_| "GDP state copy bytes overflow")?,
                Element::F32,
            )
            .map_err(|e| format!("GDP cached prefill state EDMA: {e:?}"))?;
            edma_nodes.push(Node {
                op: Operation::Edma(edma),
                after: vec![],
            });
        }
        if need_conv_copy_back {
            let src_c = cs_slots[1].0;
            let edma = EdmaTransfer::linear(
                src_c,
                cs0,
                u32::try_from(src_c.bytes())
                    .map_err(|_| "GDP conv copy bytes overflow")?,
                Element::F32,
            )
            .map_err(|e| format!("GDP cached prefill conv EDMA: {e:?}"))?;
            edma_nodes.push(Node {
                op: Operation::Edma(edma),
                after: vec![],
            });
        }
        dags.push(PlannedPrefillDag::of(PrefillDagKind::Edma, edma_nodes, Vec::new()));
    }
    let next_conv = if conv_side > 0 {
        cs_slots[n_waves & 1].1
    } else {
        conv_slot_in
    };
    Ok((c_end as u8, next_conv))
}
