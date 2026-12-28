//! The nodes of one step of the drafter.

use super::indexer::{append_dsa_steps_dataflow, decode_indexer_scan, push_unique_span};
use super::mtp::{pinned_row_cat, MtpDecodeUnit, MtpDraftHeadMode};
use super::stage_plan::{JoinedNodeGroup, PinnedLauncher};
use crate::engine::direct_abi::Pinned;
use crate::engine::draft_shortlist::{
    draft_sampler_scratch_bytes, emit_draft_sample_nodes, groups, pinned_draft_rmsnorm_fp8,
    DraftScaleSpans,
};
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::fp8_linear::emit_row_projections_bump;
use crate::engine::nemochonk::cards::stage_loader::StageArenaPlan;
use crate::engine::nemochonk::experts::dense::emit_fp8_nk_rows;
use crate::engine::nemochonk::experts::direct_kernels::{space_1d, K};
use crate::engine::nemochonk::experts::moe::{
    emit_bf16_nk_rows, emit_mtp_moe, MtpMoeConfig, MtpMoeScratchLayout,
};
use crate::engine::nemochonk::experts::weights::{
    DensePrecision, MtpMoeWeightSpans, V2Fp8WeightSpans,
};
use crate::engine::nemochonk::experts::wide::{emit_bf16_sram_mtp_moe_inline, WideMtpSchedule};
use crate::engine::nemochonk::sparse::{
    lower_idx_prep, lower_kv_write, lower_layernorm, lower_sparse_attention_decode,
    DsaAttnDecodeWork, DsaGeometry, DsaStep, DSA_HEAD_DIM, DSA_IDX_HEAD_DIM,
};
use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::packets::dag::{Node, Operation};
use g2cf_exec::tpc::Tensor;
use std::collections::BTreeSet;

/// Output mode for one MTP step's final readout.
#[derive(Clone, Copy)]
pub(super) enum MtpStepOutput {
    /// `Prime`: KV/indexer-only fast path (0 MoE, no readout).
    PrimeOnly,
    /// On-card LM head (FP8 shortlist, full FP8, or full BF16) + 24-core coupled Gumbel-max / greedy
    /// sampler (`draft_shortlist::emit_draft_sample_nodes`) writing full-vocab ID into `s_tok_out`.
    DraftSample {
        s_h_out: Span,
        s_tok_out: Span,
        s_samp_ctrl: Span,
        s_recent: Span,
        head_mode: MtpDraftHeadMode,
        step_off: u32,
        searched: bool,
        is_identity_map: bool,
    },
}

/// Emits one complete single-stream MTP step (`rows` in `1..=3`) directly into the caller's
/// open `(nodes, reuse, seen)` group, flushing to [`MtpDecodeUnit::WideMtp`] only when falling
/// back to HBM `CompactTrain` without transient SRAM. With `sram_arena.is_some()` at `rows == 1`,
/// BOTH exact BF16 SRAM-B and V2 FP8-143 SRAM-B emit inline so all 3 draft steps fuse into ONE
/// single `PreparedDag`!
///
/// Returns `(tok_out_tail, h_out_tail)` inside `nodes` for chaining the next draft step.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_one_mtp_step_into(
    launcher: &dyn PinnedLauncher,
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    sram_arena: Option<Span>,
    mtp_scales_normal: &[[bool; 2]],
    mtp_v2_weights: &[(MtpMoeWeightSpans, V2Fp8WeightSpans)],
    bound_lane: &BoundLaneState,
    mtp_geom: DsaGeometry,
    mtp_moe_cfgs: &[MtpMoeConfig],
    work_base: Span,
    rows: u32,
    ctx_bucket: u32,
    s_tok_in: Span,
    s_h_in: Span,
    s_cur_4: Span,
    prev_tok_tail: Option<usize>,
    prev_h_tail: Option<usize>,
    output: MtpStepOutput,
    use_wide_moe: bool,
    out_units: &mut Vec<MtpDecodeUnit>,
    nodes: &mut Vec<Node>,
    reuse: &mut Vec<Span>,
    seen: &mut BTreeSet<(u64, u64)>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<(Option<usize>, Option<usize>), String> {
    let (msl, mp) = arena
        .mtp
        .as_ref()
        .ok_or("plan_cached_mtp_program requires MTP on stage")?;
    let emb_span = arena
        .tok_embeddings
        .ok_or("plan_cached_mtp_program requires tok_embeddings on stage")?
        .bind(arena_base)?;
    let mtp_base = msl.bind(arena_base)?;
    let mut mw = mp.bind(mtp_base)?;
    if arena.formats.lbf16_drafter {
        arena
            .packed
            .as_ref()
            .ok_or("missing packed drafter")?
            .logical_mtp(arena_base, &mut mw)?;
    }
    let d = spec.dim as u32;
    let vocab = spec.vocab_size as u32;
    let norm_eps = spec.norm_eps as f32;
    let emit_head = !matches!(output, MtpStepOutput::PrimeOnly);
    let n_layers = mp.layers.len();
    let single_layer_prime = !emit_head && n_layers == 1;

    let mut sc = ScratchBump::new(work_base);
    let s_emb = sc.take(d, rows, 2)?;
    let s_e_n = sc.take(d, rows, 2)?;
    let s_h_n = sc.take(d, rows, 2)?;
    let s_cat = sc.take(2 * d, rows, 2)?;
    let s_r0 = sc.take(d, rows, 2)?;
    let s_h_attn = sc.take(d, rows, 2)?;
    // Skip unused attention/FFN/indexer-output spans on single-layer KV+indexer-only PrimeOnly
    // (saves ~44 MiB at T = 1,024 so wide priming fits easily inside tight scratch arenas).
    let (s_attn_out, s_r1, s_r2, s_opos) = if single_layer_prime {
        (s_h_attn, s_h_attn, s_h_attn, s_h_attn)
    } else {
        (
            sc.take(d, rows, 2)?,
            sc.take(d, rows, 2)?,
            sc.take(d, rows, 2)?,
            sc.take(mtp_geom.topk, rows, 4)?,
        )
    };
    let layer_work = sc.remaining_span()?;

    // 1. Embed + RMSNorm(e) + RMSNorm(h) + direct_row_cat (0 eDMAs!) + mtp.linear -> s_r0.
    //    `n_hn` only reads `s_h_carry[d - 1]` so it overlaps step `d - 1`'s LM head & sampler!
    let l_emb = launcher.launch(
        K::Embed,
        &[(emb_span, &[d, vocab]), (s_tok_in, &[rows]), (s_emb, &[d, rows])],
        &[],
        space_1d(rows)?,
    )?;
    let n_emb = nodes.len();
    nodes.push(Node {
        op: Operation::Tpc(l_emb),
        after: prev_tok_tail.into_iter().collect(),
    });

    let l_en = launcher.launch(
        K::GaRmsNorm,
        &[(s_emb, &[d, rows]), (mw.norm_e, &[d]), (s_e_n, &[d, rows])],
        &[norm_eps.to_bits()],
        space_1d(rows)?,
    )?;
    let n_en = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_en), after: vec![n_emb] });

    let l_hn = launcher.launch(
        K::GaRmsNorm,
        &[(s_h_in, &[d, rows]), (mw.norm_h, &[d]), (s_h_n, &[d, rows])],
        &[norm_eps.to_bits()],
        space_1d(rows)?,
    )?;
    let n_hn = nodes.len();
    nodes.push(Node {
        op: Operation::Tpc(l_hn),
        after: prev_h_tail.into_iter().collect(),
    });

    let p_cat = pinned_row_cat(d, rows)?;
    on_pinned(&p_cat)?;
    let t_cat = [
        Tensor::dense(s_e_n, &[d, rows]).map_err(|e| e.to_string())?,
        Tensor::dense(s_h_n, &[d, rows]).map_err(|e| e.to_string())?,
        Tensor::dense(s_cat, &[2 * d, rows]).map_err(|e| e.to_string())?,
    ];
    let l_cat = launcher.launch_pinned(&p_cat, &t_cat, &[])?;
    let n_cat = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_cat), after: vec![n_en, n_hn] });

    let mut l_sc = ScratchBump::new(layer_work);
    let mut cur_after = emit_row_projections_bump(
        launcher, mp.proj_precision, rows, 2 * d, s_cat, &[(d, mw.linear, mw.linear_scale, s_r0)],
        &[n_cat], &mut l_sc, nodes,
    )?;
    let mut cur_x = s_r0;

    // 2. Each MTP layer (`attention_norm` -> Sparse MQA -> optional `Bf16Add + MTP MoE`).
    for (li, (_l_slice, l_plan)) in mp.layers.iter().enumerate() {
        let lw = &mw.layers[li];
        let cache = bound_lane.mtp[li].cache;
        let active_keys = ctx_bucket.min(cache.max_len);
        let h_q = mtp_geom.q_heads;
        let h_idx = mtp_geom.idx_heads;
        let need_ffn = emit_head || (li + 1 < n_layers);
        let block_in_tails = cur_after.clone();

        // Attention RMSNorm.
        let l_an = launcher.launch(
            K::GaRmsNorm,
            &[(cur_x, &[d, rows]), (lw.attn.mixer_norm_w, &[d]), (s_h_attn, &[d, rows])],
            &[norm_eps.to_bits()],
            space_1d(rows)?,
        )?;
        let n_an = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_an), after: cur_after });

        // Lightning Indexer prep (`idx_k_cache` + `idx_k_scale` write; also produces `s_iq`/`s_weff`).
        let idx_p = l_plan
            .attn
            .indexer
            .as_ref()
            .ok_or("MTP Sparse MQA missing IndexerWeightsPlan")?;
        let idx_w = lw
            .attn
            .indexer
            .ok_or("MTP Sparse MQA missing IndexerWeightSpans")?;
        let idx_k_cache = cache
            .idx_k_cache
            .ok_or("MTP Sparse MQA missing idx_k_cache")?;

        let s_qin = l_sc.take(d, rows, 2)?;
        let s_iq_raw = l_sc.take(h_idx * DSA_IDX_HEAD_DIM, rows, 2)?;
        let s_ik_raw = l_sc.take(DSA_IDX_HEAD_DIM, rows, 2)?;
        let s_iw_raw = l_sc.take(idx_p.weights_proj_pad_rows, rows, 2)?;
        let q_el = if mtp_geom.is_fp8_indexer() { 1u64 } else { 2u64 };
        let s_iq = l_sc.take(DSA_IDX_HEAD_DIM, h_idx * rows, q_el)?;
        let s_weff = l_sc.take(64, rows, 4)?;

        let ln_step = lower_layernorm(
            mtp_geom,
            rows,
            s_h_attn,
            idx_w.q_input_norm_w,
            idx_w.q_input_norm_b,
            s_qin,
        )
        .map_err(|e| e.to_string())?;
        let n_ln = match &ln_step {
            DsaStep::Product(op) => {
                let idx = nodes.len();
                nodes.push(Node { op: op.clone(), after: vec![n_an] });
                idx
            }
            DsaStep::Kernel(pin, tensors, scalars) => {
                on_pinned(pin)?;
                let idx = nodes.len();
                nodes.push(Node {
                    op: Operation::Tpc(launcher.launch_pinned(pin, tensors, scalars)?),
                    after: vec![n_an],
                });
                idx
            }
        };
        let mut idx_proj_tails = Vec::new();
        idx_proj_tails.extend(emit_bf16_nk_rows(rows, d, h_idx * DSA_IDX_HEAD_DIM, [s_qin, idx_w.wq_b, s_iq_raw], &[n_ln], nodes)?);
        idx_proj_tails.extend(emit_bf16_nk_rows(rows, d, DSA_IDX_HEAD_DIM, [s_h_attn, idx_w.wk, s_ik_raw], &[n_an], nodes)?);
        idx_proj_tails.extend(emit_bf16_nk_rows(rows, d, idx_p.weights_proj_pad_rows, [s_h_attn, idx_w.weights_proj_pad, s_iw_raw], &[n_an], nodes)?);
        let idx_prep_step = lower_idx_prep(
            mtp_geom,
            rows,
            idx_p.weights_proj_pad_rows,
            cache.max_len,
            0,
            s_iq_raw,
            s_ik_raw,
            s_iw_raw,
            idx_w.k_norm_w,
            idx_w.k_norm_b,
            s_cur_4,
            s_iq,
            s_weff,
            idx_k_cache,
            cache.idx_k_scale,
        )
        .map_err(|e| e.to_string())?;
        push_unique_span(reuse, seen, idx_k_cache);
        if let Some(iks) = cache.idx_k_scale {
            push_unique_span(reuse, seen, iks);
        }
        let n_idx_prep = match &idx_prep_step {
            DsaStep::Product(op) => {
                let idx = nodes.len();
                nodes.push(Node { op: op.clone(), after: idx_proj_tails });
                idx
            }
            DsaStep::Kernel(pin, tensors, scalars) => {
                on_pinned(pin)?;
                let idx = nodes.len();
                nodes.push(Node {
                    op: Operation::Tpc(launcher.launch_pinned(pin, tensors, scalars)?),
                    after: idx_proj_tails,
                });
                idx
            }
        };

        // Finding 8 KV-only fast path for `MtpProgramKind::Prime` on the final/only MTP layer:
        // populate `idx_k_cache` (above) + `k_cache`/`v_cache`/`kv_scale` (via `wk`+`wv`+`kv_write`
        // in parallel) and skip `lower_indexer_scan`, `wq`, sparse attention, `wo`, and MoE!
        // 100% bit-exact on MTP KV/indexer cache and completely independent of `ctx_bucket` (`0..1M`).
        if !need_ffn {
            let s_ki = l_sc.take(DSA_HEAD_DIM, rows, 2)?;
            let s_vi = l_sc.take(DSA_HEAD_DIM, rows, 2)?;
            let kv_projs = [
                (DSA_HEAD_DIM, lw.attn.wk, lw.attn.wk_scale, s_ki),
                (DSA_HEAD_DIM, lw.attn.wv, lw.attn.wv_scale, s_vi),
            ];
            let kv_tails = emit_row_projections_bump(
                launcher, l_plan.attn.proj_precision, rows, d, s_h_attn, &kv_projs, &[n_an], &mut l_sc, nodes,
            )?;
            push_unique_span(reuse, seen, cache.k_cache);
            push_unique_span(reuse, seen, cache.v_cache);
            if let Some(kvs) = cache.kv_scale {
                push_unique_span(reuse, seen, kvs);
            }
            let kv_step = lower_kv_write(
                mtp_geom,
                rows,
                cache.max_len,
                0,
                s_ki,
                s_vi,
                s_cur_4,
                cache.k_cache,
                cache.v_cache,
                cache.kv_scale,
            )
            .map_err(|e| e.to_string())?;
            let n_kv = match &kv_step {
                DsaStep::Product(op) => {
                    let idx = nodes.len();
                    nodes.push(Node { op: op.clone(), after: kv_tails });
                    idx
                }
                DsaStep::Kernel(pin, tensors, scalars) => {
                    on_pinned(pin)?;
                    let idx = nodes.len();
                    nodes.push(Node {
                        op: Operation::Tpc(launcher.launch_pinned(pin, tensors, scalars)?),
                        after: kv_tails,
                    });
                    idx
                }
            };
            cur_after = vec![n_idx_prep, n_kv];
            break;
        }
        cur_after = vec![n_idx_prep];

        // The final prime layer has already returned after updating its caches.
        push_unique_span(reuse, seen, s_opos);
        let scan_steps = decode_indexer_scan(
            mtp_geom, rows, active_keys, mtp_geom.decode_raw_bf16(active_keys), s_iq, s_weff, cache, s_cur_4, s_opos, &mut l_sc,
            |span| push_unique_span(reuse, seen, span),
        )?;
        if mtp_geom.decode_idx_fastpath {
            cur_after = append_dsa_steps_dataflow(
                launcher,
                &scan_steps,
                &cur_after,
                &[],
                nodes,
                &mut *on_pinned,
            )?;
        } else {
            for step in &scan_steps {
                let op = match step {
                    DsaStep::Product(op) => op.clone(),
                    DsaStep::Kernel(pin, tensors, scalars) => {
                        on_pinned(pin)?;
                        Operation::Tpc(launcher.launch_pinned(pin, tensors, scalars)?)
                    }
                };
                let idx = nodes.len();
                nodes.push(Node { op, after: cur_after });
                cur_after = vec![idx];
            }
        }

        // Q/K/V projections + Sparse Attention (writes k_cache, v_cache, kv_scale). The projections need no positions, so the
        // matrix engine works on them while the scan is on the vector cores.
        let s_q = l_sc.take(h_q * DSA_HEAD_DIM, rows, 2)?;
        let s_ki = l_sc.take(DSA_HEAD_DIM, rows, 2)?;
        let s_vi = l_sc.take(DSA_HEAD_DIM, rows, 2)?;
        let s_ao = l_sc.take(h_q * DSA_HEAD_DIM, rows, 2)?;
        let qkv_projs = [
            (h_q * DSA_HEAD_DIM, lw.attn.wq, lw.attn.wq_scale, s_q),
            (DSA_HEAD_DIM, lw.attn.wk, lw.attn.wk_scale, s_ki),
            (DSA_HEAD_DIM, lw.attn.wv, lw.attn.wv_scale, s_vi),
        ];
        let qkv_tails = emit_row_projections_bump(
            launcher, l_plan.attn.proj_precision, rows, d, s_h_attn, &qkv_projs, &[n_an], &mut l_sc, nodes,
        )?;

        let need_attn = DsaAttnDecodeWork::bytes_needed(mtp_geom, rows);
        let attn_work = DsaAttnDecodeWork::bind(l_sc.alloc(need_attn)?, mtp_geom, rows)
            .map_err(|e| e.to_string())?;
        push_unique_span(reuse, seen, cache.k_cache);
        push_unique_span(reuse, seen, cache.v_cache);
        if let Some(kvs) = cache.kv_scale {
            push_unique_span(reuse, seen, kvs);
        }
        let attn_steps = lower_sparse_attention_decode(
            mtp_geom,
            rows,
            0,
            s_q,
            s_ki,
            s_vi,
            &cache,
            s_cur_4,
            s_opos,
            &attn_work,
            s_ao,
        )
        .map_err(|e| e.to_string())?;
        let mut attn_after = qkv_tails;
        attn_after.extend(cur_after);
        for step in &attn_steps {
            let op = match step {
                DsaStep::Product(op) => op.clone(),
                DsaStep::Kernel(pin, tensors, scalars) => {
                    on_pinned(pin)?;
                    Operation::Tpc(launcher.launch_pinned(pin, tensors, scalars)?)
                }
            };
            let idx = nodes.len();
            nodes.push(Node { op, after: attn_after });
            attn_after = vec![idx];
        }

        if !need_ffn {
            cur_after = attn_after;
            break;
        }

        let wo_tails = emit_row_projections_bump(
            launcher, l_plan.attn.proj_precision, rows, h_q * DSA_HEAD_DIM, s_ao,
            &[(d, lw.attn.wo, lw.attn.wo_scale, s_attn_out)], &attn_after, &mut l_sc, nodes,
        )?;

        let flat_n = d.checked_mul(rows).ok_or("MTP Bf16Add overflow")?;
        let l_add = launcher.launch(
            K::Bf16Add,
            &[(cur_x, &[flat_n]), (s_attn_out, &[flat_n]), (s_r1, &[flat_n])],
            &[],
            space_1d(flat_n / 128)?,
        )?;
        let n_add = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_add), after: wo_tails });

        if let Some((v2_mw, v2_sp)) = mtp_v2_weights.get(li) {
            // Single-DAG V2 FP8-143 living-row MTP MoE (rows 1..=16, SRAM-B or HBM fallback,
            // 0 CompactTrain, 0 Routes, 0 extra HBM outside Stage 3's scratch arena).
            let moe_cfg = &mtp_moe_cfgs[li];
            let need = WideMtpSchedule::v2_inline_scratch_bytes(
                moe_cfg,
                rows,
                sram_arena,
                v2_sp.d_exp_live,
            )?;
            let s_moe_scratch = l_sc.alloc(need)?;
            let mut inline_reuse = Vec::new();
            let moe_tail = WideMtpSchedule::emit_v2_fp8_inline(
                launcher,
                moe_cfg,
                v2_mw,
                v2_sp,
                sram_arena,
                s_moe_scratch,
                rows,
                cur_x,
                s_r1,
                s_r2,
                &block_in_tails,
                &[n_add],
                nodes,
                &mut inline_reuse,
            )?;
            for sp in inline_reuse {
                push_unique_span(reuse, seen, sp);
            }
            cur_after = vec![moe_tail];
            cur_x = s_r2;
        } else if let Some(sram) = sram_arena.filter(|_| rows == 1) {
            // Single-DAG EXACT BF16 SRAM-B MTP MoE (0 CompactTrain, 0 FP8 error, inline in same DAG!).
            let moe_cfg = &mtp_moe_cfgs[li];
            let scales_normal = mtp_scales_normal.get(li).copied().unwrap_or([false, false]);
            let s_moe_scratch = l_sc.alloc(16 << 20)?;
            let mut inline_reuse = Vec::new();
            let moe_tail = emit_bf16_sram_mtp_moe_inline(
                launcher,
                moe_cfg,
                &lw.moe,
                sram,
                arena.packed.as_ref().map(|p| p.banks.banks()),
                s_moe_scratch,
                scales_normal,
                cur_x,
                s_r1,
                s_r2,
                &block_in_tails,
                &[n_add],
                nodes,
                &mut inline_reuse,
            )?;
            for sp in inline_reuse {
                push_unique_span(reuse, seen, sp);
            }
            cur_after = vec![moe_tail];
            cur_x = s_r2;
        } else if use_wide_moe {
            out_units.push(MtpDecodeUnit::Plain(JoinedNodeGroup {
                nodes: std::mem::take(nodes),
                reuse: std::mem::take(reuse),
                block_count: 1,
            }));
            seen.clear();
            out_units.push(MtpDecodeUnit::WideMtp {
                layer_idx: li,
                rows,
                x_block_in: cur_x,
                x_post_attn: s_r1,
                x_out: s_r2,
                scratch: layer_work,
            });
            cur_after = Vec::new();
            cur_x = s_r2;
        } else {
            let moe_cfg = &mtp_moe_cfgs[li];
            let moe_sc = MtpMoeScratchLayout::plan(moe_cfg, rows)?;
            let s_moe_scratch = l_sc.alloc(moe_sc.total_bytes)?;
            let moe_tail = emit_mtp_moe(
                launcher,
                moe_cfg,
                &lw.moe,
                cur_x,
                s_r1,
                s_r2,
                s_moe_scratch,
                rows,
                &[],
                &[n_add],
                nodes,
            )?;
            cur_after = vec![moe_tail];
            cur_x = s_r2;
        }
    }

    // 3. Draft readout: `mtp.norm` + FP8 shortlist / full FP8 / full BF16 LM head + 24-core
    //    on-card coupled Gumbel-max / greedy sampler writing full-vocab ID into `s_tok_out`.
    let (tok_tail, h_tail) = match output {
        MtpStepOutput::PrimeOnly => (None, None),
        MtpStepOutput::DraftSample {
            s_h_out,
            s_tok_out,
            s_samp_ctrl,
            s_recent,
            head_mode,
            step_off,
            searched,
            is_identity_map,
        } => {
            let mut launch_and_track = |p: &Pinned, ts: &[Tensor], scs: &[u32]| {
                on_pinned(p)?;
                launcher.launch_pinned(p, ts, scs)
            };
            match head_mode {
                MtpDraftHeadMode::Grouped => {
                    if rows != 1 {
                        return Err(format!("MTP grouped draft head takes one row, not {rows}"));
                    }
                    let head = mw.draft_groups.ok_or("MTP grouped draft head requested without its tables")?;
                    let s_h_fp8 = l_sc.alloc(u64::from(d))?;
                    let s_h_scale = l_sc.alloc(64 * 4)?;
                    let s_work = l_sc.alloc(groups::scratch_bytes(head.shape, searched)?)?;
                    let l_norm = launch_and_track(
                        &pinned_draft_rmsnorm_fp8(rows)?,
                        &[
                            Tensor::dense(cur_x, &[d, rows]).map_err(|e| e.to_string())?,
                            Tensor::dense(mw.norm, &[d]).map_err(|e| e.to_string())?,
                            Tensor::dense(s_h_out, &[d, rows]).map_err(|e| e.to_string())?,
                            Tensor::dense(s_h_fp8, &[d, rows]).map_err(|e| e.to_string())?,
                            Tensor::dense(s_h_scale, &[64, rows]).map_err(|e| e.to_string())?,
                        ],
                        &[norm_eps.to_bits()],
                    )?;
                    let n_norm = nodes.len();
                    nodes.push(Node { op: Operation::Tpc(l_norm), after: cur_after });
                    let mut samp_reuse = Vec::new();
                    let n_final = groups::emit(
                        &head,
                        [s_h_fp8, s_h_scale],
                        s_recent,
                        s_samp_ctrl,
                        s_tok_out,
                        s_work,
                        step_off,
                        1,
                        searched,
                        &[n_norm],
                        nodes,
                        &mut samp_reuse,
                        launch_and_track,
                    )?;
                    for sp in samp_reuse {
                        push_unique_span(reuse, seen, sp);
                    }
                    (Some(n_final), Some(n_norm))
                }
                MtpDraftHeadMode::ShortlistFp8 | MtpDraftHeadMode::FullFp8 => {
                    let ds = mw
                        .draft_shortlist
                        .ok_or("MTP FP8 draft head requested without resident draft_shortlist")?;
                    let v_use = if head_mode == MtpDraftHeadMode::ShortlistFp8 {
                        ds.shortlist_vocab
                    } else {
                        ds.resident_vocab
                    };
                    let fp8_h_bytes = (u64::from(d) * u64::from(rows)).next_multiple_of(CACHE_LINE);
                    let scale_bytes = (64 * u64::from(rows) * 4).next_multiple_of(CACHE_LINE);
                    let raw_bytes =
                        (u64::from(v_use) * u64::from(rows) * 2).next_multiple_of(CACHE_LINE);
                    let samp_bytes = draft_sampler_scratch_bytes(v_use, rows, true, searched)?;
                    let s_h_fp8 = l_sc.alloc(fp8_h_bytes)?;
                    let s_h_scale = l_sc.alloc(scale_bytes)?;
                    let s_raw_logits = l_sc.alloc(raw_bytes)?;
                    let s_samp_work = l_sc.alloc(samp_bytes)?;

                    let p_norm = pinned_draft_rmsnorm_fp8(rows)?;
                    let t_norm = [
                        Tensor::dense(cur_x, &[d, rows]).map_err(|e| e.to_string())?,
                        Tensor::dense(mw.norm, &[d]).map_err(|e| e.to_string())?,
                        Tensor::dense(s_h_out, &[d, rows]).map_err(|e| e.to_string())?,
                        Tensor::dense(s_h_fp8, &[d, rows]).map_err(|e| e.to_string())?,
                        Tensor::dense(s_h_scale, &[64, rows]).map_err(|e| e.to_string())?,
                    ];
                    let l_norm = launch_and_track(&p_norm, &t_norm, &[norm_eps.to_bits()])?;
                    let n_norm = nodes.len();
                    nodes.push(Node { op: Operation::Tpc(l_norm), after: cur_after });

                    let w_fp8_use = ds
                        .w_fp8
                        .subspan(0, u64::from(v_use) * u64::from(d))
                        .map_err(|e| format!("MTP w_fp8 subspan: {e}"))?;
                    let w_scale_use = ds
                        .w_scale
                        .subspan(0, u64::from(v_use) * 2)
                        .map_err(|e| format!("MTP w_scale subspan: {e}"))?;
                    let vmap_opt = if is_identity_map {
                        None
                    } else {
                        Some(
                            ds.vocab_map
                                .subspan(0, u64::from(v_use) * 4)
                                .map_err(|e| format!("MTP vocab_map subspan: {e}"))?,
                        )
                    };
                    let head_tails = emit_fp8_nk_rows(
                        rows,
                        d,
                        v_use,
                        [s_h_fp8, w_fp8_use, s_raw_logits],
                        &[n_norm],
                        nodes,
                    )?;
                    let mut samp_reuse = Vec::new();
                    let n_final = emit_draft_sample_nodes(
                        v_use,
                        rows,
                        s_raw_logits,
                        Some(DraftScaleSpans {
                            w_scale: w_scale_use,
                            act_scale: s_h_scale,
                        }),
                        vmap_opt,
                        s_samp_ctrl,
                        s_tok_out,
                        s_samp_work,
                        step_off,
                        1,
                        searched,
                        &head_tails,
                        nodes,
                        &mut samp_reuse,
                        launch_and_track,
                    )?;
                    for sp in samp_reuse {
                        push_unique_span(reuse, seen, sp);
                    }
                    (Some(n_final), Some(n_norm))
                }
                MtpDraftHeadMode::FullBf16 => {
                    let (hsl, hp) = arena
                        .head
                        .as_ref()
                        .ok_or("MTP DraftChain(FullBf16) requires LM head on stage")?;
                    let hw = hp.bind(hsl.bind(arena_base)?)?;
                    let raw_bytes = (u64::from(hp.vocab_size) * u64::from(rows) * 2)
                        .next_multiple_of(CACHE_LINE);
                    match hp.precision {
                        DensePrecision::Bf16 => {
                            let l_n = launcher.launch(
                                K::GaRmsNorm,
                                &[(cur_x, &[d, rows]), (mw.norm, &[d]), (s_h_out, &[d, rows])],
                                &[norm_eps.to_bits()],
                                space_1d(rows)?,
                            )?;
                            let n_norm = nodes.len();
                            nodes.push(Node { op: Operation::Tpc(l_n), after: cur_after });

                            let samp_bytes =
                                draft_sampler_scratch_bytes(hp.vocab_size, rows, false, searched)?;
                            let s_raw_logits = l_sc.alloc(raw_bytes)?;
                            let s_samp_work = l_sc.alloc(samp_bytes)?;
                            let head_tails = emit_bf16_nk_rows(
                                rows,
                                hp.dim,
                                hp.vocab_size,
                                [
                            s_h_out,
                            if arena.formats.lbf16_head {
                                arena
                                    .packed
                                    .as_ref()
                                    .ok_or("missing packed head")?
                                    .logical(arena_base, hw.output_w)?
                            } else {
                                hw.output_w
                            },
                            s_raw_logits,
                        ],
                                &[n_norm],
                                nodes,
                            )?;
                            let mut samp_reuse = Vec::new();
                            let n_final = emit_draft_sample_nodes(
                                hp.vocab_size,
                                rows,
                                s_raw_logits,
                                None,
                                None,
                                s_samp_ctrl,
                                s_tok_out,
                                s_samp_work,
                                step_off,
                                1,
                                searched,
                                &head_tails,
                                nodes,
                                &mut samp_reuse,
                                launch_and_track,
                            )?;
                            for sp in samp_reuse {
                                push_unique_span(reuse, seen, sp);
                            }
                            (Some(n_final), Some(n_norm))
                        }
                        DensePrecision::Fp8 => {
                            // Reuse the stage's resident FP8 target head directly with zero extra
                            // draft-head HBM copy when `GAUDIUM_NEMO_TARGET_HEAD=fp8` and no
                            // separate `draft_shortlist` / `draft_groups` head was requested.
                            let w_scale = hw
                                .output_w_scale
                                .ok_or("FP8 target LM head missing output_w_scale")?;
                            let fp8_h_bytes =
                                (u64::from(d) * u64::from(rows)).next_multiple_of(CACHE_LINE);
                            let scale_bytes =
                                (64 * u64::from(rows) * 4).next_multiple_of(CACHE_LINE);
                            let samp_bytes =
                                draft_sampler_scratch_bytes(hp.vocab_size, rows, true, searched)?;
                            let s_h_fp8 = l_sc.alloc(fp8_h_bytes)?;
                            let s_h_scale = l_sc.alloc(scale_bytes)?;
                            let s_raw_logits = l_sc.alloc(raw_bytes)?;
                            let s_samp_work = l_sc.alloc(samp_bytes)?;

                            let p_norm = pinned_draft_rmsnorm_fp8(rows)?;
                            let t_norm = [
                                Tensor::dense(cur_x, &[d, rows]).map_err(|e| e.to_string())?,
                                Tensor::dense(mw.norm, &[d]).map_err(|e| e.to_string())?,
                                Tensor::dense(s_h_out, &[d, rows]).map_err(|e| e.to_string())?,
                                Tensor::dense(s_h_fp8, &[d, rows]).map_err(|e| e.to_string())?,
                                Tensor::dense(s_h_scale, &[64, rows]).map_err(|e| e.to_string())?,
                            ];
                            let l_norm = launch_and_track(&p_norm, &t_norm, &[norm_eps.to_bits()])?;
                            let n_norm = nodes.len();
                            nodes.push(Node { op: Operation::Tpc(l_norm), after: cur_after });

                            let head_tails = emit_fp8_nk_rows(
                                rows,
                                hp.dim,
                                hp.vocab_size,
                                [s_h_fp8, hw.output_w, s_raw_logits],
                                &[n_norm],
                                nodes,
                            )?;
                            let mut samp_reuse = Vec::new();
                            let n_final = emit_draft_sample_nodes(
                                hp.vocab_size,
                                rows,
                                s_raw_logits,
                                Some(DraftScaleSpans { w_scale, act_scale: s_h_scale }),
                                None,
                                s_samp_ctrl,
                                s_tok_out,
                                s_samp_work,
                                step_off,
                                1,
                                searched,
                                &head_tails,
                                nodes,
                                &mut samp_reuse,
                                launch_and_track,
                            )?;
                            for sp in samp_reuse {
                                push_unique_span(reuse, seen, sp);
                            }
                            (Some(n_final), Some(n_norm))
                        }
                    }
                }
            }
        }
    };

    Ok((tok_tail, h_tail))
}
