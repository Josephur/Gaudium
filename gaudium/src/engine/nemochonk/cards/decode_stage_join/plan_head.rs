//! The output head inside a writing program, and what the card picks from its scores.

use super::layout::{
    kept_scores, listable, HeadLogitsLayout, HeadPick, HeadPickKind, HEAD_F32_COL_BLOCK,
    MAX_JOINED_WITH_HEAD_NODES,
};
use crate::engine::direct_abi::Pinned;
use crate::engine::direct_f32_rows::{self, Readout};
use crate::engine::direct_row_list;
use crate::engine::nemochonk::cards::decode_cache::{
    pinned_row_list, DecodeProgramKey, JoinedNodeGroup, PinnedLauncher, StageDecodeUnit,
};
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::fp8_linear::emit_fp8_head_projection;
use crate::engine::nemochonk::cards::residual_write::{NextRead, ResidualShape, ResidualWrite};
use crate::engine::nemochonk::cards::stage_loader::StageArenaPlan;
use crate::engine::nemochonk::experts::dense::{
    emit_final_head_chunks_with_scratch, emit_wres_read_norm,
};
use crate::engine::nemochonk::experts::moe::emit_bf16_nk_rows;
use crate::engine::nemochonk::experts::weights::{
    DensePrecision, HeadWeightSpans, HeadWeightsPlan,
};
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
    tpc::Tensor,
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix};

/// The fixed output buffers of the Final Head and what the card makes of them.
#[derive(Default)]
pub(super) struct HeadOutputs {
    pub(super) hfinal: Option<Span>,
    pub(super) logits: Option<Span>,
    /// The FP8 input, its row scales and the raw products of an FP8 target head.
    pub(super) fp8_scratch: Option<[Span; 3]>,
    pub(super) layout: HeadLogitsLayout,
    pub(super) pick: Option<HeadPick>,
}

/// Takes the head's buffers for `rows_n` rows. The rows of one `lane` go straight to its kept
/// scores where the arena has them, the rows of several lanes stay in scratch.
pub(super) fn reserve_head_outputs(
    arena: &StageArenaPlan,
    arena_base: Span,
    lane: Option<usize>,
    rows_n: u32,
    sc: &mut ScratchBump,
) -> Result<HeadOutputs, String> {
    let kept_of = |vocab| match lane {
        Some(lane) => kept_scores(arena, arena_base, lane, vocab, 0, rows_n),
        None => Ok(None),
    };
    let mut pick = None;
    let mut fp8_scratch = None;
    let (_, hp) = arena
        .head
        .as_ref()
        .ok_or("last stage missing HeadWeightsPlan")?;
    let sh = sc.take(hp.dim, rows_n, 2)?;
    let (hfinal, logits, layout) = if hp.precision == DensePrecision::Fp8 {
        let s_h_fp8 = sc.take(hp.dim, rows_n, 1)?;
        let s_h_scale = sc.take(64, rows_n, 4)?;
        let s_raw_tmp = sc.take(hp.vocab_size, rows_n, 2)?;
        fp8_scratch = Some([s_h_fp8, s_h_scale, s_raw_tmp]);
        let sl = if listable(hp.vocab_size) {
            let kept = kept_of(hp.vocab_size)?;
            let rows = match kept {
                Some(span) => span,
                None => sc.take(hp.vocab_size, rows_n, 2)?,
            };
            let lists_bytes = u64::from(rows_n) * direct_row_list::LIST_BYTES;
            let lists = sc.alloc(lists_bytes)?;
            pick = Some(HeadPick {
                kind: HeadPickKind::Bf16ListsOnly { rows: rows_n, vocab: hp.vocab_size },
                rows,
                out: lists,
                lists,
                kept: kept.is_some(),
            });
            rows
        } else {
            sc.take(hp.vocab_size, rows_n, 2)?
        };
        (sh, sl, HeadLogitsLayout::RowMajor)
    } else {
        let elem_bytes = hp.logit_elem_bytes();
        let sl = sc.take(hp.vocab_size, rows_n, elem_bytes)?;
        // TODO(rusty-bends-overhaul): the packed projection and readout agree on one whole score block per SRAM tile.
        let col_block = if arena.formats.lbf16_head && hp.logits_in_fp32() {
            super::super::lossless::tile_width(hp.vocab_size, hp.dim, true)?
        } else {
            HEAD_F32_COL_BLOCK
        };
        let layout = if hp.logits_in_fp32() && rows_n > 1 {
            HeadLogitsLayout::BlockedFp32 { col_block }
        } else {
            HeadLogitsLayout::RowMajor
        };
        // (one row is the same bytes in both layouts)
        let of = Readout::of(hp.vocab_size, col_block, rows_n);
        if let Some(of) = of.filter(|_| hp.logits_in_fp32() && listable(hp.vocab_size)) {
            let kept = kept_of(hp.vocab_size)?;
            let rows = match kept {
                Some(span) => span,
                None => sc.take(hp.vocab_size, rows_n, 2)?,
            };
            let lists = u64::from(rows_n) * direct_row_list::LIST_BYTES;
            let out = sc.alloc(of.best_bytes() + lists)?;
            let part =
                |at, bytes| out.subspan(at, bytes).map_err(|e| format!("head pick: {e}"));
            let best = part(0, of.best_bytes())?;
            pick = Some(HeadPick {
                kind: HeadPickKind::F32 { of, best },
                rows,
                out,
                lists: part(of.best_bytes(), lists)?,
                kept: kept.is_some(),
            });
        }
        (sh, sl, layout)
    };
    Ok(HeadOutputs { hfinal: Some(hfinal), logits: Some(logits), fp8_scratch, layout, pick })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_final_head(
    launcher: &dyn PinnedLauncher,
    arena: &StageArenaPlan,
    arena_base: Span,
    key: DecodeProgramKey,
    is_last_stage: bool,
    d: u32,
    s: u32,
    sub_rows: u32,
    norm_eps: f32,
    max_forget: f32,
    cur_streams: Span,
    prev_tails: &[usize],
    head_hfinal: Option<Span>,
    head_logits: Option<Span>,
    head_fp8_scratch: Option<[Span; 3]>,
    head_layout: HeadLogitsLayout,
    head_pick: &Option<HeadPick>,
    deferred_write: &mut Option<ResidualWrite>,
    g_nodes: &mut Vec<Node>,
    g_reuse: &mut Vec<Span>,
    g_blocks: usize,
    units: &mut Vec<StageDecodeUnit>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<Vec<Vec<Node>>, String> {
    // ---------------- Final LM Head on Rank N - 1 ----------------
    // Join directly into the last Plain/V2 DAG whenever it fits below `MAX_JOINED_WITH_HEAD_NODES`
    // (0 extra DAGs on Rank N - 1, even at `rows > 1` via `HeadLogitsLayout::BlockedFp32`!).
    let shape = ResidualShape { d, s, rows: sub_rows, max_forget, norm_eps };
    let mut head_chunks: Vec<Vec<Node>> = Vec::new();
    if is_last_stage && key.want_all_logits {
        let (hsl, hp) = arena
            .head
            .as_ref()
            .ok_or("last stage missing HeadWeightsPlan")?;
        let hw = hp.bind(hsl.bind(arena_base)?)?;
        let s_hfinal = head_hfinal.ok_or("internal: missing head_hfinal")?;
        let s_logits = head_logits.ok_or("internal: missing head_logits")?;
        let est_head_nodes = if hp.precision == DensePrecision::Fp8 {
            sub_rows.div_ceil(16) as usize + 5
        } else if hp.logits_in_fp32() {
            hp.vocab_size.div_ceil(HEAD_F32_COL_BLOCK) as usize + 4
        } else {
            4
        };

        if !arena.formats.lbf16_head && !g_nodes.is_empty() && g_nodes.len() + est_head_nodes <= MAX_JOINED_WITH_HEAD_NODES {
            let n_hfinal = if let Some(dw) = deferred_write.take() {
                let next = NextRead {
                    logit: hw.final_read_logit,
                    norm_w: hw.final_norm_w,
                    bf16: Some(s_hfinal),
                    fp8: None,
                    second: None,
                };
                dw.emit(launcher, on_pinned, shape, Some(next), g_nodes)?
            } else {
                emit_wres_read_norm(
                    launcher,
                    hp.dim,
                    hp.num_streams,
                    sub_rows,
                    norm_eps,
                    cur_streams,
                    hw.final_read_logit,
                    hw.final_norm_w,
                    s_hfinal,
                    &prev_tails,
                    g_nodes,
                )?
            };
            let products = g_nodes.len();
            emit_joined_head_gemms(
                launcher,
                hp,
                &hw,
                s_hfinal,
                s_logits,
                head_fp8_scratch,
                sub_rows,
                head_layout,
                n_hfinal,
                g_nodes,
            )?;
            if let Some(pick) = &head_pick {
                emit_head_pick(launcher, on_pinned, pick, s_logits, products, g_nodes)?;
            }
        } else {
            if let Some(dw) = deferred_write.take() {
                let _ = dw.emit(launcher, on_pinned, shape, None, g_nodes)?;
            }
            if !g_nodes.is_empty() {
                units.push(StageDecodeUnit::Plain(JoinedNodeGroup {
                    nodes: std::mem::take(g_nodes),
                    reuse: std::mem::take(g_reuse),
                    block_count: g_blocks,
                }));
            }
            if arena.formats.lbf16_head
                || head_pick.is_some()
                || matches!(head_layout, HeadLogitsLayout::BlockedFp32 { .. })
            {
                let mut h_nodes = Vec::new();
                let n_hf = emit_wres_read_norm(
                    launcher,
                    hp.dim,
                    hp.num_streams,
                    sub_rows,
                    norm_eps,
                    cur_streams,
                    hw.final_read_logit,
                    hw.final_norm_w,
                    s_hfinal,
                    &[],
                    &mut h_nodes,
                )?;
                if arena.formats.lbf16_head {
                    let p = arena.packed.as_ref().ok_or("missing packed head")?;
                    let block = match head_layout {
                        HeadLogitsLayout::BlockedFp32 { col_block } => Some(col_block),
                        _ => None,
                    };
                    let mut nodes = p.head_product(
                        launcher,
                        hw.output_w,
                        s_hfinal,
                        s_logits,
                        sub_rows,
                        hp.unemb_logits_in_fp32,
                        block,
                    )?;
                    // Keep normalization in the same ordered program. The unpack is independent.
                    for node in &mut nodes {
                        for dep in &mut node.after {
                            *dep += h_nodes.len();
                        }
                        if matches!(node.op, Operation::Gemm(_) | Operation::Fp32(_)) {
                            node.after.push(n_hf);
                        }
                    }
                    let first = h_nodes.len();
                    h_nodes.extend(nodes);
                    if let Some(pick) = head_pick {
                        // Each bank rewrite waits on every reader of its previous tile. The last
                        // two tiles therefore cover all products within the SDK's fan-in limit.
                        let tails = (first..h_nodes.len())
                            .rev()
                            .filter(|&i| matches!(h_nodes[i].op, Operation::Tpc(_)))
                            .nth(1)
                            .unwrap_or(first);
                        emit_head_pick(launcher, on_pinned, pick, s_logits, tails, &mut h_nodes)?;
                    }
                    units.push(StageDecodeUnit::Plain(JoinedNodeGroup {
                        nodes: h_nodes,
                        reuse: p.banks.reuse_spans().to_vec(),
                        block_count: 0,
                    }));
                    return Ok(head_chunks);
                }
                let products = h_nodes.len();
                emit_joined_head_gemms(
                    launcher,
                    hp,
                    &hw,
                    s_hfinal,
                    s_logits,
                    head_fp8_scratch,
                    sub_rows,
                    head_layout,
                    n_hf,
                    &mut h_nodes,
                )?;
                if let Some(pick) = &head_pick {
                    emit_head_pick(launcher, on_pinned, pick, s_logits, products, &mut h_nodes)?;
                }
                head_chunks.push(h_nodes);
            } else {
                head_chunks = emit_final_head_chunks_with_scratch(
                    launcher,
                    hp,
                    &hw,
                    norm_eps,
                    cur_streams,
                    s_hfinal,
                    s_logits,
                    head_fp8_scratch,
                    sub_rows,
                )?;
            }
        }
    } else if let Some(dw) = deferred_write.take() {
        let _ = dw.emit(launcher, on_pinned, shape, None, g_nodes)?;
    }
    Ok(head_chunks)
}

/// Picks from the scores once every product of the readout, from node `first` on, has written them.
fn emit_head_pick(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
    pick: &HeadPick,
    scores: Span,
    first: usize,
    nodes: &mut Vec<Node>,
) -> Result<(), String> {
    let (vocab, rows, list_after) = match pick.kind {
        HeadPickKind::F32 { of, best } => {
            let pin = Pinned {
                file: direct_f32_rows::FILE,
                spec: direct_f32_rows::SPEC,
                scalars: &[],
                space: of.space(),
            };
            on_pinned(&pin)?;
            let shapes = of.shapes();
            let views = [scores, pick.rows, best]
                .iter()
                .zip(&shapes)
                .map(|(&span, dims)| Tensor::dense(span, dims))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("pick from the readout: {e}"))?;
            let op = Operation::Tpc(launcher.launch_pinned(&pin, &views, &of.scalars())?);
            let after = (first..nodes.len()).collect();
            let n_pick = nodes.len();
            nodes.push(Node { op, after });
            (of.width * of.blocks, of.rows, vec![n_pick])
        }
        HeadPickKind::Bf16ListsOnly { rows, vocab } => {
            // `NcFp8DescaleBf16` is the single sink node emitted at the end of `emit_fp8_head_projection`.
            let after = if first < nodes.len() { vec![nodes.len() - 1] } else { vec![] };
            (vocab, rows, after)
        }
    };

    let pin = pinned_row_list(vocab, rows)?;
    on_pinned(&pin)?;
    let (operands, scalars) = direct_row_list::operands(vocab, rows);
    let views = [pick.rows, pick.lists]
        .iter()
        .zip(&operands)
        .map(|(&span, (_, dims))| Tensor::dense(span, dims))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("list the readout: {e}"))?;
    let op = Operation::Tpc(launcher.launch_pinned(&pin, &views, &scalars)?);
    nodes.push(Node { op, after: list_after });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_joined_head_gemms(
    launcher: &dyn PinnedLauncher,
    plan: &HeadWeightsPlan,
    w: &HeadWeightSpans,
    s_hfinal: Span,
    s_logits: Span,
    fp8_scratch: Option<[Span; 3]>,
    rows: u32,
    layout: HeadLogitsLayout,
    n_hfinal: usize,
    nodes: &mut Vec<Node>,
) -> Result<(), String> {
    if plan.precision == DensePrecision::Fp8 {
        let [h_fp8, h_scale, raw_tmp] =
            fp8_scratch.ok_or("FP8 joined target LM head missing scratch")?;
        let w_scale = w
            .output_w_scale
            .ok_or("FP8 joined target LM head missing output_w_scale")?;
        let _ = emit_fp8_head_projection(
            launcher,
            rows,
            plan.dim,
            plan.vocab_size,
            s_hfinal,
            w.output_w,
            w_scale,
            h_fp8,
            h_scale,
            raw_tmp,
            s_logits,
            &[n_hfinal],
            nodes,
        )?;
        return Ok(());
    }
    if plan.logits_in_fp32() {
        let v = plan.vocab_size;
        let d = plan.dim;
        let col_block = match layout {
            HeadLogitsLayout::BlockedFp32 { col_block } => col_block,
            HeadLogitsLayout::RowMajor => HEAD_F32_COL_BLOCK,
        };
        let mut col0 = 0u32;
        let mut byte_off = 0u64;
        while col0 < v {
            let cols = (v - col0).min(col_block);
            let w_off = u64::from(col0) * u64::from(d) * 2;
            let w_len = u64::from(cols) * u64::from(d) * 2;
            let w_sub = w.output_w.subspan(w_off, w_len).map_err(|e| e.to_string())?;
            let c_bytes = u64::from(rows) * u64::from(cols) * 4;
            let c_sub = s_logits
                .subspan(byte_off, c_bytes)
                .map_err(|e| format!("joined head c_sub col0={col0}: {e}"))?;
            let g = Fp32Gemm::new(
                rows,
                d,
                cols,
                BLayout::Nk,
                Bf16Matrix::new(s_hfinal.address(), s_hfinal.bytes(), d),
                Bf16Matrix::new(w_sub.address(), w_sub.bytes(), d),
                Fp32Matrix::new(c_sub.address(), c_sub.bytes(), cols),
            )
            .map_err(|e| format!("joined head Fp32Gemm({rows}, {d}, {cols}): {e:?}"))?;
            nodes.push(Node { op: Operation::Fp32(g), after: vec![n_hfinal] });
            byte_off += c_bytes;
            col0 += cols;
        }
    } else {
        let _ = emit_bf16_nk_rows(
            rows,
            plan.dim,
            plan.vocab_size,
            [s_hfinal, w.output_w, s_logits],
            &[n_hfinal],
            nodes,
        )?;
    }
    Ok(())
}
