//! Compare the control stream and actual score kernels of the two prompt partitions.
//! Called by lbf16_wide_nano for both file BF16 and packed trunk/head/drafter.
use super::*;
use crate::engine::nemochonk::{
    cards::direct_stage::packed_prompt_segments, state::BoundLaneState,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn check_transitions(
    a: &StageArenaPlan,
    logical: &StageArenaPlan,
    spec: &NemoChonkSpec,
    base: Span,
    sram: Span,
    lane: &BoundLaneState,
    geom: GdpGeometry,
    mut att: DsaGeometry,
    dense: &BTreeMap<usize, DenseFfnConfig>,
    moe: &BTreeMap<usize, MoeBlockConfig>,
    gdps: &BTreeMap<usize, usize>,
    dsa: &BTreeMap<usize, usize>,
    scales: &BTreeMap<usize, [bool; 2]>,
    l: &HostPinnedLauncher<'_>,
    pages: &impl Fn(JoinedNodeGroup) -> Result<usize, String>,
) -> Result<(), String> {
    assert!(att.is_fp8_indexer() && !att.decode_raw_bf16(32_768));
    let side = lane.gdp[0].conv_side();
    let run = |pieces: &[u32]| -> Result<_, String> {
        let mut pos = 30_720;
        let mut slots = vec![0; gdps.len()];
        let mut trace = vec![];
        for &piece in pieces {
            let start = pos;
            for (at, rows, wide) in packed_prompt_segments(start, piece, 2048)? {
                assert_eq!(pos, at);
                let offset = (pos - start) as u32;
                let tokens: Vec<_> = (pos..pos + u64::from(rows)).map(|v| v as i32).collect();
                let mut scores = vec![];
                let observe = |p: &Pinned| {
                    if p.file.starts_with("dsa_idx_score") {
                        scores.push(p.file);
                    }
                    Ok(())
                };
                let word = |b: &[u8], off| u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
                let bytes = if wide {
                    slots.fill(0); // EDMA moves the active slot before each aligned wide segment.
                    let key = PrefillProgramKey {
                        full_only: false,
                        lane: 0,
                        sub_rows: rows,
                        border_row_offset: offset,
                        ctx_bucket: 32_768,
                        state_parity: ((pos / 16) % 2) as u8,
                        conv_slot_in: 0,
                        want_all_hidden: true,
                        want_last_row_head: !a.formats.lbf16_head && offset + rows == piece,
                        expert_class: ExpertClass::Reading,
                    };
                    let plan = plan_cached_stage_prefill(
                        l,
                        spec,
                        logical,
                        base,
                        Some(sram),
                        lane,
                        geom,
                        att,
                        dense,
                        moe,
                        gdps,
                        dsa,
                        key,
                        true,
                        PrefillOptions::default(),
                        observe,
                    )?;
                    let bytes = plan.ctrl.validate_and_pack(
                        pos,
                        rows,
                        32768,
                        32768,
                        spec.vocab_size,
                        true,
                        &tokens,
                    )?;
                    assert_eq!(word(&bytes, plan.ctrl.cur_off), pos as u32);
                    slots.fill(plan.next_conv_slot);
                    let plan = if let Some(p) = a.packed.as_ref() {
                        programs::prefill(p, l, base, plan)?
                    } else {
                        plan
                    };
                    for d in plan.dags {
                        if matches!(d.kind, PrefillDagKind::Compute) {
                            pages(JoinedNodeGroup {
                                nodes: d.nodes,
                                reuse: d.reuse,
                                block_count: 0,
                            })?;
                        }
                    }
                    bytes
                } else {
                    let key = DecodeProgramKey {
                        lane: 0,
                        sub_rows: rows,
                        border_row_offset: offset,
                        ctx_bucket: 32768,
                        want_all_logits: true,
                        expert_class: ExpertClass::Reading,
                    };
                    let plan = programs::plan_unified_stage_writing(
                        l,
                        spec,
                        a,
                        base,
                        Some(sram),
                        lane,
                        geom,
                        att,
                        dense,
                        moe,
                        &BTreeMap::new(),
                        gdps,
                        dsa,
                        key,
                        true,
                        Some(scales),
                        observe,
                    )?;
                    let ctrl = &plan.ctrl;
                    let bytes = ctrl.validate_and_pack(
                        pos,
                        32768,
                        32768,
                        spec.vocab_size,
                        true,
                        &tokens,
                        &slots,
                        side,
                    )?;
                    let mut expected = slots.clone();
                    for (i, &(off, n)) in ctrl.gdp_chunks.iter().enumerate() {
                        assert_eq!(word(&bytes, ctrl.cur_offs[i]), pos as u32 + off);
                        for (g, slot) in expected.iter_mut().enumerate() {
                            assert_eq!(word(&bytes, ctrl.slot_offs[g][i]), *slot);
                            *slot = if *slot < side { side } else { 0 } + n - 1;
                        }
                    }
                    ctrl.advance_conv_slots(&mut slots, side, None);
                    assert_eq!(slots, expected);
                    for unit in plan.units {
                        if let StageDecodeUnit::Plain(group) = unit {
                            pages(group)?;
                        }
                    }
                    bytes
                };
                assert!(slots.iter().all(|&s| s < side * 2));
                assert!(
                    !scores.is_empty() && scores.iter().all(|f| f.contains("raw16")),
                    "T={rows}: {scores:?}"
                );
                for i in 0..rows {
                    trace.push((pos, word(&bytes, 4 * i as usize), (pos / 16) % 2, pos % 16));
                    pos += 1;
                }
            }
        }
        Ok(trace)
    };
    for n in [1024, 2048] {
        assert_eq!(run(&[n - 1, 1])?, run(&[n])?);
    }
    Ok(())
}
