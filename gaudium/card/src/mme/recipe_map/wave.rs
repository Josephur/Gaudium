//! Wave MME activation map extraction (`extract_wave_map`, `parse_and_extract_wave_map`).

use super::wave_verify::{check_tpc_role_arity, verify_wave_slot_order, verify_wave_w12_sram_ring};
use super::*;

/// Extracts and strictly verifies the Wave MME activation positions for every expected layer from
/// a dual-engine decoded [`RecipeMmeActivations`] stream, binding every TPC anchor (`mw_plan`,
/// `mw_gather`, `mw_sw`, `mw_comb`) to its exact trusted ELF `.text` SHA-256 digest in `kernels`.
pub fn extract_wave_map(
    acts: &RecipeMmeActivations,
    expected: &[WaveLayerExpectation],
    kernels: &WaveKernelDigests,
) -> Result<RecipeWaveMap, String> {
    let kdigs = [
        ("plan", kernels.plan.as_str()),
        ("gather", kernels.gather.as_str()),
        ("swiglu", kernels.swiglu.as_str()),
        ("comb", kernels.comb.as_str()),
    ];
    for (name, d) in kdigs {
        if d.is_empty() {
            return Err(format!("WaveKernelDigests.{name} digest is empty"));
        }
    }
    for i in 0..kdigs.len() {
        for j in (i + 1)..kdigs.len() {
            if kdigs[i].1 == kdigs[j].1 {
                return Err(format!(
                    "WaveKernelDigests.{} and .{} digests must be distinct",
                    kdigs[i].0, kdigs[j].0
                ));
            }
        }
    }

    // Bind EVERY TPC activation to its program-data-blob SHA-256 up front so an unresolved or
    // unknown KERNEL_BASE_ADDRESS can never hide a duplicate or spoofed Wave MME kernel.
    let mut tpc_digests: Vec<&str> = Vec::with_capacity(acts.tpc_acts.len());
    for (i, ta) in acts.tpc_acts.iter().enumerate() {
        let (ks, ka) = match ta.kernel_addr {
            TpcSlotAddr::Resolved(ks, ka) => (ks, ka),
            other => {
                return Err(format!(
                    "TPC activation {i}: KERNEL_BASE_ADDRESS is not resolved ({other:?})"
                ));
            }
        };
        let dig = acts.prog_blob_hashes.get(&(ks, ka)).ok_or_else(|| {
            format!(
                "TPC activation {i}: KERNEL_BASE_ADDRESS (sec={ks}, addr={ka:#x}) has no matching program_data_blob"
            )
        })?;
        tpc_digests.push(dig.as_str());
    }

    let mut layers = Vec::with_capacity(expected.len());
    let mut prev_end = 0usize;

    // Validate arity and exact global count of EVERY activation executing ANY of the four trusted
    // Wave MME kernel digests across the ENTIRE recipe so no extra/unresolved plan, gather, swiglu,
    // or comb activation can hide outside a layer's search sub-range.
    let layout = kernels.layout;
    let mut all_plans: Vec<usize> = Vec::new();
    let mut total_gathers = 0usize;
    let mut total_sws = 0usize;
    let mut total_combs = 0usize;
    for (i, &dig) in tpc_digests.iter().enumerate() {
        if dig == kernels.plan.as_str() {
            check_tpc_role_arity(
                &acts.tpc_acts[i],
                i,
                "mw_plan",
                layout.plan_arity(),
                layout.plan_must_write_mask(),
                "recipe",
            )?;
            all_plans.push(i);
        } else if dig == kernels.gather.as_str() {
            check_tpc_role_arity(
                &acts.tpc_acts[i],
                i,
                "mw_gather",
                layout.gather_arity(),
                layout.gather_must_write_mask(),
                "recipe",
            )?;
            total_gathers += 1;
        } else if dig == kernels.swiglu.as_str() {
            check_tpc_role_arity(
                &acts.tpc_acts[i],
                i,
                "mw_sw",
                layout.swiglu_arity(),
                layout.swiglu_must_write_mask(),
                "recipe",
            )?;
            total_sws += 1;
        } else if dig == kernels.comb.as_str() {
            check_tpc_role_arity(
                &acts.tpc_acts[i],
                i,
                "mw_comb",
                layout.comb_arity(),
                layout.comb_must_write_mask(),
                "recipe",
            )?;
            total_combs += 1;
        }
    }
    let want_total_sws: usize = expected.iter().map(|e| e.n_waves as usize).sum();
    if all_plans.len() != expected.len()
        || total_gathers != expected.len()
        || total_combs != expected.len()
        || total_sws != want_total_sws
    {
        return Err(format!(
            "global trusted Wave TPC counts mismatch: plan={}/{} gather={}/{} sw={}/{} comb={}/{}",
            all_plans.len(),
            expected.len(),
            total_gathers,
            expected.len(),
            total_sws,
            want_total_sws,
            total_combs,
            expected.len()
        ));
    }

    let mut plan_indices: Vec<usize> = Vec::with_capacity(expected.len());
    for (li, exp) in expected.iter().enumerate() {
        let meta_addr = acts
            .persist_tensor_addrs
            .get(&exp.meta_tensor)
            .copied()
            .ok_or_else(|| {
                format!(
                    "layer {li}: persistent Wave MME metadata tensor {} missing from recipe",
                    exp.meta_tensor
                )
            })?;
        let matches: Vec<usize> = all_plans
            .iter()
            .copied()
            .filter(|&i| acts.tpc_acts[i].tensors[1] == TpcSlotAddr::Resolved(meta_addr.0, meta_addr.1))
            .collect();
        if matches.len() != 1 {
            return Err(format!(
                "layer {li} ({}): expected exactly 1 trusted TPC mw_plan activation referencing {meta_addr:?}, got {}",
                exp.meta_tensor,
                matches.len()
            ));
        }
        if let Some(&prev_pi) = plan_indices.last() {
            if matches[0] <= prev_pi {
                return Err(format!(
                    "layer {li}: TPC mw_plan activation {} is not strictly after previous layer's plan {prev_pi}",
                    matches[0]
                ));
            }
        }
        plan_indices.push(matches[0]);
    }

    for (li, exp) in expected.iter().enumerate() {
        if exp.n_waves == 0 || exp.wave_slots == 0 {
            return Err(format!(
                "layer {li}: invalid wave geometry n_waves={} wave_slots={}",
                exp.n_waves, exp.wave_slots
            ));
        }
        let b = exp.wave_slots as usize;
        let w = exp.n_waves as usize;
        let wave_stride = 2 * b;
        let total_routed = w * wave_stride;

        let &(_, w12_tensor_off) = acts
            .persist_tensor_addrs
            .get(&exp.w12_tensor)
            .ok_or_else(|| {
                format!(
                    "layer {li}: persistent Wave MME sentinel tensor {} missing from recipe",
                    exp.w12_tensor
                )
            })?;
        let &(_, w3_tensor_off) = acts
            .persist_tensor_addrs
            .get(&exp.w3_tensor)
            .ok_or_else(|| {
                format!(
                    "layer {li}: persistent Wave MME sentinel tensor {} missing from recipe",
                    exp.w3_tensor
                )
            })?;

        // Collect every activation index referencing this layer's W12 or W3 sentinel tensors,
        // requiring the resolved section offset to equal the tensor's recorded `off_in_sec`
        // (rejecting both sliced weights and patches landing before the tensor start).
        let mut w12_idxs: Vec<usize> = Vec::new();
        let mut w3_idxs: Vec<usize> = Vec::new();
        for (i, ob) in acts.operand_b.iter().enumerate() {
            if let Some((name, off)) = ob.as_ref() {
                if name == &exp.w12_tensor {
                    if *off != w12_tensor_off {
                        return Err(format!(
                            "layer {li} ({}): activation {i} operand-B offset {off:#x} != tensor start {w12_tensor_off:#x}",
                            exp.w12_tensor
                        ));
                    }
                    w12_idxs.push(i);
                } else if name == &exp.w3_tensor {
                    if *off != w3_tensor_off {
                        return Err(format!(
                            "layer {li} ({}): activation {i} operand-B offset {off:#x} != tensor start {w3_tensor_off:#x}",
                            exp.w3_tensor
                        ));
                    }
                    w3_idxs.push(i);
                }
            }
        }
        if w12_idxs.len() != w * b || w3_idxs.len() != w * b {
            return Err(format!(
                "layer {li} ({} / {}): expected {} W12 and {} W3 activations (1 per slot), got {} W12 and {} W3",
                exp.w12_tensor,
                exp.w3_tensor,
                w * b,
                w * b,
                w12_idxs.len(),
                w3_idxs.len()
            ));
        }

        let start = w12_idxs[0];
        if start < prev_end {
            return Err(format!(
                "layer {li}: Wave MME start {start} overlaps previous layer end {prev_end}"
            ));
        }
        if start + total_routed > acts.operand_b.len() {
            return Err(format!(
                "layer {li}: Wave MME span [{start}, {}) exceeds total MME activations {}",
                start + total_routed,
                acts.operand_b.len()
            ));
        }

        let w12_wave_bytes = (b as u64)
            .checked_mul(exp.w12_a_stride)
            .ok_or_else(|| format!("layer {li}: W12 wave byte span overflow"))?;
        let w3_wave_bytes = (b as u64)
            .checked_mul(exp.w3_a_stride)
            .ok_or_else(|| format!("layer {li}: W3 wave byte span overflow"))?;
        let w3_c_wave_bytes = (b as u64)
            .checked_mul(exp.w3_c_stride)
            .ok_or_else(|| format!("layer {li}: W3 output wave byte span overflow"))?;

        // Anchor every Wave MME first-slot buffer directly to the trusted TPC kernel provenance
        // chain inside this layer's exclusive TPC window `[pi, layer_tpc_end)`:
        //   BF16: plan(pos=T3, scnt=T5) -> comb(Yb2=T0, pos=T1) -> gather(pos=T1, xg2=T2)
        //         -> sw[wi](GU=T0, scnt_wi=T1, ACT=T2)
        //   FP8:  plan(pos=T3, scnt=T5, sexp=T6) -> comb(Yb2=T0, s3=T1, as=T2, pos=T3)
        //         -> gather(pos=T1, xg8=T2, xs=T3)
        //         -> sw[wi](GU=T0, s12=T1, xs_wi=T2, scnt_wi=T3, sexp_wi=T4, ACT8=T5, as_wi=T6)
        let fp8_anchors = match (layout, exp.fp8_scales.as_ref()) {
            (WaveTpcLayout::Bf16, None) => None,
            (WaveTpcLayout::Bf16, Some(_)) => {
                return Err(format!(
                    "layer {li}: unexpected fp8_scales expectation under WaveTpcLayout::Bf16"
                ));
            }
            (WaveTpcLayout::Fp8, None) => {
                return Err(format!(
                    "layer {li}: missing fp8_scales expectation under WaveTpcLayout::Fp8"
                ));
            }
            (WaveTpcLayout::Fp8, Some(sc)) => {
                if sc.scale_wave_bytes == 0 {
                    return Err(format!(
                        "layer {li}: FP8 scale_wave_bytes must be nonzero"
                    ));
                }
                let s12_addr = acts
                    .persist_tensor_addrs
                    .get(&sc.s12_tensor)
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "layer {li}: persistent FP8 W12 scale tensor {} missing from recipe",
                            sc.s12_tensor
                        )
                    })?;
                let s3_addr = acts
                    .persist_tensor_addrs
                    .get(&sc.s3_tensor)
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "layer {li}: persistent FP8 W3 scale tensor {} missing from recipe",
                            sc.s3_tensor
                        )
                    })?;
                Some((s12_addr, s3_addr, sc.scale_wave_bytes))
            }
        };

        let pi = plan_indices[li];
        let layer_tpc_end = plan_indices
            .get(li + 1)
            .copied()
            .unwrap_or(acts.tpc_acts.len());
        let lctx = format!("layer {li}");
        let rtr_addr = acts
            .persist_tensor_addrs
            .get(&exp.rtr_tensor)
            .copied()
            .ok_or_else(|| {
                format!(
                    "layer {li}: persistent Wave MME router tensor {} missing from recipe",
                    exp.rtr_tensor
                )
            })?;
        if acts.tpc_acts[pi].tensors[2] != TpcSlotAddr::Resolved(rtr_addr.0, rtr_addr.1) {
            return Err(format!(
                "layer {li}: TPC mw_plan activation {pi} rtr_in T2 ({:?}) != persistent router {} {rtr_addr:?}",
                acts.tpc_acts[pi].tensors[2], exp.rtr_tensor
            ));
        }
        if acts.tpc_acts[pi].tensors[4] != TpcSlotAddr::Resolved(rtr_addr.0, rtr_addr.1) {
            return Err(format!(
                "layer {li}: TPC mw_plan activation {pi} rtr_out T4 ({:?}) != persistent router {} {rtr_addr:?}",
                acts.tpc_acts[pi].tensors[4], exp.rtr_tensor
            ));
        }
        let rid_addr = acts.tpc_acts[pi].tensors[0].resolved().ok_or_else(|| {
            format!("layer {li}: TPC mw_plan activation {pi} missing rid (T0) address")
        })?;
        let pos_addr = acts.tpc_acts[pi].tensors[3].resolved().ok_or_else(|| {
            format!("layer {li}: TPC mw_plan activation {pi} missing pos (T3) address")
        })?;
        let scnt_addr = acts.tpc_acts[pi].tensors[5].resolved().ok_or_else(|| {
            format!("layer {li}: TPC mw_plan activation {pi} missing scnt (T5) address")
        })?;
        let sexp_addr = if layout == WaveTpcLayout::Fp8 {
            Some(acts.tpc_acts[pi].tensors[6].resolved().ok_or_else(|| {
                format!("layer {li}: TPC mw_plan_fp8 activation {pi} missing sexp (T6) address")
            })?)
        } else {
            None
        };

        let mut layer_combs: Vec<usize> = Vec::new();
        for i in (pi + 1)..layer_tpc_end {
            if tpc_digests[i] == kernels.comb.as_str() {
                check_tpc_role_arity(
                    &acts.tpc_acts[i],
                    i,
                    "mw_comb",
                    layout.comb_arity(),
                    layout.comb_must_write_mask(),
                    &lctx,
                )?;
                layer_combs.push(i);
            }
        }
        if layer_combs.len() != 1 {
            return Err(format!(
                "layer {li}: expected exactly 1 trusted TPC mw_comb activation in ({pi}, {layer_tpc_end}), got {}",
                layer_combs.len()
            ));
        }
        let ci = layer_combs[0];
        let comb_pos_slot = layout.comb_pos_slot();
        if acts.tpc_acts[ci].tensors[comb_pos_slot] != TpcSlotAddr::Resolved(pos_addr.0, pos_addr.1)
        {
            return Err(format!(
                "layer {li}: TPC mw_comb activation {ci} T{comb_pos_slot} ({:?}) != mw_plan pos {pos_addr:?}",
                acts.tpc_acts[ci].tensors[comb_pos_slot]
            ));
        }
        let yb2_addr = acts.tpc_acts[ci].tensors[0].resolved().ok_or_else(|| {
            format!("layer {li}: TPC mw_comb activation {ci} missing Yb2 (T0) address")
        })?;
        let comb_as_addr = if let Some((_, s3_addr, _)) = fp8_anchors {
            if acts.tpc_acts[ci].tensors[1] != TpcSlotAddr::Resolved(s3_addr.0, s3_addr.1) {
                return Err(format!(
                    "layer {li}: TPC mw_comb_fp8 activation {ci} T1 ({:?}) != persistent s3 {s3_addr:?}",
                    acts.tpc_acts[ci].tensors[1]
                ));
            }
            if acts.tpc_acts[ci].tensors[4] != TpcSlotAddr::Resolved(rid_addr.0, rid_addr.1) {
                return Err(format!(
                    "layer {li}: TPC mw_comb_fp8 activation {ci} rid T4 ({:?}) != mw_plan_fp8 rid T0 {rid_addr:?}",
                    acts.tpc_acts[ci].tensors[4]
                ));
            }
            Some(acts.tpc_acts[ci].tensors[2].resolved().ok_or_else(|| {
                format!("layer {li}: TPC mw_comb_fp8 activation {ci} missing a_scale (T2) address")
            })?)
        } else {
            None
        };

        let mut layer_gathers: Vec<usize> = Vec::new();
        for i in (pi + 1)..ci {
            if tpc_digests[i] == kernels.gather.as_str() {
                check_tpc_role_arity(
                    &acts.tpc_acts[i],
                    i,
                    "mw_gather",
                    layout.gather_arity(),
                    layout.gather_must_write_mask(),
                    &lctx,
                )?;
                layer_gathers.push(i);
            }
        }
        if layer_gathers.len() != 1 {
            return Err(format!(
                "layer {li}: expected exactly 1 trusted TPC mw_gather activation in ({pi}, {ci}), got {}",
                layer_gathers.len()
            ));
        }
        let gi = layer_gathers[0];
        if acts.tpc_acts[gi].tensors[1] != TpcSlotAddr::Resolved(pos_addr.0, pos_addr.1) {
            return Err(format!(
                "layer {li}: TPC mw_gather activation {gi} T1 ({:?}) != mw_plan pos {pos_addr:?}",
                acts.tpc_acts[gi].tensors[1]
            ));
        }
        let xg2_addr = acts.tpc_acts[gi].tensors[2].resolved().ok_or_else(|| {
            format!("layer {li}: TPC mw_gather activation {gi} missing xg2 (T2) address")
        })?;
        let gather_xs_addr = if layout == WaveTpcLayout::Fp8 {
            Some(acts.tpc_acts[gi].tensors[3].resolved().ok_or_else(|| {
                format!("layer {li}: TPC mw_gather_fp8 activation {gi} missing x_scale (T3) address")
            })?)
        } else {
            None
        };

        let mut layer_sws: Vec<usize> = Vec::new();
        for i in (gi + 1)..ci {
            if tpc_digests[i] == kernels.swiglu.as_str() {
                check_tpc_role_arity(
                    &acts.tpc_acts[i],
                    i,
                    "mw_sw",
                    layout.swiglu_arity(),
                    layout.swiglu_must_write_mask(),
                    &lctx,
                )?;
                layer_sws.push(i);
            }
        }
        if layer_sws.len() != w {
            return Err(format!(
                "layer {li}: expected exactly {w} trusted TPC mw_sw activations in ({gi}, {ci}), got {}",
                layer_sws.len()
            ));
        }

        // Fail-closed: Wave 0 W12[0] (activation `start`) MUST carry a direct `VIRTUAL_SOB_INDEX_TPC`
        // wait (`(bm & 1) != 0 && tpc_thr > 0`) in `arc_jobs[MME]`'s dynamic ECB so firmware's
        // `FLAG_WAIT_VIRT_TPC_SOB` stalls ARC 31/32 until `mw_plan`/`mw_gather` commits `router[]`
        // (and invalidates `last_rtr_line`) before reading `router[rtr_off]`. If Synapse inserts an
        // intermediate eDMA/SRAM prefetch before `W12[0]` (`bm = 0x04`, `tpc = 0`), ARC would race
        // `mw_plan` and read stale router entries.
        // TODO(rusty-bends-overhaul): prove `w12_wave0_tpc_sob_wait_ok(bm, thr)` holds for every layer.
        let (w12_bm, w12_tpc_thr) = acts
            .mme_wd_tpc_wait
            .get(start)
            .copied()
            .ok_or_else(|| {
                format!("layer {li}: missing dynamic MME SOB wait info for W12[0] (act {start})")
            })?;
        if (w12_bm & 1) == 0 || w12_tpc_thr == 0 {
            return Err(format!(
                "layer {li} wave 0 W12[0] (act {start}): missing direct virtual TPC SOB wait (bm={w12_bm:#x}, tpc_thr={w12_tpc_thr}); MME ARC FLAG_WAIT_VIRT_TPC_SOB would race mw_plan writing router[]"
            ));
        }

        for wi in 0..w {
            let ws = start + wi * wave_stride;
            for bi in 0..b {
                let want_w12 = ws + bi;
                let got_w12 = w12_idxs[wi * b + bi];
                if got_w12 != want_w12 {
                    return Err(format!(
                        "layer {li} wave {wi} slot {bi}: W12 activation at {got_w12}, expected {want_w12} (interleaved or sliced)"
                    ));
                }
                let want_w3 = ws + b + bi;
                let got_w3 = w3_idxs[wi * b + bi];
                if got_w3 != want_w3 {
                    return Err(format!(
                        "layer {li} wave {wi} slot {bi}: W3 activation at {got_w3}, expected {want_w3} (interleaved or sliced)"
                    ));
                }
            }
            let scnt_wi_off = (wi as u64)
                .checked_mul((b as u64) * 4)
                .and_then(|d| scnt_addr.1.checked_add(d))
                .ok_or_else(|| format!("layer {li} wave {wi}: scnt offset overflow"))?;
            let want_scnt_wi = TpcSlotAddr::Resolved(scnt_addr.0, scnt_wi_off);
            let sw_scnt_slot = layout.sw_scnt_slot();
            let sw_idxs: Vec<usize> = layer_sws
                .iter()
                .copied()
                .filter(|&i| acts.tpc_acts[i].tensors[sw_scnt_slot] == want_scnt_wi)
                .collect();
            if sw_idxs.len() != 1 {
                return Err(format!(
                    "layer {li} wave {wi}: expected exactly 1 trusted TPC mw_sw activation for scnt {want_scnt_wi:?}, got {}",
                    sw_idxs.len()
                ));
            }
            let swi = sw_idxs[0];
            if let Some((s12_addr, _, scale_wave_bytes)) = fp8_anchors {
                if acts.tpc_acts[swi].tensors[1] != TpcSlotAddr::Resolved(s12_addr.0, s12_addr.1) {
                    return Err(format!(
                        "layer {li} wave {wi}: TPC mw_sw_fp8 activation {swi} T1 ({:?}) != persistent s12 {s12_addr:?}",
                        acts.tpc_acts[swi].tensors[1]
                    ));
                }
                let sexp_base = sexp_addr.expect("FP8 layout requires sexp_addr");
                let sexp_wi_off = (wi as u64)
                    .checked_mul((b as u64) * 4)
                    .and_then(|d| sexp_base.1.checked_add(d))
                    .ok_or_else(|| format!("layer {li} wave {wi}: sexp offset overflow"))?;
                let want_sexp_wi = TpcSlotAddr::Resolved(sexp_base.0, sexp_wi_off);
                if acts.tpc_acts[swi].tensors[4] != want_sexp_wi {
                    return Err(format!(
                        "layer {li} wave {wi}: TPC mw_sw_fp8 activation {swi} T4 ({:?}) != expected sexp {want_sexp_wi:?}",
                        acts.tpc_acts[swi].tensors[4]
                    ));
                }
                let xs_base = gather_xs_addr.expect("FP8 layout requires x_scale");
                let xs_wi_off = (wi as u64)
                    .checked_mul(scale_wave_bytes)
                    .and_then(|d| xs_base.1.checked_add(d))
                    .ok_or_else(|| format!("layer {li} wave {wi}: x_scale offset overflow"))?;
                let want_xs_wi = TpcSlotAddr::Resolved(xs_base.0, xs_wi_off);
                if acts.tpc_acts[swi].tensors[2] != want_xs_wi {
                    return Err(format!(
                        "layer {li} wave {wi}: TPC mw_sw_fp8 activation {swi} T2 ({:?}) != expected x_scale {want_xs_wi:?}",
                        acts.tpc_acts[swi].tensors[2]
                    ));
                }
                let as_base = comb_as_addr.expect("FP8 layout requires a_scale");
                let as_wi_off = (wi as u64)
                    .checked_mul(scale_wave_bytes)
                    .and_then(|d| as_base.1.checked_add(d))
                    .ok_or_else(|| format!("layer {li} wave {wi}: a_scale offset overflow"))?;
                let want_as_wi = TpcSlotAddr::Resolved(as_base.0, as_wi_off);
                if acts.tpc_acts[swi].tensors[6] != want_as_wi {
                    return Err(format!(
                        "layer {li} wave {wi}: TPC mw_sw_fp8 activation {swi} T6 ({:?}) != expected a_scale {want_as_wi:?}",
                        acts.tpc_acts[swi].tensors[6]
                    ));
                }
            }
            let gu_wi_addr = acts.tpc_acts[swi].tensors[0].resolved().ok_or_else(|| {
                format!("layer {li} wave {wi}: TPC mw_sw activation {swi} missing GU (T0) address")
            })?;
            let sw_act_slot = layout.sw_act_slot();
            let act_wi_addr = acts.tpc_acts[swi].tensors[sw_act_slot].resolved().ok_or_else(|| {
                format!("layer {li} wave {wi}: TPC mw_sw activation {swi} missing ACT (T{sw_act_slot}) address")
            })?;

            // Anchor W12 input (`xg2`) directly to `mw_gather`'s HBM output buffer + wave offset,
            // OR when Synapse eDMA-prefetches `x2_s` into Gaudi 2's 48 MiB SRAM ring (e.g.
            // `T = 2048, C = 128`), verify the strict dual-engine SRAM ring while `W12_out` below
            // continues proving exact HBM slot order `0..B-1` directly against `mw_sw[wi].GU`.
            if matches!(
                acts.operand_a_eng0.get(ws).copied().flatten(),
                Some((OperandASpace::Raw, _))
            ) {
                verify_wave_w12_sram_ring(
                    &acts.operand_a_eng0,
                    &acts.operand_a_eng1,
                    li,
                    wi,
                    ws,
                    b,
                    exp.w12_a_stride,
                )?;
            } else {
                let want_w12_a_off = (wi as u64)
                    .checked_mul(w12_wave_bytes)
                    .and_then(|d| xg2_addr.1.checked_add(d))
                    .ok_or_else(|| format!("layer {li} wave {wi}: W12 offset overflow"))?;
                let _w12_start = verify_wave_slot_order(
                    &acts.operand_a_eng0,
                    &acts.operand_a_eng1,
                    li,
                    wi,
                    "W12",
                    ws,
                    b,
                    exp.w12_a_stride,
                    Some((xg2_addr.0, want_w12_a_off)),
                )?;
            }
            // Anchor W12 output (`GU_wi`) directly to `mw_sw[wi]`'s input T0 buffer.
            let _w12_c_start = verify_wave_slot_order(
                &acts.operand_c_eng0,
                &acts.operand_c_eng1,
                li,
                wi,
                "W12_out",
                ws,
                b,
                exp.w12_c_stride,
                Some(gu_wi_addr),
            )?;
            // Anchor W3 input (`ACT_wi`) directly to `mw_sw[wi]`'s output T2 buffer.
            let w3_start = verify_wave_slot_order(
                &acts.operand_a_eng0,
                &acts.operand_a_eng1,
                li,
                wi,
                "W3",
                ws + b,
                b,
                exp.w3_a_stride,
                Some(act_wi_addr),
            )?;
            // Anchor W3 output (`Yb2`) directly to `mw_comb`'s input T0 buffer + wave offset.
            let want_w3_c_off = (wi as u64)
                .checked_mul(w3_c_wave_bytes)
                .and_then(|d| yb2_addr.1.checked_add(d))
                .ok_or_else(|| format!("layer {li} wave {wi}: W3 output offset overflow"))?;
            let _w3_c_start = verify_wave_slot_order(
                &acts.operand_c_eng0,
                &acts.operand_c_eng1,
                li,
                wi,
                "W3_out",
                ws + b,
                b,
                exp.w3_c_stride,
                Some((yb2_addr.0, want_w3_c_off)),
            )?;
            if w3_start.0 == xg2_addr.0 {
                let w12_end = (w as u64)
                    .checked_mul(w12_wave_bytes)
                    .and_then(|tot| xg2_addr.1.checked_add(tot))
                    .ok_or_else(|| format!("layer {li}: W12 span overflow"))?;
                let w3_end = w3_start
                    .1
                    .checked_add(w3_wave_bytes)
                    .ok_or_else(|| format!("layer {li} wave {wi}: W3 span overflow"))?;
                if w3_start.1 < w12_end && xg2_addr.1 < w3_end {
                    return Err(format!(
                        "layer {li} wave {wi}: W3 operand-A [{:#x}, {w3_end:#x}) overlaps W12 [{:#x}, {w12_end:#x}) in section {}",
                        w3_start.1, xg2_addr.1, xg2_addr.0
                    ));
                }
            }
        }

        prev_end = start + total_routed;
        layers.push(LayerWavePos {
            rtr_off: start as u32,
            wave_stride: wave_stride as u32,
            wave_slots: exp.wave_slots,
            n_waves: exp.n_waves,
            a12: 1,
            a3: 1,
        });
    }

    Ok(RecipeWaveMap {
        total_mme_acts: acts.total_mme_acts,
        layers,
    })
}

/// Convenience wrapper: parses `bytes` and extracts the verified [`RecipeWaveMap`].
pub fn parse_and_extract_wave_map(
    bytes: &[u8],
    expected: &[WaveLayerExpectation],
    kernels: &WaveKernelDigests,
) -> Result<RecipeWaveMap, String> {
    let acts = parse_recipe_mme_activations(bytes)?;
    extract_wave_map(&acts, expected, kernels)
}
