//! Tests of the reader of compiled recipes, on recipes written here.

use super::*;

fn push_u8(v: &mut Vec<u8>, x: u8) {
    v.push(x);
}
fn push_u16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn push_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn push_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn emit_wreg64_short(buf: &mut Vec<u8>, bidx: u32, dreg: u32, off: u32) {
    push_u32(buf, off);
    let dw1 = (QMAN_OP_WREG64_SHORT << 24) | (dreg << 10) | (bidx << 5);
    push_u32(buf, dw1);
}

fn emit_wreg64_short_pred(buf: &mut Vec<u8>, bidx: u32, dreg: u32, off: u32, pred: u32) {
    push_u32(buf, off);
    let dw1 = (QMAN_OP_WREG64_SHORT << 24) | (dreg << 10) | (bidx << 5) | (pred & 0x1F);
    push_u32(buf, dw1);
}

fn emit_wreg64_long(
    buf: &mut Vec<u8>,
    bidx: u32,
    dreg: u32,
    off: u64,
    dw_enable: u32,
    rel: u32,
    pred: u32,
) {
    push_u32(buf, dw_enable & 0x3);
    let dw1 = (QMAN_OP_WREG64_LONG << 24)
        | (dreg << 10)
        | ((rel & 1) << 9)
        | (bidx << 5)
        | (pred & 0x1F);
    push_u32(buf, dw1);
    push_u32(buf, off as u32);
    push_u32(buf, (off >> 32) as u32);
}

struct SynthOpts {
    cond_wd: bool,
    cond_static: bool,
    invalid_cpu_ff: bool,
    pred_b: bool,
    bad_wreg64_long: bool,
    b_nonzero_off: u32,
    eng1_mismatch_sec: Option<u16>,
    eng1_mismatch_a_off: Option<u32>,
    eng1_mismatch_c_off: Option<u32>,
    truncate_dyn_list_sz: bool,
    dyn_nop_cross_chunk: bool,
    static_cmd_cross_chunk: bool,
    omit_a: bool,
    switch_a_base_slot1: bool,
    reload_a_base_slot1: bool,
    tpc_xg2_off: u32,
    tpc_yb2_off: u32,
    tpc_waves: Vec<(u32, u32)>,
    tpc_wave_slots: u32,
    tpc_wreg32_clobber_xg2: bool,
    tpc_wreg_bulk_clobber_xg2: bool,
    tpc_dup_gather: bool,
    tpc_dup_gather_clobber_t0: bool,
    tpc_partial_low_patch: bool,
    tpc_bad_cpu_ff: bool,
    tpc_multi_slice_soff: bool,
    tpc_swap_gather_kernel: bool,
    tpc_partial_bulk_clobber_xg2_hi: bool,
    tpc_unrelated_sram_bulk: bool,
    conflicting_patch_point: bool,
    overlap_prev_dword_full_patch: bool,
    extra_gather_after_comb: bool,
    empty_tpc_dyn_ecb: bool,
    tpc_bare_wd_no_dma: bool,
    tpc_wrong_wd_slot_fifo: bool,
    tpc_missing_switch_bit: bool,
    tpc_missing_init_switch_cq: bool,
    tpc_missing_wd_ctxt_switch_bit: bool,
    tpc_early_static_switch_cq: bool,
    tpc_missing_static_switch_cq: bool,
    sentinel_nonzero_off_in_sec: bool,
    fp8_layout: bool,
    fp8_scale_wave_bytes: u32,
    fp8_bad_s12: bool,
    fp8_bad_s3: bool,
    fp8_bad_sexp: bool,
    fp8_bad_xs: bool,
    fp8_bad_as: bool,
    fp8_elide_w1_s12: bool,
    fp8_sw_extra_t7: bool,
    fp8_bad_comb_rid: bool,
    fp8_stale_comb_rid: bool,
    plan_bad_rtr_in: bool,
    plan_bad_rtr_out: bool,
    plan_stale_rtr_in: bool,
    plan_stale_rtr_out: bool,
    bf16_comb_elide_sr_t4: bool,
    gather_elide_x_t0: bool,
    fp8_comb_elide_sr_t7: bool,
    w12_edma_only_no_tpc_wait: bool,
    w12_zero_tpc_sob_thr: bool,
}

impl Default for SynthOpts {
    fn default() -> Self {
        Self {
            cond_wd: false,
            cond_static: false,
            invalid_cpu_ff: false,
            pred_b: false,
            bad_wreg64_long: false,
            b_nonzero_off: 0,
            eng1_mismatch_sec: None,
            eng1_mismatch_a_off: None,
            eng1_mismatch_c_off: None,
            truncate_dyn_list_sz: false,
            dyn_nop_cross_chunk: false,
            static_cmd_cross_chunk: false,
            omit_a: false,
            switch_a_base_slot1: false,
            reload_a_base_slot1: false,
            tpc_xg2_off: 0x1000,
            tpc_yb2_off: 0x40000,
            tpc_waves: vec![(0x20000, 0x8000)],
            tpc_wave_slots: 2,
            tpc_wreg32_clobber_xg2: false,
            tpc_wreg_bulk_clobber_xg2: false,
            tpc_dup_gather: false,
            tpc_dup_gather_clobber_t0: false,
            tpc_partial_low_patch: false,
            tpc_bad_cpu_ff: false,
            tpc_multi_slice_soff: false,
            tpc_swap_gather_kernel: false,
            tpc_partial_bulk_clobber_xg2_hi: false,
            tpc_unrelated_sram_bulk: false,
            conflicting_patch_point: false,
            overlap_prev_dword_full_patch: false,
            extra_gather_after_comb: false,
            empty_tpc_dyn_ecb: false,
            tpc_bare_wd_no_dma: false,
            tpc_wrong_wd_slot_fifo: false,
            tpc_missing_switch_bit: false,
            tpc_missing_init_switch_cq: false,
            tpc_missing_wd_ctxt_switch_bit: false,
            tpc_early_static_switch_cq: false,
            tpc_missing_static_switch_cq: false,
            sentinel_nonzero_off_in_sec: false,
            fp8_layout: false,
            fp8_scale_wave_bytes: 0x40,
            fp8_bad_s12: false,
            fp8_bad_s3: false,
            fp8_bad_sexp: false,
            fp8_bad_xs: false,
            fp8_bad_as: false,
            fp8_elide_w1_s12: false,
            fp8_sw_extra_t7: false,
            fp8_bad_comb_rid: false,
            fp8_stale_comb_rid: false,
            plan_bad_rtr_in: false,
            plan_bad_rtr_out: false,
            plan_stale_rtr_in: false,
            plan_stale_rtr_out: false,
            bf16_comb_elide_sr_t4: false,
            gather_elide_x_t0: false,
            fp8_comb_elide_sr_t7: false,
            w12_edma_only_no_tpc_wait: false,
            w12_zero_tpc_sob_thr: false,
        }
    }
}

const TEST_BLOB_PLAN: &[u8] = b"TEST_ELF_TEXT_MW_PLAN_V1";
const TEST_BLOB_GATHER: &[u8] = b"TEST_ELF_TEXT_MW_GATHER_V1";
const TEST_BLOB_SW: &[u8] = b"TEST_ELF_TEXT_MW_SWIGLU_V1";
const TEST_BLOB_COMB: &[u8] = b"TEST_ELF_TEXT_MW_COMB_V1";
const TEST_BLOB_OTHER: &[u8] = b"TEST_ELF_TEXT_OTHER_KERNEL_V1";

fn test_kernels() -> WaveKernelDigests {
    WaveKernelDigests {
        layout: WaveTpcLayout::Bf16,
        plan: sha256_hex(TEST_BLOB_PLAN),
        gather: sha256_hex(TEST_BLOB_GATHER),
        swiglu: sha256_hex(TEST_BLOB_SW),
        comb: sha256_hex(TEST_BLOB_COMB),
    }
}

/// Synthesizes a minimal binary SynapseAI recipe covering both MME engines (0 and 1) and the
/// TPC provenance chain (`mw_plan -> mw_gather -> mw_sw[0..W-1] -> mw_comb`) anchored on
/// `L0_mme_meta`.
fn synth_recipe(
    tensors: &[(&str, u16)],
    act_specs: &[(u16, u32, u32)],
    opts: &SynthOpts,
) -> Vec<u8> {
    // Blob 0 (patching): load CP_BASE_REGS_CACHE[0..=tensors.len()] where slot 0 is workspace sec 0.
    let mut patch_buf = Vec::new();
    let cnt = (tensors.len() + 1) as u32;
    push_u32(&mut patch_buf, cnt);
    let dw1 = (QMAN_OP_WREG_BULK << 24) | (CP_BASE_REGS_CACHE_BASE << 8);
    push_u32(&mut patch_buf, dw1);
    let mut pp_entries: Vec<(u8, u32, u32, u16, u64)> = Vec::new();
    let ws_dwoff = (patch_buf.len() / 4) as u32;
    push_u64(&mut patch_buf, 0);
    let ws_ptype = if opts.tpc_partial_low_patch {
        PP_TYPE_LOW
    } else {
        PP_TYPE_FULL
    };
    pp_entries.push((ws_ptype, 0, ws_dwoff, 0, 0));
    for &(tname, sidx) in tensors {
        let dwoff = (patch_buf.len() / 4) as u32;
        push_u64(&mut patch_buf, 0);
        pp_entries.push((PP_TYPE_FULL, 0, dwoff, sidx, 0));
        if opts.conflicting_patch_point && tname == "L0_EW12_s0" {
            // Conflicting patch at the same offset targeting anonymous workspace section 0.
            pp_entries.push((PP_TYPE_FULL, 0, dwoff, 0, 0));
        }
        if opts.overlap_prev_dword_full_patch && tname == "L0_EW12_s0" {
            // Shifted PP_TYPE_FULL starting one DWORD earlier (occupies dwoff-1 and dwoff).
            pp_entries.push((PP_TYPE_FULL, 0, dwoff - 1, 0, 0));
        }
    }
    let patch_blob0_sz = patch_buf.len() as u32;

    // Optional Blob 1 (patching): reload CP_BASE_REGS_CACHE[0] with shifted workspace eaddr (0x20000).
    let patch_blob1_off = patch_buf.len() as u32;
    if opts.reload_a_base_slot1 {
        push_u32(&mut patch_buf, 1);
        let dw1_r = (QMAN_OP_WREG_BULK << 24) | (CP_BASE_REGS_CACHE_BASE << 8);
        push_u32(&mut patch_buf, dw1_r);
        let rdwoff = ((patch_buf.len() - patch_blob1_off as usize) / 4) as u32;
        push_u64(&mut patch_buf, 0);
        pp_entries.push((PP_TYPE_FULL, 1, rdwoff, 0, 0x20000));
    }
    let patch_blob1_sz = (patch_buf.len() as u32) - patch_blob1_off;

    // Build per-engine exec descriptors for MME.
    let mut exec_buf = Vec::new();
    let mut sbuf_eng = [Vec::new(), Vec::new()];
    for eng in 0..2u32 {
        // Reserve leading ECB_CMD_LIST_SIZE header (patched once slice length is known).
        push_u32(&mut sbuf_eng[eng as usize], 0);
        // ECB_CMD_STATIC_DESC_V2 loading base cache from patch_buf (ai=0, yield=0)
        let w0_load = ECB_CMD_STATIC_DESC_V2
            | (eng << 8)
            | ((patch_blob0_sz & 0x1FFF) << 16);
        push_u32(&mut sbuf_eng[eng as usize], w0_load);
        push_u32(&mut sbuf_eng[eng as usize], 0);

        for (ai_idx, &(sec, a_off, c_off)) in act_specs.iter().enumerate() {
            if opts.static_cmd_cross_chunk && eng == 0 && ai_idx == 1 {
                // Pad eng0 static ECB to offset 252 (4 bytes left in 256B chunk) so the next
                // 8-byte STATIC_DESC_V2 straddles the 256-byte chunk boundary.
                let cur = sbuf_eng[0].len();
                let pad_bytes = 252 - cur;
                let pad_dw = (pad_bytes / 4 - 1) as u32;
                push_u32(&mut sbuf_eng[0], ECB_CMD_NOP | (pad_dw << 9));
                sbuf_eng[0].resize(252, 0);
            }
            if opts.reload_a_base_slot1 && ai_idx == 2 {
                // Reload CP_BASE_REGS_CACHE[0] to a shifted effective address right before slot 1.
                let w0_rl = ECB_CMD_STATIC_DESC_V2
                    | (eng << 8)
                    | ((patch_blob1_sz & 0x1FFF) << 16);
                push_u32(&mut sbuf_eng[eng as usize], w0_rl);
                push_u32(&mut sbuf_eng[eng as usize], patch_blob1_off);
            }
            let use_sec = if eng == 1 && ai_idx == 1 {
                opts.eng1_mismatch_sec.unwrap_or(sec)
            } else {
                sec
            };
            let bidx = tensors
                .iter()
                .position(|&(_, s)| s == use_sec)
                .expect("sec exists") as u32
                + 1;
            let exec_off = exec_buf.len() as u32;
            if !opts.omit_a {
                let a_base = if opts.switch_a_base_slot1 && ai_idx == 2 {
                    2
                } else {
                    0
                };
                let use_a_off = if eng == 1 && ai_idx == 1 {
                    opts.eng1_mismatch_a_off.unwrap_or(a_off)
                } else {
                    a_off
                };
                let use_c_off = if eng == 1 && ai_idx == 1 {
                    opts.eng1_mismatch_c_off.unwrap_or(c_off)
                } else {
                    c_off
                };
                emit_wreg64_short(&mut exec_buf, a_base, MME_DREG_BASE_ADDR_A, use_a_off);
                emit_wreg64_short(&mut exec_buf, 0, MME_DREG_BASE_ADDR_C, use_c_off);
            }
            if opts.bad_wreg64_long && ai_idx == 1 {
                emit_wreg64_long(&mut exec_buf, bidx, MME_DREG_BASE_ADDR_B, 0, 1, 0, 0);
            } else if opts.pred_b && ai_idx == 1 {
                emit_wreg64_short_pred(&mut exec_buf, bidx, MME_DREG_BASE_ADDR_B, 0, 1);
            } else {
                let b_off = if ai_idx == 1 { opts.b_nonzero_off } else { 0 };
                emit_wreg64_short(&mut exec_buf, bidx, MME_DREG_BASE_ADDR_B, b_off);
            }
            let dsz = (exec_buf.len() as u32) - exec_off;
            let cpu_field = if opts.invalid_cpu_ff && ai_idx == 1 {
                0xFFu32
            } else {
                eng
            };
            let cond_bit = if opts.cond_static && ai_idx == 1 {
                1u32 << 6
            } else {
                0u32
            };
            let w0 = ECB_CMD_STATIC_DESC_V2
                | (1 << 4) // yield = 1
                | cond_bit
                | (cpu_field << 8)
                | ((dsz & 0x1FFF) << 16)
                | (1 << 29); // ai = 1 (exec_buf)
            push_u32(&mut sbuf_eng[eng as usize], w0);
            push_u32(&mut sbuf_eng[eng as usize], exec_off);
        }
        // Terminal Static-CQ -> ARC-CQ handoff NOP (0x101) after all MME static descriptors.
        push_u32(&mut sbuf_eng[eng as usize], ECB_CMD_NOP | ECB_NOP_SWITCH_CQ);
    }
    // Pad eng1 to equal eng0 length if static_cmd_cross_chunk expanded eng0.
    while sbuf_eng[1].len() < sbuf_eng[0].len() {
        let cur = sbuf_eng[1].len();
        let chunk_end = (((cur / ECB_CHUNK_BYTES) + 1) * ECB_CHUNK_BYTES).min(sbuf_eng[0].len());
        let pad_bytes = chunk_end - cur;
        let pad_dw = (pad_bytes / 4 - 1) as u32;
        push_u32(&mut sbuf_eng[1], ECB_CMD_NOP | (pad_dw << 9));
        sbuf_eng[1].resize(chunk_end, 0);
    }
    for eng in 0..2usize {
        let slen = sbuf_eng[eng].len() as u32;
        let hdr = ECB_CMD_LIST_SIZE | (slen << 8);
        sbuf_eng[eng][0..4].copy_from_slice(&hdr.to_le_bytes());
    }
    let soff = sbuf_eng[0].len() as u32;
    let mut sbuf = sbuf_eng[0].clone();
    sbuf.extend_from_slice(&sbuf_eng[1]);

    // Build TPC static ECB: load base cache, then mw_plan -> mw_gather -> mw_sw[0..W-1] -> mw_comb.
    let mut tpc_sbuf = Vec::new();
    push_u32(&mut tpc_sbuf, 0);
    if opts.tpc_early_static_switch_cq {
        // Premature Static-CQ -> ARC-CQ switch before the first static descriptor group.
        push_u32(&mut tpc_sbuf, ECB_CMD_NOP | ECB_NOP_SWITCH_CQ);
    }
    let w0_tpc_load = ECB_CMD_STATIC_DESC_V2
        | (CPU_INDEX_ALL << 8)
        | ((patch_blob0_sz & 0x1FFF) << 16);
    push_u32(&mut tpc_sbuf, w0_tpc_load);
    push_u32(&mut tpc_sbuf, 0);

    let mut tpc_act_count = 0usize;
    let mut emit_tpc_act = |exec_buf: &mut Vec<u8>,
                            tpc_sbuf: &mut Vec<u8>,
                            entries: &[(usize, u32, u32)],
                            kernel_off: u32,
                            cpu_idx: u32,
                            clobber_ti_wreg32: Option<usize>,
                            clobber_t2_bulk: bool,
                            clobber_t2_hi_bulk: bool| {
        tpc_act_count += 1;
        let off = exec_buf.len() as u32;
        for &(ti, bidx, addr_off) in entries {
            let dreg = (TPC_REG_TENSOR_0_BASE + (ti as u32) * TPC_TENSOR_REG_STRIDE) >> 2;
            emit_wreg64_short(exec_buf, bidx, dreg, addr_off);
        }
        emit_wreg64_short(exec_buf, 0, TPC_DREG_KERNEL_BASE_ADDR, kernel_off);
        if let Some(ti) = clobber_ti_wreg32 {
            // Subsequent WREG32 overwriting T{ti}_BASE_ADDR_LO in exec_buf.
            push_u32(exec_buf, 0x99900);
            let dw1 = (QMAN_OP_WREG32 << 24) | (tpc_tensor_base_reg(ti) << 8);
            push_u32(exec_buf, dw1);
        }
        if clobber_t2_bulk {
            // Subsequent WREG_BULK overwriting T2_BASE_ADDR in exec_buf.
            push_u32(exec_buf, 1);
            let dw1 = (QMAN_OP_WREG_BULK << 24) | (tpc_tensor_base_reg(2) << 8);
            push_u32(exec_buf, dw1);
            push_u64(exec_buf, 0x99900);
        }
        if clobber_t2_hi_bulk {
            // Partial WREG_BULK starting at T2_BASE_ADDR_HIGH (0xB680) like SRAM-backed ops.
            push_u32(exec_buf, 3);
            let dw1 = (QMAN_OP_WREG_BULK << 24) | ((tpc_tensor_base_reg(2) + 4) << 8);
            push_u32(exec_buf, dw1);
            push_u64(exec_buf, 0x7f);
            push_u64(exec_buf, 0);
            push_u64(exec_buf, 0);
        }
        // Terminate every TPC static yield group with a QMAN NOP carrying `switch_bit` (Static CQ -> ARC CQ)
        // matching real Gaudi 2 descriptors (unless testing a missing switch_bit).
        if !(opts.tpc_missing_switch_bit && tpc_act_count == 2) {
            push_u32(exec_buf, 0);
            push_u32(exec_buf, (QMAN_OP_NOP << 24) | QMAN_SWITCH_BIT);
        }
        let dsz = (exec_buf.len() as u32) - off;
        let w0 = ECB_CMD_STATIC_DESC_V2
            | (1 << 4)
            | ((cpu_idx & 0xFF) << 8)
            | ((dsz & 0x1FFF) << 16)
            | (1 << 29);
        push_u32(tpc_sbuf, w0);
        push_u32(tpc_sbuf, off);
    };
    if let Some(meta_pos) = tensors.iter().position(|&(n, _)| n == "L0_mme_meta") {
        let meta_bidx = (meta_pos as u32) + 1;
        let rtr_bidx = tensors
            .iter()
            .position(|&(n, _)| n == "mme_rtr_in")
            .map(|p| (p as u32) + 1)
            .unwrap_or(0);
        let pos_off = 0x100u32;
        let scnt_off = 0x200u32;
        let sexp_off = 0x280u32;
        let xs_off = 0x500u32;
        let as_off = 0x700u32;
        if opts.plan_stale_rtr_in || opts.plan_stale_rtr_out {
            // Preceding unrelated activation populates T2/T4 with non-router scratch addresses
            // so an elided T2/T4 write on mw_plan inherits a stale non-router base.
            emit_tpc_act(
                &mut exec_buf,
                &mut tpc_sbuf,
                &[(2, 0, 0x9000), (4, 0, 0x9400)],
                0x14000,
                CPU_INDEX_ALL,
                None,
                false,
                false,
            );
        }
        let plan_rtr_entries = |entries: &mut Vec<(usize, u32, u32)>| {
            if !opts.plan_stale_rtr_in {
                let (b, o) = if opts.plan_bad_rtr_in { (0, 0x90) } else { (rtr_bidx, 0) };
                entries.push((2, b, o));
            }
            if !opts.plan_stale_rtr_out {
                let (b, o) = if opts.plan_bad_rtr_out { (0, 0x90) } else { (rtr_bidx, 0) };
                entries.push((4, b, o));
            }
        };
        if opts.fp8_layout {
            let s12_bidx = tensors
                .iter()
                .position(|&(n, _)| n == "L0_EW12_scale")
                .map(|p| (p as u32) + 1)
                .unwrap_or(0);
            let s3_bidx = tensors
                .iter()
                .position(|&(n, _)| n == "L0_EW3_scale")
                .map(|p| (p as u32) + 1)
                .unwrap_or(0);
            // mw_plan_fp8: 7 tensors (T0..T6)
            let mut plan_entries = vec![
                (0, 0, 0x80),
                (1, meta_bidx, 0),
                (3, 0, pos_off),
                (5, 0, scnt_off),
                (6, 0, sexp_off),
            ];
            plan_rtr_entries(&mut plan_entries);
            emit_tpc_act(
                &mut exec_buf,
                &mut tpc_sbuf,
                &plan_entries,
                0x10000,
                CPU_INDEX_ALL,
                None,
                false,
                false,
            );
            // mw_gather_fp8: 4 tensors (T0..T3)
            emit_tpc_act(
                &mut exec_buf,
                &mut tpc_sbuf,
                &[
                    (0, 0, 0x40),
                    (1, 0, pos_off),
                    (2, 0, opts.tpc_xg2_off),
                    (3, 0, xs_off),
                ],
                0x11000,
                CPU_INDEX_ALL,
                None,
                false,
                false,
            );
            // mw_sw_fp8[wi]: 7 tensors (T0..T6)
            for (wi, &(gu_off, act_off)) in opts.tpc_waves.iter().enumerate() {
                let sc_wi = scnt_off + (wi as u32) * opts.tpc_wave_slots * 4;
                let se_wi = sexp_off
                    + (wi as u32) * opts.tpc_wave_slots * 4
                    + if opts.fp8_bad_sexp && wi == 0 { 4 } else { 0 };
                let xs_wi = xs_off
                    + (wi as u32) * opts.fp8_scale_wave_bytes
                    + if opts.fp8_bad_xs && wi == 0 { 4 } else { 0 };
                let as_wi = as_off
                    + (wi as u32) * opts.fp8_scale_wave_bytes
                    + if opts.fp8_bad_as && wi == 0 { 4 } else { 0 };
                let sw_s12_bidx = if opts.fp8_bad_s12 { s3_bidx } else { s12_bidx };
                let mut sw_entries: Vec<(usize, u32, u32)> = vec![
                    (0, 0, gu_off),
                    (2, 0, xs_wi),
                    (3, 0, sc_wi),
                    (4, 0, se_wi),
                    (5, 0, act_off),
                    (6, 0, as_wi),
                ];
                if !(opts.fp8_elide_w1_s12 && wi == 1) {
                    sw_entries.push((1, sw_s12_bidx, 0));
                }
                if opts.fp8_sw_extra_t7 && wi == 0 {
                    sw_entries.push((7, 0, 0x900));
                }
                emit_tpc_act(
                    &mut exec_buf,
                    &mut tpc_sbuf,
                    &sw_entries,
                    0x12000,
                    CPU_INDEX_ALL,
                    None,
                    false,
                    false,
                );
            }
            // mw_comb_fp8: 8 tensors (T0..T7)
            if opts.fp8_comb_elide_sr_t7 {
                // Populate T7 in an earlier unrelated activation so eliding T7 on mw_comb_fp8
                // still leaves T7 Resolved in the register shadow without a fresh write.
                emit_tpc_act(
                    &mut exec_buf,
                    &mut tpc_sbuf,
                    &[(7, 0, 0x55000)],
                    0x14000,
                    CPU_INDEX_ALL,
                    None,
                    false,
                    false,
                );
            }
            let comb_s3_bidx = if opts.fp8_bad_s3 { s12_bidx } else { s3_bidx };
            let mut comb_entries = vec![
                (0, 0, opts.tpc_yb2_off),
                (1, comb_s3_bidx, 0),
                (2, 0, as_off),
                (3, 0, pos_off),
                (5, 0, 0x300),
                (6, 0, 0x400),
            ];
            if !opts.fp8_comb_elide_sr_t7 {
                comb_entries.push((7, 0, 0x50000));
            }
            if !opts.fp8_stale_comb_rid {
                let rid_off = if opts.fp8_bad_comb_rid { 0x84 } else { 0x80 };
                comb_entries.push((4, 0, rid_off));
            }
            emit_tpc_act(
                &mut exec_buf,
                &mut tpc_sbuf,
                &comb_entries,
                0x13000,
                CPU_INDEX_ALL,
                None,
                false,
                false,
            );
        } else {
        // mw_plan: 6 tensors (T0..T5)
        let mut plan_entries = vec![
            (0, 0, 0x80),
            (1, meta_bidx, 0),
            (3, 0, pos_off),
            (5, 0, scnt_off),
        ];
        plan_rtr_entries(&mut plan_entries);
        emit_tpc_act(
            &mut exec_buf,
            &mut tpc_sbuf,
            &plan_entries,
            0x10000,
            CPU_INDEX_ALL,
            None,
            false,
            false,
        );
        // mw_gather: 3 tensors (T0..T2)
        let gather_kern_off = if opts.tpc_swap_gather_kernel {
            0x14000
        } else {
            0x11000
        };
        let gather_cpu = if opts.tpc_bad_cpu_ff {
            0xFF
        } else {
            CPU_INDEX_ALL
        };
        let mut gather_entries = vec![(1, 0, pos_off), (2, 0, opts.tpc_xg2_off)];
        if !opts.gather_elide_x_t0 {
            gather_entries.insert(0, (0, 0, 0x40));
        }
        emit_tpc_act(
            &mut exec_buf,
            &mut tpc_sbuf,
            &gather_entries,
            gather_kern_off,
            gather_cpu,
            opts.tpc_wreg32_clobber_xg2.then_some(2),
            opts.tpc_wreg_bulk_clobber_xg2,
            opts.tpc_partial_bulk_clobber_xg2_hi,
        );
        if opts.tpc_dup_gather {
            emit_tpc_act(
                &mut exec_buf,
                &mut tpc_sbuf,
                &[(0, 0, 0x40), (1, 0, pos_off), (2, 0, opts.tpc_xg2_off)],
                0x11000,
                CPU_INDEX_ALL,
                None,
                false,
                false,
            );
        }
        if opts.tpc_dup_gather_clobber_t0 {
            // Second mw_gather whose T0 is clobbered via WREG32 (Unresolved, not Untouched).
            emit_tpc_act(
                &mut exec_buf,
                &mut tpc_sbuf,
                &[(0, 0, 0x40), (1, 0, pos_off), (2, 0, opts.tpc_xg2_off)],
                0x11000,
                CPU_INDEX_ALL,
                Some(0),
                false,
                false,
            );
        }
        // mw_sw[wi]: 3 tensors (T0..T2)
        for (wi, &(gu_off, act_off)) in opts.tpc_waves.iter().enumerate() {
            let sc_wi = scnt_off + (wi as u32) * opts.tpc_wave_slots * 4;
            emit_tpc_act(
                &mut exec_buf,
                &mut tpc_sbuf,
                &[(0, 0, gu_off), (1, 0, sc_wi), (2, 0, act_off)],
                0x12000,
                CPU_INDEX_ALL,
                None,
                false,
                false,
            );
        }
        // mw_comb: 5 tensors (T0..T4)
        let mut bf16_comb_entries = vec![
            (0, 0, opts.tpc_yb2_off),
            (1, 0, pos_off),
            (2, 0, 0x300),
            (3, 0, 0x400),
        ];
        if !opts.bf16_comb_elide_sr_t4 {
            bf16_comb_entries.push((4, 0, 0x50000));
        }
        emit_tpc_act(
            &mut exec_buf,
            &mut tpc_sbuf,
            &bf16_comb_entries,
            0x13000,
            CPU_INDEX_ALL,
            None,
            false,
            false,
        );
        }
        if opts.tpc_unrelated_sram_bulk {
            // Unrelated SRAM-backed TPC kernel writing T2_LO via WREG32 and T2_HI+metadata
            // via WREG_BULK at 0xB680 (exact Gaudi 2 SRAM descriptor pattern).
            emit_tpc_act(
                &mut exec_buf,
                &mut tpc_sbuf,
                &[(0, 0, 0x60), (1, 0, 0x70)],
                0x14000,
                CPU_INDEX_ALL,
                Some(2),
                false,
                true,
            );
        }
        if opts.extra_gather_after_comb {
            // Stray trusted mw_gather after mw_comb (outside (pi, ci) search window).
            emit_tpc_act(
                &mut exec_buf,
                &mut tpc_sbuf,
                &[(0, 0, 0x40), (1, 0, pos_off), (2, 0, opts.tpc_xg2_off)],
                0x11000,
                CPU_INDEX_ALL,
                None,
                false,
                false,
            );
        }
    }
    if tpc_act_count > 0 && !opts.tpc_missing_static_switch_cq && !opts.tpc_early_static_switch_cq {
        // Terminal Static-CQ -> ARC-CQ handoff NOP (0x101) matching real Gaudi 2 static ECBs.
        push_u32(&mut tpc_sbuf, ECB_CMD_NOP | ECB_NOP_SWITCH_CQ);
    }
    let tpc_slen = tpc_sbuf.len() as u32;
    let tpc_hdr = ECB_CMD_LIST_SIZE | (tpc_slen << 8);
    tpc_sbuf[0..4].copy_from_slice(&tpc_hdr.to_le_bytes());
    let tpc_soff = if opts.tpc_multi_slice_soff {
        let half = tpc_sbuf.len() as u32;
        let dup = tpc_sbuf.clone();
        tpc_sbuf.extend_from_slice(&dup);
        half
    } else {
        0
    };
    let mut dyn_buf = vec![0u8; tpc_act_count * TPC_WD_CTXT_BYTES];
    for i in 0..tpc_act_count {
        if !(opts.tpc_missing_wd_ctxt_switch_bit && i == 1) {
            dyn_buf[i * TPC_WD_CTXT_BYTES + TPC_WD_CTXT_SWITCH_BYTE] = 1;
        }
    }
    let mme_dyn_base = dyn_buf.len();
    dyn_buf.resize(mme_dyn_base + act_specs.len() * MME_WD_CTXT_BYTES, 0);
    let mut dbuf = Vec::new();
    push_u32(&mut dbuf, 0);
    if opts.dyn_nop_cross_chunk {
        // Pad to offset 252, then emit an 8-byte NOP crossing the 256-byte chunk boundary.
        let pad_dw0 = ((252 - 4) / 4 - 1) as u32;
        push_u32(&mut dbuf, ECB_CMD_NOP | (pad_dw0 << 9));
        dbuf.resize(252, 0);
        push_u32(&mut dbuf, ECB_CMD_NOP | (1u32 << 9)); // 8 bytes -> ends at 260 > 256
        push_u32(&mut dbuf, 0);
    }
    let first_w12_idx = act_specs.iter().position(|&(b_sec, _, _)| {
        tensors
            .iter()
            .any(|&(name, sec)| sec == b_sec && name.ends_with("EW12_s0"))
    });
    for i in 0..act_specs.len() {
        let slot = (i % MME_WD_CTXT_SLOTS) as u32;
        let ctxt_off = mme_dyn_base + i * MME_WD_CTXT_BYTES;
        let is_w12_0 = first_w12_idx == Some(i);
        let (bm, tpc_delta): (u8, u16) = if opts.w12_edma_only_no_tpc_wait && is_w12_0 {
            (0x04, 0)
        } else if opts.w12_zero_tpc_sob_thr {
            (0x01, if i == 0 { 16 } else { 0 })
        } else {
            (0x01, if i == 0 { 32 } else { 1 })
        };
        let word0 = u32::from(bm) << 24;
        dyn_buf[ctxt_off + 4..ctxt_off + 8].copy_from_slice(&word0.to_le_bytes());
        dyn_buf[ctxt_off + 8..ctxt_off + 10].copy_from_slice(&tpc_delta.to_le_bytes());
        // Keep each 8-byte SCHED_DMA + 4-byte WD_FENCE_AND_EXE inside a 256-byte ECB chunk.
        let rem = ECB_CHUNK_BYTES - (dbuf.len() % ECB_CHUNK_BYTES);
        if rem < 12 && rem >= 4 {
            let pad_dw = (rem / 4 - 1) as u32;
            push_u32(&mut dbuf, ECB_CMD_NOP | (pad_dw << 9));
            dbuf.resize(dbuf.len() + rem - 4, 0);
        }
        let gc_off = slot * (MME_WD_CTXT_BYTES as u32);
        let dma_w0 = ECB_CMD_SCHED_DMA
            | (1 << 4)
            | (2 << 5)
            | ((MME_WD_CTXT_BYTES as u32) << 8)
            | (gc_off << 18);
        push_u32(&mut dbuf, dma_w0);
        push_u32(&mut dbuf, ctxt_off as u32);
        let mut wd = ECB_CMD_WD_FENCE_AND_EXE | (1 << 5) | (slot << 11);
        if opts.cond_wd && i == 0 {
            wd |= 1 << 25;
        }
        push_u32(&mut dbuf, wd);
    }
    let dlen = if opts.truncate_dyn_list_sz && dbuf.len() >= 8 {
        (dbuf.len() - 4) as u32
    } else {
        dbuf.len() as u32
    };
    let dhdr = ECB_CMD_LIST_SIZE | (dlen << 8);
    dbuf[0..4].copy_from_slice(&dhdr.to_le_bytes());
    let mut tpc_dbuf = Vec::new();
    if !opts.empty_tpc_dyn_ecb {
        push_u32(&mut tpc_dbuf, 0);
        if !opts.tpc_missing_init_switch_cq {
            // Initial ARC-CQ -> Static-CQ NOP switch (0x101) matching real Gaudi 2 recipes.
            push_u32(&mut tpc_dbuf, ECB_CMD_NOP | ECB_NOP_SWITCH_CQ);
        }
        if opts.tpc_bare_wd_no_dma {
            // Same WD count as static yield groups, but bare WDs with no SCHED_DMA context load.
            for i in 0..tpc_act_count {
                let slot = (i % TPC_WD_CTXT_SLOTS) as u32;
                push_u32(
                    &mut tpc_dbuf,
                    ECB_CMD_WD_FENCE_AND_EXE | (1 << 5) | (slot << 11),
                );
            }
        } else {
            // Realistic pipelined FIFO schedule: stage each 88B tpc_wd_ctxt_t via SCHED_DMA
            // into slot (i % 8), then execute matching WD_FENCE_AND_EXE (dma_comp=1, ctxt_id=slot).
            for i in 0..tpc_act_count {
                let slot = (i % TPC_WD_CTXT_SLOTS) as u32;
                let gc_off = slot * (TPC_WD_CTXT_BYTES as u32);
                let dma_w0 = ECB_CMD_SCHED_DMA
                    | (1 << 4) // yield
                    | (2 << 5) // addr_index = 2 (dynamic_blobs_buffer)
                    | ((TPC_WD_CTXT_BYTES as u32) << 8)
                    | (gc_off << 18);
                let dma_w1 = (i * TPC_WD_CTXT_BYTES) as u32;
                push_u32(&mut tpc_dbuf, dma_w0);
                push_u32(&mut tpc_dbuf, dma_w1);
                let wd_slot = if opts.tpc_wrong_wd_slot_fifo && i == 1 {
                    (slot + 1) % (TPC_WD_CTXT_SLOTS as u32)
                } else {
                    slot
                };
                let wd_w0 = ECB_CMD_WD_FENCE_AND_EXE | (1 << 5) | (wd_slot << 11);
                push_u32(&mut tpc_dbuf, wd_w0);
            }
        }
        let tpc_dlen = tpc_dbuf.len() as u32;
        let tpc_dhdr = ECB_CMD_LIST_SIZE | (tpc_dlen << 8);
        tpc_dbuf[0..4].copy_from_slice(&tpc_dhdr.to_le_bytes());
    }

    let mut out = Vec::new();
    push_u32(&mut out, 2);
    push_u32(&mut out, 26);
    push_u64(&mut out, exec_buf.len() as u64);
    out.extend_from_slice(&exec_buf);
    push_u64(&mut out, patch_buf.len() as u64);
    out.extend_from_slice(&patch_buf);
    push_u64(&mut out, dyn_buf.len() as u64);
    out.extend_from_slice(&dyn_buf);
    push_u8(&mut out, 0);

    let n_blobs = if opts.reload_a_base_slot1 { 2u64 } else { 1u64 };
    push_u64(&mut out, n_blobs);
    push_u8(&mut out, 1);
    push_u32(&mut out, patch_blob0_sz);
    push_u64(&mut out, 0);
    if opts.reload_a_base_slot1 {
        push_u8(&mut out, 1);
        push_u32(&mut out, patch_blob1_sz);
        push_u64(&mut out, u64::from(patch_blob1_off));
    }

    push_u32(&mut out, 0);
    push_u32(&mut out, 0);
    push_u32(&mut out, 0);

    // Two arc_jobs: TPC (0) and MME (1)
    push_u32(&mut out, 2);
    push_u8(&mut out, ARC_ENGINE_TPC);
    push_u32(&mut out, 0);
    push_u32(&mut out, tpc_sbuf.len() as u32);
    push_u32(&mut out, tpc_soff);
    out.extend_from_slice(&tpc_sbuf);
    push_u32(&mut out, tpc_dbuf.len() as u32);
    push_u32(&mut out, 0);
    out.extend_from_slice(&tpc_dbuf);

    push_u8(&mut out, ARC_ENGINE_MME);
    push_u32(&mut out, 0);
    push_u32(&mut out, sbuf.len() as u32);
    push_u32(&mut out, soff);
    out.extend_from_slice(&sbuf);
    push_u32(&mut out, dbuf.len() as u32);
    push_u32(&mut out, 0);
    out.extend_from_slice(&dbuf);

    push_u32(&mut out, tensors.len() as u32);
    for &(name, sidx) in tensors {
        let mut nb = name.as_bytes().to_vec();
        nb.push(0);
        push_u32(&mut out, nb.len() as u32);
        out.extend_from_slice(&nb);
        push_u16(&mut out, sidx);
        let off_in_sec = if opts.sentinel_nonzero_off_in_sec && name == "L0_EW12_s0" {
            0x2000u64
        } else {
            0u64
        };
        push_u64(&mut out, off_in_sec);
        push_u64(&mut out, 1024);
        out.resize(out.len() + PERSIST_TENSOR_MIDDLE_BYTES, 0);
        push_u32(&mut out, 0);
        push_u64(&mut out, 0);
    }

    push_u32(&mut out, 0); // h2di_nr
    push_u64(&mut out, 0); // pv_nr

    // Program data blobs for the 4 trusted Wave MME kernels + 1 untrusted other kernel.
    let mut pdb_buf = Vec::new();
    let pdb_specs: [(&[u8], u64); 5] = [
        (TEST_BLOB_PLAN, 0x10000),
        (TEST_BLOB_GATHER, 0x11000),
        (TEST_BLOB_SW, 0x12000),
        (TEST_BLOB_COMB, 0x13000),
        (TEST_BLOB_OTHER, 0x14000),
    ];
    let mut pdb_meta: Vec<(u64, u64, u64, u16)> = Vec::new();
    for &(bytes, off_in_sec) in &pdb_specs {
        let off_in_buf = pdb_buf.len() as u64;
        pdb_buf.extend_from_slice(bytes);
        pdb_meta.push((bytes.len() as u64, off_in_buf, off_in_sec, 0));
    }
    push_u64(&mut out, pdb_buf.len() as u64);
    out.extend_from_slice(&pdb_buf);
    push_u32(&mut out, 0); // cs_nr
    push_u32(&mut out, pdb_meta.len() as u32);
    for (sz, off_in_buf, off_in_sec, sidx) in pdb_meta {
        push_u64(&mut out, sz);
        push_u64(&mut out, off_in_buf);
        push_u64(&mut out, off_in_sec);
        push_u16(&mut out, sidx);
    }

    push_u32(&mut out, pp_entries.len() as u32);
    push_u32(&mut out, 0);
    for (ptype, bi, dw, sidx, eaddr) in pp_entries {
        push_u8(&mut out, ptype);
        push_u32(&mut out, bi);
        push_u32(&mut out, dw);
        push_u64(&mut out, eaddr);
        push_u16(&mut out, sidx);
        push_u32(&mut out, 0);
    }
    out
}

#[test]
fn parses_multi_wave_recipe_and_extracts_exact_rtr_off_dual_engine() {
    let tensors = [
        ("L0_W_qkvz", 10),
        ("L0_EW12_s0", 11),
        ("L0_EW3_s0", 12),
        ("L0_mme_meta", 20),
        ("mme_rtr_in", 23),
    ];
    let acts = [
        (10, 0x0, 0x0),
        (10, 0x0, 0x0),
        // Wave 0: W12 (A stride 0x1000, C stride 0x800) then W3 (A stride 0x400, C stride 0x1000)
        (11, 0x1000, 0x20000),
        (11, 0x2000, 0x20800),
        (12, 0x8000, 0x40000),
        (12, 0x8400, 0x41000),
        // Wave 1: W12 (A stride 0x1000, C stride 0x800) then W3 (A stride 0x400, C stride 0x1000)
        (11, 0x3000, 0x21000),
        (11, 0x4000, 0x21800),
        (12, 0x8800, 0x42000),
        (12, 0x8C00, 0x43000),
        (10, 0x0, 0x0),
    ];
    let raw = synth_recipe(
        &tensors,
        &acts,
        &SynthOpts {
            tpc_waves: vec![(0x20000, 0x8000), (0x21000, 0x8800)],
            tpc_unrelated_sram_bulk: true,
            ..Default::default()
        },
    );
    let exp = [WaveLayerExpectation {
        meta_tensor: "L0_mme_meta".into(),
        rtr_tensor: "mme_rtr_in".into(),
        w12_tensor: "L0_EW12_s0".into(),
        w3_tensor: "L0_EW3_s0".into(),
        n_waves: 2,
        wave_slots: 2,
        w12_a_stride: 0x1000,
        w12_c_stride: 0x800,
        w3_a_stride: 0x400,
        w3_c_stride: 0x1000,
        fp8_scales: None,
    }];
    let kernels = test_kernels();
    let map =
        parse_and_extract_wave_map(&raw, &exp, &kernels).expect("valid dual-engine wave recipe");
    assert_eq!(map.total_mme_acts, 11);
    assert_eq!(map.layers.len(), 1);
    assert_eq!(
        map.layers[0],
        LayerWavePos {
            rtr_off: 2,
            wave_stride: 4,
            wave_slots: 2,
            n_waves: 2,
            a12: 1,
            a3: 1,
        }
    );
}

#[test]
fn rejects_interleaved_sliced_missing_a_wrong_stride_and_packet_hazards() {
    let tensors = [
        ("L0_W_qkvz", 10),
        ("L0_EW12_s0", 11),
        ("L0_EW3_s0", 12),
        ("L0_mme_meta", 20),
        ("mme_rtr_in", 23),
    ];
    let valid_acts = [
        (10, 0x0, 0x0),
        (11, 0x1000, 0x20000),
        (11, 0x2000, 0x20800),
        (12, 0x8000, 0x40000),
        (12, 0x8400, 0x41000),
    ];
    let kernels = test_kernels();
    let exp = [WaveLayerExpectation {
        meta_tensor: "L0_mme_meta".into(),
        rtr_tensor: "mme_rtr_in".into(),
        w12_tensor: "L0_EW12_s0".into(),
        w3_tensor: "L0_EW3_s0".into(),
        n_waves: 1,
        wave_slots: 2,
        w12_a_stride: 0x1000,
        w12_c_stride: 0x800,
        w3_a_stride: 0x400,
        w3_c_stride: 0x1000,
        fp8_scales: None,
    }];

    // Interleaved dense GEMM
    let bad_interleaved = synth_recipe(
        &tensors,
        &[
            (11, 0x1000, 0x20000),
            (10, 0, 0),
            (11, 0x2000, 0x20800),
            (12, 0x8000, 0x40000),
            (12, 0x8400, 0x41000),
        ],
        &SynthOpts::default(),
    );
    assert!(parse_and_extract_wave_map(&bad_interleaved, &exp, &kernels).is_err());

    // Reordered / wrong operand-A stride
    let bad_stride = synth_recipe(
        &tensors,
        &[
            (10, 0, 0),
            (11, 0x2000, 0x20000),
            (11, 0x1000, 0x20800),
            (12, 0x8000, 0x40000),
            (12, 0x8400, 0x41000),
        ],
        &SynthOpts::default(),
    );
    assert!(parse_and_extract_wave_map(&bad_stride, &exp, &kernels).is_err());

    // Missing operand-A addresses
    let missing_a = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            omit_a: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&missing_a, &exp, &kernels).is_err());

    // Base-register switch mid-wave
    let base_switch = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            switch_a_base_slot1: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&base_switch, &exp, &kernels).is_err());

    // Conditional WD_FENCE_AND_EXE
    let cond_wd = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            cond_wd: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&cond_wd, &exp, &kernels).is_err());

    // Predicated WREG64_SHORT
    let pred_b = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            pred_b: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&pred_b, &exp, &kernels).is_err());

    // Partial dw_enable on WREG64_LONG
    let partial_long = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            bad_wreg64_long: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&partial_long, &exp, &kernels).is_err());

    // Non-zero operand-B offset (sliced sentinel weight)
    let sliced_b = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            b_nonzero_off: 4096,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&sliced_b, &exp, &kernels).is_err());

    // Engine 0 vs Engine 1 operand-B mismatch
    let eng_mismatch = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            eng1_mismatch_sec: Some(12),
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&eng_mismatch, &exp, &kernels).is_err());

    // Engine 0 vs Engine 1 operand-A mismatch
    let eng_a_mismatch = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            eng1_mismatch_a_off: Some(0x9000),
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&eng_a_mismatch, &exp, &kernels).is_err());

    // Mid-wave reload of CP_BASE_REGS_CACHE[0] changing effective operand-A address
    let reload_a = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            reload_a_base_slot1: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&reload_a, &exp, &kernels).is_err());

    // Conditional STATIC_DESC_V2 (bit 6 set)
    let cond_static = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            cond_static: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&cond_static, &exp, &kernels).is_err());

    // Invalid cpu_idx 0xFF (broadcast is 0xFE per Gaudi 2 spec)
    let bad_cpu_ff = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            invalid_cpu_ff: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&bad_cpu_ff, &exp, &kernels).is_err());

    // Swapped cross-wave W12 order (wave 1 before wave 0)
    let exp2 = [WaveLayerExpectation {
        meta_tensor: "L0_mme_meta".into(),
        rtr_tensor: "mme_rtr_in".into(),
        w12_tensor: "L0_EW12_s0".into(),
        w3_tensor: "L0_EW3_s0".into(),
        n_waves: 2,
        wave_slots: 2,
        w12_a_stride: 0x1000,
        w12_c_stride: 0x800,
        w3_a_stride: 0x400,
        w3_c_stride: 0x1000,
        fp8_scales: None,
    }];
    let swapped_waves = synth_recipe(
        &tensors,
        &[
            (10, 0x0, 0x0),
            // Wave 1 addresses placed first
            (11, 0x3000, 0x21000),
            (11, 0x4000, 0x21800),
            (12, 0x8000, 0x42000),
            (12, 0x8400, 0x43000),
            // Wave 0 addresses placed second
            (11, 0x1000, 0x20000),
            (11, 0x2000, 0x20800),
            (12, 0x8800, 0x40000),
            (12, 0x8C00, 0x41000),
        ],
        &SynthOpts {
            tpc_waves: vec![(0x20000, 0x8000), (0x21000, 0x8800)],
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&swapped_waves, &exp2, &kernels).is_err());

    // Swapped cross-wave W3 output (`Yb2`) order even if W12 is ordered
    let swapped_w3_out = synth_recipe(
        &tensors,
        &[
            (10, 0x0, 0x0),
            (11, 0x1000, 0x20000),
            (11, 0x2000, 0x20800),
            (12, 0x8000, 0x42000),
            (12, 0x8400, 0x43000),
            (11, 0x3000, 0x21000),
            (11, 0x4000, 0x21800),
            (12, 0x8800, 0x40000),
            (12, 0x8C00, 0x41000),
        ],
        &SynthOpts {
            tpc_waves: vec![(0x20000, 0x8000), (0x21000, 0x8800)],
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&swapped_w3_out, &exp2, &kernels).is_err());

    // Engine 0 vs Engine 1 W12 output (`GU_wi`) operand-C mismatch
    let eng_w12_c_mismatch = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            eng1_mismatch_c_off: Some(0x28000),
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&eng_w12_c_mismatch, &exp, &kernels).is_err());

    // Dynamic ECB LIST_SIZE shorter than trailing WD commands (causes dyn/static mismatch)
    let trunc_list_sz = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            truncate_dyn_list_sz: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&trunc_list_sz, &exp, &kernels).is_err());

    // Dynamic ECB NOP crossing 256-byte firmware refill boundary
    let dyn_chunk_cross = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            dyn_nop_cross_chunk: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&dyn_chunk_cross, &exp, &kernels).is_err());

    // Static ECB 8-byte STATIC_DESC_V2 crossing 256-byte firmware refill boundary
    let static_chunk_cross = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            static_cmd_cross_chunk: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&static_chunk_cross, &exp, &kernels).is_err());

    // Common dual-engine shift on W12 input (`xg2` anchor mismatch with mw_gather)
    let shift_xg2 = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_xg2_off: 0x1800,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&shift_xg2, &exp, &kernels).is_err());

    // Common dual-engine shift on W12 output (`GU` anchor mismatch with mw_sw)
    let shift_gu = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_waves: vec![(0x20400, 0x8000)],
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&shift_gu, &exp, &kernels).is_err());

    // Common dual-engine shift on W3 input (`ACT` anchor mismatch with mw_sw)
    let shift_act = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_waves: vec![(0x20000, 0x8200)],
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&shift_act, &exp, &kernels).is_err());

    // Common dual-engine shift on W3 output (`Yb2` anchor mismatch with mw_comb)
    let shift_yb2 = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_yb2_off: 0x40800,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&shift_yb2, &exp, &kernels).is_err());

    // Later WREG32 clobbering TPC T2 (xg2) base address must invalidate anchor
    let wreg32_clobber = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_wreg32_clobber_xg2: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&wreg32_clobber, &exp, &kernels).is_err());

    // Later WREG_BULK clobbering TPC T2 (xg2) base address must invalidate anchor
    let bulk_clobber = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_wreg_bulk_clobber_xg2: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&bulk_clobber, &exp, &kernels).is_err());

    // Ambiguous duplicate mw_gather in layer window must be rejected
    let dup_gather = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_dup_gather: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&dup_gather, &exp, &kernels).is_err());

    // Second mw_gather with T0 clobbered (Unresolved, not Untouched) must not be hidden
    let dup_gather_clobber_t0 = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_dup_gather_clobber_t0: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&dup_gather_clobber_t0, &exp, &kernels).is_err());

    // Partial low-only patch point (PP_TYPE_LOW without matching PP_TYPE_HIGH) must not resolve
    let partial_low_patch = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_partial_low_patch: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&partial_low_patch, &exp, &kernels).is_err());

    // TPC STATIC_DESC_V2 with cpu_index 0xFF (non-broadcast) must be rejected
    let tpc_bad_cpu = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_bad_cpu_ff: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&tpc_bad_cpu, &exp, &kernels).is_err());

    // Multi-slice TPC static ECB (soff != 0 && soff != len) must be rejected
    let tpc_multi_slice = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_multi_slice_soff: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&tpc_multi_slice, &exp, &kernels).is_err());

    // Distinct but untrusted KERNEL_BASE_ADDRESS program blob on mw_gather must be rejected
    let swap_gather_kern = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_swap_gather_kernel: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&swap_gather_kern, &exp, &kernels).is_err());

    // Partial WREG_BULK starting at T2_BASE_ADDR_HIGH (0xB680) on mw_gather must fail closed
    let partial_hi_clobber = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_partial_bulk_clobber_xg2_hi: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&partial_hi_clobber, &exp, &kernels).is_err());

    // Conflicting patch point targeting same DWORD as sentinel must clear operand-B binding
    let conflict_pp = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            conflicting_patch_point: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&conflict_pp, &exp, &kernels).is_err());

    // Shifted PP_TYPE_FULL starting one DWORD earlier must invalidate overlapping slot
    let prev_dw_full = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            overlap_prev_dword_full_patch: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&prev_dw_full, &exp, &kernels).is_err());

    // Stray trusted mw_gather placed after mw_comb must fail global trusted-kernel count check
    let stray_gather = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            extra_gather_after_comb: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&stray_gather, &exp, &kernels).is_err());

    // Empty TPC dynamic ECB must fail static/dynamic WD_FENCE_AND_EXE correlation
    let empty_tpc_dyn = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            empty_tpc_dyn_ecb: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&empty_tpc_dyn, &exp, &kernels).is_err());

    // Same-count bare WD_FENCE_AND_EXE without paired SCHED_DMA must be rejected
    let bare_wd = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_bare_wd_no_dma: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&bare_wd, &exp, &kernels).is_err());

    // Same-count SCHED_DMA + WD_FENCE_AND_EXE with mismatched FIFO slot must be rejected
    let wrong_slot = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_wrong_wd_slot_fifo: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&wrong_slot, &exp, &kernels).is_err());

    // Same-count TPC schedule missing Static-CQ->ARC-CQ switch_bit must be rejected
    let no_switch = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_missing_switch_bit: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&no_switch, &exp, &kernels).is_err());

    // Same-count TPC schedule missing initial dynamic ECB NOP switch_cq must be rejected
    let no_init_sw = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_missing_init_switch_cq: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&no_init_sw, &exp, &kernels).is_err());

    // Same-count TPC schedule clearing tpc_wd_ctxt_t::switch_bit must be rejected
    let no_wd_sw = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_missing_wd_ctxt_switch_bit: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&no_wd_sw, &exp, &kernels).is_err());

    // Same-count TPC schedule with premature static ECB NOP switch_cq before first group
    let early_static_sw = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_early_static_switch_cq: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&early_static_sw, &exp, &kernels).is_err());

    // Same-count TPC schedule missing terminal static ECB NOP switch_cq
    let missing_static_sw = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            tpc_missing_static_switch_cq: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&missing_static_sw, &exp, &kernels).is_err());

    // Sentinel tensor starting at non-zero off_in_sec must not match a patch to section offset 0
    let nonzero_sentinel_off = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            sentinel_nonzero_off_in_sec: true,
            ..Default::default()
        },
    );
    assert!(parse_and_extract_wave_map(&nonzero_sentinel_off, &exp, &kernels).is_err());

    // Planner rtr_in / rtr_out wrong writes, stale inherited non-router bases, and elided
    // unanchored slots (BF16 mw_comb T4 inheriting mw_plan's live rtr_out, mw_gather T0) must fail
    for mutate in [
        |o: &mut SynthOpts| o.plan_bad_rtr_in = true,
        |o: &mut SynthOpts| o.plan_bad_rtr_out = true,
        |o: &mut SynthOpts| o.plan_stale_rtr_in = true,
        |o: &mut SynthOpts| o.plan_stale_rtr_out = true,
        |o: &mut SynthOpts| o.bf16_comb_elide_sr_t4 = true,
        |o: &mut SynthOpts| o.gather_elide_x_t0 = true,
    ] {
        let mut o = SynthOpts::default();
        mutate(&mut o);
        let bad = synth_recipe(&tensors, &valid_acts, &o);
        assert!(parse_and_extract_wave_map(&bad, &exp, &kernels).is_err());
    }
}

#[test]
fn extracts_fp8_multi_wave_and_rejects_scale_mismatches() {
    let tensors = [
        ("L0_W_qkvz", 10),
        ("L0_EW12_s0", 11),
        ("L0_EW3_s0", 12),
        ("L0_mme_meta", 20),
        ("L0_EW12_scale", 21),
        ("L0_EW3_scale", 22),
        ("mme_rtr_in", 23),
    ];
    // 2 dense + 2 waves x (2 W12 + 2 W3) + 1 trailing dense; FP8 inputs (half BF16 stride), BF16 outputs.
    let acts = [
        (10, 0x0, 0x0),
        (10, 0x0, 0x0),
        // Wave 0: W12 (A=0x1000..0x1800, C=0x20000..0x20800), W3 (A=0x8000..0x8200, C=0x40000..0x41000)
        (11, 0x1000, 0x20000),
        (11, 0x1800, 0x20800),
        (12, 0x8000, 0x40000),
        (12, 0x8200, 0x41000),
        // Wave 1: W12 (A=0x2000..0x2800, C=0x21000..0x21800), W3 (A=0x8400..0x8600, C=0x42000..0x43000)
        (11, 0x2000, 0x21000),
        (11, 0x2800, 0x21800),
        (12, 0x8400, 0x42000),
        (12, 0x8600, 0x43000),
        (10, 0x0, 0x0),
    ];
    let mut kernels = test_kernels();
    kernels.layout = WaveTpcLayout::Fp8;
    let exp = [WaveLayerExpectation {
        meta_tensor: "L0_mme_meta".into(),
        rtr_tensor: "mme_rtr_in".into(),
        w12_tensor: "L0_EW12_s0".into(),
        w3_tensor: "L0_EW3_s0".into(),
        n_waves: 2,
        wave_slots: 2,
        w12_a_stride: 0x800,
        w12_c_stride: 0x800,
        w3_a_stride: 0x200,
        w3_c_stride: 0x1000,
        fp8_scales: Some(WaveFp8ScaleExpectation {
            s12_tensor: "L0_EW12_scale".into(),
            s3_tensor: "L0_EW3_scale".into(),
            scale_wave_bytes: 0x40,
        }),
    }];
    let base_opts = || SynthOpts {
        fp8_layout: true,
        fp8_scale_wave_bytes: 0x40,
        tpc_waves: vec![(0x20000, 0x8000), (0x21000, 0x8400)],
        tpc_wave_slots: 2,
        tpc_unrelated_sram_bulk: true,
        ..Default::default()
    };
    let raw_ok = synth_recipe(&tensors, &acts, &base_opts());
    let map = parse_and_extract_wave_map(&raw_ok, &exp, &kernels)
        .expect("valid FP8 dual-engine multi-wave recipe");
    assert_eq!(map.total_mme_acts, 11);
    assert_eq!(
        map.layers[0],
        LayerWavePos {
            rtr_off: 2,
            wave_stride: 4,
            wave_slots: 2,
            n_waves: 2,
            a12: 1,
            a3: 1,
        }
    );

    // BF16 layout must reject FP8 recipe (wrong arities)
    let bf16_kernels = test_kernels();
    assert!(parse_and_extract_wave_map(&raw_ok, &exp, &bf16_kernels).is_err());
    // Missing fp8_scales under WaveTpcLayout::Fp8 must fail
    let mut exp_no_sc = exp.clone();
    exp_no_sc[0].fp8_scales = None;
    assert!(parse_and_extract_wave_map(&raw_ok, &exp_no_sc, &kernels).is_err());

    // Elided unchanged T1 (s12) on wave 1 (Gaudi 2 DescriptorShadow persistence) must succeed
    let mut o_elide = base_opts();
    o_elide.fp8_elide_w1_s12 = true;
    let raw_elide = synth_recipe(&tensors, &acts, &o_elide);
    assert!(parse_and_extract_wave_map(&raw_elide, &exp, &kernels).is_ok());

    // Swapped s12/s3, shifted sexp/x_scale/a_scale, extra T7 write, wrong or stale-inherited
    // combine rid T4, and wrong or stale-inherited planner rtr_in/rtr_out must all fail
    for mutate in [
        |o: &mut SynthOpts| o.fp8_bad_s12 = true,
        |o: &mut SynthOpts| o.fp8_bad_s3 = true,
        |o: &mut SynthOpts| o.fp8_bad_sexp = true,
        |o: &mut SynthOpts| o.fp8_bad_xs = true,
        |o: &mut SynthOpts| o.fp8_bad_as = true,
        |o: &mut SynthOpts| o.fp8_sw_extra_t7 = true,
        |o: &mut SynthOpts| o.fp8_bad_comb_rid = true,
        |o: &mut SynthOpts| o.fp8_stale_comb_rid = true,
        |o: &mut SynthOpts| o.plan_bad_rtr_in = true,
        |o: &mut SynthOpts| o.plan_bad_rtr_out = true,
        |o: &mut SynthOpts| o.plan_stale_rtr_in = true,
        |o: &mut SynthOpts| o.plan_stale_rtr_out = true,
        |o: &mut SynthOpts| o.fp8_comb_elide_sr_t7 = true,
    ] {
        let mut o = base_opts();
        mutate(&mut o);
        let bad = synth_recipe(&tensors, &acts, &o);
        assert!(parse_and_extract_wave_map(&bad, &exp, &kernels).is_err());
    }
}

#[test]
fn verify_wave_w12_sram_ring_enforces_bounds_uniqueness_and_single_wrap() {
    let stride = 0x4_0000u64; // 256 KiB (`T=2048, C=128, H=2048` FP8)
    let raw = |a: u64| Some((OperandASpace::Raw, a));

    // 1. Contiguous SRAM wave passes.
    let contig: Vec<_> = (0..4).map(|i| raw(GAUDI2_SRAM_BASE + 0x10_0000 + i * stride)).collect();
    verify_wave_w12_sram_ring(&contig, &contig, 0, 0, 0, 4, stride).unwrap();

    // 2. Single ring-buffer wrap inside `[GAUDI2_SRAM_BASE, GAUDI2_SRAM_END)` passes.
    let wrap1 = vec![
        raw(GAUDI2_SRAM_END - 2 * stride),
        raw(GAUDI2_SRAM_END - stride),
        raw(GAUDI2_SRAM_BASE + 0x8_0000),
        raw(GAUDI2_SRAM_BASE + 0x8_0000 + stride),
    ];
    verify_wave_w12_sram_ring(&wrap1, &wrap1, 0, 1, 0, 4, stride).unwrap();

    // 3. Two wraps in one wave must fail.
    let wrap2 = vec![
        raw(GAUDI2_SRAM_END - stride),
        raw(GAUDI2_SRAM_BASE + 2 * stride),
        raw(GAUDI2_SRAM_BASE),
        raw(GAUDI2_SRAM_BASE + stride),
    ];
    assert!(verify_wave_w12_sram_ring(&wrap2, &wrap2, 0, 1, 0, 4, stride).is_err());

    // 4. Non-SRAM raw address (`0x99900`) and SRAM end overrun must fail.
    let non_sram = vec![raw(0x9_9900), raw(0x9_9900 + stride)];
    assert!(verify_wave_w12_sram_ring(&non_sram, &non_sram, 0, 0, 0, 2, stride).is_err());
    let overrun = vec![raw(GAUDI2_SRAM_END - stride + 1)];
    assert!(verify_wave_w12_sram_ring(&overrun, &overrun, 0, 0, 0, 1, stride).is_err());

    // 5. Duplicate SRAM address and eng0 != eng1 mismatch must fail.
    let dup = vec![raw(GAUDI2_SRAM_BASE), raw(GAUDI2_SRAM_BASE)];
    assert!(verify_wave_w12_sram_ring(&dup, &dup, 0, 0, 0, 2, stride).is_err());
    let mut eng1_diff = contig.clone();
    eng1_diff[1] = raw(GAUDI2_SRAM_BASE + 0x20_0000);
    assert!(verify_wave_w12_sram_ring(&contig, &eng1_diff, 0, 0, 0, 4, stride).is_err());

    // 6. Mixed HBM Section / Raw SRAM mid-wave must fail.
    let mixed = vec![raw(GAUDI2_SRAM_BASE), Some((OperandASpace::Section(0), 0x1000))];
    assert!(verify_wave_w12_sram_ring(&mixed, &mixed, 0, 0, 0, 2, stride).is_err());
}

#[test]
fn mme_wreg64_long_accepts_base_relative_rel1_and_rejects_absolute_rel0() {
    let mut sbuf = Vec::new();
    let mut exec = Vec::new();
    let mut patch = Vec::new();
    // Base cache slot 0 -> Section(5) offset 0x0 via patched WREG_BULK in patch_buf.
    let pp_off = patch.len() + 8;
    push_u32(&mut patch, 1); // cnt=1
    push_u32(&mut patch, (QMAN_OP_WREG_BULK << 24) | (CP_BASE_REGS_CACHE_BASE << 8));
    push_u64(&mut patch, 0);
    let mut pp_by_byte = HashMap::new();
    pp_by_byte.insert(pp_off, PatchSlot::FullLo(5, 0));
    pp_by_byte.insert(pp_off + 4, PatchSlot::FullHi);
    let mut sec_to_tensor = HashMap::new();
    sec_to_tensor.insert(5u16, Some(("W_ws".to_string(), 0u64)));

    // Emit WREG64_LONG(rel=1, dw_enable=3) with >2 GiB offset 0x8e48_4000 to ARCH_BASE_ADDR_A.
    let off64 = 0x8e48_4000u64;
    emit_wreg64_long(&mut exec, 0, MME_DREG_BASE_ADDR_A, off64, 3, 1, 0);
    // Build minimal static ECB: LIST_SIZE + patch desc + exec desc (yield) + NOP switch_cq.
    let list_size_pos = sbuf.len();
    push_u32(&mut sbuf, 0);
    // STATIC_DESC_V2: addr_idx=0 (patch), cpu=0xFE, yld=0
    push_u32(&mut sbuf, ECB_CMD_STATIC_DESC_V2 | (CPU_INDEX_ALL << 8) | ((patch.len() as u32) << 16));
    push_u32(&mut sbuf, 0);
    // STATIC_DESC_V2: addr_idx=1 (exec), cpu=0xFE, yld=1
    push_u32(
        &mut sbuf,
        ECB_CMD_STATIC_DESC_V2 | (1 << 4) | (CPU_INDEX_ALL << 8) | ((exec.len() as u32) << 16) | (1 << 29),
    );
    push_u32(&mut sbuf, 0);
    // Terminal NOP switch_cq
    push_u32(&mut sbuf, ECB_CMD_NOP | ECB_NOP_SWITCH_CQ);
    let total_len = sbuf.len() as u32;
    sbuf[list_size_pos..list_size_pos + 4].copy_from_slice(&(total_len << 8).to_le_bytes());

    let (_b, a, _c) =
        decode_static_operands(&sbuf, 0, &patch, &exec, &sec_to_tensor, &pp_by_byte, None)
            .expect("WREG64_LONG rel=1 must decode");
    assert_eq!(a, vec![Some((OperandASpace::Section(5), off64))]);

    // Flip rel from 1 to 0 (absolute): must fail closed.
    let mut exec_rel0 = Vec::new();
    emit_wreg64_long(&mut exec_rel0, 0, MME_DREG_BASE_ADDR_A, off64, 3, 0, 0);
    assert!(
        decode_static_operands(&sbuf, 0, &patch, &exec_rel0, &sec_to_tensor, &pp_by_byte, None)
            .is_err(),
        "WREG64_LONG rel=0 must fail closed"
    );
}

#[test]
fn rejects_w12_wave0_missing_direct_tpc_sob_wait_or_zero_threshold() {
    let tensors = [
        ("L0_dense", 10u16),
        ("L0_EW12_s0", 11u16),
        ("L0_EW3_s0", 12u16),
        ("L0_mme_meta", 13u16),
        ("mme_rtr_in", 14u16),
    ];
    let valid_acts = [
        (10u16, 0u32, 0u32),
        (11, 0x1000, 0x20000),
        (11, 0x2000, 0x20800),
        (12, 0x8000, 0x40000),
        (12, 0x8400, 0x41000),
    ];
    let exp = [WaveLayerExpectation {
        meta_tensor: "L0_mme_meta".into(),
        rtr_tensor: "mme_rtr_in".into(),
        w12_tensor: "L0_EW12_s0".into(),
        w3_tensor: "L0_EW3_s0".into(),
        n_waves: 1,
        wave_slots: 2,
        w12_a_stride: 0x1000,
        w12_c_stride: 0x800,
        w3_a_stride: 0x400,
        w3_c_stride: 0x1000,
        fp8_scales: None,
    }];
    let kernels = test_kernels();

    // Baseline with direct TPC SOB wait (`bm = 0x01`, `thr >= 32`) passes.
    let ok_bytes = synth_recipe(&tensors, &valid_acts, &SynthOpts::default());
    assert!(parse_and_extract_wave_map(&ok_bytes, &exp, &kernels).is_ok());

    // EDMA-only wait (`bm = 0x04`, `tpc = 0`) on Wave 0 W12[0] must fail closed.
    let edma_only = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            w12_edma_only_no_tpc_wait: true,
            ..Default::default()
        },
    );
    let err = parse_and_extract_wave_map(&edma_only, &exp, &kernels)
        .expect_err("EDMA-only W12[0] without TPC SOB wait must fail closed");
    assert!(err.contains("missing direct virtual TPC SOB wait"), "{err}");

    // TPC wait bit set (`bm = 0x01`) but `virt_tpc < 32` (`tpc_thr == 0`) must fail closed.
    let zero_thr = synth_recipe(
        &tensors,
        &valid_acts,
        &SynthOpts {
            w12_zero_tpc_sob_thr: true,
            ..Default::default()
        },
    );
    let err = parse_and_extract_wave_map(&zero_thr, &exp, &kernels)
        .expect_err("zero tpc_thr on W12[0] must fail closed");
    assert!(err.contains("tpc_thr=0"), "{err}");
}
