//! TPC broadcast static ECB tensor/kernel decoding and dynamic ECB schedule validation.

use std::collections::{HashMap, VecDeque};

use super::mme_decode::{advance_ecb_in_chunk, parse_ecb_list_limit, touches_base_cache, touches_reg64};
use super::*;

/// Walks `arc_jobs[TPC]`'s broadcast static ECB (honoring `LIST_SIZE`, 256-byte chunk boundaries,
/// and `cpu_index == CPU_INDEX_ALL`) and decodes the resolved `(sec_idx, addr)` of
/// `TENSOR_0..TENSOR_5` (`0xB5DC + k * 0x50`) and `KERNEL_BASE_ADDRESS` (`0xBAE4`) written by
/// each TPC activation (`yield == 1` group), tracking clobbered or unresolvable writes as
/// [`TpcSlotAddr::Unresolved`] (never [`TpcSlotAddr::Untouched`]).
pub(super) fn decode_tpc_static_tensors(
    sbuf: &[u8],
    patch_buf: &[u8],
    exec_buf: &[u8],
    pp_by_byte: &HashMap<usize, PatchSlot>,
) -> Result<Vec<TpcActivationInfo>, String> {
    let limit = parse_ecb_list_limit(sbuf, "TPC static ECB")?;
    if limit <= 4 {
        return Ok(Vec::new());
    }
    let mut base_cache: [Option<(u16, u64)>; CP_BASE_REGS_CACHE_SLOTS] = Default::default();
    let mut cur_tensors: [TpcSlotAddr; TPC_TRACKED_TENSORS] =
        [TpcSlotAddr::Untouched; TPC_TRACKED_TENSORS];
    let mut cur_kernel: TpcSlotAddr = TpcSlotAddr::Untouched;
    let mut out: Vec<TpcActivationInfo> = Vec::new();
    let mut cur_descs: Vec<(u32, usize, usize)> = Vec::new();
    let mut terminal_switch_cq_count = 0usize;
    let mut p = 4usize;
    while p < limit {
        let w0 = read_u32_le(sbuf, p)?;
        let op = w0 & 0xF;
        let yld = ((w0 >> 4) & 1) != 0;
        match op {
            ECB_CMD_LIST_SIZE => {
                return Err(format!("TPC: unexpected embedded static ECB LIST_SIZE at offset {p}"));
            }
            ECB_CMD_NOP => {
                let sw_cq = (w0 & ECB_NOP_SWITCH_CQ) != 0;
                if sw_cq {
                    if terminal_switch_cq_count != 0 || out.is_empty() || !cur_descs.is_empty() {
                        return Err(format!(
                            "TPC: premature/duplicate static ECB NOP switch_cq at offset {p} (acts={}, unyielded={}, prev_switches={terminal_switch_cq_count})",
                            out.len(),
                            cur_descs.len()
                        ));
                    }
                    terminal_switch_cq_count += 1;
                }
                let pad_dw = (w0 >> 9) as usize;
                let cmd_sz = pad_dw
                    .checked_mul(4)
                    .and_then(|b| b.checked_add(4))
                    .ok_or_else(|| "TPC: static ECB NOP overflow".to_string())?;
                p = advance_ecb_in_chunk(p, cmd_sz, limit, "TPC static ECB NOP")?;
            }
            ECB_CMD_SKIP_META => {
                return Err(format!("TPC: unsupported static ECB SKIP_META at offset {p}"));
            }
            ECB_CMD_STATIC_DESC_V2 => {
                if terminal_switch_cq_count != 0 {
                    return Err(format!(
                        "TPC: STATIC_DESC_V2 at offset {p} after terminal NOP switch_cq"
                    ));
                }
                let next_p = advance_ecb_in_chunk(p, 8, limit, "TPC static ECB STATIC_DESC_V2")?;
                let cond_skip = (w0 >> 6) & 1;
                if cond_skip != 0 {
                    return Err(format!(
                        "TPC: unsupported conditional STATIC_DESC_V2 (bit 6 set) at offset {p}"
                    ));
                }
                let cpu = (w0 >> 8) & 0xFF;
                if cpu != CPU_INDEX_ALL {
                    return Err(format!(
                        "TPC: unsupported non-broadcast STATIC_DESC_V2 cpu_index {cpu:#x} at offset {p} (expected {CPU_INDEX_ALL:#x})"
                    ));
                }
                let w1 = read_u32_le(sbuf, p + 4)? as usize;
                let desc_sz = ((w0 >> 16) & 0x1FFF) as usize;
                let addr_idx = (w0 >> 29) & 0x7;
                cur_descs.push((addr_idx, w1, desc_sz));
                if yld {
                    let mut written_here = [false; TPC_TRACKED_TENSORS];
                    let mut switch_count = 0usize;
                    let mut last_pkt_switch = false;
                    for &(ai, off, sz) in &cur_descs {
                        let buf = match ai {
                            0 => patch_buf,
                            1 => exec_buf,
                            other => {
                                return Err(format!("TPC: unsupported static descriptor addr_idx {other}"));
                            }
                        };
                        let end = off
                            .checked_add(sz)
                            .ok_or_else(|| "TPC: QMAN blob range overflow".to_string())?;
                        if end > buf.len() {
                            return Err(format!(
                                "TPC: QMAN blob [{off}, {end}) exceeds buffer len {}",
                                buf.len()
                            ));
                        }
                        let mut q = off;
                        while q < end {
                            if q + 8 > end {
                                return Err(format!("TPC: truncated QMAN packet at {q} (end {end})"));
                            }
                            let dw0 = read_u32_le(buf, q)?;
                            let dw1 = read_u32_le(buf, q + 4)?;
                            let sw = (dw1 & QMAN_SWITCH_BIT) != 0;
                            if sw {
                                switch_count += 1;
                            }
                            last_pkt_switch = sw;
                            let qop = (dw1 >> 24) & 0x1F;
                            match qop {
                                QMAN_OP_WREG32 => {
                                    let pred = dw1 & 0x1F;
                                    let reg_flag = (dw1 >> 5) & 1;
                                    let reg = (dw1 >> 8) & 0xFFFF;
                                    let touches_tracked = touches_base_cache(reg, 4)
                                        || touches_reg64(reg, 4, TPC_REG_KERNEL_BASE_ADDR)
                                        || (0..TPC_TRACKED_TENSORS).any(|ti| {
                                            touches_reg64(reg, 4, tpc_tensor_base_reg(ti))
                                        });
                                    if touches_tracked && (pred != 0 || reg_flag != 0) {
                                        return Err(format!(
                                            "TPC: unsupported WREG32 (pred={pred}, reg_flag={reg_flag}) to {reg:#x}"
                                        ));
                                    }
                                    if touches_base_cache(reg, 4) {
                                        for (slot, entry) in base_cache.iter_mut().enumerate() {
                                            let slot_reg =
                                                CP_BASE_REGS_CACHE_BASE + (slot as u32) * 8;
                                            if touches_reg64(reg, 4, slot_reg) {
                                                *entry = None;
                                            }
                                        }
                                    }
                                    if touches_reg64(reg, 4, TPC_REG_KERNEL_BASE_ADDR) {
                                        cur_kernel = TpcSlotAddr::Unresolved;
                                    }
                                    for (ti, slot) in cur_tensors.iter_mut().enumerate() {
                                        if touches_reg64(reg, 4, tpc_tensor_base_reg(ti)) {
                                            *slot = TpcSlotAddr::Unresolved;
                                            written_here[ti] = true;
                                        }
                                    }
                                    q += 8;
                                }
                                QMAN_OP_WREG_BULK => {
                                    let pred = dw1 & 0x1F;
                                    let reg = (dw1 >> 8) & 0xFFFF;
                                    let cnt = (dw0 & 0xFFFF) as usize;
                                    let byte_span = (cnt as u32).saturating_mul(8);
                                    let body_end = q
                                        .checked_add(8 + cnt * 8)
                                        .ok_or_else(|| "TPC: WREG_BULK overflow".to_string())?;
                                    if body_end > end {
                                        return Err(format!(
                                            "TPC: WREG_BULK extends past blob end ({body_end} > {end})"
                                        ));
                                    }
                                    let touches_tracked = touches_base_cache(reg, byte_span)
                                        || touches_reg64(reg, byte_span, TPC_REG_KERNEL_BASE_ADDR)
                                        || (0..TPC_TRACKED_TENSORS).any(|ti| {
                                            touches_reg64(reg, byte_span, tpc_tensor_base_reg(ti))
                                        });
                                    if touches_tracked && pred != 0 {
                                        return Err(format!(
                                            "TPC: unsupported predicated WREG_BULK (pred={pred}) to {reg:#x}"
                                        ));
                                    }
                                    if touches_base_cache(reg, byte_span) {
                                        if (reg.abs_diff(CP_BASE_REGS_CACHE_BASE) & 7) != 0 {
                                            return Err(format!(
                                                "TPC: misaligned WREG_BULK to CP_BASE_REGS_CACHE {reg:#x}"
                                            ));
                                        }
                                        let cache_end = CP_BASE_REGS_CACHE_BASE
                                            + (CP_BASE_REGS_CACHE_SLOTS as u32) * 8;
                                        for k in 0..cnt {
                                            let r = reg.saturating_add((k as u32).saturating_mul(8));
                                            if r >= CP_BASE_REGS_CACHE_BASE && r < cache_end {
                                                let slot = ((r - CP_BASE_REGS_CACHE_BASE) / 8) as usize;
                                                let po = q + 8 + k * 8;
                                                base_cache[slot] = if ai == 0 {
                                                    resolve_patched_u64(pp_by_byte, po)
                                                } else {
                                                    None
                                                };
                                            }
                                        }
                                    }
                                    if touches_reg64(reg, byte_span, TPC_REG_KERNEL_BASE_ADDR) {
                                        let span_end = reg.saturating_add(byte_span);
                                        if ai == 0
                                            && reg <= TPC_REG_KERNEL_BASE_ADDR
                                            && span_end >= TPC_REG_KERNEL_BASE_ADDR + 8
                                            && ((TPC_REG_KERNEL_BASE_ADDR - reg) & 7) == 0
                                        {
                                            let k = ((TPC_REG_KERNEL_BASE_ADDR - reg) / 8) as usize;
                                            let po = q + 8 + k * 8;
                                            cur_kernel =
                                                match resolve_patched_u64(pp_by_byte, po) {
                                                    Some((s, a)) => TpcSlotAddr::Resolved(s, a),
                                                    None => TpcSlotAddr::Unresolved,
                                                };
                                        } else {
                                            cur_kernel = TpcSlotAddr::Unresolved;
                                        }
                                    }
                                    for (ti, slot) in cur_tensors.iter_mut().enumerate() {
                                        let treg = tpc_tensor_base_reg(ti);
                                        if touches_reg64(reg, byte_span, treg) {
                                            written_here[ti] = true;
                                            let span_end = reg.saturating_add(byte_span);
                                            if ai == 0
                                                && reg <= treg
                                                && span_end >= treg + 8
                                                && ((treg - reg) & 7) == 0
                                            {
                                                let k = ((treg - reg) / 8) as usize;
                                                let po = q + 8 + k * 8;
                                                *slot =
                                                    match resolve_patched_u64(pp_by_byte, po) {
                                                        Some((s, a)) => TpcSlotAddr::Resolved(s, a),
                                                        None => TpcSlotAddr::Unresolved,
                                                    };
                                            } else {
                                                // Unpatched/partial/misaligned WREG_BULK (e.g.
                                                // SRAM-backed unrelated TPC kernels writing
                                                // T2_BASE_ADDR_HIGH + metadata at 0xB680): mark
                                                // slot Unresolved so Wave MME kernels fail closed
                                                // while unrelated kernels remain decodable.
                                                *slot = TpcSlotAddr::Unresolved;
                                            }
                                        }
                                    }
                                    q = body_end;
                                }
                                QMAN_OP_WREG64_SHORT => {
                                    let pred = dw1 & 0x1F;
                                    let bidx = ((dw1 >> 5) & 0xF) as usize;
                                    let reg_flag = (dw1 >> 9) & 1;
                                    let dreg = (dw1 >> 10) & 0x3FFF;
                                    if let Some(ti) = tpc_tensor_slot_of_dreg(dreg) {
                                        if pred != 0 || reg_flag != 0 {
                                            return Err(format!(
                                                "TPC: unsupported WREG64_SHORT (pred={pred}, reg_flag={reg_flag}) to T{ti}"
                                            ));
                                        }
                                        cur_tensors[ti] = match base_cache[bidx].and_then(|(sidx, base)| {
                                            base.checked_add(u64::from(dw0)).map(|ea| (sidx, ea))
                                        }) {
                                            Some((s, a)) => TpcSlotAddr::Resolved(s, a),
                                            None => TpcSlotAddr::Unresolved,
                                        };
                                        written_here[ti] = true;
                                    } else if dreg == TPC_DREG_KERNEL_BASE_ADDR {
                                        if pred != 0 || reg_flag != 0 {
                                            return Err(format!(
                                                "TPC: unsupported WREG64_SHORT (pred={pred}, reg_flag={reg_flag}) to KERNEL_BASE_ADDRESS"
                                            ));
                                        }
                                        cur_kernel = match base_cache[bidx].and_then(|(sidx, base)| {
                                            base.checked_add(u64::from(dw0)).map(|ea| (sidx, ea))
                                        }) {
                                            Some((s, a)) => TpcSlotAddr::Resolved(s, a),
                                            None => TpcSlotAddr::Unresolved,
                                        };
                                    } else {
                                        let reg = dreg << 2;
                                        if touches_base_cache(reg, 8)
                                            || touches_reg64(reg, 8, TPC_REG_KERNEL_BASE_ADDR)
                                            || (0..TPC_TRACKED_TENSORS).any(|ti| {
                                                touches_reg64(reg, 8, tpc_tensor_base_reg(ti))
                                            })
                                        {
                                            return Err(format!(
                                                "TPC: unsupported overlapping WREG64_SHORT to {reg:#x}"
                                            ));
                                        }
                                    }
                                    q += 8;
                                }
                                QMAN_OP_WREG64_LONG => {
                                    if q + 16 > end {
                                        return Err("TPC: WREG64_LONG extends past blob end".into());
                                    }
                                    let dw_enable = dw0 & 0x3;
                                    let pred = dw1 & 0x1F;
                                    let bidx = ((dw1 >> 5) & 0xF) as usize;
                                    let rel = (dw1 >> 9) & 1;
                                    let dreg = (dw1 >> 10) & 0x3FFF;
                                    if let Some(ti) = tpc_tensor_slot_of_dreg(dreg) {
                                        if pred != 0 || rel != 1 || dw_enable != 3 {
                                            return Err(format!(
                                                "TPC: unsupported WREG64_LONG (pred={pred}, rel={rel}, dw_enable={dw_enable}) to T{ti}"
                                            ));
                                        }
                                        let lo = read_u32_le(buf, q + 8)?;
                                        let hi = read_u32_le(buf, q + 12)?;
                                        let off64 = u64::from(lo) | (u64::from(hi) << 32);
                                        cur_tensors[ti] = match base_cache[bidx].and_then(|(sidx, base)| {
                                            base.checked_add(off64).map(|ea| (sidx, ea))
                                        }) {
                                            Some((s, a)) => TpcSlotAddr::Resolved(s, a),
                                            None => TpcSlotAddr::Unresolved,
                                        };
                                        written_here[ti] = true;
                                    } else if dreg == TPC_DREG_KERNEL_BASE_ADDR {
                                        if pred != 0 || rel != 1 || dw_enable != 3 {
                                            return Err(format!(
                                                "TPC: unsupported WREG64_LONG (pred={pred}, rel={rel}, dw_enable={dw_enable}) to KERNEL_BASE_ADDRESS"
                                            ));
                                        }
                                        let lo = read_u32_le(buf, q + 8)?;
                                        let hi = read_u32_le(buf, q + 12)?;
                                        let off64 = u64::from(lo) | (u64::from(hi) << 32);
                                        cur_kernel = match base_cache[bidx].and_then(|(sidx, base)| {
                                            base.checked_add(off64).map(|ea| (sidx, ea))
                                        }) {
                                            Some((s, a)) => TpcSlotAddr::Resolved(s, a),
                                            None => TpcSlotAddr::Unresolved,
                                        };
                                    } else {
                                        let reg = dreg << 2;
                                        if touches_base_cache(reg, 8)
                                            || touches_reg64(reg, 8, TPC_REG_KERNEL_BASE_ADDR)
                                            || (0..TPC_TRACKED_TENSORS).any(|ti| {
                                                touches_reg64(reg, 8, tpc_tensor_base_reg(ti))
                                            })
                                        {
                                            return Err(format!(
                                                "TPC: unsupported overlapping WREG64_LONG to {reg:#x}"
                                            ));
                                        }
                                    }
                                    q += 16;
                                }
                                QMAN_OP_MSG_SHORT
                                | QMAN_OP_FENCE
                                | QMAN_OP_NOP
                                | QMAN_OP_STOP
                                | QMAN_OP_ARB_POINT
                                | QMAN_OP_WAIT => {
                                    q += 8;
                                }
                                QMAN_OP_MSG_LONG | QMAN_OP_MSG_PROT => {
                                    if q + 16 > end {
                                        return Err(format!(
                                            "TPC: 16-byte QMAN opcode {qop} extends past blob end"
                                        ));
                                    }
                                    q += 16;
                                }
                                other => {
                                    return Err(format!(
                                        "TPC: unsupported QMAN opcode {other} at blob offset {q}"
                                    ));
                                }
                            }
                        }
                    }
                    if switch_count != 1 || !last_pkt_switch {
                        return Err(format!(
                            "TPC activation {}: expected exactly 1 Static-CQ->ARC-CQ switch_bit on final QMAN packet (got switch_count={switch_count}, last_pkt_switch={last_pkt_switch})",
                            out.len()
                        ));
                    }
                    out.push(TpcActivationInfo {
                        tensors: cur_tensors,
                        written_here,
                        kernel_addr: cur_kernel,
                    });
                    cur_descs.clear();
                }
                p = next_p;
            }
            other => {
                return Err(format!(
                    "TPC: unsupported static ECB opcode {other} at offset {p}"
                ));
            }
        }
    }
    if p != limit {
        return Err(format!("TPC: static ECB overrun: ended at {p}, list_size {limit}"));
    }
    if !cur_descs.is_empty() {
        return Err(format!(
            "TPC: static ECB ended with {} un-yielded STATIC_DESC_V2 entries",
            cur_descs.len()
        ));
    }
    if !out.is_empty() && terminal_switch_cq_count != 1 {
        return Err(format!(
            "TPC: static ECB missing terminal NOP switch_cq (got {terminal_switch_cq_count})"
        ));
    }
    Ok(out)
}

/// Validates `arc_jobs[TPC]`'s `dynamic_ecb` schedule against the decoded static activation count:
/// enforces `LIST_SIZE` and 256-byte chunk boundaries, requires a single initial `ECB_CMD_NOP`
/// with `switch_cq` (bit 8) before any `WD_FENCE_AND_EXE` (ARC CQ -> Static CQ transition),
/// requires every activation's `tpc_wd_ctxt_t` (88 bytes from `dynamic_blobs_buffer`) to carry
/// `switch_bit == 1` (ARC CQ -> Static CQ after WD execution) and be staged by an unconditional
/// `SCHED_DMA` into a free DCCM slot `0..7` and consumed in exact FIFO order by an unconditional
/// `WD_FENCE_AND_EXE` (`dma_comp == 1`, `dma2_comp == 0`, matching `ctxt_id`), leaving zero
/// unconsumed WD contexts.
pub(super) fn validate_tpc_dynamic_schedule(
    dbuf: &[u8],
    dyn_buf: &[u8],
    static_acts: usize,
) -> Result<(), String> {
    let limit = parse_ecb_list_limit(dbuf, "TPC dynamic ECB")?;
    if limit <= 4 {
        return if static_acts == 0 {
            Ok(())
        } else {
            Err(format!(
                "TPC dynamic ECB has 0 WD activations for {static_acts} static activations"
            ))
        };
    }
    let mut fifo: VecDeque<usize> = VecDeque::with_capacity(TPC_WD_CTXT_SLOTS);
    let mut occupied = [false; TPC_WD_CTXT_SLOTS];
    let mut dma_count = 0usize;
    let mut wd_count = 0usize;
    let mut init_switch_cq_count = 0usize;
    let mut p = 4usize;
    while p < limit {
        let w0 = read_u32_le(dbuf, p)?;
        let op = w0 & 0xF;
        match op {
            ECB_CMD_LIST_SIZE => {
                return Err(format!(
                    "TPC: unexpected embedded dynamic ECB LIST_SIZE at offset {p}"
                ));
            }
            ECB_CMD_NOP => {
                let sw_cq = (w0 & ECB_NOP_SWITCH_CQ) != 0;
                if sw_cq {
                    if wd_count != 0 || init_switch_cq_count != 0 {
                        return Err(format!(
                            "TPC: unexpected dynamic ECB NOP switch_cq at offset {p} (wd_count={wd_count}, prev_switches={init_switch_cq_count})"
                        ));
                    }
                    init_switch_cq_count += 1;
                }
                let pad_dw = (w0 >> 9) as usize;
                let cmd_sz = pad_dw
                    .checked_mul(4)
                    .and_then(|b| b.checked_add(4))
                    .ok_or_else(|| "TPC: dynamic ECB NOP overflow".to_string())?;
                p = advance_ecb_in_chunk(p, cmd_sz, limit, "TPC dynamic ECB NOP")?;
            }
            ECB_CMD_SCHED_DMA => {
                let next_p = advance_ecb_in_chunk(p, 8, limit, "TPC dynamic ECB SCHED_DMA")?;
                if (w0 >> 31) != 0 {
                    return Err(format!(
                        "TPC: unsupported conditional-skip SCHED_DMA at offset {p}"
                    ));
                }
                let addr_idx = (w0 >> 5) & 0x7;
                let sz = ((w0 >> 8) & 0x3FF) as usize;
                let gc_off = ((w0 >> 18) & 0x1FFF) as usize;
                let src_off = read_u32_le(dbuf, p + 4)? as usize;
                if addr_idx != 2 || sz != TPC_WD_CTXT_BYTES {
                    return Err(format!(
                        "TPC: unsupported SCHED_DMA (addr_idx={addr_idx}, sz={sz}) at offset {p} (expected addr_idx=2, sz={TPC_WD_CTXT_BYTES})"
                    ));
                }
                if (gc_off % TPC_WD_CTXT_BYTES) != 0 {
                    return Err(format!(
                        "TPC: misaligned SCHED_DMA gc_ctxt_offset {gc_off} at offset {p}"
                    ));
                }
                let slot = gc_off / TPC_WD_CTXT_BYTES;
                if slot >= TPC_WD_CTXT_SLOTS {
                    return Err(format!(
                        "TPC: out-of-range SCHED_DMA WD slot {slot} at offset {p}"
                    ));
                }
                let src_end = src_off
                    .checked_add(sz)
                    .ok_or_else(|| "TPC: SCHED_DMA source offset overflow".to_string())?;
                if src_end > dyn_buf.len() {
                    return Err(format!(
                        "TPC: SCHED_DMA source [{src_off}, {src_end}) exceeds dynamic_blobs_buffer len {}",
                        dyn_buf.len()
                    ));
                }
                if (dyn_buf[src_off + TPC_WD_CTXT_SWITCH_BYTE] & 1) == 0 {
                    return Err(format!(
                        "TPC: SCHED_DMA at offset {p} stages tpc_wd_ctxt_t at {src_off:#x} with switch_bit == 0"
                    ));
                }
                if occupied[slot] {
                    return Err(format!(
                        "TPC: SCHED_DMA at offset {p} overwrites unconsumed WD slot {slot}"
                    ));
                }
                occupied[slot] = true;
                fifo.push_back(slot);
                dma_count += 1;
                p = next_p;
            }
            ECB_CMD_WD_FENCE_AND_EXE => {
                let next_p =
                    advance_ecb_in_chunk(p, 4, limit, "TPC dynamic ECB WD_FENCE_AND_EXE")?;
                if init_switch_cq_count != 1 {
                    return Err(format!(
                        "TPC: WD_FENCE_AND_EXE at offset {p} executed without preceding initial NOP switch_cq"
                    ));
                }
                let cond_act = (w0 >> 25) & 1;
                let dyn_skip = (w0 >> 27) & 1;
                if cond_act != 0 || dyn_skip != 0 {
                    return Err(format!(
                        "TPC: unsupported conditional/dynamic-skip WD_FENCE_AND_EXE at offset {p}"
                    ));
                }
                let dma_comp = (w0 >> 5) & 0x7;
                let dma2_comp = (w0 >> 8) & 0x7;
                let ctxt_id = ((w0 >> 11) & 0x7) as usize;
                if dma_comp != 1 || dma2_comp != 0 {
                    return Err(format!(
                        "TPC: unsupported WD_FENCE_AND_EXE dma_comp={dma_comp}, dma2_comp={dma2_comp} at offset {p} (expected 1, 0)"
                    ));
                }
                match fifo.pop_front() {
                    Some(want_slot) if want_slot == ctxt_id => {
                        occupied[ctxt_id] = false;
                        wd_count += 1;
                    }
                    other => {
                        return Err(format!(
                            "TPC: WD_FENCE_AND_EXE at offset {p} targets WD slot {ctxt_id}, expected FIFO slot {other:?}"
                        ));
                    }
                }
                p = next_p;
            }
            other => {
                return Err(format!(
                    "TPC: unsupported dynamic ECB opcode {other} at offset {p}"
                ));
            }
        }
    }
    if p != limit {
        return Err(format!(
            "TPC: dynamic ECB overrun: ended at {p}, list_size {limit}"
        ));
    }
    if !fifo.is_empty() {
        return Err(format!(
            "TPC: dynamic ECB ended with {} unconsumed SCHED_DMA WD contexts",
            fifo.len()
        ));
    }
    if static_acts > 0 && init_switch_cq_count != 1 {
        return Err(format!(
            "TPC: expected exactly 1 initial dynamic ECB NOP switch_cq, got {init_switch_cq_count}"
        ));
    }
    if dma_count != static_acts || wd_count != static_acts {
        return Err(format!(
            "TPC static/dynamic schedule mismatch: static={static_acts}, sched_dma={dma_count}, wd_exe={wd_count}"
        ));
    }
    Ok(())
}
