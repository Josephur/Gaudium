//! MME dynamic ECB work-distribution decoding and static ECB QMAN operand decoding.

use std::collections::HashMap;

use super::*;

/// Parses and validates the mandatory leading `ECB_CMD_LIST_SIZE` header word of an ECB buffer
/// (matching `g2cf-arc-mme/main.c:1297-1340`), returning the exact byte limit `list_sz` that
/// firmware actually reads.
pub(super) fn parse_ecb_list_limit(buf: &[u8], label: &str) -> Result<usize, String> {
    if buf.is_empty() {
        return Ok(0);
    }
    if buf.len() < 4 {
        return Err(format!("{label}: ECB buffer too short ({} bytes)", buf.len()));
    }
    let hdr = read_u32_le(buf, 0)?;
    let op = hdr & 0xF;
    if op != ECB_CMD_LIST_SIZE {
        return Err(format!(
            "{label}: ECB stream must start with LIST_SIZE (op 0), got op {op}"
        ));
    }
    let list_sz = (hdr >> 8) as usize;
    if list_sz < 4 || list_sz > buf.len() || (list_sz & 3) != 0 {
        return Err(format!(
            "{label}: invalid ECB LIST_SIZE {list_sz} for buffer len {}",
            buf.len()
        ));
    }
    Ok(list_sz)
}

/// Enforces firmware's 256-byte ECB refill chunk boundary (`g2cf-arc-mme/main.c:1189-1203`):
/// no ECB command or NOP padding may cross a 256-byte chunk boundary or exceed `limit`.
pub(super) fn advance_ecb_in_chunk(p: usize, cmd_sz: usize, limit: usize, label: &str) -> Result<usize, String> {
    let chunk_end = (((p / ECB_CHUNK_BYTES) + 1) * ECB_CHUNK_BYTES).min(limit);
    let next = p
        .checked_add(cmd_sz)
        .ok_or_else(|| format!("{label}: ECB offset overflow at {p}"))?;
    if next > chunk_end {
        return Err(format!(
            "{label}: ECB command at {p} (len {cmd_sz}) crosses 256-byte chunk boundary {chunk_end}"
        ));
    }
    Ok(next)
}

/// Walks `arc_jobs[MME]`'s dynamic ECB stream, honoring both the leading `ECB_CMD_LIST_SIZE`
/// byte bound and firmware's 256-byte chunk refill boundaries while rejecting conditional
/// (`bit 25`), dynamic-skip (`bit 27`), or `SKIP_META` commands, and records `(bm, virt_tpc_thr)`
/// for every `WD_FENCE_AND_EXE` activation (matching `g2cf-arc-mme/main.c:605-618`).
pub(super) fn decode_dynamic_mme_wds(buf: &[u8], dyn_buf: &[u8], v2: bool) -> Result<Vec<(u8, u16)>, String> {
    let limit = parse_ecb_list_limit(buf, "dynamic ECB")?;
    if limit <= 4 {
        return Ok(Vec::new());
    }
    let mut p = 4usize;
    let mut out: Vec<(u8, u16)> = Vec::new();
    let mut slots: [Option<(u8, u16)>; MME_WD_CTXT_SLOTS] = [None; MME_WD_CTXT_SLOTS];
    let mut virt_tpc: u16 = 0;
    while p < limit {
        let w0 = read_u32_le(buf, p)?;
        let op = w0 & 0xF;
        match op {
            ECB_CMD_LIST_SIZE => {
                return Err(format!(
                    "unexpected embedded MME dynamic ECB LIST_SIZE at offset {p}"
                ));
            }
            ECB_CMD_SFG => {
                p = advance_ecb_in_chunk(p, 4, limit, "dynamic ECB")?;
            }
            ECB_CMD_RESET_SOSET => {
                virt_tpc = 0;
                p = advance_ecb_in_chunk(p, 4, limit, "dynamic ECB")?;
            }
            ECB_CMD_NOP => {
                let pad_dw = (w0 >> 9) as usize;
                let cmd_sz = pad_dw
                    .checked_mul(4)
                    .and_then(|b| b.checked_add(4))
                    .ok_or_else(|| "dynamic ECB NOP overflow".to_string())?;
                p = advance_ecb_in_chunk(p, cmd_sz, limit, "dynamic ECB NOP")?;
            }
            ECB_CMD_WD_FENCE_AND_EXE => {
                let cond_act = (w0 >> 25) & 1;
                let dyn_skip = (w0 >> 27) & 1;
                if cond_act != 0 || dyn_skip != 0 {
                    return Err(format!(
                        "unsupported conditional/dynamic-skip MME WD_FENCE_AND_EXE (cond_act={cond_act}, dyn_skip={dyn_skip}) at offset {p}"
                    ));
                }
                let ctxt_id = ((w0 >> 11) & 0x7) as usize;
                // V2 owns the patch. A stock operand/bias patch or an unknown commit
                // would make the statically audited descriptor insufficient.
                if v2 && (w0 & (1 << 17) != 0 || slots[ctxt_id].is_none()) {
                    return Err(format!("MME V2 unexpected patch or missing WD context at {p}"));
                }
                let wait = if let Some((bm, tpc_delta)) = slots[ctxt_id] {
                    if (bm & 1) != 0 {
                        virt_tpc = virt_tpc.wrapping_add(tpc_delta);
                        (bm, virt_tpc & 0x7FE0)
                    } else {
                        (bm, 0)
                    }
                } else {
                    (0, 0)
                };
                out.push(wait);
                p = advance_ecb_in_chunk(p, 4, limit, "dynamic ECB WD")?;
            }
            ECB_CMD_SCHED_DMA => {
                let next_p = advance_ecb_in_chunk(p, 8, limit, "dynamic ECB SCHED_DMA")?;
                let addr_idx = (w0 >> 5) & 0x7;
                let sz = ((w0 >> 8) & 0x3FF) as usize;
                let gc_off = ((w0 >> 18) & 0x1FFF) as usize;
                let src_off = read_u32_le(buf, p + 4)? as usize;
                if v2
                    && (addr_idx != 2
                        || sz != MME_WD_CTXT_BYTES
                        || gc_off % MME_WD_CTXT_BYTES != 0
                        || gc_off / MME_WD_CTXT_BYTES >= MME_WD_CTXT_SLOTS
                        || read_u32_le(dyn_buf, src_off)? != 0x03ff)
                {
                    return Err(format!("MME V2 unexpected context load or commit at {p}"));
                }
                if addr_idx == 2
                    && sz == MME_WD_CTXT_BYTES
                    && (gc_off % MME_WD_CTXT_BYTES) == 0
                {
                    let slot = gc_off / MME_WD_CTXT_BYTES;
                    if slot < MME_WD_CTXT_SLOTS {
                        let end = src_off
                            .checked_add(sz)
                            .ok_or_else(|| "MME SCHED_DMA source offset overflow".to_string())?;
                        if end > dyn_buf.len() {
                            return Err(format!(
                                "MME SCHED_DMA source [{src_off}, {end}) exceeds dynamic_blobs_buffer len {}",
                                dyn_buf.len()
                            ));
                        }
                        let word0 = read_u32_le(dyn_buf, src_off + 4)?;
                        let bm = ((word0 >> 24) & 0xFF) as u8;
                        let tpc_delta = u16::from_le_bytes([
                            dyn_buf[src_off + 8],
                            dyn_buf[src_off + 9],
                        ]);
                        slots[slot] = Some((bm, tpc_delta));
                    }
                }
                p = next_p;
            }
            ECB_CMD_SCHED_DMA_V2 => {
                p = advance_ecb_in_chunk(p, 8, limit, "dynamic ECB SCHED_DMA")?;
            }
            ECB_CMD_SKIP_META => {
                return Err(format!(
                    "unsupported MME dynamic ECB SKIP_META at offset {p}"
                ));
            }
            other => {
                return Err(format!(
                    "unsupported MME dynamic ECB opcode {other} at offset {p}"
                ));
            }
        }
    }
    if p != limit {
        return Err(format!(
            "MME dynamic ECB overrun: ended at {p}, list_size {limit}"
        ));
    }
    Ok(out)
}

pub(super) fn touches_base_cache(reg: u32, bytes: u32) -> bool {
    let cache_end = CP_BASE_REGS_CACHE_BASE + (CP_BASE_REGS_CACHE_SLOTS as u32) * 8;
    reg < cache_end && reg.saturating_add(bytes) > CP_BASE_REGS_CACHE_BASE
}

pub(super) fn touches_reg64(reg: u32, bytes: u32, target: u32) -> bool {
    reg < target + 8 && reg.saturating_add(bytes) > target
}

/// Walks one MME engine's `static_ecb` slice (`eng_idx = 0` or `1`) and decodes the exact
/// operand-B `(tensor_name, byte_offset)` and resolved effective operand-A `(space, addr)` for
/// every activation (`yield_bit == 1` group matching `main.c:step_static_ecb`).
#[allow(clippy::type_complexity)]
pub(super) fn decode_static_operands(
    sbuf_slice: &[u8],
    eng_idx: u32,
    patch_buf: &[u8],
    exec_buf: &[u8],
    sec_to_tensor: &HashMap<u16, Option<(String, u64)>>,
    pp_by_byte: &HashMap<usize, PatchSlot>,
    audit: Option<&v2::Audit<'_>>,
) -> Result<
    (
        Vec<Option<(String, u64)>>,
        Vec<Option<(OperandASpace, u64)>>,
        Vec<Option<(OperandASpace, u64)>>,
    ),
    String,
> {
    let mut shadow = audit.map(|a| a.shadow(eng_idx));
    let mut base_cache_b: [Option<(String, u64)>; CP_BASE_REGS_CACHE_SLOTS] = Default::default();
    let mut base_cache_a: [Option<(OperandASpace, u64)>; CP_BASE_REGS_CACHE_SLOTS] =
        Default::default();
    let mut cur_a: Option<(OperandASpace, u64)> = None;
    let mut cur_a_raw_lo: Option<u32> = None;
    let mut cur_a_raw_hi: Option<u32> = None;
    let mut cur_c: Option<(OperandASpace, u64)> = None;
    let mut cur_b: Option<(String, u64)> = None;
    let mut out_a: Vec<Option<(OperandASpace, u64)>> = Vec::new();
    let mut out_c: Vec<Option<(OperandASpace, u64)>> = Vec::new();
    let mut out_b: Vec<Option<(String, u64)>> = Vec::new();
    let mut cur_descs: Vec<(u32, usize, usize)> = Vec::new();
    let mut terminal_switch_cq_count = 0usize;

    let limit = parse_ecb_list_limit(sbuf_slice, &format!("eng{eng_idx} static ECB"))?;
    if limit <= 4 {
        return Ok((out_b, out_a, out_c));
    }
    let mut p = 4usize;
    while p < limit {
        let w0 = read_u32_le(sbuf_slice, p)?;
        let op = w0 & 0xF;
        let yld = ((w0 >> 4) & 1) != 0;
        match op {
            ECB_CMD_LIST_SIZE => {
                return Err(format!(
                    "eng{eng_idx}: unexpected embedded static ECB LIST_SIZE at offset {p}"
                ));
            }
            ECB_CMD_NOP => {
                let sw_cq = (w0 & ECB_NOP_SWITCH_CQ) != 0;
                if sw_cq {
                    if terminal_switch_cq_count != 0 || out_b.is_empty() || !cur_descs.is_empty() {
                        return Err(format!(
                            "eng{eng_idx}: premature/duplicate static ECB NOP switch_cq at offset {p} (acts={}, unyielded={}, prev_switches={terminal_switch_cq_count})",
                            out_b.len(),
                            cur_descs.len()
                        ));
                    }
                    terminal_switch_cq_count += 1;
                }
                let pad_dw = (w0 >> 9) as usize;
                let cmd_sz = pad_dw
                    .checked_mul(4)
                    .and_then(|b| b.checked_add(4))
                    .ok_or_else(|| format!("eng{eng_idx}: static ECB NOP overflow"))?;
                p = advance_ecb_in_chunk(p, cmd_sz, limit, &format!("eng{eng_idx} static ECB NOP"))?;
            }
            ECB_CMD_SKIP_META => {
                return Err(format!(
                    "eng{eng_idx}: unsupported MME static ECB SKIP_META at offset {p}"
                ));
            }
            ECB_CMD_STATIC_DESC_V2 => {
                if terminal_switch_cq_count != 0 {
                    return Err(format!(
                        "eng{eng_idx}: MME STATIC_DESC_V2 at offset {p} after terminal NOP switch_cq"
                    ));
                }
                let next_p = advance_ecb_in_chunk(
                    p,
                    8,
                    limit,
                    &format!("eng{eng_idx} static ECB STATIC_DESC_V2"),
                )?;
                let w1 = read_u32_le(sbuf_slice, p + 4)? as usize;
                let cond_skip = (w0 >> 6) & 1;
                if cond_skip != 0 {
                    return Err(format!(
                        "eng{eng_idx}: unsupported conditional STATIC_DESC_V2 (bit 6 set) at offset {p}"
                    ));
                }
                let cpu_idx = (w0 >> 8) & 0xFF;
                if cpu_idx >= 2 && cpu_idx != CPU_INDEX_ALL {
                    return Err(format!(
                        "eng{eng_idx}: invalid STATIC_DESC_V2 cpu_idx {cpu_idx:#x} at offset {p}"
                    ));
                }
                let desc_sz = ((w0 >> 16) & 0x1FFF) as usize;
                let addr_idx = (w0 >> 29) & 0x7;
                if cpu_idx == eng_idx || cpu_idx == CPU_INDEX_ALL {
                    cur_descs.push((addr_idx, w1, desc_sz));
                    if yld {
                        for &(ai, off, sz) in &cur_descs {
                            let buf = match ai {
                                0 => patch_buf,
                                1 => exec_buf,
                                other => {
                                    return Err(format!(
                                        "eng{eng_idx}: unsupported static descriptor addr_idx {other}"
                                    ));
                                }
                            };
                            let end = off
                                .checked_add(sz)
                                .ok_or_else(|| format!("eng{eng_idx}: QMAN blob range overflow"))?;
                            if end > buf.len() {
                                return Err(format!(
                                    "eng{eng_idx}: QMAN blob [{off}, {end}) exceeds buffer len {}",
                                    buf.len()
                                ));
                            }
                            let mut q = off;
                            while q < end {
                                if q + 8 > end {
                                    return Err(format!(
                                        "eng{eng_idx}: truncated QMAN packet at {q} (end {end})"
                                    ));
                                }
                                let dw0 = read_u32_le(buf, q)?;
                                let dw1 = read_u32_le(buf, q + 4)?;
                                let qop = (dw1 >> 24) & 0x1F;
                                if let Some(shadow) = &mut shadow {
                                    shadow.observe(ai, &buf[q..end], dw0, dw1)?;
                                }
                                match qop {
                                    QMAN_OP_WREG32 => {
                                        let pred = dw1 & 0x1F;
                                        let reg_flag = (dw1 >> 5) & 1;
                                        let reg = (dw1 >> 8) & 0xFFFF;
                                        let touches_addr = touches_base_cache(reg, 4)
                                            || touches_reg64(reg, 4, MME_REG_BASE_ADDR_C)
                                            || touches_reg64(reg, 4, MME_REG_BASE_ADDR_A)
                                            || touches_reg64(reg, 4, MME_REG_BASE_ADDR_B);
                                        if touches_addr && (pred != 0 || reg_flag != 0) {
                                            return Err(format!(
                                                "eng{eng_idx}: unsupported WREG32 (pred={pred}, reg_flag={reg_flag}) to {reg:#x}"
                                            ));
                                        }
                                        if touches_base_cache(reg, 4) {
                                            for slot in 0..CP_BASE_REGS_CACHE_SLOTS {
                                                let slot_reg =
                                                    CP_BASE_REGS_CACHE_BASE + (slot as u32) * 8;
                                                if touches_reg64(reg, 4, slot_reg) {
                                                    base_cache_b[slot] = None;
                                                    base_cache_a[slot] = None;
                                                }
                                            }
                                        }
                                        if touches_reg64(reg, 4, MME_REG_BASE_ADDR_C) {
                                            cur_c = None;
                                        }
                                        if touches_reg64(reg, 4, MME_REG_BASE_ADDR_A) {
                                            // Track unpatched `exec_buf` (`ai == 1`) 32-bit
                                            // DescriptorShadow updates to `ARCH_BASE_ADDR_A`
                                            // (`0xB018` lo / `0xB01C` hi) used by Gaudi 2's
                                            // 48 MiB SRAM ring; fail closed on any patched or
                                            // misaligned write.
                                            if ai == 1 && reg == MME_REG_BASE_ADDR_A {
                                                cur_a_raw_lo = Some(dw0);
                                                cur_a = cur_a_raw_hi.map(|hi| {
                                                    (
                                                        OperandASpace::Raw,
                                                        u64::from(dw0) | (u64::from(hi) << 32),
                                                    )
                                                });
                                            } else if ai == 1 && reg == MME_REG_BASE_ADDR_A + 4 {
                                                cur_a_raw_hi = Some(dw0);
                                                cur_a = cur_a_raw_lo.map(|lo| {
                                                    (
                                                        OperandASpace::Raw,
                                                        u64::from(lo) | (u64::from(dw0) << 32),
                                                    )
                                                });
                                            } else {
                                                cur_a_raw_lo = None;
                                                cur_a_raw_hi = None;
                                                cur_a = None;
                                            }
                                        }
                                        if touches_reg64(reg, 4, MME_REG_BASE_ADDR_B) {
                                            cur_b = None;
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
                                            .ok_or_else(|| format!("eng{eng_idx}: WREG_BULK overflow"))?;
                                        if body_end > end {
                                            return Err(format!(
                                                "eng{eng_idx}: WREG_BULK extends past blob end ({body_end} > {end})"
                                            ));
                                        }
                                        let touches_addr = touches_base_cache(reg, byte_span)
                                            || touches_reg64(reg, byte_span, MME_REG_BASE_ADDR_C)
                                            || touches_reg64(reg, byte_span, MME_REG_BASE_ADDR_A)
                                            || touches_reg64(reg, byte_span, MME_REG_BASE_ADDR_B);
                                        if touches_addr && pred != 0 {
                                            return Err(format!(
                                                "eng{eng_idx}: unsupported predicated WREG_BULK (pred={pred}) to {reg:#x}"
                                            ));
                                        }
                                        if touches_base_cache(reg, byte_span) {
                                            if (reg.abs_diff(CP_BASE_REGS_CACHE_BASE) & 7) != 0 {
                                                return Err(format!(
                                                    "eng{eng_idx}: misaligned WREG_BULK to CP_BASE_REGS_CACHE {reg:#x}"
                                                ));
                                            }
                                            let cache_end = CP_BASE_REGS_CACHE_BASE
                                                + (CP_BASE_REGS_CACHE_SLOTS as u32) * 8;
                                            for k in 0..cnt {
                                                let r = reg.saturating_add((k as u32).saturating_mul(8));
                                                if r >= CP_BASE_REGS_CACHE_BASE && r < cache_end {
                                                    let slot = ((r - CP_BASE_REGS_CACHE_BASE) / 8) as usize;
                                                    let po = q + 8 + k * 8;
                                                    if ai == 0 {
                                                        base_cache_b[slot] =
                                                            resolve_operand_b_from_patch(
                                                                pp_by_byte,
                                                                sec_to_tensor,
                                                                po,
                                                            );
                                                        base_cache_a[slot] =
                                                            if let Some((sidx, ea)) =
                                                                resolve_patched_u64(pp_by_byte, po)
                                                            {
                                                                Some((
                                                                    OperandASpace::Section(sidx),
                                                                    ea,
                                                                ))
                                                            } else if has_any_patch_u64(
                                                                pp_by_byte,
                                                                po,
                                                            ) {
                                                                None
                                                            } else {
                                                                let lo = read_u32_le(buf, po)?;
                                                                let hi = read_u32_le(buf, po + 4)?;
                                                                Some((
                                                                    OperandASpace::Raw,
                                                                    u64::from(lo)
                                                                        | (u64::from(hi) << 32),
                                                                ))
                                                            };
                                                    } else {
                                                        base_cache_b[slot] = None;
                                                        let lo = read_u32_le(buf, po)?;
                                                        let hi = read_u32_le(buf, po + 4)?;
                                                        base_cache_a[slot] = Some((
                                                            OperandASpace::Raw,
                                                            u64::from(lo) | (u64::from(hi) << 32),
                                                        ));
                                                    }
                                                }
                                            }
                                        }
                                        if touches_reg64(reg, byte_span, MME_REG_BASE_ADDR_C) {
                                            let span_end = reg.saturating_add(byte_span);
                                            if reg > MME_REG_BASE_ADDR_C
                                                || span_end < MME_REG_BASE_ADDR_C + 8
                                                || ((MME_REG_BASE_ADDR_C - reg) & 7) != 0
                                            {
                                                return Err(format!(
                                                    "eng{eng_idx}: partial/misaligned WREG_BULK covering ARCH_BASE_ADDR_C ({reg:#x}, len {byte_span})"
                                                ));
                                            }
                                            let k = ((MME_REG_BASE_ADDR_C - reg) / 8) as usize;
                                            let po = q + 8 + k * 8;
                                            if ai == 0 {
                                                cur_c = resolve_patched_u64(pp_by_byte, po)
                                                    .map(|(sidx, ea)| {
                                                        (OperandASpace::Section(sidx), ea)
                                                    });
                                            } else {
                                                let lo = read_u32_le(buf, po)?;
                                                let hi = read_u32_le(buf, po + 4)?;
                                                cur_c = Some((
                                                    OperandASpace::Raw,
                                                    u64::from(lo) | (u64::from(hi) << 32),
                                                ));
                                            }
                                        }
                                        if touches_reg64(reg, byte_span, MME_REG_BASE_ADDR_A) {
                                            let span_end = reg.saturating_add(byte_span);
                                            if reg > MME_REG_BASE_ADDR_A
                                                || span_end < MME_REG_BASE_ADDR_A + 8
                                                || ((MME_REG_BASE_ADDR_A - reg) & 7) != 0
                                            {
                                                return Err(format!(
                                                    "eng{eng_idx}: partial/misaligned WREG_BULK covering ARCH_BASE_ADDR_A ({reg:#x}, len {byte_span})"
                                                ));
                                            }
                                            let k = ((MME_REG_BASE_ADDR_A - reg) / 8) as usize;
                                            let po = q + 8 + k * 8;
                                            if ai == 0 {
                                                cur_a_raw_lo = None;
                                                cur_a_raw_hi = None;
                                                cur_a = resolve_patched_u64(pp_by_byte, po)
                                                    .map(|(sidx, ea)| {
                                                        (OperandASpace::Section(sidx), ea)
                                                    });
                                            } else {
                                                let lo = read_u32_le(buf, po)?;
                                                let hi = read_u32_le(buf, po + 4)?;
                                                cur_a_raw_lo = Some(lo);
                                                cur_a_raw_hi = Some(hi);
                                                cur_a = Some((
                                                    OperandASpace::Raw,
                                                    u64::from(lo) | (u64::from(hi) << 32),
                                                ));
                                            }
                                        }
                                        if touches_reg64(reg, byte_span, MME_REG_BASE_ADDR_B) {
                                            let span_end = reg.saturating_add(byte_span);
                                            if reg > MME_REG_BASE_ADDR_B
                                                || span_end < MME_REG_BASE_ADDR_B + 8
                                                || ((MME_REG_BASE_ADDR_B - reg) & 7) != 0
                                            {
                                                return Err(format!(
                                                    "eng{eng_idx}: partial/misaligned WREG_BULK covering ARCH_BASE_ADDR_B ({reg:#x}, len {byte_span})"
                                                ));
                                            }
                                            if ai == 0 {
                                                let k = ((MME_REG_BASE_ADDR_B - reg) / 8) as usize;
                                                let po = q + 8 + k * 8;
                                                cur_b = resolve_operand_b_from_patch(
                                                    pp_by_byte,
                                                    sec_to_tensor,
                                                    po,
                                                );
                                            } else {
                                                cur_b = None;
                                            }
                                        }
                                        q = body_end;
                                    }
                                    QMAN_OP_WREG64_SHORT => {
                                        let pred = dw1 & 0x1F;
                                        let bidx = ((dw1 >> 5) & 0xF) as usize;
                                        let reg_flag = (dw1 >> 9) & 1;
                                        let dreg = (dw1 >> 10) & 0x3FFF;
                                        if dreg == MME_DREG_BASE_ADDR_C
                                            || dreg == MME_DREG_BASE_ADDR_A
                                            || dreg == MME_DREG_BASE_ADDR_B
                                        {
                                            if pred != 0 || reg_flag != 0 {
                                                return Err(format!(
                                                    "eng{eng_idx}: unsupported WREG64_SHORT (pred={pred}, reg_flag={reg_flag}) to dreg {dreg:#x}"
                                                ));
                                            }
                                            if dreg == MME_DREG_BASE_ADDR_C {
                                                cur_c = base_cache_a[bidx].and_then(|(sp, base)| {
                                                    base.checked_add(u64::from(dw0)).map(|ea| (sp, ea))
                                                });
                                            } else if dreg == MME_DREG_BASE_ADDR_A {
                                                cur_a = base_cache_a[bidx].and_then(|(sp, base)| {
                                                    base.checked_add(u64::from(dw0)).map(|ea| (sp, ea))
                                                });
                                                if let Some((OperandASpace::Raw, v)) = cur_a {
                                                    cur_a_raw_lo = Some(v as u32);
                                                    cur_a_raw_hi = Some((v >> 32) as u32);
                                                } else {
                                                    cur_a_raw_lo = None;
                                                    cur_a_raw_hi = None;
                                                }
                                            } else {
                                                cur_b = base_cache_b[bidx].as_ref().and_then(|(n, ea)| {
                                                    ea.checked_add(u64::from(dw0))
                                                        .map(|off| (n.clone(), off))
                                                });
                                            }
                                        }
                                        q += 8;
                                    }
                                    QMAN_OP_WREG64_LONG => {
                                        if q + 16 > end {
                                            return Err(format!(
                                                "eng{eng_idx}: WREG64_LONG extends past blob end"
                                            ));
                                        }
                                        let dw_enable = dw0 & 0x3;
                                        let pred = dw1 & 0x1F;
                                        let bidx = ((dw1 >> 5) & 0xF) as usize;
                                        let rel = (dw1 >> 9) & 1;
                                        let dreg = (dw1 >> 10) & 0x3FFF;
                                        if dreg == MME_DREG_BASE_ADDR_C
                                            || dreg == MME_DREG_BASE_ADDR_A
                                            || dreg == MME_DREG_BASE_ADDR_B
                                        {
                                            // Per Gaudi 2 `WriteReg64Common::fillLongBinary` and
                                            // `blob_to_desc_map.cpp`: `rel == 1` is base-relative
                                            // (`CP_BASE_REGS_CACHE[base] + offset`, emitted when
                                            // workspace offsets exceed 2 GiB); `rel == 0` is
                                            // absolute and rejected fail-closed.
                                            if pred != 0 || rel != 1 || dw_enable != 3 {
                                                return Err(format!(
                                                    "eng{eng_idx}: unsupported WREG64_LONG (pred={pred}, rel={rel}, dw_enable={dw_enable}) to dreg {dreg:#x}"
                                                ));
                                            }
                                            let lo = read_u32_le(buf, q + 8)?;
                                            let hi = read_u32_le(buf, q + 12)?;
                                            let off64 = u64::from(lo) | (u64::from(hi) << 32);
                                            if dreg == MME_DREG_BASE_ADDR_C {
                                                cur_c = base_cache_a[bidx].and_then(|(sp, base)| {
                                                    base.checked_add(off64).map(|ea| (sp, ea))
                                                });
                                            } else if dreg == MME_DREG_BASE_ADDR_A {
                                                cur_a = base_cache_a[bidx].and_then(|(sp, base)| {
                                                    base.checked_add(off64).map(|ea| (sp, ea))
                                                });
                                                if let Some((OperandASpace::Raw, v)) = cur_a {
                                                    cur_a_raw_lo = Some(v as u32);
                                                    cur_a_raw_hi = Some((v >> 32) as u32);
                                                } else {
                                                    cur_a_raw_lo = None;
                                                    cur_a_raw_hi = None;
                                                }
                                            } else {
                                                cur_b = base_cache_b[bidx].as_ref().and_then(|(n, ea)| {
                                                    ea.checked_add(off64).map(|off| (n.clone(), off))
                                                });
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
                                                "eng{eng_idx}: 16-byte QMAN opcode {qop} extends past blob end"
                                            ));
                                        }
                                        q += 16;
                                    }
                                    other => {
                                        return Err(format!(
                                            "eng{eng_idx}: unsupported QMAN opcode {other} at blob offset {q}"
                                        ));
                                    }
                                }
                            }
                        }
                        if let Some(shadow) = &mut shadow {
                            shadow.finish(cur_b.as_ref().map(|(name, _)| name.as_str()))
                                .map_err(|e| format!("MME V2 eng{eng_idx} activation {}: {e}", out_b.len()))?;
                        }
                        out_b.push(cur_b.clone());
                        out_a.push(cur_a);
                        out_c.push(cur_c);
                        cur_descs.clear();
                    }
                }
                p = next_p;
            }
            other => {
                return Err(format!(
                    "eng{eng_idx}: unsupported MME static ECB opcode {other} at offset {p}"
                ));
            }
        }
    }
    if p != limit {
        return Err(format!(
            "eng{eng_idx}: MME static ECB overrun: ended at {p}, list_size {limit}"
        ));
    }
    if !cur_descs.is_empty() {
        return Err(format!(
            "eng{eng_idx}: MME static ECB ended with {} un-yielded STATIC_DESC_V2 entries",
            cur_descs.len()
        ));
    }
    if !out_b.is_empty() && terminal_switch_cq_count != 1 {
        return Err(format!(
            "eng{eng_idx}: MME static ECB missing terminal NOP switch_cq (got {terminal_switch_cq_count})"
        ));
    }
    Ok((out_b, out_a, out_c))
}
