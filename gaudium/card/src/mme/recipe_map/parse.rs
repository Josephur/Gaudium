//! Top-level SynapseAI `.recipe` binary parsing into dual-engine [`RecipeMmeActivations`].

use std::collections::HashMap;

use super::mme_decode::{decode_dynamic_mme_wds, decode_static_operands};
use super::tpc_decode::{decode_tpc_static_tensors, validate_tpc_dynamic_schedule};
use super::*;

/// Parses a serialized Gaudi 2 SynapseAI `.recipe` byte slice and returns its dual-engine
/// verified per-activation MME operand-B and operand-A map.
pub fn parse_recipe_mme_activations(bytes: &[u8]) -> Result<RecipeMmeActivations, String> {
    parse_activations(bytes, None)
}

pub(super) fn parse_activations(
    bytes: &[u8],
    audit: Option<&v2::Audit<'_>>,
) -> Result<RecipeMmeActivations, String> {
    let mut c = Cursor::new(bytes);
    let _ver_major = c.u32()?;
    let _ver_minor = c.u32()?;
    let exec_sz = c.u64()? as usize;
    let exec_buf = c.take(exec_sz)?;
    let patch_sz = c.u64()? as usize;
    let patch_buf = c.take(patch_sz)?;
    let dyn_sz = c.u64()? as usize;
    let dyn_buf = c.take(dyn_sz)?;
    let dynamic_shape_flag = c.u8()?;
    if dynamic_shape_flag != 0 {
        return Err(
            "recipe has dynamic-shape flag set (expected static-shape Wave MME recipe)".into(),
        );
    }

    let blobs_nr = c.u64()? as usize;
    let mut blobs: Vec<(u8, u32, usize)> = Vec::with_capacity(blobs_nr);
    for _ in 0..blobs_nr {
        let btype = c.u8()?;
        let bsz = c.u32()?;
        let boff = c.u64()? as usize;
        blobs.push((btype, bsz, boff));
    }

    let progs_nr = c.u32()? as usize;
    for _ in 0..progs_nr {
        let plen = c.u32()? as usize;
        c.skip(
            plen.checked_mul(8)
                .ok_or_else(|| "program_length overflow".to_string())?,
        )?;
    }

    let act_nr = c.u32()? as usize;
    c.skip(
        act_nr
            .checked_mul(8)
            .ok_or_else(|| "activate_jobs_nr overflow".to_string())?,
    )?;
    let exe_nr = c.u32()? as usize;
    c.skip(
        exe_nr
            .checked_mul(8)
            .ok_or_else(|| "execute_jobs_nr overflow".to_string())?,
    )?;

    let arc_nr = c.u32()? as usize;
    let mut mme_static: Option<(&[u8], usize)> = None;
    let mut mme_dyn: Option<&[u8]> = None;
    let mut tpc_ecbs: Option<(&[u8], &[u8])> = None;
    for _ in 0..arc_nr {
        let eng = c.u8()?;
        let filter = c.u32()?;
        let ssz = c.u32()? as usize;
        let soff = c.u32()? as usize;
        let sbuf = c.take(ssz)?;
        let dsz = c.u32()? as usize;
        let doff = c.u32()? as usize;
        let dbuf = c.take(dsz)?;
        if audit.is_some()
            && ((eng == ARC_ENGINE_MME && (mme_static.is_some() || filter != 0 || doff != 0))
                || (eng == ARC_ENGINE_TPC && (tpc_ecbs.is_some() || filter != 0)))
        {
            return Err("MME V2 requires unique unfiltered jobs and one dynamic MME list".into());
        }
        if eng == ARC_ENGINE_MME {
            mme_static = Some((sbuf, soff));
            mme_dyn = Some(dbuf);
        } else if eng == ARC_ENGINE_TPC {
            if soff != 0 && soff != sbuf.len() {
                return Err(format!(
                    "TPC: unsupported multi-slice static ECB (engine_offset={soff}, len={})",
                    sbuf.len()
                ));
            }
            if doff != 0 && doff != dbuf.len() {
                return Err(format!(
                    "TPC: unsupported multi-slice dynamic ECB (engine_offset={doff}, len={})",
                    dbuf.len()
                ));
            }
            tpc_ecbs = Some((sbuf, dbuf));
        }
    }

    let (Some((sbuf, soff)), Some(dbuf)) = (mme_static, mme_dyn) else {
        return Ok(RecipeMmeActivations {
            total_mme_acts: 0,
            mme_wd_tpc_wait: Vec::new(),
            operand_b: Vec::new(),
            operand_a_eng0: Vec::new(),
            operand_a_eng1: Vec::new(),
            operand_c_eng0: Vec::new(),
            operand_c_eng1: Vec::new(),
            persist_tensor_addrs: HashMap::new(),
            prog_blob_hashes: HashMap::new(),
            tpc_acts: Vec::new(),
        });
    };

    let pt_nr = c.u32()? as usize;
    let mut sec_to_tensor: HashMap<u16, Option<(String, u64)>> = HashMap::with_capacity(pt_nr);
    let mut persist_tensor_addrs: HashMap<String, (u16, u64)> = HashMap::with_capacity(pt_nr);
    for _ in 0..pt_nr {
        let (name, sec_idx, off_in_sec) = read_persist_tensor(&mut c)?;
        persist_tensor_addrs.insert(name.clone(), (sec_idx, off_in_sec));
        sec_to_tensor
            .entry(sec_idx)
            .and_modify(|slot| {
                if slot.as_ref().map(|(n, o)| (n.as_str(), *o)) != Some((name.as_str(), off_in_sec)) {
                    *slot = None;
                }
            })
            .or_insert(Some((name, off_in_sec)));
    }

    let _h2di_nr = c.u32()?;
    let pv_nr = c.u64()? as usize;
    for _ in 0..pv_nr {
        let _ = read_persist_tensor(&mut c)?;
    }

    let pdb_sz = c.u64()? as usize;
    let pdb_buf = c.take(pdb_sz)?;

    let cs_nr = c.u32()? as usize;
    for _ in 0..cs_nr {
        let csz = c.u64()? as usize;
        let _sidx = c.u16()?;
        let is_set = c.u8()?;
        if is_set != 0 {
            c.skip(csz)?;
        }
    }

    let pdb_nr = c.u32()? as usize;
    let mut prog_blob_hashes: HashMap<(u16, u64), String> = HashMap::with_capacity(pdb_nr);
    for idx in 0..pdb_nr {
        let bsz = usize::try_from(c.u64()?).map_err(|_| "program_data_blob size overflow")?;
        let off_in_buf =
            usize::try_from(c.u64()?).map_err(|_| "program_data_blob data_offset overflow")?;
        let off_in_sec = c.u64()?;
        let sidx = c.u16()?;
        let end = off_in_buf
            .checked_add(bsz)
            .ok_or_else(|| format!("program_data_blob[{idx}] range overflow"))?;
        let raw = pdb_buf.get(off_in_buf..end).ok_or_else(|| {
            format!(
                "program_data_blob[{idx}] [{off_in_buf}, {end}) exceeds pdb_buf len {}",
                pdb_buf.len()
            )
        })?;
        let digest = sha256_hex(raw);
        if let Some(prev) = prog_blob_hashes.insert((sidx, off_in_sec), digest.clone()) {
            if prev != digest {
                return Err(format!(
                    "conflicting program_data_blob entries at (sec={sidx}, off={off_in_sec:#x})"
                ));
            }
        }
    }

    let pp_nr = c.u32()? as usize;
    let _act_pp_nr = c.u32()?;
    let mut pp_by_byte: HashMap<usize, PatchSlot> = HashMap::new();
    for _ in 0..pp_nr {
        let ptype = c.u8()?;
        let bidx = c.u32()? as usize;
        let dwoff = c.u32()? as usize;
        if ptype == PP_TYPE_SIMPLE {
            let _tdb = c.u32()?;
        } else {
            let eaddr = c.u64()?;
            let sidx = c.u16()?;
            if let Some(&(btype, _bsz, boff)) = blobs.get(bidx) {
                if (btype & 1) != 0 {
                    let byte_off = dwoff
                        .checked_mul(4)
                        .and_then(|o| boff.checked_add(o))
                        .ok_or_else(|| "patch point byte offset overflow".to_string())?;
                    match ptype {
                        PP_TYPE_LOW => {
                            insert_patch_slot(
                                &mut pp_by_byte,
                                byte_off,
                                PatchSlot::Low(sidx, eaddr),
                            );
                        }
                        PP_TYPE_HIGH => {
                            insert_patch_slot(
                                &mut pp_by_byte,
                                byte_off,
                                PatchSlot::High(sidx, eaddr),
                            );
                        }
                        PP_TYPE_FULL => {
                            let hi_off = byte_off
                                .checked_add(4)
                                .ok_or_else(|| "FULL patch point high-word overflow".to_string())?;
                            insert_patch_slot(
                                &mut pp_by_byte,
                                byte_off,
                                PatchSlot::FullLo(sidx, eaddr),
                            );
                            insert_patch_slot(&mut pp_by_byte, hi_off, PatchSlot::FullHi);
                        }
                        other => {
                            return Err(format!("unsupported patch point type {other}"));
                        }
                    }
                }
            }
        }
        let _node_exe_idx = c.u32()?;
    }

    let mme_wd_tpc_wait = decode_dynamic_mme_wds(dbuf, dyn_buf, audit.is_some())?;
    let dyn_wds = u32::try_from(mme_wd_tpc_wait.len())
        .map_err(|_| "dynamic ECB WD count overflow".to_string())?;
    let (sbuf0, sbuf1) = if soff > 0 && soff < sbuf.len() {
        if soff.checked_mul(2) != Some(sbuf.len()) {
            return Err(format!(
                "MME static ECB length {} is not 2 * engine_offset ({soff})",
                sbuf.len()
            ));
        }
        (&sbuf[..soff], &sbuf[soff..])
    } else if soff == 0 || soff == sbuf.len() {
        (sbuf, sbuf)
    } else {
        return Err(format!(
            "MME static ECB engine offset {soff} exceeds buffer len {}",
            sbuf.len()
        ));
    };

    let (op_b0, op_a0, op_c0) =
        decode_static_operands(sbuf0, 0, patch_buf, exec_buf, &sec_to_tensor, &pp_by_byte, audit)?;
    let (op_b1, op_a1, op_c1) =
        decode_static_operands(sbuf1, 1, patch_buf, exec_buf, &sec_to_tensor, &pp_by_byte, audit)?;
    if op_b0.len() != dyn_wds as usize {
        return Err(format!(
            "MME eng0 static/dynamic ECB mismatch: dynamic WD_FENCE_AND_EXE={dyn_wds}, static yield groups={}",
            op_b0.len()
        ));
    }
    if op_b1.len() != dyn_wds as usize {
        return Err(format!(
            "MME eng1 static/dynamic ECB mismatch: dynamic WD_FENCE_AND_EXE={dyn_wds}, static yield groups={}",
            op_b1.len()
        ));
    }
    if op_b0 != op_b1 {
        let first_diff = op_b0
            .iter()
            .zip(&op_b1)
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        return Err(format!(
            "MME eng0 vs eng1 operand-B mismatch at activation {first_diff}: eng0={:?}, eng1={:?}",
            op_b0[first_diff], op_b1[first_diff]
        ));
    }

    let tpc_acts = match tpc_ecbs {
        Some((ts, td)) if matches!(audit, Some(v2::Audit::Dense))
            && v2::dense_initialization_only(ts, td, patch_buf) =>
        {
            validate_tpc_dynamic_schedule(td, dyn_buf, 0)?;
            Vec::new()
        }
        Some((ts, td)) => {
            let acts = decode_tpc_static_tensors(ts, patch_buf, exec_buf, &pp_by_byte)?;
            validate_tpc_dynamic_schedule(td, dyn_buf, acts.len())?;
            acts
        }
        None => Vec::new(),
    };

    Ok(RecipeMmeActivations {
        total_mme_acts: dyn_wds,
        mme_wd_tpc_wait,
        operand_b: op_b0,
        operand_a_eng0: op_a0,
        operand_a_eng1: op_a1,
        operand_c_eng0: op_c0,
        operand_c_eng1: op_c1,
        persist_tensor_addrs,
        prog_blob_hashes,
        tpc_acts,
    })
}
