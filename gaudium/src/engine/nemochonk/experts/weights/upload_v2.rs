//! V2 FP8-143 MoE upload, MTP MoE upload, and MXFP4 pool upload.

use super::upload::{find_ffn_write, find_read};
use super::v2_plan::EXPANDED_BATCH;
use super::*;

struct V2PoolUploadDesc {
    num_experts: u32,
    expert_hidden_dim: u32,
    latent_dim: u32,
    d_exp_live: u32,
    w1_total_tiles: u32,
    w1_tiles_lo: u32,
    w2_pairs_lo: u32,
    w2_pairs_hi: u32,
    w2_ovf_entries: u32,
    has_ovf: bool,
    matrices: V2Matrices<SpanSlice>,
    w1_r1_scale: SpanSlice,
    w2_r2_scale: SpanSlice,
    w2_ovf_idx: SpanSlice,
    w2_ovf_meta: SpanSlice,
    w2_ovf_w: SpanSlice,
    exp_meta: SpanSlice,
    saved_bytes: u64,
}

/// Shared V2 Pass 4b FP8-143 living-row expert-pool packer & DMA uploader used by both trunk
/// [`upload_moe_block_weights_v2`] and single-stream MTP [`upload_mtp_moe_weights_v2`].
fn upload_v2_expert_pool(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    desc: &V2PoolUploadDesc,
    scan: &MoeLiveScan,
    moe: &MoeBlockTensors,
    store: &SafetensorsStore,
) -> Result<V2UploadStats, String> {
    let expanded = matches!(desc.matrices, V2Matrices::Expanded { .. });
    let e_cnt = desc.num_experts as usize;
    let e_half = e_cnt / 2;
    let d_exp = desc.expert_hidden_dim as usize;
    let d_lat = desc.latent_dim as usize;
    let nt2 = d_lat / 256;
    let n_c128 = d_lat / 128;
    let rb1 = d_lat / 2;
    let rs1 = d_lat / 32;
    let rs2 = d_exp / 32;
    let n_chunks = 1usize << v2_w2_chunks_shift(desc.expert_hidden_dim);
    let bm_stride = rs2 / 4 + n_chunks;
    let w1_tile_c_bytes = 256 * rb1;
    let w1_tile_s_bytes = 256 * rs1;
    let w1_tiles_lo = desc.w1_tiles_lo as usize;
    let w2_pairs_lo = desc.w2_pairs_lo as usize;
    let w2_pairs_hi = desc.w2_pairs_hi as usize;

    // Precompute deterministic per-expert offsets & upload `exp_meta [4, E]`:
    //   [w1_tile_base, tiles_w1, (p_base_w2 << 1) | w2_use_hi, l_live4]
    let mut w1_tbase = Vec::with_capacity(e_cnt);
    let mut w2_pbase = Vec::with_capacity(e_cnt);
    let mut exp_meta_i32 = Vec::with_capacity(e_cnt * 4);
    let mut cur_t = 0u32;
    let mut cur_p_lo = 0u32;
    let mut cur_p_hi = 0u32;
    for (ei, ex) in scan.experts.iter().enumerate() {
        let nl4 = ex.l_live4;
        let tw = nl4.next_multiple_of(256).max(256) / 256;
        let np = (nl4 / 2).max(2);
        let use_hi = if ei >= e_half { 1u32 } else { 0u32 };
        w1_tbase.push(cur_t as usize);
        let pb = if use_hi == 0 {
            let p = cur_p_lo;
            cur_p_lo += np;
            p
        } else {
            let p = cur_p_hi;
            cur_p_hi += np;
            p
        };
        w2_pbase.push(pb as usize);
        exp_meta_i32.push(cur_t as i32);
        exp_meta_i32.push(tw as i32);
        exp_meta_i32.push(((pb << 1) | use_hi) as i32);
        exp_meta_i32.push(nl4 as i32);
        cur_t += tw;
    }
    let exp_meta_bytes: Vec<u8> = exp_meta_i32.iter().flat_map(|v| v.to_le_bytes()).collect();
    direct_load::upload(session, buf, base_offset + desc.exp_meta.offset, &exp_meta_bytes)
        .map_err(|e| e.to_string())?;

    let mut ovf_idx = vec![0i32; 2 * n_c128 * e_cnt];
    let mut ovf_meta: Vec<i32> = Vec::new();
    let mut ovf_w: Vec<f32> = Vec::new();
    let mut w2_ovf_blks = 0usize;
    let threads = std::thread::available_parallelism()
        .map_or(8, |n| n.get())
        .clamp(1, 32);

    let batch = if expanded { EXPANDED_BATCH } else { e_half };
    for e_start in (0..e_cnt).step_by(batch) {
        direct_load::check_stop()?;
        let e_end = (e_start + batch).min(e_cnt);
        let n = e_end - e_start;
        let mut raw_slices: Vec<(&[u8], &[u8], &[u8], &[u8], &[u16])> = Vec::with_capacity(n);
        for e in e_start..e_end {
            let eu = e as u64;
            let get_u8 = |name: &str| -> Result<&[u8], String> {
                store
                    .tensor_bytes(name)
                    .map_err(|err| format!("read '{name}': {err}"))?
                    .ok_or_else(|| format!("'{name}' has no mapped bytes"))
            };
            raw_slices.push((
                get_u8(&moe.experts.w1_weight_name(eu))?,
                get_u8(&moe.experts.w1_scale_name(eu))?,
                get_u8(&moe.experts.w2_weight_name(eu))?,
                get_u8(&moe.experts.w2_scale_name(eu))?,
                &scan.experts[e].live_j,
            ));
        }

        let mut packed: Vec<Option<V2Fp8ExpertPacked>> = (0..n).map(|_| None).collect();
        let per = n.div_ceil(threads).max(1);
        std::thread::scope(|sc| -> Result<(), String> {
            let mut handles = Vec::new();
            for (ci, out_chunk) in packed.chunks_mut(per).enumerate() {
                let s0 = ci * per;
                let src = &raw_slices[s0..s0 + out_chunk.len()];
                handles.push(sc.spawn(move || -> Result<(), String> {
                    for (slot, &(w1c, w1s, w2c, w2s, lj)) in out_chunk.iter_mut().zip(src) {
                        *slot = Some(pack_mxfp4_v2_fp8_expert(
                            w1c,
                            w1s,
                            w2c,
                            w2s,
                            d_exp,
                            d_lat,
                            lj,
                            NibbleOrder::Interleaved,
                        )?);
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| "V2 FP8 pack thread panicked".to_string())??;
            }
            Ok(())
        })?;
        let packed: Vec<V2Fp8ExpertPacked> = packed.into_iter().map(|o| o.unwrap()).collect();

        let half_w1_tiles: usize = packed.iter().map(|p| p.tiles_w1 as usize).sum();
        let mut c_w1_r1 = Vec::with_capacity(half_w1_tiles * 256 * 2);
        let mut c_w2_r2 = Vec::with_capacity(n * d_lat * 2);
        for (local, pe) in packed.iter().enumerate() {
            let e = e_start + local;
            w2_ovf_blks += pe.w2_ovf_blks;
            for c128 in 0..n_c128 {
                let entries = &pe.w2_ovf_by_c128[c128];
                if entries.is_empty() {
                    continue;
                }
                let start = (ovf_meta.len() / 4) as i32;
                let count = entries.len() as i32;
                let idx_off = (e * n_c128 + c128) * 2;
                ovf_idx[idx_off] = start;
                ovf_idx[idx_off + 1] = count;
                for ent in entries {
                    ovf_meta.extend_from_slice(&[ent.local_n, ent.ti, ent.q, 0]);
                    ovf_w.extend_from_slice(&ent.w64);
                }
            }

            if pe.l_live4 != scan.experts[e].l_live4 {
                return Err(format!("V2 expert {e} live count changed after scan"));
            }
            for &r in &pe.w1_r1_scale {
                c_w1_r1.extend_from_slice(&r.to_le_bytes());
            }
            for &r in &pe.w2_r2_scale {
                c_w2_r2.extend_from_slice(&r.to_le_bytes());
            }
        }
        let t0 = w1_tbase[e_start] as u64;
        direct_load::upload(session, buf, base_offset + desc.w1_r1_scale.offset + t0 * 512, &c_w1_r1)
            .map_err(|e| e.to_string())?;
        direct_load::upload(
            session,
            buf,
            base_offset + desc.w2_r2_scale.offset + (e_start * d_lat * 2) as u64,
            &c_w2_r2,
        )
        .map_err(|e| e.to_string())?;

        if let V2Matrices::Expanded { w1, w2 } = desc.matrices {
            let bytes = half_w1_tiles * 256 * d_lat;
            let mut left = Vec::with_capacity(bytes);
            let mut right = Vec::with_capacity(bytes);
            direct_load::in_order(&packed, V2Fp8ExpertPacked::expand_kn, |_, (a, b)| {
                left.extend_from_slice(&a);
                right.extend_from_slice(&b);
                Ok(())
            })?;
            let offset = t0 * 256 * d_lat as u64;
            for (slice, data) in [(w1, left), (w2, right)] {
                if data.len() != bytes || offset + bytes as u64 > slice.bytes {
                    return Err("expanded V2 upload outside matrix".into());
                }
                direct_load::upload(session, buf, base_offset + slice.offset + offset, &data)
                    .map_err(|e| e.to_string())?;
            }
            continue;
        }

        let V2Matrices::Packed {
            w1_codes_lo,
            w1_codes_hi,
            w1_dshifts,
            w2_codes_lo,
            w2_codes_hi,
            w2_dshifts,
            w2_blk_meta,
        } = desc.matrices
        else {
            return Err("expected packed V2 matrix layout".into());
        };
        let half_idx = usize::from(e_start != 0);
        let mut c_w1_ds = Vec::with_capacity(half_w1_tiles * w1_tile_s_bytes);
        let mut c_w2_ds = Vec::with_capacity(n * nt2 * 256 * rs2);
        let mut c_w2_bm = Vec::with_capacity(n * bm_stride * 4);

        let mut w1_lo_buf = Vec::new();
        let mut w1_lo_start: Option<usize> = None;
        let mut w1_hi_buf = Vec::new();
        let mut w1_hi_start: Option<usize> = None;

        let half_pairs = if half_idx == 0 { w2_pairs_lo } else { w2_pairs_hi };
        let mut w2_half_buf = vec![0u8; nt2 * half_pairs * 256];

        for (local, pe) in packed.iter().enumerate() {
            let e = e_start + local;
            let tb = w1_tbase[e];
            let tw = pe.tiles_w1 as usize;
            for ti in 0..tw {
                let gt = tb + ti;
                let tile_slice = &pe.w1_codes_fp8[ti * w1_tile_c_bytes..(ti + 1) * w1_tile_c_bytes];
                if gt < w1_tiles_lo {
                    w1_lo_start.get_or_insert(gt);
                    w1_lo_buf.extend_from_slice(tile_slice);
                } else {
                    w1_hi_start.get_or_insert(gt - w1_tiles_lo);
                    w1_hi_buf.extend_from_slice(tile_slice);
                }
            }
            c_w1_ds.extend_from_slice(&pe.w1_dshifts);

            let pb = w2_pbase[e];
            let np = pe.w2_pairs as usize;
            for tq in 0..nt2 {
                let dst_off = (tq * half_pairs + pb) * 256;
                w2_half_buf[dst_off..dst_off + np * 256]
                    .copy_from_slice(&pe.w2_codes_live[tq * np * 256..(tq + 1) * np * 256]);
            }
            c_w2_ds.extend_from_slice(&pe.w2_dshifts);
            for &w_bm in &pe.w2_blk_meta {
                c_w2_bm.extend_from_slice(&w_bm.to_le_bytes());
            }
        }

        if let Some(gt0) = w1_lo_start {
            direct_load::upload(
                session,
                buf,
                base_offset + w1_codes_lo.offset + (gt0 * w1_tile_c_bytes) as u64,
                &w1_lo_buf,
            )
            .map_err(|e| e.to_string())?;
        }
        if let Some(gt0) = w1_hi_start {
            direct_load::upload(
                session,
                buf,
                base_offset + w1_codes_hi.offset + (gt0 * w1_tile_c_bytes) as u64,
                &w1_hi_buf,
            )
            .map_err(|e| e.to_string())?;
        }

        direct_load::upload(
            session,
            buf,
            base_offset + w1_dshifts.offset + t0 * (w1_tile_s_bytes as u64),
            &c_w1_ds,
        )
        .map_err(|e| e.to_string())?;

        let w2_slice_off = if half_idx == 0 {
            w2_codes_lo.offset
        } else {
            w2_codes_hi.offset
        };
        direct_load::upload(session, buf, base_offset + w2_slice_off, &w2_half_buf)
            .map_err(|e| e.to_string())?;
        direct_load::upload(
            session,
            buf,
            base_offset + w2_dshifts.offset + (e_start * nt2 * 256 * rs2) as u64,
            &c_w2_ds,
        )
        .map_err(|e| e.to_string())?;

        direct_load::upload(
            session,
            buf,
            base_offset + w2_blk_meta.offset + (e_start * bm_stride * 4) as u64,
            &c_w2_bm,
        )
        .map_err(|e| e.to_string())?;
        for &(w1c, _, w2c, _, _) in &raw_slices {
            if w1c.len() >= (1 << 20) {
                crate::safetensors::advise_dontneed(w1c);
            }
            if w2c.len() >= (1 << 20) {
                crate::safetensors::advise_dontneed(w2c);
            }
        }
    }

    if ovf_meta.is_empty() {
        ovf_meta.extend_from_slice(&[0, 0, 0, 0]);
        ovf_w.extend_from_slice(&[0.0f32; 64]);
    }
    let packed_ovf_entries = (ovf_meta.len() / 4) as u32;
    if packed_ovf_entries != desc.w2_ovf_entries {
        return Err(format!(
            "upload_v2_expert_pool: packed w2_ovf_entries {packed_ovf_entries} != planned {}",
            desc.w2_ovf_entries
        ));
    }
    let ovf_idx_b: Vec<u8> = ovf_idx.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ovf_meta_b: Vec<u8> = ovf_meta.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ovf_w_b: Vec<u8> = ovf_w.iter().flat_map(|v| v.to_le_bytes()).collect();
    direct_load::upload(session, buf, base_offset + desc.w2_ovf_idx.offset, &ovf_idx_b)
        .map_err(|e| e.to_string())?;
    direct_load::upload(session, buf, base_offset + desc.w2_ovf_meta.offset, &ovf_meta_b)
        .map_err(|e| e.to_string())?;
    direct_load::upload(session, buf, base_offset + desc.w2_ovf_w.offset, &ovf_w_b)
        .map_err(|e| e.to_string())?;

    Ok(V2UploadStats {
        d_exp_live: desc.d_exp_live,
        w1_total_tiles: desc.w1_total_tiles,
        w2_pairs_total: desc.w2_pairs_lo + desc.w2_pairs_hi,
        w1_flushed_blks: 0,
        w2_flushed_blks: 0,
        max_flushed_abs: 0.0,
        w2_ovf_blks,
        w2_ovf_entries: if desc.has_ovf { packed_ovf_entries } else { 0 },
        saved_bytes: desc.saved_bytes,
    })
}

/// Uploads all dense + V2 FP8-143 living-row compacted weights of a Shortcut Latent MoE block
/// from `store` into `buf` at `base_offset`, packing one half at a time for packed storage
/// or bounded batches directly into the final expanded layout.
pub fn upload_moe_block_weights_v2(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    v2_plan: &V2Fp8WeightsPlan,
    scan: &MoeLiveScan,
    block: &BlockSpec,
    store: &SafetensorsStore,
) -> Result<V2UploadStats, String> {
    let Some(FfnSpec::ShortcutMoe(moe)) = &block.ffn else {
        return Err(format!("block {} is not a ShortcutMoe block", block.block_idx));
    };
    let plan = &v2_plan.base;
    let expanded = matches!(v2_plan.matrices, V2Matrices::Expanded { .. });
    // TODO(rusty-bends-overhaul): the scan, selected layout and upload extent agree before any DMA.
    if block.block_idx != plan.block_idx || scan.block_idx != plan.block_idx
        || scan.experts.len() != plan.num_experts as usize
        || base_offset.checked_add(v2_plan.total_bytes).is_none_or(|end| end > buf.span().bytes())
    {
        return Err("V2 upload block, scan or extent mismatch".into());
    }
    if expanded {
        let packed = V2Fp8WeightsPlan::from_scan(plan, scan)?;
        let derived = packed.expanded()?;
        if derived.matrices != v2_plan.matrices || derived.total_bytes != v2_plan.total_bytes
            || derived.w2_ovf_entries != v2_plan.w2_ovf_entries || derived.d_exp_live != v2_plan.d_exp_live
        {
            return Err("V2 expanded scan changed after admission".into());
        }
    }
    let sc_read = find_read(&block.residual, ResidualConsumer::ShortcutRoutedMoe)?;
    let sh_read = find_read(&block.residual, ResidualConsumer::SharedExpert)?;
    let wr = find_ffn_write(&block.residual)?;

    upload_f32_vector(session, buf, base_offset, plan.shortcut_read_logit, store, &sc_read.read_logit)?;
    upload_bf16_tensor(session, buf, base_offset, plan.shortcut_norm_w, store, &sc_read.norm_weight)?;
    upload_f32_vector(session, buf, base_offset, plan.ffn_read_logit, store, &sh_read.read_logit)?;
    upload_bf16_tensor(session, buf, base_offset, plan.ffn_norm_w, store, &sh_read.norm_weight)?;
    upload_f32_vector(session, buf, base_offset, plan.ffn_write_logit, store, &wr.write_logit)?;
    upload_f32_vector(session, buf, base_offset, plan.ffn_retention_logit, store, &wr.retention_logit)?;

    upload_linear_bf16(session, buf, base_offset, plan.gate_w, store, &moe.gate)?;
    upload_f32_vector(session, buf, base_offset, plan.router_biases, store, &moe.router_biases)?;
    match plan.latent_precision {
        DensePrecision::Bf16 => {
            upload_linear_bf16(session, buf, base_offset, plan.down_proj_w, store, &moe.routed_expert_down_proj)?;
            upload_bf16_tensor(session, buf, base_offset, plan.latent_norm_w, store, &moe.routed_expert_norm)?;
            upload_linear_bf16(session, buf, base_offset, plan.up_proj_w, store, &moe.routed_expert_up_proj)?;
        }
        DensePrecision::Fp8 => {
            let ds = plan.down_proj_scale.ok_or("FP8 MoE missing down_proj_scale")?;
            let us = plan.up_proj_scale.ok_or("FP8 MoE missing up_proj_scale")?;
            upload_linear_fp8(session, buf, base_offset, plan.down_proj_w, ds, store, &moe.routed_expert_down_proj)?;
            upload_bf16_tensor(session, buf, base_offset, plan.latent_norm_w, store, &moe.routed_expert_norm)?;
            upload_linear_fp8(session, buf, base_offset, plan.up_proj_w, us, store, &moe.routed_expert_up_proj)?;
        }
    }

    match plan.shared_precision {
        DensePrecision::Bf16 => {
            upload_linear_bf16(session, buf, base_offset, plan.shared_w1, store, &moe.shared_w1)?;
            upload_linear_bf16(session, buf, base_offset, plan.shared_w2, store, &moe.shared_w2)?;
        }
        DensePrecision::Fp8 => {
            let s1 = plan.shared_w1_scale.ok_or("FP8 MoE missing shared_w1_scale")?;
            let s2 = plan.shared_w2_scale.ok_or("FP8 MoE missing shared_w2_scale")?;
            upload_linear_fp8(session, buf, base_offset, plan.shared_w1, s1, store, &moe.shared_w1)?;
            upload_linear_fp8(session, buf, base_offset, plan.shared_w2, s2, store, &moe.shared_w2)?;
        }
    }

    let desc = V2PoolUploadDesc {
        num_experts: plan.num_experts,
        expert_hidden_dim: plan.expert_hidden_dim,
        latent_dim: plan.latent_dim,
        d_exp_live: v2_plan.d_exp_live,
        w1_total_tiles: v2_plan.w1_total_tiles,
        w1_tiles_lo: v2_plan.w1_tiles_lo,
        w2_pairs_lo: v2_plan.w2_pairs_lo,
        w2_pairs_hi: v2_plan.w2_pairs_hi,
        w2_ovf_entries: v2_plan.w2_ovf_entries,
        has_ovf: v2_plan.has_ovf,
        matrices: v2_plan.matrices,
        w1_r1_scale: v2_plan.w1_r1_scale,
        w2_r2_scale: v2_plan.w2_r2_scale,
        w2_ovf_idx: v2_plan.w2_ovf_idx,
        w2_ovf_meta: v2_plan.w2_ovf_meta,
        w2_ovf_w: v2_plan.w2_ovf_w,
        exp_meta: v2_plan.exp_meta,
        saved_bytes: v2_plan.saved_bytes,
    };
    upload_v2_expert_pool(session, buf, base_offset, &desc, scan, moe, store)
}

/// Uploads all dense/FP8 projections + V2 FP8-143 living-row compacted experts of one single-stream
/// MTP MoE layer (`mtp_layers.{i}`) into `buf` at `base_offset` (`GAUDIUM_NEMO_MTP_MOE_V2=1`).
pub fn upload_mtp_moe_weights_v2(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    v2_plan: &V2Fp8MtpWeightsPlan,
    scan: &MoeLiveScan,
    layer: &MtpLayerTensors,
    store: &SafetensorsStore,
) -> Result<V2UploadStats, String> {
    let plan = &v2_plan.base;
    // TODO(rusty-bends-overhaul): MTP layer index, scan count, and upload extent agree before any DMA.
    if layer.layer_idx != plan.layer_idx
        || scan.block_idx != plan.layer_idx
        || scan.experts.len() != plan.num_experts as usize
        || base_offset
            .checked_add(v2_plan.total_bytes)
            .is_none_or(|end| end > buf.span().bytes())
    {
        return Err("V2 MTP upload layer, scan, or extent mismatch".into());
    }
    if let (Some(sl), Some(ts)) = (plan.shortcut_norm_w, &layer.shortcut_moe_pre_norm) {
        upload_bf16_tensor(session, buf, base_offset, sl, store, ts)?;
    }
    upload_bf16_tensor(session, buf, base_offset, plan.ffn_norm_w, store, &layer.ffn_norm)?;
    upload_linear_bf16(session, buf, base_offset, plan.gate_w, store, &layer.moe.gate)?;
    upload_f32_vector(session, buf, base_offset, plan.router_biases, store, &layer.moe.router_biases)?;
    upload_bf16_tensor(
        session,
        buf,
        base_offset,
        plan.latent_norm_w,
        store,
        &layer.moe.routed_expert_norm,
    )?;
    match plan.proj_precision {
        DensePrecision::Bf16 => {
            upload_linear_bf16(
                session,
                buf,
                base_offset,
                plan.down_proj_w,
                store,
                &layer.moe.routed_expert_down_proj,
            )?;
            upload_linear_bf16(
                session,
                buf,
                base_offset,
                plan.up_proj_w,
                store,
                &layer.moe.routed_expert_up_proj,
            )?;
            upload_linear_bf16(session, buf, base_offset, plan.shared_w1, store, &layer.moe.shared_w1)?;
            upload_linear_bf16(session, buf, base_offset, plan.shared_w2, store, &layer.moe.shared_w2)?;
        }
        DensePrecision::Fp8 => {
            let sd = plan.down_proj_scale.ok_or("FP8 V2 MTP MoE missing down_proj_scale")?;
            let su = plan.up_proj_scale.ok_or("FP8 V2 MTP MoE missing up_proj_scale")?;
            let s1 = plan.shared_w1_scale.ok_or("FP8 V2 MTP MoE missing shared_w1_scale")?;
            let s2 = plan.shared_w2_scale.ok_or("FP8 V2 MTP MoE missing shared_w2_scale")?;
            upload_linear_fp8(
                session,
                buf,
                base_offset,
                plan.down_proj_w,
                sd,
                store,
                &layer.moe.routed_expert_down_proj,
            )?;
            upload_linear_fp8(
                session,
                buf,
                base_offset,
                plan.up_proj_w,
                su,
                store,
                &layer.moe.routed_expert_up_proj,
            )?;
            upload_linear_fp8(session, buf, base_offset, plan.shared_w1, s1, store, &layer.moe.shared_w1)?;
            upload_linear_fp8(session, buf, base_offset, plan.shared_w2, s2, store, &layer.moe.shared_w2)?;
        }
    }

    let desc = V2PoolUploadDesc {
        num_experts: plan.num_experts,
        expert_hidden_dim: plan.expert_hidden_dim,
        latent_dim: plan.latent_dim,
        d_exp_live: v2_plan.d_exp_live,
        w1_total_tiles: v2_plan.w1_total_tiles,
        w1_tiles_lo: v2_plan.w1_tiles_lo,
        w2_pairs_lo: v2_plan.w2_pairs_lo,
        w2_pairs_hi: v2_plan.w2_pairs_hi,
        w2_ovf_entries: v2_plan.w2_ovf_entries,
        has_ovf: v2_plan.has_ovf,
        matrices: v2_plan.matrices,
        w1_r1_scale: v2_plan.w1_r1_scale,
        w2_r2_scale: v2_plan.w2_r2_scale,
        w2_ovf_idx: v2_plan.w2_ovf_idx,
        w2_ovf_meta: v2_plan.w2_ovf_meta,
        w2_ovf_w: v2_plan.w2_ovf_w,
        exp_meta: v2_plan.exp_meta,
        saved_bytes: v2_plan.saved_bytes,
    };
    upload_v2_expert_pool(session, buf, base_offset, &desc, scan, &layer.moe, store)
}

/// Streams and packs all MoE weights of one single-stream MTP layer (`mtp_layers.{i}`).
pub fn upload_mtp_moe_weights(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    plan: &MtpMoeWeightsPlan,
    layer: &MtpLayerTensors,
    store: &SafetensorsStore,
) -> Result<(), String> {
    upload_mtp_moe_weights_checked(session, buf, base_offset, plan, layer, store).map(|_| ())
}

/// Like [`upload_mtp_moe_weights`], additionally returning `[w1_all_normal, w2_all_normal]`
/// verified over every uploaded MXFP4 UE8M0 scale byte (safe fast-path gate for `mxfp4_deq_sel`).
pub fn upload_mtp_moe_weights_checked(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    plan: &MtpMoeWeightsPlan,
    layer: &MtpLayerTensors,
    store: &SafetensorsStore,
) -> Result<[bool; 2], String> {
    if let (Some(sl), Some(ts)) = (plan.shortcut_norm_w, &layer.shortcut_moe_pre_norm) {
        upload_bf16_tensor(session, buf, base_offset, sl, store, ts)?;
    }
    upload_bf16_tensor(session, buf, base_offset, plan.ffn_norm_w, store, &layer.ffn_norm)?;
    upload_linear_bf16(session, buf, base_offset, plan.gate_w, store, &layer.moe.gate)?;
    upload_f32_vector(session, buf, base_offset, plan.router_biases, store, &layer.moe.router_biases)?;
    upload_bf16_tensor(
        session,
        buf,
        base_offset,
        plan.latent_norm_w,
        store,
        &layer.moe.routed_expert_norm,
    )?;
    match plan.proj_precision {
        DensePrecision::Bf16 => {
            upload_linear_bf16(
                session,
                buf,
                base_offset,
                plan.down_proj_w,
                store,
                &layer.moe.routed_expert_down_proj,
            )?;
            upload_linear_bf16(
                session,
                buf,
                base_offset,
                plan.up_proj_w,
                store,
                &layer.moe.routed_expert_up_proj,
            )?;
            upload_linear_bf16(session, buf, base_offset, plan.shared_w1, store, &layer.moe.shared_w1)?;
            upload_linear_bf16(session, buf, base_offset, plan.shared_w2, store, &layer.moe.shared_w2)?;
        }
        DensePrecision::Fp8 => {
            let sd = plan.down_proj_scale.ok_or("FP8 MTP MoE missing down_proj_scale")?;
            let su = plan.up_proj_scale.ok_or("FP8 MTP MoE missing up_proj_scale")?;
            let s1 = plan.shared_w1_scale.ok_or("FP8 MTP MoE missing shared_w1_scale")?;
            let s2 = plan.shared_w2_scale.ok_or("FP8 MTP MoE missing shared_w2_scale")?;
            upload_linear_fp8(
                session,
                buf,
                base_offset,
                plan.down_proj_w,
                sd,
                store,
                &layer.moe.routed_expert_down_proj,
            )?;
            upload_linear_fp8(
                session,
                buf,
                base_offset,
                plan.up_proj_w,
                su,
                store,
                &layer.moe.routed_expert_up_proj,
            )?;
            upload_linear_fp8(
                session,
                buf,
                base_offset,
                plan.shared_w1,
                s1,
                store,
                &layer.moe.shared_w1,
            )?;
            upload_linear_fp8(
                session,
                buf,
                base_offset,
                plan.shared_w2,
                s2,
                store,
                &layer.moe.shared_w2,
            )?;
        }
    }
    let w1_norm = upload_mxfp4_pool(
        session,
        buf,
        base_offset,
        plan.w1_codes,
        plan.w1_scales,
        plan.w1_extents,
        &layer.moe,
        true,
        store,
    )?;
    let w2_norm = upload_mxfp4_pool(
        session,
        buf,
        base_offset,
        plan.w2_codes,
        plan.w2_scales,
        plan.w2_extents,
        &layer.moe,
        false,
        store,
    )?;
    Ok([w1_norm, w2_norm])
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_mxfp4_pool(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    codes_slice: SpanSlice,
    scales_slice: SpanSlice,
    ext: W4TiledExtents,
    moe: &MoeBlockTensors,
    is_w1: bool,
    store: &SafetensorsStore,
) -> Result<bool, String> {
    let e_cnt = ext.experts as usize;
    let out_rows = ext.out_rows() as usize;
    let in_cols = ext.in_cols as usize;
    let ec = ext.expert_code_bytes() as usize;
    let es = ext.expert_scale_bytes() as usize;
    let max_threads = direct_load::packing::fair_threads_for_stages(1)?;
    // Cap each half-buffer of the double-buffered pipeline to ~64 MiB (<= 128 MiB total host RAM)
    // while keeping at least `max_threads` experts per chunk when possible.
    const TARGET_HALF_BYTES: usize = 64 << 20;
    let per_expert = (ec + es).max(1);
    let chunk = (TARGET_HALF_BYTES / per_expert)
        .clamp(max_threads.min(16), 32)
        .min(e_cnt.max(1));
    let mut all_normal = true;

    // Pre-validate and resolve all expert slices upfront (zero per-chunk metadata lookup overhead).
    let mut experts: Vec<(&[u8], &[u8])> = Vec::with_capacity(e_cnt);
    for e in 0..e_cnt {
        let (cname, sname) = if is_w1 {
            (moe.experts.w1_weight_name(e as u64), moe.experts.w1_scale_name(e as u64))
        } else {
            (moe.experts.w2_weight_name(e as u64), moe.experts.w2_scale_name(e as u64))
        };
        let cmeta = store.get(&cname).map_err(|err| format!("lookup '{cname}': {err}"))?;
        let smeta = store.get(&sname).map_err(|err| format!("lookup '{sname}': {err}"))?;
        if cmeta.dtype != "U8" || smeta.dtype != "U8" {
            return Err(format!(
                "MXFP4 expert tensors '{cname}'/'{sname}' must be U8, got {}/{}",
                cmeta.dtype, smeta.dtype
            ));
        }
        let cbytes = store
            .tensor_bytes(&cname)
            .map_err(|err| format!("read '{cname}': {err}"))?
            .ok_or_else(|| format!("'{cname}' has no mapped bytes"))?;
        let sbytes = store
            .tensor_bytes(&sname)
            .map_err(|err| format!("read '{sname}': {err}"))?
            .ok_or_else(|| format!("'{sname}' has no mapped bytes"))?;
        experts.push((cbytes, sbytes));
    }

    let pack_chunk = |e0: usize, n: usize, dst_c: &mut [u8], dst_s: &mut [u8]| -> Result<bool, String> {
        let threads = max_threads.min(n).max(1);
        let per_t = n.div_ceil(threads);
        let experts_ref = &experts;
        std::thread::scope(|sc| {
            let mut joins = Vec::with_capacity(threads);
            let mut c_iter = dst_c[..n * ec].chunks_mut(per_t * ec);
            let mut s_iter = dst_s[..n * es].chunks_mut(per_t * es);
            let mut start_local = 0usize;
            while let (Some(c_band), Some(s_band)) = (c_iter.next(), s_iter.next()) {
                let count = c_band.len() / ec;
                let base_e = e0 + start_local;
                start_local += count;
                joins.push(sc.spawn(move || -> Result<bool, String> {
                    let mut band_normal = true;
                    for i in 0..count {
                        let (cbytes, sbytes) = experts_ref[base_e + i];
                        crate::safetensors::advise_sequential(cbytes);
                        if band_normal && sbytes.iter().any(|&s| !(2..=252).contains(&s)) {
                            band_normal = false;
                        }
                        pack_mxfp4_expert_into(
                            cbytes,
                            sbytes,
                            out_rows,
                            in_cols,
                            NibbleOrder::Interleaved,
                            &mut c_band[i * ec..(i + 1) * ec],
                            &mut s_band[i * es..(i + 1) * es],
                        )?;
                        crate::safetensors::advise_dontneed(cbytes);
                        crate::safetensors::advise_dontneed(sbytes);
                    }
                    Ok(band_normal)
                }));
            }
            let mut first_err = None;
            let mut chunk_normal = true;
            for j in joins {
                match j.join() {
                    Ok(Ok(norm)) => chunk_normal &= norm,
                    Ok(Err(e)) => {
                        first_err.get_or_insert(e);
                    }
                    Err(_) => {
                        first_err.get_or_insert_with(|| "MXFP4 pack thread panicked".to_string());
                    }
                }
            }
            match first_err {
                Some(e) => Err(e),
                None => Ok(chunk_normal),
            }
        })
    };

    if e_cnt == 0 {
        return Ok(all_normal);
    }
    // Double-buffered overlap: pack chunk k+1 in parallel while the main thread DMAs chunk k.
    let mut cur_c = vec![0u8; chunk * ec];
    let mut cur_s = vec![0u8; chunk * es];
    let mut nxt_c = vec![0u8; chunk * ec];
    let mut nxt_s = vec![0u8; chunk * es];

    direct_load::check_stop()?;
    let n0 = e_cnt.min(chunk);
    all_normal &= pack_chunk(0, n0, &mut cur_c, &mut cur_s)?;

    let mut e0 = 0usize;
    let mut n = n0;
    while e0 < e_cnt {
        direct_load::check_stop()?;
        let next_e0 = e0 + n;
        if next_e0 < e_cnt {
            let next_n = (e_cnt - next_e0).min(chunk);
            let cur_c_ref = &cur_c[..n * ec];
            let cur_s_ref = &cur_s[..n * es];
            let (pack_res, upload_res) = std::thread::scope(|sc| {
                let pack_h = sc.spawn(|| pack_chunk(next_e0, next_n, &mut nxt_c, &mut nxt_s));
                let up_res = (|| -> Result<(), String> {
                    direct_load::upload(
                        session,
                        buf,
                        base_offset + codes_slice.offset + (e0 * ec) as u64,
                        cur_c_ref,
                    )
                    .map_err(|err| err.to_string())?;
                    direct_load::upload(
                        session,
                        buf,
                        base_offset + scales_slice.offset + (e0 * es) as u64,
                        cur_s_ref,
                    )
                    .map_err(|err| err.to_string())
                })();
                let p_res = pack_h
                    .join()
                    .unwrap_or_else(|_| Err("MXFP4 overlap pack thread panicked".to_string()));
                (p_res, up_res)
            });
            upload_res?;
            all_normal &= pack_res?;
            std::mem::swap(&mut cur_c, &mut nxt_c);
            std::mem::swap(&mut cur_s, &mut nxt_s);
            e0 = next_e0;
            n = next_n;
        } else {
            direct_load::upload(
                session,
                buf,
                base_offset + codes_slice.offset + (e0 * ec) as u64,
                &cur_c[..n * ec],
            )
            .map_err(|err| err.to_string())?;
            direct_load::upload(
                session,
                buf,
                base_offset + scales_slice.offset + (e0 * es) as u64,
                &cur_s[..n * es],
            )
            .map_err(|err| err.to_string())?;
            break;
        }
    }
    Ok(all_normal)
}

