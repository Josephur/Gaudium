//! V2 FP8-143 MoE upload, MTP MoE upload, and MXFP4 pool upload.

use super::upload::{find_ffn_write, find_read};
use super::v2_plan::EXPANDED_BATCH;
use super::*;

mod stream;
use stream::{block_meta, emit_v2_pool, validate_v2_block_and_exp_meta};
pub(crate) use stream::{
    check_v2_post_scan_host_budget, enqueue_moe_block_weights_v2_with_pool,
    v2_post_scan_host_scratch_bytes, v2_stream_host_scratch_bytes, V2BatchLimiter,
};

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
    threads: usize,
) -> Result<V2UploadStats, String> {
    let meta = block_meta(scan);
    let (stats, _) = emit_v2_pool(desc, scan, moe, store, meta, threads, |_, offset, bytes| {
        direct_load::upload(session, buf, base_offset + offset, &bytes).map_err(|e| e.to_string())
    })?;
    Ok(stats)
}

impl From<&V2Fp8WeightsPlan> for V2PoolUploadDesc {
    fn from(v2_plan: &V2Fp8WeightsPlan) -> Self {
        let plan = &v2_plan.base;
        Self {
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
        }
    }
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
    let bytes = buf.span().bytes().checked_sub(base_offset).ok_or("V2 upload offset")?;
    let (moe, _) = validate_v2_block_and_exp_meta(v2_plan, scan, block, bytes)?;
    let plan = &v2_plan.base;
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

    let desc = V2PoolUploadDesc::from(v2_plan);
    upload_v2_expert_pool(session, buf, base_offset, &desc, scan, moe, store, direct_load::packing::load_threads())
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
    upload_mtp_v2_with_threads(session, buf, base_offset, v2_plan, scan, layer, store, direct_load::packing::load_threads())
}

pub(crate) fn upload_mtp_v2_with_threads(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    v2_plan: &V2Fp8MtpWeightsPlan,
    scan: &MoeLiveScan,
    layer: &MtpLayerTensors,
    store: &SafetensorsStore,
    threads: usize,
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
    upload_v2_expert_pool(session, buf, base_offset, &desc, scan, &layer.moe, store, threads)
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
        crate::threads::scope_result(|sc| {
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
                match crate::threads::wait(j) {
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
            let (pack_res, upload_res) = crate::threads::scope(|sc| {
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
                let p_res = crate::threads::wait(pack_h)
                    .unwrap_or_else(|_| Err("MXFP4 overlap pack thread panicked".to_string()));
                (p_res, up_res)
            })?;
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
