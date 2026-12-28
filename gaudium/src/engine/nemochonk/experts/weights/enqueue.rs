//! Parallel batched weight enqueue helpers plus dense FFN and final head uploaders.

use super::upload::{find_ffn_write, find_read};
use super::*;

// ===========================================================================
// Shared `direct_load::Pool` zero-copy pinned streaming enqueue helpers
// ===========================================================================

pub(crate) fn enqueue_f32_vector<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    slice: SpanSlice,
    store: &'env SafetensorsStore,
    tensor: &TensorSpec,
) -> Result<(), String> {
    direct_load::check_stop()?;
    let meta = store
        .get(&tensor.name)
        .map_err(|e| format!("lookup '{}': {e}", tensor.name))?;
    if meta.shape != tensor.shape {
        return Err(format!(
            "tensor '{}' shape {:?} != expected {:?}",
            tensor.name, meta.shape, tensor.shape
        ));
    }
    let dst = slice.bind(base)?;
    match meta.dtype.as_str() {
        "BF16" => {
            let raw = store
                .tensor_bytes(&tensor.name)
                .map_err(|e| format!("read '{}': {e}", tensor.name))?
                .ok_or_else(|| format!("tensor '{}' has no mapped bytes", tensor.name))?;
            let f32_bytes = widen_bf16_to_f32_bytes(raw)?;
            if f32_bytes.len() as u64 != slice.bytes {
                return Err(format!(
                    "tensor '{}' widened F32 bytes {} != planned {}",
                    tensor.name,
                    f32_bytes.len(),
                    slice.bytes
                ));
            }
            pool.copy(&tensor.name, dst, f32_bytes)
                .map_err(|e| e.to_string())
        }
        "F32" => {
            let raw = store
                .tensor_bytes(&tensor.name)
                .map_err(|e| format!("read '{}': {e}", tensor.name))?
                .ok_or_else(|| format!("tensor '{}' has no mapped bytes", tensor.name))?;
            if raw.len() as u64 != slice.bytes {
                return Err(format!(
                    "tensor '{}' F32 byte length {} != planned {}",
                    tensor.name,
                    raw.len(),
                    slice.bytes
                ));
            }
            let src = if raw.len() >= (1 << 20) {
                direct_load::Source::mapped(raw)
            } else {
                direct_load::Source::Borrowed(raw)
            };
            pool.copy(&tensor.name, dst, src).map_err(|e| e.to_string())
        }
        other => Err(format!(
            "tensor '{}' dtype {other} cannot upload into F32 HBM vector (expected F32 or BF16)",
            tensor.name
        )),
    }
}

pub(crate) fn enqueue_bf16_tensor<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    slice: SpanSlice,
    store: &'env SafetensorsStore,
    tensor: &TensorSpec,
) -> Result<(), String> {
    direct_load::check_stop()?;
    let meta = store
        .get(&tensor.name)
        .map_err(|e| format!("lookup '{}': {e}", tensor.name))?;
    if meta.shape != tensor.shape {
        return Err(format!(
            "tensor '{}' shape {:?} != expected {:?}",
            tensor.name, meta.shape, tensor.shape
        ));
    }
    if meta.dtype != "BF16" {
        return Err(format!(
            "tensor '{}' dtype {} != expected BF16",
            tensor.name, meta.dtype
        ));
    }
    let raw = store
        .tensor_bytes(&tensor.name)
        .map_err(|e| format!("read '{}': {e}", tensor.name))?
        .ok_or_else(|| format!("tensor '{}' has no mapped bytes", tensor.name))?;
    if raw.len() as u64 != slice.bytes {
        return Err(format!(
            "tensor '{}' byte length {} != planned {}",
            tensor.name,
            raw.len(),
            slice.bytes
        ));
    }
    let dst = slice.bind(base)?;
    let src = if raw.len() >= (1 << 20) {
        direct_load::Source::mapped(raw)
    } else {
        direct_load::Source::Borrowed(raw)
    };
    pool.copy(&tensor.name, dst, src).map_err(|e| e.to_string())
}

pub(crate) fn enqueue_tensor_raw<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    slice: SpanSlice,
    store: &'env SafetensorsStore,
    tensor: &TensorSpec,
) -> Result<(), String> {
    let meta = store
        .get(&tensor.name)
        .map_err(|e| format!("lookup '{}': {e}", tensor.name))?;
    if meta.dtype == "F32"
        || (meta.dtype == "BF16" && slice.bytes == (meta.nbytes as u64).saturating_mul(2))
    {
        enqueue_f32_vector(pool, base, slice, store, tensor)
    } else {
        enqueue_bf16_tensor(pool, base, slice, store, tensor)
    }
}

pub(crate) fn enqueue_linear_bf16<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    slice: SpanSlice,
    store: &'env SafetensorsStore,
    linear: &LinearWeightSpec,
) -> Result<(), String> {
    enqueue_bf16_tensor(pool, base, slice, store, &linear.weight)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn enqueue_linear_fp8<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    w_slice: SpanSlice,
    scale_slice: SpanSlice,
    store: &'env SafetensorsStore,
    linear: &LinearWeightSpec,
) -> Result<(), String> {
    direct_load::check_stop()?;
    let wmeta = store
        .get(&linear.weight.name)
        .map_err(|e| format!("lookup '{}': {e}", linear.weight.name))?;
    if wmeta.shape != linear.weight.shape || wmeta.dtype != "BF16" {
        return Err(format!(
            "FP8 upload '{}': got {} {:?}, expected BF16 {:?}",
            linear.weight.name, wmeta.dtype, wmeta.shape, linear.weight.shape
        ));
    }
    let w_bytes = store
        .tensor_bytes(&linear.weight.name)
        .map_err(|e| format!("read '{}': {e}", linear.weight.name))?
        .ok_or_else(|| format!("'{}' has no mapped bytes", linear.weight.name))?;
    let (q_bytes, q_cols) = if let Some(qspec) = &linear.scale {
        let qmeta = store
            .get(&qspec.name)
            .map_err(|e| format!("lookup '{}': {e}", qspec.name))?;
        if qmeta.shape != qspec.shape || qmeta.dtype != "F32" {
            return Err(format!(
                "FP8 qscale '{}': got {} {:?}, expected F32 {:?}",
                qspec.name, qmeta.dtype, qmeta.shape, qspec.shape
            ));
        }
        let qb = store
            .tensor_bytes(&qspec.name)
            .map_err(|e| format!("read '{}': {e}", qspec.name))?
            .ok_or_else(|| format!("'{}' has no mapped bytes", qspec.name))?;
        (Some(qb), qspec.shape[1] as usize)
    } else {
        (None, 0)
    };
    let (w8, scales_bf16) = pack_bf16_to_fp8_with_qscale(
        w_bytes,
        q_bytes,
        linear.out_features as usize,
        linear.in_features as usize,
        q_cols,
    )?;
    if w_bytes.len() >= (1 << 20) {
        crate::safetensors::advise_dontneed(w_bytes);
    }
    if w8.len() as u64 != w_slice.bytes {
        return Err(format!(
            "FP8 '{}' packed bytes {} != planned {}",
            linear.weight.name,
            w8.len(),
            w_slice.bytes
        ));
    }
    let scale_bytes: Vec<u8> = scales_bf16.iter().flat_map(|s| s.to_le_bytes()).collect();
    if scale_bytes.len() as u64 != scale_slice.bytes {
        return Err(format!(
            "FP8 '{}' scale bytes {} != planned {}",
            linear.weight.name,
            scale_bytes.len(),
            scale_slice.bytes
        ));
    }
    pool.copy(&linear.weight.name, w_slice.bind(base)?, w8)
        .map_err(|e| e.to_string())?;
    pool.copy(
        &format!("{}.fp8_scale", linear.weight.name),
        scale_slice.bind(base)?,
        scale_bytes,
    )
    .map_err(|e| e.to_string())
}

/// Enqueues an entire MXFP4 routed-expert pool (`codes` and `scales`) into the shared
/// `direct_load::Pool` pipeline at 256-row tile granularity (`tile_c <= 2 MiB` for Nano & Flash),
/// packing directly into zero-copy pinned `UploadBuffer`s with bounded host memory and
/// race-free `advise_dontneed` on each expert once its last tile finishes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn enqueue_mxfp4_pool<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    codes_slice: SpanSlice,
    scales_slice: SpanSlice,
    ext: W4TiledExtents,
    moe: &MoeBlockTensors,
    is_w1: bool,
    store: &'env SafetensorsStore,
) -> Result<Arc<std::sync::atomic::AtomicBool>, String> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let all_normal = Arc::new(AtomicBool::new(true));
    let e_cnt = ext.experts as usize;
    let tiles = ext.tiles as usize;
    let rb = ext.inner_cols as usize;
    let rs = ext.nblk as usize;
    let tile_c = 256usize
        .checked_mul(rb)
        .ok_or("MXFP4 tile code byte overflow")?;
    let tile_s = 256usize
        .checked_mul(rs)
        .ok_or("MXFP4 tile scale byte overflow")?;
    let ec = ext.expert_code_bytes() as usize;
    let es = ext.expert_scale_bytes() as usize;
    if e_cnt == 0 {
        return Ok(all_normal);
    }
    let mut experts_c: Vec<&'env [u8]> = Vec::with_capacity(e_cnt);
    let mut experts_s: Vec<&'env [u8]> = Vec::with_capacity(e_cnt);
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
        if cbytes.len() != ec || sbytes.len() != es {
            return Err(format!(
                "MXFP4 expert '{cname}'/'{sname}' byte len {}/{} != expected {ec}/{es}",
                cbytes.len(),
                sbytes.len()
            ));
        }
        experts_c.push(cbytes);
        experts_s.push(sbytes);
    }

    let tag = if is_w1 { "w1" } else { "w2" };
    let code_label = format!("{}.{tag}.codes", moe.experts.prefix);
    let scale_label = format!("{}.{tag}.scales", moe.experts.prefix);
    let experts_c = Arc::new(experts_c);
    let experts_s = Arc::new(experts_s);

    // Avoid per-expert `madvise(MADV_DONTNEED)` inside the multi-threaded pack loop: on Flash
    // (37 MoE blocks * 512 experts), per-expert madvise triggers ~38,000 cross-CPU TLB shootdown
    // IPIs and clears page-cache residency between runs. Read-only `MAP_PRIVATE` pages remain
    // clean/reclaimable by the OS, are unmapped when `SafetensorsStore` drops after upload, and
    // our pinned staging footprint stays strictly bounded (<= 56 MiB per card).
    pool.pack(&code_label, codes_slice.bind(base)?, tile_c, move |at, out| {
        if at % tile_c != 0 || out.len() % tile_c != 0 {
            return Err(format!("unaligned MXFP4 code piece at={at} len={}", out.len()));
        }
        let start_tile = at / tile_c;
        let n_tiles = out.len() / tile_c;
        for k in 0..n_tiles {
            let gt = start_tile + k;
            let e = gt / tiles;
            let tt = gt % tiles;
            let cbytes = experts_c[e];
            pack_mxfp4_tile_codes(
                &cbytes[tt * tile_c..(tt + 1) * tile_c],
                rb,
                NibbleOrder::Interleaved,
                &mut out[k * tile_c..(k + 1) * tile_c],
            )?;
        }
        Ok(())
    })
    .map_err(|e| e.to_string())?;

    let all_normal_w = Arc::clone(&all_normal);
    pool.pack(&scale_label, scales_slice.bind(base)?, tile_s, move |at, out| {
        if at % tile_s != 0 || out.len() % tile_s != 0 {
            return Err(format!("unaligned MXFP4 scale piece at={at} len={}", out.len()));
        }
        let start_tile = at / tile_s;
        let n_tiles = out.len() / tile_s;
        for k in 0..n_tiles {
            let gt = start_tile + k;
            let e = gt / tiles;
            let tt = gt % tiles;
            let sbytes = experts_s[e];
            let tile_s_bytes = &sbytes[tt * tile_s..(tt + 1) * tile_s];
            if all_normal_w.load(Ordering::Relaxed)
                && tile_s_bytes.iter().any(|&s| !(2..=252).contains(&s))
            {
                all_normal_w.store(false, Ordering::Relaxed);
            }
            pack_mxfp4_tile_scales(
                tile_s_bytes,
                rs,
                &mut out[k * tile_s..(k + 1) * tile_s],
            )?;
        }
        Ok(())
    })
    .map_err(|e| e.to_string())?;
    Ok(all_normal)
}

pub(super) fn enqueue_moe_dense_weights<'b, 'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    plan: &MoeWeightsPlan,
    block: &'b BlockSpec,
    store: &'env SafetensorsStore,
    packed: bool,
    raw: [bool;2],
) -> Result<&'b MoeBlockTensors, String> {
    let Some(FfnSpec::ShortcutMoe(moe)) = &block.ffn else {
        return Err(format!("block {} is not a ShortcutMoe block", block.block_idx));
    };
    let sc_read = find_read(&block.residual, ResidualConsumer::ShortcutRoutedMoe)?;
    let sh_read = find_read(&block.residual, ResidualConsumer::SharedExpert)?;
    let wr = find_ffn_write(&block.residual)?;

    enqueue_f32_vector(pool, base, plan.shortcut_read_logit, store, &sc_read.read_logit)?;
    enqueue_bf16_tensor(pool, base, plan.shortcut_norm_w, store, &sc_read.norm_weight)?;
    enqueue_f32_vector(pool, base, plan.ffn_read_logit, store, &sh_read.read_logit)?;
    enqueue_bf16_tensor(pool, base, plan.ffn_norm_w, store, &sh_read.norm_weight)?;
    enqueue_f32_vector(pool, base, plan.ffn_write_logit, store, &wr.write_logit)?;
    enqueue_f32_vector(pool, base, plan.ffn_retention_logit, store, &wr.retention_logit)?;

    enqueue_linear_bf16(pool, base, plan.gate_w, store, &moe.gate)?;
    enqueue_f32_vector(pool, base, plan.router_biases, store, &moe.router_biases)?;
    if !packed {
        match plan.latent_precision {
            DensePrecision::Bf16 => {
                enqueue_linear_bf16(pool, base, plan.down_proj_w, store, &moe.routed_expert_down_proj)?;
                enqueue_linear_bf16(pool, base, plan.up_proj_w, store, &moe.routed_expert_up_proj)?;
            }
            DensePrecision::Fp8 => {
                let ds = plan.down_proj_scale.ok_or("FP8 MoE missing down_proj_scale")?;
                let us = plan.up_proj_scale.ok_or("FP8 MoE missing up_proj_scale")?;
                enqueue_linear_fp8(pool, base, plan.down_proj_w, ds, store, &moe.routed_expert_down_proj)?;
                enqueue_linear_fp8(pool, base, plan.up_proj_w, us, store, &moe.routed_expert_up_proj)?;
            }
        }
    }
    enqueue_bf16_tensor(pool, base, plan.latent_norm_w, store, &moe.routed_expert_norm)?;

    match plan.shared_precision {
        DensePrecision::Bf16 => {
            if !packed || raw[0] { enqueue_linear_bf16(pool, base, plan.shared_w1, store, &moe.shared_w1)?; }
            if !packed || raw[1] { enqueue_linear_bf16(pool, base, plan.shared_w2, store, &moe.shared_w2)?; }
        }
        DensePrecision::Fp8 => {
            let s1 = plan.shared_w1_scale.ok_or("FP8 MoE missing shared_w1_scale")?;
            let s2 = plan.shared_w2_scale.ok_or("FP8 MoE missing shared_w2_scale")?;
            enqueue_linear_fp8(pool, base, plan.shared_w1, s1, store, &moe.shared_w1)?;
            enqueue_linear_fp8(pool, base, plan.shared_w2, s2, store, &moe.shared_w2)?;
        }
    }

    Ok(moe)
}

pub(crate) fn enqueue_moe_block_weights<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    plan: &MoeWeightsPlan,
    block: &BlockSpec,
    store: &'env SafetensorsStore,
    packed: bool,
    raw: [bool;2],
) -> Result<[Arc<std::sync::atomic::AtomicBool>; 2], String> {
    let moe = enqueue_moe_dense_weights(pool, base, plan, block, store, packed, raw)?;
    let w1_norm = enqueue_mxfp4_pool(
        pool,
        base,
        plan.w1_codes,
        plan.w1_scales,
        plan.w1_extents,
        moe,
        true,
        store,
    )?;
    let w2_norm = enqueue_mxfp4_pool(
        pool,
        base,
        plan.w2_codes,
        plan.w2_scales,
        plan.w2_extents,
        moe,
        false,
        store,
    )?;
    Ok([w1_norm, w2_norm])
}

pub(crate) fn enqueue_mtp_moe_weights<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    plan: &MtpMoeWeightsPlan,
    layer: &MtpLayerTensors,
    store: &'env SafetensorsStore,
    packed: bool,
) -> Result<[Arc<std::sync::atomic::AtomicBool>; 2], String> {
    if let (Some(sl), Some(ts)) = (plan.shortcut_norm_w, &layer.shortcut_moe_pre_norm) {
        enqueue_bf16_tensor(pool, base, sl, store, ts)?;
    }
    enqueue_bf16_tensor(pool, base, plan.ffn_norm_w, store, &layer.ffn_norm)?;
    enqueue_linear_bf16(pool, base, plan.gate_w, store, &layer.moe.gate)?;
    enqueue_f32_vector(pool, base, plan.router_biases, store, &layer.moe.router_biases)?;
    enqueue_bf16_tensor(pool, base, plan.latent_norm_w, store, &layer.moe.routed_expert_norm)?;
    if !packed {
        match plan.proj_precision {
            DensePrecision::Bf16 => {
                enqueue_linear_bf16(pool, base, plan.down_proj_w, store, &layer.moe.routed_expert_down_proj)?;
                enqueue_linear_bf16(pool, base, plan.up_proj_w, store, &layer.moe.routed_expert_up_proj)?;
                enqueue_linear_bf16(pool, base, plan.shared_w1, store, &layer.moe.shared_w1)?;
                enqueue_linear_bf16(pool, base, plan.shared_w2, store, &layer.moe.shared_w2)?;
            }
            DensePrecision::Fp8 => {
                let sd = plan.down_proj_scale.ok_or("FP8 MTP MoE missing down_proj_scale")?;
                let su = plan.up_proj_scale.ok_or("FP8 MTP MoE missing up_proj_scale")?;
                let s1 = plan.shared_w1_scale.ok_or("FP8 MTP MoE missing shared_w1_scale")?;
                let s2 = plan.shared_w2_scale.ok_or("FP8 MTP MoE missing shared_w2_scale")?;
                enqueue_linear_fp8(pool, base, plan.down_proj_w, sd, store, &layer.moe.routed_expert_down_proj)?;
                enqueue_linear_fp8(pool, base, plan.up_proj_w, su, store, &layer.moe.routed_expert_up_proj)?;
                enqueue_linear_fp8(pool, base, plan.shared_w1, s1, store, &layer.moe.shared_w1)?;
                enqueue_linear_fp8(pool, base, plan.shared_w2, s2, store, &layer.moe.shared_w2)?;
            }
        }
    }
    let w1_norm = enqueue_mxfp4_pool(
        pool,
        base,
        plan.w1_codes,
        plan.w1_scales,
        plan.w1_extents,
        &layer.moe,
        true,
        store,
    )?;
    let w2_norm = enqueue_mxfp4_pool(
        pool,
        base,
        plan.w2_codes,
        plan.w2_scales,
        plan.w2_extents,
        &layer.moe,
        false,
        store,
    )?;
    Ok([w1_norm, w2_norm])
}

pub(crate) fn enqueue_dense_ffn_weights<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    plan: &DenseFfnWeightsPlan,
    block: &BlockSpec,
    store: &'env SafetensorsStore,
    packed: bool,
    raw: [bool;2],
) -> Result<(), String> {
    let Some(FfnSpec::Dense(DenseFfnTensors { w1, w2 })) = &block.ffn else {
        return Err(format!("block {} is not a Dense FFN block", block.block_idx));
    };
    let rd = find_read(&block.residual, ResidualConsumer::DenseFfn)?;
    let wr = find_ffn_write(&block.residual)?;
    enqueue_f32_vector(pool, base, plan.ffn_read_logit, store, &rd.read_logit)?;
    enqueue_bf16_tensor(pool, base, plan.ffn_norm_w, store, &rd.norm_weight)?;
    enqueue_f32_vector(pool, base, plan.ffn_write_logit, store, &wr.write_logit)?;
    enqueue_f32_vector(pool, base, plan.ffn_retention_logit, store, &wr.retention_logit)?;
    match plan.dense_precision {
        DensePrecision::Bf16 => {
            if !packed || raw[0] { enqueue_linear_bf16(pool, base, plan.w1, store, w1)?; }
            if !packed || raw[1] { enqueue_linear_bf16(pool, base, plan.w2, store, w2)?; }
            Ok(())
        }
        DensePrecision::Fp8 => {
            let s1 = plan.w1_scale.ok_or("FP8 Dense FFN missing w1_scale")?;
            let s2 = plan.w2_scale.ok_or("FP8 Dense FFN missing w2_scale")?;
            enqueue_linear_fp8(pool, base, plan.w1, s1, store, w1)?;
            enqueue_linear_fp8(pool, base, plan.w2, s2, store, w2)
        }
    }
}

pub(crate) fn enqueue_head_weights<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    plan: &HeadWeightsPlan,
    spec: &NemoChonkSpec,
    store: &'env SafetensorsStore,
    packed: bool,
) -> Result<(), String> {
    enqueue_f32_vector(
        pool,
        base,
        plan.final_read_logit,
        store,
        &spec.final_readout.read_logit,
    )?;
    enqueue_bf16_tensor(
        pool,
        base,
        plan.final_norm_w,
        store,
        &spec.final_readout.norm_weight,
    )?;
    if packed {
        return Ok(());
    }
    match plan.precision {
        DensePrecision::Bf16 => enqueue_bf16_tensor(pool, base, plan.output_w, store, &spec.output),
        DensePrecision::Fp8 => {
            let scale_slice = plan
                .output_w_scale
                .ok_or("FP8 target LM head missing output_w_scale")?;
            enqueue_tensor_fp8_streamed(
                pool,
                base,
                plan.output_w,
                scale_slice,
                store,
                &spec.output,
                plan.vocab_size as usize,
                plan.dim as usize,
            )
        }
    }
}

/// Streams a large BF16 `[out_rows, in_cols]` tensor (e.g., `output.weight`) into Gaudi 2
/// `fp8_143` + per-row BF16 scales directly through `direct_load::Pool::pack` in 256-row chunks
/// across worker threads with zero multi-gigabyte host Vec allocation.
// TODO(rusty-bends-overhaul): chunk offsets and byte lengths divide out_rows cleanly by 128-row
// units, match planned HBM slice lengths, and pack identically to `pack_bf16_to_fp8_with_qscale`.
#[allow(clippy::too_many_arguments)]
fn enqueue_tensor_fp8_streamed<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    w_slice: SpanSlice,
    scale_slice: SpanSlice,
    store: &'env SafetensorsStore,
    tensor: &TensorSpec,
    out_rows: usize,
    in_cols: usize,
) -> Result<(), String> {
    direct_load::check_stop()?;
    let meta = store
        .get(&tensor.name)
        .map_err(|e| format!("lookup '{}': {e}", tensor.name))?;
    if meta.shape != tensor.shape || meta.dtype != "BF16" {
        return Err(format!(
            "FP8 upload '{}': got {} {:?}, expected BF16 {:?}",
            tensor.name, meta.dtype, meta.shape, tensor.shape
        ));
    }
    let raw = store
        .tensor_bytes(&tensor.name)
        .map_err(|e| format!("read '{}': {e}", tensor.name))?
        .ok_or_else(|| format!("tensor '{}' has no mapped bytes", tensor.name))?;
    let want_w = out_rows
        .checked_mul(in_cols)
        .ok_or("FP8 target head code size overflow")?;
    let want_s = out_rows
        .checked_mul(2)
        .ok_or("FP8 target head scale size overflow")?;
    if raw.len() != want_w.checked_mul(2).ok_or("FP8 target head bf16 size overflow")? {
        return Err(format!(
            "FP8 '{}' raw BF16 bytes {} != expected {}",
            tensor.name,
            raw.len(),
            want_w * 2
        ));
    }
    if w_slice.bytes != want_w as u64 || scale_slice.bytes != want_s as u64 {
        return Err(format!(
            "FP8 '{}' planned slices ({}, {}) != expected ({want_w}, {want_s})",
            tensor.name, w_slice.bytes, scale_slice.bytes
        ));
    }
    let chunk_rows = 128usize;
    let w_chunk = chunk_rows * in_cols;
    let s_chunk = chunk_rows * 2;
    pool.pack(&tensor.name, w_slice.bind(base)?, w_chunk, move |at, out| {
        if at % in_cols != 0 || out.len() % in_cols != 0 {
            return Err(format!("unaligned FP8 head code piece at={at} len={}", out.len()));
        }
        let r0 = at / in_cols;
        let nr = out.len() / in_cols;
        let src = &raw[r0 * in_cols * 2..(r0 + nr) * in_cols * 2];
        pack_bf16_rows_fp8_into(src, nr, in_cols, Some(out), None)
    })
    .map_err(|e| e.to_string())?;
    pool.pack(
        &format!("{}.fp8_scale", tensor.name),
        scale_slice.bind(base)?,
        s_chunk,
        move |at, out| {
            if at % 2 != 0 || out.len() % 2 != 0 {
                return Err(format!("unaligned FP8 head scale piece at={at} len={}", out.len()));
            }
            let r0 = at / 2;
            let nr = out.len() / 2;
            let src = &raw[r0 * in_cols * 2..(r0 + nr) * in_cols * 2];
            pack_bf16_rows_fp8_into(src, nr, in_cols, None, Some(out))
        },
    )
    .map_err(|e| e.to_string())
}

/// Streams all weights of one Dense FFN block (`-`) from `store` into `buf` at `base_offset`.
pub fn upload_dense_ffn_weights(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    plan: &DenseFfnWeightsPlan,
    block: &BlockSpec,
    store: &SafetensorsStore,
) -> Result<(), String> {
    let Some(FfnSpec::Dense(DenseFfnTensors { w1, w2 })) = &block.ffn else {
        return Err(format!("block {} is not a Dense FFN block", block.block_idx));
    };
    let rd = find_read(&block.residual, ResidualConsumer::DenseFfn)?;
    let wr = find_ffn_write(&block.residual)?;
    upload_f32_vector(session, buf, base_offset, plan.ffn_read_logit, store, &rd.read_logit)?;
    upload_bf16_tensor(session, buf, base_offset, plan.ffn_norm_w, store, &rd.norm_weight)?;
    upload_f32_vector(session, buf, base_offset, plan.ffn_write_logit, store, &wr.write_logit)?;
    upload_f32_vector(session, buf, base_offset, plan.ffn_retention_logit, store, &wr.retention_logit)?;
    match plan.dense_precision {
        DensePrecision::Bf16 => {
            upload_linear_bf16(session, buf, base_offset, plan.w1, store, w1)?;
            upload_linear_bf16(session, buf, base_offset, plan.w2, store, w2)
        }
        DensePrecision::Fp8 => {
            let s1 = plan.w1_scale.ok_or("FP8 Dense FFN missing w1_scale")?;
            let s2 = plan.w2_scale.ok_or("FP8 Dense FFN missing w2_scale")?;
            upload_linear_fp8(session, buf, base_offset, plan.w1, s1, store, w1)?;
            upload_linear_fp8(session, buf, base_offset, plan.w2, s2, store, w2)
        }
    }
}

/// Streams final wide-residual readout, final RMSNorm weight, and LM head `output.weight`.
pub fn upload_head_weights(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    plan: &HeadWeightsPlan,
    spec: &NemoChonkSpec,
    store: &SafetensorsStore,
) -> Result<(), String> {
    upload_f32_vector(
        session,
        buf,
        base_offset,
        plan.final_read_logit,
        store,
        &spec.final_readout.read_logit,
    )?;
    upload_bf16_tensor(
        session,
        buf,
        base_offset,
        plan.final_norm_w,
        store,
        &spec.final_readout.norm_weight,
    )?;
    match plan.precision {
        DensePrecision::Bf16 => {
            upload_bf16_tensor(session, buf, base_offset, plan.output_w, store, &spec.output)
        }
        DensePrecision::Fp8 => {
            let scale_slice = plan
                .output_w_scale
                .ok_or("FP8 target LM head missing output_w_scale")?;
            let meta = store
                .get(&spec.output.name)
                .map_err(|e| format!("lookup '{}': {e}", spec.output.name))?;
            if meta.shape != spec.output.shape || meta.dtype != "BF16" {
                return Err(format!(
                    "FP8 upload '{}': got {} {:?}, expected BF16 {:?}",
                    spec.output.name, meta.dtype, meta.shape, spec.output.shape
                ));
            }
            let raw = store
                .tensor_bytes(&spec.output.name)
                .map_err(|e| format!("read '{}': {e}", spec.output.name))?
                .ok_or_else(|| format!("tensor '{}' has no mapped bytes", spec.output.name))?;
            let vocab = plan.vocab_size as usize;
            let dim = plan.dim as usize;
            const CHUNK_ROWS: usize = 4096;
            let mut w_buf = vec![0u8; CHUNK_ROWS.min(vocab) * dim];
            let mut s_buf = vec![0u8; CHUNK_ROWS.min(vocab) * 2];
            let mut r0 = 0usize;
            while r0 < vocab {
                direct_load::check_stop()?;
                let nr = (vocab - r0).min(CHUNK_ROWS);
                let src = &raw[r0 * dim * 2..(r0 + nr) * dim * 2];
                let w_part = &mut w_buf[..nr * dim];
                let s_part = &mut s_buf[..nr * 2];
                pack_bf16_rows_fp8_into(src, nr, dim, Some(w_part), Some(s_part))?;
                direct_load::upload(
                    session,
                    buf,
                    base_offset + plan.output_w.offset + (r0 * dim) as u64,
                    w_part,
                )
                .map_err(|e| e.to_string())?;
                direct_load::upload(
                    session,
                    buf,
                    base_offset + scale_slice.offset + (r0 * 2) as u64,
                    s_part,
                )
                .map_err(|e| e.to_string())?;
                r0 += nr;
            }
            if raw.len() >= (1 << 20) {
                crate::safetensors::advise_dontneed(raw);
            }
            Ok(())
        }
    }
}
