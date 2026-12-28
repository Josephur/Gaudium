//! The same weights built on host threads and queued for the card.
use super::*;

pub(super) fn build_padded_bf16(
    pad_rows: u32,
    slice_bytes: u64,
    store: &SafetensorsStore,
    linear: &LinearWeightSpec,
) -> Result<Vec<u8>, String> {
    let t = &linear.weight;
    let meta = store
        .get(&t.name)
        .map_err(|e| format!("lookup '{}': {e}", t.name))?;
    if meta.dtype != "BF16" || meta.shape != t.shape {
        return Err(format!(
            "tensor '{}' ({} {:?}) != expected BF16 {:?}",
            t.name, meta.dtype, meta.shape, t.shape
        ));
    }
    let raw = store
        .tensor_bytes(&t.name)
        .map_err(|e| format!("read '{}': {e}", t.name))?
        .ok_or_else(|| format!("tensor '{}' has no mapped bytes", t.name))?;
    let expect_bytes = u64::from(pad_rows) * linear.in_features * 2;
    if slice_bytes != expect_bytes || (raw.len() as u64) > expect_bytes {
        return Err(format!(
            "padded tensor '{}' raw {} B / slice {} B != expected {expect_bytes} B",
            t.name,
            raw.len(),
            slice_bytes
        ));
    }
    let mut padded = vec![0u8; expect_bytes as usize];
    padded[..raw.len()].copy_from_slice(raw);
    if raw.len() >= (1 << 20) {
        crate::safetensors::advise_dontneed(raw);
    }
    Ok(padded)
}

pub(super) fn build_f32_pad64(
    slice_bytes: u64,
    store: &SafetensorsStore,
    tensor: &TensorSpec,
) -> Result<[u8; 64 * 4], String> {
    let meta = store
        .get(&tensor.name)
        .map_err(|e| format!("lookup '{}': {e}", tensor.name))?;
    let raw = store
        .tensor_bytes(&tensor.name)
        .map_err(|e| format!("read '{}': {e}", tensor.name))?
        .ok_or_else(|| format!("tensor '{}' has no mapped bytes", tensor.name))?;
    if slice_bytes != 64 * 4 {
        return Err(format!(
            "tensor '{}' slice {} invalid for f32[64]",
            tensor.name, slice_bytes
        ));
    }
    let mut out = [0u8; 64 * 4];
    match meta.dtype.as_str() {
        "BF16" => {
            let n = raw.len() / 2;
            if n > 64 {
                return Err(format!("tensor '{}' BF16 len {n} > 64", tensor.name));
            }
            for i in 0..n {
                let f = bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
                out[4 * i..4 * i + 4].copy_from_slice(&f.to_le_bytes());
            }
        }
        "F32" => {
            if raw.len() > 64 * 4 {
                return Err(format!("tensor '{}' F32 bytes {} > 256", tensor.name, raw.len()));
            }
            out[..raw.len()].copy_from_slice(raw);
        }
        other => {
            return Err(format!(
                "tensor '{}' unsupported dtype '{other}' for f32[64]",
                tensor.name
            ));
        }
    }
    Ok(out)
}

pub(super) fn build_gdp_conv_tc(
    block_idx: usize,
    expected_bytes: u64,
    gdp: &GdpBlockTensors,
    store: &SafetensorsStore,
) -> Result<Vec<u8>, String> {
    let q_raw = store
        .tensor_bytes(&gdp.q_conv1d.name)
        .map_err(|e| format!("read '{}': {e}", gdp.q_conv1d.name))?
        .ok_or("missing q_conv1d bytes")?;
    let k_raw = store
        .tensor_bytes(&gdp.k_conv1d.name)
        .map_err(|e| format!("read '{}': {e}", gdp.k_conv1d.name))?
        .ok_or("missing k_conv1d bytes")?;
    let v_raw = store
        .tensor_bytes(&gdp.v_conv1d.name)
        .map_err(|e| format!("read '{}': {e}", gdp.v_conv1d.name))?
        .ok_or("missing v_conv1d bytes")?;
    let q_ch = q_raw.len() / 8;
    let k_ch = k_raw.len() / 8;
    let v_ch = v_raw.len() / 8;
    let c_conv = q_ch + k_ch + v_ch;
    if (c_conv * 4 * 2) as u64 != expected_bytes {
        return Err(format!(
            "GDP block {block_idx} conv_w size {} != planned {expected_bytes}",
            c_conv * 8
        ));
    }
    let mut conv_tc = vec![0u8; c_conv * 4 * 2];
    for tap in 0..4 {
        let row_off = tap * c_conv * 2;
        for c in 0..q_ch {
            let s = (c * 4 + tap) * 2;
            let d = row_off + c * 2;
            conv_tc[d..d + 2].copy_from_slice(&q_raw[s..s + 2]);
        }
        for c in 0..k_ch {
            let s = (c * 4 + tap) * 2;
            let d = row_off + (q_ch + c) * 2;
            conv_tc[d..d + 2].copy_from_slice(&k_raw[s..s + 2]);
        }
        for c in 0..v_ch {
            let s = (c * 4 + tap) * 2;
            let d = row_off + (q_ch + k_ch + c) * 2;
            conv_tc[d..d + 2].copy_from_slice(&v_raw[s..s + 2]);
        }
    }
    Ok(conv_tc)
}

pub(super) fn enqueue_linear_bf16_padded<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    slice: SpanSlice,
    pad_rows: u32,
    store: &'env SafetensorsStore,
    linear: &LinearWeightSpec,
) -> Result<(), String> {
    direct_load::check_stop()?;
    let padded = build_padded_bf16(pad_rows, slice.bytes, store, linear)?;
    pool.copy(&linear.weight.name, slice.bind(base)?, padded)
        .map_err(|e| e.to_string())
}

pub(super) fn enqueue_f32_pad64<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    slice: SpanSlice,
    store: &'env SafetensorsStore,
    tensor: &TensorSpec,
) -> Result<(), String> {
    direct_load::check_stop()?;
    let out = build_f32_pad64(slice.bytes, store, tensor)?;
    pool.copy(&tensor.name, slice.bind(base)?, out.to_vec())
        .map_err(|e| e.to_string())
}

pub(super) fn enqueue_gdp_weights<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    plan: &GdpWeightsPlan,
    block: &BlockSpec,
    gdp: &GdpBlockTensors,
    store: &'env SafetensorsStore,
    packed: bool,
) -> Result<(), String> {
    let rd = block
        .residual
        .reads
        .iter()
        .find(|r| r.consumer == ResidualConsumer::Mixer)
        .ok_or_else(|| format!("GDP block {} missing mixer residual read", block.block_idx))?;
    let wr = block
        .residual
        .writes
        .first()
        .ok_or_else(|| format!("GDP block {} missing mixer residual write", block.block_idx))?;

    enqueue_f32_vector(pool, base, plan.mixer_read_logit, store, &rd.read_logit)?;
    enqueue_tensor_raw(pool, base, plan.mixer_norm_w, store, &rd.norm_weight)?;
    enqueue_f32_vector(pool, base, plan.mixer_write_logit, store, &wr.write_logit)?;
    enqueue_f32_vector(pool, base, plan.mixer_retention_logit, store, &wr.retention_logit)?;

    if !packed {
        match plan.proj_precision {
            DensePrecision::Bf16 => {
                enqueue_linear_bf16(pool, base, plan.wq, store, &gdp.wq)?;
                enqueue_linear_bf16(pool, base, plan.wk, store, &gdp.wk)?;
                enqueue_linear_bf16(pool, base, plan.wv, store, &gdp.wv)?;
                enqueue_linear_bf16(pool, base, plan.wo_gate, store, &gdp.wo_gate)?;
                enqueue_linear_bf16(pool, base, plan.wo, store, &gdp.wo)?;
            }
            DensePrecision::Fp8 => {
                let sq = plan.wq_scale.ok_or("FP8 GDP missing wq_scale")?;
                let sk = plan.wk_scale.ok_or("FP8 GDP missing wk_scale")?;
                let sv = plan.wv_scale.ok_or("FP8 GDP missing wv_scale")?;
                let sg = plan.wo_gate_scale.ok_or("FP8 GDP missing wo_gate_scale")?;
                let so = plan.wo_scale.ok_or("FP8 GDP missing wo_scale")?;
                enqueue_linear_fp8(pool, base, plan.wq, sq, store, &gdp.wq)?;
                enqueue_linear_fp8(pool, base, plan.wk, sk, store, &gdp.wk)?;
                enqueue_linear_fp8(pool, base, plan.wv, sv, store, &gdp.wv)?;
                enqueue_linear_fp8(pool, base, plan.wo_gate, sg, store, &gdp.wo_gate)?;
                enqueue_linear_fp8(pool, base, plan.wo, so, store, &gdp.wo)?;
            }
        }
        enqueue_linear_bf16_padded(pool, base, plan.w_decay_pad, plan.decay_pad_rows, store, &gdp.w_decay)?;
        enqueue_linear_bf16_padded(pool, base, plan.w_beta_pad, plan.beta_pad_rows, store, &gdp.w_beta)?;
    }
    let conv_tc = build_gdp_conv_tc(block.block_idx, plan.conv_w.bytes, gdp, store)?;
    pool.copy(&gdp.q_conv1d.name, plan.conv_w.bind(base)?, conv_tc)
        .map_err(|e| e.to_string())?;

    enqueue_f32_pad64(pool, base, plan.a_log, store, &gdp.decay_a_log)?;
    enqueue_f32_pad64(pool, base, plan.dt_bias, store, &gdp.decay_dt_bias)?;
    enqueue_tensor_raw(pool, base, plan.o_norm, store, &gdp.o_norm)
}

pub(super) fn enqueue_indexer_weights<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    plan: &IndexerWeightsPlan,
    idx: &IndexerTensors,
    store: &'env SafetensorsStore,
    packed: bool,
) -> Result<(), String> {
    enqueue_tensor_raw(pool, base, plan.q_input_norm_w, store, &idx.q_input_norm_weight)?;
    enqueue_tensor_raw(pool, base, plan.q_input_norm_b, store, &idx.q_input_norm_bias)?;
    if !packed {
        enqueue_linear_bf16(pool, base, plan.wq_b, store, &idx.wq_b)?;
        enqueue_linear_bf16(pool, base, plan.wk, store, &idx.wk)?;
    }
    enqueue_linear_bf16_padded(
        pool,
        base,
        plan.weights_proj_pad,
        plan.weights_proj_pad_rows,
        store,
        &idx.weights_proj,
    )?;
    enqueue_tensor_raw(pool, base, plan.k_norm_w, store, &idx.k_norm_weight)?;
    enqueue_tensor_raw(pool, base, plan.k_norm_b, store, &idx.k_norm_bias)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn enqueue_sparse_mqa_weights<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    plan: &SparseMqaWeightsPlan,
    trunk_block: Option<&BlockSpec>,
    attn_norm_override: Option<&TensorSpec>,
    mqa: &SparseMqaBlockTensors,
    store: &'env SafetensorsStore,
    packed: bool,
) -> Result<(), String> {
    if let Some(block) = trunk_block {
        let rd = block
            .residual
            .reads
            .iter()
            .find(|r| r.consumer == ResidualConsumer::Mixer)
            .ok_or_else(|| format!("SparseMqa block {} missing mixer read", block.block_idx))?;
        let wr = block
            .residual
            .writes
            .first()
            .ok_or_else(|| format!("SparseMqa block {} missing mixer write", block.block_idx))?;
        enqueue_f32_vector(
            pool,
            base,
            plan.mixer_read_logit.ok_or("missing mixer_read_logit slice")?,
            store,
            &rd.read_logit,
        )?;
        enqueue_tensor_raw(pool, base, plan.mixer_norm_w, store, &rd.norm_weight)?;
        enqueue_f32_vector(
            pool,
            base,
            plan.mixer_write_logit.ok_or("missing mixer_write_logit slice")?,
            store,
            &wr.write_logit,
        )?;
        enqueue_f32_vector(
            pool,
            base,
            plan.mixer_retention_logit
                .ok_or("missing mixer_retention_logit slice")?,
            store,
            &wr.retention_logit,
        )?;
    } else if let Some(norm_t) = attn_norm_override {
        enqueue_tensor_raw(pool, base, plan.mixer_norm_w, store, norm_t)?;
    }

    if !packed {
        match plan.proj_precision {
            DensePrecision::Bf16 => {
                enqueue_linear_bf16(pool, base, plan.wq, store, &mqa.wq)?;
                enqueue_linear_bf16(pool, base, plan.wk, store, &mqa.wk)?;
                enqueue_linear_bf16(pool, base, plan.wv, store, &mqa.wv)?;
                enqueue_linear_bf16(pool, base, plan.wo, store, &mqa.wo)?;
            }
            DensePrecision::Fp8 => {
                let sq = plan.wq_scale.ok_or("FP8 SparseMqa missing wq_scale")?;
                let sk = plan.wk_scale.ok_or("FP8 SparseMqa missing wk_scale")?;
                let sv = plan.wv_scale.ok_or("FP8 SparseMqa missing wv_scale")?;
                let so = plan.wo_scale.ok_or("FP8 SparseMqa missing wo_scale")?;
                enqueue_linear_fp8(pool, base, plan.wq, sq, store, &mqa.wq)?;
                enqueue_linear_fp8(pool, base, plan.wk, sk, store, &mqa.wk)?;
                enqueue_linear_fp8(pool, base, plan.wv, sv, store, &mqa.wv)?;
                enqueue_linear_fp8(pool, base, plan.wo, so, store, &mqa.wo)?;
            }
        }
    }

    if let (Some(isl), Some(ipl), Some(idx_t)) = (&plan.indexer_slice, &plan.indexer, &mqa.indexer) {
        enqueue_indexer_weights(pool, isl.bind(base)?, ipl, idx_t, store, packed)?;
    }
    Ok(())
}

pub(super) fn enqueue_mtp_weights<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    plan: &MtpWeightsPlan,
    mtp_w: &MtpWeightsSpec,
    store: &'env SafetensorsStore,
    with_experts: bool,
    packed: bool,
) -> Result<Vec<[Arc<std::sync::atomic::AtomicBool>; 2]>, String> {
    enqueue_tensor_raw(pool, base, plan.norm_e, store, &mtp_w.norm_e)?;
    enqueue_tensor_raw(pool, base, plan.norm_h, store, &mtp_w.norm_h)?;
    if !packed {
        match plan.proj_precision {
            DensePrecision::Bf16 => enqueue_linear_bf16(pool, base, plan.linear, store, &mtp_w.linear)?,
            DensePrecision::Fp8 => {
                let sl = plan.linear_scale.ok_or("FP8 MTP missing linear_scale")?;
                enqueue_linear_fp8(pool, base, plan.linear, sl, store, &mtp_w.linear)?;
            }
        }
    }
    enqueue_tensor_raw(pool, base, plan.norm, store, &mtp_w.norm)?;
    let mut mtp_norms = Vec::with_capacity(plan.layers.len());
    for ((l_slice, l_plan), l_spec) in plan.layers.iter().zip(&mtp_w.layers) {
        let l_base = l_slice.bind(base)?;
        enqueue_sparse_mqa_weights(
            pool,
            l_plan.attn_slice.bind(l_base)?,
            &l_plan.attn,
            None,
            Some(&l_spec.attention_norm),
            &l_spec.attention,
            store,
            packed,
        )?;
        mtp_norms.push(if with_experts {
            enqueue_mtp_moe_weights(pool, l_plan.moe_slice.bind(l_base)?, &l_plan.moe, l_spec, store, packed)?
        } else {
            Default::default()
        });
    }
    Ok(mtp_norms)
}
