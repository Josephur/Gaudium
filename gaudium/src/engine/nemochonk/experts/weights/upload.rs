//! Synchronous tensor upload helpers, MoE weight upload, and live-expert scan/upload.

use super::*;

/// Expands packed little-endian BF16 bytes into exact little-endian F32 bytes (`bits << 16`).
// TODO(rusty-bends-overhaul): output length is exactly 2 * raw.len() and preserves every finite/NaN value.
pub(crate) fn widen_bf16_to_f32_bytes(raw: &[u8]) -> Result<Vec<u8>, String> {
    if raw.len() % 2 != 0 {
        return Err(format!("BF16 payload byte length {} is odd", raw.len()));
    }
    let mut f32_bytes = Vec::with_capacity(raw.len() * 2);
    for chunk in raw.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        let f = f32::from_bits(u32::from(bits) << 16);
        f32_bytes.extend_from_slice(&f.to_le_bytes());
    }
    Ok(f32_bytes)
}

/// Uploads a small 1D F32 vector (e.g. wide-residual `read_logit`, `write_logit`, `retention_logit`
/// stored as `BF16` in real Nano & Flash checkpoints, or `F32` `router_biases`) into an HBM F32
/// span (`numel * 4` bytes). Accepts either `"F32"` or `"BF16"` on disk and widens BF16 exactly.
pub(crate) fn upload_f32_vector(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    slice: SpanSlice,
    store: &SafetensorsStore,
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
            direct_load::upload(session, buf, base_offset + slice.offset, &f32_bytes)
                .map_err(|e| e.to_string())
        }
        "F32" => store.stream_tensor_bytes(&tensor.name, |bytes| {
            if bytes.len() as u64 != slice.bytes {
                return Err(format!(
                    "tensor '{}' F32 byte length {} != planned {}",
                    tensor.name,
                    bytes.len(),
                    slice.bytes
                ));
            }
            direct_load::upload(session, buf, base_offset + slice.offset, bytes)
                .map_err(|e| e.to_string())
        }),
        other => Err(format!(
            "tensor '{}' dtype {other} cannot upload into F32 HBM vector (expected F32 or BF16)",
            tensor.name
        )),
    }
}

/// Uploads a BF16 tensor directly from `store` into `buf` at `base_offset + slice.offset`,
/// checking exact dtype, shape, and byte length, and advises `MADV_DONTNEED` on large mapped
/// tensors after PDMA upload so parallel multi-card loads keep host RSS bounded.
pub(crate) fn upload_bf16_tensor(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    slice: SpanSlice,
    store: &SafetensorsStore,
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
    store.stream_tensor_bytes(&tensor.name, |bytes| {
        if bytes.len() as u64 != slice.bytes {
            return Err(format!(
                "tensor '{}' byte length {} != planned {}",
                tensor.name,
                bytes.len(),
                slice.bytes
            ));
        }
        let res = direct_load::upload(session, buf, base_offset + slice.offset, bytes)
            .map_err(|e| e.to_string());
        if bytes.len() >= (1 << 20) {
            crate::safetensors::advise_dontneed(bytes);
        }
        res
    })
}

/// Uploads either an F32 vector (widening BF16 on disk if `slice.bytes == 2 * raw_bytes`) or a
/// BF16 tensor directly from `store` into `buf`.
pub(crate) fn upload_tensor_raw(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    slice: SpanSlice,
    store: &SafetensorsStore,
    tensor: &TensorSpec,
) -> Result<(), String> {
    let meta = store
        .get(&tensor.name)
        .map_err(|e| format!("lookup '{}': {e}", tensor.name))?;
    if meta.dtype == "F32" || (meta.dtype == "BF16" && slice.bytes == (meta.nbytes as u64).saturating_mul(2)) {
        upload_f32_vector(session, buf, base_offset, slice, store, tensor)
    } else {
        upload_bf16_tensor(session, buf, base_offset, slice, store, tensor)
    }
}

pub(crate) fn upload_linear_bf16(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    slice: SpanSlice,
    store: &SafetensorsStore,
    linear: &LinearWeightSpec,
) -> Result<(), String> {
    upload_bf16_tensor(session, buf, base_offset, slice, store, &linear.weight)
}

/// Converts and uploads a dense BF16 linear projection to Gaudi 2 `fp8_143` + BF16 per-row scales,
/// validating and utilizing the checkpoint's stored `qscale_weight` whenever present.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_linear_fp8(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    w_slice: SpanSlice,
    scale_slice: SpanSlice,
    store: &SafetensorsStore,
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
    if w8.len() as u64 != w_slice.bytes {
        return Err(format!(
            "FP8 '{}' packed bytes {} != planned {}",
            linear.weight.name,
            w8.len(),
            w_slice.bytes
        ));
    }
    let scale_bytes: Vec<u8> = scales_bf16
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    if scale_bytes.len() as u64 != scale_slice.bytes {
        return Err(format!(
            "FP8 '{}' scale bytes {} != planned {}",
            linear.weight.name,
            scale_bytes.len(),
            scale_slice.bytes
        ));
    }
    direct_load::upload(session, buf, base_offset + w_slice.offset, &w8)
        .map_err(|e| e.to_string())?;
    direct_load::upload(session, buf, base_offset + scale_slice.offset, &scale_bytes)
        .map_err(|e| e.to_string())
}

pub(super) fn find_read<'a>(flow: &'a BlockResidualFlow, who: ResidualConsumer) -> Result<&'a ResidualReadRef, String> {
    flow.reads
        .iter()
        .find(|r| r.consumer == who)
        .ok_or_else(|| format!("missing residual reader for {who:?}"))
}

pub(super) fn find_ffn_write(flow: &BlockResidualFlow) -> Result<&ResidualWriteRef, String> {
    flow.writes
        .last()
        .ok_or_else(|| "missing FFN residual writer".to_string())
}

/// Streams and packs all weights of one Shortcut Latent MoE block from `store` into `buf` at
/// `base_offset`. Packs MXFP4 experts in small chunks (`<= 16` experts at a time) so host RAM
/// stays bounded even for Flash (`E = 512`).
pub fn upload_moe_block_weights(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    plan: &MoeWeightsPlan,
    block: &BlockSpec,
    store: &SafetensorsStore,
) -> Result<(), String> {
    upload_moe_block_weights_checked(session, buf, base_offset, plan, block, store).map(|_| ())
}

/// Like [`upload_moe_block_weights`], additionally returning `[w1_all_normal, w2_all_normal]`
/// indicating whether every uploaded UE8M0 scale byte in each pool lies strictly in `[2, 252]`
/// (unlocking the zero-scalar-load fast MXFP4 decode flag `1 << 30`).
pub fn upload_moe_block_weights_checked(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    plan: &MoeWeightsPlan,
    block: &BlockSpec,
    store: &SafetensorsStore,
) -> Result<[bool; 2], String> {
    let Some(FfnSpec::ShortcutMoe(moe)) = &block.ffn else {
        return Err(format!("block {} is not a ShortcutMoe block", block.block_idx));
    };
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

    let w1_norm = upload_mxfp4_pool(
        session,
        buf,
        base_offset,
        plan.w1_codes,
        plan.w1_scales,
        plan.w1_extents,
        moe,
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
        moe,
        false,
        store,
    )?;
    Ok([w1_norm, w2_norm])
}

/// Scans all `E` experts of a Shortcut Latent MoE pool in parallel on host to identify exact
/// dead channels (`w1[j,:] == ±0.0` or `w2[:,j] == ±0.0` with all scales finite `< 253`).
fn scan_expert_pool_live_weights(
    block_idx: usize,
    num_experts: u32,
    expert_hidden_dim: u32,
    latent_dim: u32,
    moe: &MoeBlockTensors,
    store: &SafetensorsStore,
    threads: usize,
) -> Result<MoeLiveScan, String> {
    let e_cnt = num_experts as usize;
    let d_exp = expert_hidden_dim as usize;
    let d_lat = latent_dim as usize;

    let slices = expert_slices(moe, store, e_cnt)?;
    let per = e_cnt.div_ceil(threads).max(1);
    let mut results: Vec<Option<LiveExpertScan>> = (0..e_cnt).map(|_| None).collect();
    crate::threads::scope_result(|sc| -> Result<(), String> {
        let mut handles = Vec::new();
        for (chunk_idx, out_chunk) in results.chunks_mut(per).enumerate() {
            let e0 = chunk_idx * per;
            let src = &slices[e0..e0 + out_chunk.len()];
            handles.push(sc.spawn(move || -> Result<(), String> {
                for (i, &(w1c, w1s, w2c, w2s)) in src.iter().enumerate() {
                    out_chunk[i] = Some(scan_mxfp4_live_expert(
                        w1c,
                        w1s,
                        w2c,
                        w2s,
                        d_exp,
                        d_lat,
                        NibbleOrder::Interleaved,
                    )?);
                }
                Ok(())
            }));
        }
        for h in handles {
            crate::threads::wait(h)
                .map_err(|_| "MXFP4 live scan thread panicked".to_string())??;
        }
        Ok(())
    })?;

    let experts: Vec<LiveExpertScan> = results
        .into_iter()
        .map(|o| o.expect("all experts scanned"))
        .collect();
    summarize(block_idx, num_experts, expert_hidden_dim, experts)
}

fn scan_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 32)
}

/// The totals over the experts of one pool, and what the packed rows take their sizes from.
pub(super) fn summarize(
    block_idx: usize,
    num_experts: u32,
    expert_hidden_dim: u32,
    experts: Vec<LiveExpertScan>,
) -> Result<MoeLiveScan, String> {
    let mut total_w1_tiles = 0u32;
    let mut total_w2_pairs = 0u32;
    let mut min_live = u32::MAX;
    let mut max_live = 0u32;
    let mut sum_live = 0u64;
    let mut w1_norm = true;
    let mut w2_norm = true;
    for ex in &experts {
        let nl = ex.live_j.len() as u32;
        total_w1_tiles = total_w1_tiles
            .checked_add(ex.tiles_live)
            .ok_or("total_w1_tiles overflow")?;
        total_w2_pairs = total_w2_pairs
            .checked_add(ex.pairs_live)
            .ok_or("total_w2_pairs overflow")?;
        min_live = min_live.min(nl);
        max_live = max_live.max(nl);
        sum_live += u64::from(nl);
        w1_norm &= ex.w1_scales_normal;
        w2_norm &= ex.w2_scales_normal;
    }
    let d_exp_live = round_d_exp_live(max_live, expert_hidden_dim);
    let full_w1_tiles = num_experts * (expert_hidden_dim / 256);
    let full_w2_pairs = num_experts * (expert_hidden_dim / 2);
    let worth_compacting = total_w1_tiles > 0
        && total_w2_pairs > 0
        && (total_w1_tiles < full_w1_tiles || total_w2_pairs < full_w2_pairs);

    Ok(MoeLiveScan {
        block_idx,
        d_exp_orig: expert_hidden_dim,
        d_exp_live,
        total_w1_tiles,
        total_w2_pairs,
        scales_normal: [w1_norm, w2_norm],
        min_live: if experts.is_empty() { 0 } else { min_live },
        max_live,
        sum_live,
        experts,
        worth_compacting,
    })
}

/// Scans all `E` experts of a Shortcut Latent MoE block in parallel on host to identify exact
/// dead channels (`w1[j,:] == ±0.0` or `w2[:,j] == ±0.0` with all scales finite `< 253`).
pub fn scan_moe_live_weights(
    plan: &MoeWeightsPlan,
    block: &BlockSpec,
    store: &SafetensorsStore,
) -> Result<MoeLiveScan, String> {
    scan_with_threads(plan, block, store, scan_threads())
}

/// [`scan_moe_live_weights`] on at most `threads` threads.
pub(super) fn scan_with_threads(
    plan: &MoeWeightsPlan,
    block: &BlockSpec,
    store: &SafetensorsStore,
    threads: usize,
) -> Result<MoeLiveScan, String> {
    let Some(FfnSpec::ShortcutMoe(moe)) = &block.ffn else {
        return Err(format!("block {} is not a ShortcutMoe block", block.block_idx));
    };
    scan_expert_pool_live_weights(
        plan.block_idx,
        plan.num_experts,
        plan.expert_hidden_dim,
        plan.latent_dim,
        moe,
        store,
        threads,
    )
}

/// Scans all `E` experts of a single-stream MTP MoE layer (`mtp_layers.{i}`) in parallel on host
/// for V2 FP8-143 living-row compaction (`GAUDIUM_NEMO_MTP_MOE_V2=1`).
pub fn scan_mtp_moe_live_weights(
    plan: &MtpMoeWeightsPlan,
    layer: &MtpLayerTensors,
    store: &SafetensorsStore,
) -> Result<MoeLiveScan, String> {
    scan_mtp_with_threads(plan, layer, store, scan_threads())
}

pub(crate) fn scan_mtp_with_threads(
    plan: &MtpMoeWeightsPlan,
    layer: &MtpLayerTensors,
    store: &SafetensorsStore,
    threads: usize,
) -> Result<MoeLiveScan, String> {
    scan_expert_pool_live_weights(
        plan.layer_idx,
        plan.num_experts,
        plan.expert_hidden_dim,
        plan.latent_dim,
        &layer.moe,
        store,
        threads,
    )
}

/// Uploads all weights of a dead-channel-compacted Shortcut Latent MoE block from `store` into
/// `buf` at `base_offset`, streaming in chunks of `<= 16` experts so host staging stays bounded.
pub fn upload_moe_block_weights_live(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    live_plan: &MoeLiveWeightsPlan,
    scan: &MoeLiveScan,
    block: &BlockSpec,
    store: &SafetensorsStore,
) -> Result<[bool; 2], String> {
    let Some(FfnSpec::ShortcutMoe(moe)) = &block.ffn else {
        return Err(format!("block {} is not a ShortcutMoe block", block.block_idx));
    };
    let plan = &live_plan.base;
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

    // Build and upload `exp_meta [4, E]` and `blk_off [nblk2 + 1, E]`.
    let e_cnt = plan.num_experts as usize;
    let d_exp = plan.expert_hidden_dim as usize;
    let d_lat = plan.latent_dim as usize;
    let nt2 = d_lat / 256;
    let rb1 = d_lat / 2;
    let rs1 = d_lat / 32;
    let rs2 = d_exp / 32;
    let w1_tile_c_bytes = 256 * rb1;
    let w1_tile_s_bytes = 256 * rs1;
    let total_w2_pairs = live_plan.total_w2_pairs as usize;

    let mut exp_meta_i32 = Vec::with_capacity(e_cnt * 4);
    let mut blk_off_i32 = Vec::with_capacity(e_cnt * (rs2 + 1));
    let mut w1_tile_offs = Vec::with_capacity(e_cnt);
    let mut w2_pair_offs = Vec::with_capacity(e_cnt);
    let mut cur_t = 0u32;
    let mut cur_p = 0u32;
    for ex in &scan.experts {
        w1_tile_offs.push(cur_t);
        w2_pair_offs.push(cur_p);
        exp_meta_i32.push(cur_t as i32);
        exp_meta_i32.push(ex.tiles_live as i32);
        exp_meta_i32.push(cur_p as i32);
        exp_meta_i32.push(ex.live_j.len() as i32);
        cur_t += ex.tiles_live;
        cur_p += ex.pairs_live;
        blk_off_i32.extend_from_slice(&ex.blk_off);
    }
    let exp_meta_bytes: Vec<u8> = exp_meta_i32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let blk_off_bytes: Vec<u8> = blk_off_i32.iter().flat_map(|v| v.to_le_bytes()).collect();
    direct_load::upload(session, buf, base_offset + live_plan.exp_meta.offset, &exp_meta_bytes)
        .map_err(|e| e.to_string())?;
    direct_load::upload(session, buf, base_offset + live_plan.blk_off.offset, &blk_off_bytes)
        .map_err(|e| e.to_string())?;

    // Stream-pack and upload `w1_codes_live`, `w1_scales_live`, `w2_codes_live`, and `w2_scales`
    // in chunks of 16 experts (single pass over each expert's safetensors bytes!).
    let chunk = 16usize;
    for e0 in (0..e_cnt).step_by(chunk) {
        direct_load::check_stop()?;
        let n = (e_cnt - e0).min(chunk);
        let chunk_w1_tiles: usize = scan.experts[e0..e0 + n]
            .iter()
            .map(|ex| ex.tiles_live as usize)
            .sum();
        let chunk_w2_pairs: usize = scan.experts[e0..e0 + n]
            .iter()
            .map(|ex| ex.pairs_live as usize)
            .sum();

        let mut dst_w1_c = vec![0u8; chunk_w1_tiles * w1_tile_c_bytes];
        let mut dst_w1_s = vec![0u8; chunk_w1_tiles * w1_tile_s_bytes];
        let mut dst_w2_c_tiles: Vec<Vec<u8>> = (0..nt2)
            .map(|_| vec![0u8; chunk_w2_pairs * 256])
            .collect();
        let mut dst_w2_s = vec![0u8; n * nt2 * 256 * rs2];

        let mut local_t = 0usize;
        let mut local_p = 0usize;
        for local in 0..n {
            let e = e0 + local;
            let eu = e as u64;
            let ex = &scan.experts[e];
            let get_u8 = |name: &str| -> Result<&[u8], String> {
                store
                    .tensor_bytes(name)
                    .map_err(|err| format!("read '{name}': {err}"))?
                    .ok_or_else(|| format!("'{name}' has no mapped bytes"))
            };
            let w1c = get_u8(&moe.experts.w1_weight_name(eu))?;
            let w1s = get_u8(&moe.experts.w1_scale_name(eu))?;
            let w2c = get_u8(&moe.experts.w2_weight_name(eu))?;
            let w2s = get_u8(&moe.experts.w2_scale_name(eu))?;

            let tl = ex.tiles_live as usize;
            if tl > 0 {
                pack_mxfp4_live_w1_into(
                    w1c,
                    w1s,
                    d_exp,
                    d_lat,
                    &ex.live_j,
                    NibbleOrder::Interleaved,
                    &mut dst_w1_c[local_t * w1_tile_c_bytes..(local_t + tl) * w1_tile_c_bytes],
                    &mut dst_w1_s[local_t * w1_tile_s_bytes..(local_t + tl) * w1_tile_s_bytes],
                )?;
                local_t += tl;
            }

            let pl = ex.pairs_live as usize;
            for tt in 0..nt2 {
                let s_off = (local * nt2 + tt) * 256 * rs2;
                pack_mxfp4_live_w2_tile_into(
                    w2c,
                    w2s,
                    d_lat,
                    d_exp,
                    tt,
                    &ex.live_j,
                    NibbleOrder::Interleaved,
                    &mut dst_w2_c_tiles[tt][local_p * 256..(local_p + pl) * 256],
                    &mut dst_w2_s[s_off..s_off + 256 * rs2],
                )?;
            }
            local_p += pl;
        }

        if !dst_w1_c.is_empty() {
            let t0 = w1_tile_offs[e0] as u64;
            direct_load::upload(
                session,
                buf,
                base_offset + live_plan.w1_codes_live.offset + t0 * (w1_tile_c_bytes as u64),
                &dst_w1_c,
            )
            .map_err(|e| e.to_string())?;
            direct_load::upload(
                session,
                buf,
                base_offset + live_plan.w1_scales_live.offset + t0 * (w1_tile_s_bytes as u64),
                &dst_w1_s,
            )
            .map_err(|e| e.to_string())?;
        }
        if chunk_w2_pairs > 0 {
            let p0 = w2_pair_offs[e0] as u64;
            for (tt, tile_buf) in dst_w2_c_tiles.iter().enumerate() {
                let off = ((tt as u64) * (total_w2_pairs as u64) + p0) * 256;
                direct_load::upload(
                    session,
                    buf,
                    base_offset + live_plan.w2_codes_live.offset + off,
                    tile_buf,
                )
                .map_err(|e| e.to_string())?;
            }
        }
        let s2_off = (e0 as u64) * (nt2 as u64) * 256 * (rs2 as u64);
        direct_load::upload(
            session,
            buf,
            base_offset + live_plan.w2_scales.offset + s2_off,
            &dst_w2_s,
        )
        .map_err(|e| e.to_string())?;
    }

    Ok(scan.scales_normal)
}



fn expert_slices<'a>(
    moe: &MoeBlockTensors, store: &'a SafetensorsStore, e_cnt: usize,
) -> Result<Vec<(&'a [u8], &'a [u8], &'a [u8], &'a [u8])>, String> {
    let mut slices: Vec<(&[u8], &[u8], &[u8], &[u8])> = Vec::with_capacity(e_cnt);
    for e in 0..e_cnt {
        let eu = e as u64;
        let get_u8 = |name: &str| -> Result<&[u8], String> {
            let meta = store.get(name).map_err(|err| format!("lookup '{name}': {err}"))?;
            if meta.dtype != "U8" {
                return Err(format!("MXFP4 tensor '{name}' must be U8, got {}", meta.dtype));
            }
            store
                .tensor_bytes(name)
                .map_err(|err| format!("read '{name}': {err}"))?
                .ok_or_else(|| format!("'{name}' has no mapped bytes"))
        };
        let w1c = get_u8(&moe.experts.w1_weight_name(eu))?;
        let w1s = get_u8(&moe.experts.w1_scale_name(eu))?;
        let w2c = get_u8(&moe.experts.w2_weight_name(eu))?;
        let w2s = get_u8(&moe.experts.w2_scale_name(eu))?;
        slices.push((w1c, w1s, w2c, w2s));
    }

    Ok(slices)
}

/// Like [`scan_moe_live_weights`], running across the shared `direct_load::Pool`'s existing
/// worker threads (zero extra OS threads; respects `--load-threads`, including `N = 1`).
pub(crate) fn scan_moe_live_weights_with_pool<'env>(
    plan: &MoeWeightsPlan,
    block: &BlockSpec,
    store: &'env SafetensorsStore,
    pool: &direct_load::Pool<'_, 'env>,
) -> Result<MoeLiveScan, String> {
    let Some(FfnSpec::ShortcutMoe(moe)) = &block.ffn else {
        return Err(format!("block {} is not a ShortcutMoe block", block.block_idx));
    };
    let slices = expert_slices(moe, store, plan.num_experts as usize)?;
    let d_exp = plan.expert_hidden_dim as usize;
    let d_lat = plan.latent_dim as usize;
    let experts = pool.par_try_map(slices, move |(w1c, w1s, w2c, w2s)| {
        scan_mxfp4_live_expert(w1c, w1s, w2c, w2s, d_exp, d_lat, NibbleOrder::Interleaved)
    })?;
    summarize(plan.block_idx, plan.num_experts, plan.expert_hidden_dim, experts)
}
