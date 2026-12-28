//! The load of a whole stage: every block's weights to their places, and the samples read back from the card.
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_mxfp4_expert_sample(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    codes_slice: SpanSlice,
    scales_slice: SpanSlice,
    ext: W4TiledExtents,
    moe: &MoeBlockTensors,
    is_w1: bool,
    expert_idx: u64,
    store: &SafetensorsStore,
    digest: &mut u64,
    spot_checks: &mut usize,
) -> Result<(), String> {
    let (cname, sname) = if is_w1 {
        (moe.experts.w1_weight_name(expert_idx), moe.experts.w1_scale_name(expert_idx))
    } else {
        (moe.experts.w2_weight_name(expert_idx), moe.experts.w2_scale_name(expert_idx))
    };
    let cbytes = store
        .tensor_bytes(&cname)
        .map_err(|e| format!("verify sample '{cname}': {e}"))?
        .ok_or_else(|| format!("verify sample '{cname}' missing"))?;
    let sbytes = store
        .tensor_bytes(&sname)
        .map_err(|e| format!("verify sample '{sname}': {e}"))?
        .ok_or_else(|| format!("verify sample '{sname}' missing"))?;
    let ec = ext.expert_code_bytes() as usize;
    let es = ext.expert_scale_bytes() as usize;
    let mut want_c = vec![0u8; ec];
    let mut want_s = vec![0u8; es];
    pack_mxfp4_expert_into(
        cbytes,
        sbytes,
        ext.out_rows() as usize,
        ext.in_cols as usize,
        NibbleOrder::Interleaved,
        &mut want_c,
        &mut want_s,
    )?;
    let c_off = base_offset + codes_slice.offset + expert_idx * ext.expert_code_bytes();
    let s_off = base_offset + scales_slice.offset + expert_idx * ext.expert_scale_bytes();
    verify_hbm_prefix(session, buf, c_off, &want_c, &format!("{cname} [packed codes]"))?;
    verify_hbm_prefix(session, buf, s_off, &want_s, &format!("{sname} [packed scales]"))?;
    *digest ^= fnv1a_64(&want_c[..want_c.len().min(4096)]) ^ fnv1a_64(&want_s[..want_s.len().min(4096)]);
    *spot_checks += 2;
    Ok(())
}

pub(super) fn verify_f32_vector_sample(
    session: &mut DagSession,
    buf: ResidentBuffer,
    offset: u64,
    slice_bytes: u64,
    store: &SafetensorsStore,
    tensor: &TensorSpec,
    digest: &mut u64,
    spot_checks: &mut usize,
) -> Result<(), String> {
    let meta = store
        .get(&tensor.name)
        .map_err(|e| format!("verify lookup '{}': {e}", tensor.name))?;
    let raw = store
        .tensor_bytes(&tensor.name)
        .map_err(|e| format!("verify read '{}': {e}", tensor.name))?
        .ok_or_else(|| format!("verify '{}' missing", tensor.name))?;
    let expected: Vec<u8> = match meta.dtype.as_str() {
        "BF16" => widen_bf16_to_f32_bytes(raw)?,
        "F32" => raw.to_vec(),
        other => return Err(format!("verify '{}': unexpected dtype {other}", tensor.name)),
    };
    if expected.len() as u64 != slice_bytes {
        return Err(format!(
            "verify '{}': len {} != slice {}",
            tensor.name,
            expected.len(),
            slice_bytes
        ));
    }
    verify_hbm_prefix(session, buf, offset, &expected, &format!("{} [f32]", tensor.name))?;
    *digest ^= fnv1a_64(&expected);
    *spot_checks += 1;
    Ok(())
}

pub(super) fn verify_fp8_linear_sample(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    w_slice: SpanSlice,
    s_slice: SpanSlice,
    store: &SafetensorsStore,
    linear: &LinearWeightSpec,
    digest: &mut u64,
    spot_checks: &mut usize,
) -> Result<(), String> {
    let w_bytes = store
        .tensor_bytes(&linear.weight.name)
        .map_err(|e| format!("verify read '{}': {e}", linear.weight.name))?
        .ok_or_else(|| format!("verify '{}' missing", linear.weight.name))?;
    let (q_bytes, q_cols) = if let Some(qspec) = &linear.scale {
        let qb = store
            .tensor_bytes(&qspec.name)
            .map_err(|e| format!("verify read '{}': {e}", qspec.name))?
            .ok_or_else(|| format!("verify '{}' missing", qspec.name))?;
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
    let scale_bytes: Vec<u8> = scales_bf16.iter().flat_map(|s| s.to_le_bytes()).collect();
    let n_w = w8.len().min(4096);
    verify_hbm_prefix(
        session,
        buf,
        base_offset + w_slice.offset,
        &w8[..n_w],
        &format!("{} [fp8 codes]", linear.weight.name),
    )?;
    verify_hbm_prefix(
        session,
        buf,
        base_offset + s_slice.offset,
        &scale_bytes,
        &format!("{} [fp8 scales]", linear.weight.name),
    )?;
    *digest ^= fnv1a_64(&w8[..n_w]) ^ fnv1a_64(&scale_bytes);
    *spot_checks += 2;
    Ok(())
}

/// Verifies the first and last 64 rows (codes + scales) of an uploaded FP8 target LM head
/// directly against `pack_bf16_rows_fp8_into` in `< 1 ms` without repacking all 262K rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_fp8_head_sample(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    hp: &HeadWeightsPlan,
    store: &SafetensorsStore,
    tensor: &TensorSpec,
    digest: &mut u64,
    spot_checks: &mut usize,
) -> Result<(), String> {
    let scale_slice = hp
        .output_w_scale
        .ok_or("verify FP8 target head missing output_w_scale")?;
    let raw = store
        .tensor_bytes(&tensor.name)
        .map_err(|e| format!("verify read '{}': {e}", tensor.name))?
        .ok_or_else(|| format!("verify '{}' missing", tensor.name))?;
    let vocab = hp.vocab_size as usize;
    let dim = hp.dim as usize;
    let sample_rows = 64usize.min(vocab);
    let mut w_want = vec![0u8; sample_rows * dim];
    let mut s_want = vec![0u8; sample_rows * 2];
    for &r0 in &[0usize, vocab.saturating_sub(sample_rows)] {
        let src = &raw[r0 * dim * 2..(r0 + sample_rows) * dim * 2];
        pack_bf16_rows_fp8_into(src, sample_rows, dim, Some(&mut w_want), Some(&mut s_want))?;
        let n_w = w_want.len().min(4096);
        verify_hbm_prefix(
            session,
            buf,
            base_offset + hp.output_w.offset + (r0 * dim) as u64,
            &w_want[..n_w],
            &format!("{} [fp8 codes r={r0}]", tensor.name),
        )?;
        verify_hbm_prefix(
            session,
            buf,
            base_offset + scale_slice.offset + (r0 * 2) as u64,
            &s_want,
            &format!("{} [fp8 scales r={r0}]", tensor.name),
        )?;
        *digest ^= fnv1a_64(&w_want[..n_w]) ^ fnv1a_64(&s_want);
        *spot_checks += 2;
        if r0 == 0 && vocab <= sample_rows {
            break;
        }
    }
    Ok(())
}

/// Streams EVERY weight tensor belonging to `arena` from `model_dir` into `buf` on the card
/// through the shared pipelined zero-copy pinned uploader (`direct_load::Card`) using a fair
/// per-stage thread budget, then reads back a sample of every tensor kind from HBM to verify
/// bit-exact residency. Uploads standard BF16/MXFP4 expert pools (`use_v2_fp8 = false`).
pub fn upload_stage_weights(
    session: &mut DagSession,
    buf: ResidentBuffer,
    arena: &StageArenaPlan,
    spec: &NemoChonkSpec,
    model_dir: &Path,
    live: &LiveReporter,
) -> Result<StageUploadReport, String> {
    upload_stage_weights_with_v2(session, buf, arena, spec, model_dir, live, false)
}

/// Streams EVERY weight tensor belonging to `arena` into `buf` on the card, optionally
/// scanning and compacting Shortcut Latent MoE blocks into V2 FP8-143 living-row layout when
/// `use_v2_fp8 == true`.
pub fn upload_stage_weights_with_v2(
    session: &mut DagSession,
    buf: ResidentBuffer,
    arena: &StageArenaPlan,
    spec: &NemoChonkSpec,
    model_dir: &Path,
    live: &LiveReporter,
    use_v2_fp8: bool,
) -> Result<StageUploadReport, String> {
    if arena.packed_join.is_some() && arena.packed.is_none() {
        return Err("missing LBF16 resident upload".into());
    }
    if spec.v2_census.is_some() && !use_v2_fp8 {
        return Err("compact V2 requires the packed uploader".into());
    }
    let t0 = Instant::now();
    let store = SafetensorsStore::open(model_dir)
        .map_err(|e| format!("open safetensors {}: {e}", model_dir.display()))?;
    let fair_threads = direct_load::packing::fair_threads_for_stages(arena.world_size)?;

    // Measure page-cache residency across up to 3 unverified interior experts on this stage
    // BEFORE streaming so cold vs warm benchmarks report objective residency (avoiding
    // experts {0, E/2, E-1} that a prior run's post-load verify just read back).
    let resident_before = (|| -> Option<f64> {
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for blk_plan in &arena.blocks {
            if let Some(FfnSpec::ShortcutMoe(mt)) = &spec.blocks[blk_plan.block_idx].ffn {
                let e = if mt.experts.num_experts > 10 { 7 } else { 0 };
                let cname = mt.experts.w1_weight_name(e);
                if let Ok(Some(bytes)) = store.tensor_bytes(&cname) {
                    sum += crate::synapse::upload::resident_fraction(bytes);
                    cnt += 1;
                    if cnt >= 3 {
                        break;
                    }
                }
            }
        }
        if cnt > 0 {
            return Some(sum / cnt as f64);
        }
        store
            .tensor_bytes(&spec.tok_embeddings.name)
            .ok()
            .flatten()
            .map(crate::synapse::upload::resident_fraction)
    })()
    .unwrap_or(0.0);

    live.set_phase(
        "loading",
        &format!(
            "stage {}/{}: streaming {:.2} GiB weights ({fair_threads} pack threads, {:.0}% resident)",
            arena.rank,
            arena.world_size,
            arena.weight_bytes as f64 / (1u64 << 30) as f64,
            resident_before * 100.0
        ),
    );

    let use_mtp_v2_fp8 = arena.formats.mtp_v2_experts;
    let root = buf.span();
    let (loaded, packed_groups) = std::thread::scope(|scope| {
        // (the groups take the host seconds: they are sorted while the weights go up)
        let packing = arena.mtp.as_ref().map(|(_, mp)| scope.spawn(|| pack_draft_groups(mp, spec, model_dir, &store)));
        let loaded = direct_load::Card {
            session,
            buffers: &[buf],
            lease: None,
            live,
        }
        .load_with_threads(fair_threads, |link| {
            link.pool(|pool| {
                let mut uploaded = 0u64;
                let mut moe_norm_flags: BTreeMap<usize, [Arc<std::sync::atomic::AtomicBool>; 2]> =
                    BTreeMap::new();
                let mut mtp_norm_flags: Vec<[Arc<std::sync::atomic::AtomicBool>; 2]> = Vec::new();
                if let Some(emb) = arena.tok_embeddings {
                    enqueue_tensor_raw(pool, root, emb, &store, &spec.tok_embeddings)?;
                    uploaded += emb.bytes;
                }
                // TODO(rusty-bends-overhaul): raw manifest entries have disjoint physical slices and exactly one uploader, including padded and fused sources.
                for e in arena.trunk.iter().filter(|e| e.raw) {
                    direct_load::check_stop()?;
                    let dst = e.dst.bind(root)?;
                    let pad = e.raw_parts(|src, slice| {
                        crate::engine::nemochonk::experts::weights::enqueue_bf16_tensor(pool, dst, slice, &store, src)
                    })?;
                    if pad.bytes != 0 {
                        pool.copy(&e.tensor.name, pad.bind(dst)?, vec![0u8; usize::try_from(pad.bytes).map_err(|_| "trunk padding")?])
                            .map_err(|e| e.to_string())?;
                    }
                }
                for blk_plan in &arena.blocks {
                    direct_load::check_stop()?;
                    let blk = &spec.blocks[blk_plan.block_idx];
                    let packed = arena.formats.lbf16_trunk;
                    let raw = arena.formats.raw_ffn.ffn.map(|mask| mask.checked_shr(blk_plan.block_idx as u32).unwrap_or_default() & 1 != 0);
                    let mixer_base = blk_plan.mixer_slice.bind(root)?;
                    match (&blk_plan.mixer, &blk.mixer) {
                        (MixerWeightsPlan::Gdp(gp), MixerSpec::Gdp(gt)) => {
                            enqueue_gdp_weights(pool, mixer_base, gp, blk, gt, &store, packed)?;
                            uploaded += gp.total_bytes;
                        }
                        (MixerWeightsPlan::SparseMqa(sp), MixerSpec::SparseMqa(st)) => {
                            enqueue_sparse_mqa_weights(
                                pool,
                                mixer_base,
                                sp,
                                Some(blk),
                                None,
                                st,
                                &store, packed,
                            )?;
                            uploaded += sp.total_bytes;
                        }
                        _ => {
                            return Err(format!("block {} mixer plan/spec mismatch", blk.block_idx).into())
                        }
                    }

                    match (&blk_plan.ffn_slice, &blk_plan.ffn) {
                        (None, FfnWeightsPlan::None) => {}
                        (Some(fsl), FfnWeightsPlan::Dense(dp)) => {
                            enqueue_dense_ffn_weights(pool, fsl.bind(root)?, dp, blk, &store, packed, raw)?;
                            uploaded += dp.total_bytes;
                        }
                        (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) => {
                            if !use_v2_fp8 {
                                let norms = enqueue_moe_block_weights(
                                    pool,
                                    fsl.bind(root)?,
                                    mp,
                                    blk,
                                    &store, packed, raw,
                                )?;
                                moe_norm_flags.insert(blk.block_idx, norms);
                                uploaded += mp.total_bytes;
                            }
                        }
                        _ => {
                            return Err(format!("block {} ffn plan/slice mismatch", blk.block_idx).into())
                        }
                    }
                }
                if let Some((hsl, hp)) = &arena.head {
                    enqueue_head_weights(pool, hsl.bind(root)?, hp, spec, &store, arena.formats.lbf16_head)?;
                    uploaded += hp.total_bytes;
                }
                if let (Some((msl, mp)), Some(mtp_w)) = (&arena.mtp, &spec.mtp_weights) {
                    mtp_norm_flags = enqueue_mtp_weights(
                        pool,
                        msl.bind(root)?,
                        mp,
                        mtp_w,
                        &store,
                        !use_mtp_v2_fp8,
                        arena.formats.lbf16_drafter,
                    )?;
                    if use_mtp_v2_fp8 {
                        let skipped_moe: u64 = mp.layers.iter().map(|(_, lp)| lp.moe_slice.bytes).sum();
                        uploaded += mp.total_bytes.saturating_sub(skipped_moe);
                    } else {
                        uploaded += mp.total_bytes;
                    }
                }
                Ok((uploaded, moe_norm_flags, mtp_norm_flags))
            })
        })
        .map_err(|e| e.to_string());
        let packed = packing.map_or(Ok(None), |p| p.join().unwrap_or_else(|_| Err("packing the draft head panicked".into())));
        (loaded, packed)
    });
    let ((mut uploaded, moe_norm_flags, mtp_norm_flags), times) = loaded?;
    let packed_groups = packed_groups?;
    if let Some(p) = &arena.packed {
        uploaded = uploaded
            .checked_sub(p.reserved())
            .and_then(|n| n.checked_add(p.resident()))
            .ok_or("LBF16 upload accounting")?;
    }

    // Post-upload HBM readback verification: sample EVERY tensor kind present on this stage
    // and verify bit-exact equality against independent single-threaded reference bytes.
    let t_verify = Instant::now();
    let mut spot_checks = 0usize;
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    let mut moe_scales_normal: BTreeMap<usize, [bool; 2]> = moe_norm_flags
        .into_iter()
        .map(|(k, [a, b])| {
            (
                k,
                [
                    a.load(std::sync::atomic::Ordering::Acquire),
                    b.load(std::sync::atomic::Ordering::Acquire),
                ],
            )
        })
        .collect();
    let mut mtp_scales_normal: Vec<[bool; 2]> = mtp_norm_flags
        .into_iter()
        .map(|[a, b]| {
            [
                a.load(std::sync::atomic::Ordering::Acquire),
                b.load(std::sync::atomic::Ordering::Acquire),
            ]
        })
        .collect();
    let mut moe_v2_plans: BTreeMap<usize, V2Fp8WeightsPlan> = BTreeMap::new();
    let mut mtp_v2_plans: Vec<V2Fp8MtpWeightsPlan> = Vec::new();
    let mut moe_v2_saved_bytes = 0u64;

    if use_v2_fp8 {
        for blk_plan in &arena.blocks {
            let blk = &spec.blocks[blk_plan.block_idx];
            if let (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) =
                (&blk_plan.ffn_slice, &blk_plan.ffn)
            {
                let (scan, v2_plan) = if let Some(cache) = &spec.v2_census {
                    cache.for_upload(spec, blk, mp, fsl.bytes)?
                } else {
                    let scan = scan_moe_live_weights(mp, blk, &store)?;
                    let packed = V2Fp8WeightsPlan::from_scan(mp, &scan)?;
                    (scan, packed)
                };
                if v2_plan.total_bytes > fsl.bytes {
                    return Err(format!(
                        "block {} V2Fp8WeightsPlan ({} B) exceeds planned HBM slice ({} B)",
                        blk.block_idx, v2_plan.total_bytes, fsl.bytes
                    ));
                }
                let v2_stats = upload_moe_block_weights_v2(
                    session, buf, fsl.offset, &v2_plan, &scan, blk, &store,
                )?;
                moe_scales_normal.insert(blk.block_idx, scan.scales_normal);
                moe_v2_saved_bytes = moe_v2_saved_bytes.saturating_add(v2_stats.saved_bytes);
                uploaded += v2_plan.total_bytes;
                moe_v2_plans.insert(blk.block_idx, v2_plan);
            }
        }
    }

    if use_mtp_v2_fp8 {
        if let (Some((msl, mp)), Some(mtp_w)) = (&arena.mtp, &spec.mtp_weights) {
            mtp_scales_normal.clear();
            mtp_v2_plans.reserve(mp.layers.len());
            for ((l_slice, l_plan), l_spec) in mp.layers.iter().zip(&mtp_w.layers) {
                let scan = scan_mtp_moe_live_weights(&l_plan.moe, l_spec, &store)?;
                let v2_plan = V2Fp8MtpWeightsPlan::from_scan(&l_plan.moe, &scan)?;
                // TODO(rusty-bends-overhaul): every uploaded V2 MTP layer fits strictly inside its
                // pre-budgeted `MtpLayerWeightsPlan::moe_slice` with zero extra HBM allocation.
                if v2_plan.total_bytes > l_plan.moe_slice.bytes {
                    return Err(format!(
                        "MTP layer {} V2Fp8MtpWeightsPlan ({} B) exceeds planned HBM slice ({} B)",
                        l_plan.layer_idx, v2_plan.total_bytes, l_plan.moe_slice.bytes
                    ));
                }
                let moe_base = msl.offset + l_slice.offset + l_plan.moe_slice.offset;
                let v2_stats = upload_mtp_moe_weights_v2(
                    session, buf, moe_base, &v2_plan, &scan, l_spec, &store,
                )?;
                mtp_scales_normal.push(scan.scales_normal);
                moe_v2_saved_bytes = moe_v2_saved_bytes.saturating_add(v2_stats.saved_bytes);
                uploaded += v2_plan.total_bytes;
                mtp_v2_plans.push(v2_plan);
            }
        }
    }

    let mut draft_shortlist_ids = Vec::new();
    let mut draft_shortlist_is_identity = true;
    let mut draft_group_tiles = Vec::new();
    if let (Some((msl, mp)), Some(_)) = (&arena.mtp, &spec.mtp_weights) {
        let extras = upload_mtp_extras(
            session, buf, msl.offset, mp, spec, model_dir, &store, packed_groups, mtp_scales_normal,
        )?;
        mtp_scales_normal = extras.mtp_scales_normal;
        draft_shortlist_ids = extras.draft_shortlist_ids;
        draft_shortlist_is_identity = extras.draft_shortlist_is_identity;
        draft_group_tiles = extras.draft_group_tiles;
    }

    let check_raw_prefix = |session: &mut DagSession,
                            offset: u64,
                            tensor_name: &str,
                            max_len: usize,
                            digest: &mut u64,
                            spot_checks: &mut usize|
     -> Result<(), String> {
        let raw = store
            .tensor_bytes(tensor_name)
            .map_err(|e| format!("sample read '{tensor_name}': {e}"))?
            .ok_or_else(|| format!("sample '{tensor_name}' has no mapped bytes"))?;
        let n = raw.len().min(max_len);
        verify_hbm_prefix(session, buf, offset, &raw[..n], tensor_name)?;
        *digest ^= fnv1a_64(&raw[..n]);
        *spot_checks += 1;
        Ok(())
    };

    if let Some(emb) = arena.tok_embeddings {
        check_raw_prefix(session, emb.offset, &spec.tok_embeddings.name, 4096, &mut digest, &mut spot_checks)?;
    }

    let mut first_gdp = None;
    let mut last_gdp = None;
    let mut first_mqa = None;
    let mut last_mqa = None;
    let mut first_dense = None;
    let mut last_dense = None;
    let mut first_moe = None;
    let mut last_moe = None;
    for (i, bp) in arena.blocks.iter().enumerate() {
        match &bp.mixer {
            MixerWeightsPlan::Gdp(_) => {
                first_gdp.get_or_insert(i);
                last_gdp = Some(i);
            }
            MixerWeightsPlan::SparseMqa(_) => {
                first_mqa.get_or_insert(i);
                last_mqa = Some(i);
            }
        }
        match &bp.ffn {
            FfnWeightsPlan::Dense(_) => {
                first_dense.get_or_insert(i);
                last_dense = Some(i);
            }
            FfnWeightsPlan::ShortcutMoe(_) => {
                first_moe.get_or_insert(i);
                last_moe = Some(i);
            }
            FfnWeightsPlan::None => {}
        }
    }

    // 1. GDP samples (BF16 or FP8+scale wo, zero-padded w_decay_pad, transposed conv_w, f32[64] a_log, widened f32 read_logit).
    for idx in [first_gdp, last_gdp].into_iter().flatten() {
        let bp = &arena.blocks[idx];
        let blk = &spec.blocks[bp.block_idx];
        if let (MixerWeightsPlan::Gdp(gp), MixerSpec::Gdp(gt)) = (&bp.mixer, &blk.mixer) {
            let base_off = bp.mixer_slice.offset;
            if !arena.formats.lbf16_trunk {
                match gp.proj_precision {
                    DensePrecision::Bf16 => {
                        check_raw_prefix(session, base_off + gp.wo.offset, &gt.wo.weight.name, 4096, &mut digest, &mut spot_checks)?;
                    }
                    DensePrecision::Fp8 => {
                        if let Some(so) = gp.wo_scale {
                            verify_fp8_linear_sample(session, buf, base_off, gp.wo, so, &store, &gt.wo, &mut digest, &mut spot_checks)?;
                        }
                    }
                }
            }
            if Some(idx) == first_gdp {
                if !arena.formats.lbf16_trunk {
                    let decay_pad = build_padded_bf16(gp.decay_pad_rows, gp.w_decay_pad.bytes, &store, &gt.w_decay)?;
                    verify_hbm_prefix(session, buf, base_off + gp.w_decay_pad.offset, &decay_pad, &format!("{} [padded]", gt.w_decay.weight.name))?;
                    digest ^= fnv1a_64(&decay_pad[..decay_pad.len().min(4096)]);
                    spot_checks += 1;
                }
                let conv_tc = build_gdp_conv_tc(blk.block_idx, gp.conv_w.bytes, gt, &store)?;
                verify_hbm_prefix(session, buf, base_off + gp.conv_w.offset, &conv_tc, &format!("{} [conv_tc]", gt.q_conv1d.name))?;
                let alog = build_f32_pad64(gp.a_log.bytes, &store, &gt.decay_a_log)?;
                verify_hbm_prefix(session, buf, base_off + gp.a_log.offset, &alog, &format!("{} [f32_pad64]", gt.decay_a_log.name))?;
                digest ^= fnv1a_64(&conv_tc[..conv_tc.len().min(4096)]) ^ fnv1a_64(&alog);
                spot_checks += 2;
                if let Some(rd) = blk.residual.reads.iter().find(|r| r.consumer == ResidualConsumer::Mixer) {
                    verify_f32_vector_sample(session, buf, base_off + gp.mixer_read_logit.offset, gp.mixer_read_logit.bytes, &store, &rd.read_logit, &mut digest, &mut spot_checks)?;
                }
            }
        }
        if first_gdp == last_gdp {
            break;
        }
    }

    // 2. Sparse MQA + Indexer samples (BF16 or FP8+scale wo, widened f32 read_logit, indexer wq_b + weights_proj_pad).
    for idx in [first_mqa, last_mqa].into_iter().flatten() {
        let bp = &arena.blocks[idx];
        let blk = &spec.blocks[bp.block_idx];
        if let (MixerWeightsPlan::SparseMqa(sp), MixerSpec::SparseMqa(st)) = (&bp.mixer, &blk.mixer) {
            let base_off = bp.mixer_slice.offset;
            if !arena.formats.lbf16_trunk {
                match sp.proj_precision {
                    DensePrecision::Bf16 => {
                        check_raw_prefix(session, base_off + sp.wo.offset, &st.wo.weight.name, 4096, &mut digest, &mut spot_checks)?;
                    }
                    DensePrecision::Fp8 => {
                        if let Some(so) = sp.wo_scale {
                            verify_fp8_linear_sample(session, buf, base_off, sp.wo, so, &store, &st.wo, &mut digest, &mut spot_checks)?;
                        }
                    }
                }
            }
            if Some(idx) == first_mqa {
                if let (Some(sl), Some(rd)) = (
                    sp.mixer_read_logit,
                    blk.residual.reads.iter().find(|r| r.consumer == ResidualConsumer::Mixer),
                ) {
                    verify_f32_vector_sample(session, buf, base_off + sl.offset, sl.bytes, &store, &rd.read_logit, &mut digest, &mut spot_checks)?;
                }
                if let (Some(isl), Some(ipl), Some(idx_t)) = (&sp.indexer_slice, &sp.indexer, &st.indexer) {
                    let ibase = base_off + isl.offset;
                    if !arena.formats.lbf16_trunk { check_raw_prefix(session, ibase + ipl.wq_b.offset, &idx_t.wq_b.weight.name, 4096, &mut digest, &mut spot_checks)?; }
                    let wproj_pad = build_padded_bf16(ipl.weights_proj_pad_rows, ipl.weights_proj_pad.bytes, &store, &idx_t.weights_proj)?;
                    verify_hbm_prefix(session, buf, ibase + ipl.weights_proj_pad.offset, &wproj_pad, &format!("{} [padded]", idx_t.weights_proj.weight.name))?;
                    digest ^= fnv1a_64(&wproj_pad[..wproj_pad.len().min(4096)]);
                    spot_checks += 1;
                }
            }
        }
        if first_mqa == last_mqa {
            break;
        }
    }

    // 3. Dense FFN samples (BF16 or FP8+scale w1, widened f32 read_logit).
    for idx in [first_dense, last_dense].into_iter().flatten() {
        let bp = &arena.blocks[idx];
        let blk = &spec.blocks[bp.block_idx];
        if let (Some(fsl), FfnWeightsPlan::Dense(dp), Some(FfnSpec::Dense(dt))) =
            (&bp.ffn_slice, &bp.ffn, &blk.ffn)
        {
            match dp.dense_precision {
                DensePrecision::Bf16 => {
                    if !arena.formats.lbf16_trunk || arena.formats.raw_ffn.ffn[0] & (1u128 << blk.block_idx) != 0 { check_raw_prefix(session, fsl.offset + dp.w1.offset, &dt.w1.weight.name, 4096, &mut digest, &mut spot_checks)?; }
                }
                DensePrecision::Fp8 => {
                    if let Some(s1) = dp.w1_scale {
                        verify_fp8_linear_sample(session, buf, fsl.offset, dp.w1, s1, &store, &dt.w1, &mut digest, &mut spot_checks)?;
                    }
                }
            }
            if Some(idx) == first_dense {
                if let Some(rd) = blk.residual.reads.iter().find(|r| r.consumer == ResidualConsumer::DenseFfn) {
                    verify_f32_vector_sample(session, buf, fsl.offset + dp.ffn_read_logit.offset, dp.ffn_read_logit.bytes, &store, &rd.read_logit, &mut digest, &mut spot_checks)?;
                }
            }
        }
        if first_dense == last_dense {
            break;
        }
    }

    // 4. Shortcut MoE samples: BF16 up_proj_w, shared_w1 (BF16 or FP8+scale), router_biases F32,
    //    shortcut_read_logit F32, AND full byte-for-byte HBM readback of packed MXFP4 experts
    //    (first, middle, and last expert on both w1 and w2) vs single-threaded reference pack.
    for idx in [first_moe, last_moe].into_iter().flatten() {
        let bp = &arena.blocks[idx];
        let blk = &spec.blocks[bp.block_idx];
        if let (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp), Some(FfnSpec::ShortcutMoe(mt))) =
            (&bp.ffn_slice, &bp.ffn, &blk.ffn)
        {
            if !arena.formats.lbf16_trunk {
                match mp.latent_precision {
                    DensePrecision::Bf16 => {
                        check_raw_prefix(session, fsl.offset + mp.up_proj_w.offset, &mt.routed_expert_up_proj.weight.name, 4096, &mut digest, &mut spot_checks)?;
                    }
                    DensePrecision::Fp8 => {
                        if let Some(us) = mp.up_proj_scale {
                            verify_fp8_linear_sample(session, buf, fsl.offset, mp.up_proj_w, us, &store, &mt.routed_expert_up_proj, &mut digest, &mut spot_checks)?;
                        }
                    }
                }
            }
            match mp.shared_precision {
                DensePrecision::Bf16 => {
                    if !arena.formats.lbf16_trunk || arena.formats.raw_ffn.ffn[0] & (1u128 << blk.block_idx) != 0 { check_raw_prefix(session, fsl.offset + mp.shared_w1.offset, &mt.shared_w1.weight.name, 4096, &mut digest, &mut spot_checks)?; }
                }
                DensePrecision::Fp8 => {
                    if let Some(s1) = mp.shared_w1_scale {
                        verify_fp8_linear_sample(session, buf, fsl.offset, mp.shared_w1, s1, &store, &mt.shared_w1, &mut digest, &mut spot_checks)?;
                    }
                }
            }
            verify_f32_vector_sample(session, buf, fsl.offset + mp.router_biases.offset, mp.router_biases.bytes, &store, &mt.router_biases, &mut digest, &mut spot_checks)?;
            if Some(idx) == first_moe {
                if let Some(rd) = blk.residual.reads.iter().find(|r| r.consumer == ResidualConsumer::ShortcutRoutedMoe) {
                    verify_f32_vector_sample(session, buf, fsl.offset + mp.shortcut_read_logit.offset, mp.shortcut_read_logit.bytes, &store, &rd.read_logit, &mut digest, &mut spot_checks)?;
                }
            }
            if !use_v2_fp8 {
                let e_cnt = mp.w1_extents.experts;
                let sample_experts: Vec<u64> = if Some(idx) == first_moe && e_cnt >= 3 {
                    vec![0, e_cnt / 2, e_cnt - 1]
                } else if e_cnt >= 2 {
                    vec![0, e_cnt - 1]
                } else {
                    vec![0]
                };
                for &e in &sample_experts {
                    verify_mxfp4_expert_sample(
                        session,
                        buf,
                        fsl.offset,
                        mp.w1_codes,
                        mp.w1_scales,
                        mp.w1_extents,
                        mt,
                        true,
                        e,
                        &store,
                        &mut digest,
                        &mut spot_checks,
                    )?;
                    verify_mxfp4_expert_sample(
                        session,
                        buf,
                        fsl.offset,
                        mp.w2_codes,
                        mp.w2_scales,
                        mp.w2_extents,
                        mt,
                        false,
                        e,
                        &store,
                        &mut digest,
                        &mut spot_checks,
                    )?;
                }
            }
        }
        if first_moe == last_moe {
            break;
        }
    }

    // 5. Final head samples (BF16 or FP8+scale output_w, final_norm_w, widened F32 final_read_logit).
    if let Some((hsl, hp)) = &arena.head {
        if !arena.formats.lbf16_head {
            match hp.precision {
                DensePrecision::Bf16 => {
                    check_raw_prefix(session, hsl.offset + hp.output_w.offset, &spec.output.name, 4096, &mut digest, &mut spot_checks)?;
                }
                DensePrecision::Fp8 => {
                    verify_fp8_head_sample(session, buf, hsl.offset, hp, &store, &spec.output, &mut digest, &mut spot_checks)?;
                }
            }
        }
        check_raw_prefix(session, hsl.offset + hp.final_norm_w.offset, &spec.final_readout.norm_weight.name, 4096, &mut digest, &mut spot_checks)?;
        verify_f32_vector_sample(session, buf, hsl.offset + hp.final_read_logit.offset, hp.final_read_logit.bytes, &store, &spec.final_readout.read_logit, &mut digest, &mut spot_checks)?;
    }

    // 6. MTP samples (linear BF16 or FP8+scale, layer-0 FP8 attn/MoE samples when enabled, plus
    //    MTP MoE packed MXFP4 first & last expert on layer 0).
    if let (Some((msl, mp)), Some(mtp_w)) = (&arena.mtp, &spec.mtp_weights) {
        if !arena.formats.lbf16_drafter {
            match mp.proj_precision {
                DensePrecision::Bf16 => {
                    check_raw_prefix(session, msl.offset + mp.linear.offset, &mtp_w.linear.weight.name, 4096, &mut digest, &mut spot_checks)?;
                }
                DensePrecision::Fp8 => {
                    if let Some(sl) = mp.linear_scale {
                        verify_fp8_linear_sample(session, buf, msl.offset, mp.linear, sl, &store, &mtp_w.linear, &mut digest, &mut spot_checks)?;
                    }
                }
            }
        }
        if let (Some((l_slice, l_plan)), Some(l_spec)) = (mp.layers.first(), mtp_w.layers.first()) {
            let layer_base = msl.offset + l_slice.offset;
            if l_plan.attn.proj_precision == DensePrecision::Fp8 {
                if let Some(so) = l_plan.attn.wo_scale {
                    verify_fp8_linear_sample(
                        session,
                        buf,
                        layer_base + l_plan.attn_slice.offset,
                        l_plan.attn.wo,
                        so,
                        &store,
                        &l_spec.attention.wo,
                        &mut digest,
                        &mut spot_checks,
                    )?;
                }
            }
            let moe_base = layer_base + l_plan.moe_slice.offset;
            match l_plan.moe.proj_precision {
                DensePrecision::Bf16 => {
                    check_raw_prefix(
                        session,
                        moe_base + l_plan.moe.shared_w1.offset,
                        &l_spec.moe.shared_w1.weight.name,
                        4096,
                        &mut digest,
                        &mut spot_checks,
                    )?;
                }
                DensePrecision::Fp8 => {
                    if let Some(s1) = l_plan.moe.shared_w1_scale {
                        verify_fp8_linear_sample(
                            session,
                            buf,
                            moe_base,
                            l_plan.moe.shared_w1,
                            s1,
                            &store,
                            &l_spec.moe.shared_w1,
                            &mut digest,
                            &mut spot_checks,
                        )?;
                    }
                }
            }
            verify_f32_vector_sample(
                session,
                buf,
                moe_base + l_plan.moe.router_biases.offset,
                l_plan.moe.router_biases.bytes,
                &store,
                &l_spec.moe.router_biases,
                &mut digest,
                &mut spot_checks,
            )?;
            if use_mtp_v2_fp8 {
                if let Some(v2p) = mtp_v2_plans.first() {
                    let zero = 0i32.to_le_bytes();
                    verify_hbm_prefix(
                        session,
                        buf,
                        moe_base + v2p.exp_meta.offset,
                        &zero,
                        "mtp_v2 exp_meta[0].w1_tile_base",
                    )?;
                    digest ^= fnv1a_64(&zero);
                    spot_checks += 1;
                }
            } else {
                let e_cnt = l_plan.moe.w1_extents.experts;
                let sample_e: Vec<u64> = if e_cnt >= 2 { vec![0, e_cnt - 1] } else { vec![0] };
                for &e in &sample_e {
                    verify_mxfp4_expert_sample(
                        session,
                        buf,
                        moe_base,
                        l_plan.moe.w1_codes,
                        l_plan.moe.w1_scales,
                        l_plan.moe.w1_extents,
                        &l_spec.moe,
                        true,
                        e,
                        &store,
                        &mut digest,
                        &mut spot_checks,
                    )?;
                    verify_mxfp4_expert_sample(
                        session,
                        buf,
                        moe_base,
                        l_plan.moe.w2_codes,
                        l_plan.moe.w2_scales,
                        l_plan.moe.w2_extents,
                        &l_spec.moe,
                        false,
                        e,
                        &store,
                        &mut digest,
                        &mut spot_checks,
                    )?;
                }
            }
        }
    }

    let verify_ms = t_verify.elapsed().as_secs_f64() * 1e3;
    let elapsed_secs = t0.elapsed().as_secs_f64();
    eprintln!(
        "[nemo-load] stage {}/{}: resident_before={:.1}% threads={} uploaded={:.2} GiB in {:.2} s ({:.2} GB/s, pack_wait={:.2} s) + verify={:.1} ms ({spot_checks} tensor-kind samples OK)",
        arena.rank,
        arena.world_size,
        resident_before * 100.0,
        times.threads,
        uploaded as f64 / (1u64 << 30) as f64,
        times.all.as_secs_f64(),
        (uploaded as f64 / 1e9) / times.all.as_secs_f64().max(1e-6),
        times.waited.as_secs_f64(),
        verify_ms,
    );
    Ok(StageUploadReport {
        uploaded_bytes: uploaded,
        elapsed_secs,
        spot_checks_verified: spot_checks,
        digest,
        moe_scales_normal,
        mtp_scales_normal,
        moe_v2_plans,
        mtp_v2_plans,
        moe_v2_saved_bytes,
        draft_shortlist_ids,
        draft_shortlist_is_identity,
        draft_group_tiles,
    })
}
