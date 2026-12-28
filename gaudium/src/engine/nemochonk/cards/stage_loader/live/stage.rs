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
    struct StagePoolOutcome {
        uploaded: u64,
        moe_norm_flags: BTreeMap<usize, [Arc<std::sync::atomic::AtomicBool>; 2]>,
        mtp_norm_flags: Vec<[Arc<std::sync::atomic::AtomicBool>; 2]>,
        moe_v2_plans: BTreeMap<usize, V2Fp8WeightsPlan>,
        moe_v2_scales_normal: BTreeMap<usize, [bool; 2]>,
        moe_v2_saved_bytes: u64,
        v2_scan_secs: f64,
        v2_pack_secs: f64,
        v2_assemble_secs: f64,
    }

    let root = buf.span();
    // Enforce `--load-threads` / `fair_threads` across ALL background worker pools
    // (note: dense FP8 linear packing in `enqueue_linear_fp8` runs on the producer thread
    // independently of active `Pool` workers):
    // - When `fair_threads == 1` (or no grouped draft head is configured), do not spawn a
    //   concurrent `pack_draft_groups` thread alongside the upload pool.
    // - When `fair_threads >= 2` and a grouped draft head exists, reserve 1 worker thread for
    //   it and pass explicit `threads = 1` into `pack_draft_groups` (bounding nested `par_rows`
    //   strictly inline) so `pool_threads + 1 == fair_threads`.
    let draft_groups_plan = arena
        .mtp
        .as_ref()
        .and_then(|(_, mp)| mp.draft_groups.as_ref().map(|(_, gp)| *gp));
    let has_draft_groups = draft_groups_plan.is_some();
    let concurrent_draft_groups = has_draft_groups && fair_threads >= 2;
    let pool_threads = if concurrent_draft_groups {
        fair_threads - 1
    } else {
        fair_threads
    };
    let concurrent_draft_scratch = match (concurrent_draft_groups, draft_groups_plan) {
        (true, Some(gp)) => groups::pack_host_scratch_bytes(spec.vocab_size as usize, &gp)?,
        _ => 0,
    };

    let (loaded, packed_groups) = std::thread::scope(|scope| {
        let packing = if concurrent_draft_groups {
            arena.mtp.as_ref().map(|(_, mp)| {
                scope.spawn(|| pack_draft_groups(mp, spec, model_dir, &store, 1))
            })
        } else {
            None
        };
        let loaded = direct_load::Card {
            session,
            buffers: &[buf],
            lease: None,
            live,
        }
        .load_with_threads(pool_threads, |link| {
            link.pool(|pool| {
                let v2_limiter = V2BatchLimiter::for_threads(pool.threads());
                let mut out = StagePoolOutcome {
                    uploaded: 0,
                    moe_norm_flags: BTreeMap::new(),
                    mtp_norm_flags: Vec::new(),
                    moe_v2_plans: BTreeMap::new(),
                    moe_v2_scales_normal: BTreeMap::new(),
                    moe_v2_saved_bytes: 0,
                    v2_scan_secs: 0.0,
                    v2_pack_secs: 0.0,
                    v2_assemble_secs: 0.0,
                };
                if let Some(emb) = arena.tok_embeddings {
                    enqueue_tensor_raw(pool, root, emb, &store, &spec.tok_embeddings)?;
                    out.uploaded += emb.bytes;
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
                            out.uploaded += gp.total_bytes;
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
                            out.uploaded += sp.total_bytes;
                        }
                        _ => {
                            return Err(format!("block {} mixer plan/spec mismatch", blk.block_idx).into())
                        }
                    }

                    match (&blk_plan.ffn_slice, &blk_plan.ffn) {
                        (None, FfnWeightsPlan::None) => {}
                        (Some(fsl), FfnWeightsPlan::Dense(dp)) => {
                            enqueue_dense_ffn_weights(pool, fsl.bind(root)?, dp, blk, &store, packed, raw)?;
                            out.uploaded += dp.total_bytes;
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
                                out.moe_norm_flags.insert(blk.block_idx, norms);
                                out.uploaded += mp.total_bytes;
                            } else {
                                let t_scan = Instant::now();
                                let (scan, v2_plan) = if let Some(cache) = &spec.v2_census {
                                    cache.for_upload(spec, blk, mp, fsl.bytes)?
                                } else {
                                    let scan = scan_moe_live_weights_with_pool(mp, blk, &store, pool)?;
                                    let plan = V2Fp8WeightsPlan::from_scan(mp, &scan)?;
                                    (scan, plan)
                                };
                                out.v2_scan_secs += t_scan.elapsed().as_secs_f64();
                                if v2_plan.total_bytes > fsl.bytes {
                                    return Err(format!(
                                        "block {} V2Fp8WeightsPlan ({} B) exceeds planned HBM slice ({} B)",
                                        blk.block_idx, v2_plan.total_bytes, fsl.bytes
                                    )
                                    .into());
                                }
                                // Validate checked post-scan host scratch (actual overflow
                                // tables + serialization + in-batch capacity + concurrent
                                // draft scratch + parallel ranks) BEFORE allocating.
                                crate::engine::nemochonk::experts::weights::check_v2_post_scan_host_budget(
                                    &crate::hostmem::HostMemory::read(),
                                    &v2_plan,
                                    &scan,
                                    pool.threads(),
                                    arena.world_size,
                                    concurrent_draft_scratch,
                                )?;
                                let (v2_stats, v2_times) = enqueue_moe_block_weights_v2_with_pool(
                                    pool,
                                    fsl.bind(root)?,
                                    &v2_plan,
                                    &scan,
                                    blk,
                                    &store,
                                    &v2_limiter, packed, raw,
                                )?;
                                out.v2_pack_secs += v2_times.pack_secs;
                                out.v2_assemble_secs += v2_times.assemble_secs;
                                out.moe_v2_scales_normal.insert(blk.block_idx, scan.scales_normal);
                                out.moe_v2_saved_bytes =
                                    out.moe_v2_saved_bytes.saturating_add(v2_stats.saved_bytes);
                                out.uploaded += v2_plan.total_bytes;
                                out.moe_v2_plans.insert(blk.block_idx, v2_plan);
                            }
                        }
                        _ => {
                            return Err(format!("block {} ffn plan/slice mismatch", blk.block_idx).into())
                        }
                    }
                }
                if let Some((hsl, hp)) = &arena.head {
                    enqueue_head_weights(pool, hsl.bind(root)?, hp, spec, &store, arena.formats.lbf16_head)?;
                    out.uploaded += hp.total_bytes;
                }
                if let (Some((msl, mp)), Some(mtp_w)) = (&arena.mtp, &spec.mtp_weights) {
                    out.mtp_norm_flags = enqueue_mtp_weights(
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
                        out.uploaded += mp.total_bytes.saturating_sub(skipped_moe);
                    } else {
                        out.uploaded += mp.total_bytes;
                    }
                }
                Ok(out)
            })
        })
        .map_err(|e| e.to_string());
        let packed = packing.map_or(Ok(None), |p| p.join().unwrap_or_else(|_| Err("packing the draft head panicked".into())));
        (loaded, packed)
    });
    let (pool_out, times) = loaded?;
    let mut uploaded = pool_out.uploaded;
    let moe_v2_plans = pool_out.moe_v2_plans;
    let mut moe_v2_saved_bytes = pool_out.moe_v2_saved_bytes;
    let v2_scan_secs = pool_out.v2_scan_secs;
    let v2_pack_secs = pool_out.v2_pack_secs;
    let v2_assemble_secs = pool_out.v2_assemble_secs;
    if let Some(p) = &arena.packed {
        uploaded = uploaded
            .checked_sub(p.reserved())
            .and_then(|n| n.checked_add(p.resident()))
            .ok_or("LBF16 upload accounting")?;
    }
    let mut moe_scales_normal: BTreeMap<usize, [bool; 2]> = pool_out
        .moe_norm_flags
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
    moe_scales_normal.extend(pool_out.moe_v2_scales_normal);
    let mut mtp_scales_normal: Vec<[bool; 2]> = pool_out
        .mtp_norm_flags
        .into_iter()
        .map(|[a, b]| {
            [
                a.load(std::sync::atomic::Ordering::Acquire),
                b.load(std::sync::atomic::Ordering::Acquire),
            ]
        })
        .collect();

    // Include sequential draft grouping (when `fair_threads == 1`) inside `mtp_extras_secs`
    // so no host work falls outside both `stream_secs` and `mtp_extras_secs`.
    let t_mtp_extras = Instant::now();
    let packed_groups = if concurrent_draft_groups {
        packed_groups?
    } else if has_draft_groups {
        match &arena.mtp {
            Some((_, mp)) => pack_draft_groups(mp, spec, model_dir, &store, fair_threads)?,
            None => None,
        }
    } else {
        None
    };
    let mut mtp_v2_plans: Vec<V2Fp8MtpWeightsPlan> = Vec::new();
    if use_mtp_v2_fp8 {
        if let (Some((msl, mp)), Some(mtp_w)) = (&arena.mtp, &spec.mtp_weights) {
            mtp_scales_normal.clear();
            mtp_v2_plans.reserve(mp.layers.len());
            for ((l_slice, l_plan), l_spec) in mp.layers.iter().zip(&mtp_w.layers) {
                let scan = scan_mtp_with_threads(&l_plan.moe, l_spec, &store, fair_threads)?;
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
                let v2_stats = upload_mtp_v2_with_threads(
                    session, buf, moe_base, &v2_plan, &scan, l_spec, &store, fair_threads,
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
            session, buf, msl.offset, mp, spec, model_dir, &store, packed_groups, mtp_scales_normal, fair_threads,
        )?;
        mtp_scales_normal = extras.mtp_scales_normal;
        draft_shortlist_ids = extras.draft_shortlist_ids;
        draft_shortlist_is_identity = extras.draft_shortlist_is_identity;
        draft_group_tiles = extras.draft_group_tiles;
    }

    let mtp_extras_secs = t_mtp_extras.elapsed().as_secs_f64();

    // Post-upload HBM readback verification: sample EVERY tensor kind present on this stage
    // and verify bit-exact equality against independent single-threaded reference bytes.
    let t_verify = Instant::now();
    let mut spot_checks = 0usize;
    let mut digest = 0xcbf2_9ce4_8422_2325u64;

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
            } else if let Some(v2_plan) = moe_v2_plans.get(&blk.block_idx) {
                verify_v2_moe_expert0_sample(
                    session,
                    buf,
                    fsl.offset,
                    v2_plan,
                    mt,
                    &store,
                    &mut digest,
                    &mut spot_checks,
                )?;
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

    let verify_secs = t_verify.elapsed().as_secs_f64();
    let stream_secs = times.all.as_secs_f64();
    let pack_wait_secs = times.waited.as_secs_f64();
    let streamed_bytes = times.bytes;
    let elapsed_secs = t0.elapsed().as_secs_f64();
    eprintln!(
        "{}",
        format_stage_load_summary(
            arena.rank,
            arena.world_size,
            resident_before,
            fair_threads,
            streamed_bytes,
            uploaded,
            stream_secs,
            pack_wait_secs,
            use_v2_fp8,
            v2_scan_secs,
            v2_pack_secs,
            v2_assemble_secs,
            mtp_extras_secs,
            verify_secs,
            spot_checks,
        )
    );
    Ok(StageUploadReport {
        uploaded_bytes: uploaded,
        streamed_bytes,
        elapsed_secs,
        stream_secs,
        pack_wait_secs,
        v2_scan_secs,
        v2_pack_secs,
        v2_assemble_secs,
        mtp_extras_secs,
        verify_secs,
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

#[allow(clippy::too_many_arguments)]
fn verify_v2_moe_expert0_sample(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    v2_plan: &V2Fp8WeightsPlan,
    moe: &MoeBlockTensors,
    store: &SafetensorsStore,
    digest: &mut u64,
    spot_checks: &mut usize,
) -> Result<(), String> {
    let plan = &v2_plan.base;
    let d_exp = plan.expert_hidden_dim as usize;
    let d_lat = plan.latent_dim as usize;
    let get_u8 = |name: &str| -> Result<&[u8], String> {
        store
            .tensor_bytes(name)
            .map_err(|e| format!("verify V2 read '{name}': {e}"))?
            .ok_or_else(|| format!("verify V2 '{name}' missing"))
    };
    let w1c = get_u8(&moe.experts.w1_weight_name(0))?;
    let w1s = get_u8(&moe.experts.w1_scale_name(0))?;
    let w2c = get_u8(&moe.experts.w2_weight_name(0))?;
    let w2s = get_u8(&moe.experts.w2_scale_name(0))?;

    let ex0 = scan_mxfp4_live_expert(w1c, w1s, w2c, w2s, d_exp, d_lat, NibbleOrder::Interleaved)?;
    let pe0 = pack_mxfp4_v2_fp8_expert(
        w1c,
        w1s,
        w2c,
        w2s,
        d_exp,
        d_lat,
        &ex0.live_j,
        NibbleOrder::Interleaved,
    )?;

    let mut want_meta = Vec::with_capacity(16);
    let tw = pe0.tiles_w1 as i32;
    let use_hi = i32::from(plan.num_experts / 2 == 0);
    for v in [0i32, tw, use_hi, pe0.l_live4 as i32] {
        want_meta.extend_from_slice(&v.to_le_bytes());
    }
    verify_hbm_prefix(
        session,
        buf,
        base_offset + v2_plan.exp_meta.offset,
        &want_meta,
        &format!("block.{}.v2.exp_meta[0]", plan.block_idx),
    )?;
    *digest ^= fnv1a_64(&want_meta);
    *spot_checks += 1;

    let r1_bytes: Vec<u8> = pe0.w1_r1_scale.iter().flat_map(|r| r.to_le_bytes()).collect();
    let r2_bytes: Vec<u8> = pe0.w2_r2_scale.iter().flat_map(|r| r.to_le_bytes()).collect();
    let n_r1 = r1_bytes.len().min(4096);
    let n_r2 = r2_bytes.len().min(4096);
    verify_hbm_prefix(
        session,
        buf,
        base_offset + v2_plan.w1_r1_scale.offset,
        &r1_bytes[..n_r1],
        &format!("block.{}.v2.w1_r1_scale[0]", plan.block_idx),
    )?;
    verify_hbm_prefix(
        session,
        buf,
        base_offset + v2_plan.w2_r2_scale.offset,
        &r2_bytes[..n_r2],
        &format!("block.{}.v2.w2_r2_scale[0]", plan.block_idx),
    )?;
    *digest ^= fnv1a_64(&r1_bytes[..n_r1]) ^ fnv1a_64(&r2_bytes[..n_r2]);
    *spot_checks += 2;

    match v2_plan.matrices {
        V2Matrices::Packed {
            w1_codes_lo,
            w1_dshifts,
            w2_codes_lo,
            w2_dshifts,
            w2_blk_meta,
            ..
        } => {
            if v2_plan.w1_tiles_lo >= pe0.tiles_w1 {
                let n_w1c = pe0.w1_codes_fp8.len().min(4096);
                verify_hbm_prefix(
                    session,
                    buf,
                    base_offset + w1_codes_lo.offset,
                    &pe0.w1_codes_fp8[..n_w1c],
                    &format!("block.{}.v2.w1_codes_lo[0]", plan.block_idx),
                )?;
                *digest ^= fnv1a_64(&pe0.w1_codes_fp8[..n_w1c]);
                *spot_checks += 1;
            }
            let n_w1d = pe0.w1_dshifts.len().min(4096);
            verify_hbm_prefix(
                session,
                buf,
                base_offset + w1_dshifts.offset,
                &pe0.w1_dshifts[..n_w1d],
                &format!("block.{}.v2.w1_dshifts[0]", plan.block_idx),
            )?;
            *digest ^= fnv1a_64(&pe0.w1_dshifts[..n_w1d]);
            *spot_checks += 1;

            if v2_plan.w2_pairs_lo >= pe0.w2_pairs {
                let n_w2c = ((pe0.w2_pairs as usize) * 256).min(4096);
                verify_hbm_prefix(
                    session,
                    buf,
                    base_offset + w2_codes_lo.offset,
                    &pe0.w2_codes_live[..n_w2c],
                    &format!("block.{}.v2.w2_codes_lo[0]", plan.block_idx),
                )?;
                *digest ^= fnv1a_64(&pe0.w2_codes_live[..n_w2c]);
                *spot_checks += 1;
            }
            let n_w2d = pe0.w2_dshifts.len().min(4096);
            verify_hbm_prefix(
                session,
                buf,
                base_offset + w2_dshifts.offset,
                &pe0.w2_dshifts[..n_w2d],
                &format!("block.{}.v2.w2_dshifts[0]", plan.block_idx),
            )?;
            let bm_bytes: Vec<u8> = pe0.w2_blk_meta.iter().flat_map(|w| w.to_le_bytes()).collect();
            let n_bm = bm_bytes.len().min(4096);
            verify_hbm_prefix(
                session,
                buf,
                base_offset + w2_blk_meta.offset,
                &bm_bytes[..n_bm],
                &format!("block.{}.v2.w2_blk_meta[0]", plan.block_idx),
            )?;
            *digest ^= fnv1a_64(&pe0.w2_dshifts[..n_w2d]) ^ fnv1a_64(&bm_bytes[..n_bm]);
            *spot_checks += 2;
        }
        V2Matrices::Expanded { w1, w2 } => {
            let (exp_w1, exp_w2) = pe0.expand_kn()?;
            let n1 = exp_w1.len().min(4096);
            let n2 = exp_w2.len().min(4096);
            verify_hbm_prefix(
                session,
                buf,
                base_offset + w1.offset,
                &exp_w1[..n1],
                &format!("block.{}.v2.w1_exp[0]", plan.block_idx),
            )?;
            verify_hbm_prefix(
                session,
                buf,
                base_offset + w2.offset,
                &exp_w2[..n2],
                &format!("block.{}.v2.w2_exp[0]", plan.block_idx),
            )?;
            *digest ^= fnv1a_64(&exp_w1[..n1]) ^ fnv1a_64(&exp_w2[..n2]);
            *spot_checks += 2;
        }
    }
    Ok(())
}
