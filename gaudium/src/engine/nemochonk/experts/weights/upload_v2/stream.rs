//! Bounded V2 packing, assembly and upload through the shared pinned pool.
use super::*;
use super::super::enqueue::enqueue_moe_dense_weights;
use crate::engine::w4::{append_w2_corrections, check_w2_corrections};

/// Attributable CPU phase timings for one V2 MoE block's expert packing and buffer assembly.
#[derive(Clone, Copy, Debug, Default)]
pub struct V2PhaseTimes {
    pub pack_secs: f64,
    pub assemble_secs: f64,
}

/// Conservative upper bound on host RAM required while streaming one V2 FP8 MoE block through
/// [`direct_load::Pool`] with bounded `V2BatchLimiter` (`max_live = 1` at `threads == 1`, `2` at
/// `threads >= 2`): covers `max_live` full-width `V2_STREAM_BATCH`-expert packed batches,
/// complete overflow tables (plus serialization copy), and `direct_load::packing::sending(threads)`.
/// Propagates every arithmetic overflow as `Err`.
// TODO(proof #1217): never below peak retained V2 packed batches + overflow buffers +
// pool transfer buffers for any live-channel density in `0..=d_exp`.
pub fn v2_stream_host_scratch_bytes(
    d_exp: u64,
    d_lat: u64,
    num_experts: u64,
    ovf_bytes: u64,
    threads: usize,
) -> Result<u64, String> {
    let max_live = if threads <= 1 { 1u64 } else { 2u64 };
    let batch_e = num_experts.min(V2_STREAM_BATCH as u64).max(1);
    let nblk1 = d_lat / 32;
    let nblk2 = d_exp / 32;
    let n_chunks = 1u64 << v2_w2_chunks_shift(d_exp as u32);
    let per_expert = d_exp
        .checked_mul(d_lat / 2)
        .and_then(|v| v.checked_add(d_exp.checked_mul(nblk1)?))
        .and_then(|v| v.checked_add(d_exp.checked_mul(2)?))
        .and_then(|v| v.checked_add(d_lat.checked_mul(d_exp / 2)?))
        .and_then(|v| v.checked_add(d_lat.checked_mul(nblk2)?))
        .and_then(|v| v.checked_add(d_lat.checked_mul(2)?))
        .and_then(|v| v.checked_add((nblk2 / 4 + n_chunks).checked_mul(4)?))
        .ok_or("v2_stream_host_scratch_bytes per-expert overflow")?;
    let batches = per_expert
        .checked_mul(batch_e)
        .and_then(|v| v.checked_mul(max_live))
        .ok_or("v2_stream_host_scratch_bytes batch overflow")?;
    let ovf = ovf_bytes
        .checked_mul(2)
        .ok_or("v2_stream_host_scratch_bytes ovf overflow")?;
    batches
        .checked_add(ovf)
        .and_then(|v| v.checked_add(direct_load::packing::sending(threads.max(1))))
        .ok_or_else(|| "v2_stream_host_scratch_bytes total overflow".to_string())
}

/// Checked post-scan upper bound on single-rank host RAM required to pack, assemble, serialize,
/// and stream `v2_plan` / `scan` through `direct_load::Pool`:
/// - `max_live` (`1` at `N=1`, `2` at `N>=2`) packed expert sub-batches + `sending(pool_threads)`,
/// - in-batch `V2W2OvfEntry` structs across `max_live` worst sub-batches with `2x` per-`c128`
///   `Vec::push` capacity headroom,
/// - full pre-sized block overflow tables (`ovf_idx` + `ovf_meta` + `ovf_w`) AND their serialized
///   `Vec<u8>` copies (`2x` total table bytes),
/// - `Expanded` staging (`pairs` + contiguous `w1`/`w2` buffers) when `V2Matrices::Expanded`,
/// - any concurrently executing host draft-head packing scratch (`concurrent_draft_scratch`).
// TODO(proof #1217): never below actual single-rank peak anonymous host allocations
// during `enqueue_moe_block_weights_v2_with_pool` plus concurrent draft-head packing.
pub fn v2_post_scan_host_scratch_bytes(
    v2_plan: &V2Fp8WeightsPlan,
    scan: &MoeLiveScan,
    pool_threads: usize,
    concurrent_draft_scratch: u64,
) -> Result<u64, String> {
    let d_exp = u64::from(v2_plan.base.expert_hidden_dim);
    let d_lat = u64::from(v2_plan.base.latent_dim);
    let n_c128 = d_lat / 128;
    let num_experts = u64::from(v2_plan.base.num_experts);
    let e_cnt = scan.experts.len();
    let e_half = e_cnt / 2;
    let expanded = matches!(v2_plan.matrices, V2Matrices::Expanded { .. });
    let max_live = if pool_threads <= 1 { 1u64 } else { 2u64 };

    let mut max_batch_ovf_cap_entries = 0u64;
    let mut max_batch_w1_tiles = 0u64;
    let mut scan_range = |e0: usize, e1: usize| -> Result<(), String> {
        let mut cap_entries_sum = 0u64;
        let mut tile_sum = 0u64;
        for ex in &scan.experts[e0..e1] {
            let ovf_e = u64::from(ex.w2_ovf_entries);
            // Each nonempty `c128` bucket pushes into an empty `Vec<V2W2OvfEntry>` (268 B/entry
            // -> Rust RawVec minimum nonzero capacity is 4). For any bucket with k >= 1 entries,
            // RawVec capacity <= 2*k + 2 (k=1 -> 4 <= 4; k>=5 -> next_pow2(k) < 2*k), so summing
            // 2*ovf_e + 2*min(ovf_e, n_c128) strictly upper-bounds every distribution across buckets.
            let nonempty_buckets = ovf_e.min(n_c128);
            let exp_cap_entries = ovf_e
                .checked_mul(2)
                .and_then(|v| v.checked_add(nonempty_buckets.checked_mul(2)?))
                .ok_or("v2_post_scan_host_scratch_bytes batch ovf cap overflow")?;
            cap_entries_sum = cap_entries_sum
                .checked_add(exp_cap_entries)
                .ok_or("v2_post_scan_host_scratch_bytes batch ovf sum overflow")?;
            let tw = u64::from(ex.l_live4.next_multiple_of(256).max(256) / 256);
            tile_sum = tile_sum
                .checked_add(tw)
                .ok_or("v2_post_scan_host_scratch_bytes batch tile sum overflow")?;
        }
        max_batch_ovf_cap_entries = max_batch_ovf_cap_entries.max(cap_entries_sum);
        max_batch_w1_tiles = max_batch_w1_tiles.max(tile_sum);
        Ok(())
    };
    if expanded {
        for e0 in (0..e_cnt).step_by(EXPANDED_BATCH) {
            scan_range(e0, (e0 + EXPANDED_BATCH).min(e_cnt))?;
        }
    } else {
        for e0 in (0..e_half).step_by(V2_STREAM_BATCH) {
            scan_range(e0, (e0 + V2_STREAM_BATCH).min(e_half))?;
        }
        for e0 in (e_half..e_cnt).step_by(V2_STREAM_BATCH) {
            scan_range(e0, (e0 + V2_STREAM_BATCH).min(e_cnt))?;
        }
    }

    let ovf_tables = v2_plan
        .w2_ovf_idx
        .bytes
        .checked_add(v2_plan.w2_ovf_meta.bytes)
        .and_then(|v| v.checked_add(v2_plan.w2_ovf_w.bytes))
        .ok_or("v2_post_scan_host_scratch_bytes ovf table sum overflow")?;
    let base_and_ovf =
        v2_stream_host_scratch_bytes(d_exp, d_lat, num_experts, ovf_tables, pool_threads)?;
    let entry_bytes = std::mem::size_of::<crate::engine::w4::V2W2OvfEntry>() as u64;
    let in_batch_ovf_cap = max_batch_ovf_cap_entries
        .checked_mul(entry_bytes)
        .and_then(|v| v.checked_mul(max_live))
        .ok_or("v2_post_scan_host_scratch_bytes in-batch ovf capacity overflow")?;
    let expanded_scratch = if expanded {
        max_batch_w1_tiles
            .checked_mul(256)
            .and_then(|v| v.checked_mul(d_lat))
            .and_then(|v| v.checked_mul(4))
            .ok_or("v2_post_scan_host_scratch_bytes expanded scratch overflow")?
    } else {
        0
    };
    base_and_ovf
        .checked_add(in_batch_ovf_cap)
        .and_then(|v| v.checked_add(expanded_scratch))
        .and_then(|v| v.checked_add(concurrent_draft_scratch))
        .ok_or_else(|| "v2_post_scan_host_scratch_bytes total overflow".to_string())
}

/// Validates the checked post-scan host scratch requirement for `world_size` parallel ranks
/// against `mem` via the shared cgroup-aware `HostMemory::admit_load` (checking host available
/// memory AND every ancestor cgroup's `limit` and `high` bounds) BEFORE allocating V2 batches
/// or overflow tables.
// TODO(proof #1217): refuses iff `world_size * scratch` exceeds `mem.available()`
// (minimum over host available and every ancestor cgroup's `limit` and `high`, checked_mul).
pub fn check_v2_post_scan_host_budget(
    mem: &crate::hostmem::HostMemory,
    v2_plan: &V2Fp8WeightsPlan,
    scan: &MoeLiveScan,
    pool_threads: usize,
    world_size: usize,
    concurrent_draft_scratch: u64,
) -> Result<u64, String> {
    let need =
        v2_post_scan_host_scratch_bytes(v2_plan, scan, pool_threads, concurrent_draft_scratch)?;
    let ranks = (world_size.max(1)) as u64;
    let joint = need
        .checked_mul(ranks)
        .ok_or("V2 post-scan parallel-rank host scratch overflow")?;
    mem.admit_load(&[crate::hostmem::Stage {
        what: "streaming V2 FP8 MoE block",
        keeps: 0,
        scratch: joint,
    }])?;
    Ok(need)
}

/// Bounds the number of simultaneously retained `Arc` V2 packed expert batches across sub-batches
/// and across MoE block boundaries within one `direct_load::Pool` stage load. Permits are released
/// only in [`Drop`] of the last `Arc` held by `Pool` fill closures (including on error/cancel).
// TODO(proof #1217): `live_batches() <= max_live()` (`1` for `threads == 1`, `2` for
// `threads >= 2`) at every instant across all blocks, and `live_batches() == 0` after `Pool` exits.
pub(crate) struct V2BatchLimiter {
    gate: Arc<BatchGate>,
}

struct BatchGate {
    state: std::sync::Mutex<BatchGateState>,
    cv: std::sync::Condvar,
    max_live: usize,
}

struct BatchGateState {
    live: usize,
    peak: usize,
}

struct BatchPermit {
    gate: Arc<BatchGate>,
}

impl Drop for BatchPermit {
    fn drop(&mut self) {
        if let Ok(mut st) = self.gate.state.lock() {
            st.live = st.live.saturating_sub(1);
            self.gate.cv.notify_all();
        }
    }
}

struct RetainedV2Batch {
    experts: Vec<V2Fp8ExpertPacked>,
    _permit: BatchPermit,
}

impl V2BatchLimiter {
    pub(crate) fn for_threads(threads: usize) -> Self {
        let max_live = if threads <= 1 { 1 } else { 2 };
        Self {
            gate: Arc::new(BatchGate {
                state: std::sync::Mutex::new(BatchGateState { live: 0, peak: 0 }),
                cv: std::sync::Condvar::new(),
                max_live,
            }),
        }
    }

    #[cfg(test)]
    pub(crate) fn live_batches(&self) -> usize {
        self.gate.state.lock().map(|g| g.live).unwrap_or(0)
    }

    #[cfg(test)]
    pub(crate) fn peak_live_batches(&self) -> usize {
        self.gate.state.lock().map(|g| g.peak).unwrap_or(0)
    }

    fn acquire(&self, pool: &direct_load::Pool<'_, '_>) -> Result<BatchPermit, String> {
        let mut st = self
            .gate
            .state
            .lock()
            .map_err(|_| "V2 batch limiter poisoned".to_string())?;
        loop {
            pool.check_alive()?;
            if st.live < self.gate.max_live {
                st.live += 1;
                if st.live > st.peak {
                    st.peak = st.live;
                }
                return Ok(BatchPermit {
                    gate: Arc::clone(&self.gate),
                });
            }
            let (guard, _) = self
                .gate
                .cv
                .wait_timeout(st, std::time::Duration::from_millis(20))
                .map_err(|_| "V2 batch limiter poisoned".to_string())?;
            st = guard;
        }
    }
}

const V2_STREAM_BATCH: usize = 64;

/// What the overflow tables of one block hold.
#[derive(Clone, Copy, Default)]
struct W2Counts {
    blks: usize,
    grouped_rows: usize,
    pairs: usize,
}

pub(super) struct V2BlockMeta {
    w1_tbase: Vec<usize>,
    w2_pbase: Vec<usize>,
    exp_meta_bytes: Vec<u8>,
}

/// Validates EVERY structural invariant of `v2_plan` against `block`, `scan`, and `slice_bytes`
/// BEFORE emitting ANY piece (including dense weights), for BOTH `Packed` and `Expanded` layouts.
/// Recomputes the full layout from `(&v2_plan.base, scan)` with checked raw overflow count before
/// `.max(1)` sentinel padding and requires exact structural & flag equality (`has_ovf`, every
/// tensor offset/size, tile split, pair total, and `d_exp_live`).
// TODO(proof #1217): rejects any stale/mismatched packed or expanded plan (including
// same-W2-total different-W1-tiles and raw 0 vs 1 overflow) before any piece or DMA is emitted.
pub(super) fn validate_v2_block_and_exp_meta<'b>(
    v2_plan: &V2Fp8WeightsPlan,
    scan: &MoeLiveScan,
    block: &'b BlockSpec,
    slice_bytes: u64,
) -> Result<(&'b MoeBlockTensors, V2BlockMeta), String> {
    let Some(FfnSpec::ShortcutMoe(moe)) = &block.ffn else {
        return Err(format!("block {} is not a ShortcutMoe block", block.block_idx));
    };
    let plan = &v2_plan.base;
    let expanded = matches!(v2_plan.matrices, V2Matrices::Expanded { .. });
    if block.block_idx != plan.block_idx
        || scan.block_idx != plan.block_idx
        || scan.experts.len() != plan.num_experts as usize
        || v2_plan.total_bytes > slice_bytes
    {
        return Err("V2 upload block, scan or extent mismatch".into());
    }
    let mut raw_ovf_entries = 0u32;
    for ex in &scan.experts {
        raw_ovf_entries = raw_ovf_entries
            .checked_add(ex.w2_ovf_entries)
            .ok_or("V2 scan raw w2_ovf_entries overflow")?;
    }
    if v2_plan.has_ovf != (raw_ovf_entries > 0)
        || v2_plan.w2_ovf_entries != raw_ovf_entries.max(1)
    {
        return Err(format!(
            "V2 plan overflow mismatch vs scan: plan(w2_ovf_entries={}, has_ovf={}) != scan(raw={raw_ovf_entries})",
            v2_plan.w2_ovf_entries, v2_plan.has_ovf
        ));
    }
    let derived_packed = V2Fp8WeightsPlan::from_scan(plan, scan)?;
    let mut derived = if expanded {
        derived_packed.expanded()?
    } else {
        derived_packed
    };
    // `saved_bytes` depends on the original uncompacted `MoeWeightsPlan::total_bytes` and
    // `host_upload_scratch` is informational host staging headroom; every physical device slice,
    // extent, split, cap, and flag must match identically.
    derived.saved_bytes = v2_plan.saved_bytes;
    derived.base.host_upload_scratch = v2_plan.base.host_upload_scratch;
    if derived != *v2_plan {
        return Err(format!(
            "V2 {} plan does not match current scan layout (block {})",
            if expanded { "expanded" } else { "packed" },
            block.block_idx
        ));
    }

    Ok((moe, block_meta(scan)))
}

pub(super) fn block_meta(scan: &MoeLiveScan) -> V2BlockMeta {
    let e_cnt = scan.experts.len();
    let e_half = e_cnt / 2;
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
    V2BlockMeta { w1_tbase, w2_pbase, exp_meta_bytes }
}

#[allow(clippy::too_many_arguments)]
fn resolve_v2_expert_inputs<'env>(
    moe: &MoeBlockTensors,
    scan: &MoeLiveScan,
    store: &'env SafetensorsStore,
    e_start: usize,
    e_end: usize,
) -> Result<Vec<(&'env [u8], &'env [u8], &'env [u8], &'env [u8], Vec<u16>)>, String> {
    let n = e_end - e_start;
    let mut raw_slices = Vec::with_capacity(n);
    for e in e_start..e_end {
        let eu = e as u64;
        let get_u8 = |name: &str| -> Result<&'env [u8], String> {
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
            scan.experts[e].live_j.clone(),
        ));
    }
    Ok(raw_slices)
}

#[allow(clippy::too_many_arguments)]
fn submit_v2_pack_range<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    moe: &MoeBlockTensors,
    scan: &MoeLiveScan,
    store: &'env SafetensorsStore,
    e_start: usize,
    e_end: usize,
    d_exp: usize,
    d_lat: usize,
) -> Result<direct_load::packing::TaskGroup<(Vec<V2Fp8ExpertPacked>, f64)>, String> {
    let inputs = resolve_v2_expert_inputs(moe, scan, store, e_start, e_end)?;
    let n = inputs.len();
    let chunks = pool.threads().min(n).max(1);
    let per = n.div_ceil(chunks);
    let mut iter = inputs.into_iter();
    let mut tasks: Vec<
        Box<dyn FnOnce() -> Result<(Vec<V2Fp8ExpertPacked>, f64), String> + Send + 'env>,
    > = Vec::with_capacity(chunks);
    for _ in 0..chunks {
        let chunk: Vec<_> = iter.by_ref().take(per).collect();
        if chunk.is_empty() {
            break;
        }
        tasks.push(Box::new(move || {
            let t0 = std::time::Instant::now();
            let mut out = Vec::with_capacity(chunk.len());
            for (w1c, w1s, w2c, w2s, lj) in chunk {
                direct_load::check_stop()?;
                out.push(pack_mxfp4_v2_fp8_expert(
                    w1c,
                    w1s,
                    w2c,
                    w2s,
                    d_exp,
                    d_lat,
                    &lj,
                    NibbleOrder::Interleaved,
                )?);
            }
            Ok((out, t0.elapsed().as_secs_f64()))
        }));
    }
    pool.submit_tasks(tasks)
}

fn join_v2_pack_group(
    group: direct_load::packing::TaskGroup<(Vec<V2Fp8ExpertPacked>, f64)>,
    expected_n: usize,
) -> Result<(Vec<V2Fp8ExpertPacked>, f64), String> {
    let parts = group.join()?;
    let mut out = Vec::with_capacity(expected_n);
    let mut max_chunk_secs = 0.0f64;
    for (chunk, secs) in parts {
        max_chunk_secs = max_chunk_secs.max(secs);
        out.extend(chunk);
    }
    Ok((out, max_chunk_secs))
}

#[allow(clippy::too_many_arguments)]
fn pack_v2_expert_range(
    moe: &MoeBlockTensors,
    scan: &MoeLiveScan,
    store: &SafetensorsStore,
    e_start: usize,
    e_end: usize,
    d_exp: usize,
    d_lat: usize,
    threads: usize,
) -> Result<(Vec<V2Fp8ExpertPacked>, f64), String> {
    direct_load::check_stop()?;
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
    let t_pack = std::time::Instant::now();
    let threads = threads.clamp(1, n.max(1));
    let packed: Vec<V2Fp8ExpertPacked> = if threads == 1 {
        let mut out = Vec::with_capacity(n);
        for &(w1c, w1s, w2c, w2s, lj) in &raw_slices {
            out.push(pack_mxfp4_v2_fp8_expert(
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
        out
    } else {
        let mut slots: Vec<Option<V2Fp8ExpertPacked>> = (0..n).map(|_| None).collect();
        let per = n.div_ceil(threads).max(1);
        crate::threads::scope_result(|sc| -> Result<(), String> {
            let mut handles = Vec::new();
            for (ci, out_chunk) in slots.chunks_mut(per).enumerate() {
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
                crate::threads::wait(h).map_err(|_| "V2 FP8 pack thread panicked".to_string())??;
            }
            Ok(())
        })?;
        slots.into_iter().map(|o| o.unwrap()).collect()
    };
    let pack_secs = t_pack.elapsed().as_secs_f64();
    Ok((packed, pack_secs))
}

#[allow(clippy::too_many_arguments)]
fn collect_v2_batch_scales_and_ovf(
    packed: &mut [V2Fp8ExpertPacked],
    e_start: usize,
    d_lat: usize,
    n_c128: usize,
    scan: &MoeLiveScan,
    [tiles, records]: [u32; 2],
    ovf_idx: &mut [i32],
    ovf_meta: &mut Vec<i32>,
    ovf_w: &mut Vec<f32>,
    counts: &mut W2Counts,
) -> Result<(usize, Vec<u8>, Vec<u8>), String> {
    let half_w1_tiles: usize = packed.iter().map(|p| p.tiles_w1 as usize).sum();
    let mut c_w1_r1 = Vec::with_capacity(half_w1_tiles * 256 * 2);
    let mut c_w2_r2 = Vec::with_capacity(packed.len() * d_lat * 2);
    for (local, pe) in packed.iter_mut().enumerate() {
        let e = e_start + local;
        counts.blks += pe.w2_ovf_blks;
        // Take overflow entries out of `pe` so retained `Arc<RetainedV2Batch>` closures in `Pool`
        // never retain `V2W2OvfEntry` structs after collection.
        let by_c128 = std::mem::take(&mut pe.w2_ovf_by_c128);
        for (c128, entries) in by_c128.into_iter().enumerate().take(n_c128) {
            if entries.is_empty() {
                continue;
            }
            let start = (ovf_meta.len() / 4) as i32;
            let count = entries.len() as i32;
            let idx_off = (e * n_c128 + c128) * 2;
            ovf_idx[idx_off] = start;
            ovf_idx[idx_off + 1] = count;
            let rows = append_w2_corrections(&entries, tiles, records, ovf_meta, ovf_w);
            counts.grouped_rows += rows;
            counts.pairs += usize::from(rows > 0);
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
    Ok((half_w1_tiles, c_w1_r1, c_w2_r2))
}

fn finalize_v2_ovf_tables(
    v2_plan: &V2PoolUploadDesc,
    ovf_idx: &[i32],
    ovf_meta: &mut Vec<i32>,
    ovf_w: &mut Vec<f32>,
    counts: W2Counts,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, V2UploadStats), String> {
    let raw_packed_entries = (ovf_meta.len() / 4) as u32;
    // Compare raw packed overflow count AND `has_ovf` flag BEFORE inserting the dummy 1-entry
    // sentinel so a raw `0 <-> 1` mismatch can never pass silently.
    if (raw_packed_entries > 0) != v2_plan.has_ovf
        || raw_packed_entries.max(1) != v2_plan.w2_ovf_entries
    {
        return Err(format!(
            "upload_moe_block_weights_v2: packed raw w2_ovf_entries {raw_packed_entries} (has_ovf={}) != planned (w2_ovf_entries={}, has_ovf={})",
            raw_packed_entries > 0,
            v2_plan.w2_ovf_entries,
            v2_plan.has_ovf
        ));
    }
    if ovf_meta.is_empty() {
        ovf_meta.extend_from_slice(&[0, 0, 0, 0]);
        ovf_w.extend_from_slice(&[0.0f32; 64]);
    }
    // The card reads these tables without a check of its own.
    check_w2_corrections(ovf_idx, ovf_meta, ovf_w, v2_plan.d_exp_live / 256)?;
    let packed_ovf_entries = (ovf_meta.len() / 4) as u32;
    let ovf_idx_b: Vec<u8> = ovf_idx.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ovf_meta_b: Vec<u8> = ovf_meta.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ovf_w_b: Vec<u8> = ovf_w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let stats = V2UploadStats {
        d_exp_live: v2_plan.d_exp_live,
        w1_total_tiles: v2_plan.w1_total_tiles,
        w2_pairs_total: v2_plan.w2_pairs_lo + v2_plan.w2_pairs_hi,
        w1_flushed_blks: 0,
        w2_flushed_blks: 0,
        max_flushed_abs: 0.0,
        w2_ovf_blks: counts.blks,
        w2_grouped_rows: counts.grouped_rows,
        w2_grouped_pairs: counts.pairs,
        w2_ovf_entries: if v2_plan.has_ovf { packed_ovf_entries } else { 0 },
        saved_bytes: v2_plan.saved_bytes,
    };
    Ok((ovf_idx_b, ovf_meta_b, ovf_w_b, stats))
}

/// Runs the three synchronous V2 matrix assembly passes within `threads` workers, propagating
/// any child panic as `Err` BEFORE any buffer is emitted.
fn run_v2_sync_assembly(
    threads: usize,
    fill_w2_codes: impl FnOnce() + Send,
    fill_w1: impl FnOnce() + Send,
    fill_w2_meta: impl FnOnce(),
) -> Result<(), String> {
    if threads <= 1 {
        fill_w2_codes();
        fill_w1();
        fill_w2_meta();
        return Ok(());
    }
    crate::threads::scope_result(|sc| {
        let h1 = sc.spawn(fill_w2_codes);
        let r2 = if threads >= 3 {
            let h2 = sc.spawn(fill_w1);
            fill_w2_meta();
            crate::threads::wait(h2)
                .map_err(|_| "V2 sync w1 assembly thread panicked".to_string())
        } else {
            fill_w1();
            fill_w2_meta();
            Ok(())
        };
        let r1 = crate::threads::wait(h1)
            .map_err(|_| "V2 sync w2 assembly thread panicked".to_string());
        r1?;
        r2?;
        Ok(())
    })
}

// TODO(proof #1217): each emitted slice stays in the checked V2 layout for both trunk and MTP.
pub(super) fn emit_v2_pool(
    v2_plan: &V2PoolUploadDesc,
    scan: &MoeLiveScan,
    moe: &MoeBlockTensors,
    store: &SafetensorsStore,
    meta: V2BlockMeta,
    threads: usize,
    mut emit: impl FnMut(&str, u64, Vec<u8>) -> Result<(), String>,
) -> Result<(V2UploadStats, V2PhaseTimes), String> {
    let plan = v2_plan;
    let expanded = matches!(v2_plan.matrices, V2Matrices::Expanded { .. });
    let mut phase_times = V2PhaseTimes::default();
    let e_cnt = plan.num_experts as usize;
    let e_half = e_cnt / 2;
    let d_exp = plan.expert_hidden_dim as usize;
    let d_lat = plan.latent_dim as usize;
    let nt2 = d_lat / 256;
    let n_c128 = d_lat / 128;
    let rb1 = d_lat / 2;
    let rs1 = d_lat / 32;
    let rs2 = d_exp / 32;
    let n_chunks = 1usize << v2_w2_chunks_shift(plan.expert_hidden_dim);
    let bm_stride = rs2 / 4 + n_chunks;
    let w1_tile_c_bytes = 256 * rb1;
    let w1_tile_s_bytes = 256 * rs1;
    let w1_tiles_lo = v2_plan.w1_tiles_lo as usize;
    let w2_pairs_lo = v2_plan.w2_pairs_lo as usize;
    let w2_pairs_hi = v2_plan.w2_pairs_hi as usize;
    let blk_idx = scan.block_idx;
    let w1_tbase = meta.w1_tbase;
    let w2_pbase = meta.w2_pbase;

    emit(
        &format!("block.{blk_idx}.v2.exp_meta"),
        v2_plan.exp_meta.offset,
        meta.exp_meta_bytes,
    )?;

    let ovf_cap = v2_plan.w2_ovf_entries as usize;
    let mut ovf_idx = vec![0i32; 2 * n_c128 * e_cnt];
    let mut ovf_meta: Vec<i32> = Vec::with_capacity(
        ovf_cap
            .checked_mul(4)
            .ok_or("emit_moe_block_weights_v2 ovf_meta capacity overflow")?,
    );
    let mut ovf_w: Vec<f32> = Vec::with_capacity(
        ovf_cap
            .checked_mul(64)
            .ok_or("emit_moe_block_weights_v2 ovf_w capacity overflow")?,
    );
    let mut counts = W2Counts::default();
    let threads = threads.max(1);

    // Exact half ranges for `Packed` (`[0, e_half)` and `[e_half, e_cnt)`) so odd `e_cnt` never
    // runs a third iteration that overwrites `w2_codes_hi` with zeros.
    let ranges: Vec<(usize, usize)> = if expanded {
        (0..e_cnt)
            .step_by(EXPANDED_BATCH)
            .map(|s| (s, (s + EXPANDED_BATCH).min(e_cnt)))
            .collect()
    } else {
        vec![(0, e_half), (e_half, e_cnt)]
    };

    for (e_start, e_end) in ranges {
        let n = e_end - e_start;
        let (mut packed, pack_s) =
            pack_v2_expert_range(moe, scan, store, e_start, e_end, d_exp, d_lat, threads)?;
        phase_times.pack_secs += pack_s;

        let t_asm = std::time::Instant::now();
        let (half_w1_tiles, c_w1_r1, c_w2_r2) = collect_v2_batch_scales_and_ovf(
            &mut packed,
            e_start,
            d_lat,
            n_c128,
            scan,
            [v2_plan.d_exp_live / 256, v2_plan.w2_ovf_entries],
            &mut ovf_idx,
            &mut ovf_meta,
            &mut ovf_w,
            &mut counts,
        )?;
        let t0 = w1_tbase[e_start] as u64;
        phase_times.assemble_secs += t_asm.elapsed().as_secs_f64();

        emit(
            &format!("block.{blk_idx}.v2.w1_r1_scale.{e_start}"),
            v2_plan.w1_r1_scale.offset + t0 * 512,
            c_w1_r1,
        )?;
        emit(
            &format!("block.{blk_idx}.v2.w2_r2_scale.{e_start}"),
            v2_plan.w2_r2_scale.offset + (e_start * d_lat * 2) as u64,
            c_w2_r2,
        )?;

        if let V2Matrices::Expanded { w1, w2 } = v2_plan.matrices {
            let t_exp = std::time::Instant::now();
            let bytes = half_w1_tiles * 256 * d_lat;
            let mut left = Vec::with_capacity(bytes);
            let mut right = Vec::with_capacity(bytes);
            let exp_pairs: Vec<(Vec<u8>, Vec<u8>)> = if threads == 1 || packed.len() <= 1 {
                let mut out = Vec::with_capacity(packed.len());
                for pe in &packed {
                    out.push(pe.expand_kn()?);
                }
                out
            } else {
                let mut slots: Vec<Option<(Vec<u8>, Vec<u8>)>> =
                    (0..packed.len()).map(|_| None).collect();
                let per = packed.len().div_ceil(threads).max(1);
                let packed_ref = &packed;
                crate::threads::scope_result(|sc| -> Result<(), String> {
                    let mut hs = Vec::new();
                    for (ci, out_c) in slots.chunks_mut(per).enumerate() {
                        let s0 = ci * per;
                        let src = &packed_ref[s0..s0 + out_c.len()];
                        hs.push(sc.spawn(move || -> Result<(), String> {
                            for (dst, pe) in out_c.iter_mut().zip(src) {
                                *dst = Some(pe.expand_kn()?);
                            }
                            Ok(())
                        }));
                    }
                    for h in hs {
                        crate::threads::wait(h).map_err(|_| "V2 expand_kn thread panicked".to_string())??;
                    }
                    Ok(())
                })?;
                slots.into_iter().map(|o| o.unwrap()).collect()
            };
            for (a, b) in exp_pairs {
                left.extend_from_slice(&a);
                right.extend_from_slice(&b);
            }
            phase_times.assemble_secs += t_exp.elapsed().as_secs_f64();
            let offset = t0 * 256 * d_lat as u64;
            for (tag, slice, data) in [("w1_exp", w1, left), ("w2_exp", w2, right)] {
                if data.len() != bytes || offset + bytes as u64 > slice.bytes {
                    return Err("expanded V2 upload outside matrix".into());
                }
                emit(
                    &format!("block.{blk_idx}.v2.{tag}.{e_start}"),
                    slice.offset + offset,
                    data,
                )?;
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
        } = v2_plan.matrices
        else {
            return Err("expected packed V2 matrix layout".into());
        };

        let t_asm2 = std::time::Instant::now();
        let half_idx = usize::from(e_start >= e_half);
        let half_pairs = if half_idx == 0 { w2_pairs_lo } else { w2_pairs_hi };

        let mut w1_lo_start: Option<usize> = None;
        let mut w1_lo_tiles = 0usize;
        let mut w1_hi_start: Option<usize> = None;
        let mut w1_hi_tiles = 0usize;
        for (local, pe) in packed.iter().enumerate() {
            let tb = w1_tbase[e_start + local];
            let tw = pe.tiles_w1 as usize;
            for ti in 0..tw {
                let gt = tb + ti;
                if gt < w1_tiles_lo {
                    w1_lo_start.get_or_insert(gt);
                    w1_lo_tiles += 1;
                } else {
                    w1_hi_start.get_or_insert(gt - w1_tiles_lo);
                    w1_hi_tiles += 1;
                }
            }
        }

        let mut w1_lo_buf = vec![0u8; w1_lo_tiles * w1_tile_c_bytes];
        let mut w1_hi_buf = vec![0u8; w1_hi_tiles * w1_tile_c_bytes];
        let mut c_w1_ds = vec![0u8; half_w1_tiles * w1_tile_s_bytes];
        let mut w2_half_buf = vec![0u8; nt2 * half_pairs * 256];
        let mut c_w2_ds = vec![0u8; n * nt2 * 256 * rs2];
        let mut c_w2_bm = vec![0u8; n * bm_stride * 4];

        let packed_ref = &packed;
        let w1_tbase_ref = &w1_tbase;
        let w2_pbase_ref = &w2_pbase;
        let fill_w2_codes = |w2_buf: &mut [u8]| {
            let tq_slice_bytes = half_pairs * 256;
            for (tq, tq_dst) in w2_buf.chunks_exact_mut(tq_slice_bytes).enumerate() {
                for (local, pe) in packed_ref.iter().enumerate() {
                    let pb = w2_pbase_ref[e_start + local];
                    let np = pe.w2_pairs as usize;
                    let dst_off = pb * 256;
                    tq_dst[dst_off..dst_off + np * 256]
                        .copy_from_slice(&pe.w2_codes_live[tq * np * 256..(tq + 1) * np * 256]);
                }
            }
        };
        let fill_w1 = |lo_ref: &mut [u8], hi_ref: &mut [u8], ds1_ref: &mut [u8]| {
            let mut lo_pos = 0usize;
            let mut hi_pos = 0usize;
            let mut ds1_pos = 0usize;
            for (local, pe) in packed_ref.iter().enumerate() {
                let tb = w1_tbase_ref[e_start + local];
                let tw = pe.tiles_w1 as usize;
                for ti in 0..tw {
                    let gt = tb + ti;
                    let tile_slice =
                        &pe.w1_codes_fp8[ti * w1_tile_c_bytes..(ti + 1) * w1_tile_c_bytes];
                    if gt < w1_tiles_lo {
                        lo_ref[lo_pos..lo_pos + w1_tile_c_bytes].copy_from_slice(tile_slice);
                        lo_pos += w1_tile_c_bytes;
                    } else {
                        hi_ref[hi_pos..hi_pos + w1_tile_c_bytes].copy_from_slice(tile_slice);
                        hi_pos += w1_tile_c_bytes;
                    }
                }
                let dlen = pe.w1_dshifts.len();
                ds1_ref[ds1_pos..ds1_pos + dlen].copy_from_slice(&pe.w1_dshifts);
                ds1_pos += dlen;
            }
        };
        let fill_w2_meta = |ds2_ref: &mut [u8], bm_ref: &mut [u8]| {
            let mut ds2_pos = 0usize;
            let mut bm_pos = 0usize;
            for pe in packed_ref {
                let dlen = pe.w2_dshifts.len();
                ds2_ref[ds2_pos..ds2_pos + dlen].copy_from_slice(&pe.w2_dshifts);
                ds2_pos += dlen;
                for &w_bm in &pe.w2_blk_meta {
                    bm_ref[bm_pos..bm_pos + 4].copy_from_slice(&w_bm.to_le_bytes());
                    bm_pos += 4;
                }
            }
        };
        run_v2_sync_assembly(
            threads,
            || fill_w2_codes(&mut w2_half_buf),
            || fill_w1(&mut w1_lo_buf, &mut w1_hi_buf, &mut c_w1_ds),
            || fill_w2_meta(&mut c_w2_ds, &mut c_w2_bm),
        )?;
        phase_times.assemble_secs += t_asm2.elapsed().as_secs_f64();
        drop(packed);

        if let Some(gt0) = w1_lo_start {
            emit(
                &format!("block.{blk_idx}.v2.w1_codes_lo.{e_start}"),
                w1_codes_lo.offset + (gt0 * w1_tile_c_bytes) as u64,
                w1_lo_buf,
            )?;
        }
        if let Some(gt0) = w1_hi_start {
            emit(
                &format!("block.{blk_idx}.v2.w1_codes_hi.{e_start}"),
                w1_codes_hi.offset + (gt0 * w1_tile_c_bytes) as u64,
                w1_hi_buf,
            )?;
        }
        emit(
            &format!("block.{blk_idx}.v2.w1_dshifts.{e_start}"),
            w1_dshifts.offset + t0 * (w1_tile_s_bytes as u64),
            c_w1_ds,
        )?;
        let w2_slice_off = if half_idx == 0 {
            w2_codes_lo.offset
        } else {
            w2_codes_hi.offset
        };
        emit(
            &format!("block.{blk_idx}.v2.w2_codes.{half_idx}"),
            w2_slice_off,
            w2_half_buf,
        )?;
        emit(
            &format!("block.{blk_idx}.v2.w2_dshifts.{e_start}"),
            w2_dshifts.offset + (e_start * nt2 * 256 * rs2) as u64,
            c_w2_ds,
        )?;
        emit(
            &format!("block.{blk_idx}.v2.w2_blk_meta.{e_start}"),
            w2_blk_meta.offset + (e_start * bm_stride * 4) as u64,
            c_w2_bm,
        )?;
    }

    let (ovf_idx_b, ovf_meta_b, ovf_w_b, stats) =
        finalize_v2_ovf_tables(v2_plan, &ovf_idx, &mut ovf_meta, &mut ovf_w, counts)?;
    emit(
        &format!("block.{blk_idx}.v2.w2_ovf_idx"),
        v2_plan.w2_ovf_idx.offset,
        ovf_idx_b,
    )?;
    emit(
        &format!("block.{blk_idx}.v2.w2_ovf_meta"),
        v2_plan.w2_ovf_meta.offset,
        ovf_meta_b,
    )?;
    emit(
        &format!("block.{blk_idx}.v2.w2_ovf_w"),
        v2_plan.w2_ovf_w.offset,
        ovf_w_b,
    )?;

    Ok((stats, phase_times))
}

/// Streams all dense + V2 FP8-143 living-row compacted weights of one Shortcut Latent MoE block
/// through the shared bounded pinned [`direct_load::Pool`] using ONLY `pool`'s existing
/// `pool.threads()` workers (zero extra OS threads) and bounded retained batch count via `limiter`
/// (`<= 1` batch at `threads == 1`, `<= 2` at `threads >= 2`, across sub-batches and block
/// boundaries). Validates full plan/scan/overflow consistency before emitting any piece (even
/// dense) and bounds every subspan strictly inside its target tensor slice.
// TODO(proof #1217): emitted bytes over `0..v2_plan.total_bytes` are bit-identical to
// `emit_moe_block_weights_v2(..., 1, ...)` for every `threads >= 1`, including `V2_W2_TAIL_PAIRS`
// zero tails and FP32 overflow tables; active workers <= `pool.threads()`; retained batches <=
// `limiter.max_live` across block boundaries; stale/undersized plans emit 0 pieces.
pub(crate) fn enqueue_moe_block_weights_v2_with_pool<'env>(
    pool: &direct_load::Pool<'_, 'env>,
    base: Span,
    v2_plan: &V2Fp8WeightsPlan,
    scan: &MoeLiveScan,
    block: &BlockSpec,
    store: &'env SafetensorsStore,
    limiter: &V2BatchLimiter,
    packed: bool,
    raw: [bool; 2],
) -> Result<(V2UploadStats, V2PhaseTimes), String> {
    // 1. Validate FULL structural plan, flags, and checked raw overflow BEFORE emitting any piece.
    let (moe, meta) = validate_v2_block_and_exp_meta(v2_plan, scan, block, base.bytes())?;
    enqueue_moe_dense_weights(pool, base, &v2_plan.base, block, store, packed, raw)?;

    let plan = &v2_plan.base;
    let expanded = matches!(v2_plan.matrices, V2Matrices::Expanded { .. });
    let e_cnt = plan.num_experts as usize;
    let e_half = e_cnt / 2;
    let d_exp = plan.expert_hidden_dim as usize;
    let d_lat = plan.latent_dim as usize;
    let nt2 = d_lat / 256;
    let n_c128 = d_lat / 128;
    let rb1 = d_lat / 2;
    let rs1 = d_lat / 32;
    let rs2 = d_exp / 32;
    let n_chunks = 1usize << v2_w2_chunks_shift(plan.expert_hidden_dim);
    let bm_stride = rs2 / 4 + n_chunks;
    let w1_tile_c_bytes = 256 * rb1;
    let w1_tile_s_bytes = 256 * rs1;
    let w1_tiles_lo = v2_plan.w1_tiles_lo as usize;
    let w2_pairs_lo = v2_plan.w2_pairs_lo as usize;
    let w2_pairs_hi = v2_plan.w2_pairs_hi as usize;
    let blk_idx = block.block_idx;
    let w1_tbase = meta.w1_tbase;
    let w2_pbase = meta.w2_pbase;

    let exp_meta_span = v2_plan.exp_meta.bind(base)?;
    pool.copy(&format!("block.{blk_idx}.v2.exp_meta"), exp_meta_span, meta.exp_meta_bytes)
        .map_err(|e| e.to_string())?;

    // Pre-bind every target tensor span so every write is strictly bounded inside its own tensor.
    let w1_r1_span = v2_plan.w1_r1_scale.bind(base)?;
    let w2_r2_span = v2_plan.w2_r2_scale.bind(base)?;

    // Partition into sub-batches that never cross the `e_half` boundary for `Packed` layout.
    let mut ranges: Vec<(usize, usize, bool)> = Vec::new();
    if expanded {
        for e0 in (0..e_cnt).step_by(EXPANDED_BATCH) {
            ranges.push((e0, (e0 + EXPANDED_BATCH).min(e_cnt), false));
        }
    } else {
        for e0 in (0..e_half).step_by(V2_STREAM_BATCH) {
            let e1 = (e0 + V2_STREAM_BATCH).min(e_half);
            ranges.push((e0, e1, e1 == e_half));
        }
        for e0 in (e_half..e_cnt).step_by(V2_STREAM_BATCH) {
            let e1 = (e0 + V2_STREAM_BATCH).min(e_cnt);
            ranges.push((e0, e1, e1 == e_cnt));
        }
    }

    let mut phase_times = V2PhaseTimes::default();
    let ovf_cap = v2_plan.w2_ovf_entries as usize;
    let mut ovf_idx = vec![0i32; 2 * n_c128 * e_cnt];
    let mut ovf_meta: Vec<i32> = Vec::with_capacity(
        ovf_cap
            .checked_mul(4)
            .ok_or("enqueue_moe_block_weights_v2 ovf_meta capacity overflow")?,
    );
    let mut ovf_w: Vec<f32> = Vec::with_capacity(
        ovf_cap
            .checked_mul(64)
            .ok_or("enqueue_moe_block_weights_v2 ovf_w capacity overflow")?,
    );
    let mut counts = W2Counts::default();
    let allow_lookahead = pool.threads() >= 2;

    let enqueue_batch = |e_start: usize,
                         e_end: usize,
                         is_half_end: bool,
                         mut batch: RetainedV2Batch,
                         ovf_idx: &mut [i32],
                         ovf_meta: &mut Vec<i32>,
                         ovf_w: &mut Vec<f32>,
                         counts: &mut W2Counts,
                         assemble_secs: &mut f64|
     -> Result<(), String> {
        let t_asm = std::time::Instant::now();
        let (batch_w1_tiles, c_w1_r1, c_w2_r2) = collect_v2_batch_scales_and_ovf(
            &mut batch.experts,
            e_start,
            d_lat,
            n_c128,
            scan,
            [v2_plan.d_exp_live / 256, v2_plan.w2_ovf_entries],
            ovf_idx,
            ovf_meta,
            ovf_w,
            counts,
        )?;
        let batch = Arc::new(batch);
        let t0 = w1_tbase[e_start] as u64;
        *assemble_secs += t_asm.elapsed().as_secs_f64();

        let dst_r1 = w1_r1_span
            .subspan(t0 * 512, c_w1_r1.len() as u64)
            .map_err(|e| format!("block.{blk_idx}.v2.w1_r1_scale: {e}"))?;
        pool.copy(&format!("block.{blk_idx}.v2.w1_r1_scale.{e_start}"), dst_r1, c_w1_r1)
            .map_err(|e| e.to_string())?;
        let dst_r2 = w2_r2_span
            .subspan((e_start * d_lat * 2) as u64, c_w2_r2.len() as u64)
            .map_err(|e| format!("block.{blk_idx}.v2.w2_r2_scale: {e}"))?;
        pool.copy(&format!("block.{blk_idx}.v2.w2_r2_scale.{e_start}"), dst_r2, c_w2_r2)
            .map_err(|e| e.to_string())?;

        if let V2Matrices::Expanded { w1, w2 } = v2_plan.matrices {
            let t_exp = std::time::Instant::now();
            let bytes = batch_w1_tiles * 256 * d_lat;
            let mut left = Vec::with_capacity(bytes);
            let mut right = Vec::with_capacity(bytes);
            let batch_c = Arc::clone(&batch);
            let indices: Vec<usize> = (0..batch.experts.len()).collect();
            let pairs = pool.par_try_map(indices, move |idx| batch_c.experts[idx].expand_kn())?;
            for (a, b) in pairs {
                left.extend_from_slice(&a);
                right.extend_from_slice(&b);
            }
            *assemble_secs += t_exp.elapsed().as_secs_f64();
            let offset = t0 * 256 * d_lat as u64;
            for (tag, slice, data) in [("w1_exp", w1, left), ("w2_exp", w2, right)] {
                let t_span = slice.bind(base)?;
                if data.len() != bytes || offset + bytes as u64 > t_span.bytes() {
                    return Err("expanded V2 upload outside matrix".into());
                }
                let dst = t_span
                    .subspan(offset, data.len() as u64)
                    .map_err(|e| format!("block.{blk_idx}.v2.{tag}: {e}"))?;
                pool.copy(&format!("block.{blk_idx}.v2.{tag}.{e_start}"), dst, data)
                    .map_err(|e| e.to_string())?;
            }
            return Ok(());
        }

        let V2Matrices::Packed {
            w1_codes_lo,
            w1_codes_hi,
            w1_dshifts,
            w2_codes_lo,
            w2_codes_hi,
            w2_dshifts,
            w2_blk_meta,
        } = v2_plan.matrices
        else {
            return Err("expected packed V2 matrix layout".into());
        };
        let w1_lo_span = w1_codes_lo.bind(base)?;
        let w1_hi_span = w1_codes_hi.bind(base)?;
        let w1_ds_span = w1_dshifts.bind(base)?;
        let w2_lo_span = w2_codes_lo.bind(base)?;
        let w2_hi_span = w2_codes_hi.bind(base)?;
        let w2_ds_span = w2_dshifts.bind(base)?;
        let w2_bm_span = w2_blk_meta.bind(base)?;

        let t_meta = std::time::Instant::now();
        let n = e_end - e_start;
        let half_idx = usize::from(e_start >= e_half);
        let half_pairs = if half_idx == 0 { w2_pairs_lo } else { w2_pairs_hi };

        let mut w1_lo_start: Option<usize> = None;
        let mut lo_tiles: Vec<(u16, u16)> = Vec::new();
        let mut w1_hi_start: Option<usize> = None;
        let mut hi_tiles: Vec<(u16, u16)> = Vec::new();
        let mut all_tiles: Vec<(u16, u16)> = Vec::with_capacity(batch_w1_tiles);
        let mut pair_ends: Vec<usize> = Vec::with_capacity(n);
        let mut batch_pairs = 0usize;
        let mut c_w2_bm = Vec::with_capacity(n * bm_stride * 4);

        for (local, pe) in batch.experts.iter().enumerate() {
            let tb = w1_tbase[e_start + local];
            let tw = pe.tiles_w1 as usize;
            for ti in 0..tw {
                let gt = tb + ti;
                let entry = (local as u16, ti as u16);
                all_tiles.push(entry);
                if gt < w1_tiles_lo {
                    w1_lo_start.get_or_insert(gt);
                    lo_tiles.push(entry);
                } else {
                    w1_hi_start.get_or_insert(gt - w1_tiles_lo);
                    hi_tiles.push(entry);
                }
            }
            batch_pairs += pe.w2_pairs as usize;
            pair_ends.push(batch_pairs);
            for &w_bm in &pe.w2_blk_meta {
                c_w2_bm.extend_from_slice(&w_bm.to_le_bytes());
            }
        }
        *assemble_secs += t_meta.elapsed().as_secs_f64();

        // Stream w1_codes_lo and w1_codes_hi straight from `batch` into pinned UploadBuffers,
        // bounded strictly within each target tensor span.
        for (tag, target_span, start_opt, tiles) in [
            ("w1_codes_lo", w1_lo_span, w1_lo_start, lo_tiles),
            ("w1_codes_hi", w1_hi_span, w1_hi_start, hi_tiles),
        ] {
            let Some(gt0) = start_opt else {
                continue;
            };
            let tiles = Arc::new(tiles);
            let batch_c = Arc::clone(&batch);
            let dst = target_span
                .subspan(
                    (gt0 * w1_tile_c_bytes) as u64,
                    (tiles.len() * w1_tile_c_bytes) as u64,
                )
                .map_err(|e| format!("block.{blk_idx}.v2.{tag}: {e}"))?;
            pool.pack(
                &format!("block.{blk_idx}.v2.{tag}.{e_start}"),
                dst,
                w1_tile_c_bytes,
                move |at, out| {
                    let t_begin = at / w1_tile_c_bytes;
                    let n_t = out.len() / w1_tile_c_bytes;
                    for k in 0..n_t {
                        let (local, ti) = tiles[t_begin + k];
                        let src = &batch_c.experts[local as usize].w1_codes_fp8
                            [ti as usize * w1_tile_c_bytes..(ti as usize + 1) * w1_tile_c_bytes];
                        out[k * w1_tile_c_bytes..(k + 1) * w1_tile_c_bytes].copy_from_slice(src);
                    }
                    Ok(())
                },
            )
            .map_err(|e| e.to_string())?;
        }

        // Stream w1_dshifts straight from `batch`, bounded within `w1_dshifts`.
        {
            let all_tiles = Arc::new(all_tiles);
            let batch_c = Arc::clone(&batch);
            let dst = w1_ds_span
                .subspan(
                    t0 * (w1_tile_s_bytes as u64),
                    (all_tiles.len() * w1_tile_s_bytes) as u64,
                )
                .map_err(|e| format!("block.{blk_idx}.v2.w1_dshifts: {e}"))?;
            pool.pack(
                &format!("block.{blk_idx}.v2.w1_dshifts.{e_start}"),
                dst,
                w1_tile_s_bytes,
                move |at, out| {
                    let t_begin = at / w1_tile_s_bytes;
                    let n_t = out.len() / w1_tile_s_bytes;
                    for k in 0..n_t {
                        let (local, ti) = all_tiles[t_begin + k];
                        let src = &batch_c.experts[local as usize].w1_dshifts
                            [ti as usize * w1_tile_s_bytes..(ti as usize + 1) * w1_tile_s_bytes];
                        out[k * w1_tile_s_bytes..(k + 1) * w1_tile_s_bytes].copy_from_slice(src);
                    }
                    Ok(())
                },
            )
            .map_err(|e| e.to_string())?;
        }

        // Stream w2_codes_lo / w2_codes_hi per `tq` tile directly into pinned UploadBuffers,
        // bounded within its target half tensor and appending `V2_W2_TAIL_PAIRS` zero pairs at
        // the end of each half.
        let w2_target_span = if half_idx == 0 {
            w2_lo_span
        } else {
            w2_hi_span
        };
        let p0 = w2_pbase[e_start];
        let emit_pairs = batch_pairs + if is_half_end { V2_W2_TAIL_PAIRS as usize } else { 0 };
        if is_half_end && p0 + emit_pairs != half_pairs {
            return Err(format!(
                "block.{blk_idx}.v2.w2_codes.{half_idx}: pair total {} != planned {half_pairs}",
                p0 + emit_pairs
            ));
        }
        let pair_ends = Arc::new(pair_ends);
        for tq in 0..nt2 {
            let pair_ends_c = Arc::clone(&pair_ends);
            let batch_c = Arc::clone(&batch);
            let dst = w2_target_span
                .subspan(((tq * half_pairs + p0) * 256) as u64, (emit_pairs * 256) as u64)
                .map_err(|e| format!("block.{blk_idx}.v2.w2_codes.{half_idx}.{tq}: {e}"))?;
            pool.pack(
                &format!("block.{blk_idx}.v2.w2_codes.{half_idx}.{e_start}.t{tq}"),
                dst,
                256,
                move |at, out| {
                    let mut pair = at / 256;
                    let rem_pairs = out.len() / 256;
                    let mut written = 0usize;
                    let mut local = pair_ends_c.partition_point(|&end| end <= pair);
                    while written < rem_pairs {
                        if local >= batch_c.experts.len() {
                            out[written * 256..].fill(0);
                            break;
                        }
                        let prev_end = if local == 0 { 0 } else { pair_ends_c[local - 1] };
                        let np = pair_ends_c[local] - prev_end;
                        let in_exp = pair - prev_end;
                        let take = (np - in_exp).min(rem_pairs - written);
                        let src_off = (tq * np + in_exp) * 256;
                        out[written * 256..(written + take) * 256].copy_from_slice(
                            &batch_c.experts[local].w2_codes_live[src_off..src_off + take * 256],
                        );
                        written += take;
                        pair += take;
                        local += 1;
                    }
                    Ok(())
                },
            )
            .map_err(|e| e.to_string())?;
        }

        // Stream w2_dshifts directly from `batch`, bounded within `w2_dshifts`.
        {
            let exp_ds_bytes = nt2 * 256 * rs2;
            let step = if exp_ds_bytes <= direct_load::UPLOAD_CHUNK {
                exp_ds_bytes
            } else {
                256
            };
            let batch_c = Arc::clone(&batch);
            let dst = w2_ds_span
                .subspan((e_start * exp_ds_bytes) as u64, (n * exp_ds_bytes) as u64)
                .map_err(|e| format!("block.{blk_idx}.v2.w2_dshifts: {e}"))?;
            pool.pack(
                &format!("block.{blk_idx}.v2.w2_dshifts.{e_start}"),
                dst,
                step,
                move |at, out| {
                    let mut pos = at;
                    let mut written = 0usize;
                    while written < out.len() {
                        let local = pos / exp_ds_bytes;
                        let in_exp = pos % exp_ds_bytes;
                        let take = (exp_ds_bytes - in_exp).min(out.len() - written);
                        out[written..written + take].copy_from_slice(
                            &batch_c.experts[local].w2_dshifts[in_exp..in_exp + take],
                        );
                        written += take;
                        pos += take;
                    }
                    Ok(())
                },
            )
            .map_err(|e| e.to_string())?;
        }

        let dst_bm = w2_bm_span
            .subspan((e_start * bm_stride * 4) as u64, c_w2_bm.len() as u64)
            .map_err(|e| format!("block.{blk_idx}.v2.w2_blk_meta: {e}"))?;
        pool.copy(&format!("block.{blk_idx}.v2.w2_blk_meta.{e_start}"), dst_bm, c_w2_bm)
            .map_err(|e| e.to_string())?;
        Ok(())
    };

    if !ranges.is_empty() {
        let (e0, e1, _) = ranges[0];
        let p0 = limiter.acquire(pool)?;
        let g0 = submit_v2_pack_range(pool, moe, scan, store, e0, e1, d_exp, d_lat)?;
        let (first_packed, p_s) = join_v2_pack_group(g0, e1 - e0)?;
        phase_times.pack_secs += p_s;
        let mut cur_batch = RetainedV2Batch {
            experts: first_packed,
            _permit: p0,
        };

        for bi in 0..ranges.len() {
            let (e_start, e_end, is_half_end) = ranges[bi];
            if allow_lookahead {
                if let Some(&(ne0, ne1, _)) = ranges.get(bi + 1) {
                    // Acquire next batch permit BEFORE queueing lookahead tasks so total live
                    // batches (including any earlier block's still-draining `Pool` closures)
                    // can never exceed `limiter.max_live` (`2`). Lookahead runs on `Pool`'s
                    // existing `self.threads` workers behind higher-priority piece fills.
                    let next_permit = limiter.acquire(pool)?;
                    let next_group =
                        submit_v2_pack_range(pool, moe, scan, store, ne0, ne1, d_exp, d_lat)?;
                    enqueue_batch(
                        e_start,
                        e_end,
                        is_half_end,
                        cur_batch,
                        &mut ovf_idx,
                        &mut ovf_meta,
                        &mut ovf_w,
                        &mut counts,
                        &mut phase_times.assemble_secs,
                    )?;
                    let (next_packed, next_s) = join_v2_pack_group(next_group, ne1 - ne0)?;
                    phase_times.pack_secs += next_s;
                    cur_batch = RetainedV2Batch {
                        experts: next_packed,
                        _permit: next_permit,
                    };
                    continue;
                }
            }

            enqueue_batch(
                e_start,
                e_end,
                is_half_end,
                cur_batch,
                &mut ovf_idx,
                &mut ovf_meta,
                &mut ovf_w,
                &mut counts,
                &mut phase_times.assemble_secs,
            )?;

            if let Some(&(ne0, ne1, _)) = ranges.get(bi + 1) {
                // `threads == 1`: strictly sequential — wait for previous batch's last fill
                // closure to drop its permit (`max_live == 1`) before packing the next batch.
                let next_permit = limiter.acquire(pool)?;
                let next_group =
                    submit_v2_pack_range(pool, moe, scan, store, ne0, ne1, d_exp, d_lat)?;
                let (next_packed, next_s) = join_v2_pack_group(next_group, ne1 - ne0)?;
                phase_times.pack_secs += next_s;
                cur_batch = RetainedV2Batch {
                    experts: next_packed,
                    _permit: next_permit,
                };
            } else {
                break;
            }
        }
    }

    let (ovf_idx_b, ovf_meta_b, ovf_w_b, stats) =
        finalize_v2_ovf_tables(&V2PoolUploadDesc::from(v2_plan), &ovf_idx, &mut ovf_meta, &mut ovf_w, counts)?;
    for (tag, slice, bytes) in [
        ("w2_ovf_idx", v2_plan.w2_ovf_idx, ovf_idx_b),
        ("w2_ovf_meta", v2_plan.w2_ovf_meta, ovf_meta_b),
        ("w2_ovf_w", v2_plan.w2_ovf_w, ovf_w_b),
    ] {
        let dst = slice.bind(base)?;
        pool.copy(&format!("block.{blk_idx}.v2.{tag}"), dst, bytes)
            .map_err(|e| e.to_string())?;
    }
    Ok((stats, phase_times))
}

#[cfg(test)]
#[path = "stream_tests.rs"]
mod tests;
