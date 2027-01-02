//! Bounded opt-in served prefill V2 route capture (`GAUDIUM_NEMO_SERVED_ROUTE_CAPTURE`).
//!
//! Captures one selected `(rank, block, tile/pos)` occurrence at the already-drained end of a
//! served V2 FP8-143 prefill block execution, reusing [`crate::engine::nemochonk::experts::route_census`]
//! for invariant validation, CPU reconstruction, SHA-256 provenance, JSON dump serialization, and
//! optional `NCSVACT1` activation bundle export for exact replay in `v2-route-census`.
//! Zero buffers, copies, launches, synchronization, or logging occur when disabled.

use super::session::LiveCardSession;
use super::{write_stage_stderr_line, ExpertClass, StageArenaPlan, WideMoeCacheKey};
use crate::engine::direct_experts::routes::Routes;
use crate::engine::nemochonk::experts::route_census::{
    block_checkpoint_digest_fields, checkpoint_index_digest, encode_served_act_bundle,
    sha256_bytes_hex, validate_v2_route_snapshot, write_dump_file_new,
    write_served_act_bundle_new, RouteCaptureMode, RouteCompactLayout, RouteDispatchMode,
    RouteSource, ServedRouteCaptureSpec, V2RouteMeta, V2RouteSnapshot,
    INPUT_SOURCE_SERVED_PREFILL_COUNTS_ONLY, INPUT_SOURCE_SERVED_PREFILL_PM,
    ROUTE_CENSUS_SCHEMA_VERSION,
};
use crate::engine::nemochonk::experts::weights::{SpanSlice, V2Fp8WeightSpans, V2Fp8WeightsPlan};
use crate::engine::nemochonk::experts::wide::{V2ScratchLayout, V2WidePlan, WideMoeSchedule};
use crate::engine::nemochonk::spec::NemoChonkSpec;
use g2cf_exec::arena::Span;
use g2cf_exec::runtime::dag::ResidentBuffer;
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

/// Per-call prefill segment coordinates handed from `exec_cached_prefill_segment_inner` to the
/// diagnostic hook inside `run_wide_moe_programs` without altering decode callers.
#[derive(Clone, Copy, Debug)]
pub(super) struct ActiveServedTile {
    pub cur_pos: u64,
    pub valid_rows: u32,
}

/// Compact metadata describing the compiled V2 schedule for one `WideMoeCacheKey`.
#[derive(Clone, Copy, Debug)]
pub(super) struct CapturedV2SchedInfo {
    pub vp: V2WidePlan,
    pub sc: V2ScratchLayout,
    pub scratch: Span,
    pub compact: Option<(Span, RouteCompactLayout, u32)>,
}

impl CapturedV2SchedInfo {
    pub(super) fn from_schedule(sched: &WideMoeSchedule) -> Option<Box<Self>> {
        let (vp, sc, _) = sched.v2?;
        let compact = sched.v2_compact_route_info().map(|(src, _, total, cw, c1, c2)| {
            (src, RouteCompactLayout { c_waves: cw, w1_cols: c1, w2_cols: c2 }, total)
        });
        Some(Box::new(Self { vp, sc, scratch: sched.scratch, compact }))
    }
}

/// Single-shot served prefill route capture state owned by `DirectStageBackend`.
pub(super) struct ServedRouteCapture {
    cfg: ServedRouteCaptureSpec,
    ckpt_index_digest: String,
    seen_tiles: usize,
    captured: bool,
    saved_sched: BTreeMap<WideMoeCacheKey, CapturedV2SchedInfo>,
}

/// Check the chosen destination before opening the card. Every final write
/// additionally uses create_new so a concurrent writer can never be overwritten.
pub(super) fn check_destination(cfg: &ServedRouteCaptureSpec) -> Result<(), String> {
    let dir = &cfg.out_dir;
    let fail = |e| format!("served route capture directory {}: {e}", dir.display());
    fs::create_dir_all(dir).map_err(fail)?;
    let prefix = format!("served_r{}_b{:02}_p", cfg.rank, cfg.block_idx);
    for entry in fs::read_dir(dir).map_err(fail)? {
        let path = entry.map_err(fail)?.path();
        let Some(name) = path.file_name() else { continue };
        let name = name.to_string_lossy();
        let Some(rest) = name.strip_prefix(prefix.as_str()) else { continue };
        let Some((pos, tile)) = rest.split_once("_t") else { continue };
        if cfg.pos.is_some_and(|p| pos.parse::<u64>() != Ok(p)) {
            continue;
        }
        if tile.starts_with(&format!("{}_", cfg.tile_occurrence)) {
            return Err(format!("served route capture destination already contains {}", path.display()));
        }
    }
    Ok(())
}

impl ServedRouteCapture {
    /// Initializes capture state only on the selected `rank`, failing closed before serving if
    /// the requested block is absent or not a V2 FP8-143 MoE block.
    pub(super) fn from_parsed_for_stage(
        parsed: Option<ServedRouteCaptureSpec>,
        arena: &StageArenaPlan,
        model_dir: &Path,
        moe_v2_plans: &BTreeMap<usize, V2Fp8WeightsPlan>,
    ) -> Result<Option<Box<Self>>, String> {
        let Some(cfg) = parsed else {
            return Ok(None);
        };
        if cfg.rank != arena.rank {
            return Ok(None);
        }
        if !arena.formats.v2_experts {
            return Err(format!(
                "served route capture rank={} block={} requires V2 FP8-143 experts",
                cfg.rank, cfg.block_idx
            ));
        }
        if !arena.blocks.iter().any(|b| b.block_idx == cfg.block_idx) {
            return Err(format!(
                "served route capture block={} is not assigned to rank={}",
                cfg.block_idx, cfg.rank
            ));
        }
        if !moe_v2_plans.contains_key(&cfg.block_idx) {
            return Err(format!(
                "served route capture block={} on rank={} is not a V2 FP8-143 MoE block",
                cfg.block_idx, cfg.rank
            ));
        }
        let ckpt_index_digest = checkpoint_index_digest(model_dir)?;
        Ok(Some(Box::new(Self {
            cfg,
            ckpt_index_digest,
            seen_tiles: 0,
            captured: false,
            saved_sched: BTreeMap::new(),
        })))
    }

    /// Records the compiled V2 schedule metadata for `key` (fails closed on paired overlap).
    pub(super) fn needs_schedule(&self, block: usize, class: ExpertClass, rows: u32) -> bool {
        !self.captured && block == self.cfg.block_idx && class == ExpertClass::Reading
            && self.cfg.rows.is_none_or(|n| n == rows)
    }

    pub(super) fn note_compiled_sched(
        &mut self,
        key: WideMoeCacheKey,
        info: Option<Box<CapturedV2SchedInfo>>,
    ) -> Result<(), String> {
        let Some(info) = info else {
            return Ok(());
        };
        if key.block_idx == self.cfg.block_idx && info.vp.paired {
            return Err(format!(
                "served route capture does not support paired V2 overlap on block={}",
                self.cfg.block_idx
            ));
        }
        if key.block_idx == self.cfg.block_idx {
            self.saved_sched.insert(key, *info);
        }
        Ok(())
    }

    /// Drops cached schedule metadata for evicted `wide_moe_cache` entries.
    pub(super) fn retain_keys(&mut self, keep: impl Fn(&WideMoeCacheKey) -> bool) {
        self.saved_sched.retain(|k, _| keep(k));
    }

    /// Returns `true` for the single prefill tile matching `(block, pos?, rows?, tile)`.
    pub(super) fn should_capture(
        &mut self,
        block_idx: usize,
        expert_class: ExpertClass,
        cur_pos: u64,
        sub_rows: u32,
    ) -> bool {
        if self.captured
            || block_idx != self.cfg.block_idx
            || expert_class != ExpertClass::Reading
        {
            return false;
        }
        if self.cfg.pos.is_some_and(|p| p != cur_pos) {
            return false;
        }
        if self.cfg.rows.is_some_and(|r| r != sub_rows) {
            return false;
        }
        let occ = self.seen_tiles;
        self.seen_tiles += 1;
        occ == self.cfg.tile_occurrence
    }

    pub(super) fn sched_info(&self, key: &WideMoeCacheKey) -> Option<CapturedV2SchedInfo> {
        self.saved_sched.get(key).copied()
    }

    /// Drained readback, invariant check, and artifact write for the selected served tile.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn capture_after_run(
        &mut self,
        live: &mut LiveCardSession,
        routes: Option<&Routes>,
        spec: &NemoChonkSpec,
        rank: usize,
        block_idx: usize,
        dim: u32,
        num_streams: u32,
        tile_ctx: ActiveServedTile,
        sub_rows: u32,
        v2_plan: &V2Fp8WeightsPlan,
        v2_sp: V2Fp8WeightSpans,
        info: CapturedV2SchedInfo,
        r_block_in: Span,
        r_post_mixer: Span,
        r_out: Span,
    ) -> Result<(), String> {
        if self.captured {
            return Ok(());
        }
        if info.vp.paired {
            return Err("served route capture does not support paired V2 overlap schedules".into());
        }
        if tile_ctx.valid_rows == 0 || tile_ctx.valid_rows > sub_rows {
            return Err(format!(
                "served route capture invalid valid_rows={} for sub_rows={sub_rows}",
                tile_ctx.valid_rows
            ));
        }
        if !disjoint_stream_spans(r_block_in, r_post_mixer, r_out) {
            return Err(
                "served route capture refused: r_block_in, r_post_mixer, and r_out must be pairwise disjoint".into(),
            );
        }
        let blk = spec
            .blocks
            .get(block_idx)
            .ok_or_else(|| format!("served route capture block {block_idx} out of spec range"))?;
        let (d, s) = (dim, num_streams);
        let want_stream_bytes = u64::from(sub_rows)
            .checked_mul(u64::from(d))
            .and_then(|v| v.checked_mul(u64::from(s)))
            .and_then(|v| v.checked_mul(2))
            .ok_or("served route capture stream byte size overflow")?;
        for (name, sp) in [
            ("r_block_in", r_block_in),
            ("r_post_mixer", r_post_mixer),
            ("r_out", r_out),
        ] {
            if sp.bytes() != want_stream_bytes {
                return Err(format!(
                    "served route capture {name} size {} B != expected {want_stream_bytes} B",
                    sp.bytes()
                ));
            }
        }
        if self.cfg.save_inputs {
            let need = want_stream_bytes
                .checked_mul(3)
                .and_then(|v| v.checked_add(crate::engine::nemochonk::experts::route_census::SERVED_ACT_HEADER_BYTES as u64))
                .ok_or("served route capture bundle size overflow")?;
            if need > self.cfg.max_bytes {
                return Err(format!(
                    "served route capture activation bundle ({need} B) exceeds max_bytes={} B",
                    self.cfg.max_bytes
                ));
            }
        }

        let bind = |sl: SpanSlice| sl.bind(info.scratch).map_err(|e| e.to_string());
        let exp_meta = bytes_to_i32s(&download_span_from_live(live, v2_sp.exp_meta)?)?;
        let ovf_idx = bytes_to_i32s(&download_span_from_live(live, v2_sp.w2_ovf_idx)?)?;
        let ids = bytes_to_i32s(&download_span_from_live(live, bind(info.sc.ids)?)?)?;
        let rw_in = Some(bytes_to_f32s(&download_span_from_live(live, bind(info.sc.rw_in)?)?)?);
        let rw_sorted = Some(bytes_to_f32s(&download_span_from_live(live, bind(info.sc.rw_sorted)?)?)?);
        let hist = if info.vp.use_3pass_plan {
            let h_slice = info.sc.hist.ok_or("3-pass V2 plan missing hist span")?;
            Some(bytes_to_i32s(&download_span_from_live(live, bind(h_slice)?)?)?)
        } else {
            None
        };
        let row_map = bytes_to_i32s(&download_span_from_live(live, bind(info.sc.row_map)?)?)?;
        let slot_map = bytes_to_i32s(&download_span_from_live(live, bind(info.sc.slot_map)?)?)?;
        let slot_meta = bytes_to_i32s(&download_span_from_live(live, bind(info.sc.slot_meta)?)?)?;
        let route_words = match (info.compact, routes) {
            (Some((src_span, _, total_words)), Some(r)) => {
                let rbuf = r
                    .buffer()
                    .ok_or("served route capture compact route_words missing backing buffer")?;
                let rstorage = r.storage().map_err(|e| format!("routes.storage: {e}"))?;
                let off = src_span
                    .address()
                    .checked_sub(rstorage.address())
                    .ok_or("compact route span precedes route arena")?;
                let raw = live
                    .session
                    .download_range(rbuf, off, u64::from(total_words) * 4)
                    .map_err(|e| format!("download compact route_words: {e}"))?;
                Some(bytes_to_u32s(&raw)?)
            }
            (Some(_), None) => {
                return Err("compact V2 schedule active without Routes handle".into());
            }
            (None, _) => None,
        };

        let (act_buffers, input_source, bi_sha, mx_sha, out_sha) = if self.cfg.save_inputs {
            let bi = download_span_from_live(live, r_block_in)?;
            let pm = download_span_from_live(live, r_post_mixer)?;
            let out = download_span_from_live(live, r_out)?;
            let bi_sha = sha256_bytes_hex(&bi);
            let pm_sha = sha256_bytes_hex(&pm);
            let out_sha = sha256_bytes_hex(&out);
            (
                Some((bi, pm, out)),
                INPUT_SOURCE_SERVED_PREFILL_PM,
                bi_sha,
                pm_sha,
                out_sha,
            )
        } else {
            let zero = "0".repeat(64);
            (
                None,
                INPUT_SOURCE_SERVED_PREFILL_COUNTS_ONLY,
                zero.clone(),
                zero.clone(),
                zero,
            )
        };

        let ckpt_digest = block_checkpoint_digest_fields(
            &self.ckpt_index_digest,
            block_idx,
            v2_plan.d_exp_live,
            v2_plan.w1_total_tiles,
            v2_plan.w1_tiles_lo,
            v2_plan.w1_tiles_hi,
            v2_plan.w2_pairs_lo,
            v2_plan.w2_pairs_hi,
            v2_plan.w2_ovf_entries,
            v2_plan.has_ovf,
            v2_plan.total_bytes,
            v2_plan.saved_bytes,
            &exp_meta,
            &ovf_idx,
        );
        let (dispatch_mode, compact_layout) = match info.compact {
            Some((_, layout, _)) => (RouteDispatchMode::Compact, Some(layout)),
            None => (RouteDispatchMode::Static, None),
        };
        let meta = V2RouteMeta {
            schema_version: ROUTE_CENSUS_SCHEMA_VERSION,
            block_idx,
            checkpoint_layer: blk.ffn_ckpt_layer,
            rows: sub_rows,
            valid_rows: tile_ctx.valid_rows,
            num_experts: info.vp.num_experts,
            top_k: info.vp.top_k,
            slot_rows: info.vp.slot_rows,
            n_slots: info.vp.n_slots,
            w_exp: info.vp.w_exp,
            d_lat: info.vp.d_lat,
            d_exp_orig: info.vp.d_exp_orig,
            d_exp_live: info.vp.d_exp_live,
            dispatch_mode,
            route_source: RouteSource::Routed,
            compact: compact_layout,
            input_source: input_source.to_owned(),
            ref_rows_available: tile_ctx.valid_rows,
            checkpoint_digest: ckpt_digest.clone(),
            input_bi_sha256: bi_sha,
            input_mx_sha256: mx_sha,
            output_sha256: out_sha.clone(),
            experiment: self.cfg.experiment.clone(),
            build: env!("CARGO_PKG_VERSION").to_owned(),
        };
        let snap = V2RouteSnapshot {
            meta,
            exp_meta,
            ids,
            rw_in,
            rw_sorted,
            hist,
            row_map,
            slot_map,
            slot_meta,
            route_words,
        };
        let census = validate_v2_route_snapshot(&snap, Some(&ovf_idx))
            .map_err(|e| format!("served route capture validation FAILED: {e}"))?;

        let stem = format!(
            "served_r{rank}_b{block_idx:02}_p{}_t{}_{}x{}_h{}_{}",
            tile_ctx.cur_pos,
            self.cfg.tile_occurrence,
            sub_rows,
            tile_ctx.valid_rows,
            info.vp.slot_rows,
            dispatch_mode.as_str(),
        );
        let census_path = self.cfg.out_dir.join(format!("{stem}.census.jsonl"));
        write_text_file_new(&census_path, &format!("{}\n", census.to_json_line()))?;
        if self.cfg.mode == RouteCaptureMode::Full {
            let dump_path = self.cfg.out_dir.join(format!("{stem}.route.json"));
            write_dump_file_new(&dump_path, &snap)?;
            if let Some((bi, pm, out)) = act_buffers {
                let act_bytes = encode_served_act_bundle(
                    sub_rows,
                    tile_ctx.valid_rows,
                    d,
                    s,
                    block_idx,
                    rank,
                    tile_ctx.cur_pos,
                    &census.plan_digest,
                    &ckpt_digest,
                    &bi,
                    &pm,
                    Some(&out),
                    self.cfg.max_bytes,
                )?;
                let act_path = self.cfg.out_dir.join(format!("{stem}.act.bin"));
                write_served_act_bundle_new(&act_path, &act_bytes)?;
            }
        }
        self.captured = true;
        write_stage_stderr_line(&format!(
            "[stage {rank}] served_route_capture: blk={block_idx:02} ckpt_layer={:?} pos={} tile={} rows={}/{} H={} disp={} D={} max={} S={}/{}/{} dup_pairs={} ovf_hits={} ovf_evals={} plan_sha={} out_sha={} dir={}\n",
            blk.ffn_ckpt_layer,
            tile_ctx.cur_pos,
            self.cfg.tile_occurrence,
            tile_ctx.valid_rows,
            sub_rows,
            info.vp.slot_rows,
            dispatch_mode.as_str(),
            census.distinct_experts_useful,
            census.max_expert_count_useful,
            census.occupied_slots_actual,
            census.occupied_slots_h32_useful,
            census.occupied_slots_h64_useful,
            census.same_wave_dup_pairs,
            census.correction_hits.as_ref().map_or(0, |c| c.total_group_hits),
            census.correction_hits.as_ref().map_or(0, |c| c.total_entry_evals),
            &census.plan_digest[..16],
            &out_sha[..16],
            self.cfg.out_dir.display(),
        ));
        Ok(())
    }
}

/// Checks that `r_block_in`, `r_post_mixer`, and `r_out` are strictly pairwise disjoint.
fn disjoint_stream_spans(r_block_in: Span, r_post_mixer: Span, r_out: Span) -> bool {
    !r_block_in.overlaps(r_post_mixer)
        && !r_block_in.overlaps(r_out)
        && !r_post_mixer.overlaps(r_out)
}

/// Computes `(buffer_offset, len)` if `span` lies strictly within `base`.
// TODO(proof #1217): offset + span.bytes() <= base.bytes() with checked subtraction/addition.
fn span_offset_in_base(base: Span, span: Span) -> Option<(u64, u64)> {
    let off = span.address().checked_sub(base.address())?;
    let end = off.checked_add(span.bytes())?;
    (end <= base.bytes()).then_some((off, span.bytes()))
}

fn resolve_live_span(live: &LiveCardSession, span: Span) -> Result<(ResidentBuffer, u64, u64), String> {
    if let Some((off, len)) = span_offset_in_base(live.arena_base, span) {
        return Ok((live.arena_buf, off, len));
    }
    if let (Some(buf), Some(base)) = (live.border_banks_buf, live.border_banks_base) {
        if let Some((off, len)) = span_offset_in_base(base, span) {
            return Ok((buf, off, len));
        }
    }
    Err(format!(
        "served route capture span {:#x} ({} B) lies outside arena and border buffers",
        span.address(),
        span.bytes()
    ))
}

fn download_span_from_live(live: &mut LiveCardSession, span: Span) -> Result<Vec<u8>, String> {
    let (buf, off, len) = resolve_live_span(live, span)?;
    live.session
        .download_range(buf, off, len)
        .map_err(|e| format!("download span at off={off} len={len}: {e}"))
}

fn write_text_file_new(path: &Path, text: &str) -> Result<(), String> {
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .map_err(|e| format!("create {} (refusing overwrite): {e}", path.display()))?;
    f.write_all(text.as_bytes())
        .map_err(|e| format!("write {}: {e}", path.display()))
}

fn bytes_to_i32s(bytes: &[u8]) -> Result<Vec<i32>, String> {
    if bytes.len() % 4 != 0 {
        return Err(format!("i32 buffer length {} is not a multiple of 4", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn bytes_to_u32s(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if bytes.len() % 4 != 0 {
        return Err(format!("u32 buffer length {} is not a multiple of 4", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn bytes_to_f32s(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() % 4 != 0 {
        return Err(format!("f32 buffer length {} is not a multiple of 4", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::experts::route_census::parse_served_route_capture_spec;
    use g2cf_exec::arena::Arena;

    fn mk_capture(spec: &str) -> ServedRouteCapture {
        ServedRouteCapture {
            cfg: parse_served_route_capture_spec(spec).unwrap(),
            ckpt_index_digest: "0".repeat(64),
            seen_tiles: 0,
            captured: false,
            saved_sched: BTreeMap::new(),
        }
    }

    #[test]
    fn capture_destination_rejects_same_selector_without_replacing_its_output() {
        let dir = std::env::temp_dir().join(format!("gaudium-served-route-test-{}", std::process::id()));
        let cfg = parse_served_route_capture_spec(
            &format!("rank=1,block=13,tile=2,pos=4096,out={}", dir.display()),
        ).unwrap();
        fs::create_dir(&dir).unwrap();
        let other = dir.join("served_r1_b13_p8192_t2_1024x1024_h32_static.census.jsonl");
        fs::write(&other, b"old").unwrap();
        check_destination(&cfg).unwrap();
        let same = dir.join("served_r1_b13_p4096_t2_1024x1024_h32_static.census.jsonl");
        fs::write(&same, b"keep").unwrap();
        assert!(check_destination(&cfg).unwrap_err().contains("already contains"));
        assert_eq!(fs::read(&same).unwrap(), b"keep");
        fs::remove_file(same).unwrap();
        fs::remove_file(other).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn should_capture_filters_block_class_pos_rows_and_runs_once() {
        let mut cap = mk_capture("rank=1,block=13,tile=1,pos=4096,rows=1024,out=/tmp/rc");
        assert!(!cap.should_capture(12, ExpertClass::Reading, 4096, 1024));
        assert!(!cap.should_capture(13, ExpertClass::Writing, 4096, 1024));
        assert!(!cap.should_capture(13, ExpertClass::Reading, 0, 1024));
        assert!(!cap.should_capture(13, ExpertClass::Reading, 4096, 512));
        // tile=0 skipped, tile=1 captured, tile=2 skipped because captured=true
        assert!(!cap.should_capture(13, ExpertClass::Reading, 4096, 1024));
        assert!(cap.should_capture(13, ExpertClass::Reading, 4096, 1024));
        cap.captured = true;
        assert!(!cap.should_capture(13, ExpertClass::Reading, 4096, 1024));
    }

    #[test]
    fn disjoint_and_bounds_checks_fail_closed() {
        let arena = Arena::hbm(0x1001_6000_0000_0000, 4096).unwrap().backing();
        let a = arena.subspan(0, 1024).unwrap();
        let b = arena.subspan(1024, 1024).unwrap();
        let c = arena.subspan(2048, 1024).unwrap();
        let overlap = arena.subspan(512, 1024).unwrap();
        assert!(disjoint_stream_spans(a, b, c));
        assert!(!disjoint_stream_spans(a, overlap, c));
        assert!(!disjoint_stream_spans(a, b, overlap));
        assert_eq!(span_offset_in_base(arena, b), Some((1024, 1024)));
        let outside = Arena::hbm(0x1001_6001_0000_0000, 1024).unwrap().backing();
        assert_eq!(span_offset_in_base(arena, outside), None);
        let sub = arena.subspan(0, 1024).unwrap();
        assert_eq!(span_offset_in_base(sub, b), None);
    }
}
