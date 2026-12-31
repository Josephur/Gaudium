//! Readback verification, draft head upload helpers, and MTP upload results.
use super::*;

/// Lightweight 64-bit FNV-1a checksum used to verify HBM readback of uploaded tensors.
pub(super) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub(super) fn verify_hbm_prefix(
    session: &mut DagSession,
    buf: ResidentBuffer,
    offset: u64,
    expected: &[u8],
    label: &str,
) -> Result<(), String> {
    let mut got = vec![0u8; expected.len()];
    let mut at = 0usize;
    session
        .consume_range(buf, offset, expected.len() as u64, |piece| {
            let end = at + piece.len();
            got[at..end].copy_from_slice(piece);
            at = end;
            Ok(())
        })
        .map_err(|e| format!("HBM readback verify '{label}': {e}"))?;
    if got != expected {
        let pos = got.iter().zip(expected).position(|(a, b)| a != b).unwrap_or(0);
        return Err(format!(
            "HBM readback mismatch in '{label}' at byte {pos} (got {:#04x}, want {:#04x})",
            got[pos], expected[pos]
        ));
    }
    Ok(())
}

pub struct MtpUploadResult {
    pub mtp_scales_normal: Vec<[bool; 2]>,
    pub draft_shortlist_ids: Vec<i32>,
    pub draft_shortlist_is_identity: bool,
    /// The tile of every token's row in the grouped draft head (empty without one).
    pub draft_group_tiles: Vec<u32>,
}

/// Resolve the order and checkpoint fingerprint once, before dividing the stage workers.
pub(super) fn draft_group_table(
    plan: &groups::GroupsPlan,
    spec: &NemoChonkSpec,
    model_dir: &Path,
) -> Result<groups::cache::Table, String> {
    let vocab = spec.vocab_size as usize;
    let order = expand_shortlist_to_full_order(
        &select_draft_shortlist_ids(Some(model_dir), vocab, plan.shape.fixed)?,
        vocab,
    )?;
    let mut source = crate::sha256::Sha256::new();
    let index = if model_dir.join("consolidated.safetensors.index.json").is_file() {
        "consolidated.safetensors.index.json"
    } else {
        "model.safetensors.index.json"
    };
    crate::checkpoint_id::hash_checkpoint_files(&mut source, model_dir, "params.json", index)
        .map_err(|e| format!("draft groups checkpoint: {e}"))?;
    source.update_str(&spec.output.name);
    let model = std::path::absolute(model_dir).map_err(|e| e.to_string())?;
    let cache = crate::engine::fp8_pack::default_fp8_dir(&model).join("draft-groups");
    groups::cache::Table::new(&cache, source, *plan, order)
}

pub(super) fn pack_draft_groups(
    groups_plan: &groups::GroupsPlan,
    table: &groups::cache::Table,
    spec: &NemoChonkSpec,
    store: &SafetensorsStore,
    threads: usize,
) -> Result<groups::PackedGroups, String> {
    let start = Instant::now();
    let rows = store
        .tensor_bytes(&spec.output.name)
        .map_err(|e| format!("draft groups read '{}': {e}", spec.output.name))?
        .ok_or_else(|| format!("tensor '{}' has no mapped bytes", spec.output.name))?;
    let (packed, timing) = table.load(rows, threads)?;
    write_stage_stderr_line(&format!(
        "[nemochonk] draft head: {} groups of output rows, {} of {} tiles, largest {} rows, {:.2} s (cache={}, workers={threads}, group={:.3} s, pack={:.3} s, cache_io_check={:.3} s)\n",
        groups_plan.shape.groups, packed.used_tiles, groups_plan.tiles, packed.largest, start.elapsed().as_secs_f32(),
        if timing.hit { "hit" } else { "miss" }, timing.group, timing.pack, timing.cache
    ));
    Ok(packed)
}

/// What a drafter needs beyond the checkpoint's own tensors: its FP8 output head.
#[allow(clippy::too_many_arguments)]
pub(super) fn upload_mtp_extras(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_offset: u64,
    plan: &MtpWeightsPlan,
    spec: &NemoChonkSpec,
    model_dir: &Path,
    store: &SafetensorsStore,
    packed_groups: Option<groups::PackedGroups>,
    mtp_scales_normal: Vec<[bool; 2]>,
    threads: usize,
) -> Result<MtpUploadResult, String> {
    let mut draft_shortlist_ids = Vec::new();
    let mut draft_shortlist_is_identity = true;
    let mut draft_group_tiles = Vec::new();
    if let Some((dsl, dsp)) = &plan.draft_shortlist {
        direct_load::check_stop()?;
        let full_vocab = spec.vocab_size as usize;
        let shortlist_v = dsp.shortlist_vocab as usize;
        let resident_v = dsp.resident_vocab as usize;
        let ids = select_draft_shortlist_ids(Some(model_dir), full_vocab, shortlist_v)?;
        let ordered_ids = if resident_v == full_vocab {
            expand_shortlist_to_full_order(&ids, full_vocab)?
        } else {
            ids.clone()
        };
        let raw_out = store
            .tensor_bytes(&spec.output.name)
            .map_err(|e| format!("draft shortlist read '{}': {e}", spec.output.name))?
            .ok_or_else(|| format!("tensor '{}' has no mapped bytes", spec.output.name))?;
        let packed = pack_shortlist_head_fp8_with_threads(
            raw_out,
            full_vocab,
            spec.dim as usize,
            shortlist_v,
            &ordered_ids,
            threads,
        )?;
        if raw_out.len() >= (1 << 20) {
            crate::safetensors::advise_dontneed(raw_out);
        }
        let ds_base = base_offset + dsl.offset;
        direct_load::upload(session, buf, ds_base + dsp.w_fp8.offset, &packed.w_fp8)
            .map_err(|e| format!("upload draft shortlist w_fp8: {e}"))?;
        let scale_bytes: Vec<u8> = packed
            .w_scale_bf16
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        direct_load::upload(session, buf, ds_base + dsp.w_scale.offset, &scale_bytes)
            .map_err(|e| format!("upload draft shortlist w_scale: {e}"))?;
        let map_bytes: Vec<u8> = packed
            .vocab_map_interleaved
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        direct_load::upload(session, buf, ds_base + dsp.vocab_map.offset, &map_bytes)
            .map_err(|e| format!("upload draft shortlist vocab_map: {e}"))?;
        draft_shortlist_ids = ids;
        draft_shortlist_is_identity = packed.is_identity;
    }
    if let (Some((slice, groups_plan)), Some(packed)) = (&plan.draft_groups, packed_groups) {
        for (at, bytes) in packed.parts(groups_plan) {
            direct_load::check_stop()?;
            direct_load::upload(session, buf, base_offset + slice.offset + at, bytes)
                .map_err(|e| format!("upload draft groups: {e}"))?;
        }
        draft_group_tiles = packed.tile_of;
    }
    Ok(MtpUploadResult {
        mtp_scales_normal,
        draft_shortlist_ids,
        draft_shortlist_is_identity,
        draft_group_tiles,
    })
}

/// Summary returned by [`upload_stage_weights`].
#[derive(Clone, Debug)]
pub struct StageUploadReport {
    /// Aligned planned weight bytes for this stage (including any MTP extras).
    pub uploaded_bytes: u64,
    /// Actual payload bytes transferred through `direct_load::Card` (`times.bytes`).
    pub streamed_bytes: u64,
    pub elapsed_secs: f64,
    /// Wall seconds inside the pinned streaming `direct_load::Card` upload (includes V2 MoE
    /// scan/pack/assembly/DMA when `use_v2_fp8 == true`).
    pub stream_secs: f64,
    /// Seconds the owner DMA thread waited for producer/pack pieces during streaming.
    pub pack_wait_secs: f64,
    /// Seconds spent scanning MXFP4 experts for V2 living channels (`0.0` for BF16/MXFP4).
    pub v2_scan_secs: f64,
    /// Cumulative seconds spent in V2 FP8-143 expert packing (`0.0` for BF16/MXFP4); overlaps
    /// pinned DMA when `--load-threads >= 2`.
    pub v2_pack_secs: f64,
    /// Seconds spent in V2 metadata/overflow serialization and (when expanded) `expand_kn`
    /// (`0.0` for BF16/MXFP4; excludes pinned `Pool` memcpy closures).
    pub v2_assemble_secs: f64,
    /// Seconds spent uploading MTP extras (draft shortlist/grouped head/MTP metadata).
    pub mtp_extras_secs: f64,
    /// Seconds spent strictly in post-upload HBM readback verification.
    pub verify_secs: f64,
    pub spot_checks_verified: usize,
    pub digest: u64,
    /// Upload-verified `[w1_all_normal, w2_all_normal]` UE8M0 scale flags per MoE trunk block.
    pub moe_scales_normal: BTreeMap<usize, [bool; 2]>,
    /// Upload-verified `[w1_all_normal, w2_all_normal]` UE8M0 scale flags per MTP layer.
    pub mtp_scales_normal: Vec<[bool; 2]>,
    /// Per-block V2 FP8-143 living-row compacted weight plans (populated when `use_v2_fp8 == true`).
    pub moe_v2_plans: BTreeMap<usize, V2Fp8WeightsPlan>,
    /// Per-layer V2 FP8-143 living-row compacted MTP drafter weight plans (populated when
    /// `arena.formats.mtp_v2_experts == true` on the stage holding MTP).
    pub mtp_v2_plans: Vec<V2Fp8MtpWeightsPlan>,
    /// Total HBM bytes saved across this stage's MoE blocks by V2 living-row compaction.
    pub moe_v2_saved_bytes: u64,
    /// Active draft-shortlist full-vocab IDs uploaded on rank `N - 1` (empty when disabled).
    pub draft_shortlist_ids: Vec<i32>,
    /// `true` iff the uploaded draft FP8 head rows follow exact identity order `0..resident_vocab`.
    pub draft_shortlist_is_identity: bool,
    /// The tile of every token's row in the grouped draft head (empty without one).
    pub draft_group_tiles: Vec<u32>,
}

/// A host-only preparation and parity check, using the same checkpoint order
/// and packer as a card load. Set the model directory to a writable sibling
/// of the intended cache (a symlink to the checkpoint also works).
#[cfg(test)]
#[test]
#[ignore = "CPU-only grouped draft head preparation, requires GAUDIUM_NEMOCHONK_DIR"]
fn checkpoint_grouped_head_matches_uncached_pack() {
    use crate::sha256::Sha256;

    fn digest(plan: &groups::GroupsPlan, packed: &groups::PackedGroups) -> String {
        let mut h = Sha256::new();
        for (offset, part) in packed.parts(plan) {
            h.update_u64(offset);
            h.update_u64(part.len() as u64);
            h.update(part);
        }
        for tile in &packed.tile_of {
            h.update(&tile.to_le_bytes());
        }
        h.finalize_hex()
    }

    let dir = PathBuf::from(std::env::var_os("GAUDIUM_NEMOCHONK_DIR").unwrap());
    let spec = NemoChonkSpec::from_dir(&dir).unwrap();
    let vocab = spec.vocab_size as usize;
    let plan = groups::GroupsPlan::new(groups::GroupShape::DEFAULT, spec.dim, vocab).unwrap();
    let store = SafetensorsStore::open(&dir).unwrap();
    let rows = store.tensor_bytes(&spec.output.name).unwrap().unwrap();
    let threads = direct_load::packing::load_threads().clamp(1, 16);
    let table = draft_group_table(&plan, &spec, &dir).unwrap();
    let prepared = pack_draft_groups(&plan, &table, &spec, &store, threads).unwrap();
    let expected = digest(&plan, &prepared);
    drop(prepared);
    let (reloaded, times) = table.load(rows, 1).unwrap();
    assert!(times.hit);
    assert_eq!(expected, digest(&plan, &reloaded));
    drop(reloaded);
    let order = expand_shortlist_to_full_order(
        &select_draft_shortlist_ids(Some(&dir), vocab, plan.shape.fixed).unwrap(),
        vocab,
    ).unwrap();
    let start = Instant::now();
    let cold = groups::pack_with_threads(rows, &plan, &order, threads).unwrap();
    let seconds = start.elapsed().as_secs_f64();
    let actual = digest(&plan, &cold);
    eprintln!("draft groups threads={threads} cold={seconds:.3}s reload={:.3}s prepared_sha256={expected} uncached_sha256={actual}", times.cache);
    assert_eq!(expected, actual);
}
