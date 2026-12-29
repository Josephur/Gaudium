//! A versioned, checkpoint-bound bitmap of exactly the expert rows retained by V2.
use super::*;
use crate::checkpoint_id::{hash_shard, hash_text};
use crate::synapse::recipe_cache::Sha256;
use std::{
    fs,
    io::{Read, Write},
    path::Path,
};

// Version 2 counts overflow entries for live rows with low UE8M0 scales.
const VERSION: &[u8; 8] = b"NCV2ROW2";
const HEADER: usize = 8 + 32;
const DIGEST: usize = 32;
/// The formats of the shared experts and of the latent projections beside the packed rows.
type Precisions = [DensePrecision; 2];

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Census {
    pub(crate) plans: BTreeMap<usize, V2Fp8WeightsPlan>,
    pub(crate) original_bytes: BTreeMap<usize, u64>,
    masks: BTreeMap<usize, Vec<u8>>,
    key: [u8; 32],
}

impl crate::model_spec::nemochonk::SpecAttachment for Census {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn eq_attachment(&self, other: &dyn crate::model_spec::nemochonk::SpecAttachment) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|o| self == o)
    }
}

impl NemoChonkSpec {
    pub(crate) fn v2_census(&self) -> Option<&Census> {
        self.v2_census_attachment::<Census>()
    }

    pub(crate) fn set_v2_census(&mut self, census: Option<Arc<Census>>) {
        self.set_v2_census_attachment(census);
    }
}

fn identity(
    spec: &NemoChonkSpec,
    dir: &Path,
    [shared, latent]: Precisions,
) -> Result<[u8; 32], String> {
    let mut h = Sha256::new();
    h.update(VERSION);
    h.update_str("MXFP4-interleaved/V2-packed-fp8-143");
    h.update_str(match shared {
        DensePrecision::Bf16 => "bf16",
        DensePrecision::Fp8 => "fp8",
    });
    if latent == DensePrecision::Fp8 {
        h.update_str("latent-fp8");
    }
    for n in [
        spec.moe.num_experts,
        spec.moe.expert_hidden_dim,
        spec.moe.expert_latent_dim,
    ] {
        h.update_u64(n);
    }
    hash_text(&mut h, &dir.join("params.json")).map_err(|e| e.to_string())?;
    let idx = dir.join("consolidated.safetensors.index.json");
    let idx = if idx.is_file() {
        idx
    } else {
        dir.join("model.safetensors.index.json")
    };
    // The spec and the mapped store have opposite precedence for dual-index folders.
    // A single census must never describe a different set of mapped tensors.
    if idx.ends_with("consolidated.safetensors.index.json")
        && dir.join("model.safetensors.index.json").is_file()
    {
        let text = hash_text(&mut h, &dir.join("model.safetensors.index.json"))
            .map_err(|e| e.to_string())?;
        for name in crate::safetensors::indexed_shards(&text).map_err(|e| e.to_string())? {
            if !spec.shards.contains(&name) {
                hash_shard(&mut h, &name, &dir.join(&name)).map_err(|e| e.to_string())?;
            }
        }
    }
    hash_text(&mut h, &idx).map_err(|e| e.to_string())?;
    for name in &spec.shards {
        hash_shard(&mut h, name, &dir.join(name))
            .map_err(|e| format!("fingerprint {name}: {e}"))?;
    }
    Ok(h.finalize())
}

fn digest(b: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b);
    h.finalize()
}

fn encode(scan: &MoeLiveScan) -> Vec<u8> {
    let mut bytes = Vec::new();
    for ex in &scan.experts {
        bytes.extend(ex.w2_ovf_entries.to_le_bytes());
        bytes.push(u8::from(ex.w1_scales_normal) | (u8::from(ex.w2_scales_normal) << 1));
        let at = bytes.len();
        bytes.resize(at + scan.d_exp_orig as usize / 8, 0);
        for &j in &ex.live_j {
            bytes[at + usize::from(j) / 8] |= 1 << (j % 8);
        }
    }
    bytes
}

// TODO(rusty-bends-overhaul): each bit selects one in-range row, with block offsets and padded counts derived from that same mask.
fn decode(plan: &MoeWeightsPlan, bytes: &[u8]) -> Result<MoeLiveScan, String> {
    let dim = plan.expert_hidden_dim as usize;
    let stride = dim / 8 + 5;
    if !(256..=V2_MAX_RELU2_DIM).contains(&dim)
        || dim % 256 != 0
        || bytes.len() != stride * plan.num_experts as usize
    {
        return Err("V2 census extent mismatch".into());
    }
    let mut experts = Vec::with_capacity(plan.num_experts as usize);
    for row in bytes.chunks_exact(stride) {
        let flags = row[4];
        let w2_ovf_entries = u32::from_le_bytes(row[..4].try_into().unwrap());
        if flags > 3 || u64::from(w2_ovf_entries) > dim as u64 * u64::from(plan.latent_dim) {
            return Err("invalid V2 census metadata".into());
        }
        let mut live_j = Vec::with_capacity(dim);
        let mut blk_off = vec![0];
        let mut l_live4 = 0;
        for (b, mask) in row[5..].chunks_exact(4).enumerate() {
            let mut bits = u32::from_le_bytes(mask.try_into().unwrap());
            l_live4 += bits.count_ones().next_multiple_of(4);
            while bits != 0 {
                live_j.push((b * 32 + bits.trailing_zeros() as usize) as u16);
                bits &= bits - 1;
            }
            blk_off.push(live_j.len() as i32);
        }
        let n = live_j.len() as u32;
        experts.push(LiveExpertScan {
            live_j,
            tiles_live: n.div_ceil(256),
            pairs_live: n.div_ceil(2),
            blk_off,
            l_live4,
            w2_ovf_entries,
            w1_scales_normal: flags & 1 != 0,
            w2_scales_normal: flags & 2 != 0,
        });
    }
    upload::summarize(plan.block_idx, plan.num_experts, plan.expert_hidden_dim, experts)
}

fn bases(spec: &NemoChonkSpec, [shared, latent]: Precisions) -> Result<Vec<MoeWeightsPlan>, String> {
    spec.blocks
        .iter()
        .filter(|b| b.kind.has_moe())
        .map(|b| MoeWeightsPlan::from_block_with_precisions(spec, b, shared, latent))
        .collect()
}

// Bound all expert pools together, even when a checkpoint has many blocks.
fn generate(
    spec: &NemoChonkSpec,
    dir: &Path,
    plans: &[MoeWeightsPlan],
    key: [u8; 32],
) -> Result<Vec<u8>, String> {
    let store = SafetensorsStore::open(dir).map_err(|e| e.to_string())?;
    let threads = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(32);
    let workers = threads.min(4).min(plans.len()).max(1);
    let mut out = Vec::from(*VERSION);
    out.extend(key);
    crate::threads::scope_result(|s| -> Result<(), String> {
        let mut jobs = Vec::new();
        for chunk in plans.chunks(plans.len().div_ceil(workers).max(1)) {
            let store = &store;
            jobs.push(s.spawn(move || -> Result<Vec<u8>, String> {
                let mut data = Vec::new();
                for p in chunk {
                    let raw = upload::scan_with_threads(
                        p,
                        &spec.blocks[p.block_idx],
                        store,
                        threads / workers,
                    )?;
                    let mask = encode(&raw);
                    #[cfg(test)]
                    assert_eq!(raw, decode(p, &mask)?);
                    data.extend(mask);
                }
                Ok(data)
            }));
        }
        for job in jobs {
            out.extend(crate::threads::wait(job).map_err(|_| "V2 scan thread panicked")??);
        }
        Ok(())
    })?;
    out.extend(digest(&out));
    Ok(out)
}

fn size(plans: &[MoeWeightsPlan]) -> Result<usize, String> {
    plans.iter().try_fold(HEADER + DIGEST, |n, p| {
        let bytes = (p.expert_hidden_dim as usize / 8 + 5)
            .checked_mul(p.num_experts as usize)
            .ok_or("V2 census overflow")?;
        n.checked_add(bytes)
            .ok_or_else(|| "V2 census overflow".into())
    })
}

// TODO(rusty-bends-overhaul): a trailing dot or relative checkpoint must still yield a sibling cache.
fn cache_dir(dir: &Path) -> Result<std::path::PathBuf, String> {
    let model = dir.components().collect::<std::path::PathBuf>();
    let model = if model.file_name().is_none() {
        fs::canonicalize(dir).map_err(|e| e.to_string())?
    } else {
        model
    };
    if model.file_name().is_none() {
        return Err("V2 scan cache requires a checkpoint with a sibling directory".into());
    }
    Ok(crate::engine::fp8_pack::default_fp8_dir(&model).join("nemo-v2"))
}

impl Census {
    // TODO(rusty-bends-overhaul): a load accepts only one complete, ordered census for this exact checkpoint and layout.
    fn parse(plans: &[MoeWeightsPlan], key: [u8; 32], data: &[u8]) -> Result<Self, String> {
        if data.len() != size(plans)?
            || &data[..8] != VERSION
            || data[8..HEADER] != key
            || digest(&data[..data.len() - DIGEST]) != data[data.len() - DIGEST..]
        {
            return Err("invalid V2 scan cache length, version, identity or digest".into());
        }
        let mut out = Self {
            key,
            plans: BTreeMap::new(),
            original_bytes: BTreeMap::new(),
            masks: BTreeMap::new(),
        };
        let mut at = HEADER;
        for p in plans {
            let n = (p.expert_hidden_dim as usize / 8 + 5) * p.num_experts as usize;
            let row = &data[at..at + n];
            let scan = decode(p, row)?;
            let packed = V2Fp8WeightsPlan::from_scan(p, &scan)?;
            if out.plans.insert(p.block_idx, packed).is_some() {
                return Err("duplicate V2 census block".into());
            }
            out.original_bytes.insert(p.block_idx, p.total_bytes);
            out.masks.insert(p.block_idx, row.to_vec());
            at += n;
        }
        Ok(out)
    }

    // TODO(rusty-bends-overhaul): exact offsets, metadata, scales and overflow tables agree before upload.
    pub(crate) fn for_upload(
        &self,
        spec: &NemoChonkSpec,
        blk: &BlockSpec,
        mp: &MoeWeightsPlan,
        bytes: u64,
    ) -> Result<(MoeLiveScan, V2Fp8WeightsPlan), String> {
        let base = MoeWeightsPlan::from_block_with_precisions(spec, blk, mp.shared_precision, mp.latent_precision)?;
        let scan = self.scan(&base)?;
        let packed = V2Fp8WeightsPlan::from_scan(&base, &scan)?;
        if self.plans.get(&blk.block_idx) != Some(&packed)
            || &packed.base != mp
            || bytes != packed.total_bytes
        {
            return Err(format!(
                "compact block {} changed after admission",
                blk.block_idx
            ));
        }
        Ok((scan, packed))
    }

    pub(crate) fn scan(&self, p: &MoeWeightsPlan) -> Result<MoeLiveScan, String> {
        decode(
            p,
            self.masks
                .get(&p.block_idx)
                .ok_or("missing cached V2 block")?,
        )
    }

    pub(crate) fn load(
        spec: &NemoChonkSpec,
        dir: &Path,
        precision: Precisions,
        build: bool,
    ) -> Result<Self, String> {
        let key = identity(spec, dir, precision)?;
        let plans = bases(spec, precision)?;
        let cache = cache_dir(dir)?;
        Self::open(&cache, &plans, key, build, || {
            let data = generate(spec, dir, &plans, key)?;
            if identity(spec, dir, precision)? != key {
                return Err("V2 checkpoint changed during scan".into());
            }
            Ok(data)
        })
    }

    fn open(
        cache: &Path,
        plans: &[MoeWeightsPlan],
        key: [u8; 32],
        build: bool,
        generate: impl FnOnce() -> Result<Vec<u8>, String>,
    ) -> Result<Self, String> {
        let name = key.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let path = cache.join(format!("{name}.scan"));
        if build && !path.try_exists().map_err(|e| e.to_string())? {
            let data = generate()?;
            fs::create_dir_all(cache).map_err(|e| e.to_string())?;
            let tmp = cache.join(format!(
                ".{name}.{}.{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let mut file = fs::File::create_new(&tmp).map_err(|e| e.to_string())?;
            if let Err(e) = file
                .write_all(&data)
                .and_then(|_| file.sync_all())
                .and_then(|_| fs::rename(&tmp, &path))
            {
                let _ = fs::remove_file(tmp);
                return Err(format!("publish V2 cache: {e}"));
            }
        }
        let mut data = Vec::new();
        let max = size(plans)? as u64 + 1;
        fs::File::open(&path)
            .and_then(|f| f.take(max).read_to_end(&mut data))
            .map_err(|e| format!("read V2 cache {}: {e}", path.display()))?;
        Self::parse(plans, key, &data).map_err(|e| format!("{}: {e}", path.display()))
    }
}

#[cfg(test)]
#[test]
#[ignore = "CPU-only checkpoint scan, requires GAUDIUM_NEMOCHONK_DIR"]
fn checkpoint_v2_census_matches_uncached_rows() {
    for dir in std::env::split_paths(&std::env::var_os("GAUDIUM_NEMOCHONK_DIR").unwrap()) {
        let spec = NemoChonkSpec::from_dir(&dir).unwrap();
        let precision = [DensePrecision::Bf16; 2];
        let plans = bases(&spec, precision).unwrap();
        let t = std::time::Instant::now();
        let key = identity(&spec, &dir, precision).unwrap();
        let bytes = generate(&spec, &dir, &plans, key).unwrap();
        let fresh = Census::parse(&plans, key, &bytes).unwrap();
        let elapsed = t.elapsed();
        let t = std::time::Instant::now();
        let cache = cache_dir(&dir).unwrap();
        assert_eq!(identity(&spec, &dir, precision).unwrap(), key);
        let warm = Census::open(&cache, &plans, key, true, || Ok(bytes)).unwrap();
        eprintln!(
            "CENSUS blocks={} bytes={} fresh={elapsed:?} reload={:?}",
            plans.len(),
            size(&plans).unwrap(),
            t.elapsed()
        );
        assert_eq!(fresh, warm);
        for (&idx, packed) in &warm.plans {
            let (_, verified) = warm
                .for_upload(&spec, &spec.blocks[idx], &packed.base, packed.total_bytes)
                .unwrap();
            assert_eq!(*packed, verified);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::{
        cards::{
            pci::parse_pci_list,
            placement::*,
            stage_loader::{compact::Mode, StageArenaPlan, StageFormats},
        },
        spec::tests::{flash_spec_for_tests, nano_spec_for_tests},
    };
    use g2cf_exec::arena::Arena;

    fn sample(plans: &[MoeWeightsPlan], key: [u8; 32]) -> Vec<u8> {
        let mut data = VERSION.to_vec();
        data.extend(key);
        for (i, p) in plans.iter().enumerate() {
            for _ in 0..p.num_experts {
                data.extend(0u32.to_le_bytes());
                data.push(3);
                data.resize(
                    data.len() + p.expert_hidden_dim as usize / 8,
                    if i == 0 { 0x55 } else { 0xff },
                );
            }
        }
        data.extend(digest(&data));
        data
    }

    #[test]
    fn compact_cache_rejects_missing_stale_and_corrupted_scans() {
        assert_eq!(
            cache_dir(Path::new("checkpoint/.")).unwrap(),
            Path::new("checkpoint-gaudium-pc/nemo-v2")
        );
        let here = fs::canonicalize(".").unwrap();
        assert!(!cache_dir(Path::new(".")).unwrap().starts_with(here));
        let spec = nano_spec_for_tests();
        let p = bases(&spec, [DensePrecision::Bf16; 2]).unwrap().remove(0);
        let plans = &[p];
        let key = [7; 32];
        let data = sample(plans, key);
        let dir = std::env::temp_dir().join(format!(
            "nc-v2-{:?}-{}",
            std::thread::current().id(),
            std::process::id()
        ));
        let load = || {
            Census::open(&dir, plans, key, false, || {
                panic!("worker generated a scan")
            })
        };
        assert!(load().is_err());
        let published = Census::open(&dir, plans, key, true, || Ok(data.clone())).unwrap();
        let cached = load().unwrap();
        assert_eq!(cached, published);
        let mask = encode(&cached.scan(&plans[0]).unwrap());
        assert_eq!(mask, data[HEADER..data.len() - DIGEST]);
        assert!(Census::parse(plans, [6; 32], &data).is_err());
        assert!(Census::parse(plans, key, &data[1..]).is_err());
        // A valid digest cannot make counts from before the low-scale fix current.
        let mut old = data[..data.len() - DIGEST].to_vec();
        old[..8].copy_from_slice(b"NCV2ROW1");
        old.extend(digest(&old));
        assert!(Census::parse(plans, key, &old).is_err());
        let path = fs::read_dir(&dir).unwrap().next().unwrap().unwrap().path();
        for i in [0, HEADER, data.len() - 1] {
            let mut bad = data.clone();
            bad[i] ^= 1;
            if i == 0 {
                bad.truncate(bad.len() - DIGEST);
                bad.extend(digest(&bad));
            }
            fs::write(&path, bad).unwrap();
            assert!(load().is_err());
            assert!(Census::open(&dir, plans, key, true, || panic!(
                "silently repaired corruption"
            ))
            .is_err());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn compact_v2_stage_charges_exact_aligned_extents_including_expansion() {
        for (mut spec, cards, precision) in [
            (nano_spec_for_tests(), "01:00.0", DensePrecision::Bf16),
            (
                flash_spec_for_tests(),
                "01:00.0,02:00.0,03:00.0,04:00.0",
                DensePrecision::Fp8,
            ),
        ] {
            let plans = bases(&spec, [precision; 2]).unwrap();
            let formats = StageFormats {
                v2_experts: true,
                v2_compact: Mode::Capacity,
                dense: precision,
                moe_latent: precision,
                ..StageFormats::BF16
            };
            // Two distinct real geometries per model suffice to exercise both signs.
            let mut census =
                Census::parse(&plans[..2], [0; 32], &sample(&plans[..2], [0; 32])).unwrap();
            for p in &plans[2..] {
                let mut packed = census.plans[&plans[1].block_idx].clone();
                packed.base.block_idx = p.block_idx;
                census.plans.insert(p.block_idx, packed);
                census.original_bytes.insert(p.block_idx, p.total_bytes);
            }
            let delta = |p: &MoeWeightsPlan| {
                i128::from(p.total_bytes) - i128::from(census.plans[&p.block_idx].total_bytes)
            };
            assert!(delta(&plans[0]) > 0 && delta(&plans[1]) < 0);
            let net = plans.iter().map(delta).sum::<i128>();
            let cards = parse_pci_list(cards)
                .unwrap()
                .into_iter()
                .map(CardBudget::test_hl225)
                .collect::<Vec<_>>();
            let state = spec.default_state_opts(8192, 1);
            let opts = SpecPlacementOpts {
                state,
                max_step_rows: 4,
                tile_rows: 1024,
                prefix_slots: 0,
                include_vision: false,
                include_mtp: true,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: 2,
            };
            let request = |spec: &NemoChonkSpec, f: &StageFormats| {
                PlacementRequest::from_spec_with_formats(spec, opts, cards.clone(), f)
            };
            let mut missing = census.clone();
            missing.plans.remove(&plans[0].block_idx);
            spec.set_v2_census(Some(missing.into()));
            assert!(request(&spec, &formats).is_err());
            spec.set_v2_census(Some(census.into()));
            assert!(request(&spec, &StageFormats::BF16).is_err());
            let census = spec.v2_census().unwrap();
            let req = request(&spec, &formats).unwrap();
            let placement = plan_placement(&req).unwrap();
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            {
                use crate::engine::nemochonk::cards::stage_loader::{compact, speed};
                let work = speed::Work::new(&spec, &formats, true).unwrap();
                let run = |r, policy| compact::place_compact(&spec, r, state, &formats, policy, None, 0);
                let capacity = run(&req, compact::Mode::Capacity).unwrap();
                let speed = run(&req, compact::Mode::Speed).unwrap();
                let peak =
                    |p: &PlacementPlan| p.stages.iter().map(|s| work.score(s)).max().unwrap();
                assert!(peak(&speed) <= peak(&capacity));
                for (c, old) in capacity.stages.iter().zip(&placement.stages) {
                    assert_eq!(
                        (c.block_start, c.block_end),
                        (old.block_start, old.block_end)
                    );
                }
                let decode = run(&req, compact::Mode::DecodeSpeed).unwrap();
                let timed = compact::decode_placement(&spec, &req, &formats, None).unwrap();
                for st in &timed.stages {
                    assert!(census
                        .plans
                        .range(st.block_start..st.block_end)
                        .next()
                        .is_some());
                }
                let cycle = speed::Work::for_decode(&spec, &formats, true).unwrap();
                let target = speed::Work::for_decode(&spec, &formats, false).unwrap();
                let imbalance = |p: &PlacementPlan| {
                    p.stages
                        .iter()
                        .map(|s| cycle.decode_score(s, p.stages.len()))
                        .max()
                        .unwrap()
                };
                assert!(imbalance(&decode) <= imbalance(&speed));
                for st in &decode.stages {
                    let trunk = target.stage(st).0;
                    let pass = work.stage(st).0 - trunk;
                    assert_eq!(pass != 0, st.has_drafter);
                    assert_eq!(cycle.stage(st).0, trunk + 3 * pass);
                }
                for p in [&capacity, &speed, &decode] {
                    assert!(p.stages.iter().all(CardStagePlan::fits));
                    assert_eq!(
                        p.total_hbm_bytes,
                        p.stages.iter().map(|s| s.total_hbm_bytes).sum::<u64>()
                    );
                }
                if req.cards.len() == 4 {
                    assert!(speed.stages[0].block_count() <= 14);
                    assert!(speed.stages[3].block_count() < 12);
                    assert!(peak(&speed) < peak(&capacity));
                }
                let mut constrained = req.clone();
                constrained.cards[0].command_pool_bytes = 4096;
                assert!(run(&constrained, compact::Mode::Speed).is_err());
                assert!(run(&constrained, compact::Mode::DecodeSpeed).is_err());
            }
            let mut packed_bytes = 0;
            for stage in &placement.stages {
                let arena = StageArenaPlan::plan_with_formats(
                    &spec, &placement, stage, state, 1024, 2, 4, &formats,
                )
                .unwrap();
                assert_eq!(arena.weight_bytes, stage.weights_bytes);
                assert!(stage.fits());
                let backing = Arena::hbm(0x1001_6000_0000_0000, arena.weight_bytes)
                    .unwrap()
                    .backing();
                let mut end = 0;
                for bp in &arena.blocks {
                    assert!(bp.mixer_slice.offset >= end);
                    end = bp.mixer_slice.offset + bp.mixer_slice.bytes;
                    if let Some(sl) = bp.ffn_slice {
                        assert!(sl.offset >= end && sl.offset % 128 == 0);
                        end = sl.offset + sl.bytes;
                        if let Some(p) = census.plans.get(&bp.block_idx) {
                            assert_eq!(sl.bytes, p.total_bytes);
                            let sp = sl.bind(backing).unwrap();
                            p.bind(sp).unwrap();
                            assert!(p.bind(sp.subspan(0, sl.bytes - 129).unwrap()).is_err());
                            packed_bytes += i128::from(sl.bytes);
                        }
                    }
                }
            }
            assert_eq!(
                net,
                plans
                    .iter()
                    .map(|p| i128::from(p.total_bytes))
                    .sum::<i128>()
                    - packed_bytes
            );
            let p = &census.plans[&plans[0].block_idx];
            let blk = &spec.blocks[p.base.block_idx];
            census
                .for_upload(&spec, blk, &p.base, p.total_bytes)
                .unwrap();
            assert!(census
                .for_upload(&spec, blk, &p.base, p.total_bytes - 1)
                .is_err());
        }
    }
}
