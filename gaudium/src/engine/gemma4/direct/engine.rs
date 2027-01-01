//! What a Gemma 4 Direct load runs, decided from the checkpoint, the settings and the card
//! before the card is asked for. The worker ([`super::worker`]) opens what this admits.
use super::audio::AudioTower;
use super::codes::CALIBRATE;
use super::draft::Drafter;
use super::image::{sizes, tower};
use super::plan::{check_context, dims, padded_hidden, prompt_layers, session_bytes, Extra, LaneBytes, LaneLayout, Layout, Soft, CHUNK};
use super::reuse::{plan_kept, Kept};
use super::runtime::{host_steps, plan_for, report, EncoderBytes};
use super::taps;
use crate::engine::direct_audio::AudioInput;
use crate::engine::direct_lanes::{lanes_config, LaneKeep};
use crate::engine::direct_load::{packing::load_threads, WeightFiles};
use crate::engine::direct_owner::{holds_more_commands, more_commands, note_common_commands};
use crate::engine::shared::session_size::with_more_commands;
use crate::engine::direct_plans::Plans;
use crate::engine::direct_prefix::MAX_SLOTS;
use crate::engine::direct_vit::{DirectVit, Tower};
use crate::engine::fp8_onescale::Fp8Files;
use crate::engine::gemma4::audio::G4aKind;
use crate::engine::gemma4::{spec::G4SpecCfg, vision::run::G4vGeo, G4Dims};
use crate::engine::insight::direct::DirectPlan;
use crate::engine::mem_report::MemReport;
use crate::engine::EngineConfig;
use crate::hostmem::Stage;
use crate::model_spec::{ModelFamily, ModelSpec};

type Reply<T> = std::result::Result<T, String>;

/// A load this backend runs, decided before the card is asked for.
pub(crate) struct Admitted {
    pub(crate) spec: ModelSpec,
    pub(crate) d: G4Dims,
    pub(crate) ctx: u32,
    pub(crate) eos: Vec<i32>,
    /// What the load keeps of earlier prompts.
    pub(crate) kept: Kept,
    /// The step taps the load runs, and the HBM of their readers.
    pub(crate) taps: Option<DirectPlan>,
    pub(super) capture: Option<crate::engine::insight::direct::decode_capture::Plan>,
    pub(crate) tap_bytes: u64,
    /// The image input, and the embedder's sizes in the layout.
    pub(crate) images: Option<(G4vGeo, Soft)>,
    /// The vision tower in front of the embedder.
    pub(crate) tower: Option<Tower>,
    /// The HBM of the tower and of the audio encoder.
    pub(crate) encoder_bytes: EncoderBytes,
    /// The audio input (without an encoder its matrix is in the image embedder's sizes).
    pub(crate) audio: Option<AudioInput>,
    /// The audio encoder of the sizes that have one.
    pub(crate) hearing: Option<AudioTower>,
    /// The drafters, and their sizes in the layout: the size's own one, a block drafter, or both.
    pub(crate) draft: Vec<(G4SpecCfg, Drafter)>,
    /// The activation scales and the cache of a load with FP8 matrices.
    pub(crate) fp8: Option<Fp8Files>,
    /// The runs of token ids the checkpoint's generation defaults suppress.
    pub(crate) suppress: Vec<[u32; 2]>,
    /// Validated activation steering plan when `--steer` is configured.
    pub(crate) steer: Option<crate::engine::direct_steer::SteerPlan>,
    pub(crate) layout: Layout,
    /// What the load has for commands beyond the common ones (`direct_owner::CommandArea::WIDE`, or 0).
    pub(crate) more: u64,
    pub(crate) report: MemReport,
    pub(crate) total: u64,
}

impl Admitted {
    /// The files that [`super::runtime::Resident::open`] loads from. Call before the card is asked for.
    pub(crate) fn files(&self, cfg: &EngineConfig) -> Reply<WeightFiles> {
        WeightFiles::open(&cfg.model_dir, self.draft.iter().map(|(own, _)| own.draft_dir()))
    }
}

/// What [`admit`] refuses, for the check before a load and before the calibration ahead of it.
pub(crate) fn admit_load(cfg: &EngineConfig, profile: bool) -> Reply<()> {
    admit(cfg, crate::engine::direct_hbm::limit_if_told(cfg), profile).map(drop)
}

// TODO(proof #1217): an admitted load is one or several lanes of BF16 or FP8 K/V and readout and BF16 or FP8 matrices, no
// block drafter behind several, K/V calibration, steering or patches, at a context the model and the card hold.
/// Refuses what this backend does not run yet, with the reason, before the card is asked for.
/// `profile`: whether the load is given a staged NIC profile.
pub(crate) fn admit(cfg: &EngineConfig, card: Option<u64>, profile: bool) -> Reply<Admitted> {
    let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
    if !matches!(spec.family, ModelFamily::Gemma4) {
        return Err("Gemma 4 Direct needs a Gemma 4 text checkpoint".into());
    }
    // (without a word the format of the checkpoint; a scale table names none)
    // TODO(proof #1217): FP8 weights are named, or they are the checkpoint's own.
    let fp8 = cfg.precision.dense_fp8(spec.fp8_quantized);
    spec.fp8_weights = fp8.ok_or_else(|| match cfg.precision {
        crate::engine::fp8_graph::WeightPrecision::Lbf16 => {
            "--precision lbf16 is currently only wired for Direct Muse Glimmer; Gemma 4 Direct takes bf16 or fp8"
        }
        _ => "--precision hybrid-moe-fp8 is for mixture-of-experts models; Gemma 4 Direct takes bf16 or fp8",
    })?;
    if !spec.fp8_weights && (cfg.fp8_act.is_some() || cfg.fp8_cache.is_some()) {
        return Err("Gemma 4 Direct reads --fp8-act and --fp8-cache for FP8 weights only: add --precision fp8, or leave them out".into());
    }
    crate::core::kv_cache::check_engine_setting_taken(true, false, cfg.kv_dtype, "Gemma 4 Direct")?;
    crate::core::kv_cache::check_values(cfg.kv_fp8_values, "Gemma 4 Direct")?;
    spec.kv_dtype = cfg.kv_dtype;
    let fp8 = match Fp8Files::of_kept(cfg, &spec, CALIBRATE)? {
        Some((files, kept)) => {
            spec.bf16_sites = kept;
            Some(files)
        }
        None => None,
    };
    let mut d = dims(&spec)?;
    super::codes::keep_whole_merges(&mut d);
    check_shape(&d)?;
    if spec.fp8_quantized {
        let store = crate::safetensors::SafetensorsStore::open(&cfg.model_dir).map_err(|e| format!("open checkpoint: {e}"))?;
        crate::engine::gemma4_packer::Gemma4Packer::new(&store, &spec, &d).check_matrices()?;
    }
    if !matches!(cfg.lm_head, crate::engine::lm_head::LmHeadPrecision::Bf16) {
        return Err("Gemma 4 Direct keeps the readout in BF16".into());
    }
    let audio = AudioInput::of(cfg, spec.gemma4.as_ref().map_or(-1, |g| g.audio_token_id))?;
    let images = G4vGeo::plan(cfg)?.map(|geo| sizes(&geo, audio.filter(|a| a.dims.kind == G4aKind::Raw).map(|a| a.dims.spt)).map(|z| (geo, z))).transpose()?;
    let tower = images.as_ref().map(|(geo, _)| tower(geo)).transpose()?.flatten();
    let encoded = audio.filter(|a| a.dims.kind == G4aKind::Encoder);
    let out = u32::try_from(padded_hidden(&d)).map_err(|_| "Gemma 4 rows past 32 bits")?;
    let hearing = encoded.map(|a| AudioTower::new(a.dims, a.budget.clip_tokens, out)).transpose()?;
    let encoder_bytes = [
        tower.as_ref().map(DirectVit::hbm_split).transpose().map_err(|e| format!("Gemma 4 vision tower: {e}"))?.unwrap_or_default(),
        hearing.as_ref().map(AudioTower::hbm_split).transpose().map_err(|e| format!("Gemma 4 audio encoder: {e}"))?.unwrap_or_default(),
    ];
    if audio.is_some() && images.is_none() {
        return Err("Gemma 4 Direct takes audio on a load with its image input (--vision-max-patches)".into());
    }
    if cfg.fp8_calibrate || cfg.kv_calibrate || cfg.kv_scales.is_some() || cfg.weight_patch.is_some() || !cfg.live_patches.is_empty() {
        return Err("Gemma 4 Direct has no K/V calibration or scales or weight patches yet, and measures activation scales with --fp8-calibrate alone".into());
    }
    if cfg.step.draft_head.is_some()
        || cfg.step.draft_fp8_act.is_some()
        || cfg.step.draft_fp8_calibrate.is_some()
    {
        return Err("Gemma 4 Direct does not support --draft-head, --draft-fp8-act or --draft-fp8-calibrate".into());
    }
    let (max_pos, gen_eos) = crate::engine::gemma4::read_model_limits(cfg);
    let limit = Some(max_pos).filter(|&n| n > 0).or_else(|| crate::engine::model_max_positions(&cfg.model_dir));
    let limit = limit.ok_or("Gemma 4 Direct needs the checkpoint's max_position_embeddings")?;
    let ctx = check_context(cfg.max_ctx, limit)?;
    // TODO(proof #1217): `--draft-beside` is never admitted without a primary drafter in `cfg.spec`.
    if cfg.spec.is_none() && cfg.draft_beside.is_some() {
        return Err("--draft-beside names a second drafter: a block drafter beside the size's own -assistant checkpoint, or the other way round".into());
    }
    let beside = cfg.draft_beside.as_ref().map(|dir| G4SpecCfg::beside(dir));
    let mut draft = Vec::new();
    for own in cfg.spec.as_ref().map(G4SpecCfg::open).into_iter().chain(beside) {
        let own = own?;
        let sizes = super::draft::admit(&own, &d, cfg.step.draft_fp8 == Some(true))?;
        if cfg.lanes > 1 && matches!(sizes, Drafter::Block(_)) {
            return Err("Gemma 4 Direct runs a block drafter (DFlash, DFlash2) on one lane; several lanes draft with the size's own -assistant checkpoint".into());
        }
        // (the option is the first drafter's, as the page and the load log name it)
        // TODO(proof #1217): no load reports a drafter in FP8 whose weights are BF16.
        if draft.is_empty() && cfg.step.draft_fp8 == Some(true) && matches!(sizes, Drafter::Block(_)) {
            return Err("Gemma 4 Direct runs a block drafter (DFlash, DFlash2) in BF16; --draft-fp8 is for the size's own -assistant checkpoint".into());
        }
        draft.push((own, sizes));
    }
    if matches!(&draft[..], [a, b] if a.1.maker() == b.1.maker()) {
        return Err("--draft-beside names a second drafter: a block drafter beside the size's own -assistant checkpoint, or the other way round".into());
    }
    // TODO(proof #1217): a K=0 Gemma 4 Direct load never silently discards `--draft-fp8`
    // or starts first-load calibration with an unused drafter precision setting.
    if draft.is_empty() && cfg.step.draft_fp8.is_some() {
        return Err("a drafter precision needs a drafter".into());
    }
    let suppress = super::plan::runs(&crate::model_text::ModelText::open(&cfg.model_dir)?.suppressed_ids()?, d.vocab)?;
    // the most rows a lane steps at once
    let rows = draft.iter().map(|x| x.1.k()).max().unwrap_or(0) + super::plan::STEP_ROWS;
    let lanes_n = u32::try_from(cfg.lanes.max(1)).map_err(|_| "too many lanes")?;
    let max_rows = super::plan::TILE.max(lanes_n.saturating_mul(rows));
    let steer = crate::engine::direct_steer::SteerPlan::validate(
        cfg.steer_file.as_ref(),
        d.hid,
        padded_hidden(&d),
        d.n_layers,
        lanes_n,
        max_rows,
        &cfg.kernels_dir,
        cfg.fp8_calibrate,
    )?;
    let taps = taps::plan(&d, ctx, cfg.lanes.max(1), rows, cfg.probes_file.as_deref(), profile)?;
    let capture = taps::capture_plan(&d, cfg.lanes.max(1))?;
    let watched = taps.as_ref().is_some_and(DirectPlan::observes_lanes);
    let (own, block) = Drafter::parts(draft.iter().map(|x| x.1.clone()));
    let extra = Extra { soft: images.as_ref().map(|i| i.1), draft: own, block, suppress: suppress.clone(), steer: steer.clone(), watched };
    let tap_bytes = taps::workspace_bytes(taps.as_ref())?;
    let lanes = lanes_of(cfg, &d, limit, &extra, tap_bytes, encoder_bytes, card)?;
    let (layout, _, base) = plan_for(&d, ctx, &extra, card)?;
    if layout.rows != rows {
        return Err(format!("Gemma 4 Direct laid out steps of {} rows for {rows}", layout.rows));
    }
    if let Some(card) = card {
        plan_fits(base, tap_bytes, encoder_bytes, card)?;
    }
    let kept = match lanes {
        Some(kept) => kept,
        None => plan_kept(cfg, &layout, base + tap_bytes + encoder_bytes.as_flattened().iter().sum::<u64>(), card)?,
    };
    let (report, total) = report(&layout, &kept, tap_bytes, encoder_bytes)?;
    let more = match cfg.more_commands {
        Some(told) => told,
        None if cfg.lanes > 1 || !holds_more_commands(total, card) => 0,
        None => {
            let mut ks = super::draft::Widths::default();
            for (own, x) in &draft {
                ks[x.maker() as usize] = own.ks.iter().map(|&k| k as u32).collect();
            }
            let short = short(&d, ctx, &extra, &ks, [tower.is_some(), hearing.is_some()])?;
            if short && !profile {
                note_common_commands("Gemma 4 Direct");
            }
            more_commands(short && profile, total, card)
        }
    };
    let (report, total) = with_more_commands((report, total), more);
    let mut eos = spec.eos_token_ids.clone();
    for id in gen_eos {
        if !eos.contains(&id) {
            eos.push(id);
        }
    }
    Ok(Admitted { spec, d, ctx, eos, kept, taps, capture, tap_bytes, images, tower, encoder_bytes, audio, hearing, draft, fp8, suppress, steer, layout, more, report, total })
}

/// `runtime::short_of_commands`, counted once for the same load. `encoders`: whether it has a vision
/// tower and an audio encoder on the card.
fn short(d: &G4Dims, ctx: u32, extra: &Extra, ks: &super::draft::Widths, encoders: [bool; 2]) -> Reply<bool> {
    static COUNTED: Plans<bool> = Plans::new(64);
    // (the programs of a steered load have a launch more in each of a few layers)
    let extra = Extra { steer: None, ..extra.clone() };
    let pages = encoders.into_iter().filter(|on| *on).count() * ENCODER_PAGES;
    COUNTED.get(format!("{d:?} {ctx} {extra:?} {ks:?} {pages}"), || super::runtime::short_of_commands(d, ctx, &extra, ks, pages).map_err(|e| format!("count the command pages of a load: {e}")))
}

/// More than the command pages of an encoder: the towers of the sizes take 232 and 238.
const ENCODER_PAGES: usize = 256;

/// What a load of several lanes holds beside its one-lane layout, the readers of its `taps` and its
/// `encoders` (`None`: it has one lane): their caches, and as many kept prompt positions a lane as fit
/// ([`lanes_config`]).
fn lanes_of(cfg: &EngineConfig, d: &G4Dims, limit: u64, extra: &Extra, taps: u64, encoders: EncoderBytes, card: Option<u64>) -> Reply<Option<Kept>> {
    if cfg.lanes <= 1 {
        return Ok(None);
    }
    let beside = taps + encoders.as_flattened().iter().sum::<u64>();
    let lanes = u32::try_from(cfg.lanes).map_err(|_| "too many lanes")?;
    let sized = |c: &EngineConfig| -> Reply<(u64, LaneBytes)> {
        let one = Layout::plan(d, check_context(c.max_ctx, limit)?, extra)?;
        let own = LaneLayout::plan(&one, lanes, LaneKeep::of(c, CHUNK.into()))?.bytes;
        Ok((session_bytes(one.total()) + own.total() + beside, own))
    };
    let kept = lanes_config(cfg, card.unwrap_or(u64::MAX), cfg.prefix_slots.max(cfg.prompt_store.is_some().into()).min(MAX_SLOTS), false, |c| Ok(sized(c)?.0)).map_err(|e| format!("Gemma 4 Direct: {e}"))?;
    Ok(Some(Kept { slots: kept.prefix_slots, lanes: Some((lanes, LaneKeep::of(&kept, CHUNK.into()), sized(&kept)?.1)), ..Kept::default() }))
}

/// Refuses a decoder whose passes this backend does not have.
// TODO(proof #1217): an admitted decoder has a layer with keys of its own, a per-layer input of
// whole 256-channel vectors or none.
fn check_shape(d: &G4Dims) -> Reply<()> {
    if prompt_layers(d) == 0 || !d.ple.is_multiple_of(256) {
        return Err(format!("Gemma 4 Direct runs decoders with keys of their own and per-layer inputs in multiples of 256, not {} own layers and {}", prompt_layers(d), d.ple));
    }
    Ok(())
}

impl Admitted {
    /// Refuses a load this host has no memory for, before the card is asked for. `requests`: what its
    /// requests may keep beside it.
    // TODO(proof #1217): whatever a load takes of the host is weighed at once.
    pub(super) fn check_host(&self, requests: impl IntoIterator<Item = Stage>) -> Reply<()> {
        crate::engine::direct_load::host::check(&self.host_steps(), requests)
    }

    fn host_steps(&self) -> Vec<Stage> {
        let [[seen, _], [heard, _]] = self.encoder_bytes;
        let layers = [self.images.as_ref().map_or(0, |(geo, _)| geo.d.layers), self.hearing.as_ref().map_or(0, AudioTower::layers)];
        host_steps(&self.layout, self.fp8.as_ref(), self.spec.fp8_quantized, self.images.as_ref().map(|(geo, _)| &geo.d), [(seen, layers[0]), (heard, layers[1])], load_threads())
    }

    /// The HBM a load takes from its session behind the layout.
    pub(super) fn beside_bytes(&self) -> u64 {
        self.kept.bytes() + self.tap_bytes + self.encoder_bytes.as_flattened().iter().sum::<u64>()
    }
}

/// Refuses a layout (`base` bytes with the session's own) that leaves the step taps and the
/// encoders no room.
// TODO(proof #1217): an admitted load's layout, taps, encoders and kept prompts together fit
// the usable HBM.
fn plan_fits(base: u64, taps: u64, encoders: EncoderBytes, card: u64) -> Reply<()> {
    let need = base + taps + encoders.as_flattened().iter().sum::<u64>();
    let [[weights, scratch], [heard, heard_scratch]] = encoders;
    let short = |_| {
        crate::engine::direct_hbm::no_room(format!(
            "Gemma 4 Direct needs {need} bytes of HBM (text and drafter {base}, step taps {taps}, vision tower weights {weights}, \
             its scratch {scratch}, audio encoder weights {heard}, its scratch {heard_scratch}), {card} usable: {} short; a shorter \
             --max-ctx, --audio-max-tokens 0 or --no-vision makes room",
            need.saturating_sub(card)
        ))
    };
    crate::core::hbm::check_hbm_fit(need, card).map(drop).map_err(short)
}

/// The card-memory size of `cfg`'s selected card(s), when known.
pub(super) fn card_bytes(cfg: &EngineConfig) -> Reply<Option<u64>> {
    crate::engine::direct_hbm::limit_opt_for(cfg)
}

/// [`serving_bytes`] of several lanes, and what they have beside their context.
pub(crate) fn serving_lanes(cfg: &EngineConfig, profile: bool) -> Reply<(u64, crate::engine::direct_beside::Beside)> {
    let load = admit(cfg, card_bytes(cfg)?, profile)?;
    let got = EngineConfig { prefix_slots: load.kept.slots, ..cfg.clone() };
    Ok((load.total, crate::engine::direct_beside::Beside::of(cfg, &got, false, &[], &load.report)))
}

/// The model a load of `cfg` runs, with its formats.
pub(crate) fn admitted_spec(cfg: &EngineConfig) -> Reply<ModelSpec> {
    Ok(admit(cfg, None, false)?.spec)
}

/// The HBM a load of `cfg` reserves: the plan the owner allocates.
pub fn serving_bytes(cfg: &EngineConfig, profile: bool) -> Reply<u64> {
    Ok(admit(cfg, card_bytes(cfg)?, profile)?.total)
}

pub(crate) fn kept_slots(cfg: &EngineConfig, profile: bool) -> Reply<u64> {
    Ok(admit(cfg, card_bytes(cfg)?, profile)?.kept.slots)
}

#[cfg(test)]
mod tests {
    use super::super::draft::tests::assist;
    use super::super::image;
    use super::super::plan::{Draft, Layout};
    use super::*;
    use crate::engine::gemma4::tests::b31;
    use crate::engine::gemma4::vision::G4vKind;

    const MIB: u64 = 1 << 20;

    #[test]
    fn the_31b_keeps_its_whole_context_beside_its_vision_tower() {
        // what the card has for one process
        let card = 97_536 * MIB;
        let d = dims(&b31()).unwrap();
        let geo = super::super::tests::geo(G4vKind::Tower, 280);
        let tower = image::tower(&geo).unwrap().unwrap();
        assert_eq!((tower.slots, tower.merge, tower.turns), (2560, 9, 2));
        let split = DirectVit::hbm_split(&tower).unwrap();
        let both = [split, [0; 2]];
        let of = |soft| {
            let draft = Draft { d: assist(&d).decoder_dims(&d), k: 4 };
            plan_for(&d, 262_144, &Extra { soft, draft: Some(draft), suppress: vec![[258_882, 2]], ..Default::default() }, Some(card)).unwrap()
        };
        let ((text, _, without), (layout, _, base)) = (of(None), of(Some(sizes(&geo, None).unwrap())));
        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        cfg.prefix_slots = 8;
        let kept = |l: &Layout, base| plan_kept(&cfg, l, base, Some(card)).unwrap();
        plan_fits(base, 0, both, card).unwrap();
        let with = kept(&layout, base + split.iter().sum::<u64>());
        assert_eq!((kept(&text, without).slots, with.slots), (6, 5));
        let (r, total) = report(&layout, &with, 0, both).unwrap();
        assert!(r.matches_plan(total) && total <= card, "{total} of {card}");
        eprintln!("base {without} -> {base}, tower {split:?}, total {total} of {card}");
        // short by one byte: refused with every part, never a smaller context
        let need = base + split.iter().sum::<u64>();
        plan_fits(base, 0, both, need).unwrap();
        let e = plan_fits(base, 0, both, need - 1).unwrap_err();
        assert!([need, base, split[0], split[1]].iter().all(|n| e.contains(&n.to_string())) && e.contains(": 1 short"), "{e}");
    }

    #[test]
    fn a_plan_counts_both_encoders() {
        let bytes = [[2000, 2096], [40_960, 4096]];
        plan_fits(100_000, 10, bytes, 149_162).unwrap();
        let e = plan_fits(100_000, 10, bytes, 149_161).unwrap_err();
        assert!(["149162 bytes", "100000", "2000", "2096", "40960", "4096", ": 1 short", "--audio-max-tokens 0"].iter().all(|n| e.contains(n)), "{e}");
        let (layout, ..) = plan_for(&dims(&b31()).unwrap(), 8192, &Extra::default(), None).unwrap();
        let of = |encoders| report(&layout, &Kept::default(), 0, encoders).unwrap();
        let ((_, text), (r, all)) = (of([[0; 2]; 2]), of(bytes));
        assert!(r.matches_plan(all) && all == text + 49_152, "{text} {all}");
    }

    #[test]
    fn the_tower_follows_the_checkpoint() {
        let mut geo = super::super::tests::geo(G4vKind::Tower, 280);
        assert!(!image::tower(&geo).unwrap().unwrap().clips);
        geo.d.clipped = true;
        assert!(image::tower(&geo).unwrap().unwrap().clips);
        // the small sizes' tower: a 768-wide row is three panels of 256, and its layers fit their buffers
        geo.d = crate::engine::gemma4::vision::G4vDims::from_config_json(crate::engine::gemma4::vision::tests::TOWER_E2B).unwrap();
        let small = image::tower(&geo).unwrap().unwrap();
        assert!(small.clips && geo.d.clipped && !geo.d.standardize);
        assert_eq!((small.width, small.heads, small.head_dim, small.whole.len(), small.slots), (768, 12, 64, 16, 2560));
        let [weights, scratch] = DirectVit::hbm_split(&small).unwrap();
        assert!(weights < 400 * MIB && scratch < 1024 * MIB, "{weights} {scratch}");
        assert!(image::tower(&super::super::tests::geo(G4vKind::Unified, 280)).unwrap().is_none());
    }

    /// Shelves take what the card has left behind the lanes and their kept positions, and a worker that
    /// is told them plans its parent's bytes.
    #[test]
    fn a_worker_plans_the_shelves_its_parent_settled() {
        let d = dims(&b31()).unwrap();
        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        (cfg.lanes, cfg.max_ctx, cfg.prefix_slots) = (2, 32_768, 4);
        let of = |cfg: &EngineConfig, card: u64| lanes_of(cfg, &d, 262_144, &Extra::default(), 0, EncoderBytes::default(), Some(card)).unwrap().unwrap();
        let bare = of(&cfg, 97_536 * MIB);
        assert_eq!((bare.parked(), bare.slots), ((0, 0), 4));
        cfg.park = Some(crate::prefix_park::Config { bytes: 16 << 30, rows: 5000 });
        let all = of(&cfg, 97_536 * MIB);
        let (shelves, rows) = all.parked();
        assert!(shelves > 1 && rows == 8192, "{shelves} of {rows}");
        let (_, _, bytes) = all.lanes.unwrap();
        assert!(bytes.park <= 16 << 30 && bytes.total() == bare.lanes.unwrap().2.total() + bytes.park);
        // the least card for the lanes has no room for one, and the lanes keep what they had
        let one = Layout::plan(&d, 32_768, &Extra::default()).unwrap();
        let least = session_bytes(one.total()) + bare.lanes.unwrap().2.total();
        assert_eq!((of(&cfg, least).parked(), of(&cfg, least).slots), ((0, 0), 4));
        // where the readers of the taps and the encoders of images and clips go on it too, their bytes are
        // needed besides
        let beside = |card| lanes_of(&cfg, &d, 262_144, &Extra::default(), 5 * MIB, [[MIB, 2 * MIB], [3 * MIB, 4 * MIB]], Some(card)).unwrap().unwrap().slots;
        assert!(beside(least + 15 * MIB) == 4 && beside(least + 15 * MIB - 4096) < 4);
        let told = EngineConfig { park: None, park_told: Some(all.parked()), prefix_slots: all.slots, ..cfg.clone() };
        assert_eq!(of(&told, 97_536 * MIB).lanes, all.lanes);
    }

    #[test]
    fn gemma4_card_bytes_resolves_per_placement_and_caps() {
        use crate::engine::direct_hbm::{limit_of, with_test_probes, TestFixture, TEST_CARD_BYTES};
        use crate::engine::multi_card::pci::PciAddr;
        const G: u64 = 1 << 30;
        let card96 = TEST_CARD_BYTES;
        let card48 = 48 * G;
        let ambiguous = "this machine has 8 cards: name the control node in GAUDIUM_CARD_CONTROL";
        let cfg_of = |cards: Option<&str>, cap: Option<u64>| {
            let mut c = EngineConfig::new("m".into(), "k".into());
            c.cards = cards.map(str::to_owned);
            c.hbm_limit_bytes = cap;
            c
        };

        let fixture = TestFixture::from_cards(
            &[("01:00.0", 0, Some(card96)), ("02:00.0", 1, Some(card48))],
            Err(ambiguous.into()),
        );
        with_test_probes(fixture, || {
            assert!(card_bytes(&cfg_of(None, None)).unwrap_err().contains(ambiguous));
            assert_eq!(card_bytes(&cfg_of(Some("01:00.0"), None)), Ok(Some(limit_of(card96))));
            assert_eq!(card_bytes(&cfg_of(Some("02:00.0"), None)), Ok(Some(limit_of(card48))));
            assert_eq!(card_bytes(&cfg_of(Some("01:00.0,02:00.0"), None)), Ok(Some(limit_of(card48))));
            assert_eq!(card_bytes(&cfg_of(Some("01:00.0"), Some(40 * G))), Ok(Some(40 * G)));
            let miss = PciAddr::parse("09:00.0").unwrap().canonical();
            let err = card_bytes(&cfg_of(Some("09:00.0"), None)).unwrap_err();
            assert!(err.contains(&miss) && err.contains("not found"), "{err}");
        });

        let single = TestFixture::from_cards(
            &[("01:00.0", 0, Some(card96))],
            Ok(Some(std::path::PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(single, || {
            assert_eq!(card_bytes(&cfg_of(None, None)), Ok(Some(limit_of(card96))));
            assert_eq!(card_bytes(&cfg_of(None, Some(40 * G))), Ok(Some(40 * G)));
        });
    }
}
