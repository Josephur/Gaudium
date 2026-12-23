//! What a Gemma 4 Direct load runs, decided from the checkpoint, the settings and the card
//! before the card is asked for. The worker ([`super::worker`]) opens what this admits.
use super::codes::CALIBRATE;
use super::image::{sizes, tower};
use super::plan::{check_context, dims, prompt_layers, Draft, Extra, Soft};
use super::reuse::{plan_kept, Kept};
use super::runtime::{plan_for, report};
use super::taps;
use crate::engine::direct_audio::AudioInput;
use crate::engine::direct_vit::{DirectVit, Tower};
use crate::engine::fp8_onescale::Fp8Files;
use crate::engine::gemma4::{spec::G4SpecCfg, vision::run::G4vGeo, G4Dims};
use crate::engine::insight::direct::DirectPlan;
use crate::engine::mem_report::MemReport;
use crate::engine::EngineConfig;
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
    pub(crate) tap_bytes: u64,
    /// The image input, and the embedder's sizes in the layout.
    pub(crate) images: Option<(G4vGeo, Soft)>,
    /// The vision tower in front of the embedder, and its weights and scratch in HBM.
    pub(crate) tower: Option<Tower>,
    pub(crate) tower_bytes: [u64; 2],
    /// The audio input (its matrix is in the image embedder's sizes).
    pub(crate) audio: Option<AudioInput>,
    /// The drafter, and its sizes in the layout.
    pub(crate) draft: Option<(G4SpecCfg, Draft)>,
    /// The activation scales and the cache of a load with FP8 matrices.
    pub(crate) fp8: Option<Fp8Files>,
    /// The runs of token ids the checkpoint's generation defaults suppress.
    pub(crate) suppress: Vec<[u32; 2]>,
    pub(crate) report: MemReport,
    pub(crate) total: u64,
}

// TODO(rusty-bends-overhaul): an admitted load is one lane of BF16 K/V and readout and BF16 or FP8 matrices, no
// block drafter, audio encoder, clipped vision tower, K/V calibration, steering or patches, at a context the model and the card hold.
/// Refuses what this backend does not run yet, with the reason, before the card is asked for.
/// `profile`: whether the load is given a staged NIC profile.
pub(crate) fn admit(cfg: &EngineConfig, card: Option<u64>, profile: bool) -> Reply<Admitted> {
    let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
    if !matches!(spec.family, ModelFamily::Gemma4) {
        return Err("Gemma 4 Direct needs a Gemma 4 text checkpoint".into());
    }
    // As on the graph path, a scale table asks for FP8 where the precision is left open.
    let fp8 = cfg.precision.dense_fp8(cfg.fp8_act.is_some());
    spec.fp8_weights = fp8.ok_or("--precision hybrid-moe-fp8 is for mixture-of-experts models; Gemma 4 Direct takes bf16 or fp8")?;
    if !spec.fp8_weights && (cfg.fp8_act.is_some() || cfg.fp8_cache.is_some()) {
        return Err("Gemma 4 Direct reads FP8 activation scales and cached FP8 matrices with --precision fp8".into());
    }
    let d = dims(&spec)?;
    check_shape(&d)?;
    if cfg.lanes != 1 {
        return Err(format!("Gemma 4 Direct runs one lane, not {}", cfg.lanes));
    }
    if !matches!(cfg.kv_dtype, crate::verified::KvDtype::KvBf16) || !matches!(cfg.lm_head, crate::engine::lm_head::LmHeadPrecision::Bf16) {
        return Err("Gemma 4 Direct keeps K/V and the readout in BF16".into());
    }
    let audio = AudioInput::of("Gemma 4", cfg, spec.gemma4.as_ref().map_or(-1, |g| g.audio_token_id))?;
    let images = G4vGeo::plan(cfg)?.map(|geo| sizes(&geo, audio.map(|a| a.dims.spt)).map(|z| (geo, z))).transpose()?;
    let tower = images.as_ref().map(|(geo, _)| tower(geo)).transpose()?.flatten();
    let tower_bytes = tower.as_ref().map(DirectVit::hbm_split).transpose().map_err(|e| format!("Gemma 4 vision tower: {e}"))?.unwrap_or_default();
    if audio.is_some() && images.is_none() {
        return Err("Gemma 4 Direct takes audio on a load with its image input (--vision-max-patches)".into());
    }
    if cfg.fp8_calibrate || cfg.kv_calibrate || cfg.kv_scales.is_some() || cfg.weight_patch.is_some() || !cfg.live_patches.is_empty() || cfg.steer_file.is_some() {
        return Err("Gemma 4 Direct has no K/V calibration or scales, weight patches or steering yet, and measures activation scales with --fp8-calibrate alone".into());
    }
    let (max_pos, gen_eos) = crate::engine::gemma4::read_model_limits(cfg);
    let limit = Some(max_pos).filter(|&n| n > 0).or_else(|| crate::engine::model_max_positions(&cfg.model_dir));
    let limit = limit.ok_or("Gemma 4 Direct needs the checkpoint's max_position_embeddings")?;
    let ctx = check_context(cfg.max_ctx, limit)?;
    let draft = match &cfg.spec {
        Some(sc) => {
            let own = G4SpecCfg::open(sc)?;
            let sizes = super::draft::admit(&own, &d)?;
            Some((own, sizes))
        }
        None => None,
    };
    let fp8 = Fp8Files::of(cfg, &spec, CALIBRATE)?;
    let suppress = super::plan::runs(&crate::model_text::ModelText::open(&cfg.model_dir)?.suppressed_ids()?, d.vocab)?;
    let extra = Extra { soft: images.as_ref().map(|i| i.1), draft: draft.as_ref().map(|x| x.1.clone()), suppress: suppress.clone() };
    let (layout, _, base) = plan_for(&d, ctx, &extra, card)?;
    let taps = taps::plan(&d, ctx, layout.rows, cfg.probes_file.as_deref(), profile)?;
    let tap_bytes = taps::workspace_bytes(taps.as_ref())?;
    if let Some(card) = card {
        plan_fits(base, tap_bytes, tower_bytes, card)?;
    }
    let kept = plan_kept(cfg, &layout, base + tap_bytes + tower_bytes.iter().sum::<u64>(), card)?;
    let (report, total) = report(&layout, &kept, tap_bytes, tower_bytes)?;
    let mut eos = spec.eos_token_ids.clone();
    for id in gen_eos {
        if !eos.contains(&id) {
            eos.push(id);
        }
    }
    Ok(Admitted { spec, d, ctx, eos, kept, taps, tap_bytes, images, tower, tower_bytes, audio, draft, fp8, suppress, report, total })
}

/// Refuses a decoder whose passes this backend does not have.
// TODO(rusty-bends-overhaul): an admitted decoder has a layer with keys of its own, a per-layer input of
// whole 256-channel vectors or none, and BF16 matrices where its prompt tiles leave layers out.
fn check_shape(d: &G4Dims) -> Reply<()> {
    if prompt_layers(d) == 0 || !d.ple.is_multiple_of(256) {
        return Err(format!("Gemma 4 Direct runs decoders with keys of their own and per-layer inputs in multiples of 256, not {} own layers and {}", prompt_layers(d), d.ple));
    }
    if d.fp8 && prompt_layers(d) < d.n_layers {
        return Err("Gemma 4 Direct runs a model with shared-key layers (the E sizes) in BF16 only, so far: --precision bf16".into());
    }
    Ok(())
}

impl Admitted {
    /// The HBM a load takes from its session behind the layout.
    pub(super) fn beside_bytes(&self) -> u64 {
        self.kept.bytes() + self.tap_bytes + self.tower_bytes.iter().sum::<u64>()
    }
}

/// Refuses a layout (`base` bytes with the session's own) that leaves the step taps and the vision
/// tower no room.
// TODO(rusty-bends-overhaul): an admitted load's layout, taps, tower and kept prompts together fit
// the usable HBM.
fn plan_fits(base: u64, taps: u64, [weights, scratch]: [u64; 2], card: u64) -> Reply<()> {
    let need = base + taps + weights + scratch;
    let short = |_| {
        format!(
            "Gemma 4 Direct needs {need} bytes of HBM (text and drafter {base}, step taps {taps}, vision tower weights {weights}, \
             its scratch {scratch}), {card} usable: {} short; a shorter --max-ctx or --no-vision makes room",
            need.saturating_sub(card)
        )
    };
    crate::core::hbm::check_hbm_fit(need, card).map(drop).map_err(short)
}

/// The card-memory size of this host's card, when it reports one.
pub(super) fn card_bytes() -> Option<u64> {
    crate::engine::direct_hbm::limit().ok()
}

/// The HBM a load of `cfg` reserves: the plan the owner allocates.
pub fn serving_bytes(cfg: &EngineConfig, profile: bool) -> Reply<u64> {
    Ok(admit(cfg, card_bytes(), profile)?.total)
}

#[cfg(test)]
mod tests {
    use super::super::draft::tests::assist;
    use super::super::image;
    use super::super::plan::Layout;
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
        let of = |soft| {
            let draft = Draft { d: assist(&d).decoder_dims(&d), k: 4 };
            plan_for(&d, 262_144, &Extra { soft, draft: Some(draft), suppress: vec![[258_882, 2]] }, Some(card)).unwrap()
        };
        let ((text, _, without), (layout, _, base)) = (of(None), of(Some(sizes(&geo, None).unwrap())));
        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        cfg.prefix_slots = 8;
        let kept = |l: &Layout, base| plan_kept(&cfg, l, base, Some(card)).unwrap();
        plan_fits(base, 0, split, card).unwrap();
        let with = kept(&layout, base + split.iter().sum::<u64>());
        assert_eq!((kept(&text, without).slots, with.slots), (6, 5));
        let (r, total) = report(&layout, &with, 0, split).unwrap();
        assert!(r.matches_plan(total) && total <= card, "{total} of {card}");
        eprintln!("base {without} -> {base}, tower {split:?}, total {total} of {card}");
        // short by one byte: refused with every part, never a smaller context
        let need = base + split.iter().sum::<u64>();
        plan_fits(base, 0, split, need).unwrap();
        let e = plan_fits(base, 0, split, need - 1).unwrap_err();
        assert!([need, base, split[0], split[1]].iter().all(|n| e.contains(&n.to_string())) && e.contains(": 1 short"), "{e}");
    }

    #[test]
    fn a_tower_with_clipped_projections_is_refused() {
        let mut geo = super::super::tests::geo(G4vKind::Tower, 280);
        geo.d.clipped = true;
        assert!(image::tower(&geo).unwrap_err().contains("clipped"));
        assert!(image::tower(&super::super::tests::geo(G4vKind::Unified, 280)).unwrap().is_none());
    }
}
