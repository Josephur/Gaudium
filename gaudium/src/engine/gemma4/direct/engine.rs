//! What a Gemma 4 Direct load runs, decided from the checkpoint, the settings and the card
//! before the card is asked for. The worker ([`super::worker`]) opens what this admits.
use super::plan::{check_context, dims};
use super::reuse::{plan_kept, Kept};
use super::runtime::{plan_for, report};
use crate::engine::gemma4::G4Dims;
use crate::engine::mem_report::MemReport;
use crate::engine::EngineConfig;
use crate::model_spec::{ModelFamily, ModelSpec};

type Reply<T> = std::result::Result<T, String>;

/// A load this backend runs, decided before the card is asked for.
#[derive(Clone)]
pub(crate) struct Admitted {
    pub(crate) spec: ModelSpec,
    pub(crate) d: G4Dims,
    pub(crate) ctx: u32,
    pub(crate) eos: Vec<i32>,
    /// What the load keeps of earlier prompts.
    pub(crate) kept: Kept,
    pub(crate) report: MemReport,
    pub(crate) total: u64,
}

// TODO(rusty-bends-overhaul): an admitted load is one lane of BF16 weights, K/V and readout, no
// drafter, images, calibration, steering or patches, at a context the model and the card hold.
/// Refuses what this backend does not run yet, with the reason, before the card is asked for.
pub(crate) fn admit(cfg: &EngineConfig, card: Option<u64>) -> Reply<Admitted> {
    let spec = crate::engine::model_spec(&cfg.model_dir)?;
    if !matches!(spec.family, ModelFamily::Gemma4) {
        return Err("Gemma 4 Direct needs a Gemma 4 text checkpoint".into());
    }
    let d = dims(&spec)?;
    if d.ple > 0 || d.first_shared < d.n_layers {
        return Err("Gemma 4 Direct does not run per-layer inputs or shared-key layers yet (the E sizes)".into());
    }
    if cfg.precision.dense_fp8(spec.fp8_quantized) != Some(false) || d.fp8 {
        return Err("Gemma 4 Direct runs BF16 weights; FP8 comes in a later step".into());
    }
    if cfg.lanes != 1 {
        return Err(format!("Gemma 4 Direct runs one lane, not {}", cfg.lanes));
    }
    if cfg.spec.is_some() {
        return Err("Gemma 4 Direct runs K=0; the assistant and DFlash2 drafters come in a later step".into());
    }
    if !matches!(cfg.kv_dtype, crate::verified::KvDtype::KvBf16) || !matches!(cfg.lm_head, crate::engine::lm_head::LmHeadPrecision::Bf16) {
        return Err("Gemma 4 Direct keeps K/V and the readout in BF16".into());
    }
    if cfg.vision_max_patches > 0 {
        return Err("Gemma 4 Direct does not encode images yet".into());
    }
    if cfg.fp8_calibrate || cfg.kv_calibrate || cfg.weight_patch.is_some() || !cfg.live_patches.is_empty() || cfg.steer_file.is_some() || cfg.probes_file.is_some() {
        return Err("Gemma 4 Direct has no calibration, weight patches, steering or probes yet".into());
    }
    crate::nic::options::untapped_reason("Gemma 4 Direct", "radar, observatory and mind reader come in a later step of this backend")?;
    let (max_pos, gen_eos) = crate::engine::gemma4::read_model_limits(cfg);
    let limit = Some(max_pos).filter(|&n| n > 0).or_else(|| crate::engine::model_max_positions(&cfg.model_dir));
    let limit = limit.ok_or("Gemma 4 Direct needs the checkpoint's max_position_embeddings")?;
    let ctx = check_context(cfg.max_ctx, limit)?;
    let (layout, _, base) = plan_for(&d, ctx, card)?;
    let kept = plan_kept(cfg, &layout, base, card)?;
    let (report, total) = report(&layout, &kept)?;
    let mut eos = spec.eos_token_ids.clone();
    for id in gen_eos {
        if !eos.contains(&id) {
            eos.push(id);
        }
    }
    Ok(Admitted { spec, d, ctx, eos, kept, report, total })
}

/// The card-memory size of this host's card, when it reports one.
pub(super) fn card_bytes() -> Option<u64> {
    crate::media::probe::probe_hw_media().map(|p| p.dram_size_bytes).filter(|&b| b > 0)
}

/// The HBM a load of `cfg` reserves: the plan the owner allocates.
pub fn serving_bytes(cfg: &EngineConfig) -> Reply<u64> {
    Ok(admit(cfg, card_bytes())?.total)
}
