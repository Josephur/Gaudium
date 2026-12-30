//! Worker subprocess for routed multi-lane Qwen 4 35B-A3B Direct-SCAL serving (`--parallel 2..=64`).
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::multi::live::lanes;
use crate::engine::{
    direct_batch_worker::{self, Environment, Features, Reply, WorkerProfile},
    direct_owner,
    insight::direct::link::Ask,
    EngineConfig,
    GenEngine,
};
use crate::engine::shared::spec::SpecInfo;
use std::path::Path;

const PROFILE: WorkerProfile = WorkerProfile {
    version: u64::from_le_bytes(*b"Q4BDRAW2"),
    worker_arg: "--q4-direct-batch-worker",
    long_name: "Qwen4 Direct batch",
    short_name: "Q4",
    dense_conversion: true,
    predicted_position: false,
    environment: Environment::Inherited,
};

pub(crate) use lanes::serving_lanes;

pub fn start(cfg: &EngineConfig, h6: &Path) -> Reply<Box<dyn GenEngine>> {
    start_with_grant(cfg, h6, None, None)
}

/// The lanes a load can have and the context of each. `other`: an option of its alias that no lane takes
/// (its own MTP, embeddings).
// TODO(rusty-bends-overhaul): 2 to 64 lanes, each of a context of whole chunks up to 1,048,576 positions.
pub(crate) fn shape(lanes: u64, ctx: u64, other: bool) -> Reply<()> {
    use crate::engine::qwen4::KV_CHUNK;
    if !(2..=64).contains(&lanes) || !(KV_CHUNK..=1_048_576).contains(&ctx) || !ctx.is_multiple_of(KV_CHUNK) || other {
        return Err(format!(
            "batched mode (--parallel {lanes}, {ctx} positions per lane) requires 2..=64 lanes, context 4096..=1048576 (mult 4096) per lane, and no MTP/embedding options"
        ));
    }
    Ok(())
}

/// The options the lanes take: they have one form of positions, read images and may draft with DFlash2.
// TODO(rusty-bends-overhaul): a drafter the lanes do not load is refused, never left out.
pub(crate) fn options(cfg: &EngineConfig) -> Reply<()> {
    use crate::engine::shared::spec::SpecMethod;
    let drafter = cfg.spec.as_ref().is_none_or(|s| matches!(s.method, SpecMethod::DFlash2 { .. }));
    if !drafter {
        return Err("the Qwen4 Direct batch drafts with DFlash2 only".into());
    }
    super::decode::check_drafter_options(cfg)?;
    // (their loads take FP8 values with every format of the weights)
    direct_batch_worker::lanes_options(&EngineConfig { spec: None, vision_max_patches: 0, kv_fp8_values: None, ..cfg.clone() }, true, true)?;
    if matches!(cfg.rope_scaling, crate::engine::rope::RopeScaling::Yarn(_)) {
        return Err("the Qwen4 Direct batch has no YaRN for every request".into());
    }
    Ok(())
}

/// The lanes verify drafts of the widths of [`lanes::DRAFTS`], each step the widest it has room for. A
/// start that names other widths is refused: a server's lanes get the widths of its other models, which
/// [`start_with_grant`] replaces with these.
// TODO(rusty-bends-overhaul): a start that names draft widths runs exactly those, or does not start.
fn fixed_widths(cfg: &EngineConfig) -> Reply<()> {
    let Some(asked) = cfg.spec.as_ref().map(|s| &s.draft_k).filter(|ks| !ks.is_empty()) else { return Ok(()) };
    let mut ks = asked.clone();
    ks.sort_unstable();
    ks.dedup();
    if ks != lanes::DRAFTS {
        return Err(format!("several lanes of Direct Qwen4 verify drafts of 1, 3 and 7 tokens, as each step has room for: --draft-k {asked:?} is not what they run. Leave it out, or name 1,3,7"));
    }
    Ok(())
}

/// What a load of several lanes decides before its worker is started, in the process that starts it: the
/// lanes and their options, the per-layer table, the weight formats of the routed experts, the readers
/// and the steering.
fn admitted(cfg: &EngineConfig, profile: bool) -> Reply<Option<crate::engine::insight::direct::DirectPlan>> {
    if crate::nic::options::get().capture_dir.is_some() {
        return Err("--tap-capture for Qwen4 Direct requires a one-lane BF16 generation load".into());
    }
    shape(cfg.lanes, cfg.max_ctx, false)?;
    options(cfg)?;
    crate::engine::qwen4_ple::plan_direct_ple(cfg)?;
    lanes::formats(cfg)?;
    let spec = crate::engine::model_spec(&cfg.model_dir)?;
    if let Some(dir) = cfg
        .spec
        .as_ref()
        .and_then(crate::engine::shared::spec::SpecConfig::draft_model)
    {
        super::multi::live::admit_drafter(dir, &spec, cfg.max_ctx).map_err(|e| e.to_string())?;
    }
    let taps = lanes::readers(cfg, &spec, profile)?;
    let _ = super::decode::validate_steer(cfg, &spec, false)?;
    lanes::image_input(cfg)?;
    Ok(taps)
}

/// What a standalone start of several lanes is refused for before its worker, or the calibration ahead of
/// it, is started: what the load decides itself ([`admitted`]), and draft widths it would not run.
pub(crate) fn admit_load(cfg: &EngineConfig, profile: bool) -> Reply<()> {
    fixed_widths(cfg)?;
    admitted(cfg, profile).map(drop)
}

/// The HBM a load of several lanes of `cfg` reserves: the total of the plan its worker allocates
/// ([`lanes::report`]), with the formats the load resolves for its routed experts.
// TODO(rusty-bends-overhaul): the bytes told before a start are those of the worker's own plan.
pub(crate) fn serving_bytes(cfg: &EngineConfig, profile: bool) -> Reply<u64> {
    Ok(lanes::report(cfg, profile)?.2)
}

pub(crate) fn drafter_spec_info(spec: &mut crate::engine::shared::spec::SpecConfig) -> SpecInfo {
    spec.draft_k = lanes::DRAFTS.to_vec();
    SpecInfo {
        method: "dflash2",
        draft_k: spec.draft_k.clone(),
        samples: crate::engine::qwen4::DIRECT_DRAFTING.samples,
        tree: None,
        drafter_matrix: Some(crate::graph::DataType::Bf16),
    }
}

pub(crate) fn start_with_grant(
    cfg: &EngineConfig,
    h6: &Path,
    profile: Option<&Path>,
    grant: direct_owner::Grant<'_>,
) -> Reply<Box<dyn GenEngine>> {
    crate::engine::direct_hbm::check_single_worker_placement(cfg)?;
    let _radar_caps = crate::engine::insight::direct::profile::enter_profile(profile);
    let taps = admitted(cfg, profile.is_some())?;
    let mut cfg = cfg.clone();
    let drafter = cfg.spec.as_mut().map(drafter_spec_info);
    let taps = taps.as_ref().map(|plan| Ask::selected(Some(plan), cfg.probes_file.as_deref())).transpose().map_err(|e| e.to_string())?;
    // (the worker has the shelves it is told, and the resolved HBM cap when placed by PCI)
    let mut cfg = lanes::told(&cfg, profile.is_some())?;
    if cfg.cards.is_some() || cfg.hbm_limit_bytes.is_some() {
        cfg.hbm_limit_bytes = Some(crate::engine::direct_hbm::limit_for(&cfg)?);
    }
    let features = Features { staged: profile, taps, lanes_taps: true, drafter, lanes_draft: true, vision: lanes::image_input(&cfg)?, lanes_media: true, ..Default::default() };
    direct_batch_worker::start_featured(PROFILE, &cfg, h6, features, grant, |cfg, lanes| {
        let report = lanes::report(&EngineConfig { lanes, ..cfg.clone() }, profile.is_some())?;
        if let Some(note) = super::decode::quality_note(&report.0) {
            eprintln!("[gaudium] Qwen4 Direct: {note}");
        }
        Ok(report)
    })
}

pub fn serve_worker() -> Reply<()> {
    direct_batch_worker::serve_worker_in(PROFILE, |o, serve| lanes::serve(o.cfg, o.h6, o.parent, serve))
}

#[test]
fn batch_wire_qwen4_profile_preserved() {
    assert_eq!(PROFILE.version, u64::from_le_bytes(*b"Q4BDRAW2"));
    assert_eq!(PROFILE.worker_arg, "--q4-direct-batch-worker");
    assert_eq!(PROFILE.long_name, "Qwen4 Direct batch");
    assert_eq!(PROFILE.short_name, "Q4");
    assert!(PROFILE.environment == Environment::Inherited && PROFILE.dense_conversion);
}
