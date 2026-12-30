//! `GenEngine` implementation for Muse Glimmer 1.5 30B Direct-SCAL (BF16 or FP8 dense weights, 1 lane,
//! up to 1,048,576 ctx, greedy or sampled).
//!
//! Besides the plain `K = 0` loop an engine can prepare the 16-row block
//! verifier: with the DFlash2 assistant drafter on the card (`--mg-dflash2`),
//! or without drafter weights for a learned DFusion seed. `fusion.rs` holds
//! the decode loop and the host protocol of both.
use super::super::vision::{
    card::{tower, CardVision},
    Front, GlimmerVision,
};
use super::layout::{Drafter, Formats, WeightMode};
use crate::engine::direct_close::{end_owner, keep_closed, owner_ended, Failed, Teardown};
use crate::engine::direct_feed::Launch;
use crate::engine::insight::direct::decode_capture::Capture;
use crate::engine::direct_load::{packing::load_threads, WeightFiles};
use super::runtime::EmbedRows;
use super::{
    kernels_dir,
    prompt::{self, Prompt, Ran},
    fusion::{self, Call, Fail, Mode, Pace, Route, Source, Stops, BLOCK},
    runtime::{ResidentModel, Tapping},
    sample::{Picker, Scores},
    spec::DraftHost,
    HIDDEN, INTER, MAX_CTX, N_LAYERS, VOCAB,
};
use crate::{
    engine::{direct_calibrate::Calibration, direct_image::{image_ids, image_runs, ImageLimits}, direct_files, direct_prefix::Snapshots, direct_steer::{self, SteerPlan}, direct_vit::{DirectVit, Tower}, direct_wait::Wait, fp8_graph::{ActCalibrator, WeightPrecision}, insight::direct::DirectPlan, multi_card::{relay::Group, Together}, lm_head::LmHeadPrecision, EngineConfig, GenEngine, GenParams, GenReport},
    live_profile::{part, Phase},
    model_spec::{ModelFamily, ModelSpec},
    nic::insight::InsightTap,
    steer::Steering,
    verified::{KvDtype, VisDevice},
    vision::{kept::KeptImages, preprocess::PreparedImage, VisionReport, VisionSpec},
};
use crate::engine::shared::sampling::dev_params;
use crate::engine::shared::park::ParkPlan;
use crate::engine::shared::prefix_cache::{ImageId, PrefixStats, Reuse};
use crate::engine::shared::lease::Lease;
use crate::engine::shared::spec::SpecMethod;
use crate::engine::shared::fork_record::ForkRecord;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::runtime::dag::{DagSession, PreparedDag};
use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, SyncSender},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

type Reply<T> = std::result::Result<T, String>;
/// The prompt reuse counters as of the last request.
/// What the owner thread last said of its requests.
type Told<T> = Arc<Mutex<Option<T>>>;

/// The memory report's line of the kept prompt positions.
pub(super) const PREFIX_PART: &str = "kv-prefix";
/// The memory report's line of the parked prompts.
const PARK_PART: &str = "kv-park";
const PLAN_BASE: u64 = 0x1001_6000_8000_0000;
use crate::engine::{direct_owner::load_failed, shared::session_size::STOCK_RESERVE as SESSION_BYTES};
use crate::engine::direct_refusal;

/// The drafter of `layout`, if it has one.
pub(super) fn add_drafter(mem_report: &mut crate::engine::mem_report::MemReport, layout: &super::layout::ModelLayout) {
    if layout.draft_bytes > 0 {
        mem_report.add(
            crate::verified::HbmCat::CatWeights,
            "draft-weights",
            match layout.draft.fp8 {
                true => "DFlash2 drafter weights (fp8 o_proj / mlp / lm_head), KV and scratch",
                false => "DFlash2 drafter weights (bf16), KV and scratch",
            },
            layout.draft_bytes,
        );
    }
}

// `tap_bytes`: what the shared readers allocate beside the layout. `vit`: the weights and the
// scratch of the on-card vision encoder.
fn layout_report(
    layout: &super::layout::ModelLayout,
    prefix_slots: u64,
    park: Option<&ParkPlan>,
    tap_bytes: u64,
    vit: Option<[u64; 2]>,
) -> crate::engine::mem_report::MemReport {
    let mut mem_report = crate::engine::mem_report::MemReport::new();
    mem_report.add(
        crate::verified::HbmCat::CatWeights,
        "target-weights",
        if layout.fp8.is_some() {
            "fp8 dense projections, bf16 embeddings / lm_head / norms"
        } else if layout.lbf16.is_some() {
            "lbf16 lossless compressed dense projections, bf16 embeddings / lm_head / norms"
        } else {
            "bf16 weights"
        },
        layout.weight_bytes,
    );
    mem_report.add(
        crate::verified::HbmCat::CatKv,
        "kv-target",
        if layout.values8 { "kv caches (bf16 keys, fp8 values)" } else { "kv caches (bf16)" },
        layout.kv_bytes,
    );
    mem_report.add(
        crate::verified::HbmCat::CatScratch,
        "direct-scratch",
        "activations",
        layout.scratch_bytes + layout.block_bytes + layout.prefill_bytes,
    );
    add_drafter(&mut mem_report, layout);
    if layout.steer_weight_bytes > 0 {
        mem_report.add(
            crate::verified::HbmCat::CatWeights,
            "steer-direction",
            "activation steering direction vector (--steer)",
            layout.steer_weight_bytes,
        );
    }
    if layout.steer_scratch_bytes > 0 {
        mem_report.add(
            crate::verified::HbmCat::CatScratch,
            "steer-workspace",
            "activation steering dose cell and residual buffers (--steer)",
            layout.steer_scratch_bytes,
        );
    }
    add_taps(&mut mem_report, layout.kept_bytes, tap_bytes);
    let accounted = mem_report.total_bytes() - tap_bytes;
    if prefix_slots > 0 {
        mem_report.add(
            crate::verified::HbmCat::CatKv,
            PREFIX_PART,
            "sliding-window caches at kept prompt positions",
            prompt::slots_bytes(layout, prefix_slots),
        );
    }
    if let Some(p) = park {
        mem_report.add(
            crate::verified::HbmCat::CatKv,
            PARK_PART,
            "prompts parked beside the held one (--prefix-park-gb)",
            p.bytes(),
        );
    }
    if layout.total_bytes > accounted {
        mem_report.add(
            crate::verified::HbmCat::CatOther,
            "layout",
            "alignment pad",
            layout.total_bytes - accounted,
        );
    }
    if let Some(split) = vit {
        add_vision(&mut mem_report, split);
    }
    let padding = layout.total_bytes.next_multiple_of(4096) - layout.total_bytes;
    mem_report.add(
        crate::verified::HbmCat::CatOther,
        "session",
        "data reserve, commands, H6 and page padding",
        SESSION_BYTES + padding,
    );
    mem_report
}

/// Adds what reads the steps to a plan: the planes the layout keeps for it, and its own workspace.
pub(super) fn add_taps(report: &mut crate::engine::mem_report::MemReport, planes: u64, workspace: u64) {
    let (kept, own) = ("layer outputs and one query block kept for the taps", "reader workspace");
    for (cat, name, what, bytes) in [
        (crate::verified::HbmCat::CatScratch, "tap-planes", kept, planes),
        (crate::verified::HbmCat::CatOther, "nic-taps", own, workspace),
    ] {
        if bytes > 0 {
            report.add(cat, name, what, bytes);
        }
    }
}

/// Adds the encoder on the card to a plan: its weights and its scratch.
pub(super) fn add_vision(report: &mut crate::engine::mem_report::MemReport, [weights, scratch]: [u64; 2]) {
    report.add(crate::verified::HbmCat::CatWeights, "vision-weights", "bf16 vision tower and adapter", weights);
    report.add(crate::verified::HbmCat::CatScratch, "vision-scratch", "vision encoder activations", scratch);
}

/// Itemised HBM plan for the resident BF16 layout, built without a device so the
/// routed worker's parent process can check and log it before the child
/// opens the card. The child publishes the identical report
/// from its resident layout at load. `draft`: with the DFlash2 assistant drafter
/// (a DFusion seed adds no HBM: the block verifier's scratch is in every layout).
// TODO(rusty-bends-overhaul): prove plan totals equal the resident layout totals.
#[cfg(test)]
pub(crate) fn plan_report_for(
    draft: Drafter,
    formats: impl Into<Formats>,
    taps: Option<&DirectPlan>,
    vit: Option<&Tower>,
    prefix_slots: u64,
    park: Option<&ParkPlan>,
    max_ctx: u32,
) -> Reply<(crate::engine::mem_report::MemReport, u64)> {
    plan_report_for_steer(draft, formats, taps, vit, prefix_slots, park, max_ctx, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_report_for_steer(
    draft: Drafter,
    formats: impl Into<Formats>,
    taps: Option<&DirectPlan>,
    vit: Option<&Tower>,
    prefix_slots: u64,
    park: Option<&ParkPlan>,
    max_ctx: u32,
    steer_layer: Option<usize>,
) -> Reply<(crate::engine::mem_report::MemReport, u64)> {
    let formats = formats.into();
    let capture = super::taps::capture_plan(formats, 1)?;
    let retain = super::taps::retain_for(taps, capture.as_ref());
    let tap_bytes = super::taps::workspace_bytes(taps)?;
    let req = super::layout::ModelLayout::required_hbm_bytes_for_ctx_steer(draft, formats, retain, max_ctx, steer_layer);
    let layout = super::layout::ModelLayout::build_for_ctx_steer(PLAN_BASE, req, draft, formats, retain, max_ctx, steer_layer)
        .map_err(|e| e.to_string())?;
    let split = vit.map(DirectVit::hbm_split).transpose().map_err(|e| e.to_string())?;
    let vit_bytes = split.map_or(0, |s| s.iter().sum());
    let report = layout_report(&layout, prefix_slots, park, tap_bytes, split);
    let prefix = prompt::slots_bytes(&layout, prefix_slots);
    let parked = park.map_or(0, ParkPlan::bytes);
    Ok((report, req + prefix + parked + tap_bytes + vit_bytes + SESSION_BYTES))
}

/// Validate and resolve `--steer` for a Muse Glimmer Direct load (one lane or batched lanes).
pub(crate) fn steer_plan_of(cfg: &EngineConfig) -> Reply<Option<SteerPlan>> {
    let lanes = cfg.lanes.max(1) as u32;
    let each = if cfg.spec.is_some() { super::ROWS } else { 1 };
    let max_rows = if lanes == 1 { super::PREFILL_ROWS } else { lanes * each };
    SteerPlan::validate(
        cfg.steer_file.as_ref(),
        u64::from(HIDDEN),
        u64::from(HIDDEN),
        N_LAYERS,
        lanes,
        max_rows,
        &kernels_dir(&cfg.kernels_dir),
        cfg.fp8_calibrate,
    )
}

/// `cfg` with the prompt positions a one-lane load of it keeps (`direct_prefix::fit_kept`): they
/// give way to the context. The process that admits the load decides it once; the worker is told
/// the count and keeps it.
pub(crate) fn kept_config(cfg: &EngineConfig, profile: bool) -> Reply<EngineConfig> {
    let usable = crate::engine::direct_hbm::limit_opt_for(cfg)?;
    kept_beside(cfg, profile, || usable)
}

/// [`kept_config`] in the `usable` bytes a load may plan (`None`: not known).
fn kept_beside(cfg: &EngineConfig, profile: bool, usable: impl FnOnce() -> Option<u64>) -> Reply<EngineConfig> {
    if cfg.lanes > 1 && crate::nic::options::get().capture_dir.is_some() {
        return Err("--tap-capture for Muse Glimmer Direct requires one lane".into());
    }
    if cfg.park_told.is_some() {
        return Ok(cfg.clone());
    }
    if cfg.lanes > 1 {
        if cfg.precision == WeightPrecision::Lbf16 {
            return Err("Direct Muse Glimmer --precision lbf16 supports 1 lane only".into());
        }
        return lanes_beside(cfg, profile, usable().unwrap_or(u64::MAX));
    }
    // a prompt on disk is a kept position, so the load keeps one where it has room for it
    let cfg = &EngineConfig { prefix_slots: cfg.prefix_slots.max(cfg.prompt_store.is_some().into()), ..cfg.clone() };
    if prompt::slots(cfg) == 0 {
        return Ok(cfg.clone());
    }
    let (mode, _) = mode_of(cfg)?;
    let formats = formats_of(cfg)?;
    let drafter = drafter_of(cfg, mode, formats.fp8());
    let (taps, vit) = (tap_plan(cfg, profile)?, vision_tower(cfg)?);
    let steer_layer = steer_plan_of(cfg)?.map(|s| s.layer);
    let max_ctx = cfg.max_ctx.min(u64::from(MAX_CTX)) as u32;
    let prefix_slots = crate::engine::direct_prefix::fit_kept("Muse Glimmer Direct", prompt::slots(cfg), usable, |n| {
        Ok(plan_report_for_steer(drafter, formats, taps.as_ref(), vit.as_ref(), n, None, max_ctx, steer_layer)?.1)
    })?;
    Ok(EngineConfig { prefix_slots, ..cfg.clone() })
}

/// `cfg` for several lanes ([`crate::engine::direct_lanes::lanes_config`]), whose prompt tiles have
/// one width. `card`: the HBM a load may plan.
fn lanes_beside(cfg: &EngineConfig, profile: bool, card: u64) -> Reply<EngineConfig> {
    use super::batch::{LaneAttn, LaneLoad};
    // (lanes without tiles read a prompt row by row: they keep nothing to go on from)
    let tiles = matches!(LaneLoad::of(cfg, profile)?.attn()?, LaneAttn::Paged { .. });
    // (a prompt on disk is a kept position)
    let cfg = &EngineConfig { prefix_slots: cfg.prefix_slots.max(cfg.prompt_store.is_some().into()), ..cfg.clone() };
    let asked = if tiles { prompt::slots(cfg) } else { 0 };
    crate::engine::direct_lanes::lanes_config(cfg, card, asked, false, |c| LaneLoad::of(c, profile)?.bytes())
}

/// Prefix parking of a one-lane load of `cfg` (`--prefix-park-gb`, `engine/park_tier.rs`). A
/// worker plans what its parent told it (`cfg.park_told`). The process that plans the HBM
/// decides: as many slots as the size asked holds and as fit beside the rest of the plan in the
/// card's HBM (the figure the start checks the plan against; what is asked when no card is
/// visible). It parks nothing, with a log line, when not even one slot fits or the load keeps no
/// position to park.
pub(crate) fn park_for(cfg: &EngineConfig, profile: bool) -> Reply<Option<ParkPlan>> {
    let ask = cfg.park;
    let slots = prompt::slots(cfg);
    if cfg.park_told.is_none() && (ask.is_none() || cfg.lanes != 1) {
        return Ok(None);
    }
    if slots == 0 {
        eprintln!("[mg-direct] prefix park: off (it parks the positions prefix reuse keeps, and this load keeps none)");
        return Ok(None);
    }
    let (mode, _) = mode_of(cfg)?;
    let formats = formats_of(cfg)?;
    let drafter = drafter_of(cfg, mode, formats.fp8());
    let taps = tap_plan(cfg, profile)?;
    let vit = vision_tower(cfg)?;
    let steer_layer = steer_plan_of(cfg)?.map(|s| s.layer);
    let max_ctx = cfg.max_ctx.min(u64::from(MAX_CTX)) as u32;
    let (_, base) = plan_report_for_steer(drafter, formats, taps.as_ref(), vit.as_ref(), slots, None, max_ctx, steer_layer)?;
    let capture = super::taps::capture_plan(formats, 1)?;
    let retain = super::taps::retain_for(taps.as_ref(), capture.as_ref());
    let req = super::layout::ModelLayout::required_hbm_bytes_for_ctx_steer(drafter, formats, retain, max_ctx, steer_layer);
    let layout = super::layout::ModelLayout::build_for_ctx_steer(PLAN_BASE, req, drafter, formats, retain, max_ctx, steer_layer)
        .map_err(|e| e.to_string())?;
    let usable = match cfg.park_told {
        Some(_) => None,
        None => crate::engine::direct_hbm::limit_opt_for(cfg)?,
    };
    prompt::park(&layout, slots, cfg.park_told, ask.as_ref(), base, usable)
        .map_err(|e| format!("Muse Glimmer prefix park: {e}"))
}

/// The on-card vision encoder a load of `cfg` runs, if it takes images and they are not encoded
/// on the host. Decided the same way where the HBM is planned and where the card is opened.
pub(crate) fn vision_tower(cfg: &EngineConfig) -> Reply<Option<Tower>> {
    (cfg.vision_max_patches > 0 && cfg.vision_device == VisDevice::VisCard)
        .then(|| tower(cfg.vision_max_patches))
        .transpose()
}

/// The taps a one-lane load of `cfg` runs. `profile`: whether it was given
/// a staged NIC profile. The same decision is made by the process that plans
/// the HBM and by the one that opens the card.
pub(crate) fn tap_plan(cfg: &EngineConfig, profile: bool) -> Reply<Option<DirectPlan>> {
    super::taps::plan(
        cfg.max_ctx.min(u64::from(MAX_CTX)),
        cfg.probes_file.as_deref(),
        profile,
    )
}

struct Load {
    model_dir: PathBuf,
    kernels_dir: PathBuf,
    h6: PathBuf,
    spec: ModelSpec,
    mode: Mode,
    draft_dir: Option<PathBuf>,
    drafter: Drafter,
    vision: bool,
    /// The vision encoder on the card; without one it runs on the host.
    vit: Option<Tower>,
    /// Prompt positions kept for later requests.
    prefix: u64,
    /// Prompts parked beside the held one (`--prefix-park-gb`).
    park: Option<ParkPlan>,
    /// Prompts kept on disk (`--prompt-store`), and the weight formats their key names.
    store: Option<(crate::prompt_store::Config, [String; 2])>,
    prefix_stats: Told<PrefixStats>,
    vision_report: Told<VisionReport>,
    parent: Option<u32>,
    teardown: Teardown,
    /// The shared taps of this load: its context, its probes and the staged
    /// NIC profile they need.
    max_ctx: u64,
    probes: Option<PathBuf>,
    nic: Option<PathBuf>,
    capture: Option<crate::engine::insight::direct::decode_capture::Plan>,
    /// FP8 dense weights: the activation-scale table they are cast with and their cache.
    fp8: Option<crate::engine::fp8_onescale::Fp8Files>,
    /// Lossless compressed BF16 dense weights (`--precision lbf16`), with optional disk cache skip.
    lbf16: bool,
    no_cache: bool,
    /// FP8 calibration load: the running activation statistics.
    calib: Option<Calibration>,
    /// Optional activation steering plan (`--steer`).
    steer: Option<SteerPlan>,
    /// The cards that read prompts together, if this is one of them.
    group: Option<Group>,
}

// None answers a seed request with a one-row step. A failed or
// disconnected head remains an error for every kind of call.
type FusionAnswer = Reply<Option<[i32; BLOCK]>>;

enum Event {
    Token(i32),
    Done(Box<GenReport>),
    /// The request failed; the engine is healthy.
    Rejected(String),
    /// A call into the request's DFusion head, with the channel of its answer.
    Fusion(Call, Option<SyncSender<FusionAnswer>>),
    /// A drained step whose leading rows became final: their readouts are
    /// in the request's tap.
    Tapped(usize),
    /// A full logits row of input position `pos` for the request's own
    /// picker, with the channel of its token.
    Pick(Scores, u32, SyncSender<Option<i32>>),
    /// What the owner's reporter was told: prompt rows, the first token or a step.
    Launch(Launch),
    /// The block the next pass verifies, for a request that shows its drafts.
    Verifying(Vec<i32>),
    /// `Mode::Auto` prompt-boundary verdict resolved (`armed`).
    SteerVerdict(direct_steer::AutoVerdict),
}

struct Request {
    images: Vec<PreparedImage>,
    prompt: Vec<u32>,
    max_new: usize,
    /// Start from what the last prompts left on the card, where this one begins the same.
    reuse: Reuse,
    stop_on_eos: bool,
    extra_eos_ids: Vec<i32>,
    lookup_extra_tokens: Vec<i32>,
    force_tokens: Option<Vec<i32>>,
    route: Route,
    pick: super::sample::Choice,
    /// Receives the readouts of the request's steps, if it asked for any.
    tap: Option<InsightTap>,
    /// Tell the host the drafts of each pass.
    shows: bool,
    /// Active steering dose cell packed via `direct_steer::pack_dose_cell` (dose, wire mode,
    /// and live-override flag set atomically by `LinkHost` on any live `STEER_DOSE`, even `0.0 -> 0.0`).
    /// `None` when `--steer` is not configured: zero per-request allocation and zero atomic loads.
    steer_dose: Option<Arc<AtomicU64>>,
    /// Starting dose snapshotted once with `steer_mark` so `steer_begin` and the cache label agree.
    init_steer_dose: f32,
    /// Starting steering wire mode (`direct_steer::WIRE_MODE_*`).
    init_steer_mode: u8,
    /// Synthetic prefix-cache mark when initial dose != 0 so steered/unsteered reuse stays separate.
    steer_mark: Option<ImageId>,
    /// Optional Phase-1 `Mode::Auto` probe `(reading, verdict_row)`.
    steer_auto: Option<(Option<usize>, usize)>,
    /// Other cards read its prompt too, and one goes on.
    together: Option<Together>,
    stop: Arc<AtomicBool>,
    /// When the owner took it: the time to its first token starts with its images.
    started: Instant,
    reply: SyncSender<Reply<Event>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum AutoProbeNext {
    /// Prompt already ran to completion (unarmed); keep `ran` directly.
    KeepRan,
    /// Prompt already ran to completion (unarmed), then a live `STEER_DOSE` arrived: apply it
    /// before decode and keep `ran`.
    KeepRanApplyLive(f32, u8),
    /// Probe armed and cut short with no live override: replay the full prompt at the armed dose
    /// under `mark`.
    ReplayArmed(ImageId),
    /// Probe armed and cut short, then a concurrent live `STEER_DOSE` intervened: apply `live_d`
    /// and `live_mode`, and replay the full prompt tainted from row 0 (never return the cut-short `Ran`).
    ReplayLiveOverride(f32, u8),
}

// TODO(rusty-bends-overhaul): whenever Phase-1 `Mode::Auto` armed and cut short (`armed &&
// mark.is_some()`), `resolve_auto_probe_next` returns a full-prompt replay (`ReplayArmed` or
// `ReplayLiveOverride`) and NEVER `KeepRan*`, so a truncated probe pass can never enter decode.
fn resolve_auto_probe_next(
    armed: bool,
    mark: Option<ImageId>,
    armed_dose: f32,
    steer_dose: Option<&AtomicU64>,
    on_verdict: impl FnOnce(bool),
) -> AutoProbeNext {
    let cut_short = armed && mark.is_some();
    if let Some(cell) = steer_dose {
        let (live_d, live_mode, live_ov) = direct_steer::unpack_dose_cell(cell.load(Ordering::Acquire));
        if live_ov {
            return if cut_short {
                AutoProbeNext::ReplayLiveOverride(live_d, live_mode)
            } else {
                AutoProbeNext::KeepRanApplyLive(live_d, live_mode)
            };
        }
    }
    if let Some(mark) = mark.filter(|_| armed) {
        if let Some(cell) = steer_dose {
            let expected = direct_steer::pack_dose_cell(0.0, direct_steer::WIRE_MODE_AUTO_UNARMED, false);
            let desired = direct_steer::pack_dose_cell(armed_dose, direct_steer::WIRE_MODE_AUTO_ARMED, false);
            if let Err(actual) = cell.compare_exchange(
                expected,
                desired,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                let (live_d, live_mode, _) = direct_steer::unpack_dose_cell(actual);
                return AutoProbeNext::ReplayLiveOverride(live_d, live_mode);
            }
        }
        on_verdict(true);
        return AutoProbeNext::ReplayArmed(mark);
    }
    on_verdict(armed);
    AutoProbeNext::KeepRan
}

// TODO(rusty-bends-overhaul): neither `serve_k0` nor `serve_block` reads logits or starts decode
// from a prompt pass whose `rows < prompt_len`; a short pass is accepted only when cancelled.
fn check_prefill_complete(rows: usize, prompt_len: usize, cancelled: bool) -> Reply<bool> {
    if rows < prompt_len {
        if cancelled {
            Ok(false)
        } else {
            Err(format!("Muse Glimmer prompt stopped short at {rows} of {prompt_len} rows"))
        }
    } else {
        Ok(true)
    }
}

impl Request {
    fn run_prompt(
        &self,
        resident: &mut ResidentModel,
        kept: &mut Snapshots,
        embeds: &EmbedRows,
        blocks: bool,
        live: &crate::live_report::LiveReporter,
        lease: &Lease,
    ) -> Reply<Ran> {
        let has_media = !embeds.positions.is_empty();
        if let Some((reading, verdict_row)) = self.steer_auto {
            resident
                .steer_begin(0.0, has_media)
                .map_err(|e| format!("Muse Glimmer steering begin: {e}"))?;
            let probe_prompt = Prompt {
                ids: &self.prompt,
                embeds,
                steer_mark: None,
                stop: &self.stop,
                pick: &self.pick,
                blocks,
                together: None,
            };
            let (ran, verdict) = prompt::run_auto_probe(
                resident,
                kept,
                &probe_prompt,
                self.reuse,
                live,
                &|| lease.verify(),
                reading,
                verdict_row,
                self.steer_dose.as_deref(),
            )
            .map_err(|e| format!("Muse Glimmer auto steering probe: {e}"))?;
            if let Some((verdict, mark)) = verdict {
                let armed_dose = resident.steer_current_dose();
                match resolve_auto_probe_next(
                    verdict.armed,
                    mark,
                    armed_dose,
                    self.steer_dose.as_deref(),
                    |_| {
                        let _ = self.reply.send(Ok(Event::SteerVerdict(verdict)));
                    },
                ) {
                    AutoProbeNext::KeepRan => return Ok(ran),
                    AutoProbeNext::KeepRanApplyLive(live_d, live_mode) => {
                        if resident
                            .steer_update_mode(live_d, live_mode)
                            .map_err(|e| format!("Muse Glimmer steering live override: {e}"))?
                        {
                            kept.failed();
                        }
                        return Ok(ran);
                    }
                    AutoProbeNext::ReplayArmed(mark) => {
                        let steered_prompt = Prompt {
                            ids: &self.prompt,
                            embeds,
                            steer_mark: Some(mark),
                            stop: &self.stop,
                            pick: &self.pick,
                            blocks,
                            together: None,
                        };
                        return prompt::run(resident, kept, &steered_prompt, self.reuse, live, &|| lease.verify())
                            .map_err(|e| format!("Muse Glimmer steered prefill: {e}"));
                    }
                    AutoProbeNext::ReplayLiveOverride(live_d, live_mode) => {
                        resident
                            .steer_begin(live_d, has_media)
                            .map_err(|e| format!("Muse Glimmer steering live override replay: {e}"))?;
                        resident.steer_note_live(live_mode);
                        kept.failed();
                        let override_prompt = Prompt {
                            ids: &self.prompt,
                            embeds,
                            steer_mark: None,
                            stop: &self.stop,
                            pick: &self.pick,
                            blocks,
                            together: None,
                        };
                        return prompt::run_tainted(resident, kept, &override_prompt, live, &|| lease.verify())
                            .map_err(|e| format!("Muse Glimmer live override prefill: {e}"));
                    }
                }
            }
            return Ok(ran);
        }
        resident
            .steer_begin(self.init_steer_dose, has_media)
            .map_err(|e| format!("Muse Glimmer steering begin: {e}"))?;
        let prompt = Prompt {
            ids: &self.prompt,
            embeds,
            steer_mark: self.steer_mark,
            stop: &self.stop,
            pick: &self.pick,
            blocks,
            together: self.together,
        };
        prompt::run(resident, kept, &prompt, self.reuse, live, &|| lease.verify())
            .map_err(|e| format!("Muse Glimmer prefill: {e}"))
    }
}

/// The step hook of both loops: hand the drained step to the shared taps
/// and tell the request's thread which rows became final.
fn tapped(
    resident: &mut ResidentModel,
    req: &Request,
    pos: u32,
    width: u32,
    rows: usize,
) -> Reply<()> {
    resident
        .tap_step(pos, width, rows)
        .map_err(|e| format!("Direct taps at position {pos}: {e}"))?;
    if req.tap.is_some() {
        let _ = req.reply.send(Ok(Event::Tapped(rows)));
    }
    Ok(())
}

/// What the thread that issued a request does for it while the owner thread
/// drives the card: deliver tokens, report a cancel, and answer DFusion calls
/// with the request's tap. `generated` is the reply so far.
pub(super) trait Host {
    fn token(&mut self, id: i32);
    fn cancelled(&mut self) -> bool;
    fn fusion(&mut self, call: Call, generated: &[i32]) -> Reply<Option<[i32; BLOCK]>>;
    /// A step's leading `rows` rows became final and their readouts are in
    /// the request's tap.
    fn tapped(&mut self, _rows: usize) {}
    /// The token after the logits row of input position `pos`, picked
    /// with the request's penalties, bias, grammar and log probabilities, or
    /// None where the row's list does not decide it.
    /// Only a host whose request [`super::sample::reads_rows`] is asked.
    fn pick(&mut self, _scores: Scores, _pos: u32) -> Reply<Option<i32>> {
        Err("this Muse Glimmer host picks no rows".into())
    }
    /// The request's progress, behind the tokens it counts.
    fn launch(&mut self, _launch: Launch) {}
    /// The next pass verifies this block: the last token, then its drafts.
    fn verifying(&mut self, _block: &[i32]) {}
    /// The host picks the request's rows although its fields do not say so
    /// (the parent of a worker child holds them).
    fn picks_rows(&self) -> bool {
        false
    }
    /// And that host takes the lists of their best scores first.
    fn picks_lists(&self) -> bool {
        false
    }
    /// Reports a `Mode::Auto` prompt-boundary verdict back to the caller/parent.
    fn steer_verdict(&mut self, _verdict: direct_steer::AutoVerdict) {}
}

pub(super) fn image_spec(cfg: &EngineConfig, spec: &ModelSpec) -> Option<VisionSpec> {
    super::super::vision::vision_spec(spec).filter(|_| cfg.vision_max_patches > 0)
}

pub(super) struct Engine {
    max_ctx: u64,
    model: ModelSpec,
    mode: Mode,
    drafter: Drafter,
    vision_spec: Option<VisionSpec>,
    pub(super) limits: ImageLimits,
    pending_images: Vec<PreparedImage>,
    ledger: [u64; 5],
    prefix_stats: Told<PrefixStats>,
    vision_report: Told<VisionReport>,
    /// Whether the owner bound the shared taps at load.
    tapped: bool,
    /// Optional steering control when `--steer` was loaded.
    steer: Option<Arc<Steering>>,
    /// Validated steering plan for fixed-dose prefix-cache marks.
    steer_plan: Option<SteerPlan>,
    tx: Option<SyncSender<Request>>,
    owner: Option<JoinHandle<Reply<()>>>,
    teardown: Teardown,
    calib: Option<Calibration>,
}

/// The block verifier `cfg.spec` asks for, and the assistant checkpoint
/// directory when the device drafter is part of it.
// TODO(rusty-bends-overhaul): a drafter or seed is admitted only with the single verified width, and
// a seed only on one lane.
pub(super) fn mode_of(cfg: &EngineConfig) -> Reply<(Mode, Option<PathBuf>)> {
    let Some(sc) = cfg.spec.as_ref() else {
        return Ok((Mode::Plain, None));
    };
    // An empty width list selects the one width this verifier has.
    if !sc.draft_k.is_empty() && sc.draft_k != [fusion::WIDTH] {
        return Err(format!(
            "Direct Muse Glimmer verifies fixed K={} blocks (got draft widths {:?})",
            fusion::WIDTH,
            sc.draft_k
        ));
    }
    match &sc.method {
        SpecMethod::DFusion if cfg.lanes != 1 => {
            Err("Direct Muse Glimmer runs DFusion on one lane; several lanes draft with the DFlash2 assistant".into())
        }
        SpecMethod::DFusion => Ok((Mode::Seed, None)),
        SpecMethod::DFlash2 { draft_model } => Ok((Mode::Assistant, Some(draft_model.clone()))),
        _ => Err(format!(
            "Direct Muse Glimmer supports its DFlash2 assistant drafter or a DFusion seed, not {}",
            sc.method_name()
        )),
    }
}

/// The formats a load of `cfg` runs. Its admission, its memory plan and what it shows take them from
/// here, and its worker is told them.
// TODO(rusty-bends-overhaul): a load gets the values `--kv-cache` names or none at all; lanes without
// pages attend over BF16 values.
pub(crate) fn formats_of(cfg: &EngineConfig) -> Reply<Formats> {
    formats_with(cfg, cfg.lanes > 1)
}

/// [`formats_of`] a load whose lanes, also a single one, attend as [`super::batch`] has them.
pub(super) fn batch_formats_of(cfg: &EngineConfig) -> Reply<Formats> {
    formats_with(cfg, true)
}

/// The weights a load of `cfg` runs: those asked for, else FP8 for an FP8 checkpoint, whose scales are
/// measured in BF16. `None`: ones this engine does not have.
// TODO(rusty-bends-overhaul): a format that was asked for is not replaced.
fn weight_mode(cfg: &EngineConfig) -> Option<WeightMode> {
    let own = || crate::engine::model_spec(&cfg.model_dir).is_ok_and(|s| s.fp8_quantized) && !cfg.fp8_calibrate;
    match cfg.precision {
        WeightPrecision::Auto if own() => Some(WeightMode::Fp8),
        asked => WeightMode::from_precision(asked),
    }
}

fn formats_with(cfg: &EngineConfig, batch: bool) -> Reply<Formats> {
    let unsettled = Formats::resolve(weight_mode(cfg).unwrap_or(WeightMode::Bf16), cfg.kv_fp8_values);
    let lanes = if batch && unsettled.values8 { Some(super::batch::LaneLoad::shape(cfg, unsettled)?.attn()?) } else { None };
    settled(unsettled, cfg.kv_fp8_values, lanes)
}

/// `lanes`: how the lanes of a batch owner attend (`None`: the owner of one lane, which has pages).
fn settled(formats: Formats, asked: Option<bool>, lanes: Option<super::batch::LaneAttn>) -> Reply<Formats> {
    let paged = !matches!(lanes, Some(super::batch::LaneAttn::Single));
    let formats = Formats { values8: formats.values8 && paged, ..formats };
    if asked == Some(true) && !formats.values8 {
        return Err("--kv-cache bf16-fp8 of Direct Muse Glimmer needs --precision fp8, and with several lanes ones that attend in pages".into());
    }
    Ok(formats)
}

pub fn descriptor(cfg: &EngineConfig) -> Reply<ModelSpec> {
    if !matches!(cfg.kv_dtype, KvDtype::KvBf16) {
        return Err("Direct Muse Glimmer keeps BF16 keys: --kv-cache takes bf16, or bf16-fp8 for FP8 values".into());
    }
    if (2..=64).contains(&cfg.lanes) {
        super::batch::lane_context(cfg.lanes as u32, cfg.max_ctx)?;
    }
    if cfg.max_ctx > u64::from(MAX_CTX)
        || cfg.lanes == 0
        || cfg.lanes > 64
        || !matches!(cfg.lm_head, LmHeadPrecision::Bf16)
        || cfg.kv_calibrate || cfg.kv_scales.is_some()
        || cfg.weight_patch.is_some()
        || !cfg.live_patches.is_empty()
    {
        return Err(
            "Direct Muse Glimmer supports a BF16 lm_head, 1 to 64 lanes, max_ctx <= 1048576, without weight patches"
                .into(),
        );
    }
    steer_plan_of(cfg)?;
    // TODO(rusty-bends-overhaul): FP8 dense weights run on 1 lane or batched lanes; LBF16 runs on
    // 1 lane only, never with FP8 calibration or FP8 activation scales.
    let wmode = weight_mode(cfg).ok_or(
        "--precision hybrid-moe-fp8 is for mixture-of-experts models; Direct Muse Glimmer takes bf16, fp8 or lbf16",
    )?;
    if wmode.is_lbf16() {
        if cfg.lanes != 1 {
            return Err("Direct Muse Glimmer --precision lbf16 supports 1 lane only".into());
        }
        if cfg.fp8_calibrate {
            return Err("Direct Muse Glimmer --fp8-calibrate measures BF16 weights, not --precision lbf16".into());
        }
        if cfg.fp8_act.is_some() || (cfg.fp8_cache.is_some() && cfg.step.draft_fp8 != Some(true)) {
            return Err("Direct Muse Glimmer --precision lbf16 does not use --fp8-act (or --fp8-cache without --draft-fp8)".into());
        }
    }
    let fp8 = wmode.is_fp8();
    Calibration::of(cfg, fp8)?;
    let (mode, draft_dir) = mode_of(cfg)?;
    // TODO(rusty-bends-overhaul): a Muse Glimmer load without a DFlash2 drafter never silently
    // discards `--draft-fp8` or starts first-load calibration with an unused drafter precision.
    if !mode.has_drafter() && cfg.step.draft_fp8.is_some() {
        return Err("a drafter precision needs a drafter".into());
    }
    if cfg.step.draft_head_fp8.is_some()
        || cfg.step.draft_fp8_act.is_some()
        || cfg.step.draft_fp8_calibrate.is_some()
    {
        return Err("Direct Muse Glimmer does not support --draft-head, --draft-fp8-act or --draft-fp8-calibrate".into());
    }
    let model = crate::engine::model_spec(&cfg.model_dir)?;
    if model.family != ModelFamily::MuseGlimmer
        || (
            model.hidden,
            model.n_layers,
            model.intermediate,
            model.vocab,
            model.n_kv_heads,
            model.head_dim,
        ) != (
            u64::from(HIDDEN),
            N_LAYERS as u64,
            u64::from(INTER),
            VOCAB as u64,
            2,
            128,
        )
    {
        return Err("Direct Muse Glimmer requires a Muse-Glimmer-1.5-30B checkpoint".into());
    }
    if model.fp8_quantized {
        if wmode.is_lbf16() {
            return Err("--precision lbf16 packs a BF16 checkpoint; this one holds FP8 weights (use fp8 or bf16)".into());
        }
        super::runtime::check_matrices(&cfg.model_dir, &model.text_prefix)?;
    }
    let mut model = model;
    let formats = formats_of(cfg)?;
    model.fp8_weights = fp8;
    model.bf16_values = fp8 && !formats.values8;
    model.lbf16_weights = wmode.is_lbf16();
    if let Some(dir) = &draft_dir {
        super::spec::check_draft_checkpoint(dir)?;
    }
    Ok(model)
}

/// Where the images of this load are encoded.
pub(super) enum Vision {
    Card(CardVision),
    Host(GlimmerVision),
}

/// The encoder of a load that takes images, as the card is opened: the one on the host is loaded, the
/// one on the card is not.
pub(super) enum Early {
    Card(Tower),
    Host(GlimmerVision),
}

impl Early {
    /// `tower` for the card, or the encoder on the host, loaded here: a host without room for it leaves
    /// the card to the other models.
    pub(super) fn load(model_dir: &Path, tower: Option<&Tower>) -> Reply<Self> {
        Ok(match tower {
            Some(tower) => Early::Card(tower.clone()),
            None => Early::Host(GlimmerVision::load(model_dir).map_err(|e| format!("Muse Glimmer vision load: {e}"))?),
        })
    }
}

impl Vision {
    /// Every program on the card, to be released.
    fn all(self) -> impl Iterator<Item = PreparedDag> {
        let card = match self {
            Vision::Card(card) => Some(card),
            Vision::Host(_) => None,
        };
        card.into_iter().flat_map(CardVision::all)
    }

    /// The encoder, once the card is open.
    pub(super) fn load(
        session: &mut DagSession,
        kernels_dir: &Path,
        model: &SafetensorsStore,
        early: Early,
        live: &crate::live_report::LiveReporter,
    ) -> Reply<Self> {
        match early {
            Early::Host(host) => Ok(Vision::Host(host)),
            Early::Card(tower) => {
                live.set_phase("loading", "loading Muse Glimmer vision tower");
                CardVision::load(session, kernels_dir, model, tower).map(Vision::Card).map_err(|e| format!("Muse Glimmer vision load: {e}"))
            }
        }
    }

    fn encode(
        &self,
        session: &mut DagSession,
        images: &[&PreparedImage],
        stop: &AtomicBool,
    ) -> std::result::Result<Vec<Vec<u16>>, Fail> {
        let stop = || stop.load(Ordering::Relaxed);
        match self {
            Vision::Host(host) => {
                images.iter().map(|img| host.encode(img, &stop).map_err(Fail::Host)).collect()
            }
            Vision::Card(card) => {
                images.iter().try_for_each(|img| Front::check(img)).map_err(Fail::Host)?;
                card.encode(session, images, &stop)
                    .map_err(|e| Fail::Device(e.to_string()))?
                    .ok_or_else(|| Fail::Host("the request was cancelled during image encoding".into()))
            }
        }
    }
}

/// Encode a request's images and map their rows onto the prompt's pad-token runs
/// (image/video placeholders in prompt order, one run per tower input). With them, what the
/// encoder did (`None`: the request has no images).
// TODO(rusty-bends-overhaul): prove run lengths equal each input's token count.
fn encode_request_images(
    vision: Option<&Vision>,
    session: &mut DagSession,
    encoded: &mut KeptImages,
    images: Vec<PreparedImage>,
    prompt: &[u32],
    spec: &ModelSpec,
    stop: &AtomicBool,
) -> std::result::Result<(EmbedRows, Option<VisionReport>), Fail> {
    let mut out = EmbedRows {
        positions: Vec::new(),
        rows: Vec::new(),
        images: Vec::new(),
    };
    if images.is_empty() {
        return Ok((out, None));
    }
    let vision =
        vision.ok_or_else(|| Fail::Host("Muse Glimmer vision tower is not loaded".into()))?;
    let mg = spec
        .muse_glimmer
        .as_ref()
        .ok_or_else(|| Fail::Host("Muse Glimmer spec missing".into()))?;
    let ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    let runs = image_runs(&ids, |t| t == mg.image_token_id || t == mg.video_token_id, &images).map_err(Fail::Host)?;
    out.images = image_ids(&images, &runs);
    let t0 = Instant::now();
    let (rows, reused) = encoded.rows(images, |missing| vision.encode(session, missing, stop))?;
    let report = VisionReport::of(rows.iter().map(|(im, _)| im), reused, t0.elapsed().as_secs_f64() * 1e3);
    crate::log_behind!("[mg-direct] images: {} encoded in {:.0} ms, {reused} reused", rows.len() - reused, report.encode_ms);
    for ((_, rows), &(start, len)) in rows.iter().zip(&runs) {
        if rows.len() != len * HIDDEN as usize {
            return Err(Fail::Host("vision encoder produced the wrong number of rows".into()));
        }
        for r in 0..len {
            out.positions.push((start + r) as u32);
        }
        out.rows.extend_from_slice(rows);
    }
    Ok((out, Some(report)))
}

fn prefill_report(req: &Request, ran: &Ran, prefill_ms: f64, method: &str) -> GenReport {
    let plan = &ran.plan;
    GenReport {
        park: ran.park,
        prompt_tokens: req.prompt.len(),
        reused_tokens: plan.resume,
        prefix_common: plan.lcp,
        ttft_ms: prefill_ms,
        prefill_tok_s: if prefill_ms > 0.0 {
            (req.prompt.len() as u64 - plan.resume) as f64 / (prefill_ms * 1e-3)
        } else {
            0.0
        },
        method: if req.pick.sampled() {
            method.replace("greedy", "sampled")
        } else {
            method.to_owned()
        },
        ..GenReport::default()
    }
}

// In both paths the first token is in TTFT. A launch cancelled before
// delivery counts as work but never adds a token to the emitted prefix.
fn decode_times(report: &mut GenReport, ms: f64) {
    let n = report.generated_tokens.len().saturating_sub(1) as f64;
    report.decode_ms = ms;
    if ms > 0.0 {
        report.decode_tok_s = n / (ms * 1e-3);
    }
    if report.launches > 0 {
        report.ms_per_step = ms / report.launches as f64;
        report.tokens_per_launch = n / report.launches as f64;
    }
}

/// An FP8 calibration request: the prompt runs teacher-forced through the BF16 block verifier,
/// 16 rows at a time, and every layer's MME A operands are folded into `cal`. Generates nothing.
fn calibrate_request(
    resident: &mut ResidentModel,
    req: &Request,
    embeds: &EmbedRows,
    spec: &ModelSpec,
    cal: &Calibration,
    live: &crate::live_report::LiveReporter,
) -> Reply<GenReport> {
    live.begin_request(req.prompt.len() as u64, "Muse Glimmer Direct-SCAL", "FP8 calibration");
    cal.run(&req.prompt, BLOCK, &req.stop, |t, pos| {
        let mut tokens = [0u32; BLOCK];
        tokens[..t.len()].copy_from_slice(t);
        let rows = (0..t.len()).filter_map(|r| Some((r as u32, embeds.at((pos + r) as u32)?)));
        resident
            .block_pass_calibrate(&tokens, pos as u32, t.len(), &rows.collect::<Vec<_>>(), spec, cal)
            .map_err(|e| e.to_string())
    })
}

/// One request on the plain `K = 0` loop. An error is a device failure.
fn serve_k0<const CAPTURE: bool>(
    resident: &mut ResidentModel,
    kept: &mut Snapshots,
    req: &Request,
    embeds: &EmbedRows,
    stops: &Stops,
    live: &crate::live_report::LiveReporter,
    lease: &Lease,
    mut capture: Option<&mut crate::engine::insight::direct::decode_capture::Capture>,
) -> Reply<GenReport> {
    let prompt_len = req.prompt.len();
    live.begin_request(prompt_len as u64, "Muse Glimmer Direct-SCAL", "K=0");
    resident.picked = [0; 2];
    let ran = req.run_prompt(resident, kept, embeds, false, live, lease)?;
    let prefill_ms = req.started.elapsed().as_secs_f64() * 1e3;
    if !check_prefill_complete(ran.rows, prompt_len, ran.elsewhere || req.stop.load(Ordering::Relaxed))? {
        let mut report = prefill_report(req, &ran, prefill_ms, "Direct-SCAL BF16 greedy");
        report.stopped_by_cancel = true;
        return Ok(report);
    }
    resident.tap_prefilled(prompt_len);

    let t_decode = Instant::now();
    let mut generated = Vec::with_capacity(req.max_new);
    let mut pos = prompt_len as u32;
    let mut cancelled = req.stop.load(Ordering::Relaxed);
    let mut stopped_by_eos = false;
    let mut launches = 0u64;
    let (mut teacher_nll_sum, mut teacher_nll_count) = (0f64, 0u64);
    let mut forks = Vec::new();
    let greedy = dev_params(&GenParams::default(), VOCAB as u64);

    for step in 0..req.max_new {
        if req.stop.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        part(Phase::Readout);
        let next_tok = if let Some(forced) = req.pick.forced(req.force_tokens.as_deref(), step) {
            // A greedy teacher-forced run scores the forced token under the model's own readout.
            if !req.pick.sampled() && (forced as usize) < VOCAB {
                let row = resident
                    .read_logits_u16()
                    .map_err(|e| format!("teacher-forced readout step {step}: {e}"))?;
                teacher_nll_sum -= crate::logprobs::row_logprobs_u16(&row, &greedy, forced, 0).logprob;
                teacher_nll_count += 1;
                let best = crate::logit_row::largest(&row) as i32;
                if best != forced {
                    forks.push(ForkRecord::of(step, best, forced, &row)?);
                }
            }
            forced as u32
        } else if let (0, Some(first)) = (step, ran.first) {
            first
        } else {
            resident
                .pick_logits(&req.pick, pos - 1)
                .map_err(|e| format!("readout step {step}: {e}"))?
        };
        part(Phase::Other);
        generated.push(next_tok as i32);
        if CAPTURE && step != 0 {
            if let Some(capture) = capture.as_deref_mut() {
                let hr = resident.host_rows.as_mut().ok_or("missing shared HostRows")?;
                let at = crate::engine::insight::direct::Step { lane: 0, pos: pos as usize - 1, width: 1, committed: 1, odd: false };
                let session = &mut resident.session;
                capture.step_on_rows(hr, at, &generated[step - 1..step], &generated[step..], &[], |buf, off, len| {
                    session.download_range(buf, off, len).map_err(|e| e.to_string())
                })?;
            }
        }
        if req.reply.send(Ok(Event::Token(next_tok as i32))).is_err() {
            cancelled = true;
            break;
        }
        if step == 0 {
            live.first_token(Some(prefill_ms), 1);
        } else {
            live.step(1, 0, 0);
        }
        if stops.hit(next_tok as i32) {
            stopped_by_eos = true;
            break;
        }
        if step + 1 < req.max_new {
            if let Some(cell) = &req.steer_dose {
                let (live_dose, live_mode, live_ov) = direct_steer::unpack_dose_cell(cell.load(Ordering::Acquire));
                if live_ov
                    && resident
                        .steer_update_mode(live_dose, live_mode)
                        .map_err(|e| format!("Muse Glimmer steering update: {e}"))?
                {
                    // Mid-reply dose change: rows before and after differ, so never reuse them.
                    kept.failed();
                }
            }
            kept.before_step(&mut resident.session, pos.into(), &|| lease.verify()).map_err(|e| format!("copy a prompt to host memory: {e}"))?;
            part(Phase::Verify);
            resident
                .step_token(next_tok, pos, true)
                .map_err(|e| format!("decode pos {pos}: {e}"))?;
            resident
                .verify_steer_step(1, false)
                .map_err(|e| format!("Muse Glimmer steering verify: {e}"))?;
            part(Phase::Other);
            tapped(resident, req, pos, 1, 1)?;
            launches += 1;
            pos += 1;
        }
    }
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;

    let mut report = prefill_report(req, &ran, prefill_ms, "Direct-SCAL BF16 greedy");
    report.teacher_nll_sum = teacher_nll_sum;
    report.teacher_nll_count = teacher_nll_count;
    report.forks = forks;
    report.generated_tokens = generated;
    report.stopped_by_eos = stopped_by_eos;
    report.stopped_by_cancel = cancelled;
    report.launches = launches;
    [report.shortlist_rows, report.full_rows] = resident.picked;
    decode_times(&mut report, decode_ms);
    Ok(report)
}

/// The owner thread's end of the DFusion calls: each one travels to the
/// request's thread in order with its tokens, and an answer comes back.
struct Wire<'a> {
    reply: &'a SyncSender<Reply<Event>>,
    /// The request shows its drafts.
    shows: bool,
}

impl fusion::Fusion for Wire<'_> {
    fn verifying(&mut self, block: &[i32]) {
        if self.shows {
            let _ = self.reply.send(Ok(Event::Verifying(block.to_vec())));
        }
    }
    fn call(&mut self, call: Call) -> Reply<Option<[i32; BLOCK]>> {
        fn gone<E>(_: E) -> String {
            "the DFusion host left the request".to_string()
        }
        if !call.answers() {
            self.reply
                .send(Ok(Event::Fusion(call, None)))
                .map_err(gone)?;
            return Ok(None);
        }
        let (tx, rx) = mpsc::sync_channel(1);
        self.reply
            .send(Ok(Event::Fusion(call, Some(tx))))
            .map_err(gone)?;
        crate::threads::recv(&rx).map_err(gone)?
    }
}

fn block_method(source: Source, pace: Option<Pace>) -> (&'static str, &'static str) {
    match (source, pace.is_some_and(|p| p.active)) {
        (Source::Seed, _) => (
            "DFusion seed",
            "Direct-SCAL BF16 greedy + DFusion seed (block 16)",
        ),
        (Source::Assistant, true) => (
            "DFlash2 + DFusion",
            "Direct-SCAL BF16 greedy + DFlash2 + DFusion (block 16)",
        ),
        (Source::Assistant, false) => ("DFlash2", "Direct-SCAL BF16 greedy + DFlash2 (block 16)"),
    }
}

/// One request through the 16-row block verifier.
#[allow(clippy::too_many_arguments)]
fn serve_block<const CAPTURE: bool>(
    resident: &mut ResidentModel,
    kept: &mut Snapshots,
    host: Option<&DraftHost>,
    source: Source,
    pace: Option<Pace>,
    req: &Request,
    embeds: &EmbedRows,
    stops: &Stops,
    live: &crate::live_report::LiveReporter,
    lease: &Lease,
    capture: Option<&mut crate::engine::insight::direct::decode_capture::Capture>,
) -> std::result::Result<GenReport, Fail> {
    let prompt_len = req.prompt.len();
    let (notes, method) = block_method(source, pace);
    live.begin_request(prompt_len as u64, "Muse Glimmer Direct-SCAL", notes);
    resident.picked = [0; 2];
    let blocks = matches!(source, Source::Assistant);
    let ran = req
        .run_prompt(resident, kept, embeds, blocks, live, lease)
        .map_err(Fail::Device)?;
    let prefill_ok = check_prefill_complete(ran.rows, prompt_len, ran.elsewhere || req.stop.load(Ordering::Relaxed))
        .map_err(Fail::Device)?;
    let first = match ran.first {
        _ if !prefill_ok || req.stop.load(Ordering::Relaxed) || req.max_new == 0 => None,
        Some(tok) => Some(tok),
        None => Some(
            resident
                .pick_logits(&req.pick, (prompt_len - 1) as u32)
                .map_err(|e| Fail::Device(e.to_string()))?,
        ),
    };
    let prefill_ms = req.started.elapsed().as_secs_f64() * 1e3;
    resident.tap_prefilled(prompt_len);

    let mut report = prefill_report(req, &ran, prefill_ms, method);
    let Some(first) = first else {
        report.stopped_by_cancel = ran.elsewhere || req.stop.load(Ordering::Relaxed);
        return Ok(report);
    };

    let t_decode = Instant::now();
    let mut sink = |tok: i32| {
        if req.reply.send(Ok(Event::Token(tok))).is_err() {
            req.stop.store(true, Ordering::Relaxed);
        }
    };
    let mut prompt_history: Vec<i32> = Vec::with_capacity(
        req.lookup_extra_tokens.len() + usize::from(!req.lookup_extra_tokens.is_empty()) + req.prompt.len(),
    );
    if !req.lookup_extra_tokens.is_empty() {
        prompt_history.extend_from_slice(&req.lookup_extra_tokens);
        prompt_history.push(-1);
    }
    let prompt_offset = prompt_history.len();
    prompt_history.extend(req.prompt.iter().map(|&t| t as i32));
    for &p in &embeds.positions {
        if let Some(slot) = prompt_history.get_mut(prompt_offset + p as usize) {
            *slot = -1;
        }
    }
    let plan = fusion::Plan {
        source,
        pace,
        prompt_len,
        prompt_history: Some(&prompt_history),
        first,
        max_new: req.max_new,
        stops,
        cancel: &req.stop,
    };
    let notify = |rows: usize| {
        if req.tap.is_some() {
            let _ = req.reply.send(Ok(Event::Tapped(rows)));
        }
    };
    let mut steer_dirty = false;
    let mut before_step = |res: &mut ResidentModel, row: u32| -> super::Result<()> {
        // (first what the step writes over of the prompt before this one goes to host memory)
        kept.before_step(&mut res.session, row.into(), &|| lease.verify())?;
        if let Some(cell) = &req.steer_dose {
            let (live_dose, live_mode, live_ov) = direct_steer::unpack_dose_cell(cell.load(Ordering::Acquire));
            if live_ov && res.steer_update_mode(live_dose, live_mode)? {
                steer_dirty = true;
            }
        }
        Ok(())
    };
    let out = fusion::decode(
        &mut super::spec::BlockTarget::<CAPTURE> {
            resident,
            host,
            pick: &req.pick,
            tapped: &notify,
            before_step: &mut before_step,
            capture,
        },
        &mut Wire { reply: &req.reply, shows: req.shows },
        &plan,
        live,
        prefill_ms,
        &mut sink,
    );
    if steer_dirty {
        // Mid-reply dose change: rows before and after differ, so never reuse them.
        kept.failed();
    }
    let out = out?;
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;
    report.generated_tokens = out.generated;
    report.stopped_by_eos = out.stopped_by_eos;
    report.stopped_by_cancel = out.stopped_by_cancel;
    report.launches = out.launches;
    [report.shortlist_rows, report.full_rows] = resident.picked;
    decode_times(&mut report, decode_ms);
    report.drafted = out.drafted;
    report.draft_accepted = out.accepted;
    report.accept_per_pos = if out.blocks > 0 {
        out.accepted_at_pos
            .iter()
            .map(|&c| c as f64 / out.blocks as f64)
            .collect()
    } else {
        Vec::new()
    };
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn serve_decode<const CAPTURE: bool>(
    resident: &mut ResidentModel,
    kept: &mut Snapshots,
    req: &Request,
    embeds: &EmbedRows,
    stops: &Stops,
    live: &crate::live_report::LiveReporter,
    lease: &Lease,
    mode: Mode,
    draft: Option<&DraftHost>,
    capture: Option<&mut crate::engine::insight::direct::decode_capture::Capture>,
) -> std::result::Result<GenReport, Fail> {
    match (req.route, mode, draft) {
        (Route::K0, _, _) => serve_k0::<CAPTURE>(resident, kept, req, embeds, stops, live, lease, capture).map_err(Fail::Device),
        (Route::Seed(pace), Mode::Seed, _) => serve_block::<CAPTURE>(resident, kept, None, Source::Seed, Some(pace), req, embeds, stops, live, lease, capture),
        (Route::Assistant(pace), Mode::Assistant, Some(host)) => serve_block::<CAPTURE>(resident, kept, Some(host), Source::Assistant, pace, req, embeds, stops, live, lease, capture),
        _ => Err(Fail::Host("this Muse Glimmer Direct engine did not load that block verifier".into())),
    }
}

fn owner_loop(
    load: Load,
    init: SyncSender<([u64; 5], bool)>,
    rx: mpsc::Receiver<Request>,
) -> Reply<()> {
    let vision = load.vision.then(|| Early::load(&load.model_dir, load.vit.as_ref())).transpose()?;
    // (an encoder on the host is loaded by then and no longer in what the host has left)
    let coded = crate::engine::model_spec(&load.model_dir)?.fp8_quantized;
    crate::engine::direct_load::host::check(&super::runtime::host_steps(load.fp8.as_ref(), coded, load.drafter, load_threads()), [])?;
    // TODO(rusty-bends-overhaul): every header and configuration this load reads is parsed ahead of the grant.
    let drafter = load.draft_dir.as_deref().filter(|_| load.mode.has_drafter());
    let files = WeightFiles::open(&load.model_dir, drafter)?;
    let draft_scale = drafter.map(super::spec::read_draft_logit_scale).transpose();
    let draft_scale = draft_scale.map_err(|e| format!("Muse Glimmer DFlash2 load: {e}"))?;
    let (_exclusive, lease) = crate::engine::direct_owner::acquire(load.parent)?;
    let live = crate::live_report::LiveReporter::for_active_device(&load.model_dir);
    live.set_phase("loading", "opening Muse Glimmer Direct");
    let plan = super::taps::plan(load.max_ctx, load.probes.as_deref(), load.nic.is_some())?;
    let tapped_load = plan.is_some();
    let tap_bytes = super::taps::workspace_bytes(plan.as_ref())?;
    let max_ctx_u32 = load.max_ctx.min(u64::from(MAX_CTX)) as u32;
    let steer_layer = load.steer.as_ref().map(|s| s.layer);
    let (planned, planned_total) = plan_report_for_steer(
        load.drafter,
        Formats::of(&load.spec),
        plan.as_ref(),
        load.vit.as_ref(),
        load.prefix,
        load.park.as_ref(),
        max_ctx_u32,
        steer_layer,
    )?;
    let prefix_bytes = planned.part_bytes(PREFIX_PART);
    let vit_split = load.vit.as_ref().map(DirectVit::hbm_split).transpose().map_err(|e| e.to_string())?;
    let draft_scale = match draft_scale {
        Some(s) => {
            if s.capped {
                eprintln!("[mg-direct] drafter logit scaling: output_multiplier={} final_logit_softcapping={}", s.mult, s.cap);
            } else {
                eprintln!("[mg-direct] drafter logit scaling: output_multiplier={} final_logit_softcapping=none (cap={})", s.mult, s.cap);
            }
            s
        }
        _ => super::spec::DraftLogitScale::default(),
    };
    let with_block = load.mode.has_block() || load.calib.is_some();
    let mut resident = ResidentModel::open_and_load_mode(
        &load.model_dir,
        &files,
        &load.kernels_dir,
        &load.h6,
        &load.spec,
        max_ctx_u32,
        with_block,
        load.drafter,
        load.calib.is_some(),
        draft_scale,
        load.fp8.as_ref(),
        load.steer.as_ref(),
        load.lbf16,
        load.no_cache,
        Tapping {
            plan,
            capture: load.capture.as_ref(),
            profile: load.nic.as_deref(),
            lease: Some(&lease),
        },
        vit_split.map_or(0, |s| s.iter().sum::<u64>()) + prefix_bytes + load.park.map_or(0, |p| p.bytes()),
        &live,
    )
    .map_err(|e| format!("Muse Glimmer Direct load: {e}"))?;
    let vision = vision.map(|early| Vision::load(&mut resident.session, &load.kernels_dir, &files.model, early, &live));
    let vision = match vision.transpose() {
        Ok(vision) => vision,
        Err(e) => return Err(load_failed(direct_refusal::settled(e, &mut resident.session), resident.close())),
    };
    let draft_host = match (files.drafters.first(), load.mode.has_drafter()) {
        (Some(store), true) => {
            live.set_phase("loading", "uploading DFlash2 drafter weights");
            match super::spec::upload_draft_weights(&mut resident.session, resident.hbm, &resident.layout, store) {
                Ok(host) => Some(host),
                Err(e) => return Err(load_failed(direct_refusal::settled(format!("Muse Glimmer DFlash2 load: {e}"), &mut resident.session), resident.close())),
            }
        }
        (None, true) => {
            return Err(load_failed("Muse Glimmer DFlash2 load: no assistant checkpoint directory".into(), resident.close()));
        }
        _ => None,
    };
    // (all of it is on the card or copied: a server would keep the whole checkpoint mapped as long as it serves)
    drop(files);

    let (state, areas) = (prompt::state(&resident.layout), [resident.hbm]);
    let made = match &load.store {
        Some((store, weights)) => {
            let key = prompt::key(&load.kernels_dir, &load.model_dir, load.draft_dir.as_deref(), weights, resident.layout.values8);
            state.disk(Some(store), &key, &areas, load.prefix)
        }
        None => Ok(None),
    };
    let mut kept = match made.and_then(|disk| state.open(&mut resident.session, &areas, load.prefix, load.park, disk, &|| lease.before_program())) {
        Ok(kept) => kept,
        Err(e) => {
            return Err(load_failed(direct_refusal::settled(format!("Muse Glimmer prompt reuse: {e}"), &mut resident.session), resident.close()));
        }
    };
    if let Err(e) = resident.bind_taps(&load.model_dir, Some(&lease)) {
        return Err(load_failed(direct_refusal::settled(format!("Muse Glimmer Direct taps: {e}"), &mut resident.session), resident.close()));
    }
    if let Err(e) = resident.bind_host_rows(load.capture.as_ref(), with_block, load.max_ctx) {
        return Err(load_failed(e.to_string(), resident.close_with(vision.into_iter().flat_map(Vision::all))));
    }
    let mut capture = match load.capture.map(crate::engine::insight::direct::decode_capture::Plan::open_shared).transpose() {
        Ok(capture) => capture,
        Err(e) => return Err(load_failed(e, resident.close_with(vision.into_iter().flat_map(Vision::all)))),
    };

    if let Some(group) = &load.group {
        if let Err(e) = super::rotate::join(&mut resident, group) {
            return Err(load_failed(direct_refusal::settled(format!("Muse Glimmer cards: {e}"), &mut resident.session), resident.close()));
        }
    }

    if let Err(e) = resident.fill_in_place(|| lease.before_program()) {
        return Err(load_failed(direct_refusal::settled(format!("Muse Glimmer long decode steps: {e}"), &mut resident.session), resident.close()));
    }

    // Publish the same totals that the proxy admitted before opening.
    let mem_report = layout_report(&resident.layout, load.prefix, load.park.as_ref(), tap_bytes, vit_split);
    if !mem_report.matches_plan(planned_total) || mem_report.totals() != planned.totals() {
        return Err(load_failed("resident Muse Glimmer memory plan changed during loading".into(), resident.close()));
    }
    mem_report.log_plan();
    mem_report.publish_live(&live);
    live.set_phase("idle", "ready");

    let publish = |kept: &Snapshots| {
        *load.prefix_stats.lock().unwrap_or_else(|e| e.into_inner()) = kept.stats();
    };
    publish(&kept);
    let ledger = mem_report.totals();
    if init.send((ledger, tapped_load)).is_err() {
        note_close(resident.close_with(vision.into_iter().flat_map(Vision::all)), &load.teardown);
        return Ok(());
    }

    let mut kept_images = KeptImages::default();
    loop {
        let may_save = !resident.steer_is_dirty();
        let idle = |stop: &mut dyn FnMut() -> bool| kept.idle(&mut resident.session, may_save, stop, &|| lease.before_program());
        let mut req = match crate::engine::direct_host::next_request(&rx, idle) {
            Ok(Some(req)) => req,
            Ok(None) => break,
            Err(e) => {
                end_owner(&load.teardown, format!("Muse Glimmer host prompt copies: {e}"));
                break;
            }
        };
        if let Err(e) = lease.before_program() {
            end_owner(&load.teardown, e.clone());
            let _ = req.reply.send(Err(e));
            break;
        }
        req.started = Instant::now();
        let prompt_len = req.prompt.len();
        let images = std::mem::take(&mut req.images);
        let had_images = !images.is_empty();
        if had_images {
            live.set_phase(
                "prefill",
                if load.vit.is_some() { "encoding images" } else { "encoding images (host)" },
            );
        }
        let encoded = encode_request_images(
            vision.as_ref(),
            &mut resident.session,
            &mut kept_images,
            images,
            &req.prompt,
            &load.spec,
            &req.stop,
        );
        let report = encoded.as_ref().ok().and_then(|(_, report)| report.clone());
        *load.vision_report.lock().unwrap_or_else(|e| e.into_inner()) = report;
        let embeds = match encoded {
            Ok((embeds, _)) => embeds,
            Err(Fail::Device(e)) => {
                let e = format!("Muse Glimmer vision: {e}");
                live.end_request_with("error");
                end_owner(&load.teardown, e.clone());
                let _ = req.reply.send(Err(e));
                break;
            }
            Err(Fail::Host(e) | Fail::Refused(e)) => {
                // nothing is in flight on the card, so the engine stays up
                if had_images {
                    live.set_phase("idle", "ready");
                }
                let _ = req.reply.send(Ok(Event::Rejected(format!("Muse Glimmer vision: {e}"))));
                continue;
            }
        };
        if !fits_context(prompt_len, req.max_new, resident.layout.context_tokens()) {
            let _ = req.reply.send(Ok(Event::Rejected(format!(
                "prompt + max_new exceeds {} context",
                resident.layout.context_tokens()
            ))));
            continue;
        }
        if let Some(cal) = &load.calib {
            let served = calibrate_request(&mut resident, &req, &embeds, &load.spec, cal, &live);
            live.end_request_with(if served.is_ok() { "done" } else { "error" });
            match served {
                Ok(report) => {
                    let _ = req.reply.send(Ok(Event::Done(Box::new(report))));
                    continue;
                }
                Err(e) => {
                    end_owner(&load.teardown, e.clone());
                    let _ = req.reply.send(Err(e));
                    break;
                }
            }
        }
        let stops = Stops {
            stop_on_eos: req.stop_on_eos,
            model: load.spec.eos_token_ids.clone(),
            extra: req.extra_eos_ids.clone(),
        };
        // Every request is announced to the taps, also one that asked for
        // no readout: the readers' per-request state starts over.
        if let Err(e) = resident.tap_begin(req.tap.clone(), prompt_len, req.init_steer_mode, req.init_steer_dose) {
            let e = format!("Direct taps: {e}");
            end_owner(&load.teardown, e.clone());
            let _ = req.reply.send(Err(e));
            break;
        }
        let told = req.reply.clone();
        live.profile_handle().set_launch_sink(Some(Box::new(move |ev| {
            let _ = told.send(Ok(Event::Launch(Launch::of(ev))));
        })));
        if let Some(relay) = resident.relay.as_ref().filter(|_| req.together.is_some()) {
            relay.asked();
        }
        let served = if let Some(capture) = capture.as_mut() {
            capture.begin(&req.prompt.iter().map(|&id| id as i32).collect::<Vec<_>>());
            serve_decode::<true>(&mut resident, &mut kept, &req, &embeds, &stops, &live, &lease, load.mode, draft_host.as_ref(), Some(capture))
        } else {
            serve_decode::<false>(&mut resident, &mut kept, &req, &embeds, &stops, &live, &lease, load.mode, draft_host.as_ref(), None)
        };
        if let Some(relay) = resident.relay.as_ref().filter(|_| req.together.is_some()) {
            relay.over();
        }
        live.profile_handle().set_launch_sink(None);
        publish(&kept);
        // The request's last records are handed over before it is answered.
        let served = match (served, resident.tap_end()) {
            (Ok(_), Err(e)) => Err(Fail::Device(format!("Direct taps: {e}"))),
            // (its launch is over)
            (Err(Fail::Device(e)), Ok(_)) if req.pick.unreadable() => Err(Fail::Refused(e)),
            (served, _) => served,
        };
        if let Some(capture) = capture.as_mut() {
            finish_capture(capture, &served);
        }
        match served {
            Ok(mut report) => {
                if report.stopped_by_cancel {
                    // (a reply may end behind a step whose scores nobody read)
                    kept.cancelled();
                    if report.generated_tokens.is_empty() {
                        kept.unscored();
                    }
                }
                if load.fp8.is_some() {
                    report.method = report.method.replace("BF16", "FP8-dense");
                } else if load.lbf16 {
                    report.method = report.method.replace("BF16", "LBF16");
                }
                live.end_request_with(if report.stopped_by_cancel {
                    "cancelled"
                } else {
                    "done"
                });
                let _ = req.reply.send(Ok(Event::Done(Box::new(report))));
            }
            Err(Fail::Refused(e)) => {
                // The caches stay as they are between two requests, and blocks read them in whole chunks.
                eprintln!("[gaudium] Muse Glimmer Direct: {e}");
                live.end_request_with("error");
                let failed = Failed::not_finite(kept.doubt());
                let _ = req.reply.send(Err(failed.to_string()));
                end_owner(&load.teardown, failed);
                break;
            }
            Err(Fail::Host(e)) => {
                // Every launch is synchronous: nothing is in flight and the
                // next request prefills from position 0. The engine stays up.
                kept.cancelled();
                live.end_request_with("error");
                let _ = req
                    .reply
                    .send(Ok(Event::Rejected(format!("Muse Glimmer DFusion: {e}"))));
            }
            Err(Fail::Device(e)) => {
                live.end_request_with("error");
                end_owner(&load.teardown, e.clone());
                let _ = req.reply.send(Err(e));
                break;
            }
        }
    }

    live.set_phase("closing", "releasing Muse Glimmer Direct");
    note_close(resident.close_with(vision.into_iter().flat_map(Vision::all)), &load.teardown);
    Ok(())
}

fn finish_capture<W: std::io::Write>(
    capture: &mut Capture<W>,
    served: &std::result::Result<GenReport, Fail>,
) {
    match served {
        Ok(_) | Err(Fail::Host(_)) => capture.end(),
        Err(Fail::Device(_) | Fail::Refused(_)) => capture.abort(),
    }
}

/// Notes a session that did not close, beside what a request may have left before it.
fn note_close(close: Result<(), impl std::fmt::Display>, teardown: &Teardown) {
    if let Err(e) = close {
        end_owner(teardown, format!("Direct Muse Glimmer close: {e}"));
    }
}

/// A request fits when it has a prompt and the prompt plus its reply budget stay within the
/// configured context.
// TODO(rusty-bends-overhaul): admit iff 0 < prompt and prompt + max_new <= context, with no
// overflow; context is the configured --max-ctx, not the rounded-up K/V allocation.
fn fits_context(prompt: usize, max_new: usize, context: u32) -> bool {
    prompt > 0 && prompt.checked_add(max_new).is_some_and(|n| n <= context as usize)
}

/// The drafter a load of `cfg` runs and its format: `--draft-fp8`, else the target's.
pub(crate) fn drafter_of(cfg: &EngineConfig, mode: Mode, fp8: bool) -> Drafter {
    Drafter::resolve(mode.has_drafter(), fp8, cfg.step.draft_fp8)
}

/// Whether a load of `cfg`, whose weights are FP8 or not (`fp8`), runs its drafter in FP8.
pub(crate) fn drafter_fp8(cfg: &EngineConfig, fp8: bool) -> bool {
    mode_of(cfg).is_ok_and(|(mode, _)| drafter_of(cfg, mode, fp8).fp8())
}

fn serving_bytes_mode(draft: Drafter, formats: impl Into<Formats>, max_ctx: u32) -> u64 {
    super::layout::ModelLayout::required_hbm_bytes_for_ctx(draft, formats, None, max_ctx) + SESSION_BYTES
}

/// HBM bytes a served Muse Glimmer Direct owner reserves (layout + session headroom)
/// without a drafter or taps, with BF16 weights at full 1M context.
pub fn serving_bytes() -> u64 {
    serving_bytes_mode(Drafter::Absent, Formats::BF16, MAX_CTX)
}

/// [`serving_bytes_for`] of several lanes, and what they have beside their context.
pub(crate) fn serving_lanes(cfg: &EngineConfig, profile: bool) -> Reply<(u64, crate::engine::direct_beside::Beside)> {
    let got = kept_config(cfg, profile)?;
    let (report, bytes) = super::batch::LaneLoad::of(&got, profile)?.report()?;
    Ok((bytes, crate::engine::direct_beside::Beside::of(cfg, &got, false, &[], &report)))
}

/// HBM bytes the owner `cfg` describes reserves: the DFlash2 assistant drafter
/// adds its weights, context K/V and scratch; a DFusion seed adds nothing; FP8 dense
/// weights halve the projections and add their FP8 activation buffers; LBF16 dense
/// weights save ~25% of dense weight HBM losslessly; the taps add their kept planes
/// and the readers' workspace. `profile`: whether the owner is given a staged NIC profile.
pub fn serving_bytes_for(cfg: &EngineConfig, profile: bool) -> Reply<u64> {
    let cfg = &kept_config(cfg, profile)?;
    let (mode, _) = mode_of(cfg)?;
    if cfg.lanes > 1 {
        return super::batch::LaneLoad::of(cfg, profile)?.bytes();
    }
    let formats = formats_of(cfg)?;
    let taps = tap_plan(cfg, profile)?;
    let steer_layer = steer_plan_of(cfg)?.map(|s| s.layer);
    Ok(plan_report_for_steer(
        drafter_of(cfg, mode, formats.fp8()),
        formats,
        taps.as_ref(),
        vision_tower(cfg)?.as_ref(),
        prompt::slots(cfg),
        park_for(cfg, profile)?.as_ref(),
        cfg.max_ctx.min(u64::from(MAX_CTX)) as u32,
        steer_layer,
    )?.1)
}

/// The cards that read the prompts of a one-lane load of `cfg` together, if there are several; refused
/// for what they cannot do yet. `tapped`: whether the load has readers.
fn group_of(cfg: &EngineConfig, tapped: bool) -> Reply<Option<Group>> {
    let group = Group::of_environment().map_err(|e| e.to_string())?;
    if let Some(group) = &group {
        let seed = matches!(mode_of(cfg)?.0, Mode::Seed);
        let not_yet = [(seed, "a DFusion seed"), (tapped, "readouts"), (cfg.steer_file.is_some(), "steering"), (cfg.fp8_calibrate, "a calibration")];
        group.check(&not_yet).map_err(|e| e.to_string())?;
    }
    Ok(group)
}

/// What a load of `cfg` is refused for before its memory is planned: what [`descriptor`] refuses, its
/// image encoder and its readers, decided by the functions the load itself decides them with. `profile`:
/// whether it is given a staged NIC profile.
pub(crate) fn admit_load(cfg: &EngineConfig, profile: bool) -> Reply<()> {
    let spec = descriptor(cfg)?;
    let capture = super::taps::capture_plan(Formats::of(&spec), cfg.lanes)?;
    if capture.is_some() && cfg.fp8_calibrate {
        return Err("--tap-capture requires a Muse Glimmer Direct generation load".into());
    }
    vision_tower(cfg)?;
    if cfg.lanes > 1 {
        // (it plans the readers of the lanes)
        super::batch::LaneLoad::of(cfg, profile)?;
    } else {
        Calibration::of(cfg, spec.fp8_weights)?;
        steer_plan_of(cfg)?;
        group_of(cfg, tap_plan(cfg, profile)?.is_some() || capture.is_some())?;
    }
    super::runtime::load_fp8_files(cfg, &spec).map(drop)
}

/// Load the engine `cfg` describes: plain (`cfg.spec` unset), with the block
/// verifier for a DFusion seed (`SpecMethod::DFusion`), or with the DFlash2
/// assistant drafter (`SpecMethod::DFlash2`).
/// `nic`: the staged NIC profile of the shared taps, when any are asked for.
pub fn load(cfg: &EngineConfig, h6: &Path, nic: Option<&Path>) -> Reply<Box<dyn GenEngine>> {
    Ok(Box::new(load_owner(cfg, h6, nic, None)?))
}

/// Load with the DFlash2 drafter (assistant checkpoint directory) enabled.
/// `cfg.spec` is unset or names the same directory with `SpecMethod::DFlash2`.
// TODO(rusty-bends-overhaul): spec acceptance must stay token-identical to K=0.
pub fn load_spec(
    cfg: &EngineConfig,
    h6: &Path,
    draft_dir: &Path,
    nic: Option<&Path>,
) -> Reply<Box<dyn GenEngine>> {
    load(&with_assistant(cfg, draft_dir)?, h6, nic)
}

/// `cfg` of a load with the DFlash2 drafter of the assistant checkpoint in `draft_dir`: its `spec` is
/// unset, or names the same directory with `SpecMethod::DFlash2`.
// TODO(rusty-bends-overhaul): a drafter directory named beside the configuration is the one the load runs, or it is refused.
pub(crate) fn with_assistant(cfg: &EngineConfig, draft_dir: &Path) -> Reply<EngineConfig> {
    if !draft_dir.is_dir() {
        return Err(format!(
            "DFlash2 drafter directory {} does not exist",
            draft_dir.display()
        ));
    }
    let mut cfg = cfg.clone();
    match mode_of(&cfg)? {
        (Mode::Plain, _) => {
            cfg.spec = Some(crate::engine::shared::spec::SpecConfig {
                method: SpecMethod::DFlash2 {
                    draft_model: draft_dir.to_path_buf(),
                },
                draft_k: vec![fusion::WIDTH],
            });
        }
        (Mode::Assistant, Some(dir)) if dir == draft_dir => {}
        (Mode::Assistant, _) => {
            return Err(
                "the DFlash2 drafter directory differs from the engine configuration".into(),
            );
        }
        (Mode::Seed, _) => {
            return Err("a DFusion seed engine loads no drafter checkpoint".into());
        }
    }
    Ok(cfg)
}

pub(super) fn load_owner(
    cfg: &EngineConfig,
    h6: &Path,
    nic: Option<&Path>,
    parent: Option<u32>,
) -> Reply<Engine> {
    crate::engine::direct_hbm::check_in_process_placement(cfg)?;
    let usable = crate::engine::direct_hbm::limit_for(cfg)?;
    let spec = descriptor(cfg)?;
    let capture = super::taps::capture_plan(Formats::of(&spec), cfg.lanes)?;
    if capture.is_some() && cfg.fp8_calibrate {
        return Err("--tap-capture requires a Muse Glimmer Direct generation load".into());
    }
    if cfg.lanes != 1 {
        return Err("the Direct Muse Glimmer owner serves one lane".into());
    }
    let cfg = &kept_config(cfg, nic.is_some())?;
    // Refuse a tap this load cannot run before a thread or the card is taken.
    let tapped = tap_plan(cfg, nic.is_some())?.is_some();
    let (mode, draft_dir) = mode_of(cfg)?;
    let drafter = drafter_of(cfg, mode, spec.fp8_weights);
    let kernels_dir = kernels_dir(&cfg.kernels_dir);
    let teardown = cfg.teardown_err.clone().unwrap_or_default();
    // A missing or foreign activation table fails here, before the card is opened.
    let fp8 = super::runtime::load_fp8_files(cfg, &spec)?;
    let calib = Calibration::of(cfg, spec.fp8_weights)?;
    let steer = steer_plan_of(cfg)?;
    let group = group_of(cfg, tapped || capture.is_some())?;
    if capture.is_some() {
        let bytes = serving_bytes_for(cfg, nic.is_some())?;
        if bytes > usable {
            return Err(crate::engine::direct_hbm::no_room(format!(
                "Muse Glimmer Direct with --tap-capture needs {bytes} bytes of HBM, {usable} are available"
            )));
        }
    }
    let steer_ctrl = steer.as_ref().map(|s| Arc::clone(&s.steering));
    let steer_meta = steer.clone();
    let (prefix_stats, vision_report) = (Told::default(), Told::default());
    let load = Load {
        model_dir: cfg.model_dir.clone(),
        kernels_dir,
        h6: h6.to_path_buf(),
        spec: spec.clone(),
        mode,
        draft_dir,
        drafter,
        vision: cfg.vision_max_patches > 0,
        vit: vision_tower(cfg)?,
        prefix: prompt::slots(cfg),
        park: park_for(cfg, nic.is_some())?,
        store: match &cfg.prompt_store {
            Some(store) => {
                crate::prompt_store::Store::check_dir(store)?;
                // LBF16 decompresses bit-exact BF16 weights and tiles N only (same K reduction and
                // BF16 KV layout), so BF16 and LBF16 intentionally share prompt-store files.
                Some((store.clone(), [direct_files::weights(cfg, spec.fp8_weights), format!("{drafter:?}")]))
            }
            None => None,
        },
        prefix_stats: prefix_stats.clone(),
        vision_report: vision_report.clone(),
        parent,
        teardown: teardown.clone(),
        max_ctx: cfg.max_ctx.min(u64::from(MAX_CTX)),
        probes: cfg.probes_file.clone(),
        nic: nic.map(Path::to_path_buf),
        capture,
        fp8,
        lbf16: spec.lbf16_weights,
        no_cache: cfg.no_cache,
        calib: calib.clone(),
        steer,
        group,
    };
    crate::signals::register_direct()?;
    let (tx, rx) = mpsc::sync_channel(0);
    let (init, started) = mpsc::sync_channel(1);
    let owner = crate::threads::spawn_os(
        thread::Builder::new().name("mg-direct".into()),
        move || owner_loop(load, init, rx),
    )
    .map_err(|e| e.to_string())?;
    let Ok((ledger, tapped)) = started.recv() else {
        drop(tx);
        return Err(match owner.join() {
            Ok(Err(e)) => e,
            Ok(Ok(())) => "Direct Muse Glimmer owner exited before loading".into(),
            Err(_) => {
                keep_closed(&teardown, "Direct Muse Glimmer owner panicked at load")
            }
        });
    };
    let vision_spec = image_spec(cfg, &spec);
    Ok(Engine {
        max_ctx: cfg.max_ctx.min(u64::from(MAX_CTX)),
        model: spec,
        mode,
        drafter,
        limits: ImageLimits::new("Muse Glimmer", cfg, vision_spec.as_ref()),
        vision_spec,
        pending_images: Vec::new(),
        ledger,
        prefix_stats,
        vision_report,
        tapped,
        steer: steer_ctrl,
        steer_plan: steer_meta,
        tx: Some(tx),
        owner: Some(owner),
        teardown,
        calib,
    })
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.owner.take() {
            owner_ended(h.join(), "Direct Muse Glimmer", &self.teardown);
        }
    }
}

/// How the owner's side of one request ended.
enum Pumped {
    Done(Box<GenReport>),
    /// The request failed; the engine is healthy.
    Rejected(String),
    /// The owner is gone or its device failed.
    Fatal(String),
}

/// Serve one request's events on the thread that issued it, until the owner
/// reports its end. Tokens and DFusion calls arrive in one ordered stream, so
/// `generated` always holds exactly the tokens a call refers to.
// TODO(rusty-bends-overhaul): every DFusion call sees all and only the tokens the
// verifier committed before it; a failed call cancels the request and fails it.
fn pump(
    events: &Receiver<Reply<Event>>,
    stop: &AtomicBool,
    track: bool,
    host: &mut dyn Host,
) -> Pumped {
    let mut generated: Vec<i32> = Vec::new();
    let mut host_err: Option<String> = None;
    let mut wait = Wait::default();
    loop {
        if host.cancelled() {
            stop.store(true, Ordering::Relaxed);
        }
        match wait.recv(events, Duration::from_millis(10)) {
            Ok(Ok(Event::Token(id))) => {
                if track {
                    generated.push(id);
                }
                // A failed pick's stand-in token never reaches the client.
                if host_err.is_none() {
                    host.token(id);
                }
            }
            Ok(Ok(Event::Fusion(call, answer))) => {
                let served = if host_err.is_some() {
                    Err("the DFusion host already failed this request".to_string())
                } else {
                    host.fusion(call, &generated)
                };
                match answer {
                    Some(tx) => {
                        let block = match served {
                            Ok(None) if call != Call::SeedChain => {
                                Err("the DFusion host returned no block".into())
                            }
                            result => result,
                        };
                        let _ = tx.send(block);
                    }
                    None => {
                        if let Err(e) = served {
                            // No answer channel: end the request at its next
                            // block boundary and fail it when the owner is done.
                            host_err.get_or_insert(format!("Muse Glimmer DFusion: {e}"));
                            stop.store(true, Ordering::Relaxed);
                        }
                    }
                }
            }
            Ok(Ok(Event::Tapped(rows))) => host.tapped(rows),
            Ok(Ok(Event::Launch(l))) if host_err.is_none() => host.launch(l),
            Ok(Ok(Event::Verifying(block))) if host_err.is_none() => host.verifying(&block),
            Ok(Ok(Event::SteerVerdict(verdict))) => host.steer_verdict(verdict),
            Ok(Ok(Event::Launch(_) | Event::Verifying(_))) => {}
            Ok(Ok(Event::Pick(row, pos, tx))) => {
                // A refused pick (a grammar with no way on, a lost link) fails
                // the request, not the engine: the owner gets a stand-in token
                // and stops at its next check.
                let picked = if host_err.is_some() {
                    Some(0)
                } else {
                    host.pick(row, pos).unwrap_or_else(|e| {
                        host_err.get_or_insert(format!("Muse Glimmer pick: {e}"));
                        stop.store(true, Ordering::Relaxed);
                        Some(0)
                    })
                };
                let _ = tx.send(picked);
                // Every later token of this request is picked here too.
                wait = Wait::new(true);
            }
            Ok(Ok(Event::Done(report))) => {
                return match host_err {
                    Some(e) => Pumped::Rejected(e),
                    None => Pumped::Done(report),
                };
            }
            Ok(Ok(Event::Rejected(e))) => return Pumped::Rejected(e),
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Ok(Err(e)) => return Pumped::Fatal(e),
            Err(_) => {
                return Pumped::Fatal("Direct Muse Glimmer owner exited during generation".into())
            }
        }
    }
}

/// The host of a request issued in this process: the request's own tap.
struct TapHost<'a> {
    tap: Option<&'a crate::dfusion::Tap>,
    cancel: Option<&'a AtomicBool>,
    on_token: &'a mut dyn FnMut(i32),
    /// The request's picker, for a request that reads its rows.
    picker: Option<(&'a GenParams, crate::engine::direct_batch_pick::Control)>,
    steer_ctx: Option<Arc<crate::steer::Steering>>,
    steer_req: Option<&'a crate::steer::Request>,
    steer_insight: Option<&'a InsightTap>,
}

impl Host for TapHost<'_> {
    fn steer_verdict(&mut self, verdict: direct_steer::AutoVerdict) {
        if let Some(st) = &self.steer_ctx {
            direct_steer::record_prompt_verdict(st, self.steer_req, self.steer_insight, verdict);
        } else if let Some(req) = self.steer_req {
            req.set_verdict(verdict.armed);
        }
    }
    fn token(&mut self, id: i32) {
        (self.on_token)(id)
    }
    fn cancelled(&mut self) -> bool {
        self.cancel.is_some_and(|c| c.load(Ordering::Relaxed))
    }
    fn fusion(&mut self, call: Call, generated: &[i32]) -> Reply<Option<[i32; BLOCK]>> {
        let tap = self
            .tap
            .ok_or("a DFusion call reached a request without a tap")?;
        fusion::serve_tap(tap, call, generated)
    }
    fn pick(&mut self, scores: Scores, pos: u32) -> Reply<Option<i32>> {
        let (p, control) = self
            .picker
            .as_mut()
            .ok_or("a row reached a request without a picker")?;
        match scores {
            Scores::List(list) => control.pick_list(p, &list, VOCAB, pos + 1, pos),
            Scores::Row(mut row) => control.pick_row(p, &mut row, pos + 1, pos).map(Some),
        }
    }
}

/// The owner's end of a request's picker: each row travels to the request's
/// thread in order, and its token comes back.
fn row_pick(reply: &SyncSender<Reply<Event>>) -> super::sample::RowPick {
    let reply = reply.clone();
    Arc::new(move |row, pos| {
        fn gone<E>(_: E) -> String {
            "the request's picker left".to_string()
        }
        let (tx, rx) = mpsc::sync_channel(1);
        reply.send(Ok(Event::Pick(row, pos, tx))).map_err(gone)?;
        let mut wait = Wait::new(true);
        loop {
            match wait.recv(&rx, Duration::from_secs(1)) {
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                token => return token.map_err(gone),
            }
        }
    })
}

impl Engine {
    pub(super) fn mode(&self) -> Mode {
        self.mode
    }

    /// Digest of the loaded steering patch (`None` when `--steer` is off).
    pub(super) fn steer_digest(&self) -> Option<[u64; 2]> {
        self.steer_plan.as_ref().map(|p| p.digest)
    }

    /// Whether the owner bound the shared taps at load.
    pub(super) fn tapped(&self) -> bool {
        self.tapped
    }

    /// Run one request. `pace` is the scalar part of the request's DFusion
    /// tap; `host` receives the tokens and answers the DFusion calls.
    /// `steer_dose`: live atomic dose cell (`low 32 = f32 bits`, bit 32 = `STEER_LIVE_OVERRIDE`)
    /// when driven by a worker link; `None` resolves from this engine's loaded `--steer` control.
    pub(super) fn generate_with(
        &mut self,
        prompt: &[i32],
        p: &GenParams,
        pace: Option<Pace>,
        steer_dose: Option<Arc<AtomicU64>>,
        steer_auto: Option<(Option<usize>, usize)>,
        host: &mut dyn Host,
    ) -> Reply<GenReport> {
        let images = std::mem::take(&mut self.pending_images);
        // TODO(rusty-bends-overhaul): every prompt and forced token indexes inside the
        // embedding table before it reaches the card.
        if prompt.is_empty() || prompt.iter().any(|&t| !fusion::token_ok(t)) {
            return Err(
                "Direct Muse Glimmer needs a nonempty prompt with in-vocab token IDs".into(),
            );
        }
        if p.force_tokens
            .as_ref()
            .is_some_and(|f| f.iter().any(|&t| !fusion::token_ok(t)))
        {
            return Err("Direct Muse Glimmer needs in-vocab forced token IDs".into());
        }
        let budget = crate::core::budget::SequenceBudget::admit(
            prompt.len() as u64,
            Some(p.max_new),
            self.max_ctx,
        )
        .map_err(|e| format!("Direct Muse Glimmer sequence budget: {e:?}"))?;
        if p.insight.is_some() && !self.tapped && self.steer.is_none() {
            return Err("this Muse Glimmer Direct engine loaded no taps".into());
        }
        let (steer_dose, steer_snap, steer_mode, steer_auto) = match steer_dose {
            Some(cell) if self.steer_plan.is_some() => {
                let (dose, mode, _) = direct_steer::unpack_dose_cell(cell.load(Ordering::Acquire));
                let mark = self.steer_plan.as_ref().and_then(|p| direct_steer::fixed_dose_mark(p, dose));
                (Some(cell), direct_steer::InitialDose { dose, mark }, mode, steer_auto)
            }
            Some(_) => (
                None,
                direct_steer::InitialDose { dose: 0.0, mark: None },
                direct_steer::WIRE_MODE_OFF,
                None,
            ),
            None => match &self.steer {
                Some(st) => {
                    let res = direct_steer::resolve_start(st, p.steer.as_ref(), prompt)?;
                    match res.start {
                        direct_steer::SteerStart::Fixed(d) => {
                            let cell = Arc::new(AtomicU64::new(direct_steer::pack_dose_cell(d, res.mode, false)));
                            let mark = self.steer_plan.as_ref().and_then(|p| direct_steer::fixed_dose_mark(p, d));
                            (Some(cell), direct_steer::InitialDose { dose: d, mark }, res.mode, None)
                        }
                        direct_steer::SteerStart::Auto { reading, verdict_row } => {
                            let cell = Arc::new(AtomicU64::new(direct_steer::pack_dose_cell(0.0, res.mode, false)));
                            (
                                Some(cell),
                                direct_steer::InitialDose { dose: 0.0, mark: None },
                                res.mode,
                                Some((reading, verdict_row)),
                            )
                        }
                    }
                }
                None if p.steer.is_some() => {
                    return Err("gaudium_steer: this Muse Glimmer Direct engine was started without --steer".into());
                }
                None => (
                    None,
                    direct_steer::InitialDose { dose: 0.0, mark: None },
                    direct_steer::WIRE_MODE_OFF,
                    None,
                ),
            },
        };
        let route = fusion::route(self.mode, p.non_speculative, p.force_tokens.is_some(), pace);
        fusion::check_width(route, p.spec_k, p.force_draft_k)?;
        let stop = Arc::new(AtomicBool::new(host.cancelled()));
        // A worker child's request arrives without the fields its parent picks with.
        let rows = super::sample::reads_rows(p) || host.picks_rows();
        let lists = host.picks_lists() || crate::engine::listed_pick::serves(p, VOCAB as u64);
        let (reply, events) = mpsc::sync_channel(1);
        let req = Request {
            images,
            prompt: prompt.iter().map(|&v| v as u32).collect(),
            max_new: budget.max_new() as usize,
            reuse: p.reuse(),
            stop_on_eos: p.stop_on_eos,
            extra_eos_ids: p.extra_eos_ids.clone(),
            lookup_extra_tokens: p.lookup_extra_tokens.clone(),
            force_tokens: p.force_tokens.clone(),
            route,
            pick: super::sample::Choice::new(p, rows.then(|| Picker { pick: row_pick(&reply), lists }))?,
            tap: p.insight.clone().filter(|_| self.tapped || self.steer.is_some()),
            shows: p.ghost.is_some(),
            steer_dose,
            init_steer_dose: steer_snap.dose,
            init_steer_mode: steer_mode,
            steer_mark: steer_snap.mark,
            steer_auto,
            together: p.together,
            stop: stop.clone(),
            started: Instant::now(),
            reply,
        };
        if self
            .tx
            .as_ref()
            .ok_or("closed Direct Muse Glimmer owner")?
            .send(req)
            .is_err()
        {
            self.tx.take();
            return Err("Direct Muse Glimmer owner unavailable".into());
        }
        let track = matches!(route, Route::Seed(_) | Route::Assistant(Some(_)));
        match pump(&events, &stop, track, host) {
            Pumped::Done(report) => Ok(*report),
            Pumped::Rejected(e) => Err(e),
            Pumped::Fatal(e) => {
                self.tx.take();
                Err(e)
            }
        }
    }
}

impl GenEngine for Engine {
    fn spec(&self) -> &ModelSpec {
        &self.model
    }
    fn fp8_calibration(&self) -> Option<ActCalibrator> {
        self.calib.as_ref().map(Calibration::measured)
    }
    fn spec_info(&self) -> Option<crate::engine::shared::spec::SpecInfo> {
        self.mode.info(self.drafter)
    }
    fn max_ctx(&self) -> u64 {
        self.max_ctx
    }
    fn prefix_stats(&self) -> Option<PrefixStats> {
        *self.prefix_stats.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn last_vision_report(&self) -> Option<VisionReport> {
        self.vision_report.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }
    fn is_poisoned(&self) -> bool {
        self.tx.is_none()
    }
    fn teardown_status(&self) -> Option<Teardown> {
        Some(self.teardown.clone())
    }
    fn vision_spec(&self) -> Option<&VisionSpec> {
        self.vision_spec.as_ref()
    }
    fn set_request_images(&mut self, images: Vec<PreparedImage>) -> Reply<()> {
        self.pending_images.clear();
        self.limits.validate(self.vision_spec.as_ref(), &images)?;
        self.pending_images = images;
        Ok(())
    }
    fn generate_cancellable(
        &mut self,
        prompt: &[i32],
        p: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Reply<GenReport> {
        let pace = p.dfusion.as_ref().map(Pace::of);
        let mut host = TapHost {
            tap: p.dfusion.as_ref(),
            cancel,
            on_token,
            picker: super::sample::reads_rows(p)
                .then(|| crate::engine::direct_batch_pick::Control::new(p, prompt.len()))
                .flatten()
                .map(|c| (p, c)),
            steer_ctx: self.steer.clone(),
            steer_req: p.steer.as_ref(),
            steer_insight: p.insight.as_ref(),
        };
        let mut report = self.generate_with(prompt, p, pace, None, None, &mut host)?;
        if let Some((_, control)) = host.picker {
            report.forks = control.forks;
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_host_rejection_leaves_the_next_request_in_the_capture() -> std::io::Result<()> {
        let mut bytes = Vec::new();
        {
            let mut capture = super::Capture::for_test(&mut bytes, "L51_out", 51)?;
            capture.begin(&[7]);
            super::finish_capture(&mut capture, &Err(super::Fail::Host("no token".into())));
            capture.begin(&[8]);
            super::finish_capture(&mut capture, &Ok(super::GenReport::default()));
        }
        // Each prompt (tag 1, one token) has an end record (tag 3, zero steps).
        let requests: Vec<_> = [1_u32, 1, 7, 3, 0, 1, 1, 8, 3, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert!(bytes.ends_with(&requests));
        Ok(())
    }

    #[test]
    fn a_request_is_admitted_against_the_configured_context_not_the_allocation() {
        use super::super::layout::ModelLayout;
        // 8,192 configured positions allocate one 16,384-key chunk.
        let bytes = ModelLayout::required_hbm_bytes_for_ctx(Drafter::Absent, WeightMode::Bf16, None, 8192);
        let l = ModelLayout::build_for_ctx(0x1001_6000_8000_0000, bytes, Drafter::Absent, WeightMode::Bf16, None, 8192).unwrap();
        assert_eq!((l.max_kv_tokens(), l.context_tokens()), (16_384, 8192));
        let ctx = l.context_tokens();
        assert!(super::fits_context(8000, 192, ctx));
        assert!(!super::fits_context(8000, 193, ctx));
        assert!(!super::fits_context(16_000, 1, ctx));
        assert!(!super::fits_context(0, 1, ctx));
        assert!(!super::fits_context(1, usize::MAX, ctx));
    }

    #[test]
    fn parked_prompts_are_whole_chunks_of_every_full_attention_cache_and_are_planned() {
        use super::super::layout::ModelLayout;
        let ctx = 131_072;
        let bytes = ModelLayout::required_hbm_bytes_for_ctx(Drafter::Absent, WeightMode::Bf16, None, ctx);
        let l = ModelLayout::build_for_ctx(PLAN_BASE, bytes, Drafter::Absent, WeightMode::Bf16, None, ctx).unwrap();
        let rows = prompt::state(&l).caches().unwrap();
        prompt::state(&l).check().unwrap();
        // 13 full-attention layers, K and V each: 2 heads of 128 BF16 values a row.
        assert_eq!(rows.caches.len(), 26);
        assert_eq!(rows.chunks * rows.chunk_rows, u64::from(l.max_kv_tokens()));
        assert_eq!(rows.chunk_bytes().unwrap(), (8 << 20, 512));
        let state = prompt::slots_bytes(&l, 1);
        let slot = 7 * 26 * (8 << 20) + state;
        // 100,000 rows asked: seven whole chunks a slot; two slots' bytes asked hold two.
        let ask = crate::prefix_park::Config { bytes: 2 * slot, rows: 100_000, copy: Default::default() };
        let plan = prompt::park(&l, 4, None, Some(&ask), 0, None).unwrap().unwrap();
        assert_eq!((plan.slots, plan.slot_rows(), plan.slot_bytes), (2, 7 * 16_384, slot));
        // A worker told the plan rebuilds the same one, and refuses one its layout cannot hold.
        let told = prompt::park(&l, 4, Some((plan.slots, plan.slot_rows())), None, 0, None).unwrap();
        assert_eq!(told.map(|p| (p.slots, p.slot_bytes, p.cap_tiles)), Some((2, slot, plan.cap_tiles)));
        assert!(prompt::park(&l, 4, Some((2, 100_000)), None, 0, None).is_err());
        assert!(prompt::park(&l, 4, Some((0, 0)), None, 0, None).unwrap().is_none());
        // A saved prompt has the same rows and state whatever the context.
        let short = ModelLayout::required_hbm_bytes_for_ctx(Drafter::Absent, WeightMode::Bf16, None, 32_768);
        let short = ModelLayout::build_for_ctx(PLAN_BASE, short, Drafter::Absent, WeightMode::Bf16, None, 32_768).unwrap();
        let layout = |l: &ModelLayout| prompt::state(l).contents().layout();
        assert_eq!(layout(&l), layout(&short));
        // A card too small for the asked arena beside the rest of the plan gets fewer slots.
        let fewer = prompt::park(&l, 4, None, Some(&ask), 1 << 30, Some((1 << 30) + slot + slot / 2));
        assert_eq!(fewer.unwrap().map(|p| p.slots), Some(1));
        // Not even one slot, in the size asked or beside the rest of the plan: the load goes on
        // without parking.
        let small = crate::prefix_park::Config { bytes: slot / 2, ..ask };
        assert!(prompt::park(&l, 4, None, Some(&small), 0, None).unwrap().is_none());
        assert!(prompt::park(&l, 4, None, Some(&ask), 1 << 30, Some((1 << 30) + slot / 2)).unwrap().is_none());
        // The HBM plan names the arena and counts it in the total.
        let (off, total_off) = plan_report_for(Drafter::Absent, WeightMode::Bf16, None, None, 4, None, ctx).unwrap();
        let (on, total_on) = plan_report_for(Drafter::Absent, WeightMode::Bf16, None, None, 4, Some(&plan), ctx).unwrap();
        assert_eq!((off.part_bytes(PARK_PART), on.part_bytes(PARK_PART)), (0, 2 * slot));
        assert_eq!(total_on - total_off, 2 * slot);
        assert_eq!(on.total_bytes() - off.total_bytes(), 2 * slot);
    }

    use super::super::DRAFT_K;
    use super::*;

    /// An owner thread that ends as `owner_loop` does behind a calibration read. What it leaves is what
    /// keeps a table from being written.
    #[test]
    fn a_failed_calibration_release_and_close_are_all_kept_once() {
        use crate::engine::direct_close::release_and_close;
        use crate::engine::fp8_graph::MeasuresScales;
        const READ: &str = "calibration read: \"L0_h\"\ncompletion timeout";
        const RELEASE: &str = "release of a program: lost";
        const DRAIN: &str = "D2H did not drain";
        for (read, release, close, left) in [
            (None, None, None, None),
            (None, Some(RELEASE), None, Some(format!("Direct Muse Glimmer close: {RELEASE}"))),
            (None, Some(RELEASE), Some(DRAIN), Some(format!("Direct Muse Glimmer close: {RELEASE}; then {DRAIN}"))),
            (Some(READ), None, None, Some(READ.to_owned())),
            (Some(READ), None, Some(DRAIN), Some(format!("{READ}; then Direct Muse Glimmer close: {DRAIN}"))),
            (Some(READ), Some(RELEASE), Some(DRAIN), Some(format!("{READ}; then Direct Muse Glimmer close: {RELEASE}; then {DRAIN}"))),
            // (a close that fails for the reason the read did tells it once)
            (Some(READ), None, Some(READ), Some(format!("Direct Muse Glimmer close: {READ}"))),
        ] {
            let teardown = Teardown::default();
            let (tx, rx) = mpsc::sync_channel::<Request>(0);
            let noted = teardown.clone();
            let owner = thread::spawn(move || {
                let req = rx.recv().unwrap();
                if let Some(read) = read {
                    end_owner(&noted, read);
                }
                req.reply.send(read.map_or_else(|| Ok(Event::Rejected("measured".into())), |e| Err(e.into()))).unwrap();
                let ends = |failure: Option<&'static str>| failure.map_or(Ok(()), Err);
                note_close(release_and_close([], (), [release, None], |_, p| ends(p), |_| ends(close)), &noted);
                Ok(())
            });
            let engine: Box<dyn GenEngine> = Box::new(Engine {
                max_ctx: 4096,
                model: ModelSpec::from_config_json(&crate::engine::muse_glimmer::tests::glimmer_15_config()).unwrap(),
                mode: Mode::Plain,
                drafter: Drafter::Absent,
                limits: ImageLimits::new("Muse Glimmer", &cfg(1, None), None),
                vision_spec: None,
                pending_images: vec![],
                ledger: [0; 5],
                prefix_stats: Default::default(),
                vision_report: Default::default(),
                tapped: false,
                steer: None,
                steer_plan: None,
                tx: Some(tx),
                owner: Some(owner),
                teardown: teardown.clone(),
                calib: None,
            });
            let mut load: Box<dyn MeasuresScales> = Box::new(engine);
            assert_eq!(load.measure(&[1, 2, 3], &AtomicBool::new(false)).err().as_deref(), read.or(Some("measured")));
            drop(load);
            assert_eq!(*teardown.lock().unwrap(), left);
        }
    }
    use crate::engine::shared::spec::SpecConfig;
    use fusion::Fusion;

    #[test]
    fn decode_metrics_count_only_delivered_tokens_after_prefill() {
        for (tokens, launches, speed, al) in [
            (0, 0, 0.0, 0.0),
            (1, 1, 0.0, 0.0),
            (3, 2, 20.0, 1.0),
            (6, 2, 50.0, 2.5),
        ] {
            let mut report = GenReport {
                generated_tokens: vec![1; tokens],
                launches,
                ..Default::default()
            };
            decode_times(&mut report, 100.0);
            assert_eq!(report.decode_tok_s, speed);
            assert_eq!(report.tokens_per_launch, al);
            assert!(report.ms_per_step.is_finite());
        }
    }

    #[test]
    fn direct_images_bound_grid_and_total_before_reading_pixels() {
        let vs = crate::vision::test_util::qwen38_vision_spec();
        let side = (vs.patch * vs.merge) as usize;
        let mut image = PreparedImage::sized((side, side), side, side, &vs);
        let mut c = cfg(1, None);
        c.max_ctx = 10;
        c.vision_max_patches = vs.merge * vs.merge;
        let one = ImageLimits::new("Muse Glimmer", &c, Some(&vs));
        assert_eq!(one.tokens, 1);
        assert!(one.validate(Some(&vs), &[image.clone()]).is_err());
        image.pixels.resize(image.n_patches() * image.row_len, 0);
        assert!(one.validate(None, &[image.clone()]).is_err());
        assert!(one.validate(Some(&vs), &[image.clone()]).is_ok());
        assert!(one
            .validate(Some(&vs), &[image.clone(), image.clone()])
            .is_err());
        c.vision_max_tokens = 2;
        let two = ImageLimits::new("Muse Glimmer", &c, Some(&vs));
        assert!(two
            .validate(Some(&vs), &[image.clone(), image.clone()])
            .is_ok());
        let wide = PreparedImage::sized((side, side), 2 * side, side, &vs);
        let mut left = 2;
        assert!(two.size(Some(&vs), &wide, &mut left).is_err());
        image.grid_w = usize::MAX;
        assert!(two.validate(Some(&vs), &[image]).is_err());
    }

    fn cfg(lanes: u64, spec: Option<SpecConfig>) -> EngineConfig {
        let mut cfg = EngineConfig::new(PathBuf::from("model"), PathBuf::from("kernels"));
        cfg.lanes = lanes;
        cfg.spec = spec;
        cfg
    }

    fn spec(method: SpecMethod, draft_k: &[u64]) -> Option<SpecConfig> {
        Some(SpecConfig {
            method,
            draft_k: draft_k.to_vec(),
        })
    }

    /// Of one lane and of several.
    #[test]
    fn a_load_reads_every_header_ahead_of_the_grant() {
        let test = concat!(module_path!(), "::a_load_reads_every_header_ahead_of_the_grant");
        crate::engine::direct_load::up_to_the_grant::damaged_headers_end_it(test, &crate::engine::muse_glimmer::tests::glimmer_15_config(), |dir| {
            let mut cfg = EngineConfig { model_dir: dir.into(), max_ctx: 65_536, prefix_slots: 0, ..cfg(1, None) };
            cfg.precision = WeightPrecision::Bf16;
            let one = load_owner(&cfg, Path::new("h6"), None, None).err().unwrap();
            // (several lanes ask for their tables in between, and this host has none)
            let two = super::super::batch::BatchLaneServer::load(&EngineConfig { lanes: 2, ..cfg }, Path::new("h6"), 2).err().unwrap();
            assert!(two == one || one.contains("no grant for the card") && two.contains("read H6"), "{one} / {two}");
            one
        });
    }

    #[test]
    fn spec_configurations_map_to_modes_or_refuse_cleanly() {
        assert_eq!(mode_of(&cfg(1, None)), Ok((Mode::Plain, None)));
        assert_eq!(mode_of(&cfg(8, None)), Ok((Mode::Plain, None)));
        assert_eq!(
            mode_of(&cfg(1, spec(SpecMethod::DFusion, &[15]))),
            Ok((Mode::Seed, None))
        );
        assert_eq!(
            mode_of(&cfg(1, spec(SpecMethod::DFusion, &[]))),
            Ok((Mode::Seed, None))
        );
        let dir = PathBuf::from("assistant");
        let dflash2 = || SpecMethod::DFlash2 {
            draft_model: dir.clone(),
        };
        assert_eq!(
            mode_of(&cfg(1, spec(dflash2(), &[15]))),
            Ok((Mode::Assistant, Some(dir.clone())))
        );
        assert_eq!(mode_of(&cfg(8, spec(dflash2(), &[15]))), Ok((Mode::Assistant, Some(dir.clone()))));
        // One width, a seed on one lane, and only the two wired proposal sources.
        for bad in [
            cfg(2, spec(SpecMethod::DFusion, &[15])),
            cfg(8, spec(dflash2(), &[7])),
            cfg(1, spec(SpecMethod::Assistant { draft_model: dir.clone() }, &[15])),
            cfg(1, spec(SpecMethod::DFusion, &[7])),
            cfg(1, spec(SpecMethod::DFusion, &[15, 7])),
            cfg(1, spec(dflash2(), &[16])),
            cfg(
                1,
                spec(
                    SpecMethod::LayerSkip {
                        schedule: String::new(),
                    },
                    &[15],
                ),
            ),
            cfg(
                1,
                spec(
                    SpecMethod::DSpine {
                        draft_model: dir.clone(),
                    },
                    &[15],
                ),
            ),
        ] {
            assert!(mode_of(&bad).is_err());
            assert!(descriptor(&bad).is_err());
            assert!(serving_bytes_for(&bad, false).is_err());
        }
    }

    #[test]
    fn serving_bytes_and_plans_account_for_the_drafter_only() {
        let mut base_cfg = cfg(1, None);
        base_cfg.max_ctx = u64::from(MAX_CTX);
        let plain = serving_bytes();
        assert_eq!(serving_bytes_for(&base_cfg, false), Ok(plain));
        // Context-sized KV saves ~9.75 GiB at 262K compared to full 1M context.
        let mut ctx256k = cfg(1, None);
        ctx256k.max_ctx = 262_144;
        let bytes_256k = serving_bytes_for(&ctx256k, false).unwrap();
        assert!(bytes_256k + (9 << 30) < plain, "{bytes_256k} vs {plain}");
        // A seed reuses the block scratch every layout already holds.
        let mut seed_cfg = cfg(1, spec(SpecMethod::DFusion, &[15]));
        seed_cfg.max_ctx = u64::from(MAX_CTX);
        assert_eq!(serving_bytes_for(&seed_cfg, false), Ok(plain));
        let mut draft_cfg = cfg(
            1,
            spec(
                SpecMethod::DFlash2 {
                    draft_model: PathBuf::from("assistant"),
                },
                &[15],
            ),
        );
        draft_cfg.max_ctx = u64::from(MAX_CTX);
        let with_draft = serving_bytes_for(&draft_cfg, false).unwrap();
        assert!(with_draft > plain + (4 << 30), "{with_draft} vs {plain}");
        assert!(with_draft < 96 << 30);
        for draft in [false, true] {
            for wmode in [WeightMode::Bf16, WeightMode::Fp8, WeightMode::Lbf16] {
                let drafter = Drafter::resolve(draft, wmode.is_fp8(), None);
                let (report, total) = plan_report_for(drafter, wmode, None, None, 0, None, MAX_CTX).unwrap();
                assert_eq!(report.total_bytes(), total);
                assert_eq!(total, serving_bytes_mode(drafter, wmode, MAX_CTX));
                let [_, _, _, scratch, reserve] = report.totals();
                assert!(scratch > 0 && reserve >= SESSION_BYTES);
            }
        }
        let (plain_plan, _) = plan_report_for(Drafter::Absent, WeightMode::Bf16, None, None, 0, None, MAX_CTX).unwrap();
        let (draft_plan, _) = plan_report_for(Drafter::Bf16, WeightMode::Bf16, None, None, 0, None, MAX_CTX).unwrap();
        assert!(draft_plan.total_bytes() > plain_plan.total_bytes() + (4 << 30));
        // FP8 dense projections free about 23 GiB (25 GB) of HBM; LBF16 frees ~10.9 GiB losslessly.
        let mut c = cfg(1, None);
        c.max_ctx = u64::from(MAX_CTX);
        c.precision = WeightPrecision::Fp8;
        let fp8 = serving_bytes_for(&c, false).unwrap();
        assert!(fp8 + (23 << 30) < plain, "{fp8} vs {plain}");
        c.precision = WeightPrecision::Lbf16;
        let lbf16 = serving_bytes_for(&c, false).unwrap();
        assert!(lbf16 + (10 << 30) + (800 << 20) < plain && lbf16 > fp8, "{lbf16} vs {plain} / {fp8}");
    }

    // A context the card can hold loads whatever prompt reuse was asked for beside it.
    #[test]
    fn kept_positions_and_parking_give_way_to_the_context() {
        let mut c = cfg(1, spec(SpecMethod::DFlash2 { draft_model: PathBuf::from("assistant") }, &[15]));
        c.max_ctx = u64::from(MAX_CTX);
        c.prefix_slots = 8;
        let plan = |n| plan_report_for(Drafter::Bf16, WeightMode::Bf16, None, None, n, None, MAX_CTX).unwrap().1;
        let kept = |c: &EngineConfig, card| kept_beside(c, false, || card).unwrap().prefix_slots;
        for (card, n) in [(plan(8), 8), (plan(8) - 1, 7), (plan(3), 3), (plan(1) - 1, 0), (plan(0), 0)] {
            assert_eq!(kept(&c, Some(card)), n, "{card}");
        }
        assert_eq!(kept(&c, None), 8, "an unknown card");
        // a load that saves prompts keeps a position for them, where it has room for one
        c.prefix_slots = 0;
        assert_eq!(kept(&c, Some(plan(1))), 0);
        c.prompt_store = crate::prompt_store::from_frame(("/prompts".into(), 0, 1 << 30, 0));
        assert_eq!((kept(&c, Some(plan(1))), kept(&c, Some(plan(1) - 1))), (1, 0));
        c.prompt_store = None;
        // the full context leaves the measured card room for every position a table can hold, and
        // parking takes no more than what is left
        c.prefix_slots = crate::engine::direct_prefix::MAX_SLOTS;
        c.park = Some(crate::prefix_park::Config { bytes: 64 << 30, rows: 16_384, copy: Default::default() });
        assert_eq!(kept_config(&c, false).unwrap().prefix_slots, c.prefix_slots);
        let card = crate::engine::direct_hbm::limit().unwrap();
        let parked = park_for(&c, false).unwrap().unwrap().bytes();
        let all = serving_bytes_for(&c, false).unwrap();
        assert_eq!(all, plan(c.prefix_slots) + parked);
        assert!(all <= card && parked < 64 << 30, "{all} of {card}");
        // a worker keeps what it was told
        c.park_told = Some((0, 0));
        assert_eq!(kept(&c, Some(0)), c.prefix_slots);
    }

    // Lanes keep positions as one lane does, beside the context they were asked for.
    #[test]
    fn the_kept_positions_of_lanes_give_way_to_their_context() {
        for precision in [WeightPrecision::Bf16, WeightPrecision::Fp8] {
            let fp8 = matches!(precision, WeightPrecision::Fp8);
            let c = EngineConfig { max_ctx: 131_072, prefix_slots: 8, precision, ..cfg(2, None) };
            let plan = |n| super::super::batch::serving_bytes_batch_mode(2, 131_072, fp8, crate::engine::direct_lanes::LaneKeep { slots: n, ..Default::default() }).unwrap();
            for (card, n) in [(plan(8), 8), (plan(8) - 1, 7), (plan(1), 1), (plan(1) - 1, 0), (plan(0), 0)] {
                let kept = kept_beside(&c, false, || Some(card)).unwrap();
                assert_eq!((kept.max_ctx, kept.prefix_slots), (131_072, n), "{card}");
            }
            let refused = kept_beside(&c, false, || Some(plan(0) - 1)).unwrap_err();
            assert!(refused.contains("the largest context that fits is 114688 positions a lane"), "{refused}");
            assert_eq!(kept_beside(&EngineConfig { prefix_slots: 0, ..c.clone() }, false, || None).unwrap().prefix_slots, 0);
            // the admitted bytes are those of the plan, and a worker keeps what it was told
            assert_eq!(serving_bytes_for(&c, false).unwrap(), plan(8));
            let told = EngineConfig { park_told: Some((0, 0)), ..c.clone() };
            assert_eq!(kept_beside(&told, false, || Some(0)).unwrap().prefix_slots, 8);
        }
        // lanes that read their prompts row by row go on from nothing
        let single = EngineConfig { max_ctx: 4096, prefix_slots: 8, ..cfg(32, None) };
        assert_eq!(kept_beside(&single, false, || None).unwrap().prefix_slots, 0);
    }

    // What `--kv-cache` asks for is what the load plans, what its worker is told and plans, and what the
    // server shows. A choice this engine does not run is refused before a card is asked for.
    #[test]
    fn the_values_asked_for_are_planned_told_and_shown() {
        use super::super::layout::ModelLayout;
        use crate::core::kv_cache::{of_word, parse_kv_cache};
        let dir = std::env::temp_dir().join(format!("gaudium-mg-values-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), crate::engine::muse_glimmer::tests::glimmer_15_config()).unwrap();
        let mut sizes = Vec::new();
        // (32 lanes of 4,096 positions attend in one shot, over BF16 values with any weights)
        for ((lanes, ctx), fp8) in [(1, 65_536), (2, 65_536), (32, 4096)].into_iter().flat_map(|l| [(l, false), (l, true)]) {
            let paged = lanes < 32;
            for (word, want) in [(None, Some(fp8 && paged)), (Some("bf16"), Some(false)), (Some("bf16-fp8"), (fp8 && paged).then_some(true)), (Some("fp8"), None), (Some("k8v4"), None)] {
                let what = format!("{lanes} x {ctx}, FP8 weights {fp8}, {word:?}");
                let mut c = EngineConfig { model_dir: dir.clone(), max_ctx: ctx, prefix_slots: 0, ..cfg(lanes, None) };
                c.precision = if fp8 { WeightPrecision::Fp8 } else { WeightPrecision::Bf16 };
                if let Some(word) = word {
                    (c.kv_dtype, c.kv_fp8_values) = parse_kv_cache(word).unwrap();
                }
                let Some(want) = want else {
                    assert!(descriptor(&c).unwrap_err().contains("bf16-fp8"), "{what}");
                    continue;
                };
                let of = |c: &EngineConfig| {
                    let (spec, formats) = (descriptor(c).unwrap(), formats_of(c).unwrap());
                    assert_eq!(formats, Formats::of(&spec), "{what}");
                    let planned = if c.lanes > 1 {
                        super::super::batch::LaneLoad::of(c, false).unwrap().plans_values8()
                    } else {
                        let bytes = ModelLayout::required_hbm_bytes_for_ctx(Drafter::Absent, formats, None, ctx as u32);
                        ModelLayout::build_for_ctx(PLAN_BASE, bytes, Drafter::Absent, formats, None, ctx as u32).unwrap().values8
                    };
                    assert_eq!((planned, crate::engine::fp8_values(&spec)), (want, want), "{what}");
                    (spec, serving_bytes_for(c, false).unwrap())
                };
                let (spec, bytes) = of(&c);
                let mut registered = ModelSpec { bf16_values: want, ..spec.clone() };
                crate::engine::settle_values(&mut registered, || c.clone());
                assert_eq!(crate::engine::planned_fp8_values(registered, c.kv_fp8_values), want, "{what}");
                assert_eq!(batch_formats_of(&c).unwrap(), Formats::of(&spec), "{what}");
                let mut worker = c.clone();
                (worker.kv_dtype, worker.kv_fp8_values) = of_word(crate::engine::kv_word(&spec).into()).unwrap();
                assert_eq!((worker.kv_fp8_values, of(&worker).1), (Some(want), bytes), "{what}");
                sizes.push((lanes, fp8, want, bytes));
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
        // one lane of a batch owner without pages (GAUDIUM_MG_LANE_PAGES=0)
        let one_shot = |asked| settled(Formats::resolve(WeightMode::Fp8, asked), asked, Some(super::super::batch::lane_context_with(1, 4096, false).unwrap()));
        assert_eq!([one_shot(None), one_shot(Some(false))].map(|f| f.unwrap().values8), [false; 2]);
        assert!(one_shot(Some(true)).unwrap_err().contains("bf16-fp8"));
        // BF16 values take their room in the plan
        let size = |lanes, values| sizes.iter().find(|s| (s.0, s.1, s.2) == (lanes, true, values)).unwrap().3;
        for lanes in [1, 2] {
            assert!(size(lanes, false) > size(lanes, true) + (200 << 20), "{lanes} lanes: {sizes:?}");
        }
    }

    // A published FP8 file loads in FP8 when nothing else is asked for, also in BF16, and never without the
    // scales of its matrices.
    #[test]
    fn an_fp8_checkpoint_runs_fp8_or_bf16_and_needs_its_scales() {
        let dir = std::env::temp_dir().join(format!("gaudium-mg-fp8-file-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = crate::engine::muse_glimmer::tests::glimmer_15_config();
        let quantized = r#"{ "quantization_config": {"quant_method": "compressed-tensors", "format": "float-quantized"},"#;
        let config = format!("{quantized}{}", config.trim_start().strip_prefix('{').unwrap());
        std::fs::write(dir.join("config.json"), config).unwrap();
        // a file of the right header, whose weights are a hole
        let write = |scales: bool| {
            use std::io::Write;
            let (mut header, mut at) = (String::new(), 0u64);
            let mut add = |name: String, dtype: &str, [n, k]: [u64; 2], bytes: u64| {
                let comma = if header.is_empty() { "" } else { "," };
                header.push_str(&format!(r#"{comma}"{name}":{{"dtype":"{dtype}","shape":[{n},{k}],"data_offsets":[{at},{}]}}"#, at + bytes));
                at += bytes;
            };
            let (h, q, kv, inter) = (6656u64, 32 * 128, 2 * 128, 19_968);
            for l in 0..52 {
                for (name, n, k) in [("self_attn.q_proj", q, h), ("self_attn.k_proj", kv, h), ("self_attn.v_proj", kv, h), ("self_attn.gate_proj", q, h), ("self_attn.o_proj", h, q), ("mlp.gate_proj", inter, h), ("mlp.up_proj", inter, h), ("mlp.down_proj", h, inter)] {
                    let name = format!("model.language_model.layers.{l}.{name}.weight");
                    let blocks = [n.div_ceil(128), k.div_ceil(128)];
                    if scales || l < 51 {
                        add(format!("{name}_scale"), "BF16", blocks, 2 * blocks[0] * blocks[1]);
                    }
                    add(name, "F8_E4M3", [n, k], n * k);
                }
            }
            let header = format!("{{{header}}}");
            let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
            f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(header.as_bytes()).unwrap();
            f.set_len(8 + header.len() as u64 + at).unwrap();
        };
        let of = |precision| EngineConfig { model_dir: dir.clone(), max_ctx: 65_536, prefix_slots: 0, precision, ..cfg(1, None) };
        write(true);
        for (asked, fp8) in [(WeightPrecision::Auto, true), (WeightPrecision::Fp8, true), (WeightPrecision::Bf16, false)] {
            let c = of(asked);
            assert_eq!(descriptor(&c).unwrap().fp8_weights, fp8, "{asked:?}");
            assert_eq!(formats_of(&c).unwrap(), Formats::of(&descriptor(&c).unwrap()), "{asked:?}");
        }
        // its scales are measured in BF16
        assert!(!descriptor(&EngineConfig { fp8_calibrate: true, ..of(WeightPrecision::Auto) }).unwrap().fp8_weights);
        assert!(descriptor(&of(WeightPrecision::Lbf16)).unwrap_err().contains("lbf16"));
        write(false);
        assert!(descriptor(&of(WeightPrecision::Auto)).unwrap_err().contains("has no"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // LBF16 weights are BF16 ones in fewer bytes: they go with BF16 values, and no choice of the values makes
    // them FP8 or plain ones on the way to the plan, the worker and what is shown.
    #[test]
    fn lbf16_weights_and_the_values_are_chosen_apart() {
        use crate::core::kv_cache::{of_word, parse_kv_cache};
        let dir = std::env::temp_dir().join(format!("gaudium-mg-lbf16-values-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), crate::engine::muse_glimmer::tests::glimmer_15_config()).unwrap();
        let of = |precision, word: Option<&str>| {
            let mut c = EngineConfig { model_dir: dir.clone(), max_ctx: 65_536, prefix_slots: 0, precision, ..cfg(1, None) };
            if let Some(word) = word {
                (c.kv_dtype, c.kv_fp8_values) = parse_kv_cache(word).unwrap();
            }
            c
        };
        let plain = serving_bytes_for(&of(WeightPrecision::Bf16, None), false).unwrap();
        for word in [None, Some("bf16")] {
            let mut c = of(WeightPrecision::Lbf16, word);
            for side in ["parent", "worker"] {
                let spec = descriptor(&c).unwrap();
                assert_eq!(Formats::of(&spec), Formats { weights: WeightMode::Lbf16, values8: false }, "{side}, {word:?}");
                assert_eq!((formats_of(&c).unwrap(), spec.lbf16_weights, spec.fp8_weights), (Formats::of(&spec), true, false), "{side}, {word:?}");
                assert!(serving_bytes_for(&c, false).unwrap() + (10 << 30) < plain, "{side}, {word:?}");
                let mut registered = ModelSpec { bf16_values: false, ..spec.clone() };
                crate::engine::settle_values(&mut registered, || c.clone());
                assert!(!crate::engine::planned_fp8_values(registered, c.kv_fp8_values));
                (c.kv_dtype, c.kv_fp8_values) = of_word(crate::engine::kv_word(&spec).into()).unwrap();
            }
        }
        for word in ["bf16-fp8", "fp8", "k8v4"] {
            assert!(descriptor(&of(WeightPrecision::Lbf16, Some(word))).unwrap_err().contains("bf16-fp8"), "{word}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // The drafter follows the target's format unless one was asked for, and
    // the plan is sized for the format that will be loaded.
    #[test]
    fn the_drafter_format_is_chosen_apart_from_the_targets() {
        assert_eq!(Drafter::resolve(true, true, None), Drafter::Fp8);
        assert_eq!(Drafter::resolve(true, false, None), Drafter::Bf16);
        assert_eq!(Drafter::resolve(true, true, Some(false)), Drafter::Bf16);
        assert_eq!(Drafter::resolve(true, false, Some(true)), Drafter::Fp8);
        for asked in [None, Some(false), Some(true)] {
            assert_eq!(Drafter::resolve(false, true, asked), Drafter::Absent);
        }
        let mut c = cfg(1, spec(SpecMethod::DFlash2 { draft_model: PathBuf::from("assistant") }, &[15]));
        c.max_ctx = 131_072;
        for precision in [WeightPrecision::Bf16, WeightPrecision::Fp8] {
            c.precision = precision;
            let bytes = |asked| {
                let mut c = c.clone();
                c.step.draft_fp8 = asked;
                serving_bytes_for(&c, false).unwrap()
            };
            let (bf16, fp8) = (bytes(Some(false)), bytes(Some(true)));
            assert!(fp8 < bf16, "{fp8} vs {bf16}");
            let default = if matches!(c.precision, WeightPrecision::Fp8) { fp8 } else { bf16 };
            assert_eq!(bytes(None), default);
        }
    }

    #[test]
    fn fp8_weights_are_refused_where_they_are_not_wired() {
        let mut c = cfg(1, None);
        c.precision = WeightPrecision::HybridMoeFp8;
        assert!(descriptor(&c).is_err());
        let mut c = cfg(2, None);
        c.max_ctx = 4096;
        c.precision = WeightPrecision::Fp8;
        // Batched FP8 is wired and accounted in serving_bytes_for (saves >23 GiB vs BF16).
        let fp8_batch = serving_bytes_for(&c, false).unwrap();
        let bf16_batch = super::super::batch::serving_bytes_batch(2, 4096).unwrap();
        assert!(fp8_batch + (23 << 30) < bf16_batch, "{fp8_batch} vs {bf16_batch}");
        c.fp8_calibrate = true;
        assert!(descriptor(&c).unwrap_err().contains("calibration"));
        let mut c = cfg(1, None);
        c.precision = WeightPrecision::Fp8;
        c.fp8_calibrate = true;
        assert!(descriptor(&c).unwrap_err().contains("calibration"));
        // LBF16 refuses batched lanes, FP8 calibration, and FP8 activation scales before opening a card.
        let mut c = cfg(2, None);
        c.max_ctx = 4096;
        c.precision = WeightPrecision::Lbf16;
        assert!(descriptor(&c).unwrap_err().contains("1 lane"));
        assert!(serving_bytes_for(&c, false).unwrap_err().contains("1 lane"));
        let mut c = cfg(1, None);
        c.precision = WeightPrecision::Lbf16;
        c.fp8_calibrate = true;
        assert!(descriptor(&c).unwrap_err().contains("lbf16"));
        let mut c = cfg(1, None);
        c.precision = WeightPrecision::Lbf16;
        c.fp8_act = Some(PathBuf::from("scales.txt"));
        assert!(descriptor(&c).unwrap_err().contains("--fp8-act"));
    }

    // The taps add their kept planes and the readers' workspace, itemised,
    // and nothing else moves: the plan a parent admits is the child's.
    #[test]
    fn tapped_plans_itemise_the_kept_planes_and_the_reader_workspace() {
        let model = super::super::taps::model;
        for (draft, wmode) in [
            (false, WeightMode::Bf16),
            (true, WeightMode::Bf16),
            (false, WeightMode::Fp8),
            (true, WeightMode::Fp8),
            (false, WeightMode::Lbf16),
            (true, WeightMode::Lbf16),
        ] {
            let draft = Drafter::resolve(draft, wmode.is_fp8(), None);
            let (plain, plain_total) = plan_report_for(draft, wmode, None, None, 0, None, 262_144).unwrap();
            for (radar, hidden) in [(true, true), (true, false), (false, true), (false, false)] {
                let plan = DirectPlan::planned(model(), 262_144, radar, hidden, true).unwrap();
                let (report, total) = plan_report_for(draft, wmode, Some(&plan), None, 0, None, 262_144).unwrap();
                assert!(report.matches_plan(total));
                let work = super::super::taps::workspace_bytes(Some(&plan)).unwrap();
                assert_eq!(plan.workspace_hbm_bytes() == 0, !radar && !hidden);
                assert!(plan.cells_hbm_bytes() > 0 && work == plan.hbm_bytes().next_multiple_of(4096));
                let kept = total - plain_total - work;
                // 52 block planes of 16 rows, and the two query blocks.
                let planes = 52 * 16 * 2 * u64::from(HIDDEN);
                assert!(kept >= planes && kept < planes + (1 << 20), "{kept}");
                assert_eq!(report.totals()[..3], plain.totals()[..3]);
            }
        }
    }

    #[test]
    fn method_labels_name_the_proposal_source() {
        let active = Pace {
            stride: 0,
            active: true,
            limit: 0,
        };
        let capture = Pace {
            stride: 8,
            active: false,
            limit: 0,
        };
        assert!(block_method(Source::Seed, Some(active))
            .1
            .contains("DFusion seed"));
        assert_eq!(
            block_method(Source::Assistant, None),
            block_method(Source::Assistant, Some(capture))
        );
        assert!(block_method(Source::Assistant, Some(active))
            .1
            .contains("DFlash2 + DFusion"));
        assert!(block_method(Source::Assistant, None)
            .1
            .ends_with("DFlash2 (block 16)"));
    }

    struct Script {
        tokens: Vec<i32>,
        calls: Vec<(Call, Vec<i32>)>,
        cancel_after: Option<usize>,
        fail_on: Option<Call>,
        skip: bool,
    }

    impl Host for Script {
        fn token(&mut self, id: i32) {
            self.tokens.push(id)
        }
        fn cancelled(&mut self) -> bool {
            self.cancel_after.is_some_and(|n| self.tokens.len() >= n)
        }
        fn fusion(&mut self, call: Call, generated: &[i32]) -> Reply<Option<[i32; BLOCK]>> {
            self.calls.push((call, generated.to_vec()));
            if self.fail_on == Some(call) {
                return Err("scripted failure".into());
            }
            if self.skip {
                return Ok(None);
            }
            Ok(match call {
                Call::SeedChain => Some([*generated.last().unwrap(); BLOCK]),
                Call::Propose { ids, .. } => Some(ids),
                _ => None,
            })
        }
    }

    fn script() -> Script {
        Script {
            tokens: Vec::new(),
            calls: Vec::new(),
            cancel_after: None,
            fail_on: None,
            skip: false,
        }
    }

    #[test]
    fn the_pump_orders_tokens_before_the_calls_that_refer_to_them() {
        let (reply, events) = mpsc::sync_channel::<Reply<Event>>(1);
        let stop = Arc::new(AtomicBool::new(false));
        let owner = thread::spawn(move || {
            let mut wire = Wire { reply: &reply, shows: false };
            reply.send(Ok(Event::Token(5))).unwrap();
            assert_eq!(wire.call(Call::Anchor), Ok(None));
            let mut ids = [9; BLOCK];
            ids[0] = 5;
            assert_eq!(wire.call(Call::Propose { ids, step: 0 }), Ok(Some(ids)));
            for t in [9, 9, 4] {
                reply.send(Ok(Event::Token(t))).unwrap();
            }
            let commit = Call::Committed {
                emitted: 3,
                drafted: DRAFT_K,
                accepted: 2,
            };
            assert_eq!(wire.call(commit), Ok(None));
            assert_eq!(wire.call(Call::SeedChain), Ok(Some([4; BLOCK])));
            reply.send(Ok(Event::Done(Box::default()))).unwrap();
        });
        let mut host = script();
        assert!(matches!(
            pump(&events, &stop, true, &mut host),
            Pumped::Done(_)
        ));
        owner.join().unwrap();
        assert_eq!(host.tokens, [5, 9, 9, 4]);
        let seen: Vec<&[i32]> = host.calls.iter().map(|(_, g)| g.as_slice()).collect();
        assert_eq!(seen, [&[5][..], &[5], &[5, 9, 9, 4], &[5, 9, 9, 4]]);
        assert!(!stop.load(Ordering::Relaxed));
    }

    /// The owner hands each row to the request's own picker on the request's
    /// thread; a refused pick fails the request, never streams its stand-in
    /// token, and leaves the engine up.
    #[test]
    fn rows_reach_the_requests_picker_and_a_refused_pick_fails_only_the_request() {
        use crate::sampler_penalty::{Bias, Penalties, TokenMask};
        let p = GenParams {
            penalties: Penalties {
                bias: TokenMask::new(vec![(3, Bias::Ban)]),
                ..Penalties::for_vocab(VOCAB as u64)
            },
            ..Default::default()
        };
        let (reply, events) = mpsc::sync_channel::<Reply<Event>>(1);
        let stop = Arc::new(AtomicBool::new(false));
        let owner_stop = Arc::clone(&stop);
        let owner = thread::spawn(move || {
            let pick = row_pick(&reply);
            let mut row = vec![0u16; VOCAB];
            row[3] = 0x4080; // 4.0, banned
            row[7] = 0x4000; // 2.0
            let of = |row: &[u16]| Scores::Row(row.to_vec());
            // the list of the same row gives the same token, and one that does not decide leaves it to the row
            let list = |row: &[u16]| Scores::List(crate::engine::direct_row_list::list_of(&[row, &vec![0xC47A; VOCAB.next_multiple_of(128) - VOCAB]].concat()));
            assert_eq!(pick(list(&row), 8), Ok(Some(7)));
            row[7] = 0;
            assert_eq!(pick(list(&row), 9), Ok(None));
            row[7] = 0x4000;
            assert_eq!(pick(of(&row), 9), Ok(Some(7)));
            reply.send(Ok(Event::Token(7))).unwrap();
            assert!(!owner_stop.load(Ordering::Relaxed));
            row[5] = 0x7fc0; // NaN: the picker refuses the row
            assert_eq!((pick(list(&row), 10), pick(of(&row), 10)), (Ok(None), Ok(Some(0))));
            assert!(owner_stop.load(Ordering::Relaxed));
            reply.send(Ok(Event::Token(0))).unwrap();
            reply.send(Ok(Event::Done(Box::default()))).unwrap();
        });
        let mut seen = Vec::new();
        let mut on_token = |t| seen.push(t);
        let mut host = TapHost {
            tap: None,
            cancel: None,
            on_token: &mut on_token,
            picker: Some((&p, crate::engine::direct_batch_pick::Control::new(&p, 9).unwrap())),
            steer_ctx: None,
            steer_req: None,
            steer_insight: None,
        };
        let ended = pump(&events, &stop, false, &mut host);
        owner.join().unwrap();
        assert!(matches!(ended, Pumped::Rejected(e) if e.contains("pick")));
        assert_eq!(seen, [7]);
    }

    /// One forced token, then the model's own: the request's picker takes both rows, scores both tokens and
    /// notes where the model would have written another one.
    #[test]
    fn a_forced_token_and_the_free_one_behind_it_are_scored() {
        let tap = crate::logprobs::LogprobTap::new(1);
        let p = GenParams { force_tokens: Some(vec![7]), logprobs: Some(tap.clone()), ..Default::default() };
        let (reply, events) = mpsc::sync_channel::<Reply<Event>>(1);
        let pick = crate::engine::muse_glimmer::direct::sample::Choice::new(&p, Some(Picker { pick: row_pick(&reply), lists: false })).unwrap();
        let force = p.force_tokens.clone();
        let owner = thread::spawn(move || {
            let mut row = vec![0u8; 2 * VOCAB];
            row[6..8].copy_from_slice(&0x4080u16.to_le_bytes()); // token 3: 4.0
            for step in 0..2 {
                assert!(pick.forced(force.as_deref(), step).is_none(), "the engine leaves it to the picker");
                let token = pick.draw(&row, 8 + step as u32).unwrap();
                reply.send(Ok(Event::Token(token as i32))).unwrap();
            }
            reply.send(Ok(Event::Done(Box::default()))).unwrap();
        });
        let mut seen = Vec::new();
        let mut on_token = |t| seen.push(t);
        let mut host = TapHost {
            tap: None,
            cancel: None,
            on_token: &mut on_token,
            picker: Some((&p, crate::engine::direct_batch_pick::Control::new(&p, 9).unwrap())),
            steer_ctx: None,
            steer_req: None,
            steer_insight: None,
        };
        assert!(matches!(pump(&events, &AtomicBool::new(false), false, &mut host), Pumped::Done(_)));
        owner.join().unwrap();
        let forks: Vec<_> = host.picker.unwrap().1.forks.iter().map(|f| (f.pos, f.engine_token, f.forced_token)).collect();
        assert_eq!(forks, [(0, 3, 7)]);
        assert_eq!(seen, [7, 3]);
        let (forced, free) = (tap.pop().unwrap(), tap.pop().unwrap());
        assert_eq!((forced.token, free.token), (7, 3));
        assert!((free.logprob - forced.logprob - 4.0).abs() < 1e-9 && tap.pop().is_none());
    }

    #[test]
    fn only_a_seed_can_request_a_plain_step_over_the_owner_channel() {
        let (reply, events) = mpsc::sync_channel::<Reply<Event>>(1);
        let stop = AtomicBool::new(false);
        let owner = thread::spawn(move || {
            let mut wire = Wire { reply: &reply, shows: false };
            reply.send(Ok(Event::Token(5))).unwrap();
            assert_eq!(wire.call(Call::SeedChain), Ok(None));
            assert!(wire
                .call(Call::Propose {
                    ids: [5; BLOCK],
                    step: 0
                })
                .is_err());
            reply.send(Ok(Event::Done(Box::default()))).unwrap();
        });
        let mut host = script();
        host.skip = true;
        assert!(matches!(
            pump(&events, &stop, true, &mut host),
            Pumped::Done(_)
        ));
        owner.join().unwrap();
        assert_eq!(host.tokens, [5]);
    }

    #[test]
    fn a_failed_answer_reaches_the_owner_and_a_failed_notice_cancels_the_request() {
        // An answering call: the owner receives the error and rejects the request.
        let (reply, events) = mpsc::sync_channel::<Reply<Event>>(1);
        let stop = Arc::new(AtomicBool::new(false));
        let owner = thread::spawn(move || {
            let mut wire = Wire { reply: &reply, shows: false };
            reply.send(Ok(Event::Token(5))).unwrap();
            let err = wire.call(Call::SeedChain).unwrap_err();
            reply.send(Ok(Event::Rejected(err))).unwrap();
        });
        let mut host = script();
        host.fail_on = Some(Call::SeedChain);
        assert!(
            matches!(pump(&events, &stop, true, &mut host), Pumped::Rejected(e) if e.contains("scripted"))
        );
        owner.join().unwrap();

        // A notice without an answer: the request is cancelled, then failed.
        let (reply, events) = mpsc::sync_channel::<Reply<Event>>(1);
        let stop = Arc::new(AtomicBool::new(false));
        let seen_stop = stop.clone();
        let notice = Call::SeedProgress {
            proposed: DRAFT_K,
            accepted: 0,
        };
        let owner = thread::spawn(move || {
            let mut wire = Wire { reply: &reply, shows: false };
            reply.send(Ok(Event::Token(5))).unwrap();
            assert_eq!(wire.call(notice), Ok(None));
            // A later call is refused without reaching the failed host again.
            assert!(wire.call(Call::SeedChain).is_err());
            while !seen_stop.load(Ordering::Relaxed) {
                thread::yield_now();
            }
            reply.send(Ok(Event::Done(Box::default()))).unwrap();
        });
        let mut host = script();
        host.fail_on = Some(notice);
        assert!(
            matches!(pump(&events, &stop, true, &mut host), Pumped::Rejected(e) if e.contains("scripted"))
        );
        owner.join().unwrap();
        assert_eq!(host.calls.len(), 1);

        // The owner's own failures and its disappearance are fatal.
        let (reply, events) = mpsc::sync_channel::<Reply<Event>>(1);
        reply.send(Err("device".into())).unwrap();
        assert!(
            matches!(pump(&events, &stop, false, &mut script()), Pumped::Fatal(e) if e == "device")
        );
        drop(reply);
        assert!(matches!(
            pump(&events, &stop, false, &mut script()),
            Pumped::Fatal(_)
        ));
    }

    #[test]
    fn a_host_cancel_sets_the_owner_stop_flag() {
        let (reply, events) = mpsc::sync_channel::<Reply<Event>>(1);
        let stop = Arc::new(AtomicBool::new(false));
        let seen_stop = stop.clone();
        let owner = thread::spawn(move || {
            let mut sent = 0;
            while !seen_stop.load(Ordering::Relaxed) {
                reply.send(Ok(Event::Token(sent))).unwrap();
                sent += 1;
                assert!(sent < 10_000, "the cancel never arrived");
            }
            let report = GenReport {
                stopped_by_cancel: true,
                ..GenReport::default()
            };
            reply.send(Ok(Event::Done(Box::new(report)))).unwrap();
        });
        let mut host = script();
        host.cancel_after = Some(3);
        let Pumped::Done(report) = pump(&events, &stop, false, &mut host) else {
            panic!("a cancelled request still reports");
        };
        owner.join().unwrap();
        assert!(report.stopped_by_cancel && host.tokens.len() >= 3);
    }

    #[test]
    fn a_wire_without_a_host_fails_instead_of_blocking() {
        let (reply, events) = mpsc::sync_channel::<Reply<Event>>(1);
        drop(events);
        let mut wire = Wire { reply: &reply, shows: false };
        assert!(wire.call(Call::Anchor).is_err());
        assert!(wire.call(Call::SeedChain).is_err());
        // An answer channel dropped unanswered is an error too.
        let (reply, events) = mpsc::sync_channel::<Reply<Event>>(1);
        let dropper = thread::spawn(move || drop(events.recv().unwrap()));
        assert!(Wire { reply: &reply, shows: false }.call(Call::SeedChain).is_err());
        dropper.join().unwrap();
    }

    #[test]
    fn steered_plan_itemises_buffers_for_one_and_several_lanes() {
        for (draft, mode) in [
            (false, WeightMode::Bf16),
            (true, WeightMode::Bf16),
            (false, WeightMode::Fp8),
            (true, WeightMode::Fp8),
            (false, WeightMode::Lbf16),
            (true, WeightMode::Lbf16),
        ] {
            let drafter = Drafter::resolve(draft, mode.is_fp8(), None);
            let (plain, plain_total) = plan_report_for_steer(drafter, mode, None, None, 0, None, 262_144, None).unwrap();
            let (steered, steered_total) = plan_report_for_steer(drafter, mode, None, None, 0, None, 262_144, Some(26)).unwrap();
            assert!(steered.matches_plan(steered_total));
            assert!(steered.part_bytes("steer-direction") > 0);
            assert!(steered.part_bytes("steer-workspace") > 0);
            assert_eq!(plain.part_bytes("steer-direction"), 0);
            assert_eq!(plain.part_bytes("steer-workspace"), 0);
            assert!(steered_total > plain_total);
            // Total delta equals direction + workspace within one 4 KiB page rounding boundary.
            let delta = steered_total - plain_total;
            let expected = steered.part_bytes("steer-direction") + steered.part_bytes("steer-workspace");
            assert!(delta.abs_diff(expected) <= 4096, "delta={delta} expected={expected}");
        }
        // Multi-lane steering validates the patch file before opening the card (no one-lane refusal).
        let mut batched = cfg(2, None);
        batched.steer_file = Some(crate::steer::Source::new(Path::new("/tmp/nonexistent-steer.json"), None));
        let err = steer_plan_of(&batched).unwrap_err();
        assert!(!err.contains("one lane"), "batched steering should validate patch, got: {err}");
    }

    #[test]
    fn auto_probe_armed_then_live_override_replays_full_prompt_and_k0_refuses_short_prefill() {
        let mark = ImageId { start: 0, len: 0, rows: 0, cols: 0, pixels: [0x5a, 0x5a] };

        // 1. Armed probe cut short, then live STEER_DOSE (non-zero) arrives before check:
        //    must replay the full prompt at the live dose, never return the truncated probe Ran.
        let cell = AtomicU64::new(direct_steer::pack_dose_cell(2.5, direct_steer::WIRE_MODE_MANUAL, true));
        let mut verdicts = Vec::new();
        let next = resolve_auto_probe_next(true, Some(mark), 3.5, Some(&cell), |a| verdicts.push(a));
        assert_eq!(next, AutoProbeNext::ReplayLiveOverride(2.5, direct_steer::WIRE_MODE_MANUAL));
        assert!(verdicts.is_empty(), "superseded verdict must not be reported");

        // 2. Armed probe cut short, then live Auto -> Off (0.0!) arrives: STEER_LIVE_OVERRIDE bit
        //    guarantees compare_exchange cannot overwrite 0.0 and replays at 0.0 + WIRE_MODE_OFF.
        let cell_off = AtomicU64::new(direct_steer::pack_dose_cell(0.0, direct_steer::WIRE_MODE_OFF, true));
        let next_off = resolve_auto_probe_next(true, Some(mark), 3.5, Some(&cell_off), |a| verdicts.push(a));
        assert_eq!(next_off, AutoProbeNext::ReplayLiveOverride(0.0, direct_steer::WIRE_MODE_OFF));
        assert_eq!(direct_steer::unpack_dose_cell(cell_off.load(Ordering::Acquire)), (0.0, direct_steer::WIRE_MODE_OFF, true));

        // 3. Unarmed probe (complete prompt), then live override arrives: keep completed Ran and
        //    apply live dose/mode before decode without replaying the prompt.
        let next_unarmed = resolve_auto_probe_next(false, None, 0.0, Some(&cell), |a| verdicts.push(a));
        assert_eq!(next_unarmed, AutoProbeNext::KeepRanApplyLive(2.5, direct_steer::WIRE_MODE_MANUAL));

        // 4. Clean armed probe initialized with pack_dose_cell(0.0, WIRE_MODE_AUTO_UNARMED, false)
        //    and no live override: publishes verdict, updates cell to WIRE_MODE_AUTO_ARMED, replays armed.
        let clean = AtomicU64::new(direct_steer::pack_dose_cell(0.0, direct_steer::WIRE_MODE_AUTO_UNARMED, false));
        let next_armed = resolve_auto_probe_next(true, Some(mark), 3.5, Some(&clean), |a| verdicts.push(a));
        assert_eq!(next_armed, AutoProbeNext::ReplayArmed(mark));
        assert_eq!(verdicts, vec![true]);
        assert_eq!(
            clean.load(Ordering::Acquire),
            direct_steer::pack_dose_cell(3.5, direct_steer::WIRE_MODE_AUTO_ARMED, false)
        );

        // 5. serve_k0 / serve_block guard: rows < prompt_len is refused unless cancelled.
        assert_eq!(check_prefill_complete(64, 64, false).unwrap(), true);
        assert_eq!(check_prefill_complete(32, 64, true).unwrap(), false);
        let short_err = check_prefill_complete(32, 64, false).unwrap_err();
        assert!(short_err.contains("32 of 64"), "unexpected error: {short_err}");
    }

    #[test]
    fn glimmer_kept_config_resolves_per_placement_and_caps() {
        use crate::engine::direct_hbm::{with_test_probes, TestFixture, TEST_CARD_BYTES};
        use crate::engine::multi_card::pci::PciAddr;
        const G: u64 = 1 << 30;
        let card96 = TEST_CARD_BYTES;
        let plan_n = |n| plan_report_for(Drafter::Bf16, WeightMode::Bf16, None, None, n, None, MAX_CTX).unwrap().1;
        let card_small = plan_n(2) + crate::engine::direct_hbm::SCAL_OVERHEAD;
        let ambiguous = "this machine has 8 cards: name the control node in GAUDIUM_CARD_CONTROL";
        let base = |cards: Option<&str>, cap: Option<u64>| {
            let mut c = cfg(1, spec(SpecMethod::DFlash2 { draft_model: PathBuf::from("assistant") }, &[15]));
            c.max_ctx = u64::from(MAX_CTX);
            c.prefix_slots = 8;
            c.cards = cards.map(str::to_owned);
            c.hbm_limit_bytes = cap;
            c
        };

        let fixture = TestFixture::from_cards(
            &[("01:00.0", 0, Some(card96)), ("02:00.0", 1, Some(card_small))],
            Err(ambiguous.into()),
        );
        with_test_probes(fixture, || {
            assert!(kept_config(&base(None, None), false).unwrap_err().contains(ambiguous));
            assert_eq!(kept_config(&base(Some("01:00.0"), None), false).unwrap().prefix_slots, 8);
            assert_eq!(kept_config(&base(Some("02:00.0"), None), false).unwrap().prefix_slots, 2);
            // Unequal span takes the smaller card's budget.
            assert_eq!(kept_config(&base(Some("01:00.0,02:00.0"), None), false).unwrap().prefix_slots, 2);
            // User cap tighter than the 96 GiB card trims kept positions.
            assert_eq!(kept_config(&base(Some("01:00.0"), Some(plan_n(1))), false).unwrap().prefix_slots, 1);
            let miss = PciAddr::parse("09:00.0").unwrap().canonical();
            let err = kept_config(&base(Some("09:00.0"), None), false).unwrap_err();
            assert!(err.contains(&miss) && err.contains("not found"), "{err}");
        });

        let single = TestFixture::from_cards(
            &[("01:00.0", 0, Some(card96))],
            Ok(Some(PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(single, || {
            assert_eq!(kept_config(&base(None, None), false).unwrap().prefix_slots, 8);
            assert_eq!(kept_config(&base(None, Some(40 * G)), false).unwrap().prefix_slots, 0);
        });
    }
}
