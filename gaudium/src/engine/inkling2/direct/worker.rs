//! The served Direct Inkling 2 owner: a worker process that holds the card and serves one lane
//! through the shared Direct batch link ([`direct_batch_worker`]). The prompt is read one prompt
//! tile per call, so a cancellation or a new admission waits at most one tile; the arg-max comes
//! from the card, and a sampled, constrained or penalised request or one that asks for logprobs
//! reads the soft-capped logits row through the shared readout ([`Picks`]). A prompt that begins like
//! an earlier one starts behind what both share ([`super::reuse`]). A load with the checkpoint's own
//! drafter makes several tokens a step ([`super::draft`]), each the pick a plain step makes there.
//!
//! An image of a request is encoded on the card in front of the prompt tile that reads its first row
//! ([`super::image`]).
//!
//! A load of several lanes is served by [`super::lanes`].
//!
//! The parent plans the load from the checkpoint alone and refuses what Direct does not serve
//! before the card is touched.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::draft::COUNTS;
use super::image::{Images, Pictures};
use super::plan;
use super::reuse;
use crate::engine::direct_state::Prompts;
use super::runtime::{check_host, describe, describe_tiled, Engine, Model, Options};
use crate::engine::direct_batch_pick::{take_rows, Block, HostRows, Lane, StepRows, Taken};
use crate::engine::direct_batch_worker::{self, BatchLaneAdmit, BatchLaneServer, BatchLaneStepResult, Environment, Features, LaneServer, Reply, Stepped, WorkerProfile};
use crate::engine::direct_experts::pieces;
use crate::engine::direct_image::ImageLimits;
use crate::engine::direct_lanes::{lanes_config, LaneKeep};
use crate::engine::direct_prefix::{Kept, MAX_SLOTS};
use crate::engine::direct_steer::{self, SteerPlan, SteerStart};
use crate::engine::insight::direct::link::Ask;
use crate::engine::lane_media::{Fault, LaneImages};
use crate::engine::mem_report::MemReport;
use crate::engine::shared::prefix_cache::{ImageId, PrefixStats, Reuse};
use crate::engine::shared::spec::{SpecInfo, SpecConfig, SpecMethod, DraftBudget};
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::graph::DataType;
use crate::vision::{PreparedImage, VisionReport, VisionSpec};
use crate::engine::{direct_close::{Failed, Left}, direct_hbm, direct_owner, rope::RopeScaling, EngineConfig, GenEngine, GenReport};
use crate::live_profile::{part, Phase};
use std::path::{Path, PathBuf};
use std::time::Instant;

const PROFILE: WorkerProfile = WorkerProfile {
    version: u64::from_le_bytes(*b"IK2DRAF2"),
    worker_arg: "--ik2-direct-worker",
    long_name: "Inkling 2 Direct",
    short_name: "Inkling 2",
    environment: Environment::Routed,
    predicted_position: false,
    dense_conversion: true,
};

/// The draft counts `cfg` asks for (`None`: a load without the drafter; empty: [`COUNTS`]).
// TODO(proof #1217): every count is at least 1, and a drafter that is not the checkpoint's
// own is refused.
fn draft_counts(cfg: &EngineConfig) -> Reply<Option<Vec<u64>>> {
    let Some(SpecConfig { method, draft_k }) = &cfg.spec else {
        if cfg.step.draft_fp8.is_some()
            || cfg.step.draft_head.is_some()
            || cfg.step.draft_fp8_act.is_some()
            || cfg.step.draft_fp8_calibrate.is_some()
        {
            return Err("a drafter precision needs a drafter".into());
        }
        return Ok(None);
    };
    let own = match method {
        SpecMethod::Mtp { tree: None, reference, .. } => reference.is_empty(),
        // (how a worker is told)
        SpecMethod::Assistant { draft_model } => *draft_model == cfg.model_dir,
        _ => false,
    };
    if !own || draft_k.contains(&0) {
        return Err("Inkling 2 Direct drafts with the checkpoint's own drafter alone: --spec mtp with --draft-k 1 to 7".into());
    }
    if [cfg.step.draft_fp8, cfg.step.draft_head.map(|h| h.fp8())].contains(&Some(true))
        || cfg.step.draft_fp8_act.is_some()
        || cfg.step.draft_fp8_calibrate.is_some()
    {
        return Err("Inkling 2 Direct runs its drafter in BF16: --draft-fp8, --draft-head fp8, --draft-fp8-act and --draft-fp8-calibrate are not there yet (#1073)".into());
    }
    Ok(Some(draft_k.clone()))
}

/// What a served load is asked for, from the server's configuration. `nic`: whether its worker opens on
/// images with the readers of the step taps. `hbm_budget`: device bytes the load may reserve.
fn options_with_budget(cfg: &EngineConfig, h6: &Path, nic: bool, parent: Option<u32>, hbm_budget: u64) -> Reply<Options> {
    crate::engine::fp8_graph::require_bf16_or_converted(cfg, PROFILE.long_name)?;
    let draft = draft_counts(cfg)?.is_some();
    direct_batch_worker::text_only(&EngineConfig { spec: None, steer_file: None, vision_max_patches: 0, ..cfg.clone() }, PROFILE.long_name)?;
    super::runtime::fp8_experts(cfg.precision)?;
    if matches!(cfg.rope_scaling, RopeScaling::Yarn(_)) {
        return Err("Inkling 2 has relative positions: --rope-scaling yarn does not apply".into());
    }
    let lanes = cfg.lanes.max(1) as usize;
    let steer = if cfg.steer_file.is_some() {
        let spec = ModelSpec::from_config_file(cfg.model_dir.join("config.json"))
            .map_err(|e| format!("load config.json: {e}"))?;
        if spec.family != ModelFamily::Inkling2 {
            return Err("Inkling 2 Direct: the model is not an Inkling 2 model".into());
        }
        let n_apps = direct_steer::model_steer_units(&spec);
        let max_rows = plan::MAX_TILE.max(plan::SHARED_ROWS) as u32;
        SteerPlan::validate(
            cfg.steer_file.as_ref(),
            spec.hidden,
            spec.hidden,
            n_apps,
            u32::try_from(lanes).map_err(|e| e.to_string())?,
            max_rows,
            &cfg.kernels_dir,
            false,
        )?
    } else {
        None
    };
    Ok(Options {
        model_dir: cfg.model_dir.clone(),
        kernels_dir: cfg.kernels_dir.clone(),
        h6: h6.to_path_buf(),
        precision: cfg.precision,
        max_ctx: cfg.max_ctx,
        hbm_budget,
        draft,
        lanes,
        keep: LaneKeep::default(),
        probes: cfg.probes_file.clone(),
        nic,
        images: Images::of(cfg)?,
        verbose: std::env::var_os("GAUDIUM_DIRECT_STEP_PROF").is_some(),
        dump: false,
        parent,
        steer,
    })
}

/// What a served load is asked for, from the server's configuration. `nic`: whether its worker opens on
/// images with the readers of the step taps.
fn options(cfg: &EngineConfig, h6: &Path, nic: bool, parent: Option<u32>) -> Reply<Options> {
    options_with_budget(cfg, h6, nic, parent, direct_hbm::limit_for(cfg)?)
}

/// Whether a load of `cfg` runs its experts in FP8.
pub(crate) fn admitted_fp8_experts(cfg: &EngineConfig) -> Reply<bool> {
    options(cfg, Path::new(""), false, None)?;
    Ok(super::runtime::fp8_experts(cfg.precision)?)
}

/// A load the card holds: the model with its plan, what it keeps of earlier prompts, and the bytes
/// of both.
pub(super) struct Admitted {
    pub options: Options,
    pub model: Model,
    /// What a load of one lane keeps. (Several have it in their plan.)
    pub kept: Kept,
    /// The draft counts a request may use, widest first.
    pub counts: Vec<u64>,
    pub report: MemReport,
    pub total: u64,
}

/// The options and the model of a load of several lanes, with what they keep of their prompts:
/// [`lanes_config`] says how the lanes, the prompt tiles and the kept positions share the card.
// TODO(proof #1217): the plan takes no more than the card's budget, and a worker told its
// parent's kept counts makes the same one.
fn lanes_of(cfg: &EngineConfig, mut options: Options) -> Reply<(Options, Model)> {
    let sized = |options: &Options, c: &EngineConfig| -> Reply<(Options, Model)> {
        // (a shelf has whole chunks of the caches)
        let mut o = Options { max_ctx: c.max_ctx, ..options.clone() };
        o.keep = LaneKeep::of(c, crate::engine::inkling2::IK_CHUNK);
        if c.direct_tall == Some(true) {
            let m = describe_tiled(&o, true)?;
            return Ok((o, m));
        }
        let m = describe(&o)?;
        Ok((o, m))
    };
    let asked = cfg.prefix_slots.max(cfg.prompt_store.is_some().into()).min(MAX_SLOTS);
    if let Some(images) = options.images.clone().filter(|_| asked > 0) {
        let least = EngineConfig { prefix_slots: 1, direct_tall: None, park_told: None, ..cfg.clone() };
        let with = |hold| Options { images: Some(Images { hold, ..images.clone() }), ..options.clone() };
        // (a plan that fits its budget or none)
        options = with(super::image::hold(|hold| sized(&with(hold), &least).is_ok()));
    }
    let c = keeping(cfg, options.hbm_budget, asked, |c| {
        let plan = sized(&options, c)?.1.plan;
        Ok((plan.tile, plan.serving_bytes()?))
    });
    sized(&options, &c.map_err(|e| format!("Inkling 2 Direct: {e}"))?)
}

/// [`lanes_config`] for a model whose prompt tiles are narrower the less room there is. `plan`: the rows of
/// a load's tiles, and its bytes. The first kept position of a lane comes before wider tiles; further ones
/// and shelves come behind them, as a tile reads most of the experts whatever its width.
// TODO(proof #1217): the tiles of a load that keeps positions are as wide as those of one that
// keeps a single position a lane.
fn keeping(cfg: &EngineConfig, card: u64, asked: u64, plan: impl Fn(&EngineConfig) -> Reply<(u64, u64)>) -> Reply<EngineConfig> {
    let one = EngineConfig { prefix_slots: 1, direct_tall: Some(false), park: None, park_told: None, prompt_store: None, ..cfg.clone() };
    let wide = if asked > 0 { plan(&one).map_or(0, |(tile, _)| tile) } else { 0 };
    lanes_config(cfg, card, asked, true, |c| {
        let (tile, bytes) = plan(c)?;
        if c.max_ctx == cfg.max_ctx && c.prefix_slots > 0 && tile < wide {
            return Err(format!("prompts would be read {tile} rows at a time instead of {wide}"));
        }
        Ok(bytes)
    })
}

/// Plans the load of `cfg` without the card, or says what Direct does not serve of it.
// TODO(proof #1217): a worker told its parent's kept counts plans the same bytes.
pub(super) fn admit(cfg: &EngineConfig, h6: &Path, nic: bool, parent: Option<u32>) -> Reply<Admitted> {
    admit_with_budget(cfg, h6, nic, parent, direct_hbm::limit_for(cfg)?)
}

fn admit_with_budget(cfg: &EngineConfig, h6: &Path, nic: bool, parent: Option<u32>, hbm_budget: u64) -> Reply<Admitted> {
    let options = options_with_budget(cfg, h6, nic, parent, hbm_budget)?;
    let (options, model) = if options.lanes > 1 { lanes_of(cfg, options)? } else {
        let model = describe(&options)?;
        (options, model)
    };
    let mut counts = draft_counts(cfg)?.unwrap_or_default();
    if let Some(g) = &model.drafter {
        let most = g.c.block - 1;
        if counts.is_empty() {
            counts.extend(COUNTS);
        }
        counts.sort_unstable_by(|a, b| b.cmp(a));
        counts.dedup();
        if counts[0] > most {
            return Err(format!("Inkling 2 Direct: this drafter makes {most} drafts a step, --draft-k asks for {}", counts[0]));
        }
    }
    let kept = if options.lanes > 1 { Kept::default() } else {
        reuse::planned(&model.d, &model.plan)?.plan_kept(cfg, model.plan.serving_bytes()?, Some(hbm_budget))?
    };
    let (report, total) = model.plan.mem_report(&model.d, &kept)?;
    Ok(Admitted { options, model, kept, counts, report, total })
}

/// The HBM a load of `cfg` reserves: the plan its worker allocates.
pub fn serving_bytes(cfg: &EngineConfig, nic: bool) -> Reply<u64> {
    Ok(admit(cfg, Path::new(""), nic, None)?.total)
}

pub(crate) fn kept_slots(cfg: &EngineConfig, nic: bool) -> Reply<u64> {
    let load = admit(cfg, Path::new(""), nic, None)?;
    Ok(if load.options.lanes > 1 { load.options.keep.slots } else { load.kept.slots })
}

/// Like [`serving_bytes`], sizing offline against an explicit card HBM capacity (`card_dram_bytes`)
/// instead of probing a local control node.
pub(crate) fn serving_bytes_for_dram(cfg: &EngineConfig, nic: bool, card_dram_bytes: u64) -> Reply<u64> {
    let budget = direct_hbm::limit_with_cap(card_dram_bytes, cfg.hbm_limit_bytes);
    Ok(admit_with_budget(cfg, Path::new(""), nic, None, budget)?.total)
}

/// What [`admit`] refuses of a load of `cfg`, before its worker is started. Where the card of the load
/// does not tell its size this plans for an HL-225: the load itself refuses that card ([`start_with_grant`]).
pub(crate) fn admit_load(cfg: &EngineConfig, nic: bool) -> Reply<()> {
    let budget = direct_hbm::limit_if_told(cfg).unwrap_or(direct_hbm::limit_of(direct_hbm::TEST_CARD_BYTES));
    admit_with_budget(cfg, Path::new(""), nic, None, budget).map(drop)
}

/// The images a standalone load given the NIC profile `nic` opens on: the routed ones that hold the
/// readers, where there are any ([`load`]). Its admission and its memory plan ask the same.
pub(crate) fn own_profile(nic: Option<&Path>) -> Option<PathBuf> {
    nic.and_then(|_| direct_owner::routed_nic_root())
}

/// Whether this process, a worker, was started on images that hold the readers of the step taps.
pub(super) fn holds_readers() -> bool {
    direct_owner::staged_profile().is_some_and(|root| crate::engine::shared::nic_profile::holds_nic(&root))
}

/// One loaded model and its one lane.
pub(crate) struct Server<const CAPTURE: bool = false> {
    engine: Engine,
    host_rows: Option<crate::engine::insight::direct::host_rows::HostRows>,
    capture: Option<crate::engine::insight::direct::decode_capture::Capture>,
    steer_readout: Option<direct_steer::SteerReadout>,
    prompts: Prompts,
    /// The images of the request (`None`: the load reads text alone).
    pictures: Option<Pictures>,
    /// The draft counts of the load.
    counts: Vec<u64>,
    /// The request, and what chooses the drafts of its steps (`None`: it makes none).
    lane: Option<Lane<i32, Option<DraftBudget>>>,
    /// Where the last request with drafts ended.
    ended: Option<u64>,
    /// The drafts the last step checked.
    drafted: Vec<i32>,
    /// Steering start and wire mode queued for the next admission on lane 0.
    steer_next: (SteerStart, u8),
    /// Active steering dose of the running request on lane 0.
    steer_active: f32,
    /// Whether the active request had its dose changed mid-request (never store mixed-dose rows).
    steer_dirty: bool,
    /// Active Phase-1 `Mode::Auto` probe `(reading, verdict_row)` on lane 0.
    steer_auto_probe: Option<(Option<usize>, usize)>,
    /// First device fault during a steering dose upload/reset (fail closed).
    steer_fault: Option<String>,
}

/// A request's method in its report, plain and drafted.
pub(super) const METHODS: [&str; 2] = ["direct", "mtp"];

/// The rows of a step: the card's choices, and the logits where a request needs them.
struct Readout<'a> {
    engine: &'a mut Engine,
    picks: &'a [i32],
}

impl StepRows for Readout<'_> {
    fn pick(&mut self, row: usize) -> Reply<i32> {
        self.picks.get(row).copied().ok_or_else(|| "a step without its choices".into())
    }

    fn logits(&mut self, row: usize) -> Reply<Vec<u8>> {
        Ok(self.engine.logits_of(row)?.iter().flat_map(|v| v.to_le_bytes()).collect())
    }

    fn list(&mut self, row: usize) -> Reply<Option<Vec<u8>>> {
        self.engine.list_of(row)
    }
}

/// The draft counts of a request that a load of `max_ctx` positions with `counts` serves, or why it does
/// not: the request ends with it, and the model stays.
// TODO(proof #1217): an admitted prompt is non-empty, leaves room for one generated token and
// names only rows of the embedding.
fn served(a: &BatchLaneAdmit, max_ctx: u64, vocab: u64, counts: &[u64]) -> Reply<Vec<u64>> {
    let n = a.prompt.len();
    if n == 0 || n as u64 >= max_ctx {
        return Err(format!("Inkling 2 Direct: a prompt of {n} tokens does not fit a context of {max_ctx}"));
    }
    if let Some(why) = crate::engine::direct_lanes::outside(&a.prompt, vocab as usize) {
        return Err(why);
    }
    crate::engine::shared::sampling::validate_sampler(&a.params)?;
    direct_batch_worker::request_widths(counts, &a.params)
}

fn taps_failed(why: String) -> String {
    format!("Inkling 2 Direct step taps: {why}")
}

impl<const CAPTURE: bool> Server<CAPTURE> {
    fn check_steer_fault(&self) -> Reply<()> {
        if let Some(err) = &self.steer_fault {
            return Err(format!("Inkling 2 Direct steering device fault: {err}"));
        }
        Ok(())
    }

    fn steer_set_dose(&mut self, dose: f32) -> Reply<()> {
        if self.engine.steer_plan().is_none() {
            return Ok(());
        }
        if let Err(e) = self.engine.steer_set_doses(&[dose]) {
            self.steer_fault.get_or_insert_with(|| e.clone());
            return Err(e);
        }
        Ok(())
    }

    fn steer_retire(&mut self) {
        self.steer_auto_probe = None;
        self.steer_dirty = false;
        self.steer_active = 0.0;
        if let Some(ro) = self.steer_readout.as_mut() {
            ro.end(0);
        }
        if self.engine.steer_plan().is_some() {
            if let Err(e) = self.engine.steer_set_doses(&[0.0]) {
                self.steer_fault.get_or_insert(e);
            }
        }
    }

    /// Takes the request, or says why this load cannot serve it; the card has not run for it then.
    fn admit(&mut self, a: BatchLaneAdmit) -> Reply<Option<String>> {
        self.check_steer_fault()?;
        if a.lane != 0 || self.lane.is_some() {
            return Err(format!("Inkling 2 Direct: lane {} is not free", a.lane));
        }
        // (both first: a refused request takes its dose and its images along)
        let (start, wire_mode) = std::mem::replace(
            &mut self.steer_next,
            (SteerStart::Fixed(0.0), direct_steer::WIRE_MODE_OFF),
        );
        if let Err(why) = self.pictures.as_mut().map_or(Ok(()), |p| p.begin(0, &a.prompt)) {
            return Ok(Some(why));
        }
        let (max_ctx, vocab) = (self.engine.model.plan.max_ctx, self.engine.model.spec.vocab);
        let counts = match served(&a, max_ctx, vocab, &self.counts) {
            Ok(counts) => counts,
            Err(why) => return Ok(Some(why)),
        };
        let (init_dose, probe) = match start {
            SteerStart::Fixed(d) => (crate::steer::dose_real(crate::steer::dose_fixed(f64::from(d))), None),
            SteerStart::Auto { reading, verdict_row } => {
                if verdict_row >= a.prompt.len() {
                    return Ok(Some(format!(
                        "Inkling 2 Direct: auto steering verdict row {verdict_row} is past prompt length {}",
                        a.prompt.len()
                    )));
                }
                (0.0, Some((reading, verdict_row)))
            }
        };
        self.steer_set_dose(init_dose)?;
        self.steer_active = init_dose;
        self.steer_dirty = false;
        self.steer_auto_probe = probe;
        let marks = self.marks(init_dose);
        let drafts = DraftBudget::new(&counts).map(DraftBudget::looking);
        self.engine.owner.admit(0, a.prompt.len());
        let started = Instant::now();
        let (session, lease) = self.engine.card();
        let mut from = self.prompts.admit(
            session,
            &a.prompt,
            marks.clone(),
            a.params.reuse(),
            &|| lease.verify().map_err(|e| e.to_string()),
        )?;
        // Under a Phase-1 Mode::Auto probe, `verdict_row` MUST execute fresh in a prompt tile.
        if let Some((_, vrow)) = probe {
            if from.resume as usize > vrow {
                self.prompts.failed();
                from = self.prompts.admit(
                    session,
                    &a.prompt,
                    marks,
                    Reuse::Not,
                    &|| lease.verify().map_err(|e| e.to_string()),
                )?;
                from.resume = 0;
            }
        }
        self.engine.owner.live.set_cached(from.resume);
        let at = from.resume as usize;
        let mut lane = Lane::new(a.prompt, a.params, drafts);
        (lane.pos, lane.started, lane.reused) = (at, started, [at, from.lcp as usize]);
        self.engine.follow = lane.auxiliary.is_some();
        self.engine.readers.begin(lane.params.insight.clone(), lane.prompt.len(), self.prompts.in_place(from.resume)).map_err(taps_failed)?;
        if let Some(ro) = self.steer_readout.as_mut() {
            ro.begin(0, lane.params.insight.clone(), wire_mode, init_dose);
        }
        if CAPTURE {
            if let Some(capture) = self.capture.as_mut() {
                capture.begin(&lane.prompt);
            }
        }
        self.lane = Some(lane);
        Ok(None)
    }

    /// The lane holds no pictures behind its request.
    fn pictures_ended(&mut self) {
        if let Some(p) = &mut self.pictures {
            p.ended(0);
        }
    }

    /// Ends the lane: its report, with what it took over from an earlier prompt.
    fn finish(&mut self, eos: bool, cancelled: bool) -> Reply<Option<GenReport>> {
        self.steer_retire();
        self.pictures_ended();
        let Some(lane) = self.lane.take() else { return Ok(None) };
        self.engine.readers.end().map_err(taps_failed)?;
        if CAPTURE {
            if let Some(capture) = self.capture.as_mut() {
                capture.end();
            }
        }
        self.engine.owner.retire(0);
        if lane.auxiliary.is_some() {
            self.ended = Some(lane.pos as u64);
        }
        let method = METHODS[usize::from(lane.auxiliary.is_some())];
        let mut r = lane.finish(method, eos, cancelled);
        r.park = self.prompts.park_last();
        if r.ttft_ms > 0.0 {
            r.prefill_tok_s = (r.prompt_tokens as f64 - r.reused_tokens as f64) / (r.ttft_ms / 1000.0);
        }
        Ok(Some(r))
    }

    /// What the rows of the lane's prompt hold beside its tokens when it is read at this `dose`.
    fn marks(&self, dose: f32) -> Vec<ImageId> {
        let dose = self.engine.steer_plan().and_then(|p| direct_steer::fixed_dose_mark(p, dose));
        Pictures::beside(self.pictures.as_ref(), 0, dose)
    }

    /// Encodes the next images that the next prompt tile reads and that have no rows yet, as many as the
    /// encoder takes at once. Whether there were some.
    fn encode(&mut self) -> Result<bool, Fault> {
        let (Some(p), Some(lane)) = (&mut self.pictures, &self.lane) else { return Ok(false) };
        let at = lane.pos..lane.pos + self.engine.model.plan.tile as usize;
        let engine = &mut self.engine;
        p.images.inputs.prepare(0, at, |images| engine.encode(images))
    }

    /// Reads the next prompt tile and keeps the state behind it where that is due; the arg-max of
    /// the prompt's last row.
    fn read(&mut self) -> Result<Option<i32>, Failed> {
        let st = self.lane.as_mut().ok_or("a prompt tile without a lane")?;
        let from = st.pos as u64;
        let len = st.prompt.len() as u64;
        let end = self.prompts.tile_end(from, len);
        let rows = from as usize..(from + self.engine.model.plan.tile).min(end) as usize;
        let shown = self.pictures.as_ref().map_or(Ok(vec![]), |p| p.images.inputs.lane(0).rows_in(rows, self.engine.model.spec.hidden as usize))?;
        let id = |row: u64| st.prompt[row as usize];
        let (next, token) = self.engine.tile(from, end, len, false, &id, &shown).inspect_err(|_| self.prompts.failed())?;
        st.pos = next as usize;
        if direct_steer::prompt_may_store(self.steer_dirty) {
            let (session, lease) = self.engine.card();
            self.prompts.read(session, from, next, &|| lease.verify().map_err(|e| e.to_string()))?;
        }
        Ok(token)
    }

    /// The step of the lane behind its prompt: a plain one, or one with drafts where the request
    /// makes them and the context has room for the block. Its drafts, the card's choice behind
    /// the last token and every draft, and the number of rows the step computed.
    fn decode(&mut self) -> Result<(Vec<i32>, Vec<i32>, u32), Failed> {
        let lane = self.lane.as_ref().ok_or("a step without a lane")?;
        let (made, pos) = (lane.generated.len(), lane.pos as u64);
        let last = *lane.generated.last().ok_or("a decoding lane without a token")?;
        // A forced token and the last one of a reply are no draft's to guess.
        let forced = lane.params.force_tokens.as_ref().is_some_and(|f| made < f.len());
        let left = lane.params.max_new.saturating_sub(made as u64);
        let room = if forced || left <= 1 { 0 } else { self.engine.drafts_at(pos) as u64 };
        match self.engine.choose(None, lane.auxiliary.as_ref(), pos, room as usize, left as usize) {
            0 => {
                let guesses = self.engine.look(lane.auxiliary.as_ref(), pos, room as usize, left as usize);
                let (pick, drafts) = self.engine.step_beside(last, pos, guesses)?;
                if let Some(p) = self.lane.as_mut().and_then(|l| l.auxiliary.as_mut()).filter(|_| guesses > 0) {
                    p.guessed(made, drafts);
                }
                Ok((Vec::new(), vec![pick], 1))
            }
            n => {
                let rows = pieces::WIDTHS.into_iter().find(|&w| w > n).unwrap_or(1) as u32;
                let (drafts, picks) = self.engine.draft_step(last, pos, n)?;
                Ok((drafts, picks, rows))
            }
        }
    }

    /// One prompt tile or one decode step of the lane, and the tokens it made.
    fn advance(&mut self, host: &mut HostRows<'_>) -> Result<BatchLaneStepResult, Failed> {
        self.check_steer_fault()?;
        let Some(st) = self.lane.as_mut() else { return Ok(Default::default()) };
        st.stepped();
        self.drafted.clear();
        let mut steer_verdicts = Vec::new();
        let (reading, before_pos) = (st.pos < st.prompt.len(), st.pos);
        if reading {
            match self.encode() {
                Ok(false) => (),
                Ok(true) => return Ok(Default::default()),
                Err(Fault::Device(e)) => return Err(format!("Inkling 2 Direct encodes an image: {e}").into()),
                Err(Fault::Request(why)) => {
                    self.prompts.failed();
                    self.finish(false, true)?;
                    return Ok(BatchLaneStepResult { refused: vec![(0, why)], ..Default::default() });
                }
            }
        }
        let (drafts, picks) = if reading {
            let token = self.read()?;
            if let Some((reading_idx, vrow)) = self.steer_auto_probe {
                let after_pos = self.lane.as_ref().map_or(0, |l| l.pos);
                if before_pos <= vrow && vrow < after_pos {
                    self.steer_auto_probe = None;
                    let rel_row = vrow - before_pos;
                    let verdict = self.engine.steer_eval_auto(reading_idx, rel_row)?;
                    if let Some(ro) = self.steer_readout.as_mut() {
                        ro.note_prompt_verdict(0, &verdict);
                    }
                    steer_verdicts.push((0, verdict));
                    if verdict.armed && verdict.dose != 0.0 {
                        // Armed: discard unsteered probe state and restart prompt from row 0 at
                        // verdict.dose with fixed_dose_mark BEFORE any token pick.
                        self.steer_set_dose(verdict.dose)?;
                        self.steer_active = verdict.dose;
                        self.steer_dirty = false;
                        let marks = self.marks(verdict.dose);
                        self.prompts.failed();
                        let st = self.lane.as_mut().expect("the lane is live");
                        let (session, lease) = self.engine.card();
                        let from = self.prompts.admit(
                            session,
                            &st.prompt,
                            marks,
                            st.params.reuse(),
                            &|| lease.verify().map_err(|e| e.to_string()),
                        )?;
                        self.engine.readers.again(self.prompts.in_place(from.resume)).map_err(taps_failed)?;
                        let at = from.resume as usize;
                        (st.pos, st.reused) = (at, [at, from.lcp as usize]);
                        self.engine.owner.live.set_cached(from.resume);
                        self.engine.owner.advanced(0, st.pos, st.started.elapsed());
                        return Ok(BatchLaneStepResult { steer_verdicts, ..Default::default() });
                    }
                }
            }
            let st = self.lane.as_ref().expect("the lane is live");
            let Some(t) = token else {
                self.engine.owner.advanced(0, st.pos, st.started.elapsed());
                return Ok(BatchLaneStepResult { steer_verdicts, ..Default::default() });
            };
            (Vec::new(), vec![t])
        } else {
            let input = self.lane.as_ref().map_or(0, |l| l.pos);
            let (session, lease) = self.engine.card();
            self.prompts.before_step(session, input as u64, &|| lease.verify().map_err(|e| e.to_string()))?;
            part(Phase::Verify);
            let (drafts, picks, verify_rows) = self.decode()?;
            self.engine.verify_steer_step(verify_rows, &[self.steer_active])?;
            (drafts, picks)
        };
        part(Phase::Readout);
        let st = self.lane.as_mut().expect("the lane is live");
        let at = st.pos - usize::from(reading);
        let (vocab, limit) = (self.engine.model.spec.vocab as usize, self.engine.model.plan.max_ctx as usize + 1);
        let ends = self.engine.model.eos.clone();
        let block = Block { at, drafts: &drafts, vocab, limit, eos: &ends };
        let taken = take_rows(0, st, block, &mut Readout { engine: &mut self.engine, picks: &picks }, host).and_then(|t| t.sound(self.prompts.doubt())).map_err(|e| e.at("Inkling 2 Direct"))?;
        part(Phase::Other);
        let Taken { tokens, eos, full, stopped, .. } = taken;
        match (reading, tokens.len()) {
            (_, 0) => (),
            (true, _) => self.engine.readers.prefilled(st.prompt.len(), st.reused[0] as u64),
            (false, rows) => {
                self.engine.read_step(at, rows)?;
                let wants_steer = self.steer_readout.as_ref().is_some_and(|ro| ro.wants_readout(0));
                if CAPTURE || wants_steer {
                    let hr = self.host_rows.as_mut().ok_or("missing shared HostRows")?;
                    let capture = if CAPTURE { self.capture.as_mut() } else { None };
                    let steer_ro = if wants_steer { self.steer_readout.as_mut() } else { None };
                    let input = if capture.is_some() {
                        let end = st.generated.len();
                        let start = end.checked_sub(rows + 1).ok_or("capture has no decode anchor")?;
                        &st.generated[start..end - 1]
                    } else {
                        &[]
                    };
                    self.engine.step_host_rows(hr, capture, steer_ro, at, input, &tokens, self.steer_active)?;
                }
            }
        }
        // (the step may have more drafts than the request takes)
        let kept = st.params.draft_tokens.keep(&drafts).len();
        if !drafts.is_empty() && !tokens.is_empty() {
            st.drafts.step(kept, tokens.len() - 1);
            self.engine.kept(tokens.len());
        }
        if let Some(p) = st.auxiliary.as_mut().filter(|_| !reading && !tokens.is_empty()) {
            p.saw(drafts.len() as u64, tokens.len() - 1, Some(self.engine.spent()));
            p.compare(&st.generated);
        }
        self.engine.owner.drafted(kept);
        self.drafted = drafts;
        self.drafted.truncate(kept);
        st.pos = at + tokens.len().max(1);
        self.engine.owner.advanced(0, st.pos, st.started.elapsed());
        let tokens = tokens.into_iter().map(|t| (0, t)).collect();
        // (a pick the parent refused ends the request too: it knows why)
        let done = if eos || full || stopped.is_some() { self.finish(eos, stopped.is_some())? } else { None };
        Ok(BatchLaneStepResult {
            tokens,
            dones: done.map(|r| (0, r)).into_iter().collect(),
            steer_verdicts,
            ..Default::default()
        })
    }
}

impl<const CAPTURE: bool> LaneServer for Server<CAPTURE> {
    fn image_input(&self) -> Option<(&VisionSpec, ImageLimits)> {
        self.pictures.as_ref().map(|p| (&p.images.spec, p.images.limits))
    }

    fn set_images(&mut self, lane: usize, images: Vec<PreparedImage>) {
        if let Some(p) = &mut self.pictures {
            p.images.inputs.bring(lane, images);
        }
    }

    fn vision_report(&mut self) -> Option<VisionReport> {
        self.pictures.as_ref()?.images.inputs.lane(0).report()
    }

    fn hbm_bytes(&self) -> [u64; 5] {
        self.engine.owner.ledger
    }

    fn steer_digest(&self) -> Option<[u64; 2]> {
        self.engine.steer_digest()
    }

    fn check_healthy(&self) -> Reply<()> {
        self.check_steer_fault()
    }

    fn set_steer_dose_next(&mut self, lane: usize, dose: f32, mode: u8) -> Reply<()> {
        self.check_steer_fault()?;
        if lane != 0 {
            return Err(format!("Inkling 2 Direct runs one lane, not {lane}"));
        }
        self.steer_next = (SteerStart::Fixed(dose), mode);
        Ok(())
    }

    fn set_steer_auto_next(&mut self, lane: usize, reading: Option<usize>, verdict_row: usize) -> Reply<()> {
        self.check_steer_fault()?;
        if lane != 0 {
            return Err(format!("Inkling 2 Direct runs one lane, not {lane}"));
        }
        self.steer_next = (
            SteerStart::Auto { reading, verdict_row },
            direct_steer::WIRE_MODE_AUTO_UNARMED,
        );
        Ok(())
    }

    fn set_steer_dose_live(&mut self, lane: usize, dose: f32, mode: u8) -> Reply<()> {
        self.check_steer_fault()?;
        if lane != 0 {
            return Err(format!("Inkling 2 Direct runs one lane, not {lane}"));
        }
        self.steer_auto_probe = None;
        if self.engine.steer_plan().is_none() {
            return Ok(());
        }
        let clean = crate::steer::dose_real(crate::steer::dose_fixed(f64::from(dose)));
        if self.steer_active.to_bits() != clean.to_bits() {
            self.steer_set_dose(clean)?;
            self.steer_active = clean;
            self.steer_dirty = true;
            // Rows written before and after a mid-request dose change differ: drop held prefix
            // state so nothing from this request can ever be reused under a fixed-dose mark.
            self.prompts.failed();
        }
        if let Some(ro) = self.steer_readout.as_mut() {
            ro.note_live(0, mode, self.steer_active);
        }
        Ok(())
    }

    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.prompts.stats()
    }

    fn idle(&mut self, stop: &mut dyn FnMut() -> bool) -> Reply<()> {
        let may_save = direct_steer::prompt_may_store(self.steer_dirty);
        let (session, lease) = self.engine.card();
        self.prompts.idle_saving(session, may_save, stop, &|| lease.verify().map_err(|e| e.to_string()))?;
        match self.ended {
            Some(pos) => self.engine.prepare_near(pos, stop),
            None => Ok(()),
        }
    }

    fn prompt_rows(&self) -> Option<[u64; 2]> {
        self.lane.as_ref().map(|l| [l.pos.min(l.prompt.len()) as u64, l.reused[0] as u64])
    }

    fn take_drafts(&mut self) -> Vec<i32> {
        std::mem::take(&mut self.drafted)
    }

    fn clear_all(&mut self) {
        let _ = self.engine.readers.end();
        if CAPTURE {
            if let Some(capture) = self.capture.as_mut() {
                capture.end();
            }
        }
        self.steer_retire();
        self.prompts.dropped();
        self.engine.owner.clear();
        self.pictures_ended();
        self.lane = None;
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], mut host: HostRows<'_>) -> Stepped {
        self.check_steer_fault()?;
        self.engine.before_step()?;
        let mut dones = Vec::new();
        if cancels.contains(&0) {
            if let Some(st) = &self.lane {
                self.prompts.cancelled();
                if direct_steer::prompt_may_store(self.steer_dirty) {
                    // Keep what was read for the request that asks again.
                    let (session, lease) = self.engine.card();
                    self.prompts.stopped(session, st.pos as u64, &|| lease.verify().map_err(|e| e.to_string()))?;
                } else {
                    // Dose changed while reading the prompt: never store mixed-dose rows.
                    self.prompts.failed();
                }
            }
            dones.extend(self.finish(false, true)?.map(|r| (0, r)));
            self.check_steer_fault()?;
        }
        let mut refused = Vec::new();
        for a in admits {
            let lane = a.lane;
            if let Some(why) = self.admit(a)? {
                self.pictures_ended();
                refused.push((lane, why));
            }
        }
        let step = self.advance(&mut host)?;
        dones.extend(step.dones);
        refused.extend(step.refused);
        self.engine.owner.completed();
        Ok(BatchLaneStepResult {
            tokens: step.tokens,
            dones,
            refused,
            steer_verdicts: step.steer_verdicts,
            ..Default::default()
        })
    }
}

impl<const CAPTURE: bool> BatchLaneServer for Server<CAPTURE> {
    fn open_with_parent(cfg: &EngineConfig, h6: &Path, _lanes: u32, parent: Option<u32>) -> Reply<Self> {
        let Admitted { options, model, kept, counts, report, total } = admit(cfg, h6, holds_readers(), parent)?;
        report.log_plan();
        check_host(&model, options.images.as_ref(), options.images.as_ref().map(|i| LaneImages::stage(cfg, &i.spec)))?;
        let mut engine = Engine::open(&options, model, &kept)?;
        if !report.matches_plan(total) || report.totals() != engine.owner.ledger {
            return Err("Inkling 2 Direct memory plan changed during loading".into());
        }
        let prompts = match engine.prompts(cfg, &kept) {
            Ok(p) => p,
            Err(e) => return Err(engine.ends(e)),
        };
        let (host_rows, capture) = match engine.bind_host_rows() {
            Ok(both) => both,
            Err(e) => return Err(engine.ends(e)),
        };
        let steer_readout = engine.steer_plan().map(|p| direct_steer::SteerReadout::new(p, 1));
        engine.note_sram_peak();
        engine.owner.live.set_phase("idle", "ready");
        let pictures = options.images.map(|i| Pictures::new(cfg, 1, i.spec));
        Ok(Self {
            engine,
            host_rows,
            capture,
            steer_readout,
            prompts,
            pictures,
            counts,
            lane: None,
            ended: None,
            drafted: Vec::new(),
            steer_next: (SteerStart::Fixed(0.0), direct_steer::WIRE_MODE_OFF),
            steer_active: 0.0,
            steer_dirty: false,
            steer_auto_probe: None,
            steer_fault: None,
        })
    }

    fn close(mut self, left: Left) -> Reply<()> {
        let closed = self.engine.close(left);
        if let Some(capture) = self.capture.as_mut() {
            capture.abort();
        }
        closed
    }
}

pub(super) fn drafter_spec_info(counts: Vec<u64>) -> Option<SpecInfo> {
    (!counts.is_empty()).then_some(SpecInfo {
        method: METHODS[1],
        draft_k: counts,
        samples: crate::engine::inkling2::DIRECT_DRAFTING.samples,
        tree: None,
        drafter_matrix: Some(DataType::Bf16),
    })
}

/// Starts the worker `cfg` describes, after the parent planned the load: a configuration Direct
/// does not serve is refused here, before the card. `nic`: the folder of its images, where that holds the
/// readers of the step taps too.
// TODO(proof #1217): a display somebody asked for is served, or the start says why it is not.
pub(crate) fn start_with_grant(cfg: &EngineConfig, h6: &Path, nic: Option<&Path>, grant: direct_owner::Grant<'_>) -> Reply<Box<dyn GenEngine>> {
    crate::engine::direct_hbm::check_single_worker_placement(cfg)?;
    if let Some(store) = &cfg.prompt_store {
        crate::prompt_store::Store::check_dir(store)?;
    }
    direct_owner::check_routed_images()?;
    let Admitted { options, model, kept, counts, report, total } =
        crate::engine::insight::direct::profile::with_profile(nic, || admit(cfg, h6, nic.is_some(), None))?;
    let ask = Ask::selected(model.taps.as_ref(), cfg.probes_file.as_deref())
        .and_then(Ask::with_decode_capture).map_err(|e| e.to_string())?;
    let ask = (ask != Ask::default()).then_some(ask);
    // The worker opens what was admitted here, not what it would plan itself.
    let mut cfg = cfg.clone();
    if cfg.cards.is_some() || cfg.hbm_limit_bytes.is_some() {
        cfg.hbm_limit_bytes = Some(options.hbm_budget);
    }
    let keep = model.plan.keep;
    (cfg.prefix_slots, cfg.park_told) = if model.plan.lanes > 1 {
        (keep.slots, Some((keep.shelves, keep.rows)))
    } else {
        (kept.slots, Some(kept.park.map_or((0, 0), |p| (p.slots, p.slot_rows()))))
    };
    let drafter = drafter_spec_info(counts);
    // (the images of the routed environment are the staged ones already)
    let features = Features { taps: ask, lanes_taps: true, drafter, vision: options.images.map(|i| i.spec), lanes_draft: true, lanes_media: true, ..Default::default() };
    direct_batch_worker::start_featured(PROFILE, &cfg, h6, features, grant, |_, _| Ok((model.spec, report, total)))
}

/// Opens an Inkling 2 load on Direct-SCAL with the H6 tables at `h6`. `nic`: the staged profile the
/// command line names for the step taps; this model has its own ([`direct_owner::routed_nic_root`]).
pub fn load(cfg: &EngineConfig, h6: &Path, nic: Option<&Path>) -> Reply<Box<dyn GenEngine>> {
    let own = own_profile(nic);
    start_with_grant(cfg, h6, own.as_deref(), None)
}

pub fn serve_worker() -> Reply<()> {
    direct_batch_worker::serve_worker_in(PROFILE, |o, serve| {
        if o.cfg.lanes > 1 {
            direct_batch_worker::open_serve_close::<super::lanes::Server>(o, serve)
        } else if crate::nic::options::get().capture_dir.is_some() {
            direct_batch_worker::open_serve_close::<Server<true>>(o, serve)
        } else {
            direct_batch_worker::open_serve_close::<Server>(o, serve)
        }
    })
}

#[test]
fn the_worker_profile_is_its_own() {
    assert_eq!(PROFILE.version, u64::from_le_bytes(*b"IK2DRAF2"));
    assert_eq!(PROFILE.worker_arg, "--ik2-direct-worker");
    assert!(PROFILE.environment == Environment::Routed && PROFILE.dense_conversion);
}

#[test]
fn standalone_load_refuses_multi_card_without_replica_seat() {
    let mut cfg = EngineConfig::new("missing-model".into(), "kernels".into());
    cfg.cards = Some("01:00.0,02:00.0".into());
    let err = load(&cfg, Path::new("h6"), None).err().expect("multi-card load without seat must fail");
    assert!(
        err.contains("single-worker") && err.contains("2 cards"),
        "expected multi-card single-worker refusal before admission: {err}"
    );
}

/// The drafter is the checkpoint's own, asked for as every family's is; anything else is refused.
#[test]
fn a_load_drafts_with_the_checkpoints_own_drafter_alone() {
    let mut cfg = EngineConfig::new("model".into(), "kernels".into());
    assert_eq!(draft_counts(&cfg), Ok(None));
    let mtp = |tree| SpecMethod::Mtp { tree, reference: vec![], draft_vocab: 0 };
    for (method, draft_k, want) in [
        (mtp(None), vec![], Some(vec![])),
        (mtp(None), vec![3, 7], Some(vec![3, 7])),
        (SpecMethod::Assistant { draft_model: "model".into() }, vec![7], Some(vec![7])),
        (SpecMethod::Assistant { draft_model: "other".into() }, vec![7], None),
        (SpecMethod::DSpine { draft_model: "model".into() }, vec![7], None),
        (mtp(Some(crate::tree::parse_tree_spec("3").unwrap())), vec![3], None),
        (mtp(None), vec![0], None),
    ] {
        cfg.spec = Some(SpecConfig { method: method.clone(), draft_k: draft_k.clone() });
        assert_eq!(draft_counts(&cfg).ok().flatten(), want, "{method:?} {draft_k:?}");
        assert_eq!(draft_counts(&cfg).is_err(), want.is_none());
    }
}

/// What a load cannot serve ends that request alone, not the worker.
#[test]
fn a_request_the_load_cannot_serve_is_refused_with_its_reason() {
    use crate::engine::GenParams;
    let asks = |prompt: Vec<i32>, params| served(&BatchLaneAdmit { lane: 0, prompt, params }, 8, 100, &[7, 3, 1]);
    let drafts = |force_draft_k| GenParams { force_draft_k, ..Default::default() };
    assert_eq!(asks(vec![1; 7], drafts(None)), Ok(vec![7, 3, 1]));
    assert_eq!(asks(vec![0, 99], drafts(Some(3))), Ok(vec![3]));
    for (prompt, k) in [(vec![], None), (vec![1; 8], None), (vec![-1], None), (vec![100], None), (vec![1], Some(5))] {
        assert!(asks(prompt.clone(), drafts(k)).is_err(), "{prompt:?} {k:?}");
    }
    for top_p in [1.5, -0.1, f32::NAN] {
        assert!(asks(vec![1], GenParams { temperature: 0.7, top_p, ..Default::default() }).is_err(), "{top_p}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four lanes of 262,144 positions, in MiB as they were planned: a second kept position a lane fits
    /// only beside the narrowest tiles, which read a prompt of 240,000 tokens in 413 s instead of 151.
    #[test]
    fn more_kept_positions_do_not_narrow_the_prompt_tiles() {
        const REST: u64 = 82_340;
        const KEPT: u64 = 4 * 1584;
        const TILES: [(u64, u64); 4] = [(1024, 13_140), (256, 5_775), (64, 3_100), (8, 2_120)];
        let mut cfg = EngineConfig::new("m".into(), "k".into());
        (cfg.lanes, cfg.max_ctx) = (4, 262_144);
        let of = |card: u64, c: &EngineConfig| -> Reply<(u64, u64)> {
            let base = REST * c.max_ctx / 262_144 + KEPT * c.prefix_slots;
            let may = if c.direct_tall == Some(true) { &TILES[..1] } else { &TILES[..] };
            let found = may.iter().map(|&(tile, scratch)| (tile, base + scratch)).find(|x| x.1 <= card);
            found.ok_or_else(|| crate::engine::direct_hbm::no_room(String::from("no room")))
        };
        let load = |card, asked| {
            let c = keeping(&cfg, card, asked, |c| of(card, c)).unwrap();
            (c.prefix_slots, of(card, &c).unwrap().0)
        };
        // (the card of that load)
        assert_eq!(load(97_500, 8), (1, 256));
        // the widest tiles come before a second position, and more room gives more positions
        assert_eq!([load(102_000, 8), load(109_000, 8), load(200_000, 8)], [(1, 1024), (2, 1024), (8, 1024)]);
        // a first position comes before wider tiles, and nothing is kept unasked
        assert_eq!([load(91_000, 8), load(88_500, 8), load(97_500, 0)], [(1, 8), (0, 256), (0, 1024)]);
        for card in (84_500..160_000).step_by(500) {
            for asked in 1..=8 {
                let (kept, tile) = load(card, asked);
                let one = of(card, &EngineConfig { prefix_slots: 1, direct_tall: Some(false), ..cfg.clone() });
                assert!(one.map_or(kept == 0, |(wide, _)| kept >= 1 && tile == wide), "{card} MiB, {asked} asked: {kept} kept, tiles of {tile}");
                // a worker told its parent's count plans the same
                assert_eq!(load(card, kept), (kept, tile), "{card} MiB, {asked} asked");
            }
        }
        // a context that does not fit is refused as before
        assert!(keeping(&cfg, 60_000, 8, |c| of(60_000, c)).is_err());
    }

    #[test]
    fn pci_selected_inkling2_options_resolve_card_capacity_without_global_control() {
        use crate::engine::direct_hbm::{limit_of, with_test_probes, TestFixture, TEST_CARD_BYTES};
        const G: u64 = 1 << 30;
        let card96 = TEST_CARD_BYTES;
        let card48 = 48 * G;
        let ambiguous = "this machine has 8 cards: name the control node in GAUDIUM_CARD_CONTROL";
        let make_cfg = |cards: Option<&str>, cap: Option<u64>| {
            let mut cfg = EngineConfig::new("missing".into(), "missing".into());
            cfg.max_ctx = 8192;
            cfg.lanes = 1;
            cfg.cards = cards.map(str::to_owned);
            cfg.hbm_limit_bytes = cap;
            cfg
        };

        let fixture = TestFixture::from_cards(
            &[
                ("01:00.0", 0, Some(card96)),
                ("02:00.0", 1, Some(card48)),
                ("03:00.0", 2, None),
            ],
            Err(ambiguous.into()),
        );
        with_test_probes(fixture, || {
            let err = options(&make_cfg(None, None), Path::new(""), false, None)
                .err()
                .expect("ambiguous control must fail");
            assert!(err.contains(ambiguous), "{err}");

            let o96 = options(&make_cfg(Some("01:00.0"), None), Path::new(""), false, None).unwrap();
            assert_eq!(o96.hbm_budget, limit_of(card96));

            let o48 = options(&make_cfg(Some("02:00.0"), None), Path::new(""), false, None).unwrap();
            assert_eq!(o48.hbm_budget, limit_of(card48));

            // Unequal spanning cards use the minimum across all selected cards.
            let o_span = options(&make_cfg(Some("01:00.0,02:00.0"), None), Path::new(""), false, None).unwrap();
            assert_eq!(o_span.hbm_budget, limit_of(card48));

            // Tighter user cap clamps budget; looser cap cannot exceed the physical card.
            let o_cap = options(&make_cfg(Some("01:00.0"), Some(40 * G)), Path::new(""), false, None).unwrap();
            assert_eq!(o_cap.hbm_budget, 40 * G);
            let o_high = options(&make_cfg(Some("02:00.0"), Some(128 * G)), Path::new(""), false, None).unwrap();
            assert_eq!(o_high.hbm_budget, limit_of(card48));

            // Missing PCI device and unreadable control node are refused.
            let p_miss = crate::engine::multi_card::pci::PciAddr::parse("09:00.0").unwrap().canonical();
            let p_dead = crate::engine::multi_card::pci::PciAddr::parse("03:00.0").unwrap().canonical();
            let miss = options(&make_cfg(Some("09:00.0"), None), Path::new(""), false, None)
                .err()
                .expect("missing card must fail");
            assert!(miss.contains(&p_miss) && miss.contains("not found"), "{miss}");
            let dead = options(&make_cfg(Some("03:00.0"), None), Path::new(""), false, None)
                .err()
                .expect("unreadable control must fail");
            assert!(dead.contains(&p_dead) && dead.contains("HBM size unknown"), "{dead}");
        });

        // Existing single-card route continues to resolve the default card.
        let single = TestFixture::from_cards(
            &[("01:00.0", 0, Some(64 * G))],
            Ok(Some(std::path::PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(single, || {
            let o = options(&make_cfg(None, None), Path::new(""), false, None).unwrap();
            assert_eq!(o.hbm_budget, limit_of(64 * G));
        });
    }
}
