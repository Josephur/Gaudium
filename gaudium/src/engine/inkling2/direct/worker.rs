//! The served Direct Inkling 2 owner: a worker process that holds the card and serves one lane
//! through the shared Direct batch link ([`direct_batch_worker`]). The prompt is read one prompt
//! tile per call, so a cancellation or a new admission waits at most one tile; the arg-max comes
//! from the card, and a sampled, constrained or penalised request or one that asks for logprobs
//! reads the soft-capped logits row through the shared readout ([`Picks`]). A prompt that begins like
//! an earlier one starts behind what both share ([`super::reuse`]). A load with the checkpoint's own
//! drafter makes several tokens a step ([`super::draft`]), each the pick a plain step makes there.
//!
//! A load of several lanes is served by [`super::lanes`].
//!
//! The parent plans the load from the checkpoint alone and refuses what Direct does not serve
//! before the card is touched.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::draft::{policy, COUNTS};
use super::reuse::{Prompts, State};
use super::runtime::{describe, describe_tiled, Engine, Model, Options};
use crate::engine::direct_batch_pick::{take_rows, Block, HostRows, Lane, StepRows, Stopped, Taken};
use crate::engine::direct_batch_worker::{self, BatchLaneAdmit, BatchLaneServer, BatchLaneStepResult, Environment, Features, LaneServer, Reply, Stepped, WorkerProfile};
use crate::engine::direct_lanes::{lanes_config, LaneKeep};
use crate::engine::direct_prefix::{Kept, MAX_SLOTS};
use crate::engine::mem_report::MemReport;
use crate::engine::qwen3::prefix_cache::PrefixStats;
use crate::engine::qwen3::spec::{readout::SpecInfo, SpecConfig, SpecMethod, WidthPolicy};
use crate::synapse::ffi::SynDataType;
use crate::engine::{direct_close::Failed, direct_hbm, direct_owner, rope::RopeScaling, EngineConfig, GenEngine, GenReport};
use crate::live_profile::{part, Phase};
use std::path::Path;
use std::time::Instant;

const PROFILE: WorkerProfile = WorkerProfile {
    version: u64::from_le_bytes(*b"IK2DRAFT"),
    worker_arg: "--ik2-direct-worker",
    long_name: "Inkling 2 Direct",
    short_name: "Inkling 2",
    environment: Environment::Routed,
    predicted_position: false,
    dense_conversion: true,
};

/// The draft counts `cfg` asks for (`None`: a load without the drafter; empty: [`COUNTS`]).
// TODO(rusty-bends-overhaul): every count is at least 1, and a drafter that is not the checkpoint's
// own is refused.
fn draft_counts(cfg: &EngineConfig) -> Reply<Option<Vec<u64>>> {
    let Some(SpecConfig { method, draft_k }) = &cfg.spec else { return Ok(None) };
    let own = match method {
        SpecMethod::Mtp { tree: None, reference, .. } => reference.is_empty(),
        // (how a worker is told)
        SpecMethod::Assistant { draft_model } => *draft_model == cfg.model_dir,
        _ => false,
    };
    if !own || draft_k.contains(&0) {
        return Err("Inkling 2 Direct drafts with the checkpoint's own drafter alone: --spec mtp with --draft-k 1 to 7".into());
    }
    if [cfg.step.draft_fp8, cfg.step.draft_head_fp8].contains(&Some(true)) || cfg.step.draft_fp8_calibrate.is_some() {
        return Err("Inkling 2 Direct runs its drafter in BF16: --draft-fp8, --draft-head fp8 and --draft-fp8-calibrate are not there yet (#425)".into());
    }
    Ok(Some(draft_k.clone()))
}

/// What a served load is asked for, from the server's configuration.
fn options(cfg: &EngineConfig, h6: &Path, parent: Option<u32>) -> Reply<Options> {
    crate::engine::fp8_graph::require_bf16_or_converted(cfg, PROFILE.long_name)?;
    let draft = draft_counts(cfg)?.is_some();
    direct_batch_worker::text_only(&EngineConfig { spec: None, ..cfg.clone() }, PROFILE.long_name)?;
    super::runtime::fp8_experts(cfg.precision)?;
    if matches!(cfg.rope_scaling, RopeScaling::Yarn(_)) {
        return Err("Inkling 2 has relative positions: --rope-scaling yarn does not apply".into());
    }
    Ok(Options {
        model_dir: cfg.model_dir.clone(),
        kernels_dir: cfg.kernels_dir.clone(),
        h6: h6.to_path_buf(),
        precision: cfg.precision,
        max_ctx: cfg.max_ctx,
        hbm_budget: direct_hbm::limit()?,
        draft,
        lanes: cfg.lanes.max(1) as usize,
        keep: LaneKeep::default(),
        verbose: std::env::var_os("GAUDIUM_DIRECT_STEP_PROF").is_some(),
        parent,
    })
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
// TODO(rusty-bends-overhaul): the plan takes no more than the card's budget, and a worker told its
// parent's kept counts makes the same one.
fn lanes_of(cfg: &EngineConfig, options: Options) -> Reply<(Options, Model)> {
    if cfg.probes_file.is_some() {
        return Err("Inkling 2 Direct runs probes on one lane (--parallel 1)".into());
    }
    let sized = |c: &EngineConfig| -> Reply<(Options, Model)> {
        // (a chunk of the caches grows with the context, and a shelf has whole ones)
        let mut o = Options { max_ctx: c.max_ctx, ..options.clone() };
        let chunk = super::runtime::chunk_of(&o)?;
        o.keep = LaneKeep::of(c, chunk);
        if c.direct_tall == Some(true) {
            let m = describe_tiled(&o, true)?;
            return Ok((o, m));
        }
        let m = describe(&o)?;
        Ok((o, m))
    };
    let asked = cfg.prefix_slots.max(cfg.prompt_store.is_some().into()).min(MAX_SLOTS);
    let c = lanes_config(cfg, options.hbm_budget, asked, true, |c| sized(c)?.1.plan.serving_bytes()).map_err(|e| format!("Inkling 2 Direct: {e}"))?;
    sized(&c)
}

/// Plans the load of `cfg` without the card, or says what Direct does not serve of it.
// TODO(rusty-bends-overhaul): a worker told its parent's kept counts plans the same bytes.
pub(super) fn admit(cfg: &EngineConfig, h6: &Path, parent: Option<u32>) -> Reply<Admitted> {
    let options = options(cfg, h6, parent)?;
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
        State::planned(&model.d, &model.plan)?.plan_kept(cfg, model.plan.serving_bytes()?, direct_hbm::limit().ok())?
    };
    let (report, total) = model.plan.mem_report(&model.d, &kept)?;
    Ok(Admitted { options, model, kept, counts, report, total })
}

/// The HBM a load of `cfg` reserves: the plan its worker allocates.
pub fn serving_bytes(cfg: &EngineConfig) -> Reply<u64> {
    Ok(admit(cfg, Path::new(""), None)?.total)
}

/// One loaded model and its one lane.
pub(crate) struct Server {
    engine: Engine,
    prompts: Prompts,
    /// The draft counts of the load.
    counts: Vec<u64>,
    /// The request, and what chooses the drafts of its steps (`None`: it makes none).
    lane: Option<Lane<i32, Option<WidthPolicy>>>,
    /// The drafts the last step checked.
    drafted: Vec<i32>,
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
}

/// The draft counts of a request that a load of `max_ctx` positions with `counts` serves, or why it does
/// not: the request ends with it, and the model stays.
// TODO(rusty-bends-overhaul): an admitted prompt is non-empty, leaves room for one generated token and
// names only rows of the embedding.
fn served(a: &BatchLaneAdmit, max_ctx: u64, vocab: u64, counts: &[u64]) -> Reply<Vec<u64>> {
    let n = a.prompt.len();
    if n == 0 || n as u64 >= max_ctx {
        return Err(format!("Inkling 2 Direct: a prompt of {n} tokens does not fit a context of {max_ctx}"));
    }
    if let Some(why) = crate::engine::direct_lanes::outside(&a.prompt, vocab as usize) {
        return Err(why);
    }
    crate::engine::qwen4::direct::validate_sampler(&a.params)?;
    direct_batch_worker::request_widths(counts, &a.params)
}

impl Server {
    /// Takes the request, or says why this load cannot serve it; the card has not run for it then.
    fn admit(&mut self, a: BatchLaneAdmit) -> Reply<Option<String>> {
        if a.lane != 0 || self.lane.is_some() {
            return Err(format!("Inkling 2 Direct: lane {} is not free", a.lane));
        }
        let (max_ctx, vocab) = (self.engine.model.plan.max_ctx, self.engine.model.spec.vocab);
        let counts = match served(&a, max_ctx, vocab, &self.counts) {
            Ok(counts) => counts,
            Err(why) => return Ok(Some(why)),
        };
        let drafts = policy(&counts);
        self.engine.owner.admit(0, a.prompt.len());
        let started = Instant::now();
        let (session, lease) = self.engine.card();
        let from = self.prompts.admit(session, &a.prompt, a.params.cache_prompt, &|| lease.verify().map_err(|e| e.to_string()))?;
        self.engine.owner.live.set_cached(from.resume);
        let at = from.resume as usize;
        let mut lane = Lane::new(a.prompt, a.params, drafts);
        (lane.pos, lane.started, lane.reused) = (at, started, [at, from.lcp as usize]);
        self.engine.follow = lane.auxiliary.is_some();
        self.lane = Some(lane);
        Ok(None)
    }

    /// Ends the lane: its report, with what it took over from an earlier prompt.
    fn finish(&mut self, eos: bool, cancelled: bool) -> Option<GenReport> {
        let lane = self.lane.take()?;
        self.engine.owner.retire(0);
        let method = METHODS[usize::from(lane.auxiliary.is_some())];
        let mut r = lane.finish(method, eos, cancelled);
        r.park = self.prompts.park_last();
        if r.ttft_ms > 0.0 {
            r.prefill_tok_s = (r.prompt_tokens as f64 - r.reused_tokens as f64) / (r.ttft_ms / 1000.0);
        }
        Some(r)
    }

    /// Reads the next prompt tile and keeps the state behind it where that is due; the arg-max of
    /// the prompt's last row.
    fn read(&mut self) -> Result<Option<i32>, Failed> {
        let st = self.lane.as_mut().ok_or("a prompt tile without a lane")?;
        let from = st.pos as u64;
        let (next, token) = self.engine.prefill_tile(&st.prompt, from).inspect_err(|_| self.prompts.failed())?;
        st.pos = next as usize;
        let (session, lease) = self.engine.card();
        self.prompts.read(session, from, next, &|| lease.verify().map_err(|e| e.to_string()))?;
        Ok(token)
    }

    /// The step of the lane behind its prompt: a plain one, or one with drafts where the request
    /// makes them and the context has room for the block. Its drafts, and the card's choice behind
    /// the last token and every draft.
    fn decode(&mut self) -> Result<(Vec<i32>, Vec<i32>), Failed> {
        let lane = self.lane.as_ref().ok_or("a step without a lane")?;
        let (made, pos) = (lane.generated.len(), lane.pos as u64);
        let last = *lane.generated.last().ok_or("a decoding lane without a token")?;
        // A forced token and the last one of a reply are no draft's to guess.
        let forced = lane.params.force_tokens.as_ref().is_some_and(|f| made < f.len());
        let left = lane.params.max_new.saturating_sub(made as u64);
        let room = if forced || left <= 1 { 0 } else { self.engine.drafts_at(pos) as u64 };
        match self.engine.choose(None, lane.auxiliary.as_ref(), pos, room as usize, left as usize) {
            0 => Ok((Vec::new(), vec![self.engine.step(last, pos)?])),
            n => self.engine.draft_step(last, pos, n),
        }
    }

    /// The request ends without its next token: what the step gives of it.
    // TODO(rusty-bends-overhaul): behind scores that are not finite no later prompt goes on from a row of
    // this one.
    fn stop(&mut self, why: Stopped, tokens: Vec<(usize, i32)>) -> BatchLaneStepResult {
        let report = self.finish(false, true);
        match why {
            Stopped::ByParent => BatchLaneStepResult { tokens, dones: report.map(|r| (0, r)).into_iter().collect(), ..Default::default() },
            Stopped::Refused(why) => {
                self.prompts.failed();
                BatchLaneStepResult { tokens, refused: vec![(0, why.into())], ..Default::default() }
            }
        }
    }

    /// One prompt tile or one decode step of the lane, and the tokens it made.
    fn advance(&mut self, host: &mut HostRows<'_>) -> Result<BatchLaneStepResult, Failed> {
        let Some(st) = self.lane.as_mut() else { return Ok(Default::default()) };
        st.stepped();
        self.drafted.clear();
        let reading = st.pos < st.prompt.len();
        let (drafts, picks) = if reading {
            let token = self.read()?;
            let st = self.lane.as_ref().expect("the lane is live");
            let Some(t) = token else {
                self.engine.owner.advanced(0, st.pos, st.started.elapsed());
                return Ok(Default::default());
            };
            (Vec::new(), vec![t])
        } else {
            let input = self.lane.as_ref().map_or(0, |l| l.pos);
            let (session, lease) = self.engine.card();
            self.prompts.before_step(session, input as u64, &|| lease.verify().map_err(|e| e.to_string()))?;
            part(Phase::Verify);
            self.decode()?
        };
        part(Phase::Readout);
        let st = self.lane.as_mut().expect("the lane is live");
        let at = st.pos - usize::from(reading);
        let (vocab, limit) = (self.engine.model.spec.vocab as usize, self.engine.model.plan.max_ctx as usize + 1);
        let ends = self.engine.model.eos.clone();
        let block = Block { at, drafts: &drafts, vocab, limit, eos: &ends };
        let taken = take_rows(0, st, block, &mut Readout { engine: &mut self.engine, picks: &picks }, host).map_err(|e| e.at("Inkling 2 Direct"))?;
        part(Phase::Other);
        let Taken { tokens, eos, full, stopped, .. } = taken;
        if !drafts.is_empty() && !tokens.is_empty() {
            st.drafts.step(drafts.len(), tokens.len() - 1);
            self.engine.kept(tokens.len());
        }
        if let Some(p) = st.auxiliary.as_mut().filter(|_| !reading && !tokens.is_empty()) {
            p.observe_acceptance(drafts.len() as u64, tokens.len() - 1);
        }
        self.engine.owner.drafted(drafts.len());
        self.drafted = drafts;
        st.pos = at + tokens.len().max(1);
        self.engine.owner.advanced(0, st.pos, st.started.elapsed());
        let tokens = tokens.into_iter().map(|t| (0, t)).collect();
        if let Some(why) = stopped {
            return Ok(self.stop(why, tokens));
        }
        let done = if eos || full { self.finish(eos, false) } else { None };
        Ok(BatchLaneStepResult { tokens, dones: done.map(|r| (0, r)).into_iter().collect(), ..Default::default() })
    }
}

impl LaneServer for Server {
    fn hbm_bytes(&self) -> [u64; 5] {
        self.engine.owner.ledger
    }

    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.prompts.stats()
    }

    fn idle(&mut self, stop: &mut dyn FnMut() -> bool) -> Reply<()> {
        let (session, lease) = self.engine.card();
        self.prompts.idle(session, stop, &|| lease.verify().map_err(|e| e.to_string()))
    }

    fn prompt_rows(&self) -> Option<[u64; 2]> {
        self.lane.as_ref().map(|l| [l.pos.min(l.prompt.len()) as u64, l.reused[0] as u64])
    }

    fn take_drafts(&mut self) -> Vec<i32> {
        std::mem::take(&mut self.drafted)
    }

    fn clear_all(&mut self) {
        self.prompts.dropped();
        self.engine.owner.clear();
        self.lane = None;
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], mut host: HostRows<'_>) -> Stepped {
        let mut dones = Vec::new();
        if cancels.contains(&0) {
            if let Some(st) = &self.lane {
                // Keep what was read for the request that asks again.
                let (session, lease) = self.engine.card();
                self.prompts.stopped(session, st.pos as u64, &|| lease.verify().map_err(|e| e.to_string()))?;
            }
            dones.extend(self.finish(false, true).map(|r| (0, r)));
        }
        let mut refused = Vec::new();
        for a in admits {
            let lane = a.lane;
            refused.extend(self.admit(a)?.map(|why| (lane, why)));
        }
        let step = self.advance(&mut host)?;
        dones.extend(step.dones);
        refused.extend(step.refused);
        self.engine.owner.completed();
        Ok(BatchLaneStepResult { tokens: step.tokens, dones, refused, ..Default::default() })
    }
}

impl BatchLaneServer for Server {
    fn open_with_parent(cfg: &EngineConfig, h6: &Path, _lanes: u32, parent: Option<u32>) -> Reply<Self> {
        let Admitted { options, model, kept, counts, report, total } = admit(cfg, h6, parent)?;
        report.log_plan();
        let mut engine = Engine::open(&options, model, &kept)?;
        if !report.matches_plan(total) || report.totals() != engine.owner.ledger {
            return Err("Inkling 2 Direct memory plan changed during loading".into());
        }
        let prompts = match engine.prompts(cfg, &kept) {
            Ok(p) => p,
            Err(e) => return Err(direct_owner::load_failed(e, engine.close())),
        };
        engine.owner.live.set_phase("idle", "ready");
        Ok(Self { engine, prompts, counts, lane: None, drafted: Vec::new() })
    }

    fn close(mut self) -> Reply<()> {
        self.engine.close()
    }
}

/// Starts the worker `cfg` describes, after the parent planned the load: a configuration Direct
/// does not serve is refused here, before the card.
pub(crate) fn start_with_grant(cfg: &EngineConfig, h6: &Path, grant: direct_owner::Grant<'_>) -> Reply<Box<dyn GenEngine>> {
    if let Some(store) = &cfg.prompt_store {
        crate::prompt_store::Store::check_dir(store)?;
    }
    direct_owner::check_routed_images()?;
    crate::nic::options::untapped_reason(PROFILE.long_name, "its step taps are not wired yet")?;
    let Admitted { model, kept, counts, report, total, .. } = admit(cfg, h6, None)?;
    // The worker opens what was admitted here, not what it would plan itself.
    let mut cfg = cfg.clone();
    let keep = model.plan.keep;
    (cfg.prefix_slots, cfg.park_told) = if model.plan.lanes > 1 {
        (keep.slots, Some((keep.shelves, keep.rows)))
    } else {
        (kept.slots, Some(kept.park.map_or((0, 0), |p| (p.slots, p.slot_rows()))))
    };
    let drafter = (!counts.is_empty()).then_some(SpecInfo { method: METHODS[1], draft_k: counts, samples: true, tree: None, drafter_matrix: Some(SynDataType::Bf16) });
    let features = Features { drafter, lanes_draft: true, ..Default::default() };
    direct_batch_worker::start_featured(PROFILE, &cfg, h6, features, grant, |_, _| Ok((model.spec, report, total)))
}

/// Opens an Inkling 2 load on Direct-SCAL with the H6 tables at `h6`.
pub fn load(cfg: &EngineConfig, h6: &Path) -> Reply<Box<dyn GenEngine>> {
    start_with_grant(cfg, h6, None)
}

pub fn serve_worker() -> Reply<()> {
    direct_batch_worker::serve_worker_in(PROFILE, |o, serve| {
        if o.cfg.lanes > 1 {
            direct_batch_worker::open_serve_close::<super::lanes::Server>(o, serve)
        } else {
            direct_batch_worker::open_serve_close::<Server>(o, serve)
        }
    })
}

#[test]
fn the_worker_profile_is_its_own() {
    assert_eq!(PROFILE.version, u64::from_le_bytes(*b"IK2DRAFT"));
    assert_eq!(PROFILE.worker_arg, "--ik2-direct-worker");
    assert!(PROFILE.environment == Environment::Routed && PROFILE.dense_conversion);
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
