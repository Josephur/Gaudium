//! The served Direct Inkling 2 owner: a worker process that holds the card and serves one lane
//! through the shared Direct batch link ([`direct_batch_worker`]). The prompt is read one prompt
//! tile per call, so a cancellation or a new admission waits at most one tile; the arg-max comes
//! from the card, and a sampled, constrained or penalised request or one that asks for logprobs
//! reads the soft-capped logits row through the shared readout ([`Picks`]). A prompt that begins like
//! an earlier one starts behind what both share ([`super::reuse`]).
//!
//! The parent plans the load from the checkpoint alone and refuses what Direct does not serve
//! before the card is touched.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::reuse::{Prompts, State};
use super::runtime::{describe, Engine, Model, Options};
use crate::engine::direct_batch_pick::{HostRows, Lane, Picks};
use crate::engine::direct_batch_worker::{self, BatchLaneAdmit, BatchLaneServer, BatchLaneStepResult, Environment, LaneServer, Reply, WorkerProfile};
use crate::engine::direct_prefix::Kept;
use crate::engine::mem_report::MemReport;
use crate::engine::qwen3::prefix_cache::{Plan as Reused, PrefixStats};
use crate::engine::{direct_hbm, direct_owner, rope::RopeScaling, EngineConfig, GenEngine, GenReport};
use crate::live_profile::{part, Phase};
use std::path::Path;
use std::time::Instant;

const PROFILE: WorkerProfile = WorkerProfile {
    version: u64::from_le_bytes(*b"IK2DRAW2"),
    worker_arg: "--ik2-direct-worker",
    long_name: "Inkling 2 Direct",
    short_name: "Inkling 2",
    environment: Environment::Routed,
    predicted_position: false,
    dense_conversion: true,
};

/// What a served load is asked for, from the server's configuration.
fn options(cfg: &EngineConfig, h6: &Path, parent: Option<u32>) -> Reply<Options> {
    if cfg.lanes > 1 {
        return Err(format!("Inkling 2 Direct serves one lane; {} were asked for (#425)", cfg.lanes));
    }
    crate::engine::fp8_graph::require_bf16_or_converted(cfg, PROFILE.long_name)?;
    direct_batch_worker::text_only(cfg, PROFILE.long_name)?;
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
        verbose: false,
        parent,
    })
}

/// A load the card holds: the model with its plan, what it keeps of earlier prompts, and the bytes
/// of both.
struct Admitted {
    options: Options,
    model: Model,
    kept: Kept,
    report: MemReport,
    total: u64,
}

/// Plans the load of `cfg` without the card, or says what Direct does not serve of it.
// TODO(rusty-bends-overhaul): a worker told its parent's kept counts plans the same bytes.
fn admit(cfg: &EngineConfig, h6: &Path, parent: Option<u32>) -> Reply<Admitted> {
    let options = options(cfg, h6, parent)?;
    let model = describe(&options)?;
    let state = State::planned(&model.d, &model.plan)?;
    let kept = state.plan_kept(cfg, model.plan.serving_bytes()?, direct_hbm::limit().ok())?;
    let (report, total) = model.plan.mem_report(&kept)?;
    Ok(Admitted { options, model, kept, report, total })
}

/// The HBM a load of `cfg` reserves: the plan its worker allocates.
pub fn serving_bytes(cfg: &EngineConfig) -> Reply<u64> {
    Ok(admit(cfg, Path::new(""), None)?.total)
}

/// One loaded model and its one lane.
pub(crate) struct Server {
    engine: Engine,
    prompts: Prompts,
    /// The request, and what it started from.
    lane: Option<Lane<i32, Reused>>,
}

const METHOD: &str = "direct";

impl Server {
    fn admit(&mut self, a: BatchLaneAdmit) -> Reply<()> {
        let (max_ctx, vocab) = (self.engine.model.plan.max_ctx, self.engine.model.spec.vocab);
        if a.lane != 0 || self.lane.is_some() {
            return Err(format!("Inkling 2 Direct: lane {} is not free", a.lane));
        }
        // TODO(rusty-bends-overhaul): an admitted prompt is non-empty, leaves room for one
        // generated token and names only rows of the embedding.
        if a.prompt.is_empty() || a.prompt.len() as u64 >= max_ctx || a.prompt.iter().any(|&t| t < 0 || t as u64 >= vocab) {
            return Err(format!("Inkling 2 Direct: a prompt of {} tokens does not fit a context of {max_ctx}", a.prompt.len()));
        }
        self.engine.owner.admit(0, a.prompt.len());
        let started = Instant::now();
        let (session, lease) = self.engine.card();
        let from = self.prompts.admit(session, &a.prompt, a.params.cache_prompt, &|| lease.verify().map_err(|e| e.to_string()))?;
        self.engine.owner.live.set_cached(from.resume);
        let at = from.resume as usize;
        let mut lane = Lane::new(a.prompt, a.params, from);
        (lane.pos, lane.started) = (at, started);
        self.lane = Some(lane);
        Ok(())
    }

    /// Ends the lane: its report, with what it took over from an earlier prompt.
    fn finish(&mut self, eos: bool, cancelled: bool) -> Option<GenReport> {
        let lane = self.lane.take()?;
        self.engine.owner.retire(0);
        let (resume, common) = (lane.auxiliary.resume, lane.auxiliary.lcp);
        let mut r = lane.finish(METHOD, eos, cancelled);
        (r.reused_tokens, r.prefix_common, r.park) = (resume, common, self.prompts.park_last());
        if r.ttft_ms > 0.0 {
            r.prefill_tok_s = (r.prompt_tokens as f64 - resume as f64) / (r.ttft_ms / 1000.0);
        }
        Some(r)
    }

    /// Reads the next prompt tile and keeps the state behind it where that is due; the arg-max of
    /// the prompt's last row.
    fn read(&mut self) -> Reply<Option<i32>> {
        let st = self.lane.as_mut().ok_or("a prompt tile without a lane")?;
        let from = st.pos as u64;
        let (next, token) = self.engine.prefill_tile(&st.prompt, from).inspect_err(|_| self.prompts.failed())?;
        st.pos = next as usize;
        let (session, lease) = self.engine.card();
        self.prompts.read(session, from, next, &|| lease.verify().map_err(|e| e.to_string()))?;
        Ok(token)
    }

    /// One prompt tile or one decode step of the lane, and the token it made, if any.
    fn advance(&mut self, host: &mut HostRows<'_>) -> Reply<(Vec<(usize, i32)>, Option<GenReport>)> {
        let Some(st) = self.lane.as_mut() else { return Ok((Vec::new(), None)) };
        st.stepped();
        let (input, argmax) = if st.pos < st.prompt.len() {
            let token = self.read()?;
            let st = self.lane.as_ref().expect("the lane is live");
            match token {
                Some(t) => (st.pos - 1, t),
                None => {
                    self.engine.owner.advanced(0, st.pos, st.started.elapsed());
                    return Ok((Vec::new(), None));
                }
            }
        } else {
            let input = st.pos;
            let last = *st.generated.last().ok_or("a decoding lane without a token")?;
            let (session, lease) = self.engine.card();
            self.prompts.before_step(session, input as u64, &|| lease.verify().map_err(|e| e.to_string()))?;
            part(Phase::Verify);
            let t = self.engine.step(last, input as u64)?;
            st.pos += 1;
            (input, t)
        };
        part(Phase::Readout);
        let st = self.lane.as_ref().expect("the lane is live");
        let mut picks = Picks::default();
        picks.add(0, st, input, host)?;
        let mut picked = [argmax];
        if picks.needs_rows() {
            let row = self.engine.logits_row()?;
            let raw: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            if !picks.resolve(&raw, row.len(), row.len(), host, &mut picked)?.is_empty() {
                // The parent refused the row (a constraint nothing satisfies): the lane ends.
                return Ok((Vec::new(), self.finish(false, true)));
            }
        }
        part(Phase::Other);
        let st = self.lane.as_mut().expect("the lane is live");
        let now = Instant::now();
        self.engine.owner.advanced(0, st.pos, now.duration_since(st.started));
        let tok = st.params.force_tokens.as_ref().and_then(|f| f.get(st.generated.len()).copied()).unwrap_or(picked[0]);
        st.first_tok_at.get_or_insert(now);
        st.generated.push(tok);
        let eos = st.params.stop_on_eos && (self.engine.model.eos.contains(&tok) || st.params.extra_eos_ids.contains(&tok));
        let full = st.generated.len() as u64 >= st.params.max_new || st.pos as u64 >= self.engine.model.plan.max_ctx;
        let done = if eos || full { self.finish(eos, false) } else { None };
        Ok((vec![(0, tok)], done))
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

    fn clear_all(&mut self) {
        self.prompts.failed();
        self.engine.owner.clear();
        self.lane = None;
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], mut host: HostRows<'_>) -> Reply<BatchLaneStepResult> {
        let mut dones = Vec::new();
        if cancels.contains(&0) {
            if let Some(st) = &self.lane {
                // Keep what was read for the request that asks again.
                let (session, lease) = self.engine.card();
                self.prompts.stopped(session, st.pos as u64, &|| lease.verify().map_err(|e| e.to_string()))?;
            }
            dones.extend(self.finish(false, true).map(|r| (0, r)));
        }
        for a in admits {
            self.admit(a)?;
        }
        let (tokens, done) = self.advance(&mut host)?;
        dones.extend(done.map(|r| (0, r)));
        self.engine.owner.completed();
        Ok(BatchLaneStepResult { tokens, dones, ..Default::default() })
    }
}

impl BatchLaneServer for Server {
    fn open_with_parent(cfg: &EngineConfig, h6: &Path, _lanes: u32, parent: Option<u32>) -> Reply<Self> {
        let Admitted { options, model, kept, report, total } = admit(cfg, h6, parent)?;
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
        Ok(Self { engine, prompts, lane: None })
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
    let Admitted { model, kept, report, total, .. } = admit(cfg, h6, None)?;
    // The worker opens what was admitted here, not what it would plan itself.
    let mut cfg = cfg.clone();
    cfg.prefix_slots = kept.slots;
    cfg.park_told = Some(kept.park.map_or((0, 0), |p| (p.slots, p.slot_rows())));
    direct_batch_worker::start_with_grant(PROFILE, &cfg, h6, None, grant, |_, _| Ok((model.spec, report, total)))
}

/// Opens an Inkling 2 load on Direct-SCAL with the H6 tables at `h6`.
pub fn load(cfg: &EngineConfig, h6: &Path) -> Reply<Box<dyn GenEngine>> {
    start_with_grant(cfg, h6, None)
}

pub fn serve_worker() -> Reply<()> {
    direct_batch_worker::serve_worker::<Server>(PROFILE)
}

#[test]
fn the_worker_profile_is_its_own() {
    assert_eq!(PROFILE.version, u64::from_le_bytes(*b"IK2DRAW2"));
    assert_eq!(PROFILE.worker_arg, "--ik2-direct-worker");
    assert!(PROFILE.environment == Environment::Routed && PROFILE.dense_conversion);
}
