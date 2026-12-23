//! The served Direct Inkling 2 owner: a worker process that holds the card and serves one lane
//! through the shared Direct batch link ([`direct_batch_worker`]). The prompt is read one prompt
//! tile per call, so a cancellation or a new admission waits at most one tile; the arg-max comes
//! from the card, and a sampled, constrained or penalised request or one that asks for logprobs
//! reads the soft-capped logits row through the shared readout ([`Picks`]).
//!
//! The parent plans the load from the checkpoint alone and refuses what Direct does not serve
//! before the card is touched.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::runtime::{describe, Engine, Options};
use crate::engine::direct_batch_pick::{HostRows, Lane, Picks};
use crate::engine::direct_batch_worker::{self, BatchLaneAdmit, BatchLaneServer, BatchLaneStepResult, LaneServer, Reply, WorkerProfile};
use crate::engine::{direct_owner, EngineConfig, GenEngine};
use std::path::Path;
use std::time::Instant;

const PROFILE: WorkerProfile = WorkerProfile {
    version: u64::from_le_bytes(*b"IK2DRAW1"),
    worker_arg: "--ik2-direct-worker",
    long_name: "Inkling 2 Direct",
    short_name: "Inkling 2",
    stock_environment: true,
    predicted_position: false,
    dense_conversion: false,
};

/// Device bytes a load may reserve: the card's HBM less the driver's own reserve.
pub(crate) const HBM_BUDGET: u64 = super::cli::DEFAULT_HBM_GIB << 30;

/// What a served load is asked for, from the server's configuration.
fn options(cfg: &EngineConfig, h6: &Path, parent: Option<u32>) -> Reply<Options> {
    if cfg.lanes > 1 {
        return Err(format!("Inkling 2 Direct serves one lane; {} were asked for (#425)", cfg.lanes));
    }
    Ok(Options {
        model_dir: cfg.model_dir.clone(),
        kernels_dir: cfg.kernels_dir.clone(),
        h6: h6.to_path_buf(),
        max_ctx: cfg.max_ctx,
        hbm_budget: HBM_BUDGET,
        verbose: false,
        parent,
    })
}

/// One loaded model and its one lane.
pub(crate) struct Server {
    engine: Engine,
    lane: Option<Lane<i32>>,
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
        self.lane = Some(Lane::new(a.prompt, a.params, ()));
        Ok(())
    }

    /// One prompt tile or one decode step of the lane, and the token it made, if any.
    fn advance(&mut self, host: &mut HostRows<'_>) -> Reply<(Vec<(usize, i32)>, Option<crate::engine::GenReport>)> {
        let Some(st) = self.lane.as_mut() else { return Ok((Vec::new(), None)) };
        st.launches += 1;
        let (input, argmax) = if st.pos < st.prompt.len() {
            let (next, token) = self.engine.prefill_tile(&st.prompt, st.pos as u64)?;
            st.pos = next as usize;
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
            let t = self.engine.step(last, input as u64)?;
            st.pos += 1;
            (input, t)
        };
        let mut picks = Picks::default();
        picks.add(0, st, input, host)?;
        let mut picked = [argmax];
        if picks.needs_rows() {
            let row = self.engine.logits_row()?;
            let raw: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            if !picks.resolve(&raw, row.len(), row.len(), host, &mut picked)?.is_empty() {
                // The parent refused the row (a constraint nothing satisfies): the lane ends.
                let st = self.lane.take().expect("the lane is live");
                self.engine.owner.retire(0);
                return Ok((Vec::new(), Some(st.finish(METHOD, false, true))));
            }
        }
        let st = self.lane.as_mut().expect("the lane is live");
        let now = Instant::now();
        self.engine.owner.advanced(0, st.pos, now.duration_since(st.started));
        let tok = st.params.force_tokens.as_ref().and_then(|f| f.get(st.generated.len()).copied()).unwrap_or(picked[0]);
        st.first_tok_at.get_or_insert(now);
        st.generated.push(tok);
        let eos = st.params.stop_on_eos && (self.engine.model.eos.contains(&tok) || st.params.extra_eos_ids.contains(&tok));
        let full = st.generated.len() as u64 >= st.params.max_new || st.pos as u64 >= self.engine.model.plan.max_ctx;
        let done = if eos || full {
            let st = self.lane.take().expect("the lane is live");
            self.engine.owner.retire(0);
            Some(st.finish(METHOD, eos, false))
        } else {
            None
        };
        Ok((vec![(0, tok)], done))
    }
}

impl LaneServer for Server {
    fn hbm_bytes(&self) -> [u64; 5] {
        self.engine.owner.ledger
    }

    fn clear_all(&mut self) {
        self.engine.owner.clear();
        self.lane = None;
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], mut host: HostRows<'_>) -> Reply<BatchLaneStepResult> {
        let mut dones = Vec::new();
        if cancels.contains(&0) {
            if let Some(st) = self.lane.take() {
                self.engine.owner.retire(0);
                dones.push((0, st.finish(METHOD, false, true)));
            }
        }
        for a in admits {
            self.admit(a)?;
        }
        let (tokens, done) = self.advance(&mut host)?;
        dones.extend(done.map(|r| (0, r)));
        self.engine.owner.completed();
        Ok(BatchLaneStepResult { tokens, dones })
    }
}

impl BatchLaneServer for Server {
    fn open_with_parent(cfg: &EngineConfig, h6: &Path, _lanes: u32, parent: Option<u32>) -> Reply<Self> {
        let o = options(cfg, h6, parent)?;
        let m = describe(&o)?;
        Ok(Self { engine: Engine::open(&o, m)?, lane: None })
    }

    fn close(mut self) -> Reply<()> {
        self.engine.close()
    }
}

/// Starts the worker `cfg` describes, after the parent planned the load: a configuration Direct
/// does not serve is refused here, before the card.
pub(crate) fn start_with_grant(cfg: &EngineConfig, h6: &Path, grant: direct_owner::Grant<'_>) -> Reply<Box<dyn GenEngine>> {
    direct_batch_worker::start_with_grant(PROFILE, cfg, h6, None, grant, |cfg, _lanes| {
        let m = describe(&options(cfg, h6, None)?)?;
        let (report, total) = m.plan.mem_report()?;
        Ok((m.spec, report, total))
    })
}

pub fn serve_worker() -> Reply<()> {
    direct_batch_worker::serve_worker::<Server>(PROFILE)
}

#[test]
fn the_worker_profile_is_its_own() {
    assert_eq!(PROFILE.version, u64::from_le_bytes(*b"IK2DRAW1"));
    assert_eq!(PROFILE.worker_arg, "--ik2-direct-worker");
    assert!(PROFILE.stock_environment && !PROFILE.dense_conversion);
}
