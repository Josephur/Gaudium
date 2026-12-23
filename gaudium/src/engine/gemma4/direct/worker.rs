//! Gemma 4 Direct behind the shared Direct worker link ([`direct_batch_worker`]).
//!
//! A Direct-SCAL owner cannot share a process with Synapse, so every Gemma 4 Direct load, from
//! the CLI or a routed server, runs in a child process that holds the session. The parent owns
//! penalties, grammars and log-probabilities: a request that uses them gets each logits row
//! sent back to be picked there ([`HostRows`]).
use super::engine::{admit, Admitted};
use super::runtime::{report, Resident};
use crate::engine::direct_batch_pick::{HostRows, Lane, Picks};
use crate::engine::direct_batch_worker::{
    self, BatchLaneAdmit, BatchLaneServer, BatchLaneStepResult, Reply, WorkerProfile,
};
use crate::engine::direct_owner::{self, Owner};
use crate::engine::{EngineConfig, GenEngine};
use std::path::Path;
use std::time::Instant;

const PROFILE: WorkerProfile = WorkerProfile {
    version: u64::from_le_bytes(*b"G4DRAW01"),
    worker_arg: "--g4-direct-worker",
    long_name: "Gemma 4 Direct",
    short_name: "Gemma 4",
    stock_environment: true,
    predicted_position: false,
    dense_conversion: false,
};

const METHOD: &str = "k0";

/// The card-memory size of this host's card, when it reports one.
fn card_bytes() -> Option<u64> {
    crate::media::probe::probe_hw_media().map(|p| p.dram_size_bytes).filter(|&b| b > 0)
}

/// Starts a Gemma 4 Direct worker for `cfg`; `grant` is the routed server's card queue.
pub(crate) fn start_with_grant(cfg: &EngineConfig, h6: &Path, grant: direct_owner::Grant<'_>) -> Reply<Box<dyn GenEngine>> {
    direct_batch_worker::start_with_grant(PROFILE, cfg, h6, None, grant, |cfg, _| {
        let Admitted { spec, report, total, .. } = admit(cfg, card_bytes())?;
        Ok((spec, report, total))
    })
}

/// Opens a Gemma 4 load on Direct-SCAL with the H6 tables at `h6`.
pub fn load(cfg: &EngineConfig, h6: &Path) -> Reply<Box<dyn GenEngine>> {
    start_with_grant(cfg, h6, None)
}

/// The child side of [`start_with_grant`] (`gaudium --g4-direct-worker`).
pub fn serve_worker() -> Reply<()> {
    direct_batch_worker::serve_worker::<Server>(PROFILE)
}

/// The session and the one request it runs. The session is declared before the owner so the
/// card grant and the reporter outlive its last drain.
struct Server {
    resident: Resident,
    owner: Owner,
    eos: Vec<i32>,
    ctx: usize,
    vocab: usize,
    lane: Option<Lane<u32>>,
}

impl BatchLaneServer for Server {
    fn open_with_parent(cfg: &EngineConfig, h6: &Path, _lanes: u32, parent: Option<u32>) -> Reply<Self> {
        let adm = admit(cfg, card_bytes())?;
        let owner = Owner::open(&cfg.model_dir, 1, &adm.report, parent)?;
        let opened = Resident::open(&adm.spec, &adm.d, &cfg.model_dir, &cfg.kernels_dir, h6, adm.ctx, &owner.live, &owner.lease);
        let resident = opened.map_err(|e| {
            owner.live.set_phase("idle", "Gemma 4 Direct load failed");
            format!("Gemma 4 Direct load: {e}")
        })?;
        // The layout the session built is the one the parent admitted, byte for byte.
        match report(&resident.layout) {
            Ok((r, total)) if r.matches_plan(adm.total) && total == adm.total && r.totals() == owner.ledger => {
                r.log_plan();
                r.publish_live(&owner.live);
            }
            _ => {
                let _ = resident.close();
                owner.live.set_phase("idle", "Gemma 4 Direct load failed");
                return Err("Gemma 4 Direct memory plan changed during loading".into());
            }
        }
        owner.live.set_phase("idle", "ready");
        let (ctx, vocab) = (adm.ctx as usize, adm.d.vocab as usize);
        Ok(Self { resident, owner, eos: adm.eos, ctx, vocab, lane: None })
    }

    fn hbm_bytes(&self) -> [u64; 5] {
        self.owner.ledger
    }

    fn clear_all(&mut self) {
        self.lane = None;
        self.owner.clear();
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], mut host: HostRows<'_>) -> Reply<BatchLaneStepResult> {
        let mut dones = Vec::new();
        if cancels.contains(&0) {
            if let Some(lane) = self.lane.take() {
                self.owner.retire(0);
                dones.push((0, lane.finish(METHOD, false, true)));
            }
        }
        for a in admits {
            if a.lane != 0 || self.lane.is_some() {
                return Err("Gemma 4 Direct runs one request at a time".into());
            }
            let prompt = check_prompt(&a.prompt, self.ctx, self.vocab)?;
            let mut params = a.params;
            // The family's draw (`gemma4::draw_params`), on every backend.
            (params.coupled, params.draft_trunc) = (true, true);
            self.owner.admit(0, prompt.len());
            self.lane = Some(Lane::new(prompt, params, ()));
        }
        let Some(lane) = self.lane.as_mut() else {
            self.owner.completed();
            return Ok(BatchLaneStepResult { tokens: Vec::new(), dones });
        };
        let (r, owner) = (&mut self.resident, &mut self.owner);
        lane.launches += 1;
        if lane.pos < lane.prompt.len() {
            // One submission of prompt tiles per call: a cancellation waits for no more than that.
            lane.pos = r.prompt_tiles(&lane.prompt, lane.pos, true, &owner.lease).map_err(|e| format!("prompt row {}: {e}", lane.pos))?;
            if lane.pos < lane.prompt.len() {
                owner.advanced(0, lane.pos, lane.started.elapsed());
                owner.completed();
                return Ok(BatchLaneStepResult { tokens: Vec::new(), dones });
            }
        } else {
            r.step(lane.pos as u32, &owner.lease).map_err(|e| format!("decode position {}: {e}", lane.pos))?;
            lane.pos += 1;
        }
        // The input position whose readout picks the next token.
        let at = lane.pos - 1;
        let forced = lane.params.force_tokens.as_ref().and_then(|f| f.get(lane.generated.len())).copied();
        let mut picks = Picks::default();
        picks.add(0, lane, at, &host)?;
        let mut picked = [0i32];
        let greedy = !picks.greedy.is_empty();
        let mut rejected = false;
        if greedy {
            picked[0] = r.token().map_err(|e| format!("readout: {e}"))? as i32;
        } else if picks.needs_rows() {
            let raw = r.logits().map_err(|e| format!("logits: {e}"))?;
            rejected = !picks.resolve(&raw, self.vocab, self.vocab, &mut host, &mut picked)?.is_empty();
        }
        let now = Instant::now();
        owner.advanced(0, at + 1, now.duration_since(lane.started));
        if rejected {
            let lane = self.lane.take().ok_or("inactive host lane")?;
            owner.retire(0);
            dones.push((0, lane.finish(METHOD, false, true)));
            owner.completed();
            return Ok(BatchLaneStepResult { tokens: Vec::new(), dones });
        }
        let tok = forced.unwrap_or(picked[0]);
        if tok < 0 || tok as usize >= self.vocab {
            return Err(format!("Gemma 4 Direct token {tok} outside the vocabulary"));
        }
        // The card holds its own argmax; any other choice is the next step's input.
        if forced.is_some() || !greedy {
            r.set_token(tok as u32).map_err(|e| format!("write token: {e}"))?;
        }
        lane.first_tok_at.get_or_insert(now);
        lane.generated.push(tok);
        let eos = lane.params.stop_on_eos && (self.eos.contains(&tok) || lane.params.extra_eos_ids.contains(&tok));
        let full = lane.generated.len() as u64 >= lane.params.max_new || lane.prompt.len() + lane.generated.len() >= self.ctx;
        if eos || full {
            let lane = self.lane.take().ok_or("inactive lane")?;
            owner.retire(0);
            dones.push((0, lane.finish(METHOD, eos, false)));
        }
        owner.completed();
        Ok(BatchLaneStepResult { tokens: vec![(0, tok)], dones })
    }

    fn close(self) -> Reply<()> {
        let Self { resident, owner, .. } = self;
        let closed = resident.close().map_err(|e| format!("close Gemma 4 Direct: {e}"));
        owner.live.set_phase("idle", "closed");
        closed
    }
}

// TODO(rusty-bends-overhaul): an admitted prompt is nonempty, leaves the load room for its
// first token and names only rows of the embedding table.
/// The prompt as embedding rows, refused when it is empty, fills the load or leaves the vocabulary.
fn check_prompt(prompt: &[i32], ctx: usize, vocab: usize) -> Reply<Vec<u32>> {
    if prompt.is_empty() || prompt.len() >= ctx {
        return Err(format!("Gemma 4 Direct takes prompts of 1 to {} tokens, not {}", ctx - 1, prompt.len()));
    }
    prompt
        .iter()
        .map(|&t| u32::try_from(t).ok().filter(|&t| (t as usize) < vocab).ok_or(format!("token id {t} outside the vocabulary")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompts_are_refused_when_empty_too_long_or_out_of_vocabulary() {
        assert_eq!(check_prompt(&[2, 3], 4096, 10).unwrap(), vec![2, 3]);
        assert!(check_prompt(&[], 4096, 10).is_err());
        assert!(check_prompt(&[1; 4096], 4096, 10).is_err());
        assert!(check_prompt(&[1; 4095], 4096, 10).is_ok());
        assert!(check_prompt(&[10], 4096, 10).is_err());
        assert!(check_prompt(&[-1], 4096, 10).is_err());
    }

    #[test]
    fn the_worker_profile_is_its_own() {
        assert_eq!(PROFILE.version, u64::from_le_bytes(*b"G4DRAW01"));
        assert_eq!(PROFILE.worker_arg, "--g4-direct-worker");
        assert!(!PROFILE.dense_conversion && !PROFILE.predicted_position);
    }
}
