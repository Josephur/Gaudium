//! Gemma 4 Direct behind the shared Direct worker link ([`direct_batch_worker`]).
//!
//! A Direct-SCAL owner cannot share a process with Synapse, so every Gemma 4 Direct load, from
//! the CLI or a routed server, runs in a child process that holds the session. The parent owns
//! penalties, grammars and log-probabilities: a request that uses them gets each logits row
//! sent back to be picked there ([`HostRows`]).
use super::engine::{admit, card_bytes, Admitted};
use super::image::Placed;
use super::reuse::snapshots;
use super::runtime::{report, Beside, Resident, Tapping};
use crate::engine::direct_batch_pick::{HostRows, Lane, Picks};
use crate::engine::direct_batch_worker::{
    self, BatchLaneAdmit, BatchLaneServer, BatchLaneStepResult, Features, Reply, WorkerProfile,
};
use crate::engine::direct_image::{image_ids, image_runs, ImageLimits};
use crate::engine::direct_owner::{self, Owner};
use crate::engine::direct_prefix::Snapshots;
use crate::engine::qwen3::prefix_cache::{ImageId, Plan, PrefixStats};
use crate::engine::insight::direct::link::Ask;
use crate::engine::{EngineConfig, GenEngine, GenReport};
use crate::vision::{kept::KeptImages, PreparedImage, VisionReport, VisionSpec};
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

/// Starts a Gemma 4 Direct worker for `cfg`, on the staged NIC profile `nic` if one is given;
/// `grant` is the routed server's card queue.
pub(crate) fn start_with_grant(cfg: &EngineConfig, h6: &Path, nic: Option<&Path>, grant: direct_owner::Grant<'_>) -> Reply<Box<dyn GenEngine>> {
    let Admitted { spec, report, total, kept, taps, images, .. } = admit(cfg, card_bytes(), nic.is_some())?;
    let ask = taps.as_ref().map(|t| Ask::selected(Some(t), cfg.probes_file.as_deref())).transpose().map_err(|e| e.to_string())?;
    // The worker opens what was admitted here, not what it would plan itself.
    let mut cfg = cfg.clone();
    cfg.prefix_slots = kept.slots;
    cfg.park_told = Some(kept.park.map_or((0, 0), |p| (p.slots, p.slot_rows())));
    let vision = images.map(|(geo, _)| {
        // A request may hold what the image path plans for one.
        cfg.vision_max_tokens = geo.max_tokens;
        geo.spec
    });
    let features = Features { staged: nic, taps: ask, vision };
    direct_batch_worker::start_featured(PROFILE, &cfg, h6, features, grant, |_, _| Ok((spec, report, total)))
}

/// Opens a Gemma 4 load on Direct-SCAL with the H6 tables at `h6`.
pub fn load(cfg: &EngineConfig, h6: &Path, nic: Option<&Path>) -> Reply<Box<dyn GenEngine>> {
    start_with_grant(cfg, h6, nic, None)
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
    lane: Option<Lane<u32, Reuse>>,
    /// The positions of earlier prompts a request can start from.
    kept: Snapshots,
    vision: Option<Vision>,
}

/// The image input of a load.
struct Vision {
    spec: VisionSpec,
    limits: ImageLimits,
    /// The soft tokens of the last request's images.
    encoded: KeptImages,
    /// The next request's images.
    next: Vec<PreparedImage>,
    report: Option<VisionReport>,
}

/// A request's side of prompt reuse: its tokens and images as the table compares them, its plan,
/// and where its images are.
struct Reuse {
    ids: Vec<i32>,
    images: Vec<ImageId>,
    plan: Plan,
    placed: Placed,
}

impl Server {
    /// Ends the request: its report, with what it took over from an earlier prompt.
    fn finish(&mut self, lane: Lane<u32, Reuse>, eos: bool, cancelled: bool) -> Reply<GenReport> {
        self.resident.tap_end().map_err(|e| format!("Direct taps: {e}"))?;
        self.owner.retire(0);
        let (resume, common) = (lane.auxiliary.plan.resume, lane.auxiliary.plan.lcp);
        let mut r = lane.finish(METHOD, eos, cancelled);
        r.reused_tokens = resume;
        r.prefix_common = common;
        r.park = self.kept.park_last();
        if r.ttft_ms > 0.0 {
            r.prefill_tok_s = (r.prompt_tokens as f64 - resume as f64) / (r.ttft_ms / 1000.0);
        }
        Ok(r)
    }

    /// The soft tokens of a request's images and the rows they take. An image that ends at or
    /// before row `resume` is in the caches already.
    fn encode(&mut self, images: Vec<PreparedImage>, blocks: Vec<(usize, usize)>, resume: usize) -> Reply<Placed> {
        let Some(v) = self.vision.as_mut().filter(|_| !images.is_empty()) else { return Ok(Placed::default()) };
        let started = Instant::now();
        let mut report = VisionReport { images: images.len(), ..Default::default() };
        report.patches = images.iter().map(|i| i.n_patches() as u64).sum();
        report.image_tokens = images.iter().map(|i| i.n_tokens() as u64).sum();
        // (the blocks are in prompt order, so the images to encode are the last ones)
        let held = blocks.iter().take_while(|&&(first, n)| first + n <= resume).count();
        let rest = images.into_iter().skip(held).collect::<Vec<_>>();
        let (r, lease) = (&mut self.resident, &self.owner.lease);
        let mut rows = vec![None; held];
        if !rest.is_empty() {
            let encode = |missing: &[&PreparedImage]| missing.iter().map(|im| r.encode_image(im, lease).map_err(|e| format!("encode an image: {e}"))).collect::<Reply<Vec<_>>>();
            let (soft, reused) = v.encoded.rows(rest, encode)?;
            report.reused_images = held + reused;
            rows.extend(soft.iter().map(|(_, rows)| Some(rows.clone())));
        } else {
            report.reused_images = held;
        }
        report.encode_ms = started.elapsed().as_secs_f64() * 1e3;
        v.report = Some(report);
        Ok(Placed { blocks, rows })
    }

    /// Runs the next tiles of the prompt, and keeps the state behind them where the plan asks.
    fn prompt(&mut self) -> Reply<()> {
        let lane = self.lane.as_mut().ok_or("inactive lane")?;
        let (r, lease) = (&mut self.resident, &self.owner.lease);
        let ran = (|| {
            let from = lane.pos as u64;
            lane.pos = r.prompt_tiles(&lane.prompt, &lane.auxiliary.placed, lane.pos, true, lease)?;
            self.kept.drained(&mut r.session, &lane.auxiliary.plan, from, lane.pos as u64, true, &|| lease.verify()).map(drop)
        })();
        if let Err(e) = ran {
            self.kept.failed();
            return Err(format!("prompt row {}: {e}", lane.pos));
        }
        if lane.pos == lane.prompt.len() {
            // Generation writes behind the prompt only, and never a kept position.
            self.kept.finished(&lane.auxiliary.ids, &lane.auxiliary.images, lane.pos as u64);
        }
        Ok(())
    }
}

impl BatchLaneServer for Server {
    fn open_with_parent(cfg: &EngineConfig, h6: &Path, _lanes: u32, parent: Option<u32>) -> Reply<Self> {
        let profile = direct_owner::staged_profile();
        let mut adm = admit(cfg, card_bytes(), profile.is_some())?;
        let owner = Owner::open(&cfg.model_dir, 1, &adm.report, parent)?;
        let plan = adm.taps.take();
        let tapping = profile.as_deref().map(|profile| Tapping { profile, plan });
        let images = adm.images.as_ref().map(|(geo, z)| (geo.d, *z));
        let beside = Beside { bytes: adm.kept.bytes() + adm.tap_bytes, tapping, images };
        let opened = Resident::open(&adm.spec, &adm.d, &cfg.model_dir, &cfg.kernels_dir, h6, adm.ctx, beside, &owner.live, &owner.lease);
        let mut resident = opened.map_err(|e| {
            owner.live.set_phase("idle", "Gemma 4 Direct load failed");
            format!("Gemma 4 Direct load: {e}")
        })?;
        // The layout the session built is the one the parent admitted, byte for byte.
        match report(&resident.layout, &adm.kept, adm.tap_bytes) {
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
        let kept = match snapshots(&mut resident, &adm.kept, &|| owner.lease.verify()) {
            Ok(kept) => kept,
            Err(e) => {
                let _ = resident.close();
                owner.live.set_phase("idle", "Gemma 4 Direct load failed");
                return Err(format!("Gemma 4 Direct prompt reuse: {e}"));
            }
        };
        owner.live.set_phase("idle", "ready");
        let (ctx, vocab) = (adm.ctx as usize, adm.d.vocab as usize);
        let vision = adm.images.map(|(geo, _)| Vision {
            limits: ImageLimits::new(PROFILE.short_name, cfg, Some(&geo.spec)),
            spec: geo.spec,
            encoded: KeptImages::default(),
            next: Vec::new(),
            report: None,
        });
        Ok(Self { resident, owner, eos: adm.eos, ctx, vocab, lane: None, kept, vision })
    }

    fn image_input(&self) -> Option<(&VisionSpec, ImageLimits)> {
        self.vision.as_ref().map(|v| (&v.spec, v.limits))
    }

    fn set_images(&mut self, _lane: usize, images: Vec<PreparedImage>) {
        if let Some(v) = &mut self.vision {
            v.next = images;
        }
    }

    fn vision_report(&mut self) -> Option<VisionReport> {
        self.vision.as_mut().and_then(|v| v.report.take())
    }

    fn hbm_bytes(&self) -> [u64; 5] {
        self.owner.ledger
    }

    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.kept.stats()
    }

    fn clear_all(&mut self) {
        if let Some(lane) = self.lane.take() {
            if lane.pos < lane.prompt.len() {
                self.kept.failed();
            }
            // The request is gone: a reader that fails here fails the next one's start.
            let _ = self.resident.tap_end();
        }
        self.owner.clear();
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], mut host: HostRows<'_>) -> Reply<BatchLaneStepResult> {
        let mut dones = Vec::new();
        if cancels.contains(&0) {
            if let Some(lane) = self.lane.take() {
                if lane.pos < lane.prompt.len() {
                    // Keep what was read for the request that asks again.
                    let lease = &self.owner.lease;
                    let Reuse { ids, images, .. } = &lane.auxiliary;
                    let kept = self.kept.stopped(&mut self.resident.session, ids, images, lane.pos as u64, true, &|| lease.verify());
                    kept.map_err(|e| format!("keep a cancelled prompt: {e}"))?;
                }
                let report = self.finish(lane, false, true)?;
                dones.push((0, report));
            }
        }
        for a in admits {
            if a.lane != 0 || self.lane.is_some() {
                return Err("Gemma 4 Direct runs one request at a time".into());
            }
            let prompt = check_prompt(&a.prompt, self.ctx, self.vocab)?;
            let (images, blocks) = match &mut self.vision {
                Some(v) => {
                    v.report = None;
                    let images = std::mem::take(&mut v.next);
                    let blocks = image_runs(&a.prompt, |t| t == v.spec.image_token_id, &images)?;
                    (images, blocks)
                }
                None => Default::default(),
            };
            let ids = image_ids(&images, &blocks);
            let mut params = a.params;
            // The family's draw (`gemma4::draw_params`), on every backend.
            (params.coupled, params.draft_trunc) = (true, true);
            self.owner.admit(0, prompt.len());
            let (started, lease) = (Instant::now(), &self.owner.lease);
            let begun = self.kept.begin(&mut self.resident.session, &a.prompt, &ids, params.cache_prompt, &|| lease.verify());
            let plan = begun.map_err(|e| {
                self.kept.failed();
                format!("start from a kept prompt: {e}")
            })?;
            self.owner.live.set_cached(plan.resume);
            let placed = self.encode(images, blocks, plan.resume as usize)?;
            self.resident.tap_begin(params.insight.clone(), prompt.len()).map_err(|e| format!("Direct taps: {e}"))?;
            let at = plan.resume as usize;
            let mut lane = Lane::new(prompt, params, Reuse { ids: a.prompt, images: ids, plan, placed });
            (lane.pos, lane.started) = (at, started);
            self.lane = Some(lane);
        }
        let Some(lane) = self.lane.as_mut() else {
            self.owner.completed();
            return Ok(BatchLaneStepResult { tokens: Vec::new(), dones });
        };
        lane.launches += 1;
        // One submission of prompt tiles per call: a cancellation waits for no more than that.
        let reading = lane.pos < lane.prompt.len();
        if reading {
            self.prompt()?;
        }
        let lane = self.lane.as_mut().ok_or("inactive lane")?;
        let (r, owner) = (&mut self.resident, &mut self.owner);
        if lane.pos < lane.prompt.len() {
            owner.advanced(0, lane.pos, lane.started.elapsed());
            owner.completed();
            return Ok(BatchLaneStepResult { tokens: Vec::new(), dones });
        }
        if !reading {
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
            dones.push((0, self.finish(lane, false, true)?));
            self.owner.completed();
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
        if lane.first_tok_at.is_none() {
            lane.first_tok_at = Some(now);
            r.tap_prefilled(lane.prompt.len(), lane.auxiliary.plan.resume);
        }
        lane.generated.push(tok);
        let eos = lane.params.stop_on_eos && (self.eos.contains(&tok) || lane.params.extra_eos_ids.contains(&tok));
        let full = lane.generated.len() as u64 >= lane.params.max_new || lane.prompt.len() + lane.generated.len() >= self.ctx;
        if eos || full {
            let lane = self.lane.take().ok_or("inactive lane")?;
            dones.push((0, self.finish(lane, eos, false)?));
        }
        self.owner.completed();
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
