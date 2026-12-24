//! Gemma 4 Direct behind the shared Direct worker link ([`direct_batch_worker`]).
//!
//! A Direct-SCAL owner cannot share a process with Synapse, so every Gemma 4 Direct load, from
//! the CLI or a routed server, runs in a child process that holds the session. The parent owns
//! penalties, grammars and log-probabilities: a request that uses them gets each logits row
//! sent back to be picked there ([`HostRows`]).
//!
//! A load with a drafter makes several tokens a step ([`super::draft`]). Every row's token is
//! picked the way a plain step picks it, so a request reads the same tokens with and without it.
use super::engine::{admit, card_bytes, Admitted};
use super::draft::Drafted;
use super::image::Placed;
use super::reuse::{disk, snapshots, INTERVAL};
use super::runtime::{report, Beside, Resident, Tapping};
use crate::engine::direct_batch_pick::{HostRows, Lane, Picks};
use crate::engine::direct_batch_worker::{
    self, request_widths, BatchLaneAdmit, BatchLaneServer, BatchLaneStepResult, Environment, Features, LaneServer, Reply, WorkerProfile,
};
use crate::engine::direct_audio::{clip_ids, AudioInput, Clip};
use crate::engine::direct_image::{image_ids, ImageLimits};
use crate::engine::direct_owner::{self, Owner};
use crate::engine::{direct_files::Disk, direct_prefix::{position_at, stop_row, Snapshots}};
use crate::engine::qwen4::direct::device::Lease;
use crate::engine::qwen3::prefix_cache::{ImageId, Plan, PrefixStats};
use crate::engine::gemma4::audio::{paired_runs, MediaKind, MediaRun};
use crate::engine::gemma4::spec::G4Widths;
use crate::engine::insight::direct::link::Ask;
use crate::engine::qwen3::spec::SpecStats;
use crate::engine::{EngineConfig, GenEngine, GenReport};
use crate::live_profile::{part, Phase};
use crate::vision::{kept::{Kept, KeptImages}, PreparedImage, VisionReport, VisionSpec};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const PROFILE: WorkerProfile = WorkerProfile {
    version: u64::from_le_bytes(*b"G4DRAW04"),
    worker_arg: "--g4-direct-worker",
    long_name: "Gemma 4 Direct",
    short_name: "Gemma 4",
    environment: Environment::Stock,
    predicted_position: false,
    dense_conversion: true,
};

/// A request's method in its report, plain and drafted.
pub(super) const METHODS: [&str; 2] = ["k0", "assistant"];

/// Starts a Gemma 4 Direct worker for `cfg`, on the staged NIC profile `nic` if one is given;
/// `grant` is the routed server's card queue.
pub(crate) fn start_with_grant(cfg: &EngineConfig, h6: &Path, nic: Option<&Path>, grant: direct_owner::Grant<'_>) -> Reply<Box<dyn GenEngine>> {
    if let Some(store) = &cfg.prompt_store {
        crate::prompt_store::Store::check_dir(store)?;
    }
    let Admitted { spec, report, total, kept, taps, images, audio, draft, .. } = admit(cfg, card_bytes(), nic.is_some())?;
    if let Some(note) = super::codes::quality_note(&spec) {
        eprintln!("[gaudium] Gemma 4 Direct: {note}");
    }
    let ask = taps.as_ref().map(|t| Ask::selected(Some(t), cfg.probes_file.as_deref())).transpose().map_err(|e| e.to_string())?;
    // The worker opens what was admitted here, not what it would plan itself.
    let mut cfg = cfg.clone();
    cfg.prefix_slots = kept.slots;
    cfg.park_told = Some(kept.parked());
    let vision = images.map(|(geo, _)| {
        // A request may hold what the image path plans for one.
        cfg.vision_max_tokens = geo.max_tokens;
        geo.spec
    });
    let features = Features { staged: nic, taps: ask, vision, audio, drafter: draft.map(|(own, _)| own.info()), lanes_draft: true, lanes_media: true };
    direct_batch_worker::start_featured(PROFILE, &cfg, h6, features, grant, |_, _| Ok((spec, report, total)))
}

/// Opens a Gemma 4 load on Direct-SCAL with the H6 tables at `h6`.
pub fn load(cfg: &EngineConfig, h6: &Path, nic: Option<&Path>) -> Reply<Box<dyn GenEngine>> {
    start_with_grant(cfg, h6, nic, None)
}

/// The child side of [`start_with_grant`] (`gaudium --g4-direct-worker`).
pub fn serve_worker() -> Reply<()> {
    direct_batch_worker::serve_worker_in(PROFILE, |o, serve| {
        if o.cfg.lanes > 1 {
            direct_batch_worker::open_serve_close::<super::batch::Server>(o, serve)
        } else {
            direct_batch_worker::open_serve_close::<Server>(o, serve)
        }
    })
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
    /// Prompts of this load on disk (`--prompt-store`).
    disk: Option<Disk>,
    vision: Option<Vision>,
    audio: Option<Audio>,
    /// The draft counts the load has programs for (empty: it does not draft).
    widths: Vec<u64>,
    /// The drafts of the last step.
    drafted: Vec<i32>,
    /// Initial manual steering dose sent ahead of the next admitted request.
    steer_next_dose: f32,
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

/// The audio input of a load.
struct Audio {
    input: AudioInput,
    /// The soft tokens of the last request's clips.
    encoded: Kept<Clip>,
    /// The next request's clips.
    next: Vec<Clip>,
    /// The soft tokens of the last request's clips; none if a kept prompt held one's rows.
    last: Vec<Arc<Vec<u16>>>,
}

/// The soft tokens of a request's images or clips, which take `runs` of its prompt (`None`: the
/// caches hold all its rows, it ends at or before row `resume`), and how many of them `encode`
/// did not run for.
// TODO(rusty-bends-overhaul): input i has rows unless its run ends at or before `resume`.
fn soft_rows<T: PartialEq>(kept: &mut Kept<T>, inputs: Vec<T>, runs: &[(usize, usize)], resume: usize, mut encode: impl FnMut(&T) -> Reply<Vec<u16>>) -> Reply<(Vec<Option<Arc<Vec<u16>>>>, usize)> {
    // (the runs are in prompt order, so the inputs to encode are the last ones)
    let held = runs.iter().take_while(|&&(first, n)| first + n <= resume).count();
    let rest: Vec<T> = inputs.into_iter().skip(held).collect();
    let mut rows = vec![None; held];
    if rest.is_empty() {
        return Ok((rows, held));
    }
    let (soft, reused) = kept.rows(rest, |missing| missing.iter().map(|x| encode(x)).collect::<Reply<Vec<_>>>())?;
    rows.extend(soft.iter().map(|(_, rows)| Some(rows.clone())));
    Ok((rows, held + reused))
}

/// The `(first row, rows)` of the runs of one kind.
pub(super) fn spans(runs: &[MediaRun], kind: MediaKind) -> Vec<(usize, usize)> {
    runs.iter().filter(|r| r.kind == kind).map(|r| (r.start, r.len)).collect()
}

/// What each run holds, in prompt order, from what the images and the clips hold in theirs.
pub(super) fn in_order<T>(runs: &[MediaRun], images: Vec<T>, clips: Vec<T>) -> Reply<Vec<T>> {
    let (mut images, mut clips) = (images.into_iter(), clips.into_iter());
    let next = |r: &MediaRun| if r.kind == MediaKind::Image { images.next() } else { clips.next() };
    runs.iter().map(next).collect::<Option<_>>().ok_or_else(|| "a placeholder run without its input".into())
}

/// A request's side of prompt reuse: its tokens, images and clips as the table compares them, its
/// plan, and where its images and clips are.
struct Reuse {
    ids: Vec<i32>,
    media: Vec<ImageId>,
    plan: Plan,
    placed: Placed,
    drafting: Drafting,
}

/// A request's side of drafting.
#[derive(Default)]
struct Drafting {
    /// How many tokens the next step drafts (`None`: the request drafts none).
    policy: Option<G4Widths>,
    stats: SpecStats,
    /// The row of the last step that chose the last token: the next drafts start from its state.
    state: u32,
    /// Whether the last token is the one a plain step would embed.
    on_card: bool,
    /// Wall time of the last drafting step.
    took_ms: f64,
}

/// One decode step of a request: a plain one, or one with drafts where it drafts and the load
/// has room for them.
fn decode(r: &mut Resident, lane: &mut Lane<u32, Reuse>, lease: &Lease) -> Reply<Option<Drafted>> {
    let pos = lane.pos as u32;
    let last = lane.generated.last().copied().ok_or("a decode step before the first token")? as u32;
    let failed = |e| format!("decode position {pos}: {e}");
    let made = lane.generated.len();
    let forced = lane.params.force_tokens.as_ref().is_some_and(|f| made < f.len());
    let left = lane.params.max_new.saturating_sub(made as u64);
    let own = &mut lane.auxiliary.drafting;
    // A forced token and the last one of a reply are no draft's to guess.
    let k = own.policy.as_ref().filter(|_| !forced && left > 1).and_then(|p| r.draft_room(None, pos, p.choose() as u32));
    let Some(k) = k else {
        if !own.on_card {
            r.set_token(last).map_err(|e| format!("write token: {e}"))?;
        }
        r.step(pos, lease).map_err(failed)?;
        return Ok(None);
    };
    let started = Instant::now();
    let out = r.speculate(None, pos, last, own.state, k, lease).map_err(failed)?;
    own.took_ms = started.elapsed().as_secs_f64() * 1e3;
    Ok(Some(out))
}

/// Saves the prompt behind its first `rows` rows, whose state the card holds, where that is due.
fn save(disk: &mut Option<Disk>, r: &mut Resident, rows: u64, lease: &Lease) -> super::runtime::Result<()> {
    disk.as_mut().map_or(Ok(()), |d| d.save(&mut r.session, rows, true, &|| lease.verify()))
}

impl Server {
    /// Ends the request: its report, with what it took over from an earlier prompt.
    fn finish(&mut self, lane: Lane<u32, Reuse>, eos: bool, cancelled: bool) -> Reply<GenReport> {
        self.resident.tap_end().map_err(|e| format!("Direct taps: {e}"))?;
        self.owner.retire(0);
        let (resume, common) = (lane.auxiliary.plan.resume, lane.auxiliary.plan.lcp);
        let drafting = &lane.auxiliary.drafting;
        let method = METHODS[usize::from(drafting.policy.is_some())];
        let ((drafted, accepted), per_pos) = (drafting.stats.drafts(), drafting.stats.accept_per_pos());
        let mut r = lane.finish(method, eos, cancelled);
        (r.drafted, r.draft_accepted, r.accept_per_pos) = (drafted, accepted, per_pos);
        r.reused_tokens = resume;
        r.prefix_common = common;
        r.park = self.kept.park_last();
        if r.ttft_ms > 0.0 {
            r.prefill_tok_s = (r.prompt_tokens as f64 - resume as f64) / (r.ttft_ms / 1000.0);
        }
        Ok(r)
    }

    /// The soft tokens of a request's images and clips, and the rows they take (`runs`), for a
    /// prompt that starts from the kept row `resume`.
    fn encode(&mut self, images: Vec<PreparedImage>, clips: Vec<Clip>, runs: &[MediaRun], both_ways: Vec<(usize, usize)>, resume: usize) -> Reply<Placed> {
        let (r, lease) = (&mut self.resident, &self.owner.lease);
        let blocks = spans(runs, MediaKind::Image);
        let mut of_images = Vec::new();
        if let Some(v) = self.vision.as_mut().filter(|_| !images.is_empty()) {
            let started = Instant::now();
            let mut report = VisionReport { images: images.len(), ..Default::default() };
            report.patches = images.iter().map(|i| i.n_patches() as u64).sum();
            report.image_tokens = images.iter().map(|i| i.n_tokens() as u64).sum();
            (of_images, report.reused_images) = soft_rows(&mut v.encoded, images, &blocks, resume, |im| r.encode_image(im, lease).map_err(|e| format!("encode an image: {e}")))?;
            report.encode_ms = started.elapsed().as_secs_f64() * 1e3;
            v.report = Some(report);
        }
        let mut of_clips = Vec::new();
        if let Some(x) = &mut self.audio {
            x.last.clear();
            if !clips.is_empty() {
                let (started, n, tokens) = (Instant::now(), clips.len(), clips.iter().map(|c| c.tokens).sum::<usize>());
                let eps = x.input.dims.eps;
                let reused;
                (of_clips, reused) = soft_rows(&mut x.encoded, clips, &spans(runs, MediaKind::Audio), resume, |c| r.encode_clip(eps, c, lease).map_err(|e| format!("encode an audio clip: {e}")))?;
                x.last = of_clips.iter().cloned().collect::<Option<_>>().unwrap_or_default();
                eprintln!("[g4-direct] audio: {n} clips of {tokens} soft tokens, {reused} reused, {:.1} ms", started.elapsed().as_secs_f64() * 1e3);
            }
        }
        Ok(Placed { spans: runs.iter().map(|r| (r.start, r.len)).collect(), rows: in_order(runs, of_images, of_clips)?, blocks: both_ways })
    }

    /// Runs the next tiles of the prompt, and keeps the state behind them where the plan asks.
    fn prompt(&mut self) -> Reply<()> {
        let lane = self.lane.as_mut().ok_or("inactive lane")?;
        let (r, lease) = (&mut self.resident, &self.owner.lease);
        let may_store = crate::engine::direct_steer::prompt_may_store(r.steer_is_dirty());
        let ran: super::runtime::Result<()> = (|| {
            let from = lane.pos;
            lane.pos = r.prompt_tiles(&lane.prompt, &lane.auxiliary.placed, lane.pos, true, lease)?;
            if may_store {
                let at = |row: usize| position_at(row, &lane.auxiliary.placed.blocks, INTERVAL as usize) as u64;
                self.kept.drained(&mut r.session, &lane.auxiliary.plan, at(from), at(lane.pos), true, &|| lease.verify())?;
                save(&mut self.disk, r, lane.pos as u64, lease)?;
            }
            Ok(())
        })();
        if let Err(e) = ran {
            self.kept.failed();
            return Err(format!("prompt row {}: {e}", lane.pos));
        }
        if lane.pos == lane.prompt.len() {
            if crate::engine::direct_steer::prompt_may_store(self.resident.steer_is_dirty()) {
                // Generation writes behind the prompt only, and never a kept position.
                self.kept.finished(&lane.auxiliary.ids, &lane.auxiliary.media, lane.pos as u64);
            } else {
                // Rows were read under more than one dose: drop held prefix state completely.
                self.kept.failed();
                if let Some(d) = &mut self.disk {
                    d.forget();
                }
            }
        }
        Ok(())
    }
}

impl LaneServer for Server {
    fn image_input(&self) -> Option<(&VisionSpec, ImageLimits)> {
        self.vision.as_ref().map(|v| (&v.spec, v.limits))
    }

    fn set_images(&mut self, _lane: usize, images: Vec<PreparedImage>) {
        if let Some(v) = &mut self.vision {
            v.next = images;
        }
    }

    fn audio_input(&self) -> Option<AudioInput> {
        self.audio.as_ref().map(|x| x.input)
    }

    fn set_clips(&mut self, _lane: usize, clips: Vec<Clip>) {
        if let Some(x) = &mut self.audio {
            x.next = clips;
        }
    }

    fn clip_rows(&self) -> Vec<u16> {
        self.audio.iter().flat_map(|x| &x.last).flat_map(|rows| rows.iter().copied()).collect()
    }

    fn vision_report(&mut self) -> Option<VisionReport> {
        self.vision.as_mut().and_then(|v| v.report.take())
    }

    fn hbm_bytes(&self) -> [u64; 5] {
        self.owner.ledger
    }

    fn draft_widths(&self) -> Option<Vec<u64>> {
        Some(self.widths.clone())
    }

    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.kept.stats()
    }

    fn steer_digest(&self) -> Option<[u64; 2]> {
        self.resident.steer_digest()
    }

    fn idle(&mut self, stop: &mut dyn FnMut() -> bool) -> Reply<()> {
        let lease = &self.owner.lease;
        let may_save = !self.resident.steer_is_dirty();
        self.kept.idle(&mut self.resident.session, may_save, stop, &|| lease.verify()).map_err(|e| format!("copy a prompt to host memory: {e}"))
    }

    fn prompt_rows(&self) -> Option<[u64; 2]> {
        self.lane.as_ref().map(|l| [l.pos.min(l.prompt.len()) as u64, l.auxiliary.plan.resume])
    }

    fn take_drafts(&mut self) -> Vec<i32> {
        std::mem::take(&mut self.drafted)
    }

    fn set_steer_dose_next(&mut self, lane: usize, dose: f32) -> Reply<()> {
        if lane != 0 {
            return Err(format!("Gemma 4 Direct runs one lane, not {lane}"));
        }
        self.steer_next_dose = dose;
        Ok(())
    }

    fn set_steer_dose_live(&mut self, lane: usize, dose: f32) -> Reply<()> {
        if lane != 0 {
            return Err(format!("Gemma 4 Direct runs one lane, not {lane}"));
        }
        if self.resident.steer_update(dose)? {
            // Rows written before and after a mid-request dose change differ: drop held prefix
            // state so nothing from this request can ever be reused under a fixed-dose mark.
            self.kept.failed();
            self.kept.table_mut().clear();
            self.kept.host_ended(false);
            if let Some(d) = &mut self.disk {
                d.forget();
            }
        }
        Ok(())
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
                    if crate::engine::direct_steer::prompt_may_store(self.resident.steer_is_dirty()) {
                        // Keep what was read for the request that asks again.
                        let lease = &self.owner.lease;
                        let Reuse { ids, media, .. } = &lane.auxiliary;
                        let kept = self.kept.stopped(&mut self.resident.session, ids, media, lane.pos as u64, true, &|| lease.verify());
                        kept.map_err(|e| format!("keep a cancelled prompt: {e}"))?;
                    } else {
                        // Dose changed while reading the prompt: never store mixed-dose rows.
                        self.kept.failed();
                        if let Some(d) = &mut self.disk {
                            d.forget();
                        }
                    }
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
            let images = self.vision.as_mut().map(|v| {
                v.report = None;
                std::mem::take(&mut v.next)
            });
            let images = images.unwrap_or_default();
            let clips = self.audio.as_mut().map(|x| std::mem::take(&mut x.next)).unwrap_or_default();
            let pads = (self.vision.as_ref().map_or([-1; 2], |v| v.spec.pads()), self.audio.as_ref().map(|x| x.input.pad));
            let sizes: (Vec<u64>, Vec<u64>) = (images.iter().map(|i| i.n_tokens() as u64).collect(), clips.iter().map(|c| c.tokens as u64).collect());
            let runs = paired_runs(&a.prompt, &pads.0, pads.1, &sizes.0, &sizes.1)?;
            let mut ids = in_order(&runs, image_ids(&images, &spans(&runs, MediaKind::Image)), clip_ids(&clips, &spans(&runs, MediaKind::Audio)))?;
            let steer_mark = self.resident.steer_begin(self.steer_next_dose, !images.is_empty() || !clips.is_empty())?;
            if let Some(m) = steer_mark {
                ids.insert(0, m);
            }
            let mut params = a.params;
            // The family's draw (`gemma4::draw_params`), on every backend.
            (params.coupled, params.draft_trunc) = (true, true);
            let widths = request_widths(&self.widths, &params)?;
            let kmax = widths.iter().max().map_or(0, |&k| k as usize);
            let policy = (kmax > 0).then(|| G4Widths::new(&widths));
            let drafting = Drafting { policy, stats: SpecStats::of_width(kmax), ..Default::default() };
            self.owner.admit(0, prompt.len());
            let (started, lease) = (Instant::now(), &self.owner.lease);
            let r = &mut self.resident;
            let begun = self.kept.begin_with(&mut r.session, self.disk.as_mut(), &a.prompt, &ids, params.cache_prompt, true, &|| lease.verify()).and_then(|plan| {
                // (the state it starts from may be the one to save)
                if plan.resume > 0 {
                    save(&mut self.disk, r, plan.resume, lease)?;
                }
                Ok(plan)
            });
            let mut plan = begun.map_err(|e| {
                self.kept.failed();
                format!("start from a kept prompt: {e}")
            })?;
            // Images that attend both ways: a position inside one goes on from its first row.
            let blocks = if self.resident.layout.d.image_blocks { spans(&runs, MediaKind::Image) } else { vec![] };
            plan.resume = stop_row(plan.resume as usize, &blocks) as u64;
            self.owner.live.set_cached(plan.resume);
            let placed = self.encode(images, clips, &runs, blocks, plan.resume as usize)?;
            self.resident.tap_begin(params.insight.clone(), prompt.len()).map_err(|e| format!("Direct taps: {e}"))?;
            let at = plan.resume as usize;
            let mut lane = Lane::new(prompt, params, Reuse { ids: a.prompt, media: ids, plan, placed, drafting });
            (lane.pos, lane.started) = (at, started);
            self.lane = Some(lane);
        }
        let Some(lane) = self.lane.as_mut() else {
            self.owner.completed();
            return Ok(BatchLaneStepResult { tokens: Vec::new(), dones, ..Default::default() });
        };
        lane.stepped();
        self.drafted.clear();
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
            return Ok(BatchLaneStepResult { tokens: Vec::new(), dones, ..Default::default() });
        }
        part(Phase::Verify);
        // The input position whose readout picks the next token: a prompt's last row, or a step's first.
        let (at, step) = if reading { (lane.pos - 1, None) } else { (lane.pos, decode(r, lane, &owner.lease)?) };
        if !reading {
            let verify_rows = step.as_ref().map_or(1u32, |s| s.drafts.len() as u32 + 1);
            r.verify_steer_step(verify_rows)?;
        }
        part(Phase::Readout);
        let drafts = step.as_ref().map_or(&[][..], |s: &Drafted| &s.drafts);
        self.drafted.extend(drafts.iter().map(|&d| d as i32));
        let mut tokens = Vec::with_capacity(drafts.len() + 1);
        let (mut eos, mut full, mut rejected, mut on_card) = (false, false, false, false);
        // TODO(rusty-bends-overhaul): row i's token is taken only when the tokens of the rows before
        // it are the drafts the rows embed, so each token follows from the ones handed out.
        for row in 0..=drafts.len() {
            let forced = lane.params.force_tokens.as_ref().and_then(|f| f.get(lane.generated.len())).copied();
            let mut picks = Picks::default();
            picks.add(0, lane, at + row, &host)?;
            let mut picked = [0i32];
            let greedy = !picks.greedy.is_empty();
            if greedy {
                picked[0] = match &step {
                    Some(s) => *s.picks.get(row).ok_or("a step without its choices")? as i32,
                    None => r.token().map_err(|e| format!("readout: {e}"))? as i32,
                };
            } else if picks.needs_rows() {
                let raw = r.logits(row as u32).map_err(|e| format!("logits: {e}"))?;
                rejected = !picks.resolve(&raw, self.vocab, self.vocab, &mut host, &mut picked)?.is_empty();
            }
            if rejected {
                break;
            }
            let tok = forced.unwrap_or(picked[0]);
            if tok < 0 || tok as usize >= self.vocab {
                return Err(format!("Gemma 4 Direct token {tok} outside the vocabulary"));
            }
            // The card holds its own argmax; any other choice is written before a plain step.
            on_card = step.is_none() && greedy && forced.is_none();
            if lane.first_tok_at.is_none() {
                lane.first_tok_at = Some(Instant::now());
                r.tap_prefilled(lane.prompt.len(), lane.auxiliary.plan.resume);
            }
            lane.generated.push(tok);
            tokens.push((0, tok));
            eos = lane.params.stop_on_eos && (self.eos.contains(&tok) || lane.params.extra_eos_ids.contains(&tok));
            full = lane.generated.len() as u64 >= lane.params.max_new || lane.prompt.len() + lane.generated.len() >= self.ctx;
            if eos || full || drafts.get(row).is_none_or(|&d| d != tok as u32) {
                break;
            }
        }
        part(Phase::Other);
        let own = &mut lane.auxiliary.drafting;
        (own.state, own.on_card) = ((tokens.len() as u32).saturating_sub(1), on_card);
        if let (false, false) = (drafts.is_empty(), tokens.is_empty()) {
            let (k, accepted) = (drafts.len(), tokens.len() - 1);
            own.stats.verified_launch(k, accepted);
            if let Some(policy) = &mut own.policy {
                policy.observe(k as u64, accepted, Some(own.took_ms));
            }
            let rows = tokens.len() as u32;
            r.committed(at as u32, k as u32 + 1, rows).map_err(|e| format!("Direct taps: {e}"))?;
        }
        lane.pos = at + tokens.len().max(1);
        owner.drafted(drafts.len());
        owner.advanced(0, lane.pos, lane.started.elapsed());
        if eos || full || rejected {
            let lane = self.lane.take().ok_or("inactive lane")?;
            dones.push((0, self.finish(lane, eos, rejected)?));
        }
        self.owner.completed();
        Ok(BatchLaneStepResult { tokens, dones, ..Default::default() })
    }
}

/// Opens the load of `cfg` for a worker: what was admitted, its owner and the resident programs, whose
/// layout is the plan's byte for byte.
pub(super) fn open_resident(cfg: &EngineConfig, h6: &Path, parent: Option<u32>) -> Reply<(Admitted, Owner, Resident)> {
    let profile = direct_owner::staged_profile();
    let mut adm = admit(cfg, card_bytes(), profile.is_some())?;
    let owner = Owner::open(&cfg.model_dir, cfg.lanes.max(1) as u32, &adm.report, parent)?;
    let plan = adm.taps.take();
    let tapping = profile.as_deref().map(|profile| Tapping { profile, plan });
    let images = adm.images.as_ref().map(|(geo, z)| (geo.d, *z));
    let draft = adm.draft.as_ref().map(|(own, sizes)| (own, sizes.clone()));
    let beside = Beside { bytes: adm.beside_bytes(), tapping, images, tower: adm.tower.clone(), hearing: adm.hearing.clone(), draft, fp8: adm.fp8.as_ref(), suppress: adm.suppress.clone(), steer: adm.steer.take(), lanes: adm.kept.lanes.map(|l| (l.0, l.1)) };
    let opened = Resident::open(&adm.spec, &adm.d, &cfg.model_dir, &cfg.kernels_dir, h6, adm.ctx, beside, &owner.live, &owner.lease);
    let resident = opened.map_err(|e| {
        owner.live.set_phase("idle", "Gemma 4 Direct load failed");
        format!("Gemma 4 Direct load: {e}")
    })?;
    // The layout the session built is the one the parent admitted, byte for byte.
    match report(&resident.layout, &adm.kept, adm.tap_bytes, adm.encoder_bytes) {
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
    Ok((adm, owner, resident))
}

impl BatchLaneServer for Server {
    fn open_with_parent(cfg: &EngineConfig, h6: &Path, _lanes: u32, parent: Option<u32>) -> Reply<Self> {
        let (adm, owner, mut resident) = open_resident(cfg, h6, parent)?;
        let kept = match snapshots(&mut resident, &adm.kept, &|| owner.lease.before_program()) {
            Ok(kept) => kept,
            Err(e) => {
                let why = direct_owner::load_failed(format!("Gemma 4 Direct prompt reuse: {e}"), resident.close());
                owner.live.set_phase("idle", "Gemma 4 Direct load failed");
                return Err(why);
            }
        };
        let disk = match disk(&resident, cfg, adm.spec.fp8_weights, &adm.kept) {
            Ok(disk) => disk,
            Err(e) => {
                let why = direct_owner::load_failed(format!("Gemma 4 Direct saved prompts: {e}"), resident.close());
                owner.live.set_phase("idle", "Gemma 4 Direct load failed");
                return Err(why);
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
        let widths = resident.progs.as_ref().map_or_else(Vec::new, |p| p.steps.drafts());
        let audio = adm.audio.map(|input| Audio { input, encoded: Kept::default(), next: Vec::new(), last: Vec::new() });
        Ok(Self { resident, owner, eos: adm.eos, ctx, vocab, lane: None, kept, disk, vision, audio, widths, drafted: Vec::new(), steer_next_dose: 0.0 })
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
pub(super) fn check_prompt(prompt: &[i32], ctx: usize, vocab: usize) -> Reply<Vec<u32>> {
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
    fn images_and_clips_keep_their_order_and_a_cached_one_is_not_encoded() {
        // image, clip, clip of the same length, image
        let prompt = [5, 9, 9, 6, 7, 7, 7, 8, 7, 7, 7, 8, 5, 9, 6];
        let runs = paired_runs(&prompt, &[9], Some(7), &[2, 1], &[3, 3]).unwrap();
        assert_eq!((spans(&runs, MediaKind::Image), spans(&runs, MediaKind::Audio)), (vec![(1, 2), (13, 1)], vec![(4, 3), (8, 3)]));
        assert_eq!(in_order(&runs, vec!["i0", "i1"], vec!["c0", "c1"]).unwrap(), vec!["i0", "c0", "c1", "i1"]);
        assert!(in_order(&runs, vec!["i0"], vec!["c0", "c1"]).is_err());
        assert!(paired_runs(&prompt, &[9], Some(7), &[2, 1], &[3]).is_err(), "a clip short");
        assert!(paired_runs(&prompt, &[9], Some(7), &[2, 1], &[3, 4]).is_err(), "a clip of another length");
        assert!(paired_runs(&[1, 7, 2], &[9], Some(7), &[], &[]).is_err(), "a typed placeholder without a clip");

        let clip = |v: u16| Clip { tokens: 3, values: vec![v; 4] };
        let (mut kept, mut ran) = (Kept::default(), Vec::new());
        let mut turn = |clips: Vec<Clip>, resume: usize| {
            let r = soft_rows(&mut kept, clips, &[(4, 3), (8, 3)], resume, |c| {
                ran.push(c.values[0]);
                Ok(vec![c.values[0]])
            });
            let (rows, reused) = r.unwrap();
            (rows.iter().map(|r| r.as_ref().map(|r| r[0])).collect::<Vec<_>>(), reused, std::mem::take(&mut ran))
        };
        assert_eq!(turn(vec![clip(1), clip(2)], 0), (vec![Some(1), Some(2)], 0, vec![1, 2]));
        // the next turn starts inside the second clip: the first is in the caches, the second kept
        assert_eq!(turn(vec![clip(1), clip(2)], 9), (vec![None, Some(2)], 2, vec![]));
        assert_eq!(turn(vec![clip(1), clip(3)], 11), (vec![None, None], 2, vec![]));
        assert_eq!(turn(vec![clip(1), clip(3)], 7), (vec![None, Some(3)], 1, vec![3]));
    }

    #[test]
    fn the_worker_profile_is_its_own() {
        assert_eq!(PROFILE.version, u64::from_le_bytes(*b"G4DRAW04"));
        assert_eq!(PROFILE.worker_arg, "--g4-direct-worker");
        assert!(PROFILE.dense_conversion && !PROFILE.predicted_position);
    }
}
