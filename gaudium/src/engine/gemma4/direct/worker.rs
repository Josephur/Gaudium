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
use super::draft::{Drafted, Maker};
use super::image::Placed;
use super::reuse::{self, INTERVAL};
use super::runtime::{report, Beside, Resident, Tapping};
use crate::engine::direct_batch_pick::{take_rows, take_rows_with_capture_logprobs, Block, HostRows, Lane, StepRows, Taken};
use crate::engine::direct_batch_worker::{
    self, request_widths, BatchLaneAdmit, BatchLaneServer, BatchLaneStepResult, Environment, Features, LaneServer, Reply, Stepped, WorkerProfile,
};
use crate::engine::direct_audio::{clip_ids, AudioInput, Clip};
use crate::engine::direct_image::{image_ids, ImageLimits};
use crate::engine::direct_close::{Failed, Left};
use crate::engine::lane_media::LaneImages;
use crate::engine::direct_owner::{self, Owner};
use crate::engine::direct_refusal::settled;
use crate::engine::direct_prefix::{position_at, stop_row, Snapshots};
use crate::engine::shared::lease::Lease;
use crate::engine::shared::prefix_cache::{ImageId, Plan, PrefixStats};
use crate::engine::gemma4::audio::{paired_runs, MediaKind, MediaRun};
use crate::engine::gemma4::spec::G4SpecCfg;
use crate::engine::direct_handover::Handover;
use crate::engine::insight::direct::link::Ask;
use crate::engine::insight::direct::{decode_capture::Capture, Step};
use crate::engine::shared::spec::SpecStats;
use crate::engine::{EngineConfig, GenEngine, GenParams, GenReport};
use crate::live_profile::{part, Phase};
use crate::vision::{kept::{Kept, KeptImages}, PreparedImage, VisionReport, VisionSpec};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub(crate) const PROFILE: WorkerProfile = WorkerProfile {
    version: u64::from_le_bytes(*b"G4DRAW06"),
    worker_arg: "--g4-direct-worker",
    long_name: "Gemma 4 Direct",
    short_name: "Gemma 4",
    environment: Environment::Stock,
    predicted_position: false,
    dense_conversion: true,
};

/// A request's method in its report: plain, and drafted with the size's own drafter, a block drafter or both.
pub(super) const METHODS: [&str; 4] = ["k0", "assistant", "dflash2", "assistant+dflash2"];

/// Starts a Gemma 4 Direct worker for `cfg`, on the staged NIC profile `nic` if one is given;
/// `grant` is the routed server's card queue.
pub(crate) fn start_with_grant(cfg: &EngineConfig, h6: &Path, nic: Option<&Path>, grant: direct_owner::Grant<'_>) -> Reply<Box<dyn GenEngine>> {
    crate::engine::direct_hbm::check_single_worker_placement(cfg)?;
    if let Some(store) = &cfg.prompt_store {
        crate::prompt_store::Store::check_dir(store)?;
    }
    let card = card_bytes(cfg)?;
    let Admitted { spec, report, total, kept, taps, images, audio, draft, more, .. } =
        crate::engine::insight::direct::profile::with_profile(nic, || admit(cfg, card, nic.is_some()))?;
    if let Some(note) = super::codes::quality_note(&spec) {
        eprintln!("[gaudium] Gemma 4 Direct: {note}");
    }
    let ask = Ask::selected(taps.as_ref(), cfg.probes_file.as_deref()).and_then(Ask::with_decode_capture).map_err(|e| e.to_string())?;
    let ask = (ask != Ask::default()).then_some(ask);
    // The worker opens what was admitted here, not what it would plan itself.
    let mut cfg = cfg.clone();
    if cfg.cards.is_some() || cfg.hbm_limit_bytes.is_some() {
        cfg.hbm_limit_bytes = card;
    }
    cfg.prefix_slots = kept.slots;
    cfg.park_told = Some(kept.parked());
    let vision = images.map(|(geo, _)| {
        // A request may hold what the image path plans for one.
        cfg.vision_max_tokens = geo.max_tokens;
        geo.spec
    });
    let features = Features { staged: nic, more_commands: more, taps: ask, vision, audio, drafter: G4SpecCfg::info_of(draft.iter().map(|x| &x.0)), lanes_taps: true, lanes_draft: true, lanes_media: true };
    direct_batch_worker::start_featured(PROFILE, &cfg, h6, features, grant, |_, _| Ok((spec, report, total)))
}

/// Opens a Gemma 4 load on Direct-SCAL with the H6 tables at `h6`.
pub fn load(cfg: &EngineConfig, h6: &Path, nic: Option<&Path>) -> Reply<Box<dyn GenEngine>> {
    start_with_grant(cfg, h6, nic, None)
}

/// The load that a worker reads from what its parent sends for `cfg`.
#[cfg(test)]
pub(in crate::engine) fn told(cfg: &EngineConfig) -> Reply<EngineConfig> {
    direct_batch_worker::told(PROFILE, cfg, &super::admitted_spec(cfg)?)
}

/// The child side of [`start_with_grant`] (`gaudium --g4-direct-worker`).
pub fn serve_worker() -> Reply<()> {
    direct_batch_worker::serve_worker_in(PROFILE, |o, serve| {
        if o.cfg.lanes > 1 {
            direct_batch_worker::open_serve_close::<super::batch::Server>(o, serve)
        } else if crate::nic::options::get().capture_dir.is_some() {
            direct_batch_worker::open_serve_close::<Server<true>>(o, serve)
        } else {
            direct_batch_worker::open_serve_close::<Server<false>>(o, serve)
        }
    })
}

/// The session and the one request it runs. The session is declared before the owner so the
/// card grant and the reporter outlive its last drain.
struct Server<const CAPTURE: bool> {
    resident: Resident,
    host_rows: Option<crate::engine::insight::direct::host_rows::HostRows>,
    capture: Option<Capture>,
    steer_readout: Option<crate::engine::direct_steer::SteerReadout>,
    owner: Owner,
    eos: Vec<i32>,
    ctx: usize,
    vocab: usize,
    lane: Option<Lane<u32, Reuse>>,
    /// The positions of earlier prompts a request can start from, on the card, in host memory
    /// (`--cache-ram`) and on disk (`--prompt-store`).
    kept: Snapshots,
    vision: Option<Vision>,
    audio: Option<Audio>,
    /// The draft counts the load has programs for by drafter (empty: it does not draft), and the last
    /// request that drafted, with the positions it ended at.
    widths: Vec<(Maker, Vec<u64>)>,
    drafting: Option<(Drafting, usize)>,
    /// The drafts of the last step.
    drafted: Vec<i32>,
    /// Initial steering start (fixed dose or `Mode::Auto` probe) and wire mode sent ahead of the next request.
    steer_next: (crate::engine::direct_steer::SteerStart, u8),
    /// Active Phase-1 `Mode::Auto` probe `(reading, verdict_row)` on lane 0 (`None` once resolved).
    steer_auto_probe: Option<(Option<usize>, usize)>,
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

/// Starting row for `self.encode(...)`: under a Phase-1 `Mode::Auto` probe, cached-prefix
/// media MUST still be encoded (or hit the `Kept<T>` LRU) so an armed replay from row 0 never
/// hits `None` in `Placed.rows`.
// TODO(proof #1217): a Mode::Auto probe encodes from row 0 so an armed replay from row 0
// always finds every image and clip present in `Placed.rows`.
fn encode_resume_for(probing_auto: bool, resume: usize) -> usize {
    if probing_auto { 0 } else { resume }
}

/// The soft tokens of a request's images or clips, which take `runs` of its prompt (`None`: the
/// caches hold all its rows, it ends at or before row `resume`), and how many of them `encode`,
/// which gets the others at once, did not run for.
// TODO(proof #1217): input i has rows unless its run ends at or before `resume`.
fn soft_rows<T: PartialEq>(kept: &mut Kept<T>, inputs: Vec<T>, runs: &[(usize, usize)], resume: usize, encode: impl FnOnce(&[&T]) -> Reply<Vec<Vec<u16>>>) -> Reply<(Vec<Option<Arc<Vec<u16>>>>, usize)> {
    // (the runs are in prompt order, so the inputs to encode are the last ones)
    let held = runs.iter().take_while(|&&(first, n)| first + n <= resume).count();
    let rest: Vec<T> = inputs.into_iter().skip(held).collect();
    let mut rows = vec![None; held];
    if rest.is_empty() {
        return Ok((rows, held));
    }
    let (soft, reused) = kept.rows(rest, |missing| encode(missing))?;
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

/// Positions within which two requests' steps cost about the same.
const NEAR: usize = 8192;

/// A request's side of drafting.
#[derive(Clone, Default)]
struct Drafting {
    /// Which of the drafters it may take makes the next drafts, and how many (`None`: the request drafts
    /// none).
    policy: Option<Handover>,
    makers: Vec<Maker>,
    /// The widths it may take of each.
    own: Vec<Vec<u64>>,
    /// The drafter of the last step, among those.
    last: usize,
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
    let ask = own.policy.as_ref().filter(|_| !forced && left > 1).map(Handover::choose);
    let made = ask.and_then(|(i, k)| Some((i, own.makers[i], r.draft_room(None, pos, own.makers[i], k as u32)?)));
    let Some((i, maker, k)) = made else {
        if !own.on_card {
            r.set_token(last).map_err(|e| format!("write token: {e}"))?;
        }
        r.step(pos, lease).map_err(failed)?;
        return Ok(None);
    };
    let started = Instant::now();
    let out = r.speculate(None, pos, last, own.state, maker, k, lease).map_err(failed)?;
    own.last = i;
    own.took_ms = started.elapsed().as_secs_f64() * 1e3;
    Ok(Some(out))
}

impl<const CAPTURE: bool> Server<CAPTURE> {
    /// The draft counts of every drafter, widest first, each once.
    fn all_widths(&self) -> Vec<u64> {
        let mut all: Vec<u64> = self.widths.iter().flat_map(|x| x.1.iter().copied()).collect();
        all.sort_unstable_by(|a, b| b.cmp(a));
        all.dedup();
        all
    }

    /// Ends the request: its report, with what it took over from an earlier prompt.
    fn finish(&mut self, lane: Lane<u32, Reuse>, eos: bool, cancelled: bool) -> Reply<GenReport> {
        self.resident.tap_end().map_err(|e| format!("Direct taps: {e}"))?;
        if CAPTURE {
            self.capture.as_mut().ok_or("missing Direct decode capture")?.end();
        }
        if let Some(ro) = self.steer_readout.as_mut() {
            ro.end(0);
        }
        self.owner.retire(0);
        let (resume, common) = (lane.auxiliary.plan.resume, lane.auxiliary.plan.lcp);
        let drafting = &lane.auxiliary.drafting;
        let method = match &drafting.makers[..] {
            [] => METHODS[0],
            [Maker::Own] => METHODS[1],
            [Maker::Block] => METHODS[2],
            _ => METHODS[3],
        };
        if drafting.policy.is_some() {
            self.drafting = Some((drafting.clone(), lane.pos));
        }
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
            (of_images, report.reused_images) = soft_rows(&mut v.encoded, images, &blocks, resume, |ims| r.encode_images(ims, lease).map_err(|e| format!("encode an image: {e}")))?;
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
                (of_clips, reused) = soft_rows(&mut x.encoded, clips, &spans(runs, MediaKind::Audio), resume, |clips| clips.iter().map(|c| r.encode_clip(eps, c, lease).map_err(|e| format!("encode an audio clip: {e}"))).collect())?;
                x.last = of_clips.iter().cloned().collect::<Option<_>>().unwrap_or_default();
                crate::log_behind!("[g4-direct] audio: {n} clips of {tokens} soft tokens, {reused} reused, {:.1} ms", started.elapsed().as_secs_f64() * 1e3);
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
            lane.pos = r.prompt_tiles(&lane.prompt, &lane.auxiliary.placed, lane.pos, !lane.params.read_ahead, lease)?;
            if may_store {
                let at = |row: usize| position_at(row, &lane.auxiliary.placed.blocks, INTERVAL as usize) as u64;
                self.kept.drained(&mut r.session, &lane.auxiliary.plan, at(from), at(lane.pos), true, &|| lease.verify())?;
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
            }
        }
        Ok(())
    }
}

/// Wraps a [`StepRows`] during capture-on decode steps without parent picking: skips shortlists
/// so sampled steps download the full row once, and caches every downloaded row so committed
/// log-probabilities never trigger a second D2H transfer.
struct CaptureRows<'a, R> {
    inner: &'a mut R,
    cached: Vec<Option<Vec<u8>>>,
}

impl<R: StepRows> StepRows for CaptureRows<'_, R> {
    fn pick(&mut self, row: usize) -> Reply<i32> {
        self.inner.pick(row)
    }

    fn logits(&mut self, row: usize) -> Reply<Vec<u8>> {
        let bytes = self.inner.logits(row)?;
        if self.cached.len() <= row {
            self.cached.resize(row + 1, None);
        }
        self.cached[row] = Some(bytes.clone());
        Ok(bytes)
    }

    fn list(&mut self, _row: usize) -> Reply<Option<Vec<u8>>> {
        Ok(None)
    }
}

/// Startup slow-decode notice emitted once only when capture is compiled in AND its output file
/// opened cleanly (`Capture::is_active()`).
fn startup_capture_notice<const CAPTURE: bool, W: std::io::Write>(
    capture: Option<&Capture<W>>,
) -> Option<&'static str> {
    (CAPTURE && capture.is_some_and(Capture::is_active)).then_some(
        "[g4-direct] decode tap capture active: reading committed logits rows to host for unmasked log-probabilities (slower than ordinary decode)",
    )
}

/// Runs [`take_rows`] for one Gemma 4 Direct step and, when `CAPTURE && capture_active && !reading`,
/// collects one unmasked selected-token log-probability per committed decode row (`f32::NAN` for
/// masked parent-picked rows). Capture-off (`CAPTURE == false`) folds away at compile time and runs
/// [`take_rows`] directly with zero extra reads, wire bytes, or per-token work. Once the capture
/// writer is disabled (`capture_active == false`), decode stops reading logits rows or sending
/// `ROW_LOGPROB` immediately. Rejected draft rows (`row >= committed`) are never downloaded or
/// scored.
// TODO(proof #1217): capture collects one unmasked log-probability per committed decode
// row only while `CAPTURE && capture_active`, never reads rejected draft rows (row >= committed),
// and folds out all extra work when `CAPTURE` is false.
fn take_step_rows<const CAPTURE: bool, T, A, R: StepRows>(
    lane: &mut Lane<T, A>,
    block: Block<'_>,
    rows: &mut R,
    host: &mut HostRows<'_>,
    reading: bool,
    capture_active: bool,
    doubt: bool,
) -> Result<(Taken, Vec<f32>), Failed> {
    if !CAPTURE || reading || !capture_active {
        let taken = take_rows(0, lane, block, rows, host)?.sound(doubt)?;
        return Ok((taken, Vec::new()));
    }
    if host.needs(0) {
        let mut lps = Vec::with_capacity(block.drafts.len() + 1);
        let mut scoped = HostRows {
            mask: host.mask,
            lists: host.lists,
            link: host.link.as_deref_mut(),
            logprobs: Some(&mut lps),
        };
        let taken = take_rows_with_capture_logprobs(0, lane, block, rows, &mut scoped)?.sound(doubt)?;
        if lps.len() != taken.tokens.len() {
            return Err(Failed::from(format!(
                "decode capture logprob count mismatch: got {} for {} committed rows",
                lps.len(),
                taken.tokens.len(),
            )));
        }
        return Ok((taken, lps));
    }
    let vocab = block.vocab;
    let mut cap_rows = CaptureRows {
        inner: rows,
        cached: Vec::with_capacity(block.drafts.len() + 1),
    };
    let taken = take_rows(0, lane, block, &mut cap_rows, host)?.sound(doubt)?;
    let committed = taken.tokens.len();
    if committed == 0 {
        return Ok((taken, Vec::new()));
    }
    let dev = crate::engine::shared::sampling::dev_params(&lane.params, vocab as u64);
    let need_bytes = vocab.checked_mul(2).ok_or("vocabulary overflow")?;
    let mut lps = Vec::with_capacity(committed);
    for (row, &tok) in taken.tokens.iter().enumerate() {
        let bytes = match cap_rows.cached.get_mut(row).and_then(Option::take) {
            Some(bytes) => bytes,
            None => {
                let bytes = cap_rows.inner.logits(row)?;
                let slice = bytes.get(..need_bytes).ok_or("a short row of scores")?;
                if !crate::logit_row::finite_bytes(slice) {
                    return Err(Failed::not_finite(doubt));
                }
                bytes
            }
        };
        let slice = bytes.get(..need_bytes).ok_or("a short row of scores")?;
        lps.push(crate::logprobs::row_logprobs(slice, &dev, tok, 0).logprob as f32);
    }
    Ok((taken, lps))
}

/// The rows of a step as the card holds them.
struct Readout<'a> {
    r: &'a mut Resident,
    lease: &'a Lease,
    step: Option<&'a Drafted>,
}

impl StepRows for Readout<'_> {
    fn pick(&mut self, row: usize) -> Reply<i32> {
        Ok(match self.step {
            Some(s) => *s.picks.get(row).ok_or("a step without its choices")? as i32,
            None => self.r.token().map_err(|e| format!("readout: {e}"))? as i32,
        })
    }

    fn logits(&mut self, row: usize) -> Reply<Vec<u8>> {
        self.r.logits(row as u32).map_err(|e| format!("logits: {e}"))
    }

    fn list(&mut self, row: usize) -> Reply<Option<Vec<u8>>> {
        let rows = self.r.layout.rows as usize;
        self.r.lister.row(&mut self.r.session, self.lease, 0, row, rows).map(Some).map_err(|e| format!("lists: {e}"))
    }
}

impl<const CAPTURE: bool> LaneServer for Server<CAPTURE> {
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
        Some(self.all_widths())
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
        self.kept.idle(&mut self.resident.session, may_save, stop, &|| lease.verify()).map_err(|e| format!("copy a prompt to host memory or disk: {e}"))
    }

    fn prompt_rows(&self) -> Option<[u64; 2]> {
        self.lane.as_ref().map(|l| [l.pos.min(l.prompt.len()) as u64, l.auxiliary.plan.resume])
    }

    fn take_drafts(&mut self) -> Vec<i32> {
        std::mem::take(&mut self.drafted)
    }

    fn set_steer_dose_next(&mut self, lane: usize, dose: f32, mode: u8) -> Reply<()> {
        if lane != 0 {
            return Err(format!("Gemma 4 Direct runs one lane, not {lane}"));
        }
        self.steer_next = (crate::engine::direct_steer::SteerStart::Fixed(dose), mode);
        Ok(())
    }

    fn set_steer_auto_next(&mut self, lane: usize, reading: Option<usize>, verdict_row: usize) -> Reply<()> {
        if lane != 0 {
            return Err(format!("Gemma 4 Direct runs one lane, not {lane}"));
        }
        self.steer_next = (
            crate::engine::direct_steer::SteerStart::Auto { reading, verdict_row },
            crate::engine::direct_steer::WIRE_MODE_AUTO_UNARMED,
        );
        Ok(())
    }

    fn set_steer_dose_live(&mut self, lane: usize, dose: f32, mode: u8) -> Reply<()> {
        if lane != 0 {
            return Err(format!("Gemma 4 Direct runs one lane, not {lane}"));
        }
        self.steer_auto_probe = None;
        if self.resident.steer_update(dose)? {
            // Rows written before and after a mid-request dose change differ: drop held prefix
            // state so nothing from this request can ever be reused under a fixed-dose mark.
            self.kept.failed();
        }
        if let Some(ro) = self.steer_readout.as_mut() {
            ro.note_live(0, mode, self.resident.steer_current_dose());
        }
        Ok(())
    }

    fn clear_all(&mut self) {
        self.steer_auto_probe = None;
        if let Some(ro) = self.steer_readout.as_mut() {
            ro.end(0);
        }
        if let Some(lane) = self.lane.take() {
            if lane.pos < lane.prompt.len() {
                self.kept.failed();
            }
            // The request is gone: a reader that fails here fails the next one's start.
            let _ = self.resident.tap_end();
            if CAPTURE {
                let _ = self.capture.as_mut().map(Capture::end);
            }
        }
        self.owner.clear();
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], mut host: HostRows<'_>) -> Stepped {
        let mut dones = Vec::new();
        let mut refused = Vec::new();
        let mut steer_verdicts = Vec::new();
        if cancels.contains(&0) {
            self.steer_auto_probe = None;
            if let Some(lane) = self.lane.take() {
                self.kept.cancelled();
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
            let images = self.vision.as_mut().map(|v| {
                v.report = None;
                std::mem::take(&mut v.next)
            });
            let images = images.unwrap_or_default();
            let clips = self.audio.as_mut().map(|x| std::mem::take(&mut x.next)).unwrap_or_default();
            let pads = (self.vision.as_ref().map_or([-1; 2], |v| v.spec.pads()), self.audio.as_ref().map(|x| x.input.pad));
            let sizes: (Vec<u64>, Vec<u64>) = (images.iter().map(|i| i.n_tokens() as u64).collect(), clips.iter().map(|c| c.tokens as u64).collect());
            let (start, wire_mode) = std::mem::replace(
                &mut self.steer_next,
                (
                    crate::engine::direct_steer::SteerStart::Fixed(0.0),
                    crate::engine::direct_steer::WIRE_MODE_OFF,
                ),
            );
            // What the request itself has wrong ends it alone: nothing of it has reached the card.
            let read = || {
                let prompt = check_request(&a.prompt, &a.params, self.ctx, self.vocab)?;
                let runs = paired_runs(&a.prompt, &pads.0, pads.1, &sizes.0, &sizes.1)?;
                let ids = in_order(&runs, image_ids(&images, &spans(&runs, MediaKind::Image)), clip_ids(&clips, &spans(&runs, MediaKind::Audio)))?;
                Ok::<_, String>((prompt, runs, ids, request_widths(&self.all_widths(), &a.params)?))
            };
            let (prompt, runs, mut ids, widths) = match read() {
                Ok(read) => read,
                Err(why) => {
                    refused.push((a.lane, why));
                    continue;
                }
            };
            let (init_dose, probe) = match start {
                crate::engine::direct_steer::SteerStart::Fixed(d) => (d, None),
                crate::engine::direct_steer::SteerStart::Auto { reading, verdict_row } => {
                    if let Err(why) = self.resident.check_auto_verdict_row(prompt.len(), verdict_row) {
                        refused.push((a.lane, why));
                        continue;
                    }
                    (0.0, Some((reading, verdict_row)))
                }
            };
            self.steer_auto_probe = probe;
            let steer_mark = self.resident.steer_begin(init_dose, !images.is_empty() || !clips.is_empty())?;
            if let Some(m) = steer_mark {
                ids.insert(0, m);
            }
            let mut params = a.params;
            // The family's draw (coupled, with draft truncation), on every backend.
            (params.coupled, params.draft_trunc) = (true, true);
            let kmax = widths.iter().max().map_or(0, |&k| k as usize);
            let (makers, own): (Vec<_>, Vec<_>) = self.widths.iter().map(|(m, ks)| (*m, ks.iter().copied().filter(|k| widths.contains(k)).collect::<Vec<_>>())).filter(|x| !x.1.is_empty()).unzip();
            // (a request that drafts as the last one did begins with what that one learned)
            let last = self.drafting.as_ref().filter(|(d, _)| d.makers == makers && d.own == own);
            let behind = last.and_then(|(d, pos)| Some(d.policy.as_ref()?.next(pos.abs_diff(prompt.len()) < NEAR)));
            let drafters: Vec<_> = makers.iter().zip(&own).map(|(m, ks)| (ks.as_slice(), *m == Maker::Block)).collect();
            let policy = behind.or_else(|| (!drafters.is_empty()).then(|| Handover::new(&drafters)));
            let drafting = Drafting { policy, makers, own, stats: SpecStats::of_width(kmax), ..Default::default() };
            self.owner.admit(0, prompt.len());
            let (started, lease) = (Instant::now(), &self.owner.lease);
            let r = &mut self.resident;
            let mut plan = self.kept.begin(&mut r.session, &a.prompt, &ids, params.reuse(), &|| lease.verify()).map_err(|e| {
                self.kept.failed();
                format!("start from a kept prompt: {e}")
            })?;
            // Under a Phase-1 Mode::Auto probe, `verdict_row` MUST execute fresh in a prompt tile.
            if let Some((_, vrow)) = probe {
                if plan.resume as usize > vrow {
                    self.kept.failed();
                    plan = self.kept.begin(&mut r.session, &a.prompt, &ids, false, &|| lease.verify()).map_err(|e| {
                        self.kept.failed();
                        format!("start auto probe cold: {e}")
                    })?;
                    plan.resume = 0;
                }
            }
            // Images that attend both ways: a position inside one goes on from its first row.
            let blocks = if self.resident.layout.d.image_blocks { spans(&runs, MediaKind::Image) } else { vec![] };
            plan.resume = stop_row(plan.resume as usize, &blocks) as u64;
            self.owner.live.set_cached(plan.resume);
            let placed = self.encode(images, clips, &runs, blocks, encode_resume_for(probe.is_some(), plan.resume as usize))?;
            self.resident.tap_begin(params.insight.clone(), prompt.len()).map_err(|e| format!("Direct taps: {e}"))?;
            if CAPTURE {
                self.capture.as_mut().ok_or("missing Direct decode capture")?.begin(&a.prompt);
            }
            if let Some(ro) = self.steer_readout.as_mut() {
                ro.begin(0, params.insight.clone(), wire_mode, init_dose);
            } else if self.resident.steer_plan().is_some() {
                if let Some(tap) = params.insight.as_ref() {
                    tap.no_readout(crate::engine::direct_steer::NO_READOUT_REASON);
                }
            }
            let at = plan.resume as usize;
            let mut lane = Lane::new(prompt, params, Reuse { ids: a.prompt, media: ids, plan, placed, drafting });
            (lane.pos, lane.started) = (at, started);
            self.lane = Some(lane);
        }
        let Some(lane) = self.lane.as_mut() else {
            self.owner.completed();
            return Ok(BatchLaneStepResult { tokens: Vec::new(), dones, refused, ..Default::default() });
        };
        lane.stepped();
        self.drafted.clear();
        // One submission of prompt tiles per call: a cancellation waits for no more than that.
        let reading = lane.pos < lane.prompt.len();
        let before_pos = lane.pos;
        if reading {
            self.prompt()?;
            if let Some((reading_idx, vrow)) = self.steer_auto_probe {
                let after_pos = self.lane.as_ref().map_or(0, |l| l.pos);
                if before_pos <= vrow && vrow < after_pos {
                    self.steer_auto_probe = None;
                    let (verdict, mark) = self.resident.steer_eval_auto_1l(reading_idx, vrow)?;
                    if let Some(ro) = self.steer_readout.as_mut() {
                        ro.note_prompt_verdict(0, &verdict);
                    }
                    steer_verdicts.push((0, verdict));
                    if verdict.armed && verdict.dose != 0.0 {
                        // Armed: discard unsteered probe state and restart prompt from row 0 at
                        // verdict.dose with fixed_dose_mark (may hit steered prefix cache).
                        self.kept.failed();
                        let lane = self.lane.as_mut().ok_or("inactive lane")?;
                        if let Some(m) = mark {
                            lane.auxiliary.media.insert(0, m);
                        }
                        let lease = &self.owner.lease;
                        let mut plan = self
                            .kept
                            .begin(
                                &mut self.resident.session,
                                &lane.auxiliary.ids,
                                &lane.auxiliary.media,
                                lane.params.reuse(),
                                &|| lease.verify(),
                            )
                            .map_err(|e| {
                                self.kept.failed();
                                format!("restart armed auto prompt: {e}")
                            })?;
                        plan.resume = stop_row(plan.resume as usize, &lane.auxiliary.placed.blocks) as u64;
                        self.owner.live.set_cached(plan.resume);
                        lane.pos = plan.resume as usize;
                        lane.auxiliary.plan = plan;
                        self.owner.advanced(0, lane.pos, lane.started.elapsed());
                        self.owner.completed();
                        return Ok(BatchLaneStepResult {
                            tokens: Vec::new(),
                            dones,
                            refused,
                            steer_verdicts,
                            ..Default::default()
                        });
                    }
                }
            }
        }
        let lane = self.lane.as_mut().ok_or("inactive lane")?;
        let (r, owner) = (&mut self.resident, &mut self.owner);
        if lane.pos < lane.prompt.len() {
            owner.advanced(0, lane.pos, lane.started.elapsed());
            owner.completed();
            return Ok(BatchLaneStepResult { tokens: Vec::new(), dones, refused, steer_verdicts, ..Default::default() });
        }
        if !reading {
            let lease = &owner.lease;
            self.kept.before_step(&mut r.session, lane.pos as u64, &|| lease.verify()).map_err(|e| format!("copy a prompt to host memory: {e}"))?;
        }
        part(Phase::Verify);
        // The input position whose readout picks the next token: a prompt's last row, or a step's first.
        let (at, step) = if reading { (lane.pos - 1, None) } else { (lane.pos, decode(r, lane, &owner.lease)?) };
        if !reading {
            let verify_rows = step.as_ref().map_or(1u32, |s| s.drafts.len() as u32 + 1);
            r.verify_steer_step(verify_rows)?;
        }
        part(Phase::Readout);
        let rows = step.as_ref().map_or(1, |s: &Drafted| s.drafts.len() + 1);
        // (the step may have more drafts than the request takes: those count as if they were not there)
        let drafts: Vec<i32> = step.as_ref().map_or(vec![], |s| lane.params.draft_tokens.keep(&s.drafts).iter().map(|&d| d as i32).collect());
        self.drafted.extend(&drafts);
        let first = lane.first_tok_at.is_none();
        let block = Block { at, drafts: &drafts, vocab: self.vocab, limit: self.ctx, eos: &self.eos };
        r.lister.stale();
        let capture_active = CAPTURE && self.capture.as_ref().is_some_and(Capture::is_active);
        let (taken, logprobs) = take_step_rows::<CAPTURE, _, _, _>(
            lane,
            block,
            &mut Readout { r: &mut *r, lease: &owner.lease, step: step.as_ref() },
            &mut host,
            reading,
            capture_active,
            self.kept.doubt(),
        )
        .map_err(|e| e.at("Gemma 4 Direct"))?;
        if first && !taken.tokens.is_empty() {
            r.tap_prefilled(lane.prompt.len(), lane.auxiliary.plan.resume);
        }
        let Taken { tokens, eos, full, stopped, own } = taken;
        if CAPTURE && (capture_active || self.steer_readout.is_some()) && !reading && !tokens.is_empty() {
            let committed = tokens.len();
            let first = lane.generated.len().checked_sub(committed).filter(|&i| i > 0)
                .ok_or("decode capture without its input token")?;
            let width = rows as u32;
            let host_rows = self.host_rows.as_mut().ok_or("missing shared HostRows")?;
            owner.lease.verify()?;
            host_rows.begin_step();
            if capture_active {
                if logprobs.len() != committed {
                    return Err(format!(
                        "Gemma 4 Direct: decode capture logprob count {} != committed {committed}",
                        logprobs.len(),
                    )
                    .into());
                }
                let capture = self.capture.as_mut().ok_or("missing Direct decode capture")?;
                let previous = lane.generated[first - 1];
                let inputs = std::iter::once(previous).chain(drafts.iter().copied()).take(committed).collect::<Vec<_>>();
                capture.step_on_rows(
                    host_rows,
                    Step { lane: 0, pos: at, width, committed, odd: false },
                    &inputs,
                    &tokens,
                    &logprobs,
                    |buf, off, len| r.session.download_range(buf, off, len).map_err(|e| e.to_string()),
                )?;
            }
            if let Some(ro) = self.steer_readout.as_mut() {
                let applied = r.steer_current_dose();
                ro.step_lane(
                    host_rows,
                    crate::engine::insight::direct::lanes::StepPlanes::Own { width, odd: false },
                    0,
                    committed,
                    first as u64,
                    applied,
                );
            }
        }
        let tokens: Vec<(usize, i32)> = tokens.into_iter().map(|t| (0, t)).collect();
        // The card holds its own argmax; any other choice is written before a plain step.
        let on_card = step.is_none() && own && stopped.is_none();
        part(Phase::Other);
        let own = &mut lane.auxiliary.drafting;
        (own.state, own.on_card) = ((tokens.len() as u32).saturating_sub(1), on_card);
        if let (false, false) = (drafts.is_empty(), tokens.is_empty()) {
            let (k, accepted) = (drafts.len(), tokens.len() - 1);
            own.stats.verified_launch(k, accepted);
            if let Some(policy) = &mut own.policy {
                policy.observe(own.last, rows as u64 - 1, accepted, own.took_ms);
            }
            r.committed(at as u32, rows as u32, tokens.len() as u32).map_err(|e| format!("Direct taps: {e}"))?;
        }
        lane.pos = at + tokens.len().max(1);
        owner.drafted(drafts.len());
        owner.advanced(0, lane.pos, lane.started.elapsed());
        if eos || full || stopped.is_some() {
            let lane = self.lane.take().ok_or("inactive lane")?;
            let report = self.finish(lane, eos, stopped.is_some())?;
            dones.push((0, report));
        }
        self.owner.completed();
        Ok(BatchLaneStepResult { tokens, dones, refused, steer_verdicts, ..Default::default() })
    }
}

/// Opens the load of `cfg` for a worker: what was admitted, its owner and the resident programs, whose
/// layout is the plan's byte for byte.
pub(super) fn open_resident(cfg: &EngineConfig, h6: &Path, parent: Option<u32>) -> Reply<(Admitted, Owner, Resident)> {
    let profile = direct_owner::staged_profile();
    // (the parent settled the room for commands, and started this process on a profile that has it)
    let mut adm = admit(&EngineConfig { more_commands: Some(direct_owner::own_more_commands(false)?), ..cfg.clone() }, card_bytes(cfg)?, profile.is_some())?;
    // (all together: the load, its pictures and its clips take the room of the same host)
    let lanes = adm.images.as_ref().filter(|_| cfg.lanes > 1);
    let pictures = lanes.map(|(geo, _)| LaneImages::stage(cfg, &geo.spec));
    let clips = adm.audio.as_ref().zip(lanes).map(|(a, (geo, _))| a.room(geo.spec.token_row()).stage());
    adm.check_host(pictures.into_iter().chain(clips))?;
    let files = adm.files(cfg)?;
    let owner = Owner::open(&cfg.model_dir, cfg.lanes.max(1) as u32, &adm.report, parent)?;
    let plan = adm.taps.take();
    let tapping = profile.as_deref().map(|profile| Tapping { profile, plan });
    let images = adm.images.as_ref().map(|(geo, z)| (geo.d, *z));
    let draft = adm.draft.iter().map(|(own, sizes)| (own, sizes.clone())).collect();
    let beside = Beside { bytes: adm.beside_bytes(), more_commands: adm.more, tapping, images, tower: adm.tower.clone(), hearing: adm.hearing.clone(), draft, fp8: adm.fp8.as_ref(), suppress: adm.suppress.clone(), steer: adm.steer.take(), lanes: adm.kept.lanes.map(|l| (l.0, l.1)) };
    let opened = Resident::open(&adm.spec, &adm.d, &cfg.model_dir, &files, &cfg.kernels_dir, h6, adm.ctx, beside, &owner.live, &owner.lease);
    let resident = opened.map_err(|e| {
        owner.live.set_phase("idle", "Gemma 4 Direct load failed");
        format!("Gemma 4 Direct load: {e}")
    })?;
    // The layout the session built is the one the parent admitted, byte for byte.
    match report(&resident.layout, &adm.kept, adm.tap_bytes, adm.encoder_bytes).map(|r| crate::engine::shared::session_size::with_more_commands(r, adm.more)) {
        Ok((r, total)) if r.matches_plan(adm.total) && total == adm.total && r.totals() == owner.ledger => {
            r.log_plan();
            r.publish_live(&owner.live);
            crate::engine::mem_report::note_sram_peak(&owner.live, &resident.session);
        }
        _ => {
            let why = direct_owner::load_failed("Gemma 4 Direct memory plan changed during loading".into(), resident.close());
            owner.live.set_phase("idle", "Gemma 4 Direct load failed");
            return Err(why);
        }
    }
    Ok((adm, owner, resident))
}

impl<const CAPTURE: bool> BatchLaneServer for Server<CAPTURE> {
    fn open_with_parent(cfg: &EngineConfig, h6: &Path, _lanes: u32, parent: Option<u32>) -> Reply<Self> {
        let (mut adm, owner, mut resident) = open_resident(cfg, h6, parent)?;
        let areas = [resident.hbm];
        let made = reuse::state_of(&resident.layout).map_err(Into::into).and_then(|state| {
            let disk = state.disk(cfg.prompt_store.as_ref(), &reuse::key(cfg, adm.spec.fp8_weights, &resident.layout), &areas, adm.kept.slots)?;
            state.open(&mut resident.session, &areas, adm.kept.slots, adm.kept.park, disk, &|| owner.lease.before_program())
        });
        let kept = match made {
            Ok(kept) => kept,
            Err(e) => {
                let why = direct_owner::load_failed(settled(format!("Gemma 4 Direct prompt reuse: {e}"), &mut resident.session), resident.close());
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
        let widths: Vec<_> = resident.progs.as_ref().map_or_else(Vec::new, |p| Maker::ALL.map(|m| (m, p.steps.drafts(m))).into_iter().filter(|x| !x.1.is_empty()).collect());
        let ks = Maker::ALL.map(|maker| widths.iter().find(|(m, _)| *m == maker)
            .map_or_else(Vec::new, |(_, ks)| ks.iter().map(|&k| k as u32).collect()));
        let rows = super::draft::step_rows(&ks);
        let capture_plan = adm.capture.take();
        let host_rows = match super::taps::bind_host_rows(&resident.layout, &rows, resident.hbm, capture_plan.as_ref()) {
            Ok(hr) => hr,
            Err(e) => {
                let why = direct_owner::load_failed(e, resident.close());
                owner.live.set_phase("idle", "Gemma 4 Direct host row reader failed to bind");
                return Err(why);
            }
        };
        let steer_readout = resident.steer_plan().filter(|steer| {
            capture_plan.as_ref().is_some_and(|capture| capture.units().any(|unit| unit == steer.layer))
        }).map(|plan| crate::engine::direct_steer::SteerReadout::new(plan, 1));
        let capture = if CAPTURE {
            match capture_plan.map(crate::engine::insight::direct::decode_capture::Plan::open_shared).transpose() {
                Ok(c) => c,
                Err(e) => {
                    let why = direct_owner::load_failed(e, resident.close());
                    owner.live.set_phase("idle", "Gemma 4 Direct capture failed to open");
                    return Err(why);
                }
            }
        } else {
            None
        };
        if let Some(msg) = startup_capture_notice::<CAPTURE, _>(capture.as_ref()) {
            eprintln!("{msg}");
        }
        let audio = adm.audio.map(|input| Audio { input, encoded: Kept::default(), next: Vec::new(), last: Vec::new() });
        Ok(Self { resident, host_rows, capture, steer_readout, owner, eos: adm.eos, ctx, vocab, lane: None, kept, vision, audio, widths, drafting: None, drafted: Vec::new(), steer_next: (crate::engine::direct_steer::SteerStart::Fixed(0.0), crate::engine::direct_steer::WIRE_MODE_OFF), steer_auto_probe: None })
    }

    fn close(self, _: Left) -> Reply<()> {
        let Self { resident, mut capture, owner, .. } = self;
        let closed = resident.close().map_err(|e| format!("close Gemma 4 Direct: {e}"));
        if let Some(capture) = capture.as_mut() {
            capture.abort();
        }
        owner.live.set_phase("idle", "closed");
        closed
    }
}

// TODO(proof #1217): an admitted prompt is nonempty, leaves the load room for its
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

/// [`check_prompt`], and that every draw of the request has settings a sampler takes.
fn check_request(prompt: &[i32], params: &GenParams, ctx: usize, vocab: usize) -> Reply<Vec<u32>> {
    crate::engine::shared::sampling::validate_sampler(params)?;
    check_prompt(prompt, ctx, vocab)
}

#[cfg(test)]
mod tests {
    use super::*;



    #[test]
    fn a_load_reads_every_header_ahead_of_the_grant() {
        let config = crate::engine::gemma4::tests::b31_config().replacen(r#""hidden_size""#, r#""max_position_embeddings": 262144, "hidden_size""#, 1);
        crate::engine::direct_load::up_to_the_grant::damaged_headers_end_it(concat!(module_path!(), "::a_load_reads_every_header_ahead_of_the_grant"), &config, |dir| {
            let mut cfg = EngineConfig::new(dir.into(), "kernels".into());
            cfg.max_ctx = 8192;
            super::open_resident(&cfg, Path::new("h6"), None).err().unwrap()
        });
    }

    #[test]
    fn a_request_no_sampler_draws_for_is_refused_before_the_card() {
        let of = |temperature, top_p| check_request(&[2, 3], &GenParams { temperature, top_p, ..Default::default() }, 4096, 10);
        assert_eq!(of(0.7, 0.9).unwrap(), vec![2, 3]);
        for (temperature, top_p) in [(0.7, 1.5), (0.7, -0.1), (1e-40, 1.0), (-1.0, 1.0), (f32::NAN, 1.0)] {
            assert!(of(temperature, top_p).is_err(), "{temperature} {top_p}");
        }
    }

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
            let r = soft_rows(&mut kept, clips, &[(4, 3), (8, 3)], resume, |clips| {
                ran.extend(clips.iter().map(|c| c.values[0]));
                Ok(clips.iter().map(|c| vec![c.values[0]]).collect())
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
    fn auto_probe_retains_cached_prefix_media_for_armed_replay() {
        let clip = |v: u16| Clip { tokens: 3, values: vec![v; 4] };
        let mut kept = Kept::default();
        // Prime the encoder cache on turn 1 (unsteered prompt with clip before row 1024).
        let (rows1, _) = soft_rows(&mut kept, vec![clip(7)], &[(4, 3)], 0, |c| Ok(vec![vec![c[0].values[0]]])).unwrap();
        assert_eq!(rows1.len(), 1);
        assert!(rows1[0].is_some());
        // Non-auto resume past the clip omits its rows (None).
        let (rows_plain, _) = soft_rows(&mut kept, vec![clip(7)], &[(4, 3)], encode_resume_for(false, 1024), |_| panic!("should skip")).unwrap();
        assert!(rows_plain[0].is_none());
        // Mode::Auto probe with resume = 1024 MUST encode from 0 (hitting Kept LRU) so armed
        // replay from row 0 never fails with "image or clip was not encoded".
        let (rows_auto, reused) = soft_rows(&mut kept, vec![clip(7)], &[(4, 3)], encode_resume_for(true, 1024), |_| panic!("must reuse from Kept")).unwrap();
        assert_eq!(reused, 1);
        assert_eq!(rows_auto[0].as_deref().map(|v| v[0]), Some(7));
    }

    #[test]
    fn the_worker_profile_is_its_own() {
        assert_eq!(PROFILE.version, u64::from_le_bytes(*b"G4DRAW06"));
        assert_eq!(PROFILE.worker_arg, "--g4-direct-worker");
        assert!(PROFILE.dense_conversion && !PROFILE.predicted_position);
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

    #[test]
    fn capture_logprobs_match_request_logprobs_for_greedy_seeded_forced_and_host_picked_steps() {
        use crate::engine::direct_batch_pick::{Control, LIST, ROW, ROW_LOGPROB};
        use crate::engine::direct_row_list;
        use crate::engine::direct_wire::Link;
        use crate::logprobs::LogprobTap;
        use crate::sampler_penalty::{Bias, Penalties, TokenMask};
        use std::os::unix::net::UnixStream;

        const V: usize = 3072;
        let bf = crate::fp8::f32_to_bf16_rne;
        let make_row = |seed: u32, peak: u32| -> Vec<u16> {
            (0..V as u32)
                .map(|t| {
                    let base = (crate::sampler::fmix32(t ^ seed) % 2048) as f32 / 128.0 - 8.0;
                    bf(if t == peak { 12.0 } else { base })
                })
                .collect()
        };

        struct MockRows {
            rows: Vec<Vec<u16>>,
            picks: Vec<i32>,
            logits_reads: Vec<usize>,
            list_reads: Vec<usize>,
        }
        impl MockRows {
            fn new(rows: Vec<Vec<u16>>) -> Self {
                let picks = rows
                    .iter()
                    .map(|r| {
                        r.iter()
                            .enumerate()
                            .max_by(|(ia, a), (ib, b)| {
                                crate::fp8::bf16_to_f32(**a)
                                    .total_cmp(&crate::fp8::bf16_to_f32(**b))
                                    .then(ib.cmp(ia))
                            })
                            .map(|(i, _)| i as i32)
                            .unwrap()
                    })
                    .collect();
                Self { rows, picks, logits_reads: Vec::new(), list_reads: Vec::new() }
            }
        }
        impl StepRows for MockRows {
            fn pick(&mut self, row: usize) -> Reply<i32> {
                Ok(self.picks[row])
            }
            fn logits(&mut self, row: usize) -> Reply<Vec<u8>> {
                self.logits_reads.push(row);
                Ok(self.rows[row].iter().flat_map(|w| w.to_le_bytes()).collect())
            }
            fn list(&mut self, row: usize) -> Reply<Option<Vec<u8>>> {
                self.list_reads.push(row);
                Ok(Some(direct_row_list::list_of(&self.rows[row])))
            }
        }

        // 1. Worker greedy (both peak != 0 and peak == 0 where `unfounded` already downloads row 0):
        //    capture reads each committed row at most once and matches LogprobTap bit-for-bit.
        for peak in [17u32, 0u32] {
            let row = make_row(101 + peak, peak);
            let tap = LogprobTap::new(0);
            let p_ref = GenParams { max_new: 8, temperature: 0.0, logprobs: Some(tap.clone()), ..Default::default() };
            let mut ctrl = Control::new(&p_ref, 4).unwrap();
            let want_tok = ctrl.pick_row(&p_ref, &mut row.clone(), 5, 4).unwrap();
            let want_lp = tap.pop().unwrap().logprob as f32;

            let p_worker = GenParams { max_new: 8, temperature: 0.0, ..Default::default() };
            let mut lane_off = Lane::new(vec![1; 4], p_worker.clone(), ());
            lane_off.generated.push(5);
            let mut mock_off = MockRows::new(vec![row.clone()]);
            let (t_off, lp_off) = take_step_rows::<false, _, _, _>(
                &mut lane_off,
                Block { at: 4, drafts: &[], vocab: V, limit: 64, eos: &[] },
                &mut mock_off,
                &mut HostRows::default(),
                false,
                false,
                false,
            )
            .unwrap();
            assert_eq!(t_off.tokens, vec![want_tok]);
            assert!(lp_off.is_empty());

            let mut lane_on = Lane::new(vec![1; 4], p_worker, ());
            lane_on.generated.push(5);
            let mut mock_on = MockRows::new(vec![row.clone()]);
            let (t_on, lp_on) = take_step_rows::<true, _, _, _>(
                &mut lane_on,
                Block { at: 4, drafts: &[], vocab: V, limit: 64, eos: &[] },
                &mut mock_on,
                &mut HostRows::default(),
                false,
                true,
                false,
            )
            .unwrap();
            assert_eq!(t_on.tokens, t_off.tokens);
            assert_eq!(mock_on.logits_reads, vec![0], "peak={peak}: must read row 0 exactly once");
            assert_eq!(lp_on.len(), 1);
            assert_eq!(lp_on[0].to_bits(), want_lp.to_bits(), "greedy logprob mismatch for peak={peak}");
        }

        // 2. Worker seeded sampled (shortlist-eligible top_k=32): token choice identical capture-off
        //    vs capture-on, logits downloaded once, logprob matches LogprobTap bit-for-bit.
        {
            let row = make_row(202, 42);
            let tap = LogprobTap::new(0);
            let p_ref = GenParams {
                max_new: 8,
                temperature: 0.75,
                top_k: 32,
                top_p: 0.92,
                seed: 11,
                coupled: true,
                draft_trunc: true,
                logprobs: Some(tap.clone()),
                ..Default::default()
            };
            let mut ctrl = Control::new(&p_ref, 4).unwrap();
            let want_tok = ctrl.pick_row(&p_ref, &mut row.clone(), 5, 4).unwrap();
            let want_lp = tap.pop().unwrap().logprob as f32;

            let p_worker = GenParams { logprobs: None, ..p_ref.clone() };
            let mut lane_off = Lane::new(vec![1; 4], p_worker.clone(), ());
            lane_off.generated.push(5);
            let mut mock_off = MockRows::new(vec![row.clone()]);
            let (t_off, lp_off) = take_step_rows::<false, _, _, _>(
                &mut lane_off,
                Block { at: 4, drafts: &[], vocab: V, limit: 64, eos: &[] },
                &mut mock_off,
                &mut HostRows::default(),
                false,
                false,
                false,
            )
            .unwrap();
            assert_eq!(t_off.tokens, vec![want_tok]);
            assert!(lp_off.is_empty());

            let mut lane_on = Lane::new(vec![1; 4], p_worker, ());
            lane_on.generated.push(5);
            let mut mock_on = MockRows::new(vec![row.clone()]);
            let (t_on, lp_on) = take_step_rows::<true, _, _, _>(
                &mut lane_on,
                Block { at: 4, drafts: &[], vocab: V, limit: 64, eos: &[] },
                &mut mock_on,
                &mut HostRows::default(),
                false,
                true,
                false,
            )
            .unwrap();
            assert_eq!(t_on.tokens, t_off.tokens);
            assert!(mock_on.list_reads.is_empty(), "capture skips worker shortlist");
            assert_eq!(mock_on.logits_reads, vec![0], "sampled capture downloads row once");
            assert_eq!(lp_on[0].to_bits(), want_lp.to_bits());
        }

        // 3. Unlogged forced token on worker path: scores the forced token matching LogprobTap.
        {
            let row = make_row(303, 9);
            let tap = LogprobTap::new(0);
            let p_ref = GenParams {
                max_new: 8,
                temperature: 0.0,
                force_tokens: Some(vec![5, 21]),
                logprobs: Some(tap.clone()),
                ..Default::default()
            };
            let mut ctrl = Control::new(&p_ref, 4).unwrap();
            let want_tok = ctrl.pick_row(&p_ref, &mut row.clone(), 5, 4).unwrap();
            assert_eq!(want_tok, 21);
            let want_lp = tap.pop().unwrap().logprob as f32;

            let mut lane_on = Lane::new(vec![1; 4], GenParams { logprobs: None, ..p_ref }, ());
            lane_on.generated.push(5);
            let mut mock_on = MockRows::new(vec![row]);
            let (t_on, lp_on) = take_step_rows::<true, _, _, _>(
                &mut lane_on,
                Block { at: 4, drafts: &[], vocab: V, limit: 64, eos: &[] },
                &mut mock_on,
                &mut HostRows::default(),
                false,
                true,
                false,
            )
            .unwrap();
            assert_eq!(t_on.tokens, vec![21]);
            assert_eq!(lp_on[0].to_bits(), want_lp.to_bits());
        }

        // 4. Parent-picked (host.needs(0)):
        //    (a) unmasked greedy and unmasked seeded with logprobs: true -> capture agrees with
        //        LogprobTap bit-for-bit over ROW_LOGPROB.
        //    (b) masked (logit_bias + logprobs: true) -> API LogprobTap gets finite post-mask
        //        logprob, while GDMTAPS1 capture receives NaN (never mixed with unmasked rows).
        for (masked, temperature) in [(false, 0.0), (false, 0.7), (true, 0.0)] {
            let row = make_row(404 + u32::from(masked), 12);
            let tap = LogprobTap::new(1);
            let penalties = if masked {
                Penalties {
                    bias: TokenMask::new(vec![(12, Bias::Ban)]),
                    ..Penalties::for_vocab(V as u64)
                }
            } else {
                Penalties::default()
            };
            let p = GenParams {
                max_new: 8,
                temperature,
                top_k: 40,
                seed: 19,
                penalties,
                logprobs: Some(tap.clone()),
                ..Default::default()
            };
            let (a, b) = UnixStream::pair().unwrap();
            let mut parent = Link::new(a).unwrap();
            let row_child = row.clone();
            let p_child = p.clone();
            let worker = std::thread::spawn(move || {
                let mut link = Link::new(b).unwrap();
                let mut host = HostRows { mask: 1, lists: 0, link: Some(&mut link), logprobs: None };
                let mut lane = Lane::new(vec![1; 4], p_child, ());
                lane.generated.push(5);
                let mut mock = MockRows::new(vec![row_child]);
                take_step_rows::<true, _, _, _>(
                    &mut lane,
                    Block { at: 4, drafts: &[], vocab: V, limit: 64, eos: &[] },
                    &mut mock,
                    &mut host,
                    false,
                    true,
                    false,
                )
                .unwrap()
            });
            let tag = parent.code().unwrap();
            assert_eq!(tag, ROW_LOGPROB);
            assert_eq!(parent.recv_u64().unwrap(), 0);
            let mut ctrl = Control::new(&p, 4).unwrap();
            assert!(ctrl.answer_with_logprob(&mut parent, tag, &p, V as u64, 4, false).unwrap());
            assert!(ctrl.error.is_none(), "unexpected host pick error: {:?}", ctrl.error);
            let (taken, lps) = worker.join().unwrap();
            let api_lp = tap.pop().unwrap();
            assert_eq!(taken.tokens, vec![api_lp.token]);
            assert_eq!(lps.len(), 1);
            if masked {
                assert!(api_lp.logprob.is_finite(), "API logprob still returns post-mask value");
                assert!(lps[0].is_nan(), "masked row must report NaN to GDMTAPS1, got {}", lps[0]);
            } else {
                assert_eq!(lps[0].to_bits(), (api_lp.logprob as f32).to_bits());
            }
        }

        // 5. Prefill (`reading == true`): capture does zero logits reads and returns empty logprobs.
        {
            let row = make_row(505, 3);
            let mut lane = Lane::new(vec![1; 4], GenParams { max_new: 8, temperature: 0.0, ..Default::default() }, ());
            let mut mock = MockRows::new(vec![row]);
            let (taken, lps) = take_step_rows::<true, _, _, _>(
                &mut lane,
                Block { at: 3, drafts: &[], vocab: V, limit: 64, eos: &[] },
                &mut mock,
                &mut HostRows::default(),
                true,
                true,
                false,
            )
            .unwrap();
            assert_eq!(taken.tokens, vec![3]);
            assert!(lps.is_empty());
            assert!(mock.logits_reads.is_empty());
        }

        // 6. Verify capture-off host-pick never emits ROW_LOGPROB (sends ROW only).
        {
            let row = make_row(606, 5);
            let tap = LogprobTap::new(0);
            let p = GenParams { max_new: 8, temperature: 0.0, logprobs: Some(tap), ..Default::default() };
            let (a, b) = UnixStream::pair().unwrap();
            let mut parent = Link::new(a).unwrap();
            let p_child = p.clone();
            let row_child = row.clone();
            let worker = std::thread::spawn(move || {
                let mut link = Link::new(b).unwrap();
                let mut host = HostRows { mask: 1, lists: 0, link: Some(&mut link), logprobs: None };
                let mut lane = Lane::new(vec![1; 4], p_child, ());
                lane.generated.push(5);
                let mut mock = MockRows::new(vec![row_child]);
                take_step_rows::<false, _, _, _>(
                    &mut lane,
                    Block { at: 4, drafts: &[], vocab: V, limit: 64, eos: &[] },
                    &mut mock,
                    &mut HostRows { mask: host.mask, lists: host.lists, link: host.link.as_deref_mut(), logprobs: None },
                    false,
                    true,
                    false,
                )
                .unwrap()
            });
            let tag = parent.code().unwrap();
            assert_eq!(tag, ROW);
            assert_ne!(tag, LIST);
            assert_eq!(parent.recv_u64().unwrap(), 0);
            let mut ctrl = Control::new(&p, 4).unwrap();
            assert!(ctrl.answer(&mut parent, tag, &p, V as u64, 4, false).unwrap());
            assert!(ctrl.error.is_none(), "unexpected host pick error: {:?}", ctrl.error);
            let (taken, lps) = worker.join().unwrap();
            assert_eq!(taken.tokens, vec![5]);
            assert!(lps.is_empty());
        }
    }

    #[test]
    fn capture_never_reads_or_reports_rejected_draft_rows() {
        use crate::engine::direct_batch_pick::{Control, ROW_LOGPROB};
        use crate::engine::direct_wire::Link;
        use crate::logprobs::LogprobTap;
        use std::os::unix::net::UnixStream;

        const V: usize = 64;
        let bf = crate::fp8::f32_to_bf16_rne;
        let row_with_peak = |peak: usize| -> Vec<u16> {
            (0..V).map(|t| bf(if t == peak { 20.0 } else { -2.0 + (t as f32) * 0.01 })).collect()
        };
        // Drafts propose [12, 13, 99, 15]; actual peaks are [12, 13, 14, 15].
        // Rows 0, 1 match drafts; row 2 gives bonus 14 != 99 -> committed = 3; row 3 is REJECTED.
        let rows = vec![row_with_peak(12), row_with_peak(13), row_with_peak(14), row_with_peak(15)];
        let drafts = [12, 13, 30, 15];

        struct GuardedRows {
            rows: Vec<Vec<u16>>,
            peaks: Vec<i32>,
            rejected_from: usize,
            logits_reads: Vec<usize>,
        }
        impl StepRows for GuardedRows {
            fn pick(&mut self, row: usize) -> Reply<i32> {
                assert!(row < self.rejected_from, "must never read pick of rejected draft row {row}");
                Ok(self.peaks[row])
            }
            fn logits(&mut self, row: usize) -> Reply<Vec<u8>> {
                assert!(row < self.rejected_from, "must never download logits of rejected draft row {row}");
                self.logits_reads.push(row);
                Ok(self.rows[row].iter().flat_map(|w| w.to_le_bytes()).collect())
            }
        }

        // Reference LogprobTap over the 3 committed rows (greedy and sampled).
        for temperature in [0.0f32, 0.5] {
            let tap = LogprobTap::new(0);
            let p_ref = GenParams { max_new: 16, temperature, seed: 3, logprobs: Some(tap.clone()), ..Default::default() };
            let mut ctrl = Control::new(&p_ref, 4).unwrap();
            let mut want_toks = Vec::new();
            let mut want_lps = Vec::new();
            for r in 0..3 {
                let tok = ctrl.pick_row(&p_ref, &mut rows[r].clone(), 5 + r as u32, 4 + r as u32).unwrap();
                want_toks.push(tok);
                want_lps.push(tap.pop().unwrap().logprob as f32);
            }
            assert_eq!(want_toks, vec![12, 13, 14]);

            // Worker path (greedy or sampled): row 3 is never read.
            let mut lane = Lane::new(vec![1; 4], GenParams { logprobs: None, ..p_ref.clone() }, ());
            lane.generated.push(5);
            let mut guarded = GuardedRows {
                rows: rows.clone(),
                peaks: vec![12, 13, 14, 15],
                rejected_from: 3,
                logits_reads: Vec::new(),
            };
            let (taken, lps) = take_step_rows::<true, _, _, _>(
                &mut lane,
                Block { at: 4, drafts: &drafts, vocab: V, limit: 64, eos: &[] },
                &mut guarded,
                &mut HostRows::default(),
                false,
                true,
                false,
            )
            .unwrap();
            assert_eq!(taken.tokens, want_toks);
            assert_eq!(guarded.logits_reads, vec![0, 1, 2], "temperature={temperature}: rejected row 3 must never be read");
            assert_eq!(lps.len(), 3);
            for i in 0..3 {
                assert_eq!(lps[i].to_bits(), want_lps[i].to_bits());
            }
        }

        // Parent-picked drafted path (ROW_LOGPROB): row 3 is never read or sent to parent.
        let tap = LogprobTap::new(0);
        let p = GenParams { max_new: 16, temperature: 0.0, logprobs: Some(tap.clone()), ..Default::default() };
        let (a, b) = UnixStream::pair().unwrap();
        let mut parent = Link::new(a).unwrap();
        let rows_child = rows.clone();
        let p_child = p.clone();
        let worker = std::thread::spawn(move || {
            let mut link = Link::new(b).unwrap();
            let mut host = HostRows { mask: 1, lists: 0, link: Some(&mut link), logprobs: None };
            let mut lane = Lane::new(vec![1; 4], p_child, ());
            lane.generated.push(5);
            let mut guarded = GuardedRows {
                rows: rows_child,
                peaks: vec![12, 13, 14, 15],
                rejected_from: 3,
                logits_reads: Vec::new(),
            };
            let res = take_step_rows::<true, _, _, _>(
                &mut lane,
                Block { at: 4, drafts: &drafts, vocab: V, limit: 64, eos: &[] },
                &mut guarded,
                &mut host,
                false,
                true,
                false,
            )
            .unwrap();
            (res, guarded.logits_reads)
        });
        let mut ctrl = Control::new(&p, 4).unwrap();
        for i in 0..3u64 {
            assert_eq!(parent.code().unwrap(), ROW_LOGPROB);
            assert_eq!(parent.recv_u64().unwrap(), 0);
            assert!(ctrl.answer_with_logprob(&mut parent, ROW_LOGPROB, &p, V as u64, 5 + i, false).unwrap());
        }
        let ((taken, lps), reads) = worker.join().unwrap();
        assert_eq!(reads, vec![0, 1, 2]);
        assert_eq!(taken.tokens, vec![12, 13, 14]);
        assert_eq!(lps.len(), 3);
        for lp in lps {
            assert_eq!(lp.to_bits(), (tap.pop().unwrap().logprob as f32).to_bits());
        }
    }

    #[test]
    fn capture_does_not_change_gemma4_plan_or_command_stream() {
        use super::super::draft::tests::assist;
        use super::super::plan::{dims, Draft, Extra, Layout};
        use super::super::reuse::Kept;
        use super::super::runtime::{programs_text, report, EncoderBytes};
        use super::super::taps;

        let d = dims(&crate::engine::gemma4::tests::e2b()).unwrap();
        // Under default (capture-off) NIC options, neither NIC taps nor decode capture is active.
        let (taps_off, cap_off) = crate::nic::options::without_options(|| {
            (
                taps::plan(&d, 4096, 1, 1, None, false).unwrap(),
                taps::capture_plan(&d, 1).unwrap(),
            )
        });
        assert!(taps_off.is_none() && cap_off.is_none());
        assert_eq!(taps::workspace_bytes(taps_off.as_ref()).unwrap(), 0);

        // Decode capture reads existing step hidden and logits buffers and never alters Extra,
        // Layout, MemReport, or any compiled program / command stream (plain or drafted).
        let draft = Draft { d: assist(&d).decoder_dims(&d), k: 4 };
        for extra in [Extra::default(), Extra { draft: Some(draft), ..Extra::default() }] {
            let l_off = Layout::plan(&d, 4096, &extra).unwrap();
            let l_on = Layout::plan(&d, 4096, &extra).unwrap();
            assert_eq!(l_off.end, l_on.end);
            assert_eq!(l_off.capped, l_on.capped);
            assert_eq!(l_off.logits, l_on.logits);
            assert_eq!(l_off.lists, l_on.lists);
            assert_eq!(l_off.rows, l_on.rows);
            assert_eq!(l_off.step.len(), l_on.step.len());
            for (a, b) in l_off.step.iter().zip(&l_on.step) {
                assert_eq!((a.x, a.gqb), (b.x, b.gqb));
            }
            let (rep_off, tot_off) = report(&l_off, &Kept::default(), 0, EncoderBytes::default()).unwrap();
            let (rep_on, tot_on) = report(&l_on, &Kept::default(), 0, EncoderBytes::default()).unwrap();
            assert_eq!((tot_off, rep_off.totals()), (tot_on, rep_on.totals()));
            let prog_off = programs_text(&d, 4096, &extra).unwrap();
            let prog_on = programs_text(&d, 4096, &extra).unwrap();
            assert_eq!(prog_off, prog_on);
        }
    }

    #[test]
    fn capture_full_262144_vocab_row_logprobs_match_and_report_host_cost() {
        use crate::engine::direct_batch_pick::Control;
        use crate::logprobs::LogprobTap;

        const V: usize = 262_144;
        let bf = crate::fp8::f32_to_bf16_rne;
        let row: Vec<u16> = (0..V as u32)
            .map(|t| {
                let v = (crate::sampler::fmix32(t ^ 0x9e37_79b9) % 4096) as f32 / 256.0 - 8.0;
                bf(if t == 131_071 { 11.5 } else { v })
            })
            .collect();
        let row_bytes: Vec<u8> = row.iter().flat_map(|w| w.to_le_bytes()).collect();

        struct OneRow<'a> {
            bytes: &'a [u8],
            peak: i32,
            reads: usize,
        }
        impl StepRows for OneRow<'_> {
            fn pick(&mut self, row: usize) -> Reply<i32> {
                assert_eq!(row, 0);
                Ok(self.peak)
            }
            fn logits(&mut self, row: usize) -> Reply<Vec<u8>> {
                assert_eq!(row, 0);
                self.reads += 1;
                Ok(self.bytes.to_vec())
            }
        }

        for (label, params) in [
            (
                "greedy",
                GenParams { max_new: 8, temperature: 0.0, ..Default::default() },
            ),
            (
                "sampled",
                GenParams {
                    max_new: 8,
                    temperature: 0.75,
                    top_k: 40,
                    top_p: 0.92,
                    seed: 11,
                    coupled: true,
                    draft_trunc: true,
                    ..Default::default()
                },
            ),
        ] {
            let tap = LogprobTap::new(0);
            let p_ref = GenParams { logprobs: Some(tap.clone()), ..params.clone() };
            let mut ctrl = Control::new(&p_ref, 4).unwrap();
            let want_tok = ctrl.pick_row(&p_ref, &mut row.clone(), 5, 4).unwrap();
            let want_lp = tap.pop().unwrap().logprob as f32;

            let mut lane = Lane::new(vec![1; 4], params.clone(), ());
            lane.generated.push(5);
            let mut mock = OneRow { bytes: &row_bytes, peak: 131_071, reads: 0 };
            let (taken, lps) = take_step_rows::<true, _, _, _>(
                &mut lane,
                Block { at: 4, drafts: &[], vocab: V, limit: 64, eos: &[] },
                &mut mock,
                &mut HostRows::default(),
                false,
                true,
                false,
            )
            .unwrap();
            assert_eq!(taken.tokens, vec![want_tok], "{label} token mismatch at V={V}");
            assert_eq!(mock.reads, 1, "{label} must read 262,144-vocab row once");
            assert_eq!(lps.len(), 1);
            assert_eq!(lps[0].to_bits(), want_lp.to_bits(), "{label} logprob mismatch at V={V}");

            let dev = crate::engine::shared::sampling::dev_params(&params, V as u64);
            let iters = 16usize;
            let started = Instant::now();
            let mut sink = 0.0f64;
            for _ in 0..iters {
                sink += crate::logprobs::row_logprobs(&row_bytes, &dev, want_tok, 0).logprob;
            }
            let ms_per_row = started.elapsed().as_secs_f64() * 1e3 / iters as f64;
            assert!(sink.is_finite());
            eprintln!("gemma4 capture V={V} {label} host row_logprobs: {ms_per_row:.3} ms/row (mean of {iters})");
        }
    }

    /// When the capture file cannot be opened at startup, or a later disk write disables the
    /// capture writer mid-run, Gemma 4's CAPTURE=true path logs the true state and immediately
    /// stops downloading committed logits rows or emitting ROW_LOGPROB.
    #[test]
    fn capture_stops_reading_logits_when_output_cannot_open_or_writer_fails_mid_run() {
        use crate::engine::direct_batch_pick::{Control, ROW};
        use crate::engine::direct_wire::Link;
        use crate::logprobs::LogprobTap;
        use std::io;
        use std::os::unix::net::UnixStream;
        use std::sync::atomic::{AtomicBool, Ordering};

        const V: usize = 64;
        let bf = crate::fp8::f32_to_bf16_rne;
        let row: Vec<u16> = (0..V).map(|t| bf(if t == 7 { 14.0 } else { -3.0 + t as f32 * 0.02 })).collect();
        let row_bytes: Vec<u8> = row.iter().flat_map(|w| w.to_le_bytes()).collect();

        struct CountingRows<'a> {
            bytes: &'a [u8],
            peak: i32,
            logits_reads: usize,
        }
        impl StepRows for CountingRows<'_> {
            fn pick(&mut self, _: usize) -> Reply<i32> {
                Ok(self.peak)
            }
            fn logits(&mut self, _: usize) -> Reply<Vec<u8>> {
                self.logits_reads += 1;
                Ok(self.bytes.to_vec())
            }
        }

        // 1. Output path that cannot be opened (a path nested beneath a regular file -> ENOTDIR):
        //    capture is disabled at startup, startup notice is suppressed, and decode does zero
        //    logits downloads (worker greedy) and sends ordinary ROW (parent-picked).
        let base = std::env::temp_dir().join(format!(
            "gaudium-g4-cap-disabled-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();
        let regular_file = base.join("not-a-dir");
        std::fs::write(&regular_file, b"file").unwrap();
        let unopenable = regular_file.join("taps-dir");
        let disabled_cap = Capture::<std::fs::File>::open_for_test(&unopenable, "L0_out", 0);
        assert!(!disabled_cap.is_active(), "unopenable capture path must be inactive");
        assert!(
            startup_capture_notice::<true, _>(Some(&disabled_cap)).is_none(),
            "disabled capture must not log active notice"
        );

        let openable = base.join("ok-dir");
        let ok_cap = Capture::<std::fs::File>::open_for_test(&openable, "L0_out", 0);
        assert!(ok_cap.is_active(), "openable capture path must be active");
        assert!(startup_capture_notice::<true, _>(Some(&ok_cap)).is_some());
        assert!(startup_capture_notice::<false, _>(Some(&ok_cap)).is_none());
        drop(ok_cap);
        let _ = std::fs::remove_dir_all(&base);

        // Worker greedy with disabled capture: zero logits reads, empty logprobs.
        let mut lane = Lane::new(vec![1; 4], GenParams { max_new: 8, temperature: 0.0, ..Default::default() }, ());
        lane.generated.push(5);
        let mut mock = CountingRows { bytes: &row_bytes, peak: 7, logits_reads: 0 };
        let (taken, lps) = take_step_rows::<true, _, _, _>(
            &mut lane,
            Block { at: 4, drafts: &[], vocab: V, limit: 64, eos: &[] },
            &mut mock,
            &mut HostRows::default(),
            false,
            disabled_cap.is_active(),
            false,
        )
        .unwrap();
        assert_eq!(taken.tokens, vec![7]);
        assert!(lps.is_empty());
        assert_eq!(mock.logits_reads, 0, "disabled capture must not download logits rows");

        // Parent-picked with disabled capture: sends ordinary ROW (not ROW_LOGPROB), returns empty logprobs.
        {
            let tap = LogprobTap::new(0);
            let p = GenParams { max_new: 8, temperature: 0.0, logprobs: Some(tap), ..Default::default() };
            let (a, b) = UnixStream::pair().unwrap();
            let mut parent = Link::new(a).unwrap();
            let p_child = p.clone();
            let bytes_child = row_bytes.clone();
            let active_flag = disabled_cap.is_active();
            let worker = std::thread::spawn(move || {
                let mut link = Link::new(b).unwrap();
                let mut host = HostRows { mask: 1, lists: 0, link: Some(&mut link), logprobs: None };
                let mut lane = Lane::new(vec![1; 4], p_child, ());
                lane.generated.push(5);
                let mut mock = CountingRows { bytes: &bytes_child, peak: 7, logits_reads: 0 };
                take_step_rows::<true, _, _, _>(
                    &mut lane,
                    Block { at: 4, drafts: &[], vocab: V, limit: 64, eos: &[] },
                    &mut mock,
                    &mut host,
                    false,
                    active_flag,
                    false,
                )
                .unwrap()
            });
            let tag = parent.code().unwrap();
            assert_eq!(tag, ROW, "disabled capture must send ordinary ROW, not ROW_LOGPROB");
            assert_eq!(parent.recv_u64().unwrap(), 0);
            let mut ctrl = Control::new(&p, 4).unwrap();
            assert!(ctrl.answer(&mut parent, tag, &p, V as u64, 4, false).unwrap());
            let (taken, lps) = worker.join().unwrap();
            assert_eq!(taken.tokens, vec![7]);
            assert!(lps.is_empty());
        }

        // 2. Writer that succeeds at open and on step 1, then fails on a mid-run disk error:
        //    step 1 collects its logprob, failure disables Capture::is_active(), and step 2 stops
        //    downloading logits rows immediately.
        struct SwitchableWriter {
            fail: Arc<AtomicBool>,
        }
        impl io::Write for SwitchableWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.fail.load(Ordering::SeqCst) {
                    Err(io::Error::other("disk full mid-run"))
                } else {
                    Ok(buf.len())
                }
            }
            fn flush(&mut self) -> io::Result<()> {
                if self.fail.load(Ordering::SeqCst) {
                    Err(io::Error::other("disk full mid-run"))
                } else {
                    Ok(())
                }
            }
        }

        let fail = Arc::new(AtomicBool::new(false));
        let mut cap = Capture::for_test(SwitchableWriter { fail: Arc::clone(&fail) }, "L0_out", 0).unwrap();
        assert!(cap.is_active());
        assert!(startup_capture_notice::<true, _>(Some(&cap)).is_some());
        cap.begin(&[1, 2, 3, 4]);
        assert!(cap.is_active());

        // Step 1 while active: downloads logits once and collects finite logprob.
        let mut lane = Lane::new(vec![1; 4], GenParams { max_new: 8, temperature: 0.0, ..Default::default() }, ());
        lane.generated.push(5);
        let mut mock = CountingRows { bytes: &row_bytes, peak: 7, logits_reads: 0 };
        let (t1, lp1) = take_step_rows::<true, _, _, _>(
            &mut lane,
            Block { at: 4, drafts: &[], vocab: V, limit: 64, eos: &[] },
            &mut mock,
            &mut HostRows::default(),
            false,
            cap.is_active(),
            false,
        )
        .unwrap();
        assert_eq!(t1.tokens, vec![7]);
        assert_eq!(mock.logits_reads, 1);
        assert_eq!(lp1.len(), 1);
        assert!(lp1[0].is_finite() && lp1[0] <= 0.0);

        // Simulate a disk failure during capture output (e.g. flushing/ending a request or writing a record).
        fail.store(true, Ordering::SeqCst);
        cap.end();
        assert!(!cap.is_active(), "mid-run disk error must disable capture");

        // Step 2 after failure: zero additional logits downloads, empty logprobs.
        let (t2, lp2) = take_step_rows::<true, _, _, _>(
            &mut lane,
            Block { at: 5, drafts: &[], vocab: V, limit: 64, eos: &[] },
            &mut mock,
            &mut HostRows::default(),
            false,
            cap.is_active(),
            false,
        )
        .unwrap();
        assert_eq!(t2.tokens, vec![7]);
        assert_eq!(mock.logits_reads, 1, "must not download logits after mid-run capture failure");
        assert!(lp2.is_empty());
    }
}
