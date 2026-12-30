//! Worker subprocess for routed Muse Glimmer Direct serving (one lane up to 1M or text batches up to 8K).
//!
//! A Direct-SCAL owner cannot share a process with Synapse (the SCAL runtime
//! refuses to open when `libSynapse.so` is mapped), so the routed server runs
//! the engine in a child process that never loads Synapse and talks over a
//! private Unix socket. Only controlled batch requests send logit rows to the parent.
//! The H6 coefficients travel as the child's stdout file descriptor, which
//! supports the launcher's anonymous H6 memfd without copying it to disk.
//!
//! A one-lane child can run the block verifier (`fusion.rs`). The DFusion
//! head and everything it has learned stay in the parent: the child sends
//! fixed-size block frames, the parent answers them with the request's tap,
//! and both ends check every block before they use it.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::batch::BatchLaneServer;
use crate::engine::direct_batch_worker::{self, BatchLaneAdmit, Stepped, Environment, Features, WorkerProfile};

const BATCH: WorkerProfile = WorkerProfile {
    version: u64::from_le_bytes(*b"MGBDRAW1"),
    worker_arg: "--mg-direct-worker",
    long_name: "Muse Glimmer Direct batch",
    short_name: "Muse Glimmer",
    environment: Environment::Stock,
    predicted_position: false,
    dense_conversion: true,
};

impl direct_batch_worker::LaneServer for BatchLaneServer {
    fn hbm_bytes(&self) -> [u64; 5] {
        self.hbm_bytes()
    }

    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.prefix_stats()
    }

    fn prefix_stats_of(&self, lane: usize) -> Option<PrefixStats> {
        self.prefix_stats_of(lane)
    }

    fn image_input(&self) -> Option<(&VisionSpec, ImageLimits)> {
        self.images().map(|p| (&p.spec, p.limits))
    }

    fn set_images(&mut self, lane: usize, images: Vec<PreparedImage>) {
        self.bring_images(lane, images);
    }

    fn vision_report(&mut self) -> Option<VisionReport> {
        self.vision_report_of(0)
    }

    fn vision_report_of(&mut self, lane: usize) -> Option<VisionReport> {
        self.images()?.inputs.lane(lane).report()
    }

    fn clear_all(&mut self) {
        self.clear_all();
    }

    fn steer_digest(&self) -> Option<[u64; 2]> {
        self.steer_digest()
    }

    fn check_healthy(&self) -> Reply<()> {
        self.check_healthy()
    }

    fn set_steer_dose_next(&mut self, lane: usize, dose: f32) -> Reply<()> {
        self.set_steer_dose_next(lane, dose)
    }

    fn set_steer_auto_next(&mut self, lane: usize, reading: Option<usize>, verdict_row: usize) -> Reply<()> {
        self.set_steer_auto_next(lane, reading, verdict_row)
    }

    fn set_steer_dose_live(&mut self, lane: usize, dose: f32) -> Reply<()> {
        self.set_steer_dose_live(lane, dose)
    }

    fn idle(&mut self, stop: &mut dyn FnMut() -> bool) -> Reply<()> {
        self.save_idle(stop).map_err(|e| e.to_string())
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize],
        host: crate::engine::direct_batch_pick::HostRows<'_>) -> Stepped {
        Ok(self.step_with_host(admits, cancels, host)?)
    }
}

impl direct_batch_worker::BatchLaneServer for BatchLaneServer {
    fn open_with_parent(cfg: &EngineConfig, h6: &Path, lanes: u32, parent: Option<u32>) -> Reply<Self> {
        BatchLaneServer::load_with_parent(cfg, h6, lanes, parent)
    }

    fn close(self, _: Left) -> Reply<()> {
        self.close().map_err(|e| e.to_string())
    }
}

use super::engine::{Engine, Host};
use super::fusion::{self, Call, Mode, Pace, BLOCK};
use super::layout::Drafter;
use super::sample::Scores;
use super::VOCAB;
use crate::engine::direct_batch_pick::Control;
use crate::engine::direct_close::{Left, Repeats, Teardown};
use crate::engine::{direct_row_list, listed_pick};
use crate::engine::direct_feed::{Feed, Launch};
use crate::engine::direct_image::ImageLimits;
use crate::{
    engine::insight::direct::link as taps,
    engine::{EngineConfig, GenEngine, GenParams, GenReport},
    model_spec::ModelSpec,
    nic::insight::InsightTap,
    decisions::VisDevice,
    vision::{preprocess::PreparedImage, VisionReport, VisionSpec},
};
use crate::engine::shared::prefix_cache::PrefixStats;
use crate::engine::shared::spec::{SpecConfig, SpecMethod};
use gaudium_base::process::Stdio;
use std::{
    fs::File,
    io::{self, BufRead, Read, Write},
    os::unix::net::UnixStream,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

type Reply<T> = Result<T, String>;

use crate::engine::direct_owner;
const READY: u8 = 2;
const GENERATE: u8 = 3;
const TOKEN: u8 = 4;
const DONE: u8 = 5;
const ERROR: u8 = 6;
const CLOSE: u8 = 7;
const SET_IMAGES: u8 = 8;
/// Parent to child, at any time during a one-lane request: stop at the next
/// block or step boundary and report what was generated.
const CANCEL: u8 = 13;
/// Child to parent: the request failed, the worker is healthy.
const REJECTED: u8 = 14;
const F_ANCHOR: u8 = 15;
const F_PROPOSE: u8 = 16;
const F_COMMITTED: u8 = 17;
const F_SEED_CHAIN: u8 = 18;
const F_SEED_PROGRESS: u8 = 19;
/// Parent to child: the block to verify, answering `F_PROPOSE` / `F_SEED_CHAIN`.
const F_BLOCK: u8 = 20;
/// Parent to child: the DFusion head refused the call.
const F_FAIL: u8 = 21;
/// Explicit target-only step. Only a seed chain may receive this answer.
const F_PLAIN: u8 = 22;
/// Child to parent, one-lane request with a tap: a drained step made this
/// many rows final. Its readout frames follow, each at most once.
const T_STEP: u8 = 23;
const T_RADAR: u8 = 24;
const T_PROBES: u8 = 25;
/// Child to parent, at any time: one completed observatory record.
const T_OBSERVATION: u8 = 26;
/// Child to parent, one-lane request whose rows the parent picks: the input
/// position, then the full logits row.
const P_ROW: u8 = 27;
/// The same with the list of the row's best scores.
const P_LIST: u8 = 43;
/// Parent to child: the picked token, [`REFUSED`] and the refusal's text, or [`UNDECIDED`] where
/// the list does not decide it: the row comes next.
const P_PICK: u8 = 28;
const REFUSED: i32 = -1;
const UNDECIDED: i32 = -2;
/// Child to parent: what the request did, behind the tokens it counts.
const LAUNCH: u8 = 29;
/// Child to parent, for a request that shows its drafts: the block the next pass verifies.
const VERIFYING: u8 = 30;
/// Parent to child: manual activation steering dose (`f32` bits), sent before `GENERATE` or live
/// during a request when `POST /gaudium/patch` updates the dose.
const STEER_DOSE: u8 = 31;
const STEER_AUTO: u8 = 32;
const STEER_VERDICT: u8 = 33;
const VERSION: u64 = u64::from_le_bytes(*b"MGOWNERJ");
/// Longest error text a DFusion refusal may carry.
const MAX_FAIL_TEXT: usize = 1024;
const H6_PATH: &str = "/proc/self/fd/1";

use crate::engine::direct_wire::{bad, Link};
use crate::engine::multi_card::{relay, seat, Together};

impl Link {
    /// The next frame's tag, or `None` when none arrived within `timeout` (behind the look of a
    /// side that stays awake). Only the wait is timed: a frame's body is always read without one.
    fn wait_code(&mut self, timeout: Duration) -> io::Result<Option<u8>> {
        if !self.wait.socket(&self.read) {
            if self.read.buffer().is_empty() {
                if let Some(peer) = self.read.get_ref().peer() {
                    if !peer.wait_readable(std::os::fd::AsRawFd::as_raw_fd(self.read.get_ref()), Some(timeout))? {
                        return Ok(None);
                    }
                    return self.code().map(Some);
                }
            }
            self.read.get_ref().set_read_timeout(Some(timeout))?;
            let filled = self.read.fill_buf().map(|b| b.len());
            self.read.get_ref().set_read_timeout(None)?;
            match filled {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(_) => {}
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock
                            | io::ErrorKind::TimedOut
                            | io::ErrorKind::Interrupted
                    ) =>
                {
                    return Ok(None)
                }
                Err(e) => return Err(e),
            }
        }
        self.code().map(Some)
    }

    /// The tag of a frame the peer already sent, without waiting and without
    /// consuming it. `Err`: the peer closed the link.
    fn peek_code(&mut self) -> io::Result<Option<u8>> {
        if self.read.buffer().is_empty() {
            // The flag is on the socket both halves share; this thread is
            // the only user of either and restores it before any write.
            self.read.get_mut().set_nonblocking(true)?;
            let filled = self.read.fill_buf().map(|b| b.len());
            self.read.get_mut().set_nonblocking(false)?;
            match filled {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(_) => {}
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                    ) =>
                {
                    return Ok(None)
                }
                Err(e) => return Err(e),
            }
        }
        Ok(self.read.buffer().first().copied())
    }

    /// One full logits row of input position `pos`.
    fn send_scores(&mut self, pos: u32, scores: &Scores) -> io::Result<()> {
        match scores {
            Scores::List(list) => {
                self.tag(P_LIST)?;
                self.send_u32(pos)?;
                self.write.write_all(list)
            }
            Scores::Row(row) => {
                self.tag(P_ROW)?;
                self.send_row(pos, row)
            }
        }
    }

    fn recv_scores(&mut self, code: u8) -> io::Result<(u32, Scores)> {
        if code != P_LIST {
            return self.recv_row().map(|(pos, row)| (pos, Scores::Row(row)));
        }
        let pos = self.recv_u32()?;
        let mut list = vec![0; direct_row_list::LIST_BYTES as usize];
        self.read.read_exact(&mut list)?;
        Ok((pos, Scores::List(list)))
    }

    fn send_row(&mut self, pos: u32, row: &[u16]) -> io::Result<()> {
        self.send_u32(pos)?;
        self.send_u64(row.len() as u64)?;
        self.send_bf16(row)
    }

    // TODO(proof #1217): a received row holds exactly one entry per
    // vocabulary token.
    fn recv_row(&mut self) -> io::Result<(u32, Vec<u16>)> {
        let pos = self.recv_u32()?;
        if self.recv_u64()? != VOCAB as u64 {
            return Err(bad("worker logits row of the wrong width"));
        }
        Ok((pos, self.recv_bf16(VOCAB)?))
    }

    fn send_block(&mut self, ids: &[i32; BLOCK]) -> io::Result<()> {
        for &id in ids {
            self.send_i32(id)?;
        }
        Ok(())
    }

    fn recv_block(&mut self) -> io::Result<[i32; BLOCK]> {
        let mut ids = [0i32; BLOCK];
        for id in &mut ids {
            *id = self.recv_i32()?;
        }
        Ok(ids)
    }

    /// One DFusion call as a fixed-size frame.
    fn send_call(&mut self, call: &Call) -> io::Result<()> {
        match *call {
            Call::Anchor => self.tag(F_ANCHOR),
            Call::Propose { ids, step } => {
                self.tag(F_PROPOSE)?;
                self.send_u64(step)?;
                self.send_block(&ids)
            }
            Call::Committed {
                emitted,
                drafted,
                accepted,
            } => {
                self.tag(F_COMMITTED)?;
                for n in [emitted, drafted, accepted] {
                    self.send_u32(n as u32)?;
                }
                Ok(())
            }
            Call::SeedChain => self.tag(F_SEED_CHAIN),
            Call::SeedProgress { proposed, accepted } => {
                self.tag(F_SEED_PROGRESS)?;
                self.send_u32(proposed as u32)?;
                self.send_u32(accepted as u32)
            }
        }
    }

    // TODO(proof #1217): a call frame's counts never exceed one block.
    fn recv_call(&mut self, code: u8) -> io::Result<Call> {
        let count = |link: &mut Self| -> io::Result<usize> {
            let n = link.recv_u32()? as usize;
            if n > BLOCK {
                return Err(bad("DFusion frame count exceeds a block"));
            }
            Ok(n)
        };
        Ok(match code {
            F_ANCHOR => Call::Anchor,
            F_PROPOSE => {
                let step = self.recv_u64()?;
                Call::Propose {
                    ids: self.recv_block()?,
                    step,
                }
            }
            F_COMMITTED => Call::Committed {
                emitted: count(self)?,
                drafted: count(self)?,
                accepted: count(self)?,
            },
            F_SEED_CHAIN => Call::SeedChain,
            F_SEED_PROGRESS => Call::SeedProgress {
                proposed: count(self)?,
                accepted: count(self)?,
            },
            _ => return Err(bad("unknown DFusion frame")),
        })
    }

    /// The per-request controls of a one-lane request, after its sampling
    /// parameters: the `K = 0` opt-out, the width pins and the tap's pacing.
    fn send_controls(&mut self, p: &GenParams, pace: Option<Pace>) -> io::Result<()> {
        self.tag(u8::from(p.non_speculative))?;
        self.tag(p.reuse().word())?;
        self.send_width(p.spec_k)?;
        self.send_width(p.force_draft_k)?;
        for word in Together::words(p.together) {
            self.send_u64(word)?;
        }
        match pace {
            Some(pace) => {
                self.tag(1)?;
                self.send_u32(pace.stride)?;
                self.tag(u8::from(pace.active))?;
                self.send_u32(pace.limit)
            }
            None => self.tag(0),
        }
    }

    fn recv_controls(&mut self, p: &mut GenParams) -> io::Result<Option<Pace>> {
        let flag = |b: u8| match b {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(bad("invalid worker flag")),
        };
        p.non_speculative = flag(self.code()?)?;
        p.set_reuse(self.code()?)?;
        p.spec_k = self.recv_width()?;
        p.force_draft_k = self.recv_width()?;
        let who = [self.recv_u64()?, self.recv_u64()?];
        p.together = Together::of_words(who).map_err(bad)?;
        if !flag(self.code()?)? {
            return Ok(None);
        }
        let stride = self.recv_u32()?;
        let active = flag(self.code()?)?;
        let limit = self.recv_u32()?;
        if limit > 1_000_000 {
            return Err(bad("invalid DFusion overhead limit"));
        }
        Ok(Some(Pace {
            stride,
            active,
            limit,
        }))
    }

    fn send_report(&mut self, report: &GenReport, include_tokens: bool) -> io::Result<()> {
        self.send_base_report(report, include_tokens)?;
        self.send_acceptance(report)?;
        self.send_reuse(report)
    }

    fn recv_report(&mut self, generated: Option<Vec<i32>>) -> io::Result<GenReport> {
        let mut report = self.recv_base_report(generated)?;
        self.recv_acceptance(&mut report)?;
        self.recv_reuse(&mut report)?;
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Parent side: a GenEngine proxy owning the child process.
// ---------------------------------------------------------------------------

struct Proxy {
    link: Link,
    child: crate::engine::direct_left::Launched,
    spec: ModelSpec,
    vision_spec: Option<VisionSpec>,
    limits: ImageLimits,
    pending_images: Vec<PreparedImage>,
    max_ctx: u64,
    /// The block verifier the child loaded (one lane only).
    mode: Mode,
    drafter: Drafter,
    ledger: [u64; 5],
    prefix: Option<PrefixStats>,
    vision: Option<VisionReport>,
    /// Whether the child bound the shared taps (one lane only).
    tapped: bool,
    /// Optional steering control when `--steer` was loaded for this model.
    steer: Option<Arc<crate::steer::Steering>>,
    /// The live numbers of its requests.
    feed: Feed,
    teardown: Teardown,
    broken: bool,
    repeats: Repeats,
    /// It meets the workers of the alias's other cards to read prompts.
    together: bool,
}

/// How this engine names itself in the live numbers.
const LABEL: &str = "Muse Glimmer Direct-SCAL";

/// Start the worker `cfg` describes. One lane may carry `cfg.spec`: the
/// DFlash2 assistant drafter (`SpecMethod::DFlash2`) or the block verifier
/// of a DFusion seed (`SpecMethod::DFusion`), both at `draft_k = [15]`.
pub fn start(cfg: &EngineConfig, h6: &Path) -> Reply<Box<dyn GenEngine>> {
    start_with_grant(cfg, h6, None, None)
}

/// `nic`: the staged NIC profile of the shared taps (radar, probes,
/// observatory), for a worker that is asked for any.
pub(crate) fn start_with_grant(
    cfg: &EngineConfig,
    h6: &Path,
    nic: Option<&Path>,
    grant: direct_owner::Grant<'_>,
) -> Reply<Box<dyn GenEngine>> {
    crate::engine::direct_hbm::check_single_worker_placement(cfg)?;
    let spec = super::descriptor(cfg)?;
    super::taps::capture_plan(super::layout::Formats::of(&spec), cfg.lanes)?;
    if cfg.lanes > 1 {
        // (the worker keeps the positions it is told, and the resolved HBM cap when placed by PCI)
        let mut cfg = super::engine::kept_config(cfg, nic.is_some())?;
        if cfg.cards.is_some() || cfg.hbm_limit_bytes.is_some() {
            cfg.hbm_limit_bytes = crate::engine::direct_hbm::limit_opt_for(&cfg)?;
        }
        let cfg = &cfg;
        let read = super::batch::LaneLoad::of(cfg, nic.is_some())?.taps(cfg, nic.is_some())?;
        let ask = read.as_ref().map(|plan| taps::Ask::selected(Some(plan), cfg.probes_file.as_deref())).transpose().map_err(|e| e.to_string())?;
        let vision = super::engine::image_spec(cfg, &spec);
        let (mode, _) = super::engine::mode_of(cfg)?;
        let drafter = mode.info(super::engine::drafter_of(cfg, mode));
        let features = Features { staged: nic, taps: ask, vision, drafter, lanes_media: true, lanes_taps: true, lanes_draft: true, ..Default::default() };
        return direct_batch_worker::start_featured(BATCH, cfg, h6, features, grant, |cfg, _| {
            let (report, total) = super::batch::LaneLoad::of(cfg, nic.is_some())?.report()?;
            Ok((spec, report, total))
        });
    }
    let mut cfg = super::engine::kept_config(cfg, nic.is_some())?;
    if cfg.cards.is_some() || cfg.hbm_limit_bytes.is_some() {
        cfg.hbm_limit_bytes = crate::engine::direct_hbm::limit_opt_for(&cfg)?;
    }
    let cfg = &cfg;
    let (mode, draft_dir) = super::engine::mode_of(cfg)?;
    let drafter = super::engine::drafter_of(cfg, mode);
    let plan = super::engine::tap_plan(cfg, nic.is_some())?;
    let ask = taps::Ask::selected(plan.as_ref(), cfg.probes_file.as_deref())
        .and_then(taps::Ask::with_decode_capture)
        .map_err(|e| e.to_string())?;
    let park = super::engine::park_for(cfg, nic.is_some())?;
    let steer_plan = super::engine::steer_plan_of(cfg)?;
    let steer = steer_plan.as_ref().map(|s| Arc::clone(&s.steering));
    let (mem_report, planned_total): (crate::engine::mem_report::MemReport, u64) =
        super::engine::plan_report_for_steer(
            drafter,
            super::layout::Formats::of(&spec),
            plan.as_ref(),
            super::engine::vision_tower(cfg)?.as_ref(),
            super::prompt::slots(cfg),
            park.as_ref(),
            cfg.max_ctx.min(u64::from(super::MAX_CTX)) as u32,
            steer_plan.as_ref().map(|s| s.layer),
        )?;
    if !mem_report.matches_plan(planned_total) {
        return Err("Muse Glimmer Direct memory plan does not match its layout total".into());
    }
    mem_report.log_plan();
    // Only the worker that actually owns the card publishes live progress.
    let h6_file = File::open(h6).map_err(|e| format!("open Direct H6: {e}"))?;
    let (parent, socket) = UnixStream::pair().map_err(|e| e.to_string())?;
    let mut link = Link::new(parent).map_err(|e| e.to_string())?;
    let mut cmd = seat::program(cfg)?;
    // A worker that is given the staged NIC profile opens through it, taps
    // or none, and verifies it against its own environment before the card
    // is opened.
    match nic {
        Some(profile) => direct_owner::profile_environment(&mut cmd, profile),
        None => direct_owner::stock_environment(&mut cmd)?,
    }
    let together = cfg.card_at.is_some() && plan.is_none() && steer.is_none() && !matches!(mode, Mode::Seed);
    if together {
        seat::meet(&mut cmd, cfg);
    }
    let open = direct_owner::configure(&mut cmd, grant)?;
    crate::engine::direct_host::tell(&mut cmd, cfg.host_cache.as_ref(), 0, cfg.beside());
    if cfg.load_stop.asked() {
        return Err(crate::engine::direct_load::STOPPED.into());
    }
    let child = cmd
        .arg("--mg-direct-worker")
        .stdin(Stdio::from(std::os::unix::io::OwnedFd::from(socket)))
        .stdout(Stdio::from(h6_file))
        .spawn()
        .map_err(|e| format!("spawn Muse Glimmer Direct worker: {e}"))?;
    let child = crate::engine::direct_left::started(child, std::os::fd::AsFd::as_fd(&**link.read.get_ref()));
    link.watch_peer(&child);
    drop(cmd);
    let teardown: Teardown = cfg.teardown_err.clone().unwrap_or_default();
    let vision_spec = super::engine::image_spec(cfg, &spec);
    let mut proxy = Proxy {
        link,
        child,
        spec: spec.clone(),
        limits: ImageLimits::new("Muse Glimmer", cfg, vision_spec.as_ref()),
        vision_spec,
        pending_images: Vec::new(),
        max_ctx: cfg.max_ctx,
        mode,
        drafter,
        ledger: [0; 5],
        prefix: None,
        vision: None,
        tapped: plan.is_some(),
        steer,
        feed: Feed::new(LABEL),
        teardown,
        broken: false,
        repeats: Repeats::of_server(),
        together,
    };
    let init = (|| -> io::Result<Reply<()>> {
        send_one_lane_open(
            &mut proxy.link,
            open,
            cfg,
            park.map_or((0, 0), |p| (p.slots, p.slot_rows())),
            mode,
            drafter,
            draft_dir.as_deref(),
            nic,
            &ask,
            &spec,
        )?;
        direct_owner::await_start(&mut proxy.child, proxy.link.read.get_ref(), &cfg.load_stop);
        match proxy.link.code()? {
            READY => {
                for n in &mut proxy.ledger {
                    *n = proxy.link.recv_u64()?;
                }
                if proxy.link.recv_u64()? != VERSION {
                    return Ok(Err("incompatible Muse Glimmer Direct worker".into()));
                }
                // The child states what it loaded: never drive a block
                // verifier the worker did not prepare.
                if Mode::from_code(proxy.link.code()?) != Some(mode) {
                    return Ok(Err(
                        "Muse Glimmer Direct worker loaded a different block verifier".into(),
                    ));
                }
                proxy.prefix = proxy.link.recv_prefix()?;
                let worker_digest = crate::engine::direct_steer::read_worker_digest(
                    &mut proxy.link,
                    |l| l.code(),
                    |l| l.recv_u64(),
                )?;
                if let Err(e) = crate::engine::direct_steer::verify_worker_digest(
                    proxy.steer.as_deref(),
                    worker_digest,
                ) {
                    return Ok(Err(e));
                }
                Ok(Ok(()))
            }
            ERROR => Ok(Err(proxy.link.recv_text()?)),
            _ => Err(bad("Muse Glimmer Direct worker missing readiness")),
        }
    })();
    match init {
        // Ready in the moment it was asked to stop: the proxy closes it as it drops.
        Ok(Ok(())) if cfg.load_stop.asked() => Err(crate::engine::direct_load::STOPPED.into()),
        Ok(Ok(())) if proxy.ledger == mem_report.totals() => {
            crate::media::native::loan::offer(proxy.child.id());
            Ok(Box::new(proxy))
        }
        Ok(Ok(())) => Err("Direct worker memory ledger differs from its plan".into()),
        Ok(Err(e)) => Err(e),
        Err(e) => Err(format!("start Muse Glimmer Direct worker: {e}")),
    }
}

impl Drop for Proxy {
    fn drop(&mut self) {
        crate::media::native::loan::withdraw(self.child.id());
        // A request left running by a broken link stops at its next boundary
        // (an idle one-lane child skips the stale cancel), so the child can
        // drain and close its device instead of being killed mid-launch.
        let _ = self.link.tag(CANCEL);
        let _ = self.link.tag(CLOSE);
        let _ = self.link.flush();
        direct_owner::finish_child(&mut self.child, self.link.read.get_ref(), &self.teardown, &mut self.repeats);
    }
}


/// How the child ended a one-lane request.
#[derive(Debug)]
enum Ended {
    Done(Box<GenReport>, Option<PrefixStats>, Option<VisionReport>),
    /// The request failed; the worker is healthy.
    Rejected(String),
    /// The worker reported a fatal error and is leaving.
    Failed(String),
}

/// The parent's count of the steps a tapped request has reported.
#[derive(Default)]
struct Readouts {
    steps: u64,
    /// Rows made final by the steps before the current one.
    rows: u64,
    /// The current step: its rows, and which frame kinds it already sent.
    current: Option<(usize, bool, bool)>,
}

impl Readouts {
    // TODO(proof #1217): a step never reports more final rows than
    // reply tokens delivered, and a frame belongs to the step before it.
    fn step(&mut self, rows: u64, generated: usize) -> io::Result<()> {
        if let Some((rows, ..)) = self.current.take() {
            self.steps += 1;
            self.rows += rows as u64;
        }
        if !(1..=BLOCK as u64).contains(&rows)
            || self.rows.checked_add(rows).is_none_or(|n| n > generated as u64)
        {
            return Err(bad("worker step rows outside the reply"));
        }
        self.current = Some((rows as usize, false, false));
        Ok(())
    }

    fn frame(&mut self, kind: taps::Kind, base: u64) -> io::Result<taps::Expect> {
        let (rows, radar, probes) = self
            .current
            .as_mut()
            .ok_or_else(|| bad("worker readout before its step"))?;
        let seen = match kind {
            taps::Kind::Radar => radar,
            taps::Kind::Probes => probes,
        };
        if std::mem::replace(seen, true) {
            return Err(bad("repeated worker readout"));
        }
        Ok(taps::Expect {
            base,
            step: self.steps,
            offset: self.rows,
            rows: *rows,
            grouped: true,
        })
    }
}

/// What a request shows of its run: its readouts, and the live numbers with its draft previews.
#[derive(Default)]
struct Views<'a> {
    insight: Option<&'a InsightTap>,
    feed: Option<(&'a mut Feed, &'a GenParams)>,
}

/// Parent side of one one-lane request: deliver its tokens, forward a
/// cancel once, and answer the child's DFusion frames with the request's own
/// tap. The learned head never leaves this process.
// TODO(proof #1217): a child frame reaches the tap only when the request
// carries one and the loaded verifier can send that frame; steps strictly increase.
// A row reaches the request's picker only when the request reads its rows, at
// most once per output token, in increasing input positions.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn drive(
    link: &mut Link,
    tap: Option<&crate::dfusion::Tap>,
    views: Views<'_>,
    mode: Mode,
    cancel: Option<&AtomicBool>,
    picks: Option<(&GenParams, &mut Control)>,
    on_token: &mut dyn FnMut(i32),
) -> io::Result<Ended> {
    drive_with(link, tap, views, mode, cancel, picks, None, None, None, None, on_token)
}

#[allow(clippy::too_many_arguments)]
fn drive_with(
    link: &mut Link,
    tap: Option<&crate::dfusion::Tap>,
    views: Views<'_>,
    mode: Mode,
    cancel: Option<&AtomicBool>,
    mut picks: Option<(&GenParams, &mut Control)>,
    mut live_steer: Option<(&crate::steer::Steering, u64, Option<bool>)>,
    steer_ctx: Option<&crate::steer::Steering>,
    steer_req: Option<&crate::steer::Request>,
    steer_insight: Option<&InsightTap>,
    on_token: &mut dyn FnMut(i32),
) -> io::Result<Ended> {
    let Views { insight, mut feed } = views;
    let mut generated: Vec<i32> = Vec::new();
    let mut readouts = Readouts::default();
    let base = insight.map_or(0, InsightTap::base);
    let mut cancel_sent = false;
    let mut host_err: Option<String> = None;
    let mut last_step: Option<u64> = None;
    let mut last_pick: Option<u32> = None;
    link.stay_awake(picks.is_some());
    loop {
        if let Some((st, ver, armed)) = &mut live_steer {
            let now = st.version();
            if now != *ver {
                *ver = now;
                let dose = crate::engine::direct_steer::resolve_live_dose(st, *armed);
                link.tag(STEER_DOSE)?;
                link.send_u32(dose.to_bits())?;
                link.flush()?;
            }
        }
        if !cancel_sent && (host_err.is_some() || cancel.is_some_and(|c| c.load(Ordering::Relaxed)))
        {
            link.tag(CANCEL)?;
            link.flush()?;
            cancel_sent = true;
        }
        let Some(code) = link.wait_code(Duration::from_millis(20))? else {
            continue;
        };
        match code {
            TOKEN => {
                let id = link.recv_i32()?;
                if !fusion::token_ok(id) {
                    return Err(bad("worker token outside the vocabulary"));
                }
                generated.push(id);
                on_token(id);
            }
            STEER_VERDICT => {
                let verdict = crate::engine::direct_steer::read_steer_verdict(&mut link.read)?;
                if let Some(st) = steer_ctx {
                    crate::engine::direct_steer::record_prompt_verdict(st, steer_req, steer_insight, verdict);
                } else if let Some(req) = steer_req {
                    req.set_verdict(verdict.armed);
                }
                if let Some((_, _, armed_slot)) = &mut live_steer {
                    *armed_slot = Some(verdict.armed);
                }
            }
            F_ANCHOR | F_PROPOSE | F_COMMITTED | F_SEED_CHAIN | F_SEED_PROGRESS => {
                let call = link.recv_call(code)?;
                let expected = match call {
                    Call::SeedChain | Call::SeedProgress { .. } => mode == Mode::Seed,
                    Call::Anchor | Call::Propose { .. } | Call::Committed { .. } => {
                        mode == Mode::Assistant
                    }
                };
                let tap = tap
                    .filter(|_| expected)
                    .ok_or_else(|| bad("unsolicited DFusion frame from the worker"))?;
                if let Call::Propose { step, .. } = call {
                    if last_step.is_some_and(|last| step <= last) {
                        return Err(bad("DFusion steps out of order"));
                    }
                    last_step = Some(step);
                }
                let served = match &host_err {
                    Some(_) => Err("the DFusion host already failed this request".to_string()),
                    None => fusion::serve_tap(tap, call, &generated),
                };
                if call.answers() {
                    match served {
                        Ok(Some(block)) => {
                            link.tag(F_BLOCK)?;
                            link.send_block(&block)?;
                        }
                        Ok(None) if call == Call::SeedChain => link.tag(F_PLAIN)?,
                        Ok(None) => {
                            link.tag(F_FAIL)?;
                            link.send_text("the DFusion host returned no block")?;
                        }
                        Err(e) => {
                            link.tag(F_FAIL)?;
                            link.send_text(clip(&e, MAX_FAIL_TEXT))?;
                        }
                    }
                    link.flush()?;
                } else if let Err(e) = served {
                    // No answer frame: cancel the request and fail it at its end.
                    host_err.get_or_insert(e);
                }
            }
            P_ROW | P_LIST => {
                let (p, control) = picks
                    .as_mut()
                    .ok_or_else(|| bad("unsolicited worker logits row"))?;
                let (pos, scores) = link.recv_scores(code)?;
                if last_pick.is_some_and(|last| pos <= last) {
                    return Err(bad("worker logits rows out of order"));
                }
                let picked = match scores {
                    Scores::List(list) => control.pick_list(p, &list, VOCAB, pos + 1, pos),
                    Scores::Row(mut row) => control.pick_row(p, &mut row, pos + 1, pos).map(Some),
                };
                if !matches!(picked, Ok(None)) {
                    last_pick = Some(pos);
                }
                link.tag(P_PICK)?;
                match picked {
                    Ok(token) => link.send_i32(token.unwrap_or(UNDECIDED))?,
                    Err(e) => {
                        link.send_i32(REFUSED)?;
                        link.send_text(clip(&e, MAX_FAIL_TEXT))?;
                    }
                }
                link.flush()?;
            }
            T_OBSERVATION => {
                let block = taps::read_observation(&mut link.read)?;
                if let Some((feed, _)) = &feed {
                    feed.observed(block);
                }
            }
            LAUNCH => {
                let launch = link.recv_launch()?;
                if let Some((feed, _)) = &mut feed {
                    feed.launch(launch, generated.len())?;
                }
            }
            VERIFYING => {
                let block = link.recv_drafts()?;
                let (_, p) = feed.as_ref().ok_or_else(|| bad("unsolicited worker drafts"))?;
                match block.split_first() {
                    Some((last, drafts)) if generated.last() == Some(last) => Feed::drafts(p, VOCAB, &generated, drafts)?,
                    _ => return Err(bad("a worker block behind another token")),
                }
            }
            T_STEP => {
                if insight.is_none() {
                    return Err(bad("unsolicited worker readout"));
                }
                readouts.step(link.recv_u64()?, generated.len())?;
            }
            T_RADAR | T_PROBES => {
                let insight = insight.ok_or_else(|| bad("unsolicited worker readout"))?;
                let kind = if code == T_RADAR {
                    taps::Kind::Radar
                } else {
                    taps::Kind::Probes
                };
                let expect = readouts.frame(kind, base)?;
                insight.push(taps::read_frame(&mut link.read, kind, expect)?);
            }
            DONE => {
                let mut report = link.recv_report(Some(generated))?;
                let (prefix, vision) = (link.recv_prefix()?, link.recv_vision_report()?);
                report.host_tier = prefix.and_then(|p| p.tier());
                return Ok(match host_err {
                    Some(e) => Ended::Rejected(format!("Muse Glimmer DFusion: {e}")),
                    None => Ended::Done(Box::new(report), prefix, vision),
                });
            }
            REJECTED => return Ok(Ended::Rejected(link.recv_text()?)),
            ERROR => return Ok(Ended::Failed(link.recv_text()?)),
            _ => return Err(bad("unexpected Muse Glimmer Direct worker frame")),
        }
    }
}

/// `text` cut to at most `max` bytes on a character boundary.
fn clip(text: &str, max: usize) -> &str {
    let mut end = text.len().min(max);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

impl Proxy {
    fn generate_one_lane(
        &mut self,
        prompt: &[i32],
        p: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Reply<GenReport> {
        let images = std::mem::take(&mut self.pending_images);
        super::sample::check(p)?;
        // The request's grammar, counts and log probabilities stay here: the
        // child sends each row it picks from, and this side answers.
        let rows = super::sample::reads_rows(p);
        let mut control = rows.then(|| Control::new(p, prompt.len())).flatten();
        if p.insight.is_some() && !self.tapped && self.steer.is_none() {
            return Err("this Muse Glimmer Direct worker loaded no taps".into());
        }
        let steer_init = match &self.steer {
            Some(st) => {
                let ver = st.version();
                let res = crate::engine::direct_steer::resolve_start(st, p.steer.as_ref(), prompt)?;
                Some((Arc::clone(st), ver, res.start, res.prior_verdict))
            }
            None if p.steer.is_some() => {
                return Err("gaudium_steer: this Muse Glimmer Direct worker was started without --steer".into());
            }
            None => None,
        };
        if !self.tapped {
            crate::engine::direct_steer::note_untapped_insight(
                p.insight.as_ref(),
                steer_init.as_ref().map(|s| crate::engine::direct_steer::ResolvedStart {
                    start: s.2,
                    prior_verdict: s.3,
                }),
            );
        }
        let p_insight = p.insight.as_ref().filter(|_| self.tapped);
        let pace = p.dfusion.as_ref().map(Pace::of);
        let mode = self.mode;
        // TODO(proof #1217): the request drafts exactly when the child routes it to a verifier.
        let drafts = !matches!(fusion::route(mode, p.non_speculative, p.force_tokens.is_some(), pace), super::fusion::Route::K0);
        self.feed.begin(prompt.len(), LABEL, if drafts { "drafting" } else { "K=0" });
        let (link, feed) = (&mut self.link, &mut self.feed);
        let run = (|| -> io::Result<Ended> {
            link.tag(SET_IMAGES)?;
            link.send_images(&images)?;
            if let Some((_, _, start, _)) = &steer_init {
                match *start {
                    crate::engine::direct_steer::SteerStart::Fixed(dose) => {
                        link.tag(STEER_DOSE)?;
                        link.send_u32(dose.to_bits())?;
                    }
                    crate::engine::direct_steer::SteerStart::Auto { reading, verdict_row } => {
                        link.tag(STEER_AUTO)?;
                        crate::engine::direct_steer::write_steer_auto(link, reading, verdict_row, |l, v| l.send_u64(v))?;
                    }
                }
            }
            link.tag(GENERATE)?;
            link.send_u64(prompt.len() as u64)?;
            for &t in prompt {
                link.send_i32(t)?;
            }
            link.send_params(p)?;
            link.send_controls(p, pace)?;
            link.tag(u8::from(p_insight.is_some()))?;
            link.send_u64(p_insight.map_or(0, InsightTap::base))?;
            link.tag(u8::from(rows) + u8::from(rows && listed_pick::serves(p, VOCAB as u64)))?;
            link.tag(u8::from(p.ghost.is_some()))?;
            link.flush()?;
            let picks = control.as_mut().map(|c| (p, c));
            let views = Views { insight: p_insight, feed: Some((&mut *feed, p)) };
            let live_steer = steer_init
                .as_ref()
                .filter(|_| {
                    crate::engine::direct_steer::follows_live_control(
                        p.steer.as_ref().and_then(|r| r.ask.as_ref()),
                    )
                })
                .map(|(st, ver, _, prior_verdict)| (st.as_ref(), *ver, *prior_verdict));
            drive_with(
                link,
                p.dfusion.as_ref(),
                views,
                mode,
                cancel,
                picks,
                live_steer,
                steer_init.as_ref().map(|(st, ..)| st.as_ref()),
                p.steer.as_ref(),
                p.insight.as_ref(),
                on_token,
            )
        })();
        self.feed.end(match &run {
            Ok(Ended::Done(report, ..)) => Some(report.stopped_by_cancel),
            _ => None,
        });
        if !matches!(run, Ok(Ended::Done(..))) {
            if let Some(tap) = &p.insight {
                tap.no_readout("the Direct worker did not finish the request");
            }
        }
        match run {
            Ok(Ended::Done(mut report, prefix, vision)) => {
                (self.prefix, self.vision) = (prefix, vision);
                if let Some(control) = control {
                    report.forks = control.forks;
                }
                Ok(*report)
            }
            Ok(Ended::Rejected(e)) => Err(e),
            Ok(Ended::Failed(e)) => {
                self.broken = true;
                self.repeats.ended(&e);
                Err(e)
            }
            Err(e) => {
                self.broken = true;
                let e = format!("Muse Glimmer Direct worker link: {e}");
                self.repeats.ended(&e);
                Err(e)
            }
        }
    }
}

impl GenEngine for Proxy {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn spec_info(&self) -> Option<crate::engine::shared::spec::SpecInfo> {
        self.mode.info(self.drafter)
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
    fn max_ctx(&self) -> u64 {
        self.max_ctx
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }
    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.prefix
    }
    fn last_vision_report(&self) -> Option<VisionReport> {
        self.vision.clone()
    }
    fn reads_together(&self) -> Option<usize> {
        self.together.then_some(relay::LEAST)
    }
    fn is_poisoned(&self) -> bool {
        self.broken
    }
    fn live_profile(&self) -> Option<crate::live_report::ProfileHandle> {
        Some(self.feed.handle())
    }
    fn teardown_status(&self) -> Option<Teardown> {
        Some(self.teardown.clone())
    }
    fn generate_cancellable(
        &mut self,
        prompt: &[i32],
        p: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Reply<GenReport> {
        if self.broken {
            return Err("closed Muse Glimmer Direct worker".into());
        }
        if let Err(e) = self.link.check_peer() {
            self.broken = true;
            let msg = format!("Muse Glimmer Direct worker link: {e}");
            self.repeats.ended(&msg);
            if let Some(tap) = &p.insight {
                tap.no_readout("the Direct worker did not finish the request");
            }
            return Err(msg);
        }
        self.generate_one_lane(prompt, p, cancel, on_token)
    }
}

// ---------------------------------------------------------------------------
// Worker side (`gaudium --mg-direct-worker`, a fresh process with no Synapse)
// ---------------------------------------------------------------------------

pub fn serve_worker() -> Reply<()> {
    use std::os::unix::io::{FromRawFd, OwnedFd};
    let fd = unsafe { OwnedFd::from_raw_fd(0) };
    let socket = UnixStream::from(fd);
    let mut link = Link::new(socket).map_err(|e| e.to_string())?;
    serve(&mut link)
}

/// The load that a worker reads from what its parent sends for `cfg`.
#[cfg(test)]
pub(in crate::engine) fn told(cfg: &EngineConfig) -> Reply<EngineConfig> {
    let spec = super::descriptor(cfg)?;
    if cfg.lanes > 1 {
        return direct_batch_worker::told(BATCH, cfg, &spec);
    }
    let (mode, dir) = super::engine::mode_of(cfg)?;
    let drafter = super::engine::drafter_of(cfg, mode);
    let (a, b) = UnixStream::pair().map_err(|e| e.to_string())?;
    let (mut parent, mut child) = (Link::new(a).map_err(|e| e.to_string())?, Link::new(b).map_err(|e| e.to_string())?);
    send_one_lane_open(&mut parent, direct_owner::OPEN, cfg, (0, 0), mode, drafter, dir.as_deref(), None, &taps::Ask::default(), &spec)
        .map_err(|e| e.to_string())?;
    let version = child.code().and_then(|_| child.recv_u64()).map_err(|e| e.to_string())?;
    recv_one_lane_open(&mut child, version).map_err(|e| e.to_string())?.map(|(cfg, ..)| cfg)
}

#[allow(clippy::too_many_arguments)]
fn send_one_lane_open(
    link: &mut Link,
    open: u8,
    cfg: &EngineConfig,
    park: (u64, u64),
    mode: Mode,
    drafter: Drafter,
    draft_dir: Option<&Path>,
    nic: Option<&Path>,
    ask: &taps::Ask,
    spec: &ModelSpec,
) -> io::Result<()> {
    link.tag(open)?;
    link.send_u64(VERSION)?;
    link.send_path(&cfg.model_dir)?;
    link.send_path(&cfg.kernels_dir)?;
    link.send_u64(cfg.max_ctx)?;
    link.send_u64(1)?;
    link.send_u64(cfg.vision_max_patches)?;
    link.send_u64(cfg.vision_max_tokens)?;
    link.send_u64(u64::from(cfg.vision_device == VisDevice::VisCard))?;
    link.send_u64(cfg.prefix_slots)?;
    link.send_u64(park.0)?;
    link.send_u64(park.1)?;
    let (dir, save, limit, bits) = crate::prompt_store::to_frame(cfg.prompt_store.as_ref());
    link.send_path(&dir)?;
    link.send_u64(save)?;
    link.send_u64(limit)?;
    link.send_u64(u64::from(bits))?;
    link.tag(mode.code())?;
    link.send_u64(u64::from(drafter == Drafter::Fp8))?;
    match draft_dir {
        Some(dir) => link.send_path(dir)?,
        None => link.send_text("")?,
    }
    match nic {
        Some(dir) => link.send_path(dir)?,
        None => link.send_text("")?,
    }
    ask.write(&mut link.write)?;
    direct_owner::send_weight_files(
        link,
        cfg,
        crate::engine::fp8_graph::WeightPrecision::resolved(spec),
        crate::engine::kv_word(spec),
    )?;
    crate::engine::direct_steer::write_worker_source(link, cfg.steer_file.as_ref(), |l, s| l.send_text(s))?;
    link.send_u64(cfg.hbm_limit_bytes.unwrap_or(0))?;
    link.flush()
}

fn recv_one_lane_open(
    link: &mut Link,
    version: u64,
) -> io::Result<Reply<(EngineConfig, PathBuf, u64, Option<PathBuf>)>> {
    if version != VERSION {
        return Err(bad("bad Muse Glimmer Direct worker open frame"));
    }
    let model_dir = PathBuf::from(link.recv_text()?);
    let kernels_dir = PathBuf::from(link.recv_text()?);
    let max_ctx = link.recv_u64()?;
    let lanes = link.recv_u64()?;
    let patches = link.recv_u64()?;
    let tokens = link.recv_u64()?;
    let device = match link.recv_u64()? {
        0 => VisDevice::VisHost,
        1 => VisDevice::VisCard,
        _ => return Err(bad("unknown Muse Glimmer Direct vision device")),
    };
    let prefix_slots = link.recv_u64()?;
    let park = (link.recv_u64()?, link.recv_u64()?);
    let store = (PathBuf::from(link.recv_text()?), link.recv_u64()?, link.recv_u64()?, link.recv_u64()? as u8);
    let mode = Mode::from_code(link.code()?)
        .ok_or_else(|| bad("unknown Muse Glimmer Direct block verifier"))?;
    let draft_fp8 = match link.recv_u64()? {
        n @ 0..=1 => n == 1,
        _ => return Err(bad("unknown Muse Glimmer Direct drafter format")),
    };
    let draft_dir = link.recv_text()?;
    let nic = Some(link.recv_text()?)
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from);
    let ask = taps::Ask::read(&mut link.read)?;
    let mut cfg = EngineConfig::new(model_dir, kernels_dir);
    cfg.cards = None;
    // This process runs the features its parent selected and no other.
    cfg.probes_file = ask.probes.clone();
    ask.configure();
    direct_owner::recv_weight_files(link, &mut cfg)?;
    cfg.steer_file = crate::engine::direct_steer::read_worker_source(link, |l| l.recv_text())?;
    let hbm_cap = link.recv_u64()?;
    cfg.hbm_limit_bytes = (hbm_cap > 0).then_some(hbm_cap);
    cfg.max_ctx = max_ctx;
    cfg.lanes = lanes;
    cfg.vision_max_patches = patches;
    cfg.vision_max_tokens = tokens;
    cfg.vision_device = device;
    cfg.prefix_slots = prefix_slots;
    // (what the parent planned and admitted: nothing else is parked here)
    cfg.park_told = Some(park);
    cfg.prompt_store = crate::prompt_store::from_frame(store);
    // TODO(proof #1217): a load without a drafter names no format of one, and one with a drafter the
    // format its parent admitted.
    if draft_fp8 && !mode.has_drafter() {
        return Ok(Err("the Muse Glimmer Direct open frame names the format of a drafter it has not".into()));
    }
    cfg.step.draft_fp8 = mode.has_drafter().then_some(draft_fp8);
    cfg.spec = match (mode, draft_dir.is_empty()) {
        (Mode::Plain, true) => None,
        (Mode::Seed, true) if lanes == 1 => Some(SpecConfig {
            method: SpecMethod::DFusion,
            draft_k: vec![fusion::WIDTH],
        }),
        (Mode::Assistant, false) if lanes == 1 => Some(SpecConfig {
            method: SpecMethod::DFlash2 {
                draft_model: PathBuf::from(draft_dir),
            },
            draft_k: vec![fusion::WIDTH],
        }),
        _ => {
            return Ok(Err(
                "inconsistent Muse Glimmer Direct worker open frame".into(),
            ))
        }
    };
    Ok(Ok((cfg, PathBuf::from(H6_PATH), lanes, nic)))
}

fn serve(link: &mut Link) -> Reply<()> {
    let parent =
        direct_owner::parent(link.code().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let version = link.recv_u64().map_err(|e| e.to_string())?;
    if version == BATCH.version {
        return direct_batch_worker::serve_open::<BatchLaneServer>(BATCH, link, parent, version);
    }
    let opened = recv_one_lane_open(link, version);
    let (mut cfg, h6, lanes, nic) = match opened {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            let _ = link.tag(ERROR);
            let _ = link.send_text(&e);
            let _ = link.flush();
            return Err(e);
        }
        Err(e) => return Err(format!("Muse Glimmer Direct worker open: {e}")),
    };

    if lanes != 1 {
        return Err("batch request on single-lane protocol".into());
    }

    let teardown = Teardown::default();
    cfg.teardown_err = Some(teardown.clone());
    // Verify a physical card is visible to this worker before device acquisition so an inherited
    // `hbm_limit_bytes` cap never masks a missing or ambiguous card after `cfg.cards = None`.
    if let Err(e) = crate::engine::direct_hbm::verify_worker_card(&mut cfg) {
        let _ = link.tag(ERROR);
        let _ = link.send_text(&e);
        let _ = link.flush();
        return direct_owner::end_of_failed_load(e, &teardown);
    }
    let mut engine = match super::engine::load_owner(&cfg, &h6, nic.as_deref(), parent) {
        Ok(engine) => engine,
        Err(e) => {
            let _ = link.tag(ERROR);
            let _ = link.send_text(&e);
            let _ = link.flush();
            return direct_owner::end_of_failed_load(e, &teardown);
        }
    };
    let ledger = engine.hbm_bytes();
    let mode = engine.mode();
    let ready = (|| -> io::Result<()> {
        link.tag(READY)?;
        for n in ledger {
            link.send_u64(n)?;
        }
        link.send_u64(VERSION)?;
        link.tag(mode.code())?;
        link.send_prefix(engine.prefix_stats())?;
        crate::engine::direct_steer::write_worker_digest(
            link,
            engine.steer_digest(),
            |l, b| l.tag(b),
            |l, n| l.send_u64(n),
        )?;
        link.flush()
    })();
    if let Err(e) = ready {
        return Err(format!("Muse Glimmer Direct worker ready: {e}"));
    }
    let mut next_steer = crate::engine::direct_steer::SteerStart::Fixed(0.0);
    loop {
        link.stay_awake(false);
        let code = match link.code() {
            Ok(c) => c,
            Err(_) => break,
        };
        match code {
            CLOSE => break,
            // A cancel that arrived after its request had already ended.
            CANCEL => continue,
            STEER_DOSE => match link.recv_u32() {
                Ok(bits) => next_steer = crate::engine::direct_steer::SteerStart::Fixed(f32::from_bits(bits)),
                Err(_) => break,
            },
            STEER_AUTO => match crate::engine::direct_steer::read_steer_auto(link, |l| l.recv_u64()) {
                Ok((reading, verdict_row)) => {
                    next_steer = crate::engine::direct_steer::SteerStart::Auto { reading, verdict_row };
                }
                Err(_) => break,
            },
            SET_IMAGES => {
                if let Err(e) = serve_images(link, &mut engine) {
                    let _ = link.tag(ERROR);
                    let _ = link.send_text(&e);
                    let _ = link.flush();
                    break;
                }
            }
            GENERATE => {
                let start = std::mem::replace(
                    &mut next_steer,
                    crate::engine::direct_steer::SteerStart::Fixed(0.0),
                );
                if let Err(e) = serve_one(link, &mut engine, start) {
                    let _ = link.tag(ERROR);
                    let _ = link.send_text(&e);
                    let _ = link.flush();
                    break;
                }
            }
            _ => return Err("unexpected Muse Glimmer Direct worker frame".into()),
        }
    }
    let status = engine.teardown_status();
    drop(engine);
    if let Some(err) = status.and_then(|s| s.lock().unwrap_or_else(|p| p.into_inner()).take()) {
        return Err(err);
    }
    Ok(())
}

fn serve_images(link: &mut Link, engine: &mut Engine) -> Reply<()> {
    let limits = engine.limits;
    let images = link.recv_images(&limits, engine.vision_spec());
    let images = images.map_err(|e| format!("Muse Glimmer Direct worker images: {e}"))?;
    engine.set_request_images(images)
}

/// The child's side of one request: tokens and DFusion calls go to the
/// parent over the link, and the parent's cancel is read from it.
struct LinkHost<'a> {
    link: &'a mut Link,
    stop: bool,
    /// The link failed or lost framing: the worker leaves after this request.
    broken: Option<String>,
    polled: Instant,
    /// The request's readouts, staged by the owner thread, when it asked.
    tap: Option<InsightTap>,
    /// Steps announced to the parent so far.
    steps: u64,
    /// Readouts that were published before their step was announced: the
    /// owner publishes a step beside its next program.
    early: Vec<crate::nic::insight::Item>,
    /// The parent picks this request's tokens from its rows.
    rows: bool,
    /// And from the lists of their best scores.
    lists: bool,
    /// Live steering dose cell shared with the owner thread (`low 32 = f32 bits`,
    /// bit 32 = `STEER_LIVE_OVERRIDE` set atomically on any live `STEER_DOSE`, even `0.0 -> 0.0`).
    steer_dose: Option<Arc<AtomicU64>>,
}

impl LinkHost<'_> {
    /// Send every readout whose step the parent already knows, in order.
    fn send_due(&mut self) -> io::Result<()> {
        let Some(tap) = &self.tap else {
            return Ok(());
        };
        self.early.extend(tap.drain());
        let steps = self.steps;
        let (due, early): (Vec<_>, Vec<_>) = std::mem::take(&mut self.early)
            .into_iter()
            .partition(|item| taps::step_of(item).is_none_or(|step| step < steps));
        self.early = early;
        taps::write_items(&mut self.link.write, due, true, |kind| match kind {
            taps::Kind::Radar => T_RADAR,
            taps::Kind::Probes => T_PROBES,
        })
    }

    fn fail(&mut self, why: String) {
        self.stop = true;
        self.broken.get_or_insert(why);
    }
}

impl Host for LinkHost<'_> {
    fn token(&mut self, id: i32) {
        let sent = taps::write_observations(&mut self.link.write, T_OBSERVATION)
            .and_then(|()| send_token(self.link, id));
        if let Err(e) = sent {
            self.fail(format!("Muse Glimmer Direct worker token: {e}"));
        }
    }

    // TODO(proof #1217): the frames of a step follow its row count
    // and precede the next step's, so the parent can place every readout.
    fn tapped(&mut self, rows: usize) {
        if self.tap.is_none() {
            return;
        }
        // The owner publishes a step's readouts beside its next program, so
        // this step's may be here already or come later: either way they are
        // sent after its row count.
        let sent = (|| -> io::Result<()> {
            self.send_due()?;
            self.link.tag(T_STEP)?;
            self.link.send_u64(rows as u64)?;
            self.steps += 1;
            self.send_due()?;
            self.link.flush()
        })();
        if let Err(e) = sent {
            self.fail(format!("Muse Glimmer Direct worker readout: {e}"));
        }
    }

    fn launch(&mut self, l: Launch) {
        // A step's numbers may wait for the next frame; a prompt's are the only sign of life.
        let sent = self.link.tag(LAUNCH).and_then(|()| self.link.send_launch(l)).and_then(|()| match l {
            Launch::Step { .. } => Ok(()),
            Launch::Prompt { .. } | Launch::First { .. } => self.link.flush(),
        });
        if let Err(e) = sent {
            self.fail(format!("Muse Glimmer Direct worker progress: {e}"));
        }
    }

    fn verifying(&mut self, block: &[i32]) {
        let sent = self.link.tag(VERIFYING).and_then(|()| self.link.send_drafts(block)).and_then(|()| self.link.flush());
        if let Err(e) = sent {
            self.fail(format!("Muse Glimmer Direct worker drafts: {e}"));
        }
    }

    fn cancelled(&mut self) -> bool {
        // At most one poll every 2 ms: a burst of block tokens is not delayed.
        if !self.stop && self.polled.elapsed() >= Duration::from_millis(2) {
            self.polled = Instant::now();
            loop {
                match self.link.peek_code() {
                    Ok(None) => break,
                    Ok(Some(CANCEL)) => {
                        self.link.read.consume(1);
                        self.stop = true;
                        break;
                    }
                    Ok(Some(STEER_DOSE)) => {
                        self.link.read.consume(1);
                        match self.link.recv_u32() {
                            Ok(bits) => {
                                if let Some(cell) = &self.steer_dose {
                                    cell.store(
                                        super::engine::STEER_LIVE_OVERRIDE | u64::from(bits),
                                        Ordering::Release,
                                    );
                                }
                            }
                            Err(e) => {
                                self.fail(format!("Muse Glimmer Direct worker steer dose: {e}"));
                                break;
                            }
                        }
                    }
                    Ok(Some(_)) => {
                        self.fail("unexpected frame during a Muse Glimmer Direct request".into());
                        break;
                    }
                    Err(e) => {
                        self.fail(format!("Muse Glimmer Direct worker link: {e}"));
                        break;
                    }
                }
            }
        }
        self.stop
    }

    fn picks_rows(&self) -> bool {
        self.rows
    }

    fn picks_lists(&self) -> bool {
        self.lists
    }

    fn steer_verdict(&mut self, verdict: crate::engine::direct_steer::AutoVerdict) {
        if let Err(e) = self
            .link
            .tag(STEER_VERDICT)
            .and_then(|_| crate::engine::direct_steer::write_steer_verdict(&mut self.link.write, &verdict))
            .and_then(|_| self.link.flush())
        {
            self.fail(format!("Muse Glimmer Direct steer verdict link: {e}"));
        }
    }

    fn pick(&mut self, scores: Scores, pos: u32) -> Reply<Option<i32>> {
        if !self.rows {
            return Err("this worker request picks no rows".into());
        }
        let asked = (|| -> io::Result<Reply<Option<i32>>> {
            self.link.send_scores(pos, &scores)?;
            self.link.flush()?;
            loop {
                match self.link.code()? {
                    CANCEL => self.stop = true,
                    STEER_DOSE => {
                        let bits = self.link.recv_u32()?;
                        if let Some(cell) = &self.steer_dose {
                            cell.store(
                                super::engine::STEER_LIVE_OVERRIDE | u64::from(bits),
                                Ordering::Release,
                            );
                        }
                    }
                    P_PICK => {
                        return Ok(match self.link.recv_i32()? {
                            REFUSED => Err(self.link.recv_text()?),
                            UNDECIDED if matches!(scores, Scores::List(_)) => Ok(None),
                            id if fusion::token_ok(id) => Ok(Some(id)),
                            _ => return Err(bad("picked token outside the vocabulary")),
                        })
                    }
                    _ => return Err(bad("unexpected answer to a logits row")),
                }
            }
        })();
        asked.unwrap_or_else(|e| {
            let why = format!("Muse Glimmer Direct pick link: {e}");
            self.fail(why.clone());
            Err(why)
        })
    }

    // TODO(proof #1217): only an explicit seed decision can skip
    // verification. The owner checks every block's anchor and vocabulary.
    fn fusion(&mut self, call: Call, _generated: &[i32]) -> Reply<Option<[i32; BLOCK]>> {
        let asked = (|| -> io::Result<Reply<Option<[i32; BLOCK]>>> {
            self.link.send_call(&call)?;
            if !call.answers() {
                return Ok(Ok(None));
            }
            self.link.flush()?;
            loop {
                match self.link.code()? {
                    CANCEL => self.stop = true,
                    STEER_DOSE => {
                        let bits = self.link.recv_u32()?;
                        if let Some(cell) = &self.steer_dose {
                            cell.store(
                                super::engine::STEER_LIVE_OVERRIDE | u64::from(bits),
                                Ordering::Release,
                            );
                        }
                    }
                    F_BLOCK => return Ok(Ok(Some(self.link.recv_block()?))),
                    F_PLAIN if call == Call::SeedChain => return Ok(Ok(None)),
                    F_FAIL => return Ok(Err(self.link.recv_text()?)),
                    _ => return Err(bad("unexpected answer to a DFusion frame")),
                }
            }
        })();
        match asked {
            Ok(answer) => answer,
            Err(e) => {
                let why = format!("Muse Glimmer Direct DFusion link: {e}");
                self.fail(why.clone());
                Err(why)
            }
        }
    }
}

fn serve_one(link: &mut Link, engine: &mut Engine, steer_start: crate::engine::direct_steer::SteerStart) -> Reply<()> {
    link.stay_awake(true);
    let frame = (|| -> io::Result<_> {
        let n = link.recv_u64()? as usize;
        if n > (1 << 21) {
            return Err(bad("worker prompt too long"));
        }
        let mut prompt = Vec::with_capacity(n);
        for _ in 0..n {
            prompt.push(link.recv_i32()?);
        }
        let mut params = link.recv_params()?;
        let pace = link.recv_controls(&mut params)?;
        let insight = match link.code()? {
            0 => None,
            1 => Some(InsightTap::new()),
            _ => return Err(bad("invalid worker flag")),
        };
        let base = link.recv_u64()?;
        if let Some(tap) = &insight {
            tap.set_base(base);
        }
        params.insight = insight;
        let (rows, lists) = match link.code()? {
            0 => (false, false),
            1 => (true, false),
            2 => (true, true),
            _ => return Err(bad("invalid worker flag")),
        };
        match link.code()? {
            0 => {}
            // The parent holds the request's own tap: here it says that the drafts are wanted.
            1 => params.ghost = Some(crate::ghost::GhostTap::new(|_| ())),
            _ => return Err(bad("invalid worker flag")),
        }
        Ok((prompt, params, pace, (rows, lists)))
    })();
    let (prompt, params, pace, (rows, lists)) =
        frame.map_err(|e| format!("Muse Glimmer Direct worker request: {e}"))?;
    if params.insight.is_some() && !engine.tapped() {
        return Err("a readout was requested from a worker without taps".into());
    }
    let (init_dose, steer_auto) = match steer_start {
        crate::engine::direct_steer::SteerStart::Fixed(d) => (d, None),
        crate::engine::direct_steer::SteerStart::Auto { reading, verdict_row } => (0.0, Some((reading, verdict_row))),
    };
    let steer_dose = engine
        .steer_digest()
        .is_some()
        .then(|| Arc::new(AtomicU64::new(u64::from(init_dose.to_bits()))));
    let mut host = LinkHost {
        link: &mut *link,
        stop: false,
        broken: None,
        polled: Instant::now(),
        tap: params.insight.clone(),
        steps: 0,
        early: Vec::new(),
        rows,
        lists,
        steer_dose: steer_dose.as_ref().map(Arc::clone),
    };
    let result = engine.generate_with(&prompt, &params, pace, steer_dose, steer_auto, &mut host);
    // The last step's readouts were published when the request ended.
    if let Err(e) = host.send_due() {
        host.fail(format!("Muse Glimmer Direct worker readout: {e}"));
    } else if !host.early.is_empty() {
        host.fail("Muse Glimmer Direct worker readout of a step that was never announced".into());
    }
    if let Some(why) = host.broken.take() {
        return Err(why);
    }
    // The request's last observatory records precede its end frame.
    taps::write_observations(&mut link.write, T_OBSERVATION)
        .map_err(|e| format!("Muse Glimmer Direct worker reply: {e}"))?;
    match result {
        Ok(report) => {
            let done = (|| -> io::Result<()> {
                link.tag(DONE)?;
                link.send_report(&report, false)?;
                link.send_prefix(engine.prefix_stats())?;
                link.send_vision_report(engine.last_vision_report().as_ref())?;
                link.flush()
            })();
            done.map_err(|e| format!("Muse Glimmer Direct worker reply: {e}"))
        }
        // The owner thread is gone or its device failed: leave.
        Err(e) if engine.is_poisoned() => Err(e),
        // Only this request failed (budget, width pin, DFusion head).
        Err(e) => {
            let rejected = (|| -> io::Result<()> {
                link.tag(REJECTED)?;
                link.send_text(clip(&e, 1 << 16))?;
                link.flush()
            })();
            rejected.map_err(|e| format!("Muse Glimmer Direct worker reply: {e}"))
        }
    }
}

fn send_token(link: &mut Link, id: i32) -> io::Result<()> {
    link.tag(TOKEN)?;
    link.send_i32(id)?;
    link.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dfusion::Tap;
    use std::thread;

    #[test]
    fn sampled_worker_preserves_target_distribution_and_verifier_metadata() {
        let (mut w, mut r) = pair();
        let p = GenParams {
            temperature: 0.7,
            seed: 386,
            top_p: 0.9,
            min_p: 0.17,
            top_k: 23,
            coupled: true,
            draft_trunc: false,
            ..GenParams::default()
        };
        w.send_params(&p).unwrap();
        w.flush().unwrap();
        let got = r.recv_params().unwrap();
        assert_eq!(
            (got.seed, got.top_k, got.top_p, got.min_p, got.temperature),
            (p.seed, p.top_k, p.top_p, p.min_p, p.temperature)
        );
        assert!(got.coupled && !got.draft_trunc);
        assert!(Mode::Plain.info(Drafter::Absent).is_none());
        let seed = Mode::Seed.info(Drafter::Absent).unwrap();
        assert!(seed.samples && seed.drafter_matrix.is_none());
        assert_eq!(seed.draft_k, [15]);
        let fp8 = Mode::Assistant.info(Drafter::Fp8).unwrap();
        assert_eq!((fp8.method, fp8.drafter_matrix), ("dflash2", Some(crate::synapse::ffi::SynDataType::Fp8_143)));
    }

    fn pair() -> (Link, Link) {
        let (a, b) = UnixStream::pair().unwrap();
        (Link::new(a).unwrap(), Link::new(b).unwrap())
    }

    #[test]
    fn packed_batch_frame_preserves_the_parent_plan() {
        use crate::engine::{fp8_graph::WeightPrecision, lm_head::LmHeadPrecision, muse_glimmer::direct::batch::LaneLoad};
        let (mut w, mut r) = pair();
        let dir = std::env::temp_dir().join(format!("glimmer-packed-frame-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), crate::engine::muse_glimmer::tests::glimmer_15_config()).unwrap();
        for (lanes, ctx) in [(1, 131072), (2, 4096), (16, 32768)] {
            for kv in ["bf16", "bf16-fp8", "fp8", "k8v4"] {
                for head in [LmHeadPrecision::Bf16, LmHeadPrecision::Fp8] {
                    for fp8 in [None, Some(false), Some(true)] {
                        let mut cfg = EngineConfig::new(dir.clone(), "kernels".into());
                        cfg.max_ctx = ctx;
                        cfg.lanes = lanes;
                        cfg.precision = WeightPrecision::Lbf16;
                        cfg.lm_head = head;
                        cfg.no_cache = true;
                        (cfg.kv_dtype, cfg.kv_fp8_values) = crate::core::kv_cache::parse_kv_cache(kv).unwrap();
                        let spec = super::super::descriptor(&cfg).unwrap();
                        let draft = fp8.map(|_| ("dflash2", Path::new("assistant"), &[15u64][..]));
                        w.send_u64(ctx).unwrap();
                        w.send_u64(lanes).unwrap();
                        w.send_drafter(draft, fp8, None).unwrap();
                        direct_owner::send_weight_files(&mut w, &cfg, WeightPrecision::resolved(&spec), crate::engine::kv_word(&spec)).unwrap();
                        w.flush().unwrap();
                        let mut got = EngineConfig::new(dir.clone(), "kernels".into());
                        got.max_ctx = r.recv_u64().unwrap();
                        got.lanes = r.recv_u64().unwrap();
                        if let Some((sc, target, scales)) = r.recv_drafter().unwrap() {
                            assert_eq!(sc.method_name(), "dflash2");
                            assert!(scales.is_none());
                            got.spec = Some(sc);
                            got.step.draft_fp8 = target;
                        }
                        direct_owner::recv_weight_files(&mut r, &mut got).unwrap();
                        assert_eq!((got.lanes, got.max_ctx, got.precision, got.lm_head, got.step.draft_fp8, got.no_cache),
                            (lanes, ctx, WeightPrecision::Lbf16, head, fp8, true));
                        assert_eq!((got.kv_dtype, got.kv_fp8_values), (cfg.kv_dtype, cfg.kv_fp8_values));
                        cfg.step.draft_fp8 = fp8;
                        cfg.spec = fp8.map(|_| crate::engine::qwen3::spec::SpecConfig {
                            method: crate::engine::qwen3::spec::SpecMethod::DFlash2 { draft_model: "assistant".into() }, draft_k: vec![15],
                        });
                        let bytes = |c| LaneLoad::of(c, false).unwrap().bytes().unwrap();
                        assert_eq!(bytes(&got), bytes(&cfg));
                    }
                }
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_worker_loads_the_precision_the_parent_planned() {
        use crate::{core::kv_cache::word, engine::fp8_graph::WeightPrecision, decisions::KvDtype};
        let (mut w, mut r) = pair();
        let mut cfg = EngineConfig::new(PathBuf::from("model"), PathBuf::from("kernels"));
        cfg.fp8_act = Some(PathBuf::from("elsewhere/scales.txt"));
        cfg.fp8_cache = Some(PathBuf::from("codes"));
        cfg.no_cache = true;
        direct_owner::send_weight_files(&mut w, &cfg, WeightPrecision::Fp8, word(KvDtype::KvBf16, Some(false))).unwrap();
        let plain = EngineConfig::new(PathBuf::from("model"), PathBuf::from("kernels"));
        direct_owner::send_weight_files(&mut w, &plain, WeightPrecision::Bf16, word(KvDtype::KvFp8, None)).unwrap();
        w.flush().unwrap();
        let child = || EngineConfig::new(PathBuf::from("model"), PathBuf::from("kernels"));
        let mut got = child();
        direct_owner::recv_weight_files(&mut r, &mut got).unwrap();
        assert!(matches!(got.precision, WeightPrecision::Fp8));
        assert_eq!((&got.fp8_act, &got.fp8_cache), (&cfg.fp8_act, &cfg.fp8_cache));
        assert!(got.no_cache && got.cache_dir.is_none() && (got.kv_dtype, got.kv_fp8_values) == (KvDtype::KvBf16, Some(false)));
        let mut got = child();
        direct_owner::recv_weight_files(&mut r, &mut got).unwrap();
        assert!(matches!(got.precision, WeightPrecision::Bf16) && got.fp8_act.is_none() && got.kv_dtype == KvDtype::KvFp8);
        // the format of the weights and that of the values cross apart from each other
        for precision in [WeightPrecision::Bf16, WeightPrecision::Fp8, WeightPrecision::HybridMoeFp8, WeightPrecision::Fp8All, WeightPrecision::Lbf16] {
            for kv in [(KvDtype::KvBf16, None), (KvDtype::KvBf16, Some(false)), (KvDtype::KvBf16, Some(true)), (KvDtype::KvFp8, None)] {
                let mut cfg = child();
                cfg.lm_head = crate::engine::lm_head::LmHeadPrecision::Fp8;
                direct_owner::send_weight_files(&mut w, &cfg, precision, word(kv.0, kv.1)).unwrap();
                w.flush().unwrap();
                let mut got = child();
                direct_owner::recv_weight_files(&mut r, &mut got).unwrap();
                assert_eq!((got.precision, (got.kv_dtype, got.kv_fp8_values), got.lm_head), (precision, kv, cfg.lm_head));
            }
        }
    }

    fn child_host(link: &mut Link) -> LinkHost<'_> {
        LinkHost {
            link,
            stop: false,
            broken: None,
            polled: Instant::now(),
            tap: None,
            steps: 0,
            early: Vec::new(),
            rows: false,
            lists: false,
            steer_dose: None,
        }
    }

    fn done(link: &mut Link, report: &GenReport) {
        link.tag(DONE).unwrap();
        link.send_report(report, false).unwrap();
        link.send_prefix(None).unwrap();
        link.send_vision_report(Some(&encoded())).unwrap();
        link.flush().unwrap();
    }

    /// What the encoder of [`done`]'s request did.
    fn encoded() -> VisionReport {
        VisionReport { images: 2, reused_images: 1, patches: 512, image_tokens: 128, encode_ms: 86.0, ..Default::default() }
    }

    fn report_of(tokens: &[i32]) -> GenReport {
        GenReport {
            generated_tokens: tokens.to_vec(),
            ..Default::default()
        }
    }

    #[test]
    fn reports_carry_acceptance_counts_across_the_link() {
        let (mut a, mut b) = pair();
        let mut r = report_of(&[3, 4, 5]);
        r.prompt_tokens = 9;
        r.launches = 2;
        r.drafted = 30;
        r.draft_accepted = 17;
        r.accept_per_pos = vec![1.0, 0.5, 0.25];
        (r.shortlist_rows, r.full_rows) = (18, 1);
        r.method = "Direct-SCAL BF16 greedy + DFusion seed (block 16)".into();
        r.stopped_by_cancel = true;
        a.send_report(&r, true).unwrap();
        a.flush().unwrap();
        let got = b.recv_report(None).unwrap();
        assert_eq!(got.generated_tokens, [3, 4, 5]);
        assert_eq!((got.prompt_tokens, got.launches), (9, 2));
        assert_eq!((got.drafted, got.draft_accepted), (30, 17));
        assert_eq!(got.accept_per_pos, [1.0, 0.5, 0.25]);
        assert_eq!((got.shortlist_rows, got.full_rows), (18, 1));
        assert_eq!(got.method, r.method);
        assert!(got.stopped_by_cancel && !got.stopped_by_eos);
        // More accepted than drafted, or an oversized list, is refused.
        r.draft_accepted = 31;
        a.send_report(&r, true).unwrap();
        a.flush().unwrap();
        assert!(b.recv_report(None).is_err());
    }

    #[test]
    fn controls_and_call_frames_round_trip_and_stay_bounded() {
        let (mut a, mut b) = pair();
        let p = GenParams {
            non_speculative: true,
            spec_k: Some(15),
            together: Some(Together { home: 3, goes_on: true, number: 7 }),
            ..Default::default()
        };
        let pace = Pace {
            stride: 8,
            active: false,
            limit: 10_000,
        };
        a.send_controls(&p, Some(pace)).unwrap();
        a.send_controls(&GenParams::default(), None).unwrap();
        a.flush().unwrap();
        let mut got = GenParams::default();
        assert_eq!(b.recv_controls(&mut got).unwrap(), Some(pace));
        assert!(got.non_speculative);
        assert_eq!((got.spec_k, got.force_draft_k), (Some(15), None));
        assert_eq!(got.together, p.together);
        let mut got = GenParams::default();
        assert_eq!(b.recv_controls(&mut got).unwrap(), None);
        assert!(!got.non_speculative && got.spec_k.is_none() && got.together.is_none());
        assert!(Together::of_words([20, 0]).is_err());

        let ids: [i32; BLOCK] = std::array::from_fn(|i| 100 + i as i32);
        let calls = [
            Call::Anchor,
            Call::Propose { ids, step: 7 },
            Call::Committed {
                emitted: 16,
                drafted: 15,
                accepted: 15,
            },
            Call::SeedChain,
            Call::SeedProgress {
                proposed: 15,
                accepted: 3,
            },
        ];
        for call in &calls {
            a.send_call(call).unwrap();
        }
        a.flush().unwrap();
        for call in &calls {
            let code = b.code().unwrap();
            assert_eq!(b.recv_call(code).unwrap(), *call);
        }
        // A count beyond one block, a bad flag or an oversized limit is refused.
        a.tag(F_COMMITTED).unwrap();
        a.send_u32(17).unwrap();
        a.flush().unwrap();
        let code = b.code().unwrap();
        assert!(b.recv_call(code).is_err());
        let (mut a, mut b) = pair();
        a.tag(2).unwrap();
        a.flush().unwrap();
        assert!(b.recv_controls(&mut GenParams::default()).is_err());
        let (mut a, mut b) = pair();
        a.send_controls(
            &GenParams::default(),
            Some(Pace {
                stride: 1,
                active: false,
                limit: 1_000_001,
            }),
        )
        .unwrap();
        a.flush().unwrap();
        assert!(b.recv_controls(&mut GenParams::default()).is_err());
        assert_eq!(clip("héllo", 2), "h");
        assert_eq!(clip("abc", 8), "abc");
    }

    #[test]
    fn the_parent_answers_assistant_frames_with_the_request_tap() {
        let (mut parent, mut child) = pair();
        let worker = thread::spawn(move || {
            let mut host = child_host(&mut child);
            host.token(40);
            assert_eq!(host.fusion(Call::Anchor, &[]), Ok(None));
            let mut ids = [41; BLOCK];
            ids[0] = 40;
            // A capture-only tap returns the drafter's block untouched.
            assert_eq!(
                host.fusion(Call::Propose { ids, step: 0 }, &[]),
                Ok(Some(ids))
            );
            for t in [41, 41, 77] {
                host.token(t);
            }
            let commit = Call::Committed {
                emitted: 3,
                drafted: 15,
                accepted: 2,
            };
            assert_eq!(host.fusion(commit, &[]), Ok(None));
            assert!(host.broken.is_none() && !host.stop);
            done(&mut child, &report_of(&[40, 41, 41, 77]));
        });
        let tap = Tap::new(None, None, 1, Default::default());
        let mut seen = Vec::new();
        let ended = drive(&mut parent, Some(&tap), Views::default(), Mode::Assistant, None, None, &mut |t| {
            seen.push(t)
        })
        .unwrap();
        worker.join().unwrap();
        let Ended::Done(report, _, vision) = ended else {
            panic!("{ended:?}");
        };
        assert_eq!((report.generated_tokens, vision), (vec![40, 41, 41, 77], Some(encoded())));
        assert_eq!(seen, [40, 41, 41, 77]);
        // The learned state lives here: the parent's tap saw the block.
        assert_eq!(tap.observed().frames, 1);
    }

    #[test]
    fn a_seed_block_comes_from_the_parents_promoted_head() {
        let (mut parent, mut child) = pair();
        let worker = thread::spawn(move || {
            let mut host = child_host(&mut child);
            host.token(39);
            assert_eq!(host.fusion(Call::SeedChain, &[]), Ok(None));
            host.token(40);
            assert_eq!(
                host.fusion(
                    Call::SeedProgress {
                        proposed: 0,
                        accepted: 0
                    },
                    &[]
                ),
                Ok(None)
            );
            let block = host.fusion(Call::SeedChain, &[]).unwrap().unwrap();
            assert_eq!(block[..2], [40, 42]);
            assert!(block.iter().all(|&t| fusion::token_ok(t)));
            host.token(55);
            let progress = Call::SeedProgress {
                proposed: 15,
                accepted: 0,
            };
            assert_eq!(host.fusion(progress, &[]), Ok(None));
            assert_eq!(host.fusion(Call::SeedChain, &[]), Ok(None));
            done(&mut child, &report_of(&[39, 40, 55]));
        });
        let tap = Tap::test_seed(&[(&[39, 40], 42)]);
        let ended = drive(&mut parent, Some(&tap), Views::default(), Mode::Seed, None, None, &mut |_| {}).unwrap();
        worker.join().unwrap();
        assert!(matches!(ended, Ended::Done(r, ..) if r.generated_tokens == [39, 40, 55]));
    }

    #[test]
    fn an_assistant_cannot_receive_a_seed_skip_frame() {
        let (mut parent, mut child) = pair();
        parent.tag(F_PLAIN).unwrap();
        parent.flush().unwrap();
        let mut host = child_host(&mut child);
        assert!(host
            .fusion(
                Call::Propose {
                    ids: [7; BLOCK],
                    step: 0
                },
                &[]
            )
            .is_err());
        assert!(host.broken.is_some());
    }

    #[test]
    fn a_refused_block_fails_the_request_and_keeps_the_worker() {
        let (mut parent, mut child) = pair();
        let worker = thread::spawn(move || {
            let mut host = child_host(&mut child);
            host.token(40);
            assert_eq!(host.fusion(Call::Anchor, &[]), Ok(None));
            // The anchor of this block is not the last verified token.
            let err = host
                .fusion(
                    Call::Propose {
                        ids: [41; BLOCK],
                        step: 0,
                    },
                    &[],
                )
                .unwrap_err();
            assert!(err.contains("lost alignment"), "{err}");
            assert!(host.broken.is_none(), "a refusal is not a link failure");
            child.tag(REJECTED).unwrap();
            child.send_text(&err).unwrap();
            child.flush().unwrap();
        });
        let tap = Tap::new(None, None, 1, Default::default());
        let ended = drive(&mut parent, Some(&tap), Views::default(), Mode::Assistant, None, None, &mut |_| {}).unwrap();
        worker.join().unwrap();
        assert!(matches!(ended, Ended::Rejected(e) if e.contains("lost alignment")));
        assert_eq!(tap.observed().frames, 0);
    }

    #[test]
    fn a_failed_notice_cancels_the_child_and_fails_the_request() {
        let (mut parent, mut child) = pair();
        let worker = thread::spawn(move || {
            let mut host = child_host(&mut child);
            host.token(40);
            assert_eq!(host.fusion(Call::Anchor, &[]), Ok(None));
            host.token(41);
            // More tokens committed than the block emitted since the anchor.
            let commit = Call::Committed {
                emitted: 5,
                drafted: 15,
                accepted: 0,
            };
            assert_eq!(host.fusion(commit, &[]), Ok(None));
            host.link.flush().unwrap();
            while !host.cancelled() {
                thread::sleep(Duration::from_millis(1));
            }
            assert!(host.broken.is_none());
            let mut r = report_of(&[40, 41]);
            r.stopped_by_cancel = true;
            done(&mut child, &r);
        });
        let tap = Tap::new(None, None, 1, Default::default());
        let ended = drive(&mut parent, Some(&tap), Views::default(), Mode::Assistant, None, None, &mut |_| {}).unwrap();
        worker.join().unwrap();
        assert!(matches!(ended, Ended::Rejected(e) if e.contains("DFusion")));
    }

    #[test]
    fn frames_the_request_did_not_ask_for_break_the_link() {
        let tap = Tap::new(None, None, 1, Default::default());
        let seed = Tap::untrained_seed();
        let cases: [(Option<&Tap>, Mode, Call); 5] = [
            (None, Mode::Assistant, Call::Anchor),
            (Some(&tap), Mode::Plain, Call::Anchor),
            (Some(&tap), Mode::Assistant, Call::SeedChain),
            (
                Some(&seed),
                Mode::Seed,
                Call::Propose {
                    ids: [40; BLOCK],
                    step: 0,
                },
            ),
            (
                Some(&seed),
                Mode::Plain,
                Call::SeedProgress {
                    proposed: 0,
                    accepted: 0,
                },
            ),
        ];
        for (tap, mode, call) in cases {
            let (mut parent, mut child) = pair();
            send_token(&mut child, 40).unwrap();
            child.send_call(&call).unwrap();
            child.flush().unwrap();
            assert!(
                drive(&mut parent, tap, Views::default(), mode, None, None, &mut |_| {}).is_err(),
                "{call:?}"
            );
        }
        // Proposal steps only move forward, and tokens stay in the vocabulary.
        let (mut parent, mut child) = pair();
        send_token(&mut child, 40).unwrap();
        child.send_call(&Call::Anchor).unwrap();
        let mut ids = [41; BLOCK];
        ids[0] = 40;
        child.send_call(&Call::Propose { ids, step: 3 }).unwrap();
        child.send_call(&Call::Propose { ids, step: 3 }).unwrap();
        child.flush().unwrap();
        assert!(drive(&mut parent, Some(&tap), Views::default(), Mode::Assistant, None, None, &mut |_| {}).is_err());
        let (mut parent, mut child) = pair();
        send_token(&mut child, -1).unwrap();
        assert!(drive(&mut parent, None, Views::default(), Mode::Plain, None, None, &mut |_| {}).is_err());
        let (mut parent, child) = pair();
        drop(child);
        assert!(drive(&mut parent, None, Views::default(), Mode::Plain, None, None, &mut |_| {}).is_err());
    }

    // The owner publishes a step's readouts beside its next program: they
    // reach the tap after the step was announced, before the next one was, or
    // only when the request ends. The parent places each on its own step.
    #[test]
    fn readouts_published_late_or_early_still_follow_their_own_step() {
        let (mut parent, mut child) = pair();
        let base = 5;
        let staged = InsightTap::new();
        staged.set_base(base);
        let mut host = child_host(&mut child);
        host.tap = Some(staged.clone());
        host.token(40);
        host.tapped(1); // step 0 announced, nothing published yet
        for id in [41, 42, 43] {
            host.token(id);
        }
        staged.push(probe_rows(0, base, base, 1)); // late: after its step
        staged.push(radar_rows(1, base + 1, base + 4)); // early: before its step
        host.tapped(3);
        host.token(44);
        staged.push(probe_rows(1, base, base + 1, 3)); // published before the next step is staged
        host.tapped(1); // step 2: its readouts come when the request ends
        staged.push(probe_rows(2, base, base + 4, 1));
        host.send_due().unwrap();
        assert!(host.broken.is_none() && host.early.is_empty());
        done(&mut child, &report_of(&[40, 41, 42, 43, 44]));
        let tap = InsightTap::new();
        tap.set_base(base);
        let ended = drive(&mut parent, None, Views { insight: Some(&tap), ..Default::default() }, Mode::Plain, None, None, &mut |_| {}).unwrap();
        assert!(matches!(ended, Ended::Done(..)));
        let steps: Vec<(u64, u64)> = tap
            .drain()
            .iter()
            .map(|item| match item {
                crate::nic::insight::Item::Probes(p) => (p.step, p.gen_from),
                crate::nic::insight::Item::Radar(r) => (r.step, r.gen_from),
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(steps, [(0, base), (1, base + 1), (1, base + 1), (2, base + 4)]);
    }

    fn probe_rows(step: u64, base: u64, gen_from: u64, rows: usize) -> crate::nic::insight::Item {
        crate::nic::insight::Item::Probes(crate::nic::insight::ProbeFrame {
            step,
            base,
            gen_from,
            values: vec![vec![0.5, -1.0]; rows],
            core_us: 3.0,
        })
    }

    fn radar_rows(step: u64, from: u64, to: u64) -> crate::nic::insight::Item {
        crate::nic::insight::Item::Radar(crate::nic::insight::RadarFrame {
            step,
            gen_from: from,
            gen_to: to,
            chunk_tokens: 64,
            scores: vec![7, -2],
            exp: -4,
            core_us: 5.0,
        })
    }

    // A tapped request: the child reports the rows of each drained step and
    // its readouts, and the parent's tap receives them numbered as the reply.
    #[test]
    fn step_readouts_reach_the_requests_tap_in_reply_order() {
        let (mut parent, mut child) = pair();
        let base = 5;
        let staged = InsightTap::new();
        staged.set_base(base);
        let mut host = child_host(&mut child);
        host.tap = Some(staged.clone());
        // A one-row step after the first token, then a block of three rows.
        host.token(40);
        staged.push(probe_rows(0, base, base, 1));
        host.tapped(1);
        for id in [41, 42, 43] {
            host.token(id);
        }
        staged.push(radar_rows(1, base + 1, base + 4));
        staged.push(probe_rows(1, base, base + 1, 3));
        host.tapped(3);
        assert!(host.broken.is_none());
        done(&mut child, &report_of(&[40, 41, 42, 43]));
        let tap = InsightTap::new();
        tap.set_base(base);
        let mut seen = Vec::new();
        let ended = drive(&mut parent, None, Views { insight: Some(&tap), ..Default::default() }, Mode::Plain, None, None, &mut |t| {
            seen.push(t)
        })
        .unwrap();
        assert!(matches!(ended, Ended::Done(..)));
        assert_eq!(seen, [40, 41, 42, 43]);
        let items = tap.drain();
        assert_eq!(items.len(), 3);
        match &items[..] {
            [crate::nic::insight::Item::Probes(a), crate::nic::insight::Item::Radar(r), crate::nic::insight::Item::Probes(b)] =>
            {
                assert_eq!((a.step, a.gen_from, a.values.len()), (0, base, 1));
                assert_eq!((r.step, r.gen_from, r.gen_to), (1, base + 1, base + 4));
                assert_eq!((b.step, b.gen_from, b.values.len()), (1, base + 1, 3));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn readouts_outside_their_step_or_the_reply_break_the_link() {
        let base = 0;
        let tap = || {
            let t = InsightTap::new();
            t.set_base(base);
            t
        };
        type Send = fn(&mut LinkHost<'_>, &InsightTap);
        let cases: [(&str, Send); 5] = [
            ("rows before their tokens", |h, _| h.tapped(1)),
            ("a frame of another step", |h, _| {
                h.token(40);
                h.tapped(1);
                // (the child's own host holds such a frame back: see below)
                taps::write_items(&mut h.link.write, [probe_rows(1, 0, 0, 1)], true, |_| T_PROBES)
                    .unwrap();
            }),
            ("a frame at another offset", |h, t| {
                h.token(40);
                t.push(probe_rows(0, 0, 1, 1));
                h.tapped(1);
            }),
            ("more rows than the step made final", |h, t| {
                h.token(40);
                h.token(41);
                t.push(probe_rows(0, 0, 0, 2));
                h.tapped(1);
            }),
            ("two probe frames of one step", |h, t| {
                h.token(40);
                t.push(probe_rows(0, 0, 0, 1));
                t.push(probe_rows(0, 0, 0, 1));
                h.tapped(1);
            }),
        ];
        for (what, send) in cases {
            let (mut parent, mut child) = pair();
            let staged = tap();
            let mut host = child_host(&mut child);
            host.tap = Some(staged.clone());
            send(&mut host, &staged);
            done(&mut child, &report_of(&[40]));
            let got = tap();
            assert!(
                drive(&mut parent, None, Views { insight: Some(&got), ..Default::default() }, Mode::Plain, None, None, &mut |_| {}).is_err(),
                "{what}"
            );
        }
        // The child never sends a readout whose step it has not announced.
        let (_parent, mut child) = pair();
        let staged = tap();
        let mut host = child_host(&mut child);
        host.tap = Some(staged.clone());
        host.token(40);
        staged.push(probe_rows(1, 0, 0, 1));
        host.tapped(1);
        host.send_due().unwrap();
        assert_eq!(host.early.len(), 1);
        // A request that asked for no readout never accepts one.
        let (mut parent, mut child) = pair();
        send_token(&mut child, 40).unwrap();
        child.tag(T_STEP).unwrap();
        child.send_u64(1).unwrap();
        child.flush().unwrap();
        assert!(drive(&mut parent, None, Views::default(), Mode::Plain, None, None, &mut |_| {}).is_err());
    }

    /// A request whose rows the parent picks: each row crosses the link, the
    /// parent's picker answers with the request's own fields, a refusal comes
    /// back as text, and a row the request did not ask for breaks the link.
    #[test]
    fn the_parent_picks_the_rows_of_a_penalised_worker_request() {
        use crate::sampler_penalty::{Bias, Penalties, TokenMask};
        let p = GenParams {
            penalties: Penalties {
                bias: TokenMask::new(vec![(3, Bias::Ban)]),
                ..Penalties::for_vocab(VOCAB as u64)
            },
            ..Default::default()
        };
        assert!(super::super::sample::reads_rows(&p));
        let (mut parent, mut child) = pair();
        let worker = thread::spawn(move || {
            let mut host = child_host(&mut child);
            host.rows = true;
            assert!(host.picks_rows());
            let mut row = vec![0u16; VOCAB];
            row[3] = 0x4080;
            row[7] = 0x4000;
            assert_eq!(host.pick(Scores::Row(row.clone()), 19), Ok(Some(7)));
            host.token(7);
            row[5] = 0x7f80; // +inf
            assert!(host.pick(Scores::Row(row), 20).unwrap_err().contains("nonfinite"));
            assert!(host.broken.is_none());
            done(&mut child, &report_of(&[7]));
        });
        let mut control = Control::new(&p, 20).unwrap();
        let mut got = Vec::new();
        let ended = drive(&mut parent, None, Views::default(), Mode::Plain, None, Some((&p, &mut control)), &mut |t| got.push(t))
            .unwrap();
        worker.join().unwrap();
        assert!(matches!(ended, Ended::Done(..)));
        assert_eq!(got, [7]);

        // A token the request forces is the parent's answer to its row too, with its score; the next one is the row's own.
        let tap = crate::logprobs::LogprobTap::new(0);
        let q = GenParams { force_tokens: Some(vec![5]), logprobs: Some(tap.clone()), ..Default::default() };
        assert!(super::super::sample::reads_rows(&q));
        let (mut parent, mut child) = pair();
        let worker = thread::spawn(move || {
            let mut host = child_host(&mut child);
            host.rows = true;
            let mut row = vec![0u16; VOCAB];
            row[7] = 0x4000;
            for (pos, token) in [(19, 5), (20, 7)] {
                assert_eq!(host.pick(Scores::Row(row.clone()), pos), Ok(Some(token)));
                host.token(token);
            }
            done(&mut child, &report_of(&[5, 7]));
        });
        let mut control = Control::new(&q, 20).unwrap();
        let ended = drive(&mut parent, None, Views::default(), Mode::Plain, None, Some((&q, &mut control)), &mut |_| {}).unwrap();
        worker.join().unwrap();
        assert!(matches!(ended, Ended::Done(..)));
        assert_eq!([tap.pop(), tap.pop(), tap.pop()].map(|t| t.map(|t| t.token)), [Some(5), Some(7), None]);
        assert_eq!(control.forks.iter().map(|f| (f.pos, f.engine_token, f.forced_token)).collect::<Vec<_>>(), [(0, 7, 5)]);

        // Without a picker, or out of order, a row breaks the link.
        for (picks, positions) in [(false, vec![3u32]), (true, vec![3, 3])] {
            let (mut parent, mut child) = pair();
            // A row outgrows the socket's buffer: the child writes beside the parent.
            let worker = thread::spawn(move || {
                for pos in positions {
                    child.tag(P_ROW)?;
                    child.send_row(pos, &vec![0u16; VOCAB])?;
                    child.flush()?;
                    // the parent's answer to an accepted row
                    if child.code()? == P_PICK {
                        child.recv_i32()?;
                    }
                }
                io::Result::Ok(())
            });
            let mut control = Control::new(&p, 4).unwrap();
            let picks = picks.then_some((&p, &mut control));
            assert!(drive(&mut parent, None, Views::default(), Mode::Plain, None, picks, &mut |_| {}).is_err());
            drop(parent);
            let _ = worker.join().unwrap();
        }
        // A row of the wrong width is refused before it is read.
        let (mut parent, mut child) = pair();
        child.send_row(1, &[0u16; 4]).unwrap();
        child.flush().unwrap();
        assert!(parent.recv_row().is_err());
    }

    #[test]
    fn the_parent_counts_steps_and_shows_the_drafts_before_their_pass() {
        let (mut parent, mut child) = pair();
        let mut block = [9; BLOCK];
        (block[0], block[1]) = (40, 41);
        let worker = thread::spawn(move || {
            let mut host = child_host(&mut child);
            host.launch(Launch::Prompt { rows: 512, cached: 128 });
            host.launch(Launch::First { ttft_ms: 2.0 });
            host.token(40);
            host.verifying(&block);
            host.token(41);
            host.token(50);
            host.launch(Launch::Step { emitted: 2, drafted: 15, accepted: 1 });
            assert!(host.broken.is_none());
            done(&mut child, &report_of(&[40, 41, 50]));
        });
        let shown = Arc::new(std::sync::Mutex::new(Vec::new()));
        let show = shown.clone();
        let ghost = Some(crate::ghost::GhostTap::new(move |d| show.lock().unwrap().push(d.ids.clone())));
        let p = GenParams { max_new: 99, ghost, ..Default::default() };
        let mut feed = Feed::new(LABEL);
        feed.begin(600, LABEL, "");
        let views = Views { feed: Some((&mut feed, &p)), ..Default::default() };
        let mut seen = Vec::new();
        let ended = drive(&mut parent, None, views, Mode::Assistant, None, None, &mut |t| seen.push((t, shown.lock().unwrap().len()))).unwrap();
        worker.join().unwrap();
        assert!(matches!(ended, Ended::Done(..)));
        assert_eq!(seen, [(40, 0), (41, 1), (50, 1)]);
        assert_eq!(*shown.lock().unwrap(), [block[1..].to_vec()]);
        let sum = feed.handle().request_summary().unwrap();
        assert_eq!((sum.gen_tokens, sum.launches, sum.drafted, sum.accepted), (3, 1, 15, 1));
    }

    #[test]
    fn a_parent_cancel_ends_the_request_with_a_report() {
        let (mut parent, mut child) = pair();
        let worker = thread::spawn(move || {
            let mut host = child_host(&mut child);
            assert!(!host.cancelled());
            host.token(40);
            let mut polls = 0;
            while !host.cancelled() {
                thread::sleep(Duration::from_millis(1));
                polls += 1;
                assert!(polls < 5_000, "the cancel never arrived");
            }
            assert!(host.broken.is_none());
            // The cancel byte was consumed: the link is at a frame boundary.
            assert_eq!(host.link.peek_code().unwrap(), None);
            let mut r = report_of(&[40]);
            r.stopped_by_cancel = true;
            done(&mut child, &r);
        });
        let cancel = AtomicBool::new(false);
        let mut seen = 0;
        let ended = drive(&mut parent, None, Views::default(), Mode::Plain, Some(&cancel), None, &mut |_| {
            seen += 1;
            cancel.store(true, Ordering::Relaxed);
        })
        .unwrap();
        worker.join().unwrap();
        assert_eq!(seen, 1);
        assert!(
            matches!(ended, Ended::Done(r, ..) if r.stopped_by_cancel && r.generated_tokens == [40])
        );
    }

    #[test]
    fn a_cancel_inside_an_answer_wait_is_kept_and_a_closed_link_stops_the_child() {
        let (mut parent, mut child) = pair();
        // The cancel precedes the answer the child is waiting for.
        parent.tag(CANCEL).unwrap();
        parent.tag(F_BLOCK).unwrap();
        parent.send_block(&[7; BLOCK]).unwrap();
        parent.flush().unwrap();
        let mut host = child_host(&mut child);
        assert_eq!(host.fusion(Call::SeedChain, &[]), Ok(Some([7; BLOCK])));
        assert!(host.stop && host.broken.is_none());
        assert!(host.cancelled());

        let (parent, mut child) = pair();
        drop(parent);
        let mut host = child_host(&mut child);
        thread::sleep(Duration::from_millis(3));
        assert!(host.cancelled());
        assert!(host.broken.is_some());
        // A frame other than a cancel during a request is a framing error.
        let (mut parent, mut child) = pair();
        parent.tag(GENERATE).unwrap();
        parent.flush().unwrap();
        let mut host = child_host(&mut child);
        thread::sleep(Duration::from_millis(3));
        assert!(host.cancelled() && host.broken.is_some());
    }

    #[test]
    fn one_lane_open_frame_carries_hbm_limit_and_clears_cards() {
        let spec = ModelSpec::from_config_json(&crate::engine::muse_glimmer::tests::glimmer_15_config()).unwrap();
        for cap in [None, Some(48u64 << 30)] {
            let (mut parent, mut child) = pair();
            let mut cfg = EngineConfig::new("model".into(), "kernels".into());
            cfg.max_ctx = 65_536;
            cfg.cards = Some("02:00.0".into());
            cfg.hbm_limit_bytes = cap;
            send_one_lane_open(
                &mut parent,
                direct_owner::OPEN,
                &cfg,
                (0, 0),
                Mode::Plain,
                Drafter::Absent,
                None,
                None,
                &taps::Ask::default(),
                &spec,
            )
            .unwrap();
            assert_eq!(child.code().unwrap(), direct_owner::OPEN);
            let version = child.recv_u64().unwrap();
            let (got, _, lanes, _) = recv_one_lane_open(&mut child, version).unwrap().unwrap();
            assert_eq!(lanes, 1);
            assert_eq!(got.hbm_limit_bytes, cap);
            assert_eq!(got.cards, None);
        }

        // The format of a drafter crosses the border, and a load without one names none.
        for (mode, drafter, want) in [
            (Mode::Plain, Drafter::Absent, Some(None)),
            (Mode::Seed, Drafter::Absent, Some(None)),
            (Mode::Assistant, Drafter::Bf16, Some(Some(false))),
            (Mode::Assistant, Drafter::Fp8, Some(Some(true))),
            (Mode::Plain, Drafter::Fp8, None),
            (Mode::Seed, Drafter::Fp8, None),
        ] {
            let (mut parent, mut child) = pair();
            let mut cfg = EngineConfig::new("model".into(), "kernels".into());
            cfg.max_ctx = 65_536;
            let method = match mode {
                Mode::Plain => None,
                Mode::Seed => Some(SpecMethod::DFusion),
                Mode::Assistant => Some(SpecMethod::DFlash2 { draft_model: "drafter".into() }),
            };
            cfg.spec = method.map(|method| SpecConfig { method, draft_k: vec![fusion::WIDTH] });
            send_one_lane_open(&mut parent, direct_owner::OPEN, &cfg, (0, 0), mode, drafter, (mode == Mode::Assistant).then_some(Path::new("drafter")), None, &taps::Ask::default(), &spec).unwrap();
            assert_eq!(child.code().unwrap(), direct_owner::OPEN);
            let version = child.recv_u64().unwrap();
            match (recv_one_lane_open(&mut child, version).unwrap(), want) {
                (Ok((got, ..)), Some(want)) => assert_eq!(got.step.draft_fp8, want, "{mode:?} {drafter:?}"),
                (Err(e), None) => assert!(e.contains("format of a drafter"), "{e}"),
                (got, _) => panic!("{mode:?} {drafter:?}: {:?}", got.map(|_| "opened")),
            }
        }

        // Missing physical card in worker: inherited cap must fail closed before load_owner.
        let cardless = crate::engine::direct_hbm::TestFixture::from_cards(&[], Ok(None));
        crate::engine::direct_hbm::with_test_probes(cardless, || {
            let (mut parent, mut child) = pair();
            let mut cfg = EngineConfig::new("model".into(), "kernels".into());
            cfg.max_ctx = 65_536;
            cfg.cards = Some("02:00.0".into());
            cfg.hbm_limit_bytes = Some(40u64 << 30);
            send_one_lane_open(
                &mut parent,
                direct_owner::OPEN,
                &cfg,
                (0, 0),
                Mode::Plain,
                Drafter::Absent,
                None,
                None,
                &taps::Ask::default(),
                &spec,
            )
            .unwrap();
            serve(&mut child).unwrap();
            assert_eq!(parent.code().unwrap(), ERROR);
            let err = parent.recv_text().unwrap();
            assert!(err.contains("no card is on this machine"), "{err}");
        });
    }
}
