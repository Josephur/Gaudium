//! One fresh SCAL process for the lifetime of a selected resident alias.
//! The parent owns HTTP, queue admission, tokenization and constrained sampling.
//! A private socket carries token IDs, prefill progress and requested readouts.
//! DSpine workers can sample ordinary requests on the device.
//! Wave never sees the child's image overrides. The worker cannot open HTTP.
//!
//! One worker hosts the Direct engines of two model families (`qwen3::direct` and
//! `qwen4::direct`), so it lives above both: neither family names the other.
mod delivery;
#[cfg(test)]
mod environment_tests;
mod dspine;
mod embed;
mod fusion;
pub(super) use crate::vision::preprocess::checked_direct_image as checked_image;
mod link;
pub(crate) use dspine::{preflight_dspine, start_dspine};
#[cfg(test)]
pub(crate) fn qwen4_spec_info_for_test(
    cfg: &EngineConfig,
    model: &ModelSpec,
    draft: Option<std::path::PathBuf>,
) -> Result<Option<crate::engine::shared::spec::SpecInfo>, String> {
    dspine::Client::qwen4(cfg, model, draft, false).map(|c| c.spec_info())
}
/// The load that the worker of one lane of the Qwen3 family reads from what its parent sends for `cfg`.
#[cfg(test)]
pub(in crate::engine) fn told(cfg: &EngineConfig) -> Result<EngineConfig, String> {
    dspine::tests::told(cfg)
}
mod owner;
use crate::engine::qwen4::direct::{decode, Options};
use crate::engine::{direct_left, insight::direct::link::Ask};
use crate::{
    engine::{direct_close::{keep_closed, Repeats, Teardown}, host_pick::Picker, qwen4::record_pick, EmbedOpts, EmbedReport, EngineConfig, GenEngine, GenParams, GenReport},
    live_report::{LiveReporter, ProfileHandle},
    model_spec::ModelSpec,
    nic::insight::InsightTap,
};
use crate::engine::shared::prefix_cache::PrefixStats;
use link::*;
use gaudium_base::process::{Command, Stdio};
use std::{
    fs::File,
    io::{self, Read, Seek},
    os::{
        fd::{AsFd, OwnedFd},
        unix::net::UnixStream,
    },
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

pub(crate) use owner::Remote;
pub use owner::{serve_dspine_worker, serve_worker};
const VERSION: u64 = u64::from_le_bytes(*b"G4OWNERL");
const H6: &str = "/proc/self/fd/1";

pub(crate) fn command(profile: Option<&Path>) -> Result<Command, String> {
    // The program that runs this build's workers keeps both ends on the same protocol version.
    Ok(settings_for(crate::child_program::command()?, profile, false))
}

// Private captures and timing experiments must be requested in the process running them.
// In particular, skipping an engine can deliberately produce meaningless output.
const LOCAL_DIAGNOSTICS: &[&str] = &[
    "GAUDIUM_DIRECT_SKIP",
    "GAUDIUM_DIRECT_OP_PROF",
    "GAUDIUM_DIRECT_PROMPT_ROWS",
];

/// `command` with the settings of a worker and no others. When `pci_selected` is true (a worker
/// placed on a PCI card via `seat::program`), parent default card-selection variables are dropped
/// so the child uses only the card its launcher exposes.
fn settings_for(command: Command, profile: Option<&Path>, pci_selected: bool) -> Command {
    for &key in LOCAL_DIAGNOSTICS {
        if std::env::var_os(key).is_some() {
            eprintln!("[direct] {key} is set in the parent only. The isolated Qwen worker ignores it.");
        }
    }
    let mut cmd = settings_from(command, profile, |key| {
        if key == crate::engine::direct_load::packing::ENV {
            crate::engine::direct_load::packing::inherited_env()
        } else {
            std::env::var_os(key)
        }
    });
    if pci_selected {
        crate::engine::multi_card::seat::clear_parent_card_env(&mut cmd);
    }
    cmd
}

fn settings_from(mut command: Command, profile: Option<&Path>, get: impl Fn(&str) -> Option<std::ffi::OsString>) -> Command {
    // Only explicit child settings and loader/runtime prerequisites cross.
    command.env_clear();
    for key in [
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "LD_LIBRARY_PATH",
        "HABANA_LOGS",
        "HABANA_VISIBLE_DEVICES",
        "LOG_LEVEL_ALL",
        "LOG_LEVEL_SYN_API",
        "LOG_LEVEL_SYN_STREAM",
        "GAUDI_CARD_OWNER",
        "GAUDI_CARDLOCK_DIR",
        crate::own_card::ACCEPT_THUNK_ENV,
        "GAUDI_LIVE",
        "GAUDI_LIVE_DIR",
        "GAUDIUM_LIVE_ROOT",
        "GAUDI_CARD_NO_HBM_REPORT",
        "GAUDI_LIVE_TAG",
        // The card's number in the name of the memory record: without it a worker writes to card 0's record.
        crate::media::probe::ACCEL_INDEX_ENV,
        // Which of several cards is this process's: its size and free memory are asked there.
        crate::media::probe::CARD_CONTROL_ENV,
        // Step breakdown of the Direct engines (off by default).
        crate::engine::direct_load::packing::ENV,
        "GAUDIUM_DIRECT_STEP_PROF",
        crate::engine::direct_trace::ENGINES,
        // The matrix engines' counters are read by the host itself (0).
        crate::engine::direct_experts::reports::ENV,
        // The launch order of Inkling 2 Direct decode steps (listed or critical; unset: the default of the load).
        crate::engine::direct_schedule::STEP_ORDER_ENV,
        // Opt-out of the Qwen3 Direct 512-row prompt row split.
        "GAUDIUM_DIRECT_ROW_SPLIT",
        // Opt-out of Qwen3 Direct 512-row prompt tiles in the first 4K.
        "GAUDIUM_DIRECT_EARLY_TILES",
        // List schedule of each Qwen3 Direct 512-row DeltaNet layer (default on; 0 restores the fixed order).
        "GAUDIUM_DIRECT_LIST_ORDER",
        // Two Qwen3 Direct 512-row prompt tiles one layer apart (default on; 0 runs one tile at a time).
        "GAUDIUM_DIRECT_PAIR512",
        // Their joint order: list = list schedule both layers' calls together.
        "GAUDIUM_DIRECT_PAIR512_ORDER",
        // Merges of the two tiles' queues scored with dispatch barriers (default on; 0 keeps the plain merge).
        "GAUDIUM_DIRECT_PAIR512_SCORE",
        // FP8 attention values and probabilities of Muse Glimmer's FP8 loads (default on; 0 keeps BF16).
        // Sync counters read after each program: only the signaled ones, all eight every N (default 64; 0 = all).
        "GAUDIUM_DIRECT_SOB_AUDIT",
        // Drafter contexts of prompt tiles whose ring rows the prompt overwrites are skipped (default on; 0 runs all).
        "GAUDIUM_DIRECT_DRAFT_SKIP",
        // Paired 512-row tiles carry each attention layer's query and fold in their own sections (default on).
        "GAUDIUM_DIRECT_TALL_GLUE",
        // The split 512-row attention pipeline stores compact softmax statistics (default on; 0 keeps one vector per row).
        "GAUDIUM_DIRECT_CSTAT",
        // Paired 512-row tiles write their page cursors on the card (default on; 0 uploads them).
        "GAUDIUM_DIRECT_DEVICE_CURSORS",
        // A paired 512-row tile near the start of its last page attends to that page's visible keys only (default on; 0 runs the full page).
        "GAUDIUM_DIRECT_DIAGONAL",
        // Each 512-row attention group job starts with scores the previous job computed (default on).
        "GAUDIUM_DIRECT_QK_AHEAD",
        "GAUDIUM_DIRECT_BF16_TAILS",
        // The worker proposes drafts and rebuilds the parent's prompt plan.
        "GAUDIUM_DIRECT_PROMPT_LOOKUP",
        "GAUDIUM_Q4_DIRECT_PROMPT_BLOCK",
        "GAUDIUM_Q4_DIRECT_BLOCK_READOUT",
        "GAUDIUM_Q4_DIRECT_SRAM_GATHER",
        crate::engine::qwen4::direct::PREFILL_COMMIT_ENV,
        // Unused host prompt-cache budget passed to Direct workers.
        crate::engine::qwen4::ple_storage::DIRECT_CACHE_RAM_ENV,
        crate::engine::direct_steer::VERIFY_ENV,
        crate::upload::DIRECT_ENV,
    ] {
        if let Some(value) = get(key) {
            command.env(key, value);
        }
    }
    command.env("HABANA_SHIM_DISABLE", "1");
    if let Some(profile) = profile {
        crate::engine::direct_owner::profile_environment(&mut command, profile);
    } else {
        // Standalone Direct deployments use the same pinned SDK inputs as
        // --generate. The opener verifies the SCAL patch and firmware before
        // device acquisition. A Qwen3 stock deployment takes no private images.
        for key in ["SCAL_CFG_OVERRIDE_PATH", "HABANA_SCAL_BIN_PATH"] {
            if let Some(path) = get(key) {
                command.env(key, path);
            }
        }
    }
    command
}

// TODO(proof #1217): Verify all immutable profile inputs and
// the same H6 object that the child will inherit, before a card open.
pub(super) fn coefficients(path: &Path) -> Result<File, String> {
    use g2cf_exec::tpc::{Coefficients, H6_BYTES, H6_VERSION};
    let file = File::open(path).map_err(|e| format!("open Direct H6: {e}"))?;
    if !file
        .metadata()
        .is_ok_and(|m| m.is_file() && m.len() == H6_BYTES)
    {
        return Err("invalid Direct H6 extent".into());
    }
    let mut bytes = Vec::new();
    (&file)
        .take(H6_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    Coefficients::verify(H6_VERSION, &bytes).map_err(|e| e.to_string())?;
    (&file).rewind().map_err(|e| e.to_string())?;
    Ok(file)
}

pub(crate) fn preflight(h6: &Path, profile: &Path) -> Result<(), String> {
    coefficients(h6)?;
    crate::engine::shared::nic_profile::check_reports(profile).map_err(|e| e.to_string())?;
    // SDK preflight loads SCAL libraries. Keep even this check out of Wave.
    let status = command(Some(profile))?
        .args(["--q4-nic-profile", "preflight"])
        .arg(profile)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .status()
        .map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!("Direct worker profile preflight failed: {status}"));
    }
    Ok(())
}

/// Refuses at the server's start several lanes whose worker would refuse the firmware it inherits
/// from this process, because no profile was named for it.
// TODO(proof #1217): lanes without a profile are served only if their worker's own offline
// check of the firmware passes.
pub(crate) fn preflight_lanes() -> Result<(), String> {
    let run = crate::child_program::command()?
        .args(["--q4-nic-profile", "preflight-lanes"])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| e.to_string())?;
    lanes_verdict(run.status.success(), &String::from_utf8_lossy(&run.stderr))
}

fn lanes_verdict(passed: bool, said: &str) -> Result<(), String> {
    if passed {
        return Ok(());
    }
    Err(profile_refusal(said).unwrap_or("several Qwen4 lanes need --q4-direct-nic <profile directory>: the check of the inherited firmware failed").into())
}

/// Why a `--q4-nic-profile` command that `said` this failed, if it tells.
fn profile_refusal(said: &str) -> Option<&str> {
    said.lines().rev().find_map(|l| l.strip_prefix("NIC PROFILE FAIL: "))
}

/// Checks, in a process of its own and without a card, that the images one lane of `spec` is started on
/// (`direct_owner::one_lane_environment` with `nic`) are those its load opens.
pub(crate) fn preflight_one_lane(spec: &ModelSpec, nic: Option<&Path>) -> Result<(), String> {
    let mut run = crate::child_program::command()?;
    let _copy = crate::engine::direct_owner::one_lane_environment(&mut run, spec, nic)?;
    let ran = run
        .args(["--q4-nic-profile", "preflight-own", if spec.is_moe() { "reports" } else { "stock" }])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| e.to_string())?;
    if ran.status.success() {
        return Ok(());
    }
    let said = String::from_utf8_lossy(&ran.stderr);
    Err(profile_refusal(&said).map_or_else(|| format!("their check failed ({})", ran.status), str::to_owned))
}

#[test]
fn lanes_without_their_firmware_are_refused_by_the_name_of_the_setting() {
    assert_eq!(lanes_verdict(true, "NIC PROFILE FAIL: no"), Ok(()));
    let why = "several Qwen4 lanes need --q4-direct-nic <profile directory>: unverified";
    assert_eq!(lanes_verdict(false, &format!("a note\nNIC PROFILE FAIL: {why}\n")), Err(why.into()));
    assert!(lanes_verdict(false, "").unwrap_err().contains("--q4-direct-nic"));
}

pub(crate) fn start(
    cfg: &EngineConfig,
    h6: &Path,
    profile: Option<&Path>,
    lease: Option<(&str, &Path)>,
) -> Result<Box<dyn GenEngine>, String> {
    use crate::engine::{insight::direct::DirectPlan, mem_report::MemReport};
    crate::engine::direct_hbm::check_single_worker_placement(cfg)?;
    let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
    if !crate::engine::mme_moe::v2_model(&spec) {
        return Err("Direct worker requires a Qwen4-35B-A3B model".into());
    }
    decode::capture_plan(cfg, &spec, Options::TOKEN)?;
    decode::resolve_formats(cfg, &mut spec)?;
    crate::engine::qwen4_ple::plan_direct_ple(cfg)?;
    // Decide in the parent so per-alias declines appear in /props. Only
    // the features selected for this model may be configured in the child.
    let (plan, (mut cfg, (draft, mem_report))): (_, (_, (_, MemReport))) =
        crate::engine::insight::direct::profile::with_profile(profile, || {
            let plan = DirectPlan::select(
                crate::engine::qwen4::insight::tap_model(&spec),
                cfg.max_ctx,
                crate::engine::insight::direct::Lanes::ONE,
                cfg.probes_file.as_deref(),
                true,
            )?;
            if plan.is_some() && profile.is_none() {
                return Err("Direct NIC observations require --q4-direct-nic".into());
            }
            // (the kept positions are decided here, once, and the worker plans them as told)
            let kept = Options::TOKEN.kept_plan(&spec, cfg, profile.is_some())?;
            Ok::<_, String>((plan, kept))
        })?;
    if cfg.cards.is_some() || cfg.hbm_limit_bytes.is_some() {
        cfg.hbm_limit_bytes = Some(crate::engine::direct_hbm::limit_for(&cfg)?);
    }
    let cfg = &cfg;
    let client = dspine::Client::qwen4(cfg, &spec, draft, plan.is_some())?;
    let ask = Ask::selected(plan.as_ref(), cfg.probes_file.as_deref())
        .and_then(Ask::with_decode_capture).map_err(|e| e.to_string())?;
    let worker = spawn(cfg, spec, h6, profile, lease, ask, client)?;
    let total = worker.total()?;
    if mem_report.totals() != worker.ledger || !mem_report.matches_plan(total) {
        return Err("Direct worker memory plan changed after preflight".into());
    }
    mem_report.log_plan();
    decode::note_engine(None, &mem_report);
    mem_report.publish_live(&worker.live);
    Ok(Box::new(worker))
}

fn spawn(
    cfg: &EngineConfig,
    spec: ModelSpec,
    h6: &Path,
    profile: Option<&Path>,
    lease: Option<(&str, &Path)>,
    taps: Ask,
    ds: dspine::Client,
) -> Result<Worker, String> {
    let q3 = ds.kind == dspine::Kind::DSpine;
    let (entry, label) = if q3 {
        ("--q3-direct-worker", "q3-direct")
    } else {
        ("--q4-direct-worker", "q4-direct")
    };
    let (parent, socket) = UnixStream::pair().map_err(|e| e.to_string())?;
    let mut link = Link::new(parent).map_err(|e| e.to_string())?;
    if q3 {
        link.set_vocab(spec.vocab).map_err(|e| e.to_string())?;
    }
    // fd 0 is a private full-duplex socket, fd 1 a *read-only* duplicated
    // coefficient file. This supports the launcher's anonymous H6 memfd
    // without copying it to disk. All diagnostics go to the service stderr.
    let mut cmd = settings_for(
        crate::engine::multi_card::seat::program(cfg)?,
        profile,
        cfg.cards.is_some(),
    );
    // (a load planned with more room for commands opens through a copy of its profile that has it)
    let wide = if cfg.more_commands.unwrap_or(0) > 0 {
        let routed = spec.is_moe();
        let root = if routed { crate::engine::direct_owner::routed_nic_root() } else { profile.map(Path::to_owned) };
        Some(crate::engine::direct_owner::widen(&mut cmd, &root.ok_or("more room for commands without a staged profile")?, routed)?)
    } else { None };
    let copy = wide.as_ref().map(|w| w.root().to_owned());
    let profile = profile.map(|p| copy.as_deref().unwrap_or(p));
    let together = cfg.card_at.is_some() && !ds.seed && !ds.tapped && !ds.embeds && ds.steer.is_none();
    if together {
        crate::engine::multi_card::seat::meet(&mut cmd, cfg);
    }
    if q3 && profile.is_none() && wide.is_none() {
        if spec.is_moe() {
            // (one lane: no copy of the profile to keep)
            let _ = crate::engine::direct_owner::routed_environment(&mut cmd, 1)?;
        } else {
            crate::engine::direct_owner::stock_environment(&mut cmd)?;
        }
    }
    cmd.arg(entry)
        .stdin(Stdio::from(OwnedFd::from(socket)))
        .stdout(Stdio::from(coefficients(h6)?));
    crate::engine::direct_owner::configure(&mut cmd, lease)?;
    let cfg_cow = crate::engine::qwen4_ple::tell_worker_ple(&mut cmd, cfg, !q3);
    let cfg: &EngineConfig = &cfg_cow;
    link.tag(if lease.is_some() { OPEN_QUEUED } else { OPEN })
        .and_then(|_| link.send(VERSION))
        .map_err(|e| e.to_string())?;
    if cfg.load_stop.asked() {
        return Err(crate::engine::direct_load::STOPPED.into());
    }
    let child = cmd.spawn().map_err(|e| e.to_string())?;
    let child = direct_left::started(child, std::os::fd::AsFd::as_fd(link.socket()));
    link.watch_peer(&child);
    // Drop the parent's copies of the child descriptors before waiting.
    drop(cmd);
    let mut worker = Worker {
        link,
        child,
        spec,
        ledger: [0; 5],
        teardown: cfg.teardown_err.clone().unwrap_or_default(),
        live: LiveReporter::in_memory("gaudium", env!("CARGO_PKG_VERSION"), label),
        ds,
        state: State::Busy,
        repeats: Repeats::of_server(),
        together,
        _wide: wide,
    };
    let init = (|| -> io::Result<Result<(), String>> {
        {
            let w = &mut worker.link;
            w.path(&cfg.model_dir)?;
            w.path(&cfg.kernels_dir)?;
            w.tag(profile.is_some() as u8)?;
            if let Some(path) = profile { w.path(path)?; }
            w.tag(cfg.verbose as u8)?;
            w.ask(&taps)?;
            worker.ds.open(w, cfg)?;
            w.flush()?;
            crate::engine::direct_owner::await_start(&mut worker.child, w.socket(), &cfg.load_stop);
        }
        finish_ready(&mut worker)
    })();
    init.map_err(|e| format!("start Direct worker: {e}"))??;
    if cfg.load_stop.asked() {
        // Ready in the moment it was asked to stop: the worker is closed as it drops.
        return Err(crate::engine::direct_load::STOPPED.into());
    }
    crate::media::native::loan::offer(worker.child.id());
    Ok(worker)
}

/// Reads the child's startup response (`READY` or `ERROR`) and verifies the worker's steering
/// patch digest. Once a complete `READY` frame is read, the child is in its command loop (`Idle`),
/// so any digest mismatch closes it cleanly via `CLOSE` in `Drop` rather than leaving it holding
/// the card.
// TODO(proof #1217): a complete `READY` frame sets `State::Idle` before digest check so
// `Drop` always sends `CLOSE` and receives `CLOSED` on mismatch.
fn finish_ready(worker: &mut Worker) -> io::Result<Result<(), String>> {
    let w = &mut worker.link;
    match w.code()? {
        READY => {
            for n in &mut worker.ledger {
                *n = w.recv()?;
            }
            if w.recv()? != VERSION {
                return Err(bad("incompatible worker"));
            }
            let worker_digest = crate::engine::direct_steer::read_worker_digest(
                w,
                |l| l.code(),
                |l| l.recv(),
            )?;
            worker.state = State::Idle;
            if let Err(e) = crate::engine::direct_steer::verify_worker_digest(
                worker.ds.steer().as_deref(),
                worker_digest,
            ) {
                return Ok(Err(e));
            }
            Ok(Ok(()))
        }
        ERROR => {
            let why = w.reason()?;
            worker.state = State::Closing;
            Ok(Err(why))
        }
        _ => Err(bad("Direct worker missing readiness")),
    }
}

impl Worker {
    fn total(&self) -> Result<u64, String> {
        self.ledger
            .iter()
            .try_fold(0_u64, |n, v| n.checked_add(*v))
            .ok_or_else(|| "Direct worker ledger overflow".to_string())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Idle,
    Busy,
    Closing,
}
struct Worker {
    ds: dspine::Client,
    link: Link,
    child: direct_left::Launched,
    state: State,
    spec: ModelSpec,
    ledger: [u64; 5],
    teardown: Teardown,
    live: LiveReporter,
    repeats: Repeats,
    /// It meets the workers of the alias's other cards to read prompts.
    together: bool,
    /// The copy of the profile it was started on, which goes when the worker has ended.
    _wide: Option<super::shared::nic_profile::Wide>,
}

impl Drop for Worker {
    // TODO(proof #1217): A failed exchange, missing close receipt
    // or abnormal process exit quarantines this server's card before reuse.
    // Never return the grant while the process can still touch the device.
    fn drop(&mut self) {
        crate::media::native::loan::withdraw(self.child.id());
        // (the last word is a part of the close)
        let _closing = direct_left::closes_now();
        let requested = match self.state {
            State::Idle => self.link.respond(CLOSE).is_ok(),
            State::Closing => true,
            State::Busy => false,
        };
        let asked = Instant::now();
        let quiet = requested && self.link.last_word(&mut self.child, asked).is_ok_and(|c| c == CLOSED);
        self.link.shutdown();
        let left = direct_left::wait(&mut self.child, asked);
        let closed = if !quiet || left.is_err() {
            Some(format!("Direct worker teardown unconfirmed (receipt={quiet}, {})", left.err().unwrap_or_default()))
        } else {
            self.repeats.closed()
        };
        if let Some(why) = closed {
            keep_closed(&self.teardown, why);
        }
    }
}

impl GenEngine for Worker {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn max_ctx(&self) -> u64 {
        self.ds.max_ctx
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }
    fn reads_together(&self) -> Option<usize> {
        self.together.then_some(crate::engine::multi_card::relay::LEAST)
    }
    fn is_embedding(&self) -> bool {
        self.ds.embeds
    }
    fn embed_batch(&mut self, inputs: &[Vec<i32>], opts: &EmbedOpts, cancel: Option<&AtomicBool>) -> Result<EmbedReport, String> {
        if !self.is_embedding() {
            return Err("model does not support embeddings".into());
        }
        if self.state == State::Idle {
            if let Err(e) = self.link.check_peer() {
                self.state = State::Busy;
                let msg = format!("Direct worker link: {e}");
                self.repeats.ended(&msg);
                return Err(msg);
            }
        }
        crate::engine::embed::check_inputs(inputs, opts, self.spec.vocab, self.spec.hidden, self.max_ctx())?;
        if inputs.is_empty() {
            return Ok(EmbedReport::default());
        }
        self.embed(inputs, opts, cancel)
    }
    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.ds.prefix
    }
    fn steer_patch(&self) -> Option<std::sync::Arc<crate::steer::Steering>> {
        self.ds.steer()
    }
    fn live_profile(&self) -> Option<ProfileHandle> {
        Some(self.live.profile_handle())
    }
    fn teardown_status(&self) -> Option<Teardown> {
        Some(self.teardown.clone())
    }
    fn is_poisoned(&self) -> bool {
        self.state != State::Idle
    }
    fn spec_info(&self) -> Option<crate::engine::shared::spec::SpecInfo> {
        self.ds.spec_info()
    }
    fn vision_spec(&self) -> Option<&crate::vision::VisionSpec> {
        self.ds.vision.as_ref()
    }
    fn set_request_images(
        &mut self,
        images: Vec<crate::vision::PreparedImage>,
    ) -> Result<(), String> {
        self.ds.set_images(images)
    }
    fn set_embed_images(&mut self, images: Vec<Vec<crate::vision::PreparedImage>>) -> Result<(), String> {
        self.ds.set_text_images(images)
    }
    fn last_vision_report(&self) -> Option<crate::vision::VisionReport> {
        self.ds.last.clone()
    }
    fn generate_cancellable(
        &mut self,
        prompt: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        if self.state == State::Idle {
            if let Err(e) = self.link.check_peer() {
                self.state = State::Busy;
                let msg = format!("Direct worker link: {e}");
                self.repeats.ended(&msg);
                if let Some(t) = &params.insight {
                    t.no_readout("Direct worker failed");
                }
                return Err(msg);
            }
        }
        let done = self.ds.generate(
            &mut self.state,
            &mut self.link,
            &self.live,
            prompt,
            params,
            cancel,
            on_token,
        );
        if let (Err(why), State::Closing) = (&done, &self.state) {
            self.repeats.ended(why);
        }
        done
    }
}

/// A setting that stays behind would compare a switched-off run with itself.
#[cfg(test)]
#[test]
fn the_switch_of_the_reports_reaches_the_worker() {
    use crate::engine::direct_experts::reports::ENV;
    assert_eq!(ENV, "GAUDIUM_DIRECT_MME_REPORTS");
    // (what a server without the setting does as well)
    std::env::set_var(ENV, "1");
    assert!(command(None).unwrap().get_envs().any(|(key, value)| key == ENV && value.is_some_and(|v| v == "1")));
}

/// A worker that does not get these would not know which of several cards is its own.
#[cfg(test)]
#[test]
fn the_card_of_the_server_reaches_the_worker() {
    // (no other test reads the control node's name: it is put back at once)
    for (key, value) in [(crate::media::probe::ACCEL_INDEX_ENV, "3"), (crate::media::probe::CARD_CONTROL_ENV, "scan:/tmp/none")] {
        let before = std::env::var_os(key);
        std::env::set_var(key, value);
        let passed = command(None).unwrap().get_envs().any(|(k, v)| k == key && v.is_some_and(|v| v == value));
        match before {
            Some(v) => std::env::set_var(key, v),
            None => std::env::remove_var(key),
        }
        assert!(passed, "{key}");
    }
}

/// A PCI-selected worker (both single-lane Qwen and batch/Glimmer via `seat::program`) must drop
/// the parent's default card-selection variables so the child never resolves card A when admitted
/// on card B. Runs in an isolated subprocess so `GAUDIUM_CARDS` never leaks into concurrent tests.
#[cfg(test)]
#[test]
fn a_pci_selected_worker_drops_the_parents_default_card() {
    use crate::engine::multi_card::{pci::{CardDeviceInfo, PciAddr}, seat};
    use std::path::PathBuf;

    let vars = [
        (crate::media::probe::CARD_CONTROL_ENV, "/dev/accel/accel_controlD0"),
        (crate::media::probe::ACCEL_INDEX_ENV, "0"),
        ("GAUDIUM_CARDS", "01:00.0"),
    ];
    if std::env::var_os("TEST_WORKER_ENV_ALONE").is_none() {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.env("TEST_WORKER_ENV_ALONE", "1");
        for &(k, v) in &vars {
            cmd.env(k, v);
        }
        let out = cmd
            .args(["--exact", std::thread::current().name().unwrap()])
            .output()
            .unwrap();
        assert!(
            out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
            "{out:?}"
        );
        return;
    }

    let mut cfg = EngineConfig::new("m".into(), "k".into());
    cfg.cards = Some("02:00.0".into());
    let card_b = PciAddr::parse("02:00.0").unwrap();
    let card_b_str = card_b.canonical();
    let own = || std::env::current_exe().map_err(|e| e.to_string());
    let resolve = |requested: &[PciAddr]| -> Result<Vec<CardDeviceInfo>, String> {
        Ok(requested
            .iter()
            .map(|pci| CardDeviceInfo {
                pci: pci.clone(),
                accel_index: 1,
                module_id: Some(1),
                compute_node: PathBuf::from("/dev/accel/accel1"),
                control_node: PathBuf::from("/dev/accel/accel_controlD1"),
            })
            .collect())
    };
    let launch = Some("card-launcher --only {pci} --");
    let batch_cmd = seat::program_with(&cfg, launch, own, &resolve).unwrap();
    let single_cmd = settings_for(
        seat::program_with(&cfg, launch, own, &resolve).unwrap(),
        None,
        cfg.cards.is_some(),
    );

    for (label, cmd, cleared_env) in [
        ("batch/glimmer seat::program", &batch_cmd, false),
        ("single-lane direct_worker", &single_cmd, true),
    ] {
        let args: Vec<String> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(args.iter().any(|a| a == &card_b_str), "{label}: expected {card_b_str} in {args:?}");
        for &(key, _) in &vars {
            let entry = cmd.get_envs().find(|(k, _)| *k == key);
            if cleared_env {
                // After `env_clear()`, `env_remove` omits the variable from `get_envs()`, so the
                // child inherits neither card A nor `GAUDIUM_CARDS`.
                assert!(
                    entry.is_none_or(|(_, v)| v.is_none()),
                    "{label}: expected {key} absent after env_clear, got {entry:?}"
                );
            } else {
                // Without `env_clear()`, `env_remove` records `(key, None)` to drop parent env.
                assert!(
                    matches!(entry, Some((_, None))),
                    "{label}: expected {key} to be explicitly removed, got {entry:?}"
                );
            }
        }
    }

    // Without --cards, single-lane worker still inherits the parent's default card.
    let default_cmd = settings_for(Command::new("/proc/self/exe"), None, false);
    assert!(default_cmd.get_envs().any(|(k, v)| k == crate::media::probe::CARD_CONTROL_ENV && v == Some(std::ffi::OsStr::new("/dev/accel/accel_controlD0"))));
    assert!(default_cmd.get_envs().any(|(k, v)| k == crate::media::probe::ACCEL_INDEX_ENV && v == Some(std::ffi::OsStr::new("0"))));
}
