//! One fresh SCAL process for the lifetime of a selected resident alias.
//! The parent owns HTTP, queue admission, tokenization and constrained sampling.
//! A private socket carries token IDs, prefill progress and requested readouts.
//! DSpine workers can sample ordinary requests on the device.
//! Wave never sees the child's image overrides. The worker cannot open HTTP.
mod delivery;
mod dspine;
mod embed;
mod fusion;
pub(super) use crate::vision::preprocess::checked_direct_image as checked_image;
mod link;
pub(crate) use dspine::{preflight_dspine, start_dspine};
mod owner;
use super::{decode, Options};
use crate::engine::insight::direct::link::Ask;
use crate::{
    engine::{
        qwen3::prefix_cache::PrefixStats,
        qwen4::{pick::Picker, record_pick},
        EmbedOpts, EmbedReport, EngineConfig, GenEngine, GenParams, GenReport,
    },
    live_report::{LiveReporter, ProfileHandle},
    model_spec::ModelSpec,
    nic::insight::InsightTap,
};
use link::*;
use std::{
    fs::File,
    io::{self, Read, Seek},
    os::{
        fd::{AsFd, OwnedFd},
        unix::net::UnixStream,
    },
    path::Path,
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

pub(crate) use owner::{PickReply, Remote};
pub use owner::{serve_dspine_worker, serve_worker};
type Teardown = Arc<Mutex<Option<String>>>;
const VERSION: u64 = u64::from_le_bytes(*b"G4OWNERI");
const H6: &str = "/proc/self/fd/1";

fn command(profile: Option<&Path>) -> Command {
    // Executing this inode keeps both ends on the same protocol version.
    // Only explicit child settings and loader/runtime prerequisites cross.
    let mut command = Command::new("/proc/self/exe");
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
        "GAUDI_LIVE",
        "GAUDI_LIVE_DIR",
        "GAUDI_LIVE_TAG",
        // Step breakdown of the Direct engines (off by default).
        crate::engine::direct_load::packing::ENV,
        "GAUDIUM_DIRECT_STEP_PROF",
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
        // Identity seeds of the Qwen3 Direct series rounds (default on; 0 restores the TPC additions).
        "GAUDIUM_DIRECT_SEED_ROUNDS",
        // Half-row delta products of the seeded recurrence (default on; 0 reduces all rows).
        "GAUDIUM_DIRECT_SEED_HALF",
        // Per-key-head K·Kᵀ and Q·Kᵀ of the seeded recurrence (default on; 0 restores value-head products).
        "GAUDIUM_DIRECT_KH_GRAMS",
        // Attention probabilities of the 512-row pipeline in SRAM (default on; 0 keeps them in HBM).
        "GAUDIUM_DIRECT_SRAM_PROB",
        // Attention scores in those SRAM slots, in halves of three query heads (default on; 0 opts out).
        "GAUDIUM_DIRECT_SRAM_SCORES",
        // Retained FP8 copy of the attention V cache for 512-row tiles (default on; 0 converts per program).
        "GAUDIUM_DIRECT_FP8_VALUES",
        // Each 512-row tile converts only its own rows of that copy (default on; 0 converts its whole page).
        "GAUDIUM_DIRECT_VALUE_ROWS",
        // Sync counters read after each program: only the signaled ones, all eight every N (default 64; 0 = all).
        "GAUDIUM_DIRECT_SOB_AUDIT",
        // Drafter contexts of prompt tiles whose ring rows the prompt overwrites are skipped (default on; 0 runs all).
        "GAUDIUM_DIRECT_DRAFT_SKIP",
        // Paired 512-row tiles carry each attention layer's query and fold in their own sections (default on).
        "GAUDIUM_DIRECT_TALL_GLUE",
        // Their attention prep scales the queries into the attention workspace itself (default on; 0 runs a separate pass).
        "GAUDIUM_DIRECT_QUERY_FUSE",
        // The split 512-row attention pipeline stores compact softmax statistics (default on; 0 keeps one vector per row).
        "GAUDIUM_DIRECT_CSTAT",
        // Paired 512-row tiles write their page cursors on the card (default on; 0 uploads them).
        "GAUDIUM_DIRECT_DEVICE_CURSORS",
        // A paired 512-row tile near the start of its last page attends to that page's visible keys only (default on; 0 runs the full page).
        "GAUDIUM_DIRECT_DIAGONAL",
        // Each 512-row attention group job starts with scores the previous job computed (default on).
        "GAUDIUM_DIRECT_QK_AHEAD",
        // Pass the same opt-in to the Direct verifier that built the parent plan.
        super::replay::PREFILL_COMMIT_ENV,
        // The recurrence form of wide prompt steps.
        super::wide_prompt::BLOCK_GDN_ENV,
        // The same of the models without the native recurrence on Direct Qwen3.
        crate::engine::qwen3::direct::BLOCK_GDN_ENV,
        // The positions wide prompt steps read in place.
        super::multi::in_place::ENV,
        // Unused host prompt-cache budget passed to Direct workers.
        crate::engine::qwen4::ple_storage::DIRECT_CACHE_RAM_ENV,
        crate::engine::direct_steer::VERIFY_ENV,
        crate::synapse::upload::DIRECT_ENV,
    ] {
        if let Some(value) = std::env::var_os(key) {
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
            if let Some(path) = std::env::var_os(key) {
                command.env(key, path);
            }
        }
    }
    command
}

// TODO(rusty-bends-overhaul): Verify all immutable profile inputs and
// the same H6 object that the child will inherit, before a card open.
fn coefficients(path: &Path) -> Result<File, String> {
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
    super::nic_profile::check_reports(profile).map_err(|e| e.to_string())?;
    // SDK preflight loads SCAL libraries. Keep even this check out of Wave.
    let status = command(Some(profile))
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
// TODO(rusty-bends-overhaul): lanes without a profile are served only if their worker's own offline
// check of the firmware passes.
pub(crate) fn preflight_lanes() -> Result<(), String> {
    let run = Command::new("/proc/self/exe")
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
    let why = said.lines().rev().find_map(|l| l.strip_prefix("NIC PROFILE FAIL: "));
    Err(why.unwrap_or("several Qwen4 lanes need --q4-direct-nic <profile directory>: the check of the inherited firmware failed").into())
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
    let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
    if !crate::engine::mme_moe::v2_model(&spec) {
        return Err("Direct worker requires a Qwen4-35B-A3B model".into());
    }
    decode::resolve_formats(cfg, &mut spec)?;
    crate::engine::qwen4_ple::plan_direct_ple_dir(
        &cfg.model_dir,
        cfg.ple_tier,
        crate::engine::qwen4::ple_storage::direct_prefix_reserve(cfg),
    )?;
    // Decide in the parent so per-alias declines appear in /props. Only
    // the features selected for this model may be configured in the child.
    let plan = DirectPlan::new(
        crate::engine::qwen4::insight::tap_model(&spec),
        cfg.max_ctx,
        1,
        cfg.probes_file.as_deref(),
    )?;
    if plan.is_some() && profile.is_none() {
        return Err("Direct NIC observations require --q4-direct-nic".into());
    }
    // (the kept positions are decided here, once, and the worker plans them as told)
    let (cfg, (draft, mem_report)): (_, (_, MemReport)) = Options::TOKEN.kept_plan(&spec, cfg, profile.is_some())?;
    let cfg = &cfg;
    let client = dspine::Client::qwen4(cfg, draft)?;
    let ask = Ask::selected(plan.as_ref(), cfg.probes_file.as_deref()).map_err(|e| e.to_string())?;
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
    let mut cmd = command(profile);
    if q3 && profile.is_none() {
        if spec.is_moe() {
            crate::engine::direct_owner::routed_environment(&mut cmd)?;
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
        failed: None,
        failing: failing(&cfg.model_dir),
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
// TODO(rusty-bends-overhaul): a complete `READY` frame sets `State::Idle` before digest check so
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
    child: Child,
    state: State,
    spec: ModelSpec,
    ledger: [u64; 5],
    teardown: Teardown,
    live: LiveReporter,
    /// What ended the worker, where a request did.
    failed: Option<String>,
    failing: Failing,
}

/// Of a model: whether a request ended its last worker, with no whole reply since. A worker that
/// closed cleanly lets the next request load the model again, but not over and over for an error
/// that stays.
type Failing = Arc<Mutex<bool>>;

fn failing(model: &Path) -> Failing {
    static ALL: Mutex<std::collections::BTreeMap<std::path::PathBuf, Failing>> = Mutex::new(std::collections::BTreeMap::new());
    ALL.lock().unwrap_or_else(|p| p.into_inner()).entry(model.to_path_buf()).or_default().clone()
}

/// Notes that a request ended a worker that closed cleanly. The second in a row keeps the card closed.
// TODO(rusty-bends-overhaul): between two loads that follow a failed request lies a whole reply.
fn ended_by(why: &str, failing: &Failing) -> Option<String> {
    let again = std::mem::replace(&mut *failing.lock().unwrap_or_else(|p| p.into_inner()), true);
    again.then(|| {
        let closed = format!("a second request in a row ended the model ({why}), with no whole reply in between: it is not loaded again");
        eprintln!("[gaudium] Direct worker: {closed}");
        closed
    })
}

impl Drop for Worker {
    // TODO(rusty-bends-overhaul): A failed exchange, missing close receipt
    // or abnormal process exit quarantines this server's card before reuse.
    // Never return the grant while the process can still touch the device.
    fn drop(&mut self) {
        crate::media::native::loan::withdraw(self.child.id());
        let requested = match self.state {
            State::Idle => self.link.respond(CLOSE).is_ok(),
            State::Closing => true,
            State::Busy => false,
        };
        let quiet = requested && self.link.code().is_ok_and(|c| c == CLOSED);
        self.link.shutdown();
        let result = self.child.wait();
        let closed = if !quiet || !result.as_ref().is_ok_and(|s| s.success()) {
            Some(format!("Direct worker teardown unconfirmed (receipt={quiet}, exit={result:?})"))
        } else {
            self.failed.take().and_then(|why| ended_by(&why, &self.failing))
        };
        if closed.is_some() {
            *self.teardown.lock().unwrap_or_else(|p| p.into_inner()) = closed;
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
    fn is_embedding(&self) -> bool {
        self.ds.embeds
    }
    fn embed_batch(&mut self, inputs: &[Vec<i32>], opts: &EmbedOpts, cancel: Option<&AtomicBool>) -> Result<EmbedReport, String> {
        if !self.is_embedding() {
            return Err("model does not support embeddings".into());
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
    fn spec_info(&self) -> Option<crate::engine::qwen3::spec::readout::SpecInfo> {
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
        let done = self.ds.generate(
            &mut self.state,
            &mut self.link,
            &self.live,
            prompt,
            params,
            cancel,
            on_token,
        );
        match &done {
            Ok(r) if !r.stopped_by_cancel => *self.failing.lock().unwrap_or_else(|p| p.into_inner()) = false,
            Err(why) if self.state == State::Closing => self.failed = Some(why.clone()),
            _ => {}
        }
        done
    }
}
