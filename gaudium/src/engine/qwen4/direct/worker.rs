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
        qwen4::{pick::Picker, readout, record_pick},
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
        // The positions wide prompt steps read in place.
        super::multi::in_place::ENV,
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

pub(crate) fn start(
    cfg: &EngineConfig,
    h6: &Path,
    profile: Option<&Path>,
    lease: Option<(&str, &Path)>,
) -> Result<Box<dyn GenEngine>, String> {
    use crate::engine::{insight::direct::DirectPlan, mem_report::MemReport};
    let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
    if !crate::engine::mme_moe::v2_model(&spec) || spec.fp8_quantized {
        return Err("Direct worker requires a BF16 Qwen4-35B-A3B model".into());
    }
    spec.moe_routed = true;
    decode::resolve_formats(cfg, &mut spec)?;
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
    let options = Options::TOKEN;
    // (a served load has no diagnostic option)
    let one_row = options.one_row(cfg, None);
    // (the kept positions are decided here, once, and the worker plans them as told)
    let cfg = &options.kept_config(&spec, cfg, profile.is_some())?;
    let park = options.park_plan(&spec, cfg, profile.is_some())?;
    let (mem_report, client): (MemReport, Option<dspine::Client>) = match one_row {
        None => {
            let (draft, report, _) = decode::verifier_plan(options, cfg, &spec, plan.as_ref())?;
            (report, Some(dspine::Client::qwen4(cfg, draft)?))
        }
        Some(_) => (options.serving_plan(&spec, decode::prefix_slots(cfg), park, plan.as_ref())?, None),
    };
    let ask = Ask::selected(plan.as_ref(), cfg.probes_file.as_deref()).map_err(|e| e.to_string())?;
    let told = park.map_or((0, 0), |p| (p.slots, p.slot_rows()));
    let worker = spawn(cfg, spec, h6, profile, lease, ask, client, told)?;
    let total = worker.total()?;
    if mem_report.totals() != worker.ledger || !mem_report.matches_plan(total) {
        return Err("Direct worker memory plan changed after preflight".into());
    }
    mem_report.log_plan();
    decode::note_engine(one_row, &mem_report);
    mem_report.publish_live(&worker.live);
    Ok(Box::new(worker))
}

/// `park`: the prefix parking a T=1 worker plans, `(parking slots, rows per slot)`.
#[allow(clippy::too_many_arguments)]
fn spawn(
    cfg: &EngineConfig,
    spec: ModelSpec,
    h6: &Path,
    profile: Option<&Path>,
    lease: Option<(&str, &Path)>,
    taps: Ask,
    ds: Option<dspine::Client>,
    park: (u64, u64),
) -> Result<Worker, String> {
    let q3 = ds.as_ref().is_some_and(|c| c.kind == dspine::Kind::DSpine);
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
        crate::engine::direct_owner::stock_environment(&mut cmd)?;
    }
    cmd.arg(entry)
        .stdin(Stdio::from(OwnedFd::from(socket)))
        .stdout(Stdio::from(coefficients(h6)?));
    crate::engine::direct_owner::configure(&mut cmd, lease)?;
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
        prefix: None,
        state: State::Busy,
    };
    let w = &mut worker.link;
    let init = (|| -> io::Result<Result<(), String>> {
        w.path(&cfg.model_dir)?;
        w.path(&cfg.kernels_dir)?;
        w.tag(profile.is_some() as u8)?;
        if let Some(path) = profile { w.path(path)?; }
        w.tag(cfg.verbose as u8)?;
        w.ask(&taps)?;
        if !q3 {
            w.tag(worker.ds.is_some() as u8)?;
        }
        if let Some(ds) = worker.ds.as_ref() {
            ds.open(w, cfg)?
        } else {
            w.send(decode::prefix_slots(cfg))?;
            w.send(park.0)?;
            w.send(park.1)?;
        }
        w.flush()?;
        crate::engine::direct_owner::await_start(&mut worker.child, w.socket(), &cfg.load_stop);
        match w.code()? {
            READY => {
                for n in &mut worker.ledger {
                    *n = w.recv()?;
                }
                if w.recv()? != VERSION {
                    return Err(bad("incompatible worker"));
                }
                worker.state = State::Idle;
                Ok(Ok(()))
            }
            ERROR => {
                let why = w.reason()?;
                worker.state = State::Closing;
                Ok(Err(why))
            }
            _ => Err(bad("Direct worker missing readiness")),
        }
    })();
    init.map_err(|e| format!("start Direct worker: {e}"))??;
    if cfg.load_stop.asked() {
        // Ready in the moment it was asked to stop: the worker is closed as it drops.
        return Err(crate::engine::direct_load::STOPPED.into());
    }
    Ok(worker)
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
    ds: Option<dspine::Client>,
    /// Prompt reuse counters after the last request.
    prefix: Option<PrefixStats>,
    link: Link,
    child: Child,
    state: State,
    spec: ModelSpec,
    ledger: [u64; 5],
    teardown: Teardown,
    live: LiveReporter,
}

impl Drop for Worker {
    // TODO(rusty-bends-overhaul): A failed exchange, missing close receipt
    // or abnormal process exit quarantines this server's card before reuse.
    // Never return the grant while the process can still touch the device.
    fn drop(&mut self) {
        let requested = match self.state {
            State::Idle => self.link.respond(CLOSE).is_ok(),
            State::Closing => true,
            State::Busy => false,
        };
        let quiet = requested && self.link.code().is_ok_and(|c| c == CLOSED);
        self.link.shutdown();
        let result = self.child.wait();
        if !quiet || !result.as_ref().is_ok_and(|s| s.success()) {
            *self.teardown.lock().unwrap_or_else(|p| p.into_inner()) = Some(format!(
                "Direct worker teardown unconfirmed (receipt={quiet}, exit={result:?})"
            ));
        }
    }
}

impl GenEngine for Worker {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn max_ctx(&self) -> u64 {
        self.ds
            .as_ref()
            .map_or(super::super::KV_CHUNK, |client| client.max_ctx)
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }
    fn is_embedding(&self) -> bool {
        self.ds.as_ref().is_some_and(|client| client.embeds)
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
        self.ds.as_ref().map_or(self.prefix, |client| client.prefix)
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
        self.ds.as_ref()?.spec_info()
    }
    fn vision_spec(&self) -> Option<&crate::vision::VisionSpec> {
        self.ds.as_ref()?.vision.as_ref()
    }
    fn set_request_images(
        &mut self,
        images: Vec<crate::vision::PreparedImage>,
    ) -> Result<(), String> {
        if let Some(ds) = self.ds.as_mut() {
            ds.set_images(images)
        } else if images.is_empty() {
            Ok(())
        } else {
            Err("Qwen4 Direct worker is text only".into())
        }
    }
    fn last_vision_report(&self) -> Option<crate::vision::VisionReport> {
        self.ds.as_ref()?.last.clone()
    }
    fn generate_cancellable(
        &mut self,
        prompt: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        if let Some(ds) = self.ds.as_mut() {
            return ds.generate(
                &mut self.state,
                &mut self.link,
                &self.live,
                prompt,
                params,
                cancel,
                on_token,
            );
        }
        decode::step::admit(prompt, params)?;
        if self.state != State::Idle {
            return Err("Direct worker retired".into());
        }
        self.state = State::Busy;
        self.live
            .begin_request(prompt.len() as u64, "Qwen4 Direct-SCAL", "K=0");
        let result = self.exchange(prompt, params, cancel, on_token);
        self.live.end_request_with(match &result {
            Ok(Ok(r)) if r.stopped_by_cancel => "cancelled",
            Ok(Ok(_)) => "done",
            _ => "error",
        });
        if result.is_err() || self.state == State::Closing {
            if let Some(tap) = &params.insight {
                tap.no_readout("Direct worker failed");
            }
        }
        result.map_err(|e| format!("Direct worker protocol: {e}"))?
    }
}

impl Worker {
    fn exchange(
        &mut self,
        prompt: &[i32],
        p: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> io::Result<Result<GenReport, String>> {
        let cancelled = || {
            cancel.is_some_and(|f| f.load(Ordering::Relaxed)) || crate::signals::term_requested()
        };
        let reply = || if cancelled() { CANCEL } else { CONTINUE };
        let sampled = p.temperature > 0. || p.host_picked();
        let needs_row = sampled || p.logprobs.is_some() || p.force_tokens.is_some();
        let shortlist_ok = needs_row && super::shortlist::eligible(p, VOCAB as u64);
        let mut picker = Picker::begin(p, prompt.len());
        let base = p.insight.as_ref().map_or(0, InsightTap::base);
        let w = &mut self.link;
        let start = Instant::now();
        w.tag(GENERATE)?;
        w.ids(prompt)?;
        w.send(p.max_new)?;
        w.tag(p.stop_on_eos as u8)?;
        w.ids(&p.extra_eos_ids)?;
        w.tag(needs_row as u8)?;
        w.tag(shortlist_ok as u8)?;
        w.tag(p.sample_check as u8)?;
        w.tag(p.cache_prompt as u8)?;
        w.tag(p.insight.is_some() as u8)?;
        w.send(base)?;
        w.tag(cancelled() as u8)?;
        w.flush()?;
        let mut r = GenReport {
            prompt_tokens: prompt.len(),
            ..Default::default()
        };
        let mut rejection = None;
        let mut picked = None;
        let mut pending_row = None;
        loop {
            let pos = r.generated_tokens.len();
            let tag = w.response(pending_row)?;
            match tag {
                OBSERVATION => w.observation()?,
                PREFILL => {
                    let n = w.recv()?;
                    let cached = w.recv()?;
                    if n > prompt.len() as u64 || cached > n || cached > 0 && !p.cache_prompt {
                        return Err(bad("invalid prefill progress"));
                    }
                    if n == cached && n > 0 {
                        self.live.set_cached(cached);
                    }
                    self.live.prefill_progress(n);
                    w.respond(reply())?;
                }
                SHORTLIST
                    if shortlist_ok
                        && picked.is_none()
                        && rejection.is_none()
                        && pending_row.is_none() =>
                {
                    if pos as u64 >= p.max_new {
                        return Err(bad("Direct host pick beyond budget"));
                    }
                    match w.compact_reply(p, prompt.len(), pos, &mut r, &mut picker)? {
                        CompactReply::Token(id) => picked = Some(id),
                        CompactReply::NeedRow(id) => pending_row = Some(id),
                        CompactReply::Rejected(reason) => rejection = Some(reason),
                    }
                }
                ROW if needs_row && picked.is_none() && rejection.is_none() => {
                    let predicted = w.row_prediction(&mut pending_row, &mut r)?;
                    let mut row = w.recv_row()?;
                    let next = if sampled {
                        picker.pick(p, &mut row, (prompt.len() + pos - 1) as u64)
                    } else {
                        Ok(predicted)
                    };
                    match next {
                        Ok(id) => {
                            let id = record_pick(
                                p,
                                VOCAB as u64,
                                pos,
                                id,
                                Some(&row),
                                &mut r.forks,
                                false,
                            );
                            picked = Some(id);
                            w.tag(TOKEN)?;
                            w.send(id as u64)?;
                            w.flush()?;
                        }
                        Err(reason) => {
                            rejection = Some(reason);
                            w.respond(REJECTED)?;
                        }
                    }
                }
                RADAR | PROBES => {
                    let tap = p
                        .insight
                        .as_ref()
                        .ok_or_else(|| bad("unsolicited worker readout"))?;
                    tap.push(w.recv_frame(tag, base, pos)?);
                }
                TOKEN if pending_row.is_none() => {
                    let id = w.id()?;
                    if pos as u64 >= p.max_new
                        || (needs_row && picked.take() != Some(id))
                        || rejection.is_some()
                    {
                        return Err(bad("Direct worker token mismatch"));
                    }
                    if pos == 0 {
                        self.live
                            .first_token(Some(start.elapsed().as_secs_f64() * 1000.), 1);
                    } else {
                        self.live
                            .step_with(1, 0, 0, readout::step_key(1, false), || {
                                readout::step(&self.spec, super::super::KV_CHUNK, 1)
                            });
                    }
                    r.generated_tokens.push(id);
                    on_token(id);
                    w.respond(reply())?;
                }
                DONE if picked.is_none() && rejection.is_none() && pending_row.is_none() => {
                    if w.recv_ids(super::super::KV_CHUNK as usize)? != r.generated_tokens {
                        return Err(bad("Direct worker final IDs disagree"));
                    }
                    r.ttft_ms = w.real()?;
                    r.prefill_tok_s = w.real()?;
                    r.decode_ms = w.real()?;
                    r.decode_tok_s = w.real()?;
                    r.ms_per_step = w.real()?;
                    r.tokens_per_launch = w.real()?;
                    r.launches = w.recv()?;
                    r.sample_check_rows = w.recv()?;
                    r.prefix_common = w.recv()?;
                    r.reused_tokens = w.recv()?;
                    self.prefix = w.recv_prefix()?;
                    r.park = w.recv_park()?;
                    // TODO(rusty-bends-overhaul): a reply reports reuse only where it was allowed,
                    // and never more than the prefix it shares with the held prompt.
                    if r.reused_tokens > r.prefix_common
                        || r.prefix_common > prompt.len() as u64
                        || r.reused_tokens > 0 && !p.cache_prompt
                    {
                        return Err(bad("invalid Direct prefix reuse"));
                    }
                    r.stopped_by_eos = w.flag()?;
                    r.stopped_by_cancel = w.flag()?;
                    r.method = if sampled {
                        format!("K=0 BF16 Direct-SCAL host T={:.2}", p.temperature)
                    } else {
                        "K=0 BF16 Direct-SCAL greedy".into()
                    };
                    if r.launches != pos.saturating_sub(1) as u64 {
                        return Err(bad("Direct worker launch count mismatch"));
                    }
                    self.state = State::Idle;
                    return Ok(Ok(r));
                }
                REJECTED | ERROR => {
                    let why = w.reason()?;
                    self.state = if tag == REJECTED {
                        State::Idle
                    } else {
                        State::Closing
                    };
                    return Ok(Err(rejection.unwrap_or(why)));
                }
                _ => return Err(bad("unexpected Direct worker response")),
            }
        }
    }
}
