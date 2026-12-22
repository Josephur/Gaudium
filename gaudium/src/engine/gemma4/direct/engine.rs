//! Gemma 4 on Direct-SCAL as a [`GenEngine`]: one owner thread holds the card's grant and the
//! session for the life of the load. A device or teardown failure retires the engine.
use super::plan::{check_context, dims};
use super::runtime::{plan_for, Resident};
use crate::engine::direct_owner::Owner;
use crate::engine::gemma4::G4Dims;
use crate::engine::mem_report::MemReport;
use crate::engine::{EngineConfig, GenEngine, GenParams, GenReport};
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::sampler::sample_row;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, SyncSender},
    Arc, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

type Reply<T> = std::result::Result<T, String>;
type Teardown = Arc<Mutex<Option<String>>>;

/// A load this backend runs, decided before the card is asked for.
#[derive(Clone)]
pub(crate) struct Admitted {
    pub(crate) spec: ModelSpec,
    pub(crate) d: G4Dims,
    pub(crate) ctx: u32,
    pub(crate) eos: Vec<i32>,
    pub(crate) report: MemReport,
    pub(crate) total: u64,
}

// TODO(rusty-bends-overhaul): an admitted load is one lane of BF16 weights, K/V and readout, no
// drafter, images, calibration, steering or patches, at a context the model and the card hold.
/// Refuses what this backend does not run yet, with the reason, before the card is asked for.
pub(crate) fn admit(cfg: &EngineConfig, card: Option<u64>) -> Reply<Admitted> {
    let spec = crate::engine::model_spec(&cfg.model_dir)?;
    if !matches!(spec.family, ModelFamily::Gemma4) {
        return Err("Gemma 4 Direct needs a Gemma 4 text checkpoint".into());
    }
    let d = dims(&spec)?;
    if d.ple > 0 || d.first_shared < d.n_layers {
        return Err("Gemma 4 Direct does not run per-layer inputs or shared-key layers yet (the E sizes)".into());
    }
    if cfg.precision.dense_fp8(spec.fp8_quantized) != Some(false) || d.fp8 {
        return Err("Gemma 4 Direct runs BF16 weights; FP8 comes in a later step".into());
    }
    if cfg.lanes != 1 {
        return Err(format!("Gemma 4 Direct runs one lane, not {}", cfg.lanes));
    }
    if cfg.spec.is_some() {
        return Err("Gemma 4 Direct runs K=0; the assistant and DFlash2 drafters come in a later step".into());
    }
    if !matches!(cfg.kv_dtype, crate::verified::KvDtype::KvBf16) || !matches!(cfg.lm_head, crate::engine::lm_head::LmHeadPrecision::Bf16) {
        return Err("Gemma 4 Direct keeps K/V and the readout in BF16".into());
    }
    if cfg.vision_max_patches > 0 {
        return Err("Gemma 4 Direct does not encode images yet".into());
    }
    if cfg.fp8_calibrate || cfg.kv_calibrate || cfg.weight_patch.is_some() || !cfg.live_patches.is_empty() || cfg.steer_file.is_some() || cfg.probes_file.is_some() {
        return Err("Gemma 4 Direct has no calibration, weight patches, steering or probes yet".into());
    }
    crate::nic::options::untapped_reason("Gemma 4 Direct", "radar, observatory and mind reader come in a later step of this backend")?;
    if cfg.prefix_slots > 1 {
        return Err("Gemma 4 Direct keeps no prompt prefix yet".into());
    }
    let (max_pos, gen_eos) = crate::engine::gemma4::read_model_limits(cfg);
    let limit = Some(max_pos).filter(|&n| n > 0).or_else(|| crate::engine::model_max_positions(&cfg.model_dir));
    let limit = limit.ok_or("Gemma 4 Direct needs the checkpoint's max_position_embeddings")?;
    let ctx = check_context(cfg.max_ctx, limit)?;
    let (_, report, total) = plan_for(&d, ctx, card)?;
    let mut eos = spec.eos_token_ids.clone();
    for id in gen_eos {
        if !eos.contains(&id) {
            eos.push(id);
        }
    }
    Ok(Admitted { spec, d, ctx, eos, report, total })
}

/// The HBM a load of `cfg` reserves: the plan the owner allocates.
pub fn serving_bytes(cfg: &EngineConfig) -> Reply<u64> {
    Ok(admit(cfg, None)?.total)
}

enum Event {
    Token(i32),
    Done(Box<GenReport>),
}

struct Request {
    prompt: Vec<u32>,
    params: GenParams,
    max_new: usize,
    stop: Arc<AtomicBool>,
    reply: SyncSender<Reply<Event>>,
}

struct Load {
    cfg: EngineConfig,
    h6: std::path::PathBuf,
    adm: Admitted,
    teardown: Teardown,
}

struct Engine {
    spec: ModelSpec,
    ctx: u64,
    ledger: [u64; 5],
    tx: Option<SyncSender<Request>>,
    owner: Option<JoinHandle<Reply<()>>>,
    teardown: Teardown,
}

fn record_failure(teardown: &Teardown, why: &str) {
    let mut slot = teardown.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        *slot = Some(why.to_string());
    }
}

/// Opens a Gemma 4 load on Direct-SCAL with the H6 tables at `h6`.
pub fn load(cfg: &EngineConfig, h6: &std::path::Path) -> Reply<Box<dyn GenEngine>> {
    let card = crate::media::probe::probe_hw_media().map(|p| p.dram_size_bytes).filter(|&b| b > 0);
    let adm = admit(cfg, card)?;
    let teardown = cfg.teardown_err.clone().unwrap_or_default();
    let spec = adm.spec.clone();
    let ctx = u64::from(adm.ctx);
    let load = Load { cfg: cfg.clone(), h6: h6.to_owned(), adm, teardown: teardown.clone() };
    crate::signals::register_direct()?;
    let (tx, rx) = mpsc::sync_channel(0);
    let (init, started) = mpsc::sync_channel(1);
    let owner = thread::Builder::new()
        .name("gemma4-direct".into())
        .spawn(move || owner_loop(load, init, rx))
        .map_err(|e| e.to_string())?;
    let Ok(ledger) = started.recv() else {
        drop(tx);
        return Err(match owner.join() {
            Ok(Err(e)) => e,
            Ok(Ok(())) => "Gemma 4 Direct owner exited before loading".into(),
            Err(_) => {
                record_failure(&teardown, "Gemma 4 Direct owner panicked at load");
                "Gemma 4 Direct owner panicked at load".into()
            }
        });
    };
    Ok(Box::new(Engine { spec, ctx, ledger, tx: Some(tx), owner: Some(owner), teardown }))
}

fn owner_loop(load: Load, init: SyncSender<[u64; 5]>, rx: Receiver<Request>) -> Reply<()> {
    let cfg = &load.cfg;
    let owner = Owner::open(&cfg.model_dir, 1, &load.adm.report, None)?;
    let opened = Resident::open(&load.adm.spec, &load.adm.d, &cfg.model_dir, &cfg.kernels_dir, &load.h6, load.adm.ctx, &owner.live, &owner.lease);
    let mut resident = match opened {
        Ok(r) => r,
        Err(e) => {
            owner.live.set_phase("idle", "Gemma 4 Direct load failed");
            return Err(format!("Gemma 4 Direct load: {e}"));
        }
    };
    // The layout the session built is the one the parent admitted, byte for byte.
    let actual = super::runtime::report(&resident.layout);
    let mem_report = match actual {
        Ok((r, total)) if r.matches_plan(load.adm.total) && total == load.adm.total && r.totals() == owner.ledger => r,
        _ => {
            let _ = resident.close();
            owner.live.set_phase("idle", "Gemma 4 Direct load failed");
            return Err("Gemma 4 Direct memory plan changed during loading".into());
        }
    };
    mem_report.log_plan();
    mem_report.publish_live(&owner.live);
    owner.live.set_phase("idle", "ready");
    if init.send(owner.ledger).is_err() {
        return resident.close().map_err(|e| e.to_string());
    }
    while let Ok(req) = rx.recv() {
        if let Err(e) = owner.lease.before_program() {
            let _ = req.reply.send(Err(e.to_string()));
            break;
        }
        match serve(&mut resident, &req, &owner, &load.adm.eos) {
            Ok(report) => {
                owner.live.end_request_with(if report.stopped_by_cancel { "cancelled" } else { "done" });
                let _ = req.reply.send(Ok(Event::Done(Box::new(report))));
            }
            Err(e) => {
                owner.live.end_request_with("error");
                record_failure(&load.teardown, &e);
                let _ = req.reply.send(Err(e));
                break;
            }
        }
        owner.live.set_phase("idle", "ready");
    }
    let closed = resident.close().map_err(|e| format!("close Gemma 4 Direct: {e}"));
    owner.live.set_phase("idle", "closed");
    closed
}

/// The next token from the last readout: the card's argmax, or a draw from its logits at the
/// row's input position (written back for the next step).
fn pick(r: &mut Resident, p: &GenParams, at: u32) -> Reply<u32> {
    if p.temperature <= 0.0 {
        return r.token().map_err(|e| format!("readout: {e}"));
    }
    let raw = r.logits().map_err(|e| format!("logits: {e}"))?;
    let row: Vec<u16> = raw.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect();
    if row.iter().any(|x| x & 0x7f80 == 0x7f80) {
        return Err(format!("non-finite Gemma 4 Direct logits at position {at}"));
    }
    let dev = crate::engine::gemma4::draw_params(p, row.len() as u64);
    let tok = sample_row(&row, &dev, 0, at, true).token as u32;
    r.set_token(tok).map_err(|e| format!("write token: {e}"))?;
    Ok(tok)
}

/// One request. An error is a device failure and retires the engine.
fn serve(r: &mut Resident, req: &Request, owner: &Owner, eos: &[i32]) -> Reply<GenReport> {
    let (p, live, lease) = (&req.params, &owner.live, &owner.lease);
    let n = req.prompt.len();
    live.begin_request(n as u64, "Gemma 4 Direct-SCAL", "K=0");
    let t0 = Instant::now();
    let pf = r.prefill(&req.prompt, lease, |done| live.prefill_progress(done)).map_err(|e| format!("prompt: {e}"))?;
    let mut tok = pick(r, p, n as u32 - 1)?;
    let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
    let stop = |t: u32| p.stop_on_eos && (eos.contains(&(t as i32)) || p.extra_eos_ids.contains(&(t as i32)));
    let mut out = Vec::with_capacity(req.max_new);
    let (mut pos, mut steps) = (n as u32, 0u64);
    let (mut eos_hit, mut cancelled) = (false, false);
    let t1 = Instant::now();
    loop {
        out.push(tok as i32);
        if out.len() == 1 {
            live.first_token(Some(ttft_ms), 1);
        } else {
            live.step(1, 0, 0);
        }
        if req.reply.send(Ok(Event::Token(tok as i32))).is_err() {
            cancelled = true;
            break;
        }
        if stop(tok) {
            eos_hit = true;
            break;
        }
        if out.len() >= req.max_new {
            break;
        }
        if req.stop.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        r.step(pos, lease).map_err(|e| format!("decode position {pos}: {e}"))?;
        steps += 1;
        tok = pick(r, p, pos)?;
        pos += 1;
    }
    let decode_ms = t1.elapsed().as_secs_f64() * 1e3;
    Ok(GenReport {
        prompt_tokens: n,
        generated_tokens: out,
        ttft_ms,
        prefill_tok_s: n as f64 / (pf.ms / 1e3).max(1e-9),
        decode_ms,
        decode_tok_s: if steps > 0 { steps as f64 / (decode_ms / 1e3) } else { 0.0 },
        ms_per_step: if steps > 0 { decode_ms / steps as f64 } else { 0.0 },
        stopped_by_eos: eos_hit,
        stopped_by_cancel: cancelled,
        launches: steps,
        tokens_per_launch: if steps > 0 { 1.0 } else { 0.0 },
        method: "k0".into(),
        ..GenReport::default()
    })
}

/// Refuses request fields this backend does not honour, never dropping one silently.
// TODO(rusty-bends-overhaul): an accepted request's every field is honoured by the K=0 loop.
fn check_request(spec: &ModelSpec, ctx: u64, prompt: &[i32], p: &GenParams) -> Reply<usize> {
    if prompt.is_empty() || prompt.iter().any(|&t| t < 0 || t as u64 >= spec.vocab) {
        return Err("Gemma 4 Direct needs a nonempty prompt of in-vocabulary token ids".into());
    }
    crate::engine::qwen4::direct::validate_sampler(p)?;
    if p.force_tokens.is_some() || p.penalties.active() || p.grammar.is_some() || p.logprobs.is_some() || p.steer.is_some() || p.insight.is_some() || p.sample_check || p.dfusion.is_some() {
        return Err("Gemma 4 Direct does not yet honour forced tokens, penalties, grammars, logprobs, steering, taps or sampling checks".into());
    }
    if p.spec_k.or(p.force_draft_k).is_some_and(|k| k != 0) {
        return Err("Gemma 4 Direct runs K=0".into());
    }
    let budget = crate::core::budget::SequenceBudget::admit(prompt.len() as u64, Some(p.max_new), ctx)
        .map_err(|e| format!("Gemma 4 Direct sequence budget: {e:?}"))?;
    Ok(budget.max_new() as usize)
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.owner.take() {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => eprintln!("[gaudium] Gemma 4 Direct: {e}"),
                Err(_) => record_failure(&self.teardown, "Gemma 4 Direct owner panicked"),
            }
        }
    }
}

impl GenEngine for Engine {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn max_ctx(&self) -> u64 {
        self.ctx
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }
    fn is_poisoned(&self) -> bool {
        self.tx.is_none()
    }
    fn teardown_status(&self) -> Option<Teardown> {
        Some(self.teardown.clone())
    }
    fn generate_cancellable(&mut self, prompt: &[i32], p: &GenParams, cancel: Option<&AtomicBool>, on_token: &mut dyn FnMut(i32)) -> Reply<GenReport> {
        let max_new = check_request(&self.spec, self.ctx, prompt, p)?;
        let stopped = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
        let stop = Arc::new(AtomicBool::new(stopped()));
        let (reply, events) = mpsc::sync_channel(1);
        let request = Request { prompt: prompt.iter().map(|&t| t as u32).collect(), params: p.clone(), max_new, stop: stop.clone(), reply };
        if self.tx.as_ref().ok_or("closed Gemma 4 Direct owner")?.send(request).is_err() {
            self.tx.take();
            return Err("Gemma 4 Direct owner unavailable".into());
        }
        loop {
            if stopped() {
                stop.store(true, Ordering::Relaxed);
            }
            match events.recv_timeout(Duration::from_millis(10)) {
                Ok(Ok(Event::Token(id))) => on_token(id),
                Ok(Ok(Event::Done(report))) => return Ok(*report),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Ok(Err(e)) => {
                    self.tx.take();
                    return Err(e);
                }
                Err(_) => {
                    self.tx.take();
                    return Err("Gemma 4 Direct owner exited during generation".into());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_with_fields_the_loop_does_not_honour_are_refused() {
        let spec = crate::engine::gemma4::tests::b12();
        let ok = GenParams { max_new: 4, ..GenParams::default() };
        assert_eq!(check_request(&spec, 4096, &[2, 3], &ok).unwrap(), 4);
        assert!(check_request(&spec, 4096, &[], &ok).is_err());
        assert!(check_request(&spec, 4096, &[spec.vocab as i32], &ok).is_err());
        let forced = GenParams { force_tokens: Some(vec![1]), ..ok.clone() };
        assert!(check_request(&spec, 4096, &[2], &forced).is_err());
        let drafted = GenParams { spec_k: Some(3), ..ok.clone() };
        assert!(check_request(&spec, 4096, &[2], &drafted).is_err());
        let long = GenParams { max_new: 4096, ..ok };
        // A reply longer than the room left is clamped by the shared sequence budget.
        let n = check_request(&spec, 4096, &[2], &long).unwrap();
        assert!(n > 0 && n < 4095, "{n}");
    }
}
