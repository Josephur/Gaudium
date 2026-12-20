//! `GenEngine` implementation for Muse Glimmer 1.5 30B Direct-SCAL (BF16, 1 lane, up to 1,048,576 ctx, greedy).
use super::{default_kernels_dir, runtime::ResidentModel, HIDDEN, INTER, MAX_CTX, N_LAYERS, VOCAB};
use super::super::vision::GlimmerVision;
use super::runtime::EmbedRows;
use crate::{
    engine::{fp8_graph::WeightPrecision, lm_head::LmHeadPrecision, EngineConfig, GenEngine, GenParams, GenReport},
    model_spec::{ModelFamily, ModelSpec},
    verified::KvDtype,
    vision::{preprocess::PreparedImage, VisionSpec},
};
use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, SyncSender},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

type Reply<T> = std::result::Result<T, String>;
type Teardown = Arc<Mutex<Option<String>>>;

/// Itemised HBM plan for the resident BF16 layout, built without a device so the
/// routed worker's parent process can check, log and publish it before the child
/// opens the card (AGENTS.md section 8). The child rebuilds the identical report
/// from its resident layout at load.
// TODO(rusty-bends-overhaul): prove plan totals equal the resident layout totals.
pub(crate) fn plan_report() -> Reply<(crate::engine::mem_report::MemReport, u64)> {
    let req = super::layout::ModelLayout::required_hbm_bytes();
    let layout = super::layout::ModelLayout::build(0x1001_6000_8000_0000, req)
        .map_err(|e| e.to_string())?;
    let mut mem_report = crate::engine::mem_report::MemReport::new();
    mem_report.add(crate::verified::HbmCat::CatWeights, "target-weights", "bf16 weights", layout.weight_bytes);
    mem_report.add(crate::verified::HbmCat::CatKv, "kv-target", "kv caches", layout.kv_bytes);
    mem_report.add(crate::verified::HbmCat::CatScratch, "direct-scratch", "activations", layout.scratch_bytes + layout.block_bytes + layout.prefill_bytes);
    let accounted = mem_report.total_bytes();
    if layout.total_bytes > accounted {
        mem_report.add(crate::verified::HbmCat::CatOther, "layout", "alignment pad", layout.total_bytes - accounted);
    }
    Ok((mem_report, layout.total_bytes))
}

struct Load {
    model_dir: PathBuf,
    kernels_dir: PathBuf,
    h6: PathBuf,
    spec: ModelSpec,
    draft_dir: Option<PathBuf>,
    teardown: Teardown,
}

enum Event {
    Token(i32),
    Done(Box<GenReport>),
    Rejected(String),
}

struct Request {
    images: Vec<PreparedImage>,
    prompt: Vec<u32>,
    max_new: usize,
    stop_on_eos: bool,
    extra_eos_ids: Vec<i32>,
    force_tokens: Option<Vec<i32>>,
    stop: Arc<AtomicBool>,
    reply: SyncSender<Reply<Event>>,
}

struct Engine {
    max_ctx: u64,
    model: ModelSpec,
    vision_spec: Option<VisionSpec>,
    pending_images: Vec<PreparedImage>,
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

pub fn descriptor(cfg: &EngineConfig) -> Reply<ModelSpec> {
    if cfg.max_ctx > u64::from(MAX_CTX)
        || cfg.lanes == 0 || cfg.lanes > 64 || (cfg.lanes > 1 && (!(512..=8_192).contains(&cfg.max_ctx) || cfg.max_ctx % 512 != 0))
        || !matches!(cfg.kv_dtype, KvDtype::KvBf16)
        || !matches!(cfg.lm_head, LmHeadPrecision::Bf16)
        || cfg.spec.is_some()
        || cfg.fp8_calibrate
        || cfg.kv_calibrate
        || cfg.weight_patch.is_some()
        || !cfg.live_patches.is_empty()
        || cfg.steer_file.is_some()
    {
        return Err(
            "Direct Muse Glimmer supports BF16, 1 lane, max_ctx <= 1048576, greedy decoding, without drafter or patches"
                .into(),
        );
    }
    let model = crate::engine::model_spec(&cfg.model_dir)?;
    if model.family != ModelFamily::MuseGlimmer
        || (
            model.hidden,
            model.n_layers,
            model.intermediate,
            model.vocab,
            model.n_kv_heads,
            model.head_dim,
        ) != (
            u64::from(HIDDEN),
            N_LAYERS as u64,
            u64::from(INTER),
            VOCAB as u64,
            2,
            128,
        )
    {
        return Err("Direct Muse Glimmer requires the Muse-Glimmer-1.5-30B BF16 checkpoint".into());
    }
    if matches!(cfg.precision, WeightPrecision::Fp8) {
        return Err("Direct Muse Glimmer currently supports BF16 weights only".into());
    }
    // NIC step taps (radar, probes, observatory) are not wired for this engine yet:
    // refuse them cleanly instead of serving silently without them.
    crate::nic::options::untapped_reason(
        "Muse Glimmer Direct",
        "its step taps are not wired yet",
    )?;
    Ok(model)
}

/// Encode a request's images and map their rows onto the prompt's pad-token runs
/// (image/video placeholders in prompt order, one run per tower input).
// TODO(rusty-bends-overhaul): prove run lengths equal each input's token count.
fn encode_request_images(
    vision: &Option<GlimmerVision>,
    images: &[PreparedImage],
    prompt: &[u32],
    spec: &ModelSpec,
) -> Reply<EmbedRows> {
    let mut out = EmbedRows { positions: Vec::new(), rows: Vec::new() };
    if images.is_empty() {
        return Ok(out);
    }
    let vision = vision
        .as_ref()
        .ok_or_else(|| "Muse Glimmer vision tower is not loaded".to_string())?;
    let mg = spec
        .muse_glimmer
        .as_ref()
        .ok_or_else(|| "Muse Glimmer spec missing".to_string())?;
    let pads = [mg.image_token_id as u32, mg.video_token_id as u32];
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < prompt.len() {
        if pads.contains(&prompt[i]) {
            let start = i;
            while i < prompt.len() && pads.contains(&prompt[i]) {
                i += 1;
            }
            runs.push((start, i - start));
        } else {
            i += 1;
        }
    }
    if runs.len() != images.len() {
        return Err(format!(
            "prompt holds {} image/video placeholder runs for {} tower inputs",
            runs.len(),
            images.len()
        ));
    }
    for (img, &(start, len)) in images.iter().zip(&runs) {
        if img.n_tokens() != len {
            return Err(format!(
                "image placeholder run of {len} tokens does not match its {} encoded tokens",
                img.n_tokens()
            ));
        }
        let rows = vision.encode(img)?;
        if rows.len() != len * HIDDEN as usize {
            return Err("vision encoder produced the wrong number of rows".into());
        }
        for r in 0..len {
            out.positions.push((start + r) as u32);
        }
        out.rows.extend_from_slice(&rows);
    }
    Ok(out)
}

fn owner_loop(load: Load, init: SyncSender<[u64; 5]>, rx: mpsc::Receiver<Request>) -> Reply<()> {
    // Report from the process that opens the card (AGENTS.md section 6).
    let live = crate::live_report::LiveReporter::for_active_device(&load.model_dir);
    let with_draft = load.draft_dir.is_some();
    live.set_phase("loading", "opening Muse Glimmer Direct");
    let mut resident = ResidentModel::open_and_load_draft(
        &load.model_dir,
        &load.kernels_dir,
        &load.h6,
        &load.spec,
        with_draft,
        &live,
    )
    .map_err(|e| format!("Muse Glimmer Direct load: {e}"))?;
    let vision = match load.spec.muse_glimmer.as_ref().and_then(|m| m.vision.as_ref()) {
        Some(_) => {
            live.set_phase("loading", "loading Muse Glimmer vision tower (host)");
            Some(GlimmerVision::load(&load.model_dir).map_err(|e| format!("Muse Glimmer vision load: {e}"))?)
        }
        None => None,
    };
    let draft_host = match &load.draft_dir {
        Some(dir) => {
            live.set_phase("loading", "uploading DFlash2 drafter weights");
            Some(
                super::spec::upload_draft_weights(&mut resident, dir)
                    .map_err(|e| format!("Muse Glimmer DFlash2 load: {e}"))?,
            )
        }
        None => None,
    };

    // Itemised HBM report from the resident layout (AGENTS.md section 8).
    let mut mem_report = crate::engine::mem_report::MemReport::new();
    mem_report.add(crate::verified::HbmCat::CatWeights, "target-weights", "bf16 weights", resident.layout.weight_bytes);
    mem_report.add(crate::verified::HbmCat::CatKv, "kv-target", "kv caches", resident.layout.kv_bytes);
    mem_report.add(crate::verified::HbmCat::CatScratch, "direct-scratch", "activations", resident.layout.scratch_bytes + resident.layout.block_bytes + resident.layout.prefill_bytes);
    if resident.layout.draft_bytes > 0 {
        mem_report.add(crate::verified::HbmCat::CatWeights, "draft-weights", "DFlash2 drafter weights, KV and scratch", resident.layout.draft_bytes);
    }
    let accounted = mem_report.total_bytes();
    if resident.layout.total_bytes > accounted {
        mem_report.add(crate::verified::HbmCat::CatOther, "layout", "alignment pad", resident.layout.total_bytes - accounted);
    }
    mem_report.matches_plan(resident.layout.total_bytes);
    mem_report.log_plan();
    mem_report.publish_live(&live);
    live.set_phase("idle", "ready");

    let ledger = [
        resident.layout.weight_bytes,
        resident.layout.kv_bytes,
        0,
        resident.layout.scratch_bytes,
        128 << 20,
    ];
    if init.send(ledger).is_err() {
        let _ = resident.close();
        return Ok(());
    }

    while let Ok(req) = rx.recv() {
        let prompt_len = req.prompt.len();
        let embeds = match encode_request_images(&vision, &req.images, &req.prompt, &load.spec) {
            Ok(e) => e,
            Err(e) => {
                let _ = req.reply.send(Err(format!("Muse Glimmer vision: {e}")));
                continue;
            }
        };
        if prompt_len == 0 || prompt_len + req.max_new > MAX_CTX as usize {
            let _ = req
                .reply
                .send(Ok(Event::Rejected("prompt + max_new exceeds 1048576 context".into())));
            continue;
        }

        if let Some(host) = &draft_host {
            if req.force_tokens.is_none() {
                live.begin_request(prompt_len as u64, "Muse Glimmer Direct-SCAL", "DFlash2");
                // DFlash2 speculative path: chunked block prefill + draft/verify cycles.
                let mut eos: Vec<i32> = load.spec.eos_token_ids.clone();
                eos.extend_from_slice(&req.extra_eos_ids);
                let reply = req.reply.clone();
                let mut sink = |tok: i32| {
                    let _ = reply.send(Ok(Event::Token(tok)));
                };
                let outcome = super::spec::run_spec_generation(
                    &mut resident,
                    host,
                    &embeds,
                    &req.prompt,
                    req.max_new,
                    req.stop_on_eos,
                    &eos,
                    &req.stop,
                    &live,
                    &mut sink,
                );
                live.end_request_with(match &outcome {
                    Ok(_) if req.stop.load(Ordering::Relaxed) => "cancelled",
                    Ok(_) => "done",
                    Err(_) => "error",
                });
                match outcome {
                    Ok(out) => {
                        let mut report = GenReport::default();
                        report.prompt_tokens = prompt_len;
                        report.generated_tokens = out.generated;
                        report.ttft_ms = out.prefill_ms;
                        report.prefill_tok_s = if out.prefill_ms > 0.0 {
                            prompt_len as f64 / (out.prefill_ms * 1e-3)
                        } else {
                            0.0
                        };
                        report.decode_ms = out.decode_ms;
                        let n = report.generated_tokens.len() as f64;
                        report.decode_tok_s = if out.decode_ms > 0.0 {
                            n / (out.decode_ms * 1e-3)
                        } else {
                            0.0
                        };
                        report.ms_per_step = if out.cycles > 0 {
                            out.decode_ms / out.cycles as f64
                        } else {
                            0.0
                        };
                        report.stopped_by_eos = out.stopped_by_eos;
                        report.stopped_by_cancel = req.stop.load(Ordering::Relaxed);
                        report.launches = out.cycles;
                        report.tokens_per_launch = if out.cycles > 0 {
                            n / out.cycles as f64
                        } else {
                            0.0
                        };
                        report.drafted = out.cycles * super::DRAFT_K as u64;
                        report.draft_accepted = out.accepted;
                        report.accept_per_pos = if out.cycles > 0 {
                            out.accepted_at_pos
                                .iter()
                                .map(|&c| c as f64 / out.cycles as f64)
                                .collect()
                        } else {
                            Vec::new()
                        };
                        report.method =
                            "Direct-SCAL BF16 greedy + DFlash2 (block 16)".to_string();
                        let _ = req.reply.send(Ok(Event::Done(Box::new(report))));
                        continue;
                    }
                    Err(e) => {
                        let msg = format!("DFlash2 generation: {e}");
                        record_failure(&load.teardown, &msg);
                        let _ = req.reply.send(Err(msg));
                        break;
                    }
                }
            }
        }

        live.begin_request(prompt_len as u64, "Muse Glimmer Direct-SCAL", "K=0");
        let t_prefill = Instant::now();
        let mut failed = None;
        let pf_rows = super::PREFILL_ROWS as usize;
        let mut pf_pos = 0usize;
        let mut prefill_first_tok: Option<u32> = None;
        while pf_pos < prompt_len {
            if req.stop.load(Ordering::Relaxed) {
                break;
            }
            if pf_pos + pf_rows <= MAX_CTX as usize {
                let chunk = (prompt_len - pf_pos).min(pf_rows);
                let mut tokens = [0u32; super::PREFILL_ROWS as usize];
                tokens[..chunk].copy_from_slice(&req.prompt[pf_pos..pf_pos + chunk]);
                let last = pf_pos + chunk == prompt_len;
                let mut chunk_embeds: Vec<(u32, &[u16])> = Vec::new();
                for r in 0..chunk {
                    if let Some(row) = embeds.at((pf_pos + r) as u32) {
                        chunk_embeds.push((r as u32, row));
                    }
                }
                if let Err(e) = resident.prefill_chunk_256(&tokens, pf_pos as u32, &chunk_embeds) {
                    failed = Some(format!("prefill-256 pos {pf_pos}: {e}"));
                    break;
                }
                if last {
                    match resident.prefill_readout_row(chunk - 1) {
                        Ok(id) => prefill_first_tok = Some(id),
                        Err(e) => {
                            failed = Some(format!("prefill-256 readout: {e}"));
                            break;
                        }
                    }
                }
                pf_pos += chunk;
            } else {
                let last = pf_pos + 1 == prompt_len;
                if let Err(e) = resident.step_token_embed(
                    req.prompt[pf_pos],
                    pf_pos as u32,
                    last,
                    embeds.at(pf_pos as u32),
                ) {
                    failed = Some(format!("prefill pos {pf_pos}: {e}"));
                    break;
                }
                pf_pos += 1;
            }
            live.prefill_progress(pf_pos as u64);
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;
        if let Some(err) = failed {
            live.end_request_with("error");
            record_failure(&load.teardown, &err);
            let _ = req.reply.send(Err(err));
            break;
        }

        let t_decode = Instant::now();
        let mut generated = Vec::with_capacity(req.max_new);
        let mut pos = prompt_len as u32;
        let mut cancelled = req.stop.load(Ordering::Relaxed);
        let mut stopped_by_eos = false;
        let mut launches = 0u64;

        for step in 0..req.max_new {
            if req.stop.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            let next_tok = if let Some(forced) = req.force_tokens.as_ref().and_then(|v| v.get(step)) {
                *forced as u32
            } else if step == 0 && prefill_first_tok.is_some() {
                prefill_first_tok.unwrap()
            } else {
                match resident.argmax_logits() {
                    Ok((id, _)) => id,
                    Err(e) => {
                        let msg = format!("readout step {step}: {e}");
                        record_failure(&load.teardown, &msg);
                        let _ = req.reply.send(Err(msg));
                        let _ = resident.close();
                        return Ok(());
                    }
                }
            };
            generated.push(next_tok as i32);
            if step == 0 {
                live.first_token(Some(prefill_ms), 1);
            } else {
                live.step(1, 0, 0);
            }
            if req.reply.send(Ok(Event::Token(next_tok as i32))).is_err() {
                cancelled = true;
                break;
            }
            let is_eos = (req.stop_on_eos && load.spec.eos_token_ids.contains(&(next_tok as i32)))
                || req.extra_eos_ids.contains(&(next_tok as i32));
            if is_eos {
                stopped_by_eos = true;
                break;
            }
            if step + 1 < req.max_new {
                if let Err(e) = resident.step_token(next_tok, pos, true) {
                    let msg = format!("decode pos {pos}: {e}");
                    record_failure(&load.teardown, &msg);
                    let _ = req.reply.send(Err(msg));
                    let _ = resident.close();
                    return Ok(());
                }
                launches += 1;
                pos += 1;
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;
        let prefill_tok_s = if prefill_ms > 0.0 {
            prompt_len as f64 / (prefill_ms * 1e-3)
        } else {
            0.0
        };
        let decode_tok_s = if decode_ms > 0.0 && launches > 0 {
            launches as f64 / (decode_ms * 1e-3)
        } else {
            0.0
        };
        let ms_per_step = if launches > 0 {
            decode_ms / launches as f64
        } else {
            0.0
        };

        let mut report = GenReport::default();
        report.prompt_tokens = prompt_len;
        report.generated_tokens = generated;
        report.ttft_ms = prefill_ms;
        report.prefill_tok_s = prefill_tok_s;
        report.decode_ms = decode_ms;
        report.decode_tok_s = decode_tok_s;
        report.ms_per_step = ms_per_step;
        report.stopped_by_eos = stopped_by_eos;
        report.stopped_by_cancel = cancelled;
        report.launches = launches;
        report.tokens_per_launch = if launches > 0 { 1.0 } else { 0.0 };
        report.method = "Direct-SCAL BF16 greedy".to_string();
        live.end_request_with(if cancelled { "cancelled" } else { "done" });
        let _ = req.reply.send(Ok(Event::Done(Box::new(report))));
    }

    live.set_phase("closing", "releasing Muse Glimmer Direct");
    if let Err(e) = resident.close() {
        record_failure(&load.teardown, &format!("Direct Muse Glimmer close: {e}"));
    }
    Ok(())
}

/// HBM bytes a served Muse Glimmer Direct owner reserves (layout + session headroom).
pub fn serving_bytes() -> u64 {
    super::layout::ModelLayout::required_hbm_bytes() + (160 << 20)
}

pub fn load(cfg: &EngineConfig, h6: &Path) -> Reply<Box<dyn GenEngine>> {
    load_impl(cfg, h6, None)
}

/// Load with the DFlash2 drafter (assistant checkpoint directory) enabled.
// TODO(rusty-bends-overhaul): spec acceptance must stay token-identical to K=0.
pub fn load_spec(cfg: &EngineConfig, h6: &Path, draft_dir: &Path) -> Reply<Box<dyn GenEngine>> {
    if !draft_dir.is_dir() {
        return Err(format!(
            "DFlash2 drafter directory {} does not exist",
            draft_dir.display()
        ));
    }
    load_impl(cfg, h6, Some(draft_dir.to_path_buf()))
}

fn load_impl(
    cfg: &EngineConfig,
    h6: &Path,
    draft_dir: Option<PathBuf>,
) -> Reply<Box<dyn GenEngine>> {
    let spec = descriptor(cfg)?;
    let kernels_dir = default_kernels_dir();
    let teardown = cfg.teardown_err.clone().unwrap_or_default();
    let load = Load {
        model_dir: cfg.model_dir.clone(),
        kernels_dir,
        h6: h6.to_path_buf(),
        spec: spec.clone(),
        draft_dir,
        teardown: teardown.clone(),
    };
    crate::signals::register_direct()?;
    let (tx, rx) = mpsc::sync_channel(0);
    let (init, started) = mpsc::sync_channel(1);
    let owner = thread::Builder::new()
        .name("mg-direct".into())
        .spawn(move || owner_loop(load, init, rx))
        .map_err(|e| e.to_string())?;
    let Ok(ledger) = started.recv() else {
        drop(tx);
        return Err(match owner.join() {
            Ok(Err(e)) => e,
            Ok(Ok(())) => "Direct Muse Glimmer owner exited before loading".into(),
            Err(_) => {
                record_failure(&teardown, "Direct Muse Glimmer owner panicked at load");
                "Direct Muse Glimmer owner panicked at load".into()
            }
        });
    };
    let vision_spec = super::super::vision::vision_spec(&spec);
    Ok(Box::new(Engine {
        max_ctx: cfg.max_ctx.min(u64::from(MAX_CTX)),
        model: spec,
        vision_spec,
        pending_images: Vec::new(),
        ledger,
        tx: Some(tx),
        owner: Some(owner),
        teardown,
    }))
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.owner.take() {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => eprintln!("[gaudium] Direct Muse Glimmer: {e}"),
                Err(_) => record_failure(&self.teardown, "Direct Muse Glimmer owner panicked"),
            }
        }
    }
}

impl GenEngine for Engine {
    fn spec(&self) -> &ModelSpec {
        &self.model
    }
    fn max_ctx(&self) -> u64 {
        self.max_ctx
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
    fn vision_spec(&self) -> Option<&VisionSpec> {
        self.vision_spec.as_ref()
    }
    fn set_request_images(&mut self, images: Vec<PreparedImage>) -> Reply<()> {
        if self.vision_spec.is_none() && !images.is_empty() {
            return Err("this Muse Glimmer checkpoint has no vision tower".into());
        }
        self.pending_images = images;
        Ok(())
    }
    fn generate_cancellable(
        &mut self,
        prompt: &[i32],
        p: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Reply<GenReport> {
        if prompt.is_empty()
            || prompt
                .iter()
                .any(|&t| t < 0 || (t as usize) >= VOCAB)
        {
            return Err("Direct Muse Glimmer needs a nonempty prompt with in-vocab token IDs".into());
        }
        let budget = crate::core::budget::SequenceBudget::admit(
            prompt.len() as u64,
            Some(p.max_new),
            self.max_ctx,
        )
        .map_err(|e| format!("Direct Muse Glimmer sequence budget: {e:?}"))?;
        let stopped = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
        let stop = Arc::new(AtomicBool::new(stopped()));
        let (reply, events) = mpsc::sync_channel(1);
        let req = Request {
            images: std::mem::take(&mut self.pending_images),
            prompt: prompt.iter().map(|&v| v as u32).collect(),
            max_new: budget.max_new() as usize,
            stop_on_eos: p.stop_on_eos,
            extra_eos_ids: p.extra_eos_ids.clone(),
            force_tokens: p.force_tokens.clone(),
            stop: stop.clone(),
            reply,
        };
        if self
            .tx
            .as_ref()
            .ok_or("closed Direct Muse Glimmer owner")?
            .send(req)
            .is_err()
        {
            self.tx.take();
            return Err("Direct Muse Glimmer owner unavailable".into());
        }
        loop {
            if stopped() {
                stop.store(true, Ordering::Relaxed);
            }
            match events.recv_timeout(Duration::from_millis(10)) {
                Ok(Ok(Event::Token(id))) => on_token(id),
                Ok(Ok(Event::Done(report))) => return Ok(*report),
                Ok(Ok(Event::Rejected(e))) => return Err(e),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Ok(Err(e)) => {
                    self.tx.take();
                    return Err(e);
                }
                Err(_) => {
                    self.tx.take();
                    return Err("Direct Muse Glimmer owner exited during generation".into());
                }
            }
        }
    }
}
