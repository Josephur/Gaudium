//! Own the SCAL session on a single thread for the entire lifetime of the
//! model. A disconnect cancels at a drained boundary. A device or teardown
//! failure retires the engine, including its optional NIC workers.
use super::{
    runtime,
    spec::{readout::SpecInfo, SpecMethod},
    DSpineCfg, ModelSpec,
};
use crate::{
    engine::mem_report::MemReport,
    engine::{
        fp8_graph::WeightPrecision, lm_head::LmHeadPrecision, EngineConfig, GenEngine, GenParams,
        GenReport,
    },
    live_report::{LiveReporter, ProfileHandle},
    model_spec::ModelFamily,
    synapse::ffi::SynDataType,
    verified::KvDtype,
    vision::{PreparedImage, VisionReport, VisionSpec},
};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, SyncSender},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

pub(super) type Reply<T> = std::result::Result<T, String>;
type Teardown = Arc<Mutex<Option<String>>>;

pub(super) struct Load {
    pub remote: Option<Arc<crate::engine::qwen4::direct::worker::Remote>>,
    pub cfg: EngineConfig,
    pub draft: PathBuf,
    pub model: ModelSpec,
    pub dc: DSpineCfg,
    pub vision: Option<VisionSpec>,
    pub h6: PathBuf,
    pub nic: Option<PathBuf>,
    pub teardown: Teardown,
}

pub(super) struct Prepared {
    pub profile: ProfileHandle,
    pub ledger: [u64; 5],
    pub tapped: bool,
}
pub(super) enum Event {
    Token(i32),
    Preview(Vec<i32>, u64),
    Done(Box<GenReport>, Option<VisionReport>),
    Rejected(String),
}
pub(super) struct Request {
    pub prompt: Vec<u32>,
    pub images: Vec<PreparedImage>,
    pub params: GenParams,
    pub stop: Arc<AtomicBool>,
    pub reply: SyncSender<Reply<Event>>,
    pub max_new: usize,
    pub widths: Vec<u64>,
}

struct Engine {
    max_ctx: u64,
    model: ModelSpec,
    vision: Option<VisionSpec>,
    pending: Vec<PreparedImage>,
    last: Option<VisionReport>,
    widths: Vec<u64>,
    ready: Prepared,
    tx: Option<SyncSender<Request>>,
    owner: Option<JoinHandle<Reply<()>>>,
    teardown: Teardown,
}

pub(super) fn record_failure(teardown: &Teardown, why: &str) {
    let mut slot = teardown.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        *slot = Some(why.to_string());
    }
}

// TODO(rusty-bends-overhaul): only the qualified dense model and matching
// draft block can select a replay program. Refuse unrepresented options.
fn admit(cfg: &EngineConfig) -> Reply<(&Path, Vec<u64>)> {
    if !super::supported_context(cfg.max_ctx)
        || cfg.lanes != 1
        || !matches!(cfg.kv_dtype, KvDtype::KvBf16)
        || !matches!(cfg.lm_head, LmHeadPrecision::Bf16)
        || cfg.fp8_calibrate
        || cfg.kv_calibrate
        || cfg.prefix_slots > 1
        || cfg.weight_patch.is_some()
        || !cfg.live_patches.is_empty()
        || cfg.steer_file.is_some()
        || cfg.q4_step_prefill
        || cfg.q4_save_prefill.is_some()
        || cfg.q4_resume_prefill.is_some()
    {
        return Err("Direct Qwen3.8 needs one lane, context 4096 or 262144, BF16 KV and readout, with at most one resident prefix and without calibration, steering or patches".into());
    }
    let Some(setup) = cfg.spec.as_ref() else {
        return Err("Direct Qwen3.8 needs a DSpine checkpoint".into());
    };
    let SpecMethod::DSpine { draft_model } = &setup.method else {
        return Err("Direct Qwen3.8 requires DSpine".into());
    };
    let mut widths = setup.draft_k.clone();
    if widths.is_empty() {
        widths = vec![15, 7]
    }
    widths.sort_unstable_by(|a, b| b.cmp(a));
    if !matches!(widths.as_slice(), [15] | [7] | [15, 7]) {
        return Err("Direct DSpine widths are 7 and 15".into());
    }
    Ok((draft_model, widths))
}

pub(crate) fn descriptor(cfg: &EngineConfig) -> Reply<(&Path, Vec<u64>, ModelSpec, DSpineCfg)> {
    let (draft, widths) = admit(cfg)?;
    let mut model = crate::engine::model_spec(&cfg.model_dir)?;
    let fp8 = match cfg.precision {
        WeightPrecision::Auto => model.fp8_quantized,
        WeightPrecision::Bf16 => false,
        WeightPrecision::Fp8 => true,
        _ => return Err("Direct DSpine supports BF16 and FP8 weights".into()),
    };
    if !matches!(model.family, ModelFamily::Qwen35Dense)
        || (
            model.hidden,
            model.n_layers,
            model.intermediate,
            model.vocab,
            model.n_kv_heads,
            model.head_dim,
        ) != (5120, 64, 17408, 248320, 4, 256)
        || cfg.step.draft_fp8.is_some_and(|v| v != fp8)
    {
        return Err("Direct DSpine needs Qwen3.8-27B and matching drafter precision".into());
    }
    model.fp8_weights = fp8;
    let mut dc = DSpineCfg::from_json(
        &fs::read_to_string(draft.join("config.json"))
            .map_err(|e| format!("Direct drafter: {e}"))?,
    )?;
    dc.fp8 = fp8;
    dc.fp8_head = fp8;
    dc.nvd = if fp8 { model.vocab } else { 0 };
    super::plan_context(&mut dc, cfg.max_ctx)?;
    dc.check_target(&model)?;
    Ok((draft, widths, model, dc))
}
// TODO(rusty-bends-overhaul): classify each physical field once, independent
// of the number of logical views. The full plan includes page and line gaps.
pub(super) fn report(
    l: &super::layout::Layout,
    extra: u64,
    ledger: [u64; 5],
    plan: g2cf_exec::runtime::dag::StockCommandPlan,
) -> super::Result<MemReport> {
    use crate::verified::HbmCat::*;
    let mut r = MemReport::new();
    let mut fields = l.fields.iter().collect::<Vec<_>>();
    fields.sort_unstable_by_key(|(_, f)| f.offset);
    let mut end = 0;
    for (name, field) in fields {
        if field.offset != end || field.bytes == 0 {
            return Err("invalid Direct memory span".into());
        }
        end = field
            .offset
            .checked_add(field.bytes)
            .ok_or("Direct memory span overflow")?;
        let draft = name.starts_with("df_") || name.starts_with("ds_");
        let (cat, part, boundary) = if field.offset < l.weight_bytes {
            (
                CatWeights,
                if draft {
                    "DSpine weights"
                } else {
                    "target weights"
                },
                l.weight_bytes,
            )
        } else if field.offset < l.state_end {
            if super::layout::kv(name) {
                (
                    CatKv,
                    if draft { "DSpine KV" } else { "target KV" },
                    l.state_end,
                )
            } else {
                (CatCheckpoints, "recurrent and replay state", l.state_end)
            }
        } else {
            (
                CatScratch,
                if name == super::snapshot::BACKUP {
                    "resident prefix"
                } else if draft {
                    "DSpine workspace"
                } else {
                    "step workspace"
                },
                l.bytes,
            )
        };
        if end > boundary {
            return Err("Direct field crosses a memory category".into());
        }
        r.add(cat, part, name, field.bytes);
        let next = end
            .checked_next_multiple_of(g2cf_exec::arena::CACHE_LINE)
            .ok_or("Direct HBM alignment overflow")?;
        if next > boundary {
            return Err("Direct HBM alignment crosses a memory category".into());
        }
        // KV counts the payload bytes. State occupies the rest of that region.
        r.add(
            if matches!(cat, CatKv) {
                CatCheckpoints
            } else {
                cat
            },
            "alignment",
            "padding",
            next - end,
        );
        end = next;
    }
    if end.checked_next_multiple_of(4096) != Some(l.bytes) {
        return Err("incomplete Direct HBM layout".into());
    }
    // The tail of the workspace is page aligned before the NIC allocation.
    r.add(CatScratch, "alignment", "workspace page", l.bytes - end);
    r.add(CatOther, "NIC readouts", "insight", extra);
    r.add(
        CatScratch,
        "FP32 prompt recurrence",
        "C64 workspace",
        super::step::chunk::storage(l.prompt_rows),
    );
    // Retained FP8 copy of the attention V caches for long prompts.
    let values8 = super::step::pages::values8_bytes(l);
    if values8 > 0 {
        r.add(CatScratch, "FP8 attention values", "values8", values8);
    }
    let raw = l
        .bytes
        .checked_add(extra)
        .and_then(|b| b.checked_add(super::step::chunk::storage(l.prompt_rows)))
        .and_then(|b| b.checked_add(values8))
        .ok_or("Direct HBM sum overflow")?;
    let full = raw
        .checked_next_multiple_of(4096)
        .ok_or("Direct HBM page overflow")?;
    r.add(CatOther, "alignment", "pages", full - raw);
    r.add(
        CatOther,
        "SCAL command memory",
        "commands",
        plan.shared_bytes(),
    );
    r.add(
        CatOther,
        "SCAL setup",
        "setup",
        plan.allocation_bytes() - plan.shared_bytes(),
    );
    r.add(
        CatOther,
        "H6 coefficients",
        "coefficients",
        g2cf_exec::tpc::H6_BYTES,
    );
    let total = ledger
        .iter()
        .try_fold(0u64, |a, b| a.checked_add(*b))
        .ok_or("Direct ledger overflow")?;
    if r.totals() != ledger || !r.matches_plan(total) {
        return Err("Direct DSpine memory plan mismatch".into());
    }
    Ok(r)
}

pub(crate) fn serving_plans(
    cfg: &EngineConfig,
    nic: bool,
    images: Option<bool>,
) -> Reply<Vec<MemReport>> {
    let (_, _, model, dc) = descriptor(cfg)?;
    runtime::plans(cfg, &model, &dc, nic, images).map_err(|e| e.to_string())
}
pub fn serving_bytes(cfg: &EngineConfig, nic: bool) -> Reply<u64> {
    // Reserve the largest admissible plan for queue admission. The child
    // reports exactly the allocation actually selected under the lease.
    Ok(serving_plans(cfg, nic, None)?
        .iter()
        .map(|p| p.total_bytes())
        .max()
        .ok_or("missing Direct plans")?)
}

pub(super) fn publish(report: &MemReport, live: &LiveReporter) {
    report.log_plan();
    report.publish_live(live);
}
pub fn load(
    cfg: &EngineConfig,
    h6: &Path,
    nic: Option<&Path>,
    images: bool,
) -> Reply<Box<dyn GenEngine>> {
    load_with_transport(cfg, h6, nic, images, None)
}
pub(crate) fn load_with_transport(
    cfg: &EngineConfig,
    h6: &Path,
    nic: Option<&Path>,
    images: bool,
    remote: Option<Arc<crate::engine::qwen4::direct::worker::Remote>>,
) -> Reply<Box<dyn GenEngine>> {
    let (draft, widths, model, dc) = descriptor(cfg)?;
    let vision = images
        .then(|| VisionSpec::from_model_dir(&cfg.model_dir))
        .transpose()?;
    let teardown = cfg.teardown_err.clone().unwrap_or_default();
    let load = Load {
        remote,
        cfg: cfg.clone(),
        draft: draft.to_path_buf(),
        model: model.clone(),
        dc,
        vision: vision.clone(),
        h6: h6.to_owned(),
        nic: nic.map(Path::to_owned),
        teardown: teardown.clone(),
    };
    crate::signals::register_direct()?;
    let (tx, rx) = mpsc::sync_channel(0);
    let (init, started) = mpsc::sync_channel(1);
    let owner = thread::Builder::new()
        .name("qwen3-direct".into())
        .spawn(move || runtime::run(load, init, rx).map_err(|e| e.to_string()))
        .map_err(|e| e.to_string())?;
    let Ok(ready) = started.recv() else {
        drop(tx);
        return Err(match owner.join() {
            Ok(Err(e)) => e,
            Ok(Ok(())) => "Direct owner exited before loading".into(),
            Err(_) => {
                record_failure(&teardown, "Direct owner panicked at load");
                "Direct owner panicked at load".into()
            }
        });
    };
    Ok(Box::new(Engine {
        max_ctx: cfg.max_ctx,
        model,
        vision,
        pending: vec![],
        last: None,
        widths,
        ready,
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
                Ok(Err(e)) => eprintln!("[gaudium] Direct Qwen3.8: {e}"),
                Err(_) => record_failure(&self.teardown, "Direct Qwen3.8 owner panicked"),
            }
        }
    }
}

// TODO(rusty-bends-overhaul): a padded verify window and its rejected
// suffix stay inside the linear KV allocation, including at the last step.
pub(crate) fn request_widths(
    max_ctx: u64,
    choices: &[u64],
    prompt: usize,
    p: &GenParams,
) -> Reply<(Vec<u64>, usize)> {
    let budget =
        crate::core::budget::SequenceBudget::admit(prompt as u64, Some(p.max_new), max_ctx)
            .map_err(|e| format!("Direct sequence budget: {e:?}"))?;
    if p.sample_check || p.steer.is_some() {
        return Err(
            "Direct DSpine uses target sampling without sampling checks or steering".into(),
        );
    }
    if matches!((p.spec_k,p.force_draft_k),(Some(a),Some(b))if a!=b) {
        return Err("conflicting Direct draft widths".into());
    }
    let pin = p.force_draft_k.or(p.spec_k);
    let plain = p.non_speculative || p.k0_plain || pin == Some(0);
    if pin.is_some_and(|k| k != 0 && (plain || !choices.contains(&k))) {
        return Err("request needs a loaded Direct DSpine width".into());
    }
    let mut allowed = if plain {
        vec![]
    } else if let Some(k) = pin {
        vec![k]
    } else {
        choices.to_vec()
    };
    let used = budget.prompt_len() + budget.max_new();
    allowed.retain(|&k| used.saturating_add(k) <= max_ctx);
    if !plain && allowed.is_empty() {
        return Err("no Direct verify window fits the requested context, select K=0 or reserve the draft suffix".into());
    }
    Ok((allowed, budget.max_new() as usize))
}

impl GenEngine for Engine {
    fn spec(&self) -> &ModelSpec {
        &self.model
    }
    fn max_ctx(&self) -> u64 {
        self.max_ctx
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        self.ready.ledger
    }
    fn live_profile(&self) -> Option<ProfileHandle> {
        Some(self.ready.profile.clone())
    }
    fn is_poisoned(&self) -> bool {
        self.tx.is_none()
    }
    fn teardown_status(&self) -> Option<Teardown> {
        Some(self.teardown.clone())
    }
    fn spec_info(&self) -> Option<SpecInfo> {
        Some(SpecInfo {
            method: "dspine",
            draft_k: self.widths.clone(),
            samples: true,
            tree: None,
            drafter_matrix: Some(if self.model.fp8_weights {
                SynDataType::Fp8_143
            } else {
                SynDataType::Bf16
            }),
        })
    }
    fn vision_spec(&self) -> Option<&VisionSpec> {
        self.vision.as_ref()
    }
    fn set_request_images(&mut self, images: Vec<PreparedImage>) -> Reply<()> {
        self.pending.clear();
        if self.vision.is_none() && !images.is_empty() {
            return Err("Direct vision is disabled".into());
        }
        self.pending = images;
        Ok(())
    }
    fn last_vision_report(&self) -> Option<VisionReport> {
        self.last.clone()
    }
    fn generate_cancellable(
        &mut self,
        prompt: &[i32],
        p: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Reply<GenReport> {
        self.last = None;
        let images = std::mem::take(&mut self.pending);
        if prompt.is_empty()
            || prompt
                .iter()
                .chain(p.force_tokens.iter().flatten())
                .any(|&t| t < 0 || t as u64 >= self.model.vocab)
        {
            return Err(
                "Direct Qwen3.8 needs a nonempty prompt and in-vocabulary token IDs".into(),
            );
        }
        if p.insight.is_some() && !self.ready.tapped {
            return Err("the Direct NIC profile has no active taps".into());
        }
        crate::engine::qwen4::direct::validate_sampler(p)?;
        let (widths, max_new) = request_widths(self.max_ctx, &self.widths, prompt.len(), p)?;
        let stopped = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
        let stop = Arc::new(AtomicBool::new(stopped()));
        let (reply, events) = mpsc::sync_channel(1);
        let request = Request {
            prompt: prompt.iter().map(|&v| v as u32).collect(),
            params: p.clone(),
            images,
            stop: stop.clone(),
            reply,
            max_new,
            widths,
        };
        if self
            .tx
            .as_ref()
            .ok_or("closed Direct owner")?
            .send(request)
            .is_err()
        {
            self.tx.take();
            return Err("Direct owner unavailable".into());
        }
        loop {
            if stopped() {
                stop.store(true, Ordering::Relaxed)
            }
            match events.recv_timeout(Duration::from_millis(10)) {
                Ok(Ok(Event::Token(id))) => on_token(id),
                Ok(Ok(Event::Preview(inputs, room))) => {
                    if let Some(tap) = &p.ghost {
                        tap.preview_inputs(&inputs, room)
                    }
                }
                Ok(Ok(Event::Done(report, vs))) => {
                    self.last = vs;
                    return Ok(*report);
                }
                Ok(Ok(Event::Rejected(e))) => return Err(e),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Ok(Err(e)) => {
                    self.tx.take();
                    return Err(e);
                }
                Err(_) => {
                    self.tx.take();
                    return Err("Direct owner exited during generation".into());
                }
            }
        }
    }
}
