//! The device stays with Gaudium's normal owner. A bounded CPU worker
//! consumes verified examples and checkpoints snapshots off the decode path.
//! Background target calls are short, cancellable jobs on that same owner.
use crate::threads::{self, JoinHandle};
use super::{
    checkpoint::{Binding, Needs, State, Store, EMPTY, LIMITED, SETTLED},
    config::{Discovery, Lock, Modes, Options, Promotion, MAX_GOALS},
    curriculum::{Curriculum, Prompt, Segments, LANGS, UNCLASSIFIED},
    evaluation::{PromptFormat, Trial},
    model::{Backend, History, Model},
    stream::{Observation, Observed, Ring, Tap},
    Request,
};
use crate::{
    engine::{qwen3::spec::SpecMethod, EngineConfig, GenEngine, GenParams, GenReport, GenerationCancel},
    json::quote_json,
    model_spec::ModelFamily,
    tokenizer::Tokenizer,
};
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod batch;
mod lanes;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use batch::BatchTeacher;

const DEFAULT_STRIDE: u32 = 8;
const BATCH: usize = 8;
const MAX_PROMPT_ROWS: usize = 64;
const MAX_REPLAYS: usize = 32;
const DRIFT_SAMPLES: u64 = 512;
const CHECKPOINT_EVERY: Duration = Duration::from_secs(30);
const SHUTDOWN_TRAIN_BUDGET: Duration = Duration::from_millis(250);

/// Shared by the live runtime and the device-free recipe builder.
pub fn check_seed(cfg: &EngineConfig) -> Result<(), String> {
    let spec = cfg.spec.as_ref().ok_or("DFusion needs a seed verifier")?;
    if !matches!(spec.method, SpecMethod::DFusion) || cfg.lanes != 1 || cfg.embed_mode {
        return Err("DFusion requires a single text lane for the seed verifier".into());
    }
    let m = crate::engine::model_spec(&cfg.model_dir)?;
    if !matches!(m.family, ModelFamily::Qwen3 | ModelFamily::Qwen35Dense) || !cfg.model_dir.is_dir()
    {
        return Err("DFusion seed training requires a dense Qwen3-family Wave checkpoint".into());
    }
    if spec.draft_k.len() != 1 || !matches!(spec.draft_k[0], 1 | 3 | 7 | 15) {
        return Err("DFusion seed training needs one draft width (1, 3, 7 or 15)".into());
    }
    Ok(())
}

/// The caller must run DFusion through exactly the backend selected at load.
/// A different family or width requires a separate verifier integration.
pub fn admit(o: &mut Options, cfg: &EngineConfig, direct: bool) -> Result<Backend, String> {
    if cfg.lanes == 0
        || cfg.embed_mode
        || cfg.weight_patch.is_some()
        || !cfg.live_patches.is_empty()
        || cfg.steer_file.is_some()
    {
        return Err("DFusion requires stable, unpatched generation weights".into());
    }
    if cfg.lanes > 1 {
        if direct && cfg.spec.is_none() {
            return super::direct::admit_lanes(o, cfg);
        }
        return Err("Parallel DFusion requires a Direct K=0 batch owner".into());
    }
    let spec = cfg
        .spec
        .as_ref()
        .ok_or("DFusion needs a seed verifier or a supported drafter checkpoint")?;
    match &spec.method {
        SpecMethod::DSpine { .. } if direct => {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            {
                use crate::engine::qwen3::direct::Drafter;
                let (_, widths, _, block) = crate::engine::qwen3::direct::descriptor(cfg)?;
                if !matches!(&block, Drafter::DSpine(d) if d.block == 16 && d.nl == 5) {
                    return Err("DFusion needs a 16-row, five-layer Direct DSpine".into());
                }
                o.set_width(&widths)?;
                Ok(Backend::DSpine)
            }
            #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
            Err("DFusion Direct DSpine requires Linux x86-64".into())
        }
        SpecMethod::DFlash2 { .. } | SpecMethod::DFusion if direct => super::direct::admit(o, cfg),
        SpecMethod::DFlash2 { draft_model } if !direct => {
            let model = crate::engine::model_spec(&cfg.model_dir)?;
            if cfg.lanes != 1 || !matches!(model.family, ModelFamily::Qwen3 | ModelFamily::Qwen35Dense)
                || !cfg.model_dir.is_dir() || !draft_model.is_dir()
                || crate::gguf::dflash2::is_dflash_gguf(draft_model) {
                return Err("DFusion DFlash2 requires one dense Qwen3-family Wave lane with Safetensors checkpoints".into());
            }
            // TODO(rusty-bends-overhaul): the DFlash2 hook owns precisely
            // one anchor and seven proposals, without trailing lookup rows.
            if spec.draft_k != [7] || cfg.step.draft_lookup.unwrap_or(0) != 0 {
                return Err("DFusion DFlash2 requires K=7 without lookup rows".into());
            }
            let text = std::fs::read_to_string(draft_model.join("config.json"))
                .map_err(|e| format!("DFusion draft configuration: {e}"))?;
            crate::engine::qwen3::spec::dflash2::DFlash2Cfg::from_json(&text)?.check_target(&model)?;
            o.set_width(&spec.draft_k)?;
            Ok(Backend::DFlash2)
        }
        SpecMethod::DFusion if !direct => {
            check_seed(cfg)?;
            o.set_width(&spec.draft_k)?;
            Ok(Backend::Seed)
        }
        _ => Err(
            "DFusion needs a Direct seed, matching Direct DSpine or DFlash2, or a supported dense Wave verifier".into()
        ),
    }
}

#[derive(Default, Clone, Copy)]
struct Recent {
    accepted: u64,
    proposed: u64,
    low: u8,
    unmatched: u64,
}
struct Progress {
    state: State,
    recent: [Recent; MAX_GOALS],
    issue: Option<String>,
    assessing: bool,
    discovery: Discovery,
}
impl Progress {
    fn learning(&self) -> bool {
        let s = &self.state;
        self.issue.is_none()
            && !s.readonly
            && s.lock != Lock::Frozen
            && s.status == EMPTY
            && s.pending.is_none()
    }
    fn mode(&self) -> &'static str {
        if self.issue.is_some() {
            "error"
        } else if self.assessing {
            "validating"
        } else {
            self.state.phase()
        }
    }
}
struct Replay {
    ids: Vec<i32>,
    task: u8,
}
struct Shared {
    options: Options,
    backend: Backend,
    course: Arc<Curriculum>,
    tokenizer: Arc<Tokenizer>,
    format: PromptFormat,
    ring: Arc<Ring>,
    replays: Mutex<VecDeque<Replay>>,
    progress: Mutex<Progress>,
    modes: AtomicU8,
    last_user: Mutex<Instant>,
    foreground: AtomicUsize,
    cancel: Arc<AtomicBool>,
    teacher_only: bool,
    stride: AtomicU32,
    overhead_ppm: AtomicU64,
    version: AtomicU64,
    dirty: AtomicBool,
    halt: AtomicBool,
    store: Option<Store>,
    saving: Mutex<()>,
    usage: Mutex<super::power::Usage>,
    last_save: Mutex<Instant>,
}
impl Shared {
    fn watts(&self) -> Result<Option<f64>, String> {
        self.options
            .sensor
            .as_ref()
            .map(|sensor| sensor.watts())
            .transpose()
    }
    fn modes(&self) -> Modes {
        Modes::from_bits(self.modes.load(Ordering::Acquire))
    }
    fn quiet(&self, delay: Duration) -> bool {
        self.foreground.load(Ordering::Acquire) == 0
            && self.last_user.lock().unwrap().elapsed() >= delay
    }
    fn may_train(&self) -> bool {
        let m = self.modes();
        m.passive || m.idle && self.quiet(self.options.idle_after)
    }
    fn update_capture(&self, p: &Progress) -> Result<(), String> {
        let m = self.modes();
        let source = self.options.source;
        let live = (m.passive || m.idle) && (source.prompts() || source.responses());
        let enabled = p.learning() && (live || m.autonomous);
        self.ring.set_enabled(enabled)?;
        if !enabled || !(m.idle || m.passive) {
            self.replays.lock().unwrap().clear();
        }
        Ok(())
    }
    fn fault(&self, what: &str) {
        let mut p = self.progress.lock().unwrap();
        p.issue = Some("Training stopped. Check the engine log before resuming.".into());
        p.assessing = false;
        let _ = self.update_capture(&p);
        self.cancel.store(true, Ordering::Release);
        eprintln!("[DFusion] {what}. Training paused.");
    }
    fn save(&self) -> Result<(), String> {
        let Some(store) = &self.store else {
            return Ok(());
        };
        let _writer = self.saving.lock().unwrap();
        if !self.dirty.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        let snapshot = self.progress.lock().unwrap().state.clone();
        match store.save(&snapshot) {
            Ok(()) => {
                *self.last_save.lock().unwrap() = Instant::now();
                Ok(())
            }
            Err(e) => {
                self.dirty.store(true, Ordering::Release);
                Err(e)
            }
        }
    }
    fn train(&self) -> Result<usize, String> {
        let mut p = self.progress.lock().unwrap();
        if !p.learning()
            || p.assessing
            || (self.foreground.load(Ordering::Acquire) != 0 && !self.modes().passive)
        {
            return Ok(0);
        }
        let s = &mut p.state;
        // A K=0 lane has no verifier. Preserve the evaluation cursor so
        // the next single-lane owner will test all accumulated changes.
        let remaining = if self.teacher_only {
            BATCH as u64
        } else {
            self.options.interval.saturating_sub(s.steps - s.evaluated)
        };
        if remaining == 0 {
            return Ok(0);
        }
        let examples = self.ring.pop(BATCH.min(remaining as usize));
        if examples.iter().any(|e| !e.in_vocab(s.binding.vocab)) {
            return Err("DFusion supervision outside the bound vocabulary".into());
        }
        let lr = if s.active.is_some() && s.lock == Lock::Fixed {
            self.options.lr * 0.1
        } else {
            self.options.lr
        };
        for sample in &examples {
            // Serving, validation and checkpoint writers pin immutable
            // revisions. Only the first update to a shared copy allocates.
            if Arc::make_mut(&mut s.learner).learn(sample, lr)? {
                s.learned = s.learned.saturating_add(1)
            } else {
                s.misses = s.misses.saturating_add(1)
            }
            s.steps = s.steps.saturating_add(1);
            if let Some((key, _)) = self.course.groups.get(sample.group as usize) {
                let stats = s.metrics.entry(key.clone()).or_default();
                stats.trained = stats.trained.saturating_add(1);
            }
        }
        if !examples.is_empty() {
            self.dirty.store(true, Ordering::Release)
        }
        Ok(examples.len())
    }
    fn batch_delay(
        passive: bool,
        active: bool,
        quiet_in: Duration,
        passive_in: Duration,
    ) -> Duration {
        if !passive {
            quiet_in
        } else if active {
            passive_in
        } else {
            passive_in.min(quiet_in)
        }
    }
    fn worker(self: Arc<Self>) {
        self.ring.register_consumer();
        let mut next_batch = Instant::now();
        while !self.halt.load(Ordering::Acquire) {
            if self.dirty.load(Ordering::Acquire)
                && self.last_save.lock().unwrap().elapsed() >= CHECKPOINT_EVERY
            {
                if let Err(e) = self.save() {
                    self.fault(&e);
                    *self.last_save.lock().unwrap() = Instant::now();
                }
            }
            let mut wait = None;
            let m = self.modes();
            let armed = self.foreground.load(Ordering::Acquire) != 0;
            // In idle-only mode avoid even the queue mutex during generation.
            if (m.passive || m.idle && !armed)
                && self.ring.enabled.load(Ordering::Acquire)
                && self.ring.len() != 0
            {
                let quiet_in = self
                    .options
                    .idle_after
                    .saturating_sub(self.last_user.lock().unwrap().elapsed());
                let passive_in = next_batch.saturating_duration_since(Instant::now());
                let delay = Self::batch_delay(m.passive, armed, quiet_in, passive_in);
                if delay.is_zero() {
                    let started = Instant::now();
                    match self.train() {
                        Ok(0) => (), // paused for validation or a mode change
                        Err(e) => self.fault(&e),
                        Ok(_) => {
                            // An unpark from a short foreground request cannot
                            // erase the previous batch's CPU duty cooldown.
                            let factor = (1. / self.options.overhead - 1.).min(100_000.);
                            let cost = started
                                .elapsed()
                                .mul_f64(factor)
                                .min(Duration::from_secs(2));
                            next_batch = Instant::now() + cost;
                            if self.quiet(self.options.idle_after) {
                                thread::yield_now();
                            }
                            continue;
                        }
                    }
                } else {
                    wait = Some(delay);
                }
            }
            if self.dirty.load(Ordering::Acquire) {
                let save_in =
                    CHECKPOINT_EVERY.saturating_sub(self.last_save.lock().unwrap().elapsed());
                wait = Some(wait.map_or(save_in, |delay| delay.min(save_in)));
            }
            // New work, mode changes, foreground completion, validation
            // and shutdown all signal us. No polling when the ring is empty.
            if let Some(delay) = wait {
                thread::park_timeout(delay);
            } else {
                thread::park();
            }
        }
    }
}

/// One shared controller per selected model. No thread holds a device handle.
pub struct Runtime {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    trial: Mutex<Option<(u64, Trial)>>,
    idle: Mutex<()>,
}
impl Drop for Runtime {
    fn drop(&mut self) {
        self.shared.halt.store(true, Ordering::Release);
        self.interrupt();
        if let Some(t) = self.worker.take() {
            t.thread().unpark();
            if threads::wait(t).is_err() {
                eprintln!("[DFusion] training worker exited unexpectedly");
                // A native parked trainer may still hold the checkpoint state lock.
                #[cfg(feature = "openrattle-native")]
                return;
            }
        }
        if let Err(e) = self.save() {
            eprintln!("[DFusion] shutdown checkpoint failed: {e}")
        }
    }
}

fn set_lock(s: &mut State, lock: Lock) -> Result<(), String> {
    if s.readonly && lock != Lock::Frozen {
        return Err("a DFusion export is read-only".into());
    }
    let lock = if lock == Lock::First && s.promotions != 0 {
        Lock::Fixed
    } else {
        lock
    };
    if s.lock == lock {
        return Ok(());
    }
    if lock == Lock::Fixed {
        if let Some(model) = s.active.as_ref() {
            if s.learner.adapter.rank() != model.adapter.rank() {
                s.learner = model.clone();
                s.shrinking = false;
                s.pending = None;
                s.evaluated = s.steps;
            }
        }
    }
    if lock == Lock::Open {
        s.high_rank = s.learner.adapter.rank();
        s.stalled = 0;
        // Reopening a previously locked shape authorizes a new size trial.
        // Keep the held-out scores and the active model until revalidated.
        if matches!(s.status, LIMITED | SETTLED) {
            s.status = EMPTY;
            s.streak = 0;
        }
    }
    s.lock = lock;
    Ok(())
}

/// A saved file, as far as a list of files tells it.
pub(crate) struct Saved {
    state: State,
}

impl Saved {
    /// `None`: there is no such file.
    pub(crate) fn read(path: &std::path::Path, options: &Options) -> Result<Option<Self>, String> {
        Ok(super::checkpoint::read_file(path, options.ram / 2)?.map(|state| Self { state }))
    }

    pub(crate) fn needs(&self) -> Option<&Needs> {
        self.state.binding.needs.as_ref()
    }

    pub(crate) fn steps(&self) -> u64 {
        self.state.steps
    }

    pub(crate) fn active(&self) -> bool {
        self.state.active.is_some()
    }

    pub(crate) fn readonly(&self) -> bool {
        self.state.readonly
    }
}

const NO_TEACHER: &str = "DFusion batch teachers need a resumable seed checkpoint. Use a single verifier lane for an inference-only export";

/// The load that files are held against ([`Runtime::fit`]).
pub(crate) struct Fit {
    /// Several lanes train alone, so they take no file that cannot be trained.
    teacher_only: bool,
    binding: Binding,
    options: Options,
}

impl Fit {
    pub(crate) fn check(&self, file: &Saved) -> Result<(), String> {
        file.state.check(&self.binding, &self.options)?;
        if self.teacher_only && file.state.readonly { Err(NO_TEACHER.into()) } else { Ok(()) }
    }

    pub(crate) fn needs(&self) -> Option<&Needs> {
        self.binding.needs.as_ref()
    }

    /// Writes an untrained file that fits.
    #[cfg(test)]
    pub(crate) fn save_new(&self, path: &std::path::Path) {
        let options = Options { file: path.into(), ..self.options.clone() };
        Store::open(&options, self.binding.clone()).unwrap();
    }

    /// Writes an export for inference alone that fits.
    #[cfg(test)]
    pub(crate) fn save_export(&self, path: &std::path::Path) {
        let whole = path.with_extension("whole");
        let (store, mut state) = Store::open(&Options { file: whole.clone(), ..self.options.clone() }, self.binding.clone()).unwrap();
        state.active = Some(state.learner.clone());
        store.unwrap().save(&state).unwrap();
        super::checkpoint::export(&whole, path).unwrap();
    }

    /// `name` with what the file needs behind it, so that a folder of files tells them apart.
    pub(crate) fn file_name(&self, name: &str) -> String {
        let needs = self.binding.needs.as_ref();
        let keys = needs.filter(|n| n.keys != "bf16").map_or(String::new(), |n| format!(".{}-keys", n.keys));
        format!("{name}.{}{keys}.{}.dfusion", needs.map_or("own", |n| &n.weights), self.binding.kind.id())
    }
}

impl Runtime {
    pub fn open(
        mut o: Options,
        cfg: &EngineConfig,
        direct: bool,
        tok: Arc<Tokenizer>,
    ) -> Result<Self, String> {
        let kind = admit(&mut o, cfg, direct)?;
        Self::bind(o, cfg, direct, tok, kind, cfg.lanes > 1)
    }

    fn bind(
        o: Options,
        cfg: &EngineConfig,
        direct: bool,
        tok: Arc<Tokenizer>,
        kind: Backend,
        teacher_only: bool,
    ) -> Result<Self, String> {
        let (binding, family) = Self::identity(cfg, direct, kind)?;
        let format = PromptFormat::for_model(&cfg.model_dir, family)?;
        Self::create_with_format(o, binding, tok, format, teacher_only, cfg.max_ctx)
    }

    /// What a load of `cfg` asks of a file, or why that load cannot take one.
    pub(crate) fn fit(mut options: Options, cfg: &EngineConfig, direct: bool) -> Result<Fit, String> {
        let kind = admit(&mut options, cfg, direct)?;
        Ok(Fit { teacher_only: cfg.lanes > 1, binding: Self::identity(cfg, direct, kind)?.0, options })
    }

    fn identity(cfg: &EngineConfig, direct: bool, kind: Backend) -> Result<(Binding, ModelFamily), String> {
        let draft = match cfg.spec.as_ref().map(|s| &s.method) {
            Some(SpecMethod::DSpine { draft_model } | SpecMethod::DFlash2 { draft_model }) => {
                Some(draft_model.as_path())
            }
            _ => None,
        };
        use crate::engine::fp8_graph::WeightPrecision;
        let model = crate::engine::model_spec(&cfg.model_dir)?;
        let vocab = u32::try_from(model.vocab).map_err(|_| "DFusion vocabulary too large")?;
        // Bind the effective precision across CLI and server. DSpine's
        // descriptor has already required a matching draft precision.
        let resolved = match cfg.precision.of_checkpoint(&model) {
            // (the graph engine runs the rest of an FP8 release of Qwen4 in FP8 too)
            WeightPrecision::HybridMoeFp8 if !direct && cfg.precision == WeightPrecision::Auto => WeightPrecision::Fp8All,
            format => format,
        };
        // The final field identifies an independent draft readout, if any.
        let readout = if direct && kind != Backend::DSpine {
            // The Direct block layouts are fixed by the authenticated runner.
            // Preserve the original signature of existing Direct DSpine files.
            format!("Direct/{:?}/{}", model.family, kind.id())
        } else if kind == Backend::DFlash2 {
            let n = cfg
                .step
                .draft_rows(model.vocab, crate::engine::qwen3::spec::mtp::DV_TAIL)?;
            format!("DFlash2/{n}")
        } else {
            "None".into()
        };
        let needs = Needs {
            weights: crate::engine::load_formats::Weights::of(match resolved {
                WeightPrecision::Lbf16 => WeightPrecision::Bf16,
                format => format,
            }).map_or("the checkpoint's own", |w| w.word()).into(),
            keys: crate::engine::load_formats::Cache::of(cfg.kv_dtype, false).keys().into(),
            drafter: draft.and_then(|d| d.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        };
        // TODO(rusty-bends-overhaul): two formats share a name here only when they compute the same bits.
        let resolved = match resolved {
            // (the name that seeds of all-weights FP8 have carried from the start)
            WeightPrecision::Fp8All => WeightPrecision::Fp8,
            // (the same weights, stored without loss)
            WeightPrecision::Lbf16 => WeightPrecision::Bf16,
            format => format,
        };
        let precision = format!(
            "{resolved:?}/{:?}/{:?}/{readout}",
            cfg.lm_head, cfg.kv_dtype
        );
        let mut binding = Binding::new(&cfg.model_dir, draft, kind, vocab, &precision)?;
        binding.needs = Some(needs);
        Ok((binding, model.family))
    }

    #[cfg(test)]
    fn create(o: Options, binding: Binding, tok: Arc<Tokenizer>) -> Result<Self, String> {
        Self::create_with_format(o, binding, tok, PromptFormat::Default, false, 4096)
    }

    fn create_with_format(
        mut o: Options,
        binding: Binding,
        tok: Arc<Tokenizer>,
        mut format: PromptFormat,
        teacher_only: bool,
        max_ctx: u64,
    ) -> Result<Self, String> {
        let kind = binding.kind;
        if let Some(sensor) = &o.sensor {
            sensor.watts()?;
        }
        let bytes = o.capacity(kind)?;
        // Check a new curriculum before creating its checkpoint. On resume,
        // omitted goals inherit the saved category definitions and thresholds.
        let new_course = if !o.file.try_exists().map_err(|e| e.to_string())? {
            Some(Curriculum::new(&o)?)
        } else {
            None
        };
        let (store, mut s) = Store::open(&o, binding)?;
        if teacher_only && s.readonly {
            return Err(NO_TEACHER.into());
        }
        if !o.explicit_goals && !s.goals.is_empty() {
            o.goals = s.goals.clone()
        }
        let course = Arc::new(match new_course {
            Some(c)
                if c.groups.iter().all(|(k, v)| o.goals.get(k) == Some(v))
                    && c.groups.len() == o.goals.len() =>
            {
                c
            }
            _ => Curriculum::new(&o)?,
        });
        if o.modes.autonomous && course.lessons.is_empty() {
            return Err("DFusion autonomous mode requires training prompts".into());
        }
        let mut dirty = false;
        if !s.readonly {
            format.plan_exam(&tok, &course, max_ctx)?;
            if s.goals != o.goals {
                s.goals = o.goals.clone();
                dirty = true;
            }
            if let Some(lock) = o.lock {
                set_lock(&mut s, lock)?;
                dirty = true;
            }
            let signature = format.suite_id(course.signature);
            if s.goals_id != signature {
                // A staged score belongs to a particular suite and draft width.
                s.pending = None;
                s.reset_validation();
                s.goals_id = signature;
                s.metrics.retain(|key, _| {
                    o.goals.contains_key(key)
                        || LANGS
                            .iter()
                            .any(|name| key.strip_prefix("seen.") == Some(*name))
                });
                dirty = true;
            }
            if !teacher_only
                && s.pending.is_some()
                && o.promotion == Promotion::Restart
                && s.lock != Lock::Frozen
                && !o.modes.disabled
                && (o.modes.passive || o.modes.idle || o.modes.autonomous)
            {
                s.promote()?;
                dirty = true;
            }
        }
        let modes = if s.readonly && !o.modes.disabled {
            Modes::default()
        } else {
            o.modes
        };
        let discovery = o.discovery;
        let shared = Arc::new(Shared {
            options: o,
            backend: kind,
            course,
            tokenizer: tok,
            format,
            store,
            ring: Arc::new(Ring::new(bytes, teacher_only)?),
            replays: Mutex::new(VecDeque::new()),
            progress: Mutex::new(Progress {
                state: s,
                recent: [Recent::default(); MAX_GOALS],
                issue: None,
                assessing: false,
                discovery,
            }),
            modes: AtomicU8::new(modes.bits()),
            last_user: Mutex::new(Instant::now()),
            foreground: AtomicUsize::new(0),
            cancel: Arc::new(AtomicBool::new(false)),
            teacher_only,
            stride: AtomicU32::new(DEFAULT_STRIDE),
            overhead_ppm: AtomicU64::new(0),
            version: AtomicU64::new(1),
            dirty: AtomicBool::new(dirty),
            halt: AtomicBool::new(false),
            saving: Mutex::new(()),
            usage: Mutex::default(),
            last_save: Mutex::new(Instant::now()),
        });
        shared.update_capture(&shared.progress.lock().unwrap())?;
        shared.save()?;
        let worker = if shared.store.is_some() {
            let cpu = shared.clone();
            Some(
                threads::spawn_on(
                    thread::Builder::new().name("dfusion-cpu".into()).stack_size(1 << 20), move || cpu.worker(),
                )
                    .map_err(|e| format!("DFusion worker: {e}"))?,
            )
        } else {
            None
        };
        Ok(Self {
            shared,
            worker,
            trial: Mutex::new(None),
            idle: Mutex::new(()),
        })
    }
    pub fn save(&self) -> Result<(), String> {
        self.shared.save()
    }
    /// Called once after the server has released its device. An idle-only
    /// learner may still be waiting for the quiet period after the last
    /// reply. Finish short bursts here without replay, generation or an exam.
    pub(crate) fn finish_server(&self) -> Result<(), String> {
        let sh = &self.shared;
        sh.halt.store(true, Ordering::Release);
        self.wake();
        let start = Instant::now();
        // Enter train even when the queue looks empty. The worker could
        // have popped the final batch and still hold the progress lock.
        // TODO(rusty-bends-overhaul): consume only permitted examples from
        // the current epoch, stopping at the next validation boundary.
        while sh.foreground.load(Ordering::Acquire) == 0
            && sh.ring.enabled.load(Ordering::Acquire)
            && start.elapsed() < SHUTDOWN_TRAIN_BUDGET
        {
            match sh.train() {
                Ok(0) => break,
                Ok(_) => (),
                Err(e) => {
                    sh.fault(&e);
                    break;
                }
            }
        }
        let remaining = sh.ring.len();
        if remaining != 0 {
            eprintln!("[DFusion] discarding {remaining} untrained examples on shutdown");
        }
        self.save()
    }
    /// Call as soon as any foreground request enters the queue.
    pub fn interrupt(&self) {
        let s = &self.shared;
        *s.last_user.lock().unwrap() = Instant::now();
        s.cancel.store(true, Ordering::Release);
    }
    fn wake(&self) {
        if let Some(t) = &self.worker {
            t.thread().unpark()
        }
    }
    pub fn control(&self, action: &str, value: Option<&str>) -> Result<(), String> {
        if action == "save" {
            return self.save();
        }
        let sh = &self.shared;
        let mut p = sh.progress.lock().unwrap();
        if p.state.readonly && action != "modes" {
            return Err("a DFusion export is read-only".into());
        }
        match action {
            "modes" => {
                let m = Modes::parse(value.ok_or("missing DFusion modes")?)?;
                if p.state.readonly && (m.passive || m.idle || m.autonomous) {
                    return Err("a DFusion export is read-only".into());
                }
                if m.autonomous && sh.course.lessons.is_empty() {
                    return Err("DFusion autonomous mode needs a training set".into());
                }
                let previous = sh.modes();
                if ((previous.idle || previous.passive) && !(m.idle || m.passive))
                    || (previous.autonomous && !m.autonomous)
                {
                    // Never drain examples from a withdrawn source into a
                    // newly selected training mode.
                    sh.ring.invalidate();
                    sh.ring.clear();
                }
                sh.modes.store(m.bits(), Ordering::Release);
            }
            "discovery" => {
                p.discovery = Discovery::parse(value.unwrap_or(""))?;
            }
            "threshold" => {
                let changes = super::config::thresholds(value.ok_or("missing DFusion threshold")?)?;
                if let Some(name) = changes.keys().find(|k| !p.state.goals.contains_key(*k)) {
                    return Err(format!("DFusion category '{name}' has no evaluation suite. Only configured targets can change while serving"));
                }
                if changes.iter().all(|(k, v)| p.state.goals.get(k) == Some(v)) {
                    return Ok(());
                }
                if p.state.pending.is_some() {
                    return Err(
                        "promote or discard the staged DFusion candidate before editing thresholds"
                            .into(),
                    );
                }
                // No new labels are admitted here. Queued examples retain their
                // original group indices. A concurrent validation is cancelled
                // below and cannot publish against a different set of goals.
                p.state.goals.extend(changes);
                p.state.goals_id = sh.format.suite_id(Curriculum::suite_id(
                    &p.state.goals,
                    &sh.course.exams,
                    &sh.options,
                ));
                p.state.reset_validation();
            }
            "lock" => set_lock(&mut p.state, Lock::parse(value.unwrap_or(""))?)?,
            "promote" if sh.teacher_only => {
                return Err(
                    "resume DFusion on a single verifier lane to promote a candidate".into(),
                );
            }
            "promote" => p.state.promote()?,
            "rollback" => {
                let rank = p
                    .state
                    .active
                    .as_ref()
                    .map_or(sh.options.rank, |m| m.adapter.rank());
                p.state.rollback(rank)?;
                p.state.evaluated = p.state.steps;
            }
            "resume" => {
                if p.state.lock == Lock::Frozen {
                    return Err("unlock the DFusion checkpoint before resuming".into());
                }
                if p.state.pending.is_some() {
                    return Err("promote or discard the staged candidate first".into());
                }
                p.issue = None;
                p.state.reset_validation();
            }
            "discard" => {
                if p.state.lock == Lock::Frozen {
                    return Err("DFusion weights are frozen".into());
                }
                if p.state.pending.is_none() {
                    return Err("no staged DFusion candidate".into());
                }
                p.state.pending = None;
                if let Some(best) = p.state.active.clone() {
                    p.state.learner = best;
                } else {
                    p.state.learner =
                        Arc::new(Model::new(sh.backend, p.state.learner.adapter.rank())?)
                }
                p.state.reset_validation();
            }
            _ => return Err("unknown DFusion action".into()),
        }
        p.assessing = false;
        sh.version.fetch_add(1, Ordering::AcqRel);
        sh.ring.invalidate();
        sh.cancel.store(true, Ordering::Release);
        if !matches!(action, "modes" | "discovery") {
            p.recent.fill(Recent::default());
            sh.dirty.store(true, Ordering::Release)
        }
        let updated = sh.update_capture(&p);
        drop(p);
        updated.inspect_err(|e| sh.fault(e))?;
        self.wake();
        self.save()
    }
    pub fn status(&self) -> String {
        let sh = &self.shared;
        let p = sh.progress.lock().unwrap();
        let s = &p.state;
        let o = &sh.options;
        let number = |x: Option<f64>| x.map_or("null".into(), |n| format!("{n:.6}"));
        let goals = s.goals_json();
        let suggestions = if p.discovery == Discovery::Off {
            String::new()
        } else {
            LANGS
                .iter()
                .filter_map(|name| {
                    let n = s.metrics.get(&format!("seen.{name}"))?.requests;
                    (n >= o.discovery_min)
                        .then(|| format!(r#"{{"category":"code.{name}","requests":{n}}}"#))
                })
                .collect::<Vec<_>>()
                .join(",")
        };
        let active = s.active.as_ref().map_or(0, |m| m.adapter.rank());
        let usage = sh.usage.lock().unwrap();
        let staged = s.pending.as_ref().map_or(0, |m| m.adapter.rank());
        let issue = p
            .issue
            .as_ref()
            .map_or("null".to_owned(), |x| quote_json(x));
        format!(
            concat!(
                r#"{{"backend":"{}","teacher_only":{},"modes":"{}","discovery":"{}","discovery_min":{},"#,
                r#""source":"{}","lock":"{}","phase":"{}","read_only":{},"#,
                r#""rank":{},"active_rank":{},"max_rank":{},"steps":{},"updates":{},"learned":{},"#,
                r#""misses":{},"lessons":{},"trials":{},"promotions":{},"pending":{},"pending_rank":{},"#,
                r#""rollback":{},"rollback_rank_locked":{},"auto_rollbacks":{},"width":{},"buffer":{},"capacity":{},"dropped":{},"ram_limit":{},"#,
                r#""hbm_limit":{},"hbm_used":0,"head_bytes":{},"trainable_parameters":{},"min_speedup":{},"#,
                r#""stride":{},"capture_overhead":{},"background_seconds":{},"background_wh":{},"#,
                r#""idle_after_s":{},"autonomous_after_s":{},"#,
                r#""last_watts":{},"power_wait":{},"budget_exhausted":{},"goals":[{}],"#,
                r#""labelled":{},"detected":{},"unassigned":{},"specializations":[{}],"error":{}}}"#
            ),
            sh.backend.id(),
            sh.teacher_only,
            sh.modes().name(),
            p.discovery.name(),
            o.discovery_min,
            o.source.name(),
            s.lock.name(),
            p.mode(),
            s.readonly,
            s.learner.adapter.rank(),
            active,
            o.max_rank,
            s.steps,
            s.learner.adapter.steps(),
            s.learned,
            s.misses,
            s.lessons,
            s.trials,
            s.promotions,
            s.pending.is_some(),
            staged,
            s.rollback,
            s.rollback_changes_locked_rank(),
            s.auto_rollbacks,
            o.width.unwrap_or(7),
            sh.ring.len(),
            sh.ring.capacity,
            sh.ring.dropped.load(Ordering::Relaxed),
            o.ram,
            o.hbm,
            s.learner.size(),
            s.learner.adapter.parameters(),
            o.min_speedup,
            sh.stride.load(Ordering::Relaxed),
            sh.overhead_ppm.load(Ordering::Relaxed) as f64 / 1e6,
            usage.elapsed.as_secs_f64(),
            number(o.sensor.as_ref().map(|_| usage.wh)),
            o.idle_after.as_secs(),
            o.idle_after.max(o.auto_after).as_secs(),
            number(usage.last_watts),
            usage.high,
            !usage.available(o.auto_time, o.energy),
            goals,
            s.labelled,
            s.detected,
            s.unassigned,
            suggestions,
            issue
        )
    }
}

// TODO(rusty-bends-overhaul): one guard per queued or running request,
// including bypass and other models. Only the final drop can resume idle
// learning. Nested generation also uses a guard for standalone CLI calls.
pub(crate) struct Foreground<'a>(&'a Runtime);
impl Drop for Foreground<'_> {
    fn drop(&mut self) {
        self.0.interrupt();
        if self.0.shared.foreground.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.wake();
        }
    }
}

impl Runtime {
    pub(crate) fn foreground(&self) -> Foreground<'_> {
        self.shared.foreground.fetch_add(1, Ordering::AcqRel);
        self.interrupt();
        Foreground(self)
    }
    fn observation(&self, task: u8, explicit: Option<u8>, collect: bool) -> Observation {
        let s = &self.shared;
        Observation {
            ring: s.ring.clone(),
            course: s.course.clone(),
            tokenizer: s.tokenizer.clone(),
            task,
            explicit,
            collect,
        }
    }
    pub fn has_category(&self, key: &str) -> bool {
        self.shared
            .course
            .groups
            .iter()
            .any(|(name, _)| name == key)
    }
    fn request_group(&self, ids: &[i32], explicit: Option<u8>, live: bool) -> (u8, u32) {
        explicit.map_or_else(
            || {
                if live {
                    self.task(ids)
                } else {
                    (self.shared.course.group("all"), 0)
                }
            },
            |key| (key, 0),
        )
    }
    fn bypass(&self, state: &State, group: u8) -> bool {
        self.shared
            .course
            .groups
            .get(group as usize)
            .and_then(|(name, _)| state.metrics.get(name))
            .is_some_and(|d| d.bypass)
    }
    pub(crate) fn admission_version(&self) -> u64 {
        self.shared.version.load(Ordering::Acquire)
    }

    /// Used to label a request before it reaches the queue. A cold seed
    /// and a category routed to the target both run at K=0.
    pub(crate) fn uses_drafter(&self, ids: &[i32], request: Request<'_>) -> bool {
        let sh = &self.shared;
        let modes = sh.modes();
        if sh.teacher_only {
            return false;
        }
        if modes.disabled {
            return sh.backend != Backend::Seed;
        }
        let (task, _) = self.request_group(
            ids,
            request.category.map(|name| sh.course.group(name)),
            (modes.passive || modes.idle)
                && !request.media
                && request.current(self.admission_version()),
        );
        let p = sh.progress.lock().unwrap();
        (sh.backend != Backend::Seed || p.state.active.is_some()) && !self.bypass(&p.state, task)
    }
    fn task(&self, ids: &[i32]) -> (u8, u32) {
        let s = &self.shared;
        if s.course.groups[0].0 == "all" {
            return (0, 0);
        }
        if !s.options.source.prompts() {
            return (UNCLASSIFIED, 0);
        }
        s.course.prompt_intent(&s.tokenizer, ids)
    }
    /// The replay queue holds only explicitly authorized, bounded slices
    /// for a later teacher-forced replay. No token IDs enter the journal.
    fn enqueue_replay(&self, ids: &[i32], task: u8, version: u64) {
        let sh = &self.shared;
        let mut q = sh.replays.lock().unwrap();
        // The queue can stay enabled for synthetic lessons after live
        // collection was withdrawn. A producer must hold the original grant.
        if version != sh.version.load(Ordering::Acquire) || !sh.ring.enabled.load(Ordering::Acquire)
        {
            return;
        }
        for slice in ids.rchunks(MAX_PROMPT_ROWS).take(4) {
            if slice.len() <= 2 {
                continue;
            }
            if q.len() == MAX_REPLAYS {
                q.pop_front();
            }
            q.push_back(Replay {
                ids: slice.to_vec(),
                task,
            });
        }
    }

    /// Generate a text-only reply with this runtime.
    pub fn generate(
        &self,
        engine: &mut dyn GenEngine,
        ids: &[i32],
        params: &GenParams,
        label: Option<&str>,
        cancel: Option<&AtomicBool>,
        emit: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        self.generate_request(engine, ids, params, Request::text(label), GenerationCancel::Borrowed(cancel), emit)
    }

    /// A generation always pins one active head. The background learner
    /// never receives a mutable reference to that revision.
    pub(super) fn generate_request(
        &self,
        engine: &mut dyn GenEngine,
        ids: &[i32],
        params: &GenParams,
        request: Request<'_>,
        cancel: GenerationCancel<'_>,
        emit: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        let Request {
            category: label,
            media,
            ..
        } = request;
        let sh = &self.shared;
        let _guard = self.foreground();
        let o = &sh.options;
        let version = sh.version.load(Ordering::Acquire);
        let modes = sh.modes();
        let seed = sh.backend == Backend::Seed;
        if params.non_speculative || params.force_tokens.is_some() {
            return engine.generate_with_cancel(ids, params, cancel, emit);
        }
        let mut p = params.clone();
        if modes.disabled {
            if seed {
                p.non_speculative = true;
            }
            return engine.generate_with_cancel(ids, &p, cancel, emit);
        }
        if label.is_some_and(|name| !self.has_category(name)) {
            return Err("unknown DFusion category".into());
        }
        let live = (modes.passive || modes.idle) && request.current(version);
        let explicit = label.map(|v| sh.course.group(v));
        // TODO(rusty-bends-overhaul): no media sentinel or image prompt ID
        // can enter a prompt label, classifier, discovery pass or replay.
        let prompts = !media && o.source.prompts();
        let (task, tasks) = self.request_group(ids, explicit, live && !media);
        // Capture the ring epoch under the same lock as the permission
        // check. A mid-request mode change can revoke this tap, but cannot
        // enroll an old request in a newly authorized training session.
        let (tap, prompt_tap, capture, collect, skip, discovery) = {
            let progress = sh.progress.lock().unwrap();
            let s = &progress.state;
            let listen = live
                && version == sh.version.load(Ordering::Acquire)
                && !s.readonly
                && s.lock != Lock::Frozen
                && progress.issue.is_none();
            let collect = listen && progress.learning();
            let capture = listen && o.source.responses();
            let skip =
                self.bypass(s, task) && params.spec_k.is_none() && params.force_draft_k.is_none();
            let stride = if capture && collect && !seed {
                sh.stride.load(Ordering::Acquire)
            } else {
                0
            };
            let observation = capture.then(|| self.observation(task, explicit, collect));
            let tap = Tap::new(s.active.clone(), observation, stride, History::default())
                .with_limit((o.overhead * 1e6).round().max(1.) as u32);
            let prompt_tap = (sh.backend.uses_suffixes() && collect && prompts).then(|| {
                let obs = self.observation(task, explicit, true);
                Tap::new(None, Some(obs), 0, History::default())
            });
            (tap, prompt_tap, capture, collect, skip, progress.discovery)
        };
        let prompt_languages = if collect && discovery != Discovery::Off && prompts {
            let mut segments = Segments::default();
            segments.feed(&super::curriculum::prompt_tail(&sh.tokenizer, ids));
            segments.languages
        } else {
            0
        };
        if let Some(prompt_tap) = prompt_tap {
            prompt_tap.seed_labels(&ids[ids.len().saturating_sub(4096)..]);
        } else if collect && prompts {
            self.enqueue_replay(ids, task, version)
        }
        let fallback = seed
            && (p.temperature > 0. || p.host_picked())
            && (!engine.spec_info().is_some_and(|info| info.samples)
                || (p.host_picked()
                    && engine.spec().family != crate::model_spec::ModelFamily::Qwen35Dense));
        if skip || seed && (!tap.active || fallback) {
            p.non_speculative = true;
        } else if tap.active || capture && !seed {
            p.dfusion = Some(tap.clone());
        }
        let started = Instant::now();
        let r = engine.generate_with_cancel(ids, &p, cancel, emit)?;
        let elapsed = started.elapsed();
        if capture && version == sh.version.load(Ordering::Acquire) {
            if seed || (sh.backend == Backend::DFlash2 && r.drafted == 0) {
                if !request.cuts(&r) {
                    tap.seed_labels(&r.generated_tokens)
                }
            } else if sh.backend == Backend::DSpine && skip && collect && !r.stopped_by_cancel {
                // A slow category bypasses the verifier in the foreground.
                // Without a lattice it would stop getting any assistant-only
                // examples. Reconstruct it from the reply at the next idle gap.
                self.enqueue_replay(&r.generated_tokens, task, version);
            }
            let mut seen = tap.observed();
            if r.stopped_by_cancel {
                seen.unmatched.fill(0);
            }
            // One language can be present in the prompt and the reply.
            // Count it at most once per request, independent of block count.
            seen.languages |= prompt_languages;
            // If no per-block observer ran, only a confidently assigned
            // request label can receive the aggregate acceptance counts.
            if (task as usize) < MAX_GOALS
                && seen.unassigned == 0
                && seen.proposed.iter().all(|&v| v == 0)
            {
                seen.proposed[task as usize] = r.drafted.min(u32::MAX as u64) as u32;
                seen.accepted[task as usize] = r.draft_accepted.min(u32::MAX as u64) as u32;
            }
            // Count each proposal once for attribution, before task overlays.
            // An unlabelled fallback gets no credit for an inferred category.
            let total = r.drafted.min(u32::MAX as u64) as u32;
            if explicit.is_some() {
                seen.labelled = total;
                seen.unassigned = 0;
            } else if sh.course.groups[0].0 != "all" {
                seen.detected = seen
                    .proposed
                    .iter()
                    .copied()
                    .fold(0u32, u32::saturating_add)
                    .min(total);
                seen.unassigned = total - seen.detected;
            } else {
                seen.unassigned = 0;
            }
            // Request intent can overlap a segment label. Assign each
            // matching task the whole request once, never double count it.
            for i in 0..MAX_GOALS {
                if tasks & (1 << i) != 0 {
                    seen.proposed[i] = r.drafted.min(u32::MAX as u64) as u32;
                    seen.accepted[i] = r.draft_accepted.min(u32::MAX as u64) as u32;
                }
            }
            let decoding = Duration::try_from_secs_f64(r.decode_ms / 1000.)
                .ok()
                .filter(|t| !t.is_zero())
                .unwrap_or(elapsed);
            self.observe(seen, decoding, version, collect);
        } else if prompt_languages != 0 {
            // Prompt-only permission never admits assistant labels or rates.
            let seen = Observed {
                languages: prompt_languages,
                ..Observed::default()
            };
            self.observe(seen, elapsed, version, false);
        }
        Ok(r)
    }

    fn observe(&self, seen: Observed, total: Duration, version: u64, collect: bool) {
        let sh = &self.shared;
        let o = &sh.options;
        let mut p = sh.progress.lock().unwrap();
        if version != sh.version.load(Ordering::Acquire) {
            return;
        }
        if collect && !seen.elapsed.is_zero() {
            let ratio = seen.elapsed.as_secs_f64() / total.as_secs_f64().max(1e-9);
            sh.overhead_ppm
                .store((ratio * 1e6) as u64, Ordering::Release);
            let stride = sh.stride.load(Ordering::Acquire);
            let next = if ratio > o.overhead {
                (stride * 2).min(1024)
            } else if ratio < o.overhead / 3. && seen.frames >= 4 {
                (stride / 2).max(1)
            } else {
                stride
            };
            sh.stride.store(next, Ordering::Release);
        }
        p.state.labelled = p.state.labelled.saturating_add(u64::from(seen.labelled));
        p.state.detected = p.state.detected.saturating_add(u64::from(seen.detected));
        p.state.unassigned = p
            .state
            .unassigned
            .saturating_add(u64::from(seen.unassigned));
        let mut drift = false;
        let settled = p.state.status == SETTLED;
        for (i, (name, target)) in sh.course.groups.iter().enumerate() {
            let n = u64::from(seen.proposed[i]);
            if n == 0 {
                // A settled seed can otherwise sleep forever on a new
                // workload. Require two windows with no proposals in this
                // category. One long reply can supply at most one window.
                if settled && seen.unmatched[i] != 0 {
                    let recent = &mut p.recent[i];
                    recent.unmatched = recent
                        .unmatched
                        .saturating_add(u64::from(seen.unmatched[i]).min(DRIFT_SAMPLES));
                    drift |= recent.unmatched >= 2 * DRIFT_SAMPLES;
                }
                continue;
            }
            let a = u64::from(seen.accepted[i]);
            let target = *p.state.goals.get(name).unwrap_or(target);
            let data = p.state.metrics.entry(name.clone()).or_default();
            data.observe(a, n);
            if !settled {
                continue;
            }
            let floor = data.validation.unwrap_or(target).min(target);
            let recent = &mut p.recent[i];
            recent.unmatched = 0;
            recent.accepted = recent.accepted.saturating_add(a);
            recent.proposed = recent.proposed.saturating_add(n);
            if recent.proposed >= DRIFT_SAMPLES {
                let rate = recent.accepted as f64 / recent.proposed as f64;
                recent.low = if rate < floor * 0.85 {
                    recent.low.saturating_add(1)
                } else {
                    0
                };
                recent.accepted = 0;
                recent.proposed = 0;
                drift |= recent.low >= 2;
            }
        }
        if p.discovery != Discovery::Off {
            for (i, name) in LANGS.iter().enumerate() {
                if seen.languages & (1 << i) != 0 {
                    let entry = p.state.metrics.entry(format!("seen.{name}")).or_default();
                    entry.requests = entry.requests.saturating_add(1);
                }
            }
        }
        if drift && p.state.status == SETTLED {
            p.state.reset_validation();
            p.recent.fill(Recent::default());
            if let Err(e) = sh.update_capture(&p) {
                drop(p);
                sh.fault(&e);
                return;
            }
        }
        sh.dirty.store(true, Ordering::Release);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Job {
    Train,
    Validate,
    Replay,
    Lesson,
}

/// A batch command can run synthetic lessons on its already-open device.
/// It has no speculative verifier and must never receive a trial or replay.
enum Target<'a> {
    Engine(&'a mut dyn GenEngine),
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Batch {
        max_ctx: u64,
        generate: &'a mut dyn FnMut(Vec<i32>, GenParams) -> Result<GenReport, String>,
    },
}

impl Target<'_> {
    fn max_ctx(&self) -> u64 {
        match self {
            Self::Engine(engine) => engine.max_ctx(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Self::Batch { max_ctx, .. } => *max_ctx,
        }
    }
}

impl Runtime {
    fn next(&self, closing: bool, lessons: bool) -> Option<Job> {
        let sh = &self.shared;
        let m = sh.modes();
        let o = &sh.options;
        if !(m.idle || m.passive || m.autonomous) || sh.halt.load(Ordering::Acquire) {
            return None;
        }
        if !closing && !sh.quiet(o.idle_after) {
            return None;
        }
        let p = sh.progress.lock().unwrap();
        if !p.learning() {
            return None;
        }
        let hour = (SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
            / 3600
            % 24) as u8;
        let window = o.in_window(hour);
        let allowed = sh.usage.lock().unwrap().available(o.auto_time, o.energy);
        let autonomous = m.autonomous && window && allowed && (closing || sh.quiet(o.auto_after));
        if !sh.teacher_only && p.state.steps - p.state.evaluated >= o.interval {
            return (window && allowed && (m.passive || m.idle || autonomous))
                .then_some(Job::Validate);
        }
        if sh.ring.len() != 0 && (closing || m.idle || autonomous) {
            return Some(Job::Train);
        }
        if (m.passive || m.idle) && window && allowed && !sh.replays.lock().unwrap().is_empty() {
            return Some(Job::Replay);
        }
        (lessons && autonomous).then_some(Job::Lesson)
    }
    /// Cheap readiness check for an already resident server slot. This call
    /// neither wakes a parked engine nor makes a new device reservation.
    pub fn ready(&self) -> bool {
        match self.next(false, true) {
            Some(Job::Validate | Job::Lesson | Job::Replay) => true,
            Some(Job::Train) => !self.shared.may_train(),
            None => false,
        }
    }
    // Reset cancellation under the same slot lock used by wait tickets.
    pub(crate) fn arm_idle(&self) {
        self.shared.cancel.store(false, Ordering::Release);
    }
    pub fn run_idle(&self, eng: &mut dyn GenEngine) -> Result<bool, String> {
        self.run_job(&mut Target::Engine(eng), false, true)
            .map(|job| job.is_some())
    }
    /// A short-lived CLI process drains admitted examples before releasing
    /// its engine. Without an explicit time budget it runs one synthetic job.
    pub fn finish_cli(&self, eng: &mut dyn GenEngine) -> Result<(), String> {
        self.finish(&mut Target::Engine(eng))
    }

    fn finish(&self, eng: &mut Target<'_>) -> Result<(), String> {
        let mut lessons = true;
        while !crate::signals::term_requested() {
            let Some(job) = self.run_job(eng, true, lessons)? else {
                break;
            };
            if job == Job::Lesson && self.shared.options.auto_time.is_none() {
                lessons = false
            }
        }
        self.save()
    }
    fn run_job(
        &self,
        eng: &mut Target<'_>,
        closing: bool,
        lessons: bool,
    ) -> Result<Option<Job>, String> {
        let Ok(_exclusive) = self.idle.try_lock() else {
            return Ok(None);
        };
        let sh = &self.shared;
        if closing {
            sh.cancel.store(false, Ordering::Release)
        }
        if sh.cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        let version = sh.version.load(Ordering::Acquire);
        let Some(job) = self.next(closing, lessons) else {
            return Ok(None);
        };
        if job != Job::Train {
            let watts = sh.watts().inspect_err(|e| sh.fault(e))?;
            if !sh.usage.lock().unwrap().admit(watts, sh.options.power) {
                return Ok(None);
            }
            if sh.cancel.load(Ordering::Acquire) || sh.version.load(Ordering::Acquire) != version {
                return Ok(None);
            }
        }
        let start = Instant::now();
        let result = match (job, &mut *eng) {
            (Job::Train, _) => self.drain(),
            (Job::Validate, Target::Engine(engine)) => self.validate(*engine, version),
            (Job::Replay, Target::Engine(engine)) => self.replay(*engine, version),
            (Job::Lesson, target) => self.lesson(target, version),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            (_, Target::Batch { .. }) => Err("a Direct batch teacher cannot verify drafts".into()),
        };
        // A completed validation unblocks foreground samples already in
        // the queue. Synthetic-only jobs can also make a checkpoint dirty.
        self.wake();
        if job != Job::Train {
            let after = sh.watts().inspect_err(|e| sh.fault(e))?;
            sh.usage.lock().unwrap().charge(start.elapsed(), after);
        }
        if let Err(e) = result {
            if sh.cancel.load(Ordering::Acquire)
                && matches!(eng, Target::Engine(e) if !e.is_poisoned())
            {
                return Ok(None);
            }
            sh.fault(&e);
            return Err(e);
        }
        Ok(Some(job))
    }
    fn drain(&self) -> Result<(), String> {
        let sh = &self.shared;
        for _ in 0..32 {
            if sh.cancel.load(Ordering::Acquire) || sh.train()? == 0 {
                break;
            }
        }
        Ok(())
    }
    fn validate(&self, eng: &mut dyn GenEngine, version: u64) -> Result<(), String> {
        let sh = &self.shared;
        let mut trial = self.trial.lock().unwrap();
        if trial.as_ref().is_none_or(|(v, _)| *v != version) {
            let mut p = sh.progress.lock().unwrap();
            if version != sh.version.load(Ordering::Acquire) || !p.learning() {
                return Ok(());
            }
            p.assessing = true;
            *trial = Some((
                version,
                Trial::new(&p.state, &sh.course, sh.options.promotion),
            ));
        }
        let t = &mut trial.as_mut().unwrap().1;
        let complete = t.case(
            eng,
            &sh.tokenizer,
            &sh.format,
            &sh.course,
            sh.options.width.unwrap_or(7),
            sh.options.source,
            &sh.cancel,
        )?;
        if complete {
            let (_, t) = trial.take().unwrap();
            let mut p = sh.progress.lock().unwrap();
            if version != sh.version.load(Ordering::Acquire) {
                return Ok(());
            }
            p.assessing = false;
            t.finish(&mut p.state, &sh.course, &sh.options)?;
            p.recent.fill(Recent::default());
            sh.update_capture(&p)?;
            sh.dirty.store(true, Ordering::Release);
            drop(p);
            self.save()?;
        }
        Ok(())
    }
    fn replay(&self, eng: &mut dyn GenEngine, version: u64) -> Result<(), String> {
        let sh = &self.shared;
        let Some(item) = sh.replays.lock().unwrap().pop_front() else {
            return Ok(());
        };
        let tap = Tap::new(
            None,
            Some(self.observation(item.task, None, true)),
            1,
            History::default(),
        );
        if sh.cancel.load(Ordering::Acquire) || sh.version.load(Ordering::Acquire) != version {
            return Ok(());
        }
        let p = GenParams {
            dfusion: Some(tap),
            max_new: (item.ids.len() - 1) as u64,
            stop_on_eos: false,
            cache_prompt: false,
            force_tokens: Some(item.ids[1..].to_vec()),
            ..GenParams::default()
        };
        eng.generate_cancellable(&item.ids[..1], &p, Some(&sh.cancel), &mut |_| {})?;
        self.drain()
    }
    fn lesson(&self, eng: &mut Target<'_>, version: u64) -> Result<(), String> {
        let sh = &self.shared;
        let Prompt { group, text } = {
            let p = sh.progress.lock().unwrap();
            let priority: Vec<_> = sh
                .course
                .groups
                .iter()
                .map(|(key, target)| {
                    let target = p.state.goals.get(key).unwrap_or(target);
                    let current = p
                        .state
                        .metrics
                        .get(key)
                        .and_then(|m| m.validation)
                        .unwrap_or(0.);
                    (target - current).max(0.) / target
                })
                .collect();
            let lang = if p.discovery == Discovery::Auto {
                LANGS
                    .iter()
                    .enumerate()
                    .filter_map(|(i, name)| {
                        let count = p.state.metrics.get(&format!("seen.{name}"))?.requests;
                        (count >= sh.options.discovery_min).then_some((count, i))
                    })
                    .max()
                    .map(|(_, id)| id)
            } else {
                None
            };
            sh.course
                .lesson(p.state.lessons, &priority, lang)
                .ok_or("missing DFusion lessons")?
        };
        let ids = sh.format.encode(&sh.tokenizer, &text)?;
        if ids.is_empty() || ids.len() as u64 + 112 > eng.max_ctx() {
            return Err("DFusion lesson does not fit the model context".into());
        }
        let seed = sh.backend == Backend::Seed;
        let tap = Tap::new(
            None,
            Some(self.observation(group, Some(group), true)),
            1,
            History::default(),
        );
        if sh.cancel.load(Ordering::Acquire) || sh.version.load(Ordering::Acquire) != version {
            return Ok(());
        }
        let p = GenParams {
            dfusion: (!seed).then(|| tap.clone()),
            non_speculative: seed,
            max_new: sh.format.output_for(ids.len() as u64, eng.max_ctx()),
            cache_prompt: false,
            extra_eos_ids: sh.tokenizer.token_id("<|im_end|>").into_iter().collect(),
            ..GenParams::default()
        };
        let r = match eng {
            Target::Engine(e) if sh.teacher_only => lanes::lesson(*e, ids, p, sh.cancel.clone())?,
            Target::Engine(e) => e.generate_cancellable(&ids, &p, Some(&sh.cancel), &mut |_| {})?,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Target::Batch { generate, .. } => generate(ids, p)?,
        };
        if r.stopped_by_cancel || version != sh.version.load(Ordering::Acquire) {
            return Ok(());
        }
        if seed {
            tap.seed_labels(&r.generated_tokens)
        } else if r.generated_tokens.len() > 1 && tap.observed().frames == 0 {
            return Err(format!(
                "no {} supervision arrived from the verifier",
                sh.backend.id()
            ));
        }
        let mut p = sh.progress.lock().unwrap();
        if version != sh.version.load(Ordering::Acquire) {
            return Ok(());
        }
        p.state.lessons = p.state.lessons.saturating_add(1);
        sh.dirty.store(true, Ordering::Release);
        drop(p);
        self.drain()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        dfusion::{checkpoint::inspect, export, Arguments},
        json::parse_json,
        model_spec::ModelSpec,
        tokenizer::test_tokenizer,
    };
    use std::{fs, path::PathBuf};

    struct Lab(PathBuf);
    impl Lab {
        fn new() -> Self {
            // a per-process sequence number as well as the time: tests running at once can
            // read the same clock value
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "dfusion-runtime-{}-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
        fn options(&self, modes: &str) -> Options {
            let mut args = Arguments::default();
            args.set(
                "--dfusion-file",
                self.0.join("test.dfusion").display().to_string(),
            )
            .unwrap();
            args.set("--dfusion-modes", modes.into()).unwrap();
            args.set("--dfusion-max-rank", "8".into()).unwrap();
            args.set("--dfusion-ram", "10MiB".into()).unwrap();
            args.finish().unwrap().unwrap()
        }
        fn runtime(&self, o: Options) -> Runtime {
            self.owner(o, false)
        }
        fn owner(&self, o: Options, teacher_only: bool) -> Runtime {
            self.try_owner(o, teacher_only).unwrap()
        }
        fn try_owner(&self, o: Options, teacher_only: bool) -> Result<Runtime, String> {
            Runtime::create_with_format(
                o,
                Binding {
                    kind: Backend::Seed,
                    vocab: 256,
                    digest: [3; 32],
                    needs: None,
                },
                Arc::new(test_tokenizer(&[])),
                PromptFormat::Default,
                teacher_only,
                4096,
            )
        }
    }
    impl Drop for Lab {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Default)]
    struct Teacher {
        counter: usize,
        plain: usize,
        drift: bool,
        interrupt: bool,
        adaptive: bool,
    }
    impl GenEngine for Teacher {
        fn spec(&self) -> &ModelSpec {
            unreachable!()
        }
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn max_ctx(&self) -> u64 {
            4096
        }
        fn generate_cancellable(
            &mut self,
            _: &[i32],
            p: &GenParams,
            cancel: Option<&AtomicBool>,
            emit: &mut dyn FnMut(i32),
        ) -> Result<GenReport, String> {
            self.counter += 1;
            self.plain += p.non_speculative as usize;
            if self.interrupt {
                if let Some(c) = cancel {
                    c.store(true, Ordering::Release)
                }
                return Ok(GenReport {
                    stopped_by_cancel: true,
                    ..GenReport::default()
                });
            }
            let seq = b"abcdef";
            let mut r = GenReport {
                decode_ms: 20.,
                ..GenReport::default()
            };
            let n = p.max_new as usize;
            while r.generated_tokens.len() < n {
                let i = r.generated_tokens.len();
                let tok = seq[i % seq.len()] as i32;
                if i != 0 {
                    r.launches += 1;
                    if let Some(tap) = &p.dfusion {
                        let chain = if self.adaptive {
                            tap.seed_or_anchor(&r.generated_tokens, 8)?
                        } else {
                            tap.seed_chain(&r.generated_tokens, 8)?
                        };
                        r.drafted += (chain.len() - 1) as u64;
                        for (j, &id) in chain[1..].iter().enumerate() {
                            if i + j + 1 >= n || id != seq[(i + j) % seq.len()] as i32 {
                                break;
                            }
                            r.draft_accepted += 1;
                            r.generated_tokens.push(id);
                            emit(id);
                        }
                    }
                }
                let token = if self.drift && p.dfusion.is_some() {
                    0
                } else if p.dfusion.is_some() {
                    seq[r.generated_tokens.len() % seq.len()] as i32
                } else {
                    tok
                };
                r.generated_tokens.push(token);
                emit(token);
            }
            Ok(r)
        }
    }
    #[test]
    fn teachers_cannot_promote_pending_heads_or_use_inference_only_exports() {
        let lab = Lab::new();
        let mut o = lab.options("idle");
        o.promotion = Promotion::Restart;
        {
            let rt = lab.runtime(o.clone());
            let mut p = rt.shared.progress.lock().unwrap();
            p.state.pending = Some(p.state.learner.clone());
            rt.shared.dirty.store(true, Ordering::Release);
        }
        {
            let rt = lab.owner(o.clone(), true);
            assert!(rt.control("promote", None).is_err());
            let p = rt.shared.progress.lock().unwrap();
            assert!(p.state.active.is_none() && p.state.pending.is_some());
        }
        {
            let rt = lab.runtime(o.clone());
            assert!(rt.shared.progress.lock().unwrap().state.active.is_some());
        }
        let head = lab.0.join("seed.dfusion-head");
        export(&o.file, &head).unwrap();
        o.file = head;
        assert!(lab
            .try_owner(o.clone(), true)
            .is_err_and(|e| e.contains("resumable")));
        let rt = lab.runtime(o);
        assert!(rt.shared.progress.lock().unwrap().state.readonly);
    }

    #[test]
    fn ignore_eos_excludes_the_whole_turn_from_single_and_lane_training() {
        let prompt = [3, 4, 5];
        for lanes in [false, true] {
            let lab = Lab::new();
            let mut o = lab.options("idle");
            o.source = super::super::config::Source::Both;
            let rt = lab.owner(o, lanes);
            let mut engine = Teacher::default();
            for stop_on_eos in [false, true] {
                let request = Request {
                    admission: Some(rt.admission_version()),
                    ..Request::text(Some("all"))
                }
                .for_turn(stop_on_eos);
                let params = GenParams {
                    max_new: 12,
                    stop_on_eos,
                    ..Default::default()
                };
                if lanes {
                    let capture = rt.lane_capture(&prompt, request);
                    assert_eq!(capture.is_some(), stop_on_eos);
                    if let Some(capture) = capture {
                        capture.finish(&prompt, &[engine.generate_cancellable(
                            &prompt, &params, None, &mut |_| {},
                        )]);
                    }
                } else {
                    let report = rt.generate_request(
                        &mut engine, &prompt, &params, request, GenerationCancel::Borrowed(None), &mut |_| {},
                    ).unwrap();
                    assert_eq!(report.generated_tokens.len(), 12);
                }
                // Two prompt labels and eleven reply labels only for the control.
                assert_eq!(rt.shared.ring.len(), if stop_on_eos { 13 } else { 0 });
                assert!(rt.shared.replays.lock().unwrap().is_empty());
            }
        }
    }

    #[test]
    fn lane_capture_is_per_choice_revocable_and_deferred_until_real_verification() {
        use super::super::config::Source;
        let lab = Lab::new();
        let mut o = lab.options("idle");
        o.interval = 3;
        o.source = Source::Both;
        let rt = lab.owner(o.clone(), true);
        let ids = [3, 4, 5];
        let reports = [
            Ok(GenReport {
                generated_tokens: vec![6, 7, 8],
                ..Default::default()
            }),
            Err("rejected".into()),
            Ok(GenReport {
                generated_tokens: vec![9, 10, 11],
                ..Default::default()
            }),
        ];
        let queued = Request {
            admission: Some(rt.admission_version()),
            ..Request::text(None)
        };
        let stale = rt.lane_capture(&ids, queued).unwrap();
        rt.control("modes", Some("paused")).unwrap();
        assert!(rt.lane_capture(&ids, Request::text(None)).is_none());
        rt.control("modes", Some("idle")).unwrap();
        assert!(rt.lane_capture(&ids, queued).is_none());
        stale.finish(&ids, &reports);
        assert_eq!(rt.shared.ring.len(), 0);
        rt.lane_capture(&ids, Request::text(None))
            .unwrap()
            .finish(&ids, &reports);
        // One prompt and two independent replies. Never join their histories.
        assert_eq!(rt.shared.ring.len(), 6);
        // A reply that was cut, by its client or by a stop of the server, is no example. One that the server
        // ended at a stop string is: the engine reports both alike. A choice that was whole before the cut is.
        let early = Ok(GenReport { generated_tokens: vec![12, 13, 14], stopped_by_cancel: true, ..Default::default() });
        let flag = AtomicBool::new(true);
        rt.lane_capture(&ids, Request::text(None).cut_by(&flag)).unwrap().finish(&ids, std::slice::from_ref(&early));
        assert_eq!(rt.shared.ring.len(), 6);
        rt.lane_capture(&[-1; 3], Request::new(None, true).cut_by(&flag)).unwrap().finish(&[-1; 3], &[early.clone(), reports[0].clone()]);
        assert_eq!(rt.shared.ring.len(), 8);
        flag.store(false, Ordering::Relaxed);
        rt.lane_capture(&[-1; 3], Request::new(None, true).cut_by(&flag)).unwrap().finish(&[-1; 3], &[early]);
        assert_eq!(rt.shared.ring.len(), 10);
        rt.lane_capture(&[-1; 3], Request::new(None, true))
            .unwrap()
            .finish(&[-1; 3], &reports);
        assert_eq!(rt.shared.ring.len(), 14);
        assert!(!rt.uses_drafter(&ids, Request::text(None)));
        let mut eng = Teacher::default();
        rt.finish_cli(&mut eng).unwrap();
        assert_eq!(eng.counter, 0);
        {
            let progress = rt.shared.progress.lock().unwrap();
            assert_eq!(progress.state.steps, 14);
            assert_eq!(progress.state.evaluated, 0);
            assert_eq!(progress.state.trials, 0);
            assert!(progress.state.active.is_none());
        }
        drop(rt);
        let single = lab.runtime(o);
        assert_eq!(single.next(true, false), Some(Job::Validate));
    }

    #[test]
    fn simultaneous_lane_completions_keep_independent_examples() {
        const LANES: usize = 16;
        const ROUNDS: usize = 8;
        const TOKENS: usize = 192;
        let lab = Lab::new();
        let mut options = lab.options("idle");
        options.ram = 32 << 20;
        let rt = lab.owner(options, true);
        let _foreground = rt.foreground();
        let barrier = std::sync::Barrier::new(LANES);
        thread::scope(|scope| {
            for lane in 0..LANES {
                let rt = &rt;
                let barrier = &barrier;
                scope.spawn(move || {
                    let ids = [32 + lane as i32; TOKENS];
                    for _ in 0..ROUNDS {
                        let capture = rt.lane_capture(&[1, 2], Request::text(None)).unwrap();
                        barrier.wait();
                        capture.replies(&[1, 2], std::iter::once(ids.as_slice()));
                    }
                });
            }
        });
        let ring = &rt.shared.ring;
        let expected = LANES * ROUNDS * (TOKENS - 1);
        assert!(ring.capacity > expected);
        let labels = ring.pop(expected);
        assert_eq!(ring.dropped.load(Ordering::Acquire), 0);
        assert_eq!(labels.len(), expected);
        let mut counts = [0; LANES];
        for sample in labels {
            assert!(!sample.history.ids().is_empty());
            assert!(sample.history.ids().iter().all(|&id| id == sample.target));
            counts[sample.target as usize - 32] += 1;
        }
        assert_eq!(counts, [ROUNDS * (TOKENS - 1); LANES]);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn standalone_batch_trains_and_drains_before_reopening_as_a_seed() {
        let lab = Lab::new();
        let mut o = lab.options("idle,autonomous");
        o.interval = 2;
        let batch = BatchTeacher {
            runtime: lab.owner(o.clone(), true),
            max_ctx: 4096,
        };
        let fg = batch.foreground();
        let tail = batch.prompt(&[3; 5120], |x| x);
        assert!(tail.is_empty(), "assistant-only source retained the prompt");
        batch.observe(&tail, &[9, 11, 19]);
        assert_eq!(batch.runtime.shared.ring.len(), 2);
        drop(fg);
        let mut steps = 0;
        batch
            .finish_steps(|first| {
                steps += 1;
                if steps == 1 {
                    let (ids, p) = first.unwrap();
                    assert!(!ids.is_empty() && p.non_speculative && p.dfusion.is_none());
                    return Ok(vec![]);
                }
                assert!(first.is_none());
                Ok(vec![(
                    0,
                    GenReport {
                        generated_tokens: vec![17, 19, 23, 29],
                        ..Default::default()
                    },
                )])
            })
            .unwrap();
        assert_eq!(steps, 2);
        drop(batch);
        let single = lab.runtime(o);
        let p = single.shared.progress.lock().unwrap();
        assert_eq!((p.state.steps, p.state.lessons, p.state.trials), (5, 1, 0));
        drop(p);
        assert_eq!(single.next(true, false), Some(Job::Validate));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn standalone_batch_bounds_each_prompt_and_never_joins_replies() {
        let lab = Lab::new();
        let mut o = lab.options("idle");
        o.source = super::super::config::Source::Both;
        let batch = BatchTeacher {
            runtime: lab.owner(o, true),
            max_ctx: 8192,
        };
        let fg = batch.foreground();
        let mut ids = vec![1u32; 4097];
        ids[0] = 3;
        let tail = batch.prompt(&ids, |x| x as i32);
        assert_eq!(tail, vec![1; 4096]);
        batch.observe(&tail, &[2, 3]);
        assert_eq!(batch.runtime.shared.ring.len(), 4096);
        drop(fg);
        batch
            .finish(|_, _| panic!("idle mode requested a lesson"))
            .unwrap();
        assert_eq!(batch.runtime.shared.ring.len(), 0);
    }

    #[test]
    fn bypassed_dspine_learns_only_from_permitted_replies_at_idle() {
        use super::super::config::Source;
        for source in [
            Source::Assistant,
            Source::Both,
            Source::Prompts,
            Source::Synthetic,
        ] {
            let lab = Lab::new();
            let mut o = lab.options("idle");
            o.source = source;
            let rt = Runtime::create_with_format(
                o,
                Binding {
                    kind: Backend::DSpine,
                    vocab: 256,
                    digest: [7; 32],
                    needs: None,
                },
                Arc::new(test_tokenizer(&[])),
                PromptFormat::Default,
                false,
                4096,
            )
            .unwrap();
            rt.shared
                .progress
                .lock()
                .unwrap()
                .state
                .metrics
                .entry("all".into())
                .or_default()
                .bypass = true;
            let mut eng = Teacher::default();
            let mut p = GenParams {
                max_new: 300,
                ..Default::default()
            };
            let result = rt
                .generate_request(
                    &mut eng,
                    &[-1, -2, 257],
                    &p,
                    Request::new(Some("all"), true),
                    GenerationCancel::Borrowed(None),
                    &mut |_| {},
                )
                .unwrap();
            assert_eq!(eng.plain, 1);
            assert_eq!(eng.counter, 1);
            {
                let q = rt.shared.replays.lock().unwrap();
                if source.responses() {
                    assert_eq!(q.len(), 4);
                    let tail = result.generated_tokens.rchunks(MAX_PROMPT_ROWS);
                    for (replay, expected) in q.iter().zip(tail) {
                        assert_eq!(replay.ids, expected);
                    }
                } else {
                    assert!(q.is_empty());
                }
            }
            rt.control("modes", Some("paused")).unwrap();
            rt.control("modes", Some("idle")).unwrap();
            p.non_speculative = true;
            rt.generate(&mut eng, &[1, 2, 3], &p, None, None, &mut |_| {})
                .unwrap();
            assert!(rt.shared.replays.lock().unwrap().is_empty());
        }
    }

    #[test]
    fn a_resumed_choice_cannot_replay_old_prompts_or_assistant_text() {
        let lab = Lab::new();
        let mut o = lab.options("idle");
        o.source = super::super::config::Source::Both;
        let rt = Runtime::create_with_format(
            o,
            Binding {
                kind: Backend::DSpine,
                vocab: 256,
                digest: [7; 32],
                needs: None,
            },
            Arc::new(test_tokenizer(&[])),
            PromptFormat::Default,
            false,
            4096,
        )
        .unwrap();
        rt.shared
            .progress
            .lock()
            .unwrap()
            .state
            .metrics
            .entry("all".into())
            .or_default()
            .bypass = true;
        let admit = || Request {
            admission: Some(rt.admission_version()),
            ..Request::text(Some("all"))
        };
        let run = |request| {
            let mut eng = Teacher::default();
            rt.generate_request(
                &mut eng,
                &[4, 5, 6],
                &GenParams {
                    max_new: 12,
                    ..Default::default()
                },
                request,
                GenerationCancel::Borrowed(None),
                &mut |_| {},
            )
            .unwrap();
            assert_eq!(eng.plain, 1);
            rt.shared.replays.lock().unwrap().len()
        };
        let request = admit();
        rt.control("save", None).unwrap();
        assert_eq!(run(request), 2);
        rt.control("modes", Some("paused")).unwrap();
        rt.control("modes", Some("idle")).unwrap();
        assert_eq!(run(request), 0);
        assert_eq!(run(admit()), 2);
    }

    #[test]
    fn direct_media_prompts_are_never_replayed_or_classified() {
        use super::super::config::Source;
        for (source, expected) in [(Source::Prompts, 0), (Source::Both, 23)] {
            let lab = Lab::new();
            let mut o = lab.options("idle");
            o.source = source;
            o.discovery = Discovery::Suggest;
            let rt = lab.runtime(o);
            let mut eng = Teacher::default();
            rt.generate_request(
                &mut eng,
                &[-1, -2, 257],
                &GenParams {
                    max_new: 24,
                    ..Default::default()
                },
                Request::new(None, true),
                GenerationCancel::Borrowed(None),
                &mut |_| {},
            )
            .unwrap();
            assert_eq!(rt.shared.ring.len(), expected);
            assert!(rt.shared.replays.lock().unwrap().is_empty());
            rt.finish_cli(&mut eng).unwrap();
            assert_eq!(
                rt.shared.progress.lock().unwrap().state.steps,
                expected as u64
            );
        }
    }

    #[test]
    fn checkpoint_binds_the_selected_tokenizer_and_its_special_tokens() {
        let lab = Lab::new();
        let root = &lab.0;
        let id = || Binding::new(root, None, Backend::Seed, 256, "bf16");
        fs::write(root.join("config.json"), "{}").unwrap();
        fs::write(root.join("weights.safetensors"), b"weights").unwrap();
        assert!(id().is_err());
        let compat = root.join("tokenizer-compat");
        fs::create_dir(&compat).unwrap();
        fs::write(compat.join("tokenizer.json"), "fallback").unwrap();
        let fallback = id().unwrap();
        fs::write(root.join("tiktoken.model"), "ranks").unwrap();
        let basic = id().unwrap();
        assert_ne!(basic, fallback);
        fs::write(compat.join("tokenizer.json"), "ignored").unwrap();
        assert_eq!(id().unwrap(), basic);
        fs::write(compat.join("tokenizer_config.json"), "specials").unwrap();
        let extended = id().unwrap();
        assert_ne!(extended, basic);
        fs::write(root.join("tokenizer_config.json"), "primary").unwrap();
        let primary = id().unwrap();
        assert_ne!(primary, extended);
        fs::write(root.join("tiktoken.model"), "other").unwrap();
        assert_ne!(id().unwrap(), primary);
        fs::write(root.join("tokenizer.json"), "own").unwrap();
        let own = id().unwrap();
        fs::write(root.join("tiktoken.model"), "unused").unwrap();
        assert_eq!(id().unwrap(), own);
    }

    fn run(rt: &Runtime, eng: &mut Teacher) -> GenReport {
        let mut emitted = Vec::new();
        let r = rt
            .generate(
                eng,
                &[200, 201, 202, 203],
                &GenParams {
                    max_new: 24,
                    ..GenParams::default()
                },
                None,
                None,
                &mut |t| emitted.push(t),
            )
            .unwrap();
        assert_eq!(emitted, r.generated_tokens);
        r
    }
    #[test]
    fn a_wakeup_preserves_the_cooldown_until_the_engine_is_quiet() {
        let ms = Duration::from_millis;
        assert_eq!(Shared::batch_delay(true, true, ms(0), ms(80)), ms(80));
        assert_eq!(Shared::batch_delay(true, false, ms(300), ms(80)), ms(80));
        assert_eq!(Shared::batch_delay(true, false, ms(30), ms(80)), ms(30));
        assert_eq!(Shared::batch_delay(false, false, ms(300), ms(0)), ms(300));
        assert_eq!(Shared::batch_delay(true, false, ms(0), ms(80)), ms(0));
    }
    #[test]
    fn overlapping_requests_hold_off_idle_learning_until_the_last_exit() {
        let lab = Lab::new();
        let mut o = lab.options("idle,autonomous");
        o.auto_after = Duration::ZERO;
        o.idle_after = Duration::ZERO;
        let rt = lab.runtime(o);
        assert!(rt.ready());
        let first = rt.foreground();
        let second = rt.foreground();
        assert!(!rt.ready());
        assert!(rt.shared.cancel.load(Ordering::Acquire));
        drop(first);
        assert!(!rt.shared.may_train());
        assert!(!rt.ready());
        drop(second);
        assert!(rt.shared.may_train());
        assert!(rt.ready());
    }
    /// Waits until the worker has trained on `steps` labels and lost none. The limit only ends a
    /// test whose worker never gets there: a loaded host may take seconds to run it.
    fn wait_for_steps(sh: &Shared, steps: u64) {
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            let now = sh.progress.lock().unwrap().state.steps;
            if now == steps {
                return;
            }
            assert_eq!(sh.ring.dropped.load(Ordering::Acquire), 0);
            assert!(now < steps && Instant::now() < deadline, "the worker is at {now} of {steps} steps");
            thread::park_timeout(Duration::from_millis(1));
        }
    }
    #[test]
    fn waking_the_worker_does_not_split_or_lose_a_verified_group() {
        let lab = Lab::new();
        let rt = lab.runtime(lab.options("paused"));
        let sh = &rt.shared;
        let _request = rt.foreground();
        for cycle in 1..=8 {
            rt.control("modes", Some("idle")).unwrap();
            let tap = Tap::new(
                None,
                Some(rt.observation(0, None, true)),
                0,
                History::default(),
            );
            tap.seed_labels(&[10, 11, 12, 13, 14, 15, 16, 17, 18]);
            assert_eq!(sh.ring.len(), 8);
            assert_eq!(sh.train().unwrap(), 0);
            rt.control("modes", Some("passive")).unwrap();
            wait_for_steps(sh, cycle * 8);
            assert_eq!(sh.ring.len(), 0);
            rt.control("modes", Some("paused")).unwrap();
        }
        assert_eq!(sh.ring.dropped.load(Ordering::Acquire), 0);
    }
    #[test]
    fn passive_worker_receives_multi_chunk_seed_replies_in_full() {
        let lab = Lab::new();
        let mut options = lab.options("passive");
        options.idle_after = Duration::ZERO;
        let rt = lab.runtime(options);
        let sh = &rt.shared;
        // First let the worker start and consume a single block. Each
        // subsequent reply wakes it from an empty queue.
        let mut expected = 0;
        for n in std::iter::once(9).chain([192; 18]) {
            let tap = Tap::new(
                None,
                Some(rt.observation(0, None, true)),
                0,
                History::default(),
            );
            tap.seed_labels(&[17; 192][..n]);
            expected += (n - 1) as u64;
            wait_for_steps(sh, expected);
            assert_eq!(sh.ring.len(), 0);
        }
        assert_eq!(sh.ring.dropped.load(Ordering::Acquire), 0);
    }
    #[test]
    fn server_shutdown_finishes_the_last_idle_reply_before_the_quiet_period() {
        for teacher_only in [false, true] {
            let lab = Lab::new();
            let mut o = lab.options("idle");
            o.idle_after = Duration::from_secs(3600);
            let rt = lab.owner(o.clone(), teacher_only);
            let tap = Tap::new(
                None,
                Some(rt.observation(0, None, true)),
                0,
                History::default(),
            );
            tap.seed_labels(&[17; 64]);
            assert_eq!(rt.shared.ring.len(), 63);
            rt.save().unwrap();
            assert_eq!(rt.shared.progress.lock().unwrap().state.steps, 0);
            rt.finish_server().unwrap();
            assert_eq!(rt.shared.ring.len(), 0);
            drop(rt);
            let reopened = lab.runtime(o);
            let p = reopened.shared.progress.lock().unwrap();
            assert_eq!((p.state.steps, p.state.trials, p.state.lessons), (63, 0, 0));
            assert_eq!(reopened.shared.ring.len(), 0);
        }
    }
    #[test]
    fn server_shutdown_respects_opt_out_and_the_verification_boundary() {
        for (action, value, expected) in [
            ("modes", "paused", 0),
            ("modes", "disabled", 0),
            ("lock", "frozen", 0),
            ("modes", "autonomous", 0),
            ("modes", "idle", 11),
        ] {
            let lab = Lab::new();
            let mut o = lab.options("idle");
            o.interval = 11;
            let rt = lab.runtime(o.clone());
            run(&rt, &mut Teacher::default());
            assert_eq!(rt.shared.ring.len(), 23);
            rt.control(action, Some(value)).unwrap();
            rt.finish_server().unwrap();
            assert_eq!(rt.shared.ring.len(), if expected == 11 { 12 } else { 0 });
            drop(rt);
            let reopened = lab.runtime(o);
            let p = reopened.shared.progress.lock().unwrap();
            assert_eq!(
                (p.state.steps, p.state.trials, p.state.lessons),
                (expected, 0, 0)
            );
            assert_eq!(reopened.shared.ring.len(), 0);
        }
    }
    #[test]
    fn shutdown_never_updates_the_head_under_review_or_during_a_request() {
        for assessing in [false, true] {
            let lab = Lab::new();
            let rt = lab.runtime(lab.options("idle"));
            run(&rt, &mut Teacher::default());
            let _request = (!assessing).then(|| rt.foreground());
            rt.shared.progress.lock().unwrap().assessing = assessing;
            rt.finish_server().unwrap();
            let p = rt.shared.progress.lock().unwrap();
            assert_eq!((p.state.steps, rt.shared.ring.len()), (0, 23));
        }
    }
    #[test]
    fn independent_modes_checkpoint_across_runs_without_persisting_samples() {
        let lab = Lab::new();
        let mut eng = Teacher::default();
        let o = lab.options("idle");
        let path = o.file.clone();
        {
            let rt = lab.runtime(o.clone());
            run(&rt, &mut eng);
            assert_eq!(rt.shared.ring.len(), 23);
            rt.control("modes", Some("paused")).unwrap();
            assert_eq!(rt.shared.ring.len(), 0);
            rt.control("modes", Some("idle")).unwrap();
            run(&rt, &mut eng);
            rt.finish_cli(&mut eng).unwrap();
            assert_eq!(
                parse_json(&rt.status())
                    .unwrap()
                    .get("steps")
                    .unwrap()
                    .as_u64(),
                Some(23)
            );
        }
        let original = fs::read(&path).unwrap();
        assert!(!original.windows(6).any(|s| s == b"abcdef"));
        {
            let rt = lab.runtime(lab.options("autonomous"));
            run(&rt, &mut eng);
            assert_eq!(rt.shared.ring.len(), 0);
            rt.finish_cli(&mut eng).unwrap();
            rt.control("lock", Some("frozen")).unwrap();
        }
        let meta = parse_json(&inspect(&path).unwrap()).unwrap();
        assert_eq!(meta.get("steps").unwrap().as_u64(), Some(23 + 95));
        assert_eq!(meta.get("lessons").unwrap().as_u64(), Some(1));
        assert_eq!(meta.get("phase").unwrap().as_str(), Some("frozen"));
        assert_eq!(meta.get("active_rank").unwrap().as_u64(), Some(0));
        let goals = meta.get("goals").unwrap().as_array().unwrap();
        assert_eq!(goals.len(), 1);
        assert_eq!(goals[0].get("category").unwrap().as_str(), Some("all"));
        assert_eq!(
            goals[0].get("target").unwrap().as_f64(),
            Some(o.goals["all"])
        );
        {
            let rt = lab.runtime(lab.options("passive,idle"));
            run(&rt, &mut eng);
            assert_eq!(rt.shared.ring.len(), 0);
            rt.control("lock", Some("fixed")).unwrap();
            run(&rt, &mut eng);
            rt.finish_cli(&mut eng).unwrap();
            assert_eq!(rt.shared.progress.lock().unwrap().state.steps, 23 + 95 + 23);
        }
        assert_eq!(eng.counter, eng.plain);
    }
    #[test]
    fn switching_modes_preserves_goals_and_staged_results_across_restarts() {
        let lab = Lab::new();
        {
            let mut o = lab.options("idle");
            o.goals = super::super::config::thresholds("code=80%,prose=35%").unwrap();
            o.explicit_goals = true;
            let rt = lab.runtime(o);
            let mut p = rt.shared.progress.lock().unwrap();
            p.state.pending = Some(p.state.learner.clone());
            rt.shared.dirty.store(true, Ordering::Release);
        }
        {
            let rt = lab.runtime(lab.options("autonomous"));
            assert_eq!(rt.shared.options.goals["prose"], 0.35);
            assert!(rt.has_category("code"));
            assert!(rt.shared.progress.lock().unwrap().state.pending.is_some());
        }
        {
            let mut o = lab.options("passive");
            o.explicit_goals = true;
            let rt = lab.runtime(o);
            assert!(rt.has_category("all"));
            assert!(rt.shared.progress.lock().unwrap().state.pending.is_none());
        }
        let mut o = lab.options("paused");
        o.rank = 4;
        o.explicit_rank = true;
        assert!(Runtime::create(
            o,
            Binding {
                kind: Backend::Seed,
                vocab: 256,
                digest: [3; 32],
                needs: None,
            },
            Arc::new(test_tokenizer(&[]))
        )
        .err()
        .unwrap()
        .contains("created at rank"));
    }
    #[test]
    fn updating_a_shared_model_never_mutates_the_serving_copy() {
        let lab = Lab::new();
        let rt = lab.runtime(lab.options("idle"));
        let mut eng = Teacher::default();
        run(&rt, &mut eng);
        rt.finish_cli(&mut eng).unwrap();
        {
            let mut p = rt.shared.progress.lock().unwrap();
            p.state.pending = Some(p.state.learner.clone());
        }
        rt.control("promote", None).unwrap();
        let serving = {
            let p = rt.shared.progress.lock().unwrap();
            let active = p.state.active.as_ref().unwrap();
            assert!(Arc::ptr_eq(active, &p.state.learner));
            active.clone()
        };
        let before = serving.adapter.encode(true);
        run(&rt, &mut eng);
        rt.finish_cli(&mut eng).unwrap();
        let p = rt.shared.progress.lock().unwrap();
        assert!(!Arc::ptr_eq(&serving, &p.state.learner));
        assert!(Arc::ptr_eq(&serving, p.state.active.as_ref().unwrap()));
        assert_eq!(serving.adapter.encode(true), before);
    }
    #[test]
    fn withdrawing_live_learning_drops_pending_private_examples() {
        let lab = Lab::new();
        let rt = lab.runtime(lab.options("idle"));
        let mut eng = Teacher::default();
        run(&rt, &mut eng);
        assert_eq!(rt.shared.ring.len(), 23);
        rt.control("modes", Some("autonomous")).unwrap();
        assert_eq!(rt.shared.ring.len(), 0);
        rt.finish_cli(&mut eng).unwrap();
        assert_eq!(rt.shared.progress.lock().unwrap().state.steps, 95);
    }
    #[test]
    fn a_late_prompt_writer_cannot_cross_a_permission_change() {
        let lab = Lab::new();
        let mut o = lab.options("idle");
        o.source = super::super::config::Source::Both;
        let rt = lab.runtime(o);
        let sh = &rt.shared;
        let version = sh.version.load(Ordering::Acquire);
        rt.enqueue_replay(&[1, 2, 3], 0, version);
        assert_eq!(sh.replays.lock().unwrap().len(), 1);
        rt.control("modes", Some("autonomous")).unwrap();
        assert!(sh.ring.enabled.load(Ordering::Acquire));
        rt.enqueue_replay(&[4, 5, 6], 0, version);
        assert!(sh.replays.lock().unwrap().is_empty());
        rt.control("modes", Some("idle")).unwrap();
        rt.enqueue_replay(&[4, 5, 6], 0, version);
        assert!(sh.replays.lock().unwrap().is_empty());
    }
    #[test]
    fn unlocking_a_settled_shape_allows_new_trials_without_losing_the_head() {
        let lab = Lab::new();
        let rt = lab.runtime(lab.options("idle"));
        let head = {
            let mut p = rt.shared.progress.lock().unwrap();
            p.state.lock = Lock::Fixed;
            p.state.status = SETTLED;
            p.state.streak = 2;
            p.state.active = Some(p.state.learner.clone());
            rt.shared.update_capture(&p).unwrap();
            p.state.learner.clone()
        };
        rt.control("lock", Some("open")).unwrap();
        let p = rt.shared.progress.lock().unwrap();
        assert!(p.learning());
        assert_eq!(p.state.streak, 0);
        assert!(Arc::ptr_eq(&head, p.state.active.as_ref().unwrap()));
    }
    #[test]
    fn background_meter_can_defer_and_then_admit_a_lesson() {
        let lab = Lab::new();
        let mut o = lab.options("autonomous");
        let power = lab.0.join("meter");
        fs::write(&power, "200000").unwrap();
        o.sensor =
            Some(super::super::power::Sensor::parse(&format!("mW:{}", power.display())).unwrap());
        o.power = Some(150.);
        o.energy = Some(1e-15);
        let rt = lab.runtime(o);
        let mut eng = Teacher::default();
        rt.finish_cli(&mut eng).unwrap();
        assert_eq!(eng.counter, 0);
        fs::write(&power, "120000").unwrap();
        rt.finish_cli(&mut eng).unwrap();
        rt.finish_cli(&mut eng).unwrap();
        assert_eq!(eng.counter, 1);
        let usage = rt.shared.usage.lock().unwrap();
        assert!(usage.wh > 0.);
        assert_eq!(usage.last_watts, Some(120.));
    }
    #[test]
    fn published_snapshot_can_be_bypassed_frozen_exported_and_rolled_back() {
        let lab = Lab::new();
        let mut eng = Teacher::default();
        let o = lab.options("idle");
        let rt = lab.runtime(o.clone());
        assert!(!rt.uses_drafter(&[], Request::text(None)));
        let before = run(&rt, &mut eng);
        rt.finish_cli(&mut eng).unwrap();
        {
            let mut p = rt.shared.progress.lock().unwrap();
            p.state.pending = Some(p.state.learner.clone());
        }
        rt.control("promote", None).unwrap();
        rt.control("modes", Some("paused")).unwrap();
        assert!(rt.uses_drafter(&[], Request::text(None)));
        let after = run(&rt, &mut eng);
        assert_eq!(after.generated_tokens, before.generated_tokens);
        assert!(after.draft_accepted > 0 && before.drafted == 0);
        let mut exported = o.clone();
        exported.file = lab.0.join("public.dfusion-head");
        export(&o.file, &exported.file).unwrap();
        let inference = lab.runtime(exported);
        assert!(inference.control("modes", Some("passive")).is_err());
        assert_eq!(run(&inference, &mut eng).drafted, after.drafted);
        rt.control("modes", Some("disabled")).unwrap();
        assert_eq!(run(&rt, &mut eng).drafted, 0);
        rt.control("modes", Some("paused")).unwrap();
        rt.control("rollback", None).unwrap();
        assert_eq!(run(&rt, &mut eng).drafted, 0);
    }
    #[test]
    fn prompt_authorization_and_synthetic_only_are_separate() {
        let lab = Lab::new();
        let mut eng = Teacher::default();
        for (source, n) in [
            (super::super::config::Source::Synthetic, 0),
            (super::super::config::Source::Prompts, 3),
            (super::super::config::Source::Assistant, 23),
            (super::super::config::Source::Both, 26),
        ] {
            let mut o = lab.options("idle");
            o.source = source;
            let rt = lab.runtime(o);
            run(&rt, &mut eng);
            assert_eq!(rt.shared.ring.len(), n);
            assert_eq!(rt.shared.ring.enabled.load(Ordering::Acquire), n > 0);
            if n == 0 {
                rt.control("modes", Some("autonomous")).unwrap();
                assert!(rt.shared.ring.enabled.load(Ordering::Acquire));
                rt.control("modes", Some("passive,idle")).unwrap();
                assert!(!rt.shared.ring.enabled.load(Ordering::Acquire));
            }
            rt.control("modes", Some("disabled")).unwrap();
            assert_eq!(rt.shared.ring.len(), 0);
        }
    }
    #[test]
    fn changing_one_goal_preserves_the_others_and_invalidates_stale_trials() {
        let lab = Lab::new();
        let mut o = lab.options("idle");
        o.goals = super::super::config::thresholds("code=80%,prose=30%").unwrap();
        let rt = lab.runtime(o);
        let old = rt.shared.course.signature;
        {
            let mut p = rt.shared.progress.lock().unwrap();
            p.state.status = SETTLED;
            p.state.metrics.entry("code".into()).or_default().validation = Some(0.81);
            p.state.active = Some(p.state.learner.clone());
            p.state.pending = p.state.active.clone();
        }
        assert!(rt.control("threshold", Some("code=75%")).is_err());
        rt.control("discard", None).unwrap();
        assert!(rt.control("threshold", Some("code=70%,other=90%")).is_err());
        let version = rt.shared.version.load(Ordering::Acquire);
        {
            let mut p = rt.shared.progress.lock().unwrap();
            assert_eq!(p.state.goals["code"], 0.8);
            p.state.status = SETTLED;
            p.state.metrics.get_mut("code").unwrap().validation = Some(0.81);
            p.assessing = true;
        }
        rt.control("threshold", Some("prose=35%")).unwrap();
        assert_ne!(rt.shared.version.load(Ordering::Acquire), version);
        let sig = {
            let p = rt.shared.progress.lock().unwrap();
            assert!(p.state.active.is_some() && !p.assessing && p.learning());
            assert_eq!(p.state.goals["code"], 0.8);
            assert_eq!(p.state.goals["prose"], 0.35);
            assert_eq!(p.state.metrics["code"].validation, None);
            assert_ne!(p.state.goals_id, old);
            p.state.goals_id
        };
        assert!(rt.status().contains(r#""category":"prose","target":0.35"#));
        rt.control("discovery", Some("auto")).unwrap();
        assert!(rt.status().contains(r#""discovery":"auto""#));
        rt.control("discovery", Some("off")).unwrap();
        assert!(rt.control("discovery", Some("all")).is_err());
        drop(rt);
        let reopened = lab.runtime(lab.options("idle"));
        assert_eq!(reopened.shared.course.signature, sig);
        assert_eq!(
            reopened.shared.progress.lock().unwrap().state.goals["prose"],
            0.35
        );
    }
    #[test]
    fn discovery_counts_only_permitted_sides_and_rejects_private_metric_names() {
        use super::super::config::{thresholds, Source};
        assert!(thresholds("seen.rust=25%").is_err());
        let mut eng = Teacher::default();
        let ids = b"```Rs\nlet a=0;\n```\n```rust\nfn f() {}\n```".map(i32::from);
        for (source, enabled, expected) in [
            (Source::Synthetic, true, false),
            (Source::Assistant, true, false),
            (Source::Prompts, true, true),
            (Source::Both, true, true),
            (Source::Both, false, false),
        ] {
            let lab = Lab::new();
            let mut o = lab.options("idle");
            o.source = source;
            o.discovery = if enabled {
                Discovery::Suggest
            } else {
                Discovery::Off
            };
            o.discovery_min = 1;
            let rt = lab.runtime(o);
            rt.generate(
                &mut eng,
                &ids,
                &GenParams::default(),
                None,
                None,
                &mut |_| {},
            )
            .unwrap();
            assert_eq!(rt.status().contains("code.rust"), expected);
            rt.control("modes", Some("paused")).unwrap();
            rt.generate(
                &mut eng,
                &ids,
                &GenParams::default(),
                None,
                None,
                &mut |_| {},
            )
            .unwrap();
            let p = rt.shared.progress.lock().unwrap();
            assert_eq!(
                p.state.metrics.get("seen.rust").map(|s| s.requests),
                expected.then_some(1)
            );
        }
    }
    #[test]
    fn an_invalid_id_cannot_poison_a_resumable_suffix_model() {
        let lab = Lab::new();
        let rt = lab.runtime(lab.options("idle"));
        let sh = &rt.shared;
        let tap = Tap::new(
            None,
            Some(rt.observation(0, None, true)),
            0,
            History::default(),
        );
        tap.seed_labels(&[4, 7, 256, 8]);
        assert!(sh.train().unwrap_err().contains("vocabulary"));
        assert_eq!(sh.progress.lock().unwrap().state.steps, 0);
        rt.save().unwrap();
        drop(rt);
        let reopened = lab.runtime(lab.options("idle"));
        assert_eq!(reopened.shared.progress.lock().unwrap().state.steps, 0);
    }
    #[test]
    fn interrupted_validation_retries_the_case_and_mismatch_fails_closed() {
        let lab = Lab::new();
        let mut eng = Teacher::default();
        let mut o = lab.options("idle");
        o.interval = 23;
        o.idle_after = Duration::ZERO;
        let rt = lab.runtime(o);
        run(&rt, &mut eng);
        rt.arm_idle();
        rt.drain().unwrap();
        assert!(rt.ready());
        eng.interrupt = true;
        rt.arm_idle();
        rt.run_idle(&mut eng).unwrap();
        assert_eq!(rt.trial.lock().unwrap().as_ref().unwrap().1.index, 0);
        eng.interrupt = false;
        eng.drift = true;
        rt.arm_idle();
        assert!(rt.run_idle(&mut eng).unwrap_err().contains("identity"));
        let p = rt.shared.progress.lock().unwrap();
        assert!(p.issue.is_some() && p.state.active.is_none());
        assert!(!rt.shared.ring.enabled.load(Ordering::Acquire));
    }
    #[test]
    fn a_settled_seed_wakes_on_persistent_missing_coverage_without_charging_rejections() {
        let lab = Lab::new();
        let mut options = lab.options("idle");
        options.seed_can_skip = true;
        options.goals = [("code".into(), 0.9), ("prose".into(), 0.25)].into();
        let rt = lab.runtime(options);
        let sh = &rt.shared;
        {
            let mut p = sh.progress.lock().unwrap();
            p.state.active = Some(p.state.learner.clone());
            p.state.status = SETTLED;
            sh.update_capture(&p).unwrap();
        }
        let reply = |label: &str, n: u64, plain: bool| {
            let params = GenParams {
                max_new: n + 1,
                non_speculative: plain,
                ..GenParams::default()
            };
            let mut eng = Teacher {
                adaptive: true,
                ..Teacher::default()
            };
            let r = rt
                .generate(&mut eng, &[200], &params, Some(label), None, &mut |_| {})
                .unwrap();
            assert_eq!(r.drafted, 0);
            assert_eq!(r.launches, n);
        };
        // Even a very long answer is just one window. K=0, paused
        // requests and a different category cannot supply a second one.
        reply("code", 3 * DRIFT_SAMPLES, false);
        reply("code", DRIFT_SAMPLES, true);
        reply("prose", DRIFT_SAMPLES, false);
        rt.control("modes", Some("paused")).unwrap();
        reply("code", DRIFT_SAMPLES, false);
        rt.control("modes", Some("idle")).unwrap();
        reply("code", DRIFT_SAMPLES - 1, false);
        assert!(!sh.ring.enabled.load(Ordering::Acquire));
        // Any real proposal on this category breaks the run of skips.
        let mut accepted = Observed::default();
        accepted.proposed[0] = 7;
        accepted.accepted[0] = 7;
        rt.observe(
            accepted,
            Duration::from_secs(1),
            sh.version.load(Ordering::Acquire),
            false,
        );
        reply("code", DRIFT_SAMPLES, false);
        assert!(!sh.ring.enabled.load(Ordering::Acquire));
        reply("code", DRIFT_SAMPLES, false);
        assert!(sh.ring.enabled.load(Ordering::Acquire));
        assert_eq!(sh.ring.len(), 0);
        let p = sh.progress.lock().unwrap();
        let stats = &p.state.metrics["code"];
        assert_eq!((stats.proposed, stats.accepted), (7, 7));
        assert!(p.learning() && p.state.active.is_some());
    }

    #[test]
    fn a_few_bad_drafts_cannot_reopen_a_settled_model() {
        let lab = Lab::new();
        let rt = lab.runtime(lab.options("idle"));
        {
            let mut p = rt.shared.progress.lock().unwrap();
            p.state.status = SETTLED;
            rt.shared.update_capture(&p).unwrap();
        }
        let mut seen = Observed::default();
        seen.proposed[0] = DRIFT_SAMPLES as u32;
        rt.observe(seen, Duration::from_secs(1), 1, false);
        assert!(!rt.shared.ring.enabled.load(Ordering::Acquire));
        rt.observe(seen, Duration::from_secs(1), 1, false);
        assert!(rt.shared.ring.enabled.load(Ordering::Acquire));
    }
}
