//! One Direct-SCAL context per engine. The worker owns every SCAL handle
//! from open through drain and close, including when a caller disconnects.
mod profile;
mod step;
use super::{
    super::{HostPle, KV_CHUNK},
    device::Lease,
    planner::DecodePlan,
    resident::{Objects, Programs, Result},
    weights,
};
use crate::{
    engine::{fp8_graph::WeightPrecision, EngineConfig, GenEngine, GenParams, GenReport},
    model_spec::ModelSpec,
    safetensors::SafetensorsStore,
    synapse::profiler::ProfileWindow,
};
use g2cf_exec::{
    arena::{Arena, SRAM_BYTES},
    runtime::dag::{DagConfig, DagSession, ResidentBuffer},
    tpc::{Coefficients, H6_BYTES, H6_VERSION},
};
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

type Reply<T> = std::result::Result<T, String>;
type Ledger = [u64; 5];
const SHARED: u64 = 48 << 20;
const VOCAB: u64 = 248_320;
const HIDDEN: usize = 2048;

enum Event {
    Token(i32),
    Complete(Box<GenReport>),
}

struct Request {
    prompt: Vec<i32>,
    params: GenParams,
    cancel: Arc<AtomicBool>,
    reply: SyncSender<Reply<Event>>,
}

struct Load {
    model: PathBuf,
    kernels: PathBuf,
    h6: PathBuf,
    verbose: bool,
    profile: Vec<ProfileWindow>,
}

struct Engine {
    spec: ModelSpec,
    ledger: Ledger,
    requests: Option<SyncSender<Request>>,
    worker: Option<JoinHandle<Reply<()>>>,
    teardown: Arc<Mutex<Option<String>>>,
}

/// The opt-in generation backend. Keep the program set private to the same
/// address space and card grant as the uploaded model.
pub fn load(cfg: &EngineConfig, h6: &Path) -> Reply<Box<dyn GenEngine>> {
    if cfg.max_ctx != KV_CHUNK
        || cfg.spec.is_some()
        || cfg.lanes != 1
        || !matches!(cfg.precision, WeightPrecision::Bf16 | WeightPrecision::Auto)
    {
        return Err("--q4-direct requires BF16, one lane, K=0 and context 4096".into());
    }
    let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
    spec.moe_routed = true;
    let (commands, rx) = mpsc::sync_channel(0);
    let (tx, started) = mpsc::sync_channel(1);
    let load = Load {
        model: cfg.model_dir.clone(),
        kernels: cfg.kernels_dir.clone(),
        verbose: cfg.verbose,
        h6: h6.to_path_buf(),
        profile: cfg.step.profile.clone(),
    };
    let config = spec.clone();
    let worker = thread::Builder::new()
        .name("q4-direct".to_owned())
        .spawn(move || run(config, load, tx, rx).map_err(|e| e.to_string()))
        .map_err(|e| e.to_string())?;
    let Ok(ledger) = started.recv() else {
        return Err(worker
            .join()
            .map_err(|_| "direct owner panicked at load")?
            .err()
            .unwrap_or_else(|| "direct owner closed before load".to_owned()));
    };
    Ok(Box::new(Engine {
        spec,
        ledger,
        requests: Some(commands),
        worker: Some(worker),
        teardown: Arc::new(Mutex::new(None)),
    }))
}

impl GenEngine for Engine {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn max_ctx(&self) -> u64 {
        KV_CHUNK
    }
    fn hbm_bytes(&self) -> Ledger {
        self.ledger
    }
    fn teardown_status(&self) -> Option<Arc<Mutex<Option<String>>>> {
        Some(self.teardown.clone())
    }
    fn generate_cancellable(
        &mut self,
        prompt: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Reply<GenReport> {
        step::admit(prompt, params)?;
        let stop = Arc::new(AtomicBool::new(false));
        let cancelled = || cancel.is_some_and(|b| b.load(Ordering::Relaxed));
        stop.store(cancelled(), Ordering::Relaxed);
        let (reply, events) = mpsc::sync_channel(1);
        self.requests
            .as_ref()
            .ok_or("closed direct engine")?
            .send(Request {
                prompt: prompt.to_vec(),
                params: params.clone(),
                cancel: stop.clone(),
                reply,
            })
            .map_err(|_| "direct owner unavailable")?;
        loop {
            if cancelled() {
                stop.store(true, Ordering::Relaxed);
            }
            match events.recv_timeout(Duration::from_millis(20)) {
                Ok(Ok(Event::Token(id))) => on_token(id),
                Ok(Ok(Event::Complete(report))) => return Ok(*report),
                Ok(Err(e)) => return Err(e),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(_) => return Err("direct owner exited during generation".into()),
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.requests.take();
        if let Some(worker) = self.worker.take() {
            if let Err(e) = worker
                .join()
                .unwrap_or_else(|_| Err("direct owner panicked".into()))
            {
                eprintln!("[gaudium] Direct-SCAL shutdown error: {e}");
                *self.teardown.lock().unwrap_or_else(|p| p.into_inner()) = Some(e);
            }
        }
    }
}

struct Model<'a> {
    plan: &'a DecodePlan,
    programs: Programs,
    hbm: ResidentBuffer,
    sram: ResidentBuffer,
    ple: HostPle,
    lease: &'a Lease,
    spec: &'a ModelSpec,
    verbose: bool,
}

fn run(
    spec: ModelSpec,
    load: Load,
    ready: SyncSender<Ledger>,
    requests: Receiver<Request>,
) -> Result<()> {
    let model_dir = load.model.as_path();
    let kernels = load.kernels.as_path();
    let start = Instant::now();
    let (plan, g) = DecodePlan::resident(&spec)?;
    let store = SafetensorsStore::open(model_dir)?;
    let root = crate::json::parse_json(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
    let ple = HostPle::open(
        model_dir,
        &store,
        root.get("text_config").unwrap_or(&root),
        &[1],
        spec.n_layers,
    )?
    .ok_or("missing Direct-SCAL PLE table")?;
    if ple.dim != HIDDEN || ple.tables.len() != 1 || ple.tables[0].0 != 1 {
        return Err("unsupported PLE layout for direct decode".into());
    }
    let objects = Objects::load(&plan, kernels)?;
    let authenticated = objects.authenticate()?;
    let mut bytes = Vec::new();
    File::open(load.h6)?
        .take(H6_BYTES + 1)
        .read_to_end(&mut bytes)?;
    let coefficients = Coefficients::verify(H6_VERSION, &bytes)?;
    let (_exclusive, lease) = Lease::acquire()?;
    let hbm_bytes = plan
        .storage
        .bytes()
        .checked_next_multiple_of(4096)
        .ok_or("HBM plan overflow")?;
    let config = DagConfig {
        hbm_bytes,
        shared_bytes: SHARED,
    };
    let mut session = DagSession::open_compact_mme(config)?;
    let outcome = (|| -> Result<()> {
        lease.verify()?;
        // TODO(rusty-bends-overhaul): The complete model fits in a single
        // checked user slab and all activation views lie in the owned SRAM.
        if session.hbm_max_alloc() < plan.storage.bytes() {
            return Err("no contiguous direct model segment".into());
        }
        let hbm = session.alloc_hbm(plan.storage.bytes())?;
        let sram = session.alloc_sram(SRAM_BYTES)?;
        if sram.span() != Arena::sram(SRAM_BYTES)?.backing() {
            return Err("unexpected Direct-SCAL SRAM mapping".into());
        }
        session.install_h6(&coefficients)?;
        let programs =
            Programs::prepare(&plan, &g, hbm.span(), &authenticated, &mut session, &lease)?;
        programs.verify(&mut session)?;
        let hot = plan.hot.values().map(|s| s.bytes()).sum::<u64>();
        eprintln!("[gaudium] Direct-SCAL prepared both parities, {} kernels, {} HBM bytes, SRAM {hot} hot + {} scratch, {} command pages, {:.3}s", authenticated.len(),hbm.bytes(),plan.scratch_bytes,session.total_command_pages()-session.free_command_pages(),start.elapsed().as_secs_f64());
        weights::upload(&plan, &store, &spec, &mut session, hbm, sram, &lease)?;
        let storage = &plan.storage;
        let ledger = [
            storage.weights,
            storage.kv,
            storage.recurrent,
            storage.step_io,
            hbm_bytes - storage.bytes() + SHARED + H6_BYTES + (3 << 20),
        ];
        let owner = Model {
            plan: &plan,
            programs,
            hbm,
            sram,
            ple,
            lease: &lease,
            spec: &spec,
            verbose: load.verbose,
        };
        owner.verify_environment(&mut session)?;
        eprintln!(
            "[gaudium] Qwen4-35B-A3B BF16 Direct-SCAL ready in {:.3}s, no libSynapse.so",
            start.elapsed().as_secs_f64()
        );
        ready.send(ledger).map_err(|_| "direct load cancelled")?;
        for (idx, request) in requests.into_iter().enumerate() {
            let done = owner.generate(&mut session, &request, &load.profile, idx as u64);
            match done {
                Ok(report) => {
                    let _ = request.reply.send(Ok(Event::Complete(Box::new(report))));
                }
                Err(err) => {
                    let message = err.to_string();
                    let _ = request.reply.send(Err(message));
                    return Err(err);
                }
            }
        }
        owner.verify_environment(&mut session)?;
        owner.programs.verify(&mut session)
    })();
    let closed = session.close();
    if let Err(e) = closed {
        return Err(match outcome {
            Ok(()) => format!("Direct-SCAL close: {e}"),
            Err(problem) => format!("{problem}, Direct-SCAL close: {e}"),
        }
        .into());
    }
    outcome
}
