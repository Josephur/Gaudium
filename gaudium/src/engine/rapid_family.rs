//! Single-device Direct experiments. Only compiled in the experimental runner.
#[allow(dead_code)]
#[path = "rapid/group.rs"]
mod group;
#[path = "rapid/live_wire.rs"]
mod live_wire;
#[path = "rapid/overlay.rs"]
mod overlay;
// (the runner that `tools/rapid` adds to a build of NemoChonk uses the rest)
#[allow(dead_code)]
#[path = "rapid/plan.rs"]
mod plan;
use super::direct_schedule::{self, priority};
use g2cf_exec::packets::dag::Node;
use std::path::PathBuf;
pub(crate) struct Config {
    session: Session,
    closing: std::sync::atomic::AtomicBool,
    start: Instant,
    parent: u32,
    pub model: PathBuf,
    pub kernels: PathBuf,
    pub h6: PathBuf,
    pub context: u32,
    pub pci: String,
    pub family: String,
    pub live: crate::live_report::LiveReporter,
    pub usable: u64,
    pub tokens: Vec<i32>,
    pub budget: Budget,
    pub live_sock: Option<PathBuf>,
    pub live_ledger: Option<PathBuf>,
}
#[derive(Default, Clone, Copy)]
pub(crate) struct Budget {
    pub blocks: usize,
    pub usable: u64,
    pub arena: u64,
    pub weights: u64,
    pub overhead: u64,
}
pub(crate) trait Resident {
    // A failed drain, release or page check always ends the load.
    fn retire(&mut self) -> Result<(), String>;
    // Prepare only. No trial may have launched when this returns an error.
    fn rebind(&mut self, prefix: usize, rows: usize) -> Result<(), RebindError>;
    fn ready(&mut self, _c: &Config) -> Result<(), String> {
        Ok(())
    }
    fn check_sample(&self) -> Result<(), String> {
        Ok(())
    }
    fn control_pages(&self) -> Option<usize> {
        None
    }
    fn command_pool_pages(&self) -> Option<(usize, usize)> {
        None
    }
    // "serving", or what the control runs instead of the program a load serves by default.
    fn control_is(&self) -> String {
        "serving".into()
    }
    // Reset request to position zero and rebuild prefix on every repetition.
    fn reset(&mut self, prefix: &[i32]) -> Result<(), String>;
    // Optional pre-timing hook before a decode step (used when live mode overrides the prompt).
    fn stage_decode_token(&mut self, _id: i32) -> Result<(), String> {
        Ok(())
    }
    // The greedy serving step includes its own prediction. Only Rapid reads the extra score row.
    fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Result<(), String>;
    fn scores(&mut self) -> Result<Vec<f32>, String>;
    fn end_sample(&self, _status: &str) {}
    /// Refresh an adapter-owned live dashboard reporter while idle between live commands.
    fn heartbeat(&self, _detail: &str) {}

    // Token replay: the context is filled in blocks of 4,096 positions from position zero. Most
    // of a block is read with one `extend`, always from a multiple of 4,096. The decode step
    // then generates the last tokens of the block, each from the token before it
    // (`forward(&[token], pos, true)`). The engine's own choice after the last row read and after
    // every generated token is compared with the control's.

    // Read `ids` as the next rows of the request, cut as serving cuts a prompt that ends behind
    // them: whole tiles first, the readout behind the last row. `pos` is the position of the
    // first of them. The state of the request is kept, so the next call continues at
    // `pos + ids.len()`.
    // TODO(proof #1217): a replay never reads a row at or past the context of the load.
    fn extend(&mut self, ids: &[i32], pos: usize) -> Result<(), String> {
        if pos == 0 && ids.len() <= plan::MAX_ROWS {
            self.forward(ids, 0, false)
        } else {
            Err("this model cannot continue a prompt in a replay yet".into())
        }
    }
    // The engine's greedy token after the last row read by `extend` or `forward`.
    fn pick(&mut self) -> Result<i32, String> {
        Ok(greedy(&self.scores()?))
    }
    // Keep the state of the request at its current position under `slot`, one of
    // `plan::MAX_MARKS`. The control does so while it fills the context, at the start of each
    // window. `rewind(slot)` continues from there: the request stands at the kept position with
    // the kept state, and the next call is `extend` at that position. The rows in front of it
    // stay as they are on the card, so a rewind never clears or rebuilds rows, and it may go to
    // a deeper position than the last row read. What is kept outlives `retire` and `rebind`, so
    // another program can continue from it, and `reset` drops it. `false`: this engine cannot.
    fn mark(&mut self, _slot: usize) -> Result<bool, String> {
        Ok(false)
    }
    fn rewind(&mut self, _slot: usize) -> Result<(), String> {
        Err(group::NO_MARK.into())
    }
}

#[derive(Debug)]
pub(crate) enum RebindError {
    Refused(Box<dyn std::error::Error>),
    Fatal(Box<dyn std::error::Error>),
}

impl RebindError {
    fn cause(self) -> Box<dyn std::error::Error> {
        match self {
            Self::Refused(e) | Self::Fatal(e) => e,
        }
    }
}

impl std::fmt::Display for RebindError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(e) | Self::Fatal(e) => std::fmt::Display::fmt(e, f),
        }
    }
}

impl std::error::Error for RebindError {}

/// The greedy token of one row of scores: the first position of the largest score.
// TODO(proof #1217): the result indexes the row, or is -1 for a row without a comparable score.
pub(crate) fn greedy(scores: &[f32]) -> i32 {
    let mut best = (-1i32, f32::NEG_INFINITY);
    for (i, &v) in scores.iter().enumerate() {
        if v > best.1 || (best.0 < 0 && !v.is_nan()) {
            best = (i as i32, v);
        }
    }
    best.0
}

#[test]
fn the_greedy_token_is_the_first_largest_score() {
    assert_eq!(greedy(&[0.5, 2.0, 2.0, -1.0]), 1);
    assert_eq!(greedy(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
    assert_eq!(greedy(&[f32::NAN, -3.0, f32::NAN]), 1);
    assert_eq!(greedy(&[f32::NAN]), -1);
    assert_eq!(greedy(&[]), -1);
}

impl Config {
    pub(crate) fn engine_config(&self) -> Result<super::EngineConfig, String> {
        let mut cfg = super::EngineConfig::new(self.model.clone(), self.kernels.clone());
        // Single-device Rapid workers validate their own `GAUDI_CARD_PCI` grant (and host
        // `check` uses `direct_hbm::assume`), so never inherit an unrelated `GAUDIUM_CARDS` list.
        cfg.cards = None;
        cfg.max_ctx = u64::from(self.context);
        cfg.precision = super::fp8_graph::WeightPrecision::Bf16;
        Ok(cfg)
    }
}
use g2cf_exec::{
    kernel::Kernel as KernelObject,
    packets::dag::Operation,
    runtime::dag::{DagBinder, StagedKernel},
    tpc::{Cache, IndexSpace, KernelSpec, Launch as TpcLaunch, Tensor, U32Slice},
};
use plan::{Phase, Trial};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet, VecDeque},
    fs,
    io::{ErrorKind, Write},
    path::Path,
    sync::Arc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
fn hash(data: &[u8]) -> String {
    hex_bytes(&g2cf_proto::crypto::sha384(data))
}
fn hex_bytes(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn parse_hex_pin(hex: &str) -> Result<[u8; 48], String> {
    if hex.len() != 96 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err("kernel pin must be 96 lowercase hex digits (SHA-384)".into());
    }
    let mut out = [0u8; 48];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)
            .map_err(|_| "invalid kernel pin hex".to_string())?;
    }
    Ok(out)
}

/// Real host-RAM ceiling for cached replacement ELFs in long-running sessions.
const HOST_IMAGE_BUDGET: usize = 32 << 20;

#[derive(Clone)]
pub(crate) struct StagedCode {
    pub(crate) elf: Arc<[u8]>,
    pub(crate) handle: StagedKernel,
    pub(crate) pin: [u8; 48],
}

#[derive(Clone, Copy)]
struct KnownContract {
    spec: KernelSpec<'static>,
    words: Option<U32Slice>,
}

#[derive(Clone)]
struct KernelBind {
    file: String,
    pin: [u8; 48],
    replaced: bool,
}

type TpcKey = (Vec<u32>, Vec<u32>);

fn tpc_key(launch: &TpcLaunch) -> TpcKey {
    (launch.program().to_vec(), launch.context().as_slice().to_vec())
}

#[derive(Clone)]
struct TpcLaunchInfo {
    file: &'static str,
    orig_pin: [u8; 48],
    spec: KernelSpec<'static>,
    words: Option<U32Slice>,
    args: Vec<Tensor>,
    scalars: Vec<u32>,
    space: IndexSpace,
}

// TODO(proof #1217): accepts nonempty `.text` strictly below 65,536 bytes (64 KiB) and reports exact size and overage otherwise.
fn check_text_size(file: &str, text_len: usize) -> Result<(), String> {
    if text_len == 0 {
        return Err(format!("{file} .text section is empty"));
    }
    if text_len > 65536 {
        return Err(format!(
            "{file} .text is {text_len} bytes ({} bytes over the 64 KiB / 65536 B limit; must be < 65536 B)",
            text_len - 65536
        ));
    }
    if text_len == 65536 {
        return Err(format!(
            "{file} .text is 65536 bytes (at the 64 KiB / 65536 B cap; must be strictly < 65536 B, trim at least 32 B)"
        ));
    }
    Ok(())
}

#[derive(Default)]
struct KernelPool {
    known: BTreeMap<&'static str, Vec<KnownContract>>,
    images: BTreeMap<(String, [u8; 48]), Arc<[u8]>>,
    image_order: VecDeque<(String, [u8; 48])>,
    image_paths: BTreeMap<(String, [u8; 48]), PathBuf>,
    image_bytes: usize,
    staged: BTreeMap<(String, [u8; 48]), StagedCode>,
    staged_code_pages: usize,
    control_cmd_pages: usize,
}

impl KernelPool {
    fn register(&mut self, file: &'static str, spec: KernelSpec<'static>, words: Option<U32Slice>) {
        let entry = self.known.entry(file).or_default();
        let dup = entry.iter().any(|c| {
            c.spec.text_sha384 == spec.text_sha384
                && c.spec.operands == spec.operands
                && c.spec.scalar_words == spec.scalar_words
                && std::ptr::fn_addr_eq(c.spec.validate, spec.validate)
                && c.words == words
        });
        if !dup {
            entry.push(KnownContract { spec, words });
        }
    }

    fn verify_against_known(
        &self,
        k: &plan::Kernel,
        raw: &[u8],
        kernels_dir: Option<&Path>,
    ) -> Result<(), String> {
        if let Some(contracts) = self.known.get(k.file.as_str()) {
            if contracts.iter().any(|c| c.spec.text_sha384 == k.pin) {
                return Err(format!("{} is identical to the control", k.file));
            }
            for c in contracts {
                let spec = KernelSpec {
                    text_sha384: k.pin,
                    ..c.spec
                };
                super::direct_abi::admit_object(&k.file, spec, raw, c.words)
                    .map_err(|e| format!("{} authentication failed: {e}", k.file))?;
            }
        } else if let Some(dir) = kernels_dir.filter(|d| !d.as_os_str().is_empty()) {
            let orig_path = dir.join(&k.file);
            let orig_raw =
                fs::read(&orig_path).map_err(|_| format!("unknown kernel {}", k.file))?;
            let orig_text = KernelObject::elf(&orig_raw, ".text")
                .map_err(|e| format!("{}: {e}", k.file))?;
            if g2cf_proto::crypto::sha384(orig_text.text()) == k.pin {
                return Err(format!("{} is identical to the control", k.file));
            }
        } else if !self.known.is_empty() {
            return Err(format!("unknown kernel {}", k.file));
        }
        Ok(())
    }

    // TODO(proof #1217): only a bounded, independently pinned text with the original argument contract can enter the pool, bounded in host RAM by HOST_IMAGE_BUDGET.
    fn check_file(
        &mut self,
        path: &Path,
        k: &plan::Kernel,
        kernels_dir: Option<&Path>,
    ) -> Result<(), String> {
        let map_key = (k.file.clone(), k.pin);
        if let Some(cached) = self.images.get(&map_key).cloned() {
            return self.verify_against_known(k, &cached, kernels_dir);
        }
        let meta = path
            .metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if meta.len() == 0 || meta.len() > 2 << 20 {
            return Err(format!("{}: kernel object must be 1..=2097152 bytes", path.display()));
        }
        let raw = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let text = KernelObject::elf(&raw, ".text").map_err(|e| format!("{}: {e}", k.file))?;
        check_text_size(&k.file, text.text().len())?;
        if !text
            .stale_addresses()
            .map_err(|e| format!("{}: {e}", k.file))?
            .is_empty()
        {
            return Err(format!("{} has a stale scalar address hazard", k.file));
        }
        if g2cf_proto::crypto::sha384(text.text()) != k.pin {
            return Err(format!("{} text pin mismatch", k.file));
        }
        self.verify_against_known(k, &raw, kernels_dir)?;
        let len = raw.len();
        while self.image_bytes.saturating_add(len) > HOST_IMAGE_BUDGET {
            let Some(old) = self.image_order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.images.remove(&old) {
                self.image_bytes = self.image_bytes.saturating_sub(evicted.len());
            }
        }
        if self.image_bytes.saturating_add(len) > HOST_IMAGE_BUDGET {
            return Err("kernel object exceeds 32 MiB host budget".into());
        }
        self.image_paths.insert(map_key.clone(), path.to_path_buf());
        self.images.insert(map_key.clone(), raw.into());
        self.image_order.push_back(map_key);
        self.image_bytes += len;
        Ok(())
    }

    fn elf(&mut self, k: &plan::Kernel) -> Result<Arc<[u8]>, String> {
        let map_key = (k.file.clone(), k.pin);
        if let Some(elf) = self.images.get(&map_key).cloned() {
            self.verify_against_known(k, &elf, None)?;
            return Ok(elf);
        }
        let path = self
            .image_paths
            .get(&map_key)
            .ok_or_else(|| format!("unchecked TPC variant {}", k.file))?
            .clone();
        self.check_file(&path, k, None)?;
        self.images
            .get(&map_key)
            .cloned()
            .ok_or_else(|| format!("unchecked TPC variant {}", k.file))
    }

    // TODO(proof #1217): a new pin gets its own SDK-verified code window only when real free command pages preserve `control_cmd_pages` safety headroom.
    fn stage_all(
        &mut self,
        s: &mut DagSession,
        kernels: &[plan::Kernel],
    ) -> Result<BTreeMap<String, StagedCode>, RebindError> {
        let mut out = BTreeMap::new();
        if kernels.is_empty() {
            return Ok(out);
        }
        let new_kernels = kernels
            .iter()
            .filter(|k| {
                self.known
                    .get(k.file.as_str())
                    .is_some_and(|c| !c.is_empty())
                    && !self.staged.contains_key(&(k.file.clone(), k.pin))
            })
            .count();
        if new_kernels > 0 {
            let slots = plan::code_slots_left(s.total_command_pages(), self.control_cmd_pages);
            if new_kernels > slots {
                return Err(RebindError::Refused(
                    format!("code-budget-full: need {new_kernels} kernel slot(s), {slots} left")
                        .into(),
                ));
            }
        }
        for k in kernels {
            let map_key = (k.file.clone(), k.pin);
            if let Some(code) = self.staged.get(&map_key).cloned() {
                out.insert(k.file.clone(), code);
                continue;
            }
            let Some(first) = self
                .known
                .get(k.file.as_str())
                .and_then(|c| c.first())
                .copied()
            else {
                // Valid engine kernel in `kernels_dir`, but never loaded by this checkpoint/precision:
                // 0 launch sites exist on the resident session, so skip card staging and let sample-0
                // observe 0 binds (`unused-kernel`), matching `rapid/program.rs`.
                continue;
            };
            let elf = self.elf(k).map_err(|e| RebindError::Refused(e.into()))?;
            let spec = KernelSpec {
                text_sha384: k.pin,
                ..first.spec
            };
            let auth = super::direct_abi::admit_object(&k.file, spec, &elf, first.words)
                .map_err(|e| RebindError::Refused(e.into()))?;
            if plan::code_slots_left(s.total_command_pages(), self.control_cmd_pages) == 0 {
                return Err(RebindError::Refused(
                    "code-budget-full: card kernel code pool reached its safety headroom; drain and reload"
                        .into(),
                ));
            }
            let free_before = s.free_command_pages();
            let handle = s.stage_kernel(&auth).map_err(|e| {
                let msg = e.to_string();
                if msg.contains("shared HBM top pages occupied")
                    || msg.contains("insufficient shared HBM for kernel code window")
                    || msg.contains("shared pool code underflow")
                {
                    RebindError::Refused(format!("code-budget-full: {msg}").into())
                } else {
                    prepare_error(e.into())
                }
            })?;
            self.staged_code_pages += free_before.saturating_sub(s.free_command_pages());
            let code = StagedCode {
                elf,
                handle,
                pin: k.pin,
            };
            self.staged.insert(map_key, code.clone());
            out.insert(k.file.clone(), code);
        }
        Ok(out)
    }

    fn reset_session(&mut self) {
        self.staged.clear();
        self.staged_code_pages = 0;
        self.control_cmd_pages = 0;
    }
}

thread_local! {static POOL: RefCell<KernelPool> = RefCell::new(KernelPool::default());}

pub(crate) fn register_kernel(
    file: &'static str,
    spec: KernelSpec<'static>,
    words: Option<U32Slice>,
) {
    POOL.with_borrow_mut(|pool| pool.register(file, spec, words));
}

pub(crate) fn free_command_pages(s: &DagSession) -> usize {
    s.free_command_pages() + POOL.with_borrow(|pool| pool.staged_code_pages)
}

pub(crate) fn active_kernel(file: &str) -> Option<StagedCode> {
    ACTIVE.with_borrow(|a| {
        let b = a.as_ref()?;
        if b.skip_replace || b.unmeasured {
            return None;
        }
        b.staged_kernels.get(file).cloned()
    })
}

pub(crate) fn note_kernel_bind(file: &str, pin: [u8; 48], replaced: bool) {
    ACTIVE.with_borrow_mut(|a| {
        let Some(b) = a else { return };
        if b.skip_replace || b.unmeasured {
            return;
        }
        b.cur_kernels.push(KernelBind {
            file: file.to_owned(),
            pin,
            replaced,
        });
    });
}

pub(crate) fn stage_active_kernels(s: &mut DagSession) -> Result<(), RebindError> {
    let kernels = ACTIVE.with_borrow(|a| {
        a.as_ref()
            .map(|b| b.kernels.clone())
            .unwrap_or_default()
    });
    let staged = POOL.with_borrow_mut(|pool| pool.stage_all(s, &kernels))?;
    ACTIVE.with_borrow_mut(|a| {
        if let Some(b) = a {
            b.staged_kernels = staged;
        }
    });
    Ok(())
}

pub(crate) fn record_tpc_launch(
    launch: &TpcLaunch,
    file: &'static str,
    spec: KernelSpec<'static>,
    words: Option<U32Slice>,
    args: &[Tensor],
    scalars: &[u32],
    space: IndexSpace,
) {
    PROGRAMS.with_borrow_mut(|p| {
        let Some(p) = p.as_mut().filter(|p| !p.rebuilding_overlay) else {
            return;
        };
        p.cur_tpc.insert(
            tpc_key(launch),
            TpcLaunchInfo {
                file,
                orig_pin: spec.text_sha384,
                spec,
                words,
                args: args.to_vec(),
                scalars: scalars.to_vec(),
                space,
            },
        );
    });
}

#[derive(Default)]
struct Binding {
    rows: usize,
    // A token replay: prompt programs at every position and the decode step run in one request.
    replay: bool,
    muse: bool,
    prefix: usize,
    weights: plan::Weights,
    orders: plan::Orders,
    kernels: Vec<plan::Kernel>,
    staged_kernels: BTreeMap<String, StagedCode>,
    issued: Vec<Graph>,
    pending: BTreeMap<u64, (usize, Graph)>,
    cur_kernels: Vec<KernelBind>,
    pending_kernels: BTreeMap<u64, Vec<KernelBind>>,
    issued_kernels: Vec<KernelBind>,
    skip_replace: bool,
    unmeasured: bool,
    next_slot: usize,
    selected: BTreeSet<usize>,
    used: BTreeSet<usize>,
}
struct Graph {
    key: String,
    shape: String,
    order: Vec<usize>,
}

type Catalog = BTreeMap<String, (usize, String)>;

/// Reconstructs the work described by the control's graph catalog.
fn read_shape(shape: &str) -> CardResult<Vec<plan::Work>> {
    shape
        .split(';')
        .map(|node| {
            let mut parts = node.split(',');
            let (kind, bytes) = parts.next().unwrap_or_default().split_at_checked(1)
                .ok_or("missing recorded Rapid operation")?;
            let matrix = match kind {
                "M" => true,
                "V" => false,
                _ => return Err("invalid recorded Rapid operation".into()),
            };
            Ok(plan::Work {
                matrix,
                bytes: bytes.parse()?,
                after: parts.map(str::parse).collect::<Result<_, _>>()?,
            })
        })
        .collect()
}

#[derive(Default)]
struct Evidence {
    hits: BTreeSet<String>,
    catalog: Catalog,
    seen_kernels: BTreeMap<String, (usize, [u8; 48])>,
    targets: BTreeMap<String, (usize, [u8; 48])>,
    encoded: Vec<u8>,
    nodes: usize,
    moved: usize,
    graphs: usize,
    binds: usize,
}

impl Evidence {
    fn kernels_tsv(&self) -> String {
        self.seen_kernels
            .iter()
            .map(|(file, (count, pin))| format!("{file}\t{count}\t{}\n", hex_bytes(pin)))
            .collect()
    }
}

impl Binding {
    fn submit(&mut self, address: u64) {
        if self.unmeasured {
            return;
        }
        if let Some((slot, graph)) = self.pending.remove(&address) {
            self.used.insert(slot);
            self.issued.push(graph);
        }
        if let Some(ks) = self.pending_kernels.remove(&address) {
            self.issued_kernels.extend(ks);
        }
    }
    fn evidence(&mut self) -> Evidence {
        self.pending.clear();
        self.pending_kernels.clear();
        self.cur_kernels.clear();
        let mut e = Evidence::default();
        for Graph { key, shape, order } in self.issued.drain(..) {
            e.encoded.extend(key.bytes());
            if self.orders.contains_key(&key) {
                e.hits.insert(key.clone());
            }
            e.catalog.entry(key).or_insert((0, shape)).0 += 1;
            e.graphs += 1;
            e.nodes += order.len();
            for (i, j) in order.into_iter().enumerate() {
                e.encoded.extend(j.to_le_bytes());
                e.moved += usize::from(i != j);
            }
        }
        for kb in self.issued_kernels.drain(..) {
            e.seen_kernels
                .entry(kb.file.clone())
                .or_insert((0, kb.pin))
                .0 += 1;
            if kb.replaced {
                e.targets.entry(kb.file).or_insert((0, kb.pin)).0 += 1;
                e.binds += 1;
            }
        }
        for (file, &(count, pin)) in &e.targets {
            e.encoded.extend((file.len() as u64).to_le_bytes());
            e.encoded.extend(file.as_bytes());
            e.encoded.extend((count as u64).to_le_bytes());
            e.encoded.extend(pin);
        }
        e
    }
}
thread_local! {static ACTIVE:RefCell<Option<Binding>>=const{RefCell::new(None)};}
#[cfg(test)]
pub(crate) fn control<T>(rows: usize, prefix: usize, build: impl FnOnce() -> T) -> T {
    let (out, moved) = candidate(rows, prefix, Default::default(), build);
    assert_eq!(moved, 0);
    out
}
/// What `build` makes under a candidate of these priorities, and how many operations that moved.
#[cfg(test)]
pub(crate) fn candidate<T>(
    rows: usize,
    prefix: usize,
    weights: priority::Weights,
    build: impl FnOnce() -> T,
) -> (T, usize) {
    assert!(ACTIVE.take().is_none());
    ACTIVE.set(Some(Binding {
        rows,
        prefix,
        weights,
        ..Default::default()
    }));
    let out = build();
    let mut b = ACTIVE.take().unwrap();
    (out, b.evidence().moved)
}

pub(crate) fn rows() -> usize {
    ACTIVE.with_borrow(|v| v.as_ref().map_or(0, |b| b.rows))
}
// Whether the bound programs serve a token replay. `rows()` is then the tile of the wide read when
// the candidates change the prompt programs, and 1 when they change the decode step.
pub(crate) fn replaying() -> bool {
    ACTIVE.with_borrow(|v| v.as_ref().is_some_and(|b| b.replay))
}

// What the adapters of a token replay share.

// Whether a call runs the programs the bound candidates change. A timed round runs one kind. In a
// token replay one request reads its rows wide and makes reply steps, and the binding names the
// kind the candidates change: prompt programs for more than one row, the step for one.
// TODO(proof #1217): in a replay a candidate's order reaches the programs of one kind only.
pub(crate) fn measures(replaying: bool, rows: usize, decode: bool) -> bool {
    !replaying || (rows == 1) == decode
}
// Runs `f` with the candidate's programs in place of the control's, or with the load's own.
pub(crate) fn bound<T>(candidate: bool, f: impl FnOnce() -> T) -> T {
    if candidate {
        measured(f)
    } else {
        f()
    }
}
// The slot of a mark, where it is one a replay has.
// TODO(proof #1217): no mark is kept or looked for outside the slots of a replay.
pub(crate) fn mark_slot(slot: usize) -> Result<usize, String> {
    if slot < plan::MAX_MARKS {
        Ok(slot)
    } else {
        Err(format!(
            "Rapid replay has {} marks, not a slot {slot}",
            plan::MAX_MARKS
        ))
    }
}
// TODO(proof #1217): unsubmitted shapes contribute no matches, moves or signature bytes.
pub(crate) fn issue_if(
    nodes: Vec<Node>,
    visible: impl FnOnce(usize, usize) -> bool,
) -> Result<Vec<Node>, String> {
    if ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|b| visible(b.rows, b.prefix))) {
        issue(nodes)
    } else {
        Ok(nodes)
    }
}

pub(crate) fn trace_edges(nodes: Vec<Node>, what: &str) -> Result<Vec<Node>, String> {
    let muse = ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|b| b.muse));
    issue_if(nodes, |rows, prefix| {
        muse && super::muse_glimmer::rapid::visible(what, rows, prefix)
    })
}

// TODO(proof #1217): an unsuccessful prepare attempt cannot change order coverage or signature.
pub(crate) fn checkpoint() -> usize {
    ACTIVE.with_borrow(|a| a.as_ref().map_or(0, |b| b.issued.len()))
}
pub(crate) fn rollback(mark: usize) {
    ACTIVE.with_borrow_mut(|a| {
        if let Some(b) = a {
            b.issued.truncate(mark);
            b.cur_kernels.clear();
            b.skip_replace = false;
        }
    });
}
pub(crate) fn begin_eager_prepare() -> usize {
    ACTIVE.with_borrow_mut(|a| {
        let Some(b) = a else { return 0 };
        b.cur_kernels.clear();
        b.skip_replace = !b.selected.is_empty() && !b.selected.contains(&(b.next_slot + 1));
        b.issued.len()
    })
}

// Eager binders can prepare more shapes than the replay will use. The live command
// span identifies each program until its release. A second submission counts once.
pub(crate) fn eager(nodes: Vec<Node>, step: bool) -> Result<Vec<Node>, String> {
    let selected = ACTIVE.with_borrow_mut(|a| {
        let Some(b) = a else { return false };
        b.next_slot += 1;
        if !(b.rows > 1 || step) {
            b.cur_kernels.clear();
        }
        b.selected.is_empty() || b.selected.contains(&b.next_slot)
    });
    issue_if(nodes, |rows, _| selected && (rows > 1 || step))
}
pub(crate) fn prepared(mark: usize, address: Option<u64>) {
    ACTIVE.with_borrow_mut(|a| {
        let Some(b) = a else { return };
        b.skip_replace = false;
        let cur_ks = std::mem::take(&mut b.cur_kernels);
        let graph = (b.issued.len() > mark).then(|| b.issued.pop().unwrap());
        if let Some(addr) = address {
            // A released spare may have occupied this very span earlier in the build.
            b.pending.remove(&addr);
            b.pending_kernels.remove(&addr);
            if let Some(graph) = graph {
                b.pending.insert(addr, (b.next_slot, graph));
            }
            if !cur_ks.is_empty() {
                b.pending_kernels.insert(addr, cur_ks);
            }
        }
    });
}
pub(crate) fn prepared_kernels(address: Option<u64>) {
    ACTIVE.with_borrow_mut(|a| {
        let Some(b) = a else { return };
        let cur_ks = std::mem::take(&mut b.cur_kernels);
        if let Some(addr) = address {
            b.pending_kernels.remove(&addr);
            if !cur_ks.is_empty() {
                b.pending_kernels.insert(addr, cur_ks);
            }
        }
    });
}
pub(crate) fn forget_kernels(addrs: impl IntoIterator<Item = u64>) {
    ACTIVE.with_borrow_mut(|a| {
        let Some(b) = a else { return };
        b.cur_kernels.clear();
        for addr in addrs {
            b.pending_kernels.remove(&addr);
        }
    });
}
pub(crate) fn submitted_kernels(seq: &[&PreparedDag]) {
    ACTIVE.with_borrow_mut(|a| {
        let Some(b) = a else { return };
        if b.unmeasured || b.pending_kernels.is_empty() {
            return;
        }
        for dag in seq {
            if let Some(ks) = b.pending_kernels.remove(&dag.command_span().address()) {
                b.issued_kernels.extend(ks);
            }
        }
    });
}
fn unmeasured<T>(f: impl FnOnce() -> T) -> T {
    let prev = ACTIVE.with_borrow_mut(|a| {
        a.as_mut().map(|b| std::mem::replace(&mut b.unmeasured, true))
    });
    let out = f();
    ACTIVE.with_borrow_mut(|a| {
        if let (Some(b), Some(p)) = (a.as_mut(), prev) {
            b.unmeasured = p;
        }
    });
    out
}

// A load that makes spare programs while command pages are left makes, under a candidate, the spare
// programs of the control's build ([`OTHER_PROGRAMS`]): an order can change the pages a program takes.
// Whether the bound build follows a control's of this round.
pub(crate) fn follows() -> bool {
    ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|b| !b.selected.is_empty()))
}
// The number of the program an eager binder emitted last.
pub(crate) fn emitted() -> usize {
    ACTIVE.with_borrow(|a| a.as_ref().map_or(0, |b| b.next_slot))
}
// A program the control's build emitted and found no room for keeps its number in a build that
// follows it and does not emit it.
// TODO(proof #1217): a build that follows the control's numbers each program as the control's did.
pub(crate) fn pass() {
    ACTIVE.with_borrow_mut(|a| {
        if let Some(b) = a {
            b.next_slot += 1;
        }
    });
}
pub(crate) fn note(key: &str, value: &str) {
    event(&format!("note\t{key}\t{value}"));
}

pub(crate) fn submitted(seq: &[&g2cf_exec::runtime::dag::PreparedDag]) {
    ACTIVE.with_borrow_mut(|a| {
        let Some(b) = a else { return };
        if b.unmeasured || (b.pending.is_empty() && b.pending_kernels.is_empty()) {
            return;
        }
        for dag in seq {
            b.submit(dag.command_span().address());
        }
    });
}

pub(crate) fn native<T>(f: impl FnOnce() -> T) -> T {
    let binding = ACTIVE.take();
    let result = f();
    ACTIVE.set(binding);
    result
}

// TODO(proof #1217): every issued operation keeps its original predecessors and occurs exactly once.
pub(crate) fn issue(nodes: Vec<Node>) -> Result<Vec<Node>, String> {
    issue_with_fixed(nodes, &BTreeSet::new()).map_err(|e| e.cause().to_string())
}

// Fixed positions constrain both priority scheduling and imported permutations.
fn issue_with_fixed(
    nodes: Vec<Node>,
    fixed: &BTreeSet<usize>,
) -> Result<Vec<Node>, RebindError> {
    ACTIVE.with_borrow_mut(|active| {
        let Some(b) = active else { return Ok(nodes) };
        let work = direct_schedule::seen(&nodes, fixed);
        if work.is_empty() {
            return Ok(nodes);
        }
        let shape = plan::describe(&work);
        let key = hash(shape.as_bytes());
        let captured = b.orders.get(&key);
        let order = if let Some(v) = captured {
            v.clone()
        } else if b.weights == plan::Weights::default() {
            (0..nodes.len()).collect()
        } else {
            plan::issue(&work, b.weights).map_err(|e| RebindError::Fatal(e.into()))?
        };
        // A bad captured order is rejected here, before any SDK preparation.
        plan::mapping(&order, &work).map_err(|e| {
            if captured.is_some() {
                RebindError::Refused(e.into())
            } else {
                RebindError::Fatal(e.into())
            }
        })?;
        // TODO(proof #1217): an identity schedule preserves the serving builder's exact nodes, edges and layout.
        if order.len() == nodes.len() && order.iter().copied().eq(0..nodes.len()) {
            b.issued.push(Graph { key, shape, order });
            return Ok(nodes);
        }
        let ordered = direct_schedule::reissue(nodes, &order)
            .map_err(|e| RebindError::Fatal(e.into()))?;
        b.issued.push(Graph { key, shape, order });
        Ok(ordered)
    })
}
// Qwen's serving planners settle alternative views against the actual command budget.
// Retain final, bound SDK nodes, including reuse and paired GEMMs. A candidate is
// an overlay on just the programs the native warmup submitted, never on its prefix.
use g2cf_exec::{
    arena::Span,
    packets::{PacketError, dag::ParallelGemm},
    runtime::dag::{DagSession, PreparedDag, RunReport},
};
type CardResult<T> = Result<T, Box<dyn std::error::Error>>;

pub(crate) enum Mode {
    Tiled,
    Reusing(Vec<Span>),
    Parallel(Vec<ParallelGemm>),
}
struct Recipe {
    nodes: Vec<Node>,
    mode: Mode,
    tpc_map: BTreeMap<TpcKey, TpcLaunchInfo>,
}

impl Recipe {
    fn kernel_binds(
        &self,
        nodes: &[Node],
        active: &BTreeMap<String, StagedCode>,
    ) -> Vec<KernelBind> {
        let mut out = Vec::new();
        for n in nodes {
            if let Operation::Tpc(launch) = &n.op {
                if let Some(info) = self.tpc_map.get(&tpc_key(launch)) {
                    if let Some(code) = active.get(info.file) {
                        out.push(KernelBind {
                            file: info.file.to_owned(),
                            pin: code.pin,
                            replaced: true,
                        });
                    } else {
                        out.push(KernelBind {
                            file: info.file.to_owned(),
                            pin: info.orig_pin,
                            replaced: false,
                        });
                    }
                }
            }
        }
        out
    }
}

#[derive(Default)]
struct Programs {
    cur_tpc: BTreeMap<TpcKey, TpcLaunchInfo>,
    next: Option<Recipe>,
    recipes: BTreeMap<u64, Recipe>,
    replacements: overlay::Overlay<PreparedDag>,
    // In a replay: the candidate's order of each program it changes, for one that left the card.
    orders: BTreeMap<u64, Vec<Node>>,
    active_kernels: BTreeMap<String, StagedCode>,
    rebuilding_overlay: bool,
    measuring: bool,
}
thread_local! {static PROGRAMS: RefCell<Option<Programs>> = const { RefCell::new(None) };}

pub(crate) fn recording<T>(load: impl FnOnce() -> T) -> T {
    PROGRAMS.set(Some(Programs::default()));
    POOL.with_borrow_mut(KernelPool::reset_session);
    let result = load();
    PROGRAMS.take();
    POOL.with_borrow_mut(KernelPool::reset_session);
    result
}
pub(crate) fn record(nodes: Vec<Node>, mode: impl FnOnce() -> Mode) -> Vec<Node> {
    PROGRAMS.with_borrow_mut(|p| {
        if let Some(p) = p {
            let cur = std::mem::take(&mut p.cur_tpc);
            let mut tpc_map = BTreeMap::new();
            for n in &nodes {
                if let Operation::Tpc(launch) = &n.op {
                    let k = tpc_key(launch);
                    if let Some(info) = cur.get(&k) {
                        tpc_map.insert(k, info.clone());
                    }
                }
            }
            p.next = Some(Recipe {
                nodes: nodes.clone(),
                mode: mode(),
                tpc_map,
            });
        }
    });
    nodes
}
impl Programs {
    // TODO(proof #1217): a newly prepared program owns its span even when an earlier attempt released it.
    fn replace(&mut self, key: u64, tracked: bool) {
        self.recipes.remove(&key);
        if let Some(recipe) = self.next.take().filter(|_| tracked) {
            self.recipes.insert(key, recipe);
        }
    }
}
pub(crate) fn untracked(dag: &PreparedDag) {
    PROGRAMS.with_borrow_mut(|p| {
        if let Some(p) = p {
            p.replace(dag.command_span().address(), false);
        }
    });
}
pub(crate) fn remember(dag: &PreparedDag) {
    PROGRAMS.with_borrow_mut(|p| {
        if let Some(p) = p {
            p.replace(dag.command_span().address(), true);
        }
    });
}

// TODO(proof #1217): never move a companion away from its primary or change any routed descriptor slot.
fn ordered(recipe: &Recipe) -> Result<Vec<Node>, RebindError> {
    let mut fixed = BTreeSet::new();
    if let Mode::Parallel(pairs) = &recipe.mode {
        fixed.extend(pairs.iter().map(|p| p.node));
    }
    for (i, n) in recipe.nodes.iter().enumerate() {
        if matches!(n.op, Operation::CompactMme(_)) {
            fixed.insert(i);
            fixed.extend(n.after.iter().copied());
        }
    }
    issue_with_fixed(recipe.nodes.clone(), &fixed)
}

// TODO(proof #1217): replacements keep the native route kind and every completion window fits the counter.
fn valid_completion(windows: &[u32], increments: u32, routed: bool, expected: bool) -> bool {
    routed == expected
        && !windows.is_empty()
        && windows.iter().all(|w| (1..128).contains(w))
        && windows.iter().copied().try_fold(0u32, u32::checked_add) == Some(increments)
}

// A candidate's program on the card beside the load's own: prepared from the candidate's order, its
// image read back and its completion windows checked. With `paging`, programs of the candidate that
// were used longest ago leave the card while this one finds no room ([`overlay::Overlay`]).
// TODO(proof #1217): no candidate's program runs before its image and its windows were checked.
fn place(
    s: &mut DagSession,
    held: &mut overlay::Overlay<PreparedDag>,
    key: u64,
    recipe: &Recipe,
    nodes: &[Node],
    active_kernels: &BTreeMap<String, StagedCode>,
    paging: bool,
) -> Result<(), RebindError> {
    let rebind_nodes =
        |binder: &DagBinder<'_>| -> Result<Vec<Node>, Box<dyn std::error::Error>> {
            if active_kernels.is_empty() {
                return Ok(nodes.to_vec());
            }
            let mut out = Vec::with_capacity(nodes.len());
            for n in nodes {
                let op = match &n.op {
                    Operation::Tpc(launch) => match recipe
                        .tpc_map
                        .get(&tpc_key(launch))
                        .and_then(|info| active_kernels.get(info.file).map(|code| (info, code)))
                    {
                        Some((info, code)) => {
                            let spec = KernelSpec {
                                text_sha384: code.pin,
                                ..info.spec
                            };
                            let auth = super::direct_abi::admit_object(
                                info.file,
                                spec,
                                &code.elf,
                                info.words,
                            )?;
                            Operation::Tpc(binder.tpc_launch(
                                code.handle,
                                &auth,
                                &info.args,
                                &info.scalars,
                                info.space,
                                Cache::Prefetch,
                            )?)
                        }
                        None => n.op.clone(),
                    },
                    _ => n.op.clone(),
                };
                out.push(Node {
                    op,
                    after: n.after.clone(),
                });
            }
            Ok(out)
        };
    let dag = held.place(
        key,
        paging,
        s,
        |s| {
            let prepared = match &recipe.mode {
                Mode::Tiled => s.prepare_tiled_mixed_pipeline(rebind_nodes),
                Mode::Reusing(reuse) => s.prepare_tiled_windows_reusing(reuse, rebind_nodes),
                Mode::Parallel(pairs) => {
                    s.prepare_parallel_gemms(|b| Ok((rebind_nodes(b)?, pairs.clone())))
                }
            };
            prepared.map_err(prepare_error)
        },
        |e| matches!(e, RebindError::Refused(_)),
        |s, dag| leave(s, dag).map_err(RebindError::Fatal),
    );
    // Only with nothing of the candidate left on the card: this one program finds no room.
    let dag = dag.map_err(|e| match e {
        RebindError::Refused(e) if paging => RebindError::Refused(format!(
            "{e}: one program of the candidate ({} operations) finds no run of command pages beside the load's own programs, with no other of the candidate's on the card",
            nodes.len()
        ).into()),
        e => e,
    })?;
    s.verify_program(dag).map_err(RebindError::Fatal)?;
    let routed = recipe
        .nodes
        .iter()
        .any(|n| matches!(n.op, Operation::CompactMme(_)));
    if !valid_completion(
        &dag.window_increments(),
        dag.increments(),
        dag.uses_compact_mme(),
        routed,
    ) {
        return Err(RebindError::Fatal(
            "invalid Rapid replacement routing or completion windows".into(),
        ));
    }
    Ok(())
}
// TODO(proof #1217): only SDK planning errors that leave pages and device images untouched permit a capacity refusal.
pub(super) fn prepare_error(e: Box<dyn std::error::Error>) -> RebindError {
    let e = match e.downcast::<RebindError>() {
        Ok(e) => return *e,
        Err(e) => e,
    };
    let mut source = Some(e.as_ref());
    while let Some(cause) = source {
        if matches!(
            cause.downcast_ref::<PacketError>(),
            Some(PacketError::CommandSpace | PacketError::CompactTableSpace)
        ) {
            return RebindError::Refused(e);
        }
        source = cause.source();
    }
    RebindError::Fatal(e)
}
// A candidate's program leaves the card: its image is still the one that ran.
fn leave(s: &mut DagSession, dag: PreparedDag) -> CardResult<()> {
    s.verify_program(&dag)?;
    Ok(s.release(dag)?)
}

// A timed round has every program of a candidate on the card before its clock starts, and refuses
// a candidate that does not fit beside the load. A token replay is not timed and meets the
// programs of every tile width: there each is prepared and checked once here, and those that do
// not fit together take turns on the card ([`submit`]).
// TODO(proof #1217): cover only native submissions, preserve the owner's native programs, and account for every replacement on error.
pub(crate) fn bind_selected(
    s: &mut DagSession,
    before: impl Fn() -> CardResult<()>,
) -> Result<(), RebindError> {
    before().map_err(RebindError::Fatal)?;
    stage_active_kernels(s)?;
    let staged = ACTIVE.with_borrow(|v| v.as_ref().unwrap().staged_kernels.clone());
    let paging = replaying();
    PROGRAMS.with_borrow_mut(|p| {
        let p = p
            .as_mut()
            .ok_or_else(|| RebindError::Fatal("missing serving programs".into()))?;
        p.active_kernels = staged;
        let selected = ACTIVE.with_borrow(|v| v.as_ref().unwrap().selected.clone());
        for slot in selected {
            let key = slot as u64;
            let recipe = p
                .recipes
                .get(&key)
                .ok_or_else(|| RebindError::Fatal("missing serving recipe".into()))?;
            before().map_err(RebindError::Fatal)?;
            let nodes = ordered(recipe)?;
            let kbinds = recipe.kernel_binds(&nodes, &p.active_kernels);
            let kernel_changed = kbinds.iter().any(|kb| kb.replaced);
            let order_changed = ACTIVE.with_borrow_mut(|v| {
                let b = v.as_mut().unwrap();
                let graph = b
                    .issued
                    .pop()
                    .ok_or_else(|| RebindError::Fatal("empty serving program".into()))?;
                let changed = graph.order.iter().enumerate().any(|(i, &j)| i != j);
                b.pending.insert(key, (slot, graph));
                if !kbinds.is_empty() {
                    b.pending_kernels.insert(key, kbinds);
                }
                Ok(changed)
            })?;
            if !order_changed && !kernel_changed {
                continue;
            }
            p.rebuilding_overlay = true;
            let placed = place(
                s,
                &mut p.replacements,
                key,
                recipe,
                &nodes,
                &p.active_kernels,
                paging,
            );
            p.rebuilding_overlay = false;
            placed?;
            if paging {
                p.orders.insert(key, nodes);
            }
        }
        Ok(())
    })
}
pub(crate) fn retire_selected(s: &mut DagSession, free: &mut Option<usize>) -> CardResult<()> {
    s.audit_sobs()?;
    PROGRAMS.with_borrow_mut(|p| -> CardResult<()> {
        let p = p.as_mut().ok_or("missing serving programs")?;
        p.orders.clear();
        p.active_kernels.clear();
        let returned = p.replacements.returned();
        if returned > 0 {
            eprintln!("[gaudium] Rapid replay: {returned} times a program of the candidate came back to the card, for want of command pages beside the load's own");
            // The candidate's time then includes preparing programs again: the report prints no speed for it.
            event(&format!("note\ttook-turns\t{returned}"));
        }
        for dag in std::mem::take(&mut p.replacements).drain() {
            leave(s, dag)?;
        }
        Ok(())
    })?;
    Ok(check_pages(free, free_command_pages(s))?)
}

pub(crate) fn measured<T>(f: impl FnOnce() -> T) -> T {
    PROGRAMS.with_borrow_mut(|p| p.as_mut().unwrap().measuring = true);
    let result = f();
    PROGRAMS.with_borrow_mut(|p| p.as_mut().unwrap().measuring = false);
    result
}
pub(crate) fn submit(s: &mut DagSession, dag: &PreparedDag) -> CardResult<RunReport> {
    PROGRAMS.with_borrow_mut(|p| {
        let Some(p) = p.as_mut().filter(|p| p.measuring) else {
            return s.run(dag);
        };
        let key = dag.command_span().address();
        if let Some(recipe) = p.recipes.get(&key) {
            let first = ACTIVE.with_borrow_mut(|v| {
                let b = v.as_mut().unwrap();
                b.submit(key);
                b.selected.is_empty() && !b.unmeasured && b.used.insert(key as usize)
            });
            if first {
                ordered(recipe).map_err(RebindError::cause)?;
                let kbinds = recipe.kernel_binds(&recipe.nodes, &p.active_kernels);
                if !kbinds.is_empty() {
                    ACTIVE.with_borrow_mut(|v| {
                        v.as_mut().unwrap().issued_kernels.extend(kbinds);
                    });
                }
            }
            // In a replay the candidate's program may have left the card for another of its own.
            if p.replacements.left(key) {
                let nodes = p.orders.get(&key).ok_or("a Rapid program left the card without its order")?;
                p.rebuilding_overlay = true;
                let placed = place(
                    s,
                    &mut p.replacements,
                    key,
                    recipe,
                    nodes,
                    &p.active_kernels,
                    true,
                );
                p.rebuilding_overlay = false;
                placed.map_err(RebindError::cause)?;
            }
        }
        s.run(p.replacements.held(key).unwrap_or(dag))
    })
}

struct Session {
    root: PathBuf,
    rounds: usize,
    samples: usize,
    wait: u64,
    queue: PathBuf,
    end: u64,
}
fn read(path: &Path, limit: u64) -> Result<String, String> {
    if path.metadata().map_err(|e| e.to_string())?.len() > limit {
        return Err("oversized Rapid input".into());
    }
    fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}
impl Session {
    fn dir(&self, n: usize) -> PathBuf {
        group::slot(&self.root, n)
    }
    fn available(&self) -> Result<(), String> {
        if crate::signals::term_requested()
            || self.root.join("STOP").exists()
            || SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|e| e.to_string())?
                .as_secs()
                >= self.end
        {
            return Err("stop or deadline, draining".into());
        }
        Ok(())
    }
    fn gate_code(&self, op: &str) -> Result<i32, String> {
        let status = gaudium_base::process::Command::new(&self.queue)
            .arg(op)
            .status()
            .map_err(|e| e.to_string())?;
        Ok(status.code().unwrap_or(-1))
    }
    fn gate(&self, op: &str) -> Result<(), String> {
        if self.gate_code(op)? != 0 {
            return Err(format!("queue refused {op}, draining"));
        }
        Ok(())
    }
    fn attempt<T>(&self, f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        self.available()?;
        self.gate("begin")?;
        combine(f(), self.gate("end"))
    }
    // TODO(proof #1217): a directory that wins the slot is run unless a stop or queue error intervenes.
    fn wait_for(&self, n: usize) -> Result<Option<&'static str>, String> {
        if self.wait == 0 {
            return Ok(group::retire(&self.dir(n))?.then_some("done"));
        }
        let start = Instant::now();
        let mut announced = false;
        loop {
            if let Err(e) = self.available().and_then(|_| self.gate("check")) {
                return combine(Err(e), group::retire(&self.dir(n)).map(drop));
            }
            let path = self.dir(n);
            match path.symlink_metadata() {
                Ok(meta) if meta.is_dir() => return Ok(None),
                Ok(_) => return Err(format!("{} is not a round directory", path.display())),
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return combine(Err(e.to_string()), group::retire(&path).map(drop)),
            }
            let finish = self.root.join("DONE").exists();
            if finish || start.elapsed().as_secs() >= self.wait {
                return Ok(group::retire(&path)?.then_some(if finish { "finish" } else { "idle" }));
            }
            if !announced {
                event(&format!("waiting\t{n}\t{}", self.wait));
                announced = true;
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    }
    // TODO(proof #1217): a round inherits the session count or supplies exactly one bounded count.
    fn samples_for(&self, n: usize) -> Result<usize, String> {
        let path = self.dir(n).join("samples");
        match path.symlink_metadata() {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(self.samples),
            Ok(m) if m.is_file() && m.len() <= 16 => {}
            _ => {
                return Err(format!(
                    "round {n} samples must be a file containing an integer 2..20"
                ))
            }
        }
        plan::samples(&read(&path, 16)?).map_err(|e| format!("round {n}: {e}"))
    }
    fn orders(&self, n: usize, t: &Trial) -> Result<plan::Orders, String> {
        let Some(pin) = &t.orders else {
            return Ok(Default::default());
        };
        let data = read(&self.dir(n).join(format!("{pin}.order")), 4 << 20)?;
        if hash(data.as_bytes()) != *pin {
            return Err("wrong order pin".into());
        }
        plan::orders(&data)
    }
}
impl Config {
    fn batch(&self, n: usize) -> Result<(String, Vec<Trial>, usize), String> {
        let samples = self.session.samples_for(n)?;
        let raw = read(&self.session.dir(n).join("plan"), 262144)?;
        let trials = plan::batch(&raw)?;
        for t in &trials {
            t.check_input(self.tokens.len(), u64::from(self.context))?;
            if t.time
                || t.chain
                || t.merge
                || t.pipeline.is_some_and(|v| v != 1)
                || t.tile != t.rows.min(1024)
                || (t.replay.is_none()
                    && ((t.phase == Phase::Decode && (t.rows != 1 || t.prefix == 0))
                        || (t.phase == Phase::Prefill && t.prefix != 0)))
            {
                return Err("use priority, captured orders or TPC kernels, prefill from zero, a single decode row after a prefix, or a replay".into());
            }
            self.session.orders(n, t)?;
            for k in &t.kernels {
                let obj_path = self.session.dir(n).join(format!("{}.o", hex_bytes(&k.pin)));
                POOL.with_borrow_mut(|pool| pool.check_file(&obj_path, k, Some(&self.kernels)))?;
            }
        }
        Ok((hash(raw.as_bytes()), trials, samples))
    }
}
fn event(line: &str) {
    println!("RAPID\t{line}");
    let _ = std::io::stdout().flush();
}

pub(crate) fn combine<T>(
    work: Result<T, String>,
    cleanup: Result<(), String>,
) -> Result<T, String> {
    match (work, cleanup) {
        (Err(e), Err(other)) => Err(format!("{e} (also failed: {other})")),
        (result, Ok(())) => result,
        (Ok(_), Err(e)) => Err(e),
    }
}

// TODO(proof #1217): drained requires successful teardown, even after a failed replay.
pub(crate) fn drained(failed: bool, closed: bool) {
    if failed && closed {
        event("drained");
    }
}

pub(crate) fn finish(work: Result<(), String>, close: Result<(), String>) -> Result<(), String> {
    drained(work.is_err(), close.is_ok());
    combine(work, close)
}

// TODO(proof #1217): every prompt token must index an embedding before acquiring the card.
pub(crate) fn check_tokens(ids: &[i32], vocab: u64) -> Result<(), String> {
    if ids.iter().any(|&id| id < 0 || id as u64 >= vocab) {
        return Err("Rapid prompt token outside the vocabulary".into());
    }
    Ok(())
}

const MAX_ROUNDS: usize = group::MAX_REFERENCES;
use group::References;

// TODO(proof #1217): the session anchor must be finite and have at least two different scores.
fn reference(refs: &mut References, n: usize, t: &Trial, bits: &[u32]) -> Result<(), String> {
    if !bits.iter().all(|&v| f32::from_bits(v).is_finite())
        || !bits
            .windows(2)
            .any(|v| f32::from_bits(v[0]) != f32::from_bits(v[1]))
    {
        return Err("missing, nonfinite or constant control logits".into());
    }
    refs.check(n, t, &[], bits)
}

struct Round<'a> {
    references: &'a mut References,
    samples: usize,
    n: usize,
    seq: u64,
    reference: Option<Vec<u32>>,
    control: Option<String>,
    graphs: Catalog,
    // The control's free command pages, by the stretches it walked in order (empty in a timed
    // round). A load that makes or drops programs as a request needs them depends on the
    // stretches and their order; wherever two control walks cover the same stretches in the same
    // order, their counts must agree.
    pages: BTreeMap<Vec<(usize, usize)>, Option<usize>>,
    seen: BTreeMap<String, String>,
    selected: BTreeSet<usize>,
    // The control's replay of the whole stream, and the programs of its short repeats.
    record: Option<group::Walk>,
    anchor: Option<String>,
    // With windows: what the control's own pass through them submitted and met.
    twin: Option<Twin>,
}

/// What the control shows in the windows when it replays them as a candidate does. The whole
/// fill cannot tell: it submits the programs of every depth, in another order.
struct Twin {
    used: BTreeSet<usize>,
    graphs: Catalog,
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Record,
    /// With windows: the control replays them once the way a candidate does, deepest first.
    Twin,
    Candidate,
    Anchor,
}

/// The loaded model as a replay sees it.
struct Lane<'a, A> {
    c: &'a Config,
    a: &'a mut A,
    label: String,
}

impl<A: Resident> group::Stream for Lane<'_, A> {
    fn turn(&mut self, block: usize, pos: usize, total: usize) -> Result<(), String> {
        let s = &self.c.session;
        // The queue may want the card for a short job between two parts of a long replay.
        if group::queue_turn(block) {
            s.gate("end")?;
            s.available()?;
            s.gate("begin")?;
        } else {
            s.available()?;
        }
        self.c
            .live
            .set_phase("prefill", format!("Rapid replay {pos}/{total}"));
        Ok(())
    }
    fn start(&mut self) -> Result<(), String> {
        unmeasured(|| self.a.reset(&[]))
    }
    fn read(&mut self, ids: &[i32], pos: usize) -> Result<(), String> {
        if measures(true, rows(), false) {
            self.a.extend(ids, pos)
        } else {
            unmeasured(|| self.a.extend(ids, pos))
        }
    }
    fn step(&mut self, token: i32, pos: usize) -> Result<(), String> {
        if measures(true, rows(), true) {
            self.a.forward(&[token], pos, true)
        } else {
            unmeasured(|| self.a.forward(&[token], pos, true))
        }
    }
    // A choice after every row would cost a readout per row. The scores after the last row
    // already depend on every row of the block, and they are compared bit for bit.
    fn pick(&mut self) -> Result<i32, String> {
        self.a.pick()
    }
    fn scores(&mut self) -> Result<Vec<f32>, String> {
        self.a.scores()
    }
    fn settled(&mut self) -> Result<(), String> {
        self.a.check_sample()
    }
    fn mark(&mut self, slot: usize, _pos: usize) -> Result<(), String> {
        if self.a.mark(slot)? {
            Ok(())
        } else {
            Err(group::NO_MARK.into())
        }
    }
    fn rewind(&mut self, slot: usize, _pos: usize) -> Result<(), String> {
        self.a.rewind(slot)
    }
    fn reached(&mut self, done: usize, all: usize) {
        event(&format!("progress\t{}\t{done}\t{all}", self.label));
    }
}

impl Round<'_> {
    // One replay of the stream: by the control as the record, by a candidate, or by the control
    // again over the first tiles after a candidate.
    fn replay(
        &mut self,
        c: &Config,
        a: &mut impl Resident,
        t: &Trial,
        part: Part,
    ) -> Result<(String, usize, Option<usize>), String> {
        let n = self.n;
        let id = &t.id;
        let replay = t.replay.ok_or("not a replay")?;
        let blocks = t.rows / plan::BLOCK_ROWS;
        // With windows the control keeps the request at the start of each while it fills the
        // context. A candidate replays them deepest first, so each still finds the control's
        // rows in front of it. The control then repeats them from the first, which also puts
        // its own rows back.
        let windows = if replay.window == 0 {
            Vec::new()
        } else {
            replay.windows(blocks)
        };
        let spans = match part {
            Part::Record => vec![(0, blocks)],
            Part::Candidate | Part::Twin => replay.windows(blocks).into_iter().rev().collect(),
            Part::Anchor => replay.repeats(blocks),
        };
        // The control's fill shows its state wherever a later repeat of it ends.
        let ends: Vec<usize> = match part {
            Part::Record => replay.repeats(blocks).iter().map(|s| s.1).collect(),
            _ => Vec::new(),
        };
        let route = group::Route {
            spans: &spans,
            windows: &windows,
            keep: part == Part::Record && !windows.is_empty(),
            ends: &ends,
        };
        let control = part != Part::Candidate;
        c.live.set_phase("prefill", format!("Rapid replay {id}"));
        let orders = c.session.orders(n, t)?;
        let checked_kernels = if control {
            Ok(())
        } else {
            t.kernels.iter().try_for_each(|k| {
                let obj = c.session.dir(n).join(format!("{}.o", hex_bytes(&k.pin)));
                POOL.with_borrow_mut(|pool| pool.check_file(&obj, k, Some(&c.kernels)))
                    .map_err(|e| RebindError::Refused(e.into()))
            })
        };
        if !self.rebound(id, control, self.check_orders(&orders).and(checked_kernels))? {
            return Ok(("refused".into(), 0, None));
        }
        let start = Instant::now();
        a.retire()?;
        ACTIVE.set(Some(Binding {
            rows: if t.phase == Phase::Decode {
                1
            } else {
                plan::MAX_ROWS
            },
            replay: true,
            muse: c.family == "muse",
            selected: self.selected.clone(),
            weights: t.weights,
            orders,
            kernels: if control { Vec::new() } else { t.kernels.clone() },
            ..Default::default()
        }));
        let bound = rows();
        if !self.rebound(id, control, a.rebind(0, bound))? {
            return Ok(("refused".into(), 0, None));
        }
        let warm = start.elapsed().as_micros();
        let positions = spans.iter().map(|s| (s.1 - s.0) * plan::BLOCK_ROWS).sum::<usize>();
        c.live.begin_request(positions as u64, "Rapid", id);
        let mut lane = Lane {
            c,
            a: &mut *a,
            label: format!("{n}\t{id}"),
        };
        let done = group::walk(&mut lane, &c.tokens, replay, route, self.record.as_ref());
        let outcome = if done.is_ok() { "done" } else { "error" };
        c.live.end_request_with(outcome);
        a.end_sample(outcome);
        let w = match done {
            Ok(w) => w,
            Err(e) => {
                // No later call may run under this replay's programs.
                ACTIVE.take();
                return Err(e);
            }
        };
        let mut evidence = ACTIVE.with_borrow_mut(|a| a.as_mut().unwrap().evidence());
        let binding = ACTIVE.take().unwrap();
        let sig = hash(&evidence.encoded);
        let mut status = "ok".to_string();
        let (mut wrong, mut first) = (0, None);
        if !w.finite {
            if control {
                return Err("missing or nonfinite control logits".into());
            }
            status = "nonfinite".into();
        } else if let Some(record) = &self.record {
            let (verdict, count, at) = group::against(record, &w, replay)?;
            (status, wrong, first) = (verdict.into(), count, at);
        }
        // A replay of the windows submits the programs of the windows only, so there the
        // control's own pass through them is the measure.
        let wanted = self.twin.as_ref().map_or(&self.selected, |t| &t.used);
        let same = *wanted == binding.used;
        if part == Part::Record {
            self.references
                .check(n, t, &w.picks, &group::mark_bits(&w))?;
            self.selected = binding.used.clone();
        } else if part == Part::Candidate && !same {
            // Nothing of it is compared, and the control's repeat behind it puts the control's rows back.
            println!("{}", self.rejected(id, "refused", OTHER_PROGRAMS));
            return Ok(("refused".into(), 0, None));
        } else if !binding.used.is_subset(&self.selected) {
            return Err("the control's repeat submitted a program its replay did not".into());
        }
        if evidence.graphs == 0 && evidence.binds == 0 {
            return Err("no reorderable program was bound".into());
        }
        // An order for a graph the windows never meet cannot be used in a replay of the windows.
        let aimed = binding
            .orders
            .keys()
            .filter(|graph| self.twin.as_ref().map_or(true, |t| t.graphs.contains_key(*graph)))
            .count();
        if control {
            if let Some(free) = a.control_pages() {
                // TODO(proof #1217): the control's free pages are compared only between walks over the same stretches in the same order.
                check_pages(self.pages.entry(spans).or_default(), free)?;
            }
            if part == Part::Record {
                if let Some((free, total)) = a.command_pool_pages() {
                    POOL.with_borrow_mut(|pool| {
                        pool.control_cmd_pages = total.saturating_sub(free);
                    });
                }
            }
            if part == Part::Twin {
                if status != "ok" || self.twin.is_some() {
                    return Err("control changed after replay".into());
                }
                // A candidate with these programs is the control.
                self.seen.insert(sig.clone(), id.clone());
                self.twin = Some(Twin {
                    used: binding.used.clone(),
                    graphs: std::mem::take(&mut evidence.catalog),
                });
            } else {
                let known = if part == Part::Record {
                    &mut self.control
                } else {
                    &mut self.anchor
                };
                if status != "ok" || known.as_ref().is_some_and(|old| *old != sig) {
                    return Err("control changed after replay".into());
                }
                *known = Some(sig.clone());
            }
        } else if status == "ok" {
            if aimed != evidence.hits.len() || (t.orders.is_some() && aimed == 0) {
                status = "unused-graph".into();
            } else if t
                .kernels
                .iter()
                .any(|k| !evidence.targets.contains_key(&k.file))
            {
                status = "unused-kernel".into();
            } else if let Some(old) = self.seen.get(&sig) {
                status = format!("duplicate-{old}");
            } else {
                self.seen.insert(sig.clone(), id.clone());
            }
        }
        if part == Part::Record {
            self.seen.insert(sig.clone(), id.clone());
            let data: String = evidence
                .catalog
                .iter()
                .map(|(k, (count, shape))| format!("{k}\t{count}\t{shape}\n"))
                .collect();
            fs::write(c.session.root.join(format!("graphs-{n:03}.tsv")), data)
                .map_err(|e| e.to_string())?;
            if !evidence.seen_kernels.is_empty() {
                fs::write(
                    c.session.root.join(format!("kernels-{n:03}.tsv")),
                    evidence.kernels_tsv(),
                )
                .map_err(|e| e.to_string())?;
            }
            fs::write(
                c.session.root.join(format!("replay-{n:03}.record")),
                group::record_bytes(&w, replay),
            )
            .map_err(|e| e.to_string())?;
            self.graphs = evidence.catalog;
        }
        self.seq += 1;
        let (g, nodes, m, binds) = (
            evidence.graphs,
            evidence.nodes,
            evidence.moved,
            evidence.binds,
        );
        println!(
            "RAPID\tworker\t{n}\t{id}\t0\t{}\t{}\t{sig}\t{g}\t{nodes}\t{m}\t{binds}\t-",
            std::process::id(),
            self.seq
        );
        if let Some(pin) = &t.orders {
            // An order for no graph of the windows is shown against all it names.
            let total = if aimed == 0 { binding.orders.len() } else { aimed };
            println!(
                "RAPID\torder\t{n}\t{id}\t{}\t{total}\t{pin}",
                evidence.hits.len()
            )
        }
        for (file, &(count, pin)) in &evidence.targets {
            println!(
                "RAPID\tkernel\t{n}\t{id}\t{file}\t{count}\t{}",
                hex_bytes(&pin)
            );
        }
        let found = (wrong, first);
        for line in group::walk_lines((n, id), replay, &w, self.record.as_ref(), found, hash) {
            println!("RAPID\t{line}");
        }
        println!(
            "RAPID\tarm\t{n}\t{id}\t{status}\t{warm}\t{g}\t{nodes}\t{m}\t{binds}\t{}\t{}",
            (w.wide_ns + w.step_ns).max(1),
            hash(sig.as_bytes())
        );
        let found = (status, wrong, first.map(|(block, k)| replay.predicted(block, k)));
        if part == Part::Record {
            self.record = Some(w);
        }
        Ok(found)
    }
}
// TODO(proof #1217): a candidate is compared only when it submitted the programs the control submitted.
const OTHER_PROGRAMS: &str = "with this candidate the load ran other programs than with the control, so nothing of it is compared";
impl Round<'_> {
    // TODO(proof #1217): a captured order that violates a control graph's dependencies is refused before any candidate work.
    fn check_orders(&self, orders: &plan::Orders) -> Result<(), RebindError> {
        let graphs = self.twin.as_ref().map_or(&self.graphs, |twin| &twin.graphs);
        for (key, order) in orders {
            if let Some((_, shape)) = graphs.get(key) {
                let work = read_shape(shape).map_err(RebindError::Fatal)?;
                plan::mapping(order, &work)
                    .map_err(|e| RebindError::Refused(format!("captured order for {key}: {e}").into()))?;
            }
        }
        Ok(())
    }

    // TODO(proof #1217): a failed rebind clears the active binding, and only a candidate refusal reaches another arm.
    fn rebound(
        &mut self,
        id: &str,
        control: bool,
        result: Result<(), RebindError>,
    ) -> Result<bool, String> {
        let Err(error) = result else {
            return Ok(true);
        };
        ACTIVE.take();
        match error {
            RebindError::Refused(cause) if !control => {
                println!("{}", self.rejected(id, "refused", &cause.to_string()));
                Ok(false)
            }
            error => Err(format!(
                "Rapid round {} {id} rebind: {}",
                self.n,
                error.cause()
            )),
        }
    }

    // TODO(proof #1217): a refused arm advances sequence once and contributes no timings or bindings.
    fn rejected(&mut self, id: &str, status: &str, why: &str) -> String {
        self.seq += 1;
        let n = self.n;
        let reason: String = why
            .chars()
            .take(400)
            .map(|c| {
                if c.is_control() || matches!(c, '\u{2028}' | '\u{2029}') {
                    ' '
                } else {
                    c
                }
            })
            .collect();
        let sig = hash(&[]);
        format!("RAPID\treason\t{n}\t{id}\t{reason}\nRAPID\tworker\t{n}\t{id}\t0\t{}\t{}\t{sig}\t0\t0\t0\t0\t-\nRAPID\treadout\t{n}\t{id}\t-\nRAPID\tarm\t{n}\t{id}\t{status}\t0\t0\t0\t0\t0\t-\t{}",
            std::process::id(), self.seq, hash(sig.as_bytes()))
    }

    fn arm(
        &mut self,
        c: &Config,
        a: &mut impl Resident,
        t: &Trial,
        control: bool,
    ) -> Result<(), String> {
        let n = self.n;
        let id = &t.id;
        let decode = t.phase == Phase::Decode;
        let phase = if decode { "decode" } else { "prefill" };
        c.live.set_phase(phase, format!("Rapid {id}"));
        let orders = c.session.orders(n, t)?;
        let checked_kernels = if control {
            Ok(())
        } else {
            t.kernels.iter().try_for_each(|k| {
                let obj = c.session.dir(n).join(format!("{}.o", hex_bytes(&k.pin)));
                POOL.with_borrow_mut(|pool| pool.check_file(&obj, k, Some(&c.kernels)))
                    .map_err(|e| RebindError::Refused(e.into()))
            })
        };
        if !self.rebound(id, control, self.check_orders(&orders).and(checked_kernels))? {
            return Ok(());
        }
        let start = Instant::now();
        a.retire()?;
        ACTIVE.set(Some(Binding {
            rows: t.rows,
            prefix: t.prefix,
            muse: c.family == "muse",
            selected: self.selected.clone(),
            weights: t.weights,
            orders,
            kernels: if control { Vec::new() } else { t.kernels.clone() },
            ..Default::default()
        }));
        if !self.rebound(id, control, a.rebind(t.prefix, t.rows))? {
            return Ok(());
        }
        let mut samples = Vec::new();
        let mut readouts = Vec::new();
        let mut status = "ok".to_string();
        let mut warm = 0;
        let mut sig = String::new();
        let mut evidence = Evidence::default();
        for i in 0..=self.samples {
            c.session.available()?;
            c.live
                .begin_request((t.prefix + t.rows) as u64, "Rapid", id);
            let sample = (|| -> Result<_, String> {
                unmeasured(|| a.reset(&c.tokens[..t.prefix]))?;
                c.live.set_phase(phase, format!("Rapid {id}"));
                let begin = Instant::now();
                // TODO(proof #1217): every measured step has one untimed exactness read, even on a wrong result.
                a.forward(&c.tokens[t.prefix..t.prefix + t.rows], t.prefix, decode)?;
                let elapsed = begin.elapsed().as_nanos();
                let begin = Instant::now();
                let logits = a.scores()?;
                let readout = begin.elapsed().as_nanos();
                a.check_sample()?;
                Ok((logits, elapsed, readout))
            })();
            let outcome = if sample.is_ok() { "done" } else { "error" };
            c.live.end_request_with(outcome);
            a.end_sample(outcome);
            let (logits, elapsed, readout) = sample?;
            if i == 0 {
                warm = start.elapsed().as_micros()
            } else {
                samples.push(elapsed);
                readouts.push(readout)
            }
            if logits.is_empty() || !logits.iter().all(|x| x.is_finite()) {
                if control {
                    return Err("missing or nonfinite control logits".into());
                }
                ACTIVE.take();
                println!(
                    "{}",
                    self.rejected(id, "nonfinite", "missing or nonfinite logits")
                );
                return Ok(());
            }
            let bits: Vec<_> = logits.into_iter().map(f32::to_bits).collect();
            if let Some(expected) = &self.reference {
                if *expected != bits {
                    status = "wrong-logits".into()
                }
            } else {
                reference(self.references, n, t, &bits)?;
                self.reference = Some(bits)
            }
            if i == 0 {
                evidence = ACTIVE.with_borrow_mut(|a| a.as_mut().unwrap().evidence());
                sig = hash(&evidence.encoded);
                let matches =
                    ACTIVE.with_borrow(|a| a.as_ref().unwrap().orders.len() == evidence.hits.len());
                if !matches && status == "ok" {
                    status = "unused-graph".into()
                } else if !control
                    && status == "ok"
                    && t.kernels
                        .iter()
                        .any(|k| !evidence.targets.contains_key(&k.file))
                {
                    status = "unused-kernel".into()
                }
                if !control && status == "ok" {
                    if let Some(old) = self.seen.get(&sig) {
                        status = format!("duplicate-{old}")
                    }
                }
            } else if checkpoint() != 0 {
                return Err("unexpected program rebuild during timed replay".into());
            }
            if status != "ok" {
                break;
            }
        }
        let binding = ACTIVE.take().unwrap();
        if self.control.is_none() {
            self.selected = binding.used;
        } else if self.selected != binding.used {
            if control {
                return Err("submitted Rapid programs changed since the first control".into());
            }
            println!("{}", self.rejected(id, "refused", OTHER_PROGRAMS));
            return Ok(());
        }
        let orders = binding.orders.len();
        let b = evidence;
        if b.graphs == 0 && b.binds == 0 {
            return Err("no reorderable program was bound".into());
        }
        if control {
            if let Some(free) = a.control_pages() {
                check_pages(self.pages.entry(Vec::new()).or_default(), free)?;
            }
            if status != "ok" || self.control.as_ref().is_some_and(|old| *old != sig) {
                return Err("control changed after replay".into());
            }
            if self.control.is_none() {
                if let Some((free, total)) = a.command_pool_pages() {
                    POOL.with_borrow_mut(|pool| {
                        pool.control_cmd_pages = total.saturating_sub(free);
                    });
                }
                self.control = Some(sig.clone());
                let data: String = b
                    .catalog
                    .iter()
                    .map(|(k, (count, shape))| format!("{k}\t{count}\t{shape}\n"))
                    .collect();
                fs::write(c.session.root.join(format!("graphs-{n:03}.tsv")), data)
                    .map_err(|e| e.to_string())?;
                if !b.seen_kernels.is_empty() {
                    fs::write(
                        c.session.root.join(format!("kernels-{n:03}.tsv")),
                        b.kernels_tsv(),
                    )
                    .map_err(|e| e.to_string())?;
                }
                self.graphs = b.catalog;
            }
        }
        if status == "ok" {
            self.seen.insert(sig.clone(), id.clone());
        }
        self.seq += 1;
        let times = group::durations(&samples);
        let (g, nodes, m, binds) = (b.graphs, b.nodes, b.moved, b.binds);
        println!(
            "RAPID\tworker\t{n}\t{id}\t0\t{}\t{}\t{sig}\t{g}\t{nodes}\t{m}\t{binds}\t-",
            std::process::id(),
            self.seq
        );
        if let Some(pin) = &t.orders {
            println!(
                "RAPID\torder\t{n}\t{id}\t{}\t{}\t{pin}",
                b.hits.len(),
                orders
            )
        }
        for (file, &(count, pin)) in &b.targets {
            println!(
                "RAPID\tkernel\t{n}\t{id}\t{file}\t{count}\t{}",
                hex_bytes(&pin)
            );
        }
        let reads = group::durations(&readouts);
        println!("RAPID\treadout\t{n}\t{id}\t{reads}");
        println!(
            "RAPID\tarm\t{n}\t{id}\t{status}\t{warm}\t{g}\t{nodes}\t{m}\t{binds}\t{times}\t{}",
            hash(sig.as_bytes())
        );
        Ok(())
    }
}
pub(crate) fn screen(c: &Config, a: &mut impl Resident) -> Result<(), String> {
    POOL.with_borrow_mut(KernelPool::reset_session);
    let result = if c.live_sock.is_some() {
        live_screen(c, a)
    } else {
        rounds(c, a)
    };
    ACTIVE.take();
    c.closing(result.as_ref().copied().unwrap_or("error"));
    result.map(drop)
}

struct FamilyWorkload {
    phase: Phase,
    prefix: usize,
    rows: usize,
    samples: usize,
    control_every: usize,
    prompt_label: String,
    expected_bits: Vec<u32>,
    control_sig: String,
    control_med_ns: u128,
    control_drift_pct: f64,
    since_control: usize,
    selected: BTreeSet<usize>,
    graphs: Catalog,
    control_pages: Option<usize>,
    signatures: live_wire::Signatures,
    graphs_tsv: PathBuf,
    kernels_tsv: PathBuf,
}

struct FamilyLiveState {
    started: Instant,
    load_us: u128,
    seq: u64,
    tries: u64,
    exact_tries: u64,
    controls: u64,
    workload_index: usize,
    workload: Option<FamilyWorkload>,
    tokens: Vec<i32>,
    ledger: PathBuf,
    control_is: String,
    free_pages: Option<usize>,
    total_pages: Option<usize>,
}

impl FamilyLiveState {
    fn refresh_pool_pages(&mut self, a: &impl Resident) {
        if let Some((free, total)) = a.command_pool_pages() {
            self.free_pages = Some(free);
            self.total_pages = Some(total);
        } else {
            self.free_pages = a.control_pages();
        }
    }

    fn code_slots_left(&self) -> Option<usize> {
        let total = self.total_pages?;
        let control_cmd = POOL.with_borrow(|pool| pool.control_cmd_pages);
        Some(plan::code_slots_left(total, control_cmd))
    }

    fn effective_tries_per_hour(&self) -> f64 {
        let elapsed_s = self.started.elapsed().as_secs_f64() + (self.load_us as f64 / 1e6);
        live_wire::effective_rate(self.tries, elapsed_s)
    }

    fn append_ledger(&self, entry: &crate::json::JsonValue) {
        live_wire::append_ledger(&self.ledger, entry);
    }

    fn status_json(&self, c: &Config, state: &str) -> crate::json::JsonValue {
        use crate::json::JsonValue;
        let mut fields = vec![
            ("ok".into(), JsonValue::Bool(true)),
            ("state".into(), JsonValue::Str(state.into())),
            ("runner".into(), JsonValue::Str("rapid-family".into())),
            ("family".into(), JsonValue::Str(c.family.clone())),
            ("cards".into(), JsonValue::Int(1)),
            ("load_s".into(), live_wire::round3(self.load_us as f64 / 1e6)),
            ("prefix_fill_s".into(), live_wire::round3(0.0)),
            ("total_prefix_fill_s".into(), live_wire::round3(0.0)),
            (
                "uptime_s".into(),
                live_wire::round3(self.started.elapsed().as_secs_f64()),
            ),
            ("tries".into(), JsonValue::Int(self.tries as i64)),
            ("exact_tries".into(), JsonValue::Int(self.exact_tries as i64)),
            ("controls".into(), JsonValue::Int(self.controls as i64)),
            (
                "effective_tries_per_hour".into(),
                live_wire::round2(self.effective_tries_per_hour()),
            ),
            ("context".into(), JsonValue::Int(i64::from(c.context))),
            ("control_is".into(), JsonValue::Str(self.control_is.clone())),
        ];
        let (control_cmd_pages, host_pool_bytes) =
            POOL.with_borrow(|pool| (pool.control_cmd_pages, pool.image_bytes));
        if let Some( slots ) = self.code_slots_left() {
            fields.push(("code_slots_left".into(), JsonValue::Int(slots as i64)));
        }
        fields.push((
            "control_cmd_pages".into(),
            JsonValue::Int(control_cmd_pages as i64),
        ));
        if let Some(free) = self.free_pages {
            fields.push(("free_cmd_pages".into(), JsonValue::Int(free as i64)));
        }
        if let Some(total) = self.total_pages {
            fields.push(("total_cmd_pages".into(), JsonValue::Int(total as i64)));
        }
        fields.push((
            "host_pool_bytes".into(),
            JsonValue::Int(host_pool_bytes as i64),
        ));
        if let Some(w) = &self.workload {
            fields.push((
                "workload".into(),
                JsonValue::Object(vec![
                    (
                        "phase".into(),
                        JsonValue::Str(live_wire::phase_str(w.phase).into()),
                    ),
                    ("prefix".into(), JsonValue::Int(w.prefix as i64)),
                    ("rows".into(), JsonValue::Int(w.rows as i64)),
                    ("tile".into(), JsonValue::Int(w.rows.min(plan::MAX_ROWS) as i64)),
                    ("samples".into(), JsonValue::Int(w.samples as i64)),
                    (
                        "control_every".into(),
                        JsonValue::Int(w.control_every as i64),
                    ),
                    ("prompt".into(), JsonValue::Str(w.prompt_label.clone())),
                    (
                        "since_control".into(),
                        JsonValue::Int(w.since_control as i64),
                    ),
                    (
                        "control_ms".into(),
                        live_wire::round3(w.control_med_ns as f64 / 1e6),
                    ),
                    (
                        "control_drift_pct".into(),
                        live_wire::round3(w.control_drift_pct),
                    ),
                    (
                        "graphs_tsv".into(),
                        JsonValue::Str(w.graphs_tsv.display().to_string()),
                    ),
                    (
                        "kernels_tsv".into(),
                        JsonValue::Str(w.kernels_tsv.display().to_string()),
                    ),
                ]),
            ));
        }
        JsonValue::Object(fields)
    }
}

struct FamilyArmOutcome {
    status: String,
    exact: bool,
    warm_us: u128,
    med_ns: u128,
    readout_ns: u128,
    graphs: usize,
    nodes: usize,
    moved: usize,
    binds: usize,
    signature: String,
    bits: Vec<u32>,
    used: BTreeSet<usize>,
    catalog: Catalog,
    kernels_tsv: String,
}

enum FamilyArmRun {
    Measured(FamilyArmOutcome),
    Refused(String),
}

fn check_catalog_orders(orders: &plan::Orders, graphs: &Catalog) -> Result<(), String> {
    for (key, order) in orders {
        if let Some((_, shape)) = graphs.get(key) {
            let work = read_shape(shape).map_err(|e| e.to_string())?;
            plan::mapping(order, &work)
                .map_err(|e| format!("captured order for {key}: {e}"))?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_family_arm(
    c: &Config,
    a: &mut impl Resident,
    tokens: &[i32],
    phase: Phase,
    prefix: usize,
    rows: usize,
    weights: plan::Weights,
    orders: plan::Orders,
    kernels: Vec<plan::Kernel>,
    id: &str,
    samples: usize,
    control: bool,
    expected_bits: Option<&[u32]>,
    control_sig: Option<&str>,
    known_sigs: Option<&live_wire::Signatures>,
    selected: &BTreeSet<usize>,
    graphs: &Catalog,
    force: bool,
) -> Result<FamilyArmRun, String> {
    if let Err(reason) = check_catalog_orders(&orders, graphs) {
        if control {
            return Err(reason);
        }
        return Ok(FamilyArmRun::Refused(reason));
    }
    let decode = phase == Phase::Decode;
    let phase_name = live_wire::phase_str(phase);
    c.live.set_phase(phase_name, format!("Rapid live {id}"));
    let setup = Instant::now();
    a.retire()?;
    ACTIVE.set(Some(Binding {
        rows,
        prefix,
        muse: c.family == "muse",
        selected: selected.clone(),
        weights,
        orders,
        kernels: if control { Vec::new() } else { kernels.clone() },
        ..Default::default()
    }));
    if let Err(err) = a.rebind(prefix, rows) {
        ACTIVE.take();
        return match err {
            RebindError::Refused(cause) => Ok(FamilyArmRun::Refused(cause.to_string())),
            RebindError::Fatal(cause) => Err(format!("Rapid live {id} rebind: {cause}")),
        };
    }
    let mut timings = Vec::new();
    let mut readouts = Vec::new();
    let mut status = String::from("ok");
    let mut warm_us = 0u128;
    let mut sig = String::new();
    let mut evidence = Evidence::default();
    let mut out_bits = Vec::new();
    for i in 0..=samples {
        if crate::signals::term_requested() || c.session.root.join("STOP").exists() {
            ACTIVE.take();
            return Err("stop requested during live try".into());
        }
        if setup.elapsed().as_secs() > live_wire::MAX_TRY_SECS {
            ACTIVE.take();
            return Err(format!(
                "live try watchdog exceeded {} s",
                live_wire::MAX_TRY_SECS
            ));
        }
        c.live.begin_request((prefix + rows) as u64, "Rapid", id);
        let sample = (|| -> Result<_, String> {
            unmeasured(|| a.reset(&tokens[..prefix]))?;
            if decode {
                a.stage_decode_token(tokens[prefix])?;
            }
            c.live.set_phase(phase_name, format!("Rapid live {id}"));
            let begin = Instant::now();
            a.forward(&tokens[prefix..prefix + rows], prefix, decode)?;
            let elapsed = begin.elapsed().as_nanos();
            let begin = Instant::now();
            let logits = a.scores()?;
            let readout = begin.elapsed().as_nanos();
            a.check_sample()?;
            Ok((logits, elapsed, readout))
        })();
        let outcome = if sample.is_ok() { "done" } else { "error" };
        c.live.end_request_with(outcome);
        a.end_sample(outcome);
        let (logits, elapsed, readout) = match sample {
            Ok(v) => v,
            Err(e) => {
                ACTIVE.take();
                return Err(e);
            }
        };
        if i == 0 {
            warm_us = setup.elapsed().as_micros();
        } else {
            timings.push(elapsed);
            readouts.push(readout);
        }
        if logits.is_empty() || !logits.iter().all(|x| x.is_finite()) {
            if control {
                ACTIVE.take();
                return Err("missing or nonfinite control logits".into());
            }
            status = "nonfinite".into();
            break;
        }
        let bits: Vec<u32> = logits.into_iter().map(f32::to_bits).collect();
        if i == 0 && control && expected_bits.is_none() {
            if !bits
                .windows(2)
                .any(|v| f32::from_bits(v[0]) != f32::from_bits(v[1]))
            {
                ACTIVE.take();
                return Err("missing, nonfinite or constant control logits".into());
            }
        } else if let Some(exp) = expected_bits.or(if i > 0 { Some(&out_bits) } else { None }) {
            if *exp != bits {
                status = "wrong-logits".into();
            }
        }
        if i == 0 {
            out_bits = bits;
            evidence = ACTIVE.with_borrow_mut(|x| x.as_mut().unwrap().evidence());
            sig = hash(&evidence.encoded);
            let matches =
                ACTIVE.with_borrow(|x| x.as_ref().unwrap().orders.len() == evidence.hits.len());
            if status == "ok" {
                if !matches {
                    status = "unused-graph".into();
                } else if !control
                    && kernels
                        .iter()
                        .any(|k| !evidence.targets.contains_key(&k.file))
                {
                    status = "unused-kernel".into();
                } else if evidence.graphs == 0 && evidence.binds == 0 {
                    if control {
                        ACTIVE.take();
                        return Err("no reorderable program was bound".into());
                    }
                    status = "no-program".into();
                } else if control {
                    if let Some(csig) = control_sig {
                        if csig != sig {
                            ACTIVE.take();
                            return Err("control program changed after candidate".into());
                        }
                    }
                } else if !force {
                    if let Some(old) = known_sigs.and_then(|k| k.get(&sig)) {
                        status = format!("duplicate-{old}");
                    }
                }
            }
        } else if checkpoint() != 0 {
            ACTIVE.take();
            return Err("unexpected program rebuild during timed replay".into());
        }
        if status != "ok" {
            break;
        }
    }
    let binding = ACTIVE.take().unwrap();
    if !selected.is_empty() && *selected != binding.used {
        if control {
            return Err("submitted Rapid programs changed since the first control".into());
        }
        return Ok(FamilyArmRun::Refused(OTHER_PROGRAMS.into()));
    }
    let exact = status == "ok" || status.starts_with("duplicate-");
    let kernels_tsv = evidence.kernels_tsv();
    Ok(FamilyArmRun::Measured(FamilyArmOutcome {
        status,
        exact,
        warm_us,
        med_ns: plan::median_ns(&timings),
        readout_ns: plan::median_ns(&readouts),
        graphs: evidence.graphs,
        nodes: evidence.nodes,
        moved: evidence.moved,
        binds: evidence.binds,
        signature: sig,
        bits: out_bits,
        used: binding.used,
        catalog: evidence.catalog,
        kernels_tsv,
    }))
}

fn family_gate(c: &Config, op: &str) -> Result<live_wire::Gate, String> {
    live_wire::gate_from_code(op, c.session.gate_code(op)?)
}

fn parse_family_workload(
    req: &crate::json::JsonValue,
    family: &str,
    context: u32,
) -> Result<(Phase, usize, usize, usize, usize, Option<String>), String> {
    use crate::json::JsonValue;
    let phase_s = req
        .get("phase")
        .and_then(JsonValue::as_str)
        .ok_or("workload requires phase: prefill or decode")?;
    let phase = match phase_s {
        "prefill" => Phase::Prefill,
        "decode" => Phase::Decode,
        other => return Err(format!("invalid phase {other:?}")),
    };
    let default_len = if family == "qwen4" { 32 } else { plan::MAX_ROWS };
    let prefix = req
        .get("prefix")
        .and_then(JsonValue::as_u64)
        .unwrap_or(if phase == Phase::Decode {
            default_len as u64
        } else {
            0
        }) as usize;
    let rows = req
        .get("rows")
        .and_then(JsonValue::as_u64)
        .unwrap_or(if phase == Phase::Decode {
            1
        } else {
            default_len as u64
        }) as usize;
    if req.get("chain").is_some() || req.get("time").is_some() {
        return Err(format!(
            "{family} takes its control from the engine and accepts no chain or time switches"
        ));
    }
    if let Some(p) = req.get("pipeline").and_then(JsonValue::as_u64) {
        if p != 1 {
            return Err(format!("{family} runs on one card (pipeline must be omitted or 1)"));
        }
    }
    if let Some(t) = req.get("tile").and_then(JsonValue::as_u64) {
        if t as usize != rows.min(plan::MAX_ROWS) {
            return Err(format!("{family} takes no custom tile width"));
        }
    }
    if phase == Phase::Prefill {
        if prefix != 0
            || !(32..=plan::MAX_PREFILL).contains(&rows)
            || !rows.is_multiple_of(32)
            || (rows > plan::MAX_ROWS && !rows.is_multiple_of(plan::MAX_ROWS))
        {
            return Err(
                "rapid-family prefill requires prefix=0 and rows in 32..=1024 (step 32) or 2048..=8192 (step 1024)"
                    .into(),
            );
        }
    } else if rows != 1 || prefix == 0 || !prefix.is_multiple_of(32) {
        return Err(
            "rapid-family decode requires rows=1 and a positive prefix in multiples of 32".into(),
        );
    }
    let end = prefix.checked_add(rows).ok_or("token interval overflow")?;
    if end as u64 > u64::from(context) {
        return Err(format!(
            "need {end} positions, context is {context}. Increase --context or reduce --prefix or --rows"
        ));
    }
    let samples = req
        .get("samples")
        .and_then(JsonValue::as_u64)
        .unwrap_or(if phase == Phase::Decode { 5 } else { 3 }) as usize;
    if !(2..=20).contains(&samples) {
        return Err("samples must be in 2..=20".into());
    }
    let control_every = req
        .get("control_every")
        .and_then(JsonValue::as_u64)
        .unwrap_or(5) as usize;
    if !(1..=20).contains(&control_every) {
        return Err("control_every must be in 1..=20".into());
    }
    let prompt_path = req
        .get("prompt_path")
        .and_then(JsonValue::as_str)
        .map(str::to_owned);
    Ok((phase, prefix, rows, samples, control_every, prompt_path))
}

fn handle_family_workload(
    c: &Config,
    a: &mut impl Resident,
    st: &mut FamilyLiveState,
    req: &crate::json::JsonValue,
) -> Result<(crate::json::JsonValue, bool), String> {
    use crate::json::JsonValue;
    let (phase, prefix, rows, samples, control_every, prompt_path) =
        match parse_family_workload(req, &c.family, c.context) {
            Ok(v) => v,
            Err(e) => {
                return Ok((
                    live_wire::refused_json("workload", "workload", "refused", &e, None),
                    false,
                ))
            }
        };
    let (pending_tokens, prompt_label) = if let Some(path_str) = prompt_path {
        let p = Path::new(&path_str);
        let raw = match read(p, 16 << 20) {
            Ok(r) => r,
            Err(e) => {
                return Ok((
                    live_wire::refused_json("workload", "workload", "refused", &e, None),
                    false,
                ))
            }
        };
        let tok = match crate::tokenizer::Tokenizer::from_model_dir(&c.model) {
            Ok(t) => t,
            Err(e) => {
                return Ok((
                    live_wire::refused_json(
                        "workload",
                        "workload",
                        "refused",
                        &e.to_string(),
                        None,
                    ),
                    false,
                ))
            }
        };
        let encoded = tok.encode(&raw, false);
        if encoded.is_empty() || encoded.iter().any(|&i| i < 0) {
            return Ok((
                live_wire::refused_json(
                    "workload",
                    "workload",
                    "refused",
                    "empty prompt or invalid token id",
                    None,
                ),
                false,
            ));
        }
        if let Ok(spec) = crate::engine::model_spec(&c.model) {
            if let Err(e) = check_tokens(&encoded, spec.vocab) {
                return Ok((
                    live_wire::refused_json("workload", "workload", "refused", &e, None),
                    false,
                ));
            }
        }
        let label = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("custom")
            .to_owned();
        (Some(encoded), label)
    } else {
        (None, "session".to_owned())
    };
    let candidate_tokens: &[i32] = pending_tokens.as_deref().unwrap_or(&st.tokens);
    if prefix + rows > candidate_tokens.len() {
        let reason = format!(
            "need {} tokens, prompt has {}. Reduce --prefix or --rows, or pass --prompt-path",
            prefix + rows,
            candidate_tokens.len()
        );
        return Ok((
            live_wire::refused_json("workload", "workload", "refused", &reason, None),
            false,
        ));
    }
    if family_gate(c, "begin")? == live_wire::Gate::Yield {
        return Ok((
            live_wire::refused_json(
                "workload",
                "workload",
                "yielding",
                "queue requested card",
                None,
            ),
            true,
        ));
    }
    let empty_sel = BTreeSet::new();
    let empty_cat = Catalog::new();
    let baseline = match run_family_arm(
        c,
        a,
        candidate_tokens,
        phase,
        prefix,
        rows,
        plan::Weights::default(),
        plan::Orders::new(),
        Vec::new(),
        "control",
        samples,
        true,
        None,
        None,
        None,
        &empty_sel,
        &empty_cat,
        true,
    )? {
        FamilyArmRun::Measured(m) if m.exact => m,
        FamilyArmRun::Measured(m) => {
            let _ = c.session.gate_code("end");
            return Err(format!("control baseline failed ({})", m.status));
        }
        FamilyArmRun::Refused(why) => {
            let yield_after = family_gate(c, "end")? == live_wire::Gate::Yield;
            let rep = live_wire::refused_json("workload", "workload", "refused", &why, None);
            st.append_ledger(&rep);
            return Ok((rep, yield_after));
        }
    };
    let mut control_pages = None;
    if let Some(free) = a.control_pages() {
        check_pages(&mut control_pages, free)?;
    }
    if let Some((free, total)) = a.command_pool_pages() {
        POOL.with_borrow_mut(|pool| {
            pool.control_cmd_pages = total.saturating_sub(free);
        });
    }
    st.refresh_pool_pages(a);
    st.workload_index += 1;
    let graphs_tsv = c
        .session
        .root
        .join(format!("graphs-{:03}.tsv", st.workload_index));
    let kernels_tsv = c
        .session
        .root
        .join(format!("kernels-{:03}.tsv", st.workload_index));
    let graph_data: String = baseline
        .catalog
        .iter()
        .map(|(k, (count, shape))| format!("{k}\t{count}\t{shape}\n"))
        .collect();
    fs::write(&graphs_tsv, graph_data).map_err(|e| e.to_string())?;
    fs::write(&kernels_tsv, &baseline.kernels_tsv).map_err(|e| e.to_string())?;
    let yield_after = family_gate(c, "end")? == live_wire::Gate::Yield;
    st.controls += 1;
    let mut signatures = live_wire::Signatures::default();
    signatures.insert(baseline.signature.clone(), "control".into());
    if let Some(tokens) = pending_tokens {
        st.tokens = tokens;
    }
    st.workload = Some(FamilyWorkload {
        phase,
        prefix,
        rows,
        samples,
        control_every,
        prompt_label,
        expected_bits: baseline.bits,
        control_sig: baseline.signature,
        control_med_ns: baseline.med_ns,
        control_drift_pct: 0.0,
        since_control: 0,
        selected: baseline.used,
        graphs: baseline.catalog,
        control_pages,
        signatures,
        graphs_tsv,
        kernels_tsv,
    });
    let mut reply = st.status_json(c, "ready");
    if let JsonValue::Object(ref mut map) = reply {
        map.push(("cmd".into(), JsonValue::Str("workload".into())));
        map.push(("yield_after".into(), JsonValue::Bool(yield_after)));
    }
    st.append_ledger(&reply);
    event(&format!(
        "live_workload\t{}\t{}\t{}\t{}\t{:.3}",
        st.workload_index,
        live_wire::phase_str(phase),
        prefix,
        rows,
        baseline.med_ns as f64 / 1e6
    ));
    Ok((reply, yield_after))
}

fn handle_family_control(
    req: &crate::json::JsonValue,
    c: &Config,
    a: &mut impl Resident,
    st: &mut FamilyLiveState,
) -> Result<(crate::json::JsonValue, bool), String> {
    use crate::json::JsonValue;
    let Some(w) = st.workload.as_mut() else {
        return Ok((
            live_wire::refused_json("control", "control", "refused", "set a workload first", None),
            false,
        ));
    };
    let samples = match live_wire::request_samples(req, w.samples) {
        Ok(n) => n,
        Err(e) => {
            return Ok((
                live_wire::refused_json("control", "control", "refused", &e, None),
                false,
            ));
        }
    };
    if family_gate(c, "begin")? == live_wire::Gate::Yield {
        return Ok((
            live_wire::refused_json(
                "control",
                "control",
                "yielding",
                "queue requested card",
                None,
            ),
            true,
        ));
    }
    let arm = match run_family_arm(
        c,
        a,
        &st.tokens,
        w.phase,
        w.prefix,
        w.rows,
        plan::Weights::default(),
        plan::Orders::new(),
        Vec::new(),
        "control",
        samples,
        true,
        Some(&w.expected_bits),
        Some(&w.control_sig),
        None,
        &w.selected,
        &w.graphs,
        true,
    )? {
        FamilyArmRun::Measured(m) if m.exact => m,
        FamilyArmRun::Measured(m) => {
            let _ = c.session.gate_code("end");
            return Err(format!(
                "control check failed ({}): resident state may be corrupted",
                m.status
            ));
        }
        FamilyArmRun::Refused(why) => {
            let _ = c.session.gate_code("end");
            return Err(format!("control check refused: {why}"));
        }
    };
    if let Some(free) = a.control_pages() {
        check_pages(&mut w.control_pages, free)?;
    }
    let drift = plan::drift_pct(w.control_med_ns, arm.med_ns);
    w.control_med_ns = arm.med_ns;
    w.control_drift_pct = drift;
    w.since_control = 0;
    st.refresh_pool_pages(a);
    st.controls += 1;
    let yield_after = family_gate(c, "end")? == live_wire::Gate::Yield;
    let reply = JsonValue::Object(vec![
        ("ok".into(), JsonValue::Bool(true)),
        ("cmd".into(), JsonValue::Str("control".into())),
        ("exact".into(), JsonValue::Bool(true)),
        ("status".into(), JsonValue::Str("ok".into())),
        ("samples".into(), JsonValue::Int(samples as i64)),
        ("control_ms".into(), live_wire::round3(arm.med_ns as f64 / 1e6)),
        ("drift_pct".into(), live_wire::round3(drift)),
        (
            "unstable".into(),
            JsonValue::Bool(drift > live_wire::DRIFT_LIMIT_PCT),
        ),
        ("session_alive".into(), JsonValue::Bool(true)),
        ("yield_after".into(), JsonValue::Bool(yield_after)),
    ]);
    let mut reply = reply;
    if let (Some(slots), JsonValue::Object(ref mut map)) = (st.code_slots_left(), &mut reply) {
        map.push(("code_slots_left".into(), JsonValue::Int(slots as i64)));
    }
    st.append_ledger(&reply);
    Ok((reply, yield_after))
}

struct ParsedFamilyTry {
    id: String,
    change: String,
    weights: plan::Weights,
    orders: plan::Orders,
    kernels: Vec<plan::Kernel>,
    samples: usize,
    force: bool,
    force_control: bool,
}

fn parse_family_try(
    req: &crate::json::JsonValue,
    w: &FamilyWorkload,
    family: &str,
    kernels_dir: &Path,
) -> Result<ParsedFamilyTry, String> {
    use crate::json::JsonValue;
    let id = req
        .get("id")
        .and_then(JsonValue::as_str)
        .ok_or("try requires a short string id")?
        .to_owned();
    if id.is_empty()
        || id.len() > 80
        || id == "control"
        || !id.as_bytes()[0].is_ascii_alphanumeric()
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    {
        return Err("each try needs a short id matching [a-zA-Z0-9][a-zA-Z0-9._-]{0,79}; 'control' is reserved".into());
    }
    if req.get("tile").is_some()
        || req.get("chain").is_some()
        || req.get("time").is_some()
        || req.get("pipeline").is_some()
    {
        return Err(format!(
            "{family} live mode supports priority weights, captured orders, and TPC kernels only (no tile/chain/time/pipeline switches)"
        ));
    }
    let mut kernels = Vec::new();
    let mut k_targets = Vec::new();
    if let Some(arr) = req.get("kernels") {
        let items = arr.as_array().ok_or("kernels must be a JSON array")?;
        if items.is_empty() || items.len() > 16 {
            return Err("kernels must have 1..=16 replacement entries".into());
        }
        let mut seen_targets = BTreeSet::new();
        for item in items {
            let target = item
                .get("target")
                .and_then(JsonValue::as_str)
                .ok_or("kernel entry needs target")?;
            if target.is_empty()
                || target.len() > 80
                || !target.ends_with(".o")
                || !target.as_bytes()[0].is_ascii_alphanumeric()
                || !target
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
            {
                return Err(format!("invalid kernel target {target:?}"));
            }
            if !seen_targets.insert(target.to_owned()) {
                return Err(format!("duplicate replacement target {target}"));
            }
            let pin_hex = item
                .get("pin")
                .and_then(JsonValue::as_str)
                .ok_or("kernel entry needs pin")?;
            let pin = parse_hex_pin(pin_hex)?;
            let path = item
                .get("path")
                .and_then(JsonValue::as_str)
                .ok_or("kernel entry needs path")?;
            let k = plan::Kernel {
                file: target.to_owned(),
                pin,
            };
            POOL.with_borrow_mut(|pool| pool.check_file(Path::new(path), &k, Some(kernels_dir)))?;
            k_targets.push(target.to_owned());
            kernels.push(k);
        }
    }
    let weights_arr = live_wire::parse_priority(req.get("priority"))?;
    let order_hash = match req.get("order_sha384") {
        Some(v) => Some(v.as_str().ok_or("order_sha384 must be a string")?.to_owned()),
        None => None,
    };
    let order_path = match req.get("order_path") {
        Some(v) => Some(v.as_str().ok_or("order_path must be a string")?.to_owned()),
        None => None,
    };
    if order_hash.is_some() != order_path.is_some() {
        return Err("provide both order_path and order_sha384".into());
    }
    if order_hash.is_some() && weights_arr.iter().any(|&v| v != 0) {
        return Err("choose either priority weights or an explicit order file, not both".into());
    }
    let orders = if let (Some(h), Some(p)) = (&order_hash, &order_path) {
        let data = read(Path::new(p), 4 << 20)?;
        if hash(data.as_bytes()) != *h {
            return Err("wrong order pin".into());
        }
        plan::orders(&data)?
    } else {
        plan::Orders::new()
    };
    let samples = live_wire::request_samples(req, w.samples)?;
    let force = req.get("force").and_then(JsonValue::as_bool).unwrap_or(false);
    let force_control = req
        .get("force_control")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let mut changes = Vec::new();
    if let Some(pri) = live_wire::format_priority_change(weights_arr) {
        changes.push(pri);
    }
    if let Some(h) = &order_hash {
        changes.push(format!("order={}", &h[..h.len().min(12)]));
    }
    if !k_targets.is_empty() {
        changes.push(format!("kernel={}", k_targets.join("+")));
    }
    let change = if changes.is_empty() {
        "control-default".to_owned()
    } else {
        changes.join(" ")
    };
    Ok(ParsedFamilyTry {
        id,
        change,
        weights: plan::Weights(weights_arr),
        orders,
        kernels,
        samples,
        force,
        force_control,
    })
}

fn handle_family_try(
    c: &Config,
    a: &mut impl Resident,
    st: &mut FamilyLiveState,
    req: &crate::json::JsonValue,
) -> Result<(crate::json::JsonValue, bool), String> {
    use crate::json::JsonValue;
    let slots = st.code_slots_left();
    let Some(w) = st.workload.as_mut() else {
        let reply = live_wire::refused_json("try", "try", "refused", "set a workload first", slots);
        st.append_ledger(&reply);
        return Ok((reply, false));
    };
    let parsed = match parse_family_try(req, w, &c.family, &c.kernels) {
        Ok(p) => p,
        Err(e) => {
            let id = req.get("id").and_then(JsonValue::as_str).unwrap_or("try");
            let reply = live_wire::refused_json("try", id, "refused", &e, slots);
            st.append_ledger(&reply);
            return Ok((reply, false));
        }
    };
    if let Err(reason) = check_catalog_orders(&parsed.orders, &w.graphs) {
        let reply = live_wire::refused_json("try", &parsed.id, "refused", &reason, slots);
        st.append_ledger(&reply);
        return Ok((reply, false));
    }
    if family_gate(c, "begin")? == live_wire::Gate::Yield {
        return Ok((
            live_wire::refused_json("try", &parsed.id, "yielding", "queue requested card", slots),
            true,
        ));
    }
    let wall_start = Instant::now();
    let arm = match run_family_arm(
        c,
        a,
        &st.tokens,
        w.phase,
        w.prefix,
        w.rows,
        parsed.weights,
        parsed.orders,
        parsed.kernels,
        &parsed.id,
        parsed.samples,
        false,
        Some(&w.expected_bits),
        None,
        Some(&w.signatures),
        &w.selected,
        &w.graphs,
        parsed.force,
    )? {
        FamilyArmRun::Measured(m) => m,
        FamilyArmRun::Refused(why) => {
            st.refresh_pool_pages(a);
            let slots_now = st.code_slots_left();
            let status = if why.starts_with("code-budget-full") {
                "code-budget-full"
            } else {
                "refused"
            };
            let yield_after = family_gate(c, "end")? == live_wire::Gate::Yield;
            let mut reply =
                live_wire::refused_json("try", &parsed.id, status, &why, slots_now);
            if let JsonValue::Object(ref mut map) = reply {
                map.push(("yield_after".into(), JsonValue::Bool(yield_after)));
            }
            st.append_ledger(&reply);
            return Ok((reply, yield_after));
        }
    };
    st.seq += 1;
    st.tries += 1;
    let mut delta = 0.0;
    let mut control_verified_after_wrong = false;
    let mut ran_control = false;
    let mut drift = w.control_drift_pct;
    let mut unstable = false;
    if arm.status == "ok" {
        st.exact_tries += 1;
        w.signatures.insert(arm.signature.clone(), parsed.id.clone());
        delta = plan::delta_pct(w.control_med_ns, arm.med_ns);
        w.since_control += 1;
    }
    let need_control = parsed.force_control
        || w.since_control >= w.control_every
        || (arm.status == "ok" && delta > live_wire::LEADER_CHECK_PCT);
    let wrong_output = !arm.exact
        && !matches!(
            arm.status.as_str(),
            "unused-kernel" | "unused-graph" | "no-program"
        );
    if wrong_output && !need_control {
        match run_family_arm(
            c,
            a,
            &st.tokens,
            w.phase,
            w.prefix,
            w.rows,
            plan::Weights::default(),
            plan::Orders::new(),
            Vec::new(),
            "control",
            1,
            true,
            Some(&w.expected_bits),
            Some(&w.control_sig),
            None,
            &w.selected,
            &w.graphs,
            true,
        )? {
            FamilyArmRun::Measured(m) if m.exact => {
                if let Some(free) = a.control_pages() {
                    check_pages(&mut w.control_pages, free)?;
                }
                control_verified_after_wrong = true;
            }
            FamilyArmRun::Measured(m) => {
                let _ = c.session.gate_code("end");
                return Err(format!(
                    "control check after wrong candidate '{}' failed ({}): resident state corrupted",
                    parsed.id, m.status
                ));
            }
            FamilyArmRun::Refused(why) => {
                let _ = c.session.gate_code("end");
                return Err(format!("control check after wrong candidate refused: {why}"));
            }
        }
    }
    let mut paired_control_ns = w.control_med_ns;
    if need_control {
        let ctrl = match run_family_arm(
            c,
            a,
            &st.tokens,
            w.phase,
            w.prefix,
            w.rows,
            plan::Weights::default(),
            plan::Orders::new(),
            Vec::new(),
            "control",
            w.samples,
            true,
            Some(&w.expected_bits),
            Some(&w.control_sig),
            None,
            &w.selected,
            &w.graphs,
            true,
        )? {
            FamilyArmRun::Measured(m) if m.exact => m,
            FamilyArmRun::Measured(m) => {
                let _ = c.session.gate_code("end");
                return Err(format!(
                    "periodic control check failed ({}): resident state corrupted",
                    m.status
                ));
            }
            FamilyArmRun::Refused(why) => {
                let _ = c.session.gate_code("end");
                return Err(format!("periodic control check refused: {why}"));
            }
        };
        if let Some(free) = a.control_pages() {
            check_pages(&mut w.control_pages, free)?;
        }
        if wrong_output {
            control_verified_after_wrong = true;
        }
        drift = plan::drift_pct(w.control_med_ns, ctrl.med_ns);
        unstable = drift > live_wire::DRIFT_LIMIT_PCT;
        paired_control_ns = (w.control_med_ns + ctrl.med_ns) / 2;
        if arm.status == "ok" {
            delta = plan::delta_pct(paired_control_ns, arm.med_ns);
        }
        w.control_med_ns = ctrl.med_ns;
        w.control_drift_pct = drift;
        w.since_control = 0;
        st.controls += 1;
        ran_control = true;
    }
    let w_phase = live_wire::phase_str(w.phase);
    let w_prefix = w.prefix;
    let w_rows = w.rows;
    st.refresh_pool_pages(a);
    let slots_after = st.code_slots_left();
    let yield_after = family_gate(c, "end")? == live_wire::Gate::Yield;
    let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    let mut reply_fields = vec![
        ("ok".into(), JsonValue::Bool(true)),
        ("cmd".into(), JsonValue::Str("try".into())),
        ("seq".into(), JsonValue::Int(st.seq as i64)),
        ("id".into(), JsonValue::Str(parsed.id.clone())),
        ("change".into(), JsonValue::Str(parsed.change)),
        ("phase".into(), JsonValue::Str(w_phase.into())),
        ("prefix".into(), JsonValue::Int(w_prefix as i64)),
        ("rows".into(), JsonValue::Int(w_rows as i64)),
        ("status".into(), JsonValue::Str(arm.status.clone())),
        ("exact".into(), JsonValue::Bool(arm.exact)),
        ("med_ms".into(), live_wire::round3(arm.med_ns as f64 / 1e6)),
        ("compute_ms".into(), live_wire::round3(0.0)),
        ("warm_ms".into(), live_wire::round3(arm.warm_us as f64 / 1e3)),
        (
            "readout_ms".into(),
            live_wire::round3(arm.readout_ns as f64 / 1e6),
        ),
        ("wall_ms".into(), live_wire::round3(wall_ms)),
        (
            "control_ms".into(),
            live_wire::round3(paired_control_ns as f64 / 1e6),
        ),
        ("control_compute_ms".into(), live_wire::round3(0.0)),
        ("delta_pct".into(), live_wire::round3(delta)),
        ("compute_delta_pct".into(), live_wire::round3(0.0)),
        ("control_checked".into(), JsonValue::Bool(ran_control)),
        (
            "control_verified_after_wrong".into(),
            JsonValue::Bool(control_verified_after_wrong),
        ),
        ("drift_pct".into(), live_wire::round3(drift)),
        ("unstable".into(), JsonValue::Bool(unstable)),
        ("graphs".into(), JsonValue::Int(arm.graphs as i64)),
        ("nodes".into(), JsonValue::Int(arm.nodes as i64)),
        ("moved".into(), JsonValue::Int(arm.moved as i64)),
        ("binds".into(), JsonValue::Int(arm.binds as i64)),
        ("signature".into(), JsonValue::Str(arm.signature)),
        ("session_alive".into(), JsonValue::Bool(true)),
        ("yield_after".into(), JsonValue::Bool(yield_after)),
        (
            "effective_tries_per_hour".into(),
            live_wire::round2(st.effective_tries_per_hour()),
        ),
    ];
    if let Some(slots_val) = slots_after {
        reply_fields.push(("code_slots_left".into(), JsonValue::Int(slots_val as i64)));
    }
    let reply = JsonValue::Object(reply_fields);
    st.append_ledger(&reply);
    event(&format!(
        "live_try\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.2}",
        st.seq,
        parsed.id,
        arm.status,
        arm.med_ns as f64 / 1e6,
        paired_control_ns as f64 / 1e6,
        delta
    ));
    Ok((reply, yield_after))
}

fn live_screen(c: &Config, a: &mut impl Resident) -> Result<&'static str, String> {
    use crate::json::JsonValue;
    use std::os::unix::fs::PermissionsExt;
    use std::time::Duration;
    let sock_path = c.live_sock.as_ref().ok_or("missing live socket path")?;
    let ledger_path = c.live_ledger.as_ref().ok_or("missing live ledger path")?;
    let b = c.budget;
    println!(
        "RAPID\tstage\t0\t{}\t{}\t0\t{}\t{}\t{}",
        std::process::id(),
        c.pci,
        b.blocks,
        b.weights,
        b.arena
    );
    let load_us = c.start.elapsed().as_micros();
    println!("RAPID\tloaded\t{}\t{}\t{load_us}", c.parent, b.weights);
    a.ready(c)?;
    let control_is = a.control_is();
    event(&format!("note\tcontrol\t{control_is}"));
    event("note\ttimer\tserving-step");
    if c.family == "qwen4" {
        event("note\tqwen4-table\tram");
    }
    c.live.set_phase("ready", "weights resident");
    a.heartbeat("weights resident");
    let (listener, mut guard) = live_wire::SocketGuard::bind(sock_path)?;
    fs::set_permissions(sock_path, fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("chmod {}: {e}", sock_path.display()))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("nonblocking {}: {e}", sock_path.display()))?;
    let init_pool = a.command_pool_pages();
    let mut st = FamilyLiveState {
        started: Instant::now(),
        load_us,
        seq: 0,
        tries: 0,
        exact_tries: 0,
        controls: 0,
        workload_index: 0,
        workload: None,
        tokens: c.tokens.clone(),
        ledger: ledger_path.clone(),
        control_is,
        free_pages: init_pool.map(|(f, _)| f).or_else(|| a.control_pages()),
        total_pages: init_pool.map(|(_, t)| t),
    };
    let ready_path = c.session.root.join("ready.json");
    let ready = st.status_json(c, "ready");
    live_wire::write_atomic(&ready_path, &format!("{}\n", ready.dump()))?;
    guard.arm_ready(ready_path);
    st.append_ledger(&ready);
    event(&format!("live_ready\t{}", sock_path.display()));
    let mut last_activity = Instant::now();
    let mut last_check = Instant::now();
    let mut last_telemetry = Instant::now();
    loop {
        if crate::signals::term_requested() || c.session.root.join("STOP").exists() {
            return Ok("stop");
        }
        if c.session.root.join("DONE").exists() {
            return Ok("finish");
        }
        if last_activity.elapsed().as_secs() >= c.session.wait {
            return Ok("idle");
        }
        if last_check.elapsed() >= Duration::from_secs(1) {
            last_check = Instant::now();
            if family_gate(c, "check")? == live_wire::Gate::Yield {
                return Ok("yield");
            }
        }
        if last_telemetry.elapsed() >= Duration::from_secs(live_wire::IDLE_TELEMETRY_SECS) {
            last_telemetry = Instant::now();
            c.live.set_phase("ready", "Rapid live waiting");
            a.heartbeat("Rapid live waiting");
        }
        match listener.accept() {
            Ok((mut stream, _)) => {
                let req = match live_wire::read_line_json(&mut stream) {
                    Ok(v) => v,
                    Err(e) => {
                        live_wire::write_line_json(
                            &mut stream,
                            &live_wire::refused_json("request", "request", "refused", &e, None),
                        );
                        continue;
                    }
                };
                let cmd = req.get("cmd").and_then(JsonValue::as_str).unwrap_or("");
                match cmd {
                    "status" => {
                        st.refresh_pool_pages(a);
                        let reply = st.status_json(c, "ready");
                        live_wire::write_line_json(&mut stream, &reply);
                    }
                    "stop" => {
                        let reply = JsonValue::Object(vec![
                            ("ok".into(), JsonValue::Bool(true)),
                            ("cmd".into(), JsonValue::Str("stop".into())),
                            ("status".into(), JsonValue::Str("stopping".into())),
                        ]);
                        live_wire::write_line_json(&mut stream, &reply);
                        return Ok("stop");
                    }
                    "workload" => {
                        last_activity = Instant::now();
                        let (reply, yield_after) = handle_family_workload(c, a, &mut st, &req)?;
                        live_wire::write_line_json(&mut stream, &reply);
                        c.live.set_phase("ready", "Rapid live waiting");
                        a.heartbeat("Rapid live waiting");
                        last_telemetry = Instant::now();
                        if yield_after {
                            return Ok("yield");
                        }
                    }
                    "control" => {
                        last_activity = Instant::now();
                        let (reply, yield_after) = handle_family_control(&req, c, a, &mut st)?;
                        live_wire::write_line_json(&mut stream, &reply);
                        c.live.set_phase("ready", "Rapid live waiting");
                        a.heartbeat("Rapid live waiting");
                        last_telemetry = Instant::now();
                        if yield_after {
                            return Ok("yield");
                        }
                    }
                    "try" => {
                        last_activity = Instant::now();
                        let (reply, yield_after) = handle_family_try(c, a, &mut st, &req)?;
                        live_wire::write_line_json(&mut stream, &reply);
                        c.live.set_phase("ready", "Rapid live waiting");
                        a.heartbeat("Rapid live waiting");
                        last_telemetry = Instant::now();
                        if yield_after {
                            return Ok("yield");
                        }
                    }
                    other => {
                        live_wire::write_line_json(
                            &mut stream,
                            &live_wire::refused_json(
                                "request",
                                "request",
                                "refused",
                                &format!("unknown live command {other:?}"),
                                None,
                            ),
                        );
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => return Err(format!("accept {}: {e}", sock_path.display())),
        }
    }
}

impl Config {
    pub(crate) fn available(&self) -> Result<(), String> {
        self.session.available()
    }
    pub(crate) fn closing(&self, why: &str) {
        if !self
            .closing
            .swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            let why = if why == "error" && self.available().is_err() {
                "stop"
            } else {
                why
            };
            event(&format!("closing\t{why}"));
        }
    }
}

fn rounds(c: &Config, a: &mut impl Resident) -> Result<&'static str, String> {
    let b = c.budget;
    println!(
        "RAPID\tstage\t0\t{}\t{}\t0\t{}\t{}\t{}",
        std::process::id(),
        c.pci,
        b.blocks,
        b.weights,
        b.arena
    );
    println!(
        "RAPID\tloaded\t{}\t{}\t{}",
        c.parent,
        b.weights,
        c.start.elapsed().as_micros()
    );
    a.ready(c)?;
    event(&format!("note\tcontrol\t{}", a.control_is()));
    event("note\ttimer\tserving-step");
    if c.family == "qwen4" {
        event("note\tqwen4-table\tram");
    }
    c.live.set_phase("ready", "weights resident");
    a.heartbeat("weights resident");
    let planned = (1..=c.session.rounds)
        .map(|n| c.batch(n))
        .collect::<Result<_, _>>()?;
    let mut rounds = Loaded {
        c,
        a,
        seq: 0,
        references: References::default(),
    };
    group::session(&mut rounds, &c.session.root, planned)
}

struct Loaded<'a, A> {
    c: &'a Config,
    a: &'a mut A,
    seq: u64,
    references: References,
}
impl<A: Resident> group::Rounds for Loaded<'_, A> {
    type Batch = (String, Vec<Trial>, usize);
    fn read(&mut self, n: usize) -> Result<Self::Batch, String> {
        self.c.batch(n)
    }
    fn idle(&mut self, n: usize) -> Result<Option<&'static str>, String> {
        self.c.session.wait_for(n)
    }
    fn run(&mut self, n: usize, (pin, ts, samples): &Self::Batch) -> Result<bool, String> {
        let c = self.c;
        let s = &c.session;
        let a = &mut *self.a;
        let base = ts[0].control();
        let round = Instant::now();
        let mut r = Round {
            references: &mut self.references,
            samples: *samples,
            n,
            seq: self.seq,
            reference: None,
            control: None,
            graphs: Default::default(),
            pages: BTreeMap::new(),
            seen: BTreeMap::new(),
            selected: BTreeSet::new(),
            record: None,
            anchor: None,
            twin: None,
        };
        if let Some(replay) = base.replay {
            // One replay per arm. The control's is the record every candidate is compared with.
            let blocks = base.rows / plan::BLOCK_ROWS;
            println!(
                "RAPID\tround\t{n}\tReplay{:?}\t0\t{}\t{}\t{pin}\t1",
                base.phase,
                base.rows,
                ts.len()
            );
            let (own, again) = (replay.windows(blocks), replay.repeats(blocks));
            event(&format!(
                "walk\t{n}\t{blocks}\t{}\t{}\t{}\t{}\t{}",
                plan::BLOCK_ROWS,
                replay.generate,
                replay.window,
                group::stretches(&own),
                group::stretches(&again)
            ));
            let arm = Instant::now();
            s.attempt(|| r.replay(c, a, &base, Part::Record).map(drop))?;
            let walk_us = arm.elapsed().as_micros();
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|e| e.to_string())?
                .as_secs();
            let left = group::seconds_left(s.end, now);
            let each = own.iter().chain(&again).map(|s| s.1 - s.0).sum();
            let cold = replay.window != 0;
            if let Err((need, left)) = plan::replay_fits(walk_us, blocks, each, cold, ts.len(), left) {
                event(&format!("skipped\t{n}\t{need}\t{left}"));
                return Ok(false);
            }
            if cold {
                s.attempt(|| r.replay(c, a, &base, Part::Twin).map(drop))?;
            }
            for t in ts {
                s.attempt(|| {
                    r.replay(c, a, t, Part::Candidate)?;
                    r.replay(c, a, &base, Part::Anchor).map(drop)
                })?
            }
            self.seq = r.seq;
            event(&format!("complete\t{n}\t{}", round.elapsed().as_micros()));
            return Ok(true);
        }
        println!(
            "RAPID\tround\t{n}\t{:?}\t{}\t{}\t{}\t{pin}\t{samples}",
            base.phase,
            base.prefix,
            base.rows,
            ts.len()
        );
        let arm = Instant::now();
        s.attempt(|| r.arm(c, a, &base, true))?;
        let arm_us = arm.elapsed().as_micros();
        // TODO(proof #1217): admit a whole bracketed round before the queue's last attempt, or retire all free slots.
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_secs();
        let left = group::seconds_left(s.end, now);
        if let Err((need, left)) = plan::round_fits(arm_us, ts.len(), left) {
            event(&format!("skipped\t{n}\t{need}\t{left}"));
            return Ok(false);
        }
        for t in ts {
            s.attempt(|| {
                r.arm(c, a, t, false)?;
                r.arm(c, a, &base, true)
            })?
        }
        self.seq = r.seq;
        event(&format!("complete\t{n}\t{}", round.elapsed().as_micros()));
        Ok(true)
    }
}

type Check = fn(&Config) -> Result<Budget, String>;
type Run = fn(&Config) -> Result<(), String>;
fn adapter(family: &str) -> Result<(Check, Run), String> {
    use super::{gemma4, inkling2, muse_glimmer, qwen3, qwen4};
    match family {
        "muse" => Ok((muse_glimmer::rapid::check, muse_glimmer::rapid::run)),
        "gemma4" => Ok((gemma4::rapid::check, gemma4::rapid::run)),
        "inkling2" => Ok((inkling2::rapid::check, inkling2::rapid::run)),
        "qwen3" => Ok((qwen3::rapid::check, qwen3::rapid::run)),
        "qwen4" => Ok((qwen4::rapid::check, qwen4::rapid::run)),
        _ => Err("unsupported Direct family".into()),
    }
}
// TODO(proof #1217): one single-device plan must fit before any weight upload.
fn budget(b: Budget) -> Result<u64, String> {
    let total = b.arena.checked_add(b.overhead).ok_or("memory overflow")?;
    if b.blocks == 0 || b.weights == 0 || b.weights > b.arena || total > b.usable {
        return Err("invalid Direct memory budget".into());
    }
    Ok(total)
}
enum WorkerWait {
    SkippedStop,
    Exited(gaudium_base::process::ExitStatus),
}

/// Spawn the Direct worker child and supervise it so parent-only stop signals (SIGTERM/SIGINT)
/// are forwarded via `bundle/STOP` + `stop_child` (waiting until the child catches SIGTERM so
/// startup is never killed abruptly, retrying while live), and the child is always reaped before returning.
// TODO(proof #1217): coordinator forwards stop via STOP + stop_child and reaps its worker before returning.
fn run_coordinated_worker(
    mut cmd: gaudium_base::process::Command,
    stop_file: &Path,
    stop_requested: impl Fn() -> bool,
) -> Result<WorkerWait, String> {
    if stop_requested() || stop_file.exists() {
        let _ = fs::write(stop_file, b"");
        return Ok(WorkerWait::SkippedStop);
    }
    let mut child = cmd.spawn().map_err(|e| e.to_string())?;
    let mut stop_written = false;
    let mut signalled = false;
    loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            return Ok(WorkerWait::Exited(status));
        }
        if stop_requested() || stop_file.exists() {
            if !stop_written {
                let _ = fs::write(stop_file, b"");
                stop_written = true;
            }
            if !signalled {
                signalled = crate::signals::stop_child(&mut child);
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
}

fn read_bytes(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|f| std::io::Read::take(f, limit as u64 + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.is_empty() || bytes.len() > limit {
        return Err(format!("{} must contain 1..{limit} bytes", path.display()));
    }
    Ok(bytes)
}

pub fn command() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() == 3 && args[0] == "compare-records" {
        let a = read_bytes(Path::new(&args[1]), group::MAX_RECORD_BYTES)?;
        let b = read_bytes(Path::new(&args[2]), group::MAX_RECORD_BYTES)?;
        println!("{}", group::compare_record_bytes(&a, &b)?);
        return Ok(());
    }
    let [mode, dir, model, kernels, prompt, rest @ ..] = args.as_slice() else {
        return Err("use tools/rapid".into());
    };
    if mode == "run" || mode == "live" {
        let want = if mode == "live" { 5 } else { 4 };
        if rest.len() != want {
            return Err("missing grant".into());
        }
        let mut cmd = gaudium_base::process::Command::new(
            std::env::current_exe().map_err(|e| e.to_string())?,
        );
        cmd.arg("--rapid-direct-worker")
            .args(&args[1..])
            .arg(std::process::id().to_string());
        let stop_file = Path::new(dir).join("STOP");
        match run_coordinated_worker(cmd, &stop_file, crate::signals::term_requested)? {
            WorkerWait::SkippedStop => {
                event("closing\tstop");
                println!("RAPID\tclosed");
                return Ok(());
            }
            WorkerWait::Exited(status) => {
                if !status.success() {
                    return Err(format!("Direct worker exited {status}"));
                }
                println!("RAPID\tclosed");
                return Ok(());
            }
        }
    }
    let root = PathBuf::from(dir);
    if mode == "--rapid-direct-worker"
        && (crate::signals::term_requested() || root.join("STOP").exists())
    {
        event("closing\tstop");
        return Ok(());
    }
    let family = read(Path::new("files/family"), 64)?.trim().to_string();
    let (check, run) = adapter(&family)?;
    let settings = read(&root.join("session"), 256)?;
    let fields: Vec<_> = settings.split_whitespace().collect();
    let ["rapid2", rounds, samples, wait, "0", ctx, "bf16", "1"] = fields.as_slice() else {
        return Err("expected single-card BF16 family plan with no extra reserve".into());
    };
    let mut s = Session {
        root,
        rounds: rounds.parse().map_err(|_| "invalid rounds")?,
        samples: samples.parse().map_err(|_| "invalid samples")?,
        wait: wait.parse().map_err(|_| "invalid idle limit")?,
        queue: PathBuf::new(),
        end: 0,
    };
    let context: u32 = ctx.parse().map_err(|_| "invalid context")?;
    let live_mode = s.rounds == 0;
    let wait_max = if live_mode { 900 } else { 120 };
    if (!live_mode && !(1..=MAX_ROUNDS).contains(&s.rounds))
        || !(2..=20).contains(&s.samples)
        || (live_mode && s.wait == 0)
        || s.wait > wait_max
        || !(1024..=plan::MAX_CONTEXT as u32).contains(&context)
        || context % 1024 != 0
    {
        return Err("invalid Direct session limits".into());
    }
    let model = PathBuf::from(model);
    let tokenizer =
        crate::tokenizer::Tokenizer::from_model_dir(&model).map_err(|e| e.to_string())?;
    // A replay reads a stream as long as the context: allow the text of a million tokens.
    let tokens = tokenizer.encode(&read(Path::new(prompt), 16 << 20)?, false);
    if tokens.is_empty() || tokens.iter().any(|x| *x < 0) {
        return Err("invalid token input".into());
    }
    let bytes: Vec<_> = tokens.iter().flat_map(|x| x.to_le_bytes()).collect();
    println!(
        "RAPID\tinput\t{}\t{}\t{}\t{}\t{context}",
        tokens.len(),
        hash(&bytes),
        s.samples,
        s.rounds
    );
    println!("RAPID\tscope\tdirect-logits");
    let mut parent = 0;
    let mut pci = String::new();
    let mut h6 = PathBuf::new();
    let mut live_sock = None;
    let mut live_ledger = None;
    match (mode.as_str(), rest) {
        ("check", []) => {}
        ("--rapid-direct-worker", [device, end, queue, coeff, pid]) => {
            if live_mode {
                return Err("live session passed to run. Use tools/rapid live start".into());
            }
            if std::env::var("GAUDI_CARD_OWNER")
                .unwrap_or_default()
                .is_empty()
                || std::env::var("GAUDI_CARD_PCI").as_ref() != Ok(device)
            {
                return Err("missing or mismatched PCI grant".into());
            }
            pci = device.clone();
            h6 = coeff.into();
            parent = pid.parse().map_err(|_| "invalid parent")?;
            s.end = end.parse().map_err(|_| "invalid deadline")?;
            s.queue = queue.into();
            s.available()?;
            s.gate("check")?;
            if crate::signals::term_requested() || s.root.join("STOP").exists() {
                event("closing\tstop");
                return Ok(());
            }
        }
        ("--rapid-direct-worker", [device, sock, ledger, queue, coeff, pid]) => {
            if !live_mode {
                return Err("live mode requires rounds=0 in session file".into());
            }
            if std::env::var("GAUDI_CARD_OWNER")
                .unwrap_or_default()
                .is_empty()
                || std::env::var("GAUDI_CARD_PCI").as_ref() != Ok(device)
            {
                return Err("missing or mismatched PCI grant".into());
            }
            pci = device.clone();
            h6 = coeff.into();
            parent = pid.parse().map_err(|_| "invalid parent")?;
            s.end = u64::MAX;
            s.queue = queue.into();
            if live_wire::gate_from_code("check", s.gate_code("check")?)? == live_wire::Gate::Yield
            {
                event("closing\tyield");
                return Ok(());
            }
            if crate::signals::term_requested() || s.root.join("STOP").exists() {
                event("closing\tstop");
                return Ok(());
            }
            live_sock = Some(PathBuf::from(sock));
            live_ledger = Some(PathBuf::from(ledger));
        }
        _ => return Err("invalid command".into()),
    }
    let mut c = Config {
        family,
        model,
        kernels: kernels.into(),
        tokens,
        context,
        session: s,
        closing: Default::default(),
        usable: 95 << 30,
        live: crate::live_report::LiveReporter::disabled(),
        budget: Budget::default(),
        pci,
        h6,
        parent,
        start: Instant::now(),
        live_sock,
        live_ledger,
    };
    let count =
        (1..=c.session.rounds).try_fold(0, |sum, i| c.batch(i).map(|(_, v, _)| sum + v.len()))?;
    // TODO(proof #1217): only a host check may substitute the advertised capacity for the owner's actual card limit.
    if mode == "check" {
        super::direct_hbm::assume(c.usable + super::direct_hbm::SCAL_OVERHEAD);
    }
    let b = check(&c)?;
    let total = budget(b)?;
    c.budget = b;
    println!("RAPID\tgroup\t1\t{}", b.blocks);
    // (the plan line admits BF16 only, and `config` loads the weights in BF16)
    println!("RAPID\tformats\tweights=bf16\tkv=bf16");
    println!(
        "RAPID\tbudget\t0\t{}\t{total}\t0\t{}\t{}\t0\t0\t{}\t{}",
        b.usable,
        b.usable - total,
        b.weights,
        b.overhead,
        b.arena
    );
    if mode == "check" {
        println!("RAPID\tchecked\t{count}");
        return Ok(());
    }
    if crate::signals::term_requested() || c.session.root.join("STOP").exists() {
        c.closing("stop");
        return Ok(());
    }
    if matches!(c.family.as_str(), "muse" | "qwen3" | "qwen4") {
        c.live = crate::live_report::LiveReporter::for_active_device(&c.model);
        c.live.set_phase("loading", "Rapid Direct");
    }
    let result = run(&c);
    if result.is_err() {
        c.closing("error");
    }
    c.live.set_phase("closing", "Rapid Direct");
    result
}

// TODO(proof #1217): dropping a program returns all command pages before rebind.
pub(crate) fn check_pages(previous: &mut Option<usize>, free: usize) -> Result<(), String> {
    if *previous.get_or_insert(free) != free {
        return Err("command page count changed after program release".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_typed_capacity_errors_from_prepare_are_refusals() {
        for error in [PacketError::CommandSpace, PacketError::CompactTableSpace] {
            assert!(matches!(
                prepare_error(error.into()),
                RebindError::Refused(cause) if cause.downcast_ref() == Some(&error)
            ));
        }
        assert!(matches!(
            prepare_error(PacketError::Length.into()),
            RebindError::Fatal(cause) if cause.downcast_ref() == Some(&PacketError::Length)
        ));
        for error in [
            PacketError::CommandSpace.to_string(),
            "(3 pages available): invalid packet length or count".to_owned(),
            "DAG command page readback mismatch".to_owned(),
        ] {
            assert!(matches!(
                prepare_error(error.clone().into()),
                RebindError::Fatal(cause) if cause.to_string() == error
            ));
        }
    }

    #[test]
    fn preparation_rollback_failure_keeps_both_causes_and_stops() {
        let error = super::super::direct_prefix::each(
            &mut (),
            [false, true],
            |_, full| {
                if full { Err(PacketError::CommandSpace.into()) } else { Ok(()) }
            },
            |_, ()| Err("program release failed".into()),
        ).unwrap_err();
        assert!(matches!(
            prepare_error(error),
            RebindError::Fatal(cause) if cause.to_string().contains(&PacketError::CommandSpace.to_string())
                && cause.to_string().contains("program release failed")
        ));
    }

    #[test]
    fn replacement_preserves_routing_and_bounded_completion_windows() {
        assert!(valid_completion(&[127, 1], 128, true, true));
        assert!(!valid_completion(&[127, 1], 128, false, true));
        assert!(!valid_completion(&[128], 128, false, false));
        assert!(!valid_completion(&[1, 0], 1, false, false));
        assert!(!valid_completion(&[1, 1], 1, false, false));
        assert!(!valid_completion(&[], 0, false, false));
    }

    #[test]
    fn control_keeps_the_serving_nodes_in_place_and_only_records_the_measured_phase() {
        use g2cf_exec::{arena::Arena, packets::dag::EdmaTransfer, tpc::Element};
        let slab = Arena::hbm(0x1001_6000_0000_0000, 4096).unwrap().backing();
        let copy = EdmaTransfer::linear(
            slab.subspan(0, 128).unwrap(),
            slab.subspan(128, 128).unwrap(),
            128,
            Element::Bf16,
        )
        .unwrap();
        let nodes = vec![Node {
            op: Operation::Edma(copy),
            after: vec![],
        }];
        control(1, 32, || {
            let ptr = nodes.as_ptr();
            let nodes = issue(nodes).unwrap();
            assert_eq!(nodes.as_ptr(), ptr);
            assert_eq!(checkpoint(), 1);
            recording(|| {
                let nodes = record(nodes, || Mode::Tiled);
                assert_eq!(nodes.as_ptr(), ptr);
                PROGRAMS.with_borrow_mut(|p| {
                    let p = p.as_mut().unwrap();
                    p.replace(42, true);
                    assert_eq!(p.recipes[&42].nodes.len(), 1);
                    p.replace(42, false);
                    assert!(p.recipes.is_empty());
                });
                assert!(!PROGRAMS.with_borrow(|p| p.as_ref().unwrap().measuring));
                measured(|| assert!(PROGRAMS.with_borrow(|p| p.as_ref().unwrap().measuring)));
                assert!(!PROGRAMS.with_borrow(|p| p.as_ref().unwrap().measuring));
            });
        });
    }

    #[test]
    fn a_capture_that_moves_a_predecessor_behind_its_consumer_is_refused() {
        use g2cf_exec::{arena::Arena, packets::dag::EdmaTransfer, tpc::Element};
        let slab = Arena::hbm(0x1001_6000_0000_0000, 4096).unwrap().backing();
        let copy = |from, to, after| Node {
            op: Operation::Edma(
                EdmaTransfer::linear(
                    slab.subspan(from, 128).unwrap(),
                    slab.subspan(to, 128).unwrap(),
                    128,
                    Element::Bf16,
                )
                .unwrap(),
            ),
            after,
        };
        let nodes = vec![copy(0, 128, vec![]), copy(128, 256, vec![0])];
        let fixed = BTreeSet::new();
        let shape = plan::describe(&direct_schedule::seen(&nodes, &fixed));
        ACTIVE.set(Some(Binding {
            orders: [(hash(shape.as_bytes()), vec![1, 0])].into(),
            ..Default::default()
        }));
        let result = issue_with_fixed(nodes, &fixed);
        assert!(ACTIVE.take().unwrap().issued.is_empty());
        assert!(matches!(
            result,
            Err(RebindError::Refused(cause)) if cause.to_string() == "invalid issue at 0, source 1"
        ));
    }

    fn trial() -> Trial {
        plan::batch("test\tprefill\t0\t32\t32\t0\t0\t0\t0,0,0,0,0,0\t-\t-")
            .unwrap()
            .remove(0)
    }

    fn session() -> Session {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("rapid-family-{}-{unique}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Session {
            root,
            rounds: 1,
            samples: 3,
            wait: 1,
            queue: "/bin/true".into(),
            end: u64::MAX,
        }
    }

    #[test]
    fn exclusive_stop_slot_or_arrived_batch() {
        let mut s = session();
        fs::write(s.root.join("DONE"), "").unwrap();
        fs::create_dir(s.dir(2)).unwrap();
        assert!(!group::retire(&s.dir(2)).unwrap());
        assert_eq!(s.wait_for(2), Ok(None));
        assert_eq!(s.wait_for(3), Ok(Some("finish")));
        assert!(s.dir(3).is_file());
        assert!(fs::rename(s.dir(2), s.dir(3)).is_err());
        assert!(s.wait_for(3).is_err());
        s.queue = "/bin/false".into();
        assert!(s.wait_for(4).is_err());
        assert!(s.dir(4).is_file());
        fs::write(s.root.join("STOP"), "").unwrap();
        assert!(s.wait_for(2).is_err());
        assert!(s.dir(2).is_dir());
        assert!(s.wait_for(5).is_err());
        assert!(s.dir(5).is_file());
        fs::remove_dir_all(s.root).unwrap();
    }

    #[test]
    fn a_refusal_and_nonfinite_row_still_run_closing_controls_but_execution_errors_stop() {
        struct Replay {
            calls: Vec<usize>,
            fail: bool,
        }
        impl Resident for Replay {
            fn retire(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn rebind(&mut self, _: usize, _: usize) -> Result<(), RebindError> {
                self.calls.push(0);
                ACTIVE.with_borrow_mut(|a| a.as_mut().unwrap().issued.push(graph("ready")));
                if self.calls.len() == 2 {
                    return Err(RebindError::Refused("refused".into()));
                }
                Ok(())
            }
            fn reset(&mut self, _: &[i32]) -> Result<(), String> {
                Ok(())
            }
            fn forward(&mut self, _: &[i32], _: usize, _: bool) -> Result<(), String> {
                *self.calls.last_mut().unwrap() += 1;
                if self.calls.len() == 4 && self.fail {
                    return Err("launch failed".into());
                }
                Ok(())
            }
            fn scores(&mut self) -> Result<Vec<f32>, String> {
                match self.calls.len() {
                    4 => Ok(vec![f32::NAN]),
                    _ => Ok(vec![1., 2.]),
                }
            }
        }
        let mut s = session();
        s.wait = 0;
        fs::create_dir(s.dir(1)).unwrap();
        fs::write(s.dir(1).join("plan"), "a\tprefill\t0\t32\t32\t0\t0\t0\t0,0,0,0,0,0\t-\t-\nb\tprefill\t0\t32\t32\t0\t0\t0\t0,0,0,0,0,0\t-\t-").unwrap();
        fs::write(s.dir(1).join("samples"), "2").unwrap();
        let mut c = Config {
            session: s,
            closing: Default::default(),
            start: Instant::now(),
            parent: 1,
            model: Default::default(),
            kernels: Default::default(),
            h6: Default::default(),
            context: 1024,
            pci: String::new(),
            family: "test".into(),
            live: crate::live_report::LiveReporter::disabled(),
            usable: 0,
            tokens: vec![1; 32],
            budget: Budget::default(),
            live_sock: None,
            live_ledger: None,
        };
        let mut replay = Replay {
            calls: vec![],
            fail: false,
        };
        screen(&c, &mut replay).unwrap();
        assert_eq!(replay.calls, [3, 0, 3, 1, 3]);
        assert!(c.session.dir(2).is_file());
        fs::remove_file(c.session.dir(2)).unwrap();
        fs::create_dir(c.session.dir(2)).unwrap();
        fs::copy(c.session.dir(1).join("plan"), c.session.dir(2).join("plan")).unwrap();
        assert_eq!(rounds(&c, &mut replay), Ok("done"));
        assert_eq!(replay.calls.len(), 15);
        assert!(c.session.dir(3).is_file());
        c.session.end = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 60;
        assert_eq!(rounds(&c, &mut replay), Ok("lease"));
        assert_eq!(replay.calls.len(), 16);
        assert!(c.session.dir(2).is_dir());
        assert!((3..=MAX_ROUNDS).all(|n| c.session.dir(n).is_file()));
        c.session.end = u64::MAX;
        let mut fail = Replay {
            calls: vec![],
            fail: true,
        };
        assert_eq!(screen(&c, &mut fail).unwrap_err(), "launch failed");
        assert_eq!(fail.calls, [3, 0, 3, 1]);
        assert!(ACTIVE.take().is_none());
        fs::remove_dir_all(c.session.root).unwrap();
    }

    // A model whose answer after a row depends on every token read so far. The first priority
    // weight of the bound candidate selects a fault.
    struct Toy {
        state: u64,
        pos: usize,
        last: Vec<i32>,
        mode: i32,
        broken: bool,
        walks: usize,
        kept: Vec<Option<(u64, usize)>>,
        // A load that makes one program per block as a request reaches it, and holds them until
        // its programs are released (or, with `evict`, drops older programs as pages run short).
        // `lost` pages never come back.
        lazy: bool,
        evict: bool,
        made: usize,
        lost: usize,
    }
    const WRONG: usize = 8191;
    // A generated position that no window of a twelve-block replay covers.
    const UNSEEN: usize = 5 * 4096 + 4095;
    impl Toy {
        fn new() -> Self {
            Toy {
                state: 0,
                pos: 0,
                last: vec![],
                mode: 0,
                broken: false,
                walks: 0,
                kept: vec![],
                lazy: false,
                evict: false,
                made: 0,
                lost: 0,
            }
        }
        fn eat(&mut self, id: i32) -> i32 {
            self.state = self
                .state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(id as u64 + 1);
            self.pos += 1;
            let pick = ((self.state >> 33) % 50) as i32;
            // One wrong token: the one generated for position WRONG, or with mode 4 for UNSEEN.
            pick + i32::from((self.mode == 1 || self.broken) && self.pos == WRONG)
                + i32::from(self.mode == 4 && self.pos == UNSEEN)
        }
    }
    impl Resident for Toy {
        fn retire(&mut self) -> Result<(), String> {
            self.made = 0;
            Ok(())
        }
        fn control_pages(&self) -> Option<usize> {
            self.lazy.then(|| 1000 - self.made - self.lost)
        }
        fn rebind(&mut self, prefix: usize, rows: usize) -> Result<(), RebindError> {
            assert!(replaying() && prefix == 0 && rows == plan::MAX_ROWS);
            self.mode = ACTIVE.with_borrow(|a| a.as_ref().unwrap().weights.0[0]);
            let key = format!("toy-{}", self.mode);
            ACTIVE.with_borrow_mut(|a| a.as_mut().unwrap().issued.push(graph(&key)));
            // A candidate that damages the load: every later program answers wrongly.
            self.broken |= self.mode == 5;
            // A candidate under which the load runs a program the control did not.
            if self.mode == 6 {
                ACTIVE.with_borrow_mut(|a| a.as_mut().unwrap().used.insert(1));
            }
            if self.mode == 9 {
                return Err(RebindError::Refused("no such program".into()));
            }
            Ok(())
        }
        fn reset(&mut self, prefix: &[i32]) -> Result<(), String> {
            assert!(prefix.is_empty());
            (self.state, self.pos, self.walks) = (0, 0, self.walks + 1);
            self.kept.clear();
            Ok(())
        }
        fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Result<(), String> {
            assert!(decode && ids.len() == 1 && pos == self.pos);
            self.last = vec![self.eat(ids[0])];
            Ok(())
        }
        fn extend(&mut self, ids: &[i32], pos: usize) -> Result<(), String> {
            // Every block starts on the grid and reads all rows that are not generated.
            assert!(pos == self.pos && pos % plan::BLOCK_ROWS == 0 && ids.len() == 4094);
            let need = pos / plan::BLOCK_ROWS + 1;
            self.made = if self.evict { need } else { self.made.max(need) };
            self.last = ids.iter().map(|&id| self.eat(id)).collect();
            Ok(())
        }
        fn mark(&mut self, slot: usize) -> Result<bool, String> {
            assert!(slot < plan::MAX_MARKS && self.pos % plan::BLOCK_ROWS == 0);
            self.kept.resize(self.kept.len().max(slot + 1), None);
            self.kept[slot] = Some((self.state, self.pos));
            Ok(true)
        }
        fn rewind(&mut self, slot: usize) -> Result<(), String> {
            (self.state, self.pos) = self.kept[slot].ok_or("nothing kept")?;
            Ok(())
        }
        fn pick(&mut self) -> Result<i32, String> {
            Ok(*self.last.last().unwrap())
        }
        fn scores(&mut self) -> Result<Vec<f32>, String> {
            // Mode 2 changes a score late in the stream and leaves every token as it was.
            let late = self.mode == 2 && self.pos > 6000;
            Ok(vec![(self.state >> 40) as f32, f32::from(u8::from(late))])
        }
    }

    fn replay_config(lines: &[&str]) -> Config {
        let mut s = session();
        s.wait = 0;
        fs::create_dir(s.dir(1)).unwrap();
        fs::write(s.dir(1).join("plan"), lines.join("\n")).unwrap();
        Config {
            session: s,
            closing: Default::default(),
            start: Instant::now(),
            parent: 1,
            model: Default::default(),
            kernels: Default::default(),
            h6: Default::default(),
            context: 12 * 4096,
            pci: String::new(),
            family: "test".into(),
            live: crate::live_report::LiveReporter::disabled(),
            usable: 0,
            tokens: (0..12 * 4096).map(|i| i * 7 % 50).collect(),
            budget: Budget::default(),
            live_sock: None,
            live_ledger: None,
        }
    }

    fn replay_line(id: &str, mode: i32) -> String {
        format!("{id}\treplay-prefill\t0\t12288\t1024\t0\t0\t0\t{mode},0,0,0,0,0\t-\t-\t-\t2:0")
    }

    #[test]
    fn rebind_failure_reports_and_drain() {
        // Capture the actual runner protocol lines from a host-only Resident.
        const CASE: &str = "RUST_TEST_RAPID_REBIND_CASE";
        const CHECK: &str = "DAG command image changed after execution";
        const SHAPE: &str = "M0;M0,0";
        if let Ok(case) = std::env::var(CASE) {
            struct Probe {
                error: Option<(i32, RebindError)>,
                binds: Vec<i32>,
                resets: usize,
            }

            impl Resident for Probe {
                fn retire(&mut self) -> Result<(), String> {
                    assert!(ACTIVE.with_borrow(Option::is_none));
                    Ok(())
                }
                fn rebind(&mut self, _: usize, _: usize) -> Result<(), RebindError> {
                    let mode = ACTIVE.with_borrow_mut(|a| {
                        let a = a.as_mut().unwrap();
                        assert!(a.orders.is_empty(), "invalid order reached rebind");
                        a.issued.push(Graph {
                            key: hash(SHAPE.as_bytes()),
                            shape: SHAPE.into(),
                            order: vec![0, 1],
                        });
                        a.weights.0[0]
                    });
                    self.binds.push(mode);
                    if self.error.as_ref().is_some_and(|(at, _)| mode == *at) {
                        return Err(self.error.take().unwrap().1);
                    }
                    Ok(())
                }
                fn reset(&mut self, _: &[i32]) -> Result<(), String> {
                    assert_ne!(self.binds.last(), Some(&1));
                    self.resets += 1;
                    Ok(())
                }
                fn forward(&mut self, _: &[i32], _: usize, _: bool) -> Result<(), String> {
                    Ok(())
                }
                fn extend(&mut self, _: &[i32], _: usize) -> Result<(), String> {
                    Ok(())
                }
                fn scores(&mut self) -> Result<Vec<f32>, String> {
                    Ok(vec![1., 2.])
                }
            }

            let (path, outcome) = case.split_once('/').unwrap();
            let replay = path == "replay";
            let line = |id, mode| {
                if replay {
                    replay_line(id, mode)
                } else {
                    format!("{id}\tprefill\t0\t32\t32\t0\t0\t0\t{mode},0,0,0,0,0\t-\t-")
                }
            };
            let refused = outcome == "refused";
            let captured = outcome == "captured";
            let control_refused = outcome == "control-refused";
            let mut blocked = line("blocked", i32::from(!captured));
            let order_file = format!("{}\t1,0\n", hash(SHAPE.as_bytes()));
            let pin = hash(order_file.as_bytes());
            if captured {
                if replay {
                    blocked = blocked.replace("-\t2:0", &format!("{pin}\t2:0"));
                } else {
                    blocked.push_str(&format!("\t{pin}"));
                }
            }
            let c = replay_config(&[&blocked, &line("next", 2)]);
            if captured {
                fs::write(c.session.dir(1).join(format!("{pin}.order")), order_file).unwrap();
            }
            use super::super::direct_prefix::preparation_context;
            let error = if refused || control_refused {
                PacketError::CommandSpace.into()
            } else {
                CHECK.into()
            };
            let mut probe = Probe {
                error: Some((
                    i32::from(!control_refused),
                    prepare_error(preparation_context(error, |e| format!("prepare fixture: {e}"))),
                )),
                binds: vec![],
                resets: 0,
            };
            let work = screen(&c, &mut probe);
            assert!(ACTIVE.with_borrow(Option::is_none));
            let samples = if replay { 1 } else { c.session.samples + 1 };
            if refused || captured {
                let expected: &[i32] = if captured { &[0, 0, 2, 0] } else { &[0, 1, 0, 2, 0] };
                assert_eq!(probe.binds, expected);
                // A timed candidate equivalent to the control stops after its duplicate warmup.
                assert_eq!(probe.resets, 3 * samples + 1);
                assert_eq!(finish(work, Ok(())), Ok(()));
            } else {
                if control_refused {
                    assert_eq!(probe.binds, [0]);
                    assert_eq!(probe.resets, 0);
                } else {
                    assert_eq!(probe.binds, [0, 1]);
                    assert_eq!(probe.resets, samples);
                }
                let close = match outcome {
                    "close-fails" => Err("close failed".into()),
                    "release-fails" => {
                        use super::super::direct_close::release_and_close;

                        let calls = std::cell::RefCell::new(Vec::new());
                        let closed = release_and_close(
                            [Ok(()), Ok(())],
                            &calls,
                            ["first program", "last program"],
                            |calls, program| {
                                calls.borrow_mut().push(program);
                                if program == "first program" {
                                    Err("resident program release failed")
                                } else {
                                    Ok(())
                                }
                            },
                            |calls| {
                                calls.borrow_mut().push("SDK close");
                                Ok::<_, &str>(())
                            },
                        );
                        assert_eq!(*calls.borrow(), ["first program", "last program", "SDK close"]);
                        closed.map_err(|e| format!("Gemma 4 close: {e}"))
                    }
                    _ => Ok(()),
                };
                let reason = finish(work, close).unwrap_err();
                let diagnostic = if control_refused {
                    format!("Rapid round 1 control rebind: prepare fixture: {}", PacketError::CommandSpace)
                } else {
                    format!("Rapid round 1 blocked rebind: prepare fixture: {CHECK}")
                };
                assert!(reason.starts_with(&diagnostic));
                assert_eq!(reason.contains("close failed"), outcome == "close-fails");
                assert_eq!(
                    reason.contains("Gemma 4 close: resident program release failed"),
                    outcome == "release-fails"
                );
                eprintln!("{reason}");
            }
            fs::remove_dir_all(c.session.root).unwrap();
            return;
        }

        let (_, module) = module_path!().split_once("::").unwrap();
        let test = format!("{module}::rebind_failure_reports_and_drain");
        for path in ["timed", "replay"] {
            for outcome in ["refused", "captured", "control-refused", "verified-failure", "close-fails", "release-fails"] {
                let case = format!("{path}/{outcome}");
                let run = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", &test, "--nocapture"])
                    .env(CASE, &case)
                    .output()
                    .unwrap();
                let out = String::from_utf8(run.stdout).unwrap();
                let err = String::from_utf8(run.stderr).unwrap();
                assert!(run.status.success(), "{case}: {out}\n{err}");
                assert!(out.contains("test result: ok. 1 passed"), "{case}: {out}");
                let refused = matches!(outcome, "refused" | "captured");
                assert_eq!(
                    out.contains("RAPID\tarm\t1\tblocked\trefused\t0\t0\t0\t0\t0\t-\t"),
                    refused
                );
                assert_eq!(out.contains("RAPID\tarm\t1\tnext\t"), refused);
                assert_eq!(out.contains("RAPID\tcomplete\t1\t"), refused);
                if refused {
                    assert!(out.contains("RAPID\treason\t1\tblocked\t"));
                    if outcome == "captured" {
                        assert!(out.contains("invalid issue at 0, source 1"));
                    } else {
                        assert!(out.contains(&PacketError::CommandSpace.to_string()));
                    }
                    assert!(out.contains("RAPID\tclosing\tdone\n"));
                    assert!(!out.contains("RAPID\tdrained\n"));
                } else {
                    assert!(!out.contains("RAPID\tarm\t1\tblocked\t"));
                    if outcome == "control-refused" {
                        assert!(!out.contains("RAPID\tarm\t1\tcontrol\t"));
                        assert!(err.contains(&PacketError::CommandSpace.to_string()));
                    } else {
                        assert!(err.contains(CHECK));
                    }
                    let (_, after_closing) = out.split_once("RAPID\tclosing\terror\n").unwrap();
                    assert_eq!(
                        after_closing.contains("RAPID\tdrained\n"),
                        !matches!(outcome, "close-fails" | "release-fails")
                    );
                }
            }
        }
    }

    // Twelve blocks with windows: the first three, two around 32,768 and the last two.
    fn window_line(id: &str, mode: i32) -> String {
        replay_line(id, mode)
            .replace("12288", "49152")
            .replace("2:0", "2:2")
    }

    #[test]
    fn a_replay_measures_the_kind_of_program_its_candidates_change() {
        // a timed round measures what it runs, whatever the binding says
        for rows in [0, 1, 512, 1024, 4096] {
            assert!(measures(false, rows, true) && measures(false, rows, false));
        }
        // a replay of prompt candidates reads wide with their programs and steps with the load's own
        assert!(measures(true, plan::MAX_ROWS, false) && !measures(true, plan::MAX_ROWS, true));
        assert!(measures(true, 1, true) && !measures(true, 1, false));
        assert!(bound(false, || 7) == 7);
    }

    #[test]
    fn a_mark_has_one_of_the_slots_of_a_replay() {
        for slot in 0..plan::MAX_MARKS {
            assert_eq!(mark_slot(slot).unwrap(), slot);
        }
        assert!(mark_slot(plan::MAX_MARKS).is_err() && mark_slot(usize::MAX).is_err());
    }

    #[test]
    fn a_replay_compares_every_checked_position_with_the_controls_record() {
        {
            let lines: Vec<_> =
                [("exact", 3), ("wrong", 1), ("scores", 2), ("none", 9), ("other", 6)]
                    .map(|(id, mode)| replay_line(id, mode))
                    .into();
            let c = replay_config(&lines.iter().map(String::as_str).collect::<Vec<_>>());
            let (_, ts, _) = c.batch(1).unwrap();
            let base = ts[0].control();
            let mut references = References::default();
            let mut r = Round {
                references: &mut references,
                samples: 1,
                n: 1,
                seq: 0,
                reference: None,
                control: None,
                graphs: Default::default(),
                pages: BTreeMap::new(),
                selected: Default::default(),
                seen: Default::default(),
                record: None,
                anchor: None,
                twin: None,
            };
            let mut toy = Toy::new();
            let ok = |v: (&str, usize, Option<usize>)| Ok((v.0.to_string(), v.1, v.2));
            let found = r.replay(&c, &mut toy, &base, Part::Record);
            assert_eq!(found, ok(("ok", 0, None)));
            // Three blocks, the last two tokens of each generated: 12,288 positions, each filled once.
            assert_eq!(toy.pos, 12288);
            let record = r.record.as_ref().unwrap();
            // One choice after the rows read in a block and one after each generated token.
            assert_eq!(record.picks.len(), 9);
            assert_eq!(record.marks.len(), 9);
            assert_eq!((record.steps, record.depths.len()), (6, 2));
            assert_eq!((record.depths[0].1, record.depths[1].1), (2, 3));
            let kept = fs::read(c.session.root.join("replay-001.record")).unwrap();
            assert_eq!(kept.len(), 28 + 9 * (20 + 8 * group::NEAR));
            assert!(c.session.root.join("graphs-001.tsv").is_file());
            let mut results = vec![];
            for t in &ts {
                results.push(r.replay(&c, &mut toy, t, Part::Candidate).unwrap());
                // The control answers the first blocks as before, whatever the candidate did.
                let anchor = r.replay(&c, &mut toy, &base, Part::Anchor);
                assert_eq!(anchor, ok(("ok", 0, None)));
                assert_eq!(toy.pos, 8192);
            }
            let status: Vec<_> = results.iter().map(|x| x.0.as_str()).collect();
            // One that ran other programs than the control is refused alone, and the round goes on.
            assert_eq!(status, ["ok", "wrong-tokens", "same-tokens", "refused", "refused"]);
            assert_eq!(results[4], ("refused".into(), 0, None));
            assert_eq!(results[1], ("wrong-tokens".into(), 1, Some(WRONG)));
            // A second control replay is the same program with the same answer.
            let again = replay_line("again", 0);
            let again = &plan::batch(&again).unwrap()[0];
            let found = r.replay(&c, &mut toy, again, Part::Candidate).unwrap();
            assert_eq!(found.0, "duplicate-control");
            // A candidate that damaged the load is caught by the control that follows it.
            let harm = replay_line("harm", 5);
            let harm = &plan::batch(&harm).unwrap()[0];
            assert_eq!(
                r.replay(&c, &mut toy, harm, Part::Candidate).unwrap().0,
                "wrong-tokens"
            );
            let after = r.replay(&c, &mut toy, &base, Part::Anchor);
            assert_eq!(after.unwrap_err(), "control changed after replay");
            assert!(ACTIVE.take().is_none());
            fs::remove_dir_all(c.session.root).unwrap();
        }
    }

    #[test]
    fn the_controls_pages_are_compared_between_walks_over_the_same_stretches() {
        let line = replay_line("exact", 3);
        let c = replay_config(&[&line]);
        let (_, ts, _) = c.batch(1).unwrap();
        let base = ts[0].control();
        let mut references = References::default();
        let mut r = Round {
            references: &mut references,
            samples: 1,
            n: 1,
            seq: 0,
            reference: None,
            control: None,
            graphs: Default::default(),
            pages: BTreeMap::new(),
            selected: Default::default(),
            seen: Default::default(),
            record: None,
            anchor: None,
            twin: None,
        };
        let mut toy = Toy::new();
        toy.lazy = true;
        let ok = |v: (&str, usize, Option<usize>)| Ok((v.0.to_string(), v.1, v.2));
        // The whole fill makes the programs of three blocks, the repeat behind a candidate those
        // of two: fewer programs on the card, and no page lost.
        assert_eq!(r.replay(&c, &mut toy, &base, Part::Record), ok(("ok", 0, None)));
        assert_eq!(toy.control_pages(), Some(997));
        assert_eq!(r.replay(&c, &mut toy, &ts[0], Part::Candidate).unwrap().0, "ok");
        for _ in 0..2 {
            assert_eq!(r.replay(&c, &mut toy, &base, Part::Anchor), ok(("ok", 0, None)));
            assert_eq!(toy.control_pages(), Some(998));
        }
        assert_eq!(
            r.pages,
            BTreeMap::from([(vec![(0, 2)], Some(998)), (vec![(0, 3)], Some(997))])
        );
        // A page that does not come back shows between two repeats of the same blocks.
        toy.lost = 1;
        let after = r.replay(&c, &mut toy, &base, Part::Anchor);
        assert_eq!(after.unwrap_err(), "command page count changed after program release");
        ACTIVE.take();
        fs::remove_dir_all(c.session.root).unwrap();

        // Where the whole fill and the repeat cover the same blocks, even one candidate's repeat
        // compares directly against the fill.
        let short = line.replace("\t12288\t", "\t8192\t");
        let c = replay_config(&[&short]);
        let (_, ts, _) = c.batch(1).unwrap();
        let base = ts[0].control();
        let mut references = References::default();
        let mut r = Round {
            references: &mut references,
            samples: 1,
            n: 1,
            seq: 0,
            reference: None,
            control: None,
            graphs: Default::default(),
            pages: BTreeMap::new(),
            selected: Default::default(),
            seen: Default::default(),
            record: None,
            anchor: None,
            twin: None,
        };
        let mut toy = Toy::new();
        toy.lazy = true;
        assert_eq!(r.replay(&c, &mut toy, &base, Part::Record), ok(("ok", 0, None)));
        assert_eq!(r.replay(&c, &mut toy, &ts[0], Part::Candidate).unwrap().0, "ok");
        toy.lost = 1;
        let first_repeat = r.replay(&c, &mut toy, &base, Part::Anchor);
        assert_eq!(first_repeat.unwrap_err(), "command page count changed after program release");
        ACTIVE.take();
        fs::remove_dir_all(c.session.root).unwrap();

        // With windows, the control's deepest-first pass and its shallowest-first repeats keep
        // separate counts so an order-dependent eviction load does not trip between them, while
        // repeats in the same order still compare against one another.
        let win = window_line("exact", 3);
        let c = replay_config(&[&win]);
        let (_, ts, _) = c.batch(1).unwrap();
        let base = ts[0].control();
        let mut references = References::default();
        let mut r = Round {
            references: &mut references,
            samples: 1,
            n: 1,
            seq: 0,
            reference: None,
            control: None,
            graphs: Default::default(),
            pages: BTreeMap::new(),
            selected: Default::default(),
            seen: Default::default(),
            record: None,
            anchor: None,
            twin: None,
        };
        let mut toy = Toy::new();
        toy.lazy = true;
        toy.evict = true;
        assert_eq!(r.replay(&c, &mut toy, &base, Part::Record), ok(("ok", 0, None)));
        assert_eq!(toy.control_pages(), Some(988));
        assert_eq!(r.replay(&c, &mut toy, &base, Part::Twin), ok(("ok", 0, None)));
        assert_eq!(toy.control_pages(), Some(997));
        assert_eq!(r.replay(&c, &mut toy, &ts[0], Part::Candidate).unwrap().0, "ok");
        for _ in 0..2 {
            assert_eq!(r.replay(&c, &mut toy, &base, Part::Anchor), ok(("ok", 0, None)));
            assert_eq!(toy.control_pages(), Some(988));
        }
        assert_eq!(
            r.pages,
            BTreeMap::from([
                (vec![(0, 3), (7, 9), (10, 12)], Some(988)),
                (vec![(0, 12)], Some(988)),
                (vec![(10, 12), (7, 9), (0, 3)], Some(997)),
            ])
        );
        toy.lost = 1;
        let after = r.replay(&c, &mut toy, &base, Part::Anchor);
        assert_eq!(after.unwrap_err(), "command page count changed after program release");
        ACTIVE.take();
        fs::remove_dir_all(c.session.root).unwrap();
    }

    #[test]
    fn a_replay_round_runs_the_record_then_every_candidate_and_its_control() {
        let lines = [replay_line("exact", 3), replay_line("wrong", 1)];
        let c = replay_config(&lines.iter().map(String::as_str).collect::<Vec<_>>());
        let mut toy = Toy::new();
        assert_eq!(rounds(&c, &mut toy), Ok("done"));
        // The record, then two candidates, each followed by the control's short repeat.
        assert_eq!(toy.walks, 5);
        assert!(ACTIVE.take().is_none());
        // The lease must hold every candidate and its control before the first one starts.
        let mut late = replay_config(&lines.iter().map(String::as_str).collect::<Vec<_>>());
        late.session.end = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 60;
        toy.walks = 0;
        assert_eq!(rounds(&late, &mut toy), Ok("lease"));
        assert_eq!(toy.walks, 1);
        for c in [c, late] {
            fs::remove_dir_all(c.session.root).unwrap();
        }
    }

    #[test]
    fn a_replay_with_windows_fills_the_context_once_and_checks_the_candidates_in_the_windows() {
        let lines = [
            window_line("exact", 3),
            window_line("wrong", 1),
            window_line("unseen", 4),
        ];
        let c = replay_config(&lines.iter().map(String::as_str).collect::<Vec<_>>());
        let (_, ts, _) = c.batch(1).unwrap();
        let base = ts[0].control();
        let mut references = References::default();
        let mut r = Round {
            references: &mut references,
            samples: 1,
            n: 1,
            seq: 0,
            reference: None,
            control: None,
            graphs: Default::default(),
            pages: BTreeMap::new(),
            selected: Default::default(),
            seen: Default::default(),
            record: None,
            anchor: None,
            twin: None,
        };
        let mut toy = Toy::new();
        let found = r.replay(&c, &mut toy, &base, Part::Record).unwrap();
        assert_eq!((found.0.as_str(), toy.pos, toy.walks), ("ok", 49152, 1));
        // The control kept the request at the start of every window.
        let starts: Vec<_> = toy.kept.iter().map(|k| k.unwrap().1 / 4096).collect();
        assert_eq!(starts, [0, 7, 10]);
        // Before the candidates the control replays the windows once in their order. A candidate
        // with the programs of that pass is the control. The whole fill cannot show it: it
        // submits its programs in another order.
        let twin = r.replay(&c, &mut toy, &base, Part::Twin).unwrap();
        assert_eq!((twin.0.as_str(), toy.pos, toy.walks), ("ok", 3 * 4096, 1));
        let same = Trial {
            id: "same".into(),
            ..base.clone()
        };
        let found = r.replay(&c, &mut toy, &same, Part::Candidate).unwrap();
        assert_eq!(found, ("duplicate-control".into(), 0, None));
        let anchor = r.replay(&c, &mut toy, &base, Part::Anchor).unwrap();
        assert_eq!((anchor.0.as_str(), toy.pos), ("ok", 49152));
        let mut status = vec![];
        for t in &ts {
            let got = r.replay(&c, &mut toy, t, Part::Candidate).unwrap();
            // A candidate ends in the first window, the control's repeat in the last.
            assert_eq!(toy.pos, 3 * 4096);
            status.push((got.0, got.2));
            let anchor = r.replay(&c, &mut toy, &base, Part::Anchor).unwrap();
            assert_eq!((anchor.0.as_str(), toy.pos), ("ok", 49152));
        }
        // No candidate filled the context again. A wrong token inside a window is found. One
        // that no window covers is not: only a replay of the whole context shows it.
        assert_eq!(toy.walks, 1);
        assert_eq!(
            status,
            [
                ("ok".to_string(), None),
                ("wrong-tokens".to_string(), Some(WRONG)),
                ("ok".to_string(), None)
            ]
        );
        assert!(ACTIVE.take().is_none());
        fs::remove_dir_all(c.session.root).unwrap();
        let whole = window_line("unseen", 4).replace("2:2", "2:0");
        let c = replay_config(&[whole.as_str()]);
        let (_, ts, _) = c.batch(1).unwrap();
        let mut references = References::default();
        let mut r = Round {
            references: &mut references,
            samples: 1,
            n: 1,
            seq: 0,
            reference: None,
            control: None,
            graphs: Default::default(),
            pages: BTreeMap::new(),
            selected: Default::default(),
            seen: Default::default(),
            record: None,
            anchor: None,
            twin: None,
        };
        let mut toy = Toy::new();
        r.replay(&c, &mut toy, &ts[0].control(), Part::Record).unwrap();
        let got = r.replay(&c, &mut toy, &ts[0], Part::Candidate).unwrap();
        assert_eq!(got, ("wrong-tokens".into(), 1, Some(UNSEEN)));
        assert!(ACTIVE.take().is_none());
        fs::remove_dir_all(c.session.root).unwrap();
    }

    #[test]
    fn samples_are_local_to_the_round() {
        let s = session();
        fs::create_dir(s.dir(1)).unwrap();
        let path = s.dir(1).join("samples");
        assert_eq!(s.samples_for(1), Ok(3));
        fs::write(&path, "20\n").unwrap();
        assert_eq!(s.samples_for(1), Ok(20));
        assert_eq!(s.samples_for(2), Ok(3));
        for bad in [
            "",
            "21",
            "2\n\n",
            "-4",
            "2 2",
            "   3",
            "000000000000000000003",
        ] {
            fs::write(&path, bad).unwrap();
            assert!(s.samples_for(1).is_err());
        }
        fs::remove_dir_all(s.root).unwrap();
    }

    #[test]
    fn refused_and_nonfinite_rows_have_no_measurements() {
        let mut references = References::default();
        let mut r = Round {
            references: &mut references,
            samples: 2,
            n: 3,
            seq: 7,
            reference: None,
            control: None,
            graphs: Default::default(),
            pages: BTreeMap::new(),
            selected: Default::default(),
            seen: Default::default(),
            record: None,
            anchor: None,
            twin: None,
        };
        for (seq, status) in [(8, "refused"), (9, "nonfinite")] {
            let row = r.rejected("arm", status, &"bad\té\r\n".repeat(100));
            let lines: Vec<_> = row
                .lines()
                .map(|l| l.split('\t').collect::<Vec<_>>())
                .collect();
            assert_eq!(lines.len(), 4);
            assert_eq!(lines[0].len(), 5);
            assert_eq!(lines[0][4].chars().count(), 400);
            assert!(lines[0][4].starts_with("bad é  "));
            let w = &lines[1];
            assert_eq!(w.len(), 13);
            assert_eq!(w[6], seq.to_string());
            assert_eq!(&w[8..], ["0", "0", "0", "0", "-"]);
            assert_eq!(lines[2], ["RAPID", "readout", "3", "arm", "-"]);
            let a = &lines[3];
            assert_eq!(a.len(), 12);
            assert_eq!(a[4], status);
            assert_eq!(&a[5..11], ["0", "0", "0", "0", "0", "-"]);
            assert_eq!(a[11], hash(w[7].as_bytes()));
            assert!(r.seen.is_empty());
        }
    }

    #[test]
    fn references_are_exact_bounded_and_per_workload() {
        let mut refs = References::default();
        let mut t = trial();
        for bad in [
            &[][..],
            &[0, 0],
            &[0, (-0.0f32).to_bits()],
            &[0, f32::INFINITY.to_bits()],
        ] {
            assert!(reference(&mut refs, 1, &t, bad).is_err());
        }
        reference(&mut refs, 2, &t, &[0, 1]).unwrap();
        reference(&mut refs, 4, &t, &[0, 1]).unwrap();
        assert!(reference(&mut refs, 5, &t, &[0, 2])
            .unwrap_err()
            .contains("round 4"));
        t.phase = Phase::Decode;
        t.rows = 1;
        for n in 1..MAX_ROUNDS {
            t.prefix = n * 32;
            reference(&mut refs, n, &t, &[1, 2]).unwrap();
        }
        t.prefix += 32;
        assert!(reference(&mut refs, 17, &t, &[1, 2]).is_err());
    }

    fn graph(key: &str) -> Graph {
        Graph {
            key: key.into(),
            shape: "shape".into(),
            order: vec![1, 0],
        }
    }

    #[test]
    fn only_submitted_programs_count_and_retries_roll_back() {
        ACTIVE.set(Some(Binding {
            orders: [("unused".into(), vec![1, 0])].into(),
            ..Default::default()
        }));
        for (slot, key, addr) in [(1, "unused", 11), (2, "used", 12)] {
            let mark = checkpoint();
            ACTIVE.with_borrow_mut(|a| {
                let b = a.as_mut().unwrap();
                b.next_slot = slot;
                b.issued.push(graph(key));
            });
            prepared(mark, Some(addr));
        }
        ACTIVE.with_borrow_mut(|a| {
            let b = a.as_mut().unwrap();
            b.submit(12);
            b.submit(12);
            b.issued.push(graph("failed"));
        });
        rollback(1);
        let mut b = ACTIVE.take().unwrap();
        let e = b.evidence();
        assert_eq!(b.used, [2].into());
        assert_eq!((e.graphs, e.nodes, e.moved), (1, 2, 2));
        assert!(e.hits.is_empty());
        assert_eq!(e.catalog.keys().collect::<Vec<_>>(), ["used"]);
        let mut expected = Binding::default();
        expected.issued.push(graph("used"));
        assert_eq!(e.encoded, expected.evidence().encoded);
    }

    #[test]
    fn tokens_and_dual_failures() {
        assert!(check_tokens(&[0, 2], 3).is_ok());
        assert!(check_tokens(&[3], 3).is_err());
        assert!(check_tokens(&[-1], 3).is_err());
        assert_eq!(
            combine::<()>(Err("work".into()), Err("close".into())).unwrap_err(),
            "work (also failed: close)"
        );
    }

    #[test]
    fn budget_counts_overhead_and_rejects_overflow() {
        let ok = Budget {
            blocks: 1,
            usable: 100,
            weights: 70,
            arena: 90,
            overhead: 10,
        };
        assert_eq!(budget(ok), Ok(100));
        for invalid in [
            Budget { arena: 91, ..ok },
            Budget { weights: 91, ..ok },
            Budget {
                overhead: u64::MAX,
                ..ok
            },
            Budget { blocks: 0, ..ok },
        ] {
            assert!(budget(invalid).is_err());
        }
    }

    #[test]
    fn page_counts_must_recover_at_each_rebind() {
        let mut free = None;
        check_pages(&mut free, 42).unwrap();
        check_pages(&mut free, 42).unwrap();
        assert!(check_pages(&mut free, 41).is_err());
        assert!(check_pages(&mut free, 43).is_err());
    }

    #[test]
    fn engine_config_clears_inherited_gaudium_cards() {
        use super::super::direct_hbm::{limit_for, limit_of, with_test_probes, TestFixture, TEST_CARD_BYTES};

        if std::env::var_os("TEST_RAPID_CONFIG_ALONE").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .env("TEST_RAPID_CONFIG_ALONE", "1")
                .env("GAUDIUM_CARDS", "02:00.0")
                .args(["--exact", std::thread::current().name().unwrap()])
                .output()
                .unwrap();
            assert!(
                out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                "{out:?}"
            );
            return;
        }

        // Confirm the environment actually carries an unrelated GAUDIUM_CARDS list.
        let inherited = super::super::EngineConfig::new(PathBuf::from("m"), PathBuf::from("k"));
        assert_eq!(inherited.cards.as_deref(), Some("02:00.0"));

        let c = Config {
            session: Session {
                root: PathBuf::new(),
                rounds: 0,
                samples: 0,
                wait: 0,
                queue: PathBuf::new(),
                end: 0,
            },
            closing: Default::default(),
            start: Instant::now(),
            parent: 0,
            model: PathBuf::from("m"),
            kernels: PathBuf::from("k"),
            h6: PathBuf::new(),
            context: 4096,
            pci: String::new(),
            family: "qwen4".into(),
            live: crate::live_report::LiveReporter::disabled(),
            usable: 95 << 30,
            tokens: Vec::new(),
            budget: Budget::default(),
            live_sock: None,
            live_ledger: None,
        };
        let cfg = c.engine_config().unwrap();
        assert_eq!(cfg.cards, None, "single-device Rapid config must drop inherited GAUDIUM_CARDS");

        // With default card = 48 GiB and inherited GAUDIUM_CARDS card = 96 GiB (or missing),
        // `direct_hbm::limit_for(&cfg)` (used by Qwen4 Rapid's verifier budget) resolves the
        // worker's own granted default card rather than the unrelated GAUDIUM_CARDS entry.
        const G: u64 = 1 << 30;
        let unequal = TestFixture::from_cards(
            &[("01:00.0", 0, Some(48 * G)), ("02:00.0", 1, Some(TEST_CARD_BYTES))],
            Ok(Some(PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(unequal, || {
            assert_eq!(limit_for(&cfg), Ok(limit_of(48 * G)));
        });

        let missing_inherited = TestFixture::from_cards(
            &[("01:00.0", 0, Some(48 * G))],
            Ok(Some(PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(missing_inherited, || {
            assert_eq!(limit_for(&cfg), Ok(limit_of(48 * G)));
        });
    }

    #[test]
    fn live_session_socket_protocol_and_fault_isolation() {
        use crate::json::{parse_json, JsonValue};
        use std::os::unix::net::UnixStream;
        use std::time::Duration;

        struct MockLive {
            mode: i32,
            staged: Option<i32>,
            last_forward_tokens: Vec<i32>,
        }
        impl Resident for MockLive {
            fn retire(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn control_pages(&self) -> Option<usize> {
                Some(512)
            }
            fn rebind(&mut self, _: usize, rows: usize) -> Result<(), RebindError> {
                if rows == 64 {
                    return Err(RebindError::Refused("out of command pages".into()));
                }
                let w0 = ACTIVE.with_borrow(|a| a.as_ref().unwrap().weights.0[0]);
                self.mode = w0;
                if w0 == -77 {
                    return Err(RebindError::Refused("out of command pages".into()));
                }
                let shape = "M128;V0,0";
                let order = if w0 == 128 { vec![1, 0] } else { vec![0, 1] };
                let key = if w0 == 0 {
                    hash(shape.as_bytes())
                } else {
                    format!("k-{w0}")
                };
                ACTIVE.with_borrow_mut(|a| {
                    a.as_mut().unwrap().issued.push(Graph {
                        key,
                        shape: shape.into(),
                        order,
                    });
                });
                Ok(())
            }
            fn reset(&mut self, _: &[i32]) -> Result<(), String> {
                Ok(())
            }
            fn stage_decode_token(&mut self, id: i32) -> Result<(), String> {
                self.staged = Some(id);
                Ok(())
            }
            fn forward(&mut self, ids: &[i32], _: usize, _: bool) -> Result<(), String> {
                self.last_forward_tokens = ids.to_vec();
                Ok(())
            }
            fn scores(&mut self) -> Result<Vec<f32>, String> {
                if self.mode == -55 {
                    Ok(vec![9.0, -1.0])
                } else {
                    Ok(vec![1.0, 2.0])
                }
            }
        }

        let mut s = session();
        s.rounds = 0;
        s.wait = 60;
        let root = s.root.clone();
        let sock = root.join("live.sock");
        let ledger = root.join("ledger.jsonl");
        let model_dir = root.join("mock_model");
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(
            model_dir.join("tokenizer.json"),
            crate::tokenizer::test_tokenizer_json(&[]),
        )
        .unwrap();
        let short_prompt = root.join("short.txt");
        fs::write(&short_prompt, "ab").unwrap();
        let empty_prompt = root.join("empty.txt");
        fs::write(&empty_prompt, "").unwrap();
        let long_prompt = root.join("long.txt");
        fs::write(&long_prompt, "a".repeat(128)).unwrap();
        let c = Config {
            session: s,
            closing: Default::default(),
            start: Instant::now(),
            parent: 1,
            model: model_dir,
            kernels: PathBuf::new(),
            h6: PathBuf::new(),
            context: 4096,
            pci: "test-pci".into(),
            family: "gemma4".into(),
            live: crate::live_report::LiveReporter::disabled(),
            usable: 95 << 30,
            tokens: vec![7; 64],
            budget: Budget {
                blocks: 1,
                usable: 95 << 30,
                arena: 1024,
                weights: 512,
                overhead: 128,
            },
            live_sock: Some(sock.clone()),
            live_ledger: Some(ledger.clone()),
        };

        let rpc = |sock: &Path, req: &str| -> JsonValue {
            let mut stream = UnixStream::connect(sock).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            stream.write_all(format!("{req}\n").as_bytes()).unwrap();
            stream.shutdown(std::net::Shutdown::Write).unwrap();
            let mut raw = String::new();
            std::io::Read::read_to_string(&mut stream, &mut raw).unwrap();
            parse_json(raw.trim()).unwrap()
        };

        let sock_client = sock.clone();
        let root_client = root.clone();
        let handle = std::thread::spawn(move || {
            let mut mock = MockLive {
                mode: 0,
                staged: None,
                last_forward_tokens: Vec::new(),
            };
            let res = screen(&c, &mut mock);
            (res, mock.staged, mock.last_forward_tokens)
        });

        let ready_path = root_client.join("ready.json");
        for _ in 0..100 {
            if ready_path.is_file() && sock_client.exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(ready_path.is_file(), "ready.json not written");

        let st = rpc(&sock_client, r#"{"cmd":"status"}"#);
        assert_eq!(st.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(st.get("runner").and_then(JsonValue::as_str), Some("rapid-family"));
        assert_eq!(st.get("family").and_then(JsonValue::as_str), Some("gemma4"));
        assert_eq!(st.get("cards").and_then(JsonValue::as_i64), Some(1));

        // Try before workload is cleanly refused.
        let before = rpc(&sock_client, r#"{"cmd":"try","id":"early"}"#);
        assert_eq!(before.get("ok").and_then(JsonValue::as_bool), Some(false));
        assert_eq!(before.get("session_alive").and_then(JsonValue::as_bool), Some(true));

        // Unsupported workload options (chain, pipeline=2, prefill prefix>0) are cleanly refused.
        for bad in [
            r#"{"cmd":"workload","phase":"prefill","rows":32,"chain":true}"#,
            r#"{"cmd":"workload","phase":"prefill","rows":32,"pipeline":2}"#,
            r#"{"cmd":"workload","phase":"prefill","prefix":32,"rows":32}"#,
        ] {
            let r = rpc(&sock_client, bad);
            assert_eq!(r.get("ok").and_then(JsonValue::as_bool), Some(false), "{bad}");
            assert_eq!(r.get("session_alive").and_then(JsonValue::as_bool), Some(true), "{bad}");
        }

        // Valid prefill workload sets baseline and writes graphs-001.tsv.
        let wl = rpc(
            &sock_client,
            r#"{"cmd":"workload","phase":"prefill","prefix":0,"rows":32,"samples":2,"control_every":3}"#,
        );
        assert_eq!(wl.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert!(root_client.join("graphs-001.tsv").is_file());

        // Unsupported switches and kernel replacements are cleanly refused without hurting session.
        for bad in [
            r#"{"cmd":"try","id":"bad-chain","chain":true}"#,
            r#"{"cmd":"try","id":"bad-pipe","pipeline":2}"#,
            r#"{"cmd":"try","id":"bad-k","kernels":[{"target":"k.o","pin":"aa","path":"/tmp/k.o"}]}"#,
        ] {
            let r = rpc(&sock_client, bad);
            assert_eq!(r.get("ok").and_then(JsonValue::as_bool), Some(false), "{bad}");
            assert_eq!(r.get("status").and_then(JsonValue::as_str), Some("refused"), "{bad}");
            assert_eq!(r.get("session_alive").and_then(JsonValue::as_bool), Some(true), "{bad}");
        }

        // Exact priority candidate succeeds, second identical candidate is deduplicated.
        let ok_try = rpc(
            &sock_client,
            r#"{"cmd":"try","id":"pri-128","priority":{"matrix":128}}"#,
        );
        assert_eq!(ok_try.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(ok_try.get("exact").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(ok_try.get("status").and_then(JsonValue::as_str), Some("ok"));
        assert_eq!(ok_try.get("moved").and_then(JsonValue::as_i64), Some(2));

        let dup = rpc(
            &sock_client,
            r#"{"cmd":"try","id":"pri-128-dup","priority":{"matrix":128}}"#,
        );
        assert_eq!(dup.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(
            dup.get("status").and_then(JsonValue::as_str),
            Some("duplicate-pri-128")
        );

        // Rebind refusal isolates candidate and keeps session alive.
        let ref_try = rpc(
            &sock_client,
            r#"{"cmd":"try","id":"oom-cand","priority":{"matrix":-77}}"#,
        );
        assert_eq!(ref_try.get("ok").and_then(JsonValue::as_bool), Some(false));
        assert_eq!(ref_try.get("status").and_then(JsonValue::as_str), Some("refused"));
        assert_eq!(ref_try.get("session_alive").and_then(JsonValue::as_bool), Some(true));

        // Wrong logits immediately re-verifies control and keeps session alive.
        let wrong = rpc(
            &sock_client,
            r#"{"cmd":"try","id":"wrong-cand","priority":{"matrix":-55}}"#,
        );
        assert_eq!(wrong.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(wrong.get("exact").and_then(JsonValue::as_bool), Some(false));
        assert_eq!(wrong.get("status").and_then(JsonValue::as_str), Some("wrong-logits"));
        assert_eq!(
            wrong.get("control_verified_after_wrong").and_then(JsonValue::as_bool),
            Some(true)
        );

        // Refused workload changes (short prompt, empty prompt, missing file, rebind refusal)
        // must be transactional: active tokens and workload remain intact for control/try.
        for bad_wl in [
            format!(
                r#"{{"cmd":"workload","phase":"prefill","prefix":0,"rows":32,"prompt_path":"{}"}}"#,
                short_prompt.display()
            ),
            format!(
                r#"{{"cmd":"workload","phase":"prefill","prefix":0,"rows":32,"prompt_path":"{}"}}"#,
                empty_prompt.display()
            ),
            format!(
                r#"{{"cmd":"workload","phase":"prefill","prefix":0,"rows":32,"prompt_path":"{}"}}"#,
                root_client.join("no-such-prompt.txt").display()
            ),
            format!(
                r#"{{"cmd":"workload","phase":"prefill","prefix":0,"rows":64,"prompt_path":"{}"}}"#,
                long_prompt.display()
            ),
        ] {
            let r = rpc(&sock_client, &bad_wl);
            assert_eq!(r.get("ok").and_then(JsonValue::as_bool), Some(false), "{bad_wl}");
            assert_eq!(r.get("status").and_then(JsonValue::as_str), Some("refused"), "{bad_wl}");
            assert_eq!(r.get("session_alive").and_then(JsonValue::as_bool), Some(true), "{bad_wl}");
        }
        // Subsequent control and try on the previous active prefill workload must succeed cleanly.
        let ctrl_after_refusal = rpc(&sock_client, r#"{"cmd":"control"}"#);
        assert_eq!(ctrl_after_refusal.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(ctrl_after_refusal.get("exact").and_then(JsonValue::as_bool), Some(true));
        let try_after_refusal = rpc(
            &sock_client,
            r#"{"cmd":"try","id":"after-refused-wl","priority":{"depth":1}}"#,
        );
        assert_eq!(try_after_refusal.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(try_after_refusal.get("exact").and_then(JsonValue::as_bool), Some(true));

        // Switch to decode workload and verify stage_decode_token runs with intact original tokens.
        let dec_wl = rpc(
            &sock_client,
            r#"{"cmd":"workload","phase":"decode","prefix":32,"rows":1,"samples":2,"control_every":2}"#,
        );
        assert_eq!(dec_wl.get("ok").and_then(JsonValue::as_bool), Some(true));

        let ctrl = rpc(&sock_client, r#"{"cmd":"control"}"#);
        assert_eq!(ctrl.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(ctrl.get("exact").and_then(JsonValue::as_bool), Some(true));

        let stop = rpc(&sock_client, r#"{"cmd":"stop"}"#);
        assert_eq!(stop.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(stop.get("status").and_then(JsonValue::as_str), Some("stopping"));

        let (res, staged, last_forward) = handle.join().unwrap();
        assert_eq!(res, Ok(()));
        assert_eq!(staged, Some(7));
        assert_eq!(last_forward, vec![7]);
        assert!(!sock.exists());
        assert!(!ready_path.exists());
        let ledger_lines = fs::read_to_string(&ledger).unwrap().lines().count();
        assert!(ledger_lines >= 8, "expected ledger entries, got {ledger_lines}");
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn first_control_rejects_drift_between_warmup_and_timed_samples() {
        struct FlakyControl {
            calls: usize,
        }
        impl Resident for FlakyControl {
            fn retire(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn control_pages(&self) -> Option<usize> {
                Some(512)
            }
            fn rebind(&mut self, _: usize, _: usize) -> Result<(), RebindError> {
                let shape = "M128;V0,0";
                ACTIVE.with_borrow_mut(|a| {
                    a.as_mut().unwrap().issued.push(Graph {
                        key: hash(shape.as_bytes()),
                        shape: shape.into(),
                        order: vec![0, 1],
                    });
                });
                Ok(())
            }
            fn reset(&mut self, _: &[i32]) -> Result<(), String> {
                Ok(())
            }
            fn forward(&mut self, _: &[i32], _: usize, _: bool) -> Result<(), String> {
                Ok(())
            }
            fn scores(&mut self) -> Result<Vec<f32>, String> {
                self.calls += 1;
                if self.calls == 1 {
                    Ok(vec![1.0, 2.0])
                } else {
                    Ok(vec![2.0, 1.0])
                }
            }
        }

        let mut s = session();
        s.rounds = 0;
        s.wait = 60;
        let root = s.root.clone();
        let c = Config {
            session: s,
            closing: Default::default(),
            start: Instant::now(),
            parent: 1,
            model: PathBuf::new(),
            kernels: PathBuf::new(),
            h6: PathBuf::new(),
            context: 4096,
            pci: "test-pci".into(),
            family: "gemma4".into(),
            live: crate::live_report::LiveReporter::disabled(),
            usable: 95 << 30,
            tokens: vec![7; 64],
            budget: Budget::default(),
            live_sock: None,
            live_ledger: None,
        };
        let mut flaky = FlakyControl { calls: 0 };
        let empty_sel = BTreeSet::new();
        let empty_cat = Catalog::new();
        let run = run_family_arm(
            &c,
            &mut flaky,
            &c.tokens,
            Phase::Prefill,
            0,
            32,
            plan::Weights::default(),
            plan::Orders::new(),
            Vec::new(),
            "control",
            2,
            true,
            None,
            None,
            None,
            &empty_sel,
            &empty_cat,
            true,
        )
        .unwrap();
        match run {
            FamilyArmRun::Measured(m) => {
                assert!(!m.exact);
                assert_eq!(m.status, "wrong-logits");
            }
            FamilyArmRun::Refused(why) => panic!("unexpected refusal: {why}"),
        }
        assert!(ACTIVE.take().is_none());
        fs::remove_dir_all(&root).unwrap();
    }

    fn wait_for_pid_record(path: &Path, timeout: std::time::Duration) -> Result<i32, String> {
        let deadline = Instant::now() + timeout;
        let mut last_seen = None;
        loop {
            if let Ok(raw) = fs::read_to_string(path) {
                if raw.ends_with('\n') {
                    if let Ok(pid) = raw.trim().parse::<i32>() {
                        if pid > 0 {
                            return Ok(pid);
                        }
                    }
                }
                last_seen = Some(raw);
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "timed out waiting for complete PID record in {} (last_seen={last_seen:?})",
                    path.display()
                ));
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    struct CoordinatedTestGuard {
        dir: PathBuf,
        stop_file: PathBuf,
        stop_flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
        coord: Option<std::thread::JoinHandle<Result<WorkerWait, String>>>,
    }

    impl CoordinatedTestGuard {
        fn spawn(mut cmd: gaudium_base::process::Command, dir: PathBuf) -> Self {
            use std::sync::{
                atomic::{AtomicBool, Ordering},
                Arc,
            };
            let stop_file = dir.join("STOP");
            let stop_flag = Arc::new(AtomicBool::new(false));
            let stop_check = Arc::clone(&stop_flag);
            let stop_path = stop_file.clone();
            let _ = &mut cmd;
            let coord = std::thread::spawn(move || {
                run_coordinated_worker(cmd, &stop_path, move || stop_check.load(Ordering::Acquire))
            });
            Self {
                dir,
                stop_file,
                stop_flag,
                coord: Some(coord),
            }
        }

        fn stop_and_join(&mut self) -> Result<WorkerWait, String> {
            self.stop_flag.store(true, std::sync::atomic::Ordering::Release);
            self.coord
                .take()
                .expect("coordinator handle already joined")
                .join()
                .map_err(|_| "coordinator thread panicked".to_string())?
        }
    }

    impl Drop for CoordinatedTestGuard {
        fn drop(&mut self) {
            self.stop_flag.store(true, std::sync::atomic::Ordering::Release);
            if let Some(coord) = self.coord.take() {
                let _ = fs::write(&self.stop_file, b"");
                let _ = coord.join();
            }
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn pid_record_wait_ignores_empty_or_partial_writes_and_guard_reaps_on_drop() {
        use std::time::Duration;

        let dir = session().root;
        let pid_file = dir.join("partial.pid");
        fs::write(&pid_file, b"").unwrap();
        assert!(
            wait_for_pid_record(&pid_file, Duration::from_millis(20)).is_err(),
            "empty file must not parse or succeed"
        );
        let writer_path = pid_file.clone();
        let writer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            fs::write(&writer_path, b"4242").unwrap();
            std::thread::sleep(Duration::from_millis(15));
            fs::write(&writer_path, b"4242\n").unwrap();
        });
        assert_eq!(
            wait_for_pid_record(&pid_file, Duration::from_secs(2)).unwrap(),
            4242
        );
        writer.join().unwrap();
        fs::remove_dir_all(&dir).unwrap();

        // Dropping CoordinatedTestGuard without calling stop_and_join (simulating an early failure)
        // must still signal STOP, drain and reap the child, and remove the session root.
        let guard_dir = session().root;
        let guard_ready = guard_dir.join("ready.pid");
        let guard_stop = guard_dir.join("STOP");
        let guard_drained = guard_dir.join("drained");
        let mut cmd = gaudium_base::process::Command::new("/bin/bash");
        cmd.arg("-c")
            .arg(
                r#"set -eu
got_term=0
trap 'got_term=1' TERM
printf '%s\n' "$$" > "$1.tmp"
mv -f "$1.tmp" "$1"
while (( ! got_term )); do sleep 0.01; done
test -f "$2"
printf 'ok\n' > "$3.tmp"
mv -f "$3.tmp" "$3"
exit 0"#,
            )
            .arg("_")
            .arg(&guard_ready)
            .arg(&guard_stop)
            .arg(&guard_drained);
        let guard = CoordinatedTestGuard::spawn(cmd, guard_dir.clone());
        let child_pid = wait_for_pid_record(&guard_ready, Duration::from_secs(5)).unwrap();
        drop(guard);
        assert!(
            !Path::new(&format!("/proc/{child_pid}")).exists(),
            "drop guard must drain and reap child {child_pid}"
        );
        assert!(!guard_dir.exists(), "drop guard must remove temporary dir");
    }

    #[test]
    fn coordinator_forwards_parent_term_drains_and_reaps_child() {
        use std::time::Duration;

        let dir = session().root;
        let stop_file = dir.join("STOP");
        let ready_file = dir.join("ready.pid");
        let drained_file = dir.join("drained");
        let mut cmd = gaudium_base::process::Command::new("/bin/bash");
        cmd.arg("-c")
            .arg(
                r#"set -eu
got_term=0
trap 'got_term=1' TERM
printf '%s\n' "$$" > "$1.tmp"
mv -f "$1.tmp" "$1"
while (( ! got_term )); do sleep 0.02; done
test -f "$2"
sleep 0.06
printf 'ok\n' > "$3.tmp"
mv -f "$3.tmp" "$3"
exit 0"#,
            )
            .arg("_")
            .arg(&ready_file)
            .arg(&stop_file)
            .arg(&drained_file);

        let mut ready_guard = CoordinatedTestGuard::spawn(cmd, dir.clone());
        let child_pid = wait_for_pid_record(&ready_file, Duration::from_secs(5))
            .expect("child did not publish a complete ready PID");

        let t0 = Instant::now();
        let wait = ready_guard.stop_and_join().unwrap();
        assert!(
            t0.elapsed() < Duration::from_secs(3),
            "coordinator took too long after stop: {:?}",
            t0.elapsed()
        );
        match wait {
            WorkerWait::Exited(st) => assert!(st.success(), "unexpected child status: {st}"),
            WorkerWait::SkippedStop => panic!("expected spawned child to drain and exit"),
        }
        assert!(stop_file.is_file(), "coordinator must create STOP file");
        assert!(
            drained_file.is_file(),
            "child must finish draining before coordinator returns"
        );
        // Verify child is completely reaped (not alive and not zombie).
        assert!(
            !Path::new(&format!("/proc/{child_pid}")).exists(),
            "child {child_pid} must be reaped before coordinator returns"
        );

        // Pre-spawn stop skips launching any worker at all (STOP exists in `dir`).
        let skipped_cmd = gaudium_base::process::Command::new("/bin/false");
        let skipped = run_coordinated_worker(skipped_cmd, &stop_file, || true).unwrap();
        assert!(matches!(skipped, WorkerWait::SkippedStop));
        drop(ready_guard);

        // Parent stop during startup (BEFORE child installs its SIGTERM handler):
        // stop_child must wait until the child catches SIGTERM rather than killing it abruptly,
        // while STOP is written immediately and the child exits cleanly after installing its handler.
        let startup_dir = session().root;
        let startup_stop = startup_dir.join("STOP");
        let startup_started = startup_dir.join("started");
        let startup_drained = startup_dir.join("drained");
        let mut startup_cmd = gaudium_base::process::Command::new("/bin/bash");
        startup_cmd
            .arg("-c")
            .arg(
                r#"set -eu
printf '%s\n' "$$" > "$1.tmp"
mv -f "$1.tmp" "$1"
while [[ ! -f "$2" ]]; do sleep 0.01; done
sleep 0.06
got_term=0
trap 'got_term=1' TERM
while (( ! got_term )); do sleep 0.02; done
test -f "$2"
printf 'ok\n' > "$3.tmp"
mv -f "$3.tmp" "$3"
exit 0"#,
            )
            .arg("_")
            .arg(&startup_started)
            .arg(&startup_stop)
            .arg(&startup_drained);
        let mut startup_guard = CoordinatedTestGuard::spawn(startup_cmd, startup_dir);
        let startup_pid = wait_for_pid_record(&startup_started, Duration::from_secs(5))
            .expect("startup child did not publish a complete started PID");
        // Flip stop flag immediately during startup, guaranteed before the child installs its TERM trap.
        let startup_wait = startup_guard.stop_and_join().unwrap();
        match startup_wait {
            WorkerWait::Exited(st) => assert!(
                st.success(),
                "stop_child must not kill child before trap install: {st}"
            ),
            WorkerWait::SkippedStop => panic!("expected startup child to run and drain cleanly"),
        }
        assert!(startup_stop.is_file());
        assert!(startup_drained.is_file());
        assert!(!Path::new(&format!("/proc/{startup_pid}")).exists());
        drop(startup_guard);
    }

    #[test]
    fn kernel_pool_validates_contracts_hazards_caps_and_lru_budget() {
        use crate::engine::direct_abi::fixtures::object_of;
        use g2cf_exec::tpc::{Element, Operand};

        let dir = session().root;
        let orig_bytes = [0u8; 32];
        let orig_pin = g2cf_proto::crypto::sha384(&orig_bytes);
        static OPS: [Operand; 1] = [Operand::Output(Element::F32)];
        let spec = KernelSpec {
            text_sha384: orig_pin,
            operands: &OPS,
            scalar_words: 0,
            validate: |_, _, _| Ok(()),
        };
        let mut pool = KernelPool::default();
        pool.register("mock_op_gaudi2.o", spec, None);

        // 1. Identical to control is refused.
        let same_obj = dir.join("same.o");
        fs::write(&same_obj, object_of(&orig_bytes)).unwrap();
        let same_k = plan::Kernel {
            file: "mock_op_gaudi2.o".into(),
            pin: orig_pin,
        };
        assert!(
            pool.check_file(&same_obj, &same_k, None)
                .unwrap_err()
                .contains("identical to the control")
        );

        // 2. Unknown kernel target is refused.
        let cand_bytes = [0u8; 64];
        let cand_pin = g2cf_proto::crypto::sha384(&cand_bytes);
        let cand_obj = dir.join("cand.o");
        fs::write(&cand_obj, object_of(&cand_bytes)).unwrap();
        let unk_k = plan::Kernel {
            file: "unknown_gaudi2.o".into(),
            pin: cand_pin,
        };
        assert!(
            pool.check_file(&cand_obj, &unk_k, None)
                .unwrap_err()
                .contains("unknown kernel")
        );

        // 3. Pin mismatch is refused.
        let bad_pin_k = plan::Kernel {
            file: "mock_op_gaudi2.o".into(),
            pin: [0xabu8; 48],
        };
        assert!(
            pool.check_file(&cand_obj, &bad_pin_k, None)
                .unwrap_err()
                .contains("text pin mismatch")
        );

        // 4. Empty .text, == 65536 B cap, and > 65536 B overage are refused.
        assert!(check_text_size("k.o", 0).unwrap_err().contains("empty"));
        assert!(check_text_size("k.o", 65536).unwrap_err().contains("65536 bytes"));
        assert!(check_text_size("k.o", 65568).unwrap_err().contains("32 bytes over"));
        let cap_bytes = vec![0u8; 65536];
        let cap_pin = g2cf_proto::crypto::sha384(&cap_bytes);
        let cap_obj = dir.join("cap.o");
        fs::write(&cap_obj, object_of(&cap_bytes)).unwrap();
        let cap_k = plan::Kernel {
            file: "mock_op_gaudi2.o".into(),
            pin: cap_pin,
        };
        assert!(
            pool.check_file(&cap_obj, &cap_k, None)
                .unwrap_err()
                .contains("65536 bytes")
        );

        // 5. Valid replacement passes and caches within HOST_IMAGE_BUDGET with LRU eviction + reload.
        let valid_k = plan::Kernel {
            file: "mock_op_gaudi2.o".into(),
            pin: cand_pin,
        };
        pool.check_file(&cand_obj, &valid_k, None).unwrap();
        assert!(pool.image_bytes > 0 && pool.image_bytes <= HOST_IMAGE_BUDGET);
        // Simulate LRU eviction and reload via recorded image_paths.
        pool.images.clear();
        pool.image_bytes = 0;
        let reloaded = pool.elf(&valid_k).unwrap();
        assert_eq!(reloaded.as_ref(), object_of(&cand_bytes).as_slice());

        // 6. A valid engine kernel present in kernels_dir (e.g. an FP8 kernel on a BF16 load)
        // passes check_file when non-identical, refuses identical-to-control, and refuses truly missing files.
        fs::write(dir.join("unloaded_fp8_gaudi2.o"), object_of(&orig_bytes)).unwrap();
        let unloaded_same = plan::Kernel {
            file: "unloaded_fp8_gaudi2.o".into(),
            pin: orig_pin,
        };
        assert!(
            pool.check_file(&same_obj, &unloaded_same, Some(&dir))
                .unwrap_err()
                .contains("identical to the control")
        );
        let unloaded_cand = plan::Kernel {
            file: "unloaded_fp8_gaudi2.o".into(),
            pin: cand_pin,
        };
        pool.check_file(&cand_obj, &unloaded_cand, Some(&dir)).unwrap();
        assert!(
            pool.check_file(&cand_obj, &unk_k, Some(&dir))
                .unwrap_err()
                .contains("unknown kernel")
        );

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn batch_and_live_kernel_replacements_track_binds_unused_wrong_and_budget() {
        use crate::engine::direct_abi::fixtures::object_of;
        use crate::json::{parse_json, JsonValue};
        use g2cf_exec::tpc::{Element, Operand};
        use std::os::unix::net::UnixStream;
        use std::time::Duration;

        static OPS: [Operand; 1] = [Operand::Output(Element::F32)];
        let orig_bytes = [0u8; 32];
        let orig_pin = g2cf_proto::crypto::sha384(&orig_bytes);
        let exact_bytes = [0u8; 64];
        let exact_pin = g2cf_proto::crypto::sha384(&exact_bytes);
        let wrong_bytes = [0u8; 96];
        let wrong_pin = g2cf_proto::crypto::sha384(&wrong_bytes);
        let unused_bytes = [0u8; 128];
        let unused_pin = g2cf_proto::crypto::sha384(&unused_bytes);

        POOL.with_borrow_mut(|pool| {
            *pool = KernelPool::default();
            for name in ["used_op_gaudi2.o", "other_op_gaudi2.o"] {
                pool.register(
                    name,
                    KernelSpec {
                        text_sha384: orig_pin,
                        operands: &OPS,
                        scalar_words: 0,
                        validate: |_, _, _| Ok(()),
                    },
                    None,
                );
            }
        });

        struct KernelMock {
            active_used_pin: Option<[u8; 48]>,
            wrong_pin: [u8; 48],
            orig_pin: [u8; 48],
            total_pages: usize,
            free_pages: usize,
        }
        impl Resident for KernelMock {
            fn retire(&mut self) -> Result<(), String> {
                self.active_used_pin = None;
                Ok(())
            }
            fn control_pages(&self) -> Option<usize> {
                Some(512)
            }
            fn command_pool_pages(&self) -> Option<(usize, usize)> {
                Some((self.free_pages, self.total_pages))
            }
            fn rebind(&mut self, _: usize, _: usize) -> Result<(), RebindError> {
                let req_kernels = ACTIVE.with_borrow(|a| a.as_ref().unwrap().kernels.clone());
                if !req_kernels.is_empty() {
                    let control_cmd = self.total_pages.saturating_sub(self.free_pages);
                    if plan::code_slots_left(self.total_pages, control_cmd) == 0 {
                        return Err(RebindError::Refused(
                            "code-budget-full: card kernel code pool reached its safety headroom; drain and reload"
                                .into(),
                        ));
                    }
                }
                self.active_used_pin = req_kernels
                    .iter()
                    .find(|k| k.file == "used_op_gaudi2.o")
                    .map(|k| k.pin);
                let shape = "M128;V0,0";
                ACTIVE.with_borrow_mut(|a| {
                    let b = a.as_mut().unwrap();
                    b.issued.push(Graph {
                        key: hash(shape.as_bytes()),
                        shape: shape.into(),
                        order: vec![0, 1],
                    });
                });
                let (pin, replaced) = match self.active_used_pin {
                    Some(p) => (p, true),
                    None => (self.orig_pin, false),
                };
                note_kernel_bind("used_op_gaudi2.o", pin, replaced);
                note_kernel_bind("used_op_gaudi2.o", pin, replaced);
                prepared_kernels(Some(100));
                ACTIVE.with_borrow_mut(|a| a.as_mut().unwrap().submit(100));
                Ok(())
            }
            fn reset(&mut self, _: &[i32]) -> Result<(), String> {
                // Unmeasured reset binds must be ignored.
                note_kernel_bind("other_op_gaudi2.o", self.orig_pin, false);
                Ok(())
            }
            fn forward(&mut self, _: &[i32], _: usize, _: bool) -> Result<(), String> {
                Ok(())
            }
            fn scores(&mut self) -> Result<Vec<f32>, String> {
                if self.active_used_pin == Some(self.wrong_pin) {
                    Ok(vec![-5.0, 9.0])
                } else {
                    Ok(vec![1.0, 2.0])
                }
            }
        }

        // Part A: Batch timed round with exact, unused, and wrong-logits kernel trials.
        let mut s_batch = session();
        s_batch.wait = 0;
        let b_root = s_batch.root.clone();
        let k_dir = b_root.join("kernels");
        fs::create_dir_all(&k_dir).unwrap();
        for name in ["used_op_gaudi2.o", "other_op_gaudi2.o"] {
            fs::write(k_dir.join(name), object_of(&orig_bytes)).unwrap();
        }
        let r1 = s_batch.dir(1);
        fs::create_dir_all(&r1).unwrap();
        for (pin, bytes) in [
            (exact_pin, &exact_bytes[..]),
            (wrong_pin, &wrong_bytes[..]),
            (unused_pin, &unused_bytes[..]),
        ] {
            fs::write(r1.join(format!("{}.o", hex_bytes(&pin))), object_of(bytes)).unwrap();
        }
        let plan_body = format!(
            "k-ok\tprefill\t0\t32\t32\t0\t0\t0\t0,0,0,0,0,0\tused_op_gaudi2.o\t{}\t-\n\
             k-unused\tprefill\t0\t32\t32\t0\t0\t0\t0,0,0,0,0,0\tother_op_gaudi2.o\t{}\t-\n\
             k-wrong\tprefill\t0\t32\t32\t0\t0\t0\t0,0,0,0,0,0\tused_op_gaudi2.o\t{}\t-\n",
            hex_bytes(&exact_pin),
            hex_bytes(&unused_pin),
            hex_bytes(&wrong_pin),
        );
        fs::write(r1.join("plan"), plan_body).unwrap();
        fs::write(r1.join("samples"), "2").unwrap();
        let c_batch = Config {
            session: s_batch,
            closing: Default::default(),
            start: Instant::now(),
            parent: 1,
            model: PathBuf::new(),
            kernels: k_dir.clone(),
            h6: PathBuf::new(),
            context: 4096,
            pci: String::new(),
            family: "gemma4".into(),
            live: crate::live_report::LiveReporter::disabled(),
            usable: 95 << 30,
            tokens: vec![3; 64],
            budget: Budget::default(),
            live_sock: None,
            live_ledger: None,
        };
        let mut mock_batch = KernelMock {
            active_used_pin: None,
            wrong_pin,
            orig_pin,
            total_pages: 32_768,
            free_pages: 30_000,
        };
        screen(&c_batch, &mut mock_batch).unwrap();
        let kernels_tsv = fs::read_to_string(b_root.join("kernels-001.tsv")).unwrap();
        assert_eq!(
            kernels_tsv,
            format!("used_op_gaudi2.o\t2\t{}\n", hex_bytes(&orig_pin))
        );

        // Part B: Live socket session with kernel tries and code-budget-full refusal.
        let mut s_live = session();
        s_live.rounds = 0;
        s_live.wait = 60;
        let l_root = s_live.root.clone();
        let sock = l_root.join("live.sock");
        let ledger = l_root.join("ledger.jsonl");
        let exact_path = l_root.join("exact.o");
        let wrong_path = l_root.join("wrong.o");
        let unused_path = l_root.join("unused.o");
        fs::write(&exact_path, object_of(&exact_bytes)).unwrap();
        fs::write(&wrong_path, object_of(&wrong_bytes)).unwrap();
        fs::write(&unused_path, object_of(&unused_bytes)).unwrap();

        let c_live = Config {
            session: s_live,
            closing: Default::default(),
            start: Instant::now(),
            parent: 1,
            model: PathBuf::new(),
            kernels: k_dir,
            h6: PathBuf::new(),
            context: 4096,
            pci: "test-pci".into(),
            family: "gemma4".into(),
            live: crate::live_report::LiveReporter::disabled(),
            usable: 95 << 30,
            tokens: vec![3; 64],
            budget: Budget {
                blocks: 1,
                usable: 95 << 30,
                arena: 1024,
                weights: 512,
                overhead: 128,
            },
            live_sock: Some(sock.clone()),
            live_ledger: Some(ledger),
        };
        let rpc = |sock: &Path, req: &str| -> JsonValue {
            let mut stream = UnixStream::connect(sock).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            stream.write_all(format!("{req}\n").as_bytes()).unwrap();
            stream.shutdown(std::net::Shutdown::Write).unwrap();
            let mut raw = String::new();
            std::io::Read::read_to_string(&mut stream, &mut raw).unwrap();
            parse_json(raw.trim()).unwrap()
        };

        let sock_client = sock.clone();
        let ready_path = l_root.join("ready.json");
        let handle = std::thread::spawn(move || {
            let mut mock = KernelMock {
                active_used_pin: None,
                wrong_pin,
                orig_pin,
                total_pages: 32_768,
                free_pages: 30_000,
            };
            screen(&c_live, &mut mock)
        });
        for _ in 0..100 {
            if ready_path.is_file() && sock_client.exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(ready_path.is_file());

        let wl = rpc(
            &sock_client,
            r#"{"cmd":"workload","phase":"prefill","prefix":0,"rows":32,"samples":2,"control_every":4}"#,
        );
        assert_eq!(wl.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert!(wl.get("code_slots_left").and_then(JsonValue::as_i64).unwrap_or(0) > 0);
        assert!(l_root.join("kernels-001.tsv").is_file());

        let ok_k = rpc(
            &sock_client,
            &format!(
                r#"{{"cmd":"try","id":"k-ok","kernels":[{{"target":"used_op_gaudi2.o","pin":"{}","path":"{}"}}]}}"#,
                hex_bytes(&exact_pin),
                exact_path.display()
            ),
        );
        assert_eq!(ok_k.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(ok_k.get("status").and_then(JsonValue::as_str), Some("ok"));
        assert_eq!(ok_k.get("exact").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(ok_k.get("binds").and_then(JsonValue::as_i64), Some(2));
        assert_eq!(
            ok_k.get("change").and_then(JsonValue::as_str),
            Some("kernel=used_op_gaudi2.o")
        );

        // Duplicate replacement pin deduplicates by signature.
        let dup_k = rpc(
            &sock_client,
            &format!(
                r#"{{"cmd":"try","id":"k-dup","kernels":[{{"target":"used_op_gaudi2.o","pin":"{}","path":"{}"}}]}}"#,
                hex_bytes(&exact_pin),
                exact_path.display()
            ),
        );
        assert_eq!(
            dup_k.get("status").and_then(JsonValue::as_str),
            Some("duplicate-k-ok")
        );

        // Unused kernel sets status="unused-kernel" without triggering control_verified_after_wrong.
        let unused_k = rpc(
            &sock_client,
            &format!(
                r#"{{"cmd":"try","id":"k-unused","kernels":[{{"target":"other_op_gaudi2.o","pin":"{}","path":"{}"}}]}}"#,
                hex_bytes(&unused_pin),
                unused_path.display()
            ),
        );
        assert_eq!(
            unused_k.get("status").and_then(JsonValue::as_str),
            Some("unused-kernel")
        );
        assert_eq!(
            unused_k
                .get("control_verified_after_wrong")
                .and_then(JsonValue::as_bool),
            Some(false)
        );

        // Wrong-logits kernel triggers immediate control re-verification.
        let wrong_k = rpc(
            &sock_client,
            &format!(
                r#"{{"cmd":"try","id":"k-wrong","kernels":[{{"target":"used_op_gaudi2.o","pin":"{}","path":"{}"}}]}}"#,
                hex_bytes(&wrong_pin),
                wrong_path.display()
            ),
        );
        assert_eq!(
            wrong_k.get("status").and_then(JsonValue::as_str),
            Some("wrong-logits")
        );
        assert_eq!(
            wrong_k
                .get("control_verified_after_wrong")
                .and_then(JsonValue::as_bool),
            Some(true)
        );

        let _ = rpc(&sock_client, r#"{"cmd":"stop"}"#);
        assert_eq!(handle.join().unwrap(), Ok(()));

        // Verify code-budget-full status mapping when command pool has zero code slots left.
        let mut s_full = session();
        s_full.rounds = 0;
        s_full.wait = 60;
        let f_root = s_full.root.clone();
        let f_sock = f_root.join("live.sock");
        let f_ledger = f_root.join("ledger.jsonl");
        let f_exact = f_root.join("exact.o");
        fs::write(&f_exact, object_of(&exact_bytes)).unwrap();
        let c_full = Config {
            session: s_full,
            closing: Default::default(),
            start: Instant::now(),
            parent: 1,
            model: PathBuf::new(),
            kernels: PathBuf::new(),
            h6: PathBuf::new(),
            context: 4096,
            pci: "test-pci".into(),
            family: "gemma4".into(),
            live: crate::live_report::LiveReporter::disabled(),
            usable: 95 << 30,
            tokens: vec![3; 64],
            budget: Budget {
                blocks: 1,
                usable: 95 << 30,
                arena: 1024,
                weights: 512,
                overhead: 128,
            },
            live_sock: Some(f_sock.clone()),
            live_ledger: Some(f_ledger),
        };
        let f_sock_client = f_sock.clone();
        let f_ready = f_root.join("ready.json");
        let f_handle = std::thread::spawn(move || {
            let mut mock = KernelMock {
                active_used_pin: None,
                wrong_pin,
                orig_pin,
                total_pages: 2048,
                free_pages: 512,
            };
            screen(&c_full, &mut mock)
        });
        for _ in 0..100 {
            if f_ready.is_file() && f_sock_client.exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = rpc(
            &f_sock_client,
            r#"{"cmd":"workload","phase":"prefill","prefix":0,"rows":32,"samples":2,"control_every":4}"#,
        );
        let full_rep = rpc(
            &f_sock_client,
            &format!(
                r#"{{"cmd":"try","id":"k-oom","kernels":[{{"target":"used_op_gaudi2.o","pin":"{}","path":"{}"}}]}}"#,
                hex_bytes(&exact_pin),
                f_exact.display()
            ),
        );
        assert_eq!(full_rep.get("ok").and_then(JsonValue::as_bool), Some(false));
        assert_eq!(
            full_rep.get("status").and_then(JsonValue::as_str),
            Some("code-budget-full")
        );
        assert_eq!(
            full_rep.get("code_slots_left").and_then(JsonValue::as_i64),
            Some(0)
        );
        assert_eq!(
            full_rep.get("session_alive").and_then(JsonValue::as_bool),
            Some(true)
        );
        let _ = rpc(&f_sock_client, r#"{"cmd":"stop"}"#);
        assert_eq!(f_handle.join().unwrap(), Ok(()));

        POOL.with_borrow_mut(|pool| *pool = KernelPool::default());
        fs::remove_dir_all(&b_root).unwrap();
        fs::remove_dir_all(&l_root).unwrap();
        fs::remove_dir_all(&f_root).unwrap();
    }
}
