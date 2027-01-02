//! A candidate program in place of the served one, and the record of what ran.
//!
//! Per-round executable selection. The normal binder still owns addresses,
//! reuse edges, launch contracts, H6 verification and command pages.
use super::group::{self, Kind};
use super::plan::{self, Kernel, Trial, Weights, Work};
use super::*;
use crate::engine::nemochonk::cards::decode_cache::{DecodeProgramKey, WideMoeCacheKey};
use crate::engine::nemochonk::cards::prefill_cache::{PrefillDagOrder, PrefillProgramKey};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct Code {
    pub(crate) elf: Arc<[u8]>,
    pub(crate) handle: StagedKernel,
    pub(crate) pin: [u8; 48],
}

#[derive(Clone, PartialEq, Eq)]
struct SelectionKey {
    phase: plan::Phase,
    tile: usize,
    depth: usize,
    chain: bool,
    stage_order: StageOrder,
    dag_order: PrefillDagOrder,
    weights: Weights,
    orders: Option<String>,
}

#[derive(Clone)]
struct BaseTopology {
    key: SelectionKey,
    encoded: Vec<u8>,
    graphs: usize,
    nodes: usize,
    moved: usize,
}

#[derive(Default)]
struct Binding {
    weights: Weights,
    orders: Option<Arc<plan::Orders>>,
    capture: bool,
    sample0: bool,
    selective: bool,
    retained_topology: Option<BaseTopology>,
    code: BTreeMap<String, Code>,
    #[cfg(test)]
    test_pins: BTreeMap<String, [u8; 48]>,
    trace: Trace,
}

impl Binding {
    fn active_pin(&self, file: &str) -> Option<[u8; 48]> {
        #[cfg(test)]
        if let Some(&pin) = self.test_pins.get(file) {
            return Some(pin);
        }
        self.code.get(file).map(|c| c.pin)
    }
}

/// A cache entry whose kernel launches count once in the first sample of each arm.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::engine::nemochonk::cards::direct_stage) enum CacheKey {
    Prefill(PrefillProgramKey),
    WideMoe(WideMoeCacheKey),
    Decode(DecodeProgramKey),
}

#[derive(Default, Clone)]
pub(in crate::engine::nemochonk::cards::direct_stage) struct Trace {
    pub(in crate::engine::nemochonk::cards::direct_stage) nodes: usize,
    pub(super) catalog: BTreeMap<String, (usize, String)>,
    pub(super) hits: BTreeSet<String>,
    pub(in crate::engine::nemochonk::cards::direct_stage) moved: usize,
    pub(in crate::engine::nemochonk::cards::direct_stage) binds: usize,
    pub(in crate::engine::nemochonk::cards::direct_stage) seen: BTreeMap<String, usize>,
    pub(in crate::engine::nemochonk::cards::direct_stage) targets: BTreeMap<String, (usize, [u8; 48])>,
    pub(in crate::engine::nemochonk::cards::direct_stage) graphs: usize,
    pub(super) selective: bool,
    encoded: Vec<u8>,
    credited: BTreeSet<CacheKey>,
}

impl Trace {
    fn credit(
        &mut self,
        kernels: &BTreeMap<String, usize>,
        capture: bool,
        pin: impl Fn(&str) -> Option<[u8; 48]>,
    ) {
        for (file, &count) in kernels {
            if capture {
                *self.seen.entry(file.clone()).or_default() += count;
            }
            if let Some(pin) = pin(file) {
                self.targets.entry(file.clone()).or_insert((0, pin)).0 += count;
                self.binds += count;
            }
        }
    }

    fn credit_cached(
        &mut self,
        key: CacheKey,
        kernels: &BTreeMap<String, usize>,
        capture: bool,
        pin: impl Fn(&str) -> Option<[u8; 48]>,
    ) {
        if self.credited.insert(key) {
            self.credit(kernels, capture, pin);
        }
    }

    pub(in crate::engine::nemochonk::cards::direct_stage) fn signature(&self, tile: usize, depth: usize) -> String {
        let mut input = tile.to_le_bytes().to_vec();
        input.extend_from_slice(&depth.to_le_bytes());
        input.extend_from_slice(&self.encoded);
        for (file, &(count, pin)) in &self.targets {
            input.extend_from_slice(&(file.len() as u64).to_le_bytes());
            input.extend_from_slice(file.as_bytes());
            input.extend_from_slice(&(count as u64).to_le_bytes());
            input.extend_from_slice(&pin);
        }
        hex(&g2cf_proto::crypto::sha384(&input))
    }
}

pub(super) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

thread_local! {
    // DirectStageBackend binds and submits on the sole owning thread.
    static PINNED: RefCell<BTreeMap<&'static str, KernelSpec<'static>>> = RefCell::default();
    static ACTIVE: RefCell<Binding> = RefCell::default();
    static RECORD_KERNELS: RefCell<Option<BTreeMap<String, usize>>> = const { RefCell::new(None) };
}

pub(super) fn capture() {
    ACTIVE.with_borrow_mut(|b| b.capture = true);
}

pub(in crate::engine::nemochonk::cards::direct_stage) fn finish_sample0() -> Trace {
    ACTIVE.with_borrow_mut(|b| {
        b.sample0 = false;
        let mut tr = b.trace.clone();
        tr.selective = b.selective;
        if let Some(base) = &b.retained_topology {
            tr.encoded = base.encoded.clone();
            tr.graphs = base.graphs;
            tr.nodes = base.nodes;
            tr.moved = base.moved;
        }
        tr
    })
}

#[cfg(test)]
pub(in crate::engine::nemochonk::cards::direct_stage) fn install_test_target(
    file: &str,
    pin: [u8; 48],
    capture: bool,
) {
    ACTIVE.set(Binding {
        capture,
        sample0: true,
        test_pins: BTreeMap::from([(file.to_owned(), pin)]),
        ..Binding::default()
    });
}

pub(in crate::engine::nemochonk::cards) fn active_kernel_pin(file: &str) -> Option<[u8; 48]> {
    ACTIVE.with_borrow(|b| b.active_pin(file))
}

pub(in crate::engine::nemochonk::cards) fn has_active_replacements() -> bool {
    ACTIVE.with_borrow(|b| {
        #[cfg(test)]
        if !b.test_pins.is_empty() {
            return true;
        }
        !b.code.is_empty()
    })
}

pub(in crate::engine::nemochonk::cards::direct_stage) fn record_kernels<T>(
    f: impl FnOnce() -> T,
) -> (T, BTreeMap<String, usize>) {
    let prev = RECORD_KERNELS.with_borrow_mut(|slot| slot.replace(BTreeMap::new()));
    let out = f();
    let recorded = RECORD_KERNELS
        .with_borrow_mut(|slot| std::mem::replace(slot, prev))
        .unwrap_or_default();
    (out, recorded)
}

/// Run one preparation attempt under per-attempt kernel recording, discarding recorded bindings
/// and rolling back partial trace changes if the attempt fails.
// TODO(proof #1217): a failed compilation attempt leaves both `RECORD_KERNELS` and `ACTIVE.trace` identical to their state before the attempt.
pub(in crate::engine::nemochonk::cards::direct_stage) fn try_record_kernels<T, E>(
    f: impl FnOnce() -> Result<T, E>,
) -> Result<(T, BTreeMap<String, usize>), E> {
    let saved_trace = ACTIVE.with_borrow(|b| b.trace.clone());
    let (res, recorded) = record_kernels(f);
    match res {
        Ok(val) => Ok((val, recorded)),
        Err(err) => {
            ACTIVE.with_borrow_mut(|b| b.trace = saved_trace);
            Err(err)
        }
    }
}

pub(in crate::engine::nemochonk::cards) fn note_reused_kernels<'a>(
    files: impl IntoIterator<Item = &'a str>,
) {
    let mut local = BTreeMap::<String, usize>::new();
    for file in files {
        *local.entry(file.to_owned()).or_default() += 1;
    }
    if local.is_empty() {
        return;
    }
    let recorded = RECORD_KERNELS.with_borrow_mut(|slot| {
        if let Some(map) = slot.as_mut() {
            for (file, &count) in &local {
                *map.entry(file.clone()).or_default() += count;
            }
            true
        } else {
            false
        }
    });
    if !recorded {
        ACTIVE.with_borrow_mut(|b| {
            if b.sample0 {
                let b_ref = &*b;
                let pin_map: BTreeMap<String, [u8; 48]> = local
                    .keys()
                    .filter_map(|f| b_ref.active_pin(f).map(|p| (f.clone(), p)))
                    .collect();
                b.trace.credit(&local, b.capture, |file| pin_map.get(file).copied());
            }
        });
    }
}

/// Record only successful cache ensures. Binds in a build populate the entry's map, including
/// donor DAGs, so neither retries nor later hits can add the same launches again.
pub(in crate::engine::nemochonk::cards::direct_stage) fn note_cached_kernels(
    key: CacheKey,
    kernels: &BTreeMap<String, usize>,
) {
    ACTIVE.with_borrow_mut(|b| {
        if b.sample0 {
            let b_ref = &*b;
            let pin_map: BTreeMap<String, [u8; 48]> = kernels
                .keys()
                .filter_map(|f| b_ref.active_pin(f).map(|p| (f.clone(), p)))
                .collect();
            b.trace.credit_cached(key, kernels, b.capture, |file| pin_map.get(file).copied());
        }
    });
}

/// Credit one successful uncached program execution to sample zero. Distinct real uncached
/// launches each contribute their winning attempt's bindings, while failed retries contribute
/// nothing.
pub(in crate::engine::nemochonk::cards::direct_stage) fn note_uncached_kernels(
    kernels: &BTreeMap<String, usize>,
) {
    ACTIVE.with_borrow_mut(|b| {
        if b.sample0 {
            let b_ref = &*b;
            let pin_map: BTreeMap<String, [u8; 48]> = kernels
                .keys()
                .filter_map(|f| b_ref.active_pin(f).map(|p| (f.clone(), p)))
                .collect();
            b.trace.credit(kernels, b.capture, |file| pin_map.get(file).copied());
        }
    });
}

pub(super) fn pins() -> BTreeMap<&'static str, [u8; 48]> {
    use crate::engine::nemochonk::{recurrent, sparse};
    DEFS.iter()
        .map(|d| (d.file, d.pin))
        .chain(recurrent::rapid_pins())
        .chain(sparse::rapid_pins())
        .collect()
}

pub(in crate::engine::nemochonk::cards::direct_stage) fn pinned_kernel(p: &Pinned) -> Option<Code> {
    PINNED.with_borrow_mut(|seen| {
        seen.insert(p.file, p.spec);
    });
    bound_kernel(p.file)
}

/// A hit is a real table launch during a cold rebind. A warm sample must
/// subsequently finish without compiling another command page.
pub(in crate::engine::nemochonk::cards::direct_stage) fn bound_kernel(file: &str) -> Option<Code> {
    let recorded = RECORD_KERNELS.with_borrow_mut(|slot| {
        if let Some(map) = slot.as_mut() {
            *map.entry(file.to_owned()).or_default() += 1;
            true
        } else {
            false
        }
    });
    ACTIVE.with_borrow_mut(|b| {
        let pin = b.active_pin(file);
        let code = b.code.get(file).cloned();
        if !recorded && b.sample0 {
            if b.capture {
                *b.trace.seen.entry(file.to_owned()).or_default() += 1;
            }
            if let Some(pin) = pin {
                b.trace.targets.entry(file.into()).or_insert((0, pin)).0 += 1;
                b.trace.binds += 1;
            }
        }
        code
    })
}

pub(crate) fn issue(mut nodes: Vec<Node>) -> Result<Vec<Node>, String> {
    ACTIVE.with_borrow_mut(|b| {
        let kinds: Vec<_> = nodes
            .iter()
            .map(|node| match &node.op {
                Operation::Gemm(g) => (Kind::Matrix, g.matrix_spans()[1].1),
                Operation::Fp32(g) => (Kind::Matrix, g.matrix_spans()[1].1),
                Operation::DenseF32(g) => (Kind::Matrix, g.matrix_spans()[1].1),
                Operation::Tpc(_) => (Kind::Vector, 0),
                Operation::Reduction(g) => (Kind::Reduction, g.matrix_spans()[1].1),
                Operation::Edma(e) => (Kind::Transfer, e.bytes()),
                Operation::CompactMme(c) => (Kind::Train, c.run_records() as u64),
                Operation::ExternalSignal(x) => (Kind::Exchange, u64::from(x.exchange_id)),
                Operation::ExternalWait(x) => (Kind::Exchange, 1 << 16 | u64::from(x.exchange_id)),
            })
            .collect();
        // Transfers, exchanges, paired reductions and compact trains stay in their native order.
        // Record graph/node counts and signature so workloads with non-movable DAGs (such as
        // joined BF16 decode with CompactMme trains) are recognized as executed programs without
        // exposing them to external order rewriting.
        if !kinds.iter().all(|(kind, _)| kind.movable()) {
            b.trace.graphs += 1;
            b.trace.nodes += nodes.len();
            group::sign(
                &mut b.trace.encoded,
                nodes
                    .iter()
                    .zip(&kinds)
                    .enumerate()
                    .map(|(i, (node, &(kind, bytes)))| (i, kind, bytes, node.after.as_slice())),
            );
            return Ok(nodes);
        }
        let work: Vec<_> = nodes
            .iter()
            .zip(&kinds)
            .map(|(node, &(kind, bytes))| Work {
                matrix: kind == Kind::Matrix,
                bytes,
                after: node.after.clone(),
            })
            .collect();
        let mut external = None;
        if b.capture || b.orders.is_some() {
            let graph = plan::describe(&work);
            let hash = hex(&g2cf_proto::crypto::sha384(graph.as_bytes()));
            if b.capture {
                b.trace.catalog.entry(hash.clone()).or_insert((0, graph)).0 += 1;
            }
            if let Some(order) = b.orders.as_ref().and_then(|o| o.get(&hash)) {
                external = Some(order.clone());
                b.trace.hits.insert(hash);
            }
        }
        let order = if let Some(order) = external {
            order
        } else if b.weights == Weights::default() {
            (0..nodes.len()).collect::<Vec<_>>()
        } else {
            plan::issue(&work, b.weights)?
        };
        let at = plan::mapping(&order, &work)?;
        let t = &mut b.trace;
        t.graphs += 1;
        t.nodes += nodes.len();
        let mut old: Vec<_> = nodes.drain(..).map(Some).collect();
        for (new, &src) in order.iter().enumerate() {
            let mut node = old[src].take().ok_or("duplicate source node")?;
            for parent in &mut node.after {
                *parent = at[*parent];
            }
            t.moved += usize::from(new != src);
            nodes.push(node);
        }
        group::sign(
            &mut t.encoded,
            order.iter().zip(&nodes).map(|(&src, node)| {
                let (kind, bytes) = kinds[src];
                (src, kind, bytes, node.after.as_slice())
            }),
        );
        Ok(nodes)
    })
}

type Images = BTreeMap<(String, [u8; 48]), Arc<[u8]>>;

/// Real host-RAM ceilings for cached replacement ELFs and parsed external order tables.
/// Eviction keeps long-running live sessions bounded without imposing any candidate count cap.
const HOST_IMAGE_BUDGET: usize = 32 << 20;
const HOST_SCHEDULE_BUDGET: usize = 32 << 20;

fn spec(k: &Kernel) -> Option<KernelSpec<'static>> {
    if let Some(d) = DEFS.iter().find(|d| d.file == k.file) {
        return Some(KernelSpec {
            text_sha384: k.pin,
            operands: d.operands,
            scalar_words: d.scalars,
            validate: d.validate,
        });
    }
    PINNED.with_borrow(|seen| {
        seen.get(k.file.as_str()).map(|&s| KernelSpec {
            text_sha384: k.pin,
            ..s
        })
    })
}

#[derive(Default)]
pub(super) struct Pool {
    images: Images,
    image_order: VecDeque<(String, [u8; 48])>,
    image_paths: BTreeMap<(String, [u8; 48]), PathBuf>,
    image_bytes: usize,
    schedules: BTreeMap<String, (Arc<plan::Orders>, usize)>,
    schedule_order: VecDeque<String>,
    schedule_bytes: usize,
    staged: BTreeMap<(String, [u8; 48]), StagedKernel>,
    /// What this stage opened with, before the first candidate changed it.
    engine: Option<group::Resolved<(StageOrder, PrefillDagOrder)>>,
    last_selection: Option<SelectionKey>,
    last_pins: BTreeMap<String, [u8; 48]>,
    base_topology: Option<BaseTopology>,
}

/// Symmetric difference of two kernel-pin maps: every kernel file added, removed, or changed.
fn changed_kernel_set(
    prev: &BTreeMap<String, [u8; 48]>,
    next: &BTreeMap<String, [u8; 48]>,
) -> BTreeSet<String> {
    let mut diff = BTreeSet::new();
    for (k, v) in prev {
        if next.get(k) != Some(v) {
            diff.insert(k.clone());
        }
    }
    for (k, v) in next {
        if prev.get(k) != Some(v) {
            diff.insert(k.clone());
        }
    }
    diff
}

fn kernels_intersect(
    recorded: Option<&BTreeMap<String, usize>>,
    changed: &BTreeSet<String>,
) -> bool {
    match recorded {
        // Fail closed: evict any entry whose compiled kernel set is unknown.
        None => true,
        Some(map) => changed.iter().any(|k| map.contains_key(k)),
    }
}

/// Maximum detached control prefill donors retained across selective kernel swaps.
const MAX_RAPID_PREFILL_DONORS: usize = 2;

impl Pool {
    pub(super) fn host_bytes(&self) -> usize {
        self.image_bytes.saturating_add(self.schedule_bytes)
    }

    pub(super) fn has_staged(&self, k: &Kernel) -> bool {
        self.staged.contains_key(&(k.file.clone(), k.pin))
    }

    // TODO(proof #1217): orders are immutable, content-addressed and bounded by HOST_SCHEDULE_BUDGET via LRU eviction.
    pub(super) fn load_orders(&mut self, dir: &Path, hash: &str) -> Result<(), String> {
        self.load_order_file(&dir.join(format!("{hash}.order")), hash)
    }

    pub(super) fn load_order_file(&mut self, path: &Path, hash: &str) -> Result<(), String> {
        if self.schedules.contains_key(hash) {
            return Ok(());
        }
        let raw = super::text(path, 4 << 20)?;
        if hex(&g2cf_proto::crypto::sha384(raw.as_bytes())) != hash {
            return Err("schedule pin mismatch".into());
        }
        let len = raw.len();
        let parsed = Arc::new(plan::orders(&raw)?);
        while self.schedule_bytes.saturating_add(len) > HOST_SCHEDULE_BUDGET {
            let Some(old) = self.schedule_order.pop_front() else {
                break;
            };
            if let Some((_, bytes)) = self.schedules.remove(&old) {
                self.schedule_bytes = self.schedule_bytes.saturating_sub(bytes);
            }
        }
        if self.schedule_bytes.saturating_add(len) > HOST_SCHEDULE_BUDGET {
            return Err("schedule exceeds 32 MiB host budget".into());
        }
        self.schedules.insert(hash.into(), (parsed, len));
        self.schedule_order.push_back(hash.into());
        self.schedule_bytes += len;
        Ok(())
    }

    /// The graphs a trial's orders name. With `inside`, only those the control met in the
    /// windows: the others cannot occur in a replay of the windows.
    pub(super) fn coverage(&self, trial: &Trial, inside: Option<&BTreeSet<String>>) -> usize {
        trial.orders.as_ref().map_or(0, |hash| {
            self.schedules.get(hash).map_or(0, |(map, _)| {
                map.keys()
                    .filter(|graph| inside.map_or(true, |met| met.contains(*graph)))
                    .count()
            })
        })
    }

    // TODO(proof #1217): only a bounded, independently pinned text with the original argument contract can enter the pool, bounded in host RAM by HOST_IMAGE_BUDGET.
    pub(super) fn check(&mut self, dir: &Path, k: &Kernel) -> Result<(), String> {
        self.check_file(&dir.join(format!("{}.o", hex(&k.pin))), k)
    }

    pub(super) fn check_file(&mut self, path: &Path, k: &Kernel) -> Result<(), String> {
        let key = (k.file.clone(), k.pin);
        if self.images.contains_key(&key) {
            return Ok(());
        }
        let raw = super::read_limit(path, 2 << 20)?;
        let text = Object::elf(&raw, ".text").map_err(|e| e.to_string())?;
        check_text_size(&k.file, text.text().len())?;
        if !text
            .stale_addresses()
            .map_err(|e| e.to_string())?
            .is_empty()
        {
            return Err(format!("{} has a stale scalar address hazard", k.file));
        }
        let known = pins();
        let original = known
            .get(k.file.as_str())
            .ok_or_else(|| format!("unknown kernel {}", k.file))?;
        if original == &k.pin {
            return Err(format!("{} is identical to the control", k.file));
        }
        if g2cf_proto::crypto::sha384(text.text()) != k.pin {
            return Err(format!("{} text pin mismatch", k.file));
        }
        if let Some(contract) = spec(k) {
            contract
                .authenticate(text)
                .map_err(|e| format!("{} authentication failed: {e}", k.file))?;
        }
        let len = raw.len();
        while self.image_bytes.saturating_add(len) > HOST_IMAGE_BUDGET {
            let Some(old) = self.image_order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.images.remove(&old) {
                self.image_bytes = self.image_bytes.saturating_sub(evicted.len());
            }
        }
        self.image_paths.insert(key.clone(), path.to_path_buf());
        self.images.insert(key.clone(), raw.into());
        self.image_order.push_back(key);
        self.image_bytes += len;
        Ok(())
    }

    fn elf(&mut self, k: &Kernel) -> Result<Arc<[u8]>, String> {
        let key = (k.file.clone(), k.pin);
        if let Some(elf) = self.images.get(&key) {
            return Ok(elf.clone());
        }
        let path = self
            .image_paths
            .get(&key)
            .ok_or("unchecked TPC variant")?
            .clone();
        self.check_file(&path, k)?;
        self.images
            .get(&key)
            .cloned()
            .ok_or_else(|| "unchecked TPC variant".into())
    }

    // TODO(proof #1217): a new pin gets its own SDK-verified code window only when real free command pages preserve `control_cmd_pages` safety headroom.
    fn stage(
        &mut self,
        live: &mut LiveCardSession,
        k: &Kernel,
        control_cmd_pages: usize,
    ) -> Result<Code, String> {
        let key = (k.file.clone(), k.pin);
        let elf = self.elf(k)?;
        if let Some(&handle) = self.staged.get(&key) {
            return Ok(Code {
                elf,
                handle,
                pin: k.pin,
            });
        }
        if plan::code_slots_left(live.session.total_command_pages(), control_cmd_pages) == 0 {
            return Err("code-budget-full: card kernel code pool reached its safety headroom; drain and reload".into());
        }
        let text = Object::elf(&elf, ".text").map_err(|e| e.to_string())?;
        let contract = spec(k).ok_or("kernel was absent in the control")?;
        let auth = contract.authenticate(text).map_err(|e| e.to_string())?;
        let handle = live
            .session
            .stage_kernel(&auth)
            .map_err(|e| e.to_string())?;
        self.staged.insert(key, handle);
        Ok(Code {
            elf,
            handle,
            pin: k.pin,
        })
    }

    pub(super) fn record_base_topology(&mut self, tr: &Trace) {
        if tr.selective {
            return;
        }
        if let Some(key) = self.last_selection.clone() {
            self.base_topology = Some(BaseTopology {
                key,
                encoded: tr.encoded.clone(),
                graphs: tr.graphs,
                nodes: tr.nodes,
                moved: tr.moved,
            });
        }
    }

    // TODO(proof #1217): no old prepared command or outstanding SRAM user survives a change of launch target or graph.
    pub(super) fn select(
        &mut self,
        b: &mut DirectStageBackend,
        trial: &Trial,
    ) -> Result<(), String> {
        self.select_with_budget(b, trial, 0, true)
    }

    pub(super) fn select_with_budget(
        &mut self,
        b: &mut DirectStageBackend,
        trial: &Trial,
        control_cmd_pages: usize,
        capturing: bool,
    ) -> Result<(), String> {
        let mut guard = b.shared.lock().map_err(|_| "stage session poisoned")?;
        let live = guard.as_mut().ok_or("stage session closed")?;
        if !live.sram_guard.is_idle() {
            return Err("cannot switch a busy stage".into());
        }
        if b.prefill_cache.pinned_count() != 0 || b.wide_moe_cache.pinned_count() != 0
            || b.decode_cache.pinned_count() != 0 || b.mtp_cache.pinned_count() != 0
            || b.decode_packed_cache.rapid_pinned_count() != 0
        {
            return Err("pinned program would survive switch. Refusing stale code".into());
        }
        let engine = *self.engine.get_or_insert(group::Resolved {
            chain: b.prefill_chain,
            orders: (b.stage_order, b.prefill_options.dag_order),
        });
        let program = group::program(
            trial,
            engine,
            (StageOrder::Listed, PrefillDagOrder::Listed),
            (StageOrder::Time, PrefillDagOrder::Time),
        );
        if program.chain && !b.arena.formats.v2_experts {
            return Err("chaining experts requires V2 FP8 experts (experts=fp8-v2)".into());
        }
        let depth = trial.depth(b.arena.world_size)?;
        let next_key = SelectionKey {
            phase: trial.phase,
            tile: trial.tile,
            depth,
            chain: program.chain,
            stage_order: program.orders.0,
            dag_order: program.orders.1,
            weights: trial.weights,
            orders: trial.orders.clone(),
        };
        let orders = match &trial.orders {
            Some(key) => Some(
                self.schedules
                    .get(key)
                    .ok_or("missing external schedule in pool")?
                    .0
                    .clone(),
            ),
            None => None,
        };
        let mut code = BTreeMap::new();
        let mut next_pins = BTreeMap::new();
        // A stage need not have the same layers as its neighbours. Coverage
        // is the union of actual binds, checked before taking warm samples.
        for k in &trial.kernels {
            if spec(k).is_some() {
                code.insert(k.file.clone(), self.stage(live, k, control_cmd_pages)?);
                next_pins.insert(k.file.clone(), k.pin);
            }
        }
        let selective = trial.replay.is_none()
            && !capturing
            && self.last_selection.as_ref() == Some(&next_key)
            && self.base_topology.as_ref().is_some_and(|t| t.key == next_key);
        if selective {
            let changed = changed_kernel_set(&self.last_pins, &next_pins);
            // Snapshot control's fixed prefill DAGs into `rapid_prefill_donors` before evicting
            // changed prefill entries so subsequent kernel-only candidates reuse all ~170+
            // unchanged `Arc<PreparedDag>`s without recompilation (#1314).
            if self.last_pins.is_empty() && b.rapid_prefill_donors.is_empty() {
                for (_, prog) in b.prefill_cache.iter() {
                    if b.rapid_prefill_donors.len() >= MAX_RAPID_PREFILL_DONORS {
                        break;
                    }
                    b.rapid_prefill_donors.push(Arc::clone(&prog.fixed));
                }
            }
            let gone = Released::default();
            let mut dropped_prefill = Vec::new();
            let mut dropped_wide = Vec::new();
            let mut dropped_decode = Vec::new();
            gone.behind(b.prefill_cache.release_matching_if_idle(
                &live.sram_guard,
                &mut live.session,
                |k, _| {
                    let drop = kernels_intersect(b.rapid_prefill_kernels.get(k), &changed);
                    if drop {
                        dropped_prefill.push(*k);
                    }
                    drop
                },
                |session, old| gone.note(old.release(session)),
            ))?;
            for k in dropped_prefill {
                b.rapid_prefill_kernels.remove(&k);
            }
            gone.behind(b.wide_moe_cache.release_matching_if_idle(
                &live.sram_guard,
                &mut live.session,
                |k, _| {
                    let drop = kernels_intersect(b.rapid_wide_moe_kernels.get(k), &changed);
                    if drop {
                        dropped_wide.push(*k);
                    }
                    drop
                },
                |session, old| gone.note(release(session, old)),
            ))?;
            for k in dropped_wide {
                b.rapid_wide_moe_kernels.remove(&k);
            }
            gone.behind(b.decode_cache.release_matching_if_idle(
                &live.sram_guard,
                &mut live.session,
                |k, _| {
                    let drop = kernels_intersect(b.rapid_decode_kernels.get(k), &changed);
                    if drop {
                        dropped_decode.push(*k);
                    }
                    drop
                },
                |session, old| gone.note(old.release(session)),
            ))?;
            for k in dropped_decode {
                b.rapid_decode_kernels.remove(&k);
            }
            gone.behind(b.mtp_cache.release_unpinned_if_idle(
                &live.sram_guard,
                &[],
                |old| gone.note(old.release(&mut live.session)),
            ))?;
            gone.behind(b.decode_packed_cache.make_room_if_idle(
                &live.sram_guard,
                &mut live.session,
                |_| false,
                |session, old| gone.note(old.release(session)),
            ))?;
        } else {
            let gone = Released::default();
            for donor in b.rapid_prefill_donors.drain(..) {
                gone.note(release_fixed_if_unique(donor, &mut live.session));
            }
            gone.behind(Ok(()))?;
            b.rapid_prefill_kernels.clear();
            b.rapid_wide_moe_kernels.clear();
            b.rapid_decode_kernels.clear();
            release_all_caches_sparing(
                live,
                b.arena.rank,
                "rapid",
                false,
                &mut b.wide_moe_cache,
                &mut b.prefill_cache,
                &mut b.decode_cache,
                &mut b.mtp_cache,
                &[],
                &[],
            )?;
            let gone = Released::default();
            gone.behind(b.decode_packed_cache.make_room_if_idle(
                &live.sram_guard,
                &mut live.session,
                |_| false,
                |session, old| gone.note(old.release(session)),
            ))?;
            if stats(b).iter().any(|c| c.entries != 0) {
                return Err("pinned program survived switch. Refusing stale code".into());
            }
            self.base_topology = None;
        }
        self.last_selection = Some(next_key);
        self.last_pins = next_pins;
        (b.stage_order, b.prefill_options.dag_order) = program.orders;
        b.prefill_chain = program.chain;
        ACTIVE.set(Binding {
            weights: trial.weights,
            capture: false,
            sample0: true,
            selective,
            retained_topology: if selective { self.base_topology.clone() } else { None },
            orders,
            code,
            #[cfg(test)]
            test_pins: BTreeMap::new(),
            trace: Trace::default(),
        });
        Ok(())
    }
}

pub(super) fn code_pool_pages(b: &DirectStageBackend) -> Result<(usize, usize), String> {
    let guard = b.shared.lock().map_err(|_| "stage session poisoned")?;
    let live = guard.as_ref().ok_or("stage session closed")?;
    Ok((
        live.session.free_command_pages(),
        live.session.total_command_pages(),
    ))
}

pub(super) fn stats(b: &DirectStageBackend) -> [ProgramCacheStats; 5] {
    [
        b.prefill_cache.stats(),
        b.decode_cache.stats(),
        b.wide_moe_cache.stats(),
        b.mtp_cache.stats(),
        b.decode_packed_cache.stats(),
    ]
}

#[cfg(test)]
mod non_movable_tests {
    use super::*;
    use g2cf_exec::arena::Arena;
    use g2cf_exec::packets::dag::EdmaTransfer;
    use g2cf_exec::tpc::Element;

    #[test]
    fn non_movable_dag_records_graph_and_node_counts_without_reordering() {
        ACTIVE.set(Binding {
            capture: true,
            sample0: true,
            ..Binding::default()
        });
        let a = Arena::hbm(0x1001_6000_8000_0000, 4096).unwrap().backing().subspan(0, 128).unwrap();
        let b = Arena::hbm(0x1001_6000_8000_1000, 4096).unwrap().backing().subspan(0, 128).unwrap();
        let nodes = vec![
            Node {
                op: Operation::Edma(EdmaTransfer::linear(a, b, 128, Element::Bf16).unwrap()),
                after: vec![],
            },
            Node {
                op: Operation::Edma(EdmaTransfer::linear(b, a, 128, Element::Bf16).unwrap()),
                after: vec![0],
            },
        ];
        let issued = issue(nodes).unwrap();
        assert_eq!(issued.len(), 2);
        let tr = finish_sample0();
        assert_eq!(tr.graphs, 1);
        assert_eq!(tr.nodes, 2);
        assert_eq!(tr.moved, 0);
        assert!(tr.catalog.is_empty());
        assert!(!tr.signature(1, 1).is_empty());
    }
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

#[cfg(test)]
mod text_size_tests {
    use super::check_text_size;

    #[test]
    fn text_size_check_reports_exact_bytes_and_overage() {
        assert_eq!(check_text_size("k.o", 64), Ok(()));
        assert_eq!(check_text_size("k.o", 65504), Ok(()));
        let empty = check_text_size("k.o", 0).unwrap_err();
        assert!(empty.contains("empty"), "{empty}");
        let exact_cap = check_text_size("k.o", 65536).unwrap_err();
        assert!(exact_cap.contains("65536 bytes") && exact_cap.contains("trim at least 32 B"), "{exact_cap}");
        let over = check_text_size("k.o", 66432).unwrap_err();
        assert!(over.contains("66432 bytes") && over.contains("896 bytes over"), "{over}");
    }

    #[test]
    fn changed_kernel_set_and_signature_preserve_selective_reuse_invariants() {
        use super::*;

        let mut prev = BTreeMap::new();
        let mut next = BTreeMap::new();
        prev.insert("a.o".to_owned(), [1u8; 48]);
        prev.insert("b.o".to_owned(), [2u8; 48]);
        next.insert("b.o".to_owned(), [2u8; 48]);
        next.insert("c.o".to_owned(), [3u8; 48]);
        let diff = changed_kernel_set(&prev, &next);
        assert_eq!(diff, BTreeSet::from(["a.o".to_owned(), "c.o".to_owned()]));
        assert!(kernels_intersect(None, &diff), "unknown kernel map must fail closed");
        assert!(!kernels_intersect(Some(&BTreeMap::from([("b.o".to_owned(), 4)])), &diff));
        assert!(kernels_intersect(Some(&BTreeMap::from([("a.o".to_owned(), 1)])), &diff));

        // Signature from a selective reuse with retained topology matches a fresh compile bit-for-bit.
        let mut fresh = Trace {
            nodes: 120,
            graphs: 12,
            moved: 0,
            binds: 4,
            encoded: b"topo-bytes".to_vec(),
            ..Trace::default()
        };
        fresh.targets.insert("a.o".into(), (4, [9u8; 48]));
        let sig_fresh = fresh.signature(1024, 1);

        let mut reused = Trace {
            nodes: 120,
            graphs: 12,
            moved: 0,
            binds: 4,
            selective: true,
            encoded: b"topo-bytes".to_vec(),
            ..Trace::default()
        };
        reused.targets.insert("a.o".into(), (4, [9u8; 48]));
        assert_eq!(reused.signature(1024, 1), sig_fresh);
        // Changing pin or omitting replacement produces a distinct signature.
        reused.targets.insert("a.o".into(), (4, [8u8; 48]));
        assert_ne!(reused.signature(1024, 1), sig_fresh);
        reused.targets.clear();
        assert_ne!(reused.signature(1024, 1), sig_fresh);
    }

    #[test]
    fn a_cache_entry_counts_once_across_ahead_compile_hit_and_recheck() {
        use super::*;
        use crate::engine::nemochonk::cards::decode_cache::ExpertClass;
        let key = CacheKey::Prefill(PrefillProgramKey {
            full_only: false,
            lane: 0,
            sub_rows: 1024,
            border_row_offset: 0,
            ctx_bucket: 32_768,
            state_parity: 0,
            conv_slot_in: 0,
            want_all_hidden: false,
            want_last_row_head: false,
            expert_class: ExpertClass::Reading,
        });
        ACTIVE.set(Binding { capture: true, sample0: true, ..Binding::default() });
        let ((), kernels) = record_kernels(|| {
            assert!(bound_kernel("changed.o").is_none());
            note_reused_kernels(["changed.o", "stock.o", "stock.o"]);
        });
        assert_eq!(kernels, BTreeMap::from([("changed.o".into(), 2), ("stock.o".into(), 2)]));
        ACTIVE.with_borrow(|b| assert!(b.trace.seen.is_empty(), "a build attempt only records its entry"));
        let pin = |file: &str| (file == "changed.o").then_some([9; 48]);
        let mut expected = Trace::default();
        expected.credit_cached(key, &kernels, true, pin);
        let mut actual = Trace::default();
        for _ in 0..4 {
            actual.credit_cached(key, &kernels, true, pin);
        }
        assert_eq!(actual.seen, kernels);
        assert_eq!(actual.targets, BTreeMap::from([("changed.o".into(), (2, [9; 48]))]));
        assert_eq!(actual.binds, 2);
        assert_eq!(actual.signature(1024, 32_768), expected.signature(1024, 32_768));

        // Separate cache entries with the same kernels still count separately.
        let decode = CacheKey::Decode(DecodeProgramKey {
            lane: 0,
            sub_rows: 1024,
            border_row_offset: 0,
            ctx_bucket: 32_768,
            want_all_logits: false,
            expert_class: ExpertClass::Reading,
        });
        actual.credit_cached(decode, &kernels, true, pin);
        assert_eq!(actual.binds, 4);
        assert_ne!(actual.signature(1024, 32_768), expected.signature(1024, 32_768));

        note_cached_kernels(key, &kernels);
        let first = finish_sample0();
        assert_eq!(first.seen, kernels);
        note_cached_kernels(decode, &kernels);
        assert_eq!(finish_sample0().seen, first.seen);
    }
}
