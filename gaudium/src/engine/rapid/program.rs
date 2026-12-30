//! A candidate program in place of the served one, and the record of what ran.
//!
//! Per-round executable selection. The normal binder still owns addresses,
//! reuse edges, launch contracts, H6 verification and command pages.
use super::group::{self, Kind};
use super::plan::{self, Kernel, Trial, Weights, Work};
use super::*;
use crate::engine::nemochonk::cards::prefill_cache::PrefillDagOrder;
use std::cell::RefCell;
use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct Code {
    pub(crate) elf: Arc<[u8]>,
    pub(crate) handle: StagedKernel,
    pub(crate) pin: [u8; 48],
}

#[derive(Default)]
struct Binding {
    weights: Weights,
    orders: Option<Arc<plan::Orders>>,
    capture: bool,
    code: BTreeMap<String, Code>,
    trace: Trace,
}

#[derive(Default, Clone)]
pub(super) struct Trace {
    pub(super) nodes: usize,
    pub(super) catalog: BTreeMap<String, (usize, String)>,
    pub(super) hits: BTreeSet<String>,
    pub(super) moved: usize,
    pub(super) binds: usize,
    pub(super) seen: BTreeMap<String, usize>,
    pub(super) targets: BTreeMap<String, (usize, [u8; 48])>,
    pub(super) graphs: usize,
    encoded: Vec<u8>,
}

impl Trace {
    pub(super) fn signature(&self, tile: usize, depth: usize) -> String {
        let mut input = tile.to_le_bytes().to_vec();
        input.extend_from_slice(&depth.to_le_bytes());
        input.extend_from_slice(&self.encoded);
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
}

pub(super) fn capture() {
    ACTIVE.with_borrow_mut(|b| b.capture = true);
}

pub(super) fn trace() -> Trace {
    ACTIVE.with_borrow(|b| b.trace.clone())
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
    ACTIVE.with_borrow_mut(|b| {
        if b.capture {
            *b.trace.seen.entry(file.to_owned()).or_default() += 1;
        }
        let code = b.code.get(file)?;
        b.trace
            .targets
            .entry(file.into())
            .or_insert((0, code.pin))
            .0 += 1;
        b.trace.encoded.extend_from_slice(file.as_bytes());
        b.trace.binds += 1;
        b.trace.encoded.extend_from_slice(&code.pin);
        Some(code.clone())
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
        // Transfers, exchanges, paired reductions and compact trains stay in their native order. Only the
        // signature records them. The catalog and the counters cover what Rapid can reorder.
        if !kinds.iter().all(|(kind, _)| kind.movable()) {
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
    schedules: BTreeMap<String, Arc<plan::Orders>>,
    schedule_bytes: usize,
    staged: BTreeMap<(String, [u8; 48]), Code>,
    /// What this stage opened with, before the first candidate changed it.
    engine: Option<group::Resolved<(StageOrder, PrefillDagOrder)>>,
}

impl Pool {
    // TODO(rusty-bends-overhaul): orders are immutable, content-addressed and subject to one total host budget.
    pub(super) fn load_orders(&mut self, dir: &Path, hash: &str) -> Result<(), String> {
        if self.schedules.contains_key(hash) {
            return Ok(());
        }
        let raw = super::text(&dir.join(format!("{hash}.order")), 4 << 20)?;
        if hex(&g2cf_proto::crypto::sha384(raw.as_bytes())) != hash {
            return Err("schedule pin mismatch".into());
        }
        let size = self
            .schedule_bytes
            .checked_add(raw.len())
            .ok_or("schedule size overflow")?;
        if size > 32 << 20 {
            return Err("session exceeds 32 MiB of external orders".into());
        }
        self.schedules
            .insert(hash.into(), Arc::new(plan::orders(&raw)?));
        self.schedule_bytes = size;
        Ok(())
    }

    /// The graphs a trial's orders name. With `inside`, only those the control met in the
    /// windows: the others cannot occur in a replay of the windows.
    pub(super) fn coverage(&self, trial: &Trial, inside: Option<&BTreeSet<String>>) -> usize {
        trial.orders.as_ref().map_or(0, |hash| {
            self.schedules[hash]
                .keys()
                .filter(|graph| inside.map_or(true, |met| met.contains(*graph)))
                .count()
        })
    }

    // TODO(rusty-bends-overhaul): only a bounded, independently pinned text with the original argument contract can enter the pool.
    pub(super) fn check(&mut self, dir: &Path, k: &Kernel) -> Result<(), String> {
        let key = (k.file.clone(), k.pin);
        if self.images.contains_key(&key) {
            return Ok(());
        }
        if self.images.len() >= plan::MAX_VARIANTS {
            return Err("kernel pool full. End the session and start a new one".into());
        }
        let path = dir.join(format!("{}.o", hex(&k.pin)));
        let raw = super::read_limit(&path, 2 << 20)?;
        let text = Object::elf(&raw, ".text").map_err(|e| e.to_string())?;
        if text.text().is_empty() || text.text().len() >= 65536 {
            return Err(format!(
                "{} text must be nonempty and smaller than 64 KiB",
                k.file
            ));
        }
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
        self.images.insert(key, raw.into());
        Ok(())
    }

    // TODO(rusty-bends-overhaul): a new pin gets its own SDK-verified code window, with no live program or DMA to replace.
    fn stage(&mut self, live: &mut LiveCardSession, k: &Kernel) -> Result<Code, String> {
        let key = (k.file.clone(), k.pin);
        if let Some(code) = self.staged.get(&key) {
            return Ok(code.clone());
        }
        let elf = self
            .images
            .get(&key)
            .ok_or("unchecked TPC variant")?
            .clone();
        let text = Object::elf(&elf, ".text").map_err(|e| e.to_string())?;
        let contract = spec(k).ok_or("kernel was absent in the control")?;
        let auth = contract.authenticate(text).map_err(|e| e.to_string())?;
        let handle = live
            .session
            .stage_kernel(&auth)
            .map_err(|e| e.to_string())?;
        let code = Code {
            elf,
            handle,
            pin: k.pin,
        };
        self.staged.insert(key, code.clone());
        Ok(code)
    }

    // TODO(rusty-bends-overhaul): no old prepared command or outstanding SRAM user survives a change of launch target or graph.
    pub(super) fn select(
        &mut self,
        b: &mut DirectStageBackend,
        trial: &Trial,
    ) -> Result<(), String> {
        let mut guard = b.shared.lock().map_err(|_| "stage session poisoned")?;
        let live = guard.as_mut().ok_or("stage session closed")?;
        if !live.sram_guard.is_idle() {
            return Err("cannot switch a busy stage".into());
        }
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
        let mut code = BTreeMap::new();
        // A stage need not have the same layers as its neighbours. Coverage
        // is the union of actual binds, checked before taking warm samples.
        for k in &trial.kernels {
            if spec(k).is_some() {
                code.insert(k.file.clone(), self.stage(live, k)?);
            }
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
        (b.stage_order, b.prefill_options.dag_order) = program.orders;
        b.prefill_chain = program.chain;
        ACTIVE.set(Binding {
            weights: trial.weights,
            capture: false,
            orders: trial.orders.as_ref().map(|key| self.schedules[key].clone()),
            code,
            trace: Trace::default(),
        });
        Ok(())
    }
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
