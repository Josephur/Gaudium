//! The routed-expert slot cache of a MoE trunk (`--moe-cache-mb`): the routed form with fewer
//! experts on the card than the model has, and the rest in host memory.
//!
//! What a spilled layer is on this card:
//! - **Slots.** Its stacked expert tensors (`L<l>_EW12`, `L<l>_EW3`) hold `S` experts instead of
//!   all `E`. The verified plan (`verified/moe_slots.bend`, `ms_plan`) says how many layers
//!   spill and how many slots each keeps: the cap is spread evenly over as many layers as the
//!   host memory can hold whole, and a layer never keeps fewer slots than one gate can need.
//! - **The table.** `L<l>_ESLOT` (i32 `{E}`) names the slot of every expert, `-1` for none. Only
//!   the host writes it, and only through the slot book ([`crate::moe_cache::LayerBook`]), whose
//!   every transition is the verified slot lifecycle.
//! - **The gate.** Every decode-step pass of the layer runs `gaudium_moe_slot_gate` between the
//!   router and the expert-select node (`engine/moe.rs`): it turns the router's expert ids into
//!   slot indices through the table. When an id has no slot it writes "waiting" and the ids into
//!   the layer's gate block (`L<l>_EGATE`) and polls the table until the host has served it. A
//!   step stays one recipe, launched ahead as before, and a layer whose experts are all in slots
//!   costs the gate's few loads.
//! - **Failure.** A gate waits until it is served or released; it never gives up on its own,
//!   so a pass never reads a slot the host may still be filling. When the thread fails (a copy
//!   error, a gate state it does not expect) it stops filling, marks the cache failed, and only
//!   then releases every gate; the engine hands on no token from then on, ends the request with
//!   the error and refuses later requests (the model must be reloaded).
//! - **The service thread** ([`SlotRt`]) reads every gate block in one copy, in a loop. For a
//!   waiting gate it takes a slot for each missing expert (a free one, else the least recently
//!   routed one the gate does not need), unbinds the evicted expert in the table, copies the new
//!   one from host memory into the slot, waits for the copies, and names it in the table; the
//!   gate then sees every id in a slot and goes on. A slot is taken while the device is parked at
//!   that layer's gate: the launches before it have completed (one compute stream, in order),
//!   the launches after it have not started, and the parked pass reads the layer's slots only
//!   after its gate, at the slots the table then names. That is the `quiet` premise of the
//!   verified `slot_take`.
//! - **The prefill** (`engine/moe_rt.rs`) of a spilled layer reads the tile's routing after the
//!   layer recipe, copies the experts in no slot into a staging tensor (`MS_EW12`, `MS_EW3`, one
//!   layer's worth), writes slot and staging indices over the tile's ids and runs the layer's
//!   experts on both (`ms_stage_sid`). It changes no slot.
//! - **Packed slots** (`--moe-cache-tier packed-slots`, `engine/moe_pack.rs`): the same slots,
//!   store and staging with FP8 codes instead of BF16 (half the bytes per part); every expert's
//!   scales and one expanded layer stay on the card, and a pass expands the codes it reads.
//!
//! Where an expert's weights are read from never changes what is computed: the experts' bytes
//! are the load's own (for packed slots, up to the sign of a zero weight: see `moe_pack.rs`),
//! and the expert-select node gets the same rows, weights and order.
//!
//! What stays out of the verified core and why: the copies, streams and the thread (I/O), the
//! order "data, sync, then table entry" (stream semantics), and the parked-gate argument above
//! (device ordering). Their tests are the card runs and the book's tests.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::hostmem::AnonMap;
use crate::model_spec::{ModelSpec, MoeSlots};
use crate::moe_cache::LayerBook;
use crate::synapse::device::{HpuDevice, PinnedBuf};
use crate::synapse::ffi::{syn_check, SynDeviceId, SynDmaDir, SynStreamHandle, SynapseApi};
use crate::verified::{
    mp_mat_bf16, ms_alloc_ok, ms_device_bytes, ms_gate_ids, ms_host_bytes, ms_need, ms_part_off, ms_part_room, msp_off, msp_room,
    ms_place, ms_plan, ms_spill_layers, ms_spill_slots, MsEntry, MsPlan,
};

/// Address of part `j` of `each` bytes in a buffer of `x` parts at `base` (`ms_part_off`), refused
/// when the buffer has no part `j` (`ms_part_room`): a slot of a stacked tensor, a staged expert,
/// a layer of the host store or an expert in its layer.
fn part_at(base: u64, j: u64, x: u64, each: u64) -> Result<u64, String> {
    if !ms_part_room(j, x) {
        return Err(format!("moe cache: part {j} of a buffer of {x}"));
    }
    ms_part_off(j, each)
        .and_then(|o| base.checked_add(o))
        .ok_or_else(|| format!("moe cache: part {j} of {each} bytes overflows"))
}

/// Address of part `t` of `rows` rows of `width` bytes in the buffer at `base`, which the load
/// sized for `parts` parts of `tile` rows.
pub(crate) fn super_part(base: u64, t: u64, parts: u64, rows: u64, tile: u64, width: u64) -> Result<u64, String> {
    if !msp_room(t, parts, rows, tile) {
        return Err(format!("super-tile prefill: no room for part {t} of {rows} rows in {parts} parts of {tile}"));
    }
    msp_off(t, rows, width)
        .and_then(|o| base.checked_add(o))
        .ok_or_else(|| format!("super-tile prefill: part {t} of {rows} x {width} bytes overflows"))
}

/// Address of spilled layer `li`'s prefill table (`ne` i32) of the super-tile's `n` tables at `ptab`.
pub(crate) fn prefill_table_at(ptab: u64, li: u64, n: u64, ne: u64) -> Result<u64, String> {
    super_part(ptab, li, n, 1, 1, ne * 4)
}

/// Address of an expert's `EW3` half inside its record of `e12 + e3` bytes at `rec` (host store):
/// the record is three parts of `e3` bytes (`EW12` holds the gate and the up rows, twice the down
/// rows' bytes), `EW3` the third.
fn ew3_at(rec: u64, e12: u64, e3: u64) -> Result<u64, String> {
    if Some(e12) != e3.checked_mul(2) {
        return Err(format!("moe cache: an expert's EW12 of {e12} bytes is not twice its EW3 of {e3}"));
    }
    part_at(rec, 2, 3, e3)
}

/// Offset of expert `e` of spilled layer `li` (of `ls`) in the host store of `ne` experts of
/// `stride` bytes per layer and expert.
fn store_off(li: u64, ls: u64, e: u64, ne: u64, stride: u64) -> Result<u64, String> {
    let layer = ne
        .checked_mul(stride)
        .ok_or("moe cache: host store layer size overflows")?;
    part_at(part_at(0, li, ls, layer)?, e, ne, stride)
}

/// `ctl[0]` value that lets every waiting gate go (`kernels/tpc/moe_slot_gate_gaudi2.c`).
pub const GATE_RELEASE: i32 = 0x7FFF_FFFF;
/// Gate states in lane 0 of a gate block.
const GATE_WAITING: i32 = 1;
const GATE_GAVE_UP: i32 = -1;
const GATE_RELEASED: i32 = -2;

/// Bytes of one expert in each stacked tensor: `EW12` (gate and up rows) and `EW3` (down).
pub fn expert_bytes(spec: &ModelSpec) -> (u64, u64) {
    let (h, f) = (spec.hidden, spec.moe_intermediate);
    (
        mp_mat_bf16(h, f.saturating_mul(2)).unwrap_or(u64::MAX),
        mp_mat_bf16(f, h).unwrap_or(u64::MAX),
    )
}

fn plan_kept(n: u64, ne: u64, eb: u64, budget: u64, host: u64, need: u64) -> bool {
    !matches!(ms_plan(n, ne, eb, budget, host, need), None | Some(MsPlan::MsRefused))
}

/// A host memory budget for a message (`u64::MAX`: no cap).
fn host_text(host: u64) -> String {
    if host == u64::MAX {
        "unlimited host memory".to_string()
    } else {
        format!("{:.2} GiB of host memory", host as f64 / (1u64 << 30) as f64)
    }
}

/// What would make a refused cap work (reported only): the smallest cap the given host memory
/// allows, and the host memory the given cap needs, both asked of the verified `ms_plan`.
fn refusal_hint(n: u64, ne: u64, eb: u64, budget: u64, host: u64, need: u64) -> String {
    const MIB: u64 = 1 << 20;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let all = n.saturating_mul(ne).saturating_mul(eb);
    let host_txt = host_text(host);
    // the smallest cap in whole MiB that this host memory admits: a cap that holds every
    // expert is always admitted (nothing spills), so bisect between the refused cap and that
    // one, keeping only caps the plan admits
    let at = |mib: u64| mib.saturating_mul(MIB);
    let (mut lo, mut hi) = (budget / MIB, all.div_ceil(MIB));
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if plan_kept(n, ne, eb, at(mid), host, need) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let cap = format!(
        "With {host_txt} the smallest cap is {:.2} GiB (--moe-cache-mb {hi}).",
        gib(at(hi))
    );
    // the host memory this cap needs, in whole spilled layers
    let layer = ne.saturating_mul(eb);
    let mem = match (1..=n).find(|&ls| plan_kept(n, ne, eb, budget, ls.saturating_mul(layer), need)) {
        Some(ls) => format!(
            " This cap needs {:.2} GiB of host memory ({ls} spilled layers, --moe-cache-host-mb {}).",
            gib(ls.saturating_mul(layer)),
            ls.saturating_mul(layer).div_ceil(MIB)
        ),
        None => " No host memory makes this cap work: even with every layer spilled, the slots one pass needs and the prefill's staging do not fit it.".to_string(),
    };
    cap + &mem
}

/// The plan of a load: the verified `ms_plan` and the sizes it was made from.
#[derive(Debug, Clone, Copy)]
pub struct SlotPlan {
    pub plan: MsPlan,
    pub n_layers: u64,
    pub n_experts: u64,
    pub e12: u64,
    pub e3: u64,
    pub need: u64,
    pub rows: u64,
}

impl SlotPlan {
    /// The plan for a cap of `budget` bytes on the routed expert tensors, `host` bytes of host
    /// memory for spilled experts, and steps of at most `rows` rows per pass.
    pub fn new(spec: &ModelSpec, budget: u64, host: u64, rows: u64) -> Result<Self, String> {
        Self::sized(spec, expert_bytes(spec), budget, host, rows)
    }

    /// [`Self::new`] for experts kept as two parts of `(e12, e3)` bytes each (BF16 matrices, or
    /// the packed tier's codes).
    pub fn sized(spec: &ModelSpec, (e12, e3): (u64, u64), budget: u64, host: u64, rows: u64) -> Result<Self, String> {
        let (n, ne) = (spec.n_layers, spec.n_experts);
        let need = ms_need(spec.experts_per_tok, rows.max(1))
            .ok_or("moe cache: experts per pass overflow")?;
        let plan = ms_plan(n, ne, e12 + e3, budget, host, need)
            .ok_or("moe cache: the expert sizes overflow")?;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        if plan == MsPlan::MsRefused {
            return Err(format!(
                "--moe-cache-mb: {:.2} GiB of routed experts cannot be held in {:.2} GiB of HBM with {} for the rest (each spilled layer keeps all {ne} experts in host memory, {:.2} GiB, and at least {} slots, one pass's experts). {}",
                gib(n * ne * (e12 + e3)),
                gib(budget),
                host_text(host),
                gib(ne * (e12 + e3)),
                need.min(ne),
                refusal_hint(n, ne, e12 + e3, budget, host, need)
            ));
        }
        if ms_gate_ids(need).is_none() {
            return Err("moe cache: the gate block of one pass overflows".into());
        }
        // the layout the graphs will allocate, whichever layers spill: within what the plan
        // counts (`ms_alloc_fits_budget`, `ms_alloc_short_in_store`)
        let (sum, short) = slot_totals(plan, n, ne)?;
        if !ms_alloc_ok(sum, short, plan, n, ne) {
            return Err(format!(
                "moe cache: the layers' slots ({sum} slots, {short} spilled layers) are outside the plan {plan:?}"
            ));
        }
        Ok(Self {
            plan,
            n_layers: n,
            n_experts: ne,
            e12,
            e3,
            need,
            rows: rows.max(1),
        })
    }

    /// Layers the host store holds (`ms_spill_layers`): what its offsets are bounded by.
    pub fn store_layers(&self) -> u64 {
        ms_spill_layers(self.plan)
    }

    /// The model-spec form of the plan; `gate_ids` holds one pass's ids, in whole vectors.
    pub fn moe_slots(&self) -> MoeSlots {
        MoeSlots {
            plan: self.plan,
            gate_ids: ms_gate_ids(self.need).expect("checked in SlotPlan::new"),
            rows: self.rows,
            ..MoeSlots::default()
        }
    }

    /// Trunk layers that keep only part of their experts on the card.
    pub fn spilled_layers(&self) -> Vec<usize> {
        let ms = self.moe_slots();
        (0..self.n_layers)
            .filter(|&l| ms.layer_slots(l, self.n_layers, self.n_experts) < self.n_experts)
            .map(|l| l as usize)
            .collect()
    }

    pub fn device_bytes(&self) -> u64 {
        ms_device_bytes(self.n_layers, self.n_experts, self.e12 + self.e3, self.plan).unwrap_or(0)
    }

    pub fn host_bytes(&self) -> u64 {
        ms_host_bytes(self.n_experts, self.e12 + self.e3, self.plan).unwrap_or(0)
    }
}

/// Raw handles the service thread copies with (the device, its own streams, pinned buffers).
struct ThreadIo {
    api: Arc<SynapseApi>,
    d2h: SynStreamHandle,
    h2d: SynStreamHandle,
    dev_undrained: Arc<AtomicBool>,
    poll: *mut u8,
    poll_bytes: usize,
    one: *mut u8,
    table_buf: *mut u8,
    table_cap: usize,
}

// SAFETY: the handles and pinned buffers are used by the service thread alone while it runs;
// `SlotRt` keeps the buffers, the host store and the device alive until the thread is joined.
unsafe impl Send for ThreadIo {}

impl ThreadIo {
    fn copy(&self, stream: SynStreamHandle, src: u64, bytes: u64, dst: u64, dir: SynDmaDir) -> Result<(), String> {
        // SAFETY: the caller passes device addresses of this load and host memory mapped for
        // the device that outlives the copy (the stream is synchronized before it is reused).
        syn_check("synMemCopyAsync(moe slots)", unsafe {
            (self.api.syn_mem_copy_async)(stream, src, bytes, dst, dir as u32)
        })
        .map_err(|e| e.to_string())
    }

    fn sync(&self, stream: SynStreamHandle) -> Result<(), String> {
        // SAFETY: a stream of this device, alive until the device is dropped after the join.
        let res = syn_check("synStreamSynchronize(moe slots)", unsafe {
            (self.api.syn_stream_synchronize)(stream)
        });
        if res.is_err() {
            self.dev_undrained.store(true, Ordering::Release);
        }
        res.map_err(|e| e.to_string())
    }
}

/// Device addresses of one spilled layer.
#[derive(Debug, Clone, Copy)]
struct LayerAddr {
    ew12: u64,
    ew3: u64,
    table: u64,
}

/// Host copies of every expert of the spilled layers, mapped for the device: layer `i`'s expert
/// `e` is `e12` bytes of `EW12` at `(i * E + e) * (e12 + e3)`, then `e3` bytes of `EW3`.
struct HostExperts {
    map: Option<AnonMap>,
    mapped: Vec<(*const u8, u64)>,
    api: Arc<SynapseApi>,
    dev_id: SynDeviceId,
    dev_open: Arc<AtomicBool>,
    dev_undrained: Arc<AtomicBool>,
    leaked: bool,
}

impl HostExperts {
    fn as_ptr(&self) -> *const u8 {
        self.map
            .as_ref()
            .map_or_else(|| std::ptr::NonNull::<u8>::dangling().as_ptr(), AnonMap::as_ptr)
    }

    fn as_mut_slice(&mut self) -> Result<&mut [u8], String> {
        self.map.as_mut().map(AnonMap::as_mut_slice).ok_or_else(|| {
            "moe cache: host expert store is unavailable after an unconfirmed drain".into()
        })
    }

    fn leak_for_device_teardown(&mut self) {
        self.leaked = true;
        if let Some(m) = self.map.take() {
            // Keep the virtual mapping live until context teardown rather than unmapping host
            // memory while an unconfirmed DMA may still read it.
            std::mem::forget(m);
        }
    }

    /// `stride`: bytes of one expert (both of its slices); a copy reads one expert, and a copy
    /// must lie inside one mapping, so every piece holds whole experts. `cache`: the server's
    /// host-RAM prefix store, which gives way to the expert store ([`store_leave`]).
    fn new(
        dev: &HpuDevice,
        bytes: u64,
        stride: u64,
        cache: Option<&crate::cache_ram::SharedCache>,
    ) -> Result<Self, String> {
        let mut leave = store_leave(cache, AnonMap::mapped_len(bytes))?;
        let map = AnonMap::new(bytes, &mut leave)?;
        // Pinned before it is touched, in pieces of about 1 GiB (pinning touched memory can stall
        // on page migration on this kind of host).
        let piece = stride.max(1) * ((1u64 << 30) / stride.max(1)).max(1);
        let len = map.len() as u64;
        let extents: Vec<u64> = (0..len.div_ceil(piece))
            .map(|i| piece.min(len - i * piece))
            .collect();
        // SAFETY: `map` is live host memory of exactly `len` bytes, unmapped in `Drop` before
        // it is released.
        let mapped = unsafe { dev.host_map_extents(map.as_ptr(), &extents, "the MoE expert store") }
            .map_err(|e| format!("map the MoE expert store for the device: {e}"))?;
        Ok(Self {
            map: Some(map),
            mapped,
            api: Arc::clone(dev.api()),
            dev_id: dev.device_id(),
            dev_open: dev.open_flag(),
            dev_undrained: dev.undrained_flag(),
            leaked: false,
        })
    }
}

/// Host memory for the expert store (`need` bytes), asked for at load against what the host has
/// available now. The rule between the two host stores of a model: the expert store is part of
/// the model, the host-RAM prefix store (`--cache-ram`) only saves prefill work, so the prefix
/// store gives way. When the host is short, its entries used least recently leave and their
/// memory goes back to the system until the expert store fits (`HostCache::admit_beside`); what
/// does not fit even with every entry gone refuses the load with the numbers, and no entry
/// leaves for it. The prefix store never makes the expert store give way: a save asks the host
/// for what is left beside it, and is not made when that is short.
// TODO(rusty-bends-overhaul): the expert store takes room from the prefix store, never the reverse.
pub(crate) fn store_leave(
    cache: Option<&crate::cache_ram::SharedCache>,
    need: u64,
) -> Result<crate::hostmem::Admitted, String> {
    const WHAT: &str = "the MoE expert store";
    match cache {
        Some(c) => c.admit_beside(WHAT, need),
        None => crate::hostmem::HostMemory::read().admit(WHAT, need),
    }
}

impl Drop for HostExperts {
    fn drop(&mut self) {
        if self.leaked || self.dev_undrained.load(Ordering::Acquire) {
            if let Some(m) = self.map.take() {
                std::mem::forget(m);
            }
            return;
        }
        if self.dev_open.load(Ordering::Acquire) {
            for &(p, _) in &self.mapped {
                // SAFETY: mapped in `new`; `SlotRt` joined its thread and confirmed streams drained
                // before `HostExperts` drops.
                unsafe {
                    (self.api.syn_host_unmap)(self.dev_id, p as *const std::ffi::c_void);
                }
            }
        }
    }
}

/// Counters of the cache (reported only).
#[derive(Debug, Default)]
pub struct SlotStats {
    pub waits: AtomicU64,
    pub fills: AtomicU64,
    pub serve_us: AtomicU64,
    pub polls: AtomicU64,
    pub staged: AtomicU64,
    pub stage_us: AtomicU64,
}

struct Shared {
    books: Mutex<Vec<LayerBook>>,
    /// Set once the thread has failed (before it releases the gates): no slot is filled after
    /// it, and the engine drops every token from then on and refuses further requests.
    failed: Arc<AtomicBool>,
    stop: AtomicBool,
    /// A request is running: poll without pause.
    busy: AtomicBool,
    fatal: Mutex<Option<String>>,
    stats: SlotStats,
}

/// The slot cache of a loaded engine: host store, slot books, service thread.
pub struct SlotRt {
    plan: SlotPlan,
    layers: Vec<usize>,
    addr: Vec<LayerAddr>,
    stage_ew12: u64,
    stage_ew3: u64,
    ctl: u64,
    shared: Arc<Shared>,
    last_report: Mutex<[u64; 5]>,
    thread: Option<JoinHandle<()>>,
    /// Main-thread pinned buffers: the tile's routing (read back and written over) and the
    /// release word.
    rid_buf: PinnedBuf,
    ctl_buf: PinnedBuf,
    // the thread's pinned buffers (must outlive it)
    _poll_buf: PinnedBuf,
    _one_buf: PinnedBuf,
    _table_buf: PinnedBuf,
    host: HostExperts,
    h2d: SynStreamHandle,
    d2h: SynStreamHandle,
    dev_undrained: Arc<AtomicBool>,
    api: Arc<SynapseApi>,
}

// SAFETY: the raw stream handles are used by the thread that owns the engine and by the service
// thread, never by both on the same stream.
unsafe impl Send for SlotRt {}

/// Addresses the runtime needs from the load.
pub struct SlotAddrs<'a> {
    pub weights: &'a std::collections::BTreeMap<String, u64>,
    /// Start of the gate blocks of the spilled layers, one after the other.
    pub gate_region: u64,
}

impl SlotRt {
    /// Bytes of the gate blocks of every spilled layer (one region, read in one copy).
    pub fn gate_region_bytes(spec: &ModelSpec, n_spilled: usize) -> u64 {
        crate::engine::moe::gate_block_elems(spec) * 4 * n_spilled as u64
    }

    /// Fills the host store from `full` (the full stacked tensor of a spilled layer's key
    /// `EW12` / `EW3`, or the codes `EQ12` / `EQ3` of packed slots; all `E` experts) and returns the bytes of the first `S` experts, which go
    /// into the slots. Called once per spilled layer and key during the load, before
    /// [`Self::start`].
    pub fn take_stacked<'b>(&mut self, layer: usize, key: &str, full: &'b [u8]) -> Result<&'b [u8], String> {
        let li = self
            .layers
            .iter()
            .position(|&l| l == layer)
            .ok_or_else(|| format!("moe cache: layer {layer} is not spilled"))?;
        let (ne, e12, e3) = (self.plan.n_experts, self.plan.e12, self.plan.e3);
        let (each, ew3) = match key {
            "EW12" | "EQ12" => (e12, false),
            "EW3" | "EQ3" => (e3, true),
            _ => return Err(format!("moe cache: no stacked tensor '{key}'")),
        };
        if full.len() as u64 != ne * each {
            return Err(format!(
                "moe cache: layer {layer} {key} holds {} bytes, {} experts of {each} expected",
                full.len(),
                ne
            ));
        }
        let ls = self.plan.store_layers();
        let dst = self.host.as_mut_slice()?;
        let stride = e12 + e3;
        for e in 0..ne {
            let rec = store_off(li as u64, ls, e, ne, stride)?;
            let at = if ew3 { ew3_at(rec, e12, e3)? } else { rec } as usize;
            dst[at..at + each as usize]
                .copy_from_slice(&full[(e * each) as usize..((e + 1) * each) as usize]);
        }
        let s = self.books_len_slots();
        Ok(&full[..(s * each) as usize])
    }

    fn books_len_slots(&self) -> u64 {
        self.plan
            .moe_slots()
            .spill(self.plan.n_experts)
            .map_or(self.plan.n_experts, |(s, _)| s)
    }

    /// The initial device table of spilled layer `layer` (experts `0..S` in slots `0..S`).
    pub fn initial_table(&self, layer: usize) -> Option<Vec<u8>> {
        let li = self.layers.iter().position(|&l| l == layer)?;
        let books = self.shared.books.lock().ok()?;
        Some(books[li].table().iter().flat_map(|v| v.to_le_bytes()).collect())
    }

    /// Makes the runtime of a load whose plan spills: the host store and the books. The service
    /// thread starts in [`Self::start`], once the device addresses are known.
    pub fn new(
        dev: &mut HpuDevice,
        spec: &ModelSpec,
        plan: SlotPlan,
        max_tile: u64,
        cache: Option<&crate::cache_ram::SharedCache>,
    ) -> Result<Self, String> {
        let layers = plan.spilled_layers();
        let (s, _) = plan
            .moe_slots()
            .spill(plan.n_experts)
            .ok_or("moe cache: the plan spills nothing")?;
        let host = HostExperts::new(dev, plan.host_bytes(), plan.e12 + plan.e3, cache)?;
        let books = layers
            .iter()
            .map(|_| LayerBook::new(plan.n_experts as usize, s as usize))
            .collect();
        let blk = crate::engine::moe::gate_block_elems(spec) as usize * 4;
        let poll_bytes = blk * layers.len();
        let pin = |dev: &HpuDevice, b: usize| {
            dev.alloc_pinned(b.max(256))
                .map_err(|e| format!("moe cache: pinned buffer: {e}"))
        };
        // a tile's routing ids, or a layer's whole prefill table
        let rid_buf = pin(dev, (spec.experts_per_tok * max_tile).max(spec.n_experts) as usize * 4)?;
        let ctl_buf = pin(dev, 256)?;
        let poll_buf = pin(dev, poll_bytes)?;
        let one_buf = pin(dev, blk)?;
        let table_buf = pin(dev, (spec.n_experts as usize) * 8 * 4)?;
        let h2d = dev
            .create_stream("synStreamCreateGeneric(moe slots h2d)")
            .map_err(|e| e.to_string())?;
        let d2h = dev
            .create_stream("synStreamCreateGeneric(moe slots d2h)")
            .map_err(|e| e.to_string())?;
        Ok(Self {
            plan,
            layers,
            addr: Vec::new(),
            stage_ew12: 0,
            stage_ew3: 0,
            ctl: 0,
            shared: Arc::new(Shared {
                books: Mutex::new(books),
                failed: Arc::new(AtomicBool::new(false)),
                stop: AtomicBool::new(false),
                busy: AtomicBool::new(false),
                fatal: Mutex::new(None),
                stats: SlotStats::default(),
            }),
            last_report: Mutex::new([0; 5]),
            thread: None,
            rid_buf,
            ctl_buf,
            _poll_buf: poll_buf,
            _one_buf: one_buf,
            _table_buf: table_buf,
            host,
            h2d,
            d2h,
            dev_undrained: dev.undrained_flag(),
            api: Arc::clone(dev.api()),
        })
    }

    pub fn plan(&self) -> &SlotPlan {
        &self.plan
    }

    pub fn layers(&self) -> &[usize] {
        &self.layers
    }

    pub fn stats(&self) -> &SlotStats {
        &self.shared.stats
    }

    /// Starts the service thread once the weights, tables and gate blocks are on the card.
    pub fn start(&mut self, spec: &ModelSpec, a: SlotAddrs<'_>) -> Result<(), String> {
        let get = |name: &str| {
            a.weights
                .get(name)
                .copied()
                .ok_or_else(|| format!("moe cache: no device buffer '{name}'"))
        };
        // packed slots hold (and stage) codes
        let (k12, k3) = if crate::engine::moe_pack::packs(spec) { ("EQ12", "EQ3") } else { ("EW12", "EW3") };
        self.addr = self
            .layers
            .iter()
            .map(|&l| {
                Ok(LayerAddr {
                    ew12: get(&format!("L{l}_{k12}"))?,
                    ew3: get(&format!("L{l}_{k3}"))?,
                    table: get(&format!("L{l}_ESLOT"))?,
                })
            })
            .collect::<Result<_, String>>()?;
        self.stage_ew12 = get(&format!("{}{k12}", crate::engine::moe::STAGE_PFX))?;
        self.stage_ew3 = get(&format!("{}{k3}", crate::engine::moe::STAGE_PFX))?;
        self.ctl = get(crate::engine::moe::GATE_CTL)?;
        let blk_elems = crate::engine::moe::gate_block_elems(spec) as usize;
        let io = ThreadIo {
            api: Arc::clone(&self.api),
            d2h: self.d2h,
            h2d: self.h2d,
            dev_undrained: Arc::clone(&self.dev_undrained),
            poll: self._poll_buf.as_mut_ptr(),
            poll_bytes: blk_elems * 4 * self.layers.len(),
            one: self._one_buf.as_mut_ptr(),
            table_buf: self._table_buf.as_mut_ptr(),
            table_cap: self._table_buf.len() / 4,
        };
        let ctx = ServiceCtx {
            io,
            sh: Arc::clone(&self.shared),
            addr: self.addr.clone(),
            region: a.gate_region,
            blk_elems,
            host: self.host.as_ptr() as usize,
            ctl: self.ctl,
            store_layers: self.plan.store_layers(),
            ne: self.plan.n_experts,
            slots: self
                .plan
                .moe_slots()
                .spill(self.plan.n_experts)
                .map_or(self.plan.n_experts, |(s, _)| s),
            e12: self.plan.e12,
            e3: self.plan.e3,
        };
        self.thread = Some(
            crate::threads::spawn_os(
                std::thread::Builder::new().name("moe-slots".into()),
                move || service(ctx),
            )
            .map_err(|e| format!("moe cache: service thread: {e}"))?,
        );
        Ok(())
    }

    /// A request starts (`true`) or ends: the thread polls without pause while one runs, and
    /// slowly otherwise (a gate can still wait between requests, for a launch outside one).
    pub fn set_busy(&self, busy: bool) {
        self.shared.busy.store(busy, Ordering::Release);
    }

    /// What the cache did since the last call (reported only): gate waits served, experts
    /// copied into slots, host time serving, experts staged for the prefill.
    pub fn report(&self) -> String {
        let st = &self.shared.stats;
        let now = [
            st.waits.load(Ordering::Relaxed),
            st.fills.load(Ordering::Relaxed),
            st.serve_us.load(Ordering::Relaxed),
            st.staged.load(Ordering::Relaxed),
            st.stage_us.load(Ordering::Relaxed),
        ];
        let mut last = self.last_report.lock().unwrap_or_else(|e| e.into_inner());
        let d: Vec<u64> = now.iter().zip(last.iter()).map(|(a, b)| a - b).collect();
        *last = now;
        format!(
            "moe cache: {} gate waits served ({} experts copied into slots, {:.2} ms of host time, {:.3} ms per wait); prefill staged {} experts ({:.1} ms)",
            d[0],
            d[1],
            d[2] as f64 / 1000.0,
            if d[0] > 0 { d[2] as f64 / 1000.0 / d[0] as f64 } else { 0.0 },
            d[3],
            d[4] as f64 / 1000.0
        )
    }

    /// Set once the cache has failed: the steps since may have read slots the host never filled,
    /// so their tokens are not to be used (checked before every token is handed on).
    pub fn failed_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shared.failed)
    }

    /// A gate gave up or the thread failed: the tokens of the steps since are not to be used.
    pub fn take_fatal(&self) -> Option<String> {
        self.shared.fatal.lock().ok().and_then(|f| f.clone())
    }

    /// Prefill of spilled layer `layer`, after its layer recipe (the compute stream is
    /// synchronized here): reads the tile's `rows` rows of routing at `rid_addr`, copies the
    /// experts in no slot into the staging tensors, and writes slot and staging indices over the
    /// ids. Returns the number of staged experts.
    pub fn stage_tile(&mut self, dev: &HpuDevice, layer: usize, rid_addr: u64, ek: u64, rows: u64) -> Result<u64, String> {
        let t0 = Instant::now();
        let li = self
            .layers
            .iter()
            .position(|&l| l == layer)
            .ok_or_else(|| format!("moe cache: layer {layer} is not spilled"))?;
        // SAFETY: the compute stream of this device; the layer recipe that wrote the ids and
        // every earlier launch must be done before the ids are read and slots or staging copied.
        unsafe { dev.sync_stream(dev.compute_stream()) }.map_err(|e| format!("sync before staging: {e}"))?;
        let n = (ek * rows) as usize;
        if n * 4 > self.rid_buf.len() {
            return Err(format!("moe cache: {rows} rows of routing exceed the staging buffer"));
        }
        dev.copy_d2h_pinned_sync(rid_addr, &mut self.rid_buf, n * 4)
            .map_err(|e| format!("read the tile's routing: {e}"))?;
        let ids: Vec<i32> = self.rid_buf.as_slice()[..n * 4]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let (s, x) = self
            .plan
            .moe_slots()
            .spill(self.plan.n_experts)
            .ok_or("moe cache: nothing spills")?;
        let ne = self.plan.n_experts as usize;
        let mut books = self.shared.books.lock().map_err(|_| "moe cache: book lock poisoned")?;
        let book = &mut books[li];
        let tick = self.shared.stats.polls.load(Ordering::Relaxed) + 1;
        book.touch(&ids, tick);
        let mut stage_of = vec![-1i64; ne];
        let mut staged = 0u64;
        let stride = self.plan.e12 + self.plan.e3;
        if self.dev_undrained.load(Ordering::Acquire) {
            return Err("moe cache: host expert store is unavailable after an unconfirmed drain".into());
        }
        let base = self.host.as_ptr();
        let sid = drain_on_error(dev, (|| -> Result<Vec<i32>, String> {
            let mut sid = Vec::with_capacity(n);
            for &id in &ids {
                let e = usize::try_from(id)
                    .ok()
                    .filter(|&e| e < ne)
                    .ok_or_else(|| format!("moe cache: layer {layer} routed to expert {id}"))?;
                let slot = book.resident(e).map(|s| s as u64);
                // a second row of the same expert reads the copy the first one staged
                let j = if stage_of[e] < 0 { staged } else { stage_of[e] as u64 };
                let v = match ms_place(slot.is_some(), slot.unwrap_or(0), true, s, j).ok_or("moe cache: staged index overflow")? {
                    MsEntry::MsInSlot(slot) => slot,
                    MsEntry::MsAbsent => return Err(format!("moe cache: routed expert {e} of layer {layer} has no place")),
                    MsEntry::MsStaged(sid) => {
                        if stage_of[e] < 0 {
                            let ls = self.plan.store_layers();
                            let src = store_off(li as u64, ls, e as u64, ne as u64, stride)?;
                            let d12 = part_at(self.stage_ew12, staged, x, self.plan.e12)
                                .map_err(|err| format!("layer {layer} needs more than {x} staged experts: {err}"))?;
                            let d3 = part_at(self.stage_ew3, staged, x, self.plan.e3)?;
                            let src3 = ew3_at(src, self.plan.e12, self.plan.e3)?;
                            // SAFETY: inside the mapped host store; the h2d stream is synchronized
                            // below, before the store or the staging tensors are used again.
                            unsafe {
                                dev.enqueue_h2d_raw(base.add(src as usize), self.plan.e12, d12).and_then(|_| {
                                    dev.enqueue_h2d_raw(base.add(src3 as usize), self.plan.e3, d3)
                                })
                            }
                            .map_err(|err| format!("stage expert {e} of layer {layer}: {err}"))?;
                            stage_of[e] = staged as i64;
                            staged += 1;
                        }
                        sid
                    }
                };
                sid.push(v as i32);
            }
            Ok(sid)
        })())?;
        drop(books);
        // SAFETY: the h2d stream of this device.
        unsafe { dev.sync_stream(dev.h2d_stream()) }.map_err(|e| format!("staging copies: {e}"))?;
        let bytes: Vec<u8> = sid.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.rid_buf.as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
        dev.copy_h2d_pinned_sync(&self.rid_buf, bytes.len(), rid_addr)
            .map_err(|e| format!("write the tile's slot indices: {e}"))?;
        let st = &self.shared.stats;
        st.staged.fetch_add(staged, Ordering::Relaxed);
        st.stage_us.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        Ok(staged)
    }
}

/// The slots the graphs allocate for `plan` over every layer `0..n` and the layers that keep
/// fewer than all `ne` experts: what `ms_alloc_ok` checks against the plan's own count. Refuses
/// a spilled layer whose slots are not the plan's one spilled count, which every reader of its
/// slots (the staged prefill recipe, the staging indices, the fills) assumes.
// TODO(rusty-bends-overhaul): slot_totals walks every layer 0..n once, and
// ms_alloc_ok(slot_totals(p)) == !ms_is_refused(p) for every plan (#202 item 4)
fn slot_totals(plan: MsPlan, n: u64, ne: u64) -> Result<(u64, u64), String> {
    let ms = MoeSlots {
        plan,
        ..MoeSlots::default()
    };
    let spill_slots = ms_spill_slots(plan, ne);
    let (mut sum, mut short) = (0u64, 0u64);
    for l in 0..n {
        let s = ms.layer_slots(l, n, ne);
        sum = sum.saturating_add(s);
        short += u64::from(s < ne);
        if s < ne && s != spill_slots {
            return Err(format!(
                "moe cache: layer {l} keeps {s} slots, the plan's spilled layers keep {spill_slots}"
            ));
        }
    }
    Ok((sum, short))
}

/// A staging error leaves no copy queued: the H2D stream is drained before the error returns, so
/// the caller never frees or reuses a buffer a queued copy still reads. A failed drain marks the
/// device undrained (`HpuDevice::sync_stream`), which keeps the host store for teardown.
// TODO(rusty-bends-overhaul): every staging exit, Ok or Err, leaves the H2D stream drained
fn drain_on_error<T>(dev: &HpuDevice, r: Result<T, String>) -> Result<T, String> {
    r.or_else(|e| {
        // SAFETY: the h2d stream of this device; draining it only waits for queued copies.
        match unsafe { dev.sync_stream(dev.h2d_stream()) } {
            Ok(()) => Err(e),
            Err(d) => Err(format!("{e}; draining the staging copies: {d}")),
        }
    })
}

impl SlotRt {
    /// Super-tile prefill of spilled layer `layer` (`engine/moe_rt.rs`): copies EVERY expert in
    /// no slot into the staging tensors (the `j`-th of them to staging part `j`) and writes the
    /// layer's prefill table, which names every expert's index for the expert-select node: its
    /// slot, or `ms_stage_sid(s, j)` past the slots. `ptab` is the start of the tables, one part
    /// of `E` entries per spilled layer. The copies run on the H2D stream and are synchronised
    /// before it returns; the caller has made sure no launch still reads the staging tensors.
    /// It changes no slot. Returns the number of staged experts.
    pub fn stage_all(&mut self, dev: &HpuDevice, layer: usize, ptab: u64) -> Result<u64, String> {
        self.stage_table(dev, layer, ptab, None)
    }

    /// The tile loop's staging of a spilled layer of packed slots, after its layer recipe (the
    /// compute stream is synchronised here): reads the tile's `rows` rows of routing at `rid_addr`
    /// and stages the experts they route to that are in no slot, with the prefill table of
    /// [`Self::stage_all`] (an expert the tile does not route to may have no entry: `-1`).
    pub fn stage_routed(&mut self, dev: &HpuDevice, layer: usize, ptab: u64, rid_addr: u64, ek: u64, rows: u64) -> Result<u64, String> {
        // SAFETY: the compute stream of this device; the layer recipe that wrote the ids and every
        // earlier reader of the staging tensors must be done.
        unsafe { dev.sync_stream(dev.compute_stream()) }.map_err(|e| format!("sync before staging: {e}"))?;
        let n = (ek * rows) as usize;
        if n * 4 > self.rid_buf.len() {
            return Err(format!("moe cache: {rows} rows of routing exceed the staging buffer"));
        }
        dev.copy_d2h_pinned_sync(rid_addr, &mut self.rid_buf, n * 4)
            .map_err(|e| format!("read the tile's routing: {e}"))?;
        let ids = read_i32s(self.rid_buf.as_mut_ptr(), n);
        let mut need = vec![false; self.plan.n_experts as usize];
        for &id in &ids {
            *usize::try_from(id)
                .ok()
                .and_then(|e| need.get_mut(e))
                .ok_or_else(|| format!("moe cache: layer {layer} routed to expert {id}"))? = true;
        }
        if let Some(li) = self.layers.iter().position(|&l| l == layer) {
            let tick = self.shared.stats.polls.load(Ordering::Relaxed) + 1;
            let mut books = self.shared.books.lock().map_err(|_| "moe cache: book lock poisoned")?;
            books[li].touch(&ids, tick);
        }
        self.stage_table(dev, layer, ptab, Some(&need))
    }

    /// Stages the experts of `layer` in no slot (those `need` names; all of them without it) and
    /// writes the layer's prefill table.
    fn stage_table(&mut self, dev: &HpuDevice, layer: usize, ptab: u64, need: Option<&[bool]>) -> Result<u64, String> {
        let t0 = Instant::now();
        let li = self
            .layers
            .iter()
            .position(|&l| l == layer)
            .ok_or_else(|| format!("moe cache: layer {layer} is not spilled"))?;
        let (s, x) = self
            .plan
            .moe_slots()
            .spill(self.plan.n_experts)
            .ok_or("moe cache: nothing spills")?;
        let ne = self.plan.n_experts;
        let (e12, e3) = (self.plan.e12, self.plan.e3);
        let ls = self.plan.store_layers();
        if self.dev_undrained.load(Ordering::Acquire) {
            return Err("moe cache: host expert store is unavailable after an unconfirmed drain".into());
        }
        let base = self.host.as_ptr();
        let books = self.shared.books.lock().map_err(|_| "moe cache: book lock poisoned")?;
        let book = &books[li];
        let mut staged = 0u64;
        let r = (|| -> Result<(), String> {
            let mut table = Vec::with_capacity(ne as usize);
            for e in 0..ne {
                let slot = book.resident(e as usize).map(|s| s as u64);
                let needed = need.is_none_or(|n| n[e as usize]);
                let v = match ms_place(slot.is_some(), slot.unwrap_or(0), needed, s, staged)
                    .ok_or("moe cache: staged index overflow")?
                {
                    MsEntry::MsInSlot(slot) => slot,
                    MsEntry::MsAbsent => {
                        table.push(-1);
                        continue;
                    }
                    MsEntry::MsStaged(sid) => {
                        let src = store_off(li as u64, ls, e, ne, e12 + e3)?;
                        let d12 = part_at(self.stage_ew12, staged, x, e12)
                            .map_err(|err| format!("layer {layer} has more than {x} experts in no slot: {err}"))?;
                        let d3 = part_at(self.stage_ew3, staged, x, e3)?;
                        let src3 = ew3_at(src, e12, e3)?;
                        // SAFETY: inside the mapped host store; the h2d stream is synchronised
                        // below, before the store or the staging tensors are used again.
                        unsafe {
                            dev.enqueue_h2d_raw(base.add(src as usize), e12, d12)
                                .and_then(|_| dev.enqueue_h2d_raw(base.add(src3 as usize), e3, d3))
                        }
                        .map_err(|err| format!("stage expert {e} of layer {layer}: {err}"))?;
                        staged += 1;
                        sid
                    }
                };
                table.push(i32::try_from(v).map_err(|_| "moe cache: table entry overflow")?);
            }
            let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
            if bytes.len() > self.rid_buf.len() {
                return Err("moe cache: the prefill table exceeds its pinned buffer".into());
            }
            self.rid_buf.as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
            let dst = prefill_table_at(ptab, li as u64, self.layers.len() as u64, ne)?;
            // SAFETY: the pinned buffer of this runtime, untouched until the h2d stream is
            // synchronised below.
            unsafe { dev.enqueue_h2d_raw(self.rid_buf.as_mut_ptr(), bytes.len() as u64, dst) }
                .map_err(|e| format!("write the prefill table of layer {layer}: {e}"))?;
            Ok(())
        })();
        drop(books);
        drain_on_error(dev, r)?;
        // SAFETY: the h2d stream of this device.
        unsafe { dev.sync_stream(dev.h2d_stream()) }.map_err(|e| format!("staging copies: {e}"))?;
        let st = &self.shared.stats;
        st.staged.fetch_add(staged, Ordering::Relaxed);
        st.stage_us.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        Ok(staged)
    }
    /// Abandons all pinned buffers and mapped expert store when stream drainage is unconfirmed so
    /// `Drop` never calls `synHostFree`, `synHostUnmap`, or `munmap` ahead of context teardown.
    pub fn preserve_for_teardown(&mut self) {
        self.dev_undrained.store(true, Ordering::Release);
        self.rid_buf.leak_for_device_teardown();
        self.ctl_buf.leak_for_device_teardown();
        self._poll_buf.leak_for_device_teardown();
        self._one_buf.leak_for_device_teardown();
        self._table_buf.leak_for_device_teardown();
        self.host.leak_for_device_teardown();
    }
}

impl Drop for SlotRt {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        // No fill is in flight any more: let any gate that still waits go, so the steps behind
        // it drain when the device is dropped (their tokens are no longer read).
        if self.ctl != 0
            && !self.ctl_buf.is_empty()
            && !self.dev_undrained.load(Ordering::Acquire)
        {
            self.ctl_buf.as_mut_slice()[..4].copy_from_slice(&GATE_RELEASE.to_le_bytes());
            // SAFETY: the pinned control buffer of this device to the control word it planned;
            // the stream is synchronized below before buffers are freed or preserved.
            unsafe {
                (self.api.syn_mem_copy_async)(
                    self.h2d,
                    self.ctl_buf.as_mut_ptr() as u64,
                    4,
                    self.ctl,
                    SynDmaDir::HostToDram as u32,
                );
            }
        }
        let mut all_ok = true;
        for s in [self.h2d, self.d2h] {
            // SAFETY: streams of the device, which is dropped after this runtime.
            let st = unsafe { (self.api.syn_stream_synchronize)(s) };
            if st != crate::synapse::ffi::SYN_SUCCESS {
                all_ok = false;
            }
        }
        if crate::core::qwen4::drain_poison_next(
            self.dev_undrained.load(Ordering::Acquire),
            all_ok,
        ) {
            self.preserve_for_teardown();
        }
    }
}

struct ServiceCtx {
    io: ThreadIo,
    sh: Arc<Shared>,
    addr: Vec<LayerAddr>,
    region: u64,
    blk_elems: usize,
    host: usize,
    ctl: u64,
    store_layers: u64,
    ne: u64,
    slots: u64,
    e12: u64,
    e3: u64,
}

/// Writes `v` into table entry `e` (at `table`) through word `*tw` of the pinned table buffer,
/// synchronizing the copies first when the buffer is used up.
fn table_write(io: &ThreadIo, table: u64, ne: u64, tw: &mut usize, e: usize, v: i32) -> Result<(), String> {
    if *tw >= io.table_cap {
        io.sync(io.h2d)?;
        *tw = 0;
    }
    let src = part_at(io.table_buf as u64, *tw as u64, io.table_cap as u64, 4)?;
    let dst = part_at(table, e as u64, ne, 4)?;
    // SAFETY: inside the pinned table buffer (`part_at` above), and no copy in flight reads
    // this word (the stream is synchronized before a word is reused).
    unsafe {
        std::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), src as *mut u8, 4);
    }
    *tw += 1;
    io.copy(io.h2d, src, 4, dst, SynDmaDir::HostToDram)
}

fn read_i32s(p: *const u8, n: usize) -> Vec<i32> {
    // SAFETY: the caller passes a pinned buffer holding at least `n` i32 that no copy writes now.
    let b = unsafe { std::slice::from_raw_parts(p, n * 4) };
    b.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn service(cx: ServiceCtx) {
    let mut last: Vec<Vec<i32>> = vec![Vec::new(); cx.addr.len()];
    let mut tick = 0u64;
    let mut last_wait = Instant::now();
    while !cx.sh.stop.load(Ordering::Acquire) {
        let busy = cx.sh.busy.load(Ordering::Acquire);
        if !busy && last_wait.elapsed() > Duration::from_millis(200) {
            std::thread::sleep(Duration::from_micros(500));
        }
        // a panic must fail the cache too: the gates never give up on their own
        let polled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            poll_once(&cx, &mut last, &mut tick, &mut last_wait)
        }))
        .unwrap_or_else(|p| {
            Err(format!(
                "moe cache: the service thread panicked: {}",
                p.downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| p.downcast_ref::<&str>().copied())
                    .unwrap_or("?")
            ))
        });
        if let Err(e) = polled {
            fail(&cx, e);
            // no further fills: wait for the engine to stop the thread
            while !cx.sh.stop.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(5));
            }
            return;
        }
    }
}

/// The thread failed: mark it (the engine drops the tokens from here on), let the copies in
/// flight finish, then release every gate so the queued steps drain instead of waiting.
fn fail(cx: &ServiceCtx, e: String) {
    if let Ok(mut f) = cx.sh.fatal.lock() {
        f.get_or_insert(e);
    }
    cx.sh.failed.store(true, Ordering::Release);
    let io = &cx.io;
    if io.sync(io.h2d).is_err() || io.dev_undrained.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: the pinned table buffer's first word; H2D just synchronized cleanly so no earlier
    // transfer still reads it.
    unsafe {
        std::ptr::copy_nonoverlapping(GATE_RELEASE.to_le_bytes().as_ptr(), io.table_buf, 4);
    }
    let _ = io
        .copy(io.h2d, io.table_buf as u64, 4, cx.ctl, SynDmaDir::HostToDram)
        .and_then(|_| io.sync(io.h2d));
}

fn poll_once(cx: &ServiceCtx, last: &mut [Vec<i32>], tick: &mut u64, last_wait: &mut Instant) -> Result<(), String> {
    let io = &cx.io;
    io.copy(io.d2h, cx.region, io.poll_bytes as u64, io.poll as u64, SynDmaDir::DramToHost)?;
    io.sync(io.d2h)?;
    *tick += 1;
    cx.sh.stats.polls.fetch_add(1, Ordering::Relaxed);
    let all = read_i32s(io.poll, cx.blk_elems * cx.addr.len());
    for (li, blk) in all.chunks_exact(cx.blk_elems).enumerate() {
        let n = (blk[2].max(0) as usize).min(cx.blk_elems - 64);
        let ids = &blk[64..64 + n];
        if last[li] != ids {
            if let Ok(mut books) = cx.sh.books.lock() {
                books[li].touch(ids, *tick);
            }
            last[li] = ids.to_vec();
        }
        match blk[0] {
            GATE_WAITING => {
                serve(cx, li, *tick)?;
                *last_wait = Instant::now();
            }
            GATE_GAVE_UP | GATE_RELEASED if !cx.sh.stop.load(Ordering::Acquire) => {
                return Err(format!(
                    "moe cache: the slot gate of spilled layer #{li} {} after {} polls (flag {:?}, ids {:?})",
                    if blk[0] == GATE_GAVE_UP { "gave up" } else { "was released" },
                    blk[1],
                    &blk[..4],
                    ids
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Serves the waiting gate of spilled layer `li` (see the module docs for why it may take slots).
fn serve(cx: &ServiceCtx, li: usize, tick: u64) -> Result<(), String> {
    let t0 = Instant::now();
    let io = &cx.io;
    // the gate's own block, read again now that it waits: its ids are complete
    let at = part_at(cx.region, li as u64, cx.addr.len() as u64, (cx.blk_elems * 4) as u64)?;
    io.copy(io.d2h, at, (cx.blk_elems * 4) as u64, io.one as u64, SynDmaDir::DramToHost)?;
    io.sync(io.d2h)?;
    let blk = read_i32s(io.one, cx.blk_elems);
    if blk[0] != GATE_WAITING {
        return Ok(()); // served already, or released
    }
    let n = (blk[2].max(0) as usize).min(cx.blk_elems - 64);
    let mut needed: Vec<usize> = blk[64..64 + n]
        .iter()
        .filter_map(|&id| usize::try_from(id).ok().filter(|&e| (e as u64) < cx.ne))
        .collect();
    needed.sort_unstable();
    needed.dedup();
    let mut books = cx.sh.books.lock().map_err(|_| "moe cache: book lock poisoned")?;
    let book = &mut books[li];
    book.touch(&blk[64..64 + n], tick);
    let jobs = book.claim(&needed, true)?;
    if jobs.is_empty() {
        return Ok(());
    }
    let a = cx.addr[li];
    let mut tw = 0usize; // table words written through the pinned table buffer
    for job in &jobs {
        if let Some(old) = job.evicted {
            table_write(io, a.table, cx.ne, &mut tw, old, -1)?;
        }
        let src = cx.host as u64
            + store_off(li as u64, cx.store_layers, job.expert as u64, cx.ne, cx.e12 + cx.e3)?;
        let d12 = part_at(a.ew12, job.slot as u64, cx.slots, cx.e12)?;
        let d3 = part_at(a.ew3, job.slot as u64, cx.slots, cx.e3)?;
        io.copy(io.h2d, src, cx.e12, d12, SynDmaDir::HostToDram)?;
        io.copy(io.h2d, ew3_at(src, cx.e12, cx.e3)?, cx.e3, d3, SynDmaDir::HostToDram)?;
    }
    // every expert's bytes are in HBM before any table entry names its slot
    io.sync(io.h2d)?;
    tw = 0;
    for job in &jobs {
        book.publish(*job)?;
        table_write(io, a.table, cx.ne, &mut tw, job.expert, job.slot as i32)?;
    }
    io.sync(io.h2d)?;
    drop(books);
    let st = &cx.sh.stats;
    st.waits.fetch_add(1, Ordering::Relaxed);
    st.fills.fetch_add(jobs.len() as u64, Ordering::Relaxed);
    st.serve_us.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_slot_totals_of_every_plan_are_what_the_load_check_accepts() {
        let mut spilled = 0;
        for n in [1u64, 2, 40, 48] {
            for ne in [8u64, 128, 256] {
                let eb = 6u64 << 20;
                for cap_pct in [10u64, 35, 60, 85, 99, 100] {
                    let budget = n * ne * eb / 100 * cap_pct;
                    for need in [1u64, 8, 64] {
                        let Some(plan) = crate::verified::ms_plan(n, ne, eb, budget, u64::MAX, need) else { continue };
                        if plan == MsPlan::MsRefused {
                            continue;
                        }
                        let (sum, short) = slot_totals(plan, n, ne).unwrap();
                        assert!(ms_alloc_ok(sum, short, plan, n, ne), "{plan:?} n={n} ne={ne}: {sum} slots, {short} short");
                        // every layer is visited: the short layers are the spilled ones
                        assert_eq!(short, crate::verified::ms_spill_layers(plan), "{plan:?}");
                        spilled += u64::from(short > 0);
                        // the sum is the plan's own layout, so a slip such as 1..n (which
                        // `ms_alloc_ok`'s upper bound lets through) fails here
                        let ls = crate::verified::ms_spill_layers(plan);
                        assert_eq!(sum, (n - ls) * ne + ls * ms_spill_slots(plan, ne), "{plan:?}");
                    }
                }
            }
        }
        assert!(spilled > 0, "the sweep reaches spilled plans");
    }

    #[test]
    fn slot_rt_drop_preserves_pinned_and_host_store_on_drain_failure() {
        use crate::synapse::device::tests::{mock_api, mock_device, MockLog, MOCK};
        use crate::synapse::ffi::SYN_FAIL;

        let api = mock_api();
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(5, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let dev = mock_device(Arc::clone(&api), 0);
        let h2d = 5usize as SynStreamHandle;
        let d2h = 6usize as SynStreamHandle;
        let len = AnonMap::mapped_len(4096);
        let mut leave = crate::hostmem::Admitted::ask(len, u64::MAX).unwrap();
        let map = AnonMap::new(len, &mut leave).unwrap();
        let mapped = unsafe { dev.host_map_extents(map.as_ptr(), &[len], "test") }.unwrap();
        let host = HostExperts {
            map: Some(map),
            mapped,
            api: Arc::clone(&api),
            dev_id: dev.device_id(),
            dev_open: dev.open_flag(),
            dev_undrained: dev.undrained_flag(),
            leaked: false,
        };
        let rt = SlotRt {
            plan: SlotPlan {
                plan: MsPlan::MsRefused,
                n_layers: 1,
                n_experts: 1,
                e12: 64,
                e3: 64,
                need: 1,
                rows: 1,
            },
            layers: vec![0],
            addr: Vec::new(),
            stage_ew12: 0,
            stage_ew3: 0,
            ctl: 0x1000,
            shared: Arc::new(Shared {
                books: Mutex::new(Vec::new()),
                failed: Arc::new(AtomicBool::new(false)),
                stop: AtomicBool::new(false),
                busy: AtomicBool::new(false),
                fatal: Mutex::new(None),
                stats: SlotStats::default(),
            }),
            last_report: Mutex::new([0; 5]),
            thread: None,
            rid_buf: dev.alloc_pinned(64).unwrap(),
            ctl_buf: dev.alloc_pinned(64).unwrap(),
            _poll_buf: dev.alloc_pinned(64).unwrap(),
            _one_buf: dev.alloc_pinned(64).unwrap(),
            _table_buf: dev.alloc_pinned(64).unwrap(),
            host,
            h2d,
            d2h,
            dev_undrained: dev.undrained_flag(),
            api,
        };
        drop(rt);
        assert!(dev.is_undrained());
        MOCK.with(|m| {
            let mut st = m.borrow_mut();
            assert_eq!(st.host_frees, 0);
            assert_eq!(st.host_unmaps, 0);
            st.fail_stream_sync.clear();
        });
        drop(dev);
    }

    #[test]
    fn worker_fail_skips_table_buf_overwrite_and_dma_when_h2d_sync_fails() {
        use crate::synapse::device::tests::{mock_api, MockLog, MOCK};
        use crate::synapse::ffi::SYN_FAIL;

        let api = mock_api();
        let make_ctx = |table_buf: &mut [u8; 16], dev_undrained: Arc<AtomicBool>| ServiceCtx {
            io: ThreadIo {
                api: Arc::clone(&api),
                d2h: 6usize as SynStreamHandle,
                h2d: 5usize as SynStreamHandle,
                dev_undrained,
                poll: std::ptr::null_mut(),
                poll_bytes: 0,
                one: std::ptr::null_mut(),
                table_buf: table_buf.as_mut_ptr(),
                table_cap: 4,
            },
            sh: Arc::new(Shared {
                books: Mutex::new(Vec::new()),
                failed: Arc::new(AtomicBool::new(false)),
                stop: AtomicBool::new(false),
                busy: AtomicBool::new(false),
                fatal: Mutex::new(None),
                stats: SlotStats::default(),
            }),
            addr: Vec::new(),
            region: 0,
            blk_elems: 0,
            host: 0,
            ctl: 0x1000,
            store_layers: 1,
            ne: 1,
            slots: 1,
            e12: 64,
            e3: 64,
        };

        // Case 1: H2D sync fails -> leaves `table_buf` untouched, queues no DMA, marks undrained.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(5, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let sentinel = 0xAA55_AA55u32.to_le_bytes();
        let mut table1 = [0u8; 16];
        table1[..4].copy_from_slice(&sentinel);
        let undrained1 = Arc::new(AtomicBool::new(false));
        let cx1 = make_ctx(&mut table1, Arc::clone(&undrained1));
        fail(&cx1, "simulated h2d fail".into());
        assert!(cx1.sh.failed.load(Ordering::Acquire));
        assert!(undrained1.load(Ordering::Acquire));
        assert_eq!(&table1[..4], &sentinel);
        MOCK.with(|m| assert_eq!(m.borrow().mem_copy_calls, 0));

        // Case 2: clean H2D sync -> writes `GATE_RELEASE`, queues one DMA, leaves undrained false.
        MOCK.with(|m| *m.borrow_mut() = MockLog::default());
        let mut table2 = [0u8; 16];
        table2[..4].copy_from_slice(&sentinel);
        let undrained2 = Arc::new(AtomicBool::new(false));
        let cx2 = make_ctx(&mut table2, Arc::clone(&undrained2));
        fail(&cx2, "simulated clean stop".into());
        assert!(cx2.sh.failed.load(Ordering::Acquire));
        assert!(!undrained2.load(Ordering::Acquire));
        assert_eq!(&table2[..4], &GATE_RELEASE.to_le_bytes());
        MOCK.with(|m| assert_eq!(m.borrow().mem_copy_calls, 1));
    }
}
