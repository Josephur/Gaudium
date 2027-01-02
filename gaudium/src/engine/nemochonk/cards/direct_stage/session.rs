//! The card session a stage shares with its transport, the kernels staged on it and the scratch allocator.

use super::*;

// ===========================================================================
// Shared single-card session handle (shared between DirectStageBackend & transport)
// ===========================================================================

/// Turns the double-buffered borders on.
pub(crate) const ASYNC_BORDERS_ENV: &str = "GAUDIUM_NEMO_ASYNC_BORDERS";

/// The border buffers per direction that `value` of [`ASYNC_BORDERS_ENV`] asks for. One is the
/// default: two cost every step two on-card copies per hop, and a single user's steps never overlap.
// TODO(proof #1217): the answer is 1 or 2, and 2 only for the value `1`.
pub fn border_buffers_wanted(value: Option<&str>) -> Result<u32, String> {
    match value {
        None | Some("0") => Ok(1),
        Some("1") => Ok(2),
        Some(other) => Err(format!("{ASYNC_BORDERS_ENV}={other}: takes 0 (one border buffer) or 1 (two)")),
    }
}

/// Use the same transport-bank setting during admission and at the open.
pub(crate) fn border_buffers_from_env() -> Result<u32, String> {
    let value = std::env::var_os(ASYNC_BORDERS_ENV);
    border_buffers_wanted(value.as_deref().map(|v| v.to_string_lossy()).as_deref())
}

/// Dedicated 2-bank (`border_buffers = 2`) HBM transport buffer layout (`buffer_id = 1`)
/// allocated for `world_size > 1` stages.
///
/// Keeping transport banks `0` and `1` in a separate `ResidentBuffer` from `arena.border_rx` /
/// `arena.border_tx` (`buffer_id = 0`) eliminates ALL compute/DMA/RDMA aliasing on both banks
/// while leaving all cached programs (`prefill_cache`, `decode_stage_join`, `decode_cache`)
/// completely unchanged with zero command-page duplication.
// TODO(proof #1217): all planned border bank slices are pairwise disjoint, 128-byte
// aligned (`CACHE_LINE`), fit strictly inside `0..total_bytes`, and are validated with `checked_hbm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BorderBanksLayout {
    pub tile_rx: Option<[SpanSlice; 2]>,
    pub tile_tx: Option<[SpanSlice; 2]>,
    pub step_rx: Option<[SpanSlice; 2]>,
    pub step_tx: Option<[SpanSlice; 2]>,
    pub total_bytes: u64,
}

impl BorderBanksLayout {
    /// Plans the 2-bank transport buffer for `arena`. `Ok(None)`, and so no bytes, with fewer than
    /// two `buffers` or on a single card.
    pub fn plan(arena: &StageArenaPlan, buffers: u32) -> Result<Option<Self>, String> {
        if arena.world_size <= 1 || buffers < 2 {
            return Ok(None);
        }
        let has_rx = arena.rank > 0;
        let has_tx = arena.rank + 1 < arena.world_size;
        let tile_rx_sz = arena
            .border_rx
            .bytes
            .checked_next_multiple_of(CACHE_LINE)
            .ok_or("border bank tile_rx align overflow")?;
        let tile_tx_sz = arena
            .border_tx
            .bytes
            .checked_next_multiple_of(CACHE_LINE)
            .ok_or("border bank tile_tx align overflow")?;
        let (step_rx_sz, step_tx_sz) = match &arena.step_mem {
            Some(m) => (
                m.border_rx
                    .bytes
                    .checked_next_multiple_of(CACHE_LINE)
                    .ok_or("border bank step_rx align overflow")?,
                m.border_tx
                    .bytes
                    .checked_next_multiple_of(CACHE_LINE)
                    .ok_or("border bank step_tx align overflow")?,
            ),
            None => (tile_rx_sz, tile_tx_sz),
        };

        let mut cur = 0u64;
        let mut alloc_pair = |sz: u64| -> Result<[SpanSlice; 2], String> {
            let mut pair = [SpanSlice { offset: 0, bytes: 0 }; 2];
            for slot in &mut pair {
                let off = cur
                    .checked_next_multiple_of(CACHE_LINE)
                    .ok_or("border bank offset align overflow")?;
                cur = off.checked_add(sz).ok_or("border bank total overflow")?;
                *slot = SpanSlice { offset: off, bytes: sz };
            }
            Ok(pair)
        };

        let tile_rx = if has_rx { Some(alloc_pair(tile_rx_sz)?) } else { None };
        let tile_tx = if has_tx { Some(alloc_pair(tile_tx_sz)?) } else { None };
        let step_rx = if has_rx { Some(alloc_pair(step_rx_sz)?) } else { None };
        let step_tx = if has_tx { Some(alloc_pair(step_tx_sz)?) } else { None };
        let total_bytes = cur
            .checked_next_multiple_of(4096)
            .ok_or("border bank page align overflow")?;
        if total_bytes == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            tile_rx,
            tile_tx,
            step_rx,
            step_tx,
            total_bytes,
        }))
    }

    pub fn slice(&self, bank: BorderBank, outgoing: bool, is_step: bool) -> Result<SpanSlice, String> {
        let pair = match (is_step, outgoing) {
            (false, false) => self.tile_rx,
            (false, true) => self.tile_tx,
            (true, false) => self.step_rx,
            (true, true) => self.step_tx,
        };
        let pair = pair.ok_or_else(|| {
            format!(
                "border bank slice missing (is_step={is_step}, outgoing={outgoing}) on this stage"
            )
        })?;
        Ok(pair[bank.index()])
    }
}

pub struct LiveCardSession {
    pub session: DagSession,
    pub arena_buf: ResidentBuffer,
    pub arena_base: Span,
    pub arena_addr: u64,
    /// Optional 2-bank transport border buffer (`buffer_id = 1`) for `world_size > 1` async overlap.
    pub border_banks_buf: Option<ResidentBuffer>,
    pub border_banks_base: Option<Span>,
    pub border_banks_layout: Option<BorderBanksLayout>,
    /// Shared transient `46 MiB` SRAM arena (4,096B-aligned, `0 B` persistent across phases,
    /// agreed N2 MoE / N3 DSA SRAM map in `NEMO-PLAN.md`).
    pub sram_buf: ResidentBuffer,
    pub sram_base: Span,
    /// Runtime SRAM flight-overlap guard refusing any submission whose SRAM byte ranges overlap
    /// an earlier still-in-flight program on this card.
    pub sram_guard: SramFlightGuard,
    pub(super) timing: Option<SequenceTiming>,
}

impl LiveCardSession {
    /// Resolves `(ResidentBuffer, capacity_bytes)` for a checked `CardSpan::buffer_id`.
    // TODO(proof #1217): buffer_id 0 maps strictly to arena_buf and buffer_id 1 maps
    // strictly to border_banks_buf; every PDMA read/write verifies offset + bytes <= capacity.
    fn resolve_buffer(&self, span: CardSpan) -> Result<ResidentBuffer, String> {
        let (buf, base) = match span.buffer_id {
            0 => (self.arena_buf, self.arena_base),
            1 => {
                let buf = self
                    .border_banks_buf
                    .ok_or("CardSpan buffer_id=1 requested on stage without border_banks_buf")?;
                let base = self
                    .border_banks_base
                    .ok_or("CardSpan buffer_id=1 missing border_banks_base")?;
                (buf, base)
            }
            other => {
                return Err(format!("invalid CardSpan buffer_id {other} (expected 0 or 1)"));
            }
        };
        let end = span
            .offset
            .checked_add(span.bytes)
            .ok_or("CardSpan offset + bytes overflow")?;
        if end > base.bytes() {
            return Err(format!(
                "CardSpan buffer_id={} [{}..{}) exceeds buffer capacity {} B",
                span.buffer_id,
                span.offset,
                end,
                base.bytes()
            ));
        }
        let want_addr = base
            .address()
            .checked_add(span.offset)
            .ok_or("CardSpan device address overflow")?;
        if span.device_addr != want_addr {
            return Err(format!(
                "CardSpan buffer_id={} device_addr {:#x} != expected {want_addr:#x}",
                span.buffer_id, span.device_addr
            ));
        }
        Ok(buf)
    }

    /// Launches a drained `PreparedDag` sequence through [`SramFlightGuard`], refusing overlap
    /// with any earlier in-flight program on this card before touching hardware.
    pub fn run_sequence_guarded(
        &mut self,
        program_name: &str,
        sram_ranges: &[SramRange],
        streamed: bool,
        dags: &[&PreparedDag],
    ) -> Result<(), String> {
        let ticket = self.sram_guard.begin_submit(program_name, sram_ranges)?;
        let timing = self.timing.as_mut().filter(|t| timed_submission(program_name, t.v2));
        let res = match timing {
            Some(t) => t.submit(&mut self.session, program_name, dags, streamed),
            None => submit(&mut self.session, dags, streamed),
        }.map_err(|e| format!("{program_name}: {e}"));
        let _ = self.sram_guard.mark_drained(ticket);
        res
    }

    /// [`Self::run_sequence_guarded`] for the mixers of a prompt tile under the mixer timing: the same
    /// programs in the same order, with the time each one took.
    pub(super) fn run_mixers_timed(
        &mut self,
        program_name: &str,
        sram_ranges: &[SramRange],
        marked: bool,
        dags: &[&PreparedDag],
    ) -> Result<Vec<mixer_timing::ProgramTime>, String> {
        let ticket = self.sram_guard.begin_submit(program_name, sram_ranges)?;
        let res = mixer_timing::run(&mut self.session, dags, marked).map_err(|e| format!("{program_name}: {e}"));
        let _ = self.sram_guard.mark_drained(ticket);
        res
    }

    pub fn upload_span(&mut self, dst: Span, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() as u64 != dst.bytes() {
            return Err(format!(
                "upload_span size mismatch: {} != {}",
                bytes.len(),
                dst.bytes()
            ));
        }
        let off = dst
            .address()
            .checked_sub(self.arena_addr)
            .ok_or("upload_span outside arena")?;
        direct_load::upload(&mut self.session, self.arena_buf, off, bytes).map_err(|e| e.to_string())
    }

    pub fn download_span(&mut self, src: Span) -> Result<Vec<u8>, String> {
        let off = src
            .address()
            .checked_sub(self.arena_addr)
            .ok_or("download_span outside arena")?;
        self.session
            .download_range(self.arena_buf, off, src.bytes())
            .map_err(|e| format!("download_range ({} B): {e}", src.bytes()))
    }
}

pub type SharedCardSession = Arc<Mutex<Option<LiveCardSession>>>;

/// [`CardMemoryIo`] adapter backed by a [`SharedCardSession`] so [`HostMemoryTransport`] and
/// [`DirectStageBackend`] share one card opener without copying or contention.
pub struct SharedCardMemoryIo {
    shared: SharedCardSession,
}

impl SharedCardMemoryIo {
    pub fn new(shared: SharedCardSession) -> Self {
        Self { shared }
    }
}

impl CardMemoryIo for SharedCardMemoryIo {
    fn read_from_card(&mut self, src: CardSpan, dst_host: &mut [u8]) -> Result<(), String> {
        if dst_host.len() as u64 != src.bytes {
            return Err(format!(
                "D2H slice length {} != span bytes {}",
                dst_host.len(),
                src.bytes
            ));
        }
        let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = guard
            .as_mut()
            .ok_or_else(|| "SharedCardSession already closed".to_string())?;
        let buf = live.resolve_buffer(src)?;
        let mut at = 0usize;
        live.session
            .consume_range(buf, src.offset, src.bytes, |piece| {
                let end = at + piece.len();
                if end > dst_host.len() {
                    return Err("D2H piece exceeded destination slice".into());
                }
                dst_host[at..end].copy_from_slice(piece);
                at = end;
                Ok(())
            })
            .map_err(|e| format!("PDMA D2H consume_range ({} B): {e}", src.bytes))?;
        if at != dst_host.len() {
            return Err(format!("short PDMA D2H read: got {at} of {} B", dst_host.len()));
        }
        Ok(())
    }

    fn write_to_card(&mut self, dst: CardSpan, src_host: &[u8]) -> Result<(), String> {
        if src_host.len() as u64 != dst.bytes {
            return Err(format!(
                "H2D slice length {} != span bytes {}",
                src_host.len(),
                dst.bytes
            ));
        }
        let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = guard
            .as_mut()
            .ok_or_else(|| "SharedCardSession already closed".to_string())?;
        let buf = live.resolve_buffer(dst)?;
        live.session
            .upload_range(buf, dst.offset, src_host)
            .map_err(|e| format!("PDMA H2D upload_range ({} B): {e}", dst.bytes))
    }
}

// ===========================================================================
// Unified authenticated TPC kernel bank (covers N2 DEFS + N3 GDP + N3 DSA)
// ===========================================================================

pub(in crate::engine::nemochonk::cards) struct KernelBank {
    kernels_dir: PathBuf,
    /// Raw ELF bytes cached per `.o` filename (loaded from disk at most once).
    files: BTreeMap<String, Vec<u8>>,
    /// Device-staged kernel handle per `.o` filename (staged on `DagSession` at most once).
    handles: BTreeMap<String, StagedKernel>,
}

impl KernelBank {
    pub(in crate::engine::nemochonk::cards) fn new(kernels_dir: PathBuf) -> Self {
        Self {
            kernels_dir,
            files: BTreeMap::new(),
            handles: BTreeMap::new(),
        }
    }

    pub(in crate::engine::nemochonk::cards) fn stage_all_n2_defs(&mut self, session: &mut DagSession) -> Result<(), String> {
        for def in &DEFS {
            let spec = KernelSpec {
                text_sha384: def.pin,
                operands: def.operands,
                scalar_words: def.scalars,
                validate: def.validate,
            };
            self.ensure_staged(session, def.file, &spec)?;
        }
        Ok(())
    }

    pub(in crate::engine::nemochonk::cards) fn ensure_staged(
        &mut self,
        session: &mut DagSession,
        file: &str,
        spec: &KernelSpec<'_>,
    ) -> Result<(), String> {
        self.stage_for_program(session, file, spec).map_err(PrepareError::message)
    }

    pub(in crate::engine::nemochonk::cards) fn stage_for_program(
        &mut self,
        session: &mut DagSession,
        file: &str,
        spec: &KernelSpec<'_>,
    ) -> Result<(), PrepareError> {
        if self.handles.contains_key(file) {
            return Ok(());
        }
        let path = self.kernels_dir.join(file);
        let raw = std::fs::read(&path)
            .map_err(|e| format!("read kernel {}: {e}", path.display()))?;
        if raw.is_empty() || raw.len() > (2 << 20) {
            return Err(format!("invalid kernel ELF size {} for {file}", raw.len()).into());
        }
        let text = Object::elf(&raw, ".text")
            .map_err(|e| format!("extract .text from {file}: {e}"))?;
        let auth = crate::engine::direct_abi::admit(file, *spec, text, None)?;
        let handle = session
            .stage_kernel(&auth)
            .map_err(|e| PrepareError::kernel(file, &e.to_string()))?;
        self.files.insert(file.to_owned(), raw);
        self.handles.insert(file.to_owned(), handle);
        Ok(())
    }

    pub(in crate::engine::nemochonk::cards) fn launch_pinned(
        &self,
        binder: &DagBinder<'_>,
        p: &Pinned,
        tensors: &[Tensor],
        scalars: &[u32],
    ) -> Result<Launch, String> {
        let raw = self
            .files
            .get(p.file)
            .ok_or_else(|| format!("kernel '{}' not staged in KernelBank", p.file))?;
        let handle = *self
            .handles
            .get(p.file)
            .ok_or_else(|| format!("kernel '{}' missing StagedKernel handle", p.file))?;
        // (Rapid: a candidate's code and pin in place of the staged object)
        #[cfg(feature = "rapid-stage")]
        let candidate = super::rapid::pinned_kernel(p);
        #[cfg(feature = "rapid-stage")]
        let (raw, handle, replaced) = match &candidate {
            Some(c) => (c.elf.as_ref(), c.handle, Pinned { spec: KernelSpec { text_sha384: c.pin, ..p.spec }, ..*p }),
            None => (raw.as_slice(), handle, *p),
        };
        #[cfg(feature = "rapid-stage")]
        let p = &replaced;
        let text = Object::elf(raw, ".text")
            .map_err(|e| format!("extract .text from {}: {e}", p.file))?;
        let auth = p
            .spec
            .authenticate(text)
            .map_err(|e| format!("authenticate {}: {e}", p.file))?;
        binder
            .tpc_launch(handle, &auth, tensors, scalars, p.space, Cache::Prefetch)
            .map_err(|e| format!("tpc_launch {}: {e}", p.file))
    }

    fn launch_table_k(
        &self,
        binder: &DagBinder<'_>,
        kernel: K,
        views: &[(Span, &[u32])],
        scalars: &[u32],
        space: g2cf_exec::tpc::IndexSpace,
    ) -> Result<Launch, String> {
        let def = &DEFS[kernel.idx()];
        let raw = self
            .files
            .get(def.file)
            .ok_or_else(|| format!("N2 kernel '{}' not staged in KernelBank", def.file))?;
        let handle = *self
            .handles
            .get(def.file)
            .ok_or_else(|| format!("N2 kernel '{}' missing handle", def.file))?;
        #[cfg(feature = "rapid-stage")]
        let candidate = super::rapid::bound_kernel(def.file);
        #[cfg(feature = "rapid-stage")]
        let (raw, handle) = match &candidate {
            Some(c) => (c.elf.as_ref(), c.handle),
            None => (raw.as_slice(), handle),
        };
        let text = Object::elf(raw, ".text")
            .map_err(|e| format!("extract .text from {}: {e}", def.file))?;
        let spec = KernelSpec {
            #[cfg(not(feature = "rapid-stage"))]
            text_sha384: def.pin,
            #[cfg(feature = "rapid-stage")]
            text_sha384: candidate.as_ref().map_or(def.pin, |c| c.pin),
            operands: def.operands,
            scalar_words: def.scalars,
            validate: def.validate,
        };
        let auth = spec
            .authenticate(text)
            .map_err(|e| format!("authenticate {}: {e}", def.file))?;
        let tensors = views
            .iter()
            .map(|&(span, dims)| Tensor::dense(span, dims))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("{}: {e}", def.file))?;
        binder
            .tpc_launch(handle, &auth, &tensors, scalars, space, Cache::Prefetch)
            .map_err(|e| format!("tpc_launch {}: {e}", def.file))
    }
}

pub(in crate::engine::nemochonk::cards) struct BankLauncher<'a> {
    pub(in crate::engine::nemochonk::cards) binder: &'a DagBinder<'a>,
    pub(in crate::engine::nemochonk::cards) bank: &'a KernelBank,
}

impl KernelLauncher for BankLauncher<'_> {
    fn launch(
        &self,
        kernel: K,
        views: &[(Span, &[u32])],
        scalars: &[u32],
        space: g2cf_exec::tpc::IndexSpace,
    ) -> Result<Launch, String> {
        self.bank
            .launch_table_k(self.binder, kernel, views, scalars, space)
    }
}

// ===========================================================================
// Transient scratch bump allocator (128-byte aligned inside `arena.scratch`)
// ===========================================================================

#[derive(Clone, Copy)]
pub(in crate::engine::nemochonk::cards) struct ScratchBump {
    base: Span,
    used: u64,
}

impl ScratchBump {
    pub(in crate::engine::nemochonk::cards) fn new(base: Span) -> Self {
        Self { base, used: 0 }
    }

    pub(in crate::engine::nemochonk::cards) fn alloc(&mut self, bytes: u64) -> Result<Span, String> {
        let aligned = self.used.next_multiple_of(CACHE_LINE);
        let span = self
            .base
            .subspan(aligned, bytes)
            .map_err(|e| {
                format!(
                    "stage scratch overflow allocating {bytes} B at {aligned} (cap {} B): {e}",
                    self.base.bytes()
                )
            })?;
        self.used = aligned
            .checked_add(bytes)
            .ok_or("scratch offset overflow")?
            .next_multiple_of(CACHE_LINE);
        Ok(span)
    }

    pub(in crate::engine::nemochonk::cards) fn take(&mut self, width: u32, rows: u32, elem_bytes: u64) -> Result<Span, String> {
        let bytes = u64::from(width)
            .checked_mul(u64::from(rows))
            .and_then(|n| n.checked_mul(elem_bytes))
            .ok_or("scratch tensor size overflow")?;
        self.alloc(bytes)
    }

    pub(in crate::engine::nemochonk::cards) fn remaining_bytes(&self) -> u64 {
        let aligned = self.used.next_multiple_of(CACHE_LINE);
        self.base.bytes().saturating_sub(aligned)
    }

    pub(in crate::engine::nemochonk::cards) fn remaining_span(&self) -> Result<Span, String> {
        let aligned = self.used.next_multiple_of(CACHE_LINE);
        let rem = self.base.bytes().saturating_sub(aligned);
        self.base
            .subspan(aligned, rem)
            .map_err(|e| format!("remaining_span: {e}"))
    }
}

fn submit(session: &mut DagSession, dags: &[&PreparedDag], streamed: bool) -> Result<(), String> {
    if streamed {
        session.run_sequence_streamed(dags).map(drop).map_err(|e| e.to_string())
    } else {
        session.run_sequence(dags).map(drop).map_err(|e| e.to_string())
    }
}

/// Host gap is measured from the preceding guarded sequence's return to
/// entry here, on this rank. It includes intervening CPU, IO and other ranks.
pub(super) struct SequenceTiming {
    pub(super) rank: usize,
    pub(super) marks: bool,
    pub(super) v2: bool,
    pub(super) last_return: Option<Instant>,
    pub(super) trace: Option<crate::engine::multi_card::step_trace::Trace>,
    pub(super) bucket: u32,
    pub(super) prepared: bool,
}

// Preserve existing exact-format window numbering. V2 also counts packed
// verification and the cached expert calls within a prompt tile.
fn timed_submission(name: &str, v2: bool) -> bool {
    name.starts_with("cached_decode_") || name.starts_with("cached_mtp_")
        || (v2 && (name.starts_with("packed_decode_") || name.starts_with("wide_moe_cached_")))
}

#[test]
fn v2_timing_counts_cached_experts_and_packed_steps_only_in_v2_windows() {
    for v2 in [false, true] {
        assert!(timed_submission("cached_decode_s2_T1", v2));
        assert!(timed_submission("cached_mtp_chain_d3", v2));
        assert_eq!(timed_submission("packed_decode_s1_M2_T8", v2), v2);
        assert_eq!(timed_submission("wide_moe_cached_blk3_T1024", v2), v2);
        assert!(!timed_submission("wide_moe_uncached_blk3_T1024", v2));
        assert!(!timed_submission("cached_prefill_plain_s0_T1024", v2));
    }
}

impl SequenceTiming {
    // TODO(proof #1217): a selected sequence executes once, in order, inside the ordinary SRAM guard. Never replay after a partial capture.
    fn submit(&mut self, s: &mut DagSession, name: &str, dags: &[&PreparedDag], streamed: bool) -> Result<(), String> {
        use crate::engine::direct_trace::{capture, mark_step, Split};
        if let Some(t) = &mut self.trace {
            // A worker runs one command at a time. Join the enclosed interval with that command.
            if name.starts_with("cached_decode_") || name.starts_with("cached_mtp_") {
                let decode = name.starts_with("cached_decode_");
                let bucket = if decode { self.bucket } else { 0 };
                let event = if !decode { "draft" } else if self.prepared { "decode_miss" } else { "decode_hit" };
                t.note(event, 0, u64::from(bucket), dags.len() as u64);
                submit(s, dags, streamed)?;
                t.note("return", 0, 0, 0);
                return Ok(());
            }
            return submit(s, dags, streamed);
        }
        let start = Instant::now();
        let gap = self.last_return.take().map(|prev| start.duration_since(prev));
        let marked = self.marks && mark_step().is_some();
        let mut total = Split::default();
        let mut lists = 0;
        if marked {
            for dag in dags {
                lists += usize::from(dag.split_queue_trace_pages().is_err());
                let (part, _) = capture(s, dag).map_err(|e| e.to_string())?;
                total.add(&part, 1);
            }
        } else {
            submit(s, dags, streamed)?;
        }
        let end = Instant::now();
        self.last_return = Some(end);
        let gap_ms = gap.map_or_else(|| "NA".to_owned(), |d| format!("{:.4}", d.as_secs_f64() * 1e3));
        let mut line = format!(
            "[PROFILE sequence stage {}] {name} programs={} wall_ms={:.4} host_gap_ms={gap_ms} marked={marked}",
            self.rank, dags.len(), (end - start).as_secs_f64() * 1e3,
        );
        if marked {
            // Split is in 50 MHz ticks. Queue coverage includes waits inside lists.
            let union = total.mme + total.tpc - total.both;
            line += &format!(" {total} queue_union_us={:.2} zero_engine_us={:.2} whole_lists={lists}",
                union as f64 / 50.0, total.idle as f64 / 50.0);
        }
        line.push('\n');
        write_stage_stderr_line(&line);
        Ok(())
    }
}
