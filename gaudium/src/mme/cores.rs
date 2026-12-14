//! Host client for Gaudi 2 MME Engine ARC firmware (ABI 1 with optional V2 buckets).
//!
//! Maps the 32 KiB DCCM of both MME compute cores (`ARC31` / `DCORE0_MME_0` and `ARC32` /
//! `DCORE2_MME_0`) via the shared `synapse::hw_block` helper, verifies the `G2M1` control block,
//! negotiates supported modes before publishing an indirect configuration, and
//! guarantees atomic passthrough restoration + admission closure during `HpuDevice::drop` before
//! HBM allocations are freed.

use std::ffi::c_int;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use g2cf_proto::mme_indirect::{
    validate_compact_pair, validate_ctrl_config, validate_v2_pair, G2cfMmeCtrlV1,
    CTRL_FLAG_COMPACT_BUCKETS,
};

use super::layout::{self as fw, ctrl};
use crate::synapse::hw_block::{map_hw_block, unmap_hw_block};
use crate::verified as v;

/// Configuration payload for `MODE_INDEXED`, `MODE_ROUTED` or `MODE_BUCKET_V2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndirectConfig {
    pub mode: u32,
    pub flags: u32,
    pub table_hbm_addr: u64,
    pub table_entries: u32,
    /// Byte offset inside the same 256 MiB window as `table_hbm_addr` (must be 0 if `MODE_INDEXED`).
    pub router_hbm_off: u32,
    /// Number of V1 `u16` router entries or V2 slots (must be 0 if `MODE_INDEXED`).
    pub router_entries: u32,
    pub wd_seq_start: u32,
    /// Exclusive upper bound (`0` = unbounded).
    pub wd_seq_end: u32,
    /// Optional DCORE Sync Manager SOB LBU address (must be 0 when `FLAG_ROUTER_SYNC_SOB` is unset).
    pub sync_sob_lbu_addr: u32,
}

impl IndirectConfig {
    /// Check the control payload before publication. The caller must still validate the
    /// backing allocations and the contents of each table, router and slot.
    pub fn validate(&self) -> Result<(), String> {
        if self.mode == fw::MODE_BUCKET_V2 {
            // TODO(rusty-bends-overhaul): Disjoint 64-byte tables and 4- or 32-byte slots fit one window.
            let ctrl = G2cfMmeCtrlV1 {
                mode: self.mode,
                flags: self.flags,
                table_hbm_addr_lo: self.table_hbm_addr as u32,
                table_hbm_addr_hi: (self.table_hbm_addr >> 32) as u32,
                table_entries: self.table_entries,
                router_hbm_off: self.router_hbm_off,
                router_entries: self.router_entries,
                wd_seq_start: self.wd_seq_start,
                wd_seq_end: self.wd_seq_end,
                sync_sob_lbu_addr: self.sync_sob_lbu_addr,
                ..Default::default()
            };
            validate_ctrl_config(&ctrl)
                .map_err(|code| format!("invalid V2 control block ({})", fw::fault_name(code)))?;
            if self.flags & fw::FLAG_ROUTER_SYNC_SOB == 0 && self.sync_sob_lbu_addr != 0 {
                return Err("V2 sync_sob_lbu_addr must be 0 without FLAG_ROUTER_SYNC_SOB".into());
            }
            return Ok(());
        }
        if self.mode != fw::MODE_INDEXED && self.mode != fw::MODE_ROUTED {
            return Err(format!("unsupported indirect mode {}", self.mode));
        }
        if (self.flags & !fw::FLAG_ALL_KNOWN) != 0 {
            return Err(format!(
                "unknown indirect control flags {:#x} (known mask {:#x})",
                self.flags,
                fw::FLAG_ALL_KNOWN
            ));
        }
        if !fw::hbm_prefix_ok(self.table_hbm_addr) {
            return Err(format!(
                "table HBM VA {:#x} lacks Gaudi 2 user HBM prefix {:#x}",
                self.table_hbm_addr,
                fw::HBM_HI_PREFIX
            ));
        }
        let table_off = self.table_hbm_addr % fw::HBM_WIN_SIZE;
        if !v::mme_region_in_window(
            table_off,
            u64::from(self.table_entries),
            fw::ENTRY_BYTES,
            fw::TABLE_ALIGN,
            fw::MAX_TABLE_ENTRIES,
            fw::HBM_WIN_SIZE,
        ) {
            return Err(format!(
                "table (off {table_off:#x}, {} entries) violates 256 MiB window/alignment/cap",
                self.table_entries
            ));
        }
        if self.mode == fw::MODE_INDEXED {
            if self.router_hbm_off != 0 || self.router_entries != 0 {
                return Err(format!(
                    "MODE_INDEXED requires router_hbm_off=0 and router_entries=0 (got off={:#x}, entries={})",
                    self.router_hbm_off, self.router_entries
                ));
            }
        } else {
            let r_off = u64::from(self.router_hbm_off);
            if !v::mme_region_in_window(
                r_off,
                u64::from(self.router_entries),
                fw::ROUTER_ELEM_BYTES,
                fw::ROUTER_ALIGN,
                fw::MAX_ROUTER_ENTRIES,
                fw::HBM_WIN_SIZE,
            ) {
                return Err(format!(
                    "router (off {r_off:#x}, {} entries) violates 256 MiB window/alignment/cap",
                    self.router_entries
                ));
            }
            let table_len = u64::from(self.table_entries) * fw::ENTRY_BYTES;
            let router_len = u64::from(self.router_entries) * fw::ROUTER_ELEM_BYTES;
            if !v::mme_no_overlap(table_off, table_len, r_off, router_len) {
                return Err(format!(
                    "table [{table_off:#x}, {:#x}) overlaps router [{r_off:#x}, {:#x})",
                    table_off + table_len,
                    r_off + router_len
                ));
            }
        }
        if !v::mme_wd_window_ok(u64::from(self.wd_seq_start), u64::from(self.wd_seq_end)) {
            return Err(format!(
                "invalid activation range [{}, {})",
                self.wd_seq_start, self.wd_seq_end
            ));
        }
        if (self.flags & fw::FLAG_ROUTER_SYNC_SOB) != 0 {
            let sob = u64::from(self.sync_sob_lbu_addr);
            let ok = fw::SM_SOB_LBU_BASES
                .iter()
                .any(|&base| v::mme_sob_in_range(sob, base, fw::SM_SOB_LBU_SPAN));
            if !ok {
                return Err(format!(
                    "sync SOB LBU address {sob:#x} is outside DCORE0..3 Sync Manager windows or unaligned"
                ));
            }
        } else if self.sync_sob_lbu_addr != 0 {
            return Err(format!(
                "sync_sob_lbu_addr ({:#x}) must be 0 when FLAG_ROUTER_SYNC_SOB is unset",
                self.sync_sob_lbu_addr
            ));
        }
        if (self.flags & fw::FLAG_WAIT_VIRT_TPC_SOB) != 0 && self.mode != fw::MODE_ROUTED {
            return Err("FLAG_WAIT_VIRT_TPC_SOB requires MODE_ROUTED".into());
        }
        Ok(())
    }
}

/// Live telemetry snapshot read from one MME Engine ARC's `g2cf_mme_ctrl_v1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CoreTelemetry {
    pub arc_num: u32,
    pub engine_index: u32,
    pub caps: u32,
    pub state: u32,
    pub fault_code: u32,
    pub mode: u32,
    pub heartbeat: u32,
    pub wd_seq: u32,
    pub patched_count: u32,
    pub skipped_count: u32,
    pub passthrough_count: u32,
}

/// Mapped DCCM link and verified session state for one MME Engine ARC (`ARC31` or `ARC32`).
pub struct MmeCoreLink {
    base: *mut u32,
    bytes: u64,
    mapped: bool,
    cfg_seq: u32,
    state: v::MmeCore,
    /// True if the last published `cfg_seq` asked firmware to activate indirection.
    pending_active: bool,
    /// True if the core was already in `MmeActive` before publishing the last `cfg_seq`.
    was_active_before_pending: bool,
    pub arc: u32,
    pub engine_index: u32,
    pub caps: u32,
    pub trouble: Option<String>,
}

// SAFETY: DCCM mappings are owned privately inside `MmeCores` behind `Mutex`es tied to `HpuDevice`.
unsafe impl Send for MmeCoreLink {}

impl MmeCoreLink {
    fn word_at(&self, off: u64) -> Option<usize> {
        let i = off / 4;
        (off % 4 == 0 && v::fr_obj_readable(i, 4, self.bytes))
            .then(|| v::fr_obj_offset(i, 4) as usize)
    }

    fn rd(&self, off: u64) -> u32 {
        match self.word_at(off) {
            // SAFETY: `fr_obj_readable` proves the 4-byte word lies within the mapped block.
            Some(o) => unsafe { (self.base as *const u8).add(o).cast::<u32>().read_volatile() },
            None => 0,
        }
    }

    fn wr(&self, off: u64, val: u32) {
        if let Some(o) = self.word_at(off) {
            // SAFETY: as in `rd`; mapping is read-write.
            unsafe { (self.base as *mut u8).add(o).cast::<u32>().write_volatile(val) }
        }
    }

    fn ctl(&self, field: u64) -> u32 {
        self.rd(fw::CTRL_OFF + field)
    }

    fn set_ctl(&self, field: u64, val: u32) {
        self.wr(fw::CTRL_OFF + field, val);
    }

    fn step(&mut self, e: v::MmeEvent) {
        self.state = v::mme_core_step(self.state, e);
    }

    fn fail(&mut self, e: v::MmeEvent, why: String) -> String {
        self.step(e);
        if self.trouble.is_none() {
            eprintln!("[gaudium] MME core ARC {} is out of use: {why}", self.arc);
            self.trouble = Some(why.clone());
        }
        why
    }

    /// Whether this core may accept a new indirect configuration.
    pub fn usable(&self) -> bool {
        v::mme_admits(self.state, v::MmeAsk::MmeAskConfigure)
    }

    /// Whether this core is verified not to read process HBM indirect memory.
    pub fn quiet(&self) -> bool {
        v::mme_quiet(self.state)
    }

    /// Reads the live monotonic activation counter (`WD_FENCE_AND_EXE` sequence number).
    pub fn wd_seq(&self) -> u32 {
        self.ctl(ctrl::WD_SEQ)
    }

    /// Captures a telemetry snapshot from the mapped DCCM control block.
    pub fn telemetry(&self) -> CoreTelemetry {
        CoreTelemetry {
            arc_num: self.ctl(ctrl::ARC_NUM),
            engine_index: self.ctl(ctrl::ENGINE_INDEX),
            caps: self.ctl(ctrl::CAPS),
            state: self.ctl(ctrl::STATE),
            fault_code: self.ctl(ctrl::FAULT_CODE),
            mode: self.ctl(ctrl::MODE),
            heartbeat: self.ctl(ctrl::HEARTBEAT),
            wd_seq: self.ctl(ctrl::WD_SEQ),
            patched_count: self.ctl(ctrl::PATCHED_COUNT),
            skipped_count: self.ctl(ctrl::SKIPPED_COUNT),
            passthrough_count: self.ctl(ctrl::PASSTHROUGH_COUNT),
        }
    }

    /// Verifies `G2M1` magic, ABI v1, required capabilities, `STATE_RUN`, matching ARC ID and
    /// engine index, zero fault code, and an advancing firmware heartbeat.
    fn verify(&mut self, want_engine_index: u32, staged_v2: bool) -> Result<(), String> {
        let magic = self.ctl(ctrl::MAGIC);
        if magic != fw::MAGIC {
            return Err(format!(
                "no G2M1 control block (found {magic:#x}): stock MME firmware is running"
            ));
        }
        let abi = self.ctl(ctrl::ABI_VERSION);
        if abi != fw::ABI_VERSION {
            return Err(format!(
                "MME firmware speaks ABI v{abi}, host expects v{}",
                fw::ABI_VERSION
            ));
        }
        let state = self.ctl(ctrl::STATE);
        if state != fw::STATE_RUN {
            return Err(format!(
                "MME firmware is in state {state:#x} (fault {} / {:#x})",
                fw::fault_name(self.ctl(ctrl::FAULT_CODE)),
                self.ctl(ctrl::FAULT_CODE)
            ));
        }
        let arc_num = self.ctl(ctrl::ARC_NUM);
        let eng_idx = self.ctl(ctrl::ENGINE_INDEX);
        if arc_num != self.arc || eng_idx != want_engine_index {
            return Err(format!(
                "core reports ARC {arc_num} engine_index {eng_idx}, expected ARC {} index {want_engine_index}",
                self.arc
            ));
        }
        let caps = self.ctl(ctrl::CAPS);
        if (caps & fw::CAP_INDIRECT_V2 != 0) != staged_v2 {
            return Err(format!(
                "MME firmware caps {caps:#x} disagree with staged image V2={staged_v2}"
            ));
        }
        if (caps & fw::CAP_REQUIRED) != fw::CAP_REQUIRED {
            return Err(format!(
                "MME firmware caps {caps:#x} missing required bits {:#x}",
                fw::CAP_REQUIRED
            ));
        }
        let fault = self.ctl(ctrl::FAULT_CODE);
        if fault != fw::FAULT_NONE {
            return Err(format!(
                "MME firmware already faulted ({}, {fault:#x})",
                fw::fault_name(fault)
            ));
        }
        let hb0 = self.ctl(ctrl::HEARTBEAT);
        let t0 = Instant::now();
        while self.ctl(ctrl::HEARTBEAT) == hb0 {
            if t0.elapsed() > Duration::from_millis(50) {
                return Err("MME firmware heartbeat did not advance".into());
            }
            std::hint::spin_loop();
        }
        self.caps = caps;
        self.engine_index = eng_idx;
        self.cfg_seq = self.ctl(ctrl::ACK_SEQ);
        self.step(v::MmeEvent::MmeEvVerified);
        Ok(())
    }

    /// Read the live identity and status fields used by the pinned pair validator.
    /// The owning session has already observed heartbeat progress in `verify`.
    fn v2_identity(&self) -> Result<G2cfMmeCtrlV1, String> {
        let live = G2cfMmeCtrlV1 {
            magic: self.ctl(ctrl::MAGIC),
            abi_version: self.ctl(ctrl::ABI_VERSION),
            caps: self.ctl(ctrl::CAPS),
            state: self.ctl(ctrl::STATE),
            arc_num: self.ctl(ctrl::ARC_NUM),
            engine_index: self.ctl(ctrl::ENGINE_INDEX),
            fault_code: self.ctl(ctrl::FAULT_CODE),
            cfg_seq: self.ctl(ctrl::CFG_SEQ),
            ack_seq: self.ctl(ctrl::ACK_SEQ),
            ack_status: self.ctl(ctrl::ACK_STATUS),
            ..Default::default()
        };
        if !self.usable() || live.caps != self.caps || live.cfg_seq != self.cfg_seq {
            return Err(format!("ARC {} lost its verified MME session", self.arc));
        }
        Ok(live)
    }

    fn publish_and_wait(&mut self, is_active: bool, timeout: Duration) -> Result<(), String> {
        self.was_active_before_pending = matches!(self.state, v::MmeCore::MmeActive);
        self.pending_active = is_active;
        self.cfg_seq = self.cfg_seq.wrapping_add(1);
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.set_ctl(ctrl::CFG_SEQ, self.cfg_seq);
        let t0 = Instant::now();
        let mut spins = 0u32;
        while self.ctl(ctrl::ACK_SEQ) != self.cfg_seq {
            if self.ctl(ctrl::STATE) == fw::STATE_FAULT {
                let why = format!(
                    "firmware faulted during cfg_seq {} (code={}, ecr={:#x}, eret={:#x}, efa={:#x})",
                    self.cfg_seq,
                    fw::fault_name(self.ctl(ctrl::FAULT_CODE)),
                    self.ctl(ctrl::F_ECR),
                    self.ctl(ctrl::F_ERET),
                    self.ctl(ctrl::F_EFA)
                );
                return Err(self.fail(v::MmeEvent::MmeEvTrouble, why));
            }
            if t0.elapsed() > timeout {
                return Err(self.fail(
                    v::MmeEvent::MmeEvSilent,
                    format!("no ack for cfg_seq {} within {timeout:?}", self.cfg_seq),
                ));
            }
            spins += 1;
            if spins > 64 {
                std::thread::sleep(Duration::from_micros(20));
            } else {
                std::hint::spin_loop();
            }
        }
        let status = self.ctl(ctrl::ACK_STATUS);
        if status != fw::FAULT_NONE {
            // Route immediate refusals through the same verified `mme_quiet_evidence` decision as
            // late refusals in `stop()`: a refusal from prior passthrough (or a firmware halt)
            // enters quiet `MmeFailed`, while a refusal from `MmeActive` enters unquiet `MmeLost`
            // so device teardown will not free HBM under an active table.
            let ev = if self.settled_quiet() {
                v::MmeEvent::MmeEvTrouble
            } else {
                v::MmeEvent::MmeEvSilent
            };
            return Err(self.fail(
                ev,
                format!(
                    "cfg_seq {} refused with status {} ({status:#x})",
                    self.cfg_seq,
                    fw::fault_name(status)
                ),
            ));
        }
        self.step(if is_active {
            v::MmeEvent::MmeEvActive
        } else {
            v::MmeEvent::MmeEvPassthrough
        });
        Ok(())
    }

    /// Transitions this core back to `MODE_PASSTHROUGH` with optional `flags` (e.g. `0` or
    /// `FLAG_RESET_ON_DISPATCH_ECB`) and waits for firmware acknowledgement.
    fn set_passthrough_with_flags(&mut self, flags: u32, timeout: Duration) -> Result<(), String> {
        if !v::mme_admits(self.state, v::MmeAsk::MmeAskRestore) {
            return Err(self
                .trouble
                .clone()
                .unwrap_or_else(|| "MME core is not in an admitted state for passthrough".into()));
        }
        self.set_ctl(ctrl::MODE, fw::MODE_PASSTHROUGH);
        self.set_ctl(ctrl::FLAGS, flags);
        self.set_ctl(ctrl::TABLE_LO, 0);
        self.set_ctl(ctrl::TABLE_HI, 0);
        self.set_ctl(ctrl::TABLE_ENTRIES, 0);
        self.set_ctl(ctrl::ROUTER_OFF, 0);
        self.set_ctl(ctrl::ROUTER_ENTRIES, 0);
        self.set_ctl(ctrl::WD_SEQ_START, 0);
        self.set_ctl(ctrl::WD_SEQ_END, 0);
        self.set_ctl(ctrl::SYNC_SOB_LBU_ADDR, 0);
        self.publish_and_wait(false, timeout)
    }

    /// Transitions this core back to `MODE_PASSTHROUGH` and waits for firmware acknowledgement.
    pub fn set_passthrough(&mut self, timeout: Duration) -> Result<(), String> {
        self.set_passthrough_with_flags(0, timeout)
    }

    /// Configures this core for `MODE_INDEXED` or `MODE_ROUTED` after verified bounds checks.
    pub fn configure(&mut self, cfg: &IndirectConfig, timeout: Duration) -> Result<(), String> {
        if cfg.mode == fw::MODE_BUCKET_V2 {
            return Err("MODE_BUCKET_V2 requires both verified MME cores".into());
        }
        self.preflight_configure(cfg)?;
        self.publish_config(cfg, timeout)
    }

    fn publish_config(&mut self, cfg: &IndirectConfig, timeout: Duration) -> Result<(), String> {
        self.set_ctl(ctrl::MODE, cfg.mode);
        self.set_ctl(ctrl::FLAGS, cfg.flags);
        self.set_ctl(ctrl::TABLE_LO, cfg.table_hbm_addr as u32);
        self.set_ctl(ctrl::TABLE_HI, (cfg.table_hbm_addr >> 32) as u32);
        self.set_ctl(ctrl::TABLE_ENTRIES, cfg.table_entries);
        self.set_ctl(ctrl::ROUTER_OFF, cfg.router_hbm_off);
        self.set_ctl(ctrl::ROUTER_ENTRIES, cfg.router_entries);
        self.set_ctl(ctrl::WD_SEQ_START, cfg.wd_seq_start);
        self.set_ctl(ctrl::WD_SEQ_END, cfg.wd_seq_end);
        self.set_ctl(ctrl::SYNC_SOB_LBU_ADDR, cfg.sync_sob_lbu_addr);
        self.publish_and_wait(true, timeout)
    }

    fn preflight_configure(&self, cfg: &IndirectConfig) -> Result<(), String> {
        if !v::mme_admits(self.state, v::MmeAsk::MmeAskConfigure) {
            return Err(self
                .trouble
                .clone()
                .unwrap_or_else(|| "MME core is not in an admitted state for configuration".into()));
        }
        cfg.validate()?;
        if (cfg.flags & fw::FLAG_ROUTER_SYNC_SOB) != 0 && (self.caps & fw::CAP_ROUTER_SYNC) == 0 {
            return Err(format!(
                "ARC {} firmware caps {:#x} lack CAP_ROUTER_SYNC",
                self.arc, self.caps
            ));
        }
        if (cfg.flags & fw::FLAG_WAIT_VIRT_TPC_SOB) != 0
            && (self.caps & fw::CAP_WAIT_VIRT_TPC_SOB) == 0
        {
            return Err(format!(
                "ARC {} firmware caps {:#x} lack CAP_WAIT_VIRT_TPC_SOB",
                self.arc, self.caps
            ));
        }
        Ok(())
    }

    /// Delegates the quietness decision over observed hardware/protocol facts to the verified
    /// [`v::mme_quiet_evidence`] predicate (`verified/mme_indirect.bend`):
    /// - firmware halted (`STATE_FAULT`), OR
    /// - `ack_seq == cfg_seq` with `FAULT_NONE` for a passthrough restore (`!pending_active`), OR
    /// - `ack_seq == cfg_seq` with refusal (`ack_status != 0`) from prior passthrough
    ///   (`!was_active_before_pending`).
    ///
    /// Both a late success ACK for an active indirect configuration and a refused restore from an
    /// active core return `false` because the firmware may still dereference host HBM.
    fn settled_quiet(&self) -> bool {
        let faulted = self.ctl(ctrl::STATE) == fw::STATE_FAULT;
        let ack_matched = self.ctl(ctrl::ACK_SEQ) == self.cfg_seq;
        let ack_ok = self.ctl(ctrl::ACK_STATUS) == fw::FAULT_NONE;
        v::mme_quiet_evidence(
            faulted,
            ack_matched,
            ack_ok,
            self.pending_active,
            self.was_active_before_pending,
        )
    }

    /// Restores `MODE_PASSTHROUGH`, permanently closes further command admission (`MmeEvStop`),
    /// and waits up to `wait` for any silent request to confirm quiescence. Returns `v::mme_quiet`.
    pub fn stop(&mut self, wait: Duration) -> bool {
        if v::mme_admits(self.state, v::MmeAsk::MmeAskRestore) {
            let _ = self.set_passthrough(Duration::from_millis(200));
        }
        // Close admission permanently when in passthrough (`MmePassthrough -> MmeStopped`); active
        // stays unquiet per `mme_stop_from_active_stays_unquiet`.
        self.step(v::MmeEvent::MmeEvStop);
        let t0 = Instant::now();
        loop {
            self.state = v::mme_settle(self.state, self.settled_quiet());
            if self.quiet() || t0.elapsed() > wait {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        self.quiet()
    }
}

impl Drop for MmeCoreLink {
    fn drop(&mut self) {
        if self.mapped {
            // SAFETY: `self.base`/`self.bytes` came from `map_hw_block`.
            unsafe { unmap_hw_block(self.base, self.bytes) };
        }
    }
}

const QUIET_WAIT: Duration = Duration::from_secs(2);
const DEFAULT_CFG_TIMEOUT: Duration = Duration::from_millis(200);

/// Single-owner guard guaranteeing at most one live [`MmeCores`] handle exists per open device.
static ACTIVE_SESSION: AtomicBool = AtomicBool::new(false);

/// Pair of verified Gaudi 2 MME compute Engine ARCs (`ARC31` + `ARC32`), owned exclusively by
/// `HpuDevice` (non-`Clone`, crate-private constructor, guarded by `ACTIVE_SESSION`).
pub struct MmeCores {
    dcore0: Mutex<MmeCoreLink>, // ARC31, engine_index = 0
    dcore2: Mutex<MmeCoreLink>, // ARC32, engine_index = 1
    indirect_v2: bool,
}

impl Drop for MmeCores {
    fn drop(&mut self) {
        ACTIVE_SESSION.store(false, Ordering::Release);
    }
}

impl MmeCores {
    /// Cached boot negotiation for planning. Publication rechecks both live controls.
    pub fn supports_indirect_v2(&self) -> bool {
        self.indirect_v2 && self.usable()
    }

    // TODO(rusty-bends-overhaul): Bind both verified sessions to the image before the first write.
    fn check_boot_pair(c0: &MmeCoreLink, c2: &MmeCoreLink, expected: u32) -> Result<(), String> {
        if [c0.caps, c2.caps] != [expected; 2] {
            return Err(format!(
                "MME staged image requires caps {expected:#x} on both cores, got {:#x} and {:#x}",
                c0.caps, c2.caps
            ));
        }
        // v2_identity also checks that neither of the verified masks has since changed.
        Self::check_v2_pair(c0, c2, expected & g2cf_proto::mme_indirect::CAP_COMPACT_BUCKETS != 0)
    }

    // TODO(rusty-bends-overhaul): Both live controls must belong to this session before mode 3.
    fn check_v2_pair(c0: &MmeCoreLink, c2: &MmeCoreLink, compact: bool) -> Result<(), String> {
        let pair = [c0.v2_identity()?, c2.v2_identity()?];
        let result = if compact {
            validate_compact_pair(&pair)
        } else {
            validate_v2_pair(&pair)
        };
        result.map_err(|code| format!("MME V2 pair refused ({})", fw::fault_name(code)))
    }

    /// Returns whether both MME cores are verified and usable.
    pub fn usable(&self) -> bool {
        let ok0 = self.dcore0.lock().is_ok_and(|c| c.usable());
        let ok2 = self.dcore2.lock().is_ok_and(|c| c.usable());
        ok0 && ok2
    }

    /// Returns whether both MME cores are usable and advertise `CAP_WAIT_VIRT_TPC_SOB`
    /// (required for autonomous on-card Wave MME planners).
    pub fn supports_wait_virt_tpc_sob(&self) -> bool {
        let ok0 = self
            .dcore0
            .lock()
            .is_ok_and(|c| c.usable() && (c.caps & fw::CAP_WAIT_VIRT_TPC_SOB) != 0);
        let ok2 = self
            .dcore2
            .lock()
            .is_ok_and(|c| c.usable() && (c.caps & fw::CAP_WAIT_VIRT_TPC_SOB) != 0);
        ok0 && ok2
    }

    /// Reads `(arc31_wd_seq, arc32_wd_seq)` from both DCCMs under fixed lock order.
    pub fn wd_seqs(&self) -> Result<(u32, u32), String> {
        let c0 = self
            .dcore0
            .lock()
            .map_err(|_| "ARC31 lock poisoned".to_string())?;
        let c2 = self
            .dcore2
            .lock()
            .map_err(|_| "ARC32 lock poisoned".to_string())?;
        Ok((c0.wd_seq(), c2.wd_seq()))
    }

    /// Captures telemetry from both MME Engine ARCs under fixed lock order.
    pub fn telemetry(&self) -> Result<[CoreTelemetry; 2], String> {
        let c0 = self
            .dcore0
            .lock()
            .map_err(|_| "ARC31 lock poisoned".to_string())?;
        let c2 = self
            .dcore2
            .lock()
            .map_err(|_| "ARC32 lock poisoned".to_string())?;
        Ok([c0.telemetry(), c2.telemetry()])
    }

    /// Restores both MME Engine ARCs to `MODE_PASSTHROUGH` atomically under both locks.
    pub fn set_passthrough(&self) -> Result<(), String> {
        let mut c0 = self
            .dcore0
            .lock()
            .map_err(|_| "ARC31 lock poisoned".to_string())?;
        let mut c2 = self
            .dcore2
            .lock()
            .map_err(|_| "ARC32 lock poisoned".to_string())?;
        let r0 = c0.set_passthrough(DEFAULT_CFG_TIMEOUT);
        let r2 = c2.set_passthrough(DEFAULT_CFG_TIMEOUT);
        r0.and(r2)
    }

    /// Transitions both MME Engine ARCs to `MODE_PASSTHROUGH` with `FLAG_RESET_ON_DISPATCH_ECB`
    /// so the next `DISPATCH_ECB_V3` launch resets both firmware `wd_seq` counters to `0`.
    pub fn set_passthrough_reset_on_dispatch(&self) -> Result<(), String> {
        let mut c0 = self
            .dcore0
            .lock()
            .map_err(|_| "ARC31 lock poisoned".to_string())?;
        let mut c2 = self
            .dcore2
            .lock()
            .map_err(|_| "ARC32 lock poisoned".to_string())?;
        let r0 = c0.set_passthrough_with_flags(fw::FLAG_RESET_ON_DISPATCH_ECB, DEFAULT_CFG_TIMEOUT);
        let r2 = c2.set_passthrough_with_flags(fw::FLAG_RESET_ON_DISPATCH_ECB, DEFAULT_CFG_TIMEOUT);
        r0.and(r2)
    }

    /// Configures both MME Engine ARCs for per-launch monolithic execution with
    /// `FLAG_RESET_ON_DISPATCH_ECB` and `[wd_seq_start=0, wd_seq_end=0)`. Every `DISPATCH_ECB_V3`
    /// resets the firmware `u32` `wd_seq` counter to `0`, preventing counter wraparound across
    /// arbitrarily long server lifetimes. Rolls back both usable cores on failure.
    pub fn configure_reset_per_launch(&self, base_cfg: &IndirectConfig) -> Result<(), String> {
        let mut c0 = self
            .dcore0
            .lock()
            .map_err(|_| "ARC31 lock poisoned".to_string())?;
        let mut c2 = self
            .dcore2
            .lock()
            .map_err(|_| "ARC32 lock poisoned".to_string())?;
        let mut cfg = *base_cfg;
        cfg.flags |= fw::FLAG_RESET_ON_DISPATCH_ECB;
        cfg.wd_seq_start = 0;
        cfg.wd_seq_end = 0;
        self.configure_pair(&mut c0, &mut c2, &cfg, &cfg)
    }

    /// Configures both MME Engine ARCs with a strictly bounded per-core window
    /// `[cur_seq, cur_seq + window_len)` (`window_len > 0` required to prevent unbounded `u32`
    /// `wd_seq` wraparound). Rolls back any admitted core to `MODE_PASSTHROUGH` if configuration
    /// fails and surfaces rollback failures rather than hiding them.
    pub fn configure_relative(
        &self,
        base_cfg: &IndirectConfig,
        window_len: u32,
    ) -> Result<(u32, u32), String> {
        if window_len == 0 {
            return Err(
                "configure_relative requires nonzero window_len (use configure_reset_per_launch for per-launch reset)"
                    .to_string(),
            );
        }
        let mut c0 = self
            .dcore0
            .lock()
            .map_err(|_| "ARC31 lock poisoned".to_string())?;
        let mut c2 = self
            .dcore2
            .lock()
            .map_err(|_| "ARC32 lock poisoned".to_string())?;
        let seq0 = c0.wd_seq();
        let seq2 = c2.wd_seq();
        let mut cfg0 = *base_cfg;
        cfg0.wd_seq_start = seq0;
        cfg0.wd_seq_end = seq0
            .checked_add(window_len)
            .ok_or_else(|| "ARC31 wd_seq window overflow".to_string())?;
        let mut cfg2 = *base_cfg;
        cfg2.wd_seq_start = seq2;
        cfg2.wd_seq_end = seq2
            .checked_add(window_len)
            .ok_or_else(|| "ARC32 wd_seq window overflow".to_string())?;
        self.configure_pair(&mut c0, &mut c2, &cfg0, &cfg2)?;
        Ok((seq0, seq2))
    }

    /// Both locks stay held from preflight through acknowledgement or rollback.
    fn configure_pair(
        &self,
        c0: &mut MmeCoreLink,
        c2: &mut MmeCoreLink,
        cfg0: &IndirectConfig,
        cfg2: &IndirectConfig,
    ) -> Result<(), String> {
        c0.preflight_configure(cfg0)
            .map_err(|e| format!("ARC31 preflight failed: {e}"))?;
        c2.preflight_configure(cfg2)
            .map_err(|e| format!("ARC32 preflight failed: {e}"))?;
        if cfg0.mode != cfg2.mode {
            return Err("MME cores require matching indirect modes".into());
        }
        if cfg0.mode == fw::MODE_BUCKET_V2 {
            if !self.indirect_v2 {
                return Err("MODE_BUCKET_V2 requires a pinned image and CAP_INDIRECT_V2".into());
            }
            let compact = cfg0.flags & CTRL_FLAG_COMPACT_BUCKETS != 0;
            if compact != (cfg2.flags & CTRL_FLAG_COMPACT_BUCKETS != 0)
                || (compact && (!super::start::started().is_some_and(|s| s.is_compact())
                    || cfg0 != cfg2))
            {
                return Err("compact buckets require a pinned image and identical controls".into());
            }
            Self::check_v2_pair(c0, c2, compact)?;
        }

        let result = c0
            .publish_config(cfg0, DEFAULT_CFG_TIMEOUT)
            .map_err(|e| format!("ARC31 configure failed: {e}"))
            .and_then(|()| {
                c2.publish_config(cfg2, DEFAULT_CFG_TIMEOUT)
                    .map_err(|e| format!("ARC32 configure failed: {e}"))
            });
        result.map_err(|mut error| {
            for core in [c0, c2] {
                if core.usable() {
                    if let Err(e) = core.set_passthrough(DEFAULT_CFG_TIMEOUT) {
                        error.push_str(&format!("; ARC{} rollback failed ({e})", core.arc));
                    }
                }
            }
            error
        })
    }

    /// Restores both cores to `MODE_PASSTHROUGH` and closes admission permanently while holding
    /// both locks together, during `HpuDevice::drop` (after all streams drained and before any
    /// HBM allocation is freed). Returns whether BOTH cores are proven quiet.
    #[must_use]
    pub fn stop(&self) -> bool {
        let Ok(mut c0) = self.dcore0.lock() else {
            return false;
        };
        let Ok(mut c2) = self.dcore2.lock() else {
            return false;
        };
        let q0 = c0.stop(QUIET_WAIT);
        let q2 = c2.stop(QUIET_WAIT);
        q0 && q2
    }
}

fn open_core(
    fd: c_int,
    arc: u32,
    want_engine_index: u32,
    staged_v2: bool,
) -> Result<MmeCoreLink, String> {
    let addr = fw::dccm_block(arc).ok_or_else(|| format!("ARC {arc} is not an MME compute core"))?;
    let (base, bytes) = map_hw_block(fd, addr, fw::DCCM_BYTES)?;
    let mut link = MmeCoreLink {
        base,
        bytes,
        mapped: true,
        cfg_seq: 0,
        state: v::MmeCore::MmeOff,
        pending_active: false,
        was_active_before_pending: false,
        arc,
        engine_index: want_engine_index,
        caps: 0,
        trouble: None,
    };
    link.verify(want_engine_index, staged_v2)?;
    Ok(link)
}

/// Probes `ARC31` (`DCORE0_MME_0`) and `ARC32` (`DCORE2_MME_0`) immediately after device acquire
/// when `--mme-firmware` was staged. Crate-private and guarded by `ACTIVE_SESSION` so only
/// `HpuDevice::open_gaudi2_with_teardown` can own the active session.
pub(crate) fn start_for_device() -> Result<Option<MmeCores>, String> {
    let Some(staged) = super::start::started() else {
        return Ok(None);
    };
    let fd = crate::synapse::flight_recorder::find_device_fd()
        .ok_or("no single open device file")?;
    let indirect_v2 = staged.is_v2();
    let open = || -> Result<_, String> {
        let c0 = open_core(fd, fw::ARC_DCORE0, 0, indirect_v2)
            .map_err(|e| format!("ARC31 (DCORE0_MME_0): {e}"))?;
        let c2 = open_core(fd, fw::ARC_DCORE2, 1, indirect_v2)
            .map_err(|e| format!("ARC32 (DCORE2_MME_0): {e}"))?;
        if let Some(expected) = staged.expected_caps() {
            MmeCores::check_boot_pair(&c0, &c2, expected)?;
        }
        Ok((c0, c2))
    };
    // Failure before constructing MmeCores releases our claim here. Once
    // constructed, its Drop owns the claim even if passthrough fails.
    ACTIVE_SESSION
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .map_err(|_| "an MME ARC session is already active")?;
    let (c0, c2) = open().inspect_err(|_| ACTIVE_SESSION.store(false, Ordering::Release))?;
    let caps = [c0.caps, c2.caps];
    let pair = MmeCores {
        dcore0: Mutex::new(c0),
        dcore2: Mutex::new(c2),
        indirect_v2,
    };
    // Authenticate both cores before the first write. Restoring passthrough clears the
    // firmware's fault and acknowledgement status, which the V2 check above must see.
    pair.set_passthrough().map_err(|e| format!("initial passthrough failed ({e})"))?;
    let protocol = if indirect_v2 { "V1+V2" } else { "V1" };
    eprintln!(
        "[gaudium] MME cores: G2CF_MME_INDIRECT_{protocol} verified on ARC {} (caps={:#x}) and ARC {} (caps={:#x}); MODE_PASSTHROUGH active",
        fw::ARC_DCORE0, caps[0], fw::ARC_DCORE2, caps[1]
    );
    Ok(Some(pair))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_link(mem: &mut Vec<u32>, arc: u32, idx: u32) -> MmeCoreLink {
        MmeCoreLink {
            base: mem.as_mut_ptr(),
            bytes: (mem.len() * 4) as u64,
            mapped: false,
            cfg_seq: 0,
            state: v::MmeCore::MmePassthrough,
            pending_active: false,
            was_active_before_pending: false,
            arc,
            engine_index: idx,
            caps: fw::CAP_REQUIRED | fw::CAP_ROUTER_SYNC,
            trouble: None,
        }
    }

    fn sample_routed_cfg() -> IndirectConfig {
        IndirectConfig {
            mode: fw::MODE_ROUTED,
            flags: fw::FLAG_ROUTER_SYNC_SOB,
            table_hbm_addr: 0x1001_6000_2000_0000,
            table_entries: 64,
            router_hbm_off: 64 * 32,
            router_entries: 128,
            wd_seq_start: 10,
            wd_seq_end: 0,
            sync_sob_lbu_addr: 0xF410_0100,
        }
    }

    fn bucket_cfg() -> IndirectConfig {
        IndirectConfig {
            mode: fw::MODE_BUCKET_V2,
            flags: fw::FLAG_WAIT_VIRT_TPC_SOB,
            router_hbm_off: 64 * 64,
            sync_sob_lbu_addr: 0,
            ..sample_routed_cfg()
        }
    }

    fn fake_core(mem: &mut Vec<u32>, arc: u32, index: u32, caps: u32) -> MmeCoreLink {
        let mut core = fake_link(mem, arc, index);
        core.caps = caps;
        core.set_ctl(ctrl::MAGIC, fw::MAGIC);
        core.set_ctl(ctrl::ABI_VERSION, fw::ABI_VERSION);
        core.set_ctl(ctrl::CAPS, caps);
        core.set_ctl(ctrl::STATE, fw::STATE_RUN);
        core.set_ctl(ctrl::ARC_NUM, arc);
        core.set_ctl(ctrl::ENGINE_INDEX, index);
        core
    }

    #[test]
    fn v2_requires_disjoint_aligned_full_stride_windows() {
        let cfg = bucket_cfg();
        assert_eq!(cfg.validate(), Ok(()));
        let end = fw::HBM_WIN_SIZE as u32 - cfg.router_entries * 32;
        let mut last = cfg;
        last.router_hbm_off = end;
        assert!(last.validate().is_ok());
        let rejects = |edit: fn(&mut IndirectConfig)| {
            let mut bad = cfg;
            edit(&mut bad);
            assert!(bad.validate().is_err(), "accepted {bad:?}");
        };
        rejects(|c| c.table_hbm_addr += 32);
        rejects(|c| c.table_hbm_addr &= 0xffff_ffff);
        rejects(|c| c.router_hbm_off = 64 * 32);
        rejects(|c| c.router_hbm_off += 2);
        rejects(|c| c.router_hbm_off = fw::HBM_WIN_SIZE as u32 - 32);
        rejects(|c| c.router_entries = 0);
        rejects(|c| c.router_entries = 65_537);
        rejects(|c| c.table_entries = 65_537);
        rejects(|c| c.flags = 0x20);
        rejects(|c| c.sync_sob_lbu_addr = 0xf410_0100);
        rejects(|c| c.wd_seq_end = c.wd_seq_start);
        assert_eq!(fw::fault_name(9), "bad_bucket");
        assert_eq!(fw::fault_name(10), "bad_bias");
    }

    #[test]
    fn boot_binds_both_cores_to_the_image_even_if_both_support_compact() {
        let mut a = vec![0; (fw::DCCM_BYTES / 4) as usize];
        let mut b = a.clone();
        for expected in [0xff, 0x1ff, 0x7ff] {
            for first in [0xff, 0x1ff, 0x3ff, 0x7ff, 0x1fff] {
                for second in [0xff, 0x1ff, 0x3ff, 0x7ff, 0x1fff] {
                    let c0 = fake_core(&mut a, 31, 0, first);
                    let c2 = fake_core(&mut b, 32, 1, second);
                    let before = (a.clone(), b.clone());
                    assert_eq!(
                        MmeCores::check_boot_pair(&c0, &c2, expected).is_ok(),
                        first == expected && second == expected
                    );
                    assert_eq!((&a, &b), (&before.0, &before.1));
                }
            }
        }
    }

    #[test]
    fn compact_needs_both_capabilities_the_correct_pin_and_the_short_slot_stride() {
        let mut a = vec![0; (fw::DCCM_BYTES / 4) as usize];
        let mut b = a.clone();
        let c0 = fake_core(&mut a, 31, 0, 0x1ff);
        let old = fake_core(&mut b, 32, 1, 0xff);
        assert!(MmeCores::check_v2_pair(&c0, &old, true).is_err());
        assert!(MmeCores::check_v2_pair(&c0, &old, false).is_ok());
        let c2 = fake_core(&mut b, 32, 1, 0x1ff);
        assert!(MmeCores::check_v2_pair(&c0, &c2, true).is_ok());
        let mut cfg = bucket_cfg();
        cfg.router_hbm_off = fw::HBM_WIN_SIZE as u32 - 4 * cfg.router_entries;
        assert!(cfg.validate().is_err());
        cfg.flags |= CTRL_FLAG_COMPACT_BUCKETS;
        cfg.validate().unwrap();
        cfg.table_entries = 513;
        assert!(cfg.validate().is_err());
        cfg.table_entries = 64;
        let pair = MmeCores {
            dcore0: Mutex::new(c0),
            dcore2: Mutex::new(c2),
            indirect_v2: true,
        };
        assert!(pair.configure_reset_per_launch(&cfg).is_err());
        assert_eq!(pair.dcore0.lock().unwrap().ctl(ctrl::CFG_SEQ), 0);
        assert_eq!(pair.dcore2.lock().unwrap().ctl(ctrl::CFG_SEQ), 0);
    }

    #[test]
    fn v2_requires_the_pinned_image_and_two_live_cores_before_either_write() {
        let mut a = vec![0; (fw::DCCM_BYTES / 4) as usize];
        let mut b = a.clone();
        let mut c0 = fake_core(&mut a, 31, 0, 0xff);
        let c2 = fake_core(&mut b, 32, 1, 0xff);
        assert!(c0.verify(0, false).unwrap_err().contains("staged image"));
        assert!(c0.configure(&bucket_cfg(), Duration::ZERO).is_err());
        assert_eq!(MmeCores::check_v2_pair(&c0, &c2, false), Ok(()));
        let pair = MmeCores {
            dcore0: Mutex::new(c0),
            dcore2: Mutex::new(c2),
            indirect_v2: true,
        };
        assert!(pair.supports_indirect_v2());
        for (field, bad) in [
            (ctrl::MAGIC, 0),
            (ctrl::ABI_VERSION, 2),
            (ctrl::ARC_NUM, 31),
            (ctrl::ENGINE_INDEX, 0),
            (ctrl::STATE, fw::STATE_FAULT),
            (ctrl::FAULT_CODE, fw::FAULT_BAD_MODE),
            (ctrl::CAPS, 0x7f),
            (ctrl::CFG_SEQ, 1),
            (ctrl::ACK_SEQ, 1),
            (ctrl::ACK_STATUS, fw::FAULT_BAD_MODE),
        ] {
            let prev = pair.dcore2.lock().unwrap().ctl(field);
            pair.dcore2.lock().unwrap().set_ctl(field, bad);
            let before = (a.clone(), b.clone());
            assert!(pair.configure_reset_per_launch(&bucket_cfg()).is_err());
            assert!(pair.configure_relative(&bucket_cfg(), 1).is_err());
            assert_eq!((&a, &b), (&before.0, &before.1));
            pair.dcore2.lock().unwrap().set_ctl(field, prev);
        }
    }

    #[test]
    fn legacy_pair_keeps_v1_wave_without_bucket_admission() {
        let mut a = vec![0; (fw::DCCM_BYTES / 4) as usize];
        let mut b = a.clone();
        let c0 = fake_core(&mut a, 31, 0, 0x7f);
        let c2 = fake_core(&mut b, 32, 1, 0x7f);
        assert!(MmeCores::check_v2_pair(&c0, &c2, false).is_err());
        let pair = MmeCores {
            dcore0: Mutex::new(c0),
            dcore2: Mutex::new(c2),
            indirect_v2: false,
        };
        assert!(!pair.supports_indirect_v2());
        assert!(pair.supports_wait_virt_tpc_sob());
        assert!(pair.configure_reset_per_launch(&bucket_cfg()).is_err());
        assert!(pair.configure_relative(&bucket_cfg(), 1).is_err());
        for core in [&pair.dcore0, &pair.dcore2] {
            let link = core.lock().unwrap();
            assert_eq!(link.ctl(ctrl::CFG_SEQ), 0);
            link.set_ctl(ctrl::ACK_SEQ, 1);
        }
        let routed = sample_routed_cfg();
        pair.configure_reset_per_launch(&routed).unwrap();
        for core in [&pair.dcore0, &pair.dcore2] {
            let link = core.lock().unwrap();
            assert_eq!(link.ctl(ctrl::MODE), fw::MODE_ROUTED);
            assert_eq!(
                link.ctl(ctrl::FLAGS),
                routed.flags | fw::FLAG_RESET_ON_DISPATCH_ECB
            );
            link.set_ctl(ctrl::ACK_SEQ, 2);
        }
        assert_eq!(pair.configure_relative(&routed, 3), Ok((0, 0)));
    }

    #[test]
    fn dccm_block_addresses_match_gaudi2_register_map() {
        assert_eq!(fw::dccm_block(31), Some(0x1000_007F_FC0C_0000));
        assert_eq!(fw::dccm_block(32), Some(0x1000_007F_FC4C_0000));
        assert_eq!(fw::dccm_block(30), None);
        assert_eq!(fw::dccm_block(33), None);
    }

    #[test]
    fn indirect_config_validation_enforces_all_abi_constraints() {
        let good = sample_routed_cfg();
        assert_eq!(good.validate(), Ok(()));

        let mut bad_flags = good;
        bad_flags.flags |= 1 << 31;
        assert!(bad_flags.validate().unwrap_err().contains("unknown"));

        let mut bad_prefix = good;
        bad_prefix.table_hbm_addr = 0x0000_0000_2000_0000;
        assert!(bad_prefix.validate().unwrap_err().contains("prefix"));

        let mut bad_overlap = good;
        bad_overlap.router_hbm_off = 64;
        assert!(bad_overlap.validate().unwrap_err().contains("overlaps"));

        let mut bad_wd = good;
        bad_wd.wd_seq_start = 10;
        bad_wd.wd_seq_end = 10;
        assert!(bad_wd.validate().unwrap_err().contains("activation range"));

        let mut bad_sob = good;
        bad_sob.sync_sob_lbu_addr = 0xF410_0102;
        assert!(bad_sob.validate().unwrap_err().contains("SOB"));

        let mut stray_sob = good;
        stray_sob.flags = 0;
        stray_sob.sync_sob_lbu_addr = 0xF410_0100;
        assert!(stray_sob.validate().unwrap_err().contains("must be 0"));

        let mut bad_idx_rtr = good;
        bad_idx_rtr.mode = fw::MODE_INDEXED;
        bad_idx_rtr.flags = 0;
        bad_idx_rtr.sync_sob_lbu_addr = 0;
        assert!(bad_idx_rtr.validate().unwrap_err().contains("MODE_INDEXED"));
    }

    #[test]
    fn late_ack_for_active_config_does_not_mark_core_quiet() {
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut link = fake_link(&mut mem, 31, 0);
        let mut cfg = sample_routed_cfg();
        cfg.flags = 0;
        cfg.sync_sob_lbu_addr = 0;
        // Activation times out -> MmeLost.
        let err = link.configure(&cfg, Duration::from_millis(5)).unwrap_err();
        assert!(err.contains("no ack"), "{err}");
        assert!(!link.usable() && !link.quiet());

        // Late SUCCESS ACK for the active config proves firmware installed the table -> NOT quiet!
        let seq = link.cfg_seq;
        link.set_ctl(ctrl::ACK_STATUS, fw::FAULT_NONE);
        link.set_ctl(ctrl::ACK_SEQ, seq);
        assert!(!link.stop(Duration::from_millis(5)));
        assert!(!link.quiet());

        // Only a refusal (from prior passthrough) or a firmware fault confirms quiescence.
        link.set_ctl(ctrl::STATE, fw::STATE_FAULT);
        assert!(link.stop(Duration::from_millis(5)));
        assert!(link.quiet() && !link.usable());
    }

    #[test]
    fn late_ack_for_passthrough_restore_settles_quiet_and_stop_closes_admission() {
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut link = fake_link(&mut mem, 31, 0);
        let err = link.set_passthrough(Duration::from_millis(5)).unwrap_err();
        assert!(err.contains("no ack"), "{err}");
        assert!(!link.usable() && !link.quiet());

        let seq = link.cfg_seq;
        link.set_ctl(ctrl::ACK_STATUS, fw::FAULT_NONE);
        link.set_ctl(ctrl::ACK_SEQ, seq);
        assert!(link.stop(Duration::from_millis(5)));
        assert!(link.quiet() && !link.usable());
    }

    #[test]
    fn refused_restore_from_active_mode_never_marks_core_quiet() {
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut link = fake_link(&mut mem, 31, 0);
        link.state = v::MmeCore::MmeActive;
        // Restore to passthrough times out -> MmeLost with was_active_before_pending == true.
        let err = link.set_passthrough(Duration::from_millis(5)).unwrap_err();
        assert!(err.contains("no ack"), "{err}");
        assert!(!link.quiet());

        // Late REFUSAL for the passthrough restore leaves the core active -> must NOT mark quiet!
        let seq = link.cfg_seq;
        link.set_ctl(ctrl::ACK_STATUS, fw::FAULT_BAD_MODE);
        link.set_ctl(ctrl::ACK_SEQ, seq);
        assert!(!link.stop(Duration::from_millis(5)));
        assert!(!link.quiet() && !link.usable());
    }

    #[test]
    fn immediate_refusal_from_active_mode_never_marks_core_quiet() {
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut link = fake_link(&mut mem, 31, 0);
        link.state = v::MmeCore::MmeActive;
        // Pre-populate immediate refusal for next cfg_seq (1) before calling set_passthrough():
        link.set_ctl(ctrl::ACK_STATUS, fw::FAULT_BAD_MODE);
        link.set_ctl(ctrl::ACK_SEQ, 1);
        let err = link.set_passthrough(Duration::from_millis(20)).unwrap_err();
        assert!(err.contains("refused"), "{err}");
        assert!(!link.quiet() && !link.usable());
        assert!(!link.stop(Duration::from_millis(5)));
        assert!(!link.quiet());
    }

    #[test]
    fn immediate_refusal_from_passthrough_marks_core_failed_and_quiet() {
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut link = fake_link(&mut mem, 31, 0);
        let mut cfg = sample_routed_cfg();
        cfg.flags = 0;
        cfg.sync_sob_lbu_addr = 0;
        // Pre-populate immediate refusal for next cfg_seq (1) while in MmePassthrough:
        link.set_ctl(ctrl::ACK_STATUS, fw::FAULT_BAD_MODE);
        link.set_ctl(ctrl::ACK_SEQ, 1);
        let err = link.configure(&cfg, Duration::from_millis(20)).unwrap_err();
        assert!(err.contains("refused"), "{err}");
        assert!(link.quiet() && !link.usable());
    }

    #[test]
    fn stop_on_passthrough_link_permanently_closes_command_admission() {
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut link = fake_link(&mut mem, 31, 0);
        // Simulate instant firmware ACK for passthrough inside stop():
        link.set_ctl(ctrl::ACK_SEQ, 1);
        link.set_ctl(ctrl::ACK_STATUS, fw::FAULT_NONE);
        assert!(link.stop(Duration::from_millis(5)));
        assert!(link.quiet());
        assert!(!link.usable(), "stop() must close command admission");
    }

    #[test]
    fn router_sync_flag_requires_negotiated_capability() {
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut link = fake_link(&mut mem, 31, 0);
        link.caps = fw::CAP_REQUIRED; // omits CAP_ROUTER_SYNC
        let err = link
            .configure(&sample_routed_cfg(), Duration::from_millis(5))
            .unwrap_err();
        assert!(err.contains("CAP_ROUTER_SYNC"), "{err}");
    }

    #[test]
    fn wait_virt_tpc_sob_requires_routed_mode_and_capability() {
        let mut cfg = sample_routed_cfg();
        cfg.flags = fw::FLAG_WAIT_VIRT_TPC_SOB;
        cfg.sync_sob_lbu_addr = 0;
        assert!(cfg.validate().is_ok());

        let mut indexed = cfg;
        indexed.mode = fw::MODE_INDEXED;
        indexed.router_hbm_off = 0;
        indexed.router_entries = 0;
        assert!(indexed.validate().unwrap_err().contains("MODE_ROUTED"));

        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut link = fake_link(&mut mem, 31, 0);
        link.caps = fw::CAP_REQUIRED | fw::CAP_ROUTER_SYNC; // omits CAP_WAIT_VIRT_TPC_SOB
        let err = link.configure(&cfg, Duration::from_millis(5)).unwrap_err();
        assert!(err.contains("CAP_WAIT_VIRT_TPC_SOB"), "{err}");
    }

    #[test]
    fn fault_during_wait_marks_core_failed_and_quiet() {
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut link = fake_link(&mut mem, 32, 1);
        link.set_ctl(ctrl::STATE, fw::STATE_FAULT);
        link.set_ctl(ctrl::FAULT_CODE, fw::FAULT_EXCEPTION);
        link.set_ctl(ctrl::F_ECR, 0x20000);
        let err = link.set_passthrough(Duration::from_millis(20)).unwrap_err();
        assert!(err.contains("faulted") && err.contains("0x20000"), "{err}");
        assert!(!link.usable() && link.quiet());
    }
}
