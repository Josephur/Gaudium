//! The link to one MME compute core: its control block, the commands and their acknowledgement.
use super::*;

/// Mapped DCCM link and verified session state for one MME Engine ARC (`ARC31` or `ARC32`).
pub struct MmeCoreLink {
    pub(super) base: *mut u32,
    pub(super) bytes: u64,
    pub(super) mapped: bool,
    pub(super) cfg_seq: u32,
    pub(super) state: v::MmeCore,
    /// True if the last published `cfg_seq` asked firmware to activate indirection.
    pub(super) pending_active: bool,
    /// True if the core was already in `MmeActive` before publishing the last `cfg_seq`.
    pub(super) was_active_before_pending: bool,
    pub arc: u32,
    pub engine_index: u32,
    pub caps: u32,
    pub trouble: Option<String>,
}

// SAFETY: DCCM mappings are owned privately inside `MmeCores` behind `Mutex`es tied to `HpuDevice`.
unsafe impl Send for MmeCoreLink {}

impl MmeCoreLink {
    pub(super) fn word_at(&self, off: u64) -> Option<usize> {
        let i = off / 4;
        (off % 4 == 0 && v::fr_obj_readable(i, 4, self.bytes))
            .then(|| v::fr_obj_offset(i, 4) as usize)
    }

    pub(super) fn rd(&self, off: u64) -> u32 {
        match self.word_at(off) {
            // SAFETY: `fr_obj_readable` proves the 4-byte word lies within the mapped block.
            Some(o) => unsafe { (self.base as *const u8).add(o).cast::<u32>().read_volatile() },
            None => 0,
        }
    }

    pub(super) fn wr(&self, off: u64, val: u32) {
        if let Some(o) = self.word_at(off) {
            // SAFETY: as in `rd`; mapping is read-write.
            unsafe { (self.base as *mut u8).add(o).cast::<u32>().write_volatile(val) }
        }
    }

    pub(super) fn ctl(&self, field: u64) -> u32 {
        self.rd(fw::CTRL_OFF + field)
    }

    pub(super) fn set_ctl(&self, field: u64, val: u32) {
        self.wr(fw::CTRL_OFF + field, val);
    }

    pub(super) fn step(&mut self, e: v::MmeEvent) {
        self.state = v::mme_core_step(self.state, e);
    }

    pub(super) fn fail(&mut self, e: v::MmeEvent, why: String) -> String {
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
    pub(super) fn verify(&mut self, want_engine_index: u32, staged_v2: bool) -> Result<(), String> {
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
    pub(super) fn v2_identity(&self) -> Result<G2cfMmeCtrlV1, String> {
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

    pub(super) fn publish_and_wait(&mut self, is_active: bool, timeout: Duration) -> Result<(), String> {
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
    pub(super) fn set_passthrough_with_flags(&mut self, flags: u32, timeout: Duration) -> Result<(), String> {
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

    pub(super) fn publish_config(&mut self, cfg: &IndirectConfig, timeout: Duration) -> Result<(), String> {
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

    pub(super) fn preflight_configure(&self, cfg: &IndirectConfig) -> Result<(), String> {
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
    /// [`v::mme_quiet_evidence`] predicate (`gaudium/decisions/src/mme_indirect.rs`):
    /// - firmware halted (`STATE_FAULT`), OR
    /// - `ack_seq == cfg_seq` with `FAULT_NONE` for a passthrough restore (`!pending_active`), OR
    /// - `ack_seq == cfg_seq` with refusal (`ack_status != 0`) from prior passthrough
    ///   (`!was_active_before_pending`).
    ///
    /// Both a late success ACK for an active indirect configuration and a refused restore from an
    /// active core return `false` because the firmware may still dereference host HBM.
    pub(super) fn settled_quiet(&self) -> bool {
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
