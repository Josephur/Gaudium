//! The pair of MME compute cores of an open device: one owner, the modes it sets on both, and how it starts.
use super::*;

pub(super) const QUIET_WAIT: Duration = Duration::from_secs(2);
pub(super) const DEFAULT_CFG_TIMEOUT: Duration = Duration::from_millis(200);

/// Single-owner guard guaranteeing at most one live [`MmeCores`] handle exists per open device.
pub(super) static ACTIVE_SESSION: AtomicBool = AtomicBool::new(false);

/// Pair of verified Gaudi 2 MME compute Engine ARCs (`ARC31` + `ARC32`), owned exclusively by
/// `HpuDevice` (non-`Clone`, crate-private constructor, guarded by `ACTIVE_SESSION`).
pub struct MmeCores {
    pub(super) dcore0: Mutex<MmeCoreLink>, // ARC31, engine_index = 0
    pub(super) dcore2: Mutex<MmeCoreLink>, // ARC32, engine_index = 1
    pub(super) indirect_v2: bool,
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
    pub(super) fn check_boot_pair(c0: &MmeCoreLink, c2: &MmeCoreLink, expected: u32) -> Result<(), String> {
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
    pub(super) fn check_v2_pair(c0: &MmeCoreLink, c2: &MmeCoreLink, compact: bool) -> Result<(), String> {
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
    pub(super) fn configure_pair(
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
                || (compact && (!super::super::start::started().is_some_and(|s| s.is_compact())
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

pub(super) fn open_core(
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
pub fn start_for_device() -> Result<Option<MmeCores>, String> {
    let Some(staged) = super::super::start::started() else {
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
