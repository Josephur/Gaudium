//! Device-trace windows (`--profile-steps`) of an engine's prefill, decode and batched launches,
//! shared by the engines that trace their launches (Qwen4, Inkling 2).

use crate::synapse::device::HpuDevice;
use crate::synapse::profiler::{dump_tsv, summarize, Profiler};

pub(crate) struct ProfRt {
    pub prof: Profiler,
    /// The engine's name in the report lines.
    label: &'static str,
    pub request: u64,
    started: bool,
    open_at: u64,
    lane_launches: u64,
    lane_open: bool,
}

impl ProfRt {
    pub fn new(prof: Profiler, label: &'static str) -> Self {
        Self {
            prof,
            label,
            request: 0,
            started: false,
            open_at: 0,
            lane_launches: 0,
            lane_open: false,
        }
    }

    pub fn begin_request(&mut self) {
        if self.started {
            self.request += 1;
        }
        self.started = true;
    }

    fn report(&mut self, dev: &HpuDevice, upto: u64) -> Result<(), String> {
        // SAFETY: compute stream belongs to `dev`.
        unsafe { dev.sync_stream(dev.compute_stream()) }
            .map_err(|e| format!("profile: drain before stop: {e}"))?;
        let Some((w, events)) = self.prof.stop().map_err(|e| format!("profile stop: {e}"))? else {
            return Ok(());
        };
        let launches = upto.min(w.last + 1).saturating_sub(self.open_at);
        let phase = if w.prefill { "prefill" } else { "decode" };
        eprintln!(
            "[profile] {} request {} {phase} launches {}-{} (a profiled run is not a timing result)",
            self.label,
            w.request,
            w.first,
            w.first + launches.saturating_sub(1)
        );
        eprint!("{}", summarize(&events, launches));
        if let Some(path) = &w.dump {
            match std::fs::write(path, dump_tsv(&events)) {
                Ok(()) => eprintln!("[profile] events written to {}", path.display()),
                Err(e) => eprintln!("[profile] could not write {}: {e}", path.display()),
            }
        }
        Ok(())
    }

    pub fn before_launch(&mut self, dev: &HpuDevice, idx: u64, prefill: bool) -> Result<(), String> {
        // A new request can prefill while a batched window is open. Its indices
        // are request-local and must not close or restart the batched window.
        if self.lane_open {
            return Ok(());
        }
        self.window(dev, self.request, idx, prefill)
    }

    /// Both batched K=0 and speculative launches advance the same index from load.
    pub fn before_lane(&mut self, dev: &HpuDevice) -> Result<(), String> {
        let idx = self.lane_launches;
        self.window(dev, 0, idx, false)?;
        self.lane_open = self.prof.open_window().is_some();
        self.lane_launches = idx.checked_add(1).ok_or("profile: too many lane launches")?;
        Ok(())
    }

    pub fn end_lanes(&mut self, dev: &HpuDevice) -> Result<(), String> {
        if self.lane_open {
            self.report(dev, self.lane_launches)?;
            self.lane_open = false;
        }
        Ok(())
    }

    fn window(&mut self, dev: &HpuDevice, req: u64, idx: u64, prefill: bool) -> Result<(), String> {
        if self.prof.wants_stop(req, idx, prefill) {
            self.report(dev, idx)?;
        }
        if self.prof.wants_start(req, idx, prefill) {
            // SAFETY: compute stream belongs to `dev`.
            unsafe { dev.sync_stream(dev.compute_stream()) }
                .map_err(|e| format!("profile: drain before start: {e}"))?;
            self.prof
                .start(req, idx, prefill)
                .map_err(|e| format!("profile start: {e}"))?;
            self.open_at = idx;
        }
        Ok(())
    }

    pub fn end_phase(&mut self, dev: &HpuDevice, launched: u64, prefill: bool) -> Result<(), String> {
        if !self.lane_open && self.prof.open_window().is_some_and(|w| w.prefill == prefill) {
            self.report(dev, launched)?;
        }
        Ok(())
    }
}

