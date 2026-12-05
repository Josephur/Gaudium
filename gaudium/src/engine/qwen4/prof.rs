//! Device-trace windows (`--profile-steps`) for `Qwen4Engine` (prefill and decode).

use crate::synapse::device::HpuDevice;
use crate::synapse::profiler::{dump_tsv, summarize, Profiler};

pub(super) struct Q4ProfRt {
    pub prof: Profiler,
    pub request: u64,
    started: bool,
    open_at: u64,
}

impl Q4ProfRt {
    pub fn new(prof: Profiler) -> Self {
        Self {
            prof,
            request: 0,
            started: false,
            open_at: 0,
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
            "[profile] qwen4 request {} {phase} launches {}-{} (a profiled run is not a timing result)",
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
        let req = self.request;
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
        if self.prof.open_window().is_some_and(|w| w.prefill == prefill) {
            self.report(dev, launched)?;
        }
        Ok(())
    }
}
