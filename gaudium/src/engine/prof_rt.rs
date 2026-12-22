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

/// Opens the trace of `--profile-steps` for an engine that traces its prefill launches only
/// (decode windows are refused, as is a load without a card or with lanes): the profiler and its
/// trace buffer, allocated in tracked HBM before the engine's plan reads the free HBM.
pub(crate) fn open_prefill_only(
    dev: Option<&mut HpuDevice>,
    windows: &[crate::synapse::profiler::ProfileWindow],
    lanes: usize,
    label: &'static str,
) -> Result<Option<ProfRt>, String> {
    if windows.is_empty() {
        return Ok(None);
    }
    prefill_only_windows(windows, lanes, label)?;
    let Some(dev) = dev else {
        return Ok(None);
    };
    let prof = Profiler::new(dev.device_id(), windows.to_vec()).map_err(|e| format!("profiler: {e}"))?;
    let bytes = prof
        .required_bytes()
        .map_err(|e| format!("profiler memory query: {e}"))?;
    if bytes > 0 {
        let arena = dev
            .alloc_arena(bytes, crate::verified::HbmCat::CatOther, "profiler_trace_buffer")
            .map_err(|e| format!("profiler trace buffer ({bytes} bytes): {e}"))?;
        prof.set_user_buffer(arena.base())
            .map_err(|e| format!("profiler set buffer: {e}"))?;
    }
    Ok(Some(ProfRt::new(prof, label)))
}

/// The windows an engine that traces only its single-lane prefill can honour.
fn prefill_only_windows(
    windows: &[crate::synapse::profiler::ProfileWindow],
    lanes: usize,
    label: &'static str,
) -> Result<(), String> {
    if let Some(w) = windows.iter().find(|w| !w.prefill) {
        return Err(format!(
            "--profile-steps {}-{}: {label} traces its prefill launches only (write p{}-{})",
            w.first, w.last, w.first, w.last
        ));
    }
    if lanes > 1 {
        return Err(format!("--profile-steps: {label} traces single-lane prefill only (--parallel 1)"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synapse::profiler::ProfileWindow;

    #[test]
    fn a_prefill_only_engine_refuses_decode_windows_and_lanes() {
        let p = ProfileWindow::parse("p0-48").unwrap();
        let d = ProfileWindow::parse("0-3").unwrap();
        assert!(prefill_only_windows(&[p.clone()], 1, "inkling2").is_ok());
        let e = prefill_only_windows(&[p.clone(), d], 1, "inkling2").unwrap_err();
        assert!(e.contains("p0-3"), "{e}");
        assert!(prefill_only_windows(&[p], 2, "inkling2").unwrap_err().contains("--parallel 1"));
    }
}
