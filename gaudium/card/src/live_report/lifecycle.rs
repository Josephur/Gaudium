//! [`LiveReporter`] constructors, card-meter attachment, phase/HBM/metadata setters, and
//! `Drop` teardown.

use std::env;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::thread;

use crate::card_meter::{Counted, Meter};

use super::lock::{card_lock_dir_from_env, given_owner, live_dir_from_env};
use super::writer::{read_hostname, request_write, Writer};
use super::*;

impl LiveReporter {
    pub fn weight_upload(&self) -> WeightUpload<'_> {
        WeightUpload { live: self, bytes: 0 }
    }

    /// Creates a reporter configured from `GAUDI_LIVE*` environment variables.
    /// Returns a no-op reporter if `GAUDI_LIVE=0` or no existing live directory is configured.
    pub fn from_env(
        engine: impl Into<String>,
        engine_version: impl Into<String>,
        source: impl Into<String>,
        heartbeat: bool,
    ) -> Self {
        match live_dir_from_env() {
            Some(dir) => {
                let lock = card_lock_dir_from_env().map(|d| (d, given_owner()));
                Self::in_dir_with_shm(dir, engine, engine_version, source, heartbeat, true, lock, None)
            }
            None if IN_MEMORY.load(Ordering::Relaxed) => {
                Self::in_memory(engine, engine_version, source)
            }
            None => Self::disabled(),
        }
    }

    /// A reporter that keeps its state for in-process readers and writes no file.
    pub fn in_memory(
        engine: impl Into<String>,
        engine_version: impl Into<String>,
        source: impl Into<String>,
    ) -> Self {
        let state = State::new(
            engine.into(),
            engine_version.into(),
            source.into(),
            String::new(),
        );
        Self {
            shared: Some(Arc::new(Shared {
                state: Arc::new(Mutex::new(state)),
                writer: None,
                sink: Mutex::new(None),
                model: Mutex::new(None),
                meter: Mutex::new(None),
            })),
            worker: None,
        }
    }

    /// Creates a reporter targeting a specific directory (primarily for tests or explicit config).
    pub fn in_dir(
        dir: impl AsRef<Path>,
        engine: impl Into<String>,
        engine_version: impl Into<String>,
        source: impl Into<String>,
        heartbeat: bool,
    ) -> Self {
        // no lock directory from the environment and no owner: such a reporter never notes in a
        // holder record (only `from_env` resolves the process's card lock)
        Self::in_dir_with_shm(dir, engine, engine_version, source, heartbeat, false, None, None)
    }

    /// A reporter in `dir` that notes in the card lock at `lock_dir` as `owner` (tests).
    #[cfg(test)]
    pub(super) fn in_dir_as(dir: &Path, lock_dir: &Path, owner: Option<&str>, heartbeat: bool) -> Self {
        let lock = Some((lock_dir.to_path_buf(), owner.map(str::to_string)));
        Self::in_dir_with_shm(dir, "gaudium-rust", "v0.1", "engine", heartbeat, false, lock, None)
    }

    /// Start the PID's only writer before the driver can show an active context.
    /// This runs after grant checks and gives no card-lock authority. Every opener passes here, so
    /// the host memory that the open needs is noted here too.
    pub fn for_device_open() -> Self {
        crate::preflight::note_free_blocks();
        let site = Path::new(super::SITE);
        let live = if site.is_symlink() && site.is_dir() {
            Self::device_in(site, live_dir_from_env(), true)
        } else {
            Self::from_env("gaudium-rust", env!("CARGO_PKG_VERSION"), "engine", true)
        };
        live.set_phase("loading", "opening device");
        live
    }

    fn preparing(&self, model: &Path) {
        self.set_model(model.file_name().and_then(|s| s.to_str()).unwrap_or("gaudium-model"));
        self.set_phase("loading", "preparing recipes");
    }

    /// Direct workers start this after verifying their grant, before opening SCAL. It counts what
    /// the card does for its requests, also where nobody reads its records: the server shows it.
    pub fn for_active_device(model: &Path) -> Self {
        let mut live = Self::for_device_open();
        if live.shared.is_none() {
            live = Self::in_memory("gaudium-rust", env!("CARGO_PKG_VERSION"), "engine");
        }
        live.preparing(model);
        // (the card's counters and its engine trace exclude each other)
        if std::env::var_os(DIRECT_ENGINE_TRACE_ENV).is_none() {
            live.count_with(Meter::of_this_card());
        }
        live
    }

    pub(super) fn count_with(&self, meter: Meter) {
        if let Some(s) = &self.shared {
            *s.meter.lock().unwrap() = Some(meter);
            s.state.lock().unwrap().timeline.counting(None);
        }
    }

    /// What this process's card counted since the last call, if anything.
    // TODO(proof #1217): every counted window is handed out once.
    pub fn take_counts(&self) -> Option<CardCounts> {
        let mut st = self.shared.as_ref()?.state.lock().unwrap();
        (st.untold != CardCounts::default()).then(|| std::mem::take(&mut st.untold))
    }

    /// As if the card had counted this.
    pub fn note_counts(&self, of_reply: bool, c: Counted) {
        let mut st = self.shared.as_ref().unwrap().state.lock().unwrap();
        st.untold.of[usize::from(of_reply)].get_or_insert_default().add(&c);
    }

    /// This reporter's requests run on `cards` cards that other processes opened: they count, and
    /// [`Self::counted_by`] brings what they counted.
    pub fn count_on(&self, cards: usize) {
        if let Some(s) = &self.shared {
            let mut st = s.state.lock().unwrap();
            (0..cards).for_each(|c| st.timeline.counting_on(c, None));
        }
    }

    /// What card `card` counted.
    pub fn counted_by(&self, card: usize, counts: CardCounts) {
        let Some(s) = &self.shared else { return };
        let mut st = s.state.lock().unwrap();
        if let Some(why) = &counts.refused {
            st.timeline.counting_on(card, why.as_deref());
        }
        for (of_reply, c) in counts.of.into_iter().enumerate() {
            if let Some(c) = c {
                st.timeline.counted_on(card, of_reply == 1, c);
            }
        }
    }

    /// Whether a request runs (`begin_request` was called, `end_request` not yet).
    pub fn in_request(&self) -> bool {
        self.shared.as_ref().is_some_and(|s| {
            let st = s.state.lock().unwrap();
            st.req_seq > 0 && st.phase != "idle"
        })
    }

    pub(super) fn device_in(site: &Path, job: Option<PathBuf>, production: bool) -> Self {
        let copy = job.filter(|d| !matches!((d.canonicalize(), site.canonicalize()),
            (Ok(a), Ok(b)) if a == b));
        let lock = if production {
            card_lock_dir_from_env().map(|d| (d, given_owner()))
        } else {
            None
        };
        Self::in_dir_with_shm(site, "gaudium-rust", env!("CARGO_PKG_VERSION"), "engine",
            production, production, lock, copy)
    }

    #[allow(clippy::too_many_arguments)]
    fn in_dir_with_shm(
        dir: impl AsRef<Path>,
        engine: impl Into<String>,
        engine_version: impl Into<String>,
        source: impl Into<String>,
        heartbeat: bool,
        enable_shm: bool,
        lock: Option<(PathBuf, Option<String>)>,
        copy: Option<PathBuf>,
    ) -> Self {
        let dir = dir.as_ref();
        if !dir.is_dir() {
            return Self::disabled();
        }
        let raw_tag = env::var("GAUDI_LIVE_TAG")
            .ok()
            // Hidden files are ignored by collectors. Leave room for the PID and temp suffix.
            .filter(|s| !s.is_empty() && !s.starts_with('.') && s.len() <= 200)
            .or_else(read_hostname)
            .unwrap_or_else(|| "job".to_string());
        let tag: String = raw_tag
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let pid = std::process::id();
        let path = dir.join(format!("{tag}.{pid}.json"));
        // A crashed writer can leave a temp file across PID reuse.
        let tmp_name = format!(".{tag}.{pid}.{}.tmp", wall_now_s().to_bits());
        let tmp_path = dir.join(&tmp_name);
        let job_copy = copy.map(|d| (d.join(format!("{tag}.{pid}.json")), d.join(&tmp_name)));
        let engine_str: String = engine.into();
        let owner = given_owner().unwrap_or_else(|| format!("server/{engine_str}"));

        let (lock_dir, card_owner) = match lock {
            Some((d, o)) => (Some(d), o),
            None => (None, None),
        };
        let holder_path = lock_dir.as_ref().map(|d| d.join("holder"));
        let holder_tmp_path = lock_dir
            .as_ref()
            .map(|d| d.join(format!(".holder.{pid}.tmp")));
        let shm_path = if enable_shm && env::var("GAUDI_CARD_NO_HBM_REPORT").as_deref() != Ok("1") {
            let given = env::var("GAUDI_CARD_ACCEL_INDEX").ok().filter(|s| !s.is_empty());
            let number = given.or_else(|| match gaudium_base::card_node::card_number() {
                Ok(n) => n.map(|n| n.to_string()),
                Err(why) => {
                    eprintln!("[gaudium] no record of the device memory in use: {why}");
                    None
                }
            });
            let shm_dir = Path::new("/dev/shm");
            number.filter(|_| shm_dir.is_dir()).map(|n| shm_dir.join(format!("mem_usage_accel{n}")))
        } else {
            None
        };
        let state = Arc::new(Mutex::new(State::new(
            engine_str, engine_version.into(), source.into(), owner,
        )));
        let writer = Arc::new(Writer::new(
            Arc::clone(&state), heartbeat, path, tmp_path, job_copy, lock_dir,
            holder_path, holder_tmp_path, card_owner, shm_path,
        ));
        note_progress();
        let start = {
            let writer = Arc::clone(&writer);
            let builder = thread::Builder::new().name("gaudium-live-hb".into());
            threads::spawn_on(builder, move || writer.run())
        };
        let (writer, worker) = match start {
            Ok(handle) => (Some(writer), Some(handle)),
            Err(why) => {
                eprintln!("[gaudium] live reporter could not start its writer: {why}");
                (None, None)
            }
        };

        Self {
            shared: Some(Arc::new(Shared {
                state,
                writer,
                sink: Mutex::new(None),
                model: Mutex::new(None),
                meter: Mutex::new(None),
            })),
            worker,
        }
    }

    pub fn disabled() -> Self {
        Self {
            shared: None,
            worker: None,
        }
    }

    /// Whether this reporter writes live records (an in-memory reporter does not).
    pub fn is_enabled(&self) -> bool {
        self.path().is_some()
    }

    pub fn path(&self) -> Option<&Path> {
        Some(&self.shared.as_ref()?.writer.as_ref()?.path)
    }

    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub fn flush_for_test(&self) {
        self.shared.as_ref().unwrap().writer.as_ref().unwrap().flush_for_test();
    }

    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub fn wait_for_removal_for_test(path: &Path) {
        let start = Instant::now();
        while path.exists() {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(5),
                "live writer did not remove its record"
            );
            thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    pub fn set_model(&self, model: impl Into<String>) {
        if let Some(s) = &self.shared {
            s.state.lock().unwrap().model = model.into();
            request_write(s, true);
        }
    }

    pub fn set_phase(&self, phase: impl Into<String>, notes: impl Into<String>) {
        if let Some(s) = &self.shared {
            {
                let mut st = s.state.lock().unwrap();
                st.phase = phase.into();
                let n = notes.into();
                if !n.is_empty() {
                    st.notes = n;
                    st.notes_is_status = true;
                }
            }
            request_write(s, true);
        }
    }

    pub fn set_notes(&self, notes: impl Into<String>) {
        if let Some(s) = &self.shared {
            let mut st = s.state.lock().unwrap();
            st.notes = notes.into();
            st.notes_is_status = false;
        }
    }

    /// Sets the 5-category HBM ledger values from exact byte counts (converted to decimal GB).
    pub fn set_hbm_bytes(&self, weights: u64, kv: u64, state: u64, scratch: u64, other: u64) {
        if let Some(s) = &self.shared {
            let total = weights
                .saturating_add(kv)
                .saturating_add(state)
                .saturating_add(scratch)
                .saturating_add(other);
            let mut st = s.state.lock().unwrap();
            st.hbm_used_bytes = Some(total);
            st.hbm_gb = Some([
                weights as f64 / 1e9,
                kv as f64 / 1e9,
                state as f64 / 1e9,
                scratch as f64 / 1e9,
                other as f64 / 1e9,
            ]);
            drop(st);
            request_write(s, true);
        }
    }

    /// Sets the 5-category HBM ledger values in decimal GB (`bytes / 1e9`).
    pub fn set_hbm_gb(
        &self,
        weights_gb: f64,
        kv_gb: f64,
        state_gb: f64,
        scratch_gb: f64,
        other_gb: f64,
    ) {
        if let Some(s) = &self.shared {
            let total_gb = (weights_gb + kv_gb + state_gb + scratch_gb + other_gb).max(0.0);
            let mut st = s.state.lock().unwrap();
            st.hbm_used_bytes = Some((total_gb * 1e9) as u64);
            st.hbm_gb = Some([weights_gb, kv_gb, state_gb, scratch_gb, other_gb]);
            drop(st);
            request_write(s, true);
        }
    }

    /// Sets an optional JSON object for `"hbm_detail"`.
    pub fn set_hbm_detail(&self, json_obj: impl Into<String>) {
        if let Some(s) = &self.shared {
            s.state.lock().unwrap().hbm_detail = json_obj.into();
        }
    }

    /// Sets an optional JSON object for `"hbm_kinds"`: under each category and named part of
    /// `hbm_detail`, the part's buffers by kind as `[[kind, GB, buffers], ...]`.
    pub fn set_hbm_kinds(&self, json_obj: impl Into<String>) {
        if let Some(s) = &self.shared {
            s.state.lock().unwrap().hbm_kinds = json_obj.into();
        }
    }

    /// Sets an optional JSON object for `"sources"`.
    pub fn set_sources(&self, json_obj: impl Into<String>) {
        if let Some(s) = &self.shared {
            s.state.lock().unwrap().sources = json_obj.into();
        }
    }

    /// Sets the planned SRAM footprint in MiB: what the session's prepared
    /// programs peak at (`used_mib`) of the on-card pool (`capacity_mib`).
    /// A non-positive `used_mib` clears it, so an empty session reads as
    /// "not reported" rather than a zero that looks measured.
    pub fn set_sram_mib(&self, used_mib: f64, capacity_mib: f64) {
        if let Some(s) = &self.shared {
            let mut st = s.state.lock().unwrap();
            st.sram_mib = (used_mib > 0.0).then_some([used_mib, capacity_mib]);
            drop(st);
            request_write(s, true);
        }
    }

    /// Sets an optional JSON object for `"profile"` (level-0 HBM flow & step split).
    pub fn set_profile(&self, json_obj: impl Into<String>) {
        if let Some(s) = &self.shared {
            s.state.lock().unwrap().profile = json_obj.into();
        }
    }

    /// Records a named component of process host RAM (in decimal GB); `gb <= 0.0` removes it.
    pub fn set_host_part(&self, name: impl Into<String>, gb: f64, file_backed: bool) {
        if let Some(s) = &self.shared {
            let mut st = s.state.lock().unwrap();
            let k = name.into();
            if gb > 0.0 {
                st.host_parts.insert(k, (gb, file_backed));
            } else {
                st.host_parts.remove(&k);
            }
        }
    }
}

impl Drop for LiveReporter {
    fn drop(&mut self) {
        let writer = self.shared.as_ref().and_then(|s| s.writer.as_ref());
        if let Some(w) = writer {
            w.stop();
        }
        if let Some(worker) = self.worker.take() {
            // Allow a healthy writer to publish and unlink its last record. A stalled writer
            // retains only telemetry state and can finish on its own after the device is freed.
            #[cfg(test)]
            match writer.map(|w| w.drop_mode_for_test()).unwrap_or_default() {
                writer::TestDropMode::WaitForWorker => {
                    let _ = threads::wait(worker);
                    return;
                }
                writer::TestDropMode::DetachWhileRunning => {
                    if !worker.is_finished() {
                        if let Some(w) = writer {
                            w.detach();
                        }
                        return;
                    }
                    let _ = threads::wait(worker);
                    return;
                }
                writer::TestDropMode::RealGrace => {}
            }
            let deadline = Instant::now() + writer::STOP_GRACE;
            while !worker.is_finished() {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    if let Some(w) = writer {
                        w.detach();
                    }
                    return;
                }
                thread::sleep(left.min(std::time::Duration::from_millis(1)));
            }
            let _ = threads::wait(worker);
        }
    }
}
