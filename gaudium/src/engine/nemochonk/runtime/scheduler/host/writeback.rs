//! One writer per loaded pipeline. Accepts RAM snapshots or a bounded
//! stream from the retiring lane. Shutdown closes the sender and joins the worker after it drains.
use super::*;
use crate::prompt_store::{Card, Fault};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{atomic::AtomicBool, Mutex};
use crate::threads::{self, JoinHandle};

// One active and one waiting, with two windows per streamed save.
const CAPACITY: usize = 2;

#[derive(Debug, Default, Clone, Copy)]
pub struct PersistenceStats {
    pub lookup_attempts: u64,
    pub lookup_hits: u64,
    pub lookup_accepted_tokens: u64,
    pub mixed_depth_draft_batches: u64,
    pub peak_wave_depth: usize,
    pub peak_decode_lanes: usize,
    pub files: FileStats,
    pub capture_total_rows: u64,
    pub capture_delta_rows: u64,
    pub capture_reused_base_rows: u64,
    /// Last capture's disk parent body bytes, including the rank directory.
    pub parent_read_bytes: u64,
    pub parent_read_passes: u64,
    pub capture_d2h_ms: f64,
    pub capture_d2h_gbps: f64,
    pub restore_h2d_ms: f64,
    pub restore_h2d_gbps: f64,
    pub prewarm_compiled_entries: u64,
    pub coalesced_waiters: u64,
    pub catalog_entries: u64,
    pub disk_entries: u64,
    pub disk_bytes: u64,
    pub hits_local: u64,
    pub hits_ram: u64,
    pub hits_disk: u64,
    pub restore_ms: f64,
    pub rollbacks: u64,
    /// Accepted writes including the one being flushed.
    pub queue_depth: usize,
    pub dropped_writes: u64,
    pub coalesced_writes: u64,
    pub enqueued_writes: u64,
    pub flush_ms: f64,
    pub streaming_restore_bytes: u64,
    pub streaming_restore_ms: f64,
    /// Disk-only captures accepted for streaming, including any later aborted.
    pub streamed_captures: u64,
    pub pinned_captures: u64,
    pub streamed_restores: u64,
    pub pinned_restores: u64,
}

impl PersistenceStats {
    pub fn streaming_restore_gbps(&self) -> f64 {
        if self.streaming_restore_ms > 0.0 {
            self.streaming_restore_bytes as f64 / self.streaming_restore_ms / 1e6
        } else {
            0.0
        }
    }

    fn reject(&mut self) {
        self.files.skipped += 1;
        self.dropped_writes += 1;
    }
}

// One Writer belongs to exactly one Store (checkpoint, formats and rank layout).
// Hash only the persisted row, never the lane's independently changing tail.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct SaveKey(usize, [u8; 32]);

impl SaveKey {
    fn new(tokens: &[i32]) -> Self {
        Self(tokens.len(), token_hash(tokens))
    }
}

#[derive(Debug, Default)]
struct Saves {
    pending: HashSet<SaveKey>,
    // A locally published file has an exact path. A verified read from
    // another run provides the full token key without its private path.
    persisted: HashMap<SaveKey, Option<PathBuf>>,
}

// TODO(rusty-bends-overhaul): each reservation lives through publication or is released on every abort.
pub(super) struct Reservation {
    saves: Arc<Mutex<Saves>>,
    key: SaveKey,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.saves
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending
            .remove(&self.key);
    }
}

#[derive(Debug)]
pub(super) struct Writer {
    tx: Option<mpsc::SyncSender<Source>>,
    worker: Option<JoinHandle<()>>,
    stats: Arc<Mutex<PersistenceStats>>,
    saves: Arc<Mutex<Saves>>,
    leases: Mutex<Vec<std::sync::Weak<Lease>>>,
    #[cfg(test)]
    completed: Arc<std::sync::Condvar>,
    #[cfg(test)]
    write_error: Arc<Mutex<Option<String>>>,
}

impl Writer {
    pub(super) fn new(disk: Arc<Store>, stats: Arc<Mutex<PersistenceStats>>) -> Self {
        let (tx, rx) = mpsc::sync_channel::<Source>(CAPACITY);
        let counts = stats.clone();
        #[cfg(test)]
        let completed = Arc::new(std::sync::Condvar::new());
        #[cfg(test)]
        let notify = completed.clone();
        #[cfg(test)]
        let write_error = Arc::new(Mutex::new(None));
        #[cfg(test)]
        let observed_error = write_error.clone();
        let worker = std::thread::Builder::new()
            .name("prompt-writer".into())
            .stack_size(256 << 10);
        let worker = threads::spawn_on(worker, move || {
                for mut source in rx {
                    let start = Instant::now();
                    let result = source.flush(&disk).map(|path| {
                        let written = path.is_some();
                        let slot = &source.reservation;
                        slot.saves.lock().unwrap_or_else(|e| e.into_inner())
                            .persisted.insert(slot.key, path);
                        written
                    });
                    #[cfg(test)]
                    if let Err(why) = &result {
                        *observed_error.lock().unwrap() = Some(format!("{why:?}"));
                    }
                    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                    let bytes = source.total;
                    let saves = source.reservation.saves.clone();
                    drop(source);
                    let files = disk.list();
                    let usage = monitor::disk_usage(&files);
                    // A flush can evict older files. Listings only prune known keys.
                    let paths: HashSet<_> = files.iter().map(|(_, p)| p).collect();
                    let names: HashSet<_> = files.iter().map(|(name, _)| name).collect();
                    saves.lock().unwrap_or_else(|e| e.into_inner()).persisted.retain(|key, path| {
                        if let Some(path) = path.as_ref() {
                            return paths.contains(path);
                        }
                        let digest = u64::from_be_bytes(key.1[..8].try_into().unwrap());
                        names.contains(&(key.0 as u64, format!("{digest:016x}")))
                    });
                    let mut s = counts.lock().unwrap_or_else(|e| e.into_inner());
                    (s.disk_entries, s.disk_bytes) = usage;
                    s.queue_depth -= 1;
                    s.flush_ms += elapsed;
                    match &result {
                        Ok(true) => {
                            s.files.saved += 1;
                            s.files.saved_bytes += bytes;
                        }
                        Ok(false) => (),
                        Err(_) => { s.files.skipped += 1; s.rollbacks += 1; },
                    }
                    let snapshot = *s;
                    drop(s);
                    eprintln!(
                        "[gaudium] NemoChonk writeback {result:?}, queue_depth={} dropped_writes={} coalesced_writes={} flush_ms={elapsed:.2}",
                        snapshot.queue_depth, snapshot.dropped_writes, snapshot.coalesced_writes
                    );
                    #[cfg(test)]
                    notify.notify_all();
                }
            })
            .map_err(|e| eprintln!("[gaudium] cannot start prompt writer: {e}"))
            .ok();
        Self {
            tx: Some(tx),
            worker,
            stats,
            leases: Mutex::default(),
            saves: Arc::default(),
            #[cfg(test)]
            completed,
            #[cfg(test)]
            write_error,
        }
    }

    // TODO(rusty-bends-overhaul): duplicate work consumes neither staging buffers nor queue capacity.
    pub(super) fn reserve(&self, tokens: &[i32]) -> Option<Reservation> {
        let key = SaveKey::new(tokens);
        let mut saves = self.saves.lock().unwrap_or_else(|e| e.into_inner());
        if saves.persisted.contains_key(&key) || !saves.pending.insert(key) {
            drop(saves);
            self.stats
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .coalesced_writes += 1;
            return None;
        }
        Some(Reservation {
            key,
            saves: self.saves.clone(),
        })
    }

    pub(super) fn restored(&self, tokens: &[i32]) {
        let key = SaveKey::new(tokens);
        self.saves
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .persisted
            .entry(key)
            .or_default();
    }

    pub(super) fn leases(&self) -> Vec<Arc<Lease>> {
        self.leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter_map(|w| w.upgrade())
            .collect()
    }

    pub(super) fn full(&self) -> bool {
        self.worker.is_none()
            || self
                .stats
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .queue_depth
                >= CAPACITY
    }

    // TODO(rusty-bends-overhaul): at most two snapshots are retained and a refused send releases all its resources.
    fn enqueue(&self, source: Source) -> bool {
        let mut s = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        if s.queue_depth < CAPACITY
            && self
                .tx
                .as_ref()
                .is_some_and(|tx| tx.try_send(source).is_ok())
        {
            s.queue_depth += 1;
            s.enqueued_writes += 1;
            true
        } else {
            s.reject();
            false
        }
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        // TODO(rusty-bends-overhaul): no writer survives the last owner, and no cache lock is held during join.
        drop(self.tx.take());
        if let Some(worker) = self.worker.take() {
            if threads::wait(worker).is_err() {
                eprintln!("[gaudium] prompt writer failed during shutdown");
            }
        }
    }
}

impl Host {
    #[cfg(test)]
    #[track_caller]
    pub(crate) fn wait_for_test_writes(&self) -> PersistenceStats {
        let writer = self.writer.as_ref().expect("test requires a prompt writer");
        let backstop = std::time::Duration::from_secs(120);
        let (stats, _) = writer
            .completed
            .wait_timeout_while(writer.stats.lock().unwrap(), backstop, |s| {
                s.queue_depth != 0
            })
            .unwrap();
        let finished = *stats;
        drop(stats);
        assert_eq!(
            finished.queue_depth, 0,
            "prompt writes did not finish within {backstop:?}: {finished:?}"
        );
        finished
    }

    #[cfg(test)]
    #[track_caller]
    pub(crate) fn assert_test_write_saved(&self, rows: usize) {
        let stats = self.wait_for_test_writes();
        let writer = self.writer.as_ref().unwrap();
        let error = writer.write_error.lock().unwrap();
        assert_eq!(
            stats.files.saved, 1,
            "the {rows}-token prompt was not saved: {}; {stats:?}",
            error.as_deref().unwrap_or("writer returned no error"),
        );
    }

    pub(crate) fn persistence_stats(&self) -> PersistenceStats {
        *self.persistence.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn file_stats(&self) -> Option<FileStats> {
        self.writer.as_ref().map(|_| self.persistence_stats().files)
    }

    pub(super) fn reject(&self) {
        self.persistence
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reject();
    }

    // TODO(rusty-bends-overhaul): disk-only saves charge the wire frames, both windows and the prompt IDs before starting.
    pub(super) fn stream_save(
        &self,
        store: &HostCache,
        layout: Layout,
        job: &LaneJob,
        pos: usize,
        valid: usize,
        plan: Option<delta::Plan>,
        reservation: Reservation,
    ) -> Option<Capture> {
        let writer = self.writer.as_ref()?;
        let total = layout.total;
        let ids = &job.prompt[..pos];
        let header = layout.encode(ids, valid);
        let need = STAGING + 2 * PREFIX_CHUNK as u64 + std::mem::size_of_val(ids) as u64;
        let Some((mut capture, mut blocks, pinned)) = store
            .snapshot_staging(need)
            .and_then(|leave| Capture::new(layout, pos, valid, job.cancel.clone(), leave))
        else {
            self.reject();
            return None;
        };
        capture.configure(&mut blocks, plan, self.persistence.clone());
        if !writer.enqueue(Source {
            reservation,
            input: InputSource::Stream(blocks),
            header,
            total,
            offset: 0,
            cancel: job.cancel.clone(),
            ids: Arc::new(ids.to_vec()),
        }) {
            return None;
        }
        let mut s = self.persistence.lock().unwrap_or_else(|e| e.into_inner());
        s.streamed_captures += 1;
        s.pinned_captures += u64::from(pinned);
        Some(capture)
    }

    // TODO(rusty-bends-overhaul): only IDs covered by the READ image are saved. The next shifted token is primed on restore.
    pub(super) fn persist(
        &self,
        shared: &Arc<SharedCache>,
        mut store: std::sync::MutexGuard<'_, HostCache>,
        id: u64,
        layout: &Layout,
        row: usize,
        job: &LaneJob,
        reservation: Reservation,
    ) {
        let Some(writer) = &self.writer else { return };
        if writer.full() || job.cancel.load(Ordering::Relaxed) {
            self.reject();
            return;
        }
        let Some(lease) = Lease::pin(
            shared,
            &mut store,
            id,
            layout,
            &job.prompt[..row],
            self.file_valid(row),
        ) else {
            self.reject();
            return;
        };
        // Acquire the pin under the publication lock. A rejected enqueue
        // may release the final pin synchronously, so unlock before sending.
        drop(store);
        {
            let mut leases = writer.leases.lock().unwrap_or_else(|e| e.into_inner());
            leases.retain(|w| w.strong_count() != 0);
            leases.push(Arc::downgrade(&lease));
        }
        writer.enqueue(Source {
            reservation,
            ids: lease.ids.clone(),
            header: layout.encode(&lease.ids, self.file_valid(lease.ids.len())),
            input: InputSource::Cache(lease),
            total: layout.total,
            offset: 0,
            cancel: job.cancel.clone(),
        });
    }
}

enum InputSource {
    Cache(Arc<Lease>),
    Stream(capture::Blocks),
}

struct Source {
    reservation: Reservation,
    input: InputSource,
    total: u64,
    offset: usize,
    cancel: Arc<AtomicBool>,
    ids: Arc<Vec<i32>>,
    header: Vec<u8>,
}

impl Source {
    fn flush(&mut self, disk: &Store) -> Result<Option<PathBuf>, Fault> {
        self.before_publish().map_err(Fault::Card)?;
        // TODO(rusty-bends-overhaul): queued work must still fit the live host budget before allocating file buffers.
        let need = STAGING
            + crate::prompt_store::BLOCK as u64
            + std::mem::size_of_val(self.ids.as_slice()) as u64;
        let admitted = match &self.input {
            InputSource::Cache(lease) => lease
                .shared
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .snapshot_staging(need),
            InputSource::Stream(_) => {
                // One additional verified parent block may coexist with the output block.
                crate::hostmem::Admitted::ask(
                    need + crate::prompt_store::BLOCK as u64,
                    crate::hostmem::HostMemory::read().available(),
                )
            }
        };
        if admitted.is_none() {
            return Err(Fault::Slow("insufficient writeback staging memory".into()));
        }
        let body = [
            self.total
                .checked_add(self.header.len() as u64)
                .ok_or_else(|| Fault::Card("prefix size overflow".into()))?,
            0,
        ];
        let ids = std::mem::take(&mut self.ids);
        if !disk.room(&ids, body).map_err(Fault::File)? {
            return Ok(None);
        }
        if let InputSource::Stream(blocks) = &mut self.input {
            blocks.prepare(disk, &ids, &self.cancel);
        }
        let result = disk.write(&ids, body, self);
        // TODO(rusty-bends-overhaul): only a parent read failure retries, once, after the first temp file has been removed.
        if result.is_err() && !self.cancel.load(Ordering::Acquire) {
            if let InputSource::Stream(blocks) = &mut self.input {
                if blocks.retry_full() {
                    self.offset = 0;
                    return disk.write(&ids, body, self).map(Some);
                }
            }
        }
        result.map(Some)
    }
}
impl Card for Source {
    fn before_publish(&self) -> Result<(), String> {
        if self.cancel.load(Ordering::Relaxed) {
            Err("request cancelled".into())
        } else {
            Ok(())
        }
    }

    // TODO(rusty-bends-overhaul): a block comes from the same published snapshot or the write fails before rename.
    fn read(&mut self, bytes: usize) -> Result<Vec<u8>, String> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err("request cancelled".into());
        }
        let end = self
            .offset
            .checked_add(bytes)
            .ok_or("snapshot offset overflow")?;
        let header = self.header.len();
        let start = self.offset.saturating_sub(header);
        let stop = end.saturating_sub(header);
        let mut block = Vec::with_capacity(bytes);
        block.extend_from_slice(&self.header[self.offset.min(header)..end.min(header)]);
        if stop > start {
            match &mut self.input {
                InputSource::Stream(blocks) => blocks.append(&mut block, bytes, stop as u64 == self.total)?,
                InputSource::Cache(lease) => {
                    block.extend_from_slice(lease.bytes().get(start..stop).ok_or("short snapshot")?)
                }
            }
        }
        self.offset = end;
        Ok(block)
    }

    fn write(&mut self, _: &[u8]) -> Result<(), String> {
        Err("cannot modify a published snapshot".into())
    }
}
