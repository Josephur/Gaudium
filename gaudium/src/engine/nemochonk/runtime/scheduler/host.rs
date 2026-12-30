//! Kept prompts of all cards of a pipeline in host memory and on disk.
//!
//! A whole pipeline is one evictable snapshot. The row block holds consecutive
//! stage images and the state block is their directory, published last.
mod capture;
pub(super) use capture::Capture;
mod delta;
mod disk;
mod followers;
pub(super) use followers::Followers;
mod lease;
use lease::Lease;
mod manifest;
mod monitor;
use disk::Candidate;
use manifest::{directory, new_epoch, Layout};
pub(crate) use monitor::Monitor;
mod prefetch;
mod writeback;
pub use writeback::PersistenceStats;
use writeback::Writer;

use super::*;
use crate::cache_ram::{digest128, EngineId, HostCache, SharedCache};
use crate::engine::multi_card::telemetry::ExportProgress;
use crate::engine::multi_card::worker::{PrefixData, PrefixOp, PrefixPart, PREFIX_CHUNK};
use crate::engine::nemochonk::cards::stage_loader::StageFormats;
use crate::engine::shared::prefix_cache::FileStats;
use crate::engine::shared::tier_report::{Tier, TierFacts, TierReport};
use crate::live_report::LiveReporter;
use crate::prompt_store::{Config, Key, Store};
use crate::synapse::recipe_cache::Sha256;
use std::sync::Arc;
use std::time::Duration;

// One request in flight. Account for the pump's command, socket input, reply and
// worker copy. The device session already owns the pinned transfer buffers.
const STAGING: u64 = 4 * PREFIX_CHUNK as u64;
const PREFIX_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Clone, Debug)]
pub(crate) struct Host {
    shared: Option<Arc<SharedCache>>,
    disk: Option<Arc<Store>>,
    writer: Option<Arc<Writer>>,
    pub(super) persistence: Arc<std::sync::Mutex<PersistenceStats>>,
    tile: u64,
    id: EngineId,
    pub(super) mtp: bool,
    border_bytes: u64,
    pub(crate) facts: TierFacts,
}

impl Host {
    // TODO(proof #1217): equal keys require the same checkpoint, resolved formats, layout version and ordered stages.
    pub(crate) fn new(
        shared: Option<Arc<SharedCache>>,
        disk: Option<&Config>,
        checkpoint: &str,
        formats: StageFormats,
        cluster: &CardCluster,
    ) -> Self {
        let mut h = Sha256::new();
        h.update_str("NemoChonk READ snapshot v3");
        h.update_str(checkpoint);
        h.update_str(&format!("{formats:?}"));
        for m in &cluster.members {
            let s = &m.spec;
            for word in [
                s.rank as u64,
                s.world_size as u64,
                s.block_start as u64,
                s.block_end as u64,
                s.has_embedding as u64,
                s.has_final_head as u64,
                s.has_drafter as u64,
                s.border_token_bytes,
                s.max_ctx,
                s.tile_rows as u64,
                s.max_step_rows as u64,
                s.kv_format_tag as u64,
                s.indexer_format_tag as u64,
            ] {
                h.update_u64(word);
            }
        }
        let layout = h.clone().finalize_hex();
        let disk = disk.map(|config| {
            let key = Key(vec![
                ("engine", "NemoChonk READ v3".into()),
                ("pipeline", layout),
            ]);
            let store = Store::new(config, key).exact_rows();
            #[cfg(test)]
            let store = store.in_any_room();
            Arc::new(store)
        });
        let mut stats = PersistenceStats {
            prewarm_compiled_entries: cluster
                .members
                .iter()
                .map(|m| m.prewarm_compiled_entries)
                .sum(),
            ..Default::default()
        };
        let mtp = cluster.members.last().is_some_and(|m| m.spec.has_drafter);
        let tile = cluster
            .members
            .first()
            .map_or(1, |m| u64::from(m.spec.tile_rows).max(1));
        if let Some(store) = &disk {
            let ranks = cluster.members.len();
            let header = Layout::header_size(ranks);
            (stats.disk_entries, stats.disk_bytes, stats.catalog_entries) =
                store.warm_index(header, move |bytes, pos, hash, body| {
                    (pos as u64).is_multiple_of(tile)
                        && Layout::decode_key(bytes, pos, hash, ranks).is_ok_and(
                            |(valid, layout)| {
                                valid == if mtp { pos - 1 } else { 0 }
                                    && layout.total == body[0] - header as u64
                            },
                        )
                });
        }
        eprintln!(
            "[gaudium] NemoChonk prewarm_compiled_entries={} catalog_entries={}",
            stats.prewarm_compiled_entries, stats.catalog_entries
        );
        let persistence = Arc::new(std::sync::Mutex::new(stats));
        Monitor::register(&cluster.teardown, &persistence);
        let writer = disk
            .as_ref()
            .filter(|s| s.save_at().is_some())
            .map(|s| Arc::new(Writer::new(s.clone(), persistence.clone())));
        Self {
            shared,
            tile,
            writer,
            persistence,
            disk,
            id: digest128(&h.finalize()),
            mtp,
            border_bytes: cluster
                .members
                .last()
                .map_or(0, |m| m.spec.border_token_bytes),
            facts: TierFacts::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn test_io(
        &self,
    ) -> (
        Arc<std::sync::Mutex<PersistenceStats>>,
        Arc<std::sync::Mutex<crate::prompt_store::Stall>>,
    ) {
        (
            self.persistence.clone(),
            self.disk.as_ref().unwrap().stall_rest.clone(),
        )
    }

    // TODO(proof #1217): a disk-only operation can admit staging but cannot retain a RAM entry.
    fn cache(&self) -> Arc<SharedCache> {
        self.shared
            .clone()
            .unwrap_or_else(|| Arc::new(SharedCache::new(0, 0, false, true)))
    }

    pub(in super::super) fn key(&self, images: &[[u64; 2]]) -> EngineId {
        if images.is_empty() {
            return self.id;
        }
        let mut h = Sha256::new();
        for pair in std::iter::once(&self.id).chain(images) {
            h.update_u64(pair[0]);
            h.update_u64(pair[1]);
        }
        digest128(&h.finalize())
    }
}

pub(super) struct Link<'a> {
    pub stages: &'a [mpsc::Sender<Microbatch>],
    pub next: &'a mut u64,
    pub lane: usize,
    export: Option<PostReplyExport<'a>>,
}

struct PostReplyExport<'a> {
    live: &'a LiveReporter,
    progress: Option<ExportProgress>,
}

impl<'a> Link<'a> {
    pub(super) fn new(stages: &'a [mpsc::Sender<Microbatch>], next: &'a mut u64, lane: usize) -> Self {
        Self { stages, next, lane, export: None }
    }

    pub(super) fn report_export(mut self, live: &'a LiveReporter) -> Self {
        self.export = Some(PostReplyExport { live, progress: None });
        self
    }

    fn export_note(&self, note: LaneNote) -> Result<(), String> {
        let (reply, rx) = mpsc::channel();
        for stage in self.stages {
            stage.send(Microbatch::Host {
                cmd: Box::new(WorkerCmd::LaneNote { lane: self.lane, note }),
                reply: reply.clone(),
            }).map_err(|_| "stage stopped during checkpoint export notification")?;
        }
        drop(reply);
        for _ in self.stages {
            if !matches!(rx.recv_timeout(PREFIX_TIMEOUT),
                Ok(WorkerReply::LaneNoted { lane, .. }) if lane == self.lane)
            {
                return Err("stage did not acknowledge checkpoint export notification".into());
            }
        }
        Ok(())
    }

    pub(super) fn finish_export(&mut self) -> Result<(), String> {
        if let Some(export) = self.export.take().filter(|e| e.progress.is_some()) {
            self.export_note(LaneNote::ExportEnd)?;
            ExportProgress::end(export.live);
        }
        Ok(())
    }

    fn exchange(
        &mut self,
        rank: usize,
        epoch: u64,
        pos: usize,
        valid: usize,
        op: PrefixOp,
    ) -> Result<PrefixData, String> {
        let reading = op.reads_frame();
        if reading && self.export.as_ref().is_some_and(|e| e.progress.is_none()) {
            self.export_note(LaneNote::ExportStart)?;
            if let Some(export) = &mut self.export {
                export.progress = Some(ExportProgress::begin(export.live));
            }
        }
        let (reply, rx) = mpsc::channel();
        let step_seq = *self.next;
        *self.next += 1;
        let part = PrefixPart {
            lane: self.lane,
            pos: pos as u64,
            valid: valid as u64,
            op,
        };
        self.stages[rank]
            .send(Microbatch::Host {
                cmd: Box::new(WorkerCmd::Prefix {
                    step_seq,
                    epoch,
                    part,
                }),
                reply,
            })
            .map_err(|_| format!("stage {rank} stopped during prefix copy"))?;
        match rx.recv_timeout(PREFIX_TIMEOUT) {
            // TODO(proof #1217): a rank may acknowledge only its own frame in this snapshot.
            Ok(WorkerReply::Prefix {
                step_seq: seq,
                epoch: saved,
                rank: from,
                data,
            }) if (seq, saved, from) == (step_seq, epoch, rank) => {
                if reading {
                    if let Some(PostReplyExport { live, progress: Some(progress) }) = &mut self.export {
                        progress.frame(live, data.bytes.len());
                    }
                }
                Ok(data)
            }
            _ => Err(format!("stage {rank} failed to complete prefix copy")),
        }
    }
}

fn token_hash(tokens: &[i32]) -> [u8; 32] {
    let mut h = Sha256::new();
    for tok in tokens {
        h.update(&tok.to_le_bytes());
    }
    h.finalize()
}

fn gbps(bytes: u64, ms: f64) -> f64 {
    if ms > 0.0 {
        bytes as f64 / (ms * 1e6)
    } else {
        0.0
    }
}

fn rate(n: u64, ms: f64) -> u64 {
    if ms > 0.0 {
        (n as f64 * 1000.0 / ms) as u64
    } else {
        0
    }
}

enum Input<'a> {
    Pinned(&'a [u8]),
    Memory(u64),
    File(crate::prompt_store::VerifiedReader),
}

enum Restore {
    Miss,
    Discard,
    Hit(usize, usize),
}

impl Link<'_> {
    // TODO(proof #1217): each rank contributes one nonempty extent, and row bytes are a subset.
    fn measure(
        &mut self,
        epoch: u64,
        pos: usize,
        valid: usize,
        op: PrefixOp,
    ) -> Result<Option<Layout>, String> {
        let mut sizes = Vec::new();
        let (mut total, mut rows) = (0u64, 0u64);
        for rank in 0..self.stages.len() {
            let info = self.exchange(rank, epoch, pos, valid, op.clone())?;
            if info.total == 0 {
                return Ok(None);
            }
            if info.rows_bytes > info.total || !info.bytes.is_empty() {
                return Err("invalid prefix row size".into());
            }
            total = total
                .checked_add(info.total)
                .ok_or("prefix size overflow")?;
            rows += info.rows_bytes;
            sizes.push(info.total);
        }
        Ok(Some(Layout {
            epoch,
            sizes,
            total,
            rows,
        }))
    }
}

impl Layout {
    // TODO(proof #1217): the row block and directory are admitted together and published only after a complete copy.
    fn capture(
        &self,
        store: &mut HostCache,
        engine: EngineId,
        tokens: &[i32],
        valid: usize,
        cancel: &std::sync::atomic::AtomicBool,
        fill: impl FnOnce(&mut HostCache, &mut [u8]) -> Result<bool, String>,
    ) -> Result<Option<u64>, String> {
        let total = self.total;
        let dir_bytes =
            (Self::header_size(self.sizes.len()) + std::mem::size_of_val(tokens)) as u64;
        let charge = HostCache::charge_of(total).saturating_add(HostCache::charge_of(dir_bytes));
        if charge > store.budget_bytes()
            || store
                .admit_beside("stage snapshot", STAGING.saturating_add(charge))
                .is_err()
        {
            store.stats_mut().refused += 1;
            return Ok(None);
        }
        let Ok(id) = store.open_incoming(
            engine,
            tokens.len() as u64,
            tokens,
            &[],
            1,
            [total, dir_bytes],
        ) else {
            return Ok(None);
        };
        let result = (|| -> Result<bool, String> {
            let Some(mut body) = store.take_block(id, total) else {
                return Ok(false);
            };
            match fill(store, body.as_mut_slice()) {
                Ok(true) => (),
                other => {
                    store.give_back(body);
                    return other;
                }
            }
            let sum = u64::from(crate::prompt_store::crc32c(0, body.as_mut_slice()));
            if !store.put_filled(id, 0, false, body, Some(sum)) {
                return Ok(false);
            }
            let Some(mut dir) = store.take_block(id, dir_bytes) else {
                return Ok(false);
            };
            let header = self.encode(tokens, valid);
            dir.as_mut_slice()[..header.len()].copy_from_slice(&header);
            if cancel.load(Ordering::Acquire) {
                store.give_back(dir);
                return Ok(false);
            }
            Ok(store.put_filled(id, 1, true, dir, None))
        })();
        if matches!(result, Ok(true)) {
            store.filled(id, 1, 1);
        } else {
            store.drop_incoming(id);
            store.stats_mut().refused += 1;
        }
        store.settle();
        result.map(|ok| ok.then_some(id))
    }
}

impl Host {
    // TODO(proof #1217): one extra whole-tile snapshot stays below the configured save row and the incoming length.
    pub(super) fn boundary(&self, len: usize) -> Option<usize> {
        let tile = self.tile as usize;
        let last = self.anchor(len, true)?;
        let pos = last / tile / 2 * tile;
        (pos > 0).then_some(pos)
    }

    // TODO(proof #1217): a failed or incomplete stage never publishes a cache entry.
    pub(super) fn save(
        &mut self,
        link: &mut Link<'_>,
        done: &ActiveLane,
        pending: &mut VecDeque<Capture>,
        report: &mut TierReport,
    ) -> Result<(), String> {
        let pos = done.saved_pre_end_pos.unwrap_or(done.job.prompt.len());
        let disk_row = self
            .save_row(done.job.prompt.len())
            .filter(|_| done.image_digests.is_empty());
        if let Some(boundary) = done.saved_boundary {
            self.save_at(
                link,
                done,
                pending,
                report,
                boundary,
                disk_row.map(|_| boundary),
            )?;
        }
        self.save_at(link, done, pending, report, pos, disk_row)
    }

    fn save_at(
        &mut self,
        link: &mut Link<'_>,
        done: &ActiveLane,
        pending: &mut VecDeque<Capture>,
        report: &mut TierReport,
        pos: usize,
        disk_row: Option<usize>,
    ) -> Result<(), String> {
        if done.cancelling
            || done.job.cancel.load(Ordering::Acquire)
            || !done.job.params.cache_prompt
            || pos == 0
            || (self.shared.is_none() && disk_row.is_none())
        {
            return Ok(());
        }
        let reservation =
            disk_row.and_then(|row| self.writer.as_ref()?.reserve(&done.job.prompt[..row]));
        if self.shared.is_none() && reservation.is_none() {
            return Ok(());
        }
        if self.shared.is_none() && self.writer.as_ref().is_some_and(|w| w.full()) {
            self.reject();
            return Ok(());
        }
        let engine = self.key(&done.image_digests);
        // Acquire pins before locking the store so their last drop cannot deadlock.
        let leases = self.writer.as_ref().map_or_else(Vec::new, |w| w.leases());
        let shared = self.cache();
        let mut store = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        if done.image_digests.is_empty()
            && leases
                .iter()
                .any(|l| l.ids.as_slice() == &done.job.prompt[..pos])
        {
            return Ok(());
        }
        // A previous load may have kept the requested row only in RAM.
        if let Some((id, row)) = disk_row.filter(|_| reservation.is_some()).and_then(|row| {
            store
                .snapshot_for(engine, &done.job.prompt, row)
                .filter(|&(_, n)| n == row)
        }) {
            let (valid, layout) =
                directory(&store, id, &done.job.prompt[..row], link.stages.len())?;
            if valid == self.file_valid(row) && store.snapshot_staging(STAGING).is_some() {
                self.persist(
                    &shared,
                    store,
                    id,
                    &layout,
                    row,
                    &done.job,
                    reservation.unwrap(),
                );
                return Ok(());
            }
        }
        // A replay of only the tail must not displace the resumable prefix.
        if pos <= done.reused_tokens
            || (done.saved_pre_end_pos.is_none() && done.reused_tokens > 0)
            || store
                .snapshot_for(engine, &done.job.prompt, pos)
                .is_some_and(|(_, n)| n == pos)
        {
            return Ok(());
        }
        let tokens = &done.job.prompt[..pos];
        let valid = if self.mtp {
            done.mtp_primed_until.min(pos - 1)
        } else {
            0
        };
        let start = Instant::now();
        let Some(layout) = link.measure(new_epoch(), pos, valid, PrefixOp::Measure)? else {
            return Ok(());
        };
        if self.shared.is_none() {
            if disk_row == Some(pos) && valid == self.file_valid(pos) {
                let base = done.reused_tokens / self.tile as usize * self.tile as usize;
                let mut plan = None;
                if base > 0 && base < pos {
                    let shifted = self.file_valid(base);
                    if let Some(old) = link.measure(new_epoch(), base, shifted, PrefixOp::Layout)? {
                        plan = delta::Plan::build(link, &layout, pos, valid, base, shifted, old)?;
                    }
                }
                pending.extend(self.stream_save(
                    &store,
                    layout,
                    &done.job,
                    pos,
                    valid,
                    plan,
                    reservation.unwrap(),
                ));
            }
            return Ok(());
        }
        let mut pull = delta::Pull::default();
        let mut reused = 0;
        let id = layout.capture(
            &mut store,
            engine,
            tokens,
            valid,
            &done.job.cancel,
            |store, body| {
                let mut parent = &[][..];
                let mut plan = None;
                if done.image_digests.is_empty() {
                    if let Some((base, shifted, old, bytes)) =
                        delta::parent(store, engine, tokens, link.stages.len(), &leases)
                    {
                        plan = delta::Plan::build(link, &layout, pos, valid, base, shifted, old)?;
                        if plan.is_some() {
                            parent = bytes;
                            reused = base;
                        }
                    }
                }
                let mut frame = Vec::new();
                let mut at = 0;
                let mut stopped = false;
                let mut fresh = |mut dst: &mut [u8]| -> Result<(), String> {
                    while !dst.is_empty() {
                        if done.job.cancel.load(Ordering::Acquire) {
                            stopped = true;
                            return Err("cancelled".into());
                        }
                        if at == frame.len() {
                            frame = pull.next(link, &layout, pos, valid, plan.as_ref())?;
                            at = 0;
                        }
                        let n = dst.len().min(frame.len() - at);
                        dst[..n].copy_from_slice(&frame[at..at + n]);
                        at += n;
                        dst = &mut dst[n..];
                    }
                    Ok(())
                };
                let result = if let Some(mut merge) = plan.clone() {
                    merge.fill(body, &mut parent, fresh)
                } else {
                    fresh(body)
                };
                // TODO(proof #1217): cancellation observed during a card READ
                // still lets every transfer error reach the session's drain path.
                if stopped {
                    return Ok(false);
                }
                result?;
                Ok(!done.job.cancel.load(Ordering::Acquire) && pull.done(&layout) && at == frame.len())
            },
        );
        if id.is_err()
            || (id.as_ref().is_ok_and(Option::is_none) && done.job.cancel.load(Ordering::Acquire))
        {
            self.persistence
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .rollbacks += 1;
            shared.publish(&store);
        }
        let id = id?;
        if id.is_some() {
            pull.record(&self.persistence, pos, reused);
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            report.save_bytes += layout.total;
            report.save_ms += elapsed;
            self.facts.bytes_per_state = layout.total - layout.rows;
            self.facts.bytes_per_row = layout.rows.div_ceil(pos as u64);
            self.facts.rates.to_host = rate(layout.total, elapsed);
            let stats = store.stats_mut();
            stats.saves += 1;
            stats.save_bytes += layout.total;
            stats.save_s += elapsed / 1000.0;
        }
        shared.publish(&store);
        if let Some(reservation) = reservation.filter(|_| disk_row == Some(pos)) {
            if let Some(id) = id.filter(|_| valid == self.file_valid(pos)) {
                self.persist(&shared, store, id, &layout, pos, &done.job, reservation);
            } else {
                self.reject();
            }
        }
        Ok(())
    }

    // TODO(proof #1217): exact tokens, the image key and every stage extent agree before reuse.
    fn restore(
        &mut self,
        link: &mut Link<'_>,
        job: &LaneJob,
        images: &[[u64; 2]],
        local: usize,
        report: &mut TierReport,
    ) -> Result<Restore, String> {
        // Acquire pins before locking the store so their last drop cannot deadlock.
        let leases = self.writer.as_ref().map_or_else(Vec::new, |w| w.leases());
        let shared = self.cache();
        let mut store = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        let prompt = &job.prompt;
        let start = Instant::now();
        let mut limit = prompt.len();
        let mut discard = false;
        // TODO(proof #1217): each retry strictly shortens the disk search. A partial upload invalidates the old lane until a full replacement.
        loop {
            let local = if discard { 0 } else { local };
            let ram = store
                .snapshot_for(self.key(images), prompt, limit.saturating_sub(1))
                .filter(|&(_, pos)| pos > local);
            let above = ram.map_or(local, |(_, pos)| pos);
            let flushing = leases
                .iter()
                .filter(|l| {
                    images.is_empty()
                        && l.ids.len() > above
                        && l.ids.len() < limit
                        && prompt.starts_with(&l.ids)
                })
                .max_by_key(|l| l.ids.len());
            let above = flushing.map_or(above, |l| l.ids.len());
            let previous = limit;
            // A tied file cannot beat a resident hit. Avoid scanning the directory unless another whole tile fits.
            let tile = self.tile as usize;
            let disk =
                if images.is_empty() && self.disk.is_some() && above / tile < (limit - 1) / tile {
                    let found = self.page_in(
                        link,
                        &mut store,
                        job,
                        above,
                        &mut limit,
                        ram.is_some() || flushing.is_some(),
                    )?;
                    if found.is_none() {
                        shared.publish(&store);
                    }
                    found
                } else {
                    None
                };
            let promotion = match &disk {
                Some(Candidate::Ram { id, .. }) => Some(*id),
                _ => None,
            };
            if job.cancel.load(Ordering::Acquire) {
                if let Some(id) = promotion {
                    store.fail(id);
                    store.settle();
                    shared.publish(&store);
                }
                return Ok(Restore::Discard);
            }
            if disk.is_none() && limit < previous {
                continue;
            }
            let from_disk = disk.is_some();
            let candidate = disk
                .or_else(|| flushing.map(|l| Candidate::Flushing(l)))
                .or_else(|| ram.map(|(id, pos)| Candidate::Ram { id, pos }));
            let result = self.import(
                link, job, local, report, &shared, &mut store, candidate, start,
            );
            // TODO(proof #1217): a promoted file is invisible outside this lock until every rank has acknowledged the import.
            if !matches!(result, Ok(Restore::Hit(..))) {
                if let Some(id) = promotion {
                    store.fail(id);
                    store.settle();
                    shared.publish(&store);
                }
            }
            if result.is_err() {
                self.persistence
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .rollbacks += 1;
            }
            let result = result?;
            match result {
                Restore::Hit(pos, _) => {
                    if let Some(writer) = self.writer.as_ref().filter(|_| from_disk) {
                        writer.restored(&prompt[..pos]);
                    }
                    let mut stats = self.persistence.lock().unwrap_or_else(|e| e.into_inner());
                    if from_disk {
                        stats.hits_disk += 1;
                    } else {
                        stats.hits_ram += 1;
                    }
                    stats.restore_ms += report.restore_ms;
                    return Ok(result);
                }
                Restore::Discard => {
                    self.persistence
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .rollbacks += 1;
                    discard = true;
                }
                Restore::Miss => (),
            }
            if limit == previous || job.cancel.load(Ordering::Relaxed) {
                return Ok(if discard {
                    Restore::Discard
                } else {
                    Restore::Miss
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn import(
        &mut self,
        link: &mut Link<'_>,
        job: &LaneJob,
        local: usize,
        report: &mut TierReport,
        shared: &SharedCache,
        store: &mut HostCache,
        candidate: Option<Candidate<'_>>,
        start: Instant,
    ) -> Result<Restore, String> {
        let prompt = &job.prompt;
        let (pos, valid, layout, source) = match candidate {
            None => return Ok(Restore::Miss),
            Some(Candidate::Flushing(lease)) => {
                let pos = lease.ids.len();
                (
                    pos,
                    self.file_valid(pos),
                    lease.layout.clone(),
                    Input::Pinned(lease.bytes()),
                )
            }
            Some(Candidate::Ram { id, pos }) => {
                let (valid, layout) = directory(store, id, &prompt[..pos], link.stages.len())?;
                (pos, valid, layout, Input::Memory(id))
            }
            Some(Candidate::Stream {
                reader,
                layout,
                pos,
            }) => (pos, self.file_valid(pos), layout, Input::File(reader)),
        };
        let total = layout.total;
        let streaming = matches!(source, Input::File(_));
        let staging = STAGING
            + if streaming {
                crate::prompt_store::BLOCK as u64
            } else {
                0
            };
        // A border row bounds one BF16 hidden row. Only the final worker
        // needs to retain the hidden tail until the missing slots are primed.
        let hidden = if self.mtp {
            self.border_bytes.saturating_mul((pos - valid) as u64)
        } else {
            0
        };
        // The same four-frame allowance covers two locked windows, the
        // worker's input frame and the copy thread's stack and framing.
        // TODO(proof #1217): the live admission covers the hidden tail plus all transient frames.
        let Some(mut leave) = staging
            .checked_add(hidden)
            .and_then(|n| store.snapshot_staging(n))
        else {
            return Ok(Restore::Miss);
        };
        leave.draw(hidden)?;
        leave.draw(staging - STAGING)?;
        let extra = (pos - local) as u64;
        let (mut ram, mut disk);
        let input: &mut (dyn std::io::Read + Send) = match source {
            Input::Pinned(bytes) => {
                ram = bytes;
                &mut ram
            }
            Input::Memory(id) => {
                let Some(bytes) = delta::checked_body(store, id, &prompt[..pos], total) else {
                    store.fail(id);
                    store.settle();
                    shared.publish(store);
                    return Ok(Restore::Discard);
                };
                ram = bytes;
                &mut ram
            }
            Input::File(reader) => {
                disk = reader;
                &mut disk
            }
        };
        let mut rows = 0;
        let mut h2d = std::time::Duration::ZERO;
        let transfer = prefetch::stream(
            input,
            &layout.sizes,
            &job.cancel,
            &mut leave,
            |rank, offset, size, bytes| {
                let write = PrefixOp::Write {
                    offset,
                    total: size,
                    bytes,
                };
                let began = Instant::now();
                let reply = link.exchange(rank, layout.epoch, pos, valid, write)?;
                h2d += began.elapsed();
                if reply.total != size || reply.rows_bytes > size || !reply.bytes.is_empty() {
                    return Err("inconsistent stage prefix acknowledgement".into());
                }
                if offset == 0 {
                    rows += reply.rows_bytes;
                }
                Ok(())
            },
        )?;
        if job.cancel.load(Ordering::Acquire)
            || rows != layout.rows
            || matches!(
                transfer,
                prefetch::Transfer::Cancelled | prefetch::Transfer::Damaged
            )
        {
            return Ok(Restore::Discard);
        }
        self.facts.bytes_per_state = total - rows;
        self.facts.bytes_per_row = rows.div_ceil(pos as u64);
        report.tier = Tier::Host;
        report.restore_rows = extra;
        report.restore_ms = start.elapsed().as_secs_f64() * 1000.0;
        report.restore_bytes = total;
        let stats = store.stats_mut();
        stats.restores += 1;
        stats.restore_bytes += total;
        stats.restore_s += report.restore_ms / 1000.0;
        shared.record_snapshot_hit(
            pos as u64,
            total,
            report.restore_ms,
            transfer == prefetch::Transfer::Prefetched,
        );
        shared.publish(&store);
        {
            let mut s = self.persistence.lock().unwrap_or_else(|e| e.into_inner());
            s.restore_h2d_ms = h2d.as_secs_f64() * 1e3;
            s.restore_h2d_gbps = gbps(total, s.restore_h2d_ms);
            let (ms, rate) = (s.restore_h2d_ms, s.restore_h2d_gbps);
            drop(s);
            crate::log_behind!("[gaudium] NemoChonk restore rows={pos} restore_h2d_ms={ms:.3} restore_h2d_gbps={rate:.3}");
        }
        if streaming {
            let mut s = self.persistence.lock().unwrap_or_else(|e| e.into_inner());
            s.streamed_restores += 1;
            s.streaming_restore_bytes += total;
            s.streaming_restore_ms += report.restore_ms;
            s.pinned_restores += u64::from(transfer == prefetch::Transfer::Prefetched);
            let gbps = s.streaming_restore_gbps();
            drop(s);
            crate::log_behind!("[gaudium] NemoChonk streaming restore {total} bytes via {transfer:?}, streaming_restore_gbps={gbps:.3}");
        }
        Ok(Restore::Hit(pos, valid))
    }

    pub(super) fn finish(&mut self, report: TierReport, n: usize, ttft: f64) -> TierFacts {
        self.facts.last = report;
        if report.restore_bytes > 0 {
            self.facts.rates.to_device = rate(report.restore_bytes, report.restore_ms);
        } else if report.tier == Tier::Prefilled {
            self.facts.rates.prefill_rows = rate(n as u64, ttft);
        }
        self.facts
    }
}

impl PrefixTracker {
    pub(super) fn resume(
        &mut self,
        mut link: Link<'_>,
        cfg: &SchedulerConfig,
        job: &LaneJob,
        images: &[[u64; 2]],
        matched: PrefixMatch,
    ) -> Result<(PrefixMatch, Vec<i32>, Option<TierReport>), String> {
        let lane = link.lane;
        let local = matched.reused();
        let mut report = None;
        if let Some(host) = self
            .host
            .as_mut()
            .filter(|_| cfg.enable_prefix_reuse && job.params.cache_prompt)
        {
            let mut r = TierReport {
                tier: Tier::of(false, local as u64),
                ..TierReport::default()
            };
            let restored = host.restore(&mut link, job, images, local, &mut r)?;
            if let Restore::Hit(reused, valid) = restored {
                let gap = if host.mtp {
                    job.prompt[valid + 1..=reused].to_vec()
                } else {
                    Vec::new()
                };
                self.clear_lane(lane);
                return Ok((PrefixMatch::PromptCheckpoint { reused }, gap, Some(r)));
            }
            if matches!(restored, Restore::Discard) || job.cancel.load(Ordering::Relaxed) {
                // TODO(proof #1217): a partial stream invalidates every old checkpoint and forces ResetLane before any compute.
                r.tier = Tier::Prefilled;
                self.clear_lane(lane);
                return Ok((PrefixMatch::None, Vec::new(), Some(r)));
            }
            if local > 0 {
                host.persistence
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .hits_local += 1;
            }
            if let Some(shared) = &host.shared {
                shared.record_snapshot_miss();
            }
            report = Some(r);
        }
        let gap = mtp_gap_after_restore(cfg, self, lane, local, &job.prompt);
        Ok((matched, gap, report))
    }
}
