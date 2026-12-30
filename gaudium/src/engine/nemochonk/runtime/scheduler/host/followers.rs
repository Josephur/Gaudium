//! Requests that wait for another one to read the text they share.
//!
//! Park requests sharing a cold text anchor until its READ checkpoint exists.
//! They still go through normal admission, including exact validation, the
//! shifted-token MTP gap, and cold fallback if RAM refused the snapshot.
use super::*;

#[derive(Default)]
pub(in super::super) struct Followers {
    waiting: Vec<(usize, usize, LaneJob, Instant)>,
    ready: VecDeque<(LaneJob, Instant)>,
}

impl Followers {
    // TODO(rusty-bends-overhaul): only cacheable text with the identical whole anchor may wait for another lane.
    pub(in super::super) fn leader(
        prefix: &PrefixTracker,
        lanes: &[Option<ActiveLane>],
        job: &LaneJob,
        local: usize,
    ) -> Option<(usize, usize)> {
        let host = prefix.host.as_ref()?;
        host.shared.as_ref()?;
        let row = host.anchor(job.prompt.len(), true)?;
        if row <= local || !prefix.saves_pre_end_checkpoints() {
            return None;
        }
        let found = lanes.iter().enumerate().find_map(|(lane, active)| {
            let a = active.as_ref()?;
            (a.has_more_prompt_to_inject()
                && a.prompt_committed < row
                && a.host_report.is_some()
                && a.image_digests.is_empty()
                && host.anchor(a.prompt_len(), true) == Some(row)
                && a.job.prompt[..row] == job.prompt[..row])
                .then_some((lane, row))
        });
        if found.is_some() {
            let mut stats = host.persistence.lock().unwrap_or_else(|e| e.into_inner());
            stats.coalesced_waiters += 1;
            let waiters = stats.coalesced_waiters;
            drop(stats);
            crate::log_behind!("[gaudium] NemoChonk coalesced_waiters={waiters} rows={row}");
        }
        found
    }

    pub(in super::super) fn wait(&mut self, lane: usize, row: usize, job: LaneJob, start: Instant) {
        self.waiting.push((lane, row, job, start));
    }

    // TODO(rusty-bends-overhaul): waiters count against admission capacity, never against pipeline depth.
    pub(in super::super) fn full(&self, lanes: &[Option<ActiveLane>]) -> bool {
        self.ready.is_empty()
            && !self.waiting.is_empty()
            && lanes.iter().filter(|l| l.is_none()).count() <= self.waiting.len()
    }

    pub(in super::super) fn take(&mut self) -> Option<(LaneJob, Instant)> {
        self.ready.pop_front()
    }

    pub(in super::super) fn remaining(self) -> impl Iterator<Item = LaneJob> {
        self.waiting
            .into_iter()
            .map(|(_, _, job, _)| job)
            .chain(self.ready.into_iter().map(|(job, _)| job))
    }

    // TODO(rusty-bends-overhaul): read only a committed checkpoint, before its lane can be reused.
    pub(in super::super) fn release(
        &mut self,
        lanes: &mut [Option<ActiveLane>],
        prefix: &mut PrefixTracker,
        stages: &[mpsc::Sender<Microbatch>],
        next: &mut u64,
    ) -> Result<(), String> {
        let mut i = 0;
        while i < self.waiting.len() {
            let (lane, row, job, _) = &self.waiting[i];
            let (lane, row) = (*lane, *row);
            if let Some(a) = lanes[lane]
                .as_mut()
                .filter(|a| !a.cancelling && !a.job.cancel.load(Ordering::Acquire) && !a.finished)
            {
                if job.cancel.load(Ordering::Acquire) {
                    let (_, _, job, start) = self.waiting.remove(i);
                    self.ready.push_back((job, start));
                    continue;
                }
                if a.prompt_committed < row {
                    i += 1;
                    continue;
                }
                if a.saved_pre_end_pos == Some(row) {
                    if let (Some(host), Some(mut report)) = (&mut prefix.host, a.host_report) {
                        let mut link = Link { stages, next, lane };
                        let disk = host.save_row(a.prompt_len());
                        host.save_at(&mut link, a, &mut VecDeque::new(), &mut report, row, disk)?;
                        a.host_report = Some(report);
                    }
                }
            }
            // Release the entire group on success, refusal, or leader cancellation.
            let mut j = i;
            while j < self.waiting.len() {
                if self.waiting[j].0 == lane {
                    let (_, _, job, start) = self.waiting.remove(j);
                    self.ready.push_back((job, start));
                } else {
                    j += 1;
                }
            }
        }
        Ok(())
    }
}
