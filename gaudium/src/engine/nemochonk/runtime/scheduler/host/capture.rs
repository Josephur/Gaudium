//! Disk-only checkpoint capture. The scheduler owns the lane until the next
//! admission. Only the writer may wait for file I/O.
use super::*;
use crate::hostmem::{Admitted, AnonMap};
use std::sync::atomic::AtomicBool;

struct Frame {
    map: AnonMap,
    compact: bool,
    len: usize,
}

enum Decision {
    Compact,
    Full(Option<u64>),
    Verified(u64),
}

pub(in super::super) struct Capture {
    pos: usize,
    valid: usize,
    layout: Layout,
    pull: delta::Pull,
    plan: Option<delta::Plan>,
    decision: Option<mpsc::Receiver<Decision>>,
    started: bool,
    stats: Option<Arc<std::sync::Mutex<PersistenceStats>>>,
    cancel: Arc<AtomicBool>,
    empty: mpsc::Receiver<AnonMap>,
    filled: mpsc::SyncSender<Frame>,
}

struct Parent {
    plan: delta::Plan,
    reader: crate::prompt_store::VerifiedReader,
    reply: mpsc::Sender<Decision>,
}

pub(super) struct Blocks {
    ready: mpsc::Receiver<Frame>,
    recycle: mpsc::SyncSender<AnonMap>,
    current: Option<Frame>,
    proposal: Option<(delta::Plan, mpsc::Sender<Decision>)>,
    parent: Option<Parent>,
    at: usize,
}

impl Capture {
    // TODO(rusty-bends-overhaul): exactly two admitted windows circulate between the scheduler and writer, independent of image length.
    pub(super) fn new(
        layout: Layout,
        pos: usize,
        valid: usize,
        cancel: Arc<AtomicBool>,
        mut leave: Admitted,
    ) -> Option<(Self, Blocks, bool)> {
        let (recycle, empty) = mpsc::sync_channel(2);
        let (filled, ready) = mpsc::sync_channel(2);
        let mut pinned = true;
        for _ in 0..2 {
            let mut map = AnonMap::stored(PREFIX_CHUNK as u64, &mut leave).ok()?;
            if !prefetch::pin(&map) {
                pinned = false;
                // Charge ordinary pages before the next live memory check.
                map.as_mut_slice().fill(0);
            }
            recycle.try_send(map).ok()?;
        }
        Some((
            Self {
                pos,
                valid,
                layout,
                pull: delta::Pull::default(),
                plan: None,
                decision: None,
                started: false,
                stats: None,
                cancel,
                empty,
                filled,
            },
            Blocks {
                ready,
                recycle,
                current: None,
                proposal: None,
                parent: None,
                at: 0,
            },
            pinned,
        ))
    }

    pub(super) fn configure(
        &mut self,
        blocks: &mut Blocks,
        plan: Option<delta::Plan>,
        stats: Arc<std::sync::Mutex<PersistenceStats>>,
    ) {
        self.stats = Some(stats);
        if let Some(plan) = plan {
            let (tx, rx) = mpsc::channel();
            blocks.proposal = Some((plan.clone(), tx));
            self.plan = Some(plan);
            self.decision = Some(rx);
        }
    }

    // TODO(rusty-bends-overhaul): read one complete frame in rank order, never wait for a file or read a reused lane.
    pub(in super::super) fn advance(
        slot: &mut VecDeque<Self>,
        link: &mut Link<'_>,
    ) -> Result<bool, String> {
        let Some(c) = slot.front_mut() else {
            return Ok(false);
        };
        if c.cancel.load(Ordering::Relaxed) {
            slot.pop_front();
            return Ok(true);
        }
        if let Some(rx) = &c.decision {
            match rx.try_recv() {
                Ok(Decision::Compact) => c.started = true,
                Ok(Decision::Full(read)) => {
                    c.pull.restart();
                    c.pull.parent_read = read;
                    c.plan = None;
                    c.decision = None;
                }
                Ok(Decision::Verified(read)) => {
                    c.pull.parent_read = Some(read);
                    c.decision = None;
                }
                Err(mpsc::TryRecvError::Empty) if !c.started || c.pull.done(&c.layout) => {
                    return Ok(false)
                }
                Err(mpsc::TryRecvError::Empty) => (),
                Err(mpsc::TryRecvError::Disconnected) => {
                    slot.pop_front();
                    return Ok(true);
                }
            }
        }
        if c.pull.done(&c.layout) {
            c.record();
            slot.pop_front();
            return Ok(true);
        }
        let mut map = match c.empty.try_recv() {
            Ok(map) => map,
            Err(mpsc::TryRecvError::Empty) => return Ok(false),
            Err(mpsc::TryRecvError::Disconnected) => {
                slot.pop_front();
                return Ok(true);
            }
        };
        let data = c
            .pull
            .next(link, &c.layout, c.pos, c.valid, c.plan.as_ref())?;
        let len = data.len();
        map.as_mut_slice()[..len].copy_from_slice(&data);
        if c.filled
            .try_send(Frame {
                map,
                len,
                compact: c.plan.is_some(),
            })
            .is_err()
        {
            slot.pop_front();
        } else if c.pull.done(&c.layout) && c.decision.is_none() {
            c.record();
            slot.pop_front();
        }
        Ok(true)
    }

    fn record(&self) {
        if let Some(stats) = &self.stats {
            self.pull
                .record(stats, self.pos, self.plan.as_ref().map_or(0, |p| p.base));
        }
    }
}

impl Blocks {
    // TODO(rusty-bends-overhaul): the rank directory and all subsequent reads share a single forward-only verified reader.
    pub(super) fn prepare(&mut self, disk: &Store, ids: &[i32], cancel: &AtomicBool) {
        use std::io::Read;
        let Some((plan, reply)) = self.proposal.take() else {
            return;
        };
        let mut read = None;
        let mut open = || {
            let file = disk.find(&ids[..=plan.base], plan.base as u64 - 1, 1)?;
            let ranks = plan.old.sizes.len();
            let mut header = vec![0; Layout::header_size(ranks)];
            let bytes = plan.old.total.checked_add(header.len() as u64)?;
            let mut reader = file.reader(bytes).ok()?;
            if cancel.load(Ordering::Acquire) {
                return None;
            }
            let result = reader.read_exact(&mut header);
            read = Some(reader.body_read());
            result.ok()?;
            let (valid, old) = Layout::decode(&header, &ids[..plan.base], ranks).ok()?;
            (valid == plan.shifted && old.sizes == plan.old.sizes && old.rows == plan.old.rows)
                .then_some(reader)
        };
        if let Some(reader) = open() {
            let _ = reply.send(Decision::Compact);
            self.parent = Some(Parent {
                plan,
                reader,
                reply,
            });
        } else {
            let _ = reply.send(Decision::Full(read));
        }
    }

    // TODO(rusty-bends-overhaul): never mix frames from a failed splice with the replacement full image.
    pub(super) fn retry_full(&mut self) -> bool {
        let Some(parent) = self.parent.take().filter(|p| p.reader.failed()) else {
            return false;
        };
        let read = parent.reader.body_read();
        if let Some(frame) = self.current.take() {
            let _ = self.recycle.try_send(frame.map);
        }
        parent.reply.send(Decision::Full(Some(read))).is_ok()
    }

    // TODO(rusty-bends-overhaul): file blocks concatenate exact stage bytes, excluding window padding even at rank boundaries.
    pub(super) fn append(
        &mut self,
        block: &mut Vec<u8>,
        bytes: usize,
        last: bool,
    ) -> Result<(), String> {
        let start = block.len();
        block.resize(bytes, 0);
        let out = &mut block[start..];
        if let Some(mut parent) = self.parent.take() {
            let result = parent
                .plan
                .fill(out, &mut parent.reader, |dst| self.fresh(dst, true));
            if last && result.is_ok() {
                let _ = parent
                    .reply
                    .send(Decision::Verified(parent.reader.body_read()));
            } else {
                self.parent = Some(parent);
            }
            result
        } else {
            self.fresh(out, false)
        }
    }

    fn fresh(&mut self, mut dst: &mut [u8], compact: bool) -> Result<(), String> {
        while !dst.is_empty() {
            if self.current.is_none() {
                let frame = crate::threads::recv(&self.ready).map_err(|_| "incomplete prefix capture")?;
                // The scheduler may have sent either window before seeing the retry.
                if frame.compact && !compact {
                    let _ = self.recycle.try_send(frame.map);
                    continue;
                }
                self.current = Some(frame);
                self.at = 0;
            }
            let frame = self.current.as_ref().unwrap();
            let n = (frame.len - self.at).min(dst.len());
            dst[..n].copy_from_slice(&frame.map.as_slice()[self.at..self.at + n]);
            dst = &mut dst[n..];
            self.at += n;
            if self.at == frame.len {
                let _ = self.recycle.try_send(self.current.take().unwrap().map);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_export_needs_two_windows_and_cancellation_closes_the_stream() {
        let total = 16_u64 << 30;
        let layout = || Layout {
            epoch: 1,
            sizes: vec![total],
            rows: total,
            total,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let budget = |n: u64| Admitted::ask(n * PREFIX_CHUNK as u64, u64::MAX).unwrap();
        assert!(Capture::new(layout(), 1024, 0, cancel.clone(), budget(1)).is_none());
        let (capture, mut blocks, _) =
            Capture::new(layout(), 1024, 0, cancel.clone(), budget(2)).unwrap();
        for byte in [3, 7] {
            let mut map = capture.empty.try_recv().unwrap();
            map.as_mut_slice()[..3].fill(byte);
            capture
                .filled
                .try_send(Frame {
                    map,
                    len: 3,
                    compact: false,
                })
                .ok()
                .unwrap();
        }
        let mut slot = VecDeque::from([capture]);
        let mut next = 0;
        let mut link = Link {
            stages: &[],
            lane: 0,
            next: &mut next,
        };
        assert!(!Capture::advance(&mut slot, &mut link).unwrap());
        let mut block = Vec::new();
        blocks.append(&mut block, 4, false).unwrap();
        assert_eq!(block, [3, 3, 3, 7]);
        cancel.store(true, Ordering::Relaxed);
        assert!(Capture::advance(&mut slot, &mut link).unwrap());
        assert!(slot.is_empty());
        assert!(blocks.append(&mut Vec::new(), 3, true).is_err());
        assert_eq!(next, 0);
    }
}
