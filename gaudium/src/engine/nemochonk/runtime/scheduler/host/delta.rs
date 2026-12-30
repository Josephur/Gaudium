//! Worker frames contain fresh state and compact suffixes. A host-only
//! scatter plan interleaves those frames with the parent's immutable rows.
use super::*;
use std::io::Read;
use std::time::Duration;

#[derive(Debug, Clone)]
enum Run {
    Skip(usize),
    Fresh(usize),
    Copy(usize),
}

#[derive(Clone)]
pub(super) struct Plan {
    pub base: usize,
    pub shifted: usize,
    pub old: Layout,
    pub sizes: Vec<u64>,
    runs: VecDeque<Run>,
}

impl Plan {
    // TODO(rusty-bends-overhaul): every rank consumes its exact old extent and emits its full new extent.
    pub fn build(
        link: &mut Link<'_>,
        layout: &Layout,
        pos: usize,
        valid: usize,
        base: usize,
        shifted: usize,
        old: Layout,
    ) -> Result<Option<Self>, String> {
        if base >= pos
            || shifted >= base
            || shifted > valid
            || old.sizes.len() != layout.sizes.len()
            || old.rows == 0
        {
            return Ok(None);
        }
        let mut plan = Self {
            base,
            shifted,
            old,
            sizes: vec![],
            runs: VecDeque::new(),
        };
        let mut copied = 0u64;
        let mut rows = 0u64;
        for (rank, &size) in layout.sizes.iter().enumerate() {
            let info = link.exchange(rank, layout.epoch, pos, valid, plan.op(None))?;
            if !plan.rank(&info, size, plan.old.sizes[rank]) {
                return Ok(None);
            }
            copied += size - info.total;
            rows += size - info.total + info.rows_bytes;
        }
        Ok((copied == plan.old.rows && rows == layout.rows).then_some(plan))
    }

    fn rank(&mut self, info: &PrefixData, size: u64, old: u64) -> bool {
        if info.bytes.len() < 16 || !info.bytes.len().is_multiple_of(16) {
            return false;
        }
        let (mut before, mut after) = (old, size);
        let mut reuse = 0;
        let mut state = 0;
        for (i, pair) in info.bytes.chunks_exact(16).enumerate() {
            let a = u64::from_le_bytes(pair[..8].try_into().unwrap());
            let b = u64::from_le_bytes(pair[8..].try_into().unwrap());
            if a > before || b > after || (i > 0 && a > b) {
                return false;
            }
            before -= a;
            after -= b;
            if i == 0 {
                state = b;
                self.runs.push_back(Run::Skip(a as usize));
                self.runs.push_back(Run::Fresh(b as usize));
            } else {
                reuse += a;
                self.runs.push_back(Run::Copy(a as usize));
                self.runs.push_back(Run::Fresh((b - a) as usize));
            }
        }
        self.sizes.push(info.total);
        before == 0
            && after == 0
            && info.total == size - reuse
            && info.rows_bytes == size - reuse - state
    }

    pub fn op(&self, offset: Option<u64>) -> PrefixOp {
        PrefixOp::Delta {
            base: self.base as u64,
            shifted: self.shifted as u64,
            offset,
        }
    }

    // TODO(rusty-bends-overhaul): never splice old mutable bytes, even when a file block cuts a field.
    pub fn fill(
        &mut self,
        mut out: &mut [u8],
        old: &mut impl Read,
        mut fresh: impl FnMut(&mut [u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        while !out.is_empty() {
            let run = self.runs.front_mut().ok_or("short delta plan")?;
            let n = match run {
                Run::Skip(left) => {
                    let mut scratch = [0; 4096];
                    while *left > 0 {
                        let n = scratch.len().min(*left);
                        old.read_exact(&mut scratch[..n])
                            .map_err(|e| e.to_string())?;
                        *left -= n;
                    }
                    self.runs.pop_front();
                    continue;
                }
                Run::Fresh(n) | Run::Copy(n) => *n,
            };
            let take = n.min(out.len());
            let (dst, rest) = out.split_at_mut(take);
            match run {
                Run::Copy(left) => {
                    old.read_exact(dst).map_err(|e| e.to_string())?;
                    *left -= take;
                }
                Run::Fresh(left) => {
                    fresh(dst)?;
                    *left -= take;
                }
                Run::Skip(_) => unreachable!(),
            }
            if n == take {
                self.runs.pop_front();
            }
            out = rest;
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Pull {
    rank: usize,
    offset: u64,
    elapsed: Duration,
    pub parent_read: Option<u64>,
    bytes: u64,
}

impl Pull {
    // The retry starts from rank zero. Account for both attempts in D2H timing.
    pub fn restart(&mut self) {
        self.rank = 0;
        self.offset = 0;
    }

    pub fn done(&self, layout: &Layout) -> bool {
        self.rank == layout.sizes.len()
    }

    // TODO(rusty-bends-overhaul): the received length equals the remaining compact frame, never the full parent length.
    pub fn next(
        &mut self,
        link: &mut Link<'_>,
        layout: &Layout,
        pos: usize,
        valid: usize,
        plan: Option<&Plan>,
    ) -> Result<Vec<u8>, String> {
        let sizes = plan.map_or(&layout.sizes, |p| &p.sizes);
        while sizes.get(self.rank) == Some(&0) {
            self.rank += 1;
        }
        let &total = sizes.get(self.rank).ok_or("exhausted prefix stream")?;
        let op = plan.map_or(
            PrefixOp::Read {
                offset: self.offset,
            },
            |p| p.op(Some(self.offset)),
        );
        let began = Instant::now();
        let part = link.exchange(self.rank, layout.epoch, pos, valid, op)?;
        self.elapsed += began.elapsed();
        let n = (total - self.offset).min(PREFIX_CHUNK as u64);
        if part.total != total || part.bytes.len() as u64 != n {
            return Err("inconsistent stage prefix size".into());
        }
        self.bytes += n;
        self.offset += n;
        if self.offset == total {
            self.rank += 1;
            while sizes.get(self.rank) == Some(&0) {
                self.rank += 1;
            }
            self.offset = 0;
        }
        Ok(part.bytes)
    }

    pub fn record(&self, counts: &std::sync::Mutex<PersistenceStats>, pos: usize, base: usize) {
        let ms = self.elapsed.as_secs_f64() * 1e3;
        let rate = gbps(self.bytes, ms);
        let mut s = counts.lock().unwrap_or_else(|e| e.into_inner());
        s.capture_total_rows = pos as u64;
        s.capture_delta_rows = (pos - base) as u64;
        s.capture_reused_base_rows = base as u64;
        s.capture_d2h_ms = ms;
        s.capture_d2h_gbps = rate;
        let parent_read_bytes = self.parent_read.unwrap_or_default();
        let parent_read_passes = u64::from(self.parent_read.is_some());
        s.parent_read_bytes = parent_read_bytes;
        s.parent_read_passes = parent_read_passes;
        let drops = s.dropped_writes;
        drop(s);
        crate::log_behind!("[gaudium] NemoChonk capture capture_total_rows={pos} capture_delta_rows={} capture_reused_base_rows={base} capture_d2h_ms={ms:.6} capture_d2h_gbps={rate:.6} parent_read_bytes={parent_read_bytes} parent_read_passes={parent_read_passes} dropped_writes={drops}", pos-base);
    }
}

pub(super) fn checked_body<'a>(
    store: &'a mut HostCache,
    id: u64,
    tokens: &[i32],
    size: u64,
) -> Option<&'a [u8]> {
    let sum = store
        .copy_out(id, tokens, &[], 1, Some(0), 0, &mut [])
        .ok()??;
    let bytes = store.snapshot_body(id, size)?;
    (u64::from(crate::prompt_store::crc32c(0, bytes)) == sum).then_some(bytes)
}

// Select after allocating the destination, since that allocation may evict the parent.
pub(super) fn parent<'a>(
    store: &'a mut HostCache,
    engine: EngineId,
    tokens: &[i32],
    ranks: usize,
    leases: &'a [Arc<Lease>],
) -> Option<(usize, usize, Layout, &'a [u8])> {
    let ram = store.snapshot_for(engine, tokens, tokens.len() - 1);
    if let Some(lease) = leases
        .iter()
        .filter(|l| {
            l.ids.len() < tokens.len()
                && l.ids.len() > ram.map_or(0, |(_, n)| n)
                && tokens.starts_with(&l.ids)
        })
        .max_by_key(|l| l.ids.len())
    {
        let bytes = lease.bytes();
        return (u64::from(crate::prompt_store::crc32c(0, bytes)) == lease.sum)
            .then(|| (lease.ids.len(), lease.valid, lease.layout.clone(), bytes));
    }
    let (id, base) = ram?;
    let (shifted, old) = directory(store, id, &tokens[..base], ranks).ok()?;
    let bytes = checked_body(store, id, &tokens[..base], old.total)?;
    Some((base, shifted, old, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_fields_splice_across_file_blocks_and_reject_inconsistent_extents() {
        let old = Layout {
            epoch: 7,
            sizes: vec![10],
            rows: 8,
            total: 10,
        };
        let make = || Plan {
            base: 4,
            shifted: 3,
            old: old.clone(),
            sizes: vec![],
            runs: VecDeque::new(),
        };
        let mut info = PrefixData {
            total: 9,
            rows_bytes: 6,
            bytes: [2u64, 3, 4, 8, 4, 6]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect(),
        };
        for block in 1..=17 {
            let mut plan = make();
            assert!(plan.rank(&info, 17, 10));
            let mut before = &b"xxabcdEFGH"[..];
            let mut fresh = &b"123efghIJ"[..];
            let mut result = [0; 17];
            for chunk in result.chunks_mut(block) {
                plan.fill(chunk, &mut before, |dst| {
                    fresh.read_exact(dst).map_err(|e| e.to_string())
                })
                .unwrap();
            }
            assert_eq!(&result, b"123abcdefghEFGHIJ");
            assert!(before.is_empty() && fresh.is_empty());
        }
        assert!(!make().rank(&info, 16, 10));
        assert!(!make().rank(&info, 17, 11));
        info.bytes[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(!make().rank(&info, 17, 10));
    }
}
